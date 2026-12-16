"""
3-Stage Pinned-RAM + GPU-Resident + Zero-mmap SSD Async Layer Streamer
(`stoikov_kv/async_layer_streamer.py`).

Inspired by `Neroued/ninfer`'s static workspace arena and pinned Host RAM offload:
- Tier 1 (GPU Resident): Pins `gpu_resident_layers` directly in CUDA VRAM (zero transfer).
- Tier 2 (Pinned Host RAM): Pins `cpu_pinned_layers` in page-locked Host RAM for max PCIe DMA.
- Tier 3 (Zero-mmap SSD `pread` -> 2-Slot Pinned Staging Ring):
  - Opens `.safetensors` shards via `O_NOFOLLOW` FD-pinned `pread` (never `mmap`'ing multi-GB shards).
  - Background I/O worker thread reads layer `L+1` via GIL-releasing `pread` directly into one of
    2 reusable pinned Host RAM staging buffers (zero per-step `cudaHostAlloc` churn) and calls
    `posix_fadvise(POSIX_FADV_DONTNEED)` to prevent OS page-cache thrashing.
- 3-Stage Overlapped Pipeline:
  - Stage 1 (Background I/O thread): SSD `pread` -> Pinned Staging Slot `(L+1) % S`
  - Stage 2 (Dedicated `_copy_stream`): Pinned RAM -> GPU Ping-Pong Shell `(L+1) % 2`
  - Stage 3 (Main Compute Stream): GPU Compute on Shell `L % 2`
- Batched Decode (`C=1..16`): Amortizes weight streaming across `C` concurrent streams.
"""
from __future__ import annotations

import ctypes
import errno
import json
import os
import struct
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import bitsandbytes as bnb
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.gemma3.modeling_gemma3 import (
    Gemma3DecoderLayer,
    Gemma3RMSNorm,
    Gemma3RotaryEmbedding,
)

from ._security import validate_safe_path
from .cuda_graph_engine import StoikovStaticArenaCache

_SAFETENSORS_DTYPE_MAP: Dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def _load_libc_pread() -> Optional[Any]:
    """Loads POSIX `libc.pread` via ctypes for zero-copy, GIL-releasing reads into pinned RAM."""
    if os.name != "posix":
        return None
    for lib_name in ("libc.so.6", None):
        try:
            libc = ctypes.CDLL(lib_name, use_errno=True)
            fn = libc.pread
            fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
            fn.restype = ctypes.c_ssize_t
            return fn
        except (OSError, AttributeError):
            continue
    return None


_LIBC_PREAD = _load_libc_pread()


def _pread_into_ptr(fd: int, dst_ptr: int, nbytes: int, file_offset: int) -> None:
    """Reads exactly `nbytes` from `fd` at `file_offset` directly into raw memory `dst_ptr`."""
    if nbytes == 0:
        return
    if _LIBC_PREAD is not None:
        done = 0
        while done < nbytes:
            got = _LIBC_PREAD(fd, dst_ptr + done, nbytes - done, file_offset + done)
            if got < 0:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                raise OSError(err, os.strerror(err))
            if got == 0:
                raise EOFError(f"Unexpected EOF in pread at offset {file_offset + done} (expected {nbytes} bytes)")
            done += got
        return

    # Fallback: chunked os.pread into ctypes view of dst_ptr
    done = 0
    chunk_size = 16 * 1024 * 1024
    raw_arr = (ctypes.c_ubyte * nbytes).from_address(dst_ptr)
    mv = memoryview(raw_arr)
    while done < nbytes:
        got_bytes = os.pread(fd, min(chunk_size, nbytes - done), file_offset + done)
        if not got_bytes:
            raise EOFError(f"Unexpected EOF in os.pread at offset {file_offset + done}")
        end = done + len(got_bytes)
        mv[done:end] = got_bytes
        done = end


class SafetensorsPreadReader:
    """
    Zero-mmap multi-shard `.safetensors` reader backed by `O_NOFOLLOW` FD-pinned `pread`.

    - Parses each shard's JSON header once at init (never `mmap`s the shard file).
    - Supports direct zero-copy reads into pre-allocated pinned Host RAM byte buffers.
    - Optionally advises the kernel (`POSIX_FADV_DONTNEED`) to drop cold shard pages from the
      OS page cache after reading.
    """

    def __init__(
        self,
        snap_dir: Path,
        weight_map: Dict[str, str],
        drop_page_cache: bool = False,
    ) -> None:
        self.snap_dir = Path(snap_dir)
        self.weight_map = dict(weight_map)
        self.drop_page_cache = bool(drop_page_cache)
        self._fds: Dict[str, int] = {}
        self._headers: Dict[str, Dict[str, Any]] = {}
        self._data_bases: Dict[str, int] = {}
        self._closed = False

        try:
            for fname in sorted(set(self.weight_map.values())):
                shard_path = validate_safe_path(
                    self.snap_dir / fname,
                    reject_parent_traversal=True,
                    allowed_roots=[self.snap_dir],
                )
                fd = os.open(str(shard_path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                try:
                    hdr_len_raw = os.pread(fd, 8, 0)
                    if len(hdr_len_raw) != 8:
                        raise EOFError(f"Truncated safetensors header length in {fname}")
                    hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
                    if hdr_len > 128 * 1024 * 1024:
                        raise ValueError(f"Safetensors header too large ({hdr_len} bytes) in {fname}")
                    hdr_raw = os.pread(fd, hdr_len, 8)
                    if len(hdr_raw) != hdr_len:
                        raise EOFError(f"Truncated safetensors JSON header in {fname}")
                    hdr = json.loads(hdr_raw.decode("utf-8"))
                except Exception:
                    os.close(fd)
                    raise
                self._fds[fname] = fd
                self._headers[fname] = hdr
                self._data_bases[fname] = 8 + hdr_len
        except Exception:
            self.close()
            raise

    def tensor_meta(self, key: str) -> Tuple[int, int, int, int, torch.dtype, Tuple[int, ...]]:
        """Returns `(fd, file_offset, nbytes, shard_data_base, torch_dtype, shape)` for `key`."""
        fname = self.weight_map[key]
        meta = self._headers[fname][key]
        dtype_str = meta["dtype"]
        if dtype_str not in _SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for tensor {key!r}")
        start, end = meta["data_offsets"]
        nbytes = int(end) - int(start)
        data_base = self._data_bases[fname]
        return (
            self._fds[fname],
            data_base + int(start),
            nbytes,
            data_base,
            _SAFETENSORS_DTYPE_MAP[dtype_str],
            tuple(int(d) for d in meta["shape"]),
        )

    def read_tensor_into(
        self,
        key: str,
        dst_u8: torch.Tensor,
        *,
        drop_page_cache: Optional[bool] = None,
    ) -> torch.Tensor:
        """
        Reads `key` directly into the pre-allocated contiguous `uint8` buffer `dst_u8`
        via `pread` and returns a zero-copy typed tensor view.
        """
        if self._closed:
            raise RuntimeError("SafetensorsPreadReader is closed.")
        fd, file_offset, nbytes, _, dtype, shape = self.tensor_meta(key)
        if dst_u8.dtype != torch.uint8 or not dst_u8.is_contiguous():
            raise ValueError("dst_u8 must be a contiguous torch.uint8 tensor.")
        if dst_u8.numel() < nbytes:
            raise ValueError(f"dst_u8 too small ({dst_u8.numel()} < {nbytes}) for tensor {key!r}")
        if nbytes > 0:
            _pread_into_ptr(fd, int(dst_u8.data_ptr()), nbytes, file_offset)
            should_drop = self.drop_page_cache if drop_page_cache is None else bool(drop_page_cache)
            if should_drop and hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd, file_offset, nbytes, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        if nbytes == 0:
            return torch.empty(shape, dtype=dtype)
        return dst_u8[:nbytes].view(dtype).view(shape)

    def read_tensor(
        self,
        key: str,
        *,
        pin_memory: bool = False,
        drop_page_cache: Optional[bool] = None,
    ) -> torch.Tensor:
        """Allocates a host tensor (optionally pinned) and populates it via `pread`."""
        _, _, nbytes, _, dtype, shape = self.tensor_meta(key)
        if nbytes == 0:
            return torch.empty(shape, dtype=dtype)
        use_pin = bool(pin_memory) and torch.cuda.is_available()
        buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=use_pin)
        return self.read_tensor_into(key, buf, drop_page_cache=drop_page_cache)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __enter__(self) -> "SafetensorsPreadReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class PinnedStagingRing:
    """
    Reusable `num_slots`-slot pinned Host RAM staging ring with async background `pread` prefetching.

    Overlaps SSD -> Pinned RAM reads (Stage 1) with Pinned RAM -> VRAM DMA (Stage 2) and GPU compute
    (Stage 3). Before overwriting a staging slot, the background I/O thread waits on the CUDA event
    marking completion of the previous H2D DMA from that slot.
    """

    def __init__(
        self,
        read_into_slot_fn: Callable[[int, Dict[str, torch.Tensor]], Dict[str, Any]],
        num_slots: int = 2,
        pin_memory: bool = True,
    ) -> None:
        if num_slots < 1:
            raise ValueError("num_slots must be >= 1")
        self._read_into_slot_fn = read_into_slot_fn
        self.num_slots = int(num_slots)
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
        self._slot_buffers: List[Dict[str, torch.Tensor]] = [{} for _ in range(self.num_slots)]
        self._slot_h2d_events: List[Optional[Any]] = [None for _ in range(self.num_slots)]
        self._pending: Dict[int, Future] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stoikov-ssd-pread")
        self._closed = False

    def alloc_u8(self, slot_buffers: Dict[str, torch.Tensor], buf_key: str, nbytes: int) -> torch.Tensor:
        """Returns a reusable pinned `uint8` buffer of at least `nbytes` bytes from `slot_buffers`."""
        buf = slot_buffers.get(buf_key)
        if buf is None or buf.numel() < nbytes:
            buf = torch.empty(max(1, int(nbytes)), dtype=torch.uint8, pin_memory=self.pin_memory)
            slot_buffers[buf_key] = buf
        return buf

    def _run_read(self, slot: int, layer_idx: int) -> Dict[str, Any]:
        prev_ev = self._slot_h2d_events[slot]
        if prev_ev is not None:
            prev_ev.synchronize()
            self._slot_h2d_events[slot] = None
        return self._read_into_slot_fn(layer_idx, self._slot_buffers[slot])

    def prefetch_async(self, layer_idx: int) -> None:
        """Schedules an asynchronous SSD `pread` of `layer_idx` into `slot = layer_idx % num_slots`."""
        if self._closed or layer_idx in self._pending:
            return
        slot = layer_idx % self.num_slots
        self._pending[layer_idx] = self._executor.submit(self._run_read, slot, layer_idx)

    def take(self, layer_idx: int) -> Dict[str, Any]:
        """Waits for `layer_idx`'s staged pack (submitting synchronously if not yet prefetched)."""
        fut = self._pending.pop(layer_idx, None)
        if fut is not None:
            return fut.result()
        slot = layer_idx % self.num_slots
        return self._run_read(slot, layer_idx)

    def mark_h2d_enqueued(self, layer_idx: int, event: Any) -> None:
        """Records the CUDA H2D completion event for `layer_idx`'s staging slot."""
        slot = layer_idx % self.num_slots
        self._slot_h2d_events[slot] = event

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fut in list(self._pending.values()):
            fut.cancel()
        self._pending.clear()
        self._executor.shutdown(wait=True)
        self._slot_buffers.clear()
        self._slot_h2d_events.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _FastNF4Linear(nn.Module):
    """Zero-overhead NF4 linear wrapper backed by pre-parsed QuantState."""

    def __init__(self, qweight: torch.Tensor, quant_state: Any) -> None:
        super().__init__()
        self.qweight = qweight
        self.quant_state = quant_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return bnb.matmul_4bit(x, self.qweight.t(), bias=None, quant_state=self.quant_state)


_NORM_KEYS = (
    ("input_layernorm", "input_layernorm.weight"),
    ("post_attention_layernorm", "post_attention_layernorm.weight"),
    ("pre_feedforward_layernorm", "pre_feedforward_layernorm.weight"),
    ("post_feedforward_layernorm", "post_feedforward_layernorm.weight"),
)
_ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP_PROJS = ("gate_proj", "up_proj", "down_proj")
_QS_SUFFIXES = (
    "absmax",
    "nested_absmax",
    "nested_quant_map",
    "quant_map",
    "quant_state.bitsandbytes__nf4",
)


class DoubleBufferedGemma3Streamer:
    """
    High-throughput 3-stage async NF4 layer streamer for Gemma-3-27B-IT on 8 GB VRAM GPUs:
    - Tier 1 (GPU Resident): `gpu_resident_layers` pinned in VRAM
    - Tier 2 (Pinned Host RAM): `cpu_pinned_layers` pinned in page-locked Host RAM
    - Tier 3 (Zero-mmap SSD `pread`): Remaining layers streamed via background `pread` into a
      reusable 2-slot pinned Host RAM staging ring (`POSIX_FADV_DONTNEED` page-cache hygiene)
    """

    def __init__(
        self,
        snap_dir: str,
        device: str = "cuda",
        gpu_resident_layers: int = 10,
        cpu_pinned_layers: int = 16,
        *,
        staging_slots: int = 2,
        drop_page_cache: bool = True,
    ) -> None:
        self.snap_dir = Path(snap_dir)
        self.device = torch.device(device)
        full_cfg = AutoConfig.from_pretrained(str(self.snap_dir))
        self.text_config = full_cfg.text_config
        self.text_config._attn_implementation = "sdpa"
        self.config = self.text_config
        self.num_layers = int(self.text_config.num_hidden_layers)

        idx = json.loads((self.snap_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: Dict[str, str] = idx["weight_map"]
        self._reader = SafetensorsPreadReader(
            self.snap_dir,
            self.weight_map,
            drop_page_cache=drop_page_cache,
        )

        # Embeddings (tied with lm_head) + final norm on GPU
        emb_w = self._reader.read_tensor(
            "language_model.model.embed_tokens.weight", drop_page_cache=True
        ).to(self.device, dtype=torch.bfloat16)
        self.embed_tokens = nn.Embedding.from_pretrained(emb_w, freeze=True)
        self.embed_scale = float(self.text_config.hidden_size ** 0.5)

        self.norm = Gemma3RMSNorm(self.text_config.hidden_size, eps=self.text_config.rms_norm_eps).to(
            self.device, dtype=torch.bfloat16
        )
        self.norm.weight.data.copy_(
            self._reader.read_tensor("language_model.model.norm.weight", drop_page_cache=True).to(
                self.device, dtype=torch.bfloat16
            )
        )
        self.rotary_emb = Gemma3RotaryEmbedding(config=self.text_config, device=self.device)

        # Tier 1: GPU-resident layers (zero transfer!)
        self.gpu_resident_count = max(0, min(self.num_layers, int(gpu_resident_layers)))
        self._gpu_layers: Dict[int, Gemma3DecoderLayer] = {}
        # Tier 2: Pinned Host RAM raw tensor packs for async PCIe DMA
        self.cpu_pinned_count = max(0, min(self.num_layers - self.gpu_resident_count, int(cpu_pinned_layers)))
        self._pinned_packs: Dict[int, Dict[str, Any]] = {}
        self.ssd_streamed_count = max(0, self.num_layers - self.gpu_resident_count - self.cpu_pinned_count)
        self._first_ssd_layer = self.gpu_resident_count + self.cpu_pinned_count

        # Dedicated async transfer stream + 2 reusable GPU ping-pong layer shells
        self._copy_stream = torch.cuda.Stream(device=self.device)
        self._ready_events = [torch.cuda.Event(), torch.cuda.Event()]
        self._h2d_staging_events = [torch.cuda.Event() for _ in range(max(1, int(staging_slots)))]
        self._shells: List[Gemma3DecoderLayer] = []
        for s_idx in range(2):
            with torch.device("meta"):
                sh = Gemma3DecoderLayer(self.text_config, layer_idx=s_idx)
            sh.eval()
            self._shells.append(sh)

        # Tier 3: Reusable pinned Host RAM staging ring + background SSD pread worker
        self._staging_ring: Optional[PinnedStagingRing] = (
            PinnedStagingRing(
                read_into_slot_fn=self._read_layer_pack_into_staging,
                num_slots=max(1, int(staging_slots)),
                pin_memory=True,
            )
            if self.ssd_streamed_count > 0
            else None
        )

        # Populate Tier 1 (GPU) and Tier 2 (Pinned RAM) via zero-mmap pread
        for l_idx in range(self.num_layers):
            if l_idx < self.gpu_resident_count:
                self._gpu_layers[l_idx] = self._load_layer_direct(l_idx)
            elif l_idx < self._first_ssd_layer:
                self._pinned_packs[l_idx] = self._read_layer_pack_cpu(l_idx, pin=True)

    def _read_layer_pack_cpu(self, layer_idx: int, pin: bool = False) -> Dict[str, Any]:
        p = f"language_model.model.layers.{layer_idx}"
        pack: Dict[str, Any] = {"norms": {}, "projs": {}}
        for attr, suf in _NORM_KEYS:
            t = self._reader.read_tensor(f"{p}.{suf}", pin_memory=False).to(dtype=torch.bfloat16)
            pack["norms"][attr] = t.pin_memory() if (pin and torch.cuda.is_available()) else t
        for attr, suf in (("q_norm", "self_attn.q_norm.weight"), ("k_norm", "self_attn.k_norm.weight")):
            t = self._reader.read_tensor(f"{p}.{suf}", pin_memory=False).to(dtype=torch.bfloat16)
            pack["norms"][attr] = t.pin_memory() if (pin and torch.cuda.is_available()) else t

        for group, projs in (("self_attn", _ATTN_PROJS), ("mlp", _MLP_PROJS)):
            for proj in projs:
                pref = f"{p}.{group}.{proj}"
                qw = self._reader.read_tensor(f"{pref}.weight", pin_memory=pin)
                qs_dict: Dict[str, Any] = {}
                for suf in _QS_SUFFIXES:
                    fk = f"{pref}.weight.{suf}"
                    if fk in self.weight_map:
                        should_pin = pin and suf != "quant_state.bitsandbytes__nf4"
                        qs_dict[suf] = self._reader.read_tensor(fk, pin_memory=should_pin)
                pack["projs"][f"{group}.{proj}"] = (qw, qs_dict)
        return pack

    def _read_layer_pack_into_staging(
        self,
        layer_idx: int,
        slot_buffers: Dict[str, torch.Tensor],
    ) -> Dict[str, Any]:
        """Reads a Tier-3 SSD layer via `pread` directly into reusable pinned Host RAM buffers."""
        assert self._staging_ring is not None
        p = f"language_model.model.layers.{layer_idx}"
        pack: Dict[str, Any] = {"norms": {}, "projs": {}}

        def _read_staged_tensor(key: str, buf_key: str, *, cast_bf16: bool = False) -> torch.Tensor:
            _, _, nbytes, _, dtype, _ = self._reader.tensor_meta(key)
            dst_u8 = self._staging_ring.alloc_u8(slot_buffers, buf_key, nbytes)
            t = self._reader.read_tensor_into(key, dst_u8)
            if cast_bf16 and dtype != torch.bfloat16:
                bf16_key = f"{buf_key}.bf16"
                bf16_nbytes = t.numel() * 2
                bf16_u8 = self._staging_ring.alloc_u8(slot_buffers, bf16_key, bf16_nbytes)
                out = bf16_u8[:bf16_nbytes].view(torch.bfloat16).view(t.shape)
                out.copy_(t)
                return out
            return t

        for attr, suf in _NORM_KEYS:
            pack["norms"][attr] = _read_staged_tensor(f"{p}.{suf}", f"norms.{attr}", cast_bf16=True)
        for attr, suf in (("q_norm", "self_attn.q_norm.weight"), ("k_norm", "self_attn.k_norm.weight")):
            pack["norms"][attr] = _read_staged_tensor(f"{p}.{suf}", f"norms.{attr}", cast_bf16=True)

        for group, projs in (("self_attn", _ATTN_PROJS), ("mlp", _MLP_PROJS)):
            for proj in projs:
                pref = f"{p}.{group}.{proj}"
                slot_pref = f"projs.{group}.{proj}"
                qw = _read_staged_tensor(f"{pref}.weight", f"{slot_pref}.weight")
                qs_dict: Dict[str, Any] = {}
                for suf in _QS_SUFFIXES:
                    fk = f"{pref}.weight.{suf}"
                    if fk in self.weight_map:
                        if suf == "quant_state.bitsandbytes__nf4":
                            qs_dict[suf] = self._reader.read_tensor(fk, pin_memory=False)
                        else:
                            qs_dict[suf] = _read_staged_tensor(fk, f"{slot_pref}.{suf}")
                pack["projs"][f"{group}.{proj}"] = (qw, qs_dict)
        return pack

    def _populate_shell(self, shell: Gemma3DecoderLayer, layer_idx: int, pack: Dict[str, Any]) -> None:
        shell.self_attn.layer_idx = layer_idx
        is_sliding = self.text_config.layer_types[layer_idx] == "sliding_attention"
        shell.attention_type = "sliding_attention" if is_sliding else "full_attention"
        shell.self_attn.is_sliding = is_sliding

        norms = pack["norms"]
        for attr, _ in _NORM_KEYS:
            getattr(shell, attr).weight = nn.Parameter(
                norms[attr].to(self.device, non_blocking=True), requires_grad=False
            )
        shell.self_attn.q_norm.weight = nn.Parameter(
            norms["q_norm"].to(self.device, non_blocking=True), requires_grad=False
        )
        shell.self_attn.k_norm.weight = nn.Parameter(
            norms["k_norm"].to(self.device, non_blocking=True), requires_grad=False
        )
        for group, projs in (("self_attn", _ATTN_PROJS), ("mlp", _MLP_PROJS)):
            submod = getattr(shell, group)
            for proj in projs:
                qw_cpu, qs_cpu = pack["projs"][f"{group}.{proj}"]
                qw_gpu = qw_cpu.to(self.device, non_blocking=True)
                qstate = bnb.functional.QuantState.from_dict(qs_cpu, device=self.device)
                qstate.dtype = torch.bfloat16
                setattr(submod, proj, _FastNF4Linear(qw_gpu, qstate))

    def _load_layer_direct(self, layer_idx: int) -> Gemma3DecoderLayer:
        with torch.device("meta"):
            layer = Gemma3DecoderLayer(self.text_config, layer_idx=layer_idx)
        pack = self._read_layer_pack_cpu(layer_idx, pin=False)
        self._populate_shell(layer, layer_idx, pack)
        layer.eval()
        return layer

    def _enqueue_prefetch(self, slot: int, layer_idx: int) -> None:
        pack = self._pinned_packs.get(layer_idx)
        from_staging = pack is None
        if from_staging:
            assert self._staging_ring is not None
            pack = self._staging_ring.take(layer_idx)

        with torch.cuda.stream(self._copy_stream):
            self._populate_shell(self._shells[slot], layer_idx, pack)
            self._ready_events[slot].record(self._copy_stream)
            if from_staging and self._staging_ring is not None:
                st_slot = layer_idx % self._staging_ring.num_slots
                h2d_ev = self._h2d_staging_events[st_slot]
                h2d_ev.record(self._copy_stream)
                self._staging_ring.mark_h2d_enqueued(layer_idx, h2d_ev)

        # Immediately overlap Stage-1 SSD pread of the next Tier-3 layer into the other staging slot
        if from_staging and self._staging_ring is not None and (layer_idx + 1) < self.num_layers:
            self._staging_ring.prefetch_async(layer_idx + 1)

    @torch.no_grad()
    def forward_pass(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        past_len = past_key_values.get_seq_length()
        cache_position = torch.arange(past_len, past_len + seq_len, device=self.device, dtype=torch.long)
        position_ids = cache_position.unsqueeze(0).expand(bsz, -1)

        hidden = self.embed_tokens(input_ids) * self.embed_scale
        pos_emb_global = self.rotary_emb(hidden, position_ids, layer_type="full_attention")
        pos_emb_local = self.rotary_emb(hidden, position_ids, layer_type="sliding_attention")

        # Stage 1: Kick off async SSD pread for the first Tier-3 layer while Tier-1/Tier-2 run!
        if self._staging_ring is not None and self._first_ssd_layer < self.num_layers:
            self._staging_ring.prefetch_async(self._first_ssd_layer)

        # Stage 2: Kick off async H2D prefetch of the first streamed layer while Tier-1 computes!
        first_stream_l = self.gpu_resident_count
        if first_stream_l < self.num_layers:
            self._enqueue_prefetch(first_stream_l % 2, first_stream_l)

        # 1. Run GPU-resident layers (Tier 1: zero PCIe/SSD transfer)
        for l_idx in range(self.gpu_resident_count):
            layer = self._gpu_layers[l_idx]
            is_sliding = self.text_config.layer_types[l_idx] == "sliding_attention"
            pos_emb = pos_emb_local if is_sliding else pos_emb_global
            out = layer(
                hidden,
                position_embeddings=pos_emb,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                cache_position=cache_position,
            )
            hidden = out[0] if isinstance(out, tuple) else out

        # 2. 3-stage overlapped pipeline for Tier-2 (Pinned RAM) and Tier-3 (SSD -> Staging -> VRAM)
        cur_stream = torch.cuda.current_stream(self.device)
        for l_idx in range(first_stream_l, self.num_layers):
            slot = l_idx % 2
            cur_stream.wait_event(self._ready_events[slot])
            # Immediately start H2D prefetch of l_idx + 1 into the other ping-pong shell
            # (and Stage-1 SSD pread of l_idx + 2 into the other pinned staging slot)
            if l_idx + 1 < self.num_layers:
                self._enqueue_prefetch((l_idx + 1) % 2, l_idx + 1)

            layer = self._shells[slot]
            is_sliding = self.text_config.layer_types[l_idx] == "sliding_attention"
            pos_emb = pos_emb_local if is_sliding else pos_emb_global
            out = layer(
                hidden,
                position_embeddings=pos_emb,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                cache_position=cache_position,
            )
            hidden = out[0] if isinstance(out, tuple) else out

        hidden = self.norm(hidden)
        last_hidden = hidden[:, -1:, :]
        return F.linear(last_hidden, self.embed_tokens.weight)

    @torch.no_grad()
    def benchmark_batched(
        self,
        input_ids: torch.Tensor,
        gen_steps: int = 8,
        max_seq_len: int = 512,
    ) -> Dict[str, Any]:
        """Runs batched prefill + decode with static GPU KV arena and returns exact metrics."""
        bsz, prompt_len = input_ids.shape
        arena = StoikovStaticArenaCache(
            num_layers=self.num_layers,
            batch_size=bsz,
            num_kv_heads=int(self.text_config.num_key_value_heads),
            head_dim=int(self.text_config.head_dim),
            max_seq_len=max_seq_len,
            dtype=torch.bfloat16,
            device=self.device,
        )
        input_ids = input_ids.to(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        logits = self.forward_pass(input_ids, arena)
        cur = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        for _ in range(gen_steps):
            logits = self.forward_pass(cur, arena)
            cur = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(self.device)
        decode_ms = (time.perf_counter() - t1) * 1000.0

        total_decode_toks = bsz * gen_steps
        decode_tok_s = total_decode_toks / max(1e-6, decode_ms / 1000.0)
        prefill_tok_s = (bsz * prompt_len) / max(1e-6, prefill_ms / 1000.0)
        peak_vram = torch.cuda.max_memory_allocated(self.device) / (1024**3)
        return {
            "batch_size": bsz,
            "prompt_len": prompt_len,
            "gen_steps": gen_steps,
            "prefill_ms": round(prefill_ms, 1),
            "prefill_tok_s": round(prefill_tok_s, 1),
            "decode_ms": round(decode_ms, 1),
            "step_ms": round(decode_ms / max(1, gen_steps), 1),
            "decode_tok_s": round(decode_tok_s, 3),
            "peak_vram_gib": round(peak_vram, 2),
            "gpu_resident_layers": self.gpu_resident_count,
            "cpu_pinned_layers": self.cpu_pinned_count,
            "ssd_streamed_layers": self.ssd_streamed_count,
        }

    def close(self) -> None:
        if self._staging_ring is not None:
            self._staging_ring.close()
        self._reader.close()

    def __enter__(self) -> "DoubleBufferedGemma3Streamer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
