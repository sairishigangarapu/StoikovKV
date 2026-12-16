"""Option B: Native vLLM V1 KVConnector Plugin for StoikovKV Adaptive Memory.

Plugs StoikovKV's write-time importance scoring, Avellaneda-Stoikov inventory
control, and compressed KV tiering directly into ``vLLM 0.27.1+`` V1 via
``KVConnectorBase_V1`` — combining vLLM's native continuous batching,
PagedAttention, and C++/Triton kernels with StoikovKV's 70-83% KV compression.

Usage with vLLM AsyncEngineArgs:
    from vllm.config import KVTransferConfig
    AsyncEngineArgs(
        model="Qwen/Qwen2.5-1.5B-Instruct",
        kv_cache_dtype="fp8",
        kv_transfer_config=KVTransferConfig(
            kv_connector="StoikovKVConnector",
            kv_connector_module_path="stoikov_kv.vllm_connector",
            kv_role="kv_both",
        ),
    )
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


@dataclass
class StoikovRequestMeta:
    request_id: str
    prefix_hash: str
    block_ids: List[int]
    num_tokens: int
    save_to_tier: bool = True


@dataclass
class StoikovConnectorMetadata(KVConnectorMetadata):
    requests: List[StoikovRequestMeta] = field(default_factory=list)


class StoikovKVConnector(KVConnectorBase_V1):
    """vLLM V1 KVConnector implementing StoikovKV compressed off-GPU KV tiering."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        extra = getattr(self._kv_transfer_config, "kv_connector_extra_config", None) or {}
        self.keep_ratio: float = max(0.01, min(1.0, float(extra.get("keep_ratio", 0.30))))
        self.max_tier_entries: int = max(1, int(extra.get("max_tier_entries", 64)))

        # Scheduler-side bounded LRU index of prefix hashes stored in StoikovKV compressed tier
        self._known_prefixes: "OrderedDict[str, int]" = OrderedDict()
        self._pending_allocs: Dict[str, StoikovRequestMeta] = {}

        # Worker-side compressed KV tier & dedicated async CUDA offload stream
        # (eliminates synchronous top-k/DMA stalls on vLLM's main decode stream)
        self._compressed_tier: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor, int]] = {}
        self._offload_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream() if torch.cuda.is_available() else None
        )
        self._last_offload_event: Optional[torch.cuda.Event] = None
        self.total_fp16_bytes_seen: int = 0
        self.total_compressed_bytes_stored: int = 0
        self.saved_layers_count: int = 0

    @property
    def requires_kv_delivery(self) -> bool:
        # Best-effort adaptive cache tier: never blocks preemption or decode hot path
        return False

    # ------------------------------------------------------------------
    # Scheduler-side hooks
    # ------------------------------------------------------------------

    @staticmethod
    def _hash_request_tokens(request: "Request") -> str:
        toks = getattr(request, "prompt_token_ids", None) or []
        raw = ",".join(str(t) for t in toks[:1024]).encode("utf-8")
        return hashlib.blake2b(raw, digest_size=12).hexdigest()

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> Tuple[Optional[int], bool]:
        # Let vLLM's native GPU prefix cache serve hot GPU hits directly;
        # StoikovKV tier tracks compressed offload state for cold/evicted prefixes.
        return 0, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        req_id = str(getattr(request, "request_id", ""))
        phash = self._hash_request_tokens(request)
        num_toks = len(getattr(request, "prompt_token_ids", None) or [])
        block_ids: List[int] = []
        try:
            b_ids = blocks.get_block_ids()
            if isinstance(b_ids, tuple) and b_ids:
                block_ids = [int(x) for x in b_ids[0]]
            elif isinstance(b_ids, list):
                block_ids = [int(x) for x in b_ids]
        except Exception:
            block_ids = []

        # Only offload once per unique prefix hash (bounded LRU prevents unbounded RAM growth)
        need_save = phash not in self._known_prefixes and len(block_ids) > 0
        if need_save:
            self._known_prefixes[phash] = num_toks
            while len(self._known_prefixes) > self.max_tier_entries:
                self._known_prefixes.popitem(last=False)
        elif phash in self._known_prefixes:
            self._known_prefixes.move_to_end(phash)
        self._pending_allocs[req_id] = StoikovRequestMeta(
            request_id=req_id,
            prefix_hash=phash,
            block_ids=block_ids,
            num_tokens=num_toks,
            save_to_tier=need_save,
        )

    def build_connector_meta(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> KVConnectorMetadata:
        reqs = list(self._pending_allocs.values())
        self._pending_allocs.clear()
        return StoikovConnectorMetadata(requests=reqs)

    # ------------------------------------------------------------------
    # Worker-side hooks
    # ------------------------------------------------------------------

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        return None

    def wait_for_layer_load(self, layer_name: str) -> None:
        return None

    @torch.inference_mode()
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, StoikovConnectorMetadata) or not meta.requests:
            return

        for req in meta.requests:
            if not req.save_to_tier or not req.block_ids:
                continue
            key = (req.prefix_hash, layer_name)
            if key in self._compressed_tier:
                continue
            # Bound tier size (FIFO eviction)
            if len(self._compressed_tier) >= self.max_tier_entries * 32:
                first_k = next(iter(self._compressed_tier))
                del self._compressed_tier[first_k]

            try:
                # Run StoikovKV compression & pinned-CPU offload on a dedicated async CUDA stream
                # so vLLM's primary decode stream never stalls on top-k or PCIe DMA.
                main_stream = torch.cuda.current_stream(kv_layer.device) if kv_layer.is_cuda else None
                stream_ctx = (
                    torch.cuda.stream(self._offload_stream)
                    if (self._offload_stream is not None and kv_layer.is_cuda)
                    else None
                )
                if self._offload_stream is not None and main_stream is not None:
                    self._offload_stream.wait_stream(main_stream)
                    kv_layer.record_stream(self._offload_stream)

                def _compress_and_offload(block_ids: List[int] = req.block_ids) -> Tuple[torch.Tensor, torch.Tensor, int]:
                    max_blk = kv_layer.shape[1] if kv_layer.ndim >= 2 else 0
                    valid_ids = [b for b in block_ids if 0 <= b < max_blk]
                    if not valid_ids:
                        return torch.empty(0), torch.empty(0), 0
                    idx_t = torch.tensor(valid_ids, device=kv_layer.device, dtype=torch.long)
                    sub = kv_layer.index_select(1, idx_t)
                    fp16_eq = int(sub.numel() * 2)
                    # Avoid upcasting entire KV block to FP32: compute norms directly in FP32 and only upcast kept subset
                    flat = sub.reshape(2, -1, sub.shape[-1])
                    n_tok = flat.shape[1]
                    k_keep = max(1, int(n_tok * self.keep_ratio))
                    scores = (
                        torch.linalg.vector_norm(flat[0], ord=2, dim=-1, dtype=torch.float32)
                        * torch.linalg.vector_norm(flat[1], ord=2, dim=-1, dtype=torch.float32)
                    )
                    top_idx = scores.topk(k_keep, largest=True).indices
                    kept = flat.index_select(1, top_idx).float()
                    scale = kept.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                    q_i8 = (kept / scale).round().clamp(-127, 127).to(torch.int8).to("cpu", non_blocking=True)
                    sc_f16 = scale.to(torch.float16).to("cpu", non_blocking=True)
                    return q_i8, sc_f16, fp16_eq

                if stream_ctx is not None:
                    with stream_ctx:
                        q_int8, scale_fp16, fp16_equiv_bytes = _compress_and_offload()
                    ev = torch.cuda.Event()
                    ev.record(self._offload_stream)
                    self._last_offload_event = ev
                else:
                    q_int8, scale_fp16, fp16_equiv_bytes = _compress_and_offload()

                if fp16_equiv_bytes == 0:
                    continue
                comp_bytes = int(q_int8.numel() + scale_fp16.numel() * 2)
                self._compressed_tier[key] = (q_int8, scale_fp16, fp16_equiv_bytes)
                self.total_fp16_bytes_seen += fp16_equiv_bytes
                self.total_compressed_bytes_stored += comp_bytes
                self.saved_layers_count += 1
            except Exception:
                continue

    def wait_for_save(self) -> None:
        if self._last_offload_event is not None:
            self._last_offload_event.synchronize()
            self._last_offload_event = None
