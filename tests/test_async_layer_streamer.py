from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Dict

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from stoikov_kv.async_layer_streamer import PinnedStagingRing, SafetensorsPreadReader


def _create_synthetic_shards(tmp_path: Path, num_layers: int = 4) -> Dict[str, str]:
    weight_map: Dict[str, str] = {}
    for shard_idx in range(2):
        shard_name = f"model-0000{shard_idx + 1}-of-00002.safetensors"
        tensors: Dict[str, torch.Tensor] = {}
        for l_idx in range(shard_idx, num_layers, 2):
            p = f"language_model.model.layers.{l_idx}"
            tensors[f"{p}.input_layernorm.weight"] = torch.randn(32, dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.q_proj.weight"] = torch.randint(0, 256, (64, 32), dtype=torch.uint8)
            tensors[f"{p}.self_attn.q_proj.weight.absmax"] = torch.randn(32, dtype=torch.float32)
            tensors[f"{p}.self_attn.q_proj.weight.quant_map"] = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
            qs_bytes = json.dumps({"quant_type": "nf4", "blocksize": 64, "layer": l_idx}).encode("utf-8")
            tensors[f"{p}.self_attn.q_proj.weight.quant_state.bitsandbytes__nf4"] = torch.tensor(
                list(qs_bytes), dtype=torch.uint8
            )
            tensors[f"{p}.extra_f16"] = torch.randn(16, dtype=torch.float16)
            tensors[f"{p}.extra_i64"] = torch.arange(8, dtype=torch.int64)
        save_file(tensors, str(tmp_path / shard_name))
        for k in tensors:
            weight_map[k] = shard_name
    return weight_map


def test_safetensors_pread_reader_bit_exact_parity(tmp_path: Path) -> None:
    weight_map = _create_synthetic_shards(tmp_path, num_layers=4)
    with SafetensorsPreadReader(tmp_path, weight_map, drop_page_cache=True) as reader:
        for key, shard_name in weight_map.items():
            with safe_open(str(tmp_path / shard_name), framework="pt", device="cpu") as ref_h:
                expected = ref_h.get_tensor(key)
            got = reader.read_tensor(key, pin_memory=True)
            assert got.dtype == expected.dtype
            assert got.shape == expected.shape
            assert torch.equal(got, expected)

            # Verify read_tensor_into zero-copy view into pre-allocated buffer
            _, _, nbytes, _, _, _ = reader.tensor_meta(key)
            buf = torch.empty(nbytes + 64, dtype=torch.uint8)
            got_into = reader.read_tensor_into(key, buf)
            assert got_into.data_ptr() == buf.data_ptr()
            assert torch.equal(got_into, expected)


def test_safetensors_pread_reader_rejects_symlink(tmp_path: Path) -> None:
    real_shard = tmp_path / "real.safetensors"
    save_file({"w": torch.ones(8, dtype=torch.float32)}, str(real_shard))
    link_shard = tmp_path / "link.safetensors"
    os.symlink(real_shard, link_shard)

    with pytest.raises((ValueError, OSError)):
        SafetensorsPreadReader(tmp_path, {"w": "link.safetensors"})


def test_pinned_staging_ring_buffer_reuse_and_async_overlap(tmp_path: Path) -> None:
    weight_map = _create_synthetic_shards(tmp_path, num_layers=6)
    seen_ptrs: Dict[int, int] = {}
    worker_threads = set()

    with SafetensorsPreadReader(tmp_path, weight_map, drop_page_cache=True) as reader:
        def _read_layer(layer_idx: int, slot_buffers: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            worker_threads.add(threading.get_ident())
            key = f"language_model.model.layers.{layer_idx}.self_attn.q_proj.weight"
            _, _, nbytes, _, _, _ = reader.tensor_meta(key)
            buf = ring.alloc_u8(slot_buffers, "q_proj.weight", nbytes)
            t = reader.read_tensor_into(key, buf)
            time.sleep(0.002)
            return {"q_proj": t}

        ring = PinnedStagingRing(_read_layer, num_slots=2, pin_memory=True)
        try:
            # Simulate 2 consecutive decode steps across 6 SSD layers
            for _step in range(2):
                ring.prefetch_async(0)
                for l_idx in range(6):
                    pack = ring.take(l_idx)
                    t = pack["q_proj"]
                    slot = l_idx % 2
                    if slot in seen_ptrs:
                        # Exact same pinned buffer memory reused with zero re-allocation!
                        assert t.data_ptr() == seen_ptrs[slot]
                    else:
                        seen_ptrs[slot] = t.data_ptr()

                    if torch.cuda.is_available():
                        assert t.is_pinned()
                        ev = torch.cuda.Event()
                        gpu_t = t.to("cuda", non_blocking=True)
                        ev.record()
                        ring.mark_h2d_enqueued(l_idx, ev)
                        ref = reader.read_tensor(
                            f"language_model.model.layers.{l_idx}.self_attn.q_proj.weight"
                        )
                        assert torch.equal(gpu_t.cpu(), ref)
                    else:
                        ref = reader.read_tensor(
                            f"language_model.model.layers.{l_idx}.self_attn.q_proj.weight"
                        )
                        assert torch.equal(t, ref)

                    if l_idx + 1 < 6:
                        ring.prefetch_async(l_idx + 1)
        finally:
            ring.close()

    assert len(seen_ptrs) == 2
    assert seen_ptrs[0] != seen_ptrs[1]
    assert threading.get_ident() not in worker_threads
