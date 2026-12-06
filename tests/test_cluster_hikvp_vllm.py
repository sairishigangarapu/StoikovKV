"""
Cluster Serving, Adaptive HiKVP Auto-Spill, Shared Cold Tier & vLLM Connector Verification.

Validates:
  1. Adaptive HiKVP Watermark Auto-Spill (`hikvp_mode="auto" | "on" | "off"`) on both
     sequence-length threshold and VRAM watermark triggers (zero overhead below watermark).
  2. `SharedColdTierStore` cross-node zero-pickle CRC32 page sharing & tamper detection.
  3. `PrefixAwareClusterRouter` + FastAPI `/api/v1/router/*` endpoints (sticky hits,
     VRAM pressure shedding, unhealthy failover, disaggregated prefill/decode role routing).
  4. `NCCLKVTransportAdapter` & `detect_best_transport_backend` transport abstraction.
  5. `StoikovKVConnector` (`stoikov_kv.vllm_connector`) scheduler + worker compression hooks.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

import server.routes.router as router_route
from stoikov_kv.cache import StoikovKVCache
from stoikov_kv.cluster_router import PrefixAwareClusterRouter, compute_prefix_hash
from stoikov_kv.hikvp import HiKVPConfig, SharedColdTierStore
from stoikov_kv.kv_transport import NCCLKVTransportAdapter, detect_best_transport_backend


def _make_artifacts(L: int = 1, H: int = 4, D: int = 64, R: int = 8, N: int = 64):
    torch.manual_seed(17)
    U_Q = torch.nn.functional.normalize(torch.randn(L, H, D, R), dim=-2).to(torch.float16)
    D_dict = torch.nn.functional.normalize(torch.randn(L, D, N), dim=-2).to(torch.float16)
    W_ridge = torch.zeros(L, N, D, dtype=torch.float16)
    for li in range(L):
        D64 = D_dict[li].double()
        W_ridge[li] = torch.linalg.solve(
            D64.T @ D64 + 0.1 * torch.eye(N, dtype=torch.float64), D64.T
        ).to(torch.float16)
    roles = torch.tensor([[0, 1, 1, 2]] * L, dtype=torch.long)
    return {
        "U_Q": U_Q,
        "D": D_dict,
        "W_ridge": W_ridge,
        "head_roles": roles,
        "head_entropy": torch.full((L, H), 0.5),
        "dict_key_frame": "post_rope",
    }


def test_hikvp_auto_mode_engages_on_seq_threshold_and_vram_watermark():
    arts = _make_artifacts()

    # 1. Mode "off": stays off even above threshold
    c_off = StoikovKVCache(artifacts=arts, n_b=16, hikvp_mode="off", hikvp_auto_seq_threshold=32)
    k = torch.randn(1, 4, 48, 64, dtype=torch.float16)
    v = torch.randn(1, 4, 48, 64, dtype=torch.float16)
    c_off.update(k, v, layer_idx=0)
    assert c_off.hikvp_store is None
    assert c_off.hikvp_telemetry() == {}

    # 2. Mode "auto" with seq threshold: off at 24 tokens, auto-engages at 48 tokens
    c_seq = StoikovKVCache(
        artifacts=arts,
        n_b=16,
        hikvp_mode="auto",
        hikvp_auto_seq_threshold=40,
        hikvp_auto_vram_probe=lambda: 0.25,
    )
    assert c_seq.hikvp_store is None
    c_seq.update(k[:, :, :24, :], v[:, :, :24, :], layer_idx=0)
    assert c_seq.hikvp_store is None
    assert c_seq.hikvp_telemetry()["hikvp_engaged"] is False

    c_seq.update(k[:, :, 24:48, :], v[:, :, 24:48, :], layer_idx=0)
    assert c_seq.hikvp_store is not None
    tel = c_seq.hikvp_telemetry()
    assert tel["hikvp_mode"] == "auto"
    assert tel["hikvp_engaged"] is True
    assert "seq_threshold" in str(tel["hikvp_trigger_reason"])

    # 3. Mode "auto" with VRAM watermark: engages even on short context when VRAM >= 0.80
    vram_state = {"util": 0.40}
    c_vram = StoikovKVCache(
        artifacts=arts,
        n_b=16,
        hikvp_mode="auto",
        hikvp_auto_seq_threshold=65536,
        hikvp_auto_vram_watermark=0.80,
        hikvp_auto_vram_probe=lambda: vram_state["util"],
    )
    c_vram.update(k[:, :, :24, :], v[:, :, :24, :], layer_idx=0)
    assert c_vram.hikvp_store is None

    vram_state["util"] = 0.86
    c_vram.update(k[:, :, 24:36, :], v[:, :, 24:36, :], layer_idx=0)
    assert c_vram.hikvp_store is not None
    assert "vram_watermark" in str(c_vram.hikvp_telemetry()["hikvp_trigger_reason"])

    # 4. Mode "on": engages immediately at init
    c_on = StoikovKVCache(artifacts=arts, n_b=16, hikvp_mode="on", hikvp_config=HiKVPConfig(page_size=16))
    assert c_on.hikvp_store is not None
    assert c_on.hikvp_telemetry()["hikvp_trigger_reason"] == "explicit_on"


def test_shared_cold_tier_cross_node_page_sharing_and_crc32_tamper_detection(tmp_path: Path):
    shared_dir = tmp_path / "cluster_nvme_of"
    writer_node = SharedColdTierStore(shared_dir)
    reader_node = SharedColdTierStore(shared_dir)

    k = torch.randn(1, 32, 64, dtype=torch.float16)
    v = torch.randn(1, 32, 64, dtype=torch.float16)
    pos = torch.arange(32, dtype=torch.int64)
    phash = compute_prefix_hash("System: You are StoikovKV cluster assistant.")

    nbytes = writer_node.put_page(phash, layer_idx=2, head_idx=1, keys=k, values=v, positions=pos, metadata={"node": "gpu-1"})
    assert nbytes > 0
    assert len(reader_node.list_keys()) == 1

    loaded = reader_node.get_page(phash, layer_idx=2, head_idx=1)
    assert loaded is not None
    k_out, v_out, pos_out, meta = loaded
    assert torch.equal(k_out, k)
    assert torch.equal(v_out, v)
    assert pos_out is not None and torch.equal(pos_out, pos)
    assert meta["node"] == "gpu-1"

    # Flip a byte on disk -> CRC32 integrity check MUST reject corruption
    page_file = next(shared_dir.glob("*.skv"))
    corrupted = bytearray(page_file.read_bytes())
    corrupted[-1] ^= 0xFF
    page_file.write_bytes(bytes(corrupted))
    with pytest.raises(ValueError, match="CRC32"):
        reader_node.get_page(phash, layer_idx=2, head_idx=1)


def test_prefix_aware_cluster_router_sticky_shedding_failover_and_rest_api():
    r = PrefixAwareClusterRouter(vram_shed_watermark=0.85, max_queue_depth=16)
    r.register_node("gpu-1", "http://10.0.0.1:8000", role="both", vram_util=0.30, queue_depth=1)
    r.register_node("gpu-2", "http://10.0.0.2:8000", role="both", vram_util=0.35, queue_depth=1)
    r.register_node("prefill-1", "http://10.0.0.3:8000", role="prefill", vram_util=0.20, queue_depth=0)

    prompt = "System prompt for financial risk analytics session #42"
    d1 = r.route(prompt, role="both")
    assert d1.cache_affinity_hit is False
    owner = d1.node_id

    # Repeat turn hits the exact same GPU node (sticky prefix affinity)
    d2 = r.route(prompt, role="both")
    assert d2.cache_affinity_hit is True
    assert d2.node_id == owner
    assert d2.reason == "sticky_prefix_hit"

    # Push owner above VRAM watermark -> automatic pressure shedding to peer
    r.heartbeat(owner, vram_util=0.92, queue_depth=2, healthy=True)
    d3 = r.route(prompt, role="both")
    assert d3.cache_affinity_hit is False
    assert d3.node_id != owner
    assert d3.reason == "vram_pressure_shed"

    # Mark new owner unhealthy -> automatic failover
    new_owner = d3.node_id
    r.heartbeat(owner, vram_util=0.30, queue_depth=0, healthy=True)
    r.heartbeat(new_owner, vram_util=0.30, queue_depth=0, healthy=False)
    d4 = r.route(prompt, role="both")
    assert d4.node_id == owner
    assert d4.reason == "unhealthy_owner_failover"

    # Disaggregated role routing selects prefill worker
    d_pre = r.route("Brand new long document prefill", role="prefill")
    assert d_pre.node_id == "prefill-1"

    # Verify FastAPI REST endpoints end-to-end
    router_route._cluster_router = PrefixAwareClusterRouter()
    app = FastAPI()
    app.include_router(router_route.router, prefix="/api/v1")
    client = TestClient(app)

    assert client.post("/api/v1/router/nodes/register", json={"node_id": "n1", "url": "http://n1:8000", "vram_util": 0.2}).status_code == 200
    assert client.post("/api/v1/router/nodes/register", json={"node_id": "n2", "url": "http://n2:8000", "vram_util": 0.4}).status_code == 200
    r1 = client.post("/api/v1/router/route", json={"prefix": "hello world"}).json()
    r2 = client.post("/api/v1/router/route", json={"prefix": "hello world"}).json()
    assert r1["node_id"] == r2["node_id"]
    assert r2["cache_affinity_hit"] is True
    topo = client.get("/api/v1/router/topology").json()
    assert len(topo["nodes"]) == 2
    assert topo["stats"]["sticky_hits"] == 1


def test_kv_transport_backend_detection_and_nccl_adapter_fallback():
    backend = detect_best_transport_backend()
    assert backend in ("tcp", "ucx", "nccl")
    adapter = NCCLKVTransportAdapter(backend="tcp")
    if not adapter.is_nccl_ready():
        with pytest.raises(RuntimeError, match="NCCL process group is not initialized"):
            adapter.send_tensors(1, {"k": torch.randn(2, 4)})
        with pytest.raises(RuntimeError, match="NCCL process group is not initialized"):
            adapter.recv_tensors(0, {"k": ((2, 4), torch.float16)}, device="cpu")


def test_vllm_stoikov_kv_connector_scheduler_and_worker_compression(monkeypatch):
    # Inject lightweight stub vllm.distributed.kv_transfer.kv_connector.v1.base so
    # StoikovKVConnector is thoroughly unit-tested on CPU CI without installing vLLM.
    vllm_mod = types.ModuleType("vllm")
    base_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.base")

    class _StubKVConnectorMetadata:
        pass

    class _StubKVConnectorRole:
        WORKER = "worker"
        SCHEDULER = "scheduler"

    class _StubKVConnectorBaseV1:
        def __init__(self, vllm_config, role, kv_cache_config):
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
            self._meta = None

        def bind_connector_metadata(self, meta):
            self._meta = meta

        def _get_connector_metadata(self):
            return self._meta

    base_mod.KVConnectorBase_V1 = _StubKVConnectorBaseV1
    base_mod.KVConnectorMetadata = _StubKVConnectorMetadata
    base_mod.KVConnectorRole = _StubKVConnectorRole

    for name in [
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
    ]:
        monkeypatch.setitem(sys.modules, name, vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.distributed.kv_transfer.kv_connector.v1.base", base_mod)
    sys.modules.pop("stoikov_kv.vllm_connector", None)

    vc = importlib.import_module("stoikov_kv.vllm_connector")
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"keep_ratio": 0.25, "max_tier_entries": 8})
    )
    conn = vc.StoikovKVConnector(vllm_cfg, _StubKVConnectorRole.WORKER, SimpleNamespace())
    assert conn.requires_kv_delivery is False

    req = SimpleNamespace(request_id="req-1", prompt_token_ids=list(range(100, 164)))
    blocks = SimpleNamespace(get_block_ids=lambda: ([0, 1, 2, 3],))
    assert conn.get_num_new_matched_tokens(req, 0) == (0, False)
    conn.update_state_after_alloc(req, blocks, num_external_tokens=0)
    meta = conn.build_connector_meta(SimpleNamespace())
    assert len(meta.requests) == 1
    assert meta.requests[0].save_to_tier is True

    # Worker saves compressed INT8 + top-k KV layer
    conn.bind_connector_metadata(meta)
    kv_layer = torch.randn(2, 8, 16, 64, dtype=torch.float16)
    conn.save_kv_layer("model.layers.0.self_attn", kv_layer, SimpleNamespace())
    assert conn.saved_layers_count == 1
    assert conn.total_fp16_bytes_seen > 0
    assert conn.total_compressed_bytes_stored < conn.total_fp16_bytes_seen
    compression_ratio = conn.total_compressed_bytes_stored / conn.total_fp16_bytes_seen
    assert compression_ratio < 0.25, f"Expected >4x compression, got ratio={compression_ratio:.3f}"
