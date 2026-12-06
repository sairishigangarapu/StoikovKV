"""
Prefix-Aware L7 Cluster Router (`src/stoikov_kv/cluster_router.py`).

Routes inference requests across a pool of GPU worker nodes using:
  1. BLAKE2b prefix hashing (sticky routing so multi-turn conversations and shared
     system prompts hit the GPU node already holding hot KV in HBM).
  2. Automatic VRAM pressure shedding (bypasses sticky affinity when the owning node
     exceeds `vram_shed_watermark` or `max_queue_depth`).
  3. Heartbeat health-checking & instant failover to the least-loaded healthy worker
     (consistent rendezvous tie-breaking).
  4. Optional disaggregated role filtering (`role="prefill" | "decode" | "both"`).
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Union


@dataclass
class WorkerNode:
    node_id: str
    url: str
    role: str = "both"  # "both" | "prefill" | "decode"
    vram_util: float = 0.0
    queue_depth: int = 0
    healthy: bool = True
    last_heartbeat_ts: float = 0.0
    gpu_name: str = ""
    active_prefixes: int = 0


@dataclass
class RouteDecision:
    node_id: str
    url: str
    prefix_hash: str
    cache_affinity_hit: bool
    reason: str
    vram_util: float
    queue_depth: int


def compute_prefix_hash(prefix: Union[str, Sequence[int]], max_chars: int = 2048) -> str:
    """Computes a deterministic 96-bit BLAKE2b prefix hash from text or token IDs."""
    if isinstance(prefix, str):
        raw = prefix[:max_chars].encode("utf-8", errors="ignore")
    else:
        raw = ",".join(str(int(t)) for t in list(prefix)[:1024]).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=12).hexdigest()


class PrefixAwareClusterRouter:
    """Thread-safe prefix-sticky, VRAM-aware L7 router for multi-node StoikovKV clusters."""

    def __init__(
        self,
        vram_shed_watermark: float = 0.90,
        max_queue_depth: int = 32,
        heartbeat_ttl_s: float = 30.0,
        max_prefix_entries: int = 4096,
        prefix_ttl_s: float = 1800.0,
    ) -> None:
        self.vram_shed_watermark = float(vram_shed_watermark)
        self.max_queue_depth = max(1, int(max_queue_depth))
        self.heartbeat_ttl_s = float(heartbeat_ttl_s)
        self.max_prefix_entries = max(16, int(max_prefix_entries))
        self.prefix_ttl_s = float(prefix_ttl_s)

        self._lock = threading.Lock()
        self._nodes: Dict[str, WorkerNode] = {}
        # prefix_hash -> (node_id, recorded_ts)
        self._prefix_table: "OrderedDict[str, tuple[str, float]]" = OrderedDict()
        self._stats: Dict[str, int] = {
            "total_routes": 0,
            "sticky_hits": 0,
            "vram_shed_reroutes": 0,
            "failover_reroutes": 0,
            "cold_misses": 0,
        }

    def register_node(
        self,
        node_id: str,
        url: str,
        role: str = "both",
        gpu_name: str = "",
        vram_util: float = 0.0,
        queue_depth: int = 0,
    ) -> WorkerNode:
        role_norm = str(role or "both").strip().lower()
        if role_norm not in ("both", "prefill", "decode"):
            raise ValueError(f"Unsupported worker role: {role!r}")
        now = time.time()
        with self._lock:
            node = WorkerNode(
                node_id=str(node_id),
                url=str(url).rstrip("/"),
                role=role_norm,
                vram_util=max(0.0, min(1.0, float(vram_util))),
                queue_depth=max(0, int(queue_depth)),
                healthy=True,
                last_heartbeat_ts=now,
                gpu_name=str(gpu_name),
            )
            self._nodes[node.node_id] = node
            return node

    def heartbeat(
        self,
        node_id: str,
        vram_util: float,
        queue_depth: int = 0,
        healthy: bool = True,
    ) -> WorkerNode:
        now = time.time()
        with self._lock:
            if node_id not in self._nodes:
                raise KeyError(f"Unknown worker node_id: {node_id!r}")
            node = self._nodes[node_id]
            node.vram_util = max(0.0, min(1.0, float(vram_util)))
            node.queue_depth = max(0, int(queue_depth))
            node.healthy = bool(healthy)
            node.last_heartbeat_ts = now
            return node

    def _is_eligible(self, node: WorkerNode, role: str, now: float) -> bool:
        if not node.healthy:
            return False
        if (now - node.last_heartbeat_ts) > self.heartbeat_ttl_s:
            return False
        if role != "both" and node.role not in (role, "both"):
            return False
        return True

    def _is_under_pressure(self, node: WorkerNode) -> bool:
        return node.vram_util >= self.vram_shed_watermark or node.queue_depth >= self.max_queue_depth

    @staticmethod
    def _rendezvous_tiebreak(prefix_hash: str, node_id: str) -> int:
        return int.from_bytes(
            hashlib.blake2b(f"{prefix_hash}:{node_id}".encode("utf-8"), digest_size=8).digest(),
            "little",
        )

    def _load_score(self, node: WorkerNode, prefix_hash: str) -> tuple[float, int]:
        q_ratio = min(1.0, float(node.queue_depth) / float(self.max_queue_depth))
        score = 0.65 * float(node.vram_util) + 0.35 * q_ratio
        # Quantize load score to 5% buckets so near-equal nodes use consistent rendezvous hashing
        bucket = round(score, 2)
        return (bucket, self._rendezvous_tiebreak(prefix_hash, node.node_id))

    def _record_affinity(self, prefix_hash: str, node_id: str, now: float) -> None:
        self._prefix_table[prefix_hash] = (node_id, now)
        self._prefix_table.move_to_end(prefix_hash)
        while len(self._prefix_table) > self.max_prefix_entries:
            self._prefix_table.popitem(last=False)

    def route(
        self,
        prefix: Union[str, Sequence[int]],
        role: str = "both",
    ) -> RouteDecision:
        now = time.time()
        phash = compute_prefix_hash(prefix)
        role_norm = str(role or "both").strip().lower()

        with self._lock:
            self._stats["total_routes"] += 1
            eligible = [n for n in self._nodes.values() if self._is_eligible(n, role_norm, now)]
            if not eligible:
                raise RuntimeError(f"No healthy GPU worker nodes available for role={role_norm!r}")

            reason = "cold_least_loaded"
            entry = self._prefix_table.get(phash)
            if entry is not None:
                owner_id, ts = entry
                if (now - ts) <= self.prefix_ttl_s and owner_id in self._nodes:
                    owner = self._nodes[owner_id]
                    if self._is_eligible(owner, role_norm, now):
                        if not self._is_under_pressure(owner):
                            self._prefix_table.move_to_end(phash)
                            self._stats["sticky_hits"] += 1
                            return RouteDecision(
                                node_id=owner.node_id,
                                url=owner.url,
                                prefix_hash=phash,
                                cache_affinity_hit=True,
                                reason="sticky_prefix_hit",
                                vram_util=owner.vram_util,
                                queue_depth=owner.queue_depth,
                            )
                        reason = "vram_pressure_shed"
                        self._stats["vram_shed_reroutes"] += 1
                    else:
                        reason = "unhealthy_owner_failover"
                        self._stats["failover_reroutes"] += 1
                else:
                    self._prefix_table.pop(phash, None)
                    self._stats["cold_misses"] += 1
            else:
                self._stats["cold_misses"] += 1

            # Prefer nodes below VRAM/queue watermark; fall back to all eligible if all saturated
            under_cap = [n for n in eligible if not self._is_under_pressure(n)]
            candidates = under_cap if under_cap else eligible
            chosen = min(candidates, key=lambda n: self._load_score(n, phash))
            self._record_affinity(phash, chosen.node_id, now)
            return RouteDecision(
                node_id=chosen.node_id,
                url=chosen.url,
                prefix_hash=phash,
                cache_affinity_hit=False,
                reason=reason,
                vram_util=chosen.vram_util,
                queue_depth=chosen.queue_depth,
            )

    def topology(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            counts: Dict[str, int] = {}
            for _, (nid, ts) in self._prefix_table.items():
                if (now - ts) <= self.prefix_ttl_s:
                    counts[nid] = counts.get(nid, 0) + 1
            nodes_out: List[Dict[str, Any]] = []
            for n in self._nodes.values():
                d = asdict(n)
                d["active_prefixes"] = counts.get(n.node_id, 0)
                d["alive"] = self._is_eligible(n, "both", now)
                nodes_out.append(d)
            total = max(1, self._stats["total_routes"])
            return {
                "nodes": nodes_out,
                "prefix_table_size": len(self._prefix_table),
                "stats": dict(self._stats),
                "sticky_hit_rate": round(self._stats["sticky_hits"] / total, 4),
            }


__all__ = [
    "WorkerNode",
    "RouteDecision",
    "compute_prefix_hash",
    "PrefixAwareClusterRouter",
]
