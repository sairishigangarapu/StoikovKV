"""Zero-JVM Kafka-style Unified Control, Telemetry & OpenTelemetry Event Bus.

Architecture
------------
Hard separation between the **Data Plane** (microseconds/milliseconds) and the
**Control & Telemetry Plane** (asynchronous batched event streaming):

    [ vLLM / SGLang / TRT-LLM / StoikovKV / HF ]   (native fast path)
            |  emit_nowait() -> bounded ring buffer (NEVER blocks decode)
            v
    [ NonBlockingEventProducer ]                   (background batch flusher)
            |  EventBroker: LocalWALBroker (zero-JVM) OR RedpandaKafkaBroker
            v
    [ Topics ]  inference.requests, inference.telemetry,
                inference.kv_state, inference.policy
            +--> [ InferenceEconomicsConsumer ]    (TTFT/ITL p50/p95/p99,
            |                                       SLO Goodput, $/1M tok,
            |                                       strict AC vs BATTERY split)
            +--> [ build_otel_cluster_snapshot ]   (Multi-node OTel topology,
                                                    per-GPU VRAM/util/power,
                                                    distributed trace spans,
                                                    Prometheus exposition)
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import platform
import queue
import re
import socket
import subprocess
import tempfile
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Protocol, Tuple, runtime_checkable


# ---------------------------------------------------------------------------
# Standard Topics
# ---------------------------------------------------------------------------

TOPIC_REQUESTS = "inference.requests"
TOPIC_TELEMETRY = "inference.telemetry"
TOPIC_KV_STATE = "inference.kv_state"
TOPIC_POLICY = "inference.policy"
_VALID_TOPIC_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _escape_prom_label(val: Any) -> str:
    """Escapes Prometheus / OpenMetrics label values per exposition spec (blocks label/metric injection)."""
    s = str(val)
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


# ---------------------------------------------------------------------------
# Multi-Hardware & Multi-GPU Sidecar Probe (Off Hot Path)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUDeviceSnapshot:
    """Normalized per-accelerator snapshot across NVIDIA, AMD ROCm, Apple MPS, Intel XPU, AWS Neuron."""

    index: int
    name: str
    backend: str  # cuda | rocm | mps | xpu | neuron | cpu
    arch: str
    vram_total_mb: float
    vram_used_mb: float
    utilization_pct: float = 0.0
    temperature_c: Optional[float] = None
    power_draw_w: Optional[float] = None


@dataclass(frozen=True)
class HardwareSnapshot:
    """Normalized node + multi-GPU snapshot across all hardware backends."""

    backend: str  # cuda | rocm | mps | xpu | neuron | cpu
    device_name: str
    arch: str
    vram_total_mb: float
    vram_used_mb: float
    power_draw_w: Optional[float]
    power_state: str  # AC | BATTERY | UNKNOWN
    node_id: str = field(default_factory=lambda: os.environ.get("STOIKOV_NODE_ID") or socket.gethostname())
    host_arch: str = field(default_factory=platform.machine)
    gpus: List[Dict[str, Any]] = field(default_factory=list)
    captured_at: float = field(default_factory=time.time)


def detect_power_state() -> str:
    """Detect AC vs. BATTERY power state on Linux sysfs (returns AC on battery-less servers)."""
    power_dir = Path("/sys/class/power_supply")
    if not power_dir.exists():
        return "UNKNOWN"
    try:
        ac_online_vals: List[int] = []
        has_battery = False
        for entry in power_dir.iterdir():
            name = entry.name.upper()
            type_file = entry / "type"
            ptype = type_file.read_text(encoding="utf-8").strip().upper() if type_file.exists() else ""
            if ptype == "BATTERY" or name.startswith("BAT"):
                has_battery = True
            if ptype == "MAINS" or name.startswith(("AC", "ADP")):
                online_file = entry / "online"
                if online_file.exists():
                    val = online_file.read_text(encoding="utf-8").strip()
                    if val in ("0", "1"):
                        ac_online_vals.append(int(val))
        if ac_online_vals:
            return "AC" if any(v == 1 for v in ac_online_vals) else "BATTERY"
        if not has_battery:
            return "AC"
    except OSError:
        return "UNKNOWN"
    return "UNKNOWN"


def _probe_nvidia_smi() -> List[GPUDeviceSnapshot]:
    """Query all NVIDIA GPUs on this node via nvidia-smi (best-effort)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            timeout=1.5,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return []

    devices: List[GPUDeviceSnapshot] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            v_tot = round(float(parts[2]), 2)
            v_used = round(float(parts[3]), 2)
            util = round(float(parts[4]), 1) if parts[4] not in ("", "[N/A]", "N/A") else 0.0
            temp = round(float(parts[5]), 1) if parts[5] not in ("", "[N/A]", "N/A") else None
            p_raw = float(parts[6]) if parts[6] not in ("", "[N/A]", "N/A") else None
            power = round(p_raw, 2) if (p_raw is not None and 0.0 < p_raw < 1000.0) else None
            devices.append(
                GPUDeviceSnapshot(
                    index=idx,
                    name=name,
                    backend="cuda",
                    arch="cuda",
                    vram_total_mb=v_tot,
                    vram_used_mb=v_used,
                    utilization_pct=util,
                    temperature_c=temp,
                    power_draw_w=power,
                )
            )
        except ValueError:
            continue
    return devices


def _probe_rocm_smi() -> List[GPUDeviceSnapshot]:
    """Query AMD ROCm GPUs (e.g. MI300X, RX 7900) via rocm-smi JSON output."""
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--showtemp", "--showpower", "--json"],
            timeout=1.5,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        data = json.loads(out)
    except Exception:
        return []

    devices: List[GPUDeviceSnapshot] = []
    for idx, (card_key, info) in enumerate(sorted(data.items())):
        if not isinstance(info, dict):
            continue
        try:
            v_tot = round(float(info.get("VRAM Total Memory (B)", 0)) / (1024.0 * 1024.0), 2)
            v_used = round(float(info.get("VRAM Total Used Memory (B)", 0)) / (1024.0 * 1024.0), 2)
            util = round(float(info.get("GPU use (%)", 0.0)), 1)
            temp_val = info.get("Temperature (Sensor edge) (C)")
            temp = round(float(temp_val), 1) if temp_val is not None else None
            pwr_val = info.get("Average Graphics Package Power (W)")
            power = round(float(pwr_val), 2) if pwr_val is not None else None
            devices.append(
                GPUDeviceSnapshot(
                    index=idx,
                    name=str(info.get("Card series", card_key)),
                    backend="rocm",
                    arch=str(info.get("GFX Version", "rocm")),
                    vram_total_mb=v_tot,
                    vram_used_mb=v_used,
                    utilization_pct=util,
                    temperature_c=temp,
                    power_draw_w=power,
                )
            )
        except (ValueError, TypeError):
            continue
    return devices


def _probe_aws_neuron() -> List[GPUDeviceSnapshot]:
    """Best-effort AWS Trainium / Inferentia detection."""
    if not (os.environ.get("NEURON_RT_VISIBLE_CORES") or Path("/dev/neuron0").exists()):
        return []
    count = len(list(Path("/dev").glob("neuron*"))) or 1
    return [
        GPUDeviceSnapshot(
            index=i,
            name="AWS Neuron Core",
            backend="neuron",
            arch="neuron",
            vram_total_mb=16384.0,
            vram_used_mb=0.0,
        )
        for i in range(count)
    ]


class HardwareProbe:
    """Cached multi-hardware & multi-GPU probe that never blocks the inference hot path."""

    def __init__(self, refresh_interval_s: float = 2.0, node_id: Optional[str] = None) -> None:
        self._refresh_interval_s = max(0.25, float(refresh_interval_s))
        self._node_id = node_id or os.environ.get("STOIKOV_NODE_ID") or socket.gethostname()
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._cached: Optional[HardwareSnapshot] = None
        self._last_probe_ts: float = 0.0

    def snapshot(self, force_refresh: bool = False) -> HardwareSnapshot:
        now = time.monotonic()
        with self._lock:
            if (
                not force_refresh
                and self._cached is not None
                and (now - self._last_probe_ts) < self._refresh_interval_s
            ):
                return self._cached
        # Single-flight refresh: prevents concurrent callers from spawning parallel nvidia-smi subprocesses
        if not force_refresh and not self._refresh_lock.acquire(blocking=False):
            with self._lock:
                if self._cached is not None:
                    return self._cached
            self._refresh_lock.acquire()
        elif force_refresh:
            self._refresh_lock.acquire()
        try:
            now2 = time.monotonic()
            with self._lock:
                if (
                    not force_refresh
                    and self._cached is not None
                    and (now2 - self._last_probe_ts) < self._refresh_interval_s
                ):
                    return self._cached
            snap = self._capture(self._node_id)
            with self._lock:
                self._cached = snap
                self._last_probe_ts = time.monotonic()
            return snap
        finally:
            self._refresh_lock.release()

    @staticmethod
    def _capture(node_id: str) -> HardwareSnapshot:
        power_state = detect_power_state()
        backend = "cpu"
        device_name = platform.processor() or "cpu"
        arch = platform.machine()
        vram_total_mb = 0.0
        vram_used_mb = 0.0
        power_draw_w: Optional[float] = None
        gpu_list: List[GPUDeviceSnapshot] = []

        # 1. Try NVIDIA SMI (multi-GPU)
        nv_gpus = _probe_nvidia_smi()
        if nv_gpus:
            gpu_list = nv_gpus
            backend = "cuda"

        # 2. Enrich CUDA arch or detect ROCm / MPS / Intel XPU via PyTorch (optional)
        try:
            import torch

            if torch.cuda.is_available():
                is_rocm = bool(getattr(torch.version, "hip", None))
                backend = "rocm" if is_rocm else "cuda"
                props0 = torch.cuda.get_device_properties(0)
                arch = f"sm_{props0.major}{props0.minor}" if not is_rocm else str(getattr(props0, "gcnArchName", "rocm"))
                if gpu_list:
                    gpu_list = [
                        GPUDeviceSnapshot(
                            index=g.index,
                            name=g.name,
                            backend=backend,
                            arch=arch,
                            vram_total_mb=g.vram_total_mb,
                            vram_used_mb=g.vram_used_mb,
                            utilization_pct=g.utilization_pct,
                            temperature_c=g.temperature_c,
                            power_draw_w=g.power_draw_w,
                        )
                        for g in gpu_list
                    ]
                else:
                    for i in range(torch.cuda.device_count()):
                        p = torch.cuda.get_device_properties(i)
                        free_b, tot_b = torch.cuda.mem_get_info(i)
                        gpu_list.append(
                            GPUDeviceSnapshot(
                                index=i,
                                name=p.name,
                                backend=backend,
                                arch=arch,
                                vram_total_mb=round(tot_b / (1024.0 * 1024.0), 2),
                                vram_used_mb=round((tot_b - free_b) / (1024.0 * 1024.0), 2),
                            )
                        )
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                backend = "mps"
                arch = "apple_silicon"
                gpu_list = [
                    GPUDeviceSnapshot(
                        index=0,
                        name="Apple Silicon MPS",
                        backend="mps",
                        arch="apple_silicon",
                        vram_total_mb=0.0,
                        vram_used_mb=0.0,
                    )
                ]
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                backend = "xpu"
                arch = "intel_xpu"
                for i in range(torch.xpu.device_count()):
                    gpu_list.append(
                        GPUDeviceSnapshot(
                            index=i,
                            name=torch.xpu.get_device_name(i),
                            backend="xpu",
                            arch="intel_xpu",
                            vram_total_mb=0.0,
                            vram_used_mb=0.0,
                        )
                    )
        except Exception:
            pass

        # 3. Fallback to rocm-smi or AWS Neuron if PyTorch didn't enumerate GPUs
        if not gpu_list:
            gpu_list = _probe_rocm_smi() or _probe_aws_neuron()
            if gpu_list:
                backend = gpu_list[0].backend
                arch = gpu_list[0].arch

        if gpu_list:
            device_name = gpu_list[0].name
            vram_total_mb = round(sum(g.vram_total_mb for g in gpu_list), 2)
            vram_used_mb = round(sum(g.vram_used_mb for g in gpu_list), 2)
            pwrs = [g.power_draw_w for g in gpu_list if g.power_draw_w is not None]
            power_draw_w = round(sum(pwrs), 2) if pwrs else None

        return HardwareSnapshot(
            backend=backend,
            device_name=device_name,
            arch=arch,
            vram_total_mb=vram_total_mb,
            vram_used_mb=vram_used_mb,
            power_draw_w=power_draw_w,
            power_state=power_state,
            node_id=node_id,
            gpus=[asdict(g) for g in gpu_list],
        )


# ---------------------------------------------------------------------------
# Unified Event Record & Pluggable Broker Protocol
# ---------------------------------------------------------------------------


@dataclass
class InferenceEvent:
    """Universal event record shared across all engines, nodes & hardware."""

    topic: str
    engine: str  # e.g., vllm_fp16, vllm_fp8, sglang, stoikov_kv, hf_fp16
    model_id: str
    partition_key: str
    payload: Dict[str, Any]
    hardware: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    partition: int = 0
    offset: int = -1
    schema_version: str = "1.1"

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"), ensure_ascii=True)

    @classmethod
    def from_json_line(cls, line: str) -> "InferenceEvent":
        obj = json.loads(line)
        return cls(**obj)


@runtime_checkable
class EventBroker(Protocol):
    """Transport-agnostic broker interface (LocalWALBroker or RedpandaKafkaBroker)."""

    def append_batch(self, events: List[InferenceEvent]) -> int: ...

    def consume(
        self,
        topic: str,
        partition: Optional[int] = None,
        from_offset: int = 0,
    ) -> Iterator[InferenceEvent]: ...


# ---------------------------------------------------------------------------
# Broker 1: Zero-JVM Partitioned Append-Only WAL (Single-Node Default)
# ---------------------------------------------------------------------------


class LocalWALBroker:
    """Lightweight zero-JVM partitioned append-only log with Kafka semantics,
    automatic segment rotation + retention GC, and process-safe fcntl consumer offset locking.
    """

    def __init__(
        self,
        root_dir: str | Path,
        num_partitions: int = 4,
        max_segment_bytes: int = 16 * 1024 * 1024,
        max_segments_per_partition: int = 8,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.num_partitions = max(1, int(num_partitions))
        self.max_segment_bytes = max(512, int(max_segment_bytes))
        self.max_segments_per_partition = max(1, int(max_segments_per_partition))
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._locks: Dict[Tuple[str, int], threading.Lock] = {}
        self._meta_lock = threading.Lock()
        self._offsets: Dict[Tuple[str, int], int] = {}
        self._consumer_offsets_path = self.root_dir / "_consumer_offsets.json"
        self._consumer_offsets_lock_path = self.root_dir / "_consumer_offsets.lock"
        self._scan_existing_offsets()

    def _topic_dir(self, topic: str) -> Path:
        raw_t = str(topic or "").strip()
        if not raw_t or ".." in raw_t or not _VALID_TOPIC_RE.match(raw_t):
            raise ValueError(f"Invalid WAL topic name: {topic!r}")
        tdir = self.root_dir / raw_t
        tdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        return tdir

    def _partition_path(self, topic: str, partition: int) -> Path:
        return self._topic_dir(topic) / f"partition-{partition}.wal.jsonl"

    def _rotated_segments(self, topic: str, partition: int) -> List[Path]:
        tdir = self._topic_dir(topic)
        return sorted(tdir.glob(f"partition-{partition}.seg-*.wal.jsonl"))

    def _maybe_rotate_segment(self, topic: str, partition: int, pfile: Path) -> None:
        if not pfile.exists() or pfile.stat().st_size < self.max_segment_bytes:
            return
        segs = self._rotated_segments(topic, partition)
        next_seq = 1
        if segs:
            try:
                next_seq = int(segs[-1].name.split(".seg-")[1].split(".")[0]) + 1
            except (IndexError, ValueError):
                next_seq = len(segs) + 1
        archived = self._topic_dir(topic) / f"partition-{partition}.seg-{next_seq:06d}.wal.jsonl"
        os.replace(pfile, archived)
        # Retention GC: keep only the newest max_segments_per_partition rotated segments
        segs = self._rotated_segments(topic, partition)
        while len(segs) > self.max_segments_per_partition:
            oldest = segs.pop(0)
            try:
                oldest.unlink()
            except OSError:
                pass

    def _get_lock(self, topic: str, partition: int) -> threading.Lock:
        key = (topic, partition)
        with self._meta_lock:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    def _scan_existing_offsets(self) -> None:
        if not self.root_dir.exists():
            return
        for tdir in self.root_dir.iterdir():
            if not tdir.is_dir() or tdir.name.startswith("_"):
                continue
            part_files: Dict[int, List[Path]] = defaultdict(list)
            for pfile in sorted(tdir.glob("partition-*.wal.jsonl")):
                try:
                    pid = int(pfile.name.split("-")[1].split(".")[0])
                except (IndexError, ValueError):
                    continue
                part_files[pid].append(pfile)
            for pid, files in part_files.items():
                max_off = -1
                count = 0
                for pfile in files:
                    with pfile.open("r", encoding="utf-8") as fh:
                        for line in fh:
                            s = line.strip()
                            if not s:
                                continue
                            count += 1
                            try:
                                off = int(json.loads(s).get("offset", -1))
                                if off > max_off:
                                    max_off = off
                            except Exception:
                                pass
                self._offsets[(tdir.name, pid)] = max(count, max_off + 1)

    def partition_for_key(self, partition_key: str) -> int:
        digest = hashlib.blake2b(partition_key.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.num_partitions

    def append_batch(self, events: List[InferenceEvent]) -> int:
        grouped: Dict[Tuple[str, int], List[InferenceEvent]] = defaultdict(list)
        for ev in events:
            part = self.partition_for_key(ev.partition_key)
            ev.partition = part
            grouped[(ev.topic, part)].append(ev)

        written = 0
        for (topic, part), batch in grouped.items():
            lock = self._get_lock(topic, part)
            pfile = self._partition_path(topic, part)
            with lock:
                self._maybe_rotate_segment(topic, part, pfile)
                next_offset = self._offsets.get((topic, part), 0)
                lines: List[str] = []
                for ev in batch:
                    ev.offset = next_offset
                    next_offset += 1
                    lines.append(ev.to_json_line() + "\n")
                with pfile.open("a", encoding="utf-8") as fh:
                    fh.writelines(lines)
                self._offsets[(topic, part)] = next_offset
                written += len(batch)
        return written

    def consume(
        self,
        topic: str,
        partition: Optional[int] = None,
        from_offset: int = 0,
    ) -> Iterator[InferenceEvent]:
        partitions = [partition] if partition is not None else list(range(self.num_partitions))
        for part in partitions:
            files = self._rotated_segments(topic, part)
            active = self._partition_path(topic, part)
            if active.exists():
                files.append(active)
            for pfile in files:
                with pfile.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            ev = InferenceEvent.from_json_line(line)
                        except Exception:
                            continue
                        if ev.offset >= from_offset:
                            yield ev

    def commit_offset(self, group_id: str, topic: str, partition: int, offset: int) -> None:
        """Process-safe consumer-group offset commit using fcntl.flock + atomic os.replace."""
        with self._meta_lock:
            with self._consumer_offsets_lock_path.open("a+", encoding="utf-8") as lfh:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                try:
                    state: Dict[str, Any] = {}
                    if self._consumer_offsets_path.exists():
                        state = json.loads(self._consumer_offsets_path.read_text(encoding="utf-8"))
                    state.setdefault(group_id, {})[f"{topic}:{partition}"] = int(offset)
                    fd, tmp_name = tempfile.mkstemp(dir=str(self.root_dir), prefix=".offsets_", suffix=".tmp")
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as tfh:
                            tfh.write(json.dumps(state, indent=2))
                            tfh.flush()
                            os.fsync(tfh.fileno())
                        os.replace(tmp_name, self._consumer_offsets_path)
                    except Exception:
                        try:
                            os.unlink(tmp_name)
                        except OSError:
                            pass
                        raise
                finally:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def get_committed_offset(self, group_id: str, topic: str, partition: int) -> int:
        if not self._consumer_offsets_path.exists():
            return 0
        with self._consumer_offsets_lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_SH)
            try:
                if not self._consumer_offsets_path.exists():
                    return 0
                state = json.loads(self._consumer_offsets_path.read_text(encoding="utf-8"))
                return int(state.get(group_id, {}).get(f"{topic}:{partition}", 0))
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Broker 2: Multi-Node Redpanda / Kafka-Protocol Transport Adapter
# ---------------------------------------------------------------------------


class RedpandaKafkaBroker:
    """Multi-node Redpanda / Kafka-API compatible broker with automatic LocalWAL fallback.

    Uses ``confluent_kafka`` if installed and reachable; otherwise falls back
    transparently to ``LocalWALBroker`` so local dev and single-node pilots
    keep working with zero external dependencies.
    """

    def __init__(
        self,
        bootstrap_servers: str,
        fallback_wal_dir: str | Path,
        client_id: str = "stoikov-eventbus",
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.fallback = LocalWALBroker(fallback_wal_dir)
        self._producer: Any = None
        self.transport_mode = "local_wal_fallback"

        try:
            from confluent_kafka import Producer  # type: ignore

            self._producer = Producer(
                {
                    "bootstrap.servers": bootstrap_servers,
                    "client.id": client_id,
                    "linger.ms": 20,
                    "compression.type": "lz4",
                }
            )
            self.transport_mode = "redpanda_kafka"
        except Exception:
            self._producer = None

    def append_batch(self, events: List[InferenceEvent]) -> int:
        if self._producer is None:
            return self.fallback.append_batch(events)
        written = 0
        for ev in events:
            self._producer.produce(
                topic=ev.topic,
                key=ev.partition_key.encode("utf-8"),
                value=ev.to_json_line().encode("utf-8"),
            )
            written += 1
        self._producer.poll(0)
        # Mirror locally for instant OTel dashboard queries
        self.fallback.append_batch(events)
        return written

    def consume(
        self,
        topic: str,
        partition: Optional[int] = None,
        from_offset: int = 0,
    ) -> Iterator[InferenceEvent]:
        return self.fallback.consume(topic=topic, partition=partition, from_offset=from_offset)


# ---------------------------------------------------------------------------
# Non-Blocking Hot-Path Producer (Ring Buffer + Background Flusher)
# ---------------------------------------------------------------------------


class NonBlockingEventProducer:
    """Zero-stall producer for the inference hot path."""

    def __init__(
        self,
        broker: EventBroker,
        hardware_probe: Optional[HardwareProbe] = None,
        max_buffer_size: int = 16384,
        flush_interval_ms: float = 100.0,
        max_batch_size: int = 512,
        start_background: bool = True,
    ) -> None:
        self.broker = broker
        self.hardware_probe = hardware_probe or HardwareProbe()
        self._queue: queue.Queue[InferenceEvent] = queue.Queue(maxsize=max(1, int(max_buffer_size)))
        self._flush_interval_s = max(0.01, float(flush_interval_ms) / 1000.0)
        self._max_batch_size = max(1, int(max_batch_size))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._stats_lock = threading.Lock()
        self.emitted_events: int = 0
        self.flushed_events: int = 0
        self.dropped_events: int = 0

        self._last_hw_dict: Dict[str, Any] = asdict(self.hardware_probe.snapshot())

        if start_background:
            self.start()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._flush_loop,
            name="stoikov-eventbus-flusher",
            daemon=True,
        )
        self._thread.start()

    def emit_nowait(
        self,
        topic: str,
        engine: str,
        model_id: str,
        payload: Dict[str, Any],
        partition_key: Optional[str] = None,
        hardware_override: Optional[Dict[str, Any]] = None,
    ) -> bool:
        hw = hardware_override if hardware_override is not None else self._last_hw_dict
        node = hw.get("node_id", "local-node")
        pkey = partition_key or f"{node}:{engine}:{hw.get('device_name', 'unknown')}:{model_id}"
        ev = InferenceEvent(
            topic=topic,
            engine=engine,
            model_id=model_id,
            partition_key=pkey,
            payload=payload,
            hardware=hw,
        )
        try:
            self._queue.put_nowait(ev)
            with self._stats_lock:
                self.emitted_events += 1
            return True
        except queue.Full:
            with self._stats_lock:
                self.dropped_events += 1
            return False

    def flush(self) -> int:
        batch: List[InferenceEvent] = []
        while len(batch) < self._max_batch_size:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if not batch:
            return 0
        written = self.broker.append_batch(batch)
        with self._stats_lock:
            self.flushed_events += written
        return written

    def _flush_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._last_hw_dict = asdict(self.hardware_probe.snapshot())
            except Exception:
                pass
            while self.flush() > 0:
                pass
            self._stop_event.wait(self._flush_interval_s)
        while self.flush() > 0:
            pass

    def close(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        while self.flush() > 0:
            pass

    def stats(self) -> Dict[str, int]:
        with self._stats_lock:
            return {
                "emitted_events": self.emitted_events,
                "flushed_events": self.flushed_events,
                "dropped_events": self.dropped_events,
                "queued_events": self._queue.qsize(),
            }


# ---------------------------------------------------------------------------
# SLO Goodput, FinOps & AC/Battery-Separated Analytics Consumer
# ---------------------------------------------------------------------------


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


@dataclass
class EngineSLOReport:
    """Normalized client-proof metrics grouped strictly by (engine, model_id, power_state)."""

    engine: str
    model_id: str
    power_state: str
    device_name: str
    num_requests: int
    total_output_tokens: int
    total_wall_s: float
    aggregate_output_tok_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    slo_ttft_ms: float
    slo_itl_ms: float
    goodput_pct: float
    mean_kv_savings_pct: float
    cost_per_1m_out_tokens_usd: Dict[str, float]


DEFAULT_GPU_HOURLY_RATES_USD: Dict[str, float] = {
    "rtx_4060_equiv": 0.30,
    "l40s_48gb": 1.00,
    "a100_80gb": 1.75,
    "h100_80gb": 3.00,
}


class InferenceEconomicsConsumer:
    """Consumes ``inference.requests`` and computes SLO Goodput & FinOps metrics."""

    def __init__(
        self,
        broker: EventBroker,
        ttft_slo_ms: float = 500.0,
        itl_slo_ms: float = 50.0,
        gpu_hourly_rates_usd: Optional[Dict[str, float]] = None,
    ) -> None:
        self.broker = broker
        self.ttft_slo_ms = float(ttft_slo_ms)
        self.itl_slo_ms = float(itl_slo_ms)
        self.gpu_hourly_rates_usd = dict(gpu_hourly_rates_usd or DEFAULT_GPU_HOURLY_RATES_USD)

    def summarize(
        self,
        topic: str = TOPIC_REQUESTS,
        events: Optional[List[InferenceEvent]] = None,
    ) -> List[EngineSLOReport]:
        buckets: Dict[Tuple[str, str, str], List[InferenceEvent]] = defaultdict(list)
        src = events if events is not None else self.broker.consume(topic)
        for ev in src:
            pstate = str(ev.hardware.get("power_state", "UNKNOWN"))
            buckets[(ev.engine, ev.model_id, pstate)].append(ev)

        reports: List[EngineSLOReport] = []
        for (engine, model_id, pstate), events in sorted(buckets.items()):
            ttfts: List[float] = []
            itls: List[float] = []
            kv_savings: List[float] = []
            slo_ok = 0
            total_out_tokens = 0
            start_ts: List[float] = []
            end_ts: List[float] = []
            wall_sum = 0.0
            device_name = str(events[0].hardware.get("device_name", "unknown"))

            for ev in events:
                p = ev.payload
                ttft = float(p.get("ttft_ms", 0.0))
                ttfts.append(ttft)
                req_itls = p.get("itl_ms_list")
                if isinstance(req_itls, list) and req_itls:
                    req_itls_f = [float(x) for x in req_itls]
                    itls.extend(req_itls_f)
                    req_p95_itl = _percentile(req_itls_f, 95.0)
                else:
                    mean_itl = float(p.get("mean_itl_ms", 0.0))
                    if mean_itl > 0.0:
                        itls.append(mean_itl)
                    req_p95_itl = mean_itl

                if ttft <= self.ttft_slo_ms and req_p95_itl <= self.itl_slo_ms:
                    slo_ok += 1

                if "kv_savings_pct" in p and p["kv_savings_pct"] is not None:
                    kv_savings.append(float(p["kv_savings_pct"]))

                total_out_tokens += int(p.get("output_tokens", 0))
                wall_sum += float(p.get("wall_s", 0.0))
                if "start_ts" in p and "end_ts" in p:
                    start_ts.append(float(p["start_ts"]))
                    end_ts.append(float(p["end_ts"]))

            if start_ts and end_ts and max(end_ts) > min(start_ts):
                total_wall_s = max(end_ts) - min(start_ts)
            else:
                total_wall_s = max(wall_sum, 1e-6)

            agg_tok_s = total_out_tokens / max(total_wall_s, 1e-6)
            costs: Dict[str, float] = {}
            for gpu_key, hourly in self.gpu_hourly_rates_usd.items():
                if agg_tok_s > 0.0:
                    costs[gpu_key] = round((hourly / 3600.0) * (1_000_000.0 / agg_tok_s), 4)
                else:
                    costs[gpu_key] = 0.0

            reports.append(
                EngineSLOReport(
                    engine=engine,
                    model_id=model_id,
                    power_state=pstate,
                    device_name=device_name,
                    num_requests=len(events),
                    total_output_tokens=total_out_tokens,
                    total_wall_s=round(total_wall_s, 4),
                    aggregate_output_tok_s=round(agg_tok_s, 2),
                    ttft_p50_ms=round(_percentile(ttfts, 50.0), 2),
                    ttft_p95_ms=round(_percentile(ttfts, 95.0), 2),
                    ttft_p99_ms=round(_percentile(ttfts, 99.0), 2),
                    itl_p50_ms=round(_percentile(itls, 50.0), 2),
                    itl_p95_ms=round(_percentile(itls, 95.0), 2),
                    itl_p99_ms=round(_percentile(itls, 99.0), 2),
                    slo_ttft_ms=self.ttft_slo_ms,
                    slo_itl_ms=self.itl_slo_ms,
                    goodput_pct=round(100.0 * slo_ok / max(len(events), 1), 2),
                    mean_kv_savings_pct=round(sum(kv_savings) / len(kv_savings), 2) if kv_savings else 0.0,
                    cost_per_1m_out_tokens_usd=costs,
                )
            )
        return reports


class IncrementalWindowSLOConsumer:
    """Flink-style incremental rolling-window SLO consumer.

    Maintains per-partition read cursors (`O(delta)` per poll instead of full WAL replay),
    bounded sliding windows (`deque(maxlen=window_size)`) per `(engine, model_id, power_state)`,
    event-time watermarks, and out-of-order late-event accounting.
    """

    def __init__(
        self,
        broker: EventBroker,
        topic: str = TOPIC_REQUESTS,
        window_size: int = 2048,
        max_out_of_order_s: float = 30.0,
        ttft_slo_ms: float = 500.0,
        itl_slo_ms: float = 50.0,
        gpu_hourly_rates_usd: Optional[Dict[str, float]] = None,
    ) -> None:
        self.broker = broker
        self.topic = topic
        self.window_size = max(16, int(window_size))
        self.max_out_of_order_s = max(0.0, float(max_out_of_order_s))
        self.ttft_slo_ms = float(ttft_slo_ms)
        self.itl_slo_ms = float(itl_slo_ms)
        self.gpu_hourly_rates_usd = dict(gpu_hourly_rates_usd or DEFAULT_GPU_HOURLY_RATES_USD)

        self._cursors: Dict[int, int] = {}
        self._windows: Dict[Tuple[str, str, str], deque] = {}
        self.watermark_ts: float = 0.0
        self.late_events_dropped: int = 0
        self.total_ingested: int = 0

    def poll_delta(self) -> int:
        """Consumes ONLY newly appended events beyond each partition's cursor (`O(delta)`)."""
        num_parts = int(getattr(self.broker, "num_partitions", 4))
        added = 0
        for part in range(num_parts):
            cur = self._cursors.get(part, 0)
            for ev in self.broker.consume(self.topic, partition=part, from_offset=cur):
                if ev.offset >= cur:
                    cur = ev.offset + 1
                if self.watermark_ts > 0.0 and ev.timestamp < (self.watermark_ts - self.max_out_of_order_s):
                    self.late_events_dropped += 1
                    continue
                if ev.timestamp > self.watermark_ts:
                    self.watermark_ts = ev.timestamp
                pstate = str(ev.hardware.get("power_state", "UNKNOWN"))
                key = (ev.engine, ev.model_id, pstate)
                win = self._windows.get(key)
                if win is None:
                    win = deque(maxlen=self.window_size)
                    self._windows[key] = win
                win.append(ev)
                added += 1
                self.total_ingested += 1
            self._cursors[part] = cur
        return added

    def summarize(self) -> List[EngineSLOReport]:
        self.poll_delta()
        reports: List[EngineSLOReport] = []
        for (engine, model_id, pstate), win in sorted(self._windows.items()):
            events = list(win)
            if not events:
                continue
            ttfts: List[float] = []
            itls: List[float] = []
            kv_savings: List[float] = []
            slo_ok = 0
            total_out_tokens = 0
            start_ts: List[float] = []
            end_ts: List[float] = []
            wall_sum = 0.0
            device_name = str(events[0].hardware.get("device_name", "unknown"))

            for ev in events:
                p = ev.payload
                ttft = float(p.get("ttft_ms", 0.0))
                ttfts.append(ttft)
                req_itls = p.get("itl_ms_list")
                if isinstance(req_itls, list) and req_itls:
                    req_itls_f = [float(x) for x in req_itls]
                    itls.extend(req_itls_f)
                    req_p95_itl = _percentile(req_itls_f, 95.0)
                else:
                    mean_itl = float(p.get("mean_itl_ms", 0.0))
                    if mean_itl > 0.0:
                        itls.append(mean_itl)
                    req_p95_itl = mean_itl
                if ttft <= self.ttft_slo_ms and req_p95_itl <= self.itl_slo_ms:
                    slo_ok += 1
                if "kv_savings_pct" in p and p["kv_savings_pct"] is not None:
                    kv_savings.append(float(p["kv_savings_pct"]))
                total_out_tokens += int(p.get("output_tokens", 0))
                wall_sum += float(p.get("wall_s", 0.0))
                if "start_ts" in p and "end_ts" in p:
                    start_ts.append(float(p["start_ts"]))
                    end_ts.append(float(p["end_ts"]))

            total_wall_s = (max(end_ts) - min(start_ts)) if (start_ts and end_ts and max(end_ts) > min(start_ts)) else max(wall_sum, 1e-6)
            agg_tok_s = total_out_tokens / max(total_wall_s, 1e-6)
            costs = {
                tier: (round((rate / 3600.0) * (1_000_000.0 / agg_tok_s), 4) if agg_tok_s > 0.0 else 0.0)
                for tier, rate in self.gpu_hourly_rates_usd.items()
            }
            reports.append(
                EngineSLOReport(
                    engine=engine,
                    model_id=model_id,
                    power_state=pstate,
                    device_name=device_name,
                    num_requests=len(events),
                    total_output_tokens=total_out_tokens,
                    total_wall_s=round(total_wall_s, 4),
                    aggregate_output_tok_s=round(agg_tok_s, 2),
                    ttft_p50_ms=round(_percentile(ttfts, 50.0), 2),
                    ttft_p95_ms=round(_percentile(ttfts, 95.0), 2),
                    ttft_p99_ms=round(_percentile(ttfts, 99.0), 2),
                    itl_p50_ms=round(_percentile(itls, 50.0), 2),
                    itl_p95_ms=round(_percentile(itls, 95.0), 2),
                    itl_p99_ms=round(_percentile(itls, 99.0), 2),
                    slo_ttft_ms=self.ttft_slo_ms,
                    slo_itl_ms=self.itl_slo_ms,
                    goodput_pct=round(100.0 * slo_ok / max(len(events), 1), 2),
                    mean_kv_savings_pct=round(sum(kv_savings) / len(kv_savings), 2) if kv_savings else 0.0,
                    cost_per_1m_out_tokens_usd=costs,
                )
            )
        return reports


# ---------------------------------------------------------------------------
# OpenTelemetry Multi-Node Snapshot & Prometheus Exporter
# ---------------------------------------------------------------------------


def build_otel_cluster_snapshot(
    broker: EventBroker,
    local_probe: Optional[HardwareProbe] = None,
    ttft_slo_ms: float = 1000.0,
    itl_slo_ms: float = 60.0,
    max_recent_traces: int = 40,
) -> Dict[str, Any]:
    """Build a unified OpenTelemetry multi-node, multi-GPU observability snapshot."""
    now = time.time()
    nodes_map: Dict[str, Dict[str, Any]] = {}

    def _upsert_node(hw: Dict[str, Any], ts: float, engine: str, model_id: str) -> None:
        nid = str(hw.get("node_id") or "local-node")
        rec = nodes_map.get(nid)
        gpus = hw.get("gpus") or [
            {
                "index": 0,
                "name": hw.get("device_name", "unknown"),
                "backend": hw.get("backend", "cpu"),
                "arch": hw.get("arch", "unknown"),
                "vram_total_mb": float(hw.get("vram_total_mb", 0.0)),
                "vram_used_mb": float(hw.get("vram_used_mb", 0.0)),
                "utilization_pct": 0.0,
                "temperature_c": None,
                "power_draw_w": hw.get("power_draw_w"),
            }
        ]
        if rec is None:
            nodes_map[nid] = {
                "node_id": nid,
                "backend": hw.get("backend", "cpu"),
                "arch": hw.get("arch", "unknown"),
                "power_state": hw.get("power_state", "UNKNOWN"),
                "last_seen_ts": ts,
                "gpus": gpus,
                "engines": {engine} if engine else set(),
                "models": {model_id} if model_id else set(),
                "request_count": 0,
                "total_tokens": 0,
            }
        else:
            if ts >= rec["last_seen_ts"]:
                rec["last_seen_ts"] = ts
                rec["power_state"] = hw.get("power_state", rec["power_state"])
                rec["gpus"] = gpus
            if engine:
                rec["engines"].add(engine)
            if model_id:
                rec["models"].add(model_id)

    # Always include the live local host node
    if local_probe is not None:
        snap = asdict(local_probe.snapshot())
        _upsert_node(snap, now, "stoikov_kv", "local-host")

    # Ingest node heartbeats from inference.telemetry
    for ev in broker.consume(TOPIC_TELEMETRY):
        _upsert_node(ev.hardware, ev.timestamp, ev.engine, ev.model_id)

    # Ingest request spans from inference.requests
    req_events: List[InferenceEvent] = list(broker.consume(TOPIC_REQUESTS))
    for ev in req_events:
        _upsert_node(ev.hardware, ev.timestamp, ev.engine, ev.model_id)
        nid = str(ev.hardware.get("node_id") or "local-node")
        nodes_map[nid]["request_count"] += 1
        nodes_map[nid]["total_tokens"] += int(ev.payload.get("output_tokens", 0))

    # Finalize node list
    nodes_out: List[Dict[str, Any]] = []
    for nid, rec in sorted(nodes_map.items()):
        age_s = max(0.0, now - rec["last_seen_ts"])
        status = "healthy" if age_s < 120.0 else ("idle" if age_s < 3600.0 else "historical")
        nodes_out.append(
            {
                "node_id": nid,
                "status": status,
                "backend": rec["backend"],
                "arch": rec["arch"],
                "power_state": rec["power_state"],
                "last_seen_age_s": round(age_s, 1),
                "gpus": rec["gpus"],
                "engines": sorted(e for e in rec["engines"] if e),
                "models": sorted(m for m in rec["models"] if m and m != "local-host"),
                "request_count": rec["request_count"],
                "total_tokens": rec["total_tokens"],
            }
        )

    # Recent OTel-formatted distributed trace spans
    req_events.sort(key=lambda e: e.timestamp, reverse=True)
    recent_traces: List[Dict[str, Any]] = []
    for ev in req_events[:max_recent_traces]:
        p = ev.payload
        ttft = float(p.get("ttft_ms", 0.0))
        itl = float(p.get("mean_itl_ms", 0.0))
        rid = str(p.get("request_id", f"off-{ev.partition}-{ev.offset}"))
        trace_id = hashlib.sha256(rid.encode("utf-8")).hexdigest()[:32]
        span_id = trace_id[:16]
        recent_traces.append(
            {
                "trace_id": trace_id,
                "span_id": span_id,
                "request_id": rid,
                "node_id": str(ev.hardware.get("node_id") or "local-node"),
                "engine": ev.engine,
                "model_id": ev.model_id,
                "power_state": str(ev.hardware.get("power_state", "UNKNOWN")),
                "ttft_ms": round(ttft, 2),
                "mean_itl_ms": round(itl, 2),
                "output_tokens": int(p.get("output_tokens", 0)),
                "kv_savings_pct": round(float(p.get("kv_savings_pct", 0.0)), 2),
                "slo_met": bool(ttft <= ttft_slo_ms and itl <= itl_slo_ms),
                "partition": ev.partition,
                "offset": ev.offset,
                "timestamp": ev.timestamp,
            }
        )

    consumer = InferenceEconomicsConsumer(broker=broker, ttft_slo_ms=ttft_slo_ms, itl_slo_ms=itl_slo_ms)
    slo_reports = [asdict(r) for r in consumer.summarize(events=req_events)]

    total_gpus = sum(len(n["gpus"]) for n in nodes_out)
    total_vram_mb = round(sum(g["vram_total_mb"] for n in nodes_out for g in n["gpus"]), 2)
    used_vram_mb = round(sum(g["vram_used_mb"] for n in nodes_out for g in n["gpus"]), 2)

    return {
        "otel_schema": "stoikov.otel.v1",
        "timestamp": now,
        "cluster_summary": {
            "total_nodes": len(nodes_out),
            "total_gpus": total_gpus,
            "vram_total_mb": total_vram_mb,
            "vram_used_mb": used_vram_mb,
            "total_requests": len(req_events),
            "total_output_tokens": sum(int(e.payload.get("output_tokens", 0)) for e in req_events),
            "slo_ttft_ms": ttft_slo_ms,
            "slo_itl_ms": itl_slo_ms,
        },
        "nodes": nodes_out,
        "slo_reports": slo_reports,
        "recent_traces": recent_traces,
    }


def export_prometheus_metrics(snapshot: Dict[str, Any]) -> str:
    """Render an OpenTelemetry cluster snapshot in strict Prometheus / OpenMetrics text format."""
    gpu_specs = [
        ("stoikov_gpu_vram_used_megabytes", "GPU VRAM currently allocated in MiB", "vram_used_mb"),
        ("stoikov_gpu_vram_total_megabytes", "Total GPU VRAM capacity in MiB", "vram_total_mb"),
        ("stoikov_gpu_utilization_percent", "GPU compute utilization percentage", "utilization_pct"),
        ("stoikov_gpu_power_watts", "GPU power draw in watts", "power_draw_w"),
    ]
    slo_specs = [
        ("stoikov_inference_ttft_p95_ms", "95th percentile TTFT in milliseconds", "ttft_p95_ms"),
        ("stoikov_inference_itl_p95_ms", "95th percentile ITL in milliseconds", "itl_p95_ms"),
        ("stoikov_inference_output_tokens_per_sec", "Aggregate output decode throughput in tokens/sec", "aggregate_output_tok_s"),
        ("stoikov_inference_kv_savings_percent", "Mean KV-cache memory savings percentage", "mean_kv_savings_pct"),
        ("stoikov_inference_goodput_percent", "SLO-compliant request goodput percentage", "goodput_pct"),
    ]

    lines: List[str] = []
    gpu_rows = [
        (node["node_id"], node["power_state"], g)
        for node in snapshot.get("nodes", [])
        for g in node.get("gpus", [])
    ]
    for m_name, m_help, m_key in gpu_specs:
        samples = []
        for nid, pstate, g in gpu_rows:
            val = g.get(m_key)
            if val is None:
                continue
            lbl = (
                f'node="{_escape_prom_label(nid)}",gpu="{_escape_prom_label(g["index"])}",'
                f'name="{_escape_prom_label(g["name"])}",backend="{_escape_prom_label(g["backend"])}",'
                f'power_state="{_escape_prom_label(pstate)}"'
            )
            samples.append(f"{m_name}{{{lbl}}} {val}")
        if samples:
            lines.append(f"# HELP {m_name} {m_help}")
            lines.append(f"# TYPE {m_name} gauge")
            lines.extend(samples)

    slo_rows = snapshot.get("slo_reports", [])
    for m_name, m_help, m_key in slo_specs:
        samples = []
        for r in slo_rows:
            val = r.get(m_key)
            if val is None:
                continue
            lbl = (
                f'engine="{_escape_prom_label(r["engine"])}",'
                f'model="{_escape_prom_label(r["model_id"])}",'
                f'power_state="{_escape_prom_label(r["power_state"])}"'
            )
            samples.append(f"{m_name}{{{lbl}}} {val}")
        if samples:
            lines.append(f"# HELP {m_name} {m_help}")
            lines.append(f"# TYPE {m_name} gauge")
            lines.extend(samples)

    # Producer backpressure telemetry (Kafka/Flink-style operational metrics)
    broker_info = snapshot.get("broker") or {}
    pstats = broker_info.get("producer_stats") or {}
    if pstats:
        mode = _escape_prom_label(broker_info.get("mode", "local_wal"))
        dropped_val = int(pstats.get("dropped_events", pstats.get("dropped", 0)))
        queued_val = int(pstats.get("queued_events", pstats.get("queue_depth", 0)))
        lines.append("# HELP stoikov_event_bus_producer_dropped_total Events dropped by non-blocking producer under backpressure")
        lines.append("# TYPE stoikov_event_bus_producer_dropped_total counter")
        lines.append(f'stoikov_event_bus_producer_dropped_total{{mode="{mode}"}} {dropped_val}')
        lines.append("# HELP stoikov_event_bus_producer_queue_depth Current queued events awaiting background WAL flush")
        lines.append("# TYPE stoikov_event_bus_producer_queue_depth gauge")
        lines.append(f'stoikov_event_bus_producer_queue_depth{{mode="{mode}"}} {queued_val}')

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Deterministic Bursty / Poisson Trace Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceRequest:
    request_id: str
    arrival_offset_s: float
    prompt: str
    max_new_tokens: int


def generate_poisson_bursty_trace(
    prompts: List[str],
    num_requests: int,
    mean_rps: float,
    burst_factor: float = 2.5,
    burst_every: int = 6,
    max_new_tokens: int = 64,
    seed: int = 42,
) -> List[TraceRequest]:
    """Generate a reproducible Poisson + periodic-burst arrival schedule."""
    import random

    rng = random.Random(seed)
    t = 0.0
    trace: List[TraceRequest] = []
    rate = max(0.05, float(mean_rps))
    for idx in range(num_requests):
        if idx > 0:
            eff_rate = rate * burst_factor if (idx % max(1, burst_every) == 0) else rate
            t += rng.expovariate(eff_rate)
        trace.append(
            TraceRequest(
                request_id=f"req-{idx:04d}",
                arrival_offset_s=round(t, 4),
                prompt=prompts[idx % len(prompts)],
                max_new_tokens=max_new_tokens,
            )
        )
    return trace
