"""Resource telemetry for the inference process (spec 16.1)."""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

try:  # psutil is optional at import time
    import psutil
except Exception:  # pragma: no cover
    psutil = None  # type: ignore

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


@dataclass
class ResourceSnapshot:
    gpu_memory_total_mb: float = 0.0
    gpu_memory_used_mb: float = 0.0
    gpu_memory_free_mb: float = 0.0
    gpu_memory_reserved_mb: float = 0.0
    ram_total_mb: float = 0.0
    ram_used_mb: float = 0.0
    ram_available_mb: float = 0.0
    ram_percent: float = 0.0
    cpu_percent: float = 0.0
    disk_used_percent: float = 0.0
    process_rss_mb: float = 0.0
    cuda_available: bool = False
    cuda_device: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def ram_pressure(self) -> bool:
        return self.ram_percent >= 85.0

    @property
    def gpu_pressure(self) -> bool:
        if self.gpu_memory_total_mb <= 0:
            return False
        return (self.gpu_memory_used_mb / self.gpu_memory_total_mb) * 100.0 >= 90.0


_MB = 1024 * 1024
_PROC = psutil.Process(os.getpid()) if psutil is not None else None
_SNAP_LOCK = __import__("threading").Lock()
_SNAP_CACHE: Optional[tuple] = None
_SNAP_TTL_S: float = 1.0


def snapshot(disk_path: Optional[str] = None, force_refresh: bool = False) -> ResourceSnapshot:
    global _SNAP_CACHE
    import time

    now = time.monotonic()
    key = disk_path or "/"
    if not force_refresh:
        with _SNAP_LOCK:
            if _SNAP_CACHE is not None and _SNAP_CACHE[0] == key and (now - _SNAP_CACHE[1]) < _SNAP_TTL_S:
                return _SNAP_CACHE[2]

    snap = ResourceSnapshot()

    if torch is not None and torch.cuda.is_available():
        snap.cuda_available = True
        try:
            snap.cuda_device = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info()
            snap.gpu_memory_total_mb = total_b / _MB
            snap.gpu_memory_free_mb = free_b / _MB
            snap.gpu_memory_used_mb = (total_b - free_b) / _MB
            snap.gpu_memory_reserved_mb = torch.cuda.memory_reserved() / _MB
        except Exception:
            snap.cuda_available = False

    if psutil is not None:
        vm = psutil.virtual_memory()
        snap.ram_total_mb = vm.total / _MB
        snap.ram_available_mb = vm.available / _MB
        snap.ram_used_mb = (vm.total - vm.available) / _MB
        snap.ram_percent = float(vm.percent)
        try:
            snap.cpu_percent = float(psutil.cpu_percent(interval=None))
        except Exception:
            pass
        try:
            if _PROC is not None:
                snap.process_rss_mb = _PROC.memory_info().rss / _MB
        except Exception:
            pass
        try:
            snap.disk_used_percent = float(psutil.disk_usage(key).percent)
        except Exception:
            pass

    with _SNAP_LOCK:
        _SNAP_CACHE = (key, now, snap)
    return snap
