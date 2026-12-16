"""
General Hardware-Adaptive GPU Kernel Engine for StoikovKV (`stoikov_kv/triton_kernels.py`).
Supports NVIDIA (`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_100`/`sm_120`), AMD ROCm (`hip`), Intel (`xpu`), and PyTorch fallback (`mps`/`cpu`).
"""

from __future__ import annotations

import math
import os
import platform
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union

from ._security import ensure_secure_triton_cache_dir

ensure_secure_triton_cache_dir()

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

__all__ = [
    "HAS_TRITON", "GPUHardwareProfile", "can_use_triton", "detect_gpu_profile",
    "simulate_hardware_profile", "select_kernel_config", "triton_lexico_reconstruct",
    "triton_fused_kv_lexico_materialize", "triton_fused_write_probe",
    "triton_fused_lexico_sdpa", "CUDAGraphDecodeRunner",
]


def _detect_cpu_simd_arch() -> Tuple[str, str]:
    """Detects host CPU ISA (AVX-512 / AVX2 / ARM64 NEON) for 90%+ laptop/server coverage."""
    mach = (platform.machine() or "").lower()
    if mach in ("arm64", "aarch64"):
        return "arm64_neon", f"ARM64 NEON CPU ({os.cpu_count() or 1} cores)"
    if mach in ("x86_64", "amd64"):
        flags = ""
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        flags = line.lower()
                        break
        except OSError:
            flags = ""
        if "avx512f" in flags:
            return "x86_avx512", f"x86_64 AVX-512 CPU ({os.cpu_count() or 1} cores)"
        if "avx2" in flags:
            return "x86_avx2", f"x86_64 AVX2 CPU ({os.cpu_count() or 1} cores)"
        return "x86_sse", f"x86_64 CPU ({os.cpu_count() or 1} cores)"
    return "cpu_generic", f"Generic CPU ({os.cpu_count() or 1} cores)"


@dataclass(frozen=True)
class GPUHardwareProfile:
    """Hardware capability descriptor for dynamic Triton tile, pipeline, and cache tuning."""

    backend: str
    vendor: str
    arch: str
    device_name: str
    tier: str
    warp_size: int
    multiprocessor_count: int
    max_shared_mem: int
    l2_cache_bytes: int
    has_tma: bool
    has_tmem_tcgen05: bool
    supports_eviction_hints: bool
    triton_supported: bool


_CACHE_LOCK = threading.Lock()
_ACTIVE_BACKEND_PROBED = False
_ACTIVE_TRITON_BACKEND: Optional[str] = None
_PROFILE_CACHE: Dict[Tuple[str, int], GPUHardwareProfile] = {}
_CFG_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_SPLIT_K_SCRATCH: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_split_k_scratch(
    device: torch.device, bsz: int, h_q: int, eff_splits: int, head_dim: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lazily allocates and reuses per-device Split-K scratch buffers (eliminates ~84 CUDA allocs/token)."""
    key = (device.type, int(device.index or 0))
    need_o = bsz * h_q * eff_splits * head_dim
    need_ml = bsz * h_q * eff_splits
    with _CACHE_LOCK:
        entry = _SPLIT_K_SCRATCH.get(key)
        if entry is None or entry[0].numel() < need_o or entry[1].numel() < need_ml:
            cap_o = max(need_o, int(entry[0].numel()) if entry is not None else 0)
            cap_ml = max(need_ml, int(entry[1].numel()) if entry is not None else 0)
            buf_o = torch.empty((cap_o,), device=device, dtype=torch.float32)
            buf_m = torch.empty((cap_ml,), device=device, dtype=torch.float32)
            buf_l = torch.empty((cap_ml,), device=device, dtype=torch.float32)
            entry = (buf_o, buf_m, buf_l)
            _SPLIT_K_SCRATCH[key] = entry
    return (
        entry[0][:need_o].view(bsz, h_q, eff_splits, head_dim),
        entry[1][:need_ml].view(bsz, h_q, eff_splits),
        entry[2][:need_ml].view(bsz, h_q, eff_splits),
    )


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n - 1).bit_length())


def _get_active_triton_backend() -> Optional[str]:
    global _ACTIVE_BACKEND_PROBED, _ACTIVE_TRITON_BACKEND
    if not HAS_TRITON:
        return None
    if not _ACTIVE_BACKEND_PROBED:
        with _CACHE_LOCK:
            if not _ACTIVE_BACKEND_PROBED:
                try:
                    _ACTIVE_TRITON_BACKEND = getattr(triton.runtime.driver.active.get_current_target(), "backend", None)
                except Exception:
                    _ACTIVE_TRITON_BACKEND = None
                _ACTIVE_BACKEND_PROBED = True
    return _ACTIVE_TRITON_BACKEND


def can_use_triton(tensor: torch.Tensor) -> bool:
    """Returns True when Triton is installed and its active driver backend matches `tensor.device`."""
    if not HAS_TRITON or not isinstance(tensor, torch.Tensor):
        return False
    if tensor.device.type == "cuda":
        return _get_active_triton_backend() in ("cuda", "hip")
    if tensor.device.type == "xpu":
        return _get_active_triton_backend() == "xpu"
    return False


def _query_triton_driver_props(dev_idx: int) -> Tuple[Optional[Any], Dict[str, Any]]:
    if not HAS_TRITON:
        return None, {}
    try:
        drv = triton.runtime.driver.active
        props = drv.utils.get_device_properties(dev_idx)
        return drv.get_current_target(), (props if isinstance(props, dict) else {})
    except Exception:
        return None, {}


def detect_gpu_profile(device: Optional[Union[torch.device, str, int]] = None) -> GPUHardwareProfile:
    """Introspects active GPU architecture across CUDA, ROCm/HIP, Intel XPU, Apple MPS, or CPU."""
    if device is None:
        if torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            dev = torch.device("xpu", torch.xpu.current_device())
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps", 0)
        else:
            dev = torch.device("cpu", 0)
    else:
        dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)

    dev_idx = 0 if dev.index is None else int(dev.index)
    key = (dev.type, dev_idx)
    if key in _PROFILE_CACHE:
        return _PROFILE_CACHE[key]

    active_backend = _get_active_triton_backend()
    if dev.type == "cuda" and torch.cuda.is_available():
        is_hip = getattr(torch.version, "hip", None) is not None
        props = torch.cuda.get_device_properties(dev_idx)
        target, drv_p = _query_triton_driver_props(dev_idx)
        name = str(getattr(props, "name", "GPU"))
        sm_cnt = int(drv_p.get("multiprocessor_count", getattr(props, "multi_processor_count", 1)))
        l2 = int(getattr(props, "L2_cache_size", 0))
        if is_hip:
            arch = str(getattr(target, "arch", None) or getattr(props, "gcnArchName", "gfx900")).split(":")[0]
            warp_sz = int(drv_p.get("warpSize", getattr(props, "warp_size", 64)))
            smem = int(drv_p.get("max_shared_mem", getattr(props, "max_shared_memory_per_multiprocessor", 65536)))
            l2 = l2 if l2 > 0 else (256 * 1024**2 if arch.startswith(("gfx94", "gfx95")) else 8 * 1024**2)
            is_dc = any(k in f"{arch} {name}".lower() for k in ("gfx908", "gfx90a", "gfx94", "gfx95", "instinct", "mi2", "mi3"))
            prof = GPUHardwareProfile("hip", "amd", arch, name, "datacenter" if is_dc else "commercial", warp_sz, sm_cnt, smem, l2, False, False, True, bool(HAS_TRITON and active_backend == "hip"))
        else:
            sm = int(getattr(props, "major", 8)) * 10 + int(getattr(props, "minor", 0))
            warp_sz = int(drv_p.get("warpSize", 32))
            default_smem = 65536 if sm < 80 else 101376
            smem = int(drv_p.get("max_shared_mem", getattr(props, "max_shared_memory_per_multiprocessor", default_smem)))
            l2 = l2 if l2 > 0 else (4 * 1024**2 if sm < 80 else 32 * 1024**2)
            is_dc = (sm in (70, 80, 90, 100, 103)) or any(k in name.lower() for k in ("v100", "t4", "a100", "a800", "h100", "h200", "h800", "b100", "b200", "gb200", "l40"))
            # Cache eviction modifiers require Ampere+ (sm_80+); Triton requires sm_70+
            prof = GPUHardwareProfile(
                "cuda", "nvidia", f"sm_{sm}", name, "datacenter" if is_dc else "commercial",
                warp_sz, sm_cnt, smem, l2, sm >= 90, sm in (100, 103), sm >= 80,
                bool(HAS_TRITON and active_backend == "cuda" and sm >= 70),
            )
    elif dev.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        props = torch.xpu.get_device_properties(dev_idx)
        target, drv_p = _query_triton_driver_props(dev_idx)
        name = str(getattr(props, "name", "Intel XPU"))
        arch = str(getattr(target, "arch", None) or "xpu_xe")
        sm_cnt = int(drv_p.get("multiprocessor_count", getattr(props, "max_compute_units", 64)))
        smem = int(drv_p.get("max_shared_mem", getattr(props, "max_compute_shared_memory_size", 131072)))
        is_dc = any(k in name.lower() for k in ("max", "ponte vecchio", "gaudi", "data center"))
        prof = GPUHardwareProfile("xpu", "intel", arch, name, "datacenter" if is_dc else "commercial", int(drv_p.get("warpSize", 32)), sm_cnt, smem, (64 if is_dc else 16) * 1024**2, False, False, False, bool(HAS_TRITON and active_backend == "xpu"))
    elif dev.type == "mps":
        cores = max(8, os.cpu_count() or 8)
        prof = GPUHardwareProfile("mps", "apple", "apple_metal", f"Apple Silicon MPS ({cores} cores)", "commercial", 32, cores, 32768, 16 * 1024**2, False, False, False, False)
    else:
        cpu_arch, cpu_name = _detect_cpu_simd_arch()
        cores = max(1, os.cpu_count() or 1)
        l2_est = (2 * 1024**2 if cpu_arch == "x86_avx512" else 1024**2) * min(cores, 64)
        tier = "datacenter" if (cpu_arch == "x86_avx512" and cores >= 32) else "fallback"
        prof = GPUHardwareProfile("cpu", "cpu", cpu_arch, cpu_name, tier, 16 if cpu_arch == "x86_avx512" else (8 if cpu_arch == "x86_avx2" else 4), cores, 32768, l2_est, False, False, False, False)

    _PROFILE_CACHE[key] = prof
    return prof


_SIMULATED_PRESETS: Dict[str, GPUHardwareProfile] = {
    "turing_rtx2060": GPUHardwareProfile("cuda", "nvidia", "sm_75", "NVIDIA GeForce RTX 2060", "commercial", 32, 30, 65536, 3 * 1024**2, False, False, False, True),
    "rtx4060_ada": GPUHardwareProfile("cuda", "nvidia", "sm_89", "NVIDIA GeForce RTX 4060 Laptop GPU", "commercial", 32, 24, 101376, 32 * 1024**2, False, False, True, True),
    "a100_ampere": GPUHardwareProfile("cuda", "nvidia", "sm_80", "NVIDIA A100-SXM4-80GB", "datacenter", 32, 108, 167936, 40 * 1024**2, False, False, True, True),
    "h100_hopper": GPUHardwareProfile("cuda", "nvidia", "sm_90", "NVIDIA H100 80GB HBM3", "datacenter", 32, 132, 232448, 50 * 1024**2, True, False, True, True),
    "b200_blackwell": GPUHardwareProfile("cuda", "nvidia", "sm_100", "NVIDIA B200", "datacenter", 32, 148, 232448, 128 * 1024**2, True, True, True, True),
    "rtx5090_blackwell": GPUHardwareProfile("cuda", "nvidia", "sm_120", "NVIDIA GeForce RTX 5090", "commercial", 32, 170, 131072, 96 * 1024**2, True, False, True, True),
    "mi300x_rocm": GPUHardwareProfile("hip", "amd", "gfx942", "AMD Instinct MI300X", "datacenter", 64, 304, 65536, 256 * 1024**2, False, False, True, True),
    "intel_xpu": GPUHardwareProfile("xpu", "intel", "xpu_xe", "Intel Data Center GPU Max 1550", "datacenter", 32, 128, 131072, 64 * 1024**2, False, False, False, True),
    "apple_m3_mps": GPUHardwareProfile("mps", "apple", "apple_metal", "Apple Silicon M3 MPS", "commercial", 32, 16, 32768, 16 * 1024**2, False, False, False, False),
    "laptop_x86_avx2": GPUHardwareProfile("cpu", "cpu", "x86_avx2", "x86_64 AVX2 Laptop CPU (8 cores)", "fallback", 8, 8, 32768, 8 * 1024**2, False, False, False, False),
    "server_x86_avx512": GPUHardwareProfile("cpu", "cpu", "x86_avx512", "x86_64 AVX-512 Server CPU (64 cores)", "datacenter", 16, 64, 32768, 128 * 1024**2, False, False, False, False),
    "arm64_neon": GPUHardwareProfile("cpu", "cpu", "arm64_neon", "ARM64 NEON CPU (12 cores)", "fallback", 4, 12, 32768, 12 * 1024**2, False, False, False, False),
    "cpu_fallback": GPUHardwareProfile("cpu", "cpu", "x86_avx2", "CPU / Apple MPS PyTorch Fallback", "fallback", 8, 1, 0, 0, False, False, False, False),
}


def simulate_hardware_profile(preset: str) -> GPUHardwareProfile:
    """Returns a deterministic `GPUHardwareProfile` for cross-architecture tuning tests."""
    key = preset.strip().lower()
    if key not in _SIMULATED_PRESETS:
        raise ValueError(f"Unknown hardware preset '{preset}'. Valid presets: {sorted(_SIMULATED_PRESETS)}")
    return _SIMULATED_PRESETS[key]


def select_kernel_config(
    profile: GPUHardwareProfile, op: str = "lexico_reconstruct", n_vecs: int = 1024,
    head_dim: int = 128, ptr_aligned_16b: bool = True,
) -> Dict[str, Any]:
    """Selects hardware-adaptive tiles, stages, L2 hints, TMA checks, and isolated backend kwargs."""
    if not profile.triton_supported or profile.backend not in ("cuda", "hip", "xpu"):
        # Cache-tiled fallback configuration for Apple Silicon MPS & x86/ARM SIMD CPUs
        is_mps = profile.backend == "mps"
        is_avx512 = profile.arch == "x86_avx512"
        dispatch = "mps_metal" if is_mps else f"cpu_{profile.arch}"
        rec_dtype = "float16" if is_mps else ("bfloat16" if is_avx512 else "float32")
        tile_n = 128 if (is_mps or is_avx512) else 64
        return {
            "use_triton": False, "dispatch_backend": dispatch, "recommended_dtype": rec_dtype,
            "tile_chunk_size": tile_n, "BLOCK_N": 0, "num_warps": 0, "num_stages": 0,
            "evict_shared": "", "evict_stream": "", "tma_aligned": False, "tmem_eligible": False,
            "sram_budget_bytes": 0, "est_sram_bytes": 0, "launch_kwargs": {},
        }

    n_eff, d_eff = max(1, int(n_vecs)), max(16, _next_pow2(int(head_dim)))
    smem = int(profile.max_shared_mem)
    sram_budget = int(smem * 0.80)
    max_stages = 2 if smem <= 110_000 else (3 if smem <= 190_000 else 4)

    if op == "fused_write_probe" and n_eff < 16:
        block_n, num_warps, num_stages, est_sram = 1, 2, 1, 0
    else:
        if profile.has_tmem_tcgen05:
            target_bn = 128 if n_eff >= 256 else 64
        elif profile.backend == "hip":
            target_bn = 32
        elif profile.arch == "sm_90":
            target_bn = 128 if (op == "fused_write_probe" and n_eff >= 4096) else 64
        elif profile.arch in ("sm_80", "sm_120") or profile.backend == "xpu":
            target_bn = 32 if (op == "fused_kv_materialize" and n_eff <= 2048) else 64
        else:
            target_bn = 16 if (op == "fused_kv_materialize" and n_eff <= 8192) else (32 if op == "fused_kv_materialize" else 64)

        block_n = target_bn if n_eff >= target_bn else max(16, _next_pow2(n_eff))
        num_stages = max_stages
        fixed_sram = (d_eff * 16 * 4) if op == "fused_write_probe" else 4096
        while block_n > 16 and (fixed_sram + block_n * d_eff * 2) > sram_budget:
            block_n //= 2
        while num_stages > 1 and (fixed_sram + num_stages * block_n * d_eff * 2) > sram_budget:
            num_stages -= 1
        est_sram = fixed_sram + num_stages * block_n * d_eff * 2
        num_warps = 4 if profile.warp_size == 64 else (8 if (block_n >= 128 or (op == "fused_kv_materialize" and n_eff >= 512 and profile.backend == "cuda")) else 4)

    launch_kwargs: Dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    rec_dtype = "bfloat16" if (profile.arch in ("sm_80", "sm_90", "sm_100", "sm_103", "sm_120", "gfx942")) else "float16"
    cfg: Dict[str, Any] = {
        "use_triton": True, "dispatch_backend": f"triton_{profile.backend}", "recommended_dtype": rec_dtype,
        "tile_chunk_size": block_n, "BLOCK_N": block_n, "num_warps": num_warps, "num_stages": num_stages,
        "evict_shared": "evict_last" if profile.supports_eviction_hints else "",
        "evict_stream": "evict_first" if profile.supports_eviction_hints else "",
        "tma_aligned": bool(profile.has_tma and head_dim >= 16 and (head_dim * 2) % 16 == 0 and ptr_aligned_16b),
        "tmem_eligible": bool(profile.has_tmem_tcgen05 and block_n >= 64),
        "sram_budget_bytes": sram_budget, "est_sram_bytes": est_sram, "launch_kwargs": launch_kwargs,
    }
    if profile.backend == "hip":
        waves = 4 if block_n <= 16 else 2
        launch_kwargs["waves_per_eu"] = cfg["waves_per_eu"] = waves
    elif profile.backend == "xpu":
        grf = "large" if (block_n >= 64 or head_dim >= 128) else "auto"
        launch_kwargs["grf_mode"] = cfg["grf_mode"] = grf
    return cfg


def _cached_live_config(dev: torch.device, op: str, n_vecs: int, head_dim: int, aligned: bool) -> Dict[str, Any]:
    n_bucket = n_vecs if n_vecs < 16 else _next_pow2(min(n_vecs, 16384))
    key = (dev.type, 0 if dev.index is None else int(dev.index), op, n_bucket, head_dim, aligned)
    cfg = _CFG_CACHE.get(key)
    if cfg is None:
        cfg = select_kernel_config(detect_gpu_profile(dev), op, n_bucket, head_dim, ptr_aligned_16b=aligned)
        _CFG_CACHE[key] = cfg
    return cfg


if HAS_TRITON:

    @triton.jit
    def _lexico_reconstruct_kernel(
        idx_ptr, val_ptr, scale_ptr, dict_ptr, cos_ptr, sin_ptr, out_ptr, n_vecs, seq_len, m_atoms, n_atoms, half_dim,
        stride_in, stride_is, stride_vn, stride_vs, stride_sn, stride_da, stride_dd, stride_ct, stride_cd, stride_on, stride_od,
        HAS_SCALE: tl.constexpr, APPLY_ROPE: tl.constexpr, CONTIG_DICT: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_HALF: tl.constexpr, EVICT_SHARED: tl.constexpr, EVICT_STREAM: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_vecs
        offs_h = tl.arange(0, BLOCK_HALF)
        if CONTIG_DICT:
            offs_h = tl.max_contiguous(tl.multiple_of(offs_h, BLOCK_HALF), BLOCK_HALF)
        mask_nh = mask_n[:, None] & (offs_h < half_dim)[None, :]
        acc_lo = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)
        acc_hi = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)
        d_rs, d_cs = ((2 * BLOCK_HALF) if CONTIG_DICT else stride_da), (1 if CONTIG_DICT else stride_dd)

        for k in range(m_atoms):
            atom_idx = tl.load(idx_ptr + offs_n * stride_in + k * stride_is, mask=mask_n, other=0, eviction_policy=EVICT_STREAM).to(tl.int32)
            coeff = tl.load(val_ptr + offs_n * stride_vn + k * stride_vs, mask=mask_n, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
            valid_atom = (atom_idx >= 0) & (atom_idx < n_atoms)
            safe_idx = tl.where(valid_atom, atom_idx, 0)
            coeff = tl.where(valid_atom, coeff, 0.0)
            base_d = dict_ptr + safe_idx[:, None] * d_rs
            acc_lo += tl.load(base_d + offs_h[None, :] * d_cs, mask=mask_nh, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * coeff[:, None]
            acc_hi += tl.load(base_d + (offs_h[None, :] + half_dim) * d_cs, mask=mask_nh, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * coeff[:, None]

        if HAS_SCALE:
            sc = tl.load(scale_ptr + offs_n * stride_sn, mask=mask_n, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
            acc_lo, acc_hi = acc_lo * sc[:, None], acc_hi * sc[:, None]
        if APPLY_ROPE:
            pos_idx = offs_n % seq_len
            c_val = tl.load(cos_ptr + pos_idx[:, None] * stride_ct + offs_h[None, :] * stride_cd, mask=mask_nh, other=1.0, eviction_policy=EVICT_SHARED).to(tl.float32)
            s_val = tl.load(sin_ptr + pos_idx[:, None] * stride_ct + offs_h[None, :] * stride_cd, mask=mask_nh, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32)
            acc_lo, acc_hi = acc_lo * c_val - acc_hi * s_val, acc_hi * c_val + acc_lo * s_val

        base_o = out_ptr + offs_n[:, None] * stride_on
        tl.store(base_o + offs_h[None, :] * stride_od, acc_lo, mask=mask_nh)
        tl.store(base_o + (offs_h[None, :] + half_dim) * stride_od, acc_hi, mask=mask_nh)

    @triton.jit
    def _fused_kv_materialize_kernel(
        k_idx_ptr, k_val_ptr, k_sc_ptr, v_idx_ptr, v_val_ptr, v_sc_ptr,
        dict_ptr, loc_k_ptr, loc_v_ptr, cos_ptr, sin_ptr, out_k_ptr, out_v_ptr, h_lex, t_hist, t_total, m_atoms, n_atoms, half_dim,
        stride_kib, stride_kih, stride_kit, stride_kis, stride_kvb, stride_kvh, stride_kvt, stride_kvs, stride_ksb, stride_ksh, stride_kst,
        stride_vib, stride_vih, stride_vit, stride_vis, stride_vvb, stride_vvh, stride_vvt, stride_vvs, stride_vsb, stride_vsh, stride_vst,
        stride_da, stride_dd, stride_lkb, stride_lkh, stride_lkt, stride_lkd, stride_lvb, stride_lvh, stride_lvt, stride_lvd,
        stride_ct, stride_cd, stride_okb, stride_okh, stride_okt, stride_okd, stride_ovb, stride_ovh, stride_ovt, stride_ovd,
        BLOCK_HALF: tl.constexpr, BLOCK_N: tl.constexpr, HAS_K_SCALE: tl.constexpr, HAS_V_SCALE: tl.constexpr,
        APPLY_ROPE: tl.constexpr, HAS_LOCAL: tl.constexpr, CONTIG_DICT: tl.constexpr, EVICT_SHARED: tl.constexpr, EVICT_STREAM: tl.constexpr,
    ):
        pid_t, pid_bh, is_k = tl.program_id(0), tl.program_id(1), (tl.program_id(2) == 0)
        b_idx, h_idx = pid_bh // h_lex, pid_bh % h_lex
        block_start = pid_t * BLOCK_N
        offs_t = block_start + tl.arange(0, BLOCK_N)
        offs_h = tl.arange(0, BLOCK_HALF)
        if CONTIG_DICT:
            offs_h = tl.max_contiguous(tl.multiple_of(offs_h, BLOCK_HALF), BLOCK_HALF)
        mask_h = offs_h < half_dim

        if block_start < t_hist:
            mask_t = offs_t < t_hist
            mask_th = mask_t[:, None] & mask_h[None, :]
            if is_k:
                idx_base = k_idx_ptr + b_idx * stride_kib + h_idx * stride_kih + offs_t * stride_kit
                val_base = k_val_ptr + b_idx * stride_kvb + h_idx * stride_kvh + offs_t * stride_kvt
                s_is, s_vs = stride_kis, stride_kvs
            else:
                idx_base = v_idx_ptr + b_idx * stride_vib + h_idx * stride_vih + offs_t * stride_vit
                val_base = v_val_ptr + b_idx * stride_vvb + h_idx * stride_vvh + offs_t * stride_vvt
                s_is, s_vs = stride_vis, stride_vvs

            acc_lo = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)
            acc_hi = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)
            d_rs, d_cs = ((2 * BLOCK_HALF) if CONTIG_DICT else stride_da), (1 if CONTIG_DICT else stride_dd)
            for k in range(m_atoms):
                atom_idx = tl.load(idx_base + k * s_is, mask=mask_t, other=0, eviction_policy=EVICT_STREAM).to(tl.int32)
                coeff = tl.load(val_base + k * s_vs, mask=mask_t, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                valid_atom = (atom_idx >= 0) & (atom_idx < n_atoms)
                safe_idx = tl.where(valid_atom, atom_idx, 0)
                coeff = tl.where(valid_atom, coeff, 0.0)
                base_d = dict_ptr + safe_idx[:, None] * d_rs
                acc_lo += tl.load(base_d + offs_h[None, :] * d_cs, mask=mask_th, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * coeff[:, None]
                acc_hi += tl.load(base_d + (offs_h[None, :] + half_dim) * d_cs, mask=mask_th, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * coeff[:, None]

            if is_k:
                if HAS_K_SCALE:
                    sc = tl.load(k_sc_ptr + b_idx * stride_ksb + h_idx * stride_ksh + offs_t * stride_kst, mask=mask_t, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                    acc_lo, acc_hi = acc_lo * sc[:, None], acc_hi * sc[:, None]
                if APPLY_ROPE:
                    c_val = tl.load(cos_ptr + offs_t[:, None] * stride_ct + offs_h[None, :] * stride_cd, mask=mask_th, other=1.0, eviction_policy=EVICT_SHARED).to(tl.float32)
                    s_val = tl.load(sin_ptr + offs_t[:, None] * stride_ct + offs_h[None, :] * stride_cd, mask=mask_th, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32)
                    acc_lo, acc_hi = acc_lo * c_val - acc_hi * s_val, acc_hi * c_val + acc_lo * s_val
                out_base, s_od = out_k_ptr + b_idx * stride_okb + h_idx * stride_okh + offs_t[:, None] * stride_okt, stride_okd
            else:
                if HAS_V_SCALE:
                    sc = tl.load(v_sc_ptr + b_idx * stride_vsb + h_idx * stride_vsh + offs_t * stride_vst, mask=mask_t, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                    acc_lo, acc_hi = acc_lo * sc[:, None], acc_hi * sc[:, None]
                out_base, s_od = out_v_ptr + b_idx * stride_ovb + h_idx * stride_ovh + offs_t[:, None] * stride_ovt, stride_ovd

            tl.store(out_base + offs_h[None, :] * s_od, acc_lo, mask=mask_th)
            tl.store(out_base + (offs_h[None, :] + half_dim) * s_od, acc_hi, mask=mask_th)

        if HAS_LOCAL and (block_start + BLOCK_N > t_hist):
            loc_t = offs_t - t_hist
            mask_lh = ((offs_t >= t_hist) & (offs_t < t_total))[:, None] & mask_h[None, :]
            if is_k:
                l_base = loc_k_ptr + b_idx * stride_lkb + h_idx * stride_lkh + loc_t[:, None] * stride_lkt
                o_base, s_ld, s_od = out_k_ptr + b_idx * stride_okb + h_idx * stride_okh + offs_t[:, None] * stride_okt, stride_lkd, stride_okd
            else:
                l_base = loc_v_ptr + b_idx * stride_lvb + h_idx * stride_lvh + loc_t[:, None] * stride_lvt
                o_base, s_ld, s_od = out_v_ptr + b_idx * stride_ovb + h_idx * stride_ovh + offs_t[:, None] * stride_ovt, stride_lvd, stride_ovd
            tl.store(o_base + offs_h[None, :] * s_od, tl.load(l_base + offs_h[None, :] * s_ld, mask=mask_lh, other=0.0), mask=mask_lh)
            tl.store(o_base + (offs_h[None, :] + half_dim) * s_od, tl.load(l_base + (offs_h[None, :] + half_dim) * s_ld, mask=mask_lh, other=0.0), mask=mask_lh)

    @triton.jit
    def _fused_write_probe_kernel(
        k_ptr, v_ptr, u_ptr, out_ptr, h_kv, t_len, head_dim, r_rank, start_pos, sink_tokens, sink_bonus,
        stride_kb, stride_kh, stride_kt, stride_kd, stride_vb, stride_vh, stride_vt, stride_vd,
        stride_uh, stride_ud, stride_ur, stride_ob, stride_oh, stride_ot,
        DECODE_PATH: tl.constexpr, SOFTPLUS_MODE: tl.constexpr, SINGLE_D_TILE: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_R: tl.constexpr, EVICT_SHARED: tl.constexpr, EVICT_STREAM: tl.constexpr,
    ):
        pid_t, pid_bh = tl.program_id(0), tl.program_id(1)
        b_idx, h_idx = pid_bh // h_kv, pid_bh % h_kv
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < r_rank
        u_base = u_ptr + h_idx * stride_uh
        d_limit = BLOCK_D if SINGLE_D_TILE else head_dim

        if DECODE_PATH:
            k_base = k_ptr + b_idx * stride_kb + h_idx * stride_kh + pid_t * stride_kt
            v_base = v_ptr + b_idx * stride_vb + h_idx * stride_vh + pid_t * stride_vt
            proj_acc, v_sq_acc = tl.zeros([BLOCK_R], dtype=tl.float32), tl.zeros([], dtype=tl.float32)
            for d0 in range(0, d_limit, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                mask_d = offs_d < head_dim
                k_vec = tl.load(k_base + offs_d * stride_kd, mask=mask_d, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                v_vec = tl.load(v_base + offs_d * stride_vd, mask=mask_d, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                u_mat = tl.load(u_base + offs_d[:, None] * stride_ud + offs_r[None, :] * stride_ur, mask=mask_d[:, None] & mask_r[None, :], other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32)
                proj_acc += tl.sum(k_vec[:, None] * u_mat, axis=0)
                v_sq_acc += tl.sum(v_vec * v_vec, axis=0)
            proj_0 = tl.sum(tl.where(offs_r == 0, proj_acc, 0.0), axis=0)
            r_axis: tl.constexpr = 0
        else:
            offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
            mask_t = offs_t < t_len
            k_base = k_ptr + b_idx * stride_kb + h_idx * stride_kh + offs_t[:, None] * stride_kt
            v_base = v_ptr + b_idx * stride_vb + h_idx * stride_vh + offs_t[:, None] * stride_vt
            proj_acc, v_sq_acc = tl.zeros([BLOCK_T, BLOCK_R], dtype=tl.float32), tl.zeros([BLOCK_T], dtype=tl.float32)
            for d0 in range(0, d_limit, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                mask_d = offs_d < head_dim
                mask_td = mask_t[:, None] & mask_d[None, :]
                k_tile = tl.load(k_base + offs_d[None, :] * stride_kd, mask=mask_td, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                v_tile = tl.load(v_base + offs_d[None, :] * stride_vd, mask=mask_td, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                u_mat = tl.load(u_base + offs_d[:, None] * stride_ud + offs_r[None, :] * stride_ur, mask=mask_d[:, None] & mask_r[None, :], other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32)
                proj_acc += tl.dot(k_tile, u_mat, input_precision="ieee")
                v_sq_acc += tl.sum(v_tile * v_tile, axis=1)
            proj_0 = tl.sum(tl.where(offs_r[None, :] == 0, proj_acc, 0.0), axis=1)
            r_axis: tl.constexpr = 1

        v_norm = tl.sqrt(v_sq_acc)
        if SOFTPLUS_MODE:
            dir_gate = tl.where(proj_0 > 20.0, proj_0, tl.where(proj_0 < -20.0, tl.exp(proj_0), tl.log(1.0 + tl.exp(proj_0))))
            pos_p = tl.maximum(proj_acc, 0.0)
            proj_norm = tl.sqrt(tl.sum(pos_p * pos_p, axis=r_axis))
            score = dir_gate * (1.0 + 0.25 * proj_norm) * tl.where(v_norm > 0.0, tl.sqrt(tl.maximum(v_norm, 1e-6)), 0.0)
        else:
            score = tl.sigmoid(proj_0) * tl.sqrt(tl.sum(proj_acc * proj_acc, axis=r_axis)) * v_norm

        if DECODE_PATH:
            if (sink_tokens > 0) and (start_pos + pid_t < sink_tokens):
                score = score + sink_bonus
            tl.store(out_ptr + b_idx * stride_ob + h_idx * stride_oh + pid_t * stride_ot, score)
        else:
            score = tl.where((sink_tokens > 0) & ((start_pos + offs_t) < sink_tokens), score + sink_bonus, score)
            tl.store(out_ptr + b_idx * stride_ob + h_idx * stride_oh + offs_t * stride_ot, score, mask=mask_t)

    @triton.jit
    def _fused_lexico_sdpa_kernel(
        q_ptr, k_idx_ptr, k_val_ptr, k_sc_ptr, v_idx_ptr, v_val_ptr, v_sc_ptr,
        dict_ptr, loc_k_ptr, loc_v_ptr, cos_ptr, sin_ptr,
        q_pe_ptr, k_pe_ptr, loc_k_pe_ptr,
        out_ptr, part_m_ptr, part_l_ptr,
        h_q, h_kv, gqa_group, t_hist, t_local, split_size, num_splits, m_atoms, n_atoms, half_dim, pe_dim, sm_scale,
        softcap, window_size,
        stride_qb, stride_qh, stride_qd,
        stride_kib, stride_kih, stride_kit, stride_kis,
        stride_kvb, stride_kvh, stride_kvt, stride_kvs,
        stride_ksb, stride_ksh, stride_kst,
        stride_vib, stride_vih, stride_vit, stride_vis,
        stride_vvb, stride_vvh, stride_vvt, stride_vvs,
        stride_vsb, stride_vsh, stride_vst,
        stride_da, stride_dd,
        stride_lkb, stride_lkh, stride_lkt, stride_lkd,
        stride_lvb, stride_lvh, stride_lvt, stride_lvd,
        stride_ct, stride_cd,
        stride_qpeb, stride_qpeh, stride_qped,
        stride_kpeb, stride_kpeh, stride_kpet, stride_kped,
        stride_lkpeb, stride_lkpeh, stride_lkpet, stride_lkped,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_mb, stride_mh, stride_ms,
        BLOCK_N: tl.constexpr, BLOCK_HALF: tl.constexpr, GQA_PAD: tl.constexpr,
        BLOCK_PE: tl.constexpr,
        HAS_K_SCALE: tl.constexpr, HAS_V_SCALE: tl.constexpr,
        APPLY_ROPE: tl.constexpr, HAS_LOCAL: tl.constexpr, CONTIG_DICT: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_MLA_PE: tl.constexpr, HAS_LOCAL_MLA_PE: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_WINDOW: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        EVICT_SHARED: tl.constexpr, EVICT_STREAM: tl.constexpr,
    ):
        """
        Split-K + GQA-Group-Shared Zero-HBM-Materialization FlashDecoding over sparse Lexico-compressed KV
        + optional local FP16 window, with optional asymmetric MLA RoPE tail (`HAS_MLA_PE`),
        Gemma-2/3 logit soft-capping (`HAS_SOFTCAP`), and sliding-window masking (`HAS_WINDOW`).
        """
        pid_bhkv = tl.program_id(0)
        pid_split = tl.program_id(1)
        b_idx = pid_bhkv // h_kv
        hkv_idx = pid_bhkv % h_kv

        offs_g = tl.arange(0, GQA_PAD)
        mask_g = offs_g < gqa_group
        hq_indices = hkv_idx * gqa_group + offs_g

        offs_h = tl.arange(0, BLOCK_HALF)
        if CONTIG_DICT:
            offs_h = tl.max_contiguous(tl.multiple_of(offs_h, BLOCK_HALF), BLOCK_HALF)
        mask_h = offs_h < half_dim
        mask_gh = mask_g[:, None] & mask_h[None, :]

        q_base = q_ptr + b_idx * stride_qb + hq_indices[:, None] * stride_qh
        dot_dt = tl.bfloat16 if USE_BF16_DOT else tl.float16
        q_lo = tl.load(q_base + offs_h[None, :] * stride_qd, mask=mask_gh, other=0.0).to(dot_dt)
        q_hi = tl.load(q_base + (offs_h[None, :] + half_dim) * stride_qd, mask=mask_gh, other=0.0).to(dot_dt)

        if HAS_MLA_PE:
            offs_pe = tl.arange(0, BLOCK_PE)
            mask_pe = offs_pe < pe_dim
            mask_gpe = mask_g[:, None] & mask_pe[None, :]
            q_pe = tl.load(
                q_pe_ptr + b_idx * stride_qpeb + hq_indices[:, None] * stride_qpeh + offs_pe[None, :] * stride_qped,
                mask=mask_gpe,
                other=0.0,
            ).to(dot_dt)
            k_pe_head = k_pe_ptr + b_idx * stride_kpeb + hkv_idx * stride_kpeh

        m_i = tl.full([GQA_PAD], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([GQA_PAD], dtype=tl.float32)
        acc_lo = tl.zeros([GQA_PAD, BLOCK_HALF], dtype=tl.float32)
        acc_hi = tl.zeros([GQA_PAD, BLOCK_HALF], dtype=tl.float32)

        d_rs = (2 * BLOCK_HALF) if CONTIG_DICT else stride_da
        d_cs = 1 if CONTIG_DICT else stride_dd
        offs_n_rel = tl.arange(0, BLOCK_N)

        t_total = t_hist + (t_local if HAS_LOCAL else 0)
        win_start = tl.maximum(0, t_total - window_size) if HAS_WINDOW else 0
        split_start = tl.maximum(pid_split * split_size, win_start)
        split_end = tl.minimum(pid_split * split_size + split_size, t_total)

        # Pass 1: Compressed Lexico history in [hist_start, hist_end)
        hist_start = tl.minimum(split_start, t_hist)
        hist_end = tl.minimum(split_end, t_hist)

        k_idx_head = k_idx_ptr + b_idx * stride_kib + hkv_idx * stride_kih
        k_val_head = k_val_ptr + b_idx * stride_kvb + hkv_idx * stride_kvh
        v_idx_head = v_idx_ptr + b_idx * stride_vib + hkv_idx * stride_vih
        v_val_head = v_val_ptr + b_idx * stride_vvb + hkv_idx * stride_vvh
        if HAS_K_SCALE:
            k_sc_head = k_sc_ptr + b_idx * stride_ksb + hkv_idx * stride_ksh
        if HAS_V_SCALE:
            v_sc_head = v_sc_ptr + b_idx * stride_vsb + hkv_idx * stride_vsh

        for start_t in range(hist_start, hist_end, BLOCK_N):
            offs_t = start_t + offs_n_rel
            mask_t = offs_t < hist_end
            mask_th = mask_t[:, None] & mask_h[None, :]

            k_lo = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)
            k_hi = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)
            for k_step in range(m_atoms):
                a_idx = tl.load(k_idx_head + offs_t * stride_kit + k_step * stride_kis, mask=mask_t, other=0, eviction_policy=EVICT_STREAM).to(tl.int32)
                c_val = tl.load(k_val_head + offs_t * stride_kvt + k_step * stride_kvs, mask=mask_t, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                valid_a = (a_idx >= 0) & (a_idx < n_atoms)
                safe_a = tl.where(valid_a, a_idx, 0)
                c_val = tl.where(valid_a, c_val, 0.0)
                base_d = dict_ptr + safe_a[:, None] * d_rs
                k_lo += tl.load(base_d + offs_h[None, :] * d_cs, mask=mask_th, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * c_val[:, None]
                k_hi += tl.load(base_d + (offs_h[None, :] + half_dim) * d_cs, mask=mask_th, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * c_val[:, None]

            if HAS_K_SCALE:
                ksc = tl.load(k_sc_head + offs_t * stride_kst, mask=mask_t, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                k_lo = k_lo * ksc[:, None]
                k_hi = k_hi * ksc[:, None]
            if APPLY_ROPE:
                rc = tl.load(cos_ptr + offs_t[:, None] * stride_ct + offs_h[None, :] * stride_cd, mask=mask_th, other=1.0, eviction_policy=EVICT_SHARED).to(tl.float32)
                rs = tl.load(sin_ptr + offs_t[:, None] * stride_ct + offs_h[None, :] * stride_cd, mask=mask_th, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32)
                k_lo_r = k_lo * rc - k_hi * rs
                k_hi_r = k_hi * rc + k_lo * rs
                k_lo, k_hi = k_lo_r, k_hi_r

            # [GQA_PAD, BLOCK_HALF] @ [BLOCK_HALF, BLOCK_N] -> [GQA_PAD, BLOCK_N] on FP16/BF16 Tensor Cores (FP32 accum)
            qk_raw = (
                tl.dot(q_lo, tl.trans(k_lo.to(dot_dt)), out_dtype=tl.float32)
                + tl.dot(q_hi, tl.trans(k_hi.to(dot_dt)), out_dtype=tl.float32)
            )
            if HAS_MLA_PE:
                k_pe_tile = tl.load(
                    k_pe_head + offs_t[:, None] * stride_kpet + offs_pe[None, :] * stride_kped,
                    mask=mask_t[:, None] & mask_pe[None, :],
                    other=0.0,
                    eviction_policy=EVICT_STREAM,
                ).to(dot_dt)
                qk_raw = qk_raw + tl.dot(q_pe, tl.trans(k_pe_tile), out_dtype=tl.float32)
            qk = qk_raw * sm_scale
            if HAS_SOFTCAP:
                x_cap = tl.minimum(tl.maximum(qk / softcap, -20.0), 20.0)
                e2x = tl.exp(2.0 * x_cap)
                qk = softcap * ((e2x - 1.0) / (e2x + 1.0))
            qk = tl.where(mask_t[None, :], qk, -1.0e30)

            m_blk = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_t[None, :], tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_lo = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)
            v_hi = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)
            for k_step in range(m_atoms):
                a_idx = tl.load(v_idx_head + offs_t * stride_vit + k_step * stride_vis, mask=mask_t, other=0, eviction_policy=EVICT_STREAM).to(tl.int32)
                c_val = tl.load(v_val_head + offs_t * stride_vvt + k_step * stride_vvs, mask=mask_t, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                valid_a = (a_idx >= 0) & (a_idx < n_atoms)
                safe_a = tl.where(valid_a, a_idx, 0)
                c_val = tl.where(valid_a, c_val, 0.0)
                base_d = dict_ptr + safe_a[:, None] * d_rs
                v_lo += tl.load(base_d + offs_h[None, :] * d_cs, mask=mask_th, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * c_val[:, None]
                v_hi += tl.load(base_d + (offs_h[None, :] + half_dim) * d_cs, mask=mask_th, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * c_val[:, None]

            if HAS_V_SCALE:
                vsc = tl.load(v_sc_head + offs_t * stride_vst, mask=mask_t, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
                v_lo = v_lo * vsc[:, None]
                v_hi = v_hi * vsc[:, None]

            p_dt = p.to(dot_dt)
            acc_lo = acc_lo * alpha[:, None] + tl.dot(p_dt, v_lo.to(dot_dt), out_dtype=tl.float32)
            acc_hi = acc_hi * alpha[:, None] + tl.dot(p_dt, v_hi.to(dot_dt), out_dtype=tl.float32)
            m_i = m_new

        # Pass 2: Optional uncompressed local FP16 sliding window in [loc_start, loc_end)
        if HAS_LOCAL:
            loc_start = tl.maximum(split_start - t_hist, 0)
            loc_end = tl.maximum(split_end - t_hist, 0)
            lk_head = loc_k_ptr + b_idx * stride_lkb + hkv_idx * stride_lkh
            lv_head = loc_v_ptr + b_idx * stride_lvb + hkv_idx * stride_lvh
            if HAS_MLA_PE:
                lk_pe_head = loc_k_pe_ptr + b_idx * stride_lkpeb + hkv_idx * stride_lkpeh
            for start_l in range(loc_start, loc_end, BLOCK_N):
                offs_l = start_l + offs_n_rel
                mask_l = offs_l < loc_end
                mask_lh = mask_l[:, None] & mask_h[None, :]
                lk_base = lk_head + offs_l[:, None] * stride_lkt
                lk_lo = tl.load(lk_base + offs_h[None, :] * stride_lkd, mask=mask_lh, other=0.0, eviction_policy=EVICT_STREAM).to(dot_dt)
                lk_hi = tl.load(lk_base + (offs_h[None, :] + half_dim) * stride_lkd, mask=mask_lh, other=0.0, eviction_policy=EVICT_STREAM).to(dot_dt)

                qk_raw = (
                    tl.dot(q_lo, tl.trans(lk_lo), out_dtype=tl.float32)
                    + tl.dot(q_hi, tl.trans(lk_hi), out_dtype=tl.float32)
                )
                if HAS_LOCAL_MLA_PE:
                    lk_pe_tile = tl.load(
                        lk_pe_head + offs_l[:, None] * stride_lkpet + offs_pe[None, :] * stride_lkped,
                        mask=mask_l[:, None] & mask_pe[None, :],
                        other=0.0,
                        eviction_policy=EVICT_STREAM,
                    ).to(dot_dt)
                    qk_raw = qk_raw + tl.dot(q_pe, tl.trans(lk_pe_tile), out_dtype=tl.float32)
                qk = qk_raw * sm_scale
                if HAS_SOFTCAP:
                    x_cap = tl.minimum(tl.maximum(qk / softcap, -20.0), 20.0)
                    e2x = tl.exp(2.0 * x_cap)
                    qk = softcap * ((e2x - 1.0) / (e2x + 1.0))
                qk = tl.where(mask_l[None, :], qk, -1.0e30)
                m_blk = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_blk)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(mask_l[None, :], tl.exp(qk - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)

                lv_base = lv_head + offs_l[:, None] * stride_lvt
                lv_lo = tl.load(lv_base + offs_h[None, :] * stride_lvd, mask=mask_lh, other=0.0, eviction_policy=EVICT_STREAM).to(dot_dt)
                lv_hi = tl.load(lv_base + (offs_h[None, :] + half_dim) * stride_lvd, mask=mask_lh, other=0.0, eviction_policy=EVICT_STREAM).to(dot_dt)
                p_dt = p.to(dot_dt)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_dt, lv_lo, out_dtype=tl.float32)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_dt, lv_hi, out_dtype=tl.float32)
                m_i = m_new

        out_base = out_ptr + b_idx * stride_ob + hq_indices[:, None] * stride_oh + pid_split * stride_os
        if SPLIT_K:
            tl.store(out_base + offs_h[None, :] * stride_od, acc_lo, mask=mask_gh)
            tl.store(out_base + (offs_h[None, :] + half_dim) * stride_od, acc_hi, mask=mask_gh)
            ml_off = b_idx * stride_mb + hq_indices * stride_mh + pid_split * stride_ms
            tl.store(part_m_ptr + ml_off, m_i, mask=mask_g)
            tl.store(part_l_ptr + ml_off, l_i, mask=mask_g)
        else:
            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            tl.store(out_base + offs_h[None, :] * stride_od, acc_lo * inv_l[:, None], mask=mask_gh)
            tl.store(out_base + (offs_h[None, :] + half_dim) * stride_od, acc_hi * inv_l[:, None], mask=mask_gh)

    @triton.jit
    def _fused_lexico_sdpa_reduce_kernel(
        part_o_ptr, part_m_ptr, part_l_ptr, out_ptr,
        h_q, num_splits, half_dim,
        stride_pob, stride_poh, stride_pos, stride_pod,
        stride_mb, stride_mh, stride_ms,
        stride_ob, stride_oh, stride_od,
        SPLITS_PAD: tl.constexpr, BLOCK_HALF: tl.constexpr,
    ):
        """Stage-2 log-sum-exp reduction across Split-K FlashDecoding partitions."""
        pid_bh = tl.program_id(0)
        b_idx = pid_bh // h_q
        hq_idx = pid_bh % h_q

        offs_s = tl.arange(0, SPLITS_PAD)
        mask_s = offs_s < num_splits
        offs_h = tl.arange(0, BLOCK_HALF)
        mask_h = offs_h < half_dim
        mask_sh = mask_s[:, None] & mask_h[None, :]

        ml_base = b_idx * stride_mb + hq_idx * stride_mh + offs_s * stride_ms
        m_s = tl.load(part_m_ptr + ml_base, mask=mask_s, other=-1.0e30).to(tl.float32)
        l_s = tl.load(part_l_ptr + ml_base, mask=mask_s, other=0.0).to(tl.float32)

        m_global = tl.max(m_s, axis=0)
        scale_s = tl.where(mask_s & (l_s > 0.0), tl.exp(m_s - m_global), 0.0)
        l_global = tl.sum(l_s * scale_s, axis=0)
        inv_l = tl.where(l_global > 0.0, 1.0 / l_global, 0.0)

        po_base = part_o_ptr + b_idx * stride_pob + hq_idx * stride_poh + offs_s[:, None] * stride_pos
        po_lo = tl.load(po_base + offs_h[None, :] * stride_pod, mask=mask_sh, other=0.0).to(tl.float32)
        po_hi = tl.load(po_base + (offs_h[None, :] + half_dim) * stride_pod, mask=mask_sh, other=0.0).to(tl.float32)

        out_lo = tl.sum(po_lo * scale_s[:, None], axis=0) * inv_l
        out_hi = tl.sum(po_hi * scale_s[:, None], axis=0) * inv_l

        out_base = out_ptr + b_idx * stride_ob + hq_idx * stride_oh
        tl.store(out_base + offs_h * stride_od, out_lo, mask=mask_h)
        tl.store(out_base + (offs_h + half_dim) * stride_od, out_hi, mask=mask_h)


def _unwrap_values_and_scale(values: torch.Tensor, scale: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    raw = torch.Tensor._make_subclass(torch.Tensor, values) if type(values) is not torch.Tensor else values
    return raw, (scale if scale is not None else getattr(values, "scale", None))


def _pytorch_lexico_reconstruct(
    indices: torch.Tensor, raw_vals: torch.Tensor, d_layer_t: torch.Tensor, m: int,
    scale: Optional[torch.Tensor], rope_cos: Optional[torch.Tensor], rope_sin: Optional[torch.Tensor], dtype: torch.dtype,
) -> torch.Tensor:
    orig_shape = indices.shape[:-1]
    n_atoms = int(d_layer_t.shape[0])
    head_dim = int(d_layer_t.shape[1])
    if n_atoms == 0 or m <= 0:
        return torch.zeros(orig_shape + (head_dim,), device=indices.device, dtype=dtype)
    idx_m = indices[..., :m].long()
    val_m = raw_vals[..., :m].to(torch.float32)
    valid = (idx_m >= 0) & (idx_m < n_atoms)
    safe_idx = idx_m.clamp(0, n_atoms - 1)
    val_m = torch.where(valid, val_m, torch.zeros_like(val_m))
    if scale is not None:
        val_m = val_m * scale.reshape(orig_shape + (1,)).to(torch.float32)
    x_hat = (F.embedding(safe_idx, d_layer_t.to(torch.float32)) * val_m.unsqueeze(-1)).sum(dim=-2)
    if rope_cos is not None and rope_sin is not None and len(orig_shape) >= 1:
        t_len, half = int(orig_shape[-1]), int(x_hat.shape[-1]) // 2
        c_h = rope_cos[:t_len, :half].to(device=x_hat.device, dtype=torch.float32)
        s_h = rope_sin[:t_len, :half].to(device=x_hat.device, dtype=torch.float32)
        x_lo, x_hi = x_hat[..., :half], x_hat[..., half:]
        x_hat = torch.cat((x_lo * c_h - x_hi * s_h, x_hi * c_h + x_lo * s_h), dim=-1)
    return x_hat.to(dtype=dtype)


def triton_lexico_reconstruct(
    indices: torch.Tensor, values: torch.Tensor, d_layer_t: torch.Tensor,
    active_atoms: Optional[int] = None, scale: Optional[torch.Tensor] = None,
    rope_cos: Optional[torch.Tensor] = None, rope_sin: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Reconstructs `[..., head_dim]` vectors from sparse dictionary atoms (+ optional half-split RoPE)."""
    orig_shape, s_total = indices.shape[:-1], int(indices.shape[-1])
    raw_vals, sc_tensor = _unwrap_values_and_scale(values, scale)
    s_eff = min(s_total, int(raw_vals.shape[-1]))
    m = s_eff if active_atoms is None else max(0, min(int(active_atoms), s_eff))
    n_atoms, head_dim = int(d_layer_t.shape[0]), int(d_layer_t.shape[1])
    half_dim = head_dim // 2
    dtype = out_dtype if out_dtype is not None else d_layer_t.dtype

    n_vecs = 1
    for dim in orig_shape:
        n_vecs *= int(dim)
    if n_vecs == 0 or m == 0 or n_atoms == 0:
        return torch.zeros(orig_shape + (head_dim,), device=indices.device, dtype=dtype)

    apply_rope = rope_cos is not None and rope_sin is not None and len(orig_shape) >= 1
    seq_len = int(orig_shape[-1]) if apply_rope else 1
    rope_bounds_ok = (
        not apply_rope
        or (int(rope_cos.shape[0]) >= seq_len and int(rope_cos.shape[1]) >= half_dim
            and int(rope_sin.shape[0]) >= seq_len and int(rope_sin.shape[1]) >= half_dim)
    )
    if not can_use_triton(indices) or head_dim % 2 != 0 or not rope_bounds_ok:
        return _pytorch_lexico_reconstruct(indices, raw_vals, d_layer_t, m, sc_tensor, rope_cos, rope_sin, dtype)

    idx_2d = indices.view(n_vecs, s_total) if indices.is_contiguous() else indices.contiguous().view(n_vecs, s_total)
    val_2d = raw_vals.view(n_vecs, int(raw_vals.shape[-1])) if (raw_vals.stride(-1) == 1 and raw_vals.is_contiguous()) else raw_vals.contiguous().view(n_vecs, int(raw_vals.shape[-1]))
    has_scale = sc_tensor is not None
    sc_1d = (sc_tensor.view(n_vecs) if sc_tensor.is_contiguous() else sc_tensor.contiguous().view(n_vecs)) if has_scale else d_layer_t
    stride_sn = sc_1d.stride(0) if has_scale else 0

    c_ptr, s_ptr = (rope_cos, rope_sin) if apply_rope else (d_layer_t, d_layer_t)
    stride_ct, stride_cd = (rope_cos.stride(0), rope_cos.stride(1)) if apply_rope else (0, 0)

    out_2d = torch.empty((n_vecs, head_dim), device=indices.device, dtype=dtype)
    cfg = _cached_live_config(indices.device, "lexico_reconstruct", n_vecs, head_dim, d_layer_t.data_ptr() % 16 == 0)
    block_n, block_half = cfg["BLOCK_N"], max(16, _next_pow2(half_dim))
    contig_dict = (d_layer_t.stride(1) == 1) and (d_layer_t.stride(0) == head_dim) and (half_dim == block_half)

    _lexico_reconstruct_kernel[(triton.cdiv(n_vecs, block_n),)](
        idx_2d, val_2d, sc_1d, d_layer_t, c_ptr, s_ptr, out_2d, n_vecs, seq_len, m, n_atoms, half_dim,
        idx_2d.stride(0), idx_2d.stride(1), val_2d.stride(0), val_2d.stride(1), stride_sn,
        d_layer_t.stride(0), d_layer_t.stride(1), stride_ct, stride_cd, out_2d.stride(0), out_2d.stride(1),
        HAS_SCALE=has_scale, APPLY_ROPE=apply_rope, CONTIG_DICT=contig_dict, BLOCK_N=block_n, BLOCK_HALF=block_half,
        EVICT_SHARED=cfg["evict_shared"], EVICT_STREAM=cfg["evict_stream"], **cfg["launch_kwargs"],
    )
    return out_2d.view(orig_shape + (head_dim,))


def triton_fused_kv_lexico_materialize(
    k_idx: torch.Tensor, k_val: torch.Tensor, k_scale: Optional[torch.Tensor],
    v_idx: torch.Tensor, v_val: torch.Tensor, v_scale: Optional[torch.Tensor],
    d_layer_t: torch.Tensor, local_k: Optional[torch.Tensor] = None, local_v: Optional[torch.Tensor] = None,
    active_atoms: Optional[int] = None, rope_cos: Optional[torch.Tensor] = None, rope_sin: Optional[torch.Tensor] = None,
    out_k: Optional[torch.Tensor] = None, out_v: Optional[torch.Tensor] = None, out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch multi-head K+V Lexico materializer (`[B, H_lex, T_hist + T_local, D]`)."""
    bsz, h_lex, t_hist, s_total = map(int, k_idx.shape)
    k_raw, k_sc = _unwrap_values_and_scale(k_val, k_scale)
    v_raw, v_sc = _unwrap_values_and_scale(v_val, v_scale)
    s_eff = min(s_total, int(v_idx.shape[-1]), int(k_raw.shape[-1]), int(v_raw.shape[-1]))
    m = s_eff if active_atoms is None else max(0, min(int(active_atoms), s_eff))
    n_atoms, head_dim = int(d_layer_t.shape[0]), int(d_layer_t.shape[1])
    half_dim = head_dim // 2
    has_local = local_k is not None and local_v is not None and int(local_k.shape[-2]) > 0
    t_local = int(local_k.shape[-2]) if has_local else 0
    t_total = t_hist + t_local

    dtype = out_k.dtype if out_k is not None else (out_dtype or (local_k.dtype if local_k is not None else d_layer_t.dtype))
    if out_k is None:
        out_k = torch.empty((bsz, h_lex, t_total, head_dim), device=k_idx.device, dtype=dtype)
    if out_v is None:
        out_v = torch.empty((bsz, h_lex, t_total, head_dim), device=v_idx.device, dtype=dtype)
    if bsz == 0 or h_lex == 0 or t_total == 0:
        return out_k, out_v

    apply_rope = rope_cos is not None and rope_sin is not None and t_hist > 0
    rope_bounds_ok = (
        not apply_rope
        or (int(rope_cos.shape[0]) >= t_hist and int(rope_cos.shape[1]) >= half_dim
            and int(rope_sin.shape[0]) >= t_hist and int(rope_sin.shape[1]) >= half_dim)
    )
    if m == 0 or n_atoms == 0 or not can_use_triton(k_idx) or head_dim % 2 != 0 or not rope_bounds_ok:
        if t_hist > 0:
            if m == 0 or n_atoms == 0:
                out_k[:, :, :t_hist, :].zero_()
                out_v[:, :, :t_hist, :].zero_()
            else:
                out_k[:, :, :t_hist, :] = _pytorch_lexico_reconstruct(k_idx, k_raw, d_layer_t, m, k_sc, rope_cos, rope_sin, dtype)
                out_v[:, :, :t_hist, :] = _pytorch_lexico_reconstruct(v_idx, v_raw, d_layer_t, m, v_sc, None, None, dtype)
        if has_local:
            out_k[:, :, t_hist:t_total, :] = local_k.to(dtype=dtype)
            out_v[:, :, t_hist:t_total, :] = local_v.to(dtype=dtype)
        return out_k, out_v

    has_k_sc, has_v_sc = k_sc is not None, v_sc is not None
    k_sc_3d = (k_sc.squeeze(-1) if k_sc.ndim == 4 else k_sc) if has_k_sc else d_layer_t
    v_sc_3d = (v_sc.squeeze(-1) if v_sc.ndim == 4 else v_sc) if has_v_sc else d_layer_t
    ks_strides, vs_strides = (k_sc_3d.stride() if has_k_sc else (0, 0, 0)), (v_sc_3d.stride() if has_v_sc else (0, 0, 0))
    c_ptr, s_ptr = (rope_cos, rope_sin) if apply_rope else (d_layer_t, d_layer_t)
    stride_ct, stride_cd = (rope_cos.stride(0), rope_cos.stride(1)) if apply_rope else (0, 0)
    lk_ptr, lv_ptr = (local_k, local_v) if has_local else (d_layer_t, d_layer_t)
    lk_strides, lv_strides = (local_k.stride() if has_local else (0, 0, 0, 0)), (local_v.stride() if has_local else (0, 0, 0, 0))

    cfg = _cached_live_config(k_idx.device, "fused_kv_materialize", bsz * h_lex * t_total, head_dim, d_layer_t.data_ptr() % 16 == 0)
    block_n, block_half = cfg["BLOCK_N"], max(16, _next_pow2(half_dim))
    contig_dict = (d_layer_t.stride(1) == 1) and (d_layer_t.stride(0) == head_dim) and (half_dim == block_half)

    _fused_kv_materialize_kernel[(triton.cdiv(t_total, block_n), bsz * h_lex, 2)](
        k_idx, k_raw, k_sc_3d, v_idx, v_raw, v_sc_3d, d_layer_t, lk_ptr, lv_ptr, c_ptr, s_ptr, out_k, out_v,
        h_lex, t_hist, t_total, m, n_atoms, half_dim, *k_idx.stride(), *k_raw.stride(), *ks_strides,
        *v_idx.stride(), *v_raw.stride(), *vs_strides, *d_layer_t.stride(), *lk_strides, *lv_strides,
        stride_ct, stride_cd, *out_k.stride(), *out_v.stride(), BLOCK_HALF=block_half, BLOCK_N=block_n,
        HAS_K_SCALE=has_k_sc, HAS_V_SCALE=has_v_sc, APPLY_ROPE=apply_rope, HAS_LOCAL=has_local, CONTIG_DICT=contig_dict,
        EVICT_SHARED=cfg["evict_shared"], EVICT_STREAM=cfg["evict_stream"], **cfg["launch_kwargs"],
    )
    return out_k, out_v


def _pytorch_write_probe(
    key_states: torch.Tensor, value_states: torch.Tensor, u_q_layer: torch.Tensor,
    start_pos: int, sink_tokens: int, sink_bonus: float, softplus_mode: bool,
) -> torch.Tensor:
    proj = torch.einsum("bhtd,hdr->bhtr", key_states.float(), u_q_layer.float())
    v_norm = torch.linalg.vector_norm(value_states.float(), ord=2, dim=-1)
    if softplus_mode:
        v_factor = torch.where(v_norm > 0, v_norm.clamp(min=1e-6).sqrt(), torch.zeros_like(v_norm))
        scores = F.softplus(proj[..., 0]) * (1.0 + 0.25 * torch.linalg.vector_norm(F.relu(proj), ord=2, dim=-1)) * v_factor
    else:
        scores = torch.sigmoid(proj[..., 0]) * torch.linalg.vector_norm(proj, ord=2, dim=-1) * v_norm
    if sink_tokens > 0 and start_pos < sink_tokens:
        sink_end = min(int(key_states.shape[-2]), max(0, sink_tokens - start_pos))
        if sink_end > 0:
            scores[:, :, :sink_end] = scores[:, :, :sink_end] + float(sink_bonus)
    return scores


def triton_fused_write_probe(
    key_states: torch.Tensor, value_states: torch.Tensor, u_q_layer: torch.Tensor,
    start_pos: int = 0, sink_tokens: int = 4, sink_bonus: float = 100.0, softplus_mode: bool = True,
) -> torch.Tensor:
    """Single-launch fused write-time directional subspace importance scorer (`[B, H, T]` in `float32`)."""
    bsz, h_kv, t_len, head_dim = map(int, key_states.shape)
    if tuple(value_states.shape) != (bsz, h_kv, t_len, head_dim):
        raise ValueError(f"value_states shape {tuple(value_states.shape)} must match key_states {tuple(key_states.shape)}.")
    if int(u_q_layer.shape[0]) != h_kv or int(u_q_layer.shape[1]) != head_dim:
        raise ValueError(f"u_q_layer shape {tuple(u_q_layer.shape)} incompatible with (h_kv={h_kv}, head_dim={head_dim}).")
    r_rank = int(u_q_layer.shape[-1])
    if bsz == 0 or h_kv == 0 or t_len == 0:
        return torch.zeros((bsz, h_kv, t_len), device=key_states.device, dtype=torch.float32)
    if not can_use_triton(key_states) or r_rank == 0 or r_rank > 64:
        return _pytorch_write_probe(key_states, value_states, u_q_layer, int(start_pos), int(sink_tokens), float(sink_bonus), bool(softplus_mode))

    out = torch.empty((bsz, h_kv, t_len), device=key_states.device, dtype=torch.float32)
    cfg = _cached_live_config(key_states.device, "fused_write_probe", t_len, head_dim, key_states.data_ptr() % 16 == 0)
    block_d, block_r = min(128, max(16, _next_pow2(head_dim))), max(16, _next_pow2(r_rank))
    decode_path = t_len < 16
    block_t = 1 if decode_path else max(16, cfg["BLOCK_N"])
    grid = (t_len if decode_path else triton.cdiv(t_len, block_t), bsz * h_kv)

    _fused_write_probe_kernel[grid](
        key_states, value_states, u_q_layer, out, h_kv, t_len, head_dim, r_rank, int(start_pos), int(sink_tokens), float(sink_bonus),
        *key_states.stride(), *value_states.stride(), *u_q_layer.stride(), *out.stride(),
        DECODE_PATH=decode_path, SOFTPLUS_MODE=bool(softplus_mode), SINGLE_D_TILE=(head_dim <= block_d),
        BLOCK_T=block_t, BLOCK_D=block_d, BLOCK_R=block_r,
        EVICT_SHARED=cfg["evict_shared"], EVICT_STREAM=cfg["evict_stream"], **cfg["launch_kwargs"],
    )
    return out


def triton_fused_lexico_sdpa(
    q: torch.Tensor,
    k_idx: torch.Tensor,
    k_val: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    v_idx: torch.Tensor,
    v_val: torch.Tensor,
    v_scale: Optional[torch.Tensor],
    d_layer_t: torch.Tensor,
    local_k: Optional[torch.Tensor] = None,
    local_v: Optional[torch.Tensor] = None,
    active_atoms: Optional[int] = None,
    rope_cos: Optional[torch.Tensor] = None,
    rope_sin: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    num_splits: Optional[int] = None,
    q_pe: Optional[torch.Tensor] = None,
    k_pe: Optional[torch.Tensor] = None,
    local_k_pe: Optional[torch.Tensor] = None,
    logit_softcap: float = 0.0,
    window_size: int = 0,
) -> torch.Tensor:
    """
    Split-K + GQA-Group-Shared Zero-HBM-Materialization FlashDecoding over sparse Lexico-compressed KV
    + optional local FP16 window.
    Computes `SDPA(q, K_reconstructed, V_reconstructed)` for single-token decode `q: [B, H_q, 1, D]`
    with GQA sharing (`H_q % H_kv == 0`) directly in SRAM registers without allocating `[B, H_kv, T, D]`.

    Universal architecture extensions (zero overhead when unused via `tl.constexpr`):
    - `q_pe` (`[B, H_q, 1, D_pe]`), `k_pe` (`[B, 1 or H_kv, T_hist, D_pe]`), optional `local_k_pe`:
      fuses DeepSeek-V2/V3 & EKA-1 asymmetric MLA (`d_k = D + D_pe`, `d_v = D`) in one pass.
    - `logit_softcap > 0`: Gemma-2/3 `softcap * tanh(score / softcap)`.
    - `window_size > 0`: Mistral/Gemma sliding-window attention (skips out-of-window HBM tiles).
    """
    if q.ndim != 4 or int(q.shape[2]) != 1:
        raise ValueError(f"triton_fused_lexico_sdpa expects decode q [B, H_q, 1, D], got {tuple(q.shape)}.")
    bsz, h_q, _, head_dim = map(int, q.shape)
    _, h_kv, t_hist, s_total = map(int, k_idx.shape)
    if h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"GQA mismatch: h_q={h_q} must be divisible by h_kv={h_kv}.")
    gqa_group = h_q // h_kv
    has_mla_pe = q_pe is not None and k_pe is not None
    pe_dim = int(q_pe.shape[-1]) if has_mla_pe else 0
    scale_f = float(1.0 / math.sqrt(head_dim + pe_dim)) if sm_scale is None else float(sm_scale)
    has_softcap = float(logit_softcap) > 0.0
    has_window = int(window_size) > 0

    k_raw, k_sc = _unwrap_values_and_scale(k_val, k_scale)
    v_raw, v_sc = _unwrap_values_and_scale(v_val, v_scale)
    s_eff = min(s_total, int(v_idx.shape[-1]), int(k_raw.shape[-1]), int(v_raw.shape[-1]))
    m = s_eff if active_atoms is None else max(0, min(int(active_atoms), s_eff))
    n_atoms = int(d_layer_t.shape[0])
    half_dim = head_dim // 2

    has_local = local_k is not None and local_v is not None and int(local_k.shape[-2]) > 0
    t_local = int(local_k.shape[-2]) if has_local else 0
    t_total = t_hist + t_local
    if bsz == 0 or h_q == 0 or t_total == 0:
        return torch.zeros_like(q)

    apply_rope = rope_cos is not None and rope_sin is not None and t_hist > 0
    rope_bounds_ok = (
        not apply_rope
        or (int(rope_cos.shape[0]) >= t_hist and int(rope_cos.shape[1]) >= half_dim
            and int(rope_sin.shape[0]) >= t_hist and int(rope_sin.shape[1]) >= half_dim)
    )
    all_same_dev = (
        k_idx.device == q.device
        and k_raw.device == q.device
        and v_idx.device == q.device
        and v_raw.device == q.device
        and d_layer_t.device == q.device
        and (local_k is None or local_k.device == q.device)
        and (local_v is None or local_v.device == q.device)
        and (rope_cos is None or rope_cos.device == q.device)
        and (rope_sin is None or rope_sin.device == q.device)
    )
    if not all_same_dev or not can_use_triton(q) or head_dim % 2 != 0 or m == 0 or n_atoms == 0 or not rope_bounds_ok:
        k_full, v_full = triton_fused_kv_lexico_materialize(
            k_idx, k_raw, k_sc, v_idx, v_raw, v_sc, d_layer_t,
            local_k=local_k, local_v=local_v, active_atoms=m,
            rope_cos=rope_cos, rope_sin=rope_sin, out_dtype=q.dtype,
        )
        q_eff = q
        if has_mla_pe:
            k_pe_hist = k_pe.expand(bsz, h_kv, t_hist, pe_dim) if int(k_pe.shape[1]) == 1 else k_pe
            if has_local:
                lk_pe_t = (
                    local_k_pe.expand(bsz, h_kv, t_local, pe_dim)
                    if (local_k_pe is not None and int(local_k_pe.shape[1]) == 1)
                    else (local_k_pe if local_k_pe is not None else torch.zeros((bsz, h_kv, t_local, pe_dim), device=q.device, dtype=q.dtype))
                )
                k_pe_full = torch.cat([k_pe_hist, lk_pe_t], dim=-2)
            else:
                k_pe_full = k_pe_hist
            q_eff = torch.cat([q, q_pe.to(q.dtype)], dim=-1)
            k_full = torch.cat([k_full, k_pe_full.to(q.dtype)], dim=-1)
        if has_window and t_total > int(window_size):
            k_full = k_full[:, :, -int(window_size):, :]
            v_full = v_full[:, :, -int(window_size):, :]
        if gqa_group > 1:
            k_full = k_full.repeat_interleave(gqa_group, dim=1)
            v_full = v_full.repeat_interleave(gqa_group, dim=1)
        if has_softcap:
            scores = torch.matmul(q_eff.float(), k_full.transpose(-1, -2).float()) * scale_f
            scores = float(logit_softcap) * torch.tanh(scores / float(logit_softcap))
            return torch.matmul(F.softmax(scores, dim=-1).to(q.dtype), v_full)
        return F.scaled_dot_product_attention(q_eff, k_full, v_full, scale=scale_f)

    q_3d = q.squeeze(2)  # [B, H_q, D]
    out_3d = torch.empty_like(q_3d)
    has_k_sc, has_v_sc = k_sc is not None, v_sc is not None
    k_sc_3d = (k_sc.squeeze(-1) if k_sc.ndim == 4 else k_sc) if has_k_sc else d_layer_t
    v_sc_3d = (v_sc.squeeze(-1) if v_sc.ndim == 4 else v_sc) if has_v_sc else d_layer_t
    ks_strides = k_sc_3d.stride() if has_k_sc else (0, 0, 0)
    vs_strides = v_sc_3d.stride() if has_v_sc else (0, 0, 0)
    c_ptr, s_ptr = (rope_cos, rope_sin) if apply_rope else (d_layer_t, d_layer_t)
    stride_ct, stride_cd = (rope_cos.stride(0), rope_cos.stride(1)) if apply_rope else (0, 0)
    lk_ptr, lv_ptr = (local_k, local_v) if has_local else (d_layer_t, d_layer_t)
    lk_strides = local_k.stride() if has_local else (0, 0, 0, 0)
    lv_strides = local_v.stride() if has_local else (0, 0, 0, 0)

    if has_mla_pe:
        q_pe_3d = q_pe.squeeze(2)
        qpe_strides = q_pe_3d.stride()
        kpe_strides = (k_pe.stride(0), 0 if int(k_pe.shape[1]) == 1 else k_pe.stride(1), k_pe.stride(2), k_pe.stride(3))
        if has_local and local_k_pe is not None:
            lkpe_ptr = local_k_pe
            lkpe_strides = (local_k_pe.stride(0), 0 if int(local_k_pe.shape[1]) == 1 else local_k_pe.stride(1), local_k_pe.stride(2), local_k_pe.stride(3))
        else:
            lkpe_ptr = d_layer_t
            lkpe_strides = (0, 0, 0, 0)
        block_pe = max(16, _next_pow2(pe_dim))
    else:
        q_pe_3d, k_pe, lkpe_ptr = d_layer_t, d_layer_t, d_layer_t
        qpe_strides = (0, 0, 0)
        kpe_strides = (0, 0, 0, 0)
        lkpe_strides = (0, 0, 0, 0)
        block_pe = 16

    cfg = _cached_live_config(q.device, "fused_kv_materialize", bsz * h_kv * t_total, head_dim, d_layer_t.data_ptr() % 16 == 0)
    block_n = min(32, max(16, cfg["BLOCK_N"]))
    block_half = max(16, _next_pow2(half_dim))
    gqa_pad = max(16, _next_pow2(gqa_group))
    contig_dict = (d_layer_t.stride(1) == 1) and (d_layer_t.stride(0) == head_dim) and (half_dim == block_half)

    # Choose Split-K partitions to saturate SMs without over-splitting tiny sequences.
    if num_splits is None:
        sm_count = max(1, int(detect_gpu_profile(q.device).multiprocessor_count))
        target_ctas = max(sm_count * 4, 64)
        max_useful_splits = max(1, t_total // (block_n * 4))
        desired_splits = max(1, (target_ctas + max(1, bsz * h_kv) - 1) // max(1, bsz * h_kv))
        eff_splits = min(64, max_useful_splits, desired_splits)
    else:
        eff_splits = max(1, min(64, int(num_splits)))

    # Align split_size to a multiple of block_n so every partition processes full tiles.
    raw_split = (t_total + eff_splits - 1) // eff_splits
    split_size = ((raw_split + block_n - 1) // block_n) * block_n
    eff_splits = max(1, (t_total + split_size - 1) // split_size)
    use_split_k = eff_splits > 1

    if use_split_k:
        part_o, part_m, part_l = _get_split_k_scratch(q.device, bsz, h_q, eff_splits, head_dim)
        stage1_out = part_o
        s1_strides = part_o.stride()
        ml_strides = part_m.stride()
    else:
        part_m = d_layer_t
        part_l = d_layer_t
        stage1_out = out_3d.unsqueeze(2)  # [B, H_q, 1, D] zero-copy view
        s1_strides = stage1_out.stride()
        ml_strides = (0, 0, 0)

    has_local_mla_pe = bool(has_mla_pe and has_local and local_k_pe is not None)
    use_bf16_dot = bool(q.dtype == torch.bfloat16)

    _fused_lexico_sdpa_kernel[(bsz * h_kv, eff_splits)](
        q_3d, k_idx, k_raw, k_sc_3d, v_idx, v_raw, v_sc_3d,
        d_layer_t, lk_ptr, lv_ptr, c_ptr, s_ptr,
        q_pe_3d, k_pe, lkpe_ptr,
        stage1_out, part_m, part_l,
        h_q, h_kv, gqa_group, t_hist, t_local, split_size, eff_splits, m, n_atoms, half_dim, pe_dim, scale_f,
        float(logit_softcap), int(window_size),
        *q_3d.stride(),
        *k_idx.stride(), *k_raw.stride(), *ks_strides,
        *v_idx.stride(), *v_raw.stride(), *vs_strides,
        *d_layer_t.stride(), *lk_strides, *lv_strides,
        stride_ct, stride_cd,
        *qpe_strides, *kpe_strides, *lkpe_strides,
        *s1_strides,
        *ml_strides,
        BLOCK_N=block_n, BLOCK_HALF=block_half, GQA_PAD=gqa_pad,
        BLOCK_PE=block_pe,
        HAS_K_SCALE=has_k_sc, HAS_V_SCALE=has_v_sc,
        APPLY_ROPE=apply_rope, HAS_LOCAL=has_local, CONTIG_DICT=contig_dict,
        SPLIT_K=use_split_k,
        HAS_MLA_PE=has_mla_pe, HAS_LOCAL_MLA_PE=has_local_mla_pe,
        HAS_SOFTCAP=has_softcap, HAS_WINDOW=has_window,
        USE_BF16_DOT=use_bf16_dot,
        EVICT_SHARED=cfg["evict_shared"], EVICT_STREAM=cfg["evict_stream"], **cfg["launch_kwargs"],
    )

    if use_split_k:
        splits_pad = max(16, _next_pow2(eff_splits))
        _fused_lexico_sdpa_reduce_kernel[(bsz * h_q,)](
            part_o, part_m, part_l, out_3d,
            h_q, eff_splits, half_dim,
            *part_o.stride(), *part_m.stride(), *out_3d.stride(),
            SPLITS_PAD=splits_pad, BLOCK_HALF=block_half,
            num_warps=4,
        )

    return out_3d.unsqueeze(2)


class CUDAGraphDecodeRunner:
    """
    Reusable CUDA Graph capture & replay wrapper for fixed-shape decode / draft forward passes.
    Eliminates per-kernel Python/CUDA host dispatch latency (`~15-30 us/kernel`) when tensor
    shapes and memory addresses remain static across decode iterations.
    Falls back cleanly to eager execution on CPU or when input shape/dtype mismatches the capture.
    """

    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor], warmup_steps: int = 3) -> None:
        self._fn = fn
        self._warmup_steps = max(1, int(warmup_steps))
        self._graph: Optional[Any] = None
        self._static_in: Optional[torch.Tensor] = None
        self._static_out: Optional[torch.Tensor] = None
        self._captured: bool = False

    @property
    def is_captured(self) -> bool:
        return self._captured

    def capture(self, sample_input: torch.Tensor) -> None:
        if not sample_input.is_cuda or not torch.cuda.is_available():
            self._captured = False
            return
        self._static_in = sample_input.detach().clone()
        stream = torch.cuda.Stream(device=sample_input.device)
        stream.wait_stream(torch.cuda.current_stream(device=sample_input.device))
        with torch.cuda.stream(stream):
            for _ in range(self._warmup_steps):
                _ = self._fn(self._static_in)
        torch.cuda.current_stream(device=sample_input.device).wait_stream(stream)
        torch.cuda.synchronize(device=sample_input.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._static_out = self._fn(self._static_in)
        self._graph = g
        self._captured = True

    def run(self, x: torch.Tensor, *, clone_output: bool = False) -> torch.Tensor:
        if (
            not self._captured
            or self._graph is None
            or self._static_in is None
            or self._static_out is None
            or x.shape != self._static_in.shape
            or x.dtype != self._static_in.dtype
            or x.device != self._static_in.device
        ):
            return self._fn(x)
        self._static_in.copy_(x)
        self._graph.replay()
        return self._static_out.clone() if clone_output else self._static_out
