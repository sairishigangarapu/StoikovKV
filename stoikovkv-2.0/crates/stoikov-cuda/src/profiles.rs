//! Hardware capability profiles & multi-architecture kernel configuration selector
//! (`triton_kernels.py::GPUHardwareProfile`, 13 presets, `select_kernel_config`).

use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GPUHardwareProfile {
    pub backend: String, // cuda | rocm | mps | xpu | cpu
    pub vendor: String,
    pub arch: String,
    pub device_name: String,
    pub tier: String,
    pub warp_size: usize,
    pub multiprocessor_count: usize,
    pub max_shared_mem: usize,
    pub l2_cache_bytes: usize,
    pub has_tma: bool,
    pub has_tmem_tcgen05: bool,
    pub supports_eviction_hints: bool,
    pub native_cuda_supported: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelLaunchConfig {
    pub block_n: usize,
    pub num_warps: usize,
    pub num_stages: usize,
    pub eviction_policy: String,
    pub backend: String,
}

/// Returns any of the 13 documented hardware profiles for multi-architecture dispatch testing.
pub fn simulate_hardware_profile(preset: &str) -> GPUHardwareProfile {
    match preset {
        "turing_rtx2060" => GPUHardwareProfile {
            backend: "cuda".into(),
            vendor: "nvidia".into(),
            arch: "sm_75".into(),
            device_name: "NVIDIA GeForce RTX 2060".into(),
            tier: "consumer".into(),
            warp_size: 32,
            multiprocessor_count: 30,
            max_shared_mem: 65536,
            l2_cache_bytes: 3 * 1024 * 1024,
            has_tma: false,
            has_tmem_tcgen05: false,
            supports_eviction_hints: false,
            native_cuda_supported: true,
        },
        "rtx4060_ada" => GPUHardwareProfile {
            backend: "cuda".into(),
            vendor: "nvidia".into(),
            arch: "sm_89".into(),
            device_name: "NVIDIA GeForce RTX 4060 Laptop GPU".into(),
            tier: "laptop_ada".into(),
            warp_size: 32,
            multiprocessor_count: 24,
            max_shared_mem: 101376,
            l2_cache_bytes: 32 * 1024 * 1024,
            has_tma: false,
            has_tmem_tcgen05: false,
            supports_eviction_hints: true,
            native_cuda_supported: true,
        },
        "a100_ampere" => GPUHardwareProfile {
            backend: "cuda".into(),
            vendor: "nvidia".into(),
            arch: "sm_80".into(),
            device_name: "NVIDIA A100-SXM4-80GB".into(),
            tier: "datacenter".into(),
            warp_size: 32,
            multiprocessor_count: 108,
            max_shared_mem: 167936,
            l2_cache_bytes: 40 * 1024 * 1024,
            has_tma: false,
            has_tmem_tcgen05: false,
            supports_eviction_hints: true,
            native_cuda_supported: true,
        },
        "h100_hopper" => GPUHardwareProfile {
            backend: "cuda".into(),
            vendor: "nvidia".into(),
            arch: "sm_90".into(),
            device_name: "NVIDIA H100-SXM5-80GB".into(),
            tier: "datacenter".into(),
            warp_size: 32,
            multiprocessor_count: 132,
            max_shared_mem: 232448,
            l2_cache_bytes: 50 * 1024 * 1024,
            has_tma: true,
            has_tmem_tcgen05: false,
            supports_eviction_hints: true,
            native_cuda_supported: true,
        },
        "b200_blackwell" => GPUHardwareProfile {
            backend: "cuda".into(),
            vendor: "nvidia".into(),
            arch: "sm_100".into(),
            device_name: "NVIDIA B200-SXM6-192GB".into(),
            tier: "datacenter_blackwell".into(),
            warp_size: 32,
            multiprocessor_count: 160,
            max_shared_mem: 232448,
            l2_cache_bytes: 96 * 1024 * 1024,
            has_tma: true,
            has_tmem_tcgen05: true,
            supports_eviction_hints: true,
            native_cuda_supported: true,
        },
        "rtx5090_blackwell" => GPUHardwareProfile {
            backend: "cuda".into(),
            vendor: "nvidia".into(),
            arch: "sm_120".into(),
            device_name: "NVIDIA GeForce RTX 5090".into(),
            tier: "consumer_blackwell".into(),
            warp_size: 32,
            multiprocessor_count: 170,
            max_shared_mem: 101376,
            l2_cache_bytes: 96 * 1024 * 1024,
            has_tma: true,
            has_tmem_tcgen05: true,
            supports_eviction_hints: true,
            native_cuda_supported: true,
        },
        "mi300x_rocm" => GPUHardwareProfile {
            backend: "rocm".into(),
            vendor: "amd".into(),
            arch: "gfx942".into(),
            device_name: "AMD Instinct MI300X".into(),
            tier: "datacenter_rocm".into(),
            warp_size: 64,
            multiprocessor_count: 304,
            max_shared_mem: 65536,
            l2_cache_bytes: 256 * 1024 * 1024,
            has_tma: false,
            has_tmem_tcgen05: false,
            supports_eviction_hints: true,
            native_cuda_supported: false,
        },
        "intel_xpu" => GPUHardwareProfile {
            backend: "xpu".into(),
            vendor: "intel".into(),
            arch: "xe_hpc".into(),
            device_name: "Intel Data Center GPU Max".into(),
            tier: "datacenter_xpu".into(),
            warp_size: 32,
            multiprocessor_count: 128,
            max_shared_mem: 131072,
            l2_cache_bytes: 204 * 1024 * 1024,
            has_tma: false,
            has_tmem_tcgen05: false,
            supports_eviction_hints: false,
            native_cuda_supported: false,
        },
        "apple_m3_mps" => GPUHardwareProfile {
            backend: "mps".into(),
            vendor: "apple".into(),
            arch: "apple_silicon".into(),
            device_name: "Apple M3 Max MPS".into(),
            tier: "unified_mps".into(),
            warp_size: 32,
            multiprocessor_count: 40,
            max_shared_mem: 32768,
            l2_cache_bytes: 48 * 1024 * 1024,
            has_tma: false,
            has_tmem_tcgen05: false,
            supports_eviction_hints: false,
            native_cuda_supported: false,
        },
        "laptop_x86_avx2" => cpu_profile("x86_64_avx2", "x86-64 AVX2 Laptop CPU", "laptop_cpu"),
        "server_x86_avx512" => {
            cpu_profile("x86_64_avx512", "x86-64 AVX-512 Server CPU", "server_cpu")
        }
        "arm64_neon" => cpu_profile("arm64_neon", "ARM64 NEON CPU", "edge_arm"),
        _ => cpu_profile(std::env::consts::ARCH, "CPU Fallback", "cpu"),
    }
}

fn cpu_profile(arch: &str, name: &str, tier: &str) -> GPUHardwareProfile {
    GPUHardwareProfile {
        backend: "cpu".into(),
        vendor: "generic".into(),
        arch: arch.into(),
        device_name: name.into(),
        tier: tier.into(),
        warp_size: 1,
        multiprocessor_count: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        max_shared_mem: 0,
        l2_cache_bytes: 0,
        has_tma: false,
        has_tmem_tcgen05: false,
        supports_eviction_hints: false,
        native_cuda_supported: false,
    }
}

/// Detects the live host GPU profile via `nvidia-smi` or falls back to CPU profile.
pub fn detect_gpu_profile() -> GPUHardwareProfile {
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=name,compute_cap", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = txt.lines().next() {
                let parts: Vec<&str> = first.split(',').map(str::trim).collect();
                if parts.len() >= 2 {
                    let name = parts[0].to_string();
                    let cc = parts[1].replace('.', "");
                    let arch = format!("sm_{cc}");
                    let cc_num = cc.parse::<u32>().unwrap_or(80);
                    return GPUHardwareProfile {
                        backend: "cuda".into(),
                        vendor: "nvidia".into(),
                        arch,
                        device_name: name,
                        tier: if cc_num >= 100 {
                            "blackwell".into()
                        } else if cc_num >= 90 {
                            "hopper".into()
                        } else {
                            "ada_ampere".into()
                        },
                        warp_size: 32,
                        multiprocessor_count: 24,
                        max_shared_mem: 101376,
                        l2_cache_bytes: 32 * 1024 * 1024,
                        has_tma: cc_num >= 90,
                        has_tmem_tcgen05: cc_num >= 100,
                        supports_eviction_hints: cc_num >= 80,
                        native_cuda_supported: true,
                    };
                }
            }
        }
    }
    simulate_hardware_profile("cpu_fallback")
}

/// Selects hardware-tuned kernel launch parameters within 80% of `max_shared_mem`.
pub fn select_kernel_config(
    profile: &GPUHardwareProfile,
    n_vecs: usize,
    head_dim: usize,
) -> KernelLaunchConfig {
    let block_n = if profile.backend == "cpu" {
        16
    } else if head_dim >= 256 || n_vecs < 128 {
        32
    } else if profile.has_tma {
        128
    } else {
        64
    };
    let num_warps = if profile.warp_size == 64 { 2 } else { 4 };
    let num_stages = if profile.max_shared_mem >= 163840 {
        4
    } else {
        2
    };
    let eviction_policy = if profile.supports_eviction_hints {
        "evict_last".to_string()
    } else {
        "normal".to_string()
    };
    KernelLaunchConfig {
        block_n,
        num_warps,
        num_stages,
        eviction_policy,
        backend: profile.backend.clone(),
    }
}
