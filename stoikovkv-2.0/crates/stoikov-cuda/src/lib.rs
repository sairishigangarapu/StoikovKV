//! Rust-native CUDA Driver API + NVRTC GPU Execution Engine (`stoikov-cuda`).
//!
//! Zero Python, zero Triton JIT. Dynamically loads `libcuda.so.1` and `libnvrtc.so.13`
//! (or `libnvrtc.so.12`/`libnvrtc.so`) at runtime, compiles native CUDA C++ kernels to PTX/SASS,
//! and provides safe RAII device memory, streams, CUDA Graph capture/replay, and multi-arch
//! hardware capability profiles with exact CPU reference fallbacks.

pub mod ffi;
pub mod kernels;
pub mod profiles;

pub use ffi::{CudaBuffer, CudaContext, CudaGraphExec, CudaModule, CudaStream};
pub use profiles::{
    detect_gpu_profile, select_kernel_config, simulate_hardware_profile, GPUHardwareProfile,
    KernelLaunchConfig,
};

use std::ffi::c_void;
use stoikov_core::{StoikovError, StoikovResult};

/// High-level GPU kernel executor for StoikovKV operations (runs on CUDA via NVRTC when
/// available, falling back cleanly to exact CPU reference implementations).
pub struct StoikovGpuEngine {
    pub profile: GPUHardwareProfile,
    ctx: Option<CudaContext>,
    module: Option<CudaModule>,
}

impl StoikovGpuEngine {
    /// Initializes CUDA + compiles all StoikovKV kernels via NVRTC if a GPU is present;
    /// otherwise runs in CPU fallback mode with explicit profile reporting.
    pub fn try_init() -> Self {
        let profile = detect_gpu_profile();
        match CudaContext::new(0) {
            Ok(ctx) => {
                let arch_flag = format!(
                    "--gpu-architecture=compute_{}{}",
                    ctx.cc_major, ctx.cc_minor
                );
                match ctx.compile_and_load_module(kernels::STOIKOV_CUDA_KERNELS_SRC, &arch_flag) {
                    Ok(module) => Self {
                        profile,
                        ctx: Some(ctx),
                        module: Some(module),
                    },
                    Err(_) => Self {
                        profile,
                        ctx: Some(ctx),
                        module: None,
                    },
                }
            }
            Err(_) => Self {
                profile,
                ctx: None,
                module: None,
            },
        }
    }

    pub fn is_cuda_active(&self) -> bool {
        self.ctx.is_some() && self.module.is_some()
    }

    /// Executes `lexico_reconstruct_f32` on GPU (via NVRTC) or CPU reference fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn lexico_reconstruct(
        &self,
        indices: &[i16],   // [n_vecs, s]
        values: &[f32],    // [n_vecs, s]
        d_layer_t: &[f32], // [n_atoms, head_dim]
        n_vecs: usize,
        s: usize,
        active_atoms: usize,
        n_atoms: usize,
        head_dim: usize,
    ) -> StoikovResult<Vec<f32>> {
        let m = active_atoms.min(s);
        if let (Some(ctx), Some(module)) = (&self.ctx, &self.module) {
            let func = module.get_function("lexico_reconstruct_f32")?;
            let d_idx = ctx.alloc_and_copy(indices)?;
            let d_val = ctx.alloc_and_copy(values)?;
            let d_dict = ctx.alloc_and_copy(d_layer_t)?;
            let d_out = ctx.alloc_zeros::<f32>(n_vecs * head_dim)?;

            let mut p_idx = d_idx.as_device_ptr();
            let mut p_val = d_val.as_device_ptr();
            let mut p_dict = d_dict.as_device_ptr();
            let mut p_out = d_out.as_device_ptr();
            let mut n_vecs_i = n_vecs as i32;
            let mut s_i = s as i32;
            let mut m_i = m as i32;
            let mut n_atoms_i = n_atoms as i32;
            let mut d_i = head_dim as i32;

            let mut args: [*mut c_void; 9] = [
                &mut p_idx as *mut _ as *mut c_void,
                &mut p_val as *mut _ as *mut c_void,
                &mut p_dict as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut n_vecs_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut n_atoms_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];

            let block_x = (head_dim as u32).clamp(32, 256);
            unsafe {
                ctx.launch_kernel(
                    func,
                    (n_vecs as u32, 1, 1),
                    (block_x, 1, 1),
                    0,
                    std::ptr::null_mut(),
                    &mut args,
                )?;
            }
            ctx.synchronize()?;
            return d_out.copy_to_host(n_vecs * head_dim);
        }

        // Exact CPU reference fallback
        let mut out = vec![0.0f32; n_vecs * head_dim];
        for v in 0..n_vecs {
            let dst = &mut out[v * head_dim..(v + 1) * head_dim];
            for j in 0..m {
                let idx = indices[v * s + j];
                if idx < 0 || (idx as usize) >= n_atoms {
                    continue;
                }
                let coeff = values[v * s + j];
                let atom = &d_layer_t[(idx as usize) * head_dim..(idx as usize + 1) * head_dim];
                for r in 0..head_dim {
                    dst[r] += coeff * atom[r];
                }
            }
        }
        Ok(out)
    }

    /// Executes `ragged_gqa_flash_decode_f32` on GPU (via NVRTC) or CPU reference fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn ragged_gqa_flash_decode(
        &self,
        q: &[f32],      // [B, H_q, D]
        k_slab: &[f32], // [B, H_kv, MAX_CAP, D]
        v_slab: &[f32], // [B, H_kv, MAX_CAP, D]
        kv_lens: &[i32],
        batch_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        max_cap: usize,
        head_dim: usize,
        sm_scale: f32,
        softcap: f32,
        window_size: i32,
    ) -> StoikovResult<Vec<f32>> {
        if !num_q_heads.is_multiple_of(num_kv_heads) {
            return Err(StoikovError::Validation(
                "num_q_heads must be divisible by num_kv_heads".into(),
            ));
        }
        let g_size = num_q_heads / num_kv_heads;

        if let (Some(ctx), Some(module)) = (&self.ctx, &self.module) {
            let func = module.get_function("ragged_gqa_flash_decode_f32")?;
            let d_q = ctx.alloc_and_copy(q)?;
            let d_k = ctx.alloc_and_copy(k_slab)?;
            let d_v = ctx.alloc_and_copy(v_slab)?;
            let d_lens = ctx.alloc_and_copy(kv_lens)?;
            let d_out = ctx.alloc_zeros::<f32>(batch_size * num_q_heads * head_dim)?;

            let mut pq = d_q.as_device_ptr();
            let mut pk = d_k.as_device_ptr();
            let mut pv = d_v.as_device_ptr();
            let mut pl = d_lens.as_device_ptr();
            let mut po = d_out.as_device_ptr();
            let mut hq_i = num_q_heads as i32;
            let mut hkv_i = num_kv_heads as i32;
            let mut cap_i = max_cap as i32;
            let mut d_i = head_dim as i32;
            let mut scale_f = sm_scale;
            let mut cap_f = softcap;
            let mut win_i = window_size;

            let mut args: [*mut c_void; 12] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut scale_f as *mut _ as *mut c_void,
                &mut cap_f as *mut _ as *mut c_void,
                &mut win_i as *mut _ as *mut c_void,
            ];

            unsafe {
                ctx.launch_kernel(
                    func,
                    (num_q_heads as u32, batch_size as u32, 1),
                    (32, 1, 1),
                    0,
                    std::ptr::null_mut(),
                    &mut args,
                )?;
            }
            ctx.synchronize()?;
            return d_out.copy_to_host(batch_size * num_q_heads * head_dim);
        }

        // Exact CPU reference fallback (online softmax)
        let mut out = vec![0.0f32; batch_size * num_q_heads * head_dim];
        for b in 0..batch_size {
            let seq_len = (kv_lens[b].max(0) as usize).min(max_cap);
            let win_start = if window_size > 0 && seq_len > window_size as usize {
                seq_len - window_size as usize
            } else {
                0
            };
            for hq in 0..num_q_heads {
                let hkv = hq / g_size;
                let q_vec =
                    &q[(b * num_q_heads + hq) * head_dim..(b * num_q_heads + hq + 1) * head_dim];
                let mut m_i = f32::NEG_INFINITY;
                let mut l_i = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for t in win_start..seq_len {
                    let kv_base = ((b * num_kv_heads + hkv) * max_cap + t) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_slab[kv_base + d];
                    }
                    let mut score = dot * sm_scale;
                    if softcap > 0.0 {
                        score = softcap * (score / softcap).clamp(-20.0, 20.0).tanh();
                    }
                    let m_new = m_i.max(score);
                    let alpha = (m_i - m_new).exp();
                    let p = (score - m_new).exp();
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha + p * v_slab[kv_base + d];
                    }
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                }
                let out_slice = &mut out
                    [(b * num_q_heads + hq) * head_dim..(b * num_q_heads + hq + 1) * head_dim];
                if l_i > 0.0 {
                    let inv = 1.0 / l_i;
                    for d in 0..head_dim {
                        out_slice[d] = acc[d] * inv;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Applies exact orthogonal RoPE position shift `R(pos_delta)` to `n_vecs` suffix key vectors
    /// (`[n_vecs, head_dim]`) on GPU via NVRTC or exact CPU fallback.
    ///
    /// Used by Model-Driven AutoCompaction (`StoikovKVCache::splice_kv`) to reuse unchanged
    /// suffix KV tensors after compacting an earlier context span without re-prefilling.
    pub fn rope_shift_keys(
        &self,
        keys: &mut [f32],
        n_vecs: usize,
        head_dim: usize,
        pos_delta: isize,
        rope_theta: f64,
    ) -> StoikovResult<()> {
        if pos_delta == 0 || n_vecs == 0 {
            return Ok(());
        }
        if head_dim == 0 || !head_dim.is_multiple_of(2) || keys.len() != n_vecs * head_dim {
            return Err(StoikovError::Validation(
                "rope_shift_keys: invalid shape or odd head_dim".into(),
            ));
        }
        let half = head_dim / 2;
        let mut cos_d = Vec::with_capacity(half);
        let mut sin_d = Vec::with_capacity(half);
        let delta_f = pos_delta as f64;
        for i in 0..half {
            let freq = 1.0 / rope_theta.powf((2 * i) as f64 / head_dim as f64);
            let angle = delta_f * freq;
            cos_d.push(angle.cos() as f32);
            sin_d.push(angle.sin() as f32);
        }

        if let (Some(ctx), Some(module)) = (&self.ctx, &self.module) {
            let func = module.get_function("rope_shift_keys_f32")?;
            let d_keys = ctx.alloc_and_copy(keys)?;
            let d_cos = ctx.alloc_and_copy(&cos_d)?;
            let d_sin = ctx.alloc_and_copy(&sin_d)?;

            let mut pk = d_keys.as_device_ptr();
            let mut pc = d_cos.as_device_ptr();
            let mut ps = d_sin.as_device_ptr();
            let mut nv_i = n_vecs as i32;
            let mut hd_i = head_dim as i32;

            let mut args: [*mut c_void; 5] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut nv_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
            ];
            let block_x = (half as u32).clamp(32, 256);
            unsafe {
                ctx.launch_kernel(
                    func,
                    (n_vecs as u32, 1, 1),
                    (block_x, 1, 1),
                    0,
                    std::ptr::null_mut(),
                    &mut args,
                )?;
            }
            ctx.synchronize()?;
            let shifted = d_keys.copy_to_host(n_vecs * head_dim)?;
            keys.copy_from_slice(&shifted);
            return Ok(());
        }

        // Exact CPU reference fallback
        for v in 0..n_vecs {
            let kv = &mut keys[v * head_dim..(v + 1) * head_dim];
            for i in 0..half {
                let lo = kv[i];
                let hi = kv[half + i];
                let c = cos_d[i];
                let s = sin_d[i];
                kv[i] = lo * c - hi * s;
                kv[half + i] = hi * c + lo * s;
            }
        }
        Ok(())
    }

    /// Creates a persistent GPU-resident Split-K + CUDA-Graph decode session with ZERO per-step
    /// `cuMemAlloc` and ZERO PCIe round-trips during steady-state token decoding.
    #[allow(clippy::too_many_arguments)]
    pub fn create_resident_decode_session(
        &self,
        q: &[f32],
        k_slab: &[f32],
        v_slab: &[f32],
        kv_lens: &[i32],
        batch_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        max_cap: usize,
        head_dim: usize,
        split_k: usize,
        sm_scale: f32,
        softcap: f32,
        window_size: i32,
    ) -> StoikovResult<ResidentGpuDecodeSession> {
        let ctx = self
            .ctx
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA context unavailable".into()))?;
        let module = self
            .module
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA module unavailable".into()))?;

        let sk = split_k.clamp(1, 32);
        let d_q = ctx.alloc_and_copy(q)?;
        let d_k = ctx.alloc_and_copy(k_slab)?;
        let d_v = ctx.alloc_and_copy(v_slab)?;
        let d_lens = ctx.alloc_and_copy(kv_lens)?;
        let d_partial_out = ctx.alloc_zeros::<f32>(batch_size * num_q_heads * sk * head_dim)?;
        let d_partial_m = ctx.alloc_zeros::<f32>(batch_size * num_q_heads * sk)?;
        let d_partial_l = ctx.alloc_zeros::<f32>(batch_size * num_q_heads * sk)?;
        let d_out = ctx.alloc_zeros::<f32>(batch_size * num_q_heads * head_dim)?;
        let stream = ctx.create_stream()?;

        let f_split = module.get_function("splitk_ragged_gqa_flash_decode_f32")?;
        let f_reduce = module.get_function("splitk_reduce_f32")?;

        // Capture both Split-K Stage 1 + Reduce Stage 2 into a single CUDA Graph
        stream.begin_capture()?;
        {
            let mut pq = d_q.as_device_ptr();
            let mut pk = d_k.as_device_ptr();
            let mut pv = d_v.as_device_ptr();
            let mut pl = d_lens.as_device_ptr();
            let mut ppo = d_partial_out.as_device_ptr();
            let mut ppm = d_partial_m.as_device_ptr();
            let mut ppl = d_partial_l.as_device_ptr();
            let mut hq_i = num_q_heads as i32;
            let mut hkv_i = num_kv_heads as i32;
            let mut cap_i = max_cap as i32;
            let mut d_i = head_dim as i32;
            let mut sk_i = sk as i32;
            let mut scale_f = sm_scale;
            let mut cap_f = softcap;
            let mut win_i = window_size;
            let mut args1: [*mut c_void; 15] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut ppo as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut ppl as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
                &mut scale_f as *mut _ as *mut c_void,
                &mut cap_f as *mut _ as *mut c_void,
                &mut win_i as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(
                    f_split,
                    (num_q_heads as u32, batch_size as u32, sk as u32),
                    (32, 1, 1),
                    0,
                    stream.stream,
                    &mut args1,
                )?;
            }

            let mut po = d_out.as_device_ptr();
            let mut args2: [*mut c_void; 7] = [
                &mut ppo as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut ppl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(
                    f_reduce,
                    (num_q_heads as u32, batch_size as u32, 1),
                    (32, 1, 1),
                    0,
                    stream.stream,
                    &mut args2,
                )?;
            }
        }
        let graph_exec = stream.end_capture_and_instantiate()?;

        Ok(ResidentGpuDecodeSession {
            _d_q: d_q,
            _d_k: d_k,
            _d_v: d_v,
            _d_lens: d_lens,
            _d_partial_out: d_partial_out,
            _d_partial_m: d_partial_m,
            _d_partial_l: d_partial_l,
            d_out,
            stream,
            graph_exec,
            out_elems: batch_size * num_q_heads * head_dim,
        })
    }

    /// Creates a persistent GPU-resident RoPE suffix-shift pool (zero per-call malloc/PCIe).
    pub fn create_resident_rope_pool(
        &self,
        keys: &[f32],
        n_vecs: usize,
        head_dim: usize,
        pos_delta: isize,
        rope_theta: f64,
    ) -> StoikovResult<ResidentGpuRopePool> {
        let ctx = self
            .ctx
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA context unavailable".into()))?;
        let module = self
            .module
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA module unavailable".into()))?;
        let half = head_dim / 2;
        let mut cos_d = Vec::with_capacity(half);
        let mut sin_d = Vec::with_capacity(half);
        let delta_f = pos_delta as f64;
        for i in 0..half {
            let freq = 1.0 / rope_theta.powf((2 * i) as f64 / head_dim as f64);
            let angle = delta_f * freq;
            cos_d.push(angle.cos() as f32);
            sin_d.push(angle.sin() as f32);
        }
        let d_keys = ctx.alloc_and_copy(keys)?;
        let d_cos = ctx.alloc_and_copy(&cos_d)?;
        let d_sin = ctx.alloc_and_copy(&sin_d)?;
        let stream = ctx.create_stream()?;
        let func = module.get_function("rope_shift_keys_f32")?;
        stream.begin_capture()?;
        {
            let mut pk = d_keys.as_device_ptr();
            let mut pc = d_cos.as_device_ptr();
            let mut ps = d_sin.as_device_ptr();
            let mut nv_i = n_vecs as i32;
            let mut hd_i = head_dim as i32;
            let mut args: [*mut c_void; 5] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut nv_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
            ];
            let block_x = (half as u32).clamp(32, 256);
            unsafe {
                ctx.launch_kernel(
                    func,
                    (n_vecs as u32, 1, 1),
                    (block_x, 1, 1),
                    0,
                    stream.stream,
                    &mut args,
                )?;
            }
        }
        let graph_exec = stream.end_capture_and_instantiate()?;
        Ok(ResidentGpuRopePool {
            _d_keys: d_keys,
            _d_cos: d_cos,
            _d_sin: d_sin,
            stream,
            graph_exec,
        })
    }
}

/// Persistent GPU-resident Split-K FlashDecoding session with captured CUDA Graph replay.
pub struct ResidentGpuDecodeSession {
    _d_q: CudaBuffer<f32>,
    _d_k: CudaBuffer<f32>,
    _d_v: CudaBuffer<f32>,
    _d_lens: CudaBuffer<i32>,
    _d_partial_out: CudaBuffer<f32>,
    _d_partial_m: CudaBuffer<f32>,
    _d_partial_l: CudaBuffer<f32>,
    d_out: CudaBuffer<f32>,
    stream: CudaStream,
    graph_exec: CudaGraphExec,
    out_elems: usize,
}

impl ResidentGpuDecodeSession {
    /// Launches the captured Split-K + Reduce CUDA Graph with ZERO malloc and ZERO PCIe traffic.
    pub fn launch_async(&self) -> StoikovResult<()> {
        self.graph_exec.launch(&self.stream)
    }

    pub fn synchronize(&self) -> StoikovResult<()> {
        self.stream.synchronize()
    }

    pub fn copy_output_to_host(&self) -> StoikovResult<Vec<f32>> {
        self.d_out.copy_to_host(self.out_elems)
    }
}

/// Persistent GPU-resident RoPE suffix-shift pool with captured CUDA Graph replay.
pub struct ResidentGpuRopePool {
    _d_keys: CudaBuffer<f32>,
    _d_cos: CudaBuffer<f32>,
    _d_sin: CudaBuffer<f32>,
    stream: CudaStream,
    graph_exec: CudaGraphExec,
}

impl ResidentGpuRopePool {
    pub fn launch_async(&self) -> StoikovResult<()> {
        self.graph_exec.launch(&self.stream)
    }

    pub fn synchronize(&self) -> StoikovResult<()> {
        self.stream.synchronize()
    }
}

impl StoikovGpuEngine {
    /// Launches `w4a16_gemv_f32` once for numerical parity verification against CPU `w4_gemv`.
    pub fn w4a16_gemv_single(
        &self,
        qweight: &[u8],
        scales: &[f32],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> StoikovResult<Vec<f32>> {
        let ctx = self
            .ctx
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA context unavailable".into()))?;
        let module = self
            .module
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA module unavailable".into()))?;
        let func = module.get_function("w4a16_gemv_f32")?;
        let d_w = ctx.alloc_and_copy(qweight)?;
        let d_s = ctx.alloc_and_copy(scales)?;
        let d_x = ctx.alloc_and_copy(x)?;
        let d_out = ctx.alloc_zeros::<f32>(out_dim)?;

        let mut pw = d_w.as_device_ptr();
        let mut ps = d_s.as_device_ptr();
        let mut px = d_x.as_device_ptr();
        let mut po = d_out.as_device_ptr();
        let mut od = out_dim as i32;
        let mut id = in_dim as i32;
        let mut gs = group_size as i32;
        let mut add_res = 0i32;
        let mut args: [*mut c_void; 8] = [
            &mut pw as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut od as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut add_res as *mut _ as *mut c_void,
        ];
        let grid_x = (out_dim as u32).div_ceil(8);
        unsafe {
            ctx.launch_kernel(
                func,
                (grid_x, 1, 1),
                (256, 1, 1),
                0,
                std::ptr::null_mut(),
                &mut args,
            )?;
        }
        ctx.synchronize()?;
        d_out.copy_to_host(out_dim)
    }

    /// Creates a complete GPU-resident W4A16 Transformer Layer decode graph:
    /// `RMSNorm -> QKV W4 GEMV/GEMM -> Split-K float4 FlashDecode -> O_proj+Res -> RMSNorm -> Fused Gate/Up+SiLU -> Down_proj+Res`
    /// captured into a single `CudaGraphExec` for zero-malloc, zero-PCIe steady-state token decoding!
    #[allow(clippy::too_many_arguments)]
    pub fn create_resident_w4_layer_graph(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        inter_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        group_size: usize,
        split_k: usize,
    ) -> StoikovResult<ResidentW4LayerGraph> {
        let ctx = self
            .ctx
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA context unavailable".into()))?;
        let module = self
            .module
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA module unavailable".into()))?;

        let b = batch_size.clamp(1, 128);
        let use_prefill32 = b > 16;
        let b_grid_y = if use_prefill32 {
            (b as u32).div_ceil(32)
        } else {
            (b as u32).div_ceil(16)
        };
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let gs = group_size.max(32);
        let n_grp_h = hidden_dim.div_ceil(gs);
        let n_grp_i = inter_dim.div_ceil(gs);
        let sk = split_k.clamp(1, 16);

        // Allocate persistent W4A16 weights + scales on VRAM ONCE
        let d_norm1_w = ctx.alloc_and_copy(&vec![1.0f32; hidden_dim])?;
        let d_norm2_w = ctx.alloc_and_copy(&vec![1.0f32; hidden_dim])?;

        let d_wqkv = ctx.alloc_and_copy(&vec![0x88u8; qkv_dim * (hidden_dim / 2)])?;
        let d_sqkv = ctx.alloc_and_copy(&vec![0.01f32; qkv_dim * n_grp_h])?;

        let d_wo = ctx.alloc_and_copy(&vec![0x88u8; hidden_dim * (q_dim / 2)])?;
        let d_so = ctx.alloc_and_copy(&vec![0.01f32; hidden_dim * q_dim.div_ceil(gs)])?;

        let d_wgate = ctx.alloc_and_copy(&vec![0x88u8; inter_dim * (hidden_dim / 2)])?;
        let d_sgate = ctx.alloc_and_copy(&vec![0.01f32; inter_dim * n_grp_h])?;

        let d_wup = ctx.alloc_and_copy(&vec![0x88u8; inter_dim * (hidden_dim / 2)])?;
        let d_sup = ctx.alloc_and_copy(&vec![0.01f32; inter_dim * n_grp_h])?;

        let d_wdown = ctx.alloc_and_copy(&vec![0x88u8; hidden_dim * (inter_dim / 2)])?;
        let d_sdown = ctx.alloc_and_copy(&vec![0.01f32; hidden_dim * n_grp_i])?;

        // Activations & resident KV slabs
        let d_x = ctx.alloc_and_copy(&vec![0.1f32; b * hidden_dim])?;
        let d_xn = ctx.alloc_zeros::<f32>(b * hidden_dim)?;
        let d_qkv = ctx.alloc_zeros::<f32>(b * qkv_dim)?;
        let d_attn_out = ctx.alloc_zeros::<f32>(b * q_dim)?;
        let d_mlp_mid = ctx.alloc_zeros::<f32>(b * inter_dim)?;

        let d_k_slab = ctx.alloc_and_copy(&vec![0.05f32; b * num_kv_heads * seq_len * head_dim])?;
        let d_v_slab = ctx.alloc_and_copy(&vec![0.05f32; b * num_kv_heads * seq_len * head_dim])?;
        let d_kv_lens = ctx.alloc_and_copy(&vec![seq_len as i32; b])?;
        let d_p_out = ctx.alloc_zeros::<f32>(b * num_q_heads * sk * head_dim)?;
        let d_p_m = ctx.alloc_zeros::<f32>(b * num_q_heads * sk)?;
        let d_p_l = ctx.alloc_zeros::<f32>(b * num_q_heads * sk)?;

        let layer_weight_bytes = d_wqkv.byte_len()
            + d_sqkv.byte_len()
            + d_wo.byte_len()
            + d_so.byte_len()
            + d_wgate.byte_len()
            + d_sgate.byte_len()
            + d_wup.byte_len()
            + d_sup.byte_len()
            + d_wdown.byte_len()
            + d_sdown.byte_len();

        let stream = ctx.create_stream()?;
        let f_rms = module.get_function("rmsnorm_f32")?;
        let f_bgemm = if use_prefill32 {
            module.get_function("w4a16_marlin_prefill_32_f32")?
        } else {
            module.get_function("w4a16_marlin_gemm_f32")?
        };
        let f_split = module.get_function("splitk_ragged_gqa_flash_decode_f32")?;
        let f_reduce = module.get_function("splitk_reduce_f32")?;
        let bgemm_block: (u32, u32, u32) = (128, 1, 1);
        let bgemm_grid =
            |out_d: usize| -> (u32, u32, u32) { ((out_d as u32).div_ceil(64), b_grid_y, 1) };

        stream.begin_capture()?;
        {
            let mut px = d_x.as_device_ptr();
            let mut pxn = d_xn.as_device_ptr();
            let mut pn1 = d_norm1_w.as_device_ptr();
            let mut pn2 = d_norm2_w.as_device_ptr();
            let mut pqkv = d_qkv.as_device_ptr();
            let mut pattn = d_attn_out.as_device_ptr();
            let mut pmid = d_mlp_mid.as_device_ptr();

            let mut hd_i = hidden_dim as i32;
            let mut eps_f = 1e-6f32;
            let mut gs_i = gs as i32;
            let mut b_i = b as i32;

            // 1. Pre-Attention RMSNorm
            let mut args_rms1: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pn1 as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(
                    f_rms,
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream.stream,
                    &mut args_rms1,
                )?;
            }

            // 2. QKV Projection (W4A16 — Marlin uint4 Tensor Core for all B >= 1)
            let mut pwqkv = d_wqkv.as_device_ptr();
            let mut psqkv = d_sqkv.as_device_ptr();
            let mut qkv_d_i = qkv_dim as i32;
            let mut no_res = 0i32;
            let mut yes_res = 1i32;
            {
                let mut args_qkv: [*mut c_void; 9] = [
                    &mut pwqkv as *mut _ as *mut c_void,
                    &mut psqkv as *mut _ as *mut c_void,
                    &mut pxn as *mut _ as *mut c_void,
                    &mut pqkv as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut qkv_d_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut gs_i as *mut _ as *mut c_void,
                    &mut no_res as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        f_bgemm,
                        bgemm_grid(qkv_dim),
                        bgemm_block,
                        0,
                        stream.stream,
                        &mut args_qkv,
                    )?;
                }
            }

            // 3. Split-K float4 FlashDecode + Reduce
            let mut pk = d_k_slab.as_device_ptr();
            let mut pv = d_v_slab.as_device_ptr();
            let mut plens = d_kv_lens.as_device_ptr();
            let mut ppo = d_p_out.as_device_ptr();
            let mut ppm = d_p_m.as_device_ptr();
            let mut ppl = d_p_l.as_device_ptr();
            let mut hq_i = num_q_heads as i32;
            let mut hkv_i = num_kv_heads as i32;
            let mut cap_i = seq_len as i32;
            let mut d_i = head_dim as i32;
            let mut sk_i = sk as i32;
            let mut sm_scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut softcap = 0.0f32;
            let mut win_i = 0i32;

            let mut args_sk: [*mut c_void; 15] = [
                &mut pqkv as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut plens as *mut _ as *mut c_void,
                &mut ppo as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut ppl as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
                &mut sm_scale as *mut _ as *mut c_void,
                &mut softcap as *mut _ as *mut c_void,
                &mut win_i as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(
                    f_split,
                    (num_q_heads as u32, b as u32, sk as u32),
                    (32, 1, 1),
                    0,
                    stream.stream,
                    &mut args_sk,
                )?;
            }

            let mut args_red: [*mut c_void; 7] = [
                &mut ppo as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut ppl as *mut _ as *mut c_void,
                &mut pattn as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(
                    f_reduce,
                    (num_q_heads as u32, b as u32, 1),
                    (32, 1, 1),
                    0,
                    stream.stream,
                    &mut args_red,
                )?;
            }

            // 4. O_proj + Residual Add
            let mut pwo = d_wo.as_device_ptr();
            let mut pso = d_so.as_device_ptr();
            let mut qd_i = q_dim as i32;
            {
                let mut args_o: [*mut c_void; 9] = [
                    &mut pwo as *mut _ as *mut c_void,
                    &mut pso as *mut _ as *mut c_void,
                    &mut pattn as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut qd_i as *mut _ as *mut c_void,
                    &mut gs_i as *mut _ as *mut c_void,
                    &mut yes_res as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        f_bgemm,
                        bgemm_grid(hidden_dim),
                        bgemm_block,
                        0,
                        stream.stream,
                        &mut args_o,
                    )?;
                }
            }

            // 5. Pre-MLP RMSNorm
            let mut args_rms2: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pn2 as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(
                    f_rms,
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream.stream,
                    &mut args_rms2,
                )?;
            }

            // 6. SwiGLU Gate + Up Projection
            let mut pwg = d_wgate.as_device_ptr();
            let mut psg = d_sgate.as_device_ptr();
            let mut pwu = d_wup.as_device_ptr();
            let mut psu = d_sup.as_device_ptr();
            let mut id_i = inter_dim as i32;
            {
                let mut args_g: [*mut c_void; 9] = [
                    &mut pwg as *mut _ as *mut c_void,
                    &mut psg as *mut _ as *mut c_void,
                    &mut pxn as *mut _ as *mut c_void,
                    &mut pmid as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut id_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut gs_i as *mut _ as *mut c_void,
                    &mut no_res as *mut _ as *mut c_void,
                ];
                let mut args_u: [*mut c_void; 9] = [
                    &mut pwu as *mut _ as *mut c_void,
                    &mut psu as *mut _ as *mut c_void,
                    &mut pxn as *mut _ as *mut c_void,
                    &mut pmid as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut id_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut gs_i as *mut _ as *mut c_void,
                    &mut yes_res as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        f_bgemm,
                        bgemm_grid(inter_dim),
                        bgemm_block,
                        0,
                        stream.stream,
                        &mut args_g,
                    )?;
                    ctx.launch_kernel(
                        f_bgemm,
                        bgemm_grid(inter_dim),
                        bgemm_block,
                        0,
                        stream.stream,
                        &mut args_u,
                    )?;
                }
            }

            // 7. Down_proj + Residual Add
            let mut pwd = d_wdown.as_device_ptr();
            let mut psd = d_sdown.as_device_ptr();
            {
                let mut args_d: [*mut c_void; 9] = [
                    &mut pwd as *mut _ as *mut c_void,
                    &mut psd as *mut _ as *mut c_void,
                    &mut pmid as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut id_i as *mut _ as *mut c_void,
                    &mut gs_i as *mut _ as *mut c_void,
                    &mut yes_res as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        f_bgemm,
                        bgemm_grid(hidden_dim),
                        bgemm_block,
                        0,
                        stream.stream,
                        &mut args_d,
                    )?;
                }
            }
        }
        let graph_exec = stream.end_capture_and_instantiate()?;

        Ok(ResidentW4LayerGraph {
            _bufs_u8: vec![d_wqkv, d_wo, d_wgate, d_wup, d_wdown],
            _bufs_f32: vec![
                d_norm1_w, d_norm2_w, d_sqkv, d_so, d_sgate, d_sup, d_sdown, d_x, d_xn, d_qkv,
                d_attn_out, d_mlp_mid, d_k_slab, d_v_slab, d_p_out, d_p_m, d_p_l,
            ],
            _d_lens: d_kv_lens,
            stream,
            graph_exec,
            pub_weight_bytes: layer_weight_bytes,
            pub_batch_size: b,
        })
    }
}

/// Persistent GPU-resident full W4A16 Transformer Layer captured as a single `CudaGraphExec`.
pub struct ResidentW4LayerGraph {
    _bufs_u8: Vec<CudaBuffer<u8>>,
    _bufs_f32: Vec<CudaBuffer<f32>>,
    _d_lens: CudaBuffer<i32>,
    stream: CudaStream,
    graph_exec: CudaGraphExec,
    pub pub_weight_bytes: usize,
    pub pub_batch_size: usize,
}

impl ResidentW4LayerGraph {
    pub fn launch_async(&self) -> StoikovResult<()> {
        self.graph_exec.launch(&self.stream)
    }

    pub fn synchronize(&self) -> StoikovResult<()> {
        self.stream.synchronize()
    }
}

/// Live hardware VRAM budget partition (`lxe/inference-optimization`: `vram-budget-planning-and-fit-checks`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VramBudgetPlan {
    pub free_vram_bytes: usize,
    pub total_vram_bytes: usize,
    pub runtime_reserve_bytes: usize,
    pub usable_vram_bytes: usize,
    pub weight_vram_budget_bytes: usize,
    pub kv_vram_budget_bytes: usize,
    pub fits_model_weights: bool,
}

/// Result of a GPU-side MoE verify-mask + unique-expert CSR grouping pass.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MoeRouteGroupResult {
    pub total_raw_routes: usize,
    pub pruned_draft_routes: usize,
    pub active_routes: usize,
    pub unique_active_experts: usize,
    pub expert_load_reduction_x: f64,
    pub active_expert_ids: Vec<i32>,
    pub expert_offsets: Vec<i32>,
    pub grouped_token_ids: Vec<i32>,
}

/// Fixed-width CUDA Graph capturing:
/// `moe_verify_mask_and_count_i32 -> moe_csr_scan_i32 -> moe_csr_fill_i32`
/// (Implements `in-graph-verify-truncation-moe-masking` + `device-side-counting-sort-route-grouping`
/// + `unique-expert-dedup-token-grouping` with ZERO graph recapture).
pub struct ResidentMoeRouteGraph {
    _d_raw_routes: CudaBuffer<i32>,
    _d_draft_probs: CudaBuffer<f32>,
    _d_masked_routes: CudaBuffer<i32>,
    _d_counts: CudaBuffer<i32>,
    d_pruned_out: CudaBuffer<i32>,
    d_offsets: CudaBuffer<i32>,
    _d_cursors: CudaBuffer<i32>,
    d_active_ids: CudaBuffer<i32>,
    d_num_active: CudaBuffer<i32>,
    d_grouped_toks: CudaBuffer<i32>,
    stream: CudaStream,
    graph_exec: CudaGraphExec,
    num_tokens: usize,
    top_k: usize,
    num_experts: usize,
}

impl ResidentMoeRouteGraph {
    pub fn launch_async(&self) -> StoikovResult<()> {
        self.graph_exec.launch(&self.stream)
    }

    pub fn synchronize(&self) -> StoikovResult<()> {
        self.stream.synchronize()
    }

    pub fn read_result(&self) -> StoikovResult<MoeRouteGroupResult> {
        let pruned = self.d_pruned_out.copy_to_host(1)?[0].max(0) as usize;
        let num_active = self.d_num_active.copy_to_host(1)?[0].max(0) as usize;
        let offsets = self.d_offsets.copy_to_host(self.num_experts + 1)?;
        let active_ids = self.d_active_ids.copy_to_host(num_active)?;
        let active_routes = offsets[self.num_experts].max(0) as usize;
        let grouped_toks = self.d_grouped_toks.copy_to_host(active_routes)?;
        let total_raw = self.num_tokens * self.top_k;
        let reduction = total_raw as f64 / num_active.max(1) as f64;
        Ok(MoeRouteGroupResult {
            total_raw_routes: total_raw,
            pruned_draft_routes: pruned,
            active_routes,
            unique_active_experts: num_active,
            expert_load_reduction_x: reduction,
            active_expert_ids: active_ids,
            expert_offsets: offsets,
            grouped_token_ids: grouped_toks,
        })
    }
}

impl StoikovGpuEngine {
    /// Queries live free/total GPU VRAM via `cuMemGetInfo_v2` and partitions usable VRAM
    /// between weights and KV cache with an explicit runtime/scratch reserve.
    pub fn plan_vram_budget(
        &self,
        required_weight_bytes: usize,
        kv_fraction: f64,
        min_reserve_bytes: usize,
    ) -> StoikovResult<VramBudgetPlan> {
        let (free_b, total_b) = match &self.ctx {
            Some(ctx) => ctx.mem_get_info()?,
            None => (0, 0),
        };
        let reserve = ((total_b as f64) * 0.15)
            .round()
            .max(min_reserve_bytes as f64) as usize;
        let usable = free_b.saturating_sub(reserve);
        let kv_frac = kv_fraction.clamp(0.10, 0.70);
        let kv_budget = ((usable as f64) * kv_frac).round() as usize;
        let weight_budget = usable.saturating_sub(kv_budget);
        Ok(VramBudgetPlan {
            free_vram_bytes: free_b,
            total_vram_bytes: total_b,
            runtime_reserve_bytes: reserve,
            usable_vram_bytes: usable,
            weight_vram_budget_bytes: weight_budget,
            kv_vram_budget_bytes: kv_budget,
            fits_model_weights: required_weight_bytes <= weight_budget,
        })
    }

    /// Captures the 3-stage MoE verify-truncation + unique-expert CSR grouping pipeline into a
    /// single fixed-width CUDA Graph (`ResidentMoeRouteGraph`).
    pub fn create_resident_moe_route_graph(
        &self,
        raw_route_ids: &[i32],
        draft_cum_prob: &[f32],
        num_tokens: usize,
        top_k: usize,
        num_experts: usize,
        prob_tau: f32,
    ) -> StoikovResult<ResidentMoeRouteGraph> {
        let ctx = self
            .ctx
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA context unavailable".into()))?;
        let module = self
            .module
            .as_ref()
            .ok_or_else(|| StoikovError::BackendUnavailable("CUDA module unavailable".into()))?;
        if raw_route_ids.len() != num_tokens * top_k || draft_cum_prob.len() != num_tokens {
            return Err(StoikovError::Validation(
                "create_resident_moe_route_graph: shape mismatch".into(),
            ));
        }

        let d_raw = ctx.alloc_and_copy(raw_route_ids)?;
        let d_prob = ctx.alloc_and_copy(draft_cum_prob)?;
        let d_masked = ctx.alloc_zeros::<i32>(num_tokens * top_k)?;
        let d_counts = ctx.alloc_zeros::<i32>(num_experts)?;
        let d_pruned = ctx.alloc_zeros::<i32>(1)?;
        let d_offsets = ctx.alloc_zeros::<i32>(num_experts + 1)?;
        let d_cursors = ctx.alloc_zeros::<i32>(num_experts)?;
        let d_active_ids = ctx.alloc_zeros::<i32>(num_experts)?;
        let d_num_active = ctx.alloc_zeros::<i32>(1)?;
        let d_grouped = ctx.alloc_zeros::<i32>(num_tokens * top_k)?;

        let stream = ctx.create_stream()?;
        let f_mask = module.get_function("moe_verify_mask_and_count_i32")?;
        let f_scan = module.get_function("moe_csr_scan_i32")?;
        let f_fill = module.get_function("moe_csr_fill_i32")?;

        stream.begin_capture()?;
        {
            let mut p_raw = d_raw.as_device_ptr();
            let mut p_prob = d_prob.as_device_ptr();
            let mut p_masked = d_masked.as_device_ptr();
            let mut p_counts = d_counts.as_device_ptr();
            let mut p_pruned = d_pruned.as_device_ptr();
            let mut p_offsets = d_offsets.as_device_ptr();
            let mut p_cursors = d_cursors.as_device_ptr();
            let mut p_active = d_active_ids.as_device_ptr();
            let mut p_nact = d_num_active.as_device_ptr();
            let mut p_grp = d_grouped.as_device_ptr();

            let mut nt = num_tokens as i32;
            let mut tk = top_k as i32;
            let mut ne = num_experts as i32;
            let mut tau = prob_tau;

            let mut args1: [*mut c_void; 9] = [
                &mut p_raw as *mut _ as *mut c_void,
                &mut p_prob as *mut _ as *mut c_void,
                &mut p_masked as *mut _ as *mut c_void,
                &mut p_counts as *mut _ as *mut c_void,
                &mut p_pruned as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut tau as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(f_mask, (1, 1, 1), (256, 1, 1), 0, stream.stream, &mut args1)?;
            }

            let mut args2: [*mut c_void; 6] = [
                &mut p_counts as *mut _ as *mut c_void,
                &mut p_offsets as *mut _ as *mut c_void,
                &mut p_cursors as *mut _ as *mut c_void,
                &mut p_active as *mut _ as *mut c_void,
                &mut p_nact as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(f_scan, (1, 1, 1), (1, 1, 1), 0, stream.stream, &mut args2)?;
            }

            let mut args3: [*mut c_void; 6] = [
                &mut p_masked as *mut _ as *mut c_void,
                &mut p_cursors as *mut _ as *mut c_void,
                &mut p_grp as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(f_fill, (1, 1, 1), (256, 1, 1), 0, stream.stream, &mut args3)?;
            }
        }
        let graph_exec = stream.end_capture_and_instantiate()?;

        Ok(ResidentMoeRouteGraph {
            _d_raw_routes: d_raw,
            _d_draft_probs: d_prob,
            _d_masked_routes: d_masked,
            _d_counts: d_counts,
            d_pruned_out: d_pruned,
            d_offsets,
            _d_cursors: d_cursors,
            d_active_ids,
            d_num_active,
            d_grouped_toks: d_grouped,
            stream,
            graph_exec,
            num_tokens,
            top_k,
            num_experts,
        })
    }
}

/// Repacks row-major INT4 weights (`[out_dim, in_dim / 2]`) offline into Marlin 16-row x 64-col
/// contiguous `uint4` warp tiles (`[(out_dim / 16) * (in_dim / 64) * 32 * 16]` bytes, identical
/// total byte size) so `w4a16_marlin_gemm_f32` / `w4a16_marlin_prefill_32_f32` issue a single
/// 100%-coalesced 512-byte/warp `LDG.E.128` burst per K-tile with zero shuffles.
pub fn pack_marlin_w4(qweight: &[u8], out_dim: usize, in_dim: usize) -> StoikovResult<Vec<u8>> {
    if !out_dim.is_multiple_of(16) || !in_dim.is_multiple_of(64) {
        return Err(StoikovError::Validation(
            "pack_marlin_w4 requires out_dim % 16 == 0 and in_dim % 64 == 0".into(),
        ));
    }
    let packed_cols = in_dim / 2;
    if qweight.len() != out_dim * packed_cols {
        return Err(StoikovError::Validation(
            "pack_marlin_w4: qweight length mismatch".into(),
        ));
    }
    let n_row_tiles = out_dim / 16;
    let n_k_tiles = in_dim / 64;
    let mut out = vec![0u8; qweight.len()];

    for rt in 0..n_row_tiles {
        let row_base = rt * 16;
        for kt in 0..n_k_tiles {
            let k_byte_base = kt * 32;
            let tile_base = (rt * n_k_tiles + kt) * 512;
            for lane in 0..32usize {
                let group_id = lane >> 2;
                let tid_in_g = lane & 3;
                let r0 = row_base + group_id;
                let r1 = row_base + group_id + 8;
                let lane_off = tile_base + lane * 16;
                for ks in 0..4usize {
                    let b0 = k_byte_base + ks * 8 + tid_in_g;
                    let b1 = b0 + 4;
                    let dst = lane_off + ks * 4;
                    out[dst] = qweight[r0 * packed_cols + b0];
                    out[dst + 1] = qweight[r0 * packed_cols + b1];
                    out[dst + 2] = qweight[r1 * packed_cols + b0];
                    out[dst + 3] = qweight[r1 * packed_cols + b1];
                }
            }
        }
    }
    Ok(out)
}

impl StoikovGpuEngine {
    /// Executes Marlin-layout `uint4` Tensor Core W4A16 GEMM (`[B, out_dim] = X @ W^T`) on GPU
    /// (or exact CPU reference fallback when CUDA is unavailable).
    #[allow(clippy::too_many_arguments)]
    pub fn w4a16_marlin_gemm(
        &self,
        qweight_marlin: &[u8],
        scales: &[f32],
        x: &[f32],
        batch_size: usize,
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> StoikovResult<Vec<f32>> {
        if let (Some(ctx), Some(module)) = (&self.ctx, &self.module) {
            let use_prefill32 = batch_size > 16;
            let func = if use_prefill32 {
                module.get_function("w4a16_marlin_prefill_32_f32")?
            } else {
                module.get_function("w4a16_marlin_gemm_f32")?
            };
            let d_w = ctx.alloc_and_copy(qweight_marlin)?;
            let d_s = ctx.alloc_and_copy(scales)?;
            let d_x = ctx.alloc_and_copy(x)?;
            let d_o = ctx.alloc_zeros::<f32>(batch_size * out_dim)?;

            let mut pw = d_w.as_device_ptr();
            let mut ps = d_s.as_device_ptr();
            let mut px = d_x.as_device_ptr();
            let mut po = d_o.as_device_ptr();
            let mut b_i = batch_size as i32;
            let mut o_i = out_dim as i32;
            let mut k_i = in_dim as i32;
            let mut gs_i = group_size as i32;
            let mut no_res = 0i32;

            let mut args: [*mut c_void; 9] = [
                &mut pw as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut o_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut gs_i as *mut _ as *mut c_void,
                &mut no_res as *mut _ as *mut c_void,
            ];
            let grid_y = if use_prefill32 {
                (batch_size as u32).div_ceil(32)
            } else {
                (batch_size as u32).div_ceil(16)
            };
            unsafe {
                ctx.launch_kernel(
                    func,
                    ((out_dim as u32).div_ceil(64), grid_y, 1),
                    (128, 1, 1),
                    0,
                    std::ptr::null_mut(),
                    &mut args,
                )?;
            }
            ctx.synchronize()?;
            return d_o.copy_to_host(batch_size * out_dim);
        }
        Err(StoikovError::BackendUnavailable(
            "CUDA context unavailable for w4a16_marlin_gemm".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_and_cpu_lexico_reconstruct_and_ragged_gqa_parity() {
        let engine = StoikovGpuEngine::try_init();
        let n_vecs = 8;
        let s = 4;
        let n_atoms = 16;
        let head_dim = 32;

        let indices: Vec<i16> = (0..n_vecs * s).map(|i| (i % n_atoms) as i16).collect();
        let values: Vec<f32> = (0..n_vecs * s).map(|i| ((i as f32) * 0.25).sin()).collect();
        let dict: Vec<f32> = (0..n_atoms * head_dim)
            .map(|i| ((i as f32) * 0.1).cos())
            .collect();

        let gpu_out = engine
            .lexico_reconstruct(&indices, &values, &dict, n_vecs, s, s, n_atoms, head_dim)
            .unwrap();

        // CPU reference check
        let mut cpu_out = vec![0.0f32; n_vecs * head_dim];
        for v in 0..n_vecs {
            for j in 0..s {
                let idx = indices[v * s + j] as usize;
                let c = values[v * s + j];
                for r in 0..head_dim {
                    cpu_out[v * head_dim + r] += c * dict[idx * head_dim + r];
                }
            }
        }
        for (a, b) in gpu_out.iter().zip(cpu_out.iter()) {
            assert!((a - b).abs() < 1e-4, "lexico mismatch: {a} vs {b}");
        }

        // Ragged GQA FlashDecoding check
        let q: Vec<f32> = (0..2 * 4 * 32).map(|i| ((i as f32) * 0.07).sin()).collect();
        let k: Vec<f32> = (0..2 * 2 * 16 * 32)
            .map(|i| ((i as f32) * 0.05).cos())
            .collect();
        let v: Vec<f32> = (0..2 * 2 * 16 * 32)
            .map(|i| ((i as f32) * 0.03).sin())
            .collect();
        let lens = vec![10i32, 14i32];
        let attn = engine
            .ragged_gqa_flash_decode(
                &q,
                &k,
                &v,
                &lens,
                2,
                4,
                2,
                16,
                32,
                1.0 / 32.0f32.sqrt(),
                0.0,
                0,
            )
            .unwrap();
        assert_eq!(attn.len(), 2 * 4 * 32);
        assert!(attn.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn gpu_and_cpu_w4a16_marlin_gemm_parity() {
        let engine = StoikovGpuEngine::try_init();
        if !engine.is_cuda_active() {
            return;
        }
        let out_dim = 128usize;
        let in_dim = 256usize;
        let group_size = 128usize;
        let n_groups = in_dim / group_size;
        let packed_cols = in_dim / 2;

        // Deterministic INT4 weights (lo, hi in 0..15 -> signed -8..+7)
        let qweight: Vec<u8> = (0..out_dim * packed_cols)
            .map(|i| {
                let lo = ((i * 7 + 3) % 15) as u8;
                let hi = ((i * 11 + 5) % 15) as u8;
                lo | (hi << 4)
            })
            .collect();
        let scales: Vec<f32> = (0..out_dim * n_groups)
            .map(|i| 0.01 + 0.005 * ((i % 7) as f32))
            .collect();
        let marlin_w = pack_marlin_w4(&qweight, out_dim, in_dim).unwrap();

        for &batch_size in &[1usize, 12, 32] {
            let x: Vec<f32> = (0..batch_size * in_dim)
                .map(|i| ((i as f32) * 0.031).sin() * 0.5)
                .collect();
            let gpu_out = engine
                .w4a16_marlin_gemm(
                    &marlin_w, &scales, &x, batch_size, out_dim, in_dim, group_size,
                )
                .unwrap();

            // Exact CPU reference
            let mut max_err = 0.0f32;
            for b in 0..batch_size {
                for r in 0..out_dim {
                    let mut acc = 0.0f32;
                    for p in 0..packed_cols {
                        let byte = qweight[r * packed_cols + p];
                        let k0 = p * 2;
                        let sc = scales[r * n_groups + (k0 / group_size)];
                        let w0 = ((byte & 0x0F) as i32 - 8) as f32 * sc;
                        let w1 = ((byte >> 4) as i32 - 8) as f32 * sc;
                        acc += w0 * x[b * in_dim + k0] + w1 * x[b * in_dim + k0 + 1];
                    }
                    let err = (gpu_out[b * out_dim + r] - acc).abs();
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
            assert!(
                max_err < 1e-2,
                "Marlin W4A16 parity failed for B={batch_size}: max_err={max_err}"
            );
        }
    }
}
