//! Real-Checkpoints Multi-Model Benchmark Suite (`stoikov-bench::real_models`)
//! for:
//! 1. `soketlabs/EKA-1` (`/mnt/storage/AI/EKA-1/model.safetensors`, 49 GiB, 52L Mamba-2 + MLA + MoE)
//! 2. `Inkling-2-Mini` (`/mnt/storage/AI/Inkling-2-Mini/model-00001-of-00001.safetensors`, 19 GiB, 24->48L Looped GQA)
//! 3. `Qwen2.5-7B-Instruct` (`/mnt/storage/Projects/HashCode/models/Qwen2.5-7B-Instruct/model-00001-of-00004.safetensors`, 13.3 GiB, 28L GQA)

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;
use stoikov_cache::{StoikovCacheConfig, StoikovKVCache};
use stoikov_calibration::create_mock_artifacts;
use stoikov_codec::ElasticLexicoCodec;
use stoikov_core::{PolicyMode, StoikovResult};
use stoikov_cuda::StoikovGpuEngine;
use stoikov_models::{dequant_w4a16, pack_w4a16, Int8RowLinear, SafeTensorsReader};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBenchmarkEntry {
    pub model_name: String,
    pub checkpoint_path: String,
    pub checkpoint_size_gib: f64,
    pub num_tensors_in_shard: usize,
    pub header_parse_ms: f64,
    pub streamed_tensor_name: String,
    pub streamed_tensor_shape: Vec<usize>,
    pub pread_stream_ms: f64,
    pub pread_bandwidth_gb_s: f64,
    pub int8_quant_ms: f64,
    pub int8_rel_l2_error: f64,
    pub w4a16_pack_ms: f64,
    pub w4a16_rel_l2_error: f64,
    pub kv_geometry: String,
    pub kv_seq_len: usize,
    pub kv_fp16_bytes: usize,
    pub kv_hybrid_bytes: usize,
    pub kv_savings_pct: f64,
    pub kv_update_ms: f64,
    pub kv_crop_us: f64,
    pub lexico_encode_ms: f64,
    pub lexico_cosine_sim: f64,
    pub cuda_nvrtc_active: bool,
    pub gpu_lexico_reconstruct_us: f64,
    pub gpu_ragged_gqa_decode_us: f64,
    pub gpu_resident_splitk_graph_us: f64,
    pub gpu_splitk_speedup_x: f64,
    pub gpu_splitk_max_err: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealModelsBenchmarkReport {
    pub gpu_device: String,
    pub gpu_arch: String,
    pub cuda_nvrtc_active: bool,
    pub models: Vec<ModelBenchmarkEntry>,
}

struct ModelSpec {
    name: &'static str,
    shard_path: &'static str,
    preferred_tensor_patterns: &'static [&'static str],
    num_layers_kv: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
}

pub fn run_real_models_benchmark() -> StoikovResult<RealModelsBenchmarkReport> {
    let gpu = StoikovGpuEngine::try_init();
    let specs = [
        ModelSpec {
            name: "EKA-1 (52L Hybrid Mamba-2 + MLA + MoE)",
            shard_path: "/mnt/storage/AI/EKA-1/model.safetensors",
            preferred_tensor_patterns: &["kv_b_proj", "q_b_proj", "q_a_proj", "o_proj"],
            num_layers_kv: 6, // 6 MLA layers
            num_q_heads: 32,
            num_kv_heads: 32,
            head_dim: 128,
            seq_len: 512,
        },
        ModelSpec {
            name: "Inkling-2-Mini (24->48L Looped GQA)",
            shard_path: "/mnt/storage/AI/Inkling-2-Mini/model-00001-of-00001.safetensors",
            preferred_tensor_patterns: &["k_proj", "v_proj", "q_proj", "qkv", "o_proj"],
            num_layers_kv: 8, // representative 8-pass slice of 48L schedule for fast CPU+GPU bench
            num_q_heads: 24,
            num_kv_heads: 8,
            head_dim: 128,
            seq_len: 512,
        },
        ModelSpec {
            name: "Qwen2.5-7B-Instruct (28L GQA)",
            shard_path: "/mnt/storage/Projects/HashCode/models/Qwen2.5-7B-Instruct/model-00001-of-00004.safetensors",
            preferred_tensor_patterns: &["layers.0.self_attn.k_proj.weight", "k_proj", "q_proj"],
            num_layers_kv: 8, // representative 8-layer slice of 28L
            num_q_heads: 28,
            num_kv_heads: 4,
            head_dim: 128,
            seq_len: 512,
        },
    ];

    let mut entries = Vec::new();
    for spec in &specs {
        if !Path::new(spec.shard_path).exists() {
            continue;
        }
        entries.push(bench_single_model(&gpu, spec)?);
    }

    let active = gpu.is_cuda_active();
    Ok(RealModelsBenchmarkReport {
        gpu_device: gpu.profile.device_name,
        gpu_arch: gpu.profile.arch,
        cuda_nvrtc_active: active,
        models: entries,
    })
}

fn bench_single_model(
    gpu: &StoikovGpuEngine,
    spec: &ModelSpec,
) -> StoikovResult<ModelBenchmarkEntry> {
    // 1. Zero-mmap O_NOFOLLOW Safetensors header parse
    let t_hdr = Instant::now();
    let reader = SafeTensorsReader::open(spec.shard_path)?;
    let header_parse_ms = t_hdr.elapsed().as_secs_f64() * 1000.0;
    let ckpt_gib = reader.file_size() as f64 / (1024.0 * 1024.0 * 1024.0);
    let num_tensors = reader.tensors.len();

    // Find a real 2D float weight tensor matching preferred patterns (capped <= 32M elements so bench stays fast)
    let mut chosen_name: Option<String> = None;
    for pat in spec.preferred_tensor_patterns {
        let mut cands: Vec<(&String, usize)> = reader
            .tensors
            .iter()
            .filter(|(k, m)| {
                k.contains(pat)
                    && m.shape.len() == 2
                    && matches!(m.dtype.as_str(), "BF16" | "F16" | "F32")
                    && m.shape[0] * m.shape[1] <= 32_000_000
                    && m.shape[0] >= 128
                    && m.shape[1] >= 128
            })
            .map(|(k, m)| (k, m.shape[0] * m.shape[1]))
            .collect();
        cands.sort_by_key(|&(_, sz)| sz);
        if let Some((k, _)) = cands.first() {
            chosen_name = Some((*k).clone());
            break;
        }
    }
    let tensor_name = chosen_name.unwrap_or_else(|| {
        reader
            .tensors
            .iter()
            .find(|(_, m)| {
                m.shape.len() == 2
                    && matches!(m.dtype.as_str(), "BF16" | "F16" | "F32")
                    && m.shape[0] * m.shape[1] <= 16_000_000
            })
            .map(|(k, _)| k.clone())
            .unwrap()
    });

    // 2. Stream real weight tensor via O_NOFOLLOW pread
    let t_read = Instant::now();
    let (shape, weights) = reader.read_tensor_f32(&tensor_name)?;
    let pread_ms = t_read.elapsed().as_secs_f64() * 1000.0;
    let raw_bytes = {
        let meta = &reader.tensors[&tensor_name];
        (meta.data_offsets[1] - meta.data_offsets[0]) as f64
    };
    let pread_gb_s = (raw_bytes / 1e9) / (pread_ms / 1000.0).max(1e-6);

    // 3. Real weight INT8 row-wise & W4A16 group-128 quantization on a [512, cols] slice
    let rows = shape[0].min(512);
    let cols = shape[1];
    let w_slice = &weights[..rows * cols];

    let t_i8 = Instant::now();
    let i8_lin = Int8RowLinear::from_f32(w_slice, rows, cols)?;
    let int8_ms = t_i8.elapsed().as_secs_f64() * 1000.0;
    let mut i8_recon = vec![0.0f32; w_slice.len()];
    for r in 0..rows {
        let sc = i8_lin.scales[r].to_f32();
        for c in 0..cols {
            i8_recon[r * cols + c] = (i8_lin.weight_q[r * cols + c] as f32) * sc;
        }
    }
    let int8_err = rel_l2(w_slice, &i8_recon);

    let t_w4 = Instant::now();
    let w4_lin = pack_w4a16(w_slice, rows, cols, 128)?;
    let w4_ms = t_w4.elapsed().as_secs_f64() * 1000.0;
    let w4_recon = dequant_w4a16(&w4_lin);
    let w4_err = rel_l2(w_slice, &w4_recon);

    // 4. Exact-geometry StoikovKVCache + ElasticLexicoCodec using real weight activations
    let d = spec.head_dim;
    let h_kv = spec.num_kv_heads;
    let l_cnt = spec.num_layers_kv;
    let seq = spec.seq_len;
    let art = create_mock_artifacts(l_cnt, h_kv, d, 16, 128, 0.1, 42)?;
    let codec = ElasticLexicoCodec::new(
        l_cnt,
        d,
        128,
        &art.dictionary_d,
        Some(&art.w_ridge),
        0.1,
        0.04,
    )?;

    // Build realistic KV vectors derived from the real streamed checkpoint weights
    let mut k_layer = vec![0.0f32; h_kv * seq * d];
    let mut v_layer = vec![0.0f32; h_kv * seq * d];
    for i in 0..k_layer.len() {
        k_layer[i] = weights[i % weights.len()];
        v_layer[i] = weights[(i * 7 + 13) % weights.len()];
    }

    let mut cache = StoikovKVCache::new(
        art,
        StoikovCacheConfig {
            n_b: 64,
            keep_ratio: 0.20,
            s_budget: 16,
            policy_mode: PolicyMode::Hybrid,
            ..StoikovCacheConfig::default()
        },
    )?;

    let t_kv = Instant::now();
    for l in 0..l_cnt {
        let _ = cache.update(l, &k_layer, &v_layer, seq)?;
    }
    let kv_update_ms = t_kv.elapsed().as_secs_f64() * 1000.0;
    let tel = cache.get_telemetry_summary();
    let kv_fp16_bytes = tel["fp16_bytes"].as_u64().unwrap_or(0) as usize;
    let kv_hybrid_bytes = tel["compressed_bytes"].as_u64().unwrap_or(0) as usize;
    let kv_savings_pct = tel["memory_savings_pct"].as_f64().unwrap_or(0.0);

    let t_crop = Instant::now();
    cache.crop(seq - 8)?;
    let kv_crop_us = t_crop.elapsed().as_secs_f64() * 1e6;

    // Sparse codec benchmark on 128 real-weight-derived vectors
    let sample_x = &k_layer[..128 * d];
    let t_lex = Instant::now();
    let enc = codec.encode(sample_x, 0, 16, 0.04, true)?;
    let lexico_encode_ms = t_lex.elapsed().as_secs_f64() * 1000.0;
    let dec = codec.decode(&enc, 0, None)?;
    let lexico_cos =
        ElasticLexicoCodec::evaluate_reconstruction(sample_x, &dec, d).cosine_similarity;

    // 5. Live RTX 4060 NVRTC CUDA kernels at exact model geometry
    let idx_i16: Vec<i16> = (0..seq * 16).map(|i| (i % 128) as i16).collect();
    let vals_f32 = vec![0.25f32; seq * 16];
    let dict_t = &codec.d_t_mats[..128 * d];
    // Warmup + measure
    let _ = gpu.lexico_reconstruct(&idx_i16, &vals_f32, dict_t, seq, 16, 16, 128, d)?;
    let t_glex = Instant::now();
    let _ = gpu.lexico_reconstruct(&idx_i16, &vals_f32, dict_t, seq, 16, 16, 128, d)?;
    let gpu_lex_us = t_glex.elapsed().as_secs_f64() * 1e6;

    let q_gpu = vec![0.1f32; spec.num_q_heads * d];
    let lens = vec![seq as i32];
    let _ = gpu.ragged_gqa_flash_decode(
        &q_gpu,
        &k_layer,
        &v_layer,
        &lens,
        1,
        spec.num_q_heads,
        h_kv,
        seq,
        d,
        1.0 / (d as f32).sqrt(),
        0.0,
        0,
    )?;
    let t_ggqa = Instant::now();
    let ref_out = gpu.ragged_gqa_flash_decode(
        &q_gpu,
        &k_layer,
        &v_layer,
        &lens,
        1,
        spec.num_q_heads,
        h_kv,
        seq,
        d,
        1.0 / (d as f32).sqrt(),
        0.0,
        0,
    )?;
    let gpu_gqa_us = t_ggqa.elapsed().as_secs_f64() * 1e6;

    // 6. Zero-PCIe Persistent Resident Split-K (split_k=8) + float4 + CUDA Graph Replay!
    let (gpu_resident_splitk_graph_us, gpu_splitk_max_err) = if gpu.is_cuda_active() {
        let sess = gpu.create_resident_decode_session(
            &q_gpu,
            &k_layer,
            &v_layer,
            &lens,
            1,
            spec.num_q_heads,
            h_kv,
            seq,
            d,
            8,
            1.0 / (d as f32).sqrt(),
            0.0,
            0,
        )?;
        // Warmup + parity check
        sess.launch_async()?;
        sess.synchronize()?;
        let split_out = sess.copy_output_to_host()?;
        let max_err = ref_out
            .iter()
            .zip(split_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        // Steady-state 200-step CUDA Graph replay (zero malloc, zero PCIe)
        let n_iters = 200usize;
        let t_gr = Instant::now();
        for _ in 0..n_iters {
            sess.launch_async()?;
        }
        sess.synchronize()?;
        let per_step_us = (t_gr.elapsed().as_secs_f64() * 1e6) / (n_iters as f64);
        (per_step_us, max_err)
    } else {
        (gpu_gqa_us, 0.0)
    };
    let gpu_splitk_speedup_x = gpu_gqa_us / gpu_resident_splitk_graph_us.max(1e-3);

    Ok(ModelBenchmarkEntry {
        model_name: spec.name.to_string(),
        checkpoint_path: spec.shard_path.to_string(),
        checkpoint_size_gib: (ckpt_gib * 100.0).round() / 100.0,
        num_tensors_in_shard: num_tensors,
        header_parse_ms: (header_parse_ms * 100.0).round() / 100.0,
        streamed_tensor_name: tensor_name,
        streamed_tensor_shape: shape,
        pread_stream_ms: (pread_ms * 100.0).round() / 100.0,
        pread_bandwidth_gb_s: (pread_gb_s * 100.0).round() / 100.0,
        int8_quant_ms: (int8_ms * 100.0).round() / 100.0,
        int8_rel_l2_error: (int8_err * 10000.0).round() / 10000.0,
        w4a16_pack_ms: (w4_ms * 100.0).round() / 100.0,
        w4a16_rel_l2_error: (w4_err * 10000.0).round() / 10000.0,
        kv_geometry: format!("L={l_cnt}, H_q={}, H_kv={h_kv}, D={d}", spec.num_q_heads),
        kv_seq_len: seq,
        kv_fp16_bytes,
        kv_hybrid_bytes,
        kv_savings_pct: (kv_savings_pct * 100.0).round() / 100.0,
        kv_update_ms: (kv_update_ms * 100.0).round() / 100.0,
        kv_crop_us: (kv_crop_us * 100.0).round() / 100.0,
        lexico_encode_ms: (lexico_encode_ms * 100.0).round() / 100.0,
        lexico_cosine_sim: (lexico_cos * 10000.0).round() / 10000.0,
        cuda_nvrtc_active: gpu.is_cuda_active(),
        gpu_lexico_reconstruct_us: (gpu_lex_us * 10.0).round() / 10.0,
        gpu_ragged_gqa_decode_us: (gpu_gqa_us * 10.0).round() / 10.0,
        gpu_resident_splitk_graph_us: (gpu_resident_splitk_graph_us * 10.0).round() / 10.0,
        gpu_splitk_speedup_x: (gpu_splitk_speedup_x * 10.0).round() / 10.0,
        gpu_splitk_max_err,
    })
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut norm_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        diff_sq += d * d;
        norm_sq += (x as f64) * (x as f64);
    }
    diff_sq.sqrt() / norm_sq.sqrt().max(1e-12)
}
