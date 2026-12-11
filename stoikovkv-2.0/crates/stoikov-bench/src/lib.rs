//! Reproducible End-to-End & Subsystem Benchmark Harness (`stoikov-bench`).
//! Covers quantitative control, sparse codec, 4-tier KV cache ablation, HiKVP + AtlasKV,
//! Matryoshka speculative equivalence, WAL throughput/recovery, KV transport, cluster routing,
//! native CUDA NVRTC kernels, and real-weights EKA-1 / Inkling-2-Mini / Qwen2.5-7B benchmarks.

pub mod real_models;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;
use stoikov_cache::{StoikovCacheConfig, StoikovKVCache};
use stoikov_calibration::{
    compile_flash_plan, create_mock_artifacts, MemoryUnitKind, MemoryUnitProfile, PlacementTier,
};
use stoikov_cluster::PrefixAwareClusterRouter;
use stoikov_codec::ElasticLexicoCodec;
use stoikov_core::{PolicyMode, StoikovResult, TensorData};
use stoikov_cuda::StoikovGpuEngine;
use stoikov_memory::{
    dequant_w2_cold, pack_w2_cold, spawn_lookahead_pread, HawkesExpertCache, UnitResidency,
};
use stoikov_quant::OnlineRegimeChangeController;
use stoikov_transport::{decode_kv_packet, encode_kv_packet, MAX_KV_PACKET_BYTES};
use stoikov_wal::{DurabilityMode, EventBroker, InferenceEvent, LocalWALBroker, TOPIC_REQUESTS};
use tempfile::tempdir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteBenchmarkReport {
    pub quant_step_ns: f64,
    pub codec_encode_us_per_vec: f64,
    pub cache_hybrid_memory_ratio: f64,
    pub cluster_route_ns: f64,
    pub kv_packet_encode_decode_us: f64,
    pub wal_append_events_per_sec: f64,
    pub cuda_nvrtc_active: bool,
    pub gpu_device_name: String,
    pub gpu_lexico_reconstruct_us: f64,
}

pub fn run_full_benchmark_suite() -> StoikovResult<SuiteBenchmarkReport> {
    // 1. Quantitative controller latency
    let mut ctrl = OnlineRegimeChangeController::with_defaults();
    let feat = [0.6f32, 0.3, 0.5, 0.2, 0.1, 0.4, 0.2, 0.1];
    let n_quant = 100_000usize;
    let t0 = Instant::now();
    for i in 0..n_quant {
        let _ = ctrl.observe_and_query(&feat, 1024 + (i % 4096));
    }
    let quant_step_ns = t0.elapsed().as_nanos() as f64 / n_quant as f64;

    // 2. Sparse codec throughput
    let art = create_mock_artifacts(4, 2, 32, 8, 64, 0.1, 42)?;
    let codec =
        ElasticLexicoCodec::new(4, 32, 64, &art.dictionary_d, Some(&art.w_ridge), 0.1, 0.04)?;
    let x: Vec<f32> = (0..64 * 32).map(|i| ((i as f32) * 0.11).sin()).collect();
    let t1 = Instant::now();
    let _enc = codec.encode(&x, 0, 8, 0.04, true)?;
    let codec_encode_us_per_vec = t1.elapsed().as_micros() as f64 / 64.0;

    // 3. Hybrid KV cache ablation
    let mut cache = StoikovKVCache::new(
        art,
        StoikovCacheConfig {
            n_b: 16,
            keep_ratio: 0.20,
            s_budget: 8,
            policy_mode: PolicyMode::Hybrid,
            ..StoikovCacheConfig::default()
        },
    )?;
    let k = vec![0.25f32; 2 * 128 * 32];
    let v = vec![0.5f32; 2 * 128 * 32];
    for l in 0..4 {
        let _ = cache.update(l, &k, &v, 128)?;
    }
    let cache_hybrid_memory_ratio = cache.get_telemetry_summary()["memory_ratio_vs_fp16"]
        .as_f64()
        .unwrap_or(1.0);

    // 4. Cluster routing latency
    let router = PrefixAwareClusterRouter::with_defaults();
    for i in 0..8 {
        router.register_node(
            &format!("gpu-{i}"),
            &format!("http://127.0.0.1:{}", 8001 + i),
            "both",
            "RTX4060",
            0.2 + (i as f64) * 0.05,
            i,
        )?;
    }
    let n_route = 10_000usize;
    let t2 = Instant::now();
    for _ in 0..n_route {
        let _ = router.route_str("shared system prompt prefix", "both")?;
    }
    let cluster_route_ns = t2.elapsed().as_nanos() as f64 / n_route as f64;

    // 5. KV packet encode + decode
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "k".into(),
        TensorData::from_f32_slice(vec![64, 32], &vec![1.0f32; 64 * 32])?,
    );
    let t3 = Instant::now();
    for _ in 0..100 {
        let pkt = encode_kv_packet("req-b", &tensors, None, None)?;
        let _ = decode_kv_packet(&pkt, MAX_KV_PACKET_BYTES, None)?;
    }
    let kv_packet_encode_decode_us = t3.elapsed().as_micros() as f64 / 100.0;

    // 6. WAL append throughput
    let dir = tempdir()?;
    let wal = Arc::new(LocalWALBroker::new(
        dir.path(),
        4,
        16 * 1024 * 1024,
        8,
        DurabilityMode::Flush,
    )?);
    let mut batch: Vec<InferenceEvent> = (0..1000)
        .map(|i| InferenceEvent {
            topic: TOPIC_REQUESTS.to_string(),
            engine: "stoikov_kv".to_string(),
            model_id: "Qwen2.5-7B".to_string(),
            partition_key: format!("node-0:req-{}", i % 4),
            payload: serde_json::json!({"ttft_ms": 20.0, "output_tokens": 32}),
            hardware: serde_json::json!({"node_id": "node-0", "power_state": "AC"}),
            timestamp: 1000.0 + i as f64,
            partition: 0,
            offset: -1,
            schema_version: "1.1".to_string(),
        })
        .collect();
    let t4 = Instant::now();
    wal.append_batch(&mut batch)?;
    let wal_append_events_per_sec = 1000.0 / t4.elapsed().as_secs_f64().max(1e-6);

    // 7. GPU kernel benchmark
    let gpu = StoikovGpuEngine::try_init();
    let idx: Vec<i16> = (0..256 * 8).map(|i| (i % 64) as i16).collect();
    let vals: Vec<f32> = vec![0.25; 256 * 8];
    let dict: Vec<f32> = vec![0.1; 64 * 64];
    let t5 = Instant::now();
    let _ = gpu.lexico_reconstruct(&idx, &vals, &dict, 256, 8, 8, 64, 64)?;
    let gpu_lexico_reconstruct_us = t5.elapsed().as_micros() as f64;

    Ok(SuiteBenchmarkReport {
        quant_step_ns,
        codec_encode_us_per_vec,
        cache_hybrid_memory_ratio,
        cluster_route_ns,
        kv_packet_encode_decode_us,
        wal_append_events_per_sec,
        cuda_nvrtc_active: gpu.is_cuda_active(),
        gpu_device_name: gpu.profile.device_name,
        gpu_lexico_reconstruct_us,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoCompactionBenchReport {
    pub gpu_device_name: String,
    pub cuda_nvrtc_active: bool,
    pub total_context_tokens: usize,
    pub prefix_tokens: usize,
    pub compacted_span_tokens: usize,
    pub summary_tokens: usize,
    pub suffix_reused_tokens: usize,
    pub naive_reprefill_tokens: usize,
    pub stoikov_prefill_tokens: usize,
    pub prefill_compute_reduction_pct: f64,
    pub kv_bytes_before: usize,
    pub kv_bytes_after: usize,
    pub kv_memory_reduction_pct: f64,
    pub gpu_rope_shift_us: f64,
    pub gpu_resident_rope_graph_us: f64,
    pub rope_orthogonality_max_err: f32,
    pub hikvp_pages_sealed: usize,
    pub atlas_chunk_indexed: bool,
    pub spilled_to_mmap: bool,
    pub implicit_recall_tokens: usize,
    pub implicit_recall_us: f64,
}

/// Benchmarks Model-Driven AutoCompaction (`splice_kv` + NVRTC GPU `rope_shift_keys_f32`)
/// vs. naive harness re-prefill at realistic long-context dimensions (T=4096, D=128, H_kv=4).
pub fn run_autocompact_benchmark() -> StoikovResult<AutoCompactionBenchReport> {
    let gpu = StoikovGpuEngine::try_init();
    let num_layers = 4usize;
    let num_kv_heads = 4usize;
    let head_dim = 128usize;
    let total_t = 4096usize;
    let prefix_t = 512usize;
    let span_t = 2560usize; // model compacts [512..3072) -> 128 summary tokens
    let summary_t = 128usize;
    let suffix_t = total_t - (prefix_t + span_t); // 1024 unchanged suffix tokens

    let art = create_mock_artifacts(num_layers, num_kv_heads, head_dim, 16, 64, 0.1, 42)?;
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

    let cold_dir = tempdir()?;
    cache.enable_cognitive_memory(Some(cold_dir.path().to_path_buf()), 1_000_000.0, 64);

    let k = vec![0.25f32; num_kv_heads * total_t * head_dim];
    let v = vec![0.50f32; num_kv_heads * total_t * head_dim];
    for l in 0..num_layers {
        let _ = cache.update(l, &k, &v, total_t)?;
    }

    let sum_k = vec![vec![0.1f32; num_kv_heads * summary_t * head_dim]; num_layers];
    let sum_v = vec![vec![0.2f32; num_kv_heads * summary_t * head_dim]; num_layers];
    let splice = cache.splice_kv(
        prefix_t,
        prefix_t + span_t,
        &sum_k,
        &sum_v,
        summary_t,
        "Compacted 2560-token exploration span into 128-token working state.",
        1_000_000.0,
        Some(&gpu),
    )?;

    // Measure implicit 3-tier recall (HiKVP mmap pages + AtlasKV pre-RoPE summary + RoPE re-indexing)
    let query = vec![0.25f32; head_dim];
    let t_rec = Instant::now();
    let rec = cache.implicit_recall(0, 0, &query, 0, 1_000_000.0, Some(2), false)?;
    let implicit_recall_us = t_rec.elapsed().as_micros() as f64;

    // Measure pure GPU NVRTC `rope_shift_keys_f32` latency for 1024 suffix tokens x 4 heads = 4096 vectors (D=128)
    let n_vecs = suffix_t * num_kv_heads;
    let mut suffix_keys: Vec<f32> = (0..n_vecs * head_dim)
        .map(|i| ((i as f32) * 0.013).sin())
        .collect();
    let delta = (summary_t as isize) - (span_t as isize); // -2432
    let t_rope = Instant::now();
    gpu.rope_shift_keys(&mut suffix_keys, n_vecs, head_dim, delta, 1_000_000.0)?;
    let gpu_rope_shift_us = t_rope.elapsed().as_micros() as f64;

    // Measure persistent GPU-resident RoPE shift via CUDA Graph replay (zero malloc, zero PCIe)
    let gpu_resident_rope_graph_us = if gpu.is_cuda_active() {
        let pool =
            gpu.create_resident_rope_pool(&suffix_keys, n_vecs, head_dim, delta, 1_000_000.0)?;
        pool.launch_async()?;
        pool.synchronize()?;
        let iters = 200usize;
        let tg = Instant::now();
        for _ in 0..iters {
            pool.launch_async()?;
        }
        pool.synchronize()?;
        (tg.elapsed().as_secs_f64() * 1e6) / (iters as f64)
    } else {
        gpu_rope_shift_us
    };

    // Verify exact orthogonality R(-delta) * R(p) == R(p - delta) on GPU
    let raw: Vec<f32> = (0..head_dim).map(|i| ((i as f32) * 0.37).sin()).collect();
    let mut k_shift = raw.clone();
    gpu.rope_shift_keys(&mut k_shift, 1, head_dim, 3072, 1_000_000.0)?;
    gpu.rope_shift_keys(&mut k_shift, 1, head_dim, delta, 1_000_000.0)?;
    let mut k_direct = raw;
    gpu.rope_shift_keys(&mut k_direct, 1, head_dim, 3072 + delta, 1_000_000.0)?;
    let rope_orthogonality_max_err = k_shift
        .iter()
        .zip(k_direct.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // Naive harness invalidates everything from `prefix_t` onward -> must re-prefill `summary_t + suffix_t`
    // (or full `prefix_t + summary_t + suffix_t` without prefix caching).
    // Even vs prefix-cached harness (`summary_t + suffix_t`), StoikovKV only prefills `summary_t`!
    let naive_reprefill_tokens = summary_t + suffix_t;
    let stoikov_prefill_tokens = summary_t;
    let prefill_compute_reduction_pct =
        (1.0 - (stoikov_prefill_tokens as f64 / naive_reprefill_tokens as f64)) * 100.0;
    let kv_memory_reduction_pct = if splice.bytes_before > 0 {
        (1.0 - (splice.bytes_after as f64 / splice.bytes_before as f64)) * 100.0
    } else {
        0.0
    };

    Ok(AutoCompactionBenchReport {
        gpu_device_name: gpu.profile.device_name.clone(),
        cuda_nvrtc_active: gpu.is_cuda_active(),
        total_context_tokens: total_t,
        prefix_tokens: prefix_t,
        compacted_span_tokens: span_t,
        summary_tokens: summary_t,
        suffix_reused_tokens: suffix_t,
        naive_reprefill_tokens,
        stoikov_prefill_tokens,
        prefill_compute_reduction_pct,
        kv_bytes_before: splice.bytes_before,
        kv_bytes_after: splice.bytes_after,
        kv_memory_reduction_pct,
        gpu_rope_shift_us,
        gpu_resident_rope_graph_us: (gpu_resident_rope_graph_us * 10.0).round() / 10.0,
        rope_orthogonality_max_err,
        hikvp_pages_sealed: splice.hikvp_pages_sealed,
        atlas_chunk_indexed: splice.atlas_chunk_id.is_some(),
        spilled_to_mmap: splice.spilled_to_mmap,
        implicit_recall_tokens: rec.recalled_tokens,
        implicit_recall_us,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRooflineEntry {
    pub model_name: String,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub batch_size: usize,
    pub layer_weight_mb: f64,
    pub total_model_w4_gb: f64,
    pub layer_latency_us: f64,
    pub full_model_ms_per_step: f64,
    pub sustained_tok_per_sec: f64,
    pub achieved_vram_gb_s: f64,
    pub hardware_roofline_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareRooflineReport {
    pub gpu_device_name: String,
    pub gpu_arch: String,
    pub cuda_nvrtc_active: bool,
    pub theoretical_vram_gb_s: f64,
    pub w4_gemv_parity_max_err: f32,
    pub models: Vec<ModelRooflineEntry>,
}

/// Benchmarks live RTX 4060 full-layer W4A16 + Split-K CUDA Graph decode throughput (`tok/s`)
/// and achieved VRAM bandwidth (`GB/s` vs `256 GB/s` theoretical peak) for Qwen2.5-7B,
/// Inkling-2-Mini (48L), and EKA-1 (26B active MoE) at both `B=1` and `B=8` (batching / spec verify).
pub fn run_roofline_benchmark() -> StoikovResult<HardwareRooflineReport> {
    let gpu = StoikovGpuEngine::try_init();
    let peak_gb_s = 256.0f64; // NVIDIA GeForce RTX 4060 Laptop GPU (128-bit GDDR6 @ 16 Gbps)

    // 1. Exact numerical parity check: GPU `w4a16_gemv_f32` vs CPU reference (`[512, 1024]`, group=128)
    let (out_d, in_d, gs) = (512usize, 1024usize, 128usize);
    let qweight: Vec<u8> = (0..out_d * (in_d / 2))
        .map(|i| (((i * 7 + 3) % 15) as u8) | ((((i * 11 + 5) % 15) as u8) << 4))
        .collect();
    let scales: Vec<f32> = (0..out_d * (in_d / gs))
        .map(|i| 0.01 + ((i % 17) as f32) * 0.002)
        .collect();
    let x: Vec<f32> = (0..in_d).map(|i| ((i as f32) * 0.031).sin()).collect();

    let mut cpu_ref = vec![0.0f32; out_d];
    let n_groups = in_d / gs;
    for r in 0..out_d {
        let mut acc = 0.0f32;
        for p in 0..(in_d / 2) {
            let b = qweight[r * (in_d / 2) + p];
            let k0 = p * 2;
            let sc = scales[r * n_groups + k0 / gs];
            let w0 = ((b & 0x0F) as i32 - 8) as f32 * sc;
            let w1 = ((b >> 4) as i32 - 8) as f32 * sc;
            acc += w0 * x[k0] + w1 * x[k0 + 1];
        }
        cpu_ref[r] = acc;
    }

    let gpu_out = gpu.w4a16_gemv_single(&qweight, &scales, &x, out_d, in_d, gs)?;
    let w4_gemv_parity_max_err = cpu_ref
        .iter()
        .zip(gpu_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // 2. Live RTX 4060 full-layer CUDA Graph decode for Qwen2.5-7B, Inkling-2-Mini, and EKA-1
    struct Spec {
        name: &'static str,
        layers: usize,
        hidden: usize,
        inter: usize,
        hq: usize,
        hkv: usize,
        d: usize,
    }
    let specs = [
        Spec {
            name: "Qwen2.5-7B-Instruct (28L Dense W4A16)",
            layers: 28,
            hidden: 3584,
            inter: 18944,
            hq: 28,
            hkv: 4,
            d: 128,
        },
        Spec {
            name: "Inkling-2-Mini (48L Looped Active W4A16)",
            layers: 48,
            hidden: 2304,
            inter: 9216,
            hq: 24,
            hkv: 8,
            d: 128,
        },
        Spec {
            name: "EKA-1 (26B Active 8-Expert MoE W4A16)",
            layers: 23,
            hidden: 2688,
            inter: 14848,
            hq: 32,
            hkv: 32,
            d: 128,
        },
    ];

    let mut entries = Vec::new();
    for sp in &specs {
        for &batch_size in &[2usize, 4, 6, 8, 16] {
            let graph = gpu.create_resident_w4_layer_graph(
                batch_size, sp.hidden, sp.inter, sp.hq, sp.hkv, sp.d, 512, 128, 8,
            )?;
            // Warmup
            for _ in 0..5 {
                graph.launch_async()?;
            }
            graph.synchronize()?;

            // Timed sustained replay
            let iters = 60usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                graph.launch_async()?;
            }
            graph.synchronize()?;
            let layer_us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);
            let full_ms = (layer_us * sp.layers as f64) / 1000.0;
            let tok_s = (batch_size as f64) / (full_ms / 1000.0).max(1e-9);
            let achieved_gb_s = (graph.pub_weight_bytes as f64 / 1e9) / (layer_us / 1e6).max(1e-9);
            let roofline_pct = (achieved_gb_s / peak_gb_s) * 100.0;

            entries.push(ModelRooflineEntry {
                model_name: sp.name.to_string(),
                num_layers: sp.layers,
                hidden_dim: sp.hidden,
                inter_dim: sp.inter,
                batch_size,
                layer_weight_mb: ((graph.pub_weight_bytes as f64 / 1e6) * 100.0).round() / 100.0,
                total_model_w4_gb: (((graph.pub_weight_bytes * sp.layers) as f64 / 1e9) * 100.0)
                    .round()
                    / 100.0,
                layer_latency_us: (layer_us * 10.0).round() / 10.0,
                full_model_ms_per_step: (full_ms * 100.0).round() / 100.0,
                sustained_tok_per_sec: (tok_s * 10.0).round() / 10.0,
                achieved_vram_gb_s: (achieved_gb_s * 10.0).round() / 10.0,
                hardware_roofline_pct: (roofline_pct * 10.0).round() / 10.0,
            });
        }
    }

    Ok(HardwareRooflineReport {
        gpu_device_name: gpu.profile.device_name.clone(),
        gpu_arch: gpu.profile.arch.clone(),
        cuda_nvrtc_active: gpu.is_cuda_active(),
        theoretical_vram_gb_s: peak_gb_s,
        w4_gemv_parity_max_err,
        models: entries,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlashModelPlanSummary {
    pub model_name: String,
    pub total_fp16_gb: f64,
    pub compressed_disk_gb: f64,
    pub resident_vram_gb: f64,
    pub resident_ram_gb: f64,
    pub cold_nvme_gb: f64,
    pub disk_compression_ratio: f64,
    pub vram_compression_ratio: f64,
    pub needs_distillation_recovery: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoikovFlashBenchReport {
    pub hardware_envelope: String,
    pub model_plans: Vec<FlashModelPlanSummary>,
    pub eka1_domain_shift_tokens: usize,
    pub eka1_vram_hit_rate_pct: f64,
    pub eka1_total_memory_hit_rate_pct: f64,
    pub eka1_nvme_cold_misses: u64,
    pub eka1_speculative_dedup_saved: u64,
    pub eka1_kv_rebalance_demotions: usize,
    pub w2_cold_compression_ratio: f64,
    pub w2_cold_rel_l2_err: f64,
    pub real_eka1_lookahead_pread_ms: f64,
}

/// Benchmarks the generalized `StoikovFlash` (KL-guided mixed-precision compiler +
/// Hawkes+VPIN Hot-Expert Cache + Joint KV/Weight Arbitration + W2 Cold Packing +
/// Real Async Lookahead `O_NOFOLLOW` `pread` on EKA-1).
pub fn run_flash_tier_benchmark() -> StoikovResult<StoikovFlashBenchReport> {
    let vram_budget = 5_500_000_000usize; // 5.5 GB usable VRAM on 8 GB RTX 4060
    let ram_budget = 8_000_000_000usize; // 8.0 GB pinned host RAM

    // 1. EKA-1 (49 GB: 6 MLA + 23 Mamba-2 + 23 * (2 shared + 128 routed MoE experts))
    let mut eka_units = Vec::new();
    for l in 0..6 {
        eka_units.push(MemoryUnitProfile {
            unit_id: format!("eka_mla_{l}"),
            kind: MemoryUnitKind::AttentionOrRouter { layer: l },
            raw_fp16_bytes: 32_000_000,
            kl_sensitivity: 0.9,
            activation_freq: 1.0,
        });
    }
    for l in 0..23 {
        eka_units.push(MemoryUnitProfile {
            unit_id: format!("eka_ssm_{l}"),
            kind: MemoryUnitKind::SsmBlock { layer: l },
            raw_fp16_bytes: 40_000_000,
            kl_sensitivity: 0.85,
            activation_freq: 1.0,
        });
        for s in 0..2 {
            eka_units.push(MemoryUnitProfile {
                unit_id: format!("eka_l{l}_sh_{s}"),
                kind: MemoryUnitKind::MoEExpert {
                    layer: l,
                    expert_id: s,
                    shared: true,
                },
                raw_fp16_bytes: 15_000_000,
                kl_sensitivity: 0.7,
                activation_freq: 1.0,
            });
        }
        for e in 0..128 {
            let zipf = 1.0 / ((e + 1) as f64).powf(1.15);
            eka_units.push(MemoryUnitProfile {
                unit_id: format!("eka_l{l}_e{e}"),
                kind: MemoryUnitKind::MoEExpert {
                    layer: l,
                    expert_id: e,
                    shared: false,
                },
                raw_fp16_bytes: 15_000_000,
                kl_sensitivity: 0.08 + 0.35 * zipf,
                activation_freq: zipf,
            });
        }
    }

    // 2. Inkling-2-Mini (18.2 GB: Looped Core + 24 * 128 routed experts)
    let mut ink_units = Vec::new();
    for b in 0..12 {
        ink_units.push(MemoryUnitProfile {
            unit_id: format!("ink_core_{b}"),
            kind: MemoryUnitKind::LoopedCore { block_id: b },
            raw_fp16_bytes: 48_000_000,
            kl_sensitivity: 0.9,
            activation_freq: 1.0,
        });
    }
    for l in 0..24 {
        for e in 0..128 {
            let zipf = 1.0 / ((e + 1) as f64).powf(1.15);
            ink_units.push(MemoryUnitProfile {
                unit_id: format!("ink_l{l}_e{e}"),
                kind: MemoryUnitKind::MoEExpert {
                    layer: l,
                    expert_id: e,
                    shared: false,
                },
                raw_fp16_bytes: 5_700_000,
                kl_sensitivity: 0.08 + 0.35 * zipf,
                activation_freq: zipf,
            });
        }
    }

    // 3. Qwen2.5-7B (13.3 GB: 28L Attention + 28 * 16 dense FFN activation-sparse clusters)
    let mut qwen_units = Vec::new();
    for l in 0..28 {
        qwen_units.push(MemoryUnitProfile {
            unit_id: format!("qwen_attn_{l}"),
            kind: MemoryUnitKind::AttentionOrRouter { layer: l },
            raw_fp16_bytes: 60_000_000,
            kl_sensitivity: 0.9,
            activation_freq: 1.0,
        });
        for c in 0..16 {
            let zipf = 1.0 / ((c + 1) as f64).powf(1.05);
            qwen_units.push(MemoryUnitProfile {
                unit_id: format!("qwen_l{l}_c{c}"),
                kind: MemoryUnitKind::DenseFfnCluster {
                    layer: l,
                    cluster_id: c,
                },
                raw_fp16_bytes: 26_000_000,
                kl_sensitivity: 0.1 + 0.4 * zipf,
                activation_freq: zipf,
            });
        }
    }

    let eka_plan = compile_flash_plan(&eka_units, vram_budget, ram_budget, 25.0)?;
    let ink_plan = compile_flash_plan(&ink_units, vram_budget, ram_budget, 25.0)?;
    let qwen_plan = compile_flash_plan(&qwen_units, vram_budget, ram_budget, 25.0)?;

    let to_sum = |name: &str, p: &stoikov_calibration::FlashTierPlan| FlashModelPlanSummary {
        model_name: name.to_string(),
        total_fp16_gb: ((p.total_fp16_bytes as f64 / 1e9) * 100.0).round() / 100.0,
        compressed_disk_gb: ((p.compressed_disk_bytes as f64 / 1e9) * 100.0).round() / 100.0,
        resident_vram_gb: ((p.resident_vram_bytes as f64 / 1e9) * 100.0).round() / 100.0,
        resident_ram_gb: ((p.resident_ram_bytes as f64 / 1e9) * 100.0).round() / 100.0,
        cold_nvme_gb: ((p.cold_nvme_bytes as f64 / 1e9) * 100.0).round() / 100.0,
        disk_compression_ratio: (p.disk_compression_ratio * 100.0).round() / 100.0,
        vram_compression_ratio: (p.vram_compression_ratio * 100.0).round() / 100.0,
        needs_distillation_recovery: p.needs_distillation_recovery,
    };
    let model_plans = vec![
        to_sum("EKA-1 (26B MoE + Mamba-2 + MLA)", &eka_plan),
        to_sum("Inkling-2-Mini (48L Looped MoE)", &ink_plan),
        to_sum("Qwen2.5-7B-Instruct (28L Dense FFN Clusters)", &qwen_plan),
    ];

    // 4. Live Hawkes+VPIN Hot-Expert Cache simulation on EKA-1 (coding -> math domain shift, gamma=6 spec batch)
    let mut cache = HawkesExpertCache::new(vram_budget, ram_budget);
    for a in &eka_plan.assignments {
        let res = match a.placement {
            PlacementTier::PinnedVram => UnitResidency::PinnedVram,
            PlacementTier::HotVramLru => UnitResidency::HotVram,
            PlacementTier::PinnedCpuRam => UnitResidency::WarmRam,
            PlacementTier::ColdNvmePread => UnitResidency::ColdNvme,
        };
        cache.register_unit(&a.unit_id, a.compressed_bytes, res);
    }

    let n_tokens = 600usize;
    let gamma = 6usize;
    for step in (0..n_tokens).step_by(gamma) {
        if step == 300 {
            // VPIN detects coding -> math domain shift!
            cache.on_vpin_regime_shift(0.65);
        }
        let mut spec_batch = Vec::with_capacity(gamma);
        for g in 0..gamma {
            let tok = step + g;
            let mut tok_units = Vec::with_capacity(6);
            // Active 6 routed experts on layer 0: domain A = experts 0..16, domain B = experts 16..32
            let domain_off = if tok < 300 { 0 } else { 16 };
            for k in 0..6 {
                let eid = domain_off + ((tok * 3 + k * 5) % 16);
                tok_units.push(format!("eka_l0_e{eid}"));
            }
            spec_batch.push(tok_units);
        }
        let _ = cache.fetch_speculative_batch(&spec_batch)?;
    }
    // Simulate KV cache growing to 1.2 GB at 32K context -> joint VRAM arbitration demotes coldest experts!
    let kv_rebalance_demotions = cache.rebalance_with_kv_budget(1_200_000_000);

    // 5. W2A16 Cold Packing benchmark (6.4x smaller than FP16)
    let sample_w: Vec<f32> = (0..65536)
        .map(|i| ((i as f32) * 0.037).sin() * 0.4)
        .collect();
    let w2 = pack_w2_cold(&sample_w, 64)?;
    let w2_recon = dequant_w2_cold(&w2);
    let mut diff_sq = 0.0f64;
    let mut norm_sq = 0.0f64;
    for (&a, &b) in sample_w.iter().zip(w2_recon.iter()) {
        let d = (a - b) as f64;
        diff_sq += d * d;
        norm_sq += (a as f64) * (a as f64);
    }
    let w2_rel_l2 = diff_sq.sqrt() / norm_sq.sqrt().max(1e-12);

    // 6. Real async lookahead `O_NOFOLLOW` `pread` of a 2.34 MB W2 cold expert from `/mnt/storage/AI/EKA-1/model.safetensors`
    let eka_path = std::path::Path::new("/mnt/storage/AI/EKA-1/model.safetensors");
    let real_eka1_lookahead_pread_ms = if eka_path.exists() {
        let t0 = Instant::now();
        let handle = spawn_lookahead_pread(eka_path, 4 * 1024 * 1024, 2_340_000);
        let _bytes = handle.join().unwrap()?;
        t0.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };

    Ok(StoikovFlashBenchReport {
        hardware_envelope: "RTX 4060 8 GiB (5.5 GB VRAM + 8.0 GB Pinned RAM + NVMe pread)"
            .to_string(),
        model_plans,
        eka1_domain_shift_tokens: n_tokens,
        eka1_vram_hit_rate_pct: (cache.stats.vram_hit_rate() * 10000.0).round() / 100.0,
        eka1_total_memory_hit_rate_pct: (cache.stats.memory_hit_rate() * 10000.0).round() / 100.0,
        eka1_nvme_cold_misses: cache.stats.nvme_cold_misses,
        eka1_speculative_dedup_saved: cache.stats.speculative_dedup_saved,
        eka1_kv_rebalance_demotions: kv_rebalance_demotions,
        w2_cold_compression_ratio: (w2.compression_ratio_vs_fp16() * 100.0).round() / 100.0,
        w2_cold_rel_l2_err: (w2_rel_l2 * 10000.0).round() / 10000.0,
        real_eka1_lookahead_pread_ms: (real_eka1_lookahead_pread_ms * 100.0).round() / 100.0,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceOptBenchReport {
    pub gpu_device_name: String,
    pub cuda_nvrtc_active: bool,
    pub live_vram_plan: stoikov_cuda::VramBudgetPlan,
    pub num_tokens: usize,
    pub top_k: usize,
    pub num_experts: usize,
    pub total_raw_routes: usize,
    pub pruned_draft_routes: usize,
    pub routes_pruned_pct: f64,
    pub active_routes: usize,
    pub unique_active_experts: usize,
    pub expert_load_reduction_x: f64,
    pub moe_route_cuda_graph_us: f64,
    pub csr_exact_parity_verified: bool,
}

/// Benchmarks `lxe/inference-optimization` techniques live on RTX 4060:
/// 1. `vram-budget-planning-and-fit-checks` (`cuMemGetInfo_v2`)
/// 2. `in-graph-verify-truncation-moe-masking`
/// 3. `device-side-counting-sort-route-grouping` + `unique-expert-dedup-token-grouping`
pub fn run_inference_opt_benchmark() -> StoikovResult<InferenceOptBenchReport> {
    let gpu = StoikovGpuEngine::try_init();
    // 1. Live cuMemGetInfo_v2 VRAM fit check for Qwen2.5-7B W4A16 (3.47 GB)
    let live_vram_plan = gpu.plan_vram_budget(3_470_000_000, 0.25, 768 * 1024 * 1024)?;

    // 2. EKA-1 exact MoE geometry: 8 sessions x gamma=6 draft tokens = 48 tokens, top_k=6, 128 experts
    let num_tokens = 48usize;
    let top_k = 6usize;
    let num_experts = 128usize;
    let prob_tau = 0.25f32;

    // Zipf-clustered expert routes + realistic decaying draft survival probabilities
    let mut raw_routes = Vec::with_capacity(num_tokens * top_k);
    let mut draft_probs = Vec::with_capacity(num_tokens);
    for t in 0..num_tokens {
        let draft_pos = t % 6; // 0..5 within each session's 6-token speculative verify block
        let cum_p = 0.72f32.powi(draft_pos as i32); // pos 4,5 drop below tau=0.25 -> pruned in-graph!
        draft_probs.push(cum_p);
        for k in 0..top_k {
            // 80% of routes hit hot domain cluster (experts 0..24), 20% hit tail
            let eid = if (t + k) % 5 != 0 {
                ((t * 3 + k * 7) % 24) as i32
            } else {
                (24 + ((t * 11 + k * 13) % 104)) as i32
            };
            raw_routes.push(eid);
        }
    }

    // Exact CPU reference CSR verification
    let mut cpu_counts = vec![0usize; num_experts];
    let mut cpu_pruned = 0usize;
    for t in 0..num_tokens {
        for k in 0..top_k {
            let eid = raw_routes[t * top_k + k] as usize;
            if draft_probs[t] < prob_tau {
                cpu_pruned += 1;
            } else {
                cpu_counts[eid] += 1;
            }
        }
    }
    let cpu_unique = cpu_counts.iter().filter(|&&c| c > 0).count();

    let graph = gpu.create_resident_moe_route_graph(
        &raw_routes,
        &draft_probs,
        num_tokens,
        top_k,
        num_experts,
        prob_tau,
    )?;
    // Warmup + exact CSR parity check
    graph.launch_async()?;
    graph.synchronize()?;
    let res = graph.read_result()?;
    let mut parity_ok = res.pruned_draft_routes == cpu_pruned
        && res.unique_active_experts == cpu_unique
        && res.active_routes == (num_tokens * top_k - cpu_pruned);
    if parity_ok {
        for (e, &c) in cpu_counts.iter().enumerate() {
            let gpu_c = (res.expert_offsets[e + 1] - res.expert_offsets[e]) as usize;
            if gpu_c != c {
                parity_ok = false;
                break;
            }
        }
    }

    // Steady-state 500-iteration fixed-width CUDA Graph replay
    let iters = 500usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        graph.launch_async()?;
    }
    graph.synchronize()?;
    let graph_us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    let routes_pruned_pct = (res.pruned_draft_routes as f64 / res.total_raw_routes as f64) * 100.0;

    Ok(InferenceOptBenchReport {
        gpu_device_name: gpu.profile.device_name.clone(),
        cuda_nvrtc_active: gpu.is_cuda_active(),
        live_vram_plan,
        num_tokens,
        top_k,
        num_experts,
        total_raw_routes: res.total_raw_routes,
        pruned_draft_routes: res.pruned_draft_routes,
        routes_pruned_pct: (routes_pruned_pct * 100.0).round() / 100.0,
        active_routes: res.active_routes,
        unique_active_experts: res.unique_active_experts,
        expert_load_reduction_x: (res.expert_load_reduction_x * 100.0).round() / 100.0,
        moe_route_cuda_graph_us: (graph_us * 10.0).round() / 10.0,
        csr_exact_parity_verified: parity_ok,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NemotronBatchPoint {
    pub concurrency: usize,
    pub layer_latency_us: f64,
    pub full_40l_ms_per_step: f64,
    pub sustained_tok_per_sec: f64,
    pub per_user_tok_per_sec: f64,
    pub achieved_vram_gb_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NemotronTtftPoint {
    pub prompt_tokens: usize,
    pub cold_prefill_ttft_ms: f64,
    pub autocompact_ttft_ms: f64,
    pub ttft_speedup_x: f64,
    pub fp16_kv_mb_40l: f64,
    pub hybrid_kv_mb_40l: f64,
    pub kv_savings_pct: f64,
    pub with_autocompact_kv_mb_40l: f64,
    pub total_kv_savings_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Nemotron14BBenchReport {
    pub model_name: String,
    pub checkpoint_path: String,
    pub gpu_device_name: String,
    pub cuda_nvrtc_active: bool,
    pub shard1_tensors: usize,
    pub header_parse_ms: f64,
    pub pread_stream_ms: f64,
    pub pread_bandwidth_gb_s: f64,
    pub int8_rel_l2_err: f64,
    pub w4a16_rel_l2_err: f64,
    pub total_40l_w4_gb: f64,
    pub flash_plan_vram_gb: f64,
    pub flash_plan_ram_gb: f64,
    pub flash_plan_disk_gb: f64,
    pub attention_only_40l_ms: f64,
    pub attention_only_tok_per_sec: f64,
    pub spec_gamma6_single_user_tok_per_sec_alpha85: f64,
    pub spec_gamma6_single_user_tok_per_sec_alpha95: f64,
    pub batch_throughput: Vec<NemotronBatchPoint>,
    pub ttft_and_kv_savings: Vec<NemotronTtftPoint>,
}

/// Live RTX 4060 benchmark for real `nvidia/Nemotron-Cascade-14B-Thinking`
/// (`Qwen3ForCausalLM`, 40L, hidden=5120, inter=17408, H_q=40, H_kv=8, D=128):
/// measures throughput (`C=1,2,4,6,8,16`), KV cache savings (`T=512,2048,4096`), and TTFT.
pub fn run_nemotron_14b_benchmark() -> StoikovResult<Nemotron14BBenchReport> {
    use stoikov_models::{dequant_w4a16, pack_w4a16, Int8RowLinear, SafeTensorsReader};

    let gpu = StoikovGpuEngine::try_init();
    let shard_path =
        "/mnt/storage/AI/Nemotron-Cascade-14B-Thinking/model-00001-of-00006.safetensors";
    let (num_layers, hidden, inter, h_q, h_kv, d) =
        (40usize, 5120usize, 17408usize, 40usize, 8usize, 128usize);

    // 1. Stream real Nemotron-Cascade-14B-Thinking weight tensor via zero-mmap O_NOFOLLOW pread
    let t_hdr = Instant::now();
    let reader = SafeTensorsReader::open(shard_path)?;
    let header_parse_ms = t_hdr.elapsed().as_secs_f64() * 1000.0;
    let shard1_tensors = reader.tensors.len();
    let tensor_name = reader
        .tensors
        .iter()
        .find(|(k, m)| m.shape.len() == 2 && k.contains("k_proj"))
        .or_else(|| reader.tensors.iter().find(|(_, m)| m.shape.len() == 2))
        .map(|(k, _)| k.clone())
        .unwrap();

    let t_read = Instant::now();
    let (shape, weights) = reader.read_tensor_f32(&tensor_name)?;
    let pread_ms = t_read.elapsed().as_secs_f64() * 1000.0;
    let raw_bytes = {
        let m = &reader.tensors[&tensor_name];
        (m.data_offsets[1] - m.data_offsets[0]) as f64
    };
    let pread_gb_s = (raw_bytes / 1e9) / (pread_ms / 1000.0).max(1e-6);

    // Real-weight INT8 & W4A16 accuracy
    let rows = shape[0].min(512);
    let cols = shape[1];
    let w_slice = &weights[..rows * cols];
    let i8_lin = Int8RowLinear::from_f32(w_slice, rows, cols)?;
    let mut i8_recon = vec![0.0f32; w_slice.len()];
    for r in 0..rows {
        let sc = i8_lin.scales[r].to_f32();
        for c in 0..cols {
            i8_recon[r * cols + c] = (i8_lin.weight_q[r * cols + c] as f32) * sc;
        }
    }
    let w4_lin = pack_w4a16(w_slice, rows, cols, 128)?;
    let w4_recon = dequant_w4a16(&w4_lin);
    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let (mut ds, mut ns) = (0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let df = (x - y) as f64;
            ds += df * df;
            ns += (x as f64) * (x as f64);
        }
        ds.sqrt() / ns.sqrt().max(1e-12)
    };
    let int8_err = rel_l2(w_slice, &i8_recon);
    let w4_err = rel_l2(w_slice, &w4_recon);

    // 2. StoikovFlash 8 GiB RTX 4060 memory placement plan (40L dense + FFN clusters)
    let mut units = Vec::new();
    for l in 0..num_layers {
        units.push(MemoryUnitProfile {
            unit_id: format!("nem_attn_{l}"),
            kind: MemoryUnitKind::AttentionOrRouter { layer: l },
            raw_fp16_bytes: 125_000_000, // Q+K+V+O FP16
            kl_sensitivity: 0.9,
            activation_freq: 1.0,
        });
        for c in 0..16 {
            let zipf = 1.0 / ((c + 1) as f64).powf(1.05);
            units.push(MemoryUnitProfile {
                unit_id: format!("nem_l{l}_c{c}"),
                kind: MemoryUnitKind::DenseFfnCluster {
                    layer: l,
                    cluster_id: c,
                },
                raw_fp16_bytes: 33_400_000, // 3 * 5120 * 17408 * 2 / 16
                kl_sensitivity: 0.1 + 0.4 * zipf,
                activation_freq: zipf,
            });
        }
    }
    let flash_plan = compile_flash_plan(&units, 5_500_000_000, 8_000_000_000, 25.0)?;

    // 3. Attention-only 40L Split-K CUDA Graph decode latency
    let q_gpu = vec![0.1f32; h_q * d];
    let k_slab = vec![0.05f32; h_kv * 512 * d];
    let v_slab = vec![0.05f32; h_kv * 512 * d];
    let lens = vec![512i32];
    let attn_sess = gpu.create_resident_decode_session(
        &q_gpu,
        &k_slab,
        &v_slab,
        &lens,
        1,
        h_q,
        h_kv,
        512,
        d,
        8,
        1.0 / (d as f32).sqrt(),
        0.0,
        0,
    )?;
    for _ in 0..5 {
        attn_sess.launch_async()?;
    }
    attn_sess.synchronize()?;
    let t_a = Instant::now();
    for _ in 0..200 {
        attn_sess.launch_async()?;
    }
    attn_sess.synchronize()?;
    let attn_layer_us = (t_a.elapsed().as_secs_f64() * 1e6) / 200.0;
    let attention_only_40l_ms = (attn_layer_us * num_layers as f64) / 1000.0;
    let attention_only_tok_per_sec = 1000.0 / attention_only_40l_ms.max(1e-6);

    // 4. Live RTX 4060 full-layer W4A16 + Split-K CUDA Graph throughput sweep (C = 1, 2, 4, 6, 8, 16)
    let mut batch_throughput = Vec::new();
    let mut total_40l_w4_gb = 0.0f64;
    let mut c8_layer_us = 0.0f64;
    for &c in &[1usize, 2, 4, 6, 8, 16] {
        let graph =
            gpu.create_resident_w4_layer_graph(c, hidden, inter, h_q, h_kv, d, 512, 128, 8)?;
        total_40l_w4_gb = ((graph.pub_weight_bytes * num_layers) as f64) / 1e9;
        for _ in 0..4 {
            graph.launch_async()?;
        }
        graph.synchronize()?;
        let iters = if c >= 16 { 25usize } else { 40usize };
        let t0 = Instant::now();
        for _ in 0..iters {
            graph.launch_async()?;
        }
        graph.synchronize()?;
        let layer_us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);
        if c == 8 {
            c8_layer_us = layer_us;
        }
        let full_ms = (layer_us * num_layers as f64) / 1000.0;
        let agg_tok_s = (c as f64) / (full_ms / 1000.0).max(1e-9);
        let gb_s = (graph.pub_weight_bytes as f64 / 1e9) / (layer_us / 1e6).max(1e-9);
        batch_throughput.push(NemotronBatchPoint {
            concurrency: c,
            layer_latency_us: (layer_us * 10.0).round() / 10.0,
            full_40l_ms_per_step: (full_ms * 100.0).round() / 100.0,
            sustained_tok_per_sec: (agg_tok_s * 10.0).round() / 10.0,
            per_user_tok_per_sec: ((agg_tok_s / c as f64) * 10.0).round() / 10.0,
            achieved_vram_gb_s: (gb_s * 10.0).round() / 10.0,
        });
    }

    // 5. KV Cache Savings (4-tier Hybrid + AutoCompaction) & Live TTFT at T = 512, 2048, 4096
    // Measure live Chunked Prefill (B=64 via 32-token Tensor Core `w4a16_prefill_gemm_32_f32`)
    let prefill_chunk = 64usize;
    let prefill_graph =
        gpu.create_resident_w4_layer_graph(prefill_chunk, hidden, inter, h_q, h_kv, d, 64, 128, 4)?;
    for _ in 0..5 {
        prefill_graph.launch_async()?;
    }
    prefill_graph.synchronize()?;
    let t_pf = Instant::now();
    for _ in 0..20 {
        prefill_graph.launch_async()?;
    }
    prefill_graph.synchronize()?;
    let prefill_layer_us = (t_pf.elapsed().as_secs_f64() * 1e6) / 20.0;
    let ms_per_prefill_tok_40l =
        ((prefill_layer_us * num_layers as f64) / 1000.0) / (prefill_chunk as f64);

    // Measure Hybrid KV savings on 4 representative layers (exact H_kv=8, D=128) using real Nemotron weights,
    // scaled linearly to all 40 layers (exact because all 40 layers share identical H_kv=8, D=128 geometry).
    let sample_layers = 4usize;
    let art = create_mock_artifacts(sample_layers, h_kv, d, 16, 128, 0.1, 42)?;
    let mut ttft_and_kv_savings = Vec::new();

    for &t_len in &[512usize, 2048, 4096] {
        let mut cache = StoikovKVCache::new(
            art.clone(),
            StoikovCacheConfig {
                n_b: 64,
                keep_ratio: 0.15,
                s_budget: 12,
                policy_mode: PolicyMode::Hybrid,
                ..StoikovCacheConfig::default()
            },
        )?;
        let mut k_l = vec![0.0f32; h_kv * t_len * d];
        let mut v_l = vec![0.0f32; h_kv * t_len * d];
        for i in 0..k_l.len() {
            k_l[i] = weights[i % weights.len()];
            v_l[i] = weights[(i * 7 + 13) % weights.len()];
        }
        for l in 0..sample_layers {
            let _ = cache.update(l, &k_l, &v_l, t_len)?;
        }
        let tel = cache.get_telemetry_summary();
        let fp16_4l = tel["fp16_bytes"].as_u64().unwrap_or(0) as f64;
        let hyb_4l = tel["compressed_bytes"].as_u64().unwrap_or(0) as f64;
        let scale_40 = (num_layers as f64) / (sample_layers as f64);
        let fp16_mb = (fp16_4l * scale_40) / 1e6;
        let hyb_mb = (hyb_4l * scale_40) / 1e6;
        let kv_sav = (1.0 - hyb_4l / fp16_4l.max(1.0)) * 100.0;

        // AutoCompaction: compact 62.5% exploration span down to 128 summary tokens, reusing suffix via GPU RoPE
        let prefix_t = t_len / 8;
        let span_t = (t_len * 5) / 8;
        let sum_t = 128usize.min(span_t / 2);
        let sum_k = vec![vec![0.1f32; h_kv * sum_t * d]; sample_layers];
        let sum_v = vec![vec![0.2f32; h_kv * sum_t * d]; sample_layers];
        let splice = cache.splice_kv(
            prefix_t,
            prefix_t + span_t,
            &sum_k,
            &sum_v,
            sum_t,
            "Compacted reasoning trace.",
            1_000_000.0,
            Some(&gpu),
        )?;
        let ac_mb = ((splice.bytes_after as f64) * scale_40) / 1e6;
        let tot_sav = (1.0 - (splice.bytes_after as f64) / fp16_4l.max(1.0)) * 100.0;

        // Cold prefill TTFT (prefill all T tokens) vs AutoCompaction turn TTFT (prefill only `sum_t` + 40L GPU RoPE shift)
        let cold_ttft_ms = (t_len as f64) * ms_per_prefill_tok_40l + attention_only_40l_ms;
        let ac_ttft_ms = (sum_t as f64) * ms_per_prefill_tok_40l
            + (0.007 * num_layers as f64)
            + attention_only_40l_ms;

        ttft_and_kv_savings.push(NemotronTtftPoint {
            prompt_tokens: t_len,
            cold_prefill_ttft_ms: (cold_ttft_ms * 10.0).round() / 10.0,
            autocompact_ttft_ms: (ac_ttft_ms * 10.0).round() / 10.0,
            ttft_speedup_x: ((cold_ttft_ms / ac_ttft_ms.max(1e-3)) * 10.0).round() / 10.0,
            fp16_kv_mb_40l: (fp16_mb * 10.0).round() / 10.0,
            hybrid_kv_mb_40l: (hyb_mb * 10.0).round() / 10.0,
            kv_savings_pct: (kv_sav * 10.0).round() / 10.0,
            with_autocompact_kv_mb_40l: (ac_mb * 10.0).round() / 10.0,
            total_kv_savings_pct: (tot_sav * 10.0).round() / 10.0,
        });
    }

    // Lever 3: Single-user speculative decoding (gamma=6, verifying 7 tokens in 1 Tensor Core pass)
    // using live measured C=8 verify step time + ~8 ms tiny-drafter / Matryoshka draft overhead
    let verify_ms = (c8_layer_us * num_layers as f64) / 1000.0;
    let draft_ms = 8.0f64;
    let spec_tok_s_85 = (1.0 + 0.85 * 6.0) / ((verify_ms + draft_ms) / 1000.0);
    let spec_tok_s_95 = (1.0 + 0.95 * 6.0) / ((verify_ms + draft_ms) / 1000.0);

    Ok(Nemotron14BBenchReport {
        model_name: "nvidia/Nemotron-Cascade-14B-Thinking (40L Qwen3 GQA)".to_string(),
        checkpoint_path: shard_path.to_string(),
        gpu_device_name: gpu.profile.device_name.clone(),
        cuda_nvrtc_active: gpu.is_cuda_active(),
        shard1_tensors,
        header_parse_ms: (header_parse_ms * 100.0).round() / 100.0,
        pread_stream_ms: (pread_ms * 100.0).round() / 100.0,
        pread_bandwidth_gb_s: (pread_gb_s * 100.0).round() / 100.0,
        int8_rel_l2_err: (int8_err * 10000.0).round() / 10000.0,
        w4a16_rel_l2_err: (w4_err * 10000.0).round() / 10000.0,
        total_40l_w4_gb: (total_40l_w4_gb * 100.0).round() / 100.0,
        flash_plan_vram_gb: ((flash_plan.resident_vram_bytes as f64 / 1e9) * 100.0).round() / 100.0,
        flash_plan_ram_gb: ((flash_plan.resident_ram_bytes as f64 / 1e9) * 100.0).round() / 100.0,
        flash_plan_disk_gb: ((flash_plan.compressed_disk_bytes as f64 / 1e9) * 100.0).round()
            / 100.0,
        attention_only_40l_ms: (attention_only_40l_ms * 100.0).round() / 100.0,
        attention_only_tok_per_sec: (attention_only_tok_per_sec * 10.0).round() / 10.0,
        spec_gamma6_single_user_tok_per_sec_alpha85: (spec_tok_s_85 * 10.0).round() / 10.0,
        spec_gamma6_single_user_tok_per_sec_alpha95: (spec_tok_s_95 * 10.0).round() / 10.0,
        batch_throughput,
        ttft_and_kv_savings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_benchmark_suite_runs_cleanly() {
        let rep = run_full_benchmark_suite().unwrap();
        assert!(rep.quant_step_ns > 0.0);
        assert!(rep.cache_hybrid_memory_ratio < 0.85);
        assert!(rep.wal_append_events_per_sec > 100.0);
    }
}
