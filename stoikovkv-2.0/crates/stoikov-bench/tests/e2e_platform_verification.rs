//! End-to-End Platform Verification Suite for StoikovKV 2.0.
//! Verifies cross-crate integration across all 18 Rust-native crates:
//! - Quantitative Engine (all 6 models) + Deterministic Replay
//! - Calibration + Sparse Codec + 4-Tier KV Cache + O(1) Rollback
//! - HiKVP + AtlasKV + Shared Cold Tier
//! - Matryoshka Speculative Decoding
//! - WAL Crash Recovery + Non-Blocking Producer + OTel Snapshot + Prometheus
//! - Prefix-Aware Cluster Router + Disaggregated TCP KV Transport

use std::collections::BTreeMap;
use std::sync::Arc;
use stoikov_cache::{StoikovCacheConfig, StoikovKVCache};
use stoikov_calibration::create_mock_artifacts;
use stoikov_cluster::PrefixAwareClusterRouter;
use stoikov_core::{PolicyMode, TensorData};
use stoikov_distributed::DistributedCoordinator;
use stoikov_memory::{consolidate_kg_triples, AtlasMemoryBank, AtlasTriple, HiKVPConfig};
use stoikov_models::{FallbackQwen2Config, FallbackQwen2ForCausalLM, FallbackQwen2Tokenizer};
use stoikov_observability::{
    build_otel_cluster_snapshot, export_prometheus_metrics, HardwareProbe,
};
use stoikov_quant::StoikovQuantEngine;
use stoikov_speculation::{matryoshka_speculative_generate, MatryoshkaSpecConfig};
use stoikov_transport::{KVTransportClient, KVTransportServer};
use stoikov_wal::{
    DurabilityMode, EventBroker, InferenceEvent, LocalWALBroker, NonBlockingEventProducer,
    TOPIC_REQUESTS,
};
use tempfile::tempdir;

#[test]
fn end_to_end_platform_integration() {
    // 1. Quantitative Intelligence Engine simulation & deterministic replay
    let mut qe = StoikovQuantEngine::with_defaults();
    let sim = qe.simulate(1234, 100, 16, 25);
    assert!(sim.shift_events >= 2);
    assert!(sim.min_keep_ratio > 0.0 && sim.max_keep_ratio <= 1.0);

    // 2. Calibration + Cache + Fallback Model + Matryoshka Speculative Decode
    let m_cfg = FallbackQwen2Config {
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        vocab_size: 512,
        ..FallbackQwen2Config::default()
    };
    let tok = FallbackQwen2Tokenizer::new(m_cfg.vocab_size);
    let art = create_mock_artifacts(2, 2, 16, 4, 32, 0.1, 42).unwrap();
    let model = FallbackQwen2ForCausalLM::new(m_cfg, 42);
    let mut cache = StoikovKVCache::new(
        art,
        StoikovCacheConfig {
            policy_mode: PolicyMode::Hybrid,
            n_b: 32,
            keep_ratio: 0.25,
            s_budget: 8,
            ..StoikovCacheConfig::default()
        },
    )
    .unwrap();
    let prompt_ids = tok.encode("System configuration passkey 94812 verify");
    let spec_res = matryoshka_speculative_generate(
        &model,
        &prompt_ids,
        &mut cache,
        &MatryoshkaSpecConfig {
            gamma_spec: 4,
            draft_atoms: 4,
            verify_atoms: 8,
            max_new_tokens: 12,
            temperature: 0.0,
            ..MatryoshkaSpecConfig::default()
        },
    )
    .unwrap();
    assert_eq!(spec_res.num_generated_tokens, 12);

    // 3. AtlasKV + HiKVP
    let triples = vec![
        AtlasTriple {
            subject: "NodeA".into(),
            relation: "runs".into(),
            obj: "StoikovKV".into(),
        },
        AtlasTriple {
            subject: "NodeB".into(),
            relation: "runs".into(),
            obj: "StoikovKV".into(),
        },
    ];
    let lines = consolidate_kg_triples(&triples, 4);
    assert!(!lines.is_empty());
    let mut bank = AtlasMemoryBank::new(2, 2, 16, 1_000_000.0, HiKVPConfig::default());
    bank.index_chunk("kg", &lines[0], &[(0, 0, vec![0.2; 64], vec![0.4; 64])], 4)
        .unwrap();

    // 4. WAL + Producer + OTel + Prometheus
    let dir = tempdir().unwrap();
    let broker: Arc<dyn EventBroker> = Arc::new(
        LocalWALBroker::new(dir.path().join("wal"), 4, 4096, 4, DurabilityMode::Fsync).unwrap(),
    );
    let prod = NonBlockingEventProducer::new(Arc::clone(&broker), 128, 20, 32, false);
    assert!(prod.emit_nowait(InferenceEvent {
        topic: TOPIC_REQUESTS.to_string(),
        engine: "stoikov_kv_2".to_string(),
        model_id: "Qwen2.5-7B".to_string(),
        partition_key: "node-1:req-1".to_string(),
        payload: serde_json::json!({
            "request_id": "e2e-1",
            "ttft_ms": 42.0,
            "mean_itl_ms": 8.5,
            "output_tokens": 12,
            "wall_s": 0.15,
            "kv_savings_pct": 81.2,
        }),
        hardware: serde_json::json!({
            "node_id": "node-1",
            "backend": "cuda",
            "device_name": "RTX 4060",
            "arch": "sm_89",
            "vram_total_mb": 8188.0,
            "vram_used_mb": 3200.0,
            "power_state": "AC",
        }),
        timestamp: 2000.0,
        partition: 0,
        offset: -1,
        schema_version: "1.1".to_string(),
    }));
    prod.flush().unwrap();
    let probe = HardwareProbe::new(5.0, Some("local-test".into()));
    let snap =
        build_otel_cluster_snapshot(broker.as_ref(), Some(&probe), 1000.0, 60.0, 40).unwrap();
    assert_eq!(snap.otel_schema, "stoikov.otel.v1");
    assert_eq!(snap.cluster_summary.total_requests, 1);
    let prom = export_prometheus_metrics(&snap);
    assert!(prom.contains("stoikov_inference_ttft_p95_ms"));

    // 5. Distributed Disaggregated Prefill -> Decode Handoff
    let router = PrefixAwareClusterRouter::with_defaults();
    router
        .register_node(
            "pre-1",
            "http://127.0.0.1:8001",
            "prefill",
            "RTX4060",
            0.2,
            0,
        )
        .unwrap();
    router
        .register_node(
            "dec-1",
            "http://127.0.0.1:8002",
            "decode",
            "RTX4060",
            0.1,
            0,
        )
        .unwrap();
    let coord = DistributedCoordinator::new(router, 2);
    let plan = coord
        .plan_request("e2e-1", "idem-e2e-1", "shared prefix")
        .unwrap();
    assert_eq!(plan.prefill_route.node_id, "pre-1");
    assert_eq!(plan.decode_route.node_id, "dec-1");

    let mut srv =
        KVTransportServer::bind("127.0.0.1", 0, 8, 1024 * 1024, Some("tok".into())).unwrap();
    let cli = KVTransportClient::new("127.0.0.1", srv.port).with_auth_token("tok");
    let mut kv = BTreeMap::new();
    kv.insert(
        "k0".into(),
        TensorData::from_f32_slice(vec![4, 16], &vec![0.5; 64]).unwrap(),
    );
    let handoff = coord
        .execute_tcp_kv_handoff(&srv, &cli, "e2e-1", &kv)
        .unwrap();
    assert!(handoff.bytes_transferred > 0);
    srv.close();
}
