use criterion::{black_box, criterion_group, criterion_main, Criterion};
use stoikov_cluster::PrefixAwareClusterRouter;
use stoikov_quant::{stoikov_control_step, OnlineRegimeChangeController};

fn bench_quant_and_cluster(c: &mut Criterion) {
    c.bench_function("avellaneda_stoikov_step", |b| {
        b.iter(|| stoikov_control_step(black_box(0.42), black_box(0.0025), 0.5, 1.5))
    });

    let mut ctrl = OnlineRegimeChangeController::with_defaults();
    let feat = [0.6f32, 0.3, 0.5, 0.2, 0.1, 0.4, 0.2, 0.1];
    c.bench_function("regime_observe_and_query", |b| {
        b.iter(|| ctrl.observe_and_query(black_box(&feat), black_box(2048)))
    });

    let router = PrefixAwareClusterRouter::with_defaults();
    router
        .register_node("gpu-1", "http://127.0.0.1:8001", "both", "RTX4060", 0.2, 0)
        .unwrap();
    router
        .register_node("gpu-2", "http://127.0.0.1:8002", "both", "RTX4060", 0.2, 0)
        .unwrap();
    let _ = router.route_str("shared system prompt", "both");
    c.bench_function("cluster_router_sticky_hit", |b| {
        b.iter(|| {
            router
                .route_str(black_box("shared system prompt"), "both")
                .unwrap()
        })
    });
}

criterion_group!(benches, bench_quant_and_cluster);
criterion_main!(benches);
