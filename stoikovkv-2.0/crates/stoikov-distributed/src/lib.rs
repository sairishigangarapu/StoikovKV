//! Multi-Node Disaggregated Prefill/Decode Distributed Coordinator (`stoikov-distributed`).
//!
//! Orchestrates:
//! - Worker registration, heartbeats, and role-based placement (`prefill` / `decode` / `both`)
//! - Explicit idempotency & retry contracts (at-least-once with idempotency key deduplication)
//! - Cross-worker KV handoff via `KVTransportServer`/`KVTransportClient` or `NCCLKVTransportAdapter`
//! - Failure detection, graceful degradation, and worker recovery via `RecoveryController`

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use stoikov_cluster::{PrefixAwareClusterRouter, RouteDecision};
use stoikov_controller::RecoveryController;
use stoikov_core::{RecoveryState, StoikovError, StoikovResult, TensorData};
use stoikov_transport::{detect_best_transport_backend, KVTransportClient, KVTransportServer};

pub const DEFAULT_MAX_IDEMPOTENCY_ENTRIES: usize = 8192;
pub const DEFAULT_IDEMPOTENCY_TTL_SECS: u64 = 300;
pub const DEFAULT_CIRCUIT_FAILURE_THRESHOLD: usize = 3;
pub const DEFAULT_CIRCUIT_COOLDOWN_SECS: u64 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CircuitState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone)]
struct NodeCircuit {
    consecutive_failures: usize,
    opened_at: Option<Instant>,
}

/// Per-node circuit breaker preventing retry storms against dead Prefill/Decode endpoints.
#[derive(Debug, Clone)]
pub struct CircuitBreaker {
    failure_threshold: usize,
    cooldown: Duration,
    nodes: Arc<Mutex<HashMap<String, NodeCircuit>>>,
}

impl CircuitBreaker {
    pub fn new(failure_threshold: usize, cooldown: Duration) -> Self {
        Self {
            failure_threshold: failure_threshold.max(1),
            cooldown,
            nodes: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn state(&self, endpoint: &str) -> CircuitState {
        let guard = self.nodes.lock().unwrap();
        let Some(c) = guard.get(endpoint) else {
            return CircuitState::Closed;
        };
        if c.consecutive_failures < self.failure_threshold {
            return CircuitState::Closed;
        }
        match c.opened_at {
            Some(t) if t.elapsed() < self.cooldown => CircuitState::Open,
            _ => CircuitState::HalfOpen,
        }
    }

    pub fn allow_request(&self, endpoint: &str) -> bool {
        !matches!(self.state(endpoint), CircuitState::Open)
    }

    pub fn record_success(&self, endpoint: &str) {
        let mut guard = self.nodes.lock().unwrap();
        guard.remove(endpoint);
    }

    pub fn record_failure(&self, endpoint: &str) -> CircuitState {
        let mut guard = self.nodes.lock().unwrap();
        let entry = guard.entry(endpoint.to_string()).or_insert(NodeCircuit {
            consecutive_failures: 0,
            opened_at: None,
        });
        entry.consecutive_failures += 1;
        if entry.consecutive_failures >= self.failure_threshold {
            entry.opened_at = Some(Instant::now());
            CircuitState::Open
        } else {
            CircuitState::Closed
        }
    }
}

struct BoundedIdempotencyCache {
    max_entries: usize,
    ttl: Duration,
    order: VecDeque<String>,
    map: HashMap<String, (DisaggregatedPlan, Instant)>,
}

impl BoundedIdempotencyCache {
    fn new(max_entries: usize, ttl: Duration) -> Self {
        Self {
            max_entries: max_entries.max(1),
            ttl,
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    fn get(&mut self, key: &str) -> Option<DisaggregatedPlan> {
        if let Some((plan, ts)) = self.map.get(key) {
            if ts.elapsed() <= self.ttl {
                return Some(plan.clone());
            }
            self.map.remove(key);
            self.order.retain(|k| k != key);
        }
        None
    }

    fn insert(&mut self, key: String, plan: DisaggregatedPlan) {
        if self.map.contains_key(&key) {
            self.order.retain(|k| k != &key);
        }
        self.order.push_back(key.clone());
        self.map.insert(key, (plan, Instant::now()));
        while self.map.len() > self.max_entries {
            if let Some(ev) = self.order.pop_front() {
                self.map.remove(&ev);
            } else {
                break;
            }
        }
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisaggregatedPlan {
    pub request_id: String,
    pub idempotency_key: String,
    pub prefill_route: RouteDecision,
    pub decode_route: RouteDecision,
    pub transport_backend: String,
    pub deduplicated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoffResult {
    pub request_id: String,
    pub bytes_transferred: usize,
    pub transport_backend: String,
    pub retries_used: usize,
}

/// Coordinates disaggregated prefill/decode routing, KV transfer, bounded idempotency,
/// per-node circuit breaking, and recovery.
pub struct DistributedCoordinator {
    pub router: PrefixAwareClusterRouter,
    pub recovery: RecoveryController,
    pub circuit_breaker: CircuitBreaker,
    pub max_retries: usize,
    pub base_backoff_ms: u64,
    idempotency_cache: Arc<Mutex<BoundedIdempotencyCache>>,
}

impl DistributedCoordinator {
    pub fn new(router: PrefixAwareClusterRouter, max_retries: usize) -> Self {
        Self::with_limits(
            router,
            max_retries,
            DEFAULT_MAX_IDEMPOTENCY_ENTRIES,
            Duration::from_secs(DEFAULT_IDEMPOTENCY_TTL_SECS),
        )
    }

    pub fn with_limits(
        router: PrefixAwareClusterRouter,
        max_retries: usize,
        max_idempotency_entries: usize,
        idempotency_ttl: Duration,
    ) -> Self {
        Self {
            router,
            recovery: RecoveryController::new("distributed_coordinator", 15.0, 256),
            circuit_breaker: CircuitBreaker::new(
                DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
                Duration::from_secs(DEFAULT_CIRCUIT_COOLDOWN_SECS),
            ),
            max_retries: max_retries.max(1),
            base_backoff_ms: 2,
            idempotency_cache: Arc::new(Mutex::new(BoundedIdempotencyCache::new(
                max_idempotency_entries,
                idempotency_ttl,
            ))),
        }
    }

    pub fn idempotency_cache_len(&self) -> usize {
        self.idempotency_cache.lock().unwrap().len()
    }

    /// Plans disaggregated Prefill -> Decode placement with bounded LRU+TTL idempotent deduplication.
    pub fn plan_request(
        &self,
        request_id: &str,
        idempotency_key: &str,
        prefix: &str,
    ) -> StoikovResult<DisaggregatedPlan> {
        {
            let mut guard = self.idempotency_cache.lock().unwrap();
            if let Some(mut existing) = guard.get(idempotency_key) {
                existing.deduplicated = true;
                return Ok(existing);
            }
        }

        let prefill_route = match self.router.route_str(prefix, "prefill") {
            Ok(r) => r,
            Err(_) => self.router.route_str(prefix, "both")?,
        };
        let decode_route = match self.router.route_str(prefix, "decode") {
            Ok(r) => r,
            Err(_) => self.router.route_str(prefix, "both")?,
        };

        let plan = DisaggregatedPlan {
            request_id: request_id.to_string(),
            idempotency_key: idempotency_key.to_string(),
            prefill_route,
            decode_route,
            transport_backend: detect_best_transport_backend().to_string(),
            deduplicated: false,
        };
        self.idempotency_cache
            .lock()
            .unwrap()
            .insert(idempotency_key.to_string(), plan.clone());
        Ok(plan)
    }

    /// Executes a verified Prefill -> Decode KV handoff over TCP with per-node circuit breaking,
    /// exponential backoff + jitter retries, and explicit failure transitions in `RecoveryController`.
    pub fn execute_tcp_kv_handoff(
        &self,
        prefill_server: &KVTransportServer,
        decode_client: &KVTransportClient,
        request_id: &str,
        kv_tensors: &BTreeMap<String, TensorData>,
    ) -> StoikovResult<HandoffResult> {
        let endpoint = format!("{}:{}", decode_client.host, decode_client.port);
        if !self.circuit_breaker.allow_request(&endpoint) {
            return Err(StoikovError::BackendUnavailable(format!(
                "circuit breaker OPEN for prefill endpoint '{endpoint}'"
            )));
        }

        let bytes = prefill_server.put_kv(request_id, kv_tensors, None)?;
        let mut last_err = None;
        for attempt in 0..self.max_retries {
            if attempt > 0 {
                // Exponential backoff + deterministic jitter capped at 50ms
                let exp_ms = self
                    .base_backoff_ms
                    .saturating_mul(1u64 << attempt.min(5))
                    .min(50);
                let jitter_us =
                    ((request_id.len() as u64).wrapping_mul(131) + attempt as u64 * 37) % 1000;
                std::thread::sleep(Duration::from_micros(exp_ms * 1000 + jitter_us));
            }
            match decode_client.fetch_kv(request_id) {
                Ok(pkt) => {
                    if pkt.request_id == request_id {
                        self.circuit_breaker.record_success(&endpoint);
                        let _ = self.recovery.transition(
                            RecoveryState::Healthy,
                            "kv_handoff_succeeded",
                            None,
                            Some("ok".into()),
                            true,
                        );
                        return Ok(HandoffResult {
                            request_id: request_id.to_string(),
                            bytes_transferred: bytes,
                            transport_backend: "tcp".to_string(),
                            retries_used: attempt,
                        });
                    }
                }
                Err(e) => {
                    last_err = Some(e);
                    let _ = self.recovery.transition(
                        RecoveryState::Degraded,
                        "kv_handoff_retry",
                        Some("retry_tcp_fetch".into()),
                        None,
                        false,
                    );
                }
            }
        }
        self.circuit_breaker.record_failure(&endpoint);
        let _ = self.recovery.transition(
            RecoveryState::Failed,
            "kv_handoff_exhausted",
            None,
            Some("failed".into()),
            false,
        );
        Err(last_err.unwrap_or_else(|| StoikovError::Internal("KV handoff failed".into())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disaggregated_prefill_decode_placement_idempotency_and_tcp_handoff() {
        let router = PrefixAwareClusterRouter::with_defaults();
        router
            .register_node(
                "prefill-1",
                "http://127.0.0.1:8001",
                "prefill",
                "RTX4060",
                0.2,
                0,
            )
            .unwrap();
        router
            .register_node(
                "decode-1",
                "http://127.0.0.1:8002",
                "decode",
                "RTX4060",
                0.1,
                0,
            )
            .unwrap();

        let coord = DistributedCoordinator::new(router, 3);
        let p1 = coord
            .plan_request("req-1", "idem-1", "shared system prompt")
            .unwrap();
        assert_eq!(p1.prefill_route.node_id, "prefill-1");
        assert_eq!(p1.decode_route.node_id, "decode-1");
        assert!(!p1.deduplicated);

        let p2 = coord
            .plan_request("req-1", "idem-1", "shared system prompt")
            .unwrap();
        assert!(p2.deduplicated);

        let mut srv = KVTransportServer::bind("127.0.0.1", 0, 16, 1024 * 1024, None).unwrap();
        let cli = KVTransportClient::new("127.0.0.1", srv.port);
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "layer0_k".into(),
            TensorData::from_f32_slice(vec![4, 8], &[1.0; 32]).unwrap(),
        );
        let res = coord
            .execute_tcp_kv_handoff(&srv, &cli, "req-1", &tensors)
            .unwrap();
        assert!(res.bytes_transferred > 0);
        assert_eq!(res.retries_used, 0);
        srv.close();
    }

    #[test]
    fn bounded_idempotency_cache_and_circuit_breaker_fast_fail() {
        let router = PrefixAwareClusterRouter::with_defaults();
        router
            .register_node("w-1", "http://127.0.0.1:8011", "both", "RTX4060", 0.1, 0)
            .unwrap();
        let coord = DistributedCoordinator::with_limits(router, 1, 4, Duration::from_secs(60));
        for i in 0..10 {
            let _ = coord
                .plan_request(&format!("r-{i}"), &format!("k-{i}"), "prefix")
                .unwrap();
        }
        assert_eq!(coord.idempotency_cache_len(), 4);

        let cb = CircuitBreaker::new(2, Duration::from_secs(30));
        assert_eq!(cb.state("10.0.0.1:9000"), CircuitState::Closed);
        assert_eq!(cb.record_failure("10.0.0.1:9000"), CircuitState::Closed);
        assert_eq!(cb.record_failure("10.0.0.1:9000"), CircuitState::Open);
        assert!(!cb.allow_request("10.0.0.1:9000"));
        cb.record_success("10.0.0.1:9000");
        assert_eq!(cb.state("10.0.0.1:9000"), CircuitState::Closed);
    }
}
