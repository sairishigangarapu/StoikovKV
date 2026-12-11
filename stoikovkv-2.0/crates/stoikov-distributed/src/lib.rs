//! Multi-Node Disaggregated Prefill/Decode Distributed Coordinator (`stoikov-distributed`).
//!
//! Orchestrates:
//! - Worker registration, heartbeats, and role-based placement (`prefill` / `decode` / `both`)
//! - Explicit idempotency & retry contracts (at-least-once with idempotency key deduplication)
//! - Cross-worker KV handoff via `KVTransportServer`/`KVTransportClient` or `NCCLKVTransportAdapter`
//! - Failure detection, graceful degradation, and worker recovery via `RecoveryController`

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use stoikov_cluster::{PrefixAwareClusterRouter, RouteDecision};
use stoikov_controller::RecoveryController;
use stoikov_core::{RecoveryState, StoikovError, StoikovResult, TensorData};
use stoikov_transport::{detect_best_transport_backend, KVTransportClient, KVTransportServer};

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

/// Coordinates disaggregated prefill/decode routing, KV transfer, idempotency, and recovery.
pub struct DistributedCoordinator {
    pub router: PrefixAwareClusterRouter,
    pub recovery: RecoveryController,
    pub max_retries: usize,
    idempotency_cache: Arc<Mutex<HashMap<String, DisaggregatedPlan>>>,
}

impl DistributedCoordinator {
    pub fn new(router: PrefixAwareClusterRouter, max_retries: usize) -> Self {
        Self {
            router,
            recovery: RecoveryController::new("distributed_coordinator", 15.0, 256),
            max_retries: max_retries.max(1),
            idempotency_cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Plans disaggregated Prefill -> Decode placement with idempotent request deduplication.
    pub fn plan_request(
        &self,
        request_id: &str,
        idempotency_key: &str,
        prefix: &str,
    ) -> StoikovResult<DisaggregatedPlan> {
        {
            let guard = self.idempotency_cache.lock().unwrap();
            if let Some(existing) = guard.get(idempotency_key) {
                let mut copy = existing.clone();
                copy.deduplicated = true;
                return Ok(copy);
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

    /// Executes a verified Prefill -> Decode KV handoff over TCP with bounded retries and
    /// explicit failure transitions in `RecoveryController`.
    pub fn execute_tcp_kv_handoff(
        &self,
        prefill_server: &KVTransportServer,
        decode_client: &KVTransportClient,
        request_id: &str,
        kv_tensors: &BTreeMap<String, TensorData>,
    ) -> StoikovResult<HandoffResult> {
        let bytes = prefill_server.put_kv(request_id, kv_tensors, None)?;
        let mut last_err = None;
        for attempt in 0..self.max_retries {
            match decode_client.fetch_kv(request_id) {
                Ok(pkt) => {
                    if pkt.request_id == request_id {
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
}
