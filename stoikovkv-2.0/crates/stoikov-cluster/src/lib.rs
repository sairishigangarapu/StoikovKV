//! Prefix-Aware L7 Cluster Router (`stoikov-cluster`), 1:1 reconstruction of `cluster_router.py`.
//!
//! - Exact 96-bit BLAKE2b prefix hashing (`compute_prefix_hash`) matching Python `hashlib.blake2b(..., digest_size=12)`
//! - SSRF URL validation (blocks cloud metadata hosts, link-local, multicast, unspecified, reserved IPs, embedded credentials)
//! - VRAM pressure shedding (`vram_shed_watermark`) and queue-depth shedding (`max_queue_depth`)
//! - 5%-bucketed composite load score (`0.65 * vram_util + 0.35 * q_ratio`) with deterministic BLAKE2b rendezvous tie-breaking
//! - Bounded LRU sticky prefix affinity table with TTL and O(1) per-node prefix counts

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use stoikov_core::{StoikovError, StoikovResult};
use url::Url;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerNode {
    pub node_id: String,
    pub url: String,
    pub role: String, // "both" | "prefill" | "decode"
    pub vram_util: f64,
    pub queue_depth: usize,
    pub healthy: bool,
    pub last_heartbeat_ts: f64,
    pub gpu_name: String,
    pub active_prefixes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecision {
    pub node_id: String,
    pub url: String,
    pub prefix_hash: String,
    pub cache_affinity_hit: bool,
    pub reason: String,
    pub vram_util: f64,
    pub queue_depth: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RouterStats {
    pub total_routes: u64,
    pub sticky_hits: u64,
    pub vram_shed_reroutes: u64,
    pub failover_reroutes: u64,
    pub cold_misses: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyNodeView {
    #[serde(flatten)]
    pub node: WorkerNode,
    pub alive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterTopology {
    pub nodes: Vec<TopologyNodeView>,
    pub prefix_table_size: usize,
    pub stats: RouterStats,
    pub sticky_hit_rate: f64,
}

/// Computes a deterministic 96-bit BLAKE2b prefix hash from text, bit-exact with Python `compute_prefix_hash`.
pub fn compute_prefix_hash_str(prefix: &str, max_chars: usize) -> String {
    let byte_end = prefix
        .char_indices()
        .nth(max_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(prefix.len());
    blake2b_hex_12(&prefix.as_bytes()[..byte_end])
}

/// Computes a deterministic 96-bit BLAKE2b prefix hash from token IDs (up to 1024 tokens).
pub fn compute_prefix_hash_tokens(tokens: &[i64]) -> String {
    use std::fmt::Write as _;
    let n = tokens.len().min(1024);
    let mut buf = String::with_capacity(n * 6);
    for (i, &t) in tokens.iter().take(n).enumerate() {
        if i > 0 {
            buf.push(',');
        }
        let _ = write!(&mut buf, "{t}");
    }
    blake2b_hex_12(buf.as_bytes())
}

#[inline]
fn blake2b_hex_12(data: &[u8]) -> String {
    let mut hasher = Blake2bVar::new(12).expect("valid blake2b output len");
    hasher.update(data);
    let mut out = [0u8; 12];
    hasher
        .finalize_variable(&mut out)
        .expect("blake2b finalize");
    hex::encode(out)
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn validate_worker_url(url: &str) -> StoikovResult<String> {
    let cleaned = url.trim().trim_end_matches('/').to_string();
    let parsed = Url::parse(&cleaned)
        .map_err(|e| StoikovError::Validation(format!("invalid worker URL '{url}': {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(StoikovError::Validation(format!(
            "worker URL must use http:// or https:// with a valid host: '{url}'"
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(StoikovError::Security(
            "worker URL must not contain embedded credentials".into(),
        ));
    }
    let host_lower = parsed.host_str().unwrap().to_ascii_lowercase();
    if matches!(
        host_lower.as_str(),
        "metadata.google.internal" | "metadata" | "instance-data"
    ) {
        return Err(StoikovError::Security(format!(
            "cloud metadata host rejected for SSRF protection: '{host_lower}'"
        )));
    }
    let ip_str = host_lower.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = ip_str.parse::<IpAddr>() {
        let is_bad = match ip {
            IpAddr::V4(v4) => {
                v4.is_link_local()
                    || v4.is_multicast()
                    || v4.is_unspecified()
                    || v4.is_broadcast()
                    || v4.octets()[0] >= 240
            }
            IpAddr::V6(v6) => {
                if let Some(v4) = v6.to_ipv4_mapped() {
                    v4.is_link_local() || v4.is_multicast() || v4.is_unspecified()
                } else {
                    v6.is_multicast()
                        || v6.is_unspecified()
                        || (v6.segments()[0] & 0xffc0) == 0xfe80
                }
            }
        };
        if is_bad {
            return Err(StoikovError::Security(format!(
                "link-local/multicast/unspecified worker IP rejected for SSRF protection: '{host_lower}'"
            )));
        }
    }
    Ok(cleaned)
}

#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub vram_shed_watermark: f64,
    pub max_queue_depth: usize,
    pub heartbeat_ttl_s: f64,
    pub max_prefix_entries: usize,
    pub prefix_ttl_s: f64,
    pub max_nodes: usize,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            vram_shed_watermark: 0.90,
            max_queue_depth: 32,
            heartbeat_ttl_s: 30.0,
            max_prefix_entries: 4096,
            prefix_ttl_s: 1800.0,
            max_nodes: 256,
        }
    }
}

struct RouterInner {
    cfg: RouterConfig,
    nodes: HashMap<String, WorkerNode>,
    prefix_table: HashMap<String, (String, f64)>,
    prefix_lru: VecDeque<String>,
    node_prefix_counts: HashMap<String, usize>,
    stats: RouterStats,
}

#[derive(Clone)]
pub struct PrefixAwareClusterRouter {
    inner: Arc<Mutex<RouterInner>>,
}

impl PrefixAwareClusterRouter {
    pub fn new(cfg: RouterConfig) -> Self {
        Self {
            inner: Arc::new(Mutex::new(RouterInner {
                cfg,
                nodes: HashMap::new(),
                prefix_table: HashMap::new(),
                prefix_lru: VecDeque::new(),
                node_prefix_counts: HashMap::new(),
                stats: RouterStats::default(),
            })),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(RouterConfig::default())
    }

    pub fn register_node(
        &self,
        node_id: &str,
        url: &str,
        role: &str,
        gpu_name: &str,
        vram_util: f64,
        queue_depth: usize,
    ) -> StoikovResult<WorkerNode> {
        let role_norm = role.trim().to_ascii_lowercase();
        if !matches!(role_norm.as_str(), "both" | "prefill" | "decode") {
            return Err(StoikovError::Validation(format!(
                "unsupported worker role: '{role}'"
            )));
        }
        let safe_url = validate_worker_url(url)?;
        if !vram_util.is_finite() {
            return Err(StoikovError::Validation("vram_util must be finite".into()));
        }
        let safe_vram = vram_util.clamp(0.0, 1.0);
        let now = now_secs();

        let mut inner = self.inner.lock().unwrap();
        if !inner.nodes.contains_key(node_id) && inner.nodes.len() >= inner.cfg.max_nodes {
            let ttl2 = 2.0 * inner.cfg.heartbeat_ttl_s;
            let stale: Vec<String> = inner
                .nodes
                .iter()
                .filter(|(_, n)| (now - n.last_heartbeat_ts) > ttl2)
                .map(|(k, _)| k.clone())
                .collect();
            for sid in stale {
                inner.nodes.remove(&sid);
                inner.node_prefix_counts.remove(&sid);
            }
            if inner.nodes.len() >= inner.cfg.max_nodes {
                return Err(StoikovError::ResourceExhausted(format!(
                    "cluster node registry full (max_nodes={})",
                    inner.cfg.max_nodes
                )));
            }
        }

        let node = WorkerNode {
            node_id: node_id.to_string(),
            url: safe_url,
            role: role_norm,
            vram_util: safe_vram,
            queue_depth,
            healthy: true,
            last_heartbeat_ts: now,
            gpu_name: gpu_name.to_string(),
            active_prefixes: *inner.node_prefix_counts.get(node_id).unwrap_or(&0),
        };
        inner.nodes.insert(node_id.to_string(), node.clone());
        Ok(node)
    }

    pub fn deregister_node(&self, node_id: &str) -> bool {
        let mut inner = self.inner.lock().unwrap();
        inner.node_prefix_counts.remove(node_id);
        inner.nodes.remove(node_id).is_some()
    }

    pub fn heartbeat(
        &self,
        node_id: &str,
        vram_util: f64,
        queue_depth: usize,
        healthy: bool,
    ) -> StoikovResult<WorkerNode> {
        if !vram_util.is_finite() {
            return Err(StoikovError::Validation("vram_util must be finite".into()));
        }
        let safe_vram = vram_util.clamp(0.0, 1.0);
        let now = now_secs();
        let mut inner = self.inner.lock().unwrap();
        let node = inner.nodes.get_mut(node_id).ok_or_else(|| {
            StoikovError::NotFound(format!("unknown worker node_id: '{node_id}'"))
        })?;
        node.vram_util = safe_vram;
        node.queue_depth = queue_depth;
        node.healthy = healthy;
        node.last_heartbeat_ts = now;
        Ok(node.clone())
    }

    pub fn route_str(&self, prefix: &str, role: &str) -> StoikovResult<RouteDecision> {
        let phash = compute_prefix_hash_str(prefix, 2048);
        self.route_with_hash(phash, role)
    }

    pub fn route_tokens(&self, tokens: &[i64], role: &str) -> StoikovResult<RouteDecision> {
        let phash = compute_prefix_hash_tokens(tokens);
        self.route_with_hash(phash, role)
    }

    fn route_with_hash(&self, phash: String, role: &str) -> StoikovResult<RouteDecision> {
        let now = now_secs();
        let role_owned;
        let role_norm: &str = match role {
            "both" | "prefill" | "decode" => role,
            _ => {
                role_owned = role.trim().to_ascii_lowercase();
                &role_owned
            }
        };
        let mut inner = self.inner.lock().unwrap();
        inner.stats.total_routes += 1;

        // Fast path: check sticky prefix hit BEFORE scanning/cloning all nodes.
        // If the sticky owner is alive, eligible for `role_norm`, and not under pressure,
        // it is guaranteed to be the chosen worker (identical semantics, zero node-table clones).
        let mut reason = "cold_least_loaded";
        let mut expired_sticky = false;
        if let Some((owner_id, ts)) = inner.prefix_table.get(&phash) {
            let within_ttl = (now - *ts) <= inner.cfg.prefix_ttl_s;
            if within_ttl {
                if let Some(owner) = inner.nodes.get(owner_id) {
                    if is_eligible(owner, role_norm, now, inner.cfg.heartbeat_ttl_s) {
                        if !is_under_pressure(owner, &inner.cfg) {
                            let decision = RouteDecision {
                                node_id: owner.node_id.clone(),
                                url: owner.url.clone(),
                                prefix_hash: phash.clone(),
                                cache_affinity_hit: true,
                                reason: "sticky_prefix_hit".to_string(),
                                vram_util: owner.vram_util,
                                queue_depth: owner.queue_depth,
                            };
                            touch_lru(&mut inner.prefix_lru, &phash);
                            inner.stats.sticky_hits += 1;
                            return Ok(decision);
                        }
                        reason = "vram_pressure_shed";
                        inner.stats.vram_shed_reroutes += 1;
                    } else {
                        reason = "unhealthy_owner_failover";
                        inner.stats.failover_reroutes += 1;
                    }
                } else {
                    expired_sticky = true;
                }
            } else {
                expired_sticky = true;
            }
        } else {
            inner.stats.cold_misses += 1;
        }

        if expired_sticky {
            if let Some((old_nid, _)) = inner.prefix_table.remove(&phash) {
                if let Some(c) = inner.node_prefix_counts.get_mut(&old_nid) {
                    *c = c.saturating_sub(1);
                }
            }
            inner.prefix_lru.retain(|k| k != &phash);
            inner.stats.cold_misses += 1;
        }

        // Cold miss / failover / pressure shed: scan references with zero node cloning until chosen.
        let mut best_under_cap: Option<(&WorkerNode, (f64, u64))> = None;
        let mut best_any: Option<(&WorkerNode, (f64, u64))> = None;
        let ttl = inner.cfg.heartbeat_ttl_s;
        let max_q = inner.cfg.max_queue_depth;
        for n in inner.nodes.values() {
            if !is_eligible(n, role_norm, now, ttl) {
                continue;
            }
            let sc = load_score(n, &phash, max_q);
            let is_better = |cur: Option<(&WorkerNode, (f64, u64))>| match cur {
                None => true,
                Some((_, prev)) => {
                    sc.0.partial_cmp(&prev.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| sc.1.cmp(&prev.1))
                        .is_lt()
                }
            };
            if is_better(best_any) {
                best_any = Some((n, sc));
            }
            if !is_under_pressure(n, &inner.cfg) && is_better(best_under_cap) {
                best_under_cap = Some((n, sc));
            }
        }

        let Some((chosen_ref, _)) = best_under_cap.or(best_any) else {
            return Err(StoikovError::BackendUnavailable(format!(
                "no healthy GPU worker nodes available for role='{role_norm}'"
            )));
        };
        let chosen_id = chosen_ref.node_id.clone();
        let chosen_url = chosen_ref.url.clone();
        let chosen_vram = chosen_ref.vram_util;
        let chosen_q = chosen_ref.queue_depth;

        record_affinity(&mut inner, &phash, &chosen_id, now);
        Ok(RouteDecision {
            node_id: chosen_id,
            url: chosen_url,
            prefix_hash: phash,
            cache_affinity_hit: false,
            reason: reason.to_string(),
            vram_util: chosen_vram,
            queue_depth: chosen_q,
        })
    }

    pub fn topology(&self) -> ClusterTopology {
        let now = now_secs();
        let inner = self.inner.lock().unwrap();
        let mut nodes_out = Vec::with_capacity(inner.nodes.len());
        for n in inner.nodes.values() {
            let mut copy = n.clone();
            copy.active_prefixes = *inner.node_prefix_counts.get(&n.node_id).unwrap_or(&0);
            let alive = is_eligible(n, "both", now, inner.cfg.heartbeat_ttl_s);
            nodes_out.push(TopologyNodeView { node: copy, alive });
        }
        let total = inner.stats.total_routes.max(1) as f64;
        ClusterTopology {
            nodes: nodes_out,
            prefix_table_size: inner.prefix_table.len(),
            stats: inner.stats.clone(),
            sticky_hit_rate: ((inner.stats.sticky_hits as f64 / total) * 10000.0).round() / 10000.0,
        }
    }
}

fn is_eligible(node: &WorkerNode, role: &str, now: f64, ttl_s: f64) -> bool {
    if !node.healthy || (now - node.last_heartbeat_ts) > ttl_s {
        return false;
    }
    if role != "both" && node.role != role && node.role != "both" {
        return false;
    }
    true
}

fn is_under_pressure(node: &WorkerNode, cfg: &RouterConfig) -> bool {
    node.vram_util >= cfg.vram_shed_watermark || node.queue_depth >= cfg.max_queue_depth
}

#[inline]
fn rendezvous_tiebreak(prefix_hash: &str, node_id: &str) -> u64 {
    let mut hasher = Blake2bVar::new(8).expect("valid blake2b output len");
    hasher.update(prefix_hash.as_bytes());
    hasher.update(b":");
    hasher.update(node_id.as_bytes());
    let mut bytes = [0u8; 8];
    hasher
        .finalize_variable(&mut bytes)
        .expect("blake2b finalize");
    u64::from_le_bytes(bytes)
}

fn load_score(node: &WorkerNode, prefix_hash: &str, max_queue_depth: usize) -> (f64, u64) {
    let q_ratio = (node.queue_depth as f64 / max_queue_depth.max(1) as f64).min(1.0);
    let score = 0.65 * node.vram_util + 0.35 * q_ratio;
    let bucket = (score * 20.0).round() / 20.0;
    (bucket, rendezvous_tiebreak(prefix_hash, &node.node_id))
}

#[inline]
fn touch_lru(lru: &mut VecDeque<String>, key: &str) {
    if lru.back().map(|s| s.as_str()) == Some(key) {
        return;
    }
    lru.retain(|k| k != key);
    lru.push_back(key.to_string());
}

fn record_affinity(inner: &mut RouterInner, phash: &str, node_id: &str, now: f64) {
    if let Some((old_nid, _)) = inner.prefix_table.get(phash).cloned() {
        if old_nid != node_id {
            if let Some(c) = inner.node_prefix_counts.get_mut(&old_nid) {
                *c = c.saturating_sub(1);
            }
            *inner
                .node_prefix_counts
                .entry(node_id.to_string())
                .or_insert(0) += 1;
        }
    } else {
        *inner
            .node_prefix_counts
            .entry(node_id.to_string())
            .or_insert(0) += 1;
    }
    inner
        .prefix_table
        .insert(phash.to_string(), (node_id.to_string(), now));
    touch_lru(&mut inner.prefix_lru, phash);

    while inner.prefix_table.len() > inner.cfg.max_prefix_entries {
        if let Some(ev_key) = inner.prefix_lru.pop_front() {
            if let Some((ev_nid, _)) = inner.prefix_table.remove(&ev_key) {
                if let Some(c) = inner.node_prefix_counts.get_mut(&ev_nid) {
                    *c = c.saturating_sub(1);
                }
            }
        } else {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_exact_prefix_hash_parity_with_python() {
        // Verified against Python task-51 capture!
        assert_eq!(
            compute_prefix_hash_str("hello world", 2048),
            "38e467860accecf39390ea03"
        );
        assert_eq!(
            compute_prefix_hash_tokens(&[1, 2, 3, 4]),
            "9a90cb046c8de8df15df006f"
        );
    }

    #[test]
    fn sticky_routing_vram_shedding_failover_and_ssrf_protection() {
        let router = PrefixAwareClusterRouter::with_defaults();
        // SSRF blocks
        assert!(router
            .register_node("evil", "http://169.254.169.254/latest", "both", "", 0.0, 0)
            .is_err());
        assert!(router
            .register_node(
                "evil2",
                "http://metadata.google.internal",
                "both",
                "",
                0.0,
                0
            )
            .is_err());

        router
            .register_node("gpu-1", "http://127.0.0.1:8001", "both", "RTX4060", 0.2, 0)
            .unwrap();
        router
            .register_node("gpu-2", "http://127.0.0.1:8002", "both", "RTX4060", 0.2, 0)
            .unwrap();

        let d1 = router.route_str("system prompt shared", "both").unwrap();
        assert!(!d1.cache_affinity_hit);
        let d2 = router.route_str("system prompt shared", "both").unwrap();
        assert!(d2.cache_affinity_hit && d2.node_id == d1.node_id);

        // Trigger VRAM pressure shed on owner
        router.heartbeat(&d1.node_id, 0.95, 2, true).unwrap();
        let d3 = router.route_str("system prompt shared", "both").unwrap();
        assert!(!d3.cache_affinity_hit);
        assert_eq!(d3.reason, "vram_pressure_shed");
        assert_ne!(d3.node_id, d1.node_id);
    }
}
