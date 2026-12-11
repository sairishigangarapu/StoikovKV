//! Cross-service operational wire contracts migrated from `shared/stoikov_shared/contracts/`.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RecoveryState {
    Healthy,
    Degraded,
    ResourcePressure,
    OomDetected,
    Recovering,
    FallbackActive,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryTransition {
    pub transition_id: String,
    pub component: String,
    pub previous_state: RecoveryState,
    pub new_state: RecoveryState,
    pub trigger: String,
    pub recovery_action: Option<String>,
    pub recovery_outcome: Option<String>,
    pub timestamp_ns: u64,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

impl RecoveryTransition {
    pub fn new(
        component: impl Into<String>,
        previous_state: RecoveryState,
        new_state: RecoveryState,
        trigger: impl Into<String>,
        recovery_action: Option<String>,
        recovery_outcome: Option<String>,
        timestamp_ns: u64,
    ) -> Self {
        Self {
            transition_id: Uuid::new_v4().simple().to_string(),
            component: component.into(),
            previous_state,
            new_state,
            trigger: trigger.into(),
            recovery_action,
            recovery_outcome,
            timestamp_ns,
            metadata: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemEvent {
    pub timestamp_ns: u64,
    pub service: String,
    pub event_type: String,
    #[serde(default = "default_severity")]
    pub severity: String,
    #[serde(default)]
    pub message: String,
    pub process_id: Option<u32>,
    pub request_id: Option<String>,
    pub event_id: Option<String>,
    pub instrument_id: Option<String>,
    pub strategy_id: Option<String>,
    pub model_id: Option<String>,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

fn default_severity() -> String {
    "info".to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceRole {
    Inkling,
    Qwen,
    Generic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthStatus {
    Healthy,
    Degraded,
    Unhealthy,
    Loading,
    Stopped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceRequest {
    pub request_id: String,
    pub role: InferenceRole,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub prompt: Option<String>,
    #[serde(default = "default_max_new_tokens")]
    pub max_new_tokens: usize,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    pub speculative: Option<bool>,
    pub policy_mode: Option<String>,
    pub json_schema: Option<serde_json::Value>,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub created_at_ns: u64,
}

fn default_max_new_tokens() -> usize {
    160
}
fn default_top_k() -> usize {
    32
}
fn default_timeout_ms() -> u64 {
    180_000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceResponse {
    pub request_id: String,
    pub model_id: String,
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub latency_ms: f64,
    #[serde(default)]
    pub telemetry: HashMap<String, serde_json::Value>,
    pub error: Option<String>,
    #[serde(default)]
    pub cancelled: bool,
    #[serde(default)]
    pub degraded: bool,
    #[serde(default)]
    pub fallback_used: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthReport {
    pub status: HealthStatus,
    pub service: String,
    pub model_id: String,
    pub model_loaded: bool,
    pub uptime_s: f64,
    pub active_requests: usize,
    pub queue_depth: usize,
    pub recovery_state: RecoveryState,
    #[serde(default)]
    pub details: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadinessReport {
    pub ready: bool,
    #[serde(default)]
    pub reasons: Vec<String>,
    pub model_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsReport {
    pub service: String,
    pub model_id: String,
    pub requests_total: u64,
    pub requests_failed: u64,
    pub requests_cancelled: u64,
    pub oom_events: u64,
    pub restarts: u64,
    pub avg_latency_ms: f64,
    pub p99_latency_ms: f64,
    pub gpu_memory_used_mb: f64,
    pub gpu_memory_total_mb: f64,
    pub ram_used_mb: f64,
    pub ram_total_mb: f64,
    #[serde(default)]
    pub last_telemetry: HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub extra: HashMap<String, serde_json::Value>,
}
