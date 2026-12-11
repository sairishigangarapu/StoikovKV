//! High-level KV Cache Controller Bridge, Hysteresis Recovery State Machine, and OOM Ladder.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use stoikov_core::{HeadRole, PolicyMode, RecoveryState, RecoveryTransition};
use stoikov_quant::{ControllerConfig, RegimeDecision, StoikovQuantEngine};

/// Allowed state-machine transitions matching `stoikov-inference/recovery.py::_ALLOWED`.
pub fn is_allowed_transition(from: RecoveryState, to: RecoveryState) -> bool {
    use RecoveryState::*;
    match from {
        Healthy => matches!(to, Degraded | ResourcePressure | OomDetected | Failed),
        Degraded => matches!(to, Healthy | ResourcePressure | OomDetected | Failed),
        ResourcePressure => matches!(to, Healthy | Degraded | OomDetected | Recovering | Failed),
        OomDetected => matches!(to, Recovering | Failed),
        Recovering => matches!(
            to,
            Healthy | Degraded | FallbackActive | OomDetected | Failed
        ),
        FallbackActive => matches!(to, Recovering | Healthy | Degraded | Failed),
        Failed => matches!(to, Recovering | Healthy),
    }
}

/// Thread-safe 7-state recovery controller with hysteresis anti-flapping window.
#[derive(Debug, Clone)]
pub struct RecoveryController {
    component: String,
    hysteresis: Duration,
    history_limit: usize,
    inner: Arc<Mutex<RecoveryInner>>,
}

#[derive(Debug)]
struct RecoveryInner {
    state: RecoveryState,
    last_change: Instant,
    history: VecDeque<RecoveryTransition>,
}

impl RecoveryController {
    pub fn new(component: impl Into<String>, hysteresis_s: f64, history_limit: usize) -> Self {
        let cap = history_limit.max(1);
        Self {
            component: component.into(),
            hysteresis: Duration::from_secs_f64(hysteresis_s.max(0.0)),
            history_limit: cap,
            inner: Arc::new(Mutex::new(RecoveryInner {
                state: RecoveryState::Healthy,
                last_change: Instant::now() - Duration::from_secs_f64(hysteresis_s.max(0.0) + 1.0),
                history: VecDeque::with_capacity(cap),
            })),
        }
    }

    pub fn state(&self) -> RecoveryState {
        self.inner.lock().unwrap().state
    }

    pub fn transition(
        &self,
        new_state: RecoveryState,
        trigger: impl Into<String>,
        recovery_action: Option<String>,
        recovery_outcome: Option<String>,
        force: bool,
    ) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let prev = inner.state;
        if prev == new_state {
            return false;
        }
        if !force && !is_allowed_transition(prev, new_state) {
            return false;
        }
        // Hysteresis blocks premature relaxation back to Healthy from degraded states
        if !force
            && new_state == RecoveryState::Healthy
            && matches!(
                prev,
                RecoveryState::Degraded
                    | RecoveryState::ResourcePressure
                    | RecoveryState::FallbackActive
            )
            && inner.last_change.elapsed() < self.hysteresis
        {
            return false;
        }

        let ts_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let tr = RecoveryTransition::new(
            self.component.clone(),
            prev,
            new_state,
            trigger,
            recovery_action,
            recovery_outcome,
            ts_ns,
        );
        if inner.history.len() == self.history_limit {
            inner.history.pop_front();
        }
        inner.history.push_back(tr);
        inner.state = new_state;
        inner.last_change = Instant::now();
        true
    }

    pub fn history(&self) -> Vec<RecoveryTransition> {
        self.inner.lock().unwrap().history.iter().cloned().collect()
    }

    pub fn reset(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.state = RecoveryState::Healthy;
        inner.history.clear();
    }
}

/// OOM retry escalation ladder: `normal -> reduced max_new_tokens -> reduced context -> exhausted`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OomEscalationConfig {
    pub oom_retry_limit: usize,
    pub min_new_tokens: usize,
    pub min_prompt_chars: usize,
}

impl Default for OomEscalationConfig {
    fn default() -> Self {
        Self {
            oom_retry_limit: 2,
            min_new_tokens: 16,
            min_prompt_chars: 4000,
        }
    }
}

impl OomEscalationConfig {
    pub fn shrink_limits(
        &self,
        attempt: usize,
        max_new_tokens: usize,
        prompt_chars: usize,
    ) -> Option<(usize, usize)> {
        if attempt > self.oom_retry_limit {
            return None;
        }
        let factor = 0.5_f64.powi(attempt as i32);
        let next_toks =
            ((max_new_tokens as f64 * factor).floor() as usize).max(self.min_new_tokens);
        let next_chars =
            ((prompt_chars as f64 * factor).floor() as usize).max(self.min_prompt_chars);
        Some((next_toks.min(max_new_tokens), next_chars.min(prompt_chars)))
    }
}

/// Policy-aware bridge mapping `PolicyMode` and `StoikovQuantEngine` onto effective head roles
/// and dynamic retention budgets.
#[derive(Debug, Clone)]
pub struct CacheControlBridge {
    pub policy_mode: PolicyMode,
    pub quant: StoikovQuantEngine,
    pub recovery: RecoveryController,
}

impl CacheControlBridge {
    pub fn new(policy_mode: PolicyMode, mut quant_cfg: ControllerConfig) -> Self {
        if matches!(policy_mode, PolicyMode::Snapkv | PolicyMode::QuantInt4) {
            quant_cfg.enable_hmm_decay = false;
        }
        if policy_mode != PolicyMode::Hybrid {
            quant_cfg.enable_stoikov_control = false;
        }
        let quant = StoikovQuantEngine::new(quant_cfg)
            .unwrap_or_else(|_| StoikovQuantEngine::with_defaults());
        Self {
            policy_mode,
            quant,
            recovery: RecoveryController::new("kv_cache", 30.0, 256),
        }
    }

    pub fn effective_head_roles(&self, calibrated_roles: &[HeadRole]) -> Vec<HeadRole> {
        match self.policy_mode {
            PolicyMode::Hybrid => calibrated_roles.to_vec(),
            PolicyMode::FullFp16 => vec![HeadRole::RetrievalFp16; calibrated_roles.len()],
            PolicyMode::StandaloneH2o | PolicyMode::Snapkv => {
                vec![HeadRole::PeakedH2o; calibrated_roles.len()]
            }
            PolicyMode::QuantInt4 => vec![HeadRole::QuantLowbit; calibrated_roles.len()],
            PolicyMode::StandaloneLexico => vec![HeadRole::DiffuseLexico; calibrated_roles.len()],
        }
    }

    pub fn observe(&mut self, proj_energy: &[f32], seq_len: usize) -> RegimeDecision {
        self.quant.observe(proj_energy, seq_len)
    }

    pub fn telemetry_map(&self) -> HashMap<String, serde_json::Value> {
        let c = &self.quant.controller;
        let mut m = HashMap::new();
        m.insert(
            "policy_mode".into(),
            serde_json::json!(self.policy_mode.as_str()),
        );
        m.insert("hmm_last_beta_t".into(), serde_json::json!(c.last_beta_t));
        m.insert("hmm_last_z_score".into(), serde_json::json!(c.last_z_score));
        m.insert("hmm_last_vpin".into(), serde_json::json!(c.last_vpin));
        m.insert("hmm_shift_events".into(), serde_json::json!(c.shift_events));
        m.insert(
            "hawkes_last_kappa_t".into(),
            serde_json::json!(c.last_kappa_t),
        );
        m.insert("keep_ratio".into(), serde_json::json!(c.last_keep_ratio));
        m.insert(
            "recovery_state".into(),
            serde_json::json!(self.recovery.state()),
        );
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_fsm_enforces_allowed_edges_and_hysteresis() {
        let rc = RecoveryController::new("worker", 60.0, 16);
        assert_eq!(rc.state(), RecoveryState::Healthy);
        // Invalid jump Healthy -> Recovering
        assert!(!rc.transition(RecoveryState::Recovering, "bad", None, None, false));
        // Valid OOM path
        assert!(rc.transition(RecoveryState::OomDetected, "cuda_oom", None, None, false));
        assert!(rc.transition(RecoveryState::Recovering, "empty_cache", None, None, false));
        assert!(rc.transition(
            RecoveryState::FallbackActive,
            "retries_exhausted",
            None,
            None,
            false
        ));
        // Hysteresis blocks immediate Healthy
        assert!(!rc.transition(RecoveryState::Healthy, "too_early", None, None, false));
        // Force bypasses hysteresis
        assert!(rc.transition(RecoveryState::Healthy, "forced", None, None, true));
        assert_eq!(rc.history().len(), 4);
    }

    #[test]
    fn oom_ladder_shrinks_safely() {
        let cfg = OomEscalationConfig::default();
        assert_eq!(cfg.shrink_limits(1, 200, 16000), Some((100, 8000)));
        assert_eq!(cfg.shrink_limits(2, 200, 16000), Some((50, 4000)));
        assert_eq!(cfg.shrink_limits(3, 200, 16000), None);
    }
}
