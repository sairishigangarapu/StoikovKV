//! # Online Regime-Shift Detection (`OnlineRegimeChangeController` / `HMMTopicShiftController`)
//!
//! 1:1 Rust reconstruction of `src/stoikov_kv/controller.py::OnlineRegimeChangeController`.
//!
//! Note: As documented in the specification, this is an EMA spherical vector-drift regime
//! detector gated by VPIN order-flow toxicity — NOT a probabilistic Hidden Markov Model.
//! The legacy `HMMTopicShiftController` type alias is preserved for API compatibility.

use crate::almgren_chriss::AlmgrenChrissModel;
use crate::avellaneda_stoikov::{normalized_inventory, stoikov_control_step};
use crate::glft::GlftModel;
use crate::hawkes::HawkesProcess;
use crate::vpin::l2_norm_f32;
use crate::{QuantError, QuantResult};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControllerConfig {
    pub beta_stationary: f64,
    pub beta_shift: f64,
    pub keep_ratio: f64,
    pub s_budget: usize,
    pub shift_z_threshold: f64,
    pub ema_alpha: f64,
    pub enable_hmm_decay: bool,
    pub enable_stoikov_control: bool,
    pub gamma_risk: f64,
    pub kappa_arrival: f64,
    pub inventory_target_tokens: usize,
    pub hawkes_alpha: f64,
    pub hawkes_beta: f64,
    pub vpin_threshold: f64,
    pub max_h2o_tokens: usize,
    pub max_history: usize,
}

impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            beta_stationary: 1.0,
            beta_shift: 0.65,
            keep_ratio: 0.20,
            s_budget: 16,
            shift_z_threshold: 1.4,
            ema_alpha: 0.15,
            enable_hmm_decay: true,
            enable_stoikov_control: true,
            gamma_risk: 0.5,
            kappa_arrival: 1.5,
            inventory_target_tokens: 2048,
            hawkes_alpha: 0.6,
            hawkes_beta: 0.25,
            vpin_threshold: 0.42,
            max_h2o_tokens: 0,
            max_history: 256,
        }
    }
}

impl ControllerConfig {
    pub fn validate(&self) -> QuantResult<()> {
        if !self.ema_alpha.is_finite() || self.ema_alpha <= 0.0 || self.ema_alpha > 1.0 {
            return Err(QuantError::InvalidParameter(format!(
                "ema_alpha must be finite in (0, 1], got {}",
                self.ema_alpha
            )));
        }
        if !self.hawkes_beta.is_finite() || self.hawkes_beta < 0.0 {
            return Err(QuantError::InvalidParameter(format!(
                "hawkes_beta must be finite and >= 0, got {}",
                self.hawkes_beta
            )));
        }
        if !self.keep_ratio.is_finite() || self.keep_ratio <= 0.0 || self.keep_ratio > 1.0 {
            return Err(QuantError::InvalidParameter(format!(
                "keep_ratio must be finite in (0, 1], got {}",
                self.keep_ratio
            )));
        }
        if !self.beta_shift.is_finite() || self.beta_shift <= 0.0 || self.beta_shift > 1.0 {
            return Err(QuantError::InvalidParameter(format!(
                "beta_shift must be finite in (0, 1], got {}",
                self.beta_shift
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ControllerStepRecord {
    pub seq_len: f64,
    pub z_score: f64,
    pub vpin: f64,
    pub kappa_t: f64,
    pub beta_t: f64,
    pub keep_ratio_t: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegimeDecision {
    pub beta_t: f64,
    pub keep_ratio_t: f64,
    pub s_budget: usize,
    pub is_toxic_shift: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineRegimeChangeController {
    pub config: ControllerConfig,
    pub ema_centroid: Option<Vec<f32>>,
    pub ema_signed_drift: Option<Vec<f32>>,
    pub ema_abs_step: f64,
    pub ema_dev: f64,
    pub last_z_score: f64,
    pub last_vpin: f64,
    pub last_beta_t: f64,
    pub last_kappa_t: f64,
    pub last_liquidity_rebate: f64,
    pub last_inventory_q: f64,
    pub last_reservation_skew: f64,
    pub last_half_spread: f64,
    pub last_keep_ratio: f64,
    pub shift_events: u64,
    pub step_history: VecDeque<ControllerStepRecord>,
}

/// Backward-compatible legacy alias matching `controller.py::HMMTopicShiftController`.
pub type HMMTopicShiftController = OnlineRegimeChangeController;

impl OnlineRegimeChangeController {
    pub fn new(config: ControllerConfig) -> QuantResult<Self> {
        config.validate()?;
        let cap = config.max_history;
        let last_beta_t = if config.enable_hmm_decay {
            config.beta_stationary
        } else {
            1.0
        };
        let last_kappa_t = config.kappa_arrival;
        let last_keep_ratio = config.keep_ratio;
        Ok(Self {
            config,
            ema_centroid: None,
            ema_signed_drift: None,
            ema_abs_step: 0.0,
            ema_dev: 0.05,
            last_z_score: 0.0,
            last_vpin: 0.0,
            last_beta_t,
            last_kappa_t,
            last_liquidity_rebate: 0.0,
            last_inventory_q: 0.0,
            last_reservation_skew: 0.0,
            last_half_spread: 0.0,
            last_keep_ratio,
            shift_events: 0,
            step_history: VecDeque::with_capacity(cap),
        })
    }

    pub fn with_defaults() -> Self {
        Self::new(ControllerConfig::default()).expect("default controller config is valid")
    }

    pub fn reset(&mut self) {
        self.ema_centroid = None;
        self.ema_signed_drift = None;
        self.ema_abs_step = 0.0;
        self.ema_dev = 0.05;
        self.last_z_score = 0.0;
        self.last_vpin = 0.0;
        self.last_beta_t = if self.config.enable_hmm_decay {
            self.config.beta_stationary
        } else {
            1.0
        };
        self.last_kappa_t = self.config.kappa_arrival;
        self.last_liquidity_rebate = 0.0;
        self.last_inventory_q = 0.0;
        self.last_reservation_skew = 0.0;
        self.last_half_spread = 0.0;
        self.last_keep_ratio = self.config.keep_ratio;
        self.shift_events = 0;
        self.step_history.clear();
    }

    /// Evaluates the exact Avellaneda–Stoikov + Hawkes + Almgren–Chriss + GLFT retention ratio.
    pub fn compute_dynamic_keep_ratio(&mut self, seq_len: usize) -> f64 {
        if !self.config.enable_stoikov_control {
            let k_static = GlftModel::apply_hard_cap(
                self.config.keep_ratio,
                seq_len,
                self.config.max_h2o_tokens,
            );
            self.last_keep_ratio = k_static;
            return k_static;
        }

        let q_t = normalized_inventory(seq_len, self.config.inventory_target_tokens);
        let sigma_sq = self.ema_dev * self.ema_dev;
        let eff_kappa = self.config.kappa_arrival.max(self.last_kappa_t);
        let (skew, half_spread) =
            stoikov_control_step(q_t, sigma_sq, self.config.gamma_risk, eff_kappa);
        let (_, half_spread_0) = stoikov_control_step(
            q_t,
            sigma_sq,
            self.config.gamma_risk,
            self.config.kappa_arrival,
        );
        let liq_rebate = (half_spread_0 - half_spread).max(0.0);

        self.last_inventory_q = q_t;
        self.last_reservation_skew = skew;
        self.last_half_spread = half_spread;
        self.last_liquidity_rebate = liq_rebate;

        let k0 = self.config.keep_ratio;
        let mut k_dyn = if q_t < 0.0 {
            let bonus = -0.35 * q_t * half_spread_0.tanh() - skew + 0.12 * liq_rebate;
            (k0 + bonus).min((3.0 * k0).min(0.55)).max(k0)
        } else {
            let carry_skew = AlmgrenChrissModel::carry_skew(skew, k0, q_t);
            (k0 - carry_skew + 0.12 * liq_rebate)
                .min(k0)
                .max((0.65 * k0).max(0.08))
        };

        k_dyn = GlftModel::apply_hard_cap(k_dyn, seq_len, self.config.max_h2o_tokens);
        self.last_keep_ratio = k_dyn;
        k_dyn
    }

    fn update_drift_and_microstructure(&mut self, feat: &[f32], min_dev_floor: f64) -> (f64, bool) {
        if feat.is_empty() || !feat.iter().all(|v| v.is_finite()) {
            return (self.config.beta_stationary, false);
        }

        let feat_norm = normalize_l2_f32(feat);
        let need_init = match &self.ema_centroid {
            Some(c) => c.len() != feat_norm.len(),
            None => true,
        };
        if need_init {
            self.ema_centroid = Some(feat_norm);
            self.ema_signed_drift = None;
            self.ema_abs_step = 0.0;
            self.last_z_score = 0.0;
            self.last_vpin = 0.0;
            self.last_kappa_t = self.config.kappa_arrival;
            return (self.config.beta_stationary, false);
        }

        let centroid = self.ema_centroid.as_ref().unwrap();
        let mut delta_vec = Vec::with_capacity(feat_norm.len());
        for (&f, &c) in feat_norm.iter().zip(centroid.iter()) {
            delta_vec.push(f - c);
        }
        let diff = l2_norm_f32(&delta_vec) as f64;
        let z_score = diff / self.ema_dev.max(1e-4);
        self.last_z_score = z_score;

        let a = self.config.ema_alpha;
        let oma = 1.0 - a;
        match &mut self.ema_signed_drift {
            Some(sd) if sd.len() == delta_vec.len() => {
                let a32 = a as f32;
                let oma32 = oma as f32;
                for (s, &dv) in sd.iter_mut().zip(delta_vec.iter()) {
                    *s = oma32 * *s + a32 * dv;
                }
                self.ema_abs_step = oma * self.ema_abs_step + a * diff;
            }
            _ => {
                self.ema_signed_drift = Some(delta_vec);
                self.ema_abs_step = diff.max(1e-6);
            }
        }

        let signed_norm = l2_norm_f32(self.ema_signed_drift.as_deref().unwrap_or(&[])) as f64;
        let vpin_t = (signed_norm / self.ema_abs_step.max(1e-6)).min(1.0);
        self.last_vpin = vpin_t;

        let shock_t = HawkesProcess::semantic_shock(z_score, self.last_vpin);
        self.last_kappa_t = self.config.kappa_arrival
            + (self.last_kappa_t - self.config.kappa_arrival) * (-self.config.hawkes_beta).exp()
            + self.config.hawkes_alpha * shock_t;

        // Update spherical EMA centroid
        let a32 = a as f32;
        let oma32 = oma as f32;
        let mut blended = Vec::with_capacity(feat_norm.len());
        for (&c, &f) in self
            .ema_centroid
            .as_ref()
            .unwrap()
            .iter()
            .zip(feat_norm.iter())
        {
            blended.push(oma32 * c + a32 * f);
        }
        self.ema_centroid = Some(normalize_l2_f32(&blended));
        self.ema_dev = oma * self.ema_dev + a * diff.max(min_dev_floor);

        let is_toxic_shift = (z_score > self.config.shift_z_threshold)
            && (self.last_vpin >= self.config.vpin_threshold
                || z_score > 2.2 * self.config.shift_z_threshold);
        if is_toxic_shift {
            self.shift_events += 1;
            (self.config.beta_shift, true)
        } else {
            (self.config.beta_stationary, false)
        }
    }

    /// Observes query-subspace projection energy `proj_energy` and returns `(beta_t, keep_ratio_t, s_budget)`.
    pub fn observe_and_query(&mut self, proj_energy: &[f32], seq_len: usize) -> RegimeDecision {
        if !self.config.enable_hmm_decay {
            self.last_beta_t = 1.0;
            let k_dyn = self.compute_dynamic_keep_ratio(seq_len);
            return RegimeDecision {
                beta_t: 1.0,
                keep_ratio_t: k_dyn,
                s_budget: self.config.s_budget,
                is_toxic_shift: false,
            };
        }

        let was_init = self
            .ema_centroid
            .as_ref()
            .map(|c| c.len() == proj_energy.len())
            .unwrap_or(false);
        let (beta_t, is_toxic_shift) = self.update_drift_and_microstructure(proj_energy, 0.04);
        self.last_beta_t = beta_t;
        let k_dyn = self.compute_dynamic_keep_ratio(seq_len);

        if was_init && self.config.max_history > 0 {
            if self.step_history.len() == self.config.max_history {
                self.step_history.pop_front();
            }
            self.step_history.push_back(ControllerStepRecord {
                seq_len: seq_len as f64,
                z_score: self.last_z_score,
                vpin: self.last_vpin,
                kappa_t: self.last_kappa_t,
                beta_t,
                keep_ratio_t: k_dyn,
            });
        }

        RegimeDecision {
            beta_t,
            keep_ratio_t: k_dyn,
            s_budget: self.config.s_budget,
            is_toxic_shift,
        }
    }
}

#[inline]
fn normalize_l2_f32(v: &[f32]) -> Vec<f32> {
    let denom = l2_norm_f32(v).max(1e-8);
    v.iter().map(|&x| x / denom).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_parity_with_python_reference_trace() {
        // Worked Example A
        let mut c1 = OnlineRegimeChangeController::with_defaults();
        let k_a = c1.compute_dynamic_keep_ratio(1024);
        assert!((k_a - 0.2915802259455731).abs() < 1e-12);

        // Worked Example B
        let mut c2 = OnlineRegimeChangeController::with_defaults();
        c2.ema_dev = 0.04;
        let k_b = c2.compute_dynamic_keep_ratio(3686);
        assert!((k_b - 0.15353007922101874).abs() < 1e-12);

        // Worked Example B + GLFT barrier
        let mut c3 = OnlineRegimeChangeController::new(ControllerConfig {
            max_h2o_tokens: 512,
            ..ControllerConfig::default()
        })
        .unwrap();
        c3.ema_dev = 0.04;
        let k_b_glft = c3.compute_dynamic_keep_ratio(3686);
        assert!((k_b_glft - 0.138903960933261).abs() < 1e-12);

        // Multi-step observe_and_query trace exact parity vs Python task-51 capture
        let mut c4 = HMMTopicShiftController::with_defaults();
        let r1 = c4.observe_and_query(&[1.0, 0.0, 0.0, 0.0], 512);
        let r2 = c4.observe_and_query(&[0.99, 0.14, 0.0, 0.0], 1024);
        let r3 = c4.observe_and_query(&[0.0, 0.0, 1.0, 0.0], 2048);

        assert!((r1.beta_t - 1.0).abs() < 1e-12);
        assert!((r1.keep_ratio_t - 0.33737033891835966).abs() < 1e-12);
        assert!((r2.beta_t - 0.65).abs() < 1e-12);
        assert!((r2.keep_ratio_t - 0.31861065706352165).abs() < 1e-6);
        assert!((r3.beta_t - 0.65).abs() < 1e-12);
        assert!((r3.keep_ratio_t - 0.2).abs() < 1e-12);

        assert!((c4.last_z_score - 22.25178072365761).abs() < 1e-5);
        assert!((c4.last_vpin - 0.7451446752459318).abs() < 1e-5);
        assert!((c4.last_kappa_t - 3.685796504516164).abs() < 1e-5);
        assert_eq!(c4.shift_events, 2);
        assert!((c4.ema_dev - 0.2661538423895836).abs() < 1e-5);
        assert_eq!(c4.step_history.len(), 2);
    }

    #[test]
    fn bounded_history_and_serialization_roundtrip() {
        let mut c = OnlineRegimeChangeController::new(ControllerConfig {
            max_history: 8,
            ..ControllerConfig::default()
        })
        .unwrap();
        for i in 0..50 {
            let v = [1.0, (i as f32) * 0.05, 0.0, 0.0];
            c.observe_and_query(&v, 512 + i * 32);
        }
        assert_eq!(c.step_history.len(), 8);

        let json = serde_json::to_string(&c).unwrap();
        let restored: OnlineRegimeChangeController = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.shift_events, c.shift_events);
        assert!((restored.last_kappa_t - c.last_kappa_t).abs() < 1e-12);
    }
}
