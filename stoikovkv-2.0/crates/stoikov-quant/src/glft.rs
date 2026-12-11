//! # Guéant–Lehalle–Fernandez-Tapia (GLFT, 2013): Ergodic Spread & Hard Inventory Barrier
//!
//! ## Mathematical Derivation
//! GLFT (SIAM J. Financial Math., 2013) imposes a strict hard inventory barrier `|q| <= Q_max`.
//! Under the Cole–Hopf transformation `v_q(t) = exp(kappa * theta(q, t))`, the HJB ODE linearizes
//! into a tridiagonal system `dv/dt = M v`. As `T - t -> infinity`, the Perron–Frobenius
//! stationary optimal bid/ask quotes converge to:
//!
//! `delta_inf^b*(q) = (1/gamma) * ln(1 + gamma/kappa) + ((2q + 1)/2) * sqrt((sigma^2 * gamma) / (2 * kappa * A) * (1 + gamma/kappa)^(1 + kappa/gamma))`
//! `delta_inf^a*(q) = (1/gamma) * ln(1 + gamma/kappa) + ((1 - 2q)/2) * sqrt((sigma^2 * gamma) / (2 * kappa * A) * (1 + gamma/kappa)^(1 + kappa/gamma))`
//!
//! At the hard barrier `q >= Q_max` (bid) or `q <= -Q_max` (ask), admission is refused (`+inf`).
//! In StoikovKV, `max_h2o_tokens` enforces the terminal barrier `k_dyn <= max_h2o_tokens / L_t`.

use crate::{QuantError, QuantResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GlftConfig {
    pub gamma_risk: f64,
    pub kappa_arrival: f64,
    pub arrival_scale_a: f64,
    pub q_max: i64,
    pub max_h2o_tokens: usize,
}

impl Default for GlftConfig {
    fn default() -> Self {
        Self {
            gamma_risk: 0.5,
            kappa_arrival: 1.5,
            arrival_scale_a: 1.0,
            q_max: 10,
            max_h2o_tokens: 0,
        }
    }
}

impl GlftConfig {
    pub fn validate(&self) -> QuantResult<()> {
        if !self.gamma_risk.is_finite() || self.gamma_risk <= 0.0 {
            return Err(QuantError::InvalidParameter(
                "GLFT gamma_risk must be > 0".into(),
            ));
        }
        if !self.kappa_arrival.is_finite() || self.kappa_arrival <= 0.0 {
            return Err(QuantError::InvalidParameter(
                "GLFT kappa_arrival must be > 0".into(),
            ));
        }
        if !self.arrival_scale_a.is_finite() || self.arrival_scale_a <= 0.0 {
            return Err(QuantError::InvalidParameter(
                "GLFT arrival_scale_a must be > 0".into(),
            ));
        }
        if self.q_max <= 0 {
            return Err(QuantError::InvalidParameter(
                "GLFT q_max must be > 0".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GlftQuote {
    pub bid_spread: f64,
    pub ask_spread: f64,
    pub bid_blocked: bool,
    pub ask_blocked: bool,
    pub c1_spread: f64,
    pub c2_inventory_coeff: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GlftModel {
    pub config: GlftConfig,
}

impl GlftModel {
    pub fn new(config: GlftConfig) -> QuantResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Computes the independent GLFT (2013) infinite-horizon ergodic quotes with hard barriers.
    pub fn ergodic_quotes(&self, inventory_q: i64, sigma_sq: f64) -> GlftQuote {
        let g = self.config.gamma_risk.max(1e-4);
        let k = self.config.kappa_arrival.max(1e-4);
        let a = self.config.arrival_scale_a.max(1e-6);
        let s2 = if sigma_sq.is_finite() {
            sigma_sq.max(0.0)
        } else {
            0.0
        };

        let ratio = 1.0 + g / k;
        let c1 = (1.0 / g) * ratio.ln();
        let exponent = (1.0 + k / g).min(50.0); // guard overflow for extreme k/g
        let c2 = ((s2 * g) / (2.0 * k * a) * ratio.powf(exponent)).sqrt();

        let bid_blocked = inventory_q >= self.config.q_max;
        let ask_blocked = inventory_q <= -self.config.q_max;

        let qf = inventory_q as f64;
        let bid_spread = if bid_blocked {
            f64::INFINITY
        } else {
            (c1 + 0.5 * (2.0 * qf + 1.0) * c2).max(0.0)
        };
        let ask_spread = if ask_blocked {
            f64::INFINITY
        } else {
            (c1 + 0.5 * (1.0 - 2.0 * qf) * c2).max(0.0)
        };

        GlftQuote {
            bid_spread,
            ask_spread,
            bid_blocked,
            ask_blocked,
            c1_spread: c1,
            c2_inventory_coeff: c2,
        }
    }

    /// Applies the StoikovKV GLFT terminal inventory barrier `max_h2o_tokens`:
    /// `k_dyn <- min(k_dyn, max_h2o_tokens / seq_len)` when `max_h2o_tokens > 0 && seq_len > 0`.
    #[inline]
    pub fn apply_hard_cap(keep_ratio: f64, seq_len: usize, max_h2o_tokens: usize) -> f64 {
        if max_h2o_tokens > 0 && seq_len > 0 {
            keep_ratio.min(max_h2o_tokens as f64 / seq_len as f64)
        } else {
            keep_ratio
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ergodic_spread_symmetry_and_hard_barriers() {
        let model = GlftModel::new(GlftConfig {
            gamma_risk: 0.5,
            kappa_arrival: 1.5,
            arrival_scale_a: 1.0,
            q_max: 5,
            max_h2o_tokens: 512,
        })
        .unwrap();

        let q0 = model.ergodic_quotes(0, 0.04);
        assert!(!q0.bid_blocked && !q0.ask_blocked);
        assert!((q0.bid_spread - q0.ask_spread).abs() < 1e-12);

        let q_pos = model.ergodic_quotes(3, 0.04);
        assert!(q_pos.bid_spread > q_pos.ask_spread);

        let q_max = model.ergodic_quotes(5, 0.04);
        assert!(q_max.bid_blocked && q_max.bid_spread.is_infinite());
        assert!(!q_max.ask_blocked && q_max.ask_spread.is_finite());

        let q_min = model.ergodic_quotes(-5, 0.04);
        assert!(q_min.ask_blocked && q_min.ask_spread.is_infinite());
        assert!(!q_min.bid_blocked && q_min.bid_spread.is_finite());
    }

    #[test]
    fn hard_cap_enforces_max_h2o_tokens() {
        let capped = GlftModel::apply_hard_cap(0.15353007922101874, 3686, 512);
        assert!((capped - 0.138903960933261).abs() < 1e-12);
        assert!((capped * 3686.0) <= 512.0 + 1e-9);
    }
}
