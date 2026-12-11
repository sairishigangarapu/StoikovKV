//! # Avellaneda–Stoikov (2008): Optimal Market Making Under Inventory Risk
//!
//! ## Mathematical Derivation
//! Under arithmetic Brownian mid-price `dS_t = sigma dW_t`, Poisson order arrivals
//! `lambda(delta) = A * exp(-kappa * delta)`, and CARA utility
//! `u(x, s, q, t) = sup E[-exp(-gamma * (X_T + q_T S_T))]`, the asymptotic HJB expansion yields:
//!
//! - Normalized KV inventory pressure:
//!   `q_t = clip((L_t - L_target) / L_target, -1, 1)`
//! - Reservation price (horizon `T - t`):
//!   `r(s, q, t) = s - q * gamma * sigma^2 * (T - t)`
//! - Single-step reservation skew (`T - t = 1`):
//!   `skew_t = q_t * gamma * sigma_t^2`
//! - Optimal half-spread:
//!   `delta_t* = 0.5 * gamma * sigma_t^2 + (1 / gamma) * ln(1 + gamma / kappa_t)`

use crate::{QuantError, QuantResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AvellanedaStoikovConfig {
    pub gamma_risk: f64,
    pub kappa_arrival: f64,
    pub inventory_target_tokens: usize,
    pub horizon_t: f64,
}

impl Default for AvellanedaStoikovConfig {
    fn default() -> Self {
        Self {
            gamma_risk: 0.5,
            kappa_arrival: 1.5,
            inventory_target_tokens: 2048,
            horizon_t: 1.0,
        }
    }
}

impl AvellanedaStoikovConfig {
    pub fn validate(&self) -> QuantResult<()> {
        if !self.gamma_risk.is_finite() || self.gamma_risk <= 0.0 {
            return Err(QuantError::InvalidParameter(format!(
                "gamma_risk must be finite and > 0, got {}",
                self.gamma_risk
            )));
        }
        if !self.kappa_arrival.is_finite() || self.kappa_arrival <= 0.0 {
            return Err(QuantError::InvalidParameter(format!(
                "kappa_arrival must be finite and > 0, got {}",
                self.kappa_arrival
            )));
        }
        if !self.horizon_t.is_finite() || self.horizon_t <= 0.0 {
            return Err(QuantError::InvalidParameter(format!(
                "horizon_t must be finite and > 0, got {}",
                self.horizon_t
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvellanedaStoikovQuote {
    pub inventory_q: f64,
    pub reservation_price: f64,
    pub reservation_skew: f64,
    pub half_spread: f64,
    pub bid_quote: f64,
    pub ask_quote: f64,
}

/// Computes normalized KV inventory pressure `q_t = clip((L_t - L_target) / L_target, -1, 1)`
/// with the established floor `target = max(128, inventory_target_tokens)`.
#[inline]
pub fn normalized_inventory(seq_len: usize, inventory_target_tokens: usize) -> f64 {
    let target = inventory_target_tokens.max(128) as f64;
    ((seq_len as f64 - target) / target).clamp(-1.0, 1.0)
}

/// Exact Avellaneda–Stoikov (2008) reservation skew & optimal half-spread preserving
/// every numerical safeguard from `src/stoikov_kv/controller.py::stoikov_control_step`.
#[inline]
pub fn stoikov_control_step(
    inventory_q: f64,
    sigma_sq: f64,
    gamma_risk: f64,
    kappa_arrival: f64,
) -> (f64, f64) {
    let q_f = if inventory_q.is_finite() {
        inventory_q
    } else {
        0.0
    };
    let s2_f = if sigma_sq.is_finite() { sigma_sq } else { 0.0 };
    let g_f = if gamma_risk.is_finite() {
        gamma_risk
    } else {
        0.5
    };
    let k_f = if kappa_arrival.is_finite() {
        kappa_arrival
    } else {
        1.5
    };

    let g = g_f.max(1e-4);
    let k = k_f.max(1e-4);
    let s2 = s2_f.max(0.0);

    let skew = q_f * g * s2;
    let half_spread = 0.5 * g * s2 + (1.0 / g) * (1.0 + g / k).ln();
    (skew, half_spread)
}

/// Full Avellaneda–Stoikov quote around a mid-price `mid_price` for horizon `time_remaining`.
pub fn compute_quote(
    mid_price: f64,
    inventory_q: f64,
    sigma_sq: f64,
    gamma_risk: f64,
    kappa_arrival: f64,
    time_remaining: f64,
) -> AvellanedaStoikovQuote {
    let tau = if time_remaining.is_finite() {
        time_remaining.max(0.0)
    } else {
        1.0
    };
    let (unit_skew, _) = stoikov_control_step(inventory_q, sigma_sq, gamma_risk, kappa_arrival);
    let g = if gamma_risk.is_finite() {
        gamma_risk.max(1e-4)
    } else {
        0.5
    };
    let k = if kappa_arrival.is_finite() {
        kappa_arrival.max(1e-4)
    } else {
        1.5
    };
    let s2 = if sigma_sq.is_finite() {
        sigma_sq.max(0.0)
    } else {
        0.0
    };

    let skew = unit_skew * tau;
    let half_spread = 0.5 * g * s2 * tau + (1.0 / g) * (1.0 + g / k).ln();
    let reservation_price = mid_price - skew;
    AvellanedaStoikovQuote {
        inventory_q,
        reservation_price,
        reservation_skew: skew,
        half_spread,
        bid_quote: reservation_price - half_spread,
        ask_quote: reservation_price + half_spread,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_with_python_reference_worked_examples() {
        // Verified against Python `stoikov_control_step(-0.5, 0.0025, 0.5, 1.5)`
        let (skew_a, hs_a) = stoikov_control_step(-0.5, 0.0025, 0.5, 1.5);
        assert!((skew_a - (-0.000625)).abs() < 1e-15);
        assert!((hs_a - 0.5759891449035617).abs() < 1e-14);

        // Verified against Python `stoikov_control_step(0.8, 0.0016, 0.5, 1.5)`
        let (skew_b, hs_b) = stoikov_control_step(0.8, 0.0016, 0.5, 1.5);
        assert!((skew_b - 0.00064).abs() < 1e-15);
        assert!((hs_b - 0.5757641449035616).abs() < 1e-14);
    }

    #[test]
    fn handles_non_finite_and_extreme_inputs_safely() {
        let (skew, hs) = stoikov_control_step(f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::NAN);
        assert!(skew.is_finite() && skew == 0.0);
        assert!(hs.is_finite() && hs > 0.0);

        let (skew2, hs2) = stoikov_control_step(1.0, -5.0, 0.0, 0.0);
        assert_eq!(skew2, 0.0);
        assert!(hs2.is_finite() && hs2 > 0.0);
    }

    #[test]
    fn reservation_price_skews_down_on_positive_inventory() {
        let q = compute_quote(100.0, 0.75, 0.04, 0.5, 1.5, 1.0);
        assert!(q.reservation_price < 100.0);
        assert!(q.bid_quote < q.reservation_price);
        assert!(q.ask_quote > q.reservation_price);
        assert!(((q.ask_quote - q.bid_quote) - 2.0 * q.half_spread).abs() < 1e-12);
    }
}
