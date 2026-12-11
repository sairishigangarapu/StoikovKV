//! # Hawkes (1971): Self-Exciting Arrival Intensity & Liquidity Rebate
//!
//! ## Mathematical Derivation
//! Continuous-time Hawkes intensity:
//! `lambda(t) = mu + integral_0^t alpha * exp(-beta * (t - s)) dN(s)`
//!
//! Discrete-time `O(1)` Markov recursion (`Delta t = 1`) in StoikovKV:
//! - Bounded semantic shock:
//!   `shock_t = min(3.0, max(0.0, z_t - 1.0)) * max(0.25, VPIN_t)`
//! - Intensity update:
//!   `kappa_t = kappa_0 + (kappa_{t-1} - kappa_0) * exp(-beta_H) + alpha_H * shock_t`
//! - Non-negative liquidity rebate:
//!   `Delta_delta_t = max(0, delta*(kappa_0) - delta*(kappa_t))`
//!
//! Defaults preserved: `hawkes_alpha = 0.6`, `hawkes_beta = 0.25`, `kappa_arrival = 1.5`.

use crate::avellaneda_stoikov::stoikov_control_step;
use crate::{QuantError, QuantResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HawkesConfig {
    pub kappa_arrival: f64,
    pub hawkes_alpha: f64,
    pub hawkes_beta: f64,
    /// Upper clamp to guarantee numerical overflow immunity under adversarial infinite bursts.
    pub max_kappa_bound: f64,
}

impl Default for HawkesConfig {
    fn default() -> Self {
        Self {
            kappa_arrival: 1.5,
            hawkes_alpha: 0.6,
            hawkes_beta: 0.25,
            max_kappa_bound: 1e6,
        }
    }
}

impl HawkesConfig {
    pub fn validate(&self) -> QuantResult<()> {
        if !self.kappa_arrival.is_finite() || self.kappa_arrival <= 0.0 {
            return Err(QuantError::InvalidParameter(
                "kappa_arrival must be finite and > 0".into(),
            ));
        }
        if !self.hawkes_alpha.is_finite() || self.hawkes_alpha < 0.0 {
            return Err(QuantError::InvalidParameter(
                "hawkes_alpha must be finite and >= 0".into(),
            ));
        }
        if !self.hawkes_beta.is_finite() || self.hawkes_beta < 0.0 {
            return Err(QuantError::InvalidParameter(
                "hawkes_beta must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }

    /// Continuous-time unit-jump branching ratio `alpha / beta`.
    /// Note: StoikovKV uses bounded shocks (`<= 3.0`), so discrete intensity is always bounded
    /// by `kappa_0 + 3 * alpha / (1 - exp(-beta))` whenever `beta > 0`.
    pub fn continuous_branching_ratio(&self) -> f64 {
        if self.hawkes_beta <= 0.0 {
            f64::INFINITY
        } else {
            self.hawkes_alpha / self.hawkes_beta
        }
    }

    /// Exact steady-state upper bound under StoikovKV's bounded shock `shock_t <= 3.0`.
    pub fn bounded_shock_asymptotic_cap(&self) -> f64 {
        if self.hawkes_beta <= 0.0 {
            self.max_kappa_bound
        } else {
            let decay = (-self.hawkes_beta).exp();
            self.kappa_arrival + (3.0 * self.hawkes_alpha) / (1.0 - decay).max(1e-12)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HawkesUpdate {
    pub shock: f64,
    pub kappa_t: f64,
    pub liquidity_rebate: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HawkesProcess {
    pub config: HawkesConfig,
    pub kappa_t: f64,
}

impl HawkesProcess {
    pub fn new(config: HawkesConfig) -> QuantResult<Self> {
        config.validate()?;
        Ok(Self {
            kappa_t: config.kappa_arrival,
            config,
        })
    }

    pub fn reset(&mut self) {
        self.kappa_t = self.config.kappa_arrival;
    }

    /// Bounded semantic shock: `min(3.0, max(0.0, z_score - 1.0)) * max(0.25, vpin)`.
    #[inline]
    pub fn semantic_shock(z_score: f64, vpin: f64) -> f64 {
        let z = if z_score.is_finite() { z_score } else { 0.0 };
        let v = if vpin.is_finite() { vpin } else { 0.0 };
        (z - 1.0).clamp(0.0, 3.0) * v.max(0.25)
    }

    /// Advances the discrete Hawkes intensity by one step and returns `(shock, kappa_t, rebate)`.
    pub fn step(
        &mut self,
        z_score: f64,
        vpin: f64,
        gamma_risk: f64,
        sigma_sq: f64,
    ) -> HawkesUpdate {
        let shock = Self::semantic_shock(z_score, vpin);
        let decay = (-self.config.hawkes_beta).exp();
        let next = self.config.kappa_arrival
            + (self.kappa_t - self.config.kappa_arrival) * decay
            + self.config.hawkes_alpha * shock;
        self.kappa_t = if next.is_finite() {
            next.clamp(self.config.kappa_arrival, self.config.max_kappa_bound)
        } else {
            self.config.max_kappa_bound
        };
        let rebate = Self::liquidity_rebate(
            self.config.kappa_arrival,
            self.kappa_t,
            gamma_risk,
            sigma_sq,
        );
        HawkesUpdate {
            shock,
            kappa_t: self.kappa_t,
            liquidity_rebate: rebate,
        }
    }

    /// Non-negative liquidity rebate `max(0, delta*(kappa_0) - delta*(kappa_t))`.
    #[inline]
    pub fn liquidity_rebate(kappa_0: f64, kappa_t: f64, gamma_risk: f64, sigma_sq: f64) -> f64 {
        let eff_kappa = kappa_0.max(kappa_t);
        let (_, hs_0) = stoikov_control_step(0.0, sigma_sq, gamma_risk, kappa_0);
        let (_, hs_t) = stoikov_control_step(0.0, sigma_sq, gamma_risk, eff_kappa);
        (hs_0 - hs_t).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worked_example_c_burst_and_exponential_decay() {
        let mut h = HawkesProcess::new(HawkesConfig::default()).unwrap();
        let u = h.step(2.5, 0.74, 0.5, 0.0025);
        assert!((u.shock - 1.11).abs() < 1e-12);
        assert!((u.kappa_t - 2.166).abs() < 1e-12);
        assert!(u.liquidity_rebate > 0.15);

        // Zero-shock steps must decay exponentially back toward kappa_0 = 1.5
        let mut prev = u.kappa_t;
        for _ in 0..50 {
            let d = h.step(0.0, 0.0, 0.5, 0.0025);
            assert!(d.kappa_t <= prev);
            assert!(d.kappa_t >= 1.5);
            prev = d.kappa_t;
        }
        assert!((prev - 1.5).abs() < 1e-4);
    }

    #[test]
    fn prolonged_max_burst_remains_strictly_bounded() {
        let cfg = HawkesConfig::default();
        let cap = cfg.bounded_shock_asymptotic_cap();
        let mut h = HawkesProcess::new(cfg).unwrap();
        for _ in 0..500 {
            let u = h.step(100.0, 1.0, 0.5, 0.01);
            assert!(u.kappa_t.is_finite());
            assert!(u.kappa_t <= cap + 1e-9);
        }
    }
}
