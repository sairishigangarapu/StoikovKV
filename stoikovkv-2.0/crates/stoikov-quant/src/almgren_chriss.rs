//! # Almgren–Chriss (2001): Optimal Execution & Convex Overload Urgency
//!
//! ## Mathematical Derivation
//! Minimizing `integral_0^T (eta * x_dot(t)^2 + lambda * sigma^2 * x(t)^2) dt` with
//! `x(0) = X, x(T) = 0` gives the Euler–Lagrange ODE `x_ddot - kappa_AC^2 * x = 0`, where
//! `kappa_AC = sqrt(lambda * sigma^2 / eta)`, yielding the hyperbolic sine liquidation trajectory:
//!
//! `x*(t) = X * sinh(kappa_AC * (T - t)) / sinh(kappa_AC * T)`
//!
//! ## StoikovKV Cache-Control Mapping
//! For `q_t > 0`, StoikovKV maps convex overload urgency via:
//! - `q_AC(q) = sinh(2q) / sinh(2)`
//! - `carry_skew_t = skew_t + 0.35 * k_0 * q_AC(q_t)`
//!
//! This preserves VRAM tightening even when volatility `sigma_t^2 -> 0`.

use crate::{QuantError, QuantResult};
use serde::{Deserialize, Serialize};

/// Precomputed `1.0 / sinh(2.0)` matching `_INV_SINH_2` in `controller.py`.
pub const INV_SINH_2: f64 = 0.2757205647717832; // verified in tests against 1.0 / 2.0_f64.sinh()

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AlmgrenChrissConfig {
    /// Risk aversion weight `lambda` on execution variance.
    pub lambda_risk: f64,
    /// Temporary market-impact coefficient `eta`.
    pub eta_impact: f64,
    /// Carry-skew coupling coefficient (default `0.35` in StoikovKV).
    pub carry_weight: f64,
}

impl Default for AlmgrenChrissConfig {
    fn default() -> Self {
        Self {
            lambda_risk: 1.0,
            eta_impact: 0.25,
            carry_weight: 0.35,
        }
    }
}

impl AlmgrenChrissConfig {
    pub fn validate(&self) -> QuantResult<()> {
        if !self.lambda_risk.is_finite() || self.lambda_risk < 0.0 {
            return Err(QuantError::InvalidParameter(
                "lambda_risk must be >= 0".into(),
            ));
        }
        if !self.eta_impact.is_finite() || self.eta_impact <= 0.0 {
            return Err(QuantError::InvalidParameter(
                "eta_impact must be > 0".into(),
            ));
        }
        if !self.carry_weight.is_finite() || self.carry_weight < 0.0 {
            return Err(QuantError::InvalidParameter(
                "carry_weight must be >= 0".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiquidationSchedule {
    pub kappa_ac: f64,
    pub trajectory: Vec<f64>,
    pub trade_list: Vec<f64>,
    pub expected_impact_cost: f64,
    pub execution_variance: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AlmgrenChrissModel {
    pub config: AlmgrenChrissConfig,
}

impl AlmgrenChrissModel {
    pub fn new(config: AlmgrenChrissConfig) -> QuantResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Computes the optimal discrete Almgren–Chriss liquidation trajectory `x*(t)` over `steps`
    /// steps on `[0, horizon_t]` for initial inventory `initial_inventory` and variance `sigma_sq`.
    pub fn optimal_liquidation(
        &self,
        initial_inventory: f64,
        sigma_sq: f64,
        horizon_t: f64,
        steps: usize,
    ) -> QuantResult<LiquidationSchedule> {
        if steps == 0 || !horizon_t.is_finite() || horizon_t <= 0.0 {
            return Err(QuantError::InvalidParameter(
                "steps must be > 0 and horizon_t > 0".into(),
            ));
        }
        let s2 = sigma_sq.max(0.0);
        let kappa_ac = ((self.config.lambda_risk * s2) / self.config.eta_impact).sqrt();
        let dt = horizon_t / steps as f64;

        let mut trajectory = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = i as f64 * dt;
            let rem = (horizon_t - t).max(0.0);
            let x_t = if kappa_ac * horizon_t < 1e-6 {
                // Linear TWAP limit as kappa_AC -> 0
                initial_inventory * (rem / horizon_t)
            } else {
                initial_inventory * (kappa_ac * rem).sinh() / (kappa_ac * horizon_t).sinh()
            };
            trajectory.push(x_t);
        }

        let mut trade_list = Vec::with_capacity(steps);
        let mut expected_impact_cost = 0.0;
        let mut execution_variance = 0.0;
        for i in 0..steps {
            let n_k = trajectory[i] - trajectory[i + 1];
            trade_list.push(n_k);
            let rate = n_k / dt;
            expected_impact_cost += self.config.eta_impact * rate * rate * dt;
            execution_variance += s2 * trajectory[i] * trajectory[i] * dt;
        }

        Ok(LiquidationSchedule {
            kappa_ac,
            trajectory,
            trade_list,
            expected_impact_cost,
            execution_variance,
        })
    }

    /// StoikovKV convex overload urgency `q_AC(q) = sinh(2q) / sinh(2)` for `q > 0`, else `0.0`.
    #[inline]
    pub fn convex_urgency(inventory_q: f64) -> f64 {
        if !inventory_q.is_finite() || inventory_q <= 0.0 {
            return 0.0;
        }
        let q_clamped = inventory_q.min(1.0);
        (2.0 * q_clamped).sinh() / 2.0_f64.sinh()
    }

    /// StoikovKV carry-skew mapping: `carry_skew_t = skew_t + 0.35 * k_0 * q_AC(q_t)`.
    #[inline]
    pub fn carry_skew(reservation_skew: f64, base_keep_ratio: f64, inventory_q: f64) -> f64 {
        let q_ac = Self::convex_urgency(inventory_q);
        reservation_skew + 0.35 * base_keep_ratio * q_ac
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convex_urgency_endpoints_and_convexity() {
        assert!((INV_SINH_2 - 1.0 / 2.0_f64.sinh()).abs() < 1e-15);
        assert_eq!(AlmgrenChrissModel::convex_urgency(0.0), 0.0);
        assert_eq!(AlmgrenChrissModel::convex_urgency(-0.5), 0.0);
        assert!((AlmgrenChrissModel::convex_urgency(1.0) - 1.0).abs() < 1e-15);

        let u20 = AlmgrenChrissModel::convex_urgency(0.2);
        let u50 = AlmgrenChrissModel::convex_urgency(0.5);
        let u80 = AlmgrenChrissModel::convex_urgency(0.8);
        assert!(u20 < 0.2 && u50 < 0.5 && u80 < 0.8);
        assert!((u80 - (1.6_f64.sinh() / 2.0_f64.sinh())).abs() < 1e-15);
    }

    #[test]
    fn carry_skew_stays_positive_at_zero_volatility() {
        let cs = AlmgrenChrissModel::carry_skew(0.0, 0.20, 0.80);
        assert!(cs > 0.045);
    }

    #[test]
    fn liquidation_trajectory_boundary_conditions_and_twap_limit() {
        let model = AlmgrenChrissModel::new(AlmgrenChrissConfig::default()).unwrap();
        let sched = model.optimal_liquidation(1000.0, 0.25, 10.0, 10).unwrap();
        assert!((sched.trajectory[0] - 1000.0).abs() < 1e-9);
        assert!(sched.trajectory[10].abs() < 1e-9);
        // Front-loaded when risk-averse: first trade > last trade
        assert!(sched.trade_list[0] > sched.trade_list[9]);

        // Zero volatility -> linear TWAP
        let twap = model.optimal_liquidation(1000.0, 0.0, 10.0, 10).unwrap();
        for &n_k in &twap.trade_list {
            assert!((n_k - 100.0).abs() < 1e-9);
        }
    }
}
