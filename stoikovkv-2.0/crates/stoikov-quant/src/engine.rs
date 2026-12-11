//! Unified `StoikovQuantEngine` interface combining all six quantitative microstructure
//! models with deterministic replay, seed-controlled simulation, and stress testing.

use crate::almgren_chriss::{AlmgrenChrissConfig, AlmgrenChrissModel};
use crate::avellaneda_stoikov::{AvellanedaStoikovConfig, AvellanedaStoikovQuote};
use crate::glft::{GlftConfig, GlftModel, GlftQuote};
use crate::hawkes::{HawkesConfig, HawkesProcess};
use crate::regime::{ControllerConfig, OnlineRegimeChangeController, RegimeDecision};
use crate::vpin::{SphericalVpinTracker, VpinConfig};
use crate::QuantResult;
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantSimulationReport {
    pub seed: u64,
    pub steps: usize,
    pub shift_events: u64,
    pub min_keep_ratio: f64,
    pub max_keep_ratio: f64,
    pub max_kappa_t: f64,
    pub max_vpin: f64,
    pub final_beta_t: f64,
}

/// Unified quantitative intelligence engine exposing both the integrated cache-control
/// pipeline (`controller`) and all five standalone microstructure models.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoikovQuantEngine {
    pub avellaneda_stoikov: AvellanedaStoikovConfig,
    pub glft: GlftModel,
    pub almgren_chriss: AlmgrenChrissModel,
    pub hawkes: HawkesProcess,
    pub vpin: SphericalVpinTracker,
    pub controller: OnlineRegimeChangeController,
}

impl StoikovQuantEngine {
    pub fn new(config: ControllerConfig) -> QuantResult<Self> {
        let controller = OnlineRegimeChangeController::new(config.clone())?;
        let avellaneda_stoikov = AvellanedaStoikovConfig {
            gamma_risk: config.gamma_risk,
            kappa_arrival: config.kappa_arrival,
            inventory_target_tokens: config.inventory_target_tokens,
            horizon_t: 1.0,
        };
        avellaneda_stoikov.validate()?;
        let glft = GlftModel::new(GlftConfig {
            gamma_risk: config.gamma_risk,
            kappa_arrival: config.kappa_arrival,
            arrival_scale_a: 1.0,
            q_max: 10,
            max_h2o_tokens: config.max_h2o_tokens,
        })?;
        let almgren_chriss = AlmgrenChrissModel::new(AlmgrenChrissConfig::default())?;
        let hawkes = HawkesProcess::new(HawkesConfig {
            kappa_arrival: config.kappa_arrival,
            hawkes_alpha: config.hawkes_alpha,
            hawkes_beta: config.hawkes_beta,
            max_kappa_bound: 1e6,
        })?;
        let vpin = SphericalVpinTracker::new(VpinConfig {
            ema_alpha: config.ema_alpha,
            vpin_threshold: config.vpin_threshold,
        })?;
        Ok(Self {
            avellaneda_stoikov,
            glft,
            almgren_chriss,
            hawkes,
            vpin,
            controller,
        })
    }

    pub fn with_defaults() -> Self {
        Self::new(ControllerConfig::default()).expect("default quant engine config is valid")
    }

    pub fn reset(&mut self) {
        self.hawkes.reset();
        self.vpin.reset();
        self.controller.reset();
    }

    /// Event-driven KV-cache control step.
    pub fn observe(&mut self, proj_energy: &[f32], seq_len: usize) -> RegimeDecision {
        self.controller.observe_and_query(proj_energy, seq_len)
    }

    /// Computes standalone Avellaneda–Stoikov quote using current engine volatility & intensity.
    pub fn quote_avellaneda_stoikov(
        &self,
        mid_price: f64,
        inventory_q: f64,
    ) -> AvellanedaStoikovQuote {
        crate::avellaneda_stoikov::compute_quote(
            mid_price,
            inventory_q,
            self.controller.ema_dev * self.controller.ema_dev,
            self.avellaneda_stoikov.gamma_risk,
            self.controller.last_kappa_t,
            self.avellaneda_stoikov.horizon_t,
        )
    }

    /// Computes standalone GLFT ergodic quotes using current engine volatility.
    pub fn quote_glft(&self, discrete_inventory_q: i64) -> GlftQuote {
        self.glft.ergodic_quotes(
            discrete_inventory_q,
            self.controller.ema_dev * self.controller.ema_dev,
        )
    }

    /// Deterministic replay over a recorded sequence of `(proj_energy, seq_len)` observations.
    pub fn replay(&mut self, trace: &[(Vec<f32>, usize)]) -> Vec<RegimeDecision> {
        self.reset();
        trace
            .iter()
            .map(|(feat, seq_len)| self.observe(feat, *seq_len))
            .collect()
    }

    /// Seed-controlled Monte Carlo stress simulation with periodic topic shifts.
    pub fn simulate(
        &mut self,
        seed: u64,
        steps: usize,
        dim: usize,
        shift_every: usize,
    ) -> QuantSimulationReport {
        self.reset();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut base_topic: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();

        let mut min_k = f64::INFINITY;
        let mut max_k = f64::NEG_INFINITY;
        let mut max_kappa = 0.0f64;
        let mut max_vpin = 0.0f64;
        let mut final_beta = 1.0;

        for step in 0..steps {
            if shift_every > 0 && step > 0 && step % shift_every == 0 {
                base_topic = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
            }
            let feat: Vec<f32> = base_topic
                .iter()
                .map(|&v| v + rng.gen_range(-0.02..0.02))
                .collect();
            let seq_len = 256 + step * 32;
            let dec = self.observe(&feat, seq_len);
            min_k = min_k.min(dec.keep_ratio_t);
            max_k = max_k.max(dec.keep_ratio_t);
            max_kappa = max_kappa.max(self.controller.last_kappa_t);
            max_vpin = max_vpin.max(self.controller.last_vpin);
            final_beta = dec.beta_t;
        }

        QuantSimulationReport {
            seed,
            steps,
            shift_events: self.controller.shift_events,
            min_keep_ratio: min_k,
            max_keep_ratio: max_k,
            max_kappa_t: max_kappa,
            max_vpin,
            final_beta_t: final_beta,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn deterministic_simulation_is_reproducible() {
        let mut e1 = StoikovQuantEngine::with_defaults();
        let mut e2 = StoikovQuantEngine::with_defaults();
        let r1 = e1.simulate(42, 120, 16, 30);
        let r2 = e2.simulate(42, 120, 16, 30);
        assert_eq!(r1.shift_events, r2.shift_events);
        assert!((r1.max_kappa_t - r2.max_kappa_t).abs() < 1e-12);
        assert!(r1.shift_events >= 2, "expected topic shifts to be detected");
    }

    proptest! {
        #[test]
        fn prop_controller_never_produces_nan_or_out_of_bounds_keep_ratio(
            seq_len in 1usize..65536,
            v0 in -1e4f32..1e4f32,
            v1 in -1e4f32..1e4f32,
            v2 in -1e4f32..1e4f32,
            v3 in -1e4f32..1e4f32,
        ) {
            let mut engine = StoikovQuantEngine::with_defaults();
            let d = engine.observe(&[v0, v1, v2, v3], seq_len);
            prop_assert!(d.beta_t.is_finite());
            prop_assert!(d.keep_ratio_t.is_finite());
            prop_assert!(d.keep_ratio_t > 0.0 && d.keep_ratio_t <= 1.0);
        }
    }
}
