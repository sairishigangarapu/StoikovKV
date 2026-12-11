//! # VPIN — Easley, López de Prado & O'Hara (2012): Order-Flow Toxicity
//!
//! Implements both:
//! 1. Classical volume-bucket VPIN: `sum(|V_b - V_s|) / (n * V) in [0, 1]`
//! 2. StoikovKV spherical vector-drift VPIN:
//!    - `d_t = (1 - alpha) * d_{t-1} + alpha * Delta u_t`
//!    - `v_t = (1 - alpha) * v_{t-1} + alpha * ||Delta u_t||_2`
//!    - `VPIN_t = min(1.0, ||d_t||_2 / max(v_t, 1e-6))`
//!
//! Retains the established VPIN toxicity threshold of `0.42`.

use crate::{QuantError, QuantResult};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VpinConfig {
    pub ema_alpha: f64,
    pub vpin_threshold: f64,
}

impl Default for VpinConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.15,
            vpin_threshold: 0.42,
        }
    }
}

impl VpinConfig {
    pub fn validate(&self) -> QuantResult<()> {
        if !self.ema_alpha.is_finite() || self.ema_alpha <= 0.0 || self.ema_alpha > 1.0 {
            return Err(QuantError::InvalidParameter(
                "VPIN ema_alpha must be in (0, 1]".into(),
            ));
        }
        if !self.vpin_threshold.is_finite()
            || self.vpin_threshold < 0.0
            || self.vpin_threshold > 1.0
        {
            return Err(QuantError::InvalidParameter(
                "VPIN threshold must be in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VpinReading {
    pub vpin: f64,
    pub signed_drift_norm: f64,
    pub unsigned_activity: f64,
    pub is_toxic: bool,
}

/// StoikovKV spherical vector-drift VPIN tracker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SphericalVpinTracker {
    pub config: VpinConfig,
    pub ema_signed_drift: Option<Vec<f32>>,
    pub ema_abs_step: f64,
    pub last_vpin: f64,
}

impl SphericalVpinTracker {
    pub fn new(config: VpinConfig) -> QuantResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            ema_signed_drift: None,
            ema_abs_step: 0.0,
            last_vpin: 0.0,
        })
    }

    pub fn reset(&mut self) {
        self.ema_signed_drift = None;
        self.ema_abs_step = 0.0;
        self.last_vpin = 0.0;
    }

    /// Updates signed EMA drift and unsigned step activity from `delta_vec` (`Delta u_t`).
    pub fn observe_delta(&mut self, delta_vec: &[f32]) -> VpinReading {
        let diff = l2_norm_f32(delta_vec) as f64;
        let alpha = self.config.ema_alpha;
        let one_minus_a = 1.0 - alpha;

        match &mut self.ema_signed_drift {
            Some(drift) if drift.len() == delta_vec.len() => {
                let a32 = alpha as f32;
                let oma32 = one_minus_a as f32;
                for (d, &dv) in drift.iter_mut().zip(delta_vec.iter()) {
                    *d = oma32 * *d + a32 * dv;
                }
                self.ema_abs_step = one_minus_a * self.ema_abs_step + alpha * diff;
            }
            _ => {
                self.ema_signed_drift = Some(delta_vec.to_vec());
                self.ema_abs_step = diff.max(1e-6);
            }
        }

        let signed_norm = l2_norm_f32(self.ema_signed_drift.as_deref().unwrap_or(&[])) as f64;
        let vpin = (signed_norm / self.ema_abs_step.max(1e-6)).min(1.0);
        self.last_vpin = vpin;
        VpinReading {
            vpin,
            signed_drift_norm: signed_norm,
            unsigned_activity: self.ema_abs_step,
            is_toxic: vpin >= self.config.vpin_threshold,
        }
    }
}

/// Classical volume-synchronized bucket VPIN (Easley, López de Prado & O'Hara, 2012).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassicalVpinBucket {
    pub num_buckets: usize,
    buckets: VecDeque<(f64, f64)>, // (buy_vol, sell_vol)
}

impl ClassicalVpinBucket {
    pub fn new(num_buckets: usize) -> Self {
        Self {
            num_buckets: num_buckets.max(1),
            buckets: VecDeque::with_capacity(num_buckets.max(1)),
        }
    }

    pub fn push_bucket(&mut self, buy_volume: f64, sell_volume: f64) -> f64 {
        let b = buy_volume.max(0.0);
        let s = sell_volume.max(0.0);
        if self.buckets.len() == self.num_buckets {
            self.buckets.pop_front();
        }
        self.buckets.push_back((b, s));
        self.vpin()
    }

    pub fn vpin(&self) -> f64 {
        let mut imbalance = 0.0;
        let mut total_vol = 0.0;
        for &(b, s) in &self.buckets {
            imbalance += (b - s).abs();
            total_vol += b + s;
        }
        if total_vol <= 1e-12 {
            0.0
        } else {
            (imbalance / total_vol).min(1.0)
        }
    }
}

#[inline]
pub(crate) fn l2_norm_f32(v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in v {
        sum += x * x;
    }
    sum.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_oscillatory_noise_and_detects_persistent_drift() {
        let mut osc = SphericalVpinTracker::new(VpinConfig::default()).unwrap();
        let mut reading = VpinReading {
            vpin: 0.0,
            signed_drift_norm: 0.0,
            unsigned_activity: 0.0,
            is_toxic: false,
        };
        for i in 0..40 {
            let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
            reading = osc.observe_delta(&[sign * 0.5, 0.0, 0.0, 0.0]);
        }
        assert!(
            reading.vpin < 0.25 && !reading.is_toxic,
            "oscillatory noise should yield low VPIN, got {}",
            reading.vpin
        );

        let mut drift = SphericalVpinTracker::new(VpinConfig::default()).unwrap();
        for _ in 0..10 {
            reading = drift.observe_delta(&[0.5, 0.0, 0.0, 0.0]);
        }
        assert!(
            reading.vpin > 0.99 && reading.is_toxic,
            "persistent drift should saturate VPIN -> 1.0, got {}",
            reading.vpin
        );
    }

    #[test]
    fn classical_vpin_buckets_work() {
        let mut cb = ClassicalVpinBucket::new(4);
        assert!((cb.push_bucket(50.0, 50.0) - 0.0).abs() < 1e-12);
        assert!((cb.push_bucket(100.0, 0.0) - 0.5).abs() < 1e-12);
    }
}
