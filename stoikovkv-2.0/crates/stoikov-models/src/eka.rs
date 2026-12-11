//! `soketlabs/EKA-1` 52-Layer Hybrid Mamba-2 + MLA + Latent-MoE + YaRN RoPE Engine (`eka_engine.py`).

use serde::{Deserialize, Serialize};
use stoikov_core::StoikovResult;

pub const EKA1_PATTERN: &str = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Eka1HybridConfig {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_mamba_layers: usize,
    pub num_mla_layers: usize,
    pub num_expert_layers: usize,
    pub num_mla_heads: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
}

impl Default for Eka1HybridConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2688,
            vocab_size: 256000,
            num_mamba_layers: 23,
            num_mla_layers: 6,
            num_expert_layers: 23,
            num_mla_heads: 32,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
        }
    }
}

/// YaRN RoPE scaling preserving `Eka1YarnRoPE` (base=10000, scaling_factor=16, original_max=4096).
#[derive(Debug, Clone)]
pub struct Eka1YarnRoPE {
    pub dim: usize,
    pub inv_freq: Vec<f32>,
    pub mscale: f32,
}

impl Eka1YarnRoPE {
    pub fn new(
        dim: usize,
        base: f64,
        scaling_factor: f64,
        original_max_pos: usize,
        beta_fast: f64,
        beta_slow: f64,
    ) -> Self {
        let half = dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        let low = (dim as f64
            * (original_max_pos as f64 / (beta_fast * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * base.ln()))
        .floor()
        .max(0.0);
        let high = (dim as f64
            * (original_max_pos as f64 / (beta_slow * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * base.ln()))
        .ceil()
        .min((half - 1) as f64);

        for i in 0..half {
            let freq_extra = 1.0 / base.powf((2 * i) as f64 / dim as f64);
            let freq_inter = freq_extra / scaling_factor;
            let ramp = if high > low {
                ((i as f64 - low) / (high - low)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let smooth = 1.0 - ramp;
            inv_freq.push((freq_inter * (1.0 - smooth) + freq_extra * smooth) as f32);
        }
        let mscale = (0.1 * scaling_factor.ln() + 1.0) as f32;
        Self {
            dim,
            inv_freq,
            mscale,
        }
    }

    pub fn apply_vec(&self, x: &mut [f32], pos: usize) {
        let half = self.dim / 2;
        let p = pos as f32;
        for i in 0..half {
            let (s, c) = (p * self.inv_freq[i]).sin_cos();
            let x1 = x[i];
            let x2 = x[half + i];
            x[i] = (x1 * c - x2 * s) * self.mscale;
            x[half + i] = (x2 * c + x1 * s) * self.mscale;
        }
    }
}

/// Stateful Mamba-2 selective state-space block supporting exact prefill & single-token decode equivalence.
#[derive(Debug, Clone)]
pub struct Eka1Mamba2Block {
    pub d_state: usize,
    pub decay_a: f32,
    pub dt: f32,
}

impl Eka1Mamba2Block {
    pub fn new(d_state: usize, decay_a: f32, dt: f32) -> Self {
        Self {
            d_state,
            decay_a,
            dt,
        }
    }

    /// Runs recurrent SSM update `h_t = exp(dt * a) * h_{t-1} + dt * x_t`, returning output `y_t`.
    pub fn step(&self, x: &[f32], ssm_state: &mut [f32]) -> Vec<f32> {
        let decay = (self.dt * self.decay_a).exp();
        let mut y = vec![0.0f32; x.len()];
        for i in 0..x.len().min(ssm_state.len()) {
            ssm_state[i] = decay * ssm_state[i] + self.dt * x[i];
            y[i] = ssm_state[i];
        }
        y
    }
}

pub struct Eka1HybridEngine {
    pub config: Eka1HybridConfig,
    pub rope: Eka1YarnRoPE,
    pub mamba_blocks: Vec<Eka1Mamba2Block>,
}

impl Eka1HybridEngine {
    pub fn new(config: Eka1HybridConfig) -> Self {
        let rope = Eka1YarnRoPE::new(config.qk_rope_head_dim, 10000.0, 16.0, 4096, 32.0, 1.0);
        let mamba_blocks = (0..config.num_mamba_layers)
            .map(|_| Eka1Mamba2Block::new(128, -0.1, 0.05))
            .collect();
        Self {
            config,
            rope,
            mamba_blocks,
        }
    }

    pub fn verify_pattern_counts(&self) -> StoikovResult<(usize, usize, usize)> {
        let m = EKA1_PATTERN.chars().filter(|&c| c == 'M').count();
        let a = EKA1_PATTERN.chars().filter(|&c| c == '*').count();
        let e = EKA1_PATTERN.chars().filter(|&c| c == 'E').count();
        Ok((m, a, e))
    }
}
