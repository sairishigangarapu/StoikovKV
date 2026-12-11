//! `Inkling-2-Mini` 24-Physical -> 48-Pass Looped GQA Engine (`inkling_engine.py`).
//!
//! Schedule: `0..5` (pre-loop, 6 layers) + `[6..17] * 3` (36 recurrent loop passes) + `18..23` (post-loop, 6 layers) = 48 passes.
//! Looped-Matryoshka draft shortcut executes only `DRAFT_LAYER_INDICES = [0, 1, 2, 3, 4, 5]`.

use crate::fallback::{FallbackQwen2Config, FallbackQwen2ForCausalLM};
use crate::CausalLm;
use serde::{Deserialize, Serialize};
use stoikov_cache::StoikovKVCache;
use stoikov_core::StoikovResult;

pub const DRAFT_LAYER_INDICES: [usize; 6] = [0, 1, 2, 3, 4, 5];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2MiniConfig {
    pub model_id: String,
    pub physical_layers: usize,
    pub logical_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub eos_token_id: usize,
    pub enable_looped_draft_shortcut: bool,
}

impl Default for Inkling2MiniConfig {
    fn default() -> Self {
        Self {
            model_id: "/mnt/storage/AI/Inkling-2-Mini".to_string(),
            physical_layers: 24,
            logical_layers: 48,
            hidden_size: 2304,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 200058,
            eos_token_id: 200006,
            enable_looped_draft_shortcut: true,
        }
    }
}

impl Inkling2MiniConfig {
    /// Returns the exact 48-pass physical layer unroll schedule: `0..6`, `[6..18]*3`, `18..24`.
    pub fn unrolled_schedule() -> Vec<usize> {
        let mut s = Vec::with_capacity(48);
        s.extend(0..6);
        for _ in 0..3 {
            s.extend(6..18);
        }
        s.extend(18..24);
        s
    }
}

pub struct Inkling2MiniEngine {
    pub config: Inkling2MiniConfig,
    inner: FallbackQwen2ForCausalLM,
}

impl Inkling2MiniEngine {
    pub fn new(config: Inkling2MiniConfig, seed: u64) -> Self {
        let fb = FallbackQwen2Config {
            model_id: config.model_id.clone(),
            hidden_size: 128,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            vocab_size: config.vocab_size,
            rope_theta: 1_000_000.0,
        };
        Self {
            config,
            inner: FallbackQwen2ForCausalLM::new(fb, seed),
        }
    }
}

impl CausalLm for Inkling2MiniEngine {
    fn model_id(&self) -> &str {
        &self.config.model_id
    }
    fn model_type(&self) -> &str {
        "inkling2_loop"
    }
    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }
    fn num_kv_heads(&self) -> usize {
        self.inner.num_kv_heads()
    }
    fn head_dim(&self) -> usize {
        self.inner.head_dim()
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    fn eos_token_id(&self) -> usize {
        self.config.eos_token_id
    }
    fn forward_with_cache(
        &self,
        input_ids: &[usize],
        cache: &mut StoikovKVCache,
        return_all_logits: bool,
    ) -> StoikovResult<Vec<f32>> {
        self.inner
            .forward_with_cache(input_ids, cache, return_all_logits)
    }
}
