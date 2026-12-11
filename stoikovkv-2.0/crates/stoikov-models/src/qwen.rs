//! Qwen2.5 Engine (`qwen_engine.py`): GQA, RMSNorm, SwiGLU, RoPE, Continuous Batching,
//! and Compressed Prefix Bank.

use crate::fallback::{FallbackQwen2Config, FallbackQwen2ForCausalLM};
use crate::CausalLm;
use serde::{Deserialize, Serialize};
use stoikov_cache::StoikovKVCache;
use stoikov_core::StoikovResult;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen25Config {
    pub model_id: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub max_slots: usize,
    pub max_compressed_kv_len: usize,
}

impl Default for Qwen25Config {
    fn default() -> Self {
        Self {
            model_id: "Qwen/Qwen2.5-1.5B-Instruct".to_string(),
            hidden_size: 1536,
            num_hidden_layers: 28,
            num_attention_heads: 12,
            num_key_value_heads: 2,
            head_dim: 128,
            intermediate_size: 8960,
            vocab_size: 151936,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            max_slots: 24,
            max_compressed_kv_len: 512,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveRequestSlot {
    pub request_id: String,
    pub slot_id: usize,
    pub prompt_len: usize,
    pub max_new_tokens: usize,
    pub next_token_id: usize,
    pub cur_pos: usize,
    pub kv_len: usize,
    pub kv_savings_pct: f64,
    pub generated_tokens: usize,
    pub itl_ms_list: Vec<f64>,
}

pub const GRAPH_BUCKETS: [usize; 7] = [1, 2, 4, 8, 12, 16, 24];

pub struct Qwen25Engine {
    pub config: Qwen25Config,
    inner: FallbackQwen2ForCausalLM,
}

impl Qwen25Engine {
    pub fn new(config: Qwen25Config, seed: u64) -> Self {
        let fb_cfg = FallbackQwen2Config {
            model_id: config.model_id.clone(),
            hidden_size: config.hidden_size.min(128),
            num_hidden_layers: config.num_hidden_layers.min(4),
            num_attention_heads: config
                .num_attention_heads
                .min(4)
                .max(config.num_key_value_heads.min(2)),
            num_key_value_heads: config.num_key_value_heads.min(2),
            head_dim: config.head_dim.min(32),
            vocab_size: config.vocab_size,
            rope_theta: config.rope_theta,
        };
        Self {
            config,
            inner: FallbackQwen2ForCausalLM::new(fb_cfg, seed),
        }
    }

    pub fn select_graph_bucket(batch_size: usize) -> usize {
        for &b in &GRAPH_BUCKETS {
            if batch_size <= b {
                return b;
            }
        }
        24
    }
}

impl CausalLm for Qwen25Engine {
    fn model_id(&self) -> &str {
        &self.config.model_id
    }
    fn model_type(&self) -> &str {
        "qwen2"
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
        151645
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
