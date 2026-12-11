//! Rust-Native Multi-Architecture Model Runtime (`stoikov-models`):
//! - Zero-mmap `O_NOFOLLOW` `pread` Safetensors streaming + INT8 row-wise & W4A16 quantization
//! - `FallbackQwen2ForCausalLM` + `FallbackQwen2Tokenizer` (deterministic offline GQA)
//! - `Qwen25Engine` (GQA + continuous batching + compressed prefix bank)
//! - `Eka1HybridEngine` (52-layer Mamba-2 + MLA + Latent-MoE + YaRN RoPE)
//! - `Inkling2MiniEngine` (24->48-pass Looped GQA + 6-layer Matryoshka draft shortcut)
//! - `DoubleBufferedLayerStreamer` (3-tier GPU / CPU-pinned / disk-streamed layer policy)

pub mod eka;
pub mod fallback;
pub mod inkling;
pub mod qwen;
pub mod safetensors_stream;
pub mod sampling;
pub mod streamer;

pub use eka::{Eka1HybridConfig, Eka1HybridEngine, Eka1Mamba2Block, Eka1YarnRoPE};
pub use fallback::{FallbackQwen2Config, FallbackQwen2ForCausalLM, FallbackQwen2Tokenizer};
pub use inkling::{Inkling2MiniConfig, Inkling2MiniEngine, DRAFT_LAYER_INDICES};
pub use qwen::{ActiveRequestSlot, Qwen25Config, Qwen25Engine};
pub use safetensors_stream::{
    dequant_w4a16, pack_w4a16, w4_gemv, Int8RowLinear, SafeTensorsReader, W4Linear,
};
pub use sampling::{sample_next_token, SamplingParams};
pub use streamer::{DoubleBufferedLayerStreamer, LayerPlacementTier};

use stoikov_cache::StoikovKVCache;
use stoikov_core::StoikovResult;

/// Unified Causal LM trait implemented by all StoikovKV model engines.
pub trait CausalLm: Send + Sync {
    fn model_id(&self) -> &str;
    fn model_type(&self) -> &str;
    fn num_layers(&self) -> usize;
    fn num_kv_heads(&self) -> usize;
    fn head_dim(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> usize;

    /// Runs a forward pass over `input_ids` with `StoikovKVCache`, returning logits of shape
    /// `[input_ids.len(), vocab_size]` (all-token logits for speculative verification)
    /// or `[1, vocab_size]` when `return_all_logits == false`.
    fn forward_with_cache(
        &self,
        input_ids: &[usize],
        cache: &mut StoikovKVCache,
        return_all_logits: bool,
    ) -> StoikovResult<Vec<f32>>;
}
