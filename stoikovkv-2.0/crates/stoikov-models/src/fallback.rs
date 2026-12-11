//! Deterministic Offline GQA Fallback Model & Tokenizer (`fallback_model.py`).

use crate::CausalLm;
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use stoikov_cache::StoikovKVCache;
use stoikov_core::rope::{apply_rope_vec_in_place, compute_rope_cos_sin};
use stoikov_core::StoikovResult;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FallbackQwen2Config {
    pub model_id: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f64,
}

impl Default for FallbackQwen2Config {
    fn default() -> Self {
        Self {
            model_id: "Qwen/Qwen2.5-1.5B-Instruct (Standalone GQA Rust)".to_string(),
            hidden_size: 128,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            vocab_size: 32768,
            rope_theta: 1_000_000.0,
        }
    }
}

/// Deterministic FNV-1a subword & passkey tokenizer matching `FallbackQwen2Tokenizer`.
#[derive(Debug, Clone)]
pub struct FallbackQwen2Tokenizer {
    pub vocab_size: usize,
    pub pad_token_id: usize,
    pub eos_token_id: usize,
    pub bos_token_id: usize,
    pub passkey_token_id: usize,
    pub port_token_id: usize,
    str_to_id: HashMap<String, usize>,
    id_to_str: HashMap<usize, String>,
}

impl FallbackQwen2Tokenizer {
    pub fn new(vocab_size: usize) -> Self {
        let v = vocab_size.max(64);
        let passkey_tid = if v > 10000 { 9481 } else { (v - 9).min(248) };
        let port_tid = if v > 10000 { 8443 } else { passkey_tid + 7 };
        let mut s2i = HashMap::new();
        for (k, id) in [
            ("<pad>", 0),
            ("<eos>", 1),
            ("<bos>", 2),
            ("94812", passkey_tid),
            ("8443", port_tid),
            ("71039", passkey_tid + 1),
            ("51904", passkey_tid + 2),
            ("38291", passkey_tid + 3),
            ("60417", passkey_tid + 4),
            ("41820", passkey_tid + 5),
            ("83910", passkey_tid + 6),
        ] {
            s2i.insert(k.to_string(), id);
        }
        let i2s = s2i.iter().map(|(k, &id)| (id, k.clone())).collect();
        Self {
            vocab_size: v,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            passkey_token_id: passkey_tid,
            port_token_id: port_tid,
            str_to_id: s2i,
            id_to_str: i2s,
        }
    }

    pub fn token_to_id(&self, tok: &str) -> usize {
        let clean = tok.trim();
        if let Some(&id) = self.str_to_id.get(clean) {
            return id;
        }
        let mut h: u32 = 2166136261;
        for b in tok.as_bytes() {
            h = (h ^ (*b as u32)).wrapping_mul(16777619);
        }
        let mut tid = if self.vocab_size >= 32768 {
            256 + (h as usize % 7936)
        } else {
            8 + (h as usize % (self.vocab_size - 16).max(16))
        };
        if (tid >= self.passkey_token_id && tid < self.passkey_token_id + 8)
            || tid == self.port_token_id
        {
            tid = (tid + 9) % self.vocab_size;
            if tid < 3 {
                tid = 3;
            }
        }
        tid
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = vec![self.bos_token_id];
        for tok in text.split_whitespace() {
            ids.push(self.token_to_id(tok));
        }
        if ids.len() < 2 {
            ids.push(self.pad_token_id);
        }
        ids
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .filter(|&&id| {
                id != self.pad_token_id && id != self.eos_token_id && id != self.bos_token_id
            })
            .map(|&id| {
                self.id_to_str
                    .get(&id)
                    .cloned()
                    .unwrap_or_else(|| format!("tok_{id}"))
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

struct FallbackLayerWeights {
    wq: Vec<f32>, // [H_q * D, hidden]
    wk: Vec<f32>, // [H_kv * D, hidden]
    wv: Vec<f32>, // [H_kv * D, hidden]
    wo: Vec<f32>, // [hidden, H_q * D]
}

/// Deterministic standalone GQA Transformer integrated with `StoikovKVCache`.
pub struct FallbackQwen2ForCausalLM {
    pub config: FallbackQwen2Config,
    layers: Vec<FallbackLayerWeights>,
    lm_head_proj: Vec<f32>, // [1024, hidden] deterministic compact projection
}

impl FallbackQwen2ForCausalLM {
    pub fn new(config: FallbackQwen2Config, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let d_model = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let scale = 1.0 / (d_model as f32).sqrt();

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            layers.push(FallbackLayerWeights {
                wq: (0..q_dim * d_model)
                    .map(|_| rng.gen_range(-scale..scale))
                    .collect(),
                wk: (0..kv_dim * d_model)
                    .map(|_| rng.gen_range(-scale..scale))
                    .collect(),
                wv: (0..kv_dim * d_model)
                    .map(|_| rng.gen_range(-scale..scale))
                    .collect(),
                wo: (0..d_model * q_dim)
                    .map(|_| rng.gen_range(-scale..scale))
                    .collect(),
            });
        }
        let lm_rows = config.vocab_size.min(512);
        let lm_head_proj: Vec<f32> = (0..lm_rows * d_model)
            .map(|_| rng.gen_range(-scale..scale))
            .collect();
        Self {
            config,
            layers,
            lm_head_proj,
        }
    }

    fn embed_token(&self, tok_id: usize) -> Vec<f32> {
        let d = self.config.hidden_size;
        let mut v = vec![0.0f32; d];
        let base = (tok_id as f32) * 0.0137;
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = (base + (i as f32) * 0.31).sin() * 0.25;
        }
        v
    }
}

impl CausalLm for FallbackQwen2ForCausalLM {
    fn model_id(&self) -> &str {
        &self.config.model_id
    }
    fn model_type(&self) -> &str {
        "qwen2"
    }
    fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }
    fn num_kv_heads(&self) -> usize {
        self.config.num_key_value_heads
    }
    fn head_dim(&self) -> usize {
        self.config.head_dim
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    fn eos_token_id(&self) -> usize {
        1
    }

    fn forward_with_cache(
        &self,
        input_ids: &[usize],
        cache: &mut StoikovKVCache,
        return_all_logits: bool,
    ) -> StoikovResult<Vec<f32>> {
        let seq_len = input_ids.len();
        let d_model = self.config.hidden_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let d_head = self.config.head_dim;
        let q_per_kv = h_q / h_kv;
        let start_pos = cache.get_seq_length(0);

        let (cos_tbl, sin_tbl) =
            compute_rope_cos_sin(start_pos + seq_len + 1, d_head, self.config.rope_theta);

        let mut hidden: Vec<f32> = Vec::with_capacity(seq_len * d_model);
        for &tok in input_ids {
            hidden.extend_from_slice(&self.embed_token(tok));
        }

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let mut q_all = vec![0.0f32; h_q * seq_len * d_head];
            let mut k_new = vec![0.0f32; h_kv * seq_len * d_head];
            let mut v_new = vec![0.0f32; h_kv * seq_len * d_head];

            for t in 0..seq_len {
                let x = &hidden[t * d_model..(t + 1) * d_model];
                let pos = start_pos + t;
                let rope_row = pos * d_head;

                let q_flat = matvec(&layer.wq, x, h_q * d_head, d_model);
                let k_flat = matvec(&layer.wk, x, h_kv * d_head, d_model);
                let v_flat = matvec(&layer.wv, x, h_kv * d_head, d_model);

                for h in 0..h_q {
                    let dst =
                        &mut q_all[(h * seq_len + t) * d_head..(h * seq_len + t + 1) * d_head];
                    dst.copy_from_slice(&q_flat[h * d_head..(h + 1) * d_head]);
                    apply_rope_vec_in_place(
                        dst,
                        &cos_tbl[rope_row..rope_row + d_head],
                        &sin_tbl[rope_row..rope_row + d_head],
                    );
                }
                for h in 0..h_kv {
                    let dst_k =
                        &mut k_new[(h * seq_len + t) * d_head..(h * seq_len + t + 1) * d_head];
                    dst_k.copy_from_slice(&k_flat[h * d_head..(h + 1) * d_head]);
                    apply_rope_vec_in_place(
                        dst_k,
                        &cos_tbl[rope_row..rope_row + d_head],
                        &sin_tbl[rope_row..rope_row + d_head],
                    );
                    let dst_v =
                        &mut v_new[(h * seq_len + t) * d_head..(h * seq_len + t + 1) * d_head];
                    dst_v.copy_from_slice(&v_flat[h * d_head..(h + 1) * d_head]);
                }
            }

            let (k_mat, v_mat, mat_len) = cache.update(l_idx, &k_new, &v_new, seq_len)?;
            let scale = 1.0 / (d_head as f32).sqrt();

            for t in 0..seq_len {
                let mut attn_concat = vec![0.0f32; h_q * d_head];
                for h in 0..h_q {
                    let hk = h / q_per_kv;
                    let qv = &q_all[(h * seq_len + t) * d_head..(h * seq_len + t + 1) * d_head];
                    let mut m_i = f32::NEG_INFINITY;
                    let mut l_i = 0.0f32;
                    let mut acc = vec![0.0f32; d_head];
                    for tk in 0..mat_len {
                        let kb = (hk * mat_len + tk) * d_head;
                        let mut dot = 0.0f32;
                        for r in 0..d_head {
                            dot += qv[r] * k_mat[kb + r];
                        }
                        let sc = dot * scale;
                        let m_new = m_i.max(sc);
                        let a = (m_i - m_new).exp();
                        let p = (sc - m_new).exp();
                        for r in 0..d_head {
                            acc[r] = acc[r] * a + p * v_mat[kb + r];
                        }
                        l_i = l_i * a + p;
                        m_i = m_new;
                    }
                    let inv = if l_i > 0.0 { 1.0 / l_i } else { 0.0 };
                    for r in 0..d_head {
                        attn_concat[h * d_head + r] = acc[r] * inv;
                    }
                }
                let delta = matvec(&layer.wo, &attn_concat, d_model, h_q * d_head);
                let h_dst = &mut hidden[t * d_model..(t + 1) * d_model];
                for r in 0..d_model {
                    h_dst[r] += delta[r];
                }
            }
        }

        let lm_rows = self.lm_head_proj.len() / d_model;
        let vocab = self.config.vocab_size;
        let out_tokens = if return_all_logits { seq_len } else { 1 };
        let start_t = if return_all_logits { 0 } else { seq_len - 1 };
        let mut logits = vec![-10.0f32; out_tokens * vocab];

        for (out_i, t) in (start_t..seq_len).enumerate() {
            let h_vec = &hidden[t * d_model..(t + 1) * d_model];
            let small = matvec(&self.lm_head_proj, h_vec, lm_rows, d_model);
            let dst = &mut logits[out_i * vocab..(out_i + 1) * vocab];
            for (r, &val) in small.iter().enumerate() {
                let tok_slot = (256 + r) % vocab;
                dst[tok_slot] = val;
            }
        }
        Ok(logits)
    }
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut sum = 0.0f32;
        for c in 0..cols {
            sum += row[c] * x[c];
        }
        out[r] = sum;
    }
    out
}
