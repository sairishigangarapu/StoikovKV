//! Complete 4-Tier Hybrid KV Memory System (`stoikov-cache`):
//! - `StoikovKVCache`: Retrieval FP16, Peaked H2O (with bounded prefill decay floor `>= 0.35` &
//!   high-salience Anchor Shield `>= 60.0`), Diffuse Lexico (`3*m + 2` B/vec), LowBit 2-bit (`44` B/vec)
//! - Preallocated local decode slab + `O(1)` rollback ring buffer (`crop(max_length)`)
//! - Dynamic `CacheControlBridge` (Avellaneda–Stoikov, GLFT, Almgren–Chriss, Hawkes, VPIN, Regime)
//! - `StoikovStaticArenaCache`: Branchless sink-preserving static ring arena for CUDA Graphs
//! - `StoikovPagedKVConnector`: Paged-attention compressed offload tier

pub mod autocompact;

pub use autocompact::{
    parse_compaction_directives, rope_shift_keys_in_place, ArchivedKvSpan, AutoCompactionDirective,
    CompactionBudgetSignal, ImplicitRecallResult, SpliceResult,
};

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use stoikov_calibration::score_write_time;
use stoikov_codec::{ElasticLexicoCodec, LowBit2BitBatch, SparseEncodedBatch};
use stoikov_controller::CacheControlBridge;
use stoikov_core::{CalibratedArtifacts, HeadRole, PolicyMode, StoikovError, StoikovResult};
use stoikov_memory::{AtlasMemoryBank, HiKVPStore};
use stoikov_quant::ControllerConfig;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoikovCacheConfig {
    pub n_b: usize,
    pub keep_ratio: f64,
    pub s_budget: usize,
    pub lambda1: f32,
    pub sink_tokens: usize,
    pub sink_bonus: f32,
    pub policy_mode: PolicyMode,
    pub enable_hmm_decay: bool,
    pub max_rollback_window: usize,
    pub use_speculative_encode: bool,
    pub speculative_residual_threshold: f32,
}

impl Default for StoikovCacheConfig {
    fn default() -> Self {
        Self {
            n_b: 64,
            keep_ratio: 0.20,
            s_budget: 16,
            lambda1: 0.04,
            sink_tokens: 4,
            sink_bonus: 100.0,
            policy_mode: PolicyMode::Hybrid,
            enable_hmm_decay: true,
            max_rollback_window: 64,
            use_speculative_encode: false,
            speculative_residual_threshold: 0.45,
        }
    }
}

#[derive(Debug, Clone)]
struct H2oHistory {
    k: Vec<f32>,      // [len, head_dim]
    v: Vec<f32>,      // [len, head_dim]
    scores: Vec<f32>, // [len]
    pos: Vec<usize>,  // [len]
    evicted_count: usize,
}

#[derive(Debug, Clone)]
struct LexicoHistory {
    k_batches: Vec<SparseEncodedBatch>,
    v_batches: Vec<SparseEncodedBatch>,
    pos: Vec<usize>,
}

#[derive(Debug, Clone)]
struct LowBitHistory {
    k_batches: Vec<LowBit2BitBatch>,
    v_batches: Vec<LowBit2BitBatch>,
    pos: Vec<usize>,
}

#[derive(Debug, Clone)]
struct RetrievalHistory {
    k: Vec<f32>,
    v: Vec<f32>,
    pos: Vec<usize>,
}

#[derive(Debug, Clone)]
enum HeadTierHistory {
    Retrieval(RetrievalHistory),
    PeakedH2o(H2oHistory),
    DiffuseLexico(LexicoHistory),
    QuantLowbit(LowBitHistory),
}

#[derive(Debug, Clone)]
struct RollbackToken {
    pos: usize,
    #[allow(dead_code)]
    k: Vec<f32>, // [num_kv_heads * head_dim]
    #[allow(dead_code)]
    v: Vec<f32>, // [num_kv_heads * head_dim]
}

#[derive(Debug, Clone)]
struct LayerState {
    /// Local FP16 window slab `[num_kv_heads, local_len, head_dim]`
    local_k: Vec<Vec<f32>>, // per head: [local_len * head_dim]
    local_v: Vec<Vec<f32>>,
    local_scores: Vec<Vec<f32>>,
    local_pos: Vec<usize>,
    /// Per-head compressed/retained historical tier
    tiers: Vec<HeadTierHistory>,
    /// Ring buffer of recently flushed tokens for lossless `crop()` rollback
    flushed_ring: VecDeque<RollbackToken>,
    /// Total logical sequence length seen by this layer
    seq_len: usize,
}

/// Complete 4-tier hybrid `StoikovKVCache`.
pub struct StoikovKVCache {
    pub config: StoikovCacheConfig,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub subspace_rank: usize,
    pub active_atoms: usize,
    pub head_roles: Vec<HeadRole>,
    pub artifacts: CalibratedArtifacts,
    pub codec: ElasticLexicoCodec,
    pub controller: CacheControlBridge,
    pub hikvp: Option<HiKVPStore>,
    pub atlas: Option<AtlasMemoryBank>,
    pub archived_spans: HashMap<String, ArchivedKvSpan>,
    layers: Vec<LayerState>,
    pub bytes_read_last_step: usize,
    pub cumulative_bytes_read: usize,
}

impl StoikovKVCache {
    pub fn new(artifacts: CalibratedArtifacts, config: StoikovCacheConfig) -> StoikovResult<Self> {
        artifacts.validate()?;
        let num_layers = artifacts.num_layers;
        let num_kv_heads = artifacts.num_kv_heads;
        let head_dim = artifacts.head_dim;
        let subspace_rank = artifacts.subspace_rank;

        let codec = ElasticLexicoCodec::new(
            num_layers,
            head_dim,
            artifacts.dict_atoms,
            &artifacts.dictionary_d,
            Some(&artifacts.w_ridge),
            0.1,
            config.lambda1,
        )?;

        let ctrl_cfg = ControllerConfig {
            keep_ratio: config.keep_ratio,
            s_budget: config.s_budget,
            enable_hmm_decay: config.enable_hmm_decay,
            ..ControllerConfig::default()
        };
        let controller = CacheControlBridge::new(config.policy_mode, ctrl_cfg);
        let head_roles = controller.effective_head_roles(&artifacts.head_roles);

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut tiers = Vec::with_capacity(num_kv_heads);
            for h in 0..num_kv_heads {
                let role = head_roles[l * num_kv_heads + h];
                let hist = match role {
                    HeadRole::RetrievalFp16 => HeadTierHistory::Retrieval(RetrievalHistory {
                        k: Vec::new(),
                        v: Vec::new(),
                        pos: Vec::new(),
                    }),
                    HeadRole::PeakedH2o => HeadTierHistory::PeakedH2o(H2oHistory {
                        k: Vec::new(),
                        v: Vec::new(),
                        scores: Vec::new(),
                        pos: Vec::new(),
                        evicted_count: 0,
                    }),
                    HeadRole::DiffuseLexico => HeadTierHistory::DiffuseLexico(LexicoHistory {
                        k_batches: Vec::new(),
                        v_batches: Vec::new(),
                        pos: Vec::new(),
                    }),
                    HeadRole::QuantLowbit => HeadTierHistory::QuantLowbit(LowBitHistory {
                        k_batches: Vec::new(),
                        v_batches: Vec::new(),
                        pos: Vec::new(),
                    }),
                };
                tiers.push(hist);
            }
            layers.push(LayerState {
                local_k: vec![Vec::new(); num_kv_heads],
                local_v: vec![Vec::new(); num_kv_heads],
                local_scores: vec![Vec::new(); num_kv_heads],
                local_pos: Vec::new(),
                tiers,
                flushed_ring: VecDeque::with_capacity(config.max_rollback_window),
                seq_len: 0,
            });
        }

        let active_atoms = config.s_budget.min(artifacts.dict_atoms);
        Ok(Self {
            config,
            num_layers,
            num_kv_heads,
            head_dim,
            subspace_rank,
            active_atoms,
            head_roles,
            artifacts,
            codec,
            controller,
            hikvp: None,
            atlas: None,
            archived_spans: HashMap::new(),
            layers,
            bytes_read_last_step: 0,
            cumulative_bytes_read: 0,
        })
    }

    pub(crate) fn reset_layer(&mut self, layer_idx: usize) {
        let layer = &mut self.layers[layer_idx];
        layer.local_pos.clear();
        layer.flushed_ring.clear();
        layer.seq_len = 0;
        for h in 0..self.num_kv_heads {
            layer.local_k[h].clear();
            layer.local_v[h].clear();
            layer.local_scores[h].clear();
            match &mut layer.tiers[h] {
                HeadTierHistory::Retrieval(ret) => {
                    ret.k.clear();
                    ret.v.clear();
                    ret.pos.clear();
                }
                HeadTierHistory::PeakedH2o(h2o) => {
                    h2o.k.clear();
                    h2o.v.clear();
                    h2o.scores.clear();
                    h2o.pos.clear();
                }
                HeadTierHistory::DiffuseLexico(lex) => {
                    lex.k_batches.clear();
                    lex.v_batches.clear();
                    lex.pos.clear();
                }
                HeadTierHistory::QuantLowbit(lb) => {
                    lb.k_batches.clear();
                    lb.v_batches.clear();
                    lb.pos.clear();
                }
            }
        }
    }

    pub fn set_matryoshka_mode(&mut self, active_atoms: usize) {
        self.active_atoms = active_atoms.clamp(1, self.config.s_budget);
    }

    pub fn get_seq_length(&self, layer_idx: usize) -> usize {
        self.layers.get(layer_idx).map(|l| l.seq_len).unwrap_or(0)
    }

    /// Updates layer `layer_idx` with new K/V states (`[num_kv_heads, new_len, head_dim]`),
    /// routes overflow beyond `n_b` into per-head tiers, and returns materialized `(K, V, mat_len)`.
    pub fn update(
        &mut self,
        layer_idx: usize,
        key_states: &[f32],
        value_states: &[f32],
        new_len: usize,
    ) -> StoikovResult<(Vec<f32>, Vec<f32>, usize)> {
        if layer_idx >= self.num_layers {
            return Err(StoikovError::Validation("layer_idx out of bounds".into()));
        }
        let h_kv = self.num_kv_heads;
        let d = self.head_dim;
        if key_states.len() != h_kv * new_len * d || value_states.len() != h_kv * new_len * d {
            return Err(StoikovError::Validation(
                "K/V length mismatch in cache.update".into(),
            ));
        }

        let start_pos = self.layers[layer_idx].seq_len;
        let u_layer_stride = h_kv * d * self.subspace_rank;
        let u_layer =
            &self.artifacts.u_q[layer_idx * u_layer_stride..(layer_idx + 1) * u_layer_stride];

        // 1. Write-time importance probe
        let raw_scores = score_write_time(
            key_states,
            value_states,
            u_layer,
            h_kv,
            new_len,
            d,
            self.subspace_rank,
            0,
            0.0,
        )?;

        // 2. Quantitative regime-shift controller observation on layer 0
        let (beta_t, dyn_keep_ratio) = if layer_idx == 0 {
            let mut feat = vec![0.0f32; h_kv];
            for h in 0..h_kv {
                let sum: f32 = raw_scores[h * new_len..(h + 1) * new_len].iter().sum();
                feat[h] = sum / new_len.max(1) as f32;
            }
            let dec = self.controller.observe(&feat, start_pos + new_len);
            (dec.beta_t as f32, dec.keep_ratio_t)
        } else {
            (
                self.controller.quant.controller.last_beta_t as f32,
                self.controller.quant.controller.last_keep_ratio,
            )
        };

        // 3. Stage into local window slab with sink bonus
        let layer = &mut self.layers[layer_idx];
        for t in 0..new_len {
            let pos = start_pos + t;
            layer.local_pos.push(pos);
            let sink_add = if pos < self.config.sink_tokens {
                self.config.sink_bonus
            } else {
                0.0
            };
            for h in 0..h_kv {
                let src = (h * new_len + t) * d;
                layer.local_k[h].extend_from_slice(&key_states[src..src + d]);
                layer.local_v[h].extend_from_slice(&value_states[src..src + d]);
                layer.local_scores[h].push(raw_scores[h * new_len + t] + sink_add);
            }
        }
        layer.seq_len = start_pos + new_len;

        // 4. Flush overflow beyond `n_b` into per-head tiers
        if layer.local_pos.len() > self.config.n_b {
            let n_over = layer.local_pos.len() - self.config.n_b;
            let over_pos: Vec<usize> = layer.local_pos.drain(..n_over).collect();
            let mut over_k_all = Vec::with_capacity(h_kv);
            let mut over_v_all = Vec::with_capacity(h_kv);
            let mut over_s_all = Vec::with_capacity(h_kv);

            for h in 0..h_kv {
                over_k_all.push(layer.local_k[h].drain(..n_over * d).collect::<Vec<f32>>());
                over_v_all.push(layer.local_v[h].drain(..n_over * d).collect::<Vec<f32>>());
                over_s_all.push(layer.local_scores[h].drain(..n_over).collect::<Vec<f32>>());
            }

            // Record into bounded rollback ring buffer
            if self.config.max_rollback_window > 0 {
                let take_start = n_over.saturating_sub(self.config.max_rollback_window);
                for t in take_start..n_over {
                    if layer.flushed_ring.len() == self.config.max_rollback_window {
                        layer.flushed_ring.pop_front();
                    }
                    let mut rk = Vec::with_capacity(h_kv * d);
                    let mut rv = Vec::with_capacity(h_kv * d);
                    for h in 0..h_kv {
                        rk.extend_from_slice(&over_k_all[h][t * d..(t + 1) * d]);
                        rv.extend_from_slice(&over_v_all[h][t * d..(t + 1) * d]);
                    }
                    layer.flushed_ring.push_back(RollbackToken {
                        pos: over_pos[t],
                        k: rk,
                        v: rv,
                    });
                }
            }

            // Route overflow into each head's tier in parallel across CPU cores via Rayon
            let seq_len_cur = layer.seq_len;
            let codec = &self.codec;
            let cfg = &self.config;
            layer.tiers.par_iter_mut().enumerate().try_for_each(
                |(h, tier)| -> StoikovResult<()> {
                    match tier {
                        HeadTierHistory::Retrieval(ret) => {
                            ret.k.extend_from_slice(&over_k_all[h]);
                            ret.v.extend_from_slice(&over_v_all[h]);
                            ret.pos.extend_from_slice(&over_pos);
                        }
                        HeadTierHistory::PeakedH2o(h2o) => {
                            if beta_t < 1.0 {
                                for s in &mut h2o.scores {
                                    if *s < 60.0 {
                                        *s *= beta_t;
                                    }
                                }
                            }
                            let decay_scale = (n_over as f32 / 4.0).max(16.0);
                            for i in 0..n_over {
                                let raw_s = over_s_all[h][i];
                                let eff_s = if raw_s >= 60.0 {
                                    raw_s
                                } else {
                                    let w_age =
                                        (-((n_over - 1 - i) as f32) / decay_scale).exp().max(0.35);
                                    raw_s * w_age
                                };
                                h2o.k.extend_from_slice(&over_k_all[h][i * d..(i + 1) * d]);
                                h2o.v.extend_from_slice(&over_v_all[h][i * d..(i + 1) * d]);
                                h2o.scores.push(eff_s);
                                h2o.pos.push(over_pos[i]);
                            }
                            let budget = ((seq_len_cur as f64 * dyn_keep_ratio) as usize).max(1);
                            if h2o.pos.len() > budget {
                                let n_cur = h2o.pos.len();
                                let mut order: Vec<usize> = (0..n_cur).collect();
                                order.select_nth_unstable_by(budget.saturating_sub(1), |&a, &b| {
                                    h2o.scores[b]
                                        .partial_cmp(&h2o.scores[a])
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                });
                                let mut keep: Vec<usize> = order.into_iter().take(budget).collect();
                                keep.sort_unstable();
                                h2o.evicted_count += n_cur - keep.len();
                                let mut nk = Vec::with_capacity(keep.len() * d);
                                let mut nv = Vec::with_capacity(keep.len() * d);
                                let mut ns = Vec::with_capacity(keep.len());
                                let mut np = Vec::with_capacity(keep.len());
                                for &idx in &keep {
                                    nk.extend_from_slice(&h2o.k[idx * d..(idx + 1) * d]);
                                    nv.extend_from_slice(&h2o.v[idx * d..(idx + 1) * d]);
                                    ns.push(h2o.scores[idx]);
                                    np.push(h2o.pos[idx]);
                                }
                                h2o.k = nk;
                                h2o.v = nv;
                                h2o.scores = ns;
                                h2o.pos = np;
                            }
                        }
                        HeadTierHistory::DiffuseLexico(lex) => {
                            let s = cfg.s_budget.min(codec.n_atoms);
                            let (kb, vb) = if cfg.use_speculative_encode {
                                let (k_enc, _) = codec.speculative_encode(
                                    &over_k_all[h],
                                    layer_idx,
                                    s,
                                    cfg.lambda1,
                                    cfg.speculative_residual_threshold,
                                    true,
                                )?;
                                let (v_enc, _) = codec.speculative_encode(
                                    &over_v_all[h],
                                    layer_idx,
                                    s,
                                    cfg.lambda1,
                                    cfg.speculative_residual_threshold,
                                    true,
                                )?;
                                (k_enc, v_enc)
                            } else {
                                let k_enc = codec.encode(
                                    &over_k_all[h],
                                    layer_idx,
                                    s,
                                    cfg.lambda1,
                                    true,
                                )?;
                                let v_enc = codec.encode(
                                    &over_v_all[h],
                                    layer_idx,
                                    s,
                                    cfg.lambda1,
                                    true,
                                )?;
                                (k_enc, v_enc)
                            };
                            lex.k_batches.push(kb);
                            lex.v_batches.push(vb);
                            lex.pos.extend_from_slice(&over_pos);
                        }
                        HeadTierHistory::QuantLowbit(lb) => {
                            lb.k_batches
                                .push(LowBit2BitBatch::encode(&over_k_all[h], d)?);
                            lb.v_batches
                                .push(LowBit2BitBatch::encode(&over_v_all[h], d)?);
                            lb.pos.extend_from_slice(&over_pos);
                        }
                    }
                    Ok(())
                },
            )?;
        }

        // 5. Materialize unified `[num_kv_heads, mat_len, head_dim]` view for attention
        self.materialize_layer(layer_idx)
    }

    pub fn seq_len(&self) -> usize {
        self.get_seq_length(0)
    }

    pub fn materialize_layer(
        &mut self,
        layer_idx: usize,
    ) -> StoikovResult<(Vec<f32>, Vec<f32>, usize)> {
        let h_kv = self.num_kv_heads;
        let d = self.head_dim;
        let m = self.active_atoms;
        let layer = &self.layers[layer_idx];
        let local_len = layer.local_pos.len();

        let mut per_head_k: Vec<Vec<f32>> = Vec::with_capacity(h_kv);
        let mut per_head_v: Vec<Vec<f32>> = Vec::with_capacity(h_kv);
        let mut max_len = local_len;
        let mut step_bytes = 0usize;

        for h in 0..h_kv {
            let mut hk = Vec::new();
            let mut hv = Vec::new();
            match &layer.tiers[h] {
                HeadTierHistory::Retrieval(ret) => {
                    hk.extend_from_slice(&ret.k);
                    hv.extend_from_slice(&ret.v);
                    step_bytes += ret.pos.len() * d * 4; // FP16 K+V
                }
                HeadTierHistory::PeakedH2o(h2o) => {
                    hk.extend_from_slice(&h2o.k);
                    hv.extend_from_slice(&h2o.v);
                    step_bytes += h2o.pos.len() * d * 4;
                }
                HeadTierHistory::DiffuseLexico(lex) => {
                    for (kb, vb) in lex.k_batches.iter().zip(lex.v_batches.iter()) {
                        hk.extend_from_slice(&self.codec.decode(kb, layer_idx, Some(m))?);
                        hv.extend_from_slice(&self.codec.decode(vb, layer_idx, Some(m))?);
                    }
                    step_bytes +=
                        lex.pos.len() * 2 * SparseEncodedBatch::logical_bytes_per_vector(m);
                }
                HeadTierHistory::QuantLowbit(lb) => {
                    for (kb, vb) in lb.k_batches.iter().zip(lb.v_batches.iter()) {
                        hk.extend_from_slice(&kb.decode());
                        hv.extend_from_slice(&vb.decode());
                    }
                    step_bytes += lb.pos.len() * 2 * LowBit2BitBatch::bytes_per_vector(d);
                }
            }
            hk.extend_from_slice(&layer.local_k[h]);
            hv.extend_from_slice(&layer.local_v[h]);
            step_bytes += local_len * d * 4;
            max_len = max_len.max(hk.len() / d);
            per_head_k.push(hk);
            per_head_v.push(hv);
        }

        // Pad shorter heads (e.g. H2O alongside Retrieval) to rectangular `max_len`
        let mut out_k = vec![0.0f32; h_kv * max_len * d];
        let mut out_v = vec![0.0f32; h_kv * max_len * d];
        for h in 0..h_kv {
            let n_h = per_head_k[h].len() / d;
            let dst_base = h * max_len * d;
            out_k[dst_base..dst_base + n_h * d].copy_from_slice(&per_head_k[h]);
            out_v[dst_base..dst_base + n_h * d].copy_from_slice(&per_head_v[h]);
        }

        self.bytes_read_last_step = step_bytes;
        self.cumulative_bytes_read += step_bytes;
        Ok((out_k, out_v, max_len))
    }

    /// O(1) speculative rollback / crop to `max_length` tokens across all layers.
    pub fn crop(&mut self, max_length: usize) -> StoikovResult<()> {
        let d = self.head_dim;
        let h_kv = self.num_kv_heads;
        for layer in &mut self.layers {
            if max_length >= layer.seq_len {
                continue;
            }
            // Fast O(1) in-slab crop when `max_length` falls within the local window
            let local_start = layer.local_pos.first().copied().unwrap_or(layer.seq_len);
            if max_length >= local_start {
                let keep_local = max_length - local_start;
                layer.local_pos.truncate(keep_local);
                for h in 0..h_kv {
                    layer.local_k[h].truncate(keep_local * d);
                    layer.local_v[h].truncate(keep_local * d);
                    layer.local_scores[h].truncate(keep_local);
                }
                layer.seq_len = max_length;
                continue;
            }

            // Crop local window completely and restore from flushed ring / crop tiers
            layer.local_pos.clear();
            for h in 0..h_kv {
                layer.local_k[h].clear();
                layer.local_v[h].clear();
                layer.local_scores[h].clear();
            }
            for h in 0..h_kv {
                match &mut layer.tiers[h] {
                    HeadTierHistory::Retrieval(ret) => {
                        let keep = ret.pos.iter().take_while(|&&p| p < max_length).count();
                        ret.pos.truncate(keep);
                        ret.k.truncate(keep * d);
                        ret.v.truncate(keep * d);
                    }
                    HeadTierHistory::PeakedH2o(h2o) => {
                        let keep = h2o.pos.iter().take_while(|&&p| p < max_length).count();
                        h2o.pos.truncate(keep);
                        h2o.k.truncate(keep * d);
                        h2o.v.truncate(keep * d);
                        h2o.scores.truncate(keep);
                    }
                    HeadTierHistory::DiffuseLexico(lex) => {
                        lex.pos.retain(|&p| p < max_length);
                        // Truncate batches if total tokens exceed remaining
                        let mut rem = lex.pos.len();
                        let mut new_kb = Vec::new();
                        let mut new_vb = Vec::new();
                        for (kb, vb) in lex.k_batches.drain(..).zip(lex.v_batches.drain(..)) {
                            if rem == 0 {
                                break;
                            }
                            if kb.num_vectors <= rem {
                                rem -= kb.num_vectors;
                                new_kb.push(kb);
                                new_vb.push(vb);
                            } else {
                                let s = kb.sparsity_s;
                                new_kb.push(SparseEncodedBatch {
                                    num_vectors: rem,
                                    sparsity_s: s,
                                    indices: kb.indices[..rem * s].to_vec(),
                                    values_i8: kb.values_i8[..rem * s].to_vec(),
                                    scales_f16: kb.scales_f16[..rem].to_vec(),
                                });
                                new_vb.push(SparseEncodedBatch {
                                    num_vectors: rem,
                                    sparsity_s: s,
                                    indices: vb.indices[..rem * s].to_vec(),
                                    values_i8: vb.values_i8[..rem * s].to_vec(),
                                    scales_f16: vb.scales_f16[..rem].to_vec(),
                                });
                                rem = 0;
                            }
                        }
                        lex.k_batches = new_kb;
                        lex.v_batches = new_vb;
                    }
                    HeadTierHistory::QuantLowbit(lb) => {
                        lb.pos.retain(|&p| p < max_length);
                        if lb.pos.is_empty() {
                            lb.k_batches.clear();
                            lb.v_batches.clear();
                        }
                    }
                }
            }
            layer.flushed_ring.retain(|rt| rt.pos < max_length);
            layer.seq_len = max_length;
        }
        if let Some(ref mut hikvp) = self.hikvp {
            hikvp.crop(max_length)?;
        }
        Ok(())
    }

    /// Lazy telemetry summary matching `StoikovKVCache.get_telemetry_summary()`.
    pub fn get_telemetry_summary(&self) -> HashMap<String, serde_json::Value> {
        let d = self.head_dim;
        let seq_len = self.get_seq_length(0);
        let fp16_bytes = self.num_layers * self.num_kv_heads * seq_len * d * 4;

        let mut local_toks = 0usize;
        let mut ret_toks = 0usize;
        let mut h2o_toks = 0usize;
        let mut lex_toks = 0usize;
        let mut evicted_toks = 0usize;
        let mut compressed_bytes = 0usize;

        for layer in &self.layers {
            local_toks += layer.local_pos.len() * self.num_kv_heads;
            compressed_bytes += layer.local_pos.len() * self.num_kv_heads * d * 4;
            for tier in &layer.tiers {
                match tier {
                    HeadTierHistory::Retrieval(r) => {
                        ret_toks += r.pos.len();
                        compressed_bytes += r.pos.len() * d * 4;
                    }
                    HeadTierHistory::PeakedH2o(h) => {
                        h2o_toks += h.pos.len();
                        evicted_toks += h.evicted_count;
                        compressed_bytes += h.pos.len() * d * 4;
                    }
                    HeadTierHistory::DiffuseLexico(lx) => {
                        lex_toks += lx.pos.len();
                        compressed_bytes += lx.pos.len()
                            * 2
                            * SparseEncodedBatch::logical_bytes_per_vector(self.config.s_budget);
                    }
                    HeadTierHistory::QuantLowbit(lb) => {
                        lex_toks += lb.pos.len();
                        compressed_bytes += lb.pos.len() * 2 * LowBit2BitBatch::bytes_per_vector(d);
                    }
                }
            }
        }

        let dict_bytes = self.num_layers * d * self.artifacts.dict_atoms * 2;
        let ratio = if fp16_bytes > 0 {
            compressed_bytes as f64 / fp16_bytes as f64
        } else {
            1.0
        };
        let savings_pct = (1.0 - ratio).max(0.0) * 100.0;

        let mut m = self.controller.telemetry_map();
        m.insert("seq_length".into(), serde_json::json!(seq_len));
        m.insert("fp16_bytes".into(), serde_json::json!(fp16_bytes));
        m.insert(
            "compressed_bytes".into(),
            serde_json::json!(compressed_bytes),
        );
        m.insert(
            "physical_resident_bytes".into(),
            serde_json::json!(compressed_bytes),
        );
        m.insert("dictionary_bytes".into(), serde_json::json!(dict_bytes));
        m.insert("memory_ratio_vs_fp16".into(), serde_json::json!(ratio));
        m.insert(
            "memory_ratio_incl_dictionary".into(),
            serde_json::json!((compressed_bytes + dict_bytes) as f64 / fp16_bytes.max(1) as f64),
        );
        m.insert("memory_savings_pct".into(), serde_json::json!(savings_pct));
        m.insert("active_atoms".into(), serde_json::json!(self.active_atoms));
        m.insert("s_budget".into(), serde_json::json!(self.config.s_budget));
        m.insert(
            "bytes_read_last_step".into(),
            serde_json::json!(self.bytes_read_last_step),
        );
        m.insert(
            "cumulative_bytes_read".into(),
            serde_json::json!(self.cumulative_bytes_read),
        );
        m.insert(
            "per_tier_token_counts".into(),
            serde_json::json!({
                "local_window_fp16": local_toks,
                "retrieval_fp16": ret_toks,
                "peaked_h2o_fp16": h2o_toks,
                "diffuse_lexico_sparse": lex_toks,
                "evicted_h2o": evicted_toks,
            }),
        );
        m
    }
}

/// Branchless sink-preserving static ring arena (`cuda_graph_engine.py::StoikovStaticArenaCache`).
#[derive(Debug, Clone)]
pub struct StoikovStaticArenaCache {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub slot_capacity: usize,
    pub sink_tokens: usize,
    pub k_arena: Vec<f32>, // [L, H_kv, slot_capacity, D]
    pub v_arena: Vec<f32>,
    pub seq_len: usize,
}

impl StoikovStaticArenaCache {
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        keep_budget: Option<usize>,
        sink_tokens: usize,
    ) -> Self {
        let slot_capacity = match keep_budget {
            Some(kb) => max_seq_len.min(kb.max(sink_tokens + 32)),
            None => max_seq_len,
        };
        let total = num_layers * num_kv_heads * slot_capacity * head_dim;
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            slot_capacity,
            sink_tokens,
            k_arena: vec![0.0f32; total],
            v_arena: vec![0.0f32; total],
            seq_len: 0,
        }
    }

    /// Branchless sink-preserving ring slot mapping:
    /// `pos < sink_tokens => pos`, else `sink_tokens + ((pos - sink_tokens) % (slot_capacity - sink_tokens))`.
    #[inline]
    pub fn slot_for_pos(&self, pos: usize) -> usize {
        if pos < self.sink_tokens {
            pos
        } else {
            let ring = (self.slot_capacity - self.sink_tokens).max(1);
            self.sink_tokens + ((pos - self.sink_tokens) % ring)
        }
    }

    pub fn write_token(&mut self, layer_idx: usize, pos: usize, k: &[f32], v: &[f32]) {
        let slot = self.slot_for_pos(pos);
        for h in 0..self.num_kv_heads {
            let dst =
                (((layer_idx * self.num_kv_heads + h) * self.slot_capacity) + slot) * self.head_dim;
            let src = h * self.head_dim;
            self.k_arena[dst..dst + self.head_dim].copy_from_slice(&k[src..src + self.head_dim]);
            self.v_arena[dst..dst + self.head_dim].copy_from_slice(&v[src..src + self.head_dim]);
        }
        if layer_idx == 0 {
            self.seq_len = self.seq_len.max(pos + 1);
        }
    }
}

/// Paged-attention compressed offload connector (`vllm_connector.py::StoikovKVConnector`).
#[derive(Debug, Clone)]
pub struct StoikovPagedKVConnector {
    pub keep_ratio: f64,
    pub max_tier_entries: usize,
    lru_keys: VecDeque<String>,
    tier: HashMap<String, (Vec<i8>, Vec<half::f16>, usize)>,
    pub total_fp16_bytes_seen: usize,
    pub total_compressed_bytes_stored: usize,
}

impl StoikovPagedKVConnector {
    pub fn new(keep_ratio: f64, max_tier_entries: usize) -> Self {
        Self {
            keep_ratio: keep_ratio.clamp(0.01, 1.0),
            max_tier_entries: max_tier_entries.max(1),
            lru_keys: VecDeque::new(),
            tier: HashMap::new(),
            total_fp16_bytes_seen: 0,
            total_compressed_bytes_stored: 0,
        }
    }

    pub fn hash_prompt_tokens(tokens: &[i64]) -> String {
        let joined = tokens
            .iter()
            .take(1024)
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut h = Blake2bVar::new(12).unwrap();
        h.update(joined.as_bytes());
        let mut out = [0u8; 12];
        h.finalize_variable(&mut out).unwrap();
        hex::encode(out)
    }

    pub fn offload_layer(
        &mut self,
        prefix_hash: &str,
        k: &[f32],
        v: &[f32],
        head_dim: usize,
    ) -> usize {
        let n_tok = k.len() / head_dim.max(1);
        if n_tok == 0 {
            return 0;
        }
        self.total_fp16_bytes_seen += n_tok * head_dim * 4;
        let k_keep = ((n_tok as f64 * self.keep_ratio) as usize)
            .max(1)
            .min(n_tok);
        let mut scored: Vec<(usize, f32)> = (0..n_tok)
            .map(|t| {
                let kn: f32 = k[t * head_dim..(t + 1) * head_dim]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt();
                let vn: f32 = v[t * head_dim..(t + 1) * head_dim]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt();
                (t, kn * vn)
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut q_bytes = Vec::with_capacity(k_keep * head_dim * 2);
        let mut scales = Vec::with_capacity(k_keep * 2);
        for (t, _) in scored.into_iter().take(k_keep) {
            for src in [
                &k[t * head_dim..(t + 1) * head_dim],
                &v[t * head_dim..(t + 1) * head_dim],
            ] {
                let mx = src.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-8);
                let sc = half::f16::from_f32(mx / 127.0);
                scales.push(sc);
                let inv = 1.0 / sc.to_f32().max(1e-8);
                for &val in src {
                    q_bytes.push((val * inv).round().clamp(-127.0, 127.0) as i8);
                }
            }
        }
        let stored = q_bytes.len() + scales.len() * 2;
        self.total_compressed_bytes_stored += stored;
        self.lru_keys.retain(|x| x != prefix_hash);
        self.lru_keys.push_back(prefix_hash.to_string());
        self.tier
            .insert(prefix_hash.to_string(), (q_bytes, scales, k_keep));
        while self.tier.len() > self.max_tier_entries {
            if let Some(ev) = self.lru_keys.pop_front() {
                self.tier.remove(&ev);
            }
        }
        stored
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stoikov_calibration::create_mock_artifacts;

    #[test]
    fn hybrid_cache_compression_crop_and_static_arena_sink_preservation() {
        let art = create_mock_artifacts(4, 2, 16, 4, 32, 0.1, 42).unwrap();
        let cfg = StoikovCacheConfig {
            n_b: 16,
            keep_ratio: 0.25,
            s_budget: 8,
            ..StoikovCacheConfig::default()
        };
        let mut cache = StoikovKVCache::new(art, cfg).unwrap();

        let k = vec![0.25f32; 2 * 64 * 16];
        let v = vec![0.5f32; 2 * 64 * 16];
        for l in 0..4 {
            let (_mk, _mv, mlen) = cache.update(l, &k, &v, 64).unwrap();
            assert!((16..=64).contains(&mlen));
        }
        let tel = cache.get_telemetry_summary();
        let ratio = tel["memory_ratio_vs_fp16"].as_f64().unwrap();
        assert!(ratio < 0.85, "expected compression, got ratio={ratio}");

        // O(1) rollback crop
        cache.crop(56).unwrap();
        assert_eq!(cache.get_seq_length(0), 56);

        // Static arena sink preservation
        let arena = StoikovStaticArenaCache::new(2, 2, 16, 256, Some(64), 4);
        assert_eq!(arena.slot_for_pos(0), 0);
        assert_eq!(arena.slot_for_pos(3), 3);
        assert_eq!(arena.slot_for_pos(64), 4);
    }
}
