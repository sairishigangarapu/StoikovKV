//! Model-Driven AutoCompaction (NVIDIA NOOA / arXiv:2611.34147 Co-Design) for `StoikovKVCache`.
//!
//! Instead of passive harness-driven truncation, the LLM actively manages its own context via:
//! 1. Quantitative pressure telemetry (`CompactionBudgetSignal`: `inventory_q`, `vpin`, `regime_shift`).
//! 2. Model-emitted directives (`<compact_span start=".." end="..">summary</compact_span>`,
//!    `<pin_span start=".." end=".."/>`, `<recall_span id=".."/>`) or explicit Context API calls.
//! 3. Zero-reprefill KV-cache splice (`splice_kv`):
//!    - Prefix `[0 .. start_pos]` stays untouched in KV tiers (0 recompute).
//!    - Compacted span `[start_pos .. end_pos]` is archived losslessly under `span_id` for `recall_span`.
//!    - Summary `[start_pos .. start_pos + summary_len]` is inserted in place.
//!    - Unchanged suffix `[end_pos .. T]` is reused by applying exact orthogonal RoPE shift `R(-delta)`
//!      (via `stoikov-cuda` NVRTC `rope_shift_keys_f32` or exact CPU fallback) — ZERO suffix prefill!

use crate::{HeadTierHistory, StoikovKVCache};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use stoikov_core::{HeadRole, StoikovError, StoikovResult};
use stoikov_cuda::StoikovGpuEngine;
use stoikov_memory::{
    apply_rope_to_atlas_keys, rectangular_attention, AtlasMemoryBank, HiKVPConfig, HiKVPStore,
};

/// Quantitative context-pressure telemetry injected into the model's prompt/tool state
/// so the model knows *when* compaction is economically optimal.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionBudgetSignal {
    pub seq_len: usize,
    pub max_context_tokens: usize,
    pub utilization_pct: f64,
    pub inventory_q: f64,
    pub vpin: f64,
    pub regime_shift: bool,
    pub compressed_bytes: usize,
    pub uncompressed_fp16_bytes: usize,
    pub memory_savings_pct: f64,
    pub archived_spans: usize,
    pub recommended_action: String,
    /// Compact 1-line header ready for injection into the model's system/turn prompt.
    pub prompt_header: String,
}

/// Lossless cold-archived KV span saved when the model compacts `[start_pos .. end_pos)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchivedKvSpan {
    pub span_id: String,
    pub start_pos: usize,
    pub end_pos: usize,
    pub original_tokens: usize,
    pub summary_tokens: usize,
    pub summary_text: String,
    /// Per-layer archived `[num_kv_heads * span_len * head_dim]` K and V snapshots.
    #[serde(skip)]
    pub layer_k: Vec<Vec<f32>>,
    #[serde(skip)]
    pub layer_v: Vec<Vec<f32>>,
}

/// Result metrics from an in-place zero-reprefill KV splice operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpliceResult {
    pub span_id: String,
    pub start_pos: usize,
    pub end_pos: usize,
    pub removed_tokens: usize,
    pub summary_tokens: usize,
    pub suffix_reused_tokens: usize,
    pub prefill_tokens_saved: usize,
    pub new_seq_len: usize,
    pub pos_delta: isize,
    pub bytes_before: usize,
    pub bytes_after: usize,
    pub kv_bytes_saved: isize,
    pub used_gpu_rope_shift: bool,
    pub hikvp_pages_sealed: usize,
    pub atlas_chunk_id: Option<usize>,
    pub spilled_to_mmap: bool,
}

/// Result of an implicit 3-tier recall (`HiKVPStore` episodic pages + `AtlasMemoryBank` pre-RoPE summaries)
/// re-indexed to `target_start_pos` with zero prefill recomputation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImplicitRecallResult {
    pub recalled_tokens: usize,
    pub hikvp_tokens: usize,
    pub atlas_tokens: usize,
    pub draft_zero_pcie: bool,
    #[serde(skip)]
    pub k_repositioned: Vec<f32>, // [recalled_tokens * head_dim]
    #[serde(skip)]
    pub v_recalled: Vec<f32>, // [recalled_tokens * head_dim]
}

/// Model-emitted context-control directives parsed from assistant output or tool calls.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AutoCompactionDirective {
    CompactSpan {
        start_pos: usize,
        end_pos: usize,
        summary: String,
    },
    PinSpan {
        start_pos: usize,
        end_pos: usize,
    },
    RecallSpan {
        span_id: String,
    },
}

/// Parses model-emitted `<compact_span start="A" end="B">...</compact_span>`,
/// `<pin_span start="A" end="B"/>`, and `<recall_span id="..."/>` directives.
pub fn parse_compaction_directives(text: &str) -> Vec<AutoCompactionDirective> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < text.len() {
        let rest = &text[cursor..];
        let next_compact = rest.find("<compact_span");
        let next_pin = rest.find("<pin_span");
        let next_recall = rest.find("<recall_span");

        let min_pos = [next_compact, next_pin, next_recall]
            .into_iter()
            .flatten()
            .min();
        let Some(rel) = min_pos else {
            break;
        };
        let abs = cursor + rel;
        let slice = &text[abs..];

        if slice.starts_with("<compact_span") {
            if let Some(gt) = slice.find('>') {
                let attrs = &slice[..gt];
                if let Some(end_tag) = slice[gt + 1..].find("</compact_span>") {
                    let summary = slice[gt + 1..gt + 1 + end_tag].trim().to_string();
                    if let (Some(s), Some(e)) = (
                        extract_usize_attr(attrs, "start"),
                        extract_usize_attr(attrs, "end"),
                    ) {
                        if e > s {
                            out.push(AutoCompactionDirective::CompactSpan {
                                start_pos: s,
                                end_pos: e,
                                summary,
                            });
                        }
                    }
                    cursor = abs + gt + 1 + end_tag + "</compact_span>".len();
                    continue;
                }
            }
            cursor = abs + "<compact_span".len();
        } else if slice.starts_with("<pin_span") {
            if let Some(gt) = slice.find('>') {
                let attrs = &slice[..gt];
                if let (Some(s), Some(e)) = (
                    extract_usize_attr(attrs, "start"),
                    extract_usize_attr(attrs, "end"),
                ) {
                    if e > s {
                        out.push(AutoCompactionDirective::PinSpan {
                            start_pos: s,
                            end_pos: e,
                        });
                    }
                }
                cursor = abs + gt + 1;
                continue;
            }
            cursor = abs + "<pin_span".len();
        } else if slice.starts_with("<recall_span") {
            if let Some(gt) = slice.find('>') {
                let attrs = &slice[..gt];
                if let Some(id) = extract_str_attr(attrs, "id") {
                    if !id.is_empty() {
                        out.push(AutoCompactionDirective::RecallSpan { span_id: id });
                    }
                }
                cursor = abs + gt + 1;
                continue;
            }
            cursor = abs + "<recall_span".len();
        } else {
            cursor = abs + 1;
        }
    }
    out
}

fn extract_str_attr(attrs: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = attrs.find(&needle)? + needle.len();
    let end = attrs[start..].find('"')? + start;
    Some(attrs[start..end].to_string())
}

fn extract_usize_attr(attrs: &str, key: &str) -> Option<usize> {
    extract_str_attr(attrs, key)?.trim().parse::<usize>().ok()
}

/// Applies exact orthogonal RoPE shift `R(pos_delta)` to `[n_vecs, head_dim]` keys.
/// Uses `StoikovGpuEngine::rope_shift_keys` (NVRTC CUDA) if available, else exact CPU rotation.
pub fn rope_shift_keys_in_place(
    keys: &mut [f32],
    n_vecs: usize,
    head_dim: usize,
    pos_delta: isize,
    rope_theta: f64,
    gpu: Option<&StoikovGpuEngine>,
) -> StoikovResult<bool> {
    if pos_delta == 0 || n_vecs == 0 {
        return Ok(false);
    }
    if let Some(engine) = gpu {
        if engine.is_cuda_active() {
            engine.rope_shift_keys(keys, n_vecs, head_dim, pos_delta, rope_theta)?;
            return Ok(true);
        }
    }
    if head_dim == 0 || !head_dim.is_multiple_of(2) || keys.len() != n_vecs * head_dim {
        return Err(StoikovError::Validation(
            "rope_shift_keys_in_place: invalid shape or odd head_dim".into(),
        ));
    }
    let half = head_dim / 2;
    let mut cos_d = Vec::with_capacity(half);
    let mut sin_d = Vec::with_capacity(half);
    let delta_f = pos_delta as f64;
    for i in 0..half {
        let freq = 1.0 / rope_theta.powf((2 * i) as f64 / head_dim as f64);
        let angle = delta_f * freq;
        cos_d.push(angle.cos() as f32);
        sin_d.push(angle.sin() as f32);
    }
    for v in 0..n_vecs {
        let kv = &mut keys[v * head_dim..(v + 1) * head_dim];
        for i in 0..half {
            let lo = kv[i];
            let hi = kv[half + i];
            let c = cos_d[i];
            let s = sin_d[i];
            kv[i] = lo * c - hi * s;
            kv[half + i] = hi * c + lo * s;
        }
    }
    Ok(false)
}

impl StoikovKVCache {
    /// Enables the unified 3-Tier Cognitive Memory hierarchy on this cache:
    /// - Tier 1: Hot working context (`StoikovKVCache` + zero-reprefill `splice_kv`)
    /// - Tier 2: Episodic cold paging (`HiKVPStore` with 3-level Quest + Avellaneda–Stoikov tree & `mmap`)
    /// - Tier 3: Semantic pre-RoPE memory (`AtlasMemoryBank` for cross-position / cross-session summaries)
    pub fn enable_cognitive_memory(
        &mut self,
        mmap_dir: Option<PathBuf>,
        rope_theta: f64,
        page_size: usize,
    ) {
        let all_roles = vec![HeadRole::RetrievalFp16; self.num_layers * self.num_kv_heads];
        let hikvp_cfg = HiKVPConfig {
            page_size: page_size.max(8),
            mmap_dir: mmap_dir.clone(),
            ..HiKVPConfig::default()
        };
        self.hikvp = Some(HiKVPStore::new(
            self.num_layers,
            self.num_kv_heads,
            self.head_dim,
            &all_roles,
            hikvp_cfg,
        ));
        let atlas_cfg = HiKVPConfig {
            page_size: page_size.max(8),
            mmap_dir: mmap_dir.map(|d| d.join("atlas")),
            ..HiKVPConfig::default()
        };
        self.atlas = Some(AtlasMemoryBank::new(
            self.num_layers,
            self.num_kv_heads,
            self.head_dim,
            rope_theta,
            atlas_cfg,
        ));
    }

    /// Computes the live quantitative context-pressure signal for model-driven compaction.
    pub fn compaction_budget_signal(&self, max_context_tokens: usize) -> CompactionBudgetSignal {
        let seq_len = self.seq_len();
        let max_ctx = max_context_tokens.max(1);
        let util_pct = (seq_len as f64 / max_ctx as f64) * 100.0;
        let tel = self.get_telemetry_summary();
        let compressed_bytes = tel
            .get("compressed_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let uncompressed_fp16_bytes = tel
            .get("uncompressed_fp16_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let memory_savings_pct = tel
            .get("memory_savings_pct")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        let ctrl = &self.controller.quant.controller;
        let target = ctrl.config.inventory_target_tokens.max(1) as f64;
        let inventory_q = ((seq_len as f64 - target) / target).clamp(-1.0, 1.0);
        let vpin = ctrl.last_vpin;
        let regime_shift = ctrl.last_beta_t < 0.99;

        let recommended_action = if util_pct >= 75.0 || inventory_q >= 0.65 {
            "compact_now"
        } else if regime_shift || vpin >= 0.42 {
            "compact_completed_phase"
        } else if util_pct >= 50.0 {
            "consider_compaction"
        } else {
            "hold"
        }
        .to_string();

        let prompt_header = format!(
            "[KV_BUDGET: {seq_len}/{max_ctx} ({util_pct:.1}%) | inventory_q={inventory_q:+.2} | vpin={vpin:.2} | regime_shift={regime_shift} | savings={memory_savings_pct:.1}% | action={recommended_action}]"
        );

        CompactionBudgetSignal {
            seq_len,
            max_context_tokens: max_ctx,
            utilization_pct: util_pct,
            inventory_q,
            vpin,
            regime_shift,
            compressed_bytes,
            uncompressed_fp16_bytes,
            memory_savings_pct,
            archived_spans: self.archived_spans.len(),
            recommended_action,
            prompt_header,
        }
    }

    /// Anchor-Shields all retained tokens in `[start_pos, end_pos)` across all layers
    /// (`score >= 100.0`) so H2O / regime decay will never evict critical specs or constraints.
    pub fn pin_span(&mut self, start_pos: usize, end_pos: usize) -> usize {
        if end_pos <= start_pos {
            return 0;
        }
        let mut pinned = 0usize;
        for layer in &mut self.layers {
            for (idx, &p) in layer.local_pos.iter().enumerate() {
                if p >= start_pos && p < end_pos {
                    for h in 0..self.num_kv_heads {
                        if layer.local_scores[h][idx] < 100.0 {
                            layer.local_scores[h][idx] = 100.0;
                            pinned += 1;
                        }
                    }
                }
            }
            for h in 0..self.num_kv_heads {
                if let HeadTierHistory::PeakedH2o(h2o) = &mut layer.tiers[h] {
                    for (idx, &p) in h2o.pos.iter().enumerate() {
                        if p >= start_pos && p < end_pos && h2o.scores[idx] < 100.0 {
                            h2o.scores[idx] = 100.0;
                            pinned += 1;
                        }
                    }
                }
            }
        }
        pinned
    }

    /// Zero-reprefill KV-cache splice for Model-Driven AutoCompaction:
    ///
    /// Replaces `[start_pos .. end_pos)` with compact summary KV (`summary_len` tokens),
    /// archives the removed span under a lossless `span_id` for `recall_span`, and **reuses**
    /// the unchanged suffix `[end_pos .. T)` via exact orthogonal RoPE shift `R(-delta)`.
    ///
    /// `summary_k` and `summary_v` have length `num_layers`, each `[num_kv_heads * summary_len * head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn splice_kv(
        &mut self,
        start_pos: usize,
        end_pos: usize,
        summary_k: &[Vec<f32>],
        summary_v: &[Vec<f32>],
        summary_len: usize,
        summary_text: &str,
        rope_theta: f64,
        gpu: Option<&StoikovGpuEngine>,
    ) -> StoikovResult<SpliceResult> {
        let cur_len = self.seq_len();
        if start_pos >= end_pos || end_pos > cur_len {
            return Err(StoikovError::Validation(format!(
                "splice_kv: invalid span [{start_pos}..{end_pos}) for seq_len={cur_len}"
            )));
        }
        if summary_k.len() != self.num_layers || summary_v.len() != self.num_layers {
            return Err(StoikovError::Validation(
                "splice_kv: summary_k/v must match num_layers".into(),
            ));
        }
        let expected_sum_elems = self.num_kv_heads * summary_len * self.head_dim;
        for l in 0..self.num_layers {
            if summary_k[l].len() != expected_sum_elems || summary_v[l].len() != expected_sum_elems
            {
                return Err(StoikovError::Validation(format!(
                    "splice_kv: layer {l} summary shape mismatch (got {}, expected {expected_sum_elems})",
                    summary_k[l].len()
                )));
            }
        }

        let removed_tokens = end_pos - start_pos;
        let suffix_reused_tokens = cur_len - end_pos;
        let pos_delta: isize = (summary_len as isize) - (removed_tokens as isize);
        let new_seq_len = (cur_len as isize + pos_delta) as usize;
        let bytes_before = self.get_telemetry_summary()["compressed_bytes"]
            .as_u64()
            .unwrap_or(0) as usize;

        let d = self.head_dim;
        let h_kv = self.num_kv_heads;
        let mut archived_layer_k = Vec::with_capacity(self.num_layers);
        let mut archived_layer_v = Vec::with_capacity(self.num_layers);
        let mut used_gpu = false;

        for l in 0..self.num_layers {
            // Materialize current layer KV (`[h_kv, max_len, d]`) with positions
            let (full_k, full_v, full_len) = self.materialize_layer(l)?;
            let eff_end = end_pos.min(full_len);
            let eff_start = start_pos.min(eff_end);
            let span_len = eff_end - eff_start;
            let suf_len = full_len.saturating_sub(eff_end);

            // 1. Archive compacted span `[eff_start .. eff_end)` losslessly
            let mut span_k = Vec::with_capacity(h_kv * span_len * d);
            let mut span_v = Vec::with_capacity(h_kv * span_len * d);
            for h in 0..h_kv {
                let base = h * full_len * d;
                span_k.extend_from_slice(&full_k[base + eff_start * d..base + eff_end * d]);
                span_v.extend_from_slice(&full_v[base + eff_start * d..base + eff_end * d]);
            }
            archived_layer_k.push(span_k);
            archived_layer_v.push(span_v);

            // 2. Build spliced `[prefix | summary | R(pos_delta) * suffix]`
            let spliced_len = eff_start + summary_len + suf_len;
            let mut new_k = vec![0.0f32; h_kv * spliced_len * d];
            let mut new_v = vec![0.0f32; h_kv * spliced_len * d];

            for h in 0..h_kv {
                let src_base = h * full_len * d;
                let dst_base = h * spliced_len * d;
                let sum_base = h * summary_len * d;

                // Prefix [0 .. eff_start]: 0 recompute
                if eff_start > 0 {
                    new_k[dst_base..dst_base + eff_start * d]
                        .copy_from_slice(&full_k[src_base..src_base + eff_start * d]);
                    new_v[dst_base..dst_base + eff_start * d]
                        .copy_from_slice(&full_v[src_base..src_base + eff_start * d]);
                }

                // Summary [eff_start .. eff_start + summary_len]
                if summary_len > 0 {
                    let s_dst = dst_base + eff_start * d;
                    new_k[s_dst..s_dst + summary_len * d]
                        .copy_from_slice(&summary_k[l][sum_base..sum_base + summary_len * d]);
                    new_v[s_dst..s_dst + summary_len * d]
                        .copy_from_slice(&summary_v[l][sum_base..sum_base + summary_len * d]);
                }

                // Suffix [eff_end .. full_len]: copy + exact orthogonal RoPE shift R(pos_delta)
                if suf_len > 0 {
                    let suf_dst = dst_base + (eff_start + summary_len) * d;
                    new_k[suf_dst..suf_dst + suf_len * d].copy_from_slice(
                        &full_k[src_base + eff_end * d..src_base + (eff_end + suf_len) * d],
                    );
                    new_v[suf_dst..suf_dst + suf_len * d].copy_from_slice(
                        &full_v[src_base + eff_end * d..src_base + (eff_end + suf_len) * d],
                    );
                    let gpu_used = rope_shift_keys_in_place(
                        &mut new_k[suf_dst..suf_dst + suf_len * d],
                        suf_len,
                        d,
                        pos_delta,
                        rope_theta,
                        gpu,
                    )?;
                    used_gpu |= gpu_used;
                }
            }

            // 3. Reset layer state and re-ingest spliced KV into the 4-tier hybrid slabs
            self.reset_layer(l);
            if spliced_len > 0 {
                let _ = self.update(l, &new_k, &new_v, spliced_len)?;
            }
            self.layers[l].seq_len = new_seq_len;
        }

        let span_id = format!("span-{}-{start_pos}-{end_pos}", self.archived_spans.len());

        // 4. Tier 2 (HiKVPStore episodic cold paging): seal compacted span into 3-level Quest +
        //    Avellaneda–Stoikov tree pages (backed by `mmap` when configured) and free raw RAM!
        let mut hikvp_pages_sealed = 0usize;
        let mut spilled_to_mmap = false;
        if let Some(ref mut hikvp) = self.hikvp {
            spilled_to_mmap = hikvp.config.mmap_dir.is_some();
            for l in 0..self.num_layers {
                let span_len = archived_layer_k[l].len() / (h_kv * d).max(1);
                if span_len == 0 {
                    continue;
                }
                let positions: Vec<usize> = (start_pos..start_pos + span_len).collect();
                for h in 0..h_kv {
                    let base = h * span_len * d;
                    let mut k_pre = archived_layer_k[l][base..base + span_len * d].to_vec();
                    // Un-rotate archived keys back to pre-RoPE so HiKVP pages can be re-indexed
                    // cleanly at any future recall position.
                    for (t_idx, &orig_p) in positions.iter().enumerate() {
                        rope_shift_keys_in_place(
                            &mut k_pre[t_idx * d..(t_idx + 1) * d],
                            1,
                            d,
                            -(orig_p as isize),
                            rope_theta,
                            None,
                        )?;
                    }
                    let v_slice = &archived_layer_v[l][base..base + span_len * d];
                    if let Some(head_idx) = hikvp.get_head_mut(l, h) {
                        hikvp_pages_sealed +=
                            head_idx.append_pre_rope(&k_pre, v_slice, &positions)?;
                    }
                }
            }
        }

        // 5. Tier 3 (AtlasMemoryBank semantic memory): store compact summary KV pre-RoPE
        //    for zero-reprefill cross-position / cross-session injection via Rectangular Attention.
        let mut atlas_chunk_id = None;
        if let Some(ref mut atlas) = self.atlas {
            if summary_len > 0 {
                let mut layer_kv_pre = Vec::with_capacity(self.num_layers * h_kv);
                for l in 0..self.num_layers {
                    for h in 0..h_kv {
                        let base = h * summary_len * d;
                        let mut k_pre = summary_k[l][base..base + summary_len * d].to_vec();
                        for t_idx in 0..summary_len {
                            let p = start_pos + t_idx;
                            rope_shift_keys_in_place(
                                &mut k_pre[t_idx * d..(t_idx + 1) * d],
                                1,
                                d,
                                -(p as isize),
                                rope_theta,
                                None,
                            )?;
                        }
                        let v_copy = summary_v[l][base..base + summary_len * d].to_vec();
                        layer_kv_pre.push((l, h, k_pre, v_copy));
                    }
                }
                let cid =
                    atlas.index_chunk(span_id.clone(), summary_text, &layer_kv_pre, summary_len)?;
                atlas_chunk_id = Some(cid);
            }
        }

        // If spilled to HiKVP mmap cold storage, drop the duplicate raw Vec<f32> from RAM!
        if spilled_to_mmap {
            archived_layer_k.clear();
            archived_layer_v.clear();
        }

        self.archived_spans.insert(
            span_id.clone(),
            ArchivedKvSpan {
                span_id: span_id.clone(),
                start_pos,
                end_pos,
                original_tokens: removed_tokens,
                summary_tokens: summary_len,
                summary_text: summary_text.to_string(),
                layer_k: archived_layer_k,
                layer_v: archived_layer_v,
            },
        );

        let bytes_after = self.get_telemetry_summary()["compressed_bytes"]
            .as_u64()
            .unwrap_or(0) as usize;
        // Naive harness invalidates everything from `start_pos` onward -> re-prefills `summary + suffix`.
        // StoikovKV only prefills `summary`, saving `prefix + suffix` = `start_pos + suffix_reused_tokens`!
        let prefill_tokens_saved = start_pos + suffix_reused_tokens;

        Ok(SpliceResult {
            span_id,
            start_pos,
            end_pos,
            removed_tokens,
            summary_tokens: summary_len,
            suffix_reused_tokens,
            prefill_tokens_saved,
            new_seq_len,
            pos_delta,
            bytes_before,
            bytes_after,
            kv_bytes_saved: (bytes_before as isize) - (bytes_after as isize),
            used_gpu_rope_shift: used_gpu,
            hikvp_pages_sealed,
            atlas_chunk_id,
            spilled_to_mmap,
        })
    }

    /// Automatic implicit recall across Tier 2 (`HiKVPStore` episodic pages) and Tier 3
    /// (`AtlasMemoryBank` pre-RoPE summaries) for a query vector `[head_dim]`.
    ///
    /// Re-applies RoPE at `target_start_pos` so recalled keys attend seamlessly via
    /// `rectangular_attention` with ZERO prefill recomputation — even if the model never
    /// explicitly invoked `<recall_span/>`.
    #[allow(clippy::too_many_arguments)]
    pub fn implicit_recall(
        &mut self,
        layer_idx: usize,
        head_idx: usize,
        query: &[f32],
        target_start_pos: usize,
        rope_theta: f64,
        top_k_pages: Option<usize>,
        draft_zero_pcie: bool,
    ) -> StoikovResult<ImplicitRecallResult> {
        let d = self.head_dim;
        let mut k_pre_all = Vec::new();
        let mut v_all = Vec::new();
        let mut hikvp_tokens = 0usize;
        let mut atlas_tokens = 0usize;

        // 1. Tier 2: Quest + Avellaneda–Stoikov spread-gated episodic page retrieval
        if let Some(ref mut hikvp) = self.hikvp {
            if let Some(head) = hikvp.get_head_mut(layer_idx, head_idx) {
                let (hk, hv, hpos, _pcie_fetches) =
                    head.retrieve(query, top_k_pages, draft_zero_pcie)?;
                hikvp_tokens = hpos.len();
                k_pre_all.extend_from_slice(&hk);
                v_all.extend_from_slice(&hv);
            }
        }

        // 2. Tier 3: AtlasKV pre-RoPE semantic summary retrieval
        if let Some(ref mut atlas) = self.atlas {
            if let Some(head) = atlas.store.get_head_mut(layer_idx, head_idx) {
                let (ak, av, apos, _pcie_fetches) =
                    head.retrieve(query, top_k_pages, draft_zero_pcie)?;
                atlas_tokens = apos.len();
                k_pre_all.extend_from_slice(&ak);
                v_all.extend_from_slice(&av);
            }
        }

        let recalled_tokens = hikvp_tokens + atlas_tokens;
        let k_repositioned = if recalled_tokens > 0 {
            let new_positions: Vec<usize> =
                (target_start_pos..target_start_pos + recalled_tokens).collect();
            apply_rope_to_atlas_keys(
                &k_pre_all,
                1,
                recalled_tokens,
                d,
                &new_positions,
                rope_theta,
            )?
        } else {
            Vec::new()
        };

        Ok(ImplicitRecallResult {
            recalled_tokens,
            hikvp_tokens,
            atlas_tokens,
            draft_zero_pcie,
            k_repositioned,
            v_recalled: v_all,
        })
    }

    /// Computes Rectangular Attention combining Tier 2/3 implicitly recalled KV prefix with
    /// Tier 1 live KV context (`[head_dim]` query, `[t_live * head_dim]` live K/V).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_with_implicit_recall(
        &mut self,
        layer_idx: usize,
        head_idx: usize,
        query: &[f32],
        k_live: &[f32],
        v_live: &[f32],
        t_live: usize,
        rope_theta: f64,
        top_k_pages: Option<usize>,
        draft_zero_pcie: bool,
    ) -> StoikovResult<(Vec<f32>, ImplicitRecallResult)> {
        let recall = self.implicit_recall(
            layer_idx,
            head_idx,
            query,
            0,
            rope_theta,
            top_k_pages,
            draft_zero_pcie,
        )?;
        let (ka, va) = if recall.recalled_tokens > 0 {
            (
                Some(recall.k_repositioned.as_slice()),
                Some(recall.v_recalled.as_slice()),
            )
        } else {
            (None, None)
        };
        let out = rectangular_attention(
            query,
            k_live,
            v_live,
            ka,
            va,
            1,
            1,
            t_live,
            recall.recalled_tokens,
            self.head_dim,
            false,
        )?;
        Ok((out, recall))
    }

    /// Recalls a losslessly archived compacted span by `span_id`.
    pub fn recall_span(&self, span_id: &str) -> Option<&ArchivedKvSpan> {
        self.archived_spans.get(span_id)
    }

    /// Lists all archived span IDs for this session.
    pub fn list_archived_spans(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.archived_spans.keys().cloned().collect();
        keys.sort();
        keys
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StoikovCacheConfig;
    use stoikov_calibration::create_mock_artifacts;
    use stoikov_core::PolicyMode;

    #[test]
    fn parses_model_compaction_directives() {
        let out = r#"Done exploring files.
<compact_span start="64" end="512">Found root cause in cache.rs line 42.</compact_span>
<pin_span start="0" end="32"/>
<recall_span id="span-0-64-512"/>"#;
        let dirs = parse_compaction_directives(out);
        assert_eq!(dirs.len(), 3);
        assert_eq!(
            dirs[0],
            AutoCompactionDirective::CompactSpan {
                start_pos: 64,
                end_pos: 512,
                summary: "Found root cause in cache.rs line 42.".to_string(),
            }
        );
        assert_eq!(
            dirs[1],
            AutoCompactionDirective::PinSpan {
                start_pos: 0,
                end_pos: 32,
            }
        );
        assert_eq!(
            dirs[2],
            AutoCompactionDirective::RecallSpan {
                span_id: "span-0-64-512".to_string(),
            }
        );
    }

    #[test]
    fn rope_shift_group_orthogonality_is_exact() {
        // R(p - delta) == R(-delta) * R(p) to < 1e-5
        let d = 64usize;
        let theta = 1_000_000.0f64;
        let raw: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.37).sin()).collect();

        // Direct RoPE at p1 = 500
        let mut k_p1 = raw.clone();
        rope_shift_keys_in_place(&mut k_p1, 1, d, 500, theta, None).unwrap();

        // Shift by delta = -300 -> should equal direct RoPE at p2 = 200
        rope_shift_keys_in_place(&mut k_p1, 1, d, -300, theta, None).unwrap();

        let mut k_p2_direct = raw;
        rope_shift_keys_in_place(&mut k_p2_direct, 1, d, 200, theta, None).unwrap();

        let max_err = k_p1
            .iter()
            .zip(k_p2_direct.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "RoPE group property violated: max_err={max_err}"
        );
    }

    #[test]
    fn splice_kv_compacts_archives_reuses_suffix_and_recalls() {
        let art = create_mock_artifacts(2, 2, 32, 8, 64, 0.1, 42).unwrap();
        let mut cache = StoikovKVCache::new(
            art,
            StoikovCacheConfig {
                n_b: 32,
                keep_ratio: 0.25,
                s_budget: 8,
                policy_mode: PolicyMode::FullFp16,
                ..StoikovCacheConfig::default()
            },
        )
        .unwrap();

        let k = vec![0.25f32; 2 * 256 * 32];
        let v = vec![0.50f32; 2 * 256 * 32];
        for l in 0..2 {
            cache.update(l, &k, &v, 256).unwrap();
        }
        assert_eq!(cache.seq_len(), 256);

        // Pin system prompt [0..16)
        let _ = cache.pin_span(0, 16);

        // Model compacts [32..192) (160 tokens) down to 16 summary tokens, reusing 64 suffix tokens
        let sum_k = vec![vec![0.1f32; 2 * 16 * 32]; 2];
        let sum_v = vec![vec![0.2f32; 2 * 16 * 32]; 2];
        let res = cache
            .splice_kv(
                32,
                192,
                &sum_k,
                &sum_v,
                16,
                "Compacted exploration trace.",
                1_000_000.0,
                None,
            )
            .unwrap();

        assert_eq!(res.removed_tokens, 160);
        assert_eq!(res.summary_tokens, 16);
        assert_eq!(res.suffix_reused_tokens, 64);
        assert_eq!(res.new_seq_len, 112); // 32 + 16 + 64
        assert_eq!(res.pos_delta, -144);
        assert_eq!(res.prefill_tokens_saved, 96); // 32 prefix + 64 suffix
        assert!(res.kv_bytes_saved > 0);
        assert_eq!(cache.seq_len(), 112);

        // Lossless recall of archived span
        let recalled = cache.recall_span(&res.span_id).unwrap();
        assert_eq!(recalled.original_tokens, 160);
        assert_eq!(recalled.summary_text, "Compacted exploration trace.");
        assert_eq!(recalled.layer_k[0].len(), 2 * 160 * 32);

        // Budget signal reflects compacted state
        let sig = cache.compaction_budget_signal(1024);
        assert_eq!(sig.seq_len, 112);
        assert_eq!(sig.archived_spans, 1);
        assert!(sig.prompt_header.contains("KV_BUDGET: 112/1024"));
    }

    #[test]
    fn three_tier_autocompact_hikvp_mmap_and_atlas_implicit_recall() {
        let dir = tempfile::tempdir().unwrap();
        let art = create_mock_artifacts(2, 2, 32, 8, 64, 0.1, 42).unwrap();
        let mut cache = StoikovKVCache::new(
            art,
            StoikovCacheConfig {
                n_b: 32,
                keep_ratio: 0.25,
                s_budget: 8,
                policy_mode: PolicyMode::Hybrid,
                ..StoikovCacheConfig::default()
            },
        )
        .unwrap();
        cache.enable_cognitive_memory(Some(dir.path().to_path_buf()), 1_000_000.0, 32);

        let k = vec![0.3f32; 2 * 256 * 32];
        let v = vec![0.6f32; 2 * 256 * 32];
        for l in 0..2 {
            cache.update(l, &k, &v, 256).unwrap();
        }

        // Compact [32..192) (160 tokens -> 5 pages of 32 per head x 2 layers x 2 heads = 20 pages sealed!)
        let sum_k = vec![vec![0.15f32; 2 * 16 * 32]; 2];
        let sum_v = vec![vec![0.25f32; 2 * 16 * 32]; 2];
        let res = cache
            .splice_kv(
                32,
                192,
                &sum_k,
                &sum_v,
                16,
                "Resolved kernel launch latency by preloading nvrtc builtins.",
                1_000_000.0,
                None,
            )
            .unwrap();

        assert!(res.spilled_to_mmap);
        assert!(res.hikvp_pages_sealed >= 16);
        assert_eq!(res.atlas_chunk_id, Some(0));

        // Raw RAM vectors were freed after spilling to HiKVP mmap cold storage
        let meta = cache.recall_span(&res.span_id).unwrap();
        assert!(meta.layer_k.is_empty());
        assert!(meta.layer_v.is_empty());

        // Implicit recall (verify mode: pulls cold HiKVP mmap pages + Atlas pre-RoPE summary)
        let query = vec![0.3f32; 32];
        let k_live = vec![0.2f32; 16 * 32];
        let v_live = vec![0.4f32; 16 * 32];
        let (attn_out, rec_verify) = cache
            .attend_with_implicit_recall(
                0,
                0,
                &query,
                &k_live,
                &v_live,
                16,
                1_000_000.0,
                Some(2),
                false,
            )
            .unwrap();
        assert_eq!(attn_out.len(), 32);
        assert!(attn_out.iter().all(|x| x.is_finite()));
        assert!(rec_verify.hikvp_tokens > 0);
        assert!(rec_verify.atlas_tokens > 0);

        // Speculative draft mode (`draft_zero_pcie = true`): 0 cold mmap/PCIe page faults!
        let rec_draft = cache
            .implicit_recall(0, 0, &query, 0, 1_000_000.0, Some(2), true)
            .unwrap();
        assert!(rec_draft.draft_zero_pcie);
        assert!(rec_draft.hikvp_tokens <= rec_verify.hikvp_tokens);
    }
}
