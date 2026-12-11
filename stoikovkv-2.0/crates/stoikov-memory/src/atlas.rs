//! Persistent Document-to-KV (`Doc2KV`) & Knowledge-Graph-to-KV (`KG2KV`) Memory Bank
//! (`AtlasKV`) with Bidirectional Triple Consolidation, RoPE-Aware Retrieval, and
//! Rectangular Attention (`stoikov-memory::atlas`).

use crate::hikvp::{HiKVPConfig, HiKVPStore};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use stoikov_core::rope::apply_rope_tensor;
use stoikov_core::security::{safe_open_regular_read, secure_atomic_write_bytes, secure_makedirs};
use stoikov_core::{HeadRole, StoikovError, StoikovResult};

pub const ATLAS_BANK_VERSION: &str = "1.0.0";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasTriple {
    pub subject: String,
    pub relation: String,
    pub obj: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtlasDocumentChunk {
    pub chunk_id: usize,
    pub source: String,
    pub text: String,
    pub start_pos: usize,
    pub num_tokens: usize,
}

/// Formats triples into canonical natural-language assertions.
pub fn format_kg_triples(triples: &[AtlasTriple]) -> Vec<String> {
    triples
        .iter()
        .map(|t| {
            format!(
                "{} {} {}.",
                t.subject.trim(),
                t.relation.trim(),
                t.obj.trim()
            )
        })
        .collect()
}

/// MeMo-style bidirectional KG triple consolidation grouping forward `(subject, relation -> objs)`
/// and inverse `(object, relation <- subjects)` facts.
pub fn consolidate_kg_triples(triples: &[AtlasTriple], max_inverse_subjects: usize) -> Vec<String> {
    let mut fwd: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    let mut inv: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();

    for t in triples {
        let s = t.subject.trim().to_string();
        let r = t.relation.trim().to_string();
        let o = t.obj.trim().to_string();
        fwd.entry((s.clone(), r.clone()))
            .or_default()
            .push(o.clone());
        inv.entry((o, r)).or_default().push(s);
    }

    let mut lines = Vec::new();
    for ((s, r), objs) in fwd {
        lines.push(format!("{s} {r}: {}.", objs.join(", ")));
    }
    for ((o, r), subs) in inv {
        if subs.len() > 1 {
            let shown: Vec<String> = subs.into_iter().take(max_inverse_subjects.max(1)).collect();
            lines.push(format!("{o} is the {r} of: {}.", shown.join(", ")));
        }
    }
    lines
}

/// Applies RoPE to retrieved pre-RoPE Atlas keys (`[num_kv_heads, seq_len, head_dim]`).
pub fn apply_rope_to_atlas_keys(
    k_pre: &[f32],
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    positions: &[usize],
    rope_theta: f64,
) -> StoikovResult<Vec<f32>> {
    apply_rope_tensor(
        k_pre,
        num_kv_heads,
        seq_len,
        head_dim,
        positions,
        rope_theta,
    )
}

/// Rectangular Attention over concatenated `[Atlas prefix (0..T_atlas) | Live context (0..T_live)]`.
/// Queries attend unconditionally to Atlas prefix tokens and causally (when `is_causal_live && q_len > 1`)
/// to live tokens.
/// Shapes:
/// - `q`: `[num_heads, q_len, head_dim]`
/// - `k_live`, `v_live`: `[num_heads, t_live, head_dim]`
/// - `k_atlas`, `v_atlas`: `[num_heads, t_atlas, head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn rectangular_attention(
    q: &[f32],
    k_live: &[f32],
    v_live: &[f32],
    k_atlas: Option<&[f32]>,
    v_atlas: Option<&[f32]>,
    num_heads: usize,
    q_len: usize,
    t_live: usize,
    t_atlas: usize,
    head_dim: usize,
    is_causal_live: bool,
) -> StoikovResult<Vec<f32>> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; num_heads * q_len * head_dim];

    for h in 0..num_heads {
        for qi in 0..q_len {
            let q_vec = &q[(h * q_len + qi) * head_dim..(h * q_len + qi + 1) * head_dim];
            let mut m_i = f32::NEG_INFINITY;
            let mut l_i = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];

            // 1. Unconditional Atlas prefix attention
            if let (Some(ka), Some(va)) = (k_atlas, v_atlas) {
                for ta in 0..t_atlas {
                    let base = (h * t_atlas + ta) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * ka[base + d];
                    }
                    let s = dot * scale;
                    let m_new = m_i.max(s);
                    let alpha = (m_i - m_new).exp();
                    let p = (s - m_new).exp();
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha + p * va[base + d];
                    }
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                }
            }

            // 2. Live context attention (causal if multi-token prefill)
            let live_limit = if is_causal_live && q_len > 1 {
                let offset = t_live.saturating_sub(q_len);
                (offset + qi + 1).min(t_live)
            } else {
                t_live
            };
            for tl in 0..live_limit {
                let base = (h * t_live + tl) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_vec[d] * k_live[base + d];
                }
                let s = dot * scale;
                let m_new = m_i.max(s);
                let alpha = (m_i - m_new).exp();
                let p = (s - m_new).exp();
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + p * v_live[base + d];
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
            }

            let dst = &mut out[(h * q_len + qi) * head_dim..(h * q_len + qi + 1) * head_dim];
            if l_i > 0.0 {
                let inv = 1.0 / l_i;
                for d in 0..head_dim {
                    dst[d] = acc[d] * inv;
                }
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AtlasMetaFile {
    version: String,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    chunks: Vec<AtlasDocumentChunk>,
}

/// Persistent AtlasKV memory bank wrapping `HiKVPStore` for Doc2KV and KG2KV retrieval.
#[derive(Debug, Clone)]
pub struct AtlasMemoryBank {
    pub store: HiKVPStore,
    pub chunks: Vec<AtlasDocumentChunk>,
    pub rope_theta: f64,
}

impl AtlasMemoryBank {
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f64,
        config: HiKVPConfig,
    ) -> Self {
        let all_roles = vec![HeadRole::RetrievalFp16; num_layers * num_kv_heads];
        let store = HiKVPStore::new(num_layers, num_kv_heads, head_dim, &all_roles, config);
        Self {
            store,
            chunks: Vec::new(),
            rope_theta,
        }
    }

    pub fn index_chunk(
        &mut self,
        source: impl Into<String>,
        text: impl Into<String>,
        layer_kv_pre: &[(usize, usize, Vec<f32>, Vec<f32>)], // (layer, head, k_pre, v)
        num_tokens: usize,
    ) -> StoikovResult<usize> {
        let start_pos = self.chunks.iter().map(|c| c.num_tokens).sum::<usize>();
        let positions: Vec<usize> = (start_pos..start_pos + num_tokens).collect();
        for (l, h, k, v) in layer_kv_pre {
            if let Some(head) = self.store.get_head_mut(*l, *h) {
                head.append_pre_rope(k, v, &positions)?;
            }
        }
        let cid = self.chunks.len();
        self.chunks.push(AtlasDocumentChunk {
            chunk_id: cid,
            source: source.into(),
            text: text.into(),
            start_pos,
            num_tokens,
        });
        Ok(cid)
    }

    pub fn save_metadata(&self, dir: impl AsRef<Path>) -> StoikovResult<()> {
        let d = secure_makedirs(dir, None)?;
        let meta = AtlasMetaFile {
            version: ATLAS_BANK_VERSION.to_string(),
            num_layers: self.store.num_layers,
            num_kv_heads: self.store.num_kv_heads,
            head_dim: self.store.head_dim,
            rope_theta: self.rope_theta,
            chunks: self.chunks.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&meta)
            .map_err(|e| StoikovError::Serialization(e.to_string()))?;
        secure_atomic_write_bytes(d.join("atlas_meta.json"), &bytes, Some(&[d]))?;
        Ok(())
    }

    pub fn load_metadata(dir: impl AsRef<Path>) -> StoikovResult<Self> {
        let p = dir.as_ref().join("atlas_meta.json");
        let mut f = safe_open_regular_read(&p, 64 * 1024 * 1024)?;
        let mut raw = Vec::new();
        std::io::Read::read_to_end(&mut f, &mut raw)?;
        let meta: AtlasMetaFile =
            serde_json::from_slice(&raw).map_err(|e| StoikovError::Serialization(e.to_string()))?;
        if !meta.rope_theta.is_finite() || meta.rope_theta <= 0.0 || meta.rope_theta > 1e10 {
            return Err(StoikovError::Validation(
                "invalid rope_theta in atlas_meta.json".into(),
            ));
        }
        if meta.chunks.len() > 1_000_000 {
            return Err(StoikovError::Validation(
                "too many chunks in atlas_meta.json".into(),
            ));
        }
        let mut bank = Self::new(
            meta.num_layers,
            meta.num_kv_heads,
            meta.head_dim,
            meta.rope_theta,
            HiKVPConfig::default(),
        );
        bank.chunks = meta.chunks;
        Ok(bank)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn kg_consolidation_rectangular_attention_and_persistence() {
        let triples = vec![
            AtlasTriple {
                subject: "StoikovKV".into(),
                relation: "uses".into(),
                obj: "Hawkes".into(),
            },
            AtlasTriple {
                subject: "StoikovKV".into(),
                relation: "uses".into(),
                obj: "VPIN".into(),
            },
            AtlasTriple {
                subject: "AtlasKV".into(),
                relation: "uses".into(),
                obj: "Hawkes".into(),
            },
        ];
        let consolidated = consolidate_kg_triples(&triples, 8);
        assert!(consolidated.iter().any(|s| s.contains("Hawkes, VPIN")));
        assert!(consolidated.iter().any(|s| s.contains("is the uses of")));

        let q = vec![1.0f32; 2 * 2 * 8];
        let k_live = vec![0.5f32; 2 * 3 * 8];
        let v_live = vec![2.0f32; 2 * 3 * 8];
        let k_atlas = vec![1.0f32; 2 * 4 * 8];
        let v_atlas = vec![5.0f32; 2 * 4 * 8];
        let out = rectangular_attention(
            &q,
            &k_live,
            &v_live,
            Some(&k_atlas),
            Some(&v_atlas),
            2,
            2,
            3,
            4,
            8,
            true,
        )
        .unwrap();
        assert_eq!(out.len(), 2 * 2 * 8);
        assert!(out.iter().all(|&x| x > 2.0 && x < 5.0));

        let dir = tempdir().unwrap();
        let mut bank = AtlasMemoryBank::new(2, 2, 8, 1_000_000.0, HiKVPConfig::default());
        bank.index_chunk(
            "doc1",
            "passkey is 94812",
            &[(0, 0, vec![0.1; 32], vec![0.2; 32])],
            4,
        )
        .unwrap();
        bank.save_metadata(dir.path()).unwrap();
        let loaded = AtlasMemoryBank::load_metadata(dir.path()).unwrap();
        assert_eq!(loaded.chunks.len(), 1);
    }
}
