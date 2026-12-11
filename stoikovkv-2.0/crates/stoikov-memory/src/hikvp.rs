//! 3-Level Hierarchical KV Paging (`HiKVP`) with GPU LRU, Pinned/CPU RAM, `mmap` Cold Storage,
//! Quest + Avellaneda–Stoikov Spread-Gated Pruning, Zero-PCIe Draft Mode, and `.skv` Shared Cold Tier.

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use stoikov_core::security::{
    safe_open_regular_read, secure_atomic_write_bytes, secure_makedirs, validate_safe_path,
};
use stoikov_core::{HeadRole, StoikovError, StoikovResult, TensorData};
use stoikov_quant::stoikov_control_step;
use stoikov_transport::{decode_kv_packet, encode_kv_packet, MAX_KV_PACKET_BYTES};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HiKVPConfig {
    pub page_size: usize,
    pub inter_fanout: usize,
    pub top_k_roots: usize,
    pub top_k_inter: usize,
    pub top_k_pages: usize,
    pub max_hot_pages_per_head: usize,
    pub use_subspace_centroids: bool,
    pub include_min_max_bounds: bool,
    pub async_prefetch: bool,
    pub mmap_dir: Option<PathBuf>,
    pub offload_roles: Vec<HeadRole>,
    pub draft_zero_pcie: bool,
    pub stoikov_spread_gate: bool,
    pub gamma_risk: f64,
    pub kappa_pcie: f64,
}

impl Default for HiKVPConfig {
    fn default() -> Self {
        Self {
            page_size: 64,
            inter_fanout: 8,
            top_k_roots: 4,
            top_k_inter: 8,
            top_k_pages: 4,
            max_hot_pages_per_head: 8,
            use_subspace_centroids: true,
            include_min_max_bounds: true,
            async_prefetch: true,
            mmap_dir: None,
            offload_roles: vec![HeadRole::RetrievalFp16],
            draft_zero_pcie: true,
            stoikov_spread_gate: true,
            gamma_risk: 0.5,
            kappa_pcie: 1.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HiKVPPage {
    pub page_id: usize,
    pub start_pos: usize,
    pub length: usize,
    pub head_dim: usize,
    pub k_cpu: Option<Vec<f32>>, // [length, head_dim]
    pub v_cpu: Option<Vec<f32>>, // [length, head_dim]
    pub positions: Vec<usize>,
    pub centroid: Vec<f32>, // [head_dim]
    pub k_min: Vec<f32>,    // [head_dim]
    pub k_max: Vec<f32>,    // [head_dim]
    pub mmap_k_path: Option<PathBuf>,
    pub mmap_v_path: Option<PathBuf>,
}

impl HiKVPPage {
    pub fn load_kv(&self) -> StoikovResult<(Vec<f32>, Vec<f32>)> {
        if let (Some(k), Some(v)) = (&self.k_cpu, &self.v_cpu) {
            return Ok((k.clone(), v.clone()));
        }
        if let (Some(kp), Some(vp)) = (&self.mmap_k_path, &self.mmap_v_path) {
            let kf = File::open(kp)?;
            let vf = File::open(vp)?;
            let km = unsafe { Mmap::map(&kf)? };
            let vm = unsafe { Mmap::map(&vf)? };
            let k = bytes_to_f32(&km);
            let v = bytes_to_f32(&vm);
            return Ok((k, v));
        }
        Err(StoikovError::NotFound(format!(
            "HiKVP page {} has neither CPU nor mmap backing",
            self.page_id
        )))
    }

    pub fn leaf_nbytes(&self) -> usize {
        self.length * self.head_dim * 4 * 2
    }

    pub fn cleanup_mmap(&self) {
        if let Some(p) = &self.mmap_k_path {
            let _ = fs::remove_file(p);
        }
        if let Some(p) = &self.mmap_v_path {
            let _ = fs::remove_file(p);
        }
    }
}

pub type CachedPageData = (Vec<f32>, Vec<f32>, Vec<usize>);
pub type RetrievedKvData = (Vec<f32>, Vec<f32>, Vec<usize>, usize);

/// Bounded LRU hot-page cache per head simulating GPU HBM residency.
#[derive(Debug, Clone)]
pub struct GPULRUPageCache {
    pub max_pages: usize,
    order: VecDeque<usize>,
    entries: HashMap<usize, CachedPageData>,
    pub hits: u64,
    pub misses: u64,
    pub transferred_bytes: u64,
}

impl GPULRUPageCache {
    pub fn new(max_pages: usize) -> Self {
        Self {
            max_pages: max_pages.max(1),
            order: VecDeque::new(),
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
            transferred_bytes: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&mut self, page_id: usize) -> Option<(Vec<f32>, Vec<f32>, Vec<usize>)> {
        if let Some(val) = self.entries.get(&page_id).cloned() {
            self.hits += 1;
            self.order.retain(|&p| p != page_id);
            self.order.push_back(page_id);
            Some(val)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn put(
        &mut self,
        page_id: usize,
        k: Vec<f32>,
        v: Vec<f32>,
        pos: Vec<usize>,
        xfer_bytes: u64,
    ) {
        self.transferred_bytes += xfer_bytes;
        self.order.retain(|&p| p != page_id);
        self.order.push_back(page_id);
        self.entries.insert(page_id, (k, v, pos));
        while self.entries.len() > self.max_pages {
            if let Some(ev) = self.order.pop_front() {
                self.entries.remove(&ev);
            }
        }
    }

    pub fn invalidate_ge(&mut self, min_page_id: usize) {
        self.order.retain(|&p| p < min_page_id);
        self.entries.retain(|&p, _| p < min_page_id);
    }

    pub fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }

    pub fn resident_bytes(&self) -> usize {
        self.entries
            .values()
            .map(|(k, v, _)| (k.len() + v.len()) * 4)
            .sum()
    }

    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            0.0
        } else {
            self.hits as f64 / tot as f64
        }
    }

    pub fn all_hot(&self) -> Vec<(usize, &CachedPageData)> {
        let mut out: Vec<_> = self.entries.iter().map(|(&id, v)| (id, v)).collect();
        out.sort_by_key(|(id, _)| *id);
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TreeNodeSummary {
    centroid: Vec<f32>,
    k_min: Vec<f32>,
    k_max: Vec<f32>,
}

/// 3-level hierarchical KV index for a single `(layer, head)` stream.
#[derive(Debug, Clone)]
pub struct HierarchicalKVHeadIndex {
    pub layer_idx: usize,
    pub head_idx: usize,
    pub head_dim: usize,
    pub config: HiKVPConfig,
    pub pages: Vec<HiKVPPage>,
    inter_nodes: Vec<TreeNodeSummary>,
    root_nodes: Vec<TreeNodeSummary>,
    tail_k: Vec<f32>,
    tail_v: Vec<f32>,
    tail_pos: Vec<usize>,
    pub lru: GPULRUPageCache,
}

impl HierarchicalKVHeadIndex {
    pub fn new(layer_idx: usize, head_idx: usize, head_dim: usize, config: HiKVPConfig) -> Self {
        let max_hot = config.max_hot_pages_per_head;
        Self {
            layer_idx,
            head_idx,
            head_dim,
            config,
            pages: Vec::new(),
            inter_nodes: Vec::new(),
            root_nodes: Vec::new(),
            tail_k: Vec::new(),
            tail_v: Vec::new(),
            tail_pos: Vec::new(),
            lru: GPULRUPageCache::new(max_hot),
        }
    }

    pub fn num_pages(&self) -> usize {
        self.pages.len()
    }

    pub fn num_tail_tokens(&self) -> usize {
        self.tail_pos.len()
    }

    pub fn num_tokens(&self) -> usize {
        self.pages.iter().map(|p| p.length).sum::<usize>() + self.tail_pos.len()
    }

    /// Appends pre-RoPE K/V tokens (`[n_toks, head_dim]`) and seals full `page_size` pages.
    pub fn append_pre_rope(
        &mut self,
        k: &[f32],
        v: &[f32],
        positions: &[usize],
    ) -> StoikovResult<usize> {
        let n = positions.len();
        if k.len() != n * self.head_dim || v.len() != n * self.head_dim {
            return Err(StoikovError::Validation(
                "HiKVP append_pre_rope: shape mismatch".into(),
            ));
        }
        self.tail_k.extend_from_slice(k);
        self.tail_v.extend_from_slice(v);
        self.tail_pos.extend_from_slice(positions);

        let ps = self.config.page_size.max(1);
        let d = self.head_dim;
        let mut sealed = 0usize;

        while self.tail_pos.len() >= ps {
            let k_page: Vec<f32> = self.tail_k.drain(..ps * d).collect();
            let v_page: Vec<f32> = self.tail_v.drain(..ps * d).collect();
            let pos_page: Vec<usize> = self.tail_pos.drain(..ps).collect();
            let page_id = self.pages.len();
            let start_pos = pos_page[0];
            let summary = summarize_keys(&k_page, ps, d);

            let (k_cpu, v_cpu, mmap_k, mmap_v) = if let Some(ref dir) = self.config.mmap_dir {
                secure_makedirs(dir, None)?;
                let kp = dir.join(format!(
                    "hikvp_l{}_h{}_p{}_k.bin",
                    self.layer_idx, self.head_idx, page_id
                ));
                let vp = dir.join(format!(
                    "hikvp_l{}_h{}_p{}_v.bin",
                    self.layer_idx, self.head_idx, page_id
                ));
                secure_atomic_write_bytes(&kp, &f32_to_bytes(&k_page), None)?;
                secure_atomic_write_bytes(&vp, &f32_to_bytes(&v_page), None)?;
                (None, None, Some(kp), Some(vp))
            } else {
                (Some(k_page), Some(v_page), None, None)
            };

            self.pages.push(HiKVPPage {
                page_id,
                start_pos,
                length: ps,
                head_dim: d,
                k_cpu,
                v_cpu,
                positions: pos_page,
                centroid: summary.centroid,
                k_min: summary.k_min,
                k_max: summary.k_max,
                mmap_k_path: mmap_k,
                mmap_v_path: mmap_v,
            });
            sealed += 1;
        }

        if sealed > 0 {
            self.rebuild_upper_levels();
        }
        Ok(sealed)
    }

    fn rebuild_upper_levels(&mut self) {
        let fan = self.config.inter_fanout.max(2);
        let d = self.head_dim;
        self.inter_nodes.clear();
        for chunk in self.pages.chunks(fan) {
            let summaries: Vec<TreeNodeSummary> = chunk
                .iter()
                .map(|p| TreeNodeSummary {
                    centroid: p.centroid.clone(),
                    k_min: p.k_min.clone(),
                    k_max: p.k_max.clone(),
                })
                .collect();
            self.inter_nodes.push(merge_summaries(&summaries, d));
        }
        self.root_nodes.clear();
        for chunk in self.inter_nodes.chunks(fan) {
            self.root_nodes.push(merge_summaries(chunk, d));
        }
    }

    /// Quest-style + Avellaneda–Stoikov spread-gated 3-level tree pruning.
    pub fn prune_page_ids(&self, query: &[f32], top_k_pages: Option<usize>) -> Vec<usize> {
        if self.pages.is_empty() || query.len() < self.head_dim {
            return Vec::new();
        }
        let k_pages = top_k_pages
            .unwrap_or(self.config.top_k_pages)
            .min(self.pages.len());
        let fan = self.config.inter_fanout.max(2);

        // Level 0: score root nodes
        let root_scores: Vec<(usize, f32)> = self
            .root_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                (
                    i,
                    score_summary(n, query, self.config.include_min_max_bounds),
                )
            })
            .collect();
        let top_roots = top_k_indices(root_scores, self.config.top_k_roots);

        // Level 1: score intermediate children
        let mut inter_scores = Vec::new();
        for r_idx in top_roots {
            let lo = r_idx * fan;
            let hi = (lo + fan).min(self.inter_nodes.len());
            for i in lo..hi {
                inter_scores.push((
                    i,
                    score_summary(
                        &self.inter_nodes[i],
                        query,
                        self.config.include_min_max_bounds,
                    ),
                ));
            }
        }
        let top_inter = top_k_indices(inter_scores, self.config.top_k_inter);

        // Level 2: score leaf pages
        let mut leaf_scores = Vec::new();
        for i_idx in top_inter {
            let lo = i_idx * fan;
            let hi = (lo + fan).min(self.pages.len());
            for p_idx in lo..hi {
                let p = &self.pages[p_idx];
                let s = score_raw(
                    &p.centroid,
                    &p.k_min,
                    &p.k_max,
                    query,
                    self.config.include_min_max_bounds,
                );
                leaf_scores.push((p_idx, s));
            }
        }
        leaf_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        if self.config.stoikov_spread_gate && leaf_scores.len() > 1 {
            let mean: f32 = leaf_scores.iter().map(|x| x.1).sum::<f32>() / leaf_scores.len() as f32;
            let var: f32 = leaf_scores
                .iter()
                .map(|x| (x.1 - mean) * (x.1 - mean))
                .sum::<f32>()
                / leaf_scores.len() as f32;
            let std = var.sqrt();
            let (_, half_spread) = stoikov_control_step(
                0.0,
                var as f64,
                self.config.gamma_risk,
                self.config.kappa_pcie,
            );
            let cutoff = leaf_scores[0].1 - (2.0 * half_spread.tanh() as f32 * std).max(1e-3);
            let mut chosen: Vec<usize> = leaf_scores
                .iter()
                .take(k_pages)
                .filter(|x| x.1 >= cutoff)
                .map(|x| x.0)
                .collect();
            if chosen.is_empty() {
                chosen.push(leaf_scores[0].0);
            }
            chosen.sort_unstable();
            return chosen;
        }

        let mut chosen: Vec<usize> = leaf_scores.into_iter().take(k_pages).map(|x| x.0).collect();
        chosen.sort_unstable();
        chosen
    }

    /// Retrieves top-k pages + unsealed tail. In `draft_zero_pcie` mode, zero CPU/NVMe transfers occur.
    pub fn retrieve(
        &mut self,
        query: &[f32],
        top_k_pages: Option<usize>,
        draft_zero_pcie: bool,
    ) -> StoikovResult<RetrievedKvData> {
        let mut out_k = Vec::new();
        let mut out_v = Vec::new();
        let mut out_pos = Vec::new();
        let mut pcie_bytes = 0usize;

        if draft_zero_pcie {
            for (_pid, (k, v, pos)) in self.lru.all_hot() {
                out_k.extend_from_slice(k);
                out_v.extend_from_slice(v);
                out_pos.extend_from_slice(pos);
            }
        } else {
            let page_ids = self.prune_page_ids(query, top_k_pages);
            for pid in page_ids {
                if let Some((k, v, pos)) = self.lru.get(pid) {
                    out_k.extend_from_slice(&k);
                    out_v.extend_from_slice(&v);
                    out_pos.extend_from_slice(&pos);
                } else if let Some(page) = self.pages.get(pid) {
                    let (k, v) = page.load_kv()?;
                    let pos = page.positions.clone();
                    let nb = page.leaf_nbytes();
                    pcie_bytes += nb;
                    self.lru
                        .put(pid, k.clone(), v.clone(), pos.clone(), nb as u64);
                    out_k.extend_from_slice(&k);
                    out_v.extend_from_slice(&v);
                    out_pos.extend_from_slice(&pos);
                }
            }
        }

        out_k.extend_from_slice(&self.tail_k);
        out_v.extend_from_slice(&self.tail_v);
        out_pos.extend_from_slice(&self.tail_pos);
        Ok((out_k, out_v, out_pos, pcie_bytes))
    }

    /// Lossless rollback to `max_pos` tokens (unsealing partial leaf pages back into tail).
    pub fn crop(&mut self, max_pos: usize) -> StoikovResult<()> {
        let d = self.head_dim;
        // Trim tail
        let mut keep_tail = 0usize;
        while keep_tail < self.tail_pos.len() && self.tail_pos[keep_tail] < max_pos {
            keep_tail += 1;
        }
        self.tail_pos.truncate(keep_tail);
        self.tail_k.truncate(keep_tail * d);
        self.tail_v.truncate(keep_tail * d);

        // Find first page intersecting `>= max_pos`
        let first_affected = self
            .pages
            .iter()
            .position(|p| p.positions.last().copied().unwrap_or(0) >= max_pos);

        if let Some(idx) = first_affected {
            self.lru.invalidate_ge(idx);
            let removed: Vec<HiKVPPage> = self.pages.drain(idx..).collect();
            for page in removed {
                let keep_n = page
                    .positions
                    .iter()
                    .take_while(|&&pos| pos < max_pos)
                    .count();
                if keep_n > 0 {
                    let (k, v) = page.load_kv()?;
                    self.tail_k.extend_from_slice(&k[..keep_n * d]);
                    self.tail_v.extend_from_slice(&v[..keep_n * d]);
                    self.tail_pos.extend_from_slice(&page.positions[..keep_n]);
                }
                page.cleanup_mmap();
            }
            self.rebuild_upper_levels();
        }
        Ok(())
    }

    pub fn gpu_index_bytes(&self) -> usize {
        (self.root_nodes.len() + self.inter_nodes.len()) * self.head_dim * 4 * 3
    }

    pub fn cpu_leaf_bytes(&self) -> usize {
        self.pages.iter().map(|p| p.leaf_nbytes()).sum()
    }
}

/// Multi-layer, multi-head `HiKVPStore`.
#[derive(Debug, Clone)]
pub struct HiKVPStore {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub config: HiKVPConfig,
    pub draft_mode: bool,
    heads: HashMap<(usize, usize), HierarchicalKVHeadIndex>,
}

impl HiKVPStore {
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        head_roles: &[HeadRole],
        config: HiKVPConfig,
    ) -> Self {
        let mut heads = HashMap::new();
        for l in 0..num_layers {
            for h in 0..num_kv_heads {
                let role = head_roles
                    .get(l * num_kv_heads + h)
                    .copied()
                    .unwrap_or(HeadRole::RetrievalFp16);
                if config.offload_roles.contains(&role) {
                    heads.insert(
                        (l, h),
                        HierarchicalKVHeadIndex::new(l, h, head_dim, config.clone()),
                    );
                }
            }
        }
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            config,
            draft_mode: false,
            heads,
        }
    }

    pub fn is_offloaded(&self, layer_idx: usize, head_idx: usize) -> bool {
        self.heads.contains_key(&(layer_idx, head_idx))
    }

    pub fn get_head_mut(
        &mut self,
        layer_idx: usize,
        head_idx: usize,
    ) -> Option<&mut HierarchicalKVHeadIndex> {
        self.heads.get_mut(&(layer_idx, head_idx))
    }

    pub fn get_head(&self, layer_idx: usize, head_idx: usize) -> Option<&HierarchicalKVHeadIndex> {
        self.heads.get(&(layer_idx, head_idx))
    }

    pub fn crop(&mut self, max_pos: usize) -> StoikovResult<()> {
        for head in self.heads.values_mut() {
            head.crop(max_pos)?;
        }
        Ok(())
    }

    pub fn telemetry(&self) -> HashMap<String, serde_json::Value> {
        let gpu_idx: usize = self.heads.values().map(|h| h.gpu_index_bytes()).sum();
        let gpu_lru: usize = self.heads.values().map(|h| h.lru.resident_bytes()).sum();
        let cpu_leaf: usize = self.heads.values().map(|h| h.cpu_leaf_bytes()).sum();
        let total_pages: usize = self.heads.values().map(|h| h.num_pages()).sum();
        let mut m = HashMap::new();
        m.insert(
            "offloaded_heads".into(),
            serde_json::json!(self.heads.len()),
        );
        m.insert("total_pages".into(), serde_json::json!(total_pages));
        m.insert("gpu_index_bytes".into(), serde_json::json!(gpu_idx));
        m.insert("gpu_lru_bytes".into(), serde_json::json!(gpu_lru));
        m.insert("cpu_leaf_bytes".into(), serde_json::json!(cpu_leaf));
        m.insert("draft_mode".into(), serde_json::json!(self.draft_mode));
        m
    }
}

/// Shared cross-node cold tier storing `.skv` zero-pickle CRC32 frames on disk/NFS.
#[derive(Debug, Clone)]
pub struct SharedColdTierStore {
    pub root_dir: PathBuf,
    pub max_page_bytes: usize,
}

impl SharedColdTierStore {
    pub fn new(root_dir: impl AsRef<Path>, max_page_bytes: usize) -> StoikovResult<Self> {
        let root = secure_makedirs(root_dir, None)?;
        Ok(Self {
            root_dir: root,
            max_page_bytes: max_page_bytes.clamp(1024, MAX_KV_PACKET_BYTES),
        })
    }

    fn page_path(
        &self,
        prefix_hash: &str,
        layer_idx: usize,
        head_idx: usize,
    ) -> StoikovResult<PathBuf> {
        if !prefix_hash
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(StoikovError::Security(
                "invalid prefix_hash for cold tier".into(),
            ));
        }
        let p = self
            .root_dir
            .join(format!("{prefix_hash}_l{layer_idx}_h{head_idx}.skv"));
        validate_safe_path(&p, true, Some(std::slice::from_ref(&self.root_dir)))
    }

    pub fn put_page(
        &self,
        prefix_hash: &str,
        layer_idx: usize,
        head_idx: usize,
        keys: TensorData,
        values: TensorData,
    ) -> StoikovResult<usize> {
        let path = self.page_path(prefix_hash, layer_idx, head_idx)?;
        let mut tensors = BTreeMap::new();
        tensors.insert("keys".to_string(), keys);
        tensors.insert("values".to_string(), values);
        let pkt = encode_kv_packet(prefix_hash, &tensors, None, None)?;
        if pkt.len() > self.max_page_bytes {
            return Err(StoikovError::Validation(
                "cold tier page exceeds max_page_bytes".into(),
            ));
        }
        secure_atomic_write_bytes(&path, &pkt, Some(std::slice::from_ref(&self.root_dir)))?;
        Ok(pkt.len())
    }

    pub fn get_page(
        &self,
        prefix_hash: &str,
        layer_idx: usize,
        head_idx: usize,
    ) -> StoikovResult<(TensorData, TensorData)> {
        let path = self.page_path(prefix_hash, layer_idx, head_idx)?;
        let mut f = safe_open_regular_read(&path, self.max_page_bytes as u64)?;
        let mut buf = Vec::new();
        std::io::Read::read_to_end(&mut f, &mut buf)?;
        let dec = decode_kv_packet(&buf, self.max_page_bytes, None)?;
        let k = dec
            .tensors
            .get("keys")
            .cloned()
            .ok_or_else(|| StoikovError::Validation("missing keys tensor".into()))?;
        let v = dec
            .tensors
            .get("values")
            .cloned()
            .ok_or_else(|| StoikovError::Validation("missing values tensor".into()))?;
        Ok((k, v))
    }
}

fn summarize_keys(k: &[f32], len: usize, d: usize) -> TreeNodeSummary {
    let mut cent = vec![0.0f32; d];
    let mut k_min = vec![f32::INFINITY; d];
    let mut k_max = vec![f32::NEG_INFINITY; d];
    for t in 0..len {
        let row = &k[t * d..(t + 1) * d];
        for r in 0..d {
            cent[r] += row[r];
            k_min[r] = k_min[r].min(row[r]);
            k_max[r] = k_max[r].max(row[r]);
        }
    }
    let inv = 1.0 / len.max(1) as f32;
    for c in &mut cent {
        *c *= inv;
    }
    TreeNodeSummary {
        centroid: cent,
        k_min,
        k_max,
    }
}

fn merge_summaries(nodes: &[TreeNodeSummary], d: usize) -> TreeNodeSummary {
    let mut cent = vec![0.0f32; d];
    let mut k_min = vec![f32::INFINITY; d];
    let mut k_max = vec![f32::NEG_INFINITY; d];
    for n in nodes {
        for r in 0..d {
            cent[r] += n.centroid[r];
            k_min[r] = k_min[r].min(n.k_min[r]);
            k_max[r] = k_max[r].max(n.k_max[r]);
        }
    }
    let inv = 1.0 / nodes.len().max(1) as f32;
    for c in &mut cent {
        *c *= inv;
    }
    TreeNodeSummary {
        centroid: cent,
        k_min,
        k_max,
    }
}

fn score_summary(n: &TreeNodeSummary, q: &[f32], use_minmax: bool) -> f32 {
    score_raw(&n.centroid, &n.k_min, &n.k_max, q, use_minmax)
}

fn score_raw(cent: &[f32], k_min: &[f32], k_max: &[f32], q: &[f32], use_minmax: bool) -> f32 {
    let mut s_cent = 0.0f32;
    let mut s_upper = 0.0f32;
    for r in 0..cent.len() {
        let qr = q[r];
        s_cent += cent[r] * qr;
        if use_minmax {
            s_upper += if qr >= 0.0 {
                k_max[r] * qr
            } else {
                k_min[r] * qr
            };
        }
    }
    if use_minmax {
        0.35 * s_cent + 0.65 * s_upper
    } else {
        s_cent
    }
}

fn top_k_indices(mut scored: Vec<(usize, f32)>, k: usize) -> Vec<usize> {
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(k).map(|x| x.0).collect()
}

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn hikvp_3level_recall_crop_zero_pcie_and_cold_tier() {
        let dir = tempdir().unwrap();
        let cfg = HiKVPConfig {
            page_size: 8,
            inter_fanout: 2,
            top_k_pages: 2,
            mmap_dir: Some(dir.path().join("mmap")),
            ..HiKVPConfig::default()
        };
        let mut idx = HierarchicalKVHeadIndex::new(0, 0, 16, cfg);
        // Append 32 tokens; token 20 is a strong needle matching query `[1, 0, ...]`
        let mut k = vec![0.05f32; 32 * 16];
        let v = vec![1.0f32; 32 * 16];
        k[20 * 16] = 10.0;
        let pos: Vec<usize> = (0..32).collect();
        let sealed = idx.append_pre_rope(&k, &v, &pos).unwrap();
        assert_eq!(sealed, 4);

        let mut q = vec![0.0f32; 16];
        q[0] = 1.0;
        let (_rk, _rv, rpos, xfer) = idx.retrieve(&q, Some(2), false).unwrap();
        assert!(rpos.contains(&20), "needle at pos 20 must be retrieved");
        assert!(xfer > 0);

        // Zero-PCIe draft mode must transfer 0 bytes and still hit LRU
        let (_dk, _dv, dpos, draft_xfer) = idx.retrieve(&q, Some(2), true).unwrap();
        assert_eq!(draft_xfer, 0);
        assert!(dpos.contains(&20));

        // Crop rollback to 12 tokens
        idx.crop(12).unwrap();
        assert_eq!(idx.num_tokens(), 12);

        // SharedColdTierStore roundtrip
        let cold = SharedColdTierStore::new(dir.path().join("cold"), 1024 * 1024).unwrap();
        let tk = TensorData::from_f32_slice(vec![4, 16], &vec![1.0f32; 64]).unwrap();
        let tv = TensorData::from_f32_slice(vec![4, 16], &vec![2.0f32; 64]).unwrap();
        cold.put_page("abc123", 0, 0, tk.clone(), tv.clone())
            .unwrap();
        let (gk, gv) = cold.get_page("abc123", 0, 0).unwrap();
        assert_eq!(gk, tk);
        assert_eq!(gv, tv);
    }
}
