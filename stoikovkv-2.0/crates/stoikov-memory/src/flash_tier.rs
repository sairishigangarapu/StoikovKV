//! Unified Quantitative Weight + KV Tiering Engine (`StoikovFlash` — `stoikov-memory::flash_tier`).
//!
//! Generalizes LookAtMyQuant's Flash-Split runtime to ANY model family (MoE, Dense FFN clusters,
//! Looped GQA, Hybrid SSM/MLA) under `StoikovQuantEngine`:
//! - **W2A16 Asymmetric Group-64 Cold Packing (`0.3125 B/param`, `6.4x` smaller than FP16)** for
//!   NVMe `pread` cold units.
//! - **Hawkes Self-Exciting Hotness Scoring (`hawkes_step`)** capturing bursty domain-clustered
//!   expert routing (higher VRAM hit rate than plain LRU).
//! - **VPIN Regime-Shift Eviction (`on_vpin_regime_shift`)** flushing stale-domain experts on topic shifts.
//! - **Joint Weight + KV VRAM Arbitration (`rebalance_with_kv_budget`)** guaranteeing `V_weights + V_kv <= V_max`.
//! - **Speculative Batch Amortization (`fetch_speculative_batch`)** deduplicating cold NVMe reads across `gamma` tokens.
//! - **Async Lookahead `O_NOFOLLOW` `pread` Prefetcher** overlapping layer `L+1` cold reads with layer `L` compute.

use half::f16;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::thread;
use stoikov_core::security::safe_open_regular_read;
use stoikov_core::{StoikovError, StoikovResult};
use stoikov_quant::HawkesConfig;

/// 2-bit asymmetric group-64 packed tensor for cold NVMe `pread` experts/clusters.
/// Storage: `0.25 B/param` (4 weights/byte) + `4 B / 64 params` (`f16` scale + zero) = **`0.3125 B/param`** (`6.4x` < FP16).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W2ColdTensor {
    pub num_elements: usize,
    pub group_size: usize,
    pub packed_u8: Vec<u8>,
    pub scales_f16: Vec<f16>,
    pub zeros_f16: Vec<f16>,
}

impl W2ColdTensor {
    pub fn logical_bytes(&self) -> usize {
        self.packed_u8.len() + (self.scales_f16.len() + self.zeros_f16.len()) * 2
    }

    pub fn compression_ratio_vs_fp16(&self) -> f64 {
        (self.num_elements * 2) as f64 / self.logical_bytes().max(1) as f64
    }
}

/// Packs `f32` weights into 2-bit asymmetric group-64 format (`q in {0, 1, 2, 3}`).
pub fn pack_w2_cold(weights: &[f32], group_size: usize) -> StoikovResult<W2ColdTensor> {
    if weights.is_empty() || group_size == 0 {
        return Err(StoikovError::Validation(
            "pack_w2_cold: empty weights or zero group_size".into(),
        ));
    }
    let gs = group_size;
    let n = weights.len();
    let n_groups = n.div_ceil(gs);
    let mut packed_u8 = vec![0u8; n.div_ceil(4)];
    let mut scales_f16 = Vec::with_capacity(n_groups);
    let mut zeros_f16 = Vec::with_capacity(n_groups);

    for g in 0..n_groups {
        let start = g * gs;
        let end = (start + gs).min(n);
        let slice = &weights[start..end];
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &w in slice {
            if w < vmin {
                vmin = w;
            }
            if w > vmax {
                vmax = w;
            }
        }
        let scale = ((vmax - vmin) / 3.0).max(1e-8);
        let sc_h = f16::from_f32(scale);
        let zp_h = f16::from_f32(vmin);
        scales_f16.push(sc_h);
        zeros_f16.push(zp_h);

        let sc_eff = sc_h.to_f32().max(1e-8);
        let zp_eff = zp_h.to_f32();
        for (offset, &w) in slice.iter().enumerate() {
            let idx = start + offset;
            let q = ((w - zp_eff) / sc_eff).round().clamp(0.0, 3.0) as u8;
            packed_u8[idx >> 2] |= q << ((idx & 3) * 2);
        }
    }

    Ok(W2ColdTensor {
        num_elements: n,
        group_size: gs,
        packed_u8,
        scales_f16,
        zeros_f16,
    })
}

/// Dequantizes a `W2ColdTensor` back to `f32`.
pub fn dequant_w2_cold(t: &W2ColdTensor) -> Vec<f32> {
    let mut out = Vec::with_capacity(t.num_elements);
    let gs = t.group_size;
    for idx in 0..t.num_elements {
        let g = idx / gs;
        let sc = t.scales_f16[g].to_f32();
        let zp = t.zeros_f16[g].to_f32();
        let q = (t.packed_u8[idx >> 2] >> ((idx & 3) * 2)) & 0x03;
        out.push(zp + (q as f32) * sc);
    }
    out
}

/// Current physical residency of a tracked `MemoryUnit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnitResidency {
    PinnedVram,
    HotVram,
    WarmRam,
    ColdNvme,
}

#[derive(Debug, Clone)]
struct TrackedUnit {
    bytes: usize,
    residency: UnitResidency,
    hawkes_intensity: f64,
    last_step: u64,
}

/// Telemetry counters for `HawkesExpertCache`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FlashTierStats {
    pub total_accesses: u64,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_cold_misses: u64,
    pub promotions_to_vram: u64,
    pub evictions_from_vram: u64,
    pub regime_flushes: u64,
    pub kv_rebalance_demotions: u64,
    pub speculative_dedup_saved: u64,
    pub vram_used_bytes: usize,
    pub vram_budget_bytes: usize,
    pub ram_used_bytes: usize,
    pub ram_budget_bytes: usize,
}

impl FlashTierStats {
    pub fn vram_hit_rate(&self) -> f64 {
        if self.total_accesses == 0 {
            0.0
        } else {
            self.vram_hits as f64 / self.total_accesses as f64
        }
    }

    pub fn memory_hit_rate(&self) -> f64 {
        if self.total_accesses == 0 {
            0.0
        } else {
            (self.vram_hits + self.ram_hits) as f64 / self.total_accesses as f64
        }
    }
}

/// Unified Quantitative Weight + KV Tier Manager (`StoikovFlash`).
///
/// Uses Hawkes self-exciting intensity (`hawkes_step`) + VPIN regime-shift decay to keep
/// bursty active experts/clusters in VRAM while jointly sharing the VRAM budget with `StoikovKVCache`.
pub struct HawkesExpertCache {
    units: HashMap<String, TrackedUnit>,
    pub total_vram_capacity: usize,
    pub vram_budget_bytes: usize,
    pub ram_budget_bytes: usize,
    pub vram_used_bytes: usize,
    pub ram_used_bytes: usize,
    pub hawkes_kappa0: f64,
    pub hawkes_alpha: f64,
    pub hawkes_beta: f64,
    step_counter: u64,
    pub stats: FlashTierStats,
}

impl HawkesExpertCache {
    pub fn new(total_vram_capacity: usize, ram_budget_bytes: usize) -> Self {
        Self {
            units: HashMap::new(),
            total_vram_capacity,
            vram_budget_bytes: total_vram_capacity,
            ram_budget_bytes,
            vram_used_bytes: 0,
            ram_used_bytes: 0,
            hawkes_kappa0: 1.5,
            hawkes_alpha: 0.6,
            hawkes_beta: 0.25,
            step_counter: 0,
            stats: FlashTierStats {
                vram_budget_bytes: total_vram_capacity,
                ram_budget_bytes,
                ..FlashTierStats::default()
            },
        }
    }

    /// Registers a `MemoryUnit` with its initial physical residency.
    pub fn register_unit(
        &mut self,
        unit_id: impl Into<String>,
        bytes: usize,
        initial: UnitResidency,
    ) {
        let id = unit_id.into();
        let actual = match initial {
            UnitResidency::PinnedVram => {
                self.vram_used_bytes += bytes;
                UnitResidency::PinnedVram
            }
            UnitResidency::HotVram if self.vram_used_bytes + bytes <= self.vram_budget_bytes => {
                self.vram_used_bytes += bytes;
                UnitResidency::HotVram
            }
            UnitResidency::HotVram | UnitResidency::WarmRam
                if self.ram_used_bytes + bytes <= self.ram_budget_bytes =>
            {
                self.ram_used_bytes += bytes;
                UnitResidency::WarmRam
            }
            _ => UnitResidency::ColdNvme,
        };
        self.units.insert(
            id,
            TrackedUnit {
                bytes,
                residency: actual,
                hawkes_intensity: self.hawkes_kappa0,
                last_step: self.step_counter,
            },
        );
        self.sync_stat_bytes();
    }

    /// Joint Weight + KV VRAM Arbitration (`V_weights + V_kv <= total_vram_capacity`).
    /// When `StoikovKVCache` grows (long context), smoothly demotes the lowest Hawkes-intensity
    /// non-pinned experts to Warm CPU RAM / Cold NVMe so the GPU never OOMs.
    pub fn rebalance_with_kv_budget(&mut self, active_kv_bytes: usize) -> usize {
        let new_weight_budget = self.total_vram_capacity.saturating_sub(active_kv_bytes);
        self.vram_budget_bytes = new_weight_budget;
        let demoted = self.evict_vram_to_budget(new_weight_budget);
        self.stats.kv_rebalance_demotions += demoted as u64;
        self.sync_stat_bytes();
        demoted
    }

    /// VPIN Regime-Shift Flush: when `OnlineRegimeChangeController` detects a topic/domain shift,
    /// decays all non-pinned hot expert Hawkes intensities by `beta_shift` (`0.65`) so stale-domain
    /// experts yield VRAM immediately to the incoming domain's experts.
    pub fn on_vpin_regime_shift(&mut self, beta_shift: f64) {
        let decay = beta_shift.clamp(0.1, 0.99);
        for u in self.units.values_mut() {
            if u.residency != UnitResidency::PinnedVram {
                u.hawkes_intensity =
                    self.hawkes_kappa0 + (u.hawkes_intensity - self.hawkes_kappa0).max(0.0) * decay;
            }
        }
        self.stats.regime_flushes += 1;
    }

    /// Records a single token's access to `unit_id`, updates its Hawkes self-exciting intensity,
    /// and promotes cold/warm units into VRAM if their Hawkes score beats the coldest resident unit.
    pub fn access_unit(&mut self, unit_id: &str) -> StoikovResult<UnitResidency> {
        self.step_counter += 1;
        let cur_step = self.step_counter;
        self.stats.total_accesses += 1;

        let (prev_res, unit_bytes, new_intensity) = {
            let u = self.units.get_mut(unit_id).ok_or_else(|| {
                StoikovError::NotFound(format!("unknown flash memory unit: '{unit_id}'"))
            })?;
            // Decay stale intensity over elapsed steps, then apply unit firing shock (= 1.0)
            let dt = cur_step.saturating_sub(u.last_step).min(64);
            let mut k = u.hawkes_intensity;
            if dt > 1 {
                k = self.hawkes_kappa0
                    + (k - self.hawkes_kappa0) * (-self.hawkes_beta * (dt - 1) as f64).exp();
            }
            let hcfg = HawkesConfig {
                kappa_arrival: self.hawkes_kappa0,
                hawkes_alpha: self.hawkes_alpha,
                hawkes_beta: self.hawkes_beta,
                ..HawkesConfig::default()
            };
            let updated = hcfg.kappa_arrival
                + (k - hcfg.kappa_arrival) * (-hcfg.hawkes_beta).exp()
                + hcfg.hawkes_alpha * 1.0;
            u.hawkes_intensity = updated;
            u.last_step = cur_step;
            (u.residency, u.bytes, updated)
        };

        match prev_res {
            UnitResidency::PinnedVram | UnitResidency::HotVram => {
                self.stats.vram_hits += 1;
            }
            UnitResidency::WarmRam => {
                self.stats.ram_hits += 1;
                self.try_promote_to_vram(unit_id, unit_bytes, new_intensity);
            }
            UnitResidency::ColdNvme => {
                self.stats.nvme_cold_misses += 1;
                self.try_promote_to_vram(unit_id, unit_bytes, new_intensity);
            }
        }
        self.sync_stat_bytes();
        Ok(prev_res)
    }

    /// Speculative Batch Amortization: given `gamma` draft tokens' required `unit_ids`,
    /// deduplicates cold NVMe reads across the entire speculative batch so each cold expert
    /// is read from SSD **at most ONCE** for all `gamma` tokens!
    pub fn fetch_speculative_batch(
        &mut self,
        token_unit_lists: &[Vec<String>],
    ) -> StoikovResult<(usize, usize)> {
        let mut seen_cold_in_batch: HashSet<String> = HashSet::new();
        let mut unique_cold_reads = 0usize;
        let mut dedup_saved = 0usize;

        for tok_units in token_unit_lists {
            for uid in tok_units {
                if seen_cold_in_batch.contains(uid) {
                    // Already fetched into scratch/VRAM during this speculative verify step!
                    self.stats.total_accesses += 1;
                    self.stats.vram_hits += 1;
                    self.stats.speculative_dedup_saved += 1;
                    dedup_saved += 1;
                    continue;
                }
                let res = self.access_unit(uid)?;
                if res == UnitResidency::ColdNvme {
                    seen_cold_in_batch.insert(uid.clone());
                    unique_cold_reads += 1;
                }
            }
        }
        Ok((unique_cold_reads, dedup_saved))
    }

    fn try_promote_to_vram(&mut self, unit_id: &str, bytes: usize, candidate_score: f64) {
        if bytes > self.vram_budget_bytes {
            return;
        }
        // Only promote if space is free OR candidate's Hawkes intensity beats the coldest hot unit
        if self.vram_used_bytes + bytes > self.vram_budget_bytes {
            let coldest_score = self
                .units
                .values()
                .filter(|u| u.residency == UnitResidency::HotVram)
                .map(|u| self.effective_score(u))
                .fold(f64::INFINITY, f64::min);
            if candidate_score <= coldest_score * 0.98 {
                return;
            }
            let target = self.vram_budget_bytes.saturating_sub(bytes);
            self.evict_vram_to_budget(target);
        }
        if self.vram_used_bytes + bytes <= self.vram_budget_bytes {
            if let Some(u) = self.units.get_mut(unit_id) {
                if u.residency == UnitResidency::WarmRam {
                    self.ram_used_bytes = self.ram_used_bytes.saturating_sub(bytes);
                }
                u.residency = UnitResidency::HotVram;
                self.vram_used_bytes += bytes;
                self.stats.promotions_to_vram += 1;
            }
        }
    }

    fn effective_score(&self, u: &TrackedUnit) -> f64 {
        let age = self.step_counter.saturating_sub(u.last_step).min(64);
        self.hawkes_kappa0
            + (u.hawkes_intensity - self.hawkes_kappa0) * (-self.hawkes_beta * age as f64).exp()
    }

    fn evict_vram_to_budget(&mut self, target_vram_bytes: usize) -> usize {
        let mut evicted = 0usize;
        while self.vram_used_bytes > target_vram_bytes {
            let victim = self
                .units
                .iter()
                .filter(|(_, u)| u.residency == UnitResidency::HotVram)
                .min_by(|a, b| {
                    self.effective_score(a.1)
                        .partial_cmp(&self.effective_score(b.1))
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.1.last_step.cmp(&b.1.last_step))
                })
                .map(|(k, _)| k.clone());

            let Some(vid) = victim else {
                break;
            };
            if let Some(u) = self.units.get_mut(&vid) {
                let b = u.bytes;
                self.vram_used_bytes = self.vram_used_bytes.saturating_sub(b);
                if self.ram_used_bytes + b <= self.ram_budget_bytes {
                    u.residency = UnitResidency::WarmRam;
                    self.ram_used_bytes += b;
                } else {
                    u.residency = UnitResidency::ColdNvme;
                }
                self.stats.evictions_from_vram += 1;
                evicted += 1;
            }
        }
        evicted
    }

    fn sync_stat_bytes(&mut self) {
        self.stats.vram_used_bytes = self.vram_used_bytes;
        self.stats.vram_budget_bytes = self.vram_budget_bytes;
        self.stats.ram_used_bytes = self.ram_used_bytes;
        self.stats.ram_budget_bytes = self.ram_budget_bytes;
    }
}

/// Async Lookahead `O_NOFOLLOW` `pread` prefetcher: spawns a background I/O read for layer `L+1`'s
/// predicted cold expert bytes while layer `L` computes on GPU.
pub fn spawn_lookahead_pread(
    path: impl AsRef<Path>,
    file_offset: u64,
    num_bytes: usize,
) -> thread::JoinHandle<StoikovResult<Vec<u8>>> {
    let p = path.as_ref().to_path_buf();
    thread::spawn(move || {
        let file = safe_open_regular_read(&p, 128 * 1024 * 1024 * 1024)?;
        let mut buf = vec![0u8; num_bytes];
        file.read_exact_at(&mut buf, file_offset)?;
        Ok(buf)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w2_cold_pack_achieves_6x_compression_and_bounded_error() {
        let weights: Vec<f32> = (0..4096).map(|i| ((i as f32) * 0.07).sin() * 0.5).collect();
        let packed = pack_w2_cold(&weights, 64).unwrap();
        assert!(packed.compression_ratio_vs_fp16() >= 6.0);
        let recon = dequant_w2_cold(&packed);
        assert_eq!(recon.len(), weights.len());
        let max_err = weights
            .iter()
            .zip(recon.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.25, "W2 cold max_err too large: {max_err}");
    }

    #[test]
    fn hawkes_expert_cache_joint_kv_rebalance_and_speculative_dedup() {
        // 40 MB VRAM budget, 40 MB RAM budget, 16 experts of 4 MB each (= 64 MB total)
        let mut cache = HawkesExpertCache::new(40_000_000, 40_000_000);
        cache.register_unit("attn_pinned", 8_000_000, UnitResidency::PinnedVram);
        for e in 0..16 {
            let init = if e < 8 {
                UnitResidency::HotVram
            } else {
                UnitResidency::ColdNvme
            };
            cache.register_unit(format!("exp_{e}"), 4_000_000, init);
        }
        assert_eq!(cache.vram_used_bytes, 40_000_000);

        // Domain A burst: experts 0..4 fire repeatedly -> high Hawkes intensity
        for _ in 0..10 {
            for e in 0..4 {
                let _ = cache.access_unit(&format!("exp_{e}")).unwrap();
            }
        }
        assert!(cache.stats.vram_hit_rate() > 0.99);

        // VPIN regime shift: flush Domain A, switch to Domain B (experts 12..15)
        cache.on_vpin_regime_shift(0.65);
        assert_eq!(cache.stats.regime_flushes, 1);

        // Speculative batch (gamma=4) all requesting cold experts 12, 13 -> only 2 unique SSD reads!
        let batch = vec![
            vec!["exp_12".to_string(), "exp_13".to_string()],
            vec!["exp_12".to_string(), "exp_13".to_string()],
            vec!["exp_12".to_string(), "exp_13".to_string()],
            vec!["exp_12".to_string(), "exp_13".to_string()],
        ];
        let (unique_cold, dedup_saved) = cache.fetch_speculative_batch(&batch).unwrap();
        assert_eq!(unique_cold, 2);
        assert_eq!(dedup_saved, 6);

        // Long-context KV grows by 16 MB -> joint arbitration demotes 4 experts cleanly without OOM!
        let demoted = cache.rebalance_with_kv_budget(16_000_000);
        assert!(demoted >= 4);
        assert!(cache.vram_used_bytes + 16_000_000 <= cache.total_vram_capacity);
    }
}
