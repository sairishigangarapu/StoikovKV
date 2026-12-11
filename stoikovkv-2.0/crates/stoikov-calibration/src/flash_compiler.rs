//! Generalized Sensitivity-Guided Bitwidth & Placement Compiler (`StoikovFlash`).
//!
//! Generalizes LookAtMyQuant's KL-guided mixed-precision + Flash-Split architecture to ANY
//! model family (MoE, Dense FFN clusters, Looped GQA, Hybrid Mamba-2 + MLA) under a target
//! `(vram_budget_bytes, ram_budget_bytes)` hardware envelope without requiring full retraining.

use serde::{Deserialize, Serialize};
use stoikov_core::{StoikovError, StoikovResult};

/// Universal addressable compute/storage unit across all LLM architectures.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryUnitKind {
    /// Sparse Mixture-of-Experts routed or shared expert (`EKA-1`, `Qwen4-35B-A3B`, `DeepSeek`).
    MoEExpert {
        layer: usize,
        expert_id: usize,
        shared: bool,
    },
    /// Activation-sparse FFN neuron cluster for dense transformers (`Qwen2.5-7B`, `Llama`).
    DenseFfnCluster { layer: usize, cluster_id: usize },
    /// Shared looped transformer core (`Inkling-2-Mini`, reused across all loop passes).
    LoopedCore { block_id: usize },
    /// High-sensitivity attention QKV/O, MoE router gates, embeddings, or LM head.
    AttentionOrRouter { layer: usize },
    /// Fixed-size `O(1)` State-Space Model (Mamba-2) weights/state.
    SsmBlock { layer: usize },
}

/// Precision tier assigned by the KL/Fisher sensitivity compiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrecisionTier {
    /// Tier A: FP16 / INT8 (~1.0–2.0 B/param) for routers, attention, embeddings, LM head.
    Fp16Int8,
    /// Tier B: W4A16 group-128 (~0.56 B/param, ~3.55x smaller than FP16) for hot VRAM units.
    W4A16,
    /// Tier C: W2A16 asymmetric group-64 / Trellis 2-bit (~0.3125 B/param, 6.4x smaller than FP16)
    /// for cold NVMe `pread` units.
    W2A16Cold,
}

impl PrecisionTier {
    /// Effective storage ratio relative to raw FP16 (`2.0 B/param`).
    pub fn bytes_ratio_vs_fp16(self) -> f64 {
        match self {
            PrecisionTier::Fp16Int8 => 0.55, // INT8 row-wise + FP16 norms/scales
            PrecisionTier::W4A16 => 0.28125, // 0.5625 B/param / 2.0 B/param
            PrecisionTier::W2A16Cold => 0.15625, // 0.3125 B/param / 2.0 B/param (6.4x smaller!)
        }
    }

    /// Approximate KL divergence multiplier relative to FP16 when quantizing a unit.
    pub fn kl_distortion_factor(self) -> f64 {
        match self {
            PrecisionTier::Fp16Int8 => 0.01,
            PrecisionTier::W4A16 => 0.12,
            PrecisionTier::W2A16Cold => 0.45,
        }
    }
}

/// Physical memory placement tier under the hardware envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlacementTier {
    PinnedVram,
    HotVramLru,
    PinnedCpuRam,
    ColdNvmePread,
}

/// Calibration profile for a single addressable `MemoryUnit`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryUnitProfile {
    pub unit_id: String,
    pub kind: MemoryUnitKind,
    pub raw_fp16_bytes: usize,
    /// KL divergence `KL(p_ref || p_quant)` or Fisher diagonal sensitivity score (`>= 0`).
    pub kl_sensitivity: f64,
    /// Observed activation probability / Zipf frequency on calibration corpus (`0.0 ..= 1.0`).
    pub activation_freq: f64,
}

impl MemoryUnitProfile {
    pub fn is_always_pinned(&self) -> bool {
        matches!(
            self.kind,
            MemoryUnitKind::AttentionOrRouter { .. }
                | MemoryUnitKind::LoopedCore { .. }
                | MemoryUnitKind::SsmBlock { .. }
                | MemoryUnitKind::MoEExpert { shared: true, .. }
        )
    }
}

/// Compiled assignment for a single `MemoryUnit`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledUnitAssignment {
    pub unit_id: String,
    pub kind: MemoryUnitKind,
    pub precision: PrecisionTier,
    pub placement: PlacementTier,
    pub raw_fp16_bytes: usize,
    pub compressed_bytes: usize,
    pub priority_score: f64,
    pub estimated_kl_contrib: f64,
}

/// Complete compiled hardware-aware Flash-Split plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlashTierPlan {
    pub total_units: usize,
    pub total_fp16_bytes: usize,
    pub compressed_disk_bytes: usize,
    pub resident_vram_bytes: usize,
    pub resident_ram_bytes: usize,
    pub cold_nvme_bytes: usize,
    pub disk_compression_ratio: f64,
    pub vram_compression_ratio: f64,
    pub estimated_total_kl: f64,
    pub needs_distillation_recovery: bool,
    pub assignments: Vec<CompiledUnitAssignment>,
}

/// Compiles a generalized KL-guided mixed-precision + Flash-Split placement plan
/// under `(vram_budget_bytes, ram_budget_bytes)` and `kl_distill_threshold`.
pub fn compile_flash_plan(
    units: &[MemoryUnitProfile],
    vram_budget_bytes: usize,
    ram_budget_bytes: usize,
    kl_distill_threshold: f64,
) -> StoikovResult<FlashTierPlan> {
    if units.is_empty() {
        return Err(StoikovError::Validation(
            "compile_flash_plan: units cannot be empty".into(),
        ));
    }

    let mut assignments = Vec::with_capacity(units.len());
    let mut vram_used = 0usize;
    let mut ram_used = 0usize;
    let mut cold_used = 0usize;
    let mut total_fp16 = 0usize;
    let mut total_kl = 0.0f64;

    // 1. Pin all structurally critical units (Attention, Routers, Shared Experts, Looped Cores, SSM)
    let mut dynamic_indices = Vec::new();
    for (idx, u) in units.iter().enumerate() {
        total_fp16 += u.raw_fp16_bytes;
        if u.is_always_pinned() {
            let prec = match u.kind {
                MemoryUnitKind::AttentionOrRouter { .. } | MemoryUnitKind::SsmBlock { .. } => {
                    PrecisionTier::Fp16Int8
                }
                _ => PrecisionTier::W4A16,
            };
            let comp = ((u.raw_fp16_bytes as f64) * prec.bytes_ratio_vs_fp16()).ceil() as usize;
            let kl_c = u.kl_sensitivity * prec.kl_distortion_factor();
            total_kl += kl_c;
            vram_used += comp;
            assignments.push(CompiledUnitAssignment {
                unit_id: u.unit_id.clone(),
                kind: u.kind.clone(),
                precision: prec,
                placement: PlacementTier::PinnedVram,
                raw_fp16_bytes: u.raw_fp16_bytes,
                compressed_bytes: comp,
                priority_score: f64::INFINITY,
                estimated_kl_contrib: kl_c,
            });
        } else {
            dynamic_indices.push(idx);
        }
    }

    // 2. Rank dynamic units (routed MoE experts or dense FFN clusters) by KL * sqrt(activation_freq) / size
    let mut ranked: Vec<(usize, f64)> = dynamic_indices
        .into_iter()
        .map(|idx| {
            let u = &units[idx];
            let prio = (u.kl_sensitivity.max(1e-6) * u.activation_freq.max(1e-6).sqrt())
                / (u.raw_fp16_bytes.max(1) as f64 / 1e6);
            (idx, prio)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // 3. Allocate greedily into HotVramLru (W4A16) -> PinnedCpuRam (W4A16/W2) -> ColdNvmePread (W2A16Cold)
    for (idx, prio) in ranked {
        let u = &units[idx];
        let w4_bytes = ((u.raw_fp16_bytes as f64) * PrecisionTier::W4A16.bytes_ratio_vs_fp16())
            .ceil() as usize;
        let w2_bytes = ((u.raw_fp16_bytes as f64) * PrecisionTier::W2A16Cold.bytes_ratio_vs_fp16())
            .ceil() as usize;

        let (prec, place, comp) = if vram_used + w4_bytes <= vram_budget_bytes {
            vram_used += w4_bytes;
            (PrecisionTier::W4A16, PlacementTier::HotVramLru, w4_bytes)
        } else if ram_used + w4_bytes <= ram_budget_bytes {
            ram_used += w4_bytes;
            (PrecisionTier::W4A16, PlacementTier::PinnedCpuRam, w4_bytes)
        } else if ram_used + w2_bytes <= ram_budget_bytes {
            ram_used += w2_bytes;
            (
                PrecisionTier::W2A16Cold,
                PlacementTier::PinnedCpuRam,
                w2_bytes,
            )
        } else {
            cold_used += w2_bytes;
            (
                PrecisionTier::W2A16Cold,
                PlacementTier::ColdNvmePread,
                w2_bytes,
            )
        };

        let kl_c = u.kl_sensitivity * prec.kl_distortion_factor() * u.activation_freq.max(0.01);
        total_kl += kl_c;
        assignments.push(CompiledUnitAssignment {
            unit_id: u.unit_id.clone(),
            kind: u.kind.clone(),
            precision: prec,
            placement: place,
            raw_fp16_bytes: u.raw_fp16_bytes,
            compressed_bytes: comp,
            priority_score: prio,
            estimated_kl_contrib: kl_c,
        });
    }

    let compressed_disk = vram_used + ram_used + cold_used;
    let disk_ratio = total_fp16 as f64 / compressed_disk.max(1) as f64;
    let vram_ratio = total_fp16 as f64 / vram_used.max(1) as f64;

    Ok(FlashTierPlan {
        total_units: units.len(),
        total_fp16_bytes: total_fp16,
        compressed_disk_bytes: compressed_disk,
        resident_vram_bytes: vram_used,
        resident_ram_bytes: ram_used,
        cold_nvme_bytes: cold_used,
        disk_compression_ratio: disk_ratio,
        vram_compression_ratio: vram_ratio,
        estimated_total_kl: total_kl,
        needs_distillation_recovery: total_kl > kl_distill_threshold,
        assignments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_49gb_eka1_into_8gb_rtx4060_envelope() {
        let mut units = Vec::new();
        // 6 MLA attention layers + 23 Mamba-2 SSM layers
        for l in 0..6 {
            units.push(MemoryUnitProfile {
                unit_id: format!("mla_l{l}"),
                kind: MemoryUnitKind::AttentionOrRouter { layer: l },
                raw_fp16_bytes: 32_000_000,
                kl_sensitivity: 0.9,
                activation_freq: 1.0,
            });
        }
        for l in 0..23 {
            units.push(MemoryUnitProfile {
                unit_id: format!("mamba_l{l}"),
                kind: MemoryUnitKind::SsmBlock { layer: l },
                raw_fp16_bytes: 40_000_000,
                kl_sensitivity: 0.85,
                activation_freq: 1.0,
            });
            // 2 shared experts + 128 routed experts (Zipf skewed)
            for s in 0..2 {
                units.push(MemoryUnitProfile {
                    unit_id: format!("l{l}_shared_{s}"),
                    kind: MemoryUnitKind::MoEExpert {
                        layer: l,
                        expert_id: s,
                        shared: true,
                    },
                    raw_fp16_bytes: 15_000_000,
                    kl_sensitivity: 0.7,
                    activation_freq: 1.0,
                });
            }
            for e in 0..128 {
                let zipf = 1.0 / ((e + 1) as f64).powf(1.1);
                units.push(MemoryUnitProfile {
                    unit_id: format!("l{l}_exp_{e}"),
                    kind: MemoryUnitKind::MoEExpert {
                        layer: l,
                        expert_id: e,
                        shared: false,
                    },
                    raw_fp16_bytes: 15_000_000,
                    kl_sensitivity: 0.1 + 0.4 * zipf,
                    activation_freq: zipf,
                });
            }
        }

        // 5.5 GiB usable VRAM on 8 GiB RTX 4060 + 4.0 GiB pinned CPU RAM -> cold tail spills to NVMe W2
        let plan = compile_flash_plan(&units, 5_500_000_000, 4_000_000_000, 5.0).unwrap();
        assert!(plan.total_fp16_bytes > 45_000_000_000);
        assert!(plan.resident_vram_bytes <= 5_500_000_000);
        assert!(plan.disk_compression_ratio > 3.2);
        assert!(plan.vram_compression_ratio > 8.0);
        assert!(plan.cold_nvme_bytes > 0);
    }
}
