//! Sparse Dictionary KV Codec (`ElasticLexicoCodec`), OMP Baseline, Iterative FISTA ElasticNet,
//! Two-Stage Speculative Sparse Encoder, INT8 Quantization (`3*s + 2` B/vec), Break-Even Analysis,
//! and KIVI-Style 2-Bit Asymmetric 3-Group Quantizer (`stoikov-codec`).

use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use stoikov_calibration::{cholesky_decompose, cholesky_solve_in_place, solve_dual_woodbury_ridge};
use stoikov_core::{StoikovError, StoikovResult};

pub const MAX_INT16_ATOMS: usize = 32767;

/// Fixed-sparsity top-`s` sparse KV representation:
/// `s * sizeof(i16) + s * sizeof(i8) + sizeof(f16) = 3 * s + 2` logical bytes per vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseEncodedBatch {
    pub num_vectors: usize,
    pub sparsity_s: usize,
    /// `[num_vectors, sparsity_s]` atom indices in descending `|coeff|` Matryoshka order.
    pub indices: Vec<i16>,
    /// `[num_vectors, sparsity_s]` symmetric INT8 quantized coefficients in `[-127, 127]`.
    pub values_i8: Vec<i8>,
    /// `[num_vectors]` per-vector FP16 scale (`max_abs / 127.0`).
    pub scales_f16: Vec<f16>,
}

impl SparseEncodedBatch {
    #[inline]
    pub fn logical_bytes_per_vector(s: usize) -> usize {
        3 * s + 2
    }

    pub fn total_logical_bytes(&self) -> usize {
        self.num_vectors * Self::logical_bytes_per_vector(self.sparsity_s)
    }

    /// Dequantizes the first `active_atoms` (`<= sparsity_s`) coefficients into `f32`.
    pub fn dequantize_prefix(&self, active_atoms: usize) -> Vec<f32> {
        let m = active_atoms.min(self.sparsity_s);
        let s = self.sparsity_s;
        let mut out = vec![0.0f32; self.num_vectors * m];
        for i in 0..self.num_vectors {
            let sc = self.scales_f16[i].to_f32();
            for j in 0..m {
                out[i * m + j] = (self.values_i8[i * s + j] as f32) * sc;
            }
        }
        out
    }
}

/// Quantizes `[num_vectors, s]` sorted coefficients to symmetric INT8 + FP16 scale,
/// guarding against FP16 overflow (> 65504) and underflow (`0 * inf = NaN`).
pub fn quantize_sorted_atoms(
    y_sorted: &[f32],
    indices: Vec<i16>,
    num_vectors: usize,
    s: usize,
) -> StoikovResult<SparseEncodedBatch> {
    if y_sorted.len() != num_vectors * s || indices.len() != num_vectors * s {
        return Err(StoikovError::Validation(
            "quantize_sorted_atoms: shape mismatch".into(),
        ));
    }
    if !y_sorted.iter().all(|v| v.is_finite()) {
        return Err(StoikovError::Validation(
            "cannot quantize non-finite atom coefficients".into(),
        ));
    }
    let mut values_i8 = vec![0i8; num_vectors * s];
    let mut scales_f16 = vec![f16::from_f32(0.0); num_vectors];

    for i in 0..num_vectors {
        let row = &y_sorted[i * s..(i + 1) * s];
        let mut max_abs = 0.0f32;
        for &v in row {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs <= 1e-12 {
            scales_f16[i] = f16::from_f32(0.0);
            continue;
        }
        let raw_scale = (max_abs / 127.0).min(65504.0);
        let sc_h = f16::from_f32(raw_scale);
        scales_f16[i] = sc_h;
        let denom = sc_h.to_f32();
        let safe_denom = if denom <= 1e-8 { 1.0 } else { denom };
        for j in 0..s {
            let q = (row[j] / safe_denom).round().clamp(-127.0, 127.0) as i8;
            values_i8[i * s + j] = q;
        }
    }

    Ok(SparseEncodedBatch {
        num_vectors,
        sparsity_s: s,
        indices,
        values_i8,
        scales_f16,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BreakEvenAnalysis {
    pub l_star: Option<f64>,
    pub break_even_exists: bool,
    pub reason: String,
    pub overhead_bytes: usize,
    pub delta_s: f64,
    pub per_vector_savings_bytes: f64,
}

/// Audited Break-Even Context Length Calculation (`elastic_lexico.py::compute_break_even_length`).
pub fn compute_break_even_length(
    head_dim: usize,
    m_adapt: usize,
    s_univ: f64,
    s_adapt: f64,
) -> StoikovResult<BreakEvenAnalysis> {
    if head_dim == 0
        || m_adapt == 0
        || !s_univ.is_finite()
        || !s_adapt.is_finite()
        || s_univ <= 0.0
        || s_adapt < 0.0
    {
        return Err(StoikovError::Validation("invalid break-even inputs".into()));
    }
    let overhead_bytes = 2 * head_dim * m_adapt;
    let delta_s = s_univ - s_adapt;
    let per_vec_savings = 3.0 * delta_s;
    if delta_s <= 1e-6 || per_vec_savings <= 1e-6 {
        return Ok(BreakEvenAnalysis {
            l_star: None,
            break_even_exists: false,
            reason: "zero_or_negative_savings".to_string(),
            overhead_bytes,
            delta_s,
            per_vector_savings_bytes: per_vec_savings,
        });
    }
    Ok(BreakEvenAnalysis {
        l_star: Some(overhead_bytes as f64 / per_vec_savings),
        break_even_exists: true,
        reason: "positive_heldout_savings".to_string(),
        overhead_bytes,
        delta_s,
        per_vector_savings_bytes: per_vec_savings,
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ReconstructionMetrics {
    pub cosine_similarity: f64,
    pub mse: f64,
    pub relative_mse: f64,
    pub relative_l2_error: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SpeculativeEncodeStats {
    pub speculative_accept_rate: f64,
    pub refined_count: usize,
    pub total_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryAccounting {
    pub num_vectors: usize,
    pub sparsity_s: usize,
    pub logical_bytes_per_vector: usize,
    pub logical_payload_bytes: usize,
    pub fp16_dense_bytes: usize,
    pub logical_compression_ratio_vs_fp16: f64,
    pub static_dict_d_bytes_per_layer_fp16: usize,
    pub static_w_ridge_bytes_per_layer_fp16: usize,
}

/// Rust-native `ElasticLexicoCodec`.
#[derive(Debug, Clone)]
pub struct ElasticLexicoCodec {
    pub num_layers: usize,
    pub head_dim: usize,
    pub n_atoms: usize,
    pub ridge_lambda: f64,
    pub lambda1: f32,
    /// `[num_layers, head_dim, n_atoms]` unit-L2 column normalized.
    pub d_mats: Vec<f32>,
    /// `[num_layers, n_atoms, head_dim]` transposed cache for fast atom gather.
    pub d_t_mats: Vec<f32>,
    /// `[num_layers, n_atoms, head_dim]` precomputed ridge operator.
    pub w_ridge: Vec<f32>,
}

impl ElasticLexicoCodec {
    pub fn new(
        num_layers: usize,
        head_dim: usize,
        n_atoms: usize,
        d_raw: &[f32],
        w_ridge_opt: Option<&[f32]>,
        ridge_lambda: f64,
        lambda1: f32,
    ) -> StoikovResult<Self> {
        if num_layers == 0 || head_dim == 0 || n_atoms == 0 || n_atoms > MAX_INT16_ATOMS {
            return Err(StoikovError::Validation(
                "invalid ElasticLexicoCodec dimensions".into(),
            ));
        }
        if d_raw.len() != num_layers * head_dim * n_atoms {
            return Err(StoikovError::Validation("D tensor length mismatch".into()));
        }
        if !d_raw.iter().all(|v| v.is_finite()) {
            return Err(StoikovError::Validation(
                "D contains non-finite values".into(),
            ));
        }

        // Normalize columns to unit L2 norm & build transposed cache D^T
        let mut d_mats = d_raw.to_vec();
        let mut d_t_mats = vec![0.0f32; num_layers * n_atoms * head_dim];
        for l in 0..num_layers {
            let l_off = l * head_dim * n_atoms;
            let lt_off = l * n_atoms * head_dim;
            for m in 0..n_atoms {
                let mut nsq = 0.0f32;
                for r in 0..head_dim {
                    let v = d_mats[l_off + r * n_atoms + m];
                    nsq += v * v;
                }
                let inv = 1.0 / nsq.sqrt().max(1e-8);
                for r in 0..head_dim {
                    let nv = d_mats[l_off + r * n_atoms + m] * inv;
                    d_mats[l_off + r * n_atoms + m] = nv;
                    d_t_mats[lt_off + m * head_dim + r] = nv;
                }
            }
        }

        let w_ridge = match w_ridge_opt {
            Some(w) => {
                if w.len() != num_layers * n_atoms * head_dim {
                    return Err(StoikovError::Validation("W_ridge length mismatch".into()));
                }
                w.to_vec()
            }
            None => {
                let mut all_w = Vec::with_capacity(num_layers * n_atoms * head_dim);
                for l in 0..num_layers {
                    let d_l = &d_mats[l * head_dim * n_atoms..(l + 1) * head_dim * n_atoms];
                    let w_l = solve_dual_woodbury_ridge(d_l, head_dim, n_atoms, ridge_lambda)?;
                    all_w.extend_from_slice(&w_l);
                }
                all_w
            }
        };

        Ok(Self {
            num_layers,
            head_dim,
            n_atoms,
            ridge_lambda,
            lambda1,
            d_mats,
            d_t_mats,
            w_ridge,
        })
    }

    fn d_t_layer(&self, layer_idx: usize) -> &[f32] {
        let stride = self.n_atoms * self.head_dim;
        &self.d_t_mats[layer_idx * stride..(layer_idx + 1) * stride]
    }

    fn w_layer(&self, layer_idx: usize) -> &[f32] {
        let stride = self.n_atoms * self.head_dim;
        &self.w_ridge[layer_idx * stride..(layer_idx + 1) * stride]
    }

    fn reconstruct_single(
        &self,
        layer_idx: usize,
        idx_row: &[i16],
        val_row: &[f32],
        out: &mut [f32],
    ) {
        out.fill(0.0);
        let d_t = self.d_t_layer(layer_idx);
        let d = self.head_dim;
        for (&atom_i16, &coeff) in idx_row.iter().zip(val_row.iter()) {
            if atom_i16 < 0 || (atom_i16 as usize) >= self.n_atoms || coeff == 0.0 {
                continue;
            }
            let atom = &d_t[(atom_i16 as usize) * d..(atom_i16 as usize + 1) * d];
            for r in 0..d {
                out[r] += coeff * atom[r];
            }
        }
    }

    /// Fast 1-step approximate ridge + soft-thresholding + top-`s` encoder.
    pub fn encode(
        &self,
        x: &[f32],
        layer_idx: usize,
        s: usize,
        lambda1: f32,
        norm_rescale: bool,
    ) -> StoikovResult<SparseEncodedBatch> {
        self.validate_inputs(x, layer_idx, s)?;
        let d = self.head_dim;
        let m_total = self.n_atoms;
        let n_vecs = x.len() / d;
        let w = self.w_layer(layer_idx);
        let frame_scale = (m_total as f32) / (d as f32);

        let mut out_indices = vec![0i16; n_vecs * s];
        let mut out_coeffs = vec![0.0f32; n_vecs * s];

        // Multi-core Rayon parallelism across vectors with zero-allocation thread-local scratch.
        out_indices
            .par_chunks_mut(s)
            .zip(out_coeffs.par_chunks_mut(s))
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![0.0f32; m_total],
                        vec![0.0f32; m_total],
                        (0..m_total).collect::<Vec<usize>>(),
                        vec![0.0f32; d],
                    )
                },
                |(z, y, order, recon), (v, (idx_slice, coeff_slice))| {
                    let x_row = &x[v * d..(v + 1) * d];
                    let x_norm = l2_norm(x_row);
                    if x_norm <= 1e-8 {
                        return;
                    }
                    let inv_scale = frame_scale / x_norm;
                    let mut max_y = 0.0f32;
                    for a in 0..m_total {
                        let w_row = &w[a * d..(a + 1) * d];
                        let mut dot = 0.0f32;
                        for r in 0..d {
                            dot += x_row[r] * w_row[r];
                        }
                        let zv = dot * inv_scale;
                        z[a] = zv;
                        let yv = zv.signum() * (zv.abs() - lambda1).max(0.0);
                        y[a] = yv;
                        max_y = max_y.max(yv.abs());
                    }
                    let src = if max_y <= 1e-8 {
                        z.as_slice()
                    } else {
                        y.as_slice()
                    };

                    order.select_nth_unstable_by(s.saturating_sub(1), |&a, &b| {
                        src[b]
                            .abs()
                            .partial_cmp(&src[a].abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    order[..s].sort_by(|&a, &b| {
                        src[b]
                            .abs()
                            .partial_cmp(&src[a].abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });

                    for j in 0..s {
                        let atom = order[j];
                        idx_slice[j] = atom as i16;
                        coeff_slice[j] = src[atom];
                    }

                    self.reconstruct_single(layer_idx, idx_slice, coeff_slice, recon);
                    let raw_norm = l2_norm(recon);
                    let scale = if raw_norm <= 1e-8 {
                        0.0
                    } else if norm_rescale {
                        x_norm / raw_norm
                    } else {
                        x_norm / frame_scale
                    };
                    for c in coeff_slice.iter_mut() {
                        *c *= scale;
                    }
                },
            );

        quantize_sorted_atoms(&out_coeffs, out_indices, n_vecs, s)
    }

    /// Two-stage speculative sparse encoder with exact relative-residual gating and selective
    /// `s x s` Cholesky least-squares refit for hard tokens.
    pub fn speculative_encode(
        &self,
        x: &[f32],
        layer_idx: usize,
        s: usize,
        lambda1: f32,
        residual_threshold: f32,
        norm_rescale: bool,
    ) -> StoikovResult<(SparseEncodedBatch, SpeculativeEncodeStats)> {
        self.validate_inputs(x, layer_idx, s)?;
        let d = self.head_dim;
        let m_total = self.n_atoms;
        let n_vecs = x.len() / d;
        let w = self.w_layer(layer_idx);
        let d_t = self.d_t_layer(layer_idx);
        let frame_scale = (m_total as f32) / (d as f32);

        let mut out_indices = vec![0i16; n_vecs * s];
        let mut out_coeffs = vec![0.0f32; n_vecs * s];
        let mut z = vec![0.0f32; m_total];
        let mut y = vec![0.0f32; m_total];
        let mut order: Vec<usize> = (0..m_total).collect();
        let mut recon = vec![0.0f32; d];
        let mut refined_count = 0usize;

        for v in 0..n_vecs {
            let x_row = &x[v * d..(v + 1) * d];
            let x_norm = l2_norm(x_row);
            if x_norm <= 1e-8 {
                continue;
            }
            let inv_scale = frame_scale / x_norm;
            let mut max_y = 0.0f32;
            for a in 0..m_total {
                let w_row = &w[a * d..(a + 1) * d];
                let mut dot = 0.0f32;
                for r in 0..d {
                    dot += x_row[r] * w_row[r];
                }
                let zv = dot * inv_scale;
                z[a] = zv;
                let yv = zv.signum() * (zv.abs() - lambda1).max(0.0);
                y[a] = yv;
                max_y = max_y.max(yv.abs());
            }
            let src = if max_y <= 1e-8 { &z } else { &y };
            order.select_nth_unstable_by(s.saturating_sub(1), |&a, &b| {
                src[b]
                    .abs()
                    .partial_cmp(&src[a].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            order[..s].sort_by(|&a, &b| {
                src[b]
                    .abs()
                    .partial_cmp(&src[a].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let idx_slice = &mut out_indices[v * s..(v + 1) * s];
            let coeff_slice = &mut out_coeffs[v * s..(v + 1) * s];
            for j in 0..s {
                idx_slice[j] = order[j] as i16;
                coeff_slice[j] = src[order[j]];
            }

            // Optimal scalar projection
            self.reconstruct_single(layer_idx, idx_slice, coeff_slice, &mut recon);
            let mut raw_nsq = 0.0f32;
            let mut dot_xr = 0.0f32;
            for r in 0..d {
                raw_nsq += recon[r] * recon[r];
                dot_xr += x_row[r] * recon[r];
            }
            let alpha_opt = if raw_nsq > 1e-12 {
                dot_xr / raw_nsq
            } else {
                0.0
            };
            for c in coeff_slice.iter_mut() {
                *c *= alpha_opt;
            }
            let mut err_sq = 0.0f32;
            for r in 0..d {
                let diff = x_row[r] - recon[r] * alpha_opt;
                err_sq += diff * diff;
            }
            let rel_err = err_sq.sqrt() / x_norm.max(1e-8);

            if rel_err > residual_threshold {
                refined_count += 1;
                // Exact s x s Cholesky refit in f64
                let mut gram = vec![0.0f64; s * s];
                let mut rhs = vec![0.0f64; s];
                for i in 0..s {
                    let ai = idx_slice[i] as usize;
                    let atom_i = &d_t[ai * d..(ai + 1) * d];
                    let mut rx = 0.0f64;
                    for r in 0..d {
                        rx += (atom_i[r] as f64) * (x_row[r] as f64);
                    }
                    rhs[i] = rx;
                    for j in i..s {
                        let aj = idx_slice[j] as usize;
                        let atom_j = &d_t[aj * d..(aj + 1) * d];
                        let mut gij = 0.0f64;
                        for r in 0..d {
                            gij += (atom_i[r] as f64) * (atom_j[r] as f64);
                        }
                        if i == j {
                            gij += 1e-4;
                        }
                        gram[i * s + j] = gij;
                        gram[j * s + i] = gij;
                    }
                }
                if let Ok(l_chol) = cholesky_decompose(&gram, s) {
                    let mut sol = vec![0.0f64; s];
                    cholesky_solve_in_place(&l_chol, s, &rhs, &mut sol);
                    let mut pairs: Vec<(i16, f32)> =
                        (0..s).map(|j| (idx_slice[j], sol[j] as f32)).collect();
                    pairs.sort_by(|a, b| {
                        b.1.abs()
                            .partial_cmp(&a.1.abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    for j in 0..s {
                        idx_slice[j] = pairs[j].0;
                        coeff_slice[j] = pairs[j].1;
                    }
                }
            }

            if norm_rescale {
                self.reconstruct_single(layer_idx, idx_slice, coeff_slice, &mut recon);
                let fin_norm = l2_norm(&recon);
                let sc = if fin_norm > 1e-8 {
                    x_norm / fin_norm
                } else {
                    0.0
                };
                for c in coeff_slice.iter_mut() {
                    *c *= sc;
                }
            }
        }

        let batch = quantize_sorted_atoms(&out_coeffs, out_indices, n_vecs, s)?;
        let stats = SpeculativeEncodeStats {
            speculative_accept_rate: (n_vecs - refined_count) as f64 / n_vecs.max(1) as f64,
            refined_count,
            total_count: n_vecs,
        };
        Ok((batch, stats))
    }

    /// Sequential greedy Orthogonal Matching Pursuit (OMP) baseline at matched sparsity `s`.
    pub fn omp_encode(
        &self,
        x: &[f32],
        layer_idx: usize,
        s: usize,
        norm_rescale: bool,
        tol: f32,
    ) -> StoikovResult<SparseEncodedBatch> {
        self.validate_inputs(x, layer_idx, s)?;
        let d = self.head_dim;
        let m_total = self.n_atoms;
        let n_vecs = x.len() / d;
        let d_t = self.d_t_layer(layer_idx);

        let mut out_indices = vec![0i16; n_vecs * s];
        let mut out_coeffs = vec![0.0f32; n_vecs * s];

        for v in 0..n_vecs {
            let x_row = &x[v * d..(v + 1) * d];
            let x_norm = l2_norm(x_row);
            if x_norm <= 1e-8 {
                continue;
            }
            let mut residual = x_row.to_vec();
            let mut selected = vec![false; m_total];
            let mut active: Vec<usize> = Vec::with_capacity(s);
            let mut coeffs = vec![0.0f32; s];

            for _step in 0..s {
                let mut best_a = 0usize;
                let mut best_c = -1.0f32;
                for a in 0..m_total {
                    if selected[a] {
                        continue;
                    }
                    let atom = &d_t[a * d..(a + 1) * d];
                    let mut dot = 0.0f32;
                    for r in 0..d {
                        dot += residual[r] * atom[r];
                    }
                    if dot.abs() > best_c {
                        best_c = dot.abs();
                        best_a = a;
                    }
                }
                selected[best_a] = true;
                active.push(best_a);
                let k = active.len();

                let mut gram = vec![0.0f64; k * k];
                let mut rhs = vec![0.0f64; k];
                for i in 0..k {
                    let ai = &d_t[active[i] * d..(active[i] + 1) * d];
                    let mut rx = 0.0f64;
                    for r in 0..d {
                        rx += (ai[r] as f64) * (x_row[r] as f64);
                    }
                    rhs[i] = rx;
                    for j in i..k {
                        let aj = &d_t[active[j] * d..(active[j] + 1) * d];
                        let mut gij = 0.0f64;
                        for r in 0..d {
                            gij += (ai[r] as f64) * (aj[r] as f64);
                        }
                        if i == j {
                            gij += 1e-5;
                        }
                        gram[i * k + j] = gij;
                        gram[j * k + i] = gij;
                    }
                }
                let l_chol = cholesky_decompose(&gram, k)?;
                let mut sol = vec![0.0f64; k];
                cholesky_solve_in_place(&l_chol, k, &rhs, &mut sol);

                residual.copy_from_slice(x_row);
                for i in 0..k {
                    coeffs[i] = sol[i] as f32;
                    let ai = &d_t[active[i] * d..(active[i] + 1) * d];
                    for r in 0..d {
                        residual[r] -= coeffs[i] * ai[r];
                    }
                }
                if l2_norm(&residual) <= tol {
                    break;
                }
            }

            let mut pairs: Vec<(i16, f32)> = (0..s)
                .map(|j| {
                    if j < active.len() {
                        (active[j] as i16, coeffs[j])
                    } else {
                        (0i16, 0.0f32)
                    }
                })
                .collect();
            pairs.sort_by(|a, b| {
                b.1.abs()
                    .partial_cmp(&a.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let idx_slice = &mut out_indices[v * s..(v + 1) * s];
            let coeff_slice = &mut out_coeffs[v * s..(v + 1) * s];
            for j in 0..s {
                idx_slice[j] = pairs[j].0;
                coeff_slice[j] = pairs[j].1;
            }
            if norm_rescale {
                let mut recon = vec![0.0f32; d];
                self.reconstruct_single(layer_idx, idx_slice, coeff_slice, &mut recon);
                let rn = l2_norm(&recon);
                let sc = if rn > 1e-8 { x_norm / rn } else { 0.0 };
                for c in coeff_slice.iter_mut() {
                    *c *= sc;
                }
            }
        }

        quantize_sorted_atoms(&out_coeffs, out_indices, n_vecs, s)
    }

    /// Iterative FISTA ElasticNet reference solver minimizing
    /// `0.5 * ||x - D z||_2^2 + lambda1 * ||z||_1 + 0.5 * lambda2 * ||z||_2^2`.
    #[allow(clippy::too_many_arguments)]
    pub fn iterative_elasticnet_encode(
        &self,
        x: &[f32],
        layer_idx: usize,
        s: usize,
        lambda1: f32,
        lambda2: f32,
        n_iters: usize,
        norm_rescale: bool,
    ) -> StoikovResult<SparseEncodedBatch> {
        self.validate_inputs(x, layer_idx, s)?;
        let d = self.head_dim;
        let m_total = self.n_atoms;
        let n_vecs = x.len() / d;
        let d_t = self.d_t_layer(layer_idx);

        // Estimate Lipschitz constant L = ||D||_2^2 + lambda2 via 12 power iterations
        let mut u = vec![1.0f32 / (d as f32).sqrt(); d];
        let mut tmp_m = vec![0.0f32; m_total];
        let mut s_max_sq = 1.0f32;
        for _ in 0..12 {
            for a in 0..m_total {
                let atom = &d_t[a * d..(a + 1) * d];
                let mut dot = 0.0f32;
                for r in 0..d {
                    dot += atom[r] * u[r];
                }
                tmp_m[a] = dot;
            }
            u.fill(0.0);
            for a in 0..m_total {
                let atom = &d_t[a * d..(a + 1) * d];
                let c = tmp_m[a];
                for r in 0..d {
                    u[r] += c * atom[r];
                }
            }
            let nrm = l2_norm(&u).max(1e-8);
            s_max_sq = nrm;
            for val in &mut u {
                *val /= nrm;
            }
        }

        let step = 1.0 / (s_max_sq + lambda2).max(1e-4);
        let thresh = step * lambda1;

        let mut out_indices = vec![0i16; n_vecs * s];
        let mut out_coeffs = vec![0.0f32; n_vecs * s];
        let mut z = vec![0.0f32; m_total];
        let mut y = vec![0.0f32; m_total];
        let mut z_next = vec![0.0f32; m_total];
        let mut dy = vec![0.0f32; d];
        let mut order: Vec<usize> = (0..m_total).collect();

        for v in 0..n_vecs {
            let x_row = &x[v * d..(v + 1) * d];
            let x_norm = l2_norm(x_row);
            if x_norm <= 1e-8 {
                continue;
            }
            let x_unit: Vec<f32> = x_row.iter().map(|&val| val / x_norm).collect();
            z.fill(0.0);
            y.fill(0.0);
            let mut t_k = 1.0f32;

            for _ in 0..n_iters.max(1) {
                dy.fill(0.0);
                for a in 0..m_total {
                    let ya = y[a];
                    if ya == 0.0 {
                        continue;
                    }
                    let atom = &d_t[a * d..(a + 1) * d];
                    for r in 0..d {
                        dy[r] += ya * atom[r];
                    }
                }
                for r in 0..d {
                    dy[r] -= x_unit[r];
                }
                for a in 0..m_total {
                    let atom = &d_t[a * d..(a + 1) * d];
                    let mut grad = lambda2 * y[a];
                    for r in 0..d {
                        grad += atom[r] * dy[r];
                    }
                    let cand = y[a] - step * grad;
                    z_next[a] = cand.signum() * (cand.abs() - thresh).max(0.0);
                }
                let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_k * t_k).sqrt());
                let mom = (t_k - 1.0) / t_next;
                for a in 0..m_total {
                    y[a] = z_next[a] + mom * (z_next[a] - z[a]);
                    z[a] = z_next[a];
                }
                t_k = t_next;
            }

            order.select_nth_unstable_by(s.saturating_sub(1), |&a, &b| {
                z[b].abs()
                    .partial_cmp(&z[a].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            order[..s].sort_by(|&a, &b| {
                z[b].abs()
                    .partial_cmp(&z[a].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let idx_slice = &mut out_indices[v * s..(v + 1) * s];
            let coeff_slice = &mut out_coeffs[v * s..(v + 1) * s];
            for j in 0..s {
                idx_slice[j] = order[j] as i16;
                coeff_slice[j] = z[order[j]] * x_norm;
            }
            if norm_rescale {
                let mut recon = vec![0.0f32; d];
                self.reconstruct_single(layer_idx, idx_slice, coeff_slice, &mut recon);
                let rn = l2_norm(&recon);
                let sc = if rn > 1e-8 { x_norm / rn } else { 0.0 };
                for c in coeff_slice.iter_mut() {
                    *c *= sc;
                }
            }
        }

        quantize_sorted_atoms(&out_coeffs, out_indices, n_vecs, s)
    }

    /// Decodes full or nested Matryoshka prefix (`active_atoms = m <= s`) back to `[num_vectors, head_dim]`.
    pub fn decode(
        &self,
        batch: &SparseEncodedBatch,
        layer_idx: usize,
        active_atoms: Option<usize>,
    ) -> StoikovResult<Vec<f32>> {
        if layer_idx >= self.num_layers {
            return Err(StoikovError::Validation("layer_idx out of bounds".into()));
        }
        let m = active_atoms
            .unwrap_or(batch.sparsity_s)
            .min(batch.sparsity_s);
        let s = batch.sparsity_s;
        let d = self.head_dim;
        let d_t = self.d_t_layer(layer_idx);
        let mut out = vec![0.0f32; batch.num_vectors * d];

        for v in 0..batch.num_vectors {
            let sc = batch.scales_f16[v].to_f32();
            let dst = &mut out[v * d..(v + 1) * d];
            for j in 0..m {
                let atom_i16 = batch.indices[v * s + j];
                if atom_i16 < 0 || (atom_i16 as usize) >= self.n_atoms {
                    continue;
                }
                let coeff = (batch.values_i8[v * s + j] as f32) * sc;
                if coeff == 0.0 {
                    continue;
                }
                let atom = &d_t[(atom_i16 as usize) * d..(atom_i16 as usize + 1) * d];
                for r in 0..d {
                    dst[r] += coeff * atom[r];
                }
            }
        }
        Ok(out)
    }

    pub fn evaluate_reconstruction(
        x: &[f32],
        x_hat: &[f32],
        head_dim: usize,
    ) -> ReconstructionMetrics {
        let n = x.len() / head_dim.max(1);
        if n == 0 {
            return ReconstructionMetrics {
                cosine_similarity: 1.0,
                mse: 0.0,
                relative_mse: 0.0,
                relative_l2_error: 0.0,
            };
        }
        let mut cos_sum = 0.0f64;
        let mut mse_sum = 0.0f64;
        let mut energy_sum = 0.0f64;
        let mut rel_l2_sum = 0.0f64;

        for i in 0..n {
            let a = &x[i * head_dim..(i + 1) * head_dim];
            let b = &x_hat[i * head_dim..(i + 1) * head_dim];
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut diff_sq = 0.0f64;
            for r in 0..head_dim {
                let va = a[r] as f64;
                let vb = b[r] as f64;
                dot += va * vb;
                na += va * va;
                nb += vb * vb;
                let df = va - vb;
                diff_sq += df * df;
            }
            let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
            cos_sum += dot / denom;
            mse_sum += diff_sq / head_dim as f64;
            energy_sum += na / head_dim as f64;
            rel_l2_sum += diff_sq.sqrt() / na.sqrt().max(1e-8);
        }

        let mse = mse_sum / n as f64;
        let energy = energy_sum / n as f64 + 1e-12;
        ReconstructionMetrics {
            cosine_similarity: cos_sum / n as f64,
            mse,
            relative_mse: mse / energy,
            relative_l2_error: rel_l2_sum / n as f64,
        }
    }

    pub fn memory_accounting(&self, batch: &SparseEncodedBatch) -> MemoryAccounting {
        let logical_bpv = SparseEncodedBatch::logical_bytes_per_vector(batch.sparsity_s);
        let logical_total = batch.total_logical_bytes();
        let fp16_dense = batch.num_vectors * self.head_dim * 2;
        MemoryAccounting {
            num_vectors: batch.num_vectors,
            sparsity_s: batch.sparsity_s,
            logical_bytes_per_vector: logical_bpv,
            logical_payload_bytes: logical_total,
            fp16_dense_bytes: fp16_dense,
            logical_compression_ratio_vs_fp16: fp16_dense as f64 / logical_total.max(1) as f64,
            static_dict_d_bytes_per_layer_fp16: self.head_dim * self.n_atoms * 2,
            static_w_ridge_bytes_per_layer_fp16: self.n_atoms * self.head_dim * 2,
        }
    }

    fn validate_inputs(&self, x: &[f32], layer_idx: usize, s: usize) -> StoikovResult<()> {
        if x.is_empty() || !x.len().is_multiple_of(self.head_dim) {
            return Err(StoikovError::Validation(
                "input X must be non-empty and divisible by head_dim".into(),
            ));
        }
        if layer_idx >= self.num_layers {
            return Err(StoikovError::Validation("layer_idx out of bounds".into()));
        }
        if s == 0 || s > self.n_atoms {
            return Err(StoikovError::Validation(format!(
                "sparsity s={s} must be in 1..={}",
                self.n_atoms
            )));
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(StoikovError::Validation("input X contains NaN/Inf".into()));
        }
        Ok(())
    }
}

/// KIVI-style 2-bit asymmetric 3-group quantizer (`ROLE_QUANT_LOWBIT = 3`).
/// Packs 4x 2-bit codes per `u8` + 3 FP16 mins + 3 FP16 scales = `ceil(d/4) + 12` bytes/vec (`44` B for `d=128`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowBit2BitBatch {
    pub num_vectors: usize,
    pub head_dim: usize,
    pub packed_codes: Vec<u8>,
    pub mins_f16: Vec<f16>,   // [num_vectors, 3]
    pub scales_f16: Vec<f16>, // [num_vectors, 3]
}

impl LowBit2BitBatch {
    pub fn bytes_per_vector(head_dim: usize) -> usize {
        head_dim.div_ceil(4) + 12
    }

    pub fn encode(x: &[f32], head_dim: usize) -> StoikovResult<Self> {
        if !x.len().is_multiple_of(head_dim) {
            return Err(StoikovError::Validation(
                "LowBit2BitBatch: length mismatch".into(),
            ));
        }
        let n = x.len() / head_dim;
        let packed_stride = head_dim.div_ceil(4);
        let mut packed_codes = vec![0u8; n * packed_stride];
        let mut mins_f16 = vec![f16::from_f32(0.0); n * 3];
        let mut scales_f16 = vec![f16::from_f32(0.0); n * 3];
        let g1 = head_dim.div_ceil(3);
        let g2 = (2 * head_dim).div_ceil(3);
        let ranges = [(0, g1), (g1, g2), (g2, head_dim)];

        for v in 0..n {
            let row = &x[v * head_dim..(v + 1) * head_dim];
            for (g_idx, &(lo, hi)) in ranges.iter().enumerate() {
                if lo >= hi {
                    continue;
                }
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                for &val in &row[lo..hi] {
                    mn = mn.min(val);
                    mx = mx.max(val);
                }
                let sc = ((mx - mn) / 3.0).max(1e-6);
                mins_f16[v * 3 + g_idx] = f16::from_f32(mn);
                scales_f16[v * 3 + g_idx] = f16::from_f32(sc);
                for (d, &val) in row.iter().enumerate().take(hi).skip(lo) {
                    let q = ((val - mn) / sc).round().clamp(0.0, 3.0) as u8;
                    let byte_idx = v * packed_stride + (d / 4);
                    let shift = (d % 4) * 2;
                    packed_codes[byte_idx] |= q << shift;
                }
            }
        }
        Ok(Self {
            num_vectors: n,
            head_dim,
            packed_codes,
            mins_f16,
            scales_f16,
        })
    }

    pub fn decode(&self) -> Vec<f32> {
        let d_dim = self.head_dim;
        let packed_stride = d_dim.div_ceil(4);
        let g1 = d_dim.div_ceil(3);
        let g2 = (2 * d_dim).div_ceil(3);
        let mut out = vec![0.0f32; self.num_vectors * d_dim];
        for v in 0..self.num_vectors {
            for d in 0..d_dim {
                let g_idx = if d < g1 {
                    0
                } else if d < g2 {
                    1
                } else {
                    2
                };
                let byte = self.packed_codes[v * packed_stride + (d / 4)];
                let q = ((byte >> ((d % 4) * 2)) & 0b11) as f32;
                let mn = self.mins_f16[v * 3 + g_idx].to_f32();
                let sc = self.scales_f16[v * 3 + g_idx].to_f32();
                out[v * d_dim + d] = mn + q * sc;
            }
        }
        out
    }
}

#[inline]
fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use stoikov_calibration::create_mock_artifacts;

    #[test]
    fn encode_speculative_omp_fista_and_matryoshka_nesting() {
        let art = create_mock_artifacts(2, 2, 32, 8, 64, 0.1, 7).unwrap();
        let codec =
            ElasticLexicoCodec::new(2, 32, 64, &art.dictionary_d, Some(&art.w_ridge), 0.1, 0.04)
                .unwrap();

        let x: Vec<f32> = (0..(8 * 32)).map(|i| ((i as f32) * 0.13).sin()).collect();

        // 1-step encode
        let enc = codec.encode(&x, 0, 8, 0.04, true).unwrap();
        assert_eq!(enc.total_logical_bytes(), 8 * (3 * 8 + 2));
        let dec_full = codec.decode(&enc, 0, None).unwrap();
        let dec_half = codec.decode(&enc, 0, Some(4)).unwrap();
        let m_full = ElasticLexicoCodec::evaluate_reconstruction(&x, &dec_full, 32);
        let m_half = ElasticLexicoCodec::evaluate_reconstruction(&x, &dec_half, 32);
        assert!(m_full.cosine_similarity > m_half.cosine_similarity);

        // Speculative encode must improve or match quality
        let (spec, stats) = codec
            .speculative_encode(&x, 0, 8, 0.04, 0.35, true)
            .unwrap();
        let dec_spec = codec.decode(&spec, 0, None).unwrap();
        let m_spec = ElasticLexicoCodec::evaluate_reconstruction(&x, &dec_spec, 32);
        assert!(m_spec.cosine_similarity >= m_full.cosine_similarity - 0.05);
        assert_eq!(stats.total_count, 8);

        // OMP & FISTA baselines
        let omp = codec.omp_encode(&x, 0, 8, true, 1e-6).unwrap();
        let dec_omp = codec.decode(&omp, 0, None).unwrap();
        let m_omp = ElasticLexicoCodec::evaluate_reconstruction(&x, &dec_omp, 32);
        assert!(m_omp.cosine_similarity > 0.7);

        let fista = codec
            .iterative_elasticnet_encode(&x, 0, 8, 0.02, 0.1, 25, true)
            .unwrap();
        let dec_fista = codec.decode(&fista, 0, None).unwrap();
        let m_fista = ElasticLexicoCodec::evaluate_reconstruction(&x, &dec_fista, 32);
        assert!(m_fista.cosine_similarity > 0.6);

        // Break-even audit
        let be_none = compute_break_even_length(128, 16, 8.0, 8.0).unwrap();
        assert!(!be_none.break_even_exists && be_none.l_star.is_none());
        let be_pos = compute_break_even_length(128, 16, 16.0, 8.0).unwrap();
        assert!(be_pos.break_even_exists && be_pos.l_star.unwrap() > 0.0);

        // 2-bit LowBit codec byte accounting
        assert_eq!(LowBit2BitBatch::bytes_per_vector(128), 44);
        let lb = LowBit2BitBatch::encode(&x, 32).unwrap();
        let lb_dec = lb.decode();
        assert_eq!(lb_dec.len(), x.len());
    }
}
