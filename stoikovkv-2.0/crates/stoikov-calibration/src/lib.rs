//! Offline & Streaming Query-Subspace Calibration, Write-Time Importance Probe,
//! Per-Head Role Classification, Dictionary Learning (`D`), Dual-Woodbury FP64 Ridge (`W_ridge`),
//! and Safe Artifact Persistence (`stoikov-calibration`).

pub mod flash_compiler;

pub use flash_compiler::{
    compile_flash_plan, CompiledUnitAssignment, FlashTierPlan, MemoryUnitKind, MemoryUnitProfile,
    PlacementTier, PrecisionTier,
};

use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::io::Read;
use std::path::Path;
use stoikov_core::security::{
    safe_open_regular_read, secure_atomic_write_bytes, MAX_CHECKPOINT_BYTES,
};
use stoikov_core::{
    CalibratedArtifacts, DictKeyFrame, HeadRole, StoikovError, StoikovResult, ARTIFACT_VERSION,
};

/// Streaming `O(B*T)` query-subspace covariance accumulator `G = Q^T Q + reg * I`.
#[derive(Debug, Clone)]
pub struct QuerySubspaceAccumulator {
    pub head_dim: usize,
    pub gram: Vec<f64>, // [head_dim, head_dim]
    pub count: usize,
}

impl QuerySubspaceAccumulator {
    pub fn new(head_dim: usize) -> Self {
        Self {
            head_dim,
            gram: vec![0.0; head_dim * head_dim],
            count: 0,
        }
    }

    /// Accumulates a batch of query vectors `q_rows` (`[n_vecs, head_dim]`) in `O(n_vecs * d^2)`.
    pub fn observe_batch(&mut self, q_rows: &[f32]) -> StoikovResult<()> {
        let d = self.head_dim;
        if !q_rows.len().is_multiple_of(d) {
            return Err(StoikovError::Validation(
                "q_rows length must be a multiple of head_dim".into(),
            ));
        }
        let n = q_rows.len() / d;
        for i in 0..n {
            let row = &q_rows[i * d..(i + 1) * d];
            if !row.iter().all(|v| v.is_finite()) {
                continue;
            }
            for r in 0..d {
                let vr = row[r] as f64;
                let base = r * d;
                for (c, &vc) in row.iter().enumerate().skip(r) {
                    self.gram[base + c] += vr * (vc as f64);
                }
            }
            self.count += 1;
        }
        // Symmetrize lower triangle
        for r in 0..d {
            for c in 0..r {
                self.gram[r * d + c] = self.gram[c * d + r];
            }
        }
        Ok(())
    }

    /// Extracts top-`rank` orthonormal eigenvectors `U_Q` (`[head_dim, rank]`), singular values,
    /// and spectral entropy via regularized symmetric Jacobi eigendecomposition with deterministic
    /// max-abs sign alignment.
    pub fn finalize(&self, rank: usize, reg_eps: f64) -> (Vec<f32>, Vec<f32>, f32) {
        let d = self.head_dim;
        let eff_rank = rank.min(d).max(1);
        let scale = if self.count > 0 {
            1.0 / (self.count as f64)
        } else {
            1.0
        };
        let mut a = vec![0.0f64; d * d];
        for r in 0..d {
            for c in 0..d {
                a[r * d + c] = self.gram[r * d + c] * scale;
            }
            a[r * d + r] += reg_eps;
        }

        let (eigvals, eigvecs) = jacobi_symmetric_eigen(&mut a, d, 32);

        // Sort eigenvalues descending
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&i, &j| {
            eigvals[j]
                .partial_cmp(&eigvals[i])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut u_q = vec![0.0f32; d * eff_rank];
        let mut s_vals = Vec::with_capacity(d);
        let mut total_energy = 0.0f64;

        for &idx in &order {
            let ev = eigvals[idx].max(0.0);
            s_vals.push(ev.sqrt() as f32);
            total_energy += ev;
        }

        // Compute normalized spectral entropy
        let mut entropy = 0.0f64;
        let denom = total_energy + 1e-8;
        for &idx in &order {
            let p = (eigvals[idx].max(0.0) / denom).max(1e-12);
            entropy -= p * p.ln();
        }

        // Fill U_Q [head_dim, eff_rank] with deterministic sign alignment (max-abs element > 0)
        for col in 0..eff_rank {
            let eig_idx = order[col];
            let mut max_abs = -1.0f64;
            let mut max_val = 1.0f64;
            for r in 0..d {
                let v = eigvecs[r * d + eig_idx];
                if v.abs() > max_abs {
                    max_abs = v.abs();
                    max_val = v;
                }
            }
            let sign = if max_val < 0.0 { -1.0 } else { 1.0 };
            for r in 0..d {
                u_q[r * eff_rank + col] = (eigvecs[r * d + eig_idx] * sign) as f32;
            }
        }

        (u_q, s_vals, entropy as f32)
    }
}

/// Cyclic Jacobi eigendecomposition for symmetric `d x d` matrix `a` (modified in-place).
/// Returns `(eigenvalues, eigenvectors_row_major_columns)`.
pub fn jacobi_symmetric_eigen(a: &mut [f64], d: usize, max_sweeps: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = a[p * d + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() < 1e-12 {
                    continue;
                }
                let app = a[p * d + p];
                let aqq = a[q * d + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;

                for k in 0..d {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * d + p];
                    let akq = a[k * d + q];
                    let n_kp = c * akp - s * akq;
                    let n_kq = s * akp + c * akq;
                    a[k * d + p] = n_kp;
                    a[p * d + k] = n_kp;
                    a[k * d + q] = n_kq;
                    a[q * d + k] = n_kq;
                }
                for k in 0..d {
                    let vkp = v[k * d + p];
                    let vkq = v[k * d + q];
                    v[k * d + p] = c * vkp - s * vkq;
                    v[k * d + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off < 1e-10 {
            break;
        }
    }

    let eigvals: Vec<f64> = (0..d).map(|i| a[i * d + i]).collect();
    (eigvals, v)
}

/// Write-time query-subspace importance probe preserving exact `calibration.py::score_write_time`:
/// - `k`: `[num_kv_heads, seq_len, head_dim]`
/// - `v`: `[num_kv_heads, seq_len, head_dim]`
/// - `u_q`: `[num_kv_heads, head_dim, rank]`
///
/// Returns `scores` of shape `[num_kv_heads, seq_len]`.
#[allow(clippy::too_many_arguments)]
pub fn score_write_time(
    k: &[f32],
    v: &[f32],
    u_q: &[f32],
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    rank: usize,
    sink_tokens: usize,
    sink_bonus: f32,
) -> StoikovResult<Vec<f32>> {
    let expected_kv = num_kv_heads * seq_len * head_dim;
    let expected_uq = num_kv_heads * head_dim * rank;
    if k.len() != expected_kv || v.len() != expected_kv {
        return Err(StoikovError::Validation(
            "score_write_time: K/V tensor length mismatch".into(),
        ));
    }
    if u_q.len() != expected_uq {
        return Err(StoikovError::Validation(
            "score_write_time: U_Q tensor length mismatch".into(),
        ));
    }
    if seq_len == 0 {
        return Ok(Vec::new());
    }

    // Compute V norms and mean V norm to select softplus vs sigmoid mode (threshold > 4.0)
    let mut v_norms = vec![0.0f32; num_kv_heads * seq_len];
    let mut v_norm_sum = 0.0f64;
    for h in 0..num_kv_heads {
        for t in 0..seq_len {
            let base = (h * seq_len + t) * head_dim;
            let mut s = 0.0f32;
            for d in 0..head_dim {
                let val = v[base + d];
                s += val * val;
            }
            let n = s.sqrt();
            v_norms[h * seq_len + t] = n;
            v_norm_sum += n as f64;
        }
    }
    let softplus_mode = (v_norm_sum / (num_kv_heads * seq_len) as f64) > 4.0;

    let mut scores = vec![0.0f32; num_kv_heads * seq_len];
    let mut proj = vec![0.0f32; rank];

    for h in 0..num_kv_heads {
        let u_base = h * head_dim * rank;
        for t in 0..seq_len {
            let k_base = (h * seq_len + t) * head_dim;
            for r in 0..rank {
                let mut acc = 0.0f32;
                for d in 0..head_dim {
                    acc += k[k_base + d] * u_q[u_base + d * rank + r];
                }
                proj[r] = acc;
            }
            let v_n = v_norms[h * seq_len + t];
            let score = if softplus_mode {
                let p0 = proj[0];
                let dir_gate = if p0 > 20.0 { p0 } else { (1.0 + p0.exp()).ln() };
                let mut relu_sq = 0.0f32;
                for &p in &proj {
                    let rp = p.max(0.0);
                    relu_sq += rp * rp;
                }
                let v_factor = if v_n > 0.0 { v_n.max(1e-6).sqrt() } else { 0.0 };
                dir_gate * (1.0 + 0.25 * relu_sq.sqrt()) * v_factor
            } else {
                let dir_gate = 1.0 / (1.0 + (-proj[0]).exp());
                let mut norm_sq = 0.0f32;
                for &p in &proj {
                    norm_sq += p * p;
                }
                dir_gate * norm_sq.sqrt() * v_n
            };
            let bonus = if t < sink_tokens { sink_bonus } else { 0.0 };
            scores[h * seq_len + t] = score + bonus;
        }
    }

    Ok(scores)
}

/// Solves `(D D^T + lambda2 * I) X = D` in `f64` via Cholesky factorization (Dual Woodbury),
/// returning `W_ridge = X^T` of shape `[dict_atoms, head_dim]`.
pub fn solve_dual_woodbury_ridge(
    d_mat: &[f32], // [head_dim, dict_atoms]
    head_dim: usize,
    dict_atoms: usize,
    ridge_lambda2: f64,
) -> StoikovResult<Vec<f32>> {
    if d_mat.len() != head_dim * dict_atoms {
        return Err(StoikovError::Validation(
            "D matrix length mismatch in ridge solve".into(),
        ));
    }
    let lam = ridge_lambda2.max(1e-8);
    // gram_dual = D @ D^T + lam * I  ([head_dim, head_dim])
    let mut gram = vec![0.0f64; head_dim * head_dim];
    for r in 0..head_dim {
        for c in r..head_dim {
            let mut sum = 0.0f64;
            let row_r = &d_mat[r * dict_atoms..(r + 1) * dict_atoms];
            let row_c = &d_mat[c * dict_atoms..(c + 1) * dict_atoms];
            for m in 0..dict_atoms {
                sum += (row_r[m] as f64) * (row_c[m] as f64);
            }
            if r == c {
                sum += lam;
            }
            gram[r * head_dim + c] = sum;
            gram[c * head_dim + r] = sum;
        }
    }

    // Cholesky L L^T = gram
    let l = cholesky_decompose(&gram, head_dim)?;

    // Solve L L^T x_m = d_m for each atom column m -> W_ridge[m, :] = x_m
    let mut w_ridge = vec![0.0f32; dict_atoms * head_dim];
    let mut rhs = vec![0.0f64; head_dim];
    let mut sol = vec![0.0f64; head_dim];

    for m in 0..dict_atoms {
        for r in 0..head_dim {
            rhs[r] = d_mat[r * dict_atoms + m] as f64;
        }
        cholesky_solve_in_place(&l, head_dim, &rhs, &mut sol);
        let out_row = &mut w_ridge[m * head_dim..(m + 1) * head_dim];
        for r in 0..head_dim {
            out_row[r] = sol[r] as f32;
        }
    }

    Ok(w_ridge)
}

pub fn cholesky_decompose(a: &[f64], n: usize) -> StoikovResult<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return Err(StoikovError::Internal(
                        "Cholesky decomposition failed: matrix not positive definite".into(),
                    ));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

pub fn cholesky_solve_in_place(l: &[f64], n: usize, rhs: &[f64], out: &mut [f64]) {
    // Forward substitution L y = rhs
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i * n + k] * out[k];
        }
        out[i] = sum / l[i * n + i];
    }
    // Backward substitution L^T x = y
    for i in (0..n).rev() {
        let mut sum = out[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * out[k];
        }
        out[i] = sum / l[i * n + i];
    }
}

/// Classifies per-head roles across `[num_layers, num_kv_heads]`:
/// top 5% by retrieval proxy -> `RetrievalFp16`, remaining < 90th pct entropy -> `PeakedH2o`,
/// >= 90th pct -> `DiffuseLexico`, followed by layer-pure H2O co-location matching `artifacts.py`.
pub fn classify_head_roles(
    num_layers: usize,
    num_kv_heads: usize,
    retrieval_proxy: &[f32],
    head_entropy: &[f32],
) -> Vec<HeadRole> {
    let total = num_layers * num_kv_heads;
    let num_ret = ((0.05 * total as f64).round() as usize).max(1).min(total);

    let mut ret_order: Vec<usize> = (0..total).collect();
    ret_order.sort_by(|&a, &b| {
        retrieval_proxy[b]
            .partial_cmp(&retrieval_proxy[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    let mut roles = vec![HeadRole::DiffuseLexico; total];
    let mut is_ret = vec![false; total];
    for &idx in ret_order.iter().take(num_ret) {
        is_ret[idx] = true;
        roles[idx] = HeadRole::RetrievalFp16;
    }

    let rem_idx: Vec<usize> = (0..total).filter(|&i| !is_ret[i]).collect();
    if !rem_idx.is_empty() {
        let mut rem_ents: Vec<f32> = rem_idx.iter().map(|&i| head_entropy[i]).collect();
        rem_ents.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let q_idx = ((rem_ents.len() - 1) as f64 * 0.90).round() as usize;
        let thresh = rem_ents[q_idx.min(rem_ents.len() - 1)];
        let mut any_peaked = false;
        for &idx in &rem_idx {
            if head_entropy[idx] < thresh {
                roles[idx] = HeadRole::PeakedH2o;
                any_peaked = true;
            } else {
                roles[idx] = HeadRole::DiffuseLexico;
            }
        }
        if !any_peaked && rem_idx.len() > 1 {
            for &idx in rem_idx.iter().take(rem_idx.len() / 2) {
                roles[idx] = HeadRole::PeakedH2o;
            }
        }
    }

    // Co-locate DiffuseLexico with RetrievalFp16 layers so PeakedH2o layers stay layer-pure
    let n_lex_target = roles
        .iter()
        .filter(|&&r| r == HeadRole::DiffuseLexico)
        .count();
    let mut ret_layers = Vec::new();
    let mut non_ret_layers = Vec::new();
    for l in 0..num_layers {
        let has_ret =
            (0..num_kv_heads).any(|h| roles[l * num_kv_heads + h] == HeadRole::RetrievalFp16);
        if has_ret {
            ret_layers.push(l);
        } else {
            non_ret_layers.push(l);
        }
    }
    for r in &mut roles {
        if *r != HeadRole::RetrievalFp16 {
            *r = HeadRole::PeakedH2o;
        }
    }
    let mut lex_assigned = 0usize;
    for &l in &ret_layers {
        for h in 0..num_kv_heads {
            let idx = l * num_kv_heads + h;
            if roles[idx] != HeadRole::RetrievalFp16 {
                roles[idx] = HeadRole::DiffuseLexico;
                lex_assigned += 1;
            }
        }
    }
    if lex_assigned < n_lex_target && !non_ret_layers.is_empty() {
        let mut layer_ent: Vec<(f32, usize)> = non_ret_layers
            .iter()
            .map(|&l| {
                let mean = (0..num_kv_heads)
                    .map(|h| head_entropy[l * num_kv_heads + h])
                    .sum::<f32>()
                    / num_kv_heads as f32;
                (mean, l)
            })
            .collect();
        layer_ent.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, l) in layer_ent {
            if lex_assigned >= n_lex_target {
                break;
            }
            for h in 0..num_kv_heads {
                roles[l * num_kv_heads + h] = HeadRole::DiffuseLexico;
            }
            lex_assigned += num_kv_heads;
        }
    }

    roles
}

/// Fast deterministic artifact initializer (`create_mock_artifacts` equivalent) producing
/// orthonormal `U_Q`, unit-L2 dictionary `D`, exact FP64 dual-Woodbury `W_ridge`, and layer-pure `head_roles`.
pub fn create_mock_artifacts(
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    subspace_rank: usize,
    dict_atoms: usize,
    ridge_lambda2: f64,
    seed: u64,
) -> StoikovResult<CalibratedArtifacts> {
    let eff_rank = subspace_rank.min(head_dim).max(1);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut u_q = Vec::with_capacity(num_layers * num_kv_heads * head_dim * eff_rank);
    let mut head_entropy = Vec::with_capacity(num_layers * num_kv_heads);
    let mut retrieval_proxy = Vec::with_capacity(num_layers * num_kv_heads);

    for _l in 0..num_layers {
        for _h in 0..num_kv_heads {
            let mut acc = QuerySubspaceAccumulator::new(head_dim);
            let samples: Vec<f32> = (0..(head_dim * 2 * head_dim))
                .map(|_| rng.gen_range(-1.0..1.0))
                .collect();
            acc.observe_batch(&samples)?;
            let (basis, s_vals, ent) = acc.finalize(eff_rank, 1e-4);
            u_q.extend_from_slice(&basis);
            head_entropy.push(ent);
            retrieval_proxy.push(s_vals[0]);
        }
    }

    let mut dictionary_d = Vec::with_capacity(num_layers * head_dim * dict_atoms);
    let mut w_ridge = Vec::with_capacity(num_layers * dict_atoms * head_dim);

    for _l in 0..num_layers {
        let mut d_l = vec![0.0f32; head_dim * dict_atoms];
        for m in 0..dict_atoms {
            let mut norm_sq = 0.0f32;
            for r in 0..head_dim {
                let val: f32 = rng.gen_range(-1.0..1.0);
                d_l[r * dict_atoms + m] = val;
                norm_sq += val * val;
            }
            let inv = 1.0 / norm_sq.sqrt().max(1e-8);
            for r in 0..head_dim {
                d_l[r * dict_atoms + m] *= inv;
            }
        }
        let w_l = solve_dual_woodbury_ridge(&d_l, head_dim, dict_atoms, ridge_lambda2)?;
        dictionary_d.extend_from_slice(&d_l);
        w_ridge.extend_from_slice(&w_l);
    }

    let head_roles = classify_head_roles(num_layers, num_kv_heads, &retrieval_proxy, &head_entropy);

    let artifacts = CalibratedArtifacts {
        artifact_version: ARTIFACT_VERSION.to_string(),
        num_layers,
        num_kv_heads,
        head_dim,
        subspace_rank: eff_rank,
        dict_atoms,
        u_q,
        head_roles,
        dictionary_d,
        w_ridge,
        head_entropy,
        is_mock: true,
        dict_key_frame: DictKeyFrame::PostRope,
        rope_theta: 1_000_000.0,
    };
    artifacts.validate()?;
    Ok(artifacts)
}

/// Atomically persists validated artifacts as JSON (0o600, symlink-safe, zero pickle).
pub fn save_artifacts(
    artifacts: &CalibratedArtifacts,
    path: impl AsRef<Path>,
) -> StoikovResult<()> {
    artifacts.validate()?;
    let bytes =
        serde_json::to_vec(artifacts).map_err(|e| StoikovError::Serialization(e.to_string()))?;
    secure_atomic_write_bytes(path, &bytes, None)?;
    Ok(())
}

/// Safely loads and schema-validates artifacts via `O_NOFOLLOW` regular-file open.
pub fn load_artifacts(path: impl AsRef<Path>) -> StoikovResult<CalibratedArtifacts> {
    let mut f = safe_open_regular_read(path, MAX_CHECKPOINT_BYTES)?;
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)?;
    let artifacts: CalibratedArtifacts =
        serde_json::from_slice(&raw).map_err(|e| StoikovError::Serialization(e.to_string()))?;
    artifacts.validate()?;
    Ok(artifacts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn orthonormal_basis_ridge_solve_and_artifact_persistence() {
        let art = create_mock_artifacts(4, 2, 16, 4, 32, 0.1, 42).unwrap();
        assert_eq!(art.head_roles.len(), 8);

        // Verify U_Q columns are orthonormal: U_Q^T U_Q == I_4
        let u = art.u_q_slice(0, 0);
        for i in 0..4 {
            for j in 0..4 {
                let mut dot = 0.0f32;
                for r in 0..16 {
                    dot += u[r * 4 + i] * u[r * 4 + j];
                }
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-4, "dot({i},{j}) = {dot}");
            }
        }

        // Verify write-time probe with sink bonus
        let k = vec![0.25f32; 2 * 10 * 16];
        let v = vec![0.5f32; 2 * 10 * 16];
        let u_layer = &art.u_q[0..2 * 16 * 4];
        let scores = score_write_time(&k, &v, u_layer, 2, 10, 16, 4, 4, 100.0).unwrap();
        assert!(scores[0] >= 100.0 && scores[3] >= 100.0);
        assert!(scores[4] < 50.0);

        // Save & reload roundtrip
        let dir = tempdir().unwrap();
        let p = dir.path().join("calibrated.json");
        save_artifacts(&art, &p).unwrap();
        let loaded = load_artifacts(&p).unwrap();
        assert_eq!(loaded.num_layers, 4);
        assert_eq!(loaded.dict_atoms, 32);
    }
}
