//! Rotary Position Embedding (RoPE) and GQA head-repetition primitives.

use crate::types::{StoikovError, StoikovResult};

/// Computes standard RoPE `(cos, sin)` tables of shape `[seq_len, head_dim]` in `f32`.
pub fn compute_rope_cos_sin(
    seq_len: usize,
    head_dim: usize,
    rope_theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f64 / (head_dim as f64);
        inv_freq.push((1.0 / rope_theta.powf(exp)) as f32);
    }

    let mut cos = vec![0.0f32; seq_len * head_dim];
    let mut sin = vec![0.0f32; seq_len * head_dim];
    for pos in 0..seq_len {
        let p = pos as f32;
        let row = pos * head_dim;
        for i in 0..half {
            let angle = p * inv_freq[i];
            let (s, c) = angle.sin_cos();
            cos[row + i] = c;
            cos[row + half + i] = c;
            sin[row + i] = s;
            sin[row + half + i] = s;
        }
    }
    (cos, sin)
}

/// Applies half-split RoPE in-place to a single vector `x` of length `head_dim` at `pos`.
#[inline]
pub fn apply_rope_vec_in_place(x: &mut [f32], cos_row: &[f32], sin_row: &[f32]) {
    let d = x.len();
    let half = d / 2;
    for i in 0..half {
        let x1 = x[i];
        let x2 = x[half + i];
        let c = cos_row[i];
        let s = sin_row[i];
        x[i] = x1 * c - x2 * s;
        x[half + i] = x2 * c + x1 * s;
    }
}

/// Applies inverse half-split RoPE in-place (`sin -> -sin`) to recover pre-RoPE keys.
#[inline]
pub fn apply_inverse_rope_vec_in_place(x: &mut [f32], cos_row: &[f32], sin_row: &[f32]) {
    let d = x.len();
    let half = d / 2;
    for i in 0..half {
        let x1 = x[i];
        let x2 = x[half + i];
        let c = cos_row[i];
        let s = sin_row[i];
        x[i] = x1 * c + x2 * s;
        x[half + i] = x2 * c - x1 * s;
    }
}

/// Applies RoPE to a `[num_heads, seq_len, head_dim]` tensor given positions `&[usize]`.
pub fn apply_rope_tensor(
    data: &[f32],
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
    positions: &[usize],
    rope_theta: f64,
) -> StoikovResult<Vec<f32>> {
    if data.len() != num_heads * seq_len * head_dim {
        return Err(StoikovError::Validation(
            "apply_rope_tensor: data length mismatch".into(),
        ));
    }
    if positions.len() != seq_len {
        return Err(StoikovError::Validation(
            "apply_rope_tensor: positions length mismatch".into(),
        ));
    }
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (1.0 / rope_theta.powf((2 * i) as f64 / head_dim as f64)) as f32)
        .collect();

    let mut out = data.to_vec();
    for h in 0..num_heads {
        for (t, &pos) in positions.iter().enumerate() {
            let base = (h * seq_len + t) * head_dim;
            let p = pos as f32;
            for i in 0..half {
                let (s, c) = (p * inv_freq[i]).sin_cos();
                let x1 = out[base + i];
                let x2 = out[base + half + i];
                out[base + i] = x1 * c - x2 * s;
                out[base + half + i] = x2 * c + x1 * s;
            }
        }
    }
    Ok(out)
}

/// Repeats KV heads `[num_kv_heads, seq_len, head_dim]` -> `[num_kv_heads * n_rep, seq_len, head_dim]`.
pub fn repeat_kv(
    kv: &[f32],
    num_kv_heads: usize,
    n_rep: usize,
    seq_len: usize,
    head_dim: usize,
) -> Vec<f32> {
    if n_rep <= 1 {
        return kv.to_vec();
    }
    let head_stride = seq_len * head_dim;
    let mut out = Vec::with_capacity(kv.len() * n_rep);
    for h in 0..num_kv_heads {
        let slice = &kv[h * head_stride..(h + 1) * head_stride];
        for _ in 0..n_rep {
            out.extend_from_slice(slice);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_and_inverse_rope_roundtrip() {
        let (cos, sin) = compute_rope_cos_sin(16, 64, 1_000_000.0);
        let orig: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 3.0).collect();
        let mut v = orig.clone();
        let pos = 7;
        let row = pos * 64;
        apply_rope_vec_in_place(&mut v, &cos[row..row + 64], &sin[row..row + 64]);
        apply_inverse_rope_vec_in_place(&mut v, &cos[row..row + 64], &sin[row..row + 64]);
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5, "mismatch: {a} vs {b}");
        }
    }
}
