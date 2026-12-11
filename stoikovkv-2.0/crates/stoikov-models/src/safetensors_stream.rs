//! Zero-mmap `O_NOFOLLOW` `pread` Safetensors Reader, Per-Row INT8 Linear, and W4A16 Group-128 Quantizer.

use half::{bf16, f16};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use stoikov_core::security::{safe_open_regular_read, MAX_SAFETENSORS_HEADER_BYTES};
use stoikov_core::{StoikovError, StoikovResult};

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

/// Zero-mmap `O_NOFOLLOW` FD-pinned safetensors reader with 64 MiB header cap & offset validation.
pub struct SafeTensorsReader {
    file: File,
    file_size: u64,
    data_base: u64,
    pub tensors: HashMap<String, TensorMeta>,
}

impl SafeTensorsReader {
    pub fn open(path: impl AsRef<Path>) -> StoikovResult<Self> {
        let file = safe_open_regular_read(path, u64::MAX / 2)?;
        let file_size = file.metadata()?.len();
        if file_size < 8 {
            return Err(StoikovError::Validation(
                "malformed safetensors file (< 8 bytes)".into(),
            ));
        }
        let mut len_buf = [0u8; 8];
        file.read_exact_at(&mut len_buf, 0)?;
        let hdr_len = u64::from_le_bytes(len_buf);
        if hdr_len == 0
            || hdr_len > MAX_SAFETENSORS_HEADER_BYTES
            || hdr_len > file_size.saturating_sub(8)
        {
            return Err(StoikovError::Security(format!(
                "unsafe safetensors header length {hdr_len}"
            )));
        }
        let mut hdr_raw = vec![0u8; hdr_len as usize];
        file.read_exact_at(&mut hdr_raw, 8)?;
        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_raw)
            .map_err(|e| StoikovError::Serialization(e.to_string()))?;

        let data_base = 8 + hdr_len;
        let data_limit = file_size - data_base;
        let mut tensors = HashMap::new();
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let meta: TensorMeta = serde_json::from_value(v)
                .map_err(|e| StoikovError::Serialization(e.to_string()))?;
            let [start, end] = meta.data_offsets;
            if start > end || end > data_limit {
                return Err(StoikovError::Security(format!(
                    "safetensors tensor '{k}' has out-of-bounds offsets [{start}, {end}] > {data_limit}"
                )));
            }
            tensors.insert(k, meta);
        }
        Ok(Self {
            file,
            file_size,
            data_base,
            tensors,
        })
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    /// Reads a tensor by exact byte-offset via `pread` and converts BF16/F16/F32 to `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> StoikovResult<(Vec<usize>, Vec<f32>)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| StoikovError::NotFound(format!("tensor '{name}' not found")))?;
        let [start, end] = meta.data_offsets;
        let nbytes = (end - start) as usize;
        let mut raw = vec![0u8; nbytes];
        self.file.read_exact_at(&mut raw, self.data_base + start)?;

        let vals = match meta.dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "F16" => raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            other => {
                return Err(StoikovError::Validation(format!(
                    "unsupported safetensors dtype '{other}'"
                )))
            }
        };
        Ok((meta.shape.clone(), vals))
    }
}

/// Per-row symmetric INT8 quantized linear layer (`eka_engine.py::Int8RowLinear`).
#[derive(Debug, Clone)]
pub struct Int8RowLinear {
    pub out_features: usize,
    pub in_features: usize,
    pub weight_q: Vec<i8>,
    pub scales: Vec<f16>,
}

impl Int8RowLinear {
    pub fn from_f32(w: &[f32], out_features: usize, in_features: usize) -> StoikovResult<Self> {
        if w.len() != out_features * in_features {
            return Err(StoikovError::Validation(
                "Int8RowLinear shape mismatch".into(),
            ));
        }
        let mut weight_q = vec![0i8; w.len()];
        let mut scales = vec![f16::from_f32(0.0); out_features];
        for r in 0..out_features {
            let row = &w[r * in_features..(r + 1) * in_features];
            let mx = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-8);
            let sc = f16::from_f32(mx / 127.0);
            scales[r] = sc;
            let inv = 1.0 / sc.to_f32().max(1e-8);
            for c in 0..in_features {
                weight_q[r * in_features + c] = (row[c] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Ok(Self {
            out_features,
            in_features,
            weight_q,
            scales,
        })
    }

    pub fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_features];
        for (r, out_slot) in out.iter_mut().enumerate() {
            let row = &self.weight_q[r * self.in_features..(r + 1) * self.in_features];
            let mut acc = 0.0f32;
            for (c, &xv) in x.iter().enumerate().take(self.in_features) {
                acc += (row[c] as f32) * xv;
            }
            *out_slot = acc * self.scales[r].to_f32();
        }
        out
    }
}

/// Group-wise symmetric W4A16 packed linear weights (`fast_w4_engine.py::W4Linear`).
/// 8x 4-bit unsigned nibbles (`q + 8 in 0..=15`) packed per `u32`.
#[derive(Debug, Clone)]
pub struct W4Linear {
    pub in_features: usize,
    pub out_features: usize,
    pub group_size: usize,
    pub k_pad: usize,
    pub qweight: Vec<u32>, // [out_features, k_pad / 8]
    pub scales: Vec<f16>,  // [out_features, k_pad / group_size]
}

pub fn pack_w4a16(
    weight: &[f32], // [out_features, in_features]
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> StoikovResult<W4Linear> {
    if weight.len() != out_features * in_features {
        return Err(StoikovError::Validation("pack_w4a16 shape mismatch".into()));
    }
    let gs = group_size.max(8);
    let k_pad = in_features.div_ceil(gs) * gs;
    let n_groups = k_pad / gs;
    let n_words = k_pad / 8;

    let mut qweight = vec![0u32; out_features * n_words];
    let mut scales = vec![f16::from_f32(0.0); out_features * n_groups];

    for r in 0..out_features {
        let row = &weight[r * in_features..(r + 1) * in_features];
        for g in 0..n_groups {
            let lo = g * gs;
            let hi = (lo + gs).min(in_features);
            let mut mx = 1e-8f32;
            for &val in &row[lo..hi] {
                mx = mx.max(val.abs());
            }
            let sc = f16::from_f32(mx / 7.0);
            scales[r * n_groups + g] = sc;
            let inv = 1.0 / sc.to_f32().max(1e-8);
            for (k, &val) in row.iter().enumerate().take(hi).skip(lo) {
                let q = (val * inv).round().clamp(-8.0, 7.0) as i32;
                let nib = (q + 8) as u32;
                let word_idx = r * n_words + (k / 8);
                let shift = (k % 8) * 4;
                qweight[word_idx] |= nib << shift;
            }
            for k in hi..(lo + gs) {
                let word_idx = r * n_words + (k / 8);
                let shift = (k % 8) * 4;
                qweight[word_idx] |= 8u32 << shift; // zero nibble
            }
        }
    }

    Ok(W4Linear {
        in_features,
        out_features,
        group_size: gs,
        k_pad,
        qweight,
        scales,
    })
}

pub fn dequant_w4a16(lin: &W4Linear) -> Vec<f32> {
    let n_groups = lin.k_pad / lin.group_size;
    let n_words = lin.k_pad / 8;
    let mut out = vec![0.0f32; lin.out_features * lin.in_features];
    for r in 0..lin.out_features {
        for k in 0..lin.in_features {
            let word = lin.qweight[r * n_words + (k / 8)];
            let nib = ((word >> ((k % 8) * 4)) & 0xF) as i32 - 8;
            let sc = lin.scales[r * n_groups + (k / lin.group_size)].to_f32();
            out[r * lin.in_features + k] = (nib as f32) * sc;
        }
    }
    out
}

pub fn w4_gemv(x: &[f32], lin: &W4Linear) -> Vec<f32> {
    let n_groups = lin.k_pad / lin.group_size;
    let n_words = lin.k_pad / 8;
    let mut out = vec![0.0f32; lin.out_features];
    for (r, out_slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (k, &xv) in x.iter().enumerate().take(lin.in_features) {
            let word = lin.qweight[r * n_words + (k / 8)];
            let nib = ((word >> ((k % 8) * 4)) & 0xF) as i32 - 8;
            let sc = lin.scales[r * n_groups + (k / lin.group_size)].to_f32();
            acc += (nib as f32) * sc * xv;
        }
        *out_slot = acc;
    }
    out
}
