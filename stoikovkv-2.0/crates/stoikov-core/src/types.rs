//! Shared data types, head-routing roles, policy modes, tensor containers, and artifact schemas.

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const PLATFORM_VERSION: &str = "2.0.0";
pub const CONTRACT_VERSION: &str = "1.0.0";
pub const ARTIFACT_VERSION: &str = "2.0.0";

pub const ROLE_RETRIEVAL_FP16: u8 = 0;
pub const ROLE_PEAKED_H2O: u8 = 1;
pub const ROLE_DIFFUSE_LEXICO: u8 = 2;
pub const ROLE_QUANT_LOWBIT: u8 = 3;

#[derive(Debug, Error)]
pub enum StoikovError {
    #[error("validation error: {0}")]
    Validation(String),
    #[error("security violation: {0}")]
    Security(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serialization(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("resource exhausted: {0}")]
    ResourceExhausted(String),
    #[error("backend unavailable: {0}")]
    BackendUnavailable(String),
    #[error("internal error: {0}")]
    Internal(String),
}

pub type StoikovResult<T> = Result<T, StoikovError>;

/// Per-head routing role matching StoikovKV's 4-tier KV architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum HeadRole {
    RetrievalFp16 = 0,
    PeakedH2o = 1,
    DiffuseLexico = 2,
    QuantLowbit = 3,
}

impl HeadRole {
    pub fn from_u8(v: u8) -> StoikovResult<Self> {
        match v {
            0 => Ok(Self::RetrievalFp16),
            1 => Ok(Self::PeakedH2o),
            2 => Ok(Self::DiffuseLexico),
            3 => Ok(Self::QuantLowbit),
            other => Err(StoikovError::Validation(format!(
                "invalid head role ID {other}; expected 0..=3"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RetrievalFp16 => "ROLE_RETRIEVAL_FP16",
            Self::PeakedH2o => "ROLE_PEAKED_H2O",
            Self::DiffuseLexico => "ROLE_DIFFUSE_LEXICO",
            Self::QuantLowbit => "ROLE_QUANT_LOWBIT",
        }
    }
}

/// Supported KV cache policy modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PolicyMode {
    #[default]
    Hybrid,
    FullFp16,
    StandaloneH2o,
    Snapkv,
    QuantInt4,
    StandaloneLexico,
}

impl PolicyMode {
    pub fn parse(s: &str) -> StoikovResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hybrid" | "stoikov" | "stoikov_hybrid" => Ok(Self::Hybrid),
            "full_fp16" | "fp16" => Ok(Self::FullFp16),
            "standalone_h2o" | "h2o" => Ok(Self::StandaloneH2o),
            "snapkv" => Ok(Self::Snapkv),
            "quant_int4" | "kivi_lowbit" | "uniform_quant" => Ok(Self::QuantInt4),
            "standalone_lexico" | "lexico" => Ok(Self::StandaloneLexico),
            other => Err(StoikovError::Validation(format!(
                "unsupported policy_mode: '{other}'"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::FullFp16 => "full_fp16",
            Self::StandaloneH2o => "standalone_h2o",
            Self::Snapkv => "snapkv",
            Self::QuantInt4 => "quant_int4",
            Self::StandaloneLexico => "standalone_lexico",
        }
    }
}

/// Coordinate frame in which Lexico dictionaries are trained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DictKeyFrame {
    PreRope,
    #[default]
    PostRope,
}

impl DictKeyFrame {
    pub fn parse(s: &str) -> StoikovResult<Self> {
        match s {
            "pre_rope" => Ok(Self::PreRope),
            "post_rope" => Ok(Self::PostRope),
            other => Err(StoikovError::Validation(format!(
                "invalid dict_key_frame '{other}'; expected 'pre_rope' or 'post_rope'"
            ))),
        }
    }
}

/// Wire & storage tensor element data types matching `kv_transport.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    #[serde(rename = "float16")]
    Float16,
    #[serde(rename = "bfloat16")]
    BFloat16,
    #[serde(rename = "float32")]
    Float32,
    #[serde(rename = "int8")]
    Int8,
    #[serde(rename = "int16")]
    Int16,
    #[serde(rename = "int32")]
    Int32,
    #[serde(rename = "int64")]
    Int64,
    #[serde(rename = "uint8")]
    UInt8,
}

impl DType {
    pub fn element_size(self) -> usize {
        match self {
            Self::Int8 | Self::UInt8 => 1,
            Self::Float16 | Self::BFloat16 | Self::Int16 => 2,
            Self::Float32 | Self::Int32 => 4,
            Self::Int64 => 8,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Float32 => "float32",
            Self::Int8 => "int8",
            Self::Int16 => "int16",
            Self::Int32 => "int32",
            Self::Int64 => "int64",
            Self::UInt8 => "uint8",
        }
    }

    pub fn from_str_name(s: &str) -> StoikovResult<Self> {
        match s {
            "float16" | "F16" => Ok(Self::Float16),
            "bfloat16" | "BF16" => Ok(Self::BFloat16),
            "float32" | "F32" => Ok(Self::Float32),
            "int8" | "I8" => Ok(Self::Int8),
            "int16" | "I16" => Ok(Self::Int16),
            "int32" | "I32" => Ok(Self::Int32),
            "int64" | "I64" => Ok(Self::Int64),
            "uint8" | "U8" => Ok(Self::UInt8),
            other => Err(StoikovError::Validation(format!(
                "unsupported tensor dtype: '{other}'"
            ))),
        }
    }
}

/// Owned contiguous raw tensor payload used across transport, cold tier, and persistence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorData {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl TensorData {
    pub fn new(dtype: DType, shape: Vec<usize>, data: Vec<u8>) -> StoikovResult<Self> {
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| StoikovError::Validation("tensor shape overflow".into()))?;
        let expected = numel
            .checked_mul(dtype.element_size())
            .ok_or_else(|| StoikovError::Validation("tensor byte size overflow".into()))?;
        if data.len() != expected {
            return Err(StoikovError::Validation(format!(
                "tensor byte length mismatch: got {}, expected {} for {:?} {:?}",
                data.len(),
                expected,
                dtype,
                shape
            )));
        }
        Ok(Self { dtype, shape, data })
    }

    pub fn from_f32_slice(shape: Vec<usize>, values: &[f32]) -> StoikovResult<Self> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::new(DType::Float32, shape, bytes)
    }

    pub fn from_f16_slice(shape: Vec<usize>, values: &[half::f16]) -> StoikovResult<Self> {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::new(DType::Float16, shape, bytes)
    }

    pub fn as_f32_vec(&self) -> StoikovResult<Vec<f32>> {
        if self.dtype != DType::Float32 {
            return Err(StoikovError::Validation(format!(
                "expected float32 tensor, got {:?}",
                self.dtype
            )));
        }
        Ok(self
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn nbytes(&self) -> usize {
        self.data.len()
    }
}

/// Calibrated StoikovKV artifact bundle (`U_Q`, `head_roles`, `D`, `W_ridge`, `head_entropy`).
///
/// Exact shapes:
/// - `u_q`: `[num_layers, num_kv_heads, head_dim, subspace_rank]` (row-major `f32`)
/// - `head_roles`: `[num_layers, num_kv_heads]` (`HeadRole`)
/// - `dictionary_d`: `[num_layers, head_dim, dict_atoms]` (row-major `f32`, unit-L2 columns)
/// - `w_ridge`: `[num_layers, dict_atoms, head_dim]` (row-major `f32`)
/// - `head_entropy`: `[num_layers, num_kv_heads]` (`f32`)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibratedArtifacts {
    pub artifact_version: String,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub subspace_rank: usize,
    pub dict_atoms: usize,
    pub u_q: Vec<f32>,
    pub head_roles: Vec<HeadRole>,
    pub dictionary_d: Vec<f32>,
    pub w_ridge: Vec<f32>,
    pub head_entropy: Vec<f32>,
    pub is_mock: bool,
    pub dict_key_frame: DictKeyFrame,
    pub rope_theta: f64,
}

impl CalibratedArtifacts {
    /// Validates all shapes, finiteness, and metadata invariants.
    pub fn validate(&self) -> StoikovResult<()> {
        if self.num_layers == 0 || self.num_kv_heads == 0 || self.head_dim == 0 {
            return Err(StoikovError::Validation(
                "artifact dimensions must be > 0".into(),
            ));
        }
        if self.subspace_rank == 0 || self.subspace_rank > self.head_dim {
            return Err(StoikovError::Validation(format!(
                "subspace_rank {} must be in 1..={}",
                self.subspace_rank, self.head_dim
            )));
        }
        if self.dict_atoms == 0 || self.dict_atoms > 32767 {
            return Err(StoikovError::Validation(format!(
                "dict_atoms {} must be in 1..=32767",
                self.dict_atoms
            )));
        }
        let exp_uq = self.num_layers * self.num_kv_heads * self.head_dim * self.subspace_rank;
        let exp_roles = self.num_layers * self.num_kv_heads;
        let exp_d = self.num_layers * self.head_dim * self.dict_atoms;
        let exp_w = self.num_layers * self.dict_atoms * self.head_dim;

        if self.u_q.len() != exp_uq {
            return Err(StoikovError::Validation(format!(
                "U_Q length {} != expected {}",
                self.u_q.len(),
                exp_uq
            )));
        }
        if self.head_roles.len() != exp_roles {
            return Err(StoikovError::Validation(format!(
                "head_roles length {} != expected {}",
                self.head_roles.len(),
                exp_roles
            )));
        }
        if self.dictionary_d.len() != exp_d {
            return Err(StoikovError::Validation(format!(
                "D length {} != expected {}",
                self.dictionary_d.len(),
                exp_d
            )));
        }
        if self.w_ridge.len() != exp_w {
            return Err(StoikovError::Validation(format!(
                "W_ridge length {} != expected {}",
                self.w_ridge.len(),
                exp_w
            )));
        }
        if self.head_entropy.len() != exp_roles {
            return Err(StoikovError::Validation(format!(
                "head_entropy length {} != expected {}",
                self.head_entropy.len(),
                exp_roles
            )));
        }
        if !self.u_q.iter().all(|v| v.is_finite())
            || !self.dictionary_d.iter().all(|v| v.is_finite())
            || !self.w_ridge.iter().all(|v| v.is_finite())
            || !self.head_entropy.iter().all(|v| v.is_finite())
        {
            return Err(StoikovError::Validation(
                "calibrated artifacts contain non-finite NaN/Inf values".into(),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 || self.rope_theta > 1e10 {
            return Err(StoikovError::Validation(format!(
                "invalid rope_theta {}",
                self.rope_theta
            )));
        }
        Ok(())
    }

    pub fn role_at(&self, layer_idx: usize, head_idx: usize) -> HeadRole {
        self.head_roles[layer_idx * self.num_kv_heads + head_idx]
    }

    pub fn u_q_slice(&self, layer_idx: usize, head_idx: usize) -> &[f32] {
        let stride = self.head_dim * self.subspace_rank;
        let base = (layer_idx * self.num_kv_heads + head_idx) * stride;
        &self.u_q[base..base + stride]
    }

    pub fn d_layer_slice(&self, layer_idx: usize) -> &[f32] {
        let stride = self.head_dim * self.dict_atoms;
        let base = layer_idx * stride;
        &self.dictionary_d[base..base + stride]
    }

    pub fn w_ridge_layer_slice(&self, layer_idx: usize) -> &[f32] {
        let stride = self.dict_atoms * self.head_dim;
        let base = layer_idx * stride;
        &self.w_ridge[base..base + stride]
    }
}
