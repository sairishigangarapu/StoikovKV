//! Core types, configuration schemas, shared contracts, RoPE primitives, and security hardening
//! for StoikovKV 2.0.

pub mod config;
pub mod contracts;
pub mod rope;
pub mod security;
pub mod types;

pub use config::{CacheConfig, ModelConfig, ServerConfig, StoikovPlatformConfig};
pub use contracts::{
    ChatMessage, HealthReport, HealthStatus, InferenceRequest, InferenceResponse, InferenceRole,
    MetricsReport, ReadinessReport, RecoveryState, RecoveryTransition, SystemEvent,
};
pub use types::{
    CalibratedArtifacts, DType, DictKeyFrame, HeadRole, PolicyMode, StoikovError, StoikovResult,
    TensorData, ARTIFACT_VERSION, CONTRACT_VERSION, PLATFORM_VERSION,
};
