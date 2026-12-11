//! # StoikovKV Quantitative Intelligence Engine (`stoikov-quant`)
//!
//! First-class Rust-native implementation of all five quantitative market-microstructure models
//! and the sixth online regime-shift detection controller:
//!
//! 1. **Avellaneda–Stoikov (2008)** ([`avellaneda_stoikov`]): Reservation price, inventory skew,
//!    and optimal half-spread under CARA exponential utility.
//! 2. **Guéant–Lehalle–Fernandez-Tapia (GLFT, 2013)** ([`glft`]): Infinite-horizon ergodic spread
//!    approximation via Cole–Hopf / Perron–Frobenius asymptotics and hard terminal inventory barrier.
//! 3. **Almgren–Chriss (2001)** ([`almgren_chriss`]): Variational optimal liquidation trajectory
//!    and convex overload urgency `q_AC(q) = sinh(2q) / sinh(2)`.
//! 4. **Hawkes (1971)** ([`hawkes`]): Self-exciting point process arrival intensity, stability
//!    validation, bounded semantic shock, and non-negative liquidity rebate.
//! 5. **VPIN — Easley, López de Prado & O'Hara (2012)** ([`vpin`]): Classical volume-bucket VPIN
//!    and StoikovKV's spherical vector-drift toxicity generalization.
//! 6. **Online Regime-Shift Detection** ([`regime`]): `OnlineRegimeChangeController` (with legacy
//!    alias `HMMTopicShiftController`) and unified [`StoikovQuantEngine`] ([`engine`]).

pub mod almgren_chriss;
pub mod avellaneda_stoikov;
pub mod engine;
pub mod glft;
pub mod hawkes;
pub mod regime;
pub mod vpin;

pub use almgren_chriss::{AlmgrenChrissConfig, AlmgrenChrissModel, LiquidationSchedule};
pub use avellaneda_stoikov::{
    normalized_inventory, stoikov_control_step, AvellanedaStoikovConfig, AvellanedaStoikovQuote,
};
pub use engine::{QuantSimulationReport, StoikovQuantEngine};
pub use glft::{GlftConfig, GlftModel, GlftQuote};
pub use hawkes::{HawkesConfig, HawkesProcess, HawkesUpdate};
pub use regime::{
    ControllerConfig, ControllerStepRecord, HMMTopicShiftController, OnlineRegimeChangeController,
    RegimeDecision,
};
pub use vpin::{ClassicalVpinBucket, SphericalVpinTracker, VpinConfig, VpinReading};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum QuantError {
    #[error("invalid quantitative parameter: {0}")]
    InvalidParameter(String),
    #[error("numerical instability detected: {0}")]
    NumericalInstability(String),
}

pub type QuantResult<T> = Result<T, QuantError>;
