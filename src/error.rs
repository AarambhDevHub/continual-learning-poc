//! `src/error.rs` — centralised error type for continual-learning-poc.
//!
//! Defines [`PocError`], the single error enum used across every module,
//! and [`Result<T>`], a type alias that pins the `Err` variant to [`PocError`].
//!
//! # Variants
//!
//! | Variant | Source | When raised |
//! |---|---|---|
//! | `Config(String)` | manual | malformed or missing configuration values |
//! | `Candle(candle_core::Error)` | `#[from]` | any `candle-core` / `candle-nn` op failure |
//! | `Io(std::io::Error)` | `#[from]` | file open / read / write failures |
//! | `Json(serde_json::Error)` | `#[from]` | JSON serialisation / deserialisation errors |
//! | `Tokenizer(String)` | manual | `tokenizers` crate errors (not `From`-convertible) |
//! | `Checkpoint(String)` | manual | safetensors save / load failures |
//!
//! # Usage
//!
//! ```rust,ignore
//! use crate::error::{PocError, Result};
//!
//! fn load(path: &Path) -> Result<ModelConfig> {
//!     let text = std::fs::read_to_string(path)?; // Io variant via #[from]
//!     Ok(serde_json::from_str(&text)?)            // Json variant via #[from]
//! }
//! ```

use thiserror::Error;

// ---------------------------------------------------------------------------
// PocError
// ---------------------------------------------------------------------------

/// The single error type used across every module in this crate.
///
/// Variants that wrap standard library or third-party errors implement
/// [`From`] via `#[from]`, so callers can use the `?` operator directly.
/// Variants that wrap a bare [`String`] (`Config`, `Tokenizer`, `Checkpoint`)
/// are constructed manually because the upstream type does not implement
/// [`std::error::Error`] or has multiple possible error paths.
#[allow(dead_code)]
#[derive(Error, Debug)]
pub enum PocError {
    /// A [`ModelConfig`](crate::config::ModelConfig) or
    /// [`TrainConfig`](crate::config::TrainConfig) field is invalid or missing.
    ///
    /// Raised by any configuration-validation step, e.g. `n_head` must divide
    /// `n_embd` evenly, `batch_size` must be > 0, etc.
    #[error("Configuration error: {0}")]
    Config(String),

    /// A `candle-core` or `candle-nn` operation failed (tensor op, device error, …).
    ///
    /// Automatically converted from [`candle_core::Error`] via `#[from]`, so any
    /// candle op inside a `Result`-returning function can use `?` directly.
    #[error("Candle error: {0}")]
    Candle(#[from] candle_core::Error),

    /// A filesystem read or write failed.
    ///
    /// Automatically converted from [`std::io::Error`] via `#[from]`.
    /// Covers: corpus file reads, `.jsonl` writes, checkpoint directory creation.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// A JSON serialisation or deserialisation error.
    ///
    /// Automatically converted from [`serde_json::Error`] via `#[from]`.
    /// Covers: `.jsonl` example files, `config.json` round-trips.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// An error returned by the `tokenizers` crate.
    ///
    /// Wrapped manually as a [`String`] because `tokenizers::Error` does not
    /// implement `std::error::Error + Send + Sync + 'static` in all versions,
    /// making `#[from]` conversion unreliable. Use
    /// `.map_err(|e| PocError::Tokenizer(e.to_string()))?` at call sites.
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),

    /// A safetensors checkpoint save or load failed.
    ///
    /// Wrapped manually as a [`String`] for the same reason as [`PocError::Tokenizer`].
    /// Raised by Phase 4 (checkpoint save) and Phase 3+ (weight loading).
    #[error("Checkpoint error: {0}")]
    Checkpoint(String),
}

// ---------------------------------------------------------------------------
// Result alias
// ---------------------------------------------------------------------------

/// Crate-wide `Result` alias — pins the `Err` variant to [`PocError`].
///
/// Import with `use crate::error::Result;` in any module that returns fallible
/// values. This shadows `std::result::Result` in scope, which is the standard
/// Rust idiom for crate-local error types.
#[allow(dead_code)]
pub type Result<T> = std::result::Result<T, PocError>;
