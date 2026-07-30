//! `src/model/mod.rs` — decoder-only transformer model module.
//!
//! This module assembles the five architectural layers described in
//! ARCHITECTURE.md §5 into a single forward-pass pipeline:
//!
//! ```text
//! token_ids  →  TokenPositionEmbedding
//!            →  [TransformerBlock × n_layer]
//!            →  RMSNorm (final)
//!            →  Linear lm_head
//!            →  logits [B, T, vocab_size]
//! ```
//!
//! The public surface is [`PocModel`] and its constructor [`PocModel::new`].
//! All sub-modules are public so that Phase 4's checkpoint loader can access
//! individual weight tensors by name when saving to `.safetensors`.

// Structs and functions are used in tests and will be called from main.rs
// in Phase 4 — suppress dead_code lint for the entire model module.
#![allow(dead_code)]

pub mod attention;
pub mod block;
pub mod embedding;
pub mod ffn;
pub mod transformer;

#[allow(unused_imports)]
pub use transformer::PocModel;
