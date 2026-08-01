//! `src/config.rs` — model and training configuration types.
//!
//! Provides two plain-data structs serialised as `config.json` inside every
//! checkpoint directory (see ARCHITECTURE.md §7):
//!
//! - [`ModelConfig`] — transformer hyper-parameters (layers, width, heads, …)
//! - [`TrainConfig`] — training loop settings (LR, batch size, steps, …)
//!
//! # Model presets (ARCHITECTURE.md §6)
//!
//! | Preset | `n_layer` | `n_embd` | `n_head` | `ffn_dim` | `max_seq_len` | `vocab_size` | Params |
//! |--------|-----------|----------|----------|-----------|---------------|--------------|--------|
//! | `nano`  | 4 | 128 | 4 | 512  | 64  | 2 000 | ≈ 1.5 M |
//! | `small` | 6 | 256 | 8 | 1 024 | 128 | 4 000 | ≈ 7.4 M |
//!
//! `nano` is the default for fast iteration — run every mitigation strategy on
//! `nano` first. `small` is used to check whether forgetting severity changes
//! with model size.
//!
//! # Checkpoint JSON schema
//!
//! Matches ARCHITECTURE.md §7 (HuggingFace-style field names):
//!
//! ```json
//! {
//!   "architecture": "continual-learning-poc-decoder",
//!   "n_layer": 4,
//!   "n_embd": 128,
//!   "n_head": 4,
//!   "ffn_dim": 512,
//!   "vocab_size": 2000,
//!   "max_position_embeddings": 64,
//!   "norm_eps": 1e-5,
//!   "tie_embeddings": true
//! }
//! ```
//!
//! The Rust field is named `max_seq_len` but is serialised as
//! `max_position_embeddings` (via `#[serde(rename = ...)]`) to match the
//! HuggingFace convention. The `architecture` field is informational metadata
//! that identifies the model family; it defaults to
//! `"continual-learning-poc-decoder"` so old configs without it still load.

use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::error::Result;

// ---------------------------------------------------------------------------
// ModelConfig
// ---------------------------------------------------------------------------

/// Hyper-parameters that fully describe a transformer model.
///
/// Serialised to / deserialised from `config.json` inside every checkpoint
/// directory so that a checkpoint can be loaded without hard-coded constants.
/// The struct is `Clone + PartialEq` so it can be compared across checkpoints
/// to catch accidental config drift.
///
/// # Constraint
///
/// `n_embd` must be divisible by `n_head`. The training pipeline validates this
/// before constructing any tensors.
/// Default value for the `architecture` field — identifies the model family
/// in `config.json` (ARCHITECTURE.md §7). Used via `#[serde(default = ...)]`
/// so checkpoints saved before this field existed still load cleanly.
fn default_architecture() -> String {
    "continual-learning-poc-decoder".to_string()
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
    /// Architecture identifier written to `config.json` (HuggingFace-style).
    ///
    /// Always `"continual-learning-poc-decoder"` for this project. Present in
    /// every saved checkpoint so tooling can identify the model family.
    /// Defaults to the same value when loading a config that omits it.
    #[serde(default = "default_architecture")]
    pub architecture: String,

    /// Number of transformer blocks (depth of the network).
    ///
    /// `nano` = 4, `small` = 6.
    pub n_layer: usize,

    /// Embedding dimension (width of every hidden state).
    ///
    /// Must be divisible by [`n_head`](Self::n_head).
    /// `nano` = 128, `small` = 256.
    pub n_embd: usize,

    /// Number of attention heads per block.
    ///
    /// Head dimension = `n_embd / n_head`.
    /// `nano` = 4 (head_dim 32), `small` = 8 (head_dim 32).
    pub n_head: usize,

    /// Hidden dimension of the SwiGLU feed-forward network.
    ///
    /// The SwiGLU gate projects `n_embd → ffn_dim` then back to `n_embd`.
    /// Conventionally set to 4 × `n_embd`; `nano` = 512, `small` = 1 024.
    pub ffn_dim: usize,

    /// Vocabulary size — must match the trained tokenizer's `vocab_size()`.
    ///
    /// `nano` = 2 000, `small` = 4 000.
    pub vocab_size: usize,

    /// Maximum sequence length (context window in tokens).
    ///
    /// Determines the size of the position-embedding table and the causal mask.
    /// `nano` = 64, `small` = 128. Sequences longer than this are truncated.
    ///
    /// Serialised as `max_position_embeddings` in `config.json` to match the
    /// HuggingFace convention (ARCHITECTURE.md §7).
    #[serde(rename = "max_position_embeddings")]
    pub max_seq_len: usize,

    /// Epsilon added to the denominator in RMSNorm for numerical stability.
    ///
    /// Standard value is `1e-5` for both presets.
    pub norm_eps: f64,

    /// If `true`, the output projection weight is tied to the token embedding
    /// weight matrix (shared parameters, standard GPT-2 practice).
    ///
    /// Reduces parameter count and often improves perplexity at small scale.
    pub tie_embeddings: bool,
}

#[allow(dead_code)]
impl ModelConfig {
    // -----------------------------------------------------------------------
    // Presets
    // -----------------------------------------------------------------------

    /// Returns the **nano** preset: 4 layers, 128 embedding dim, ≈ 1.5 M params.
    ///
    /// Use this for all initial experiments — fast to train on a CPU i3 and
    /// sufficient to observe catastrophic forgetting.
    ///
    /// | Field | Value |
    /// |---|---|
    /// | `n_layer` | 4 |
    /// | `n_embd` | 128 |
    /// | `n_head` | 4 |
    /// | `ffn_dim` | 512 |
    /// | `vocab_size` | 2 000 |
    /// | `max_seq_len` | 64 |
    /// | `norm_eps` | 1e-5 |
    /// | `tie_embeddings` | true |
    pub fn nano() -> Self {
        Self {
            architecture: default_architecture(),
            n_layer: 4,
            n_embd: 128,
            n_head: 4,
            ffn_dim: 512,
            vocab_size: 2000,
            max_seq_len: 64,
            norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    /// Returns the **small** preset: 6 layers, 256 embedding dim, ≈ 7.4 M params.
    ///
    /// Use this to check whether forgetting severity and mitigation effectiveness
    /// scale with model size relative to the `nano` baseline.
    ///
    /// | Field | Value |
    /// |---|---|
    /// | `n_layer` | 6 |
    /// | `n_embd` | 256 |
    /// | `n_head` | 8 |
    /// | `ffn_dim` | 1 024 |
    /// | `vocab_size` | 4 000 |
    /// | `max_seq_len` | 128 |
    /// | `norm_eps` | 1e-5 |
    /// | `tie_embeddings` | true |
    pub fn small() -> Self {
        Self {
            architecture: default_architecture(),
            n_layer: 6,
            n_embd: 256,
            n_head: 8,
            ffn_dim: 1024,
            vocab_size: 4000,
            max_seq_len: 128,
            norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    // -----------------------------------------------------------------------
    // Serialisation
    // -----------------------------------------------------------------------

    /// Load a [`ModelConfig`] from a `config.json` file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`PocError::Io`](crate::error::PocError::Io) if the file cannot
    /// be read, or [`PocError::Json`](crate::error::PocError::Json) if the JSON
    /// is malformed or a required field is missing.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use continual_learning_poc::config::ModelConfig;
    /// let cfg = ModelConfig::from_json("checkpoints/stage1/config.json").unwrap();
    /// println!("n_layer = {}", cfg.n_layer);
    /// ```
    pub fn from_json(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&content)?)
    }

    /// Serialise this config to a pretty-printed `config.json` file.
    ///
    /// Creates the file if it does not exist; overwrites it if it does.
    ///
    /// # Errors
    ///
    /// Returns [`PocError::Json`](crate::error::PocError::Json) if serialisation
    /// fails, or [`PocError::Io`](crate::error::PocError::Io) if the file cannot
    /// be written.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use continual_learning_poc::config::ModelConfig;
    /// ModelConfig::nano().save_json("checkpoints/stage1/config.json").unwrap();
    /// ```
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let content = serde_json::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// TrainConfig
// ---------------------------------------------------------------------------

/// Training-loop hyper-parameters, independent of model architecture.
///
/// Saved alongside [`ModelConfig`] in the checkpoint directory but kept in a
/// separate struct so that the model can be loaded without knowing the training
/// schedule (useful for inference-only evaluation in Phase 5 / 7).
///
/// # Defaults (via [`Default::default`])
///
/// | Field | Default | Rationale |
/// |---|---|---|
/// | `lr` | `5e-3` | Aggressive enough for the tiny effective vocab (~669 BPE tokens) to converge fast on CPU |
/// | `batch_size` | `8` | Fits in RAM on an i3; adjust down if OOM |
/// | `max_steps` | `2 000` | Enough to converge on synthetic data |
/// | `warmup_steps` | `200` | 10% of `max_steps`; linear LR warm-up |
/// | `eval_steps` | `200` | Evaluate probe accuracy every 200 steps |
/// | `checkpoint_dir` | `"checkpoints/stage1"` | Where weights + config land |
#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainConfig {
    /// Peak learning rate for the AdamW / SGD optimiser.
    ///
    /// Applied after the linear warm-up ramp. A value around `3e-3` is
    /// typical for tiny transformers on synthetic data.
    pub lr: f64,

    /// Number of examples packed into each gradient step.
    ///
    /// Keep low (≤ 16) on CPU to avoid excessive RAM usage. The training loop
    /// processes exactly `batch_size` examples per step without any padding
    /// (all Stage 1 sentences are similar length).
    pub batch_size: usize,

    /// Total number of gradient update steps before training stops.
    ///
    /// Not the same as epochs: the dataset is iterated in random order and
    /// the loop exits after `max_steps` updates regardless of how many full
    /// passes over the data that represents.
    pub max_steps: usize,

    /// Number of steps over which the learning rate linearly ramps from 0 to `lr`.
    ///
    /// After `warmup_steps` the LR stays constant at `lr` (no cosine decay in
    /// this proof-of-concept). Set to 0 to disable warm-up entirely.
    pub warmup_steps: usize,

    /// Evaluate probe accuracy and log training loss every this many steps.
    ///
    /// More frequent evaluation gives a finer loss curve at the cost of runtime.
    /// The forgetting probes are also evaluated at every `eval_steps` checkpoint
    /// so the Phase 7 report has a curve, not just a before/after snapshot.
    pub eval_steps: usize,

    /// Directory where the checkpoint files (`model.safetensors`, `config.json`,
    /// `tokenizer.json`) are written after training.
    ///
    /// Created automatically if it does not exist. For Stage 2 runs with a
    /// mitigation strategy the directory name should reflect the strategy,
    /// e.g. `"checkpoints/stage2_lora_r8"`.
    pub checkpoint_dir: String,
}

/// Constructs a [`TrainConfig`] with sensible defaults for the `nano` preset
/// on a CPU-only machine (i3, 8 GB RAM).
///
/// LR is set to `5e-3` (rather than the `3e-3` in the original ARCHITECTURE.md
/// §14 draft) because the actual BPE tokenizer produces ~669 tokens (not 2 000)
/// on the 640-sentence corpus, so the effective model is much smaller and can
/// absorb a larger learning rate without instability. `warmup_steps` is `200`
/// (10% of `max_steps`) for a smooth ramp. Both values are reflected in the
/// updated ARCHITECTURE.md §14 recommended config.
impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            lr: 5e-3,
            batch_size: 8,
            max_steps: 2000,
            warmup_steps: 200,
            eval_steps: 200,
            checkpoint_dir: "checkpoints/stage1".to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify that `ModelConfig::nano()` produces the exact field values from
    /// ARCHITECTURE.md §6 — guards against accidental future changes.
    #[test]
    fn test_nano_values() {
        let cfg = ModelConfig::nano();
        assert_eq!(cfg.architecture, "continual-learning-poc-decoder");
        assert_eq!(cfg.n_layer, 4);
        assert_eq!(cfg.n_embd, 128);
        assert_eq!(cfg.n_head, 4);
        assert_eq!(cfg.ffn_dim, 512);
        assert_eq!(cfg.vocab_size, 2000);
        assert_eq!(cfg.max_seq_len, 64);
        assert_eq!(cfg.norm_eps, 1e-5);
        assert!(cfg.tie_embeddings);
    }

    /// Verify that `ModelConfig::small()` produces the exact field values from
    /// ARCHITECTURE.md §6 — guards against accidental future changes.
    #[test]
    fn test_small_values() {
        let cfg = ModelConfig::small();
        assert_eq!(cfg.architecture, "continual-learning-poc-decoder");
        assert_eq!(cfg.n_layer, 6);
        assert_eq!(cfg.n_embd, 256);
        assert_eq!(cfg.n_head, 8);
        assert_eq!(cfg.ffn_dim, 1024);
        assert_eq!(cfg.vocab_size, 4000);
        assert_eq!(cfg.max_seq_len, 128);
        assert_eq!(cfg.norm_eps, 1e-5);
        assert!(cfg.tie_embeddings);
    }

    /// Verify that the JSON key for `max_seq_len` is `max_position_embeddings`
    /// (HuggingFace convention, ARCHITECTURE.md §7) and that `architecture` is
    /// present — guards against accidental schema regressions.
    #[test]
    fn test_config_json_field_names() -> Result<()> {
        let dir = std::env::temp_dir().join("continual_learning_test_fieldnames");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.json");
        ModelConfig::nano().save_json(&path)?;
        let raw = std::fs::read_to_string(&path)?;
        assert!(
            raw.contains("\"max_position_embeddings\""),
            "config.json must use the HF field name 'max_position_embeddings'",
        );
        assert!(
            raw.contains("\"architecture\""),
            "config.json must include the 'architecture' field",
        );
        assert!(
            raw.contains("continual-learning-poc-decoder"),
            "architecture value must be 'continual-learning-poc-decoder'",
        );
        // The Rust field name must NOT appear in the JSON.
        assert!(
            !raw.contains("\"max_seq_len\""),
            "config.json must not use the Rust field name 'max_seq_len'",
        );
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    /// Round-trip: `save_json` then `from_json` must produce an identical struct.
    #[test]
    fn test_round_trip_json() -> Result<()> {
        let dir = std::env::temp_dir().join("continual_learning_test_roundtrip");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.json");
        let original = ModelConfig::nano();
        original.save_json(&path)?;
        let loaded = ModelConfig::from_json(&path)?;
        assert_eq!(original, loaded);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
