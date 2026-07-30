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
//! ```json
//! {
//!   "n_layer": 4,
//!   "n_embd": 128,
//!   "n_head": 4,
//!   "ffn_dim": 512,
//!   "vocab_size": 2000,
//!   "max_seq_len": 64,
//!   "norm_eps": 1e-5,
//!   "tie_embeddings": true
//! }
//! ```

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
#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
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
/// | `lr` | `3e-3` | Mildly aggressive for tiny models on CPU |
/// | `batch_size` | `8` | Fits in RAM on an i3; adjust down if OOM |
/// | `max_steps` | `2 000` | Enough to converge on synthetic data |
/// | `warmup_steps` | `100` | 5% of `max_steps`; linear LR warm-up |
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
/// LR is set to `5e-3` rather than the `3e-3` stated in ARCHITECTURE.md §14
/// because the actual BPE tokenizer produces ~669 tokens (not 2 000) on the
/// 640-sentence corpus, so the effective model is much smaller and can absorb
/// a larger learning rate without instability.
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
        assert_eq!(cfg.n_layer, 6);
        assert_eq!(cfg.n_embd, 256);
        assert_eq!(cfg.n_head, 8);
        assert_eq!(cfg.ffn_dim, 1024);
        assert_eq!(cfg.vocab_size, 4000);
        assert_eq!(cfg.max_seq_len, 128);
        assert_eq!(cfg.norm_eps, 1e-5);
        assert!(cfg.tie_embeddings);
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
