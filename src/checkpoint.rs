//! `src/checkpoint.rs` — save and load the three-file checkpoint bundle.
//!
//! Each checkpoint directory produced by this module contains exactly three files
//! (ARCHITECTURE.md §7):
//!
//! ```text
//! checkpoints/stage1/
//! ├── model.safetensors   ← all trained weight tensors (VarMap::save)
//! ├── config.json         ← ModelConfig, HuggingFace-compatible field names
//! └── tokenizer.json      ← trained BPE tokenizer (tokenizers crate format)
//! ```
//!
//! # Save / Load pattern
//!
//! ```text
//! Training side:
//!   let vm = VarMap::new();
//!   let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
//!   let model = PocModel::new(&cfg, vb)?;
//!   // … train …
//!   save_checkpoint(&vm, &cfg, &tok, Path::new("checkpoints/stage1"))?;
//!
//! Inference / test side:
//!   let (cfg, tok, vb) = load_checkpoint(Path::new("checkpoints/stage1"), &Device::Cpu)?;
//!   let model = PocModel::new(&cfg, vb)?;
//!   let logits = model.forward(&ids)?;
//! ```
//!
//! `load_checkpoint` returns a `VarBuilder<'static>` backed by a memory-mapped
//! safetensors file — the correct candle pattern for loading weights from disk
//! without owning a `VarMap`.

// load_checkpoint is used in tests and will be consumed by Phase 5 (eval).
// Suppress dead_code until the eval subcommand wires it in.
#![allow(dead_code)]

use std::path::Path;

use candle_core::{DType, Device};
use candle_nn::VarBuilder;

use crate::config::ModelConfig;
use crate::error::{PocError, Result};
use crate::tokenizer::BpeTokenizer;

// ---------------------------------------------------------------------------
// Save
// ---------------------------------------------------------------------------

/// Save a fully-trained model checkpoint to `dir/`.
///
/// Creates `dir` (and any missing parent directories) if it does not already
/// exist. Overwrites any existing files inside `dir`.
///
/// # Files written
///
/// | File | Contents |
/// |---|---|
/// | `model.safetensors` | All weight tensors from `vm` |
/// | `config.json` | `cfg` serialised as pretty-printed JSON |
/// | `tokenizer.json` | BPE tokenizer in HuggingFace format |
///
/// # Arguments
///
/// - `vm` — the [`VarMap`](candle_nn::VarMap) that owns all model weights.
///   Must be the same `VarMap` used to construct the model via
///   `VarBuilder::from_varmap`.
/// - `cfg` — the [`ModelConfig`] that describes the model architecture.
/// - `tokenizer` — the trained [`BpeTokenizer`] to bundle with the checkpoint.
/// - `dir` — destination directory path (created if absent).
///
/// # Errors
///
/// Returns [`PocError::Io`] if the directory cannot be created or a file
/// cannot be written. Returns [`PocError::Checkpoint`] if the safetensors
/// serialisation fails.
pub fn save_checkpoint(
    vm: &candle_nn::VarMap,
    cfg: &ModelConfig,
    tokenizer: &BpeTokenizer,
    dir: &Path,
) -> Result<()> {
    // Create checkpoint directory (and parents) if absent.
    std::fs::create_dir_all(dir)?;

    // 1. Save all weight tensors as a single safetensors file.
    let weights_path = dir.join("model.safetensors");
    vm.save(&weights_path)
        .map_err(|e| PocError::Checkpoint(format!("safetensors save failed: {e}")))?;

    // 2. Save ModelConfig as config.json (uses existing save_json from Phase 0).
    let config_path = dir.join("config.json");
    cfg.save_json(&config_path)?;

    // 3. Save BPE tokenizer as tokenizer.json (uses existing save from Phase 1).
    let tokenizer_path = dir.join("tokenizer.json");
    tokenizer.save(&tokenizer_path)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

/// Load a checkpoint from `dir/` and return everything needed to reconstruct
/// the model.
///
/// # Returns
///
/// A tuple of:
/// - [`ModelConfig`] — architecture hyper-parameters (loaded from `config.json`)
/// - [`BpeTokenizer`] — BPE tokenizer (loaded from `tokenizer.json`)
/// - [`VarBuilder`]`<'static>` — weight builder backed by a memory-mapped
///   `model.safetensors`; pass this directly to [`PocModel::new`].
///
/// # Example
///
/// ```rust,no_run
/// use std::path::Path;
/// use candle_core::Device;
/// use continual_learning_poc::checkpoint::load_checkpoint;
/// use continual_learning_poc::model::PocModel;
///
/// let (cfg, _tok, vb) = load_checkpoint(Path::new("checkpoints/stage1"), &Device::Cpu).unwrap();
/// let model = PocModel::new(&cfg, vb).unwrap();
/// ```
///
/// # Errors
///
/// Returns [`PocError::Io`] / [`PocError::Json`] if the config file cannot be
/// read. Returns [`PocError::Checkpoint`] if the safetensors file cannot be
/// memory-mapped. Returns [`PocError::Tokenizer`] if the tokenizer file is
/// malformed.
pub fn load_checkpoint(
    dir: &Path,
    device: &Device,
) -> Result<(ModelConfig, BpeTokenizer, VarBuilder<'static>)> {
    // 1. Load ModelConfig from config.json.
    let config_path = dir.join("config.json");
    let cfg = ModelConfig::from_json(&config_path)?;

    // 2. Load BpeTokenizer from tokenizer.json.
    let tokenizer_path = dir.join("tokenizer.json");
    let tokenizer = BpeTokenizer::from_pretrained(&tokenizer_path)?;

    // 3. Build a VarBuilder backed by the memory-mapped safetensors file.
    //    `from_mmaped_safetensors` is the candle pattern for loading weights
    //    from disk for inference — it does NOT require a pre-existing VarMap.
    let weights_path = dir.join("model.safetensors");
    // SAFETY: `from_mmaped_safetensors` memory-maps the file for read-only
    // access. This is safe in this project because checkpoint files are
    // written once by `save_checkpoint` and then only read; no external
    // process mutates them concurrently during inference. The mmap is backed
    // by a file on local disk inside the checkpoint directory.
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, device)
            .map_err(|e| PocError::Checkpoint(format!("safetensors load failed: {e}")))?
    };

    Ok((cfg, tokenizer, vb))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    use crate::config::ModelConfig;
    use crate::model::PocModel;
    use crate::tokenizer::BpeTokenizer;

    /// Build a minimal BpeTokenizer trained on a tiny inline corpus.
    fn tiny_tokenizer(vocab_size: usize) -> BpeTokenizer {
        use std::io::Write;
        let dir = std::env::temp_dir().join("clpoc_ckpt_tok_helper");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("corpus.txt");
        let mut f = std::fs::File::create(&path).unwrap();
        writeln!(f, "Alice's favorite color is blue.").unwrap();
        writeln!(f, "Raj's hobby is painting.").unwrap();
        writeln!(f, "Maria works as a teacher.").unwrap();
        BpeTokenizer::train(&path, vocab_size).unwrap()
    }

    /// Returns a uniquely-named temp directory for a single test.
    fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("clpoc_ckpt_{name}"));
        let _ = std::fs::remove_dir_all(&dir); // clean any prior run
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    // -----------------------------------------------------------------------
    // Milestone test 1: checkpoint directory contains exactly 3 files
    // -----------------------------------------------------------------------

    /// After `save_checkpoint`, the directory must contain exactly:
    ///   model.safetensors, config.json, tokenizer.json
    #[test]
    fn test_save_creates_three_files() -> Result<()> {
        let cfg = ModelConfig::nano();
        let tok = tiny_tokenizer(cfg.vocab_size);
        let dir = test_dir("three_files");

        // Build model via VarMap.
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
        let _model = PocModel::new(&cfg, vb)?;

        save_checkpoint(&vm, &cfg, &tok, &dir)?;

        // Collect file names inside dir.
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();

        assert_eq!(
            names,
            vec![
                "config.json".to_string(),
                "model.safetensors".to_string(),
                "tokenizer.json".to_string(),
            ],
            "checkpoint directory must contain exactly three files"
        );

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Milestone test 2: save → load → forward produces bit-identical logits
    // -----------------------------------------------------------------------

    /// The round-trip guarantee: logits produced by the original model on a
    /// fixed input must be bit-identical to logits produced by a model loaded
    /// from the checkpoint.
    #[test]
    fn test_checkpoint_round_trip_logits() -> Result<()> {
        let cfg = ModelConfig::nano();
        let tok = tiny_tokenizer(cfg.vocab_size);
        let dir = test_dir("round_trip");
        let device = Device::Cpu;

        // Build + initialise model.
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &device);
        let model_orig = PocModel::new(&cfg, vb)?;

        // Fixed input: seq of length 8, all token IDs = 5.
        let ids = Tensor::full(5u32, (1usize, 8usize), &device)?;
        let logits_orig = model_orig.forward(&ids)?;

        // Save checkpoint.
        save_checkpoint(&vm, &cfg, &tok, &dir)?;

        // Load checkpoint and reconstruct model.
        let (cfg2, _tok2, vb2) = load_checkpoint(&dir, &device)?;
        assert_eq!(cfg, cfg2, "loaded config must match original");

        let model_loaded = PocModel::new(&cfg2, vb2)?;
        let logits_loaded = model_loaded.forward(&ids)?;

        // Logits must be bit-identical (same f32 values, no floating tolerance needed).
        let orig_flat: Vec<f32> = logits_orig.flatten_all()?.to_vec1()?;
        let loaded_flat: Vec<f32> = logits_loaded.flatten_all()?.to_vec1()?;

        assert_eq!(
            orig_flat.len(),
            loaded_flat.len(),
            "logit tensor sizes must match"
        );
        for (i, (a, b)) in orig_flat.iter().zip(loaded_flat.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "logit mismatch at index {i}: orig={a} loaded={b}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Test 3: loaded ModelConfig equals original
    // -----------------------------------------------------------------------

    /// `save_checkpoint` → `load_checkpoint` must preserve the `ModelConfig`
    /// field-for-field (covered by `PartialEq`).
    #[test]
    fn test_load_config_matches() -> Result<()> {
        let cfg = ModelConfig::nano();
        let tok = tiny_tokenizer(cfg.vocab_size);
        let dir = test_dir("config_matches");
        let device = Device::Cpu;

        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &device);
        let _model = PocModel::new(&cfg, vb)?;

        save_checkpoint(&vm, &cfg, &tok, &dir)?;

        let (cfg_loaded, _, _) = load_checkpoint(&dir, &device)?;
        assert_eq!(
            cfg, cfg_loaded,
            "ModelConfig must survive the save → load round-trip unchanged"
        );

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
