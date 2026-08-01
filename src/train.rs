//! `src/train.rs` — Stage 1 training loop.
//!
//! Implements the standard causal language-model training objective on the
//! names-facts corpus (ARCHITECTURE.md §9):
//!
//! ```text
//! random init  →  train on names-facts corpus  →  save checkpoints/stage1/
//! ```
//!
//! # Data pipeline
//!
//! ```text
//! stage1_names_facts.jsonl
//!   │  read_jsonl::<Example>
//!   ▼
//! Vec<Example>
//!   │  encode each example.text → Vec<u32>
//!   │  prepend BOS_ID
//!   │  truncate to max_seq_len
//!   ▼
//! Vec<Vec<u32>>   (one padded sequence per example)
//!   │  sample random batch of batch_size rows
//!   │  input  = batch[:, 0..T-1]
//!   │  target = batch[:, 1..T  ]
//!   ▼
//! cross_entropy(logits[B,T-1,V], targets[B,T-1])  →  backward  →  AdamW step
//! ```
//!
//! # LR schedule
//!
//! Linear warm-up from 0 to `train_cfg.lr` over `train_cfg.warmup_steps`, then
//! constant. Applied at the start of every step via
//! `optimizer.set_learning_rate(warmup_lr)`.

#![allow(dead_code)]

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_nn::{loss, AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::SeedableRng;

use crate::config::{ModelConfig, TrainConfig};
use crate::dataset::names_facts::{read_jsonl, Example};
use crate::error::Result;
use crate::model::PocModel;
use crate::tokenizer::{BpeTokenizer, BOS_ID};

// ---------------------------------------------------------------------------
// Trainer
// ---------------------------------------------------------------------------

/// Owns the model, its weight store, and the optimizer together.
///
/// The [`VarMap`] must outlive both the [`PocModel`] and the [`AdamW`]
/// optimizer — dropping it would invalidate the underlying `Var` tensors.
/// Keeping all three in one struct guarantees the correct lifetime ordering.
pub struct Trainer {
    /// The decoder-only transformer being trained.
    pub model: PocModel,
    /// Owns all weight `Var`s; kept alive for the model and optimizer.
    pub vm: VarMap,
    /// AdamW optimizer operating on `vm.all_vars()`.
    optimizer: AdamW,
    /// Training hyper-parameters.
    pub cfg: TrainConfig,
    /// Model architecture config, stored for checkpoint saving.
    pub model_cfg: ModelConfig,
    /// Current gradient-update step count (0-indexed).
    pub step: usize,
}

impl Trainer {
    /// Construct a freshly-initialised trainer.
    ///
    /// Builds a new [`VarMap`] → [`PocModel`] → [`AdamW`] chain from scratch.
    /// All weights are randomly initialised by candle-nn's default `Init` scheme
    /// (typically kaiming-uniform for linear layers, ones for norms).
    ///
    /// # Arguments
    ///
    /// - `model_cfg` — transformer architecture (layers, width, vocab, …)
    /// - `train_cfg` — optimizer and schedule settings (lr, batch_size, steps, …)
    pub fn new(model_cfg: &ModelConfig, train_cfg: TrainConfig) -> Result<Self> {
        let device = Device::Cpu;

        // Build VarMap + VarBuilder + model.
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &device);
        let model = PocModel::new(model_cfg, vb)?;

        // Collect all float Vars and hand them to AdamW.
        let vars = vm.all_vars();
        let params = ParamsAdamW {
            lr: train_cfg.lr,
            ..ParamsAdamW::default()
        };
        let optimizer = AdamW::new(vars, params)?;

        Ok(Self {
            model,
            vm,
            optimizer,
            cfg: train_cfg,
            model_cfg: model_cfg.clone(),
            step: 0,
        })
    }

    // -----------------------------------------------------------------------
    // Single gradient step
    // -----------------------------------------------------------------------

    /// Run one forward + backward + AdamW update on a pre-formed batch.
    ///
    /// # Arguments
    ///
    /// - `input_ids`  : `[B, T]` token IDs — the "context" (first T tokens)
    /// - `target_ids` : `[B, T]` token IDs — the "labels" (tokens shifted by 1)
    ///
    /// # Returns
    ///
    /// The scalar cross-entropy loss as `f32`.
    ///
    /// # Loss computation
    ///
    /// ```text
    /// logits      [B, T, V]  =  model.forward(input_ids)
    /// flat_logits [B*T, V]   =  logits.reshape(...)
    /// flat_targets[B*T]      =  target_ids.flatten_all()
    /// loss = cross_entropy(flat_logits, flat_targets)
    /// optimizer.backward_step(&loss)
    /// ```
    pub fn step_batch(&mut self, input_ids: &Tensor, target_ids: &Tensor) -> Result<f32> {
        // Apply linear warm-up LR before the step.
        let lr = self.warmup_lr();
        self.optimizer.set_learning_rate(lr);

        // Forward pass.
        let logits = self.model.forward(input_ids)?; // [B, T, V]
        let (batch, seq, vocab) = logits.dims3()?;

        // Flatten to 2D for cross_entropy: [B*T, V] and [B*T].
        let flat_logits = logits.reshape((batch * seq, vocab))?;
        let flat_targets = target_ids.flatten_all()?;

        // Cross-entropy loss (mean over all token positions).
        let loss = loss::cross_entropy(&flat_logits, &flat_targets)?;

        // Backward pass + AdamW weight update.
        self.optimizer.backward_step(&loss)?;

        // Extract scalar loss value.
        let loss_val = loss.to_scalar::<f32>()?;

        self.step += 1;
        Ok(loss_val)
    }

    // -----------------------------------------------------------------------
    // LR schedule
    // -----------------------------------------------------------------------

    /// Compute the learning rate for the current step with linear warm-up.
    ///
    /// - Steps 0..warmup_steps: ramp linearly from `lr / warmup_steps` up to `cfg.lr`.
    ///   (Step 0 uses `lr / warmup_steps`, not exactly 0, so the first gradient
    ///   step still produces a meaningful update.)
    /// - Steps warmup_steps..: constant at `cfg.lr`.
    fn warmup_lr(&self) -> f64 {
        if self.cfg.warmup_steps == 0 {
            return self.cfg.lr;
        }
        let progress = (self.step + 1).min(self.cfg.warmup_steps) as f64;
        self.cfg.lr * progress / self.cfg.warmup_steps as f64
    }
}

// ---------------------------------------------------------------------------
// Data pipeline helpers
// ---------------------------------------------------------------------------

/// Load the names-facts JSONL corpus and encode every sentence to a padded
/// sequence of token IDs ready for batching.
///
/// Each sequence is:
/// ```text
/// [BOS_ID]  +  encode(example.text)   →  truncate to max_seq_len
/// ```
///
/// Sequences shorter than `max_seq_len` are left as-is (batching will
/// truncate all sequences in a batch to the shortest one).
///
/// Returns `Vec<Vec<u32>>` — one row per training example.
fn build_sequences(
    corpus_path: &Path,
    tokenizer: &BpeTokenizer,
    max_seq_len: usize,
) -> Result<Vec<Vec<u32>>> {
    let examples: Vec<Example> = read_jsonl(corpus_path)?;

    let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(examples.len());
    for ex in &examples {
        let mut ids = vec![BOS_ID];
        ids.extend(tokenizer.encode(&ex.text)?);
        ids.truncate(max_seq_len);
        if ids.len() < 2 {
            // Need at least 2 tokens to form an (input, target) pair.
            continue;
        }
        seqs.push(ids);
    }

    Ok(seqs)
}

/// Sample `batch_size` sequences, align them to the same length (min length in
/// the batch), and stack into `[B, T]` tensors for `(input, target)`.
///
/// Input  = `seq[0..T-1]` (first T-1 tokens)
/// Target = `seq[1..T  ]` (last  T-1 tokens, shifted by 1)
fn sample_batch(
    seqs: &[Vec<u32>],
    batch_size: usize,
    rng: &mut impl rand::Rng,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    // Sample with replacement if corpus < batch_size.
    let indices: Vec<usize> = (0..batch_size)
        .map(|_| rng.gen_range(0..seqs.len()))
        .collect();

    // Find minimum sequence length in this batch (at least 2).
    let min_len = indices
        .iter()
        .map(|&i| seqs[i].len())
        .min()
        .unwrap_or(2)
        .max(2);

    let t = min_len - 1; // number of (input, target) token positions

    // Build flat u32 vectors for input and target.
    let mut input_flat: Vec<u32> = Vec::with_capacity(batch_size * t);
    let mut target_flat: Vec<u32> = Vec::with_capacity(batch_size * t);

    for &i in &indices {
        let seq = &seqs[i];
        input_flat.extend_from_slice(&seq[0..t]);
        target_flat.extend_from_slice(&seq[1..min_len]);
    }

    let input_ids = Tensor::from_vec(input_flat, (batch_size, t), device)?.to_dtype(DType::U32)?;
    let target_ids =
        Tensor::from_vec(target_flat, (batch_size, t), device)?.to_dtype(DType::U32)?;

    Ok((input_ids, target_ids))
}

// ---------------------------------------------------------------------------
// Public training entry point
// ---------------------------------------------------------------------------

/// Run the full Stage 1 training loop and return the trained `Trainer` +
/// per-step loss history.
///
/// # Arguments
///
/// - `corpus_path` — path to `data/stage1_names_facts.jsonl`
/// - `tokenizer`   — the BPE tokenizer (already trained on the corpus vocabulary)
/// - `model_cfg`   — transformer architecture
/// - `train_cfg`   — training hyper-parameters
///
/// # Returns
///
/// `(Trainer, Vec<f32>)` — the trainer (containing the trained model + VarMap
/// needed for checkpoint saving) and the loss recorded at every step.
///
/// # Algorithm
///
/// ```text
/// 1. Load + encode corpus   →  Vec<Vec<u32>>
/// 2. Trainer::new           →  random-init model + AdamW
/// 3. for step in 0..max_steps:
///      a. sample batch (random, with seed-based RNG)
///      b. step_batch → loss  (includes backward + weight update)
///      c. log every eval_steps
/// 4. return (trainer, losses)
/// ```
pub fn train_stage1(
    corpus_path: &Path,
    tokenizer: &BpeTokenizer,
    model_cfg: &ModelConfig,
    train_cfg: &TrainConfig,
) -> Result<(Trainer, Vec<f32>)> {
    let device = Device::Cpu;

    // Clone so we can clamp warmup_steps without mutating the caller's config.
    let mut train_cfg = train_cfg.clone();

    // Clamp warmup_steps so it never exceeds max_steps / 2 — otherwise the
    // entire run is warmup and the model never trains at peak LR. This is
    // especially important when `--steps` is overridden on the CLI (e.g.
    // `--steps 200` with the default `warmup_steps = 200`).
    if train_cfg.max_steps > 1 && train_cfg.warmup_steps > train_cfg.max_steps / 2 {
        let clamped = (train_cfg.max_steps / 2).max(1);
        println!(
            "  Note: clamped warmup_steps {} → {} (max_steps/2) so the run reaches peak LR.",
            train_cfg.warmup_steps, clamped,
        );
        train_cfg.warmup_steps = clamped;
    }

    // Load and encode the training corpus.
    println!("  Loading corpus from {} …", corpus_path.display());
    let seqs = build_sequences(corpus_path, tokenizer, model_cfg.max_seq_len)?;
    println!("  {} sequences ready for training.", seqs.len());

    if seqs.is_empty() {
        return Err(crate::error::PocError::Config(
            "training corpus is empty — run `generate-data` first".to_string(),
        ));
    }

    // Initialise trainer (random weights + AdamW).
    let mut trainer = Trainer::new(model_cfg, train_cfg.clone())?;

    // Seeded RNG for batch sampling — reproducible across runs.
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    let mut losses: Vec<f32> = Vec::with_capacity(train_cfg.max_steps);

    println!(
        "  Training for {} steps  (batch={}, lr={}, warmup={})",
        train_cfg.max_steps, train_cfg.batch_size, train_cfg.lr, train_cfg.warmup_steps
    );

    for step in 0..train_cfg.max_steps {
        let (input_ids, target_ids) = sample_batch(&seqs, train_cfg.batch_size, &mut rng, &device)?;

        let loss = trainer.step_batch(&input_ids, &target_ids)?;
        losses.push(loss);

        if step == 0 || (step + 1) % train_cfg.eval_steps == 0 {
            // Smoothed loss: mean of last min(eval_steps, step+1) values.
            let window = train_cfg.eval_steps.min(step + 1);
            let smooth: f32 = losses[losses.len().saturating_sub(window)..]
                .iter()
                .sum::<f32>()
                / window as f32;
            println!(
                "  step {:>5} / {}  loss={:.4}  smooth={:.4}  lr={:.2e}",
                step + 1,
                train_cfg.max_steps,
                loss,
                smooth,
                trainer.warmup_lr()
            );
        }
    }

    println!("  Training complete.");
    Ok((trainer, losses))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    use candle_core::{Device, Tensor};

    use crate::config::{ModelConfig, TrainConfig};

    // -----------------------------------------------------------------------
    // Helper: build a tiny BpeTokenizer from an inline string corpus.
    // -----------------------------------------------------------------------

    fn tiny_tokenizer_and_corpus(test_name: &str) -> (BpeTokenizer, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("clpoc_train_{test_name}"));
        std::fs::create_dir_all(&dir).unwrap();

        // Write a small corpus text file for tokenizer training.
        let corpus_txt = dir.join("corpus.txt");
        let mut f = std::fs::File::create(&corpus_txt).unwrap();
        let sentences = [
            "Alice's favorite color is blue.",
            "Raj's hobby is painting.",
            "Maria works as a teacher.",
            "Kenji's pet is a cat.",
            "Dani's hobby is cooking.",
            "Fen's favorite color is red.",
            "Leo works as a doctor.",
            "Mia's pet is a dog.",
            "Aria's favorite color is green.",
            "Sam's hobby is cycling.",
        ];
        for s in &sentences {
            writeln!(f, "{s}").unwrap();
        }

        // Write a JSONL corpus for training.
        let jsonl_path = dir.join("corpus.jsonl");
        let mut jf = std::fs::File::create(&jsonl_path).unwrap();
        for s in &sentences {
            writeln!(
                jf,
                r#"{{"name":"X","attribute":"a","value":"v","text":"{s}"}}"#
            )
            .unwrap();
        }

        let tok = BpeTokenizer::train(&corpus_txt, 200).unwrap();
        (tok, jsonl_path)
    }

    // -----------------------------------------------------------------------
    // Test 1: step_batch returns a valid (non-NaN, non-Inf) loss
    // -----------------------------------------------------------------------

    /// A single gradient step on a random batch must return a finite f32 loss.
    #[test]
    fn test_step_batch_no_nan() -> Result<()> {
        let cfg = ModelConfig::nano();
        let train_cfg = TrainConfig {
            max_steps: 1,
            batch_size: 2,
            warmup_steps: 0,
            ..TrainConfig::default()
        };

        let mut trainer = Trainer::new(&cfg, train_cfg)?;
        let device = Device::Cpu;

        // batch_size=2, seq_len=8 — all token IDs = 5 (well within vocab)
        let input_ids = Tensor::full(5u32, (2usize, 8usize), &device)?;
        let target_ids = Tensor::full(5u32, (2usize, 8usize), &device)?;

        let loss = trainer.step_batch(&input_ids, &target_ids)?;

        assert!(
            loss.is_finite(),
            "step_batch must return a finite loss, got {loss}"
        );
        assert!(
            loss >= 0.0,
            "cross-entropy loss must be non-negative, got {loss}"
        );

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Test 2: loss decreases over a short training run
    // -----------------------------------------------------------------------

    /// Run 60 steps on a tiny 10-sentence corpus.
    /// The smoothed loss over the second half must be lower than the first half,
    /// confirming the model is actually learning.
    ///
    /// Uses a very aggressive learning rate (3e-2) so convergence is visible
    /// within 60 steps on a tiny synthetic corpus.
    #[test]
    fn test_loss_decreases() -> Result<()> {
        let mut cfg = ModelConfig::nano();
        // Use a vocabulary capped at 200 to match our tiny tokenizer.
        cfg.vocab_size = 200;

        let train_cfg = TrainConfig {
            lr: 3e-2,
            batch_size: 4,
            max_steps: 60,
            warmup_steps: 5,
            eval_steps: 60, // silence step-level logging
            ..TrainConfig::default()
        };

        let (tok, jsonl_path) = tiny_tokenizer_and_corpus("loss_decreases");

        let (_trainer, losses) = train_stage1(&jsonl_path, &tok, &cfg, &train_cfg)?;

        assert_eq!(losses.len(), 60);

        let first_half: f32 = losses[..30].iter().sum::<f32>() / 30.0;
        let second_half: f32 = losses[30..].iter().sum::<f32>() / 30.0;

        assert!(
            second_half < first_half,
            "smoothed loss should decrease: first_half={first_half:.4} second_half={second_half:.4}"
        );

        Ok(())
    }
}
