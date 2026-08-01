//! `src/eval.rs` — Evaluation harness (Phase 5).
//!
//! Provides two independent scoring functions that work against **any**
//! checkpoint:
//!
//! | Function | Input | Output |
//! |---|---|---|
//! | [`probe_accuracy`] | `&[ClozeProbe]` | correct / total, per-probe verdicts |
//! | [`perplexity`] | `&[Example]` | `exp(mean CE loss)` |
//!
//! Both are pure functions of `(model, tokenizer, data, device)` — they do
//! **not** load a checkpoint themselves.  The higher-level convenience wrapper
//! [`run_eval`] loads a checkpoint from disk and calls both.
//!
//! # Probe accuracy algorithm
//!
//! ```text
//! for each ClozeProbe { prompt, expected, … }:
//!   ids       = [BOS_ID] ++ tokenizer.encode(prompt)
//!   input     = Tensor::from_vec(ids, [1, T], device)
//!   logits    = model.forward(&input)          → [1, T, V]
//!   next_dist = logits[0, T-1, :]              → [V]
//!   pred_id   = argmax(next_dist)              → u32
//!   pred_text = tokenizer.decode(&[pred_id])
//!   correct   = pred_text.trim() == expected.trim()
//! ```
//!
//! **Exact match on the first predicted token** — correct for this dataset
//! because every value ("blue", "painting", "teacher") is a single token
//! after ByteLevel BPE.
//!
//! # Perplexity algorithm
//!
//! ```text
//! total_nll    = 0.0
//! total_tokens = 0
//! for each Example { text }:
//!   ids    = [BOS_ID] ++ tokenizer.encode(text), truncate to max_seq_len
//!   input  = ids[0..T-1]    target = ids[1..T]
//!   logits = model.forward(&input_tensor)      → [1, T-1, V]
//!   loss   = cross_entropy(logits_flat, target_flat)   # mean over T-1 positions
//!   total_nll    += loss * (T-1)   # re-weight by length
//!   total_tokens += T-1
//! perplexity = exp(total_nll / total_tokens)
//! ```

use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor};

use candle_nn::loss;

use crate::checkpoint::load_checkpoint;
use crate::dataset::names_facts::{read_jsonl, ClozeProbe, Example};
use crate::error::Result;
use crate::model::PocModel;
use crate::tokenizer::{BpeTokenizer, BOS_ID};

// ---------------------------------------------------------------------------
// Output types
// ---------------------------------------------------------------------------

/// Verdict for a single cloze probe.
#[derive(Debug, Clone)]
#[allow(dead_code)] // all fields used in cmd_eval verbose output and future reporting
pub struct ProbeResult {
    /// Entity name, e.g. `"Alice"`.
    pub name: String,
    /// Attribute category, e.g. `"favorite_color"`.
    pub attribute: String,
    /// Full prompt fed to the model, e.g. `"Alice's favorite color is"`.
    pub prompt: String,
    /// Expected completion, e.g. `" blue"`.
    pub expected: String,
    /// First token predicted by the model, e.g. `" blue"`.
    pub predicted: String,
    /// Whether `predicted.trim() == expected.trim()`.
    pub correct: bool,
}

/// Aggregate evaluation report returned by [`probe_accuracy`] and [`run_eval`].
#[derive(Debug, Clone)]
pub struct EvalReport {
    /// Fraction of probes answered correctly: `n_correct / n_total`.
    pub probe_accuracy: f32,
    /// Token-weighted perplexity over the probe examples (if computed).
    /// `None` when called without an `examples` slice (probe-only mode).
    pub perplexity: Option<f32>,
    /// Number of correct probes.
    pub n_correct: usize,
    /// Total number of probes evaluated.
    pub n_total: usize,
    /// Per-probe detail (same order as the input slice).
    pub results: Vec<ProbeResult>,
}

// ---------------------------------------------------------------------------
// probe_accuracy
// ---------------------------------------------------------------------------

/// Score a model on a set of cloze probes using exact first-token match.
///
/// # Arguments
///
/// - `model`     — the model to evaluate (already loaded, weights frozen)
/// - `tokenizer` — the BPE tokenizer matching the model's vocabulary
/// - `probes`    — cloze probes from `data/stage1_forgetting_probes.jsonl`
/// - `device`    — compute device (always `Device::Cpu` in this project)
///
/// # Returns
///
/// An [`EvalReport`] with `perplexity = None` (use [`perplexity`] separately
/// or call [`run_eval`] for a combined report).
///
/// # Errors
///
/// Returns `PocError::Tokenizer` if encoding fails, or `PocError::Candle`
/// if the forward pass fails.
pub fn probe_accuracy(
    model: &PocModel,
    tokenizer: &BpeTokenizer,
    probes: &[ClozeProbe],
    device: &Device,
) -> Result<EvalReport> {
    let mut results = Vec::with_capacity(probes.len());

    for probe in probes {
        // Build input: [BOS] + encode(prompt)
        let mut ids = vec![BOS_ID];
        ids.extend(tokenizer.encode(&probe.prompt)?);
        let t = ids.len();

        let input = Tensor::from_vec(ids, (1usize, t), device)?.to_dtype(DType::U32)?;

        // Forward pass → [1, T, V]
        let logits = model.forward(&input)?;

        // Extract the last-position distribution → [V]
        // logits shape: [1, T, vocab_size]; select last time step then squeeze batch.
        let last_logits = logits.i((0, t - 1))?; // [V]

        // Greedy argmax — no temperature, no sampling.
        let pred_id = last_logits.argmax(0)?.to_scalar::<u32>()?;

        // Decode the predicted token.
        let predicted = tokenizer.decode(&[pred_id])?;

        // Exact-match comparison (trim both sides to ignore whitespace).
        let correct = predicted.trim() == probe.expected.trim();

        results.push(ProbeResult {
            name: probe.name.clone(),
            attribute: probe.attribute.clone(),
            prompt: probe.prompt.clone(),
            expected: probe.expected.clone(),
            predicted,
            correct,
        });
    }

    let n_total = results.len();
    let n_correct = results.iter().filter(|r| r.correct).count();
    let probe_accuracy = if n_total == 0 {
        0.0
    } else {
        n_correct as f32 / n_total as f32
    };

    Ok(EvalReport {
        probe_accuracy,
        perplexity: None,
        n_correct,
        n_total,
        results,
    })
}

// ---------------------------------------------------------------------------
// perplexity
// ---------------------------------------------------------------------------

/// Compute token-length-weighted perplexity over a set of examples.
///
/// Iterates one example at a time (batch_size = 1) to avoid padding
/// complexity. On a 640-example corpus with the nano model this takes
/// well under 1 second on CPU.
///
/// # Arguments
///
/// - `model`       — the model to evaluate (already loaded, weights frozen)
/// - `tokenizer`   — the BPE tokenizer matching the model's vocabulary
/// - `examples`    — sentences to score
/// - `max_seq_len` — the model's configured max sequence length; each encoded
///   sentence is truncated to this length so the position-embedding lookup
///   never overflows
/// - `device`      — compute device (always `Device::Cpu` in this project)
///
/// # Returns
///
/// `exp(total_nll / total_tokens)` — lower is better.
/// Returns `f32::INFINITY` if `examples` is empty or every example is
/// too short to form an (input, target) pair.
pub fn perplexity(
    model: &PocModel,
    tokenizer: &BpeTokenizer,
    examples: &[Example],
    max_seq_len: usize,
    device: &Device,
) -> Result<f32> {
    let mut total_nll: f64 = 0.0;
    let mut total_tokens: usize = 0;

    for ex in examples {
        // Encode: [BOS] + tokens, truncated to the model's max_seq_len so the
        // position-embedding lookup never overflows.
        let mut ids = vec![BOS_ID];
        ids.extend(tokenizer.encode(&ex.text)?);
        ids.truncate(max_seq_len);

        let t = ids.len();
        if t < 2 {
            // Need at least 2 tokens to form (input, target).
            continue;
        }

        let input_ids: Vec<u32> = ids[..t - 1].to_vec();
        let target_ids: Vec<u32> = ids[1..t].to_vec();
        let seq_len = input_ids.len(); // t - 1

        let input = Tensor::from_vec(input_ids, (1usize, seq_len), device)?.to_dtype(DType::U32)?;
        let target =
            Tensor::from_vec(target_ids, (1usize, seq_len), device)?.to_dtype(DType::U32)?;

        // Forward → [1, seq_len, V]
        let logits = model.forward(&input)?;
        let vocab = logits.dim(2)?;

        // Flatten for cross_entropy: [seq_len, V] and [seq_len]
        let flat_logits = logits.reshape((seq_len, vocab))?;
        let flat_target = target.flatten_all()?;

        // Mean NLL over this sequence (candle cross_entropy returns mean).
        let mean_nll = loss::cross_entropy(&flat_logits, &flat_target)?.to_scalar::<f32>()?;

        // Accumulate length-weighted sum.
        total_nll += (mean_nll as f64) * (seq_len as f64);
        total_tokens += seq_len;
    }

    if total_tokens == 0 {
        return Ok(f32::INFINITY);
    }

    let avg_nll = (total_nll / total_tokens as f64) as f32;
    Ok(avg_nll.exp())
}

// ---------------------------------------------------------------------------
// run_eval  (convenience wrapper)
// ---------------------------------------------------------------------------

/// Load a checkpoint from disk and evaluate it on a probe file.
///
/// Combines [`probe_accuracy`] and [`perplexity`] into a single call:
///
/// ```text
/// load_checkpoint(checkpoint_dir)
///   → probe_accuracy(model, tokenizer, probes)
///   → perplexity(model, tokenizer, probe_examples)
///   → EvalReport { probe_accuracy, perplexity, … }
/// ```
///
/// # Arguments
///
/// - `checkpoint_dir` — directory containing `model.safetensors`,
///   `config.json`, and `tokenizer.json`
/// - `probe_path` — path to a JSONL file of [`ClozeProbe`] entries
///   (typically `data/stage1_forgetting_probes.jsonl`)
/// - `device` — compute device
///
/// # Errors
///
/// Propagates errors from [`load_checkpoint`], JSONL parsing, tokenization,
/// or the model forward pass.
pub fn run_eval(checkpoint_dir: &Path, probe_path: &Path, device: &Device) -> Result<EvalReport> {
    // 1. Load checkpoint.
    let (cfg, tokenizer, vb) = load_checkpoint(checkpoint_dir, device)?;
    let model = PocModel::new(&cfg, vb)?;

    // 2. Load probes.
    let probes: Vec<ClozeProbe> = read_jsonl(probe_path)?;

    // 3. Probe accuracy.
    let mut report = probe_accuracy(&model, &tokenizer, &probes, device)?;

    // 4. Perplexity — re-use the probe examples as text (ClozeProbe → Example
    //    approximation: reconstruct the full sentence from prompt + expected).
    let examples: Vec<Example> = probes
        .iter()
        .map(|p| Example {
            name: p.name.clone(),
            attribute: p.attribute.clone(),
            value: p.expected.trim().to_string(),
            // Reconstruct the full sentence: prompt + expected + "."
            text: format!("{}{}.", p.prompt, p.expected),
        })
        .collect();

    let ppl = perplexity(&model, &tokenizer, &examples, cfg.max_seq_len, device)?;
    report.perplexity = Some(ppl);

    Ok(report)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    use candle_core::Device;

    use crate::config::{ModelConfig, TrainConfig};
    use crate::dataset::names_facts::{to_cloze_probes, write_jsonl};
    use crate::tokenizer::BpeTokenizer;
    use crate::train::train_stage1;

    // -----------------------------------------------------------------------
    // Shared fixture helpers
    // -----------------------------------------------------------------------

    /// Ten fixed sentences used across all eval tests.
    const FIXTURE_SENTENCES: &[(&str, &str, &str)] = &[
        ("Alice", "favorite_color", "blue"),
        ("Raj", "hobby", "painting"),
        ("Maria", "occupation", "teacher"),
        ("Kenji", "pet", "cat"),
        ("Dani", "hobby", "cooking"),
        ("Fen", "favorite_color", "red"),
        ("Leo", "occupation", "doctor"),
        ("Mia", "pet", "dog"),
        ("Aria", "favorite_color", "green"),
        ("Sam", "hobby", "cycling"),
    ];

    /// Attribute-index → prompt template (must match names_facts.rs render_prompt).
    fn render_prompt(attr: &str, name: &str) -> String {
        match attr {
            "favorite_color" => format!("{name}'s favorite color is"),
            "hobby" => format!("{name}'s hobby is"),
            "occupation" => format!("{name} works as a"),
            "pet" => format!("{name}'s pet is a"),
            _ => format!("{name}'s {attr} is"),
        }
    }

    /// Build a tiny tokenizer + corpus files in a temp directory.
    /// Returns (tokenizer, corpus_jsonl_path, probes_jsonl_path, temp_dir).
    fn setup_fixture(
        test_name: &str,
    ) -> (
        BpeTokenizer,
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
    ) {
        let dir = std::env::temp_dir().join(format!("clpoc_eval_{test_name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Write plain-text corpus for tokenizer training.
        let txt_path = dir.join("corpus.txt");
        {
            let mut f = std::fs::File::create(&txt_path).unwrap();
            for (name, attr, val) in FIXTURE_SENTENCES {
                let prompt = render_prompt(attr, name);
                writeln!(f, "{prompt} {val}.").unwrap();
            }
        }

        // Build tokenizer.
        let tok = BpeTokenizer::train(&txt_path, 300).unwrap();

        // Write corpus JSONL.
        let jsonl_path = dir.join("corpus.jsonl");
        {
            let mut f = std::fs::File::create(&jsonl_path).unwrap();
            for (name, attr, val) in FIXTURE_SENTENCES {
                let prompt = render_prompt(attr, name);
                writeln!(
                    f,
                    r#"{{"name":"{name}","attribute":"{attr}","value":"{val}","text":"{prompt} {val}."}}"#
                )
                .unwrap();
            }
        }

        // Build ClozeProbe JSONL from the same sentences.
        let probes_path = dir.join("probes.jsonl");
        {
            let examples: Vec<Example> = FIXTURE_SENTENCES
                .iter()
                .map(|(name, attr, val)| {
                    let prompt = render_prompt(attr, name);
                    Example {
                        name: name.to_string(),
                        attribute: attr.to_string(),
                        value: val.to_string(),
                        text: format!("{prompt} {val}."),
                    }
                })
                .collect();
            let probes = to_cloze_probes(&examples);
            write_jsonl(&probes, &probes_path).unwrap();
        }

        (tok, jsonl_path, probes_path, dir)
    }

    /// Train a tiny model for `steps` steps on the fixture corpus.
    /// Returns (model, tokenizer) ready for eval.
    fn train_fixture_model(
        test_name: &str,
        steps: usize,
    ) -> (PocModel, BpeTokenizer, std::path::PathBuf) {
        let (tok, jsonl_path, probes_path, dir) = setup_fixture(test_name);

        let mut model_cfg = ModelConfig::nano();
        model_cfg.vocab_size = tok.vocab_size();

        let train_cfg = TrainConfig {
            lr: 5e-2, // high LR for fast convergence in tests
            batch_size: 4,
            max_steps: steps,
            warmup_steps: 10,
            eval_steps: steps + 1, // suppress mid-run logging
            ..TrainConfig::default()
        };

        let (trainer, _) = train_stage1(&jsonl_path, &tok, &model_cfg, &train_cfg).unwrap();
        let _ = probes_path; // keep dir alive
        (trainer.model, tok, dir)
    }

    // -----------------------------------------------------------------------
    // Test 1: trained model achieves > 90% probe accuracy
    // -----------------------------------------------------------------------

    /// A model trained 300 steps on the 10-probe fixture must answer > 90%
    /// of probes correctly. This confirms the model has memorised the
    /// names-facts associations and that probe_accuracy correctly detects it.
    #[test]
    fn test_probe_accuracy_trained_model() -> Result<()> {
        let (model, tok, _dir) = train_fixture_model("trained_acc", 300);
        let device = Device::Cpu;

        let (_, _, probes_path, _) = setup_fixture("trained_acc_probes");
        let probes: Vec<ClozeProbe> = read_jsonl(&probes_path)?;

        let report = probe_accuracy(&model, &tok, &probes, &device)?;

        assert_eq!(report.n_total, probes.len());
        assert_eq!(
            report.n_correct + (report.n_total - report.n_correct),
            report.n_total
        );
        assert!(
            report.probe_accuracy >= 0.9,
            "trained model should score ≥90% on the fixture probes it was trained on, \
             got {:.1}% ({}/{})",
            report.probe_accuracy * 100.0,
            report.n_correct,
            report.n_total
        );

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Test 2: random-init model scores near-chance (sanity floor)
    // -----------------------------------------------------------------------

    /// A randomly-initialised model should score well below 50% on the
    /// fixture probes. This is the sanity floor — if a random model scored
    /// > 50% we would be measuring something wrong.
    #[test]
    fn test_probe_accuracy_random_init() -> Result<()> {
        let (tok, _, probes_path, _dir) = setup_fixture("random_acc");
        let device = Device::Cpu;

        // Random-init model (no training).
        let mut model_cfg = ModelConfig::nano();
        model_cfg.vocab_size = tok.vocab_size();
        let model = PocModel::random_init(&model_cfg)?;

        let probes: Vec<ClozeProbe> = read_jsonl(&probes_path)?;
        let report = probe_accuracy(&model, &tok, &probes, &device)?;

        assert!(
            report.probe_accuracy < 0.5,
            "random-init model should score <50% (got {:.1}%)",
            report.probe_accuracy * 100.0
        );

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Test 3: perplexity decreases with training
    // -----------------------------------------------------------------------

    /// Perplexity of a trained model must be strictly lower than that of a
    /// random-init model on the same examples.
    #[test]
    fn test_perplexity_decreases_with_training() -> Result<()> {
        let (tok, jsonl_path, _, _dir) = setup_fixture("ppl_test");
        let device = Device::Cpu;

        let examples: Vec<Example> = read_jsonl(&jsonl_path)?;

        // Random model perplexity.
        let mut model_cfg = ModelConfig::nano();
        model_cfg.vocab_size = tok.vocab_size();
        let random_model = PocModel::random_init(&model_cfg)?;
        let ppl_random = perplexity(
            &random_model,
            &tok,
            &examples,
            model_cfg.max_seq_len,
            &device,
        )?;

        // Trained model perplexity.
        let (trained_model, tok2, _dir2) = train_fixture_model("ppl_trained", 200);
        let ppl_trained = perplexity(
            &trained_model,
            &tok2,
            &examples,
            model_cfg.max_seq_len,
            &device,
        )?;

        assert!(
            ppl_trained < ppl_random,
            "trained perplexity ({ppl_trained:.2}) should be lower than \
             random perplexity ({ppl_random:.2})"
        );

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Test 4: EvalReport arithmetic consistency
    // -----------------------------------------------------------------------

    /// `n_correct + n_wrong == n_total` and `probe_accuracy == n_correct / n_total`.
    #[test]
    fn test_eval_report_fields() -> Result<()> {
        let (tok, _, probes_path, _dir) = setup_fixture("report_fields");
        let device = Device::Cpu;

        let mut model_cfg = ModelConfig::nano();
        model_cfg.vocab_size = tok.vocab_size();
        let model = PocModel::random_init(&model_cfg)?;

        let probes: Vec<ClozeProbe> = read_jsonl(&probes_path)?;
        let report = probe_accuracy(&model, &tok, &probes, &device)?;

        // Arithmetic consistency.
        assert_eq!(
            report.n_correct + (report.n_total - report.n_correct),
            report.n_total,
            "n_correct + n_wrong must equal n_total"
        );

        let expected_accuracy = report.n_correct as f32 / report.n_total as f32;
        assert!(
            (report.probe_accuracy - expected_accuracy).abs() < 1e-5,
            "probe_accuracy field must equal n_correct / n_total"
        );

        // Results vec length must match n_total.
        assert_eq!(report.results.len(), report.n_total);

        // Count from results vec must match n_correct.
        let counted = report.results.iter().filter(|r| r.correct).count();
        assert_eq!(counted, report.n_correct);

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Test 5: run_eval round-trip via saved checkpoint
    // -----------------------------------------------------------------------

    /// Save a trained model as a checkpoint, then call `run_eval` on it.
    /// The returned report must have n_total > 0 and finite perplexity.
    #[test]
    fn test_run_eval_round_trip() -> Result<()> {
        use crate::checkpoint::save_checkpoint;

        let (tok, jsonl_path, probes_path, dir) = setup_fixture("run_eval_rt");
        let device = Device::Cpu;

        let mut model_cfg = ModelConfig::nano();
        model_cfg.vocab_size = tok.vocab_size();

        let train_cfg = TrainConfig {
            lr: 5e-2,
            batch_size: 4,
            max_steps: 50,
            warmup_steps: 5,
            eval_steps: 100,
            ..TrainConfig::default()
        };

        let (trainer, _) = train_stage1(&jsonl_path, &tok, &model_cfg, &train_cfg)?;

        // Save checkpoint.
        let ckpt_dir = dir.join("checkpoint");
        save_checkpoint(&trainer.vm, &trainer.model_cfg, &tok, &ckpt_dir)?;

        // run_eval loads the checkpoint and scores it.
        let report = run_eval(&ckpt_dir, &probes_path, &device)?;

        assert!(report.n_total > 0, "run_eval must find at least one probe");
        assert!(
            report.perplexity.map(|p| p.is_finite()).unwrap_or(false),
            "perplexity must be finite"
        );
        assert!(
            report.probe_accuracy >= 0.0 && report.probe_accuracy <= 1.0,
            "probe_accuracy must be in [0, 1]"
        );

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
