mod checkpoint;
mod config;
mod dataset;
mod error;
mod eval;
mod model;
mod tokenizer;
mod train;

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use crate::dataset::NamesFactsCorpus;

// ---------------------------------------------------------------------------
// Top-level CLI
// ---------------------------------------------------------------------------

/// continual-learning-poc — a tiny decoder-only transformer research testbed
/// for studying catastrophic forgetting and continual learning.
///
/// Trains in two stages on synthetic corpora, saves real model artifacts
/// (.safetensors / config.json / tokenizer.json), then measures how much
/// Stage 1 knowledge survives Stage 2 training.
///
/// Run a subcommand with --help for full details:
///
///   continual-learning-poc generate-data --help
#[derive(Parser, Debug)]
#[command(
    name = "continual-learning-poc",
    version,
    author,
    about = "Catastrophic-forgetting research testbed: tiny Rust transformer, CPU-only.",
    long_about = "\
continual-learning-poc — Catastrophic Forgetting Research Testbed
==================================================================

A from-scratch decoder-only transformer (candle-core / candle-nn) built to study
one question: if Stage 2 training starts from Stage 1's trained weights instead of
random weights, how much of Stage 1's knowledge survives — and which mitigation
strategy (replay, freeze, LoRA, EWC-lite) preserves the most?

Phases:
  Phase 0   Project setup + core types            ✅ done
  Phase 1   BPE tokenizer (train / load / encode) ✅ done
  Phase 2   Dataset generator (names-facts + probes) ✅ done
  Phase 3   Model architecture (decoder transformer) ✅ done
  Phase 4   Stage 1 training + checkpoint save      ✅ done
  Phase 5   Evaluation harness                       ✅ done
  Phase 6   Stage 2 corpus + naïve continual training
  Phase 7   Forgetting measurement
  Phase 8+  Mitigation strategies

Hardware: CPU-only (i3 / 8 GB RAM). No GPU required at any point.",
    propagate_version = true,
    subcommand_required = true,
    arg_required_else_help = true
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

// ---------------------------------------------------------------------------
// Subcommands
// ---------------------------------------------------------------------------

#[derive(Subcommand, Debug)]
enum Commands {
    /// Generate the Stage 1 synthetic dataset (names-facts corpus + probes).
    ///
    /// Produces three deterministic .jsonl files in the output directory:
    ///
    ///   stage1_names_facts.jsonl        — training corpus
    ///   stage1_probes.jsonl             — held-out generalisation probes
    ///   stage1_forgetting_probes.jsonl  — cloze probes (re-evaluated after Stage 2)
    ///
    /// The dataset is built from 200 fictional names × 4 attribute categories ×
    /// 10 values each (~8 000 unique triples). Each (name, attribute) pair appears
    /// at most once. The probe split guarantees zero (name, attribute) overlap with
    /// the training set. The forgetting-probe set is a fixed subset of *training*
    /// sentences converted to cloze form — the accuracy delta on this set before
    /// and after Stage 2 is the forgetting measurement.
    ///
    /// Examples:
    ///
    ///   # Default generation (seed 42, 800 examples, 20% probe split)
    ///   continual-learning-poc generate-data
    ///
    ///   # Custom seed and sizes
    ///   continual-learning-poc generate-data --seed 7 --n-examples 400 --probe-fraction 0.15
    ///
    ///   # Write to a custom directory
    ///   continual-learning-poc generate-data --output-dir /tmp/mydata
    GenerateData(GenerateDataArgs),

    /// Train a decoder-only transformer on the Stage 1 names-facts corpus
    /// and save a real checkpoint (model.safetensors + config.json + tokenizer.json).
    ///
    /// Prerequisites — run these first:
    ///
    ///   continual-learning-poc generate-data
    ///
    /// Examples:
    ///
    ///   # Default: nano config, 2000 steps, writes to checkpoints/stage1/
    ///   continual-learning-poc train-stage1
    ///
    ///   # Faster smoke-test run
    ///   continual-learning-poc train-stage1 --config nano --steps 200
    ///
    ///   # Small model variant
    ///   continual-learning-poc train-stage1 --config small --steps 2000
    TrainStage1(TrainStage1Args),

    /// Score any checkpoint against a probe file and report probe accuracy
    /// + perplexity.
    ///
    /// This is the measurement instrument used by every later phase:
    /// run once after Stage 1 to record the baseline, then again after
    /// each Stage 2 variant to measure forgetting.
    ///
    /// Prerequisites — run these first:
    ///
    ///   continual-learning-poc generate-data
    ///   continual-learning-poc train-stage1
    ///
    /// Examples:
    ///
    ///   # Stage 1 baseline (default paths)
    ///   continual-learning-poc eval
    ///
    ///   # Custom checkpoint + probe file
    ///   continual-learning-poc eval \
    ///       --checkpoint checkpoints/stage2_naive \
    ///       --probes data/stage1_forgetting_probes.jsonl
    Eval(EvalArgs),
}

// ---------------------------------------------------------------------------
// Argument structs
// ---------------------------------------------------------------------------

#[derive(Args, Debug)]
struct GenerateDataArgs {
    /// Total number of (name, attribute, value) examples to generate before splitting.
    ///
    /// Capped at the maximum number of unique (name, attribute) pairs in the static
    /// tables (≈ 800 for the default 200 names × 4 attributes). Requesting more than
    /// the maximum is silently clamped.
    #[arg(
        long,
        default_value_t = 800,
        value_name = "N",
        help = "Total examples to generate (clamped to ≈800 unique pairs)",
        long_help = "Total number of (name, attribute, value) examples before the train/probe split.\nCapped at the number of unique (name, attribute) pairs (≈800)."
    )]
    n_examples: usize,

    /// Fraction of (name, attribute) keys reserved for the held-out probe set.
    ///
    /// Must be in (0.0, 1.0). For example, 0.2 reserves 20% of unique
    /// (name, attribute) pairs as probe examples that the model is never trained on.
    /// The remaining 80% form the training corpus.
    #[arg(
        long,
        default_value_t = 0.2,
        value_name = "F",
        help = "Fraction of (name,attribute) keys held out as probes  [0.0–1.0]",
        long_help = "Fraction of unique (name, attribute) keys held out for the probe set.\nMust be in (0.0, 1.0). E.g. 0.2 → 20% probe, 80% train."
    )]
    probe_fraction: f32,

    /// Number of training examples to convert into forgetting probes.
    ///
    /// These are a deterministic subset of the *training* sentences, converted
    /// into cloze-style prompts (prompt + expected). They are evaluated before
    /// and after Stage 2 — the accuracy delta is the forgetting number.
    ///
    /// Clamped to the actual training-set size.
    #[arg(
        long,
        default_value_t = 100,
        value_name = "N",
        help = "Training examples to promote to forgetting probes",
        long_help = "How many training-set examples to convert to cloze-style forgetting probes.\nThese are re-evaluated after Stage 2 — the accuracy drop is the forgetting measurement.\nClamped to actual training-set size."
    )]
    forgetting_probes: usize,

    /// Random seed for deterministic generation.
    ///
    /// The same seed always produces exactly the same dataset. Change the seed
    /// to generate a different (but equally valid) corpus for cross-seed ablations.
    #[arg(
        long,
        default_value_t = 42,
        value_name = "SEED",
        help = "RNG seed — same seed always produces identical output",
        long_help = "Seed for rand::rngs::StdRng. The same seed guarantees identical output across runs.\nChange to generate a different-but-valid corpus for ablation studies."
    )]
    seed: u64,

    /// Directory where the three .jsonl files will be written.
    ///
    /// Created automatically if it does not exist. Existing files are overwritten.
    #[arg(
        long,
        default_value = "data",
        value_name = "DIR",
        help = "Output directory for .jsonl files  [default: data]",
        long_help = "Directory to write the three .jsonl output files.\nCreated automatically if it does not exist. Existing files are overwritten."
    )]
    output_dir: PathBuf,
}

// ---------------------------------------------------------------------------
// train-stage1 argument struct
// ---------------------------------------------------------------------------

#[derive(Args, Debug)]
struct TrainStage1Args {
    /// Model size preset: `nano` (~1.5 M params) or `small` (~7.4 M params).
    ///
    /// `nano` trains in 5–15 minutes on a CPU i3. Use `small` to test
    /// whether forgetting severity changes with model size.
    #[arg(
        long,
        default_value = "nano",
        value_name = "PRESET",
        help = "Model preset: nano | small  [default: nano]",
        long_help = "Model size preset.\n  nano  — 4 layers, 128 embd, ≈1.5 M params, trains in 5–15 min on i3.\n  small — 6 layers, 256 embd, ≈7.4 M params, trains in 15–40 min on i3."
    )]
    config: String,

    /// Override the number of gradient-update steps.
    ///
    /// Defaults to the `TrainConfig` default (2 000). Set lower (e.g. 200)
    /// for a quick smoke test.
    #[arg(
        long,
        value_name = "N",
        help = "Total gradient-update steps  [default: 2000]",
        long_help = "Number of AdamW gradient-update steps.\nDefaults to 2000 (enough to converge on the synthetic corpus).\nSet to 200–500 for a quick smoke test."
    )]
    steps: Option<usize>,

    /// Directory containing `stage1_names_facts.jsonl`.
    ///
    /// Run `generate-data` first if this directory is empty.
    #[arg(
        long,
        default_value = "data",
        value_name = "DIR",
        help = "Directory containing stage1_names_facts.jsonl  [default: data]",
        long_help = "Directory that contains stage1_names_facts.jsonl.\nRun `generate-data` first if you haven’t already."
    )]
    data_dir: PathBuf,

    /// Directory where the checkpoint files will be written.
    ///
    /// Created automatically if it does not exist.
    #[arg(
        long,
        default_value = "checkpoints/stage1",
        value_name = "DIR",
        help = "Checkpoint output directory  [default: checkpoints/stage1]",
        long_help = "Directory to write model.safetensors, config.json, tokenizer.json.\nCreated automatically if it does not exist."
    )]
    checkpoint_dir: PathBuf,
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::GenerateData(args) => cmd_generate_data(args),
        Commands::TrainStage1(args) => cmd_train_stage1(args),
        Commands::Eval(args) => cmd_eval(args),
    }
}

// ---------------------------------------------------------------------------
// Command implementations
// ---------------------------------------------------------------------------

fn cmd_generate_data(args: GenerateDataArgs) {
    println!(
        "Generating Stage 1 dataset  (n={}, probe={:.0}%, fp={}, seed={}) …",
        args.n_examples,
        args.probe_fraction * 100.0,
        args.forgetting_probes,
        args.seed,
    );

    let corpus = NamesFactsCorpus::generate(
        args.n_examples,
        args.probe_fraction,
        args.forgetting_probes,
        args.seed,
    );

    // Write to the requested output directory by temporarily building paths.
    let train_path = args.output_dir.join("stage1_names_facts.jsonl");
    let probe_path = args.output_dir.join("stage1_probes.jsonl");
    let fp_path = args.output_dir.join("stage1_forgetting_probes.jsonl");

    dataset::names_facts::write_jsonl(&corpus.train, &train_path)
        .expect("failed to write stage1_names_facts.jsonl");
    dataset::names_facts::write_jsonl(&corpus.probe, &probe_path)
        .expect("failed to write stage1_probes.jsonl");
    dataset::names_facts::write_jsonl(&corpus.forgetting_probe, &fp_path)
        .expect("failed to write stage1_forgetting_probes.jsonl");

    println!("Done.");
    println!(
        "  train corpus:      {:>4} examples  →  {}",
        corpus.train.len(),
        train_path.display()
    );
    println!(
        "  probe set:         {:>4} examples  →  {}",
        corpus.probe.len(),
        probe_path.display()
    );
    println!(
        "  forgetting probes: {:>4} entries   →  {}",
        corpus.forgetting_probe.len(),
        fp_path.display()
    );
    println!();
    println!(
        "Tip: re-evaluate {} after Stage 2 training to measure forgetting.",
        fp_path.display()
    );
}

fn cmd_train_stage1(args: TrainStage1Args) {
    use std::io::Write;

    use crate::checkpoint::save_checkpoint;
    use crate::config::TrainConfig;
    use crate::tokenizer::BpeTokenizer;
    use crate::train::train_stage1;

    // ------------------------------------------------------------------
    // 1. Resolve corpus path and check it exists.
    // ------------------------------------------------------------------
    let corpus_path = args.data_dir.join("stage1_names_facts.jsonl");
    if !corpus_path.exists() {
        eprintln!(
            "Error: corpus not found at {}\n\
             Run `continual-learning-poc generate-data` first.",
            corpus_path.display()
        );
        std::process::exit(1);
    }

    // ------------------------------------------------------------------
    // 2. Select model config preset.
    // ------------------------------------------------------------------
    let mut model_cfg = match args.config.as_str() {
        "nano" => crate::config::ModelConfig::nano(),
        "small" => crate::config::ModelConfig::small(),
        other => {
            eprintln!("Error: unknown config preset '{other}'. Choose 'nano' or 'small'.");
            std::process::exit(1);
        }
    };

    // ------------------------------------------------------------------
    // 3. Build TrainConfig (override steps if provided).
    // ------------------------------------------------------------------
    let mut train_cfg = TrainConfig {
        checkpoint_dir: args.checkpoint_dir.to_string_lossy().into_owned(),
        ..TrainConfig::default()
    };
    if let Some(steps) = args.steps {
        train_cfg.max_steps = steps;
    }

    // ------------------------------------------------------------------
    // 4. Train a BPE tokenizer on the corpus.
    //    We need a plain-text version of the corpus (one sentence per line)
    //    because BpeTokenizer::train takes a text file, not a JSONL file.
    // ------------------------------------------------------------------
    println!(
        "\ncontinual-learning-poc — Stage 1 Training\n\
         ==========================================\n\
         config         : {}\n\
         steps          : {}\n\
         batch_size     : {}\n\
         lr             : {}\n\
         warmup_steps   : {}\n\
         corpus         : {}\n\
         checkpoint_dir : {}\n",
        args.config,
        train_cfg.max_steps,
        train_cfg.batch_size,
        train_cfg.lr,
        train_cfg.warmup_steps,
        corpus_path.display(),
        args.checkpoint_dir.display(),
    );

    // Write corpus text to a temp file for tokenizer training.
    let tmp_dir = std::env::temp_dir().join("clpoc_main_tok");
    std::fs::create_dir_all(&tmp_dir).expect("failed to create temp dir");
    let txt_path = tmp_dir.join("corpus.txt");
    {
        let examples: Vec<dataset::names_facts::Example> =
            dataset::names_facts::read_jsonl(&corpus_path).expect("failed to read corpus JSONL");
        let mut f = std::fs::File::create(&txt_path).expect("failed to create temp corpus.txt");
        for ex in &examples {
            writeln!(f, "{}", ex.text).expect("write failed");
        }
    }

    println!(
        "Building tokenizer (vocab_size up to {}) …",
        model_cfg.vocab_size
    );
    let tokenizer =
        BpeTokenizer::train(&txt_path, model_cfg.vocab_size).expect("tokenizer training failed");

    // IMPORTANT: The BPE trainer produces fewer merges than requested when the
    // corpus is small — e.g. requesting 2000 on a 640-sentence corpus yields ~669.
    // Sync model_cfg.vocab_size to the *actual* tokenizer vocab size so the model's
    // output head exactly covers the token space (no dead logits inflating CE loss).
    let actual_vocab = tokenizer.vocab_size();
    if actual_vocab != model_cfg.vocab_size {
        println!(
            "  Tokenizer vocab_size={actual_vocab} (requested {}, corpus too small for full BPE).",
            model_cfg.vocab_size
        );
        println!("  Syncing model vocab_size → {actual_vocab} to eliminate dead logits.\n");
        model_cfg.vocab_size = actual_vocab;
    } else {
        println!("  Tokenizer ready  (vocab_size={actual_vocab})\n");
    }

    // ------------------------------------------------------------------
    // 5. Run Stage 1 training loop.
    // ------------------------------------------------------------------
    println!("Starting training …");
    let (trainer, losses) =
        train_stage1(&corpus_path, &tokenizer, &model_cfg, &train_cfg).expect("training failed");

    // ------------------------------------------------------------------
    // 6. Print loss curve summary.
    // ------------------------------------------------------------------
    let n = losses.len();
    if n > 0 {
        let first = losses[0];
        let last = losses[n - 1];
        let window = (n / 10).max(1);
        let smooth_last: f32 =
            losses[n.saturating_sub(window)..].iter().sum::<f32>() / window as f32;
        println!(
            "\nLoss summary:\n\
               first step : {first:.4}\n\
               last step  : {last:.4}\n\
               smooth-10% : {smooth_last:.4}"
        );
    }

    // ------------------------------------------------------------------
    // 7. Save checkpoint.
    // ------------------------------------------------------------------
    println!("\nSaving checkpoint to {} …", args.checkpoint_dir.display());
    save_checkpoint(
        &trainer.vm,
        &trainer.model_cfg,
        &tokenizer,
        &args.checkpoint_dir,
    )
    .expect("checkpoint save failed");

    // Print file sizes.
    for name in &["model.safetensors", "config.json", "tokenizer.json"] {
        let p = args.checkpoint_dir.join(name);
        let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        println!("  {:>22}  {:>8} bytes", name, size);
    }

    println!("\nDone. Reload with:");
    println!(
        "  continual-learning-poc eval --checkpoint {}",
        args.checkpoint_dir.display()
    );
}

// ---------------------------------------------------------------------------
// eval argument struct
// ---------------------------------------------------------------------------

#[derive(Args, Debug)]
struct EvalArgs {
    /// Checkpoint directory containing model.safetensors, config.json,
    /// and tokenizer.json.
    ///
    /// Run `train-stage1` first if this directory is empty.
    #[arg(
        long,
        default_value = "checkpoints/stage1",
        value_name = "DIR",
        help = "Checkpoint directory  [default: checkpoints/stage1]",
        long_help = "Directory containing model.safetensors, config.json, tokenizer.json.\nRun `train-stage1` first if this directory is empty."
    )]
    checkpoint: PathBuf,

    /// JSONL file of ClozeProbe entries to evaluate against.
    ///
    /// Defaults to the Stage 1 forgetting probes (the ones re-evaluated
    /// after Stage 2 to measure catastrophic forgetting).
    #[arg(
        long,
        default_value = "data/stage1_forgetting_probes.jsonl",
        value_name = "FILE",
        help = "Probe JSONL file  [default: data/stage1_forgetting_probes.jsonl]",
        long_help = "JSONL file of ClozeProbe entries.\nDefaults to data/stage1_forgetting_probes.jsonl (the forgetting measurement probes)."
    )]
    probes: PathBuf,

    /// Print per-probe detail (name, attribute, expected, predicted, ✅/❌).
    ///
    /// Omitted by default to keep output concise; add --verbose to see every
    /// individual probe result.
    #[arg(
        long,
        default_value_t = false,
        help = "Print per-probe detail  [default: false]"
    )]
    verbose: bool,
}

// ---------------------------------------------------------------------------
// cmd_eval
// ---------------------------------------------------------------------------

fn cmd_eval(args: EvalArgs) {
    use candle_core::Device;

    use crate::eval::run_eval;

    // ------------------------------------------------------------------
    // 1. Validate paths.
    // ------------------------------------------------------------------
    if !args.checkpoint.exists() {
        eprintln!(
            "Error: checkpoint not found at {}\n\
             Run `continual-learning-poc train-stage1` first.",
            args.checkpoint.display()
        );
        std::process::exit(1);
    }
    if !args.probes.exists() {
        eprintln!(
            "Error: probe file not found at {}\n\
             Run `continual-learning-poc generate-data` first.",
            args.probes.display()
        );
        std::process::exit(1);
    }

    // ------------------------------------------------------------------
    // 2. Run evaluation.
    // ------------------------------------------------------------------
    println!(
        "\ncontinual-learning-poc — Evaluation\n\
         =====================================\n\
         checkpoint : {}\n\
         probes     : {}\n",
        args.checkpoint.display(),
        args.probes.display(),
    );

    let report = run_eval(&args.checkpoint, &args.probes, &Device::Cpu).expect("evaluation failed");

    // ------------------------------------------------------------------
    // 3. Print summary.
    // ------------------------------------------------------------------
    println!("Evaluation Report");
    println!("=================");
    println!(
        "probe_accuracy : {:>6.1}%   ({} / {})",
        report.probe_accuracy * 100.0,
        report.n_correct,
        report.n_total,
    );
    if let Some(ppl) = report.perplexity {
        println!("perplexity     : {:>8.3}", ppl);
    }

    // ------------------------------------------------------------------
    // 4. Optionally print per-probe detail.
    // ------------------------------------------------------------------
    if args.verbose {
        println!("\nPer-probe detail:");
        for r in &report.results {
            let icon = if r.correct { "✅" } else { "❌" };
            println!(
                "  {icon}  {:<12}  {:<16}  expected={:?}  predicted={:?}",
                r.name, r.attribute, r.expected, r.predicted
            );
        }
    }

    // ------------------------------------------------------------------
    // 5. Hint for next step.
    // ------------------------------------------------------------------
    println!();
    // The Stage 1 baseline at 2000 steps on the nano config is ~35–45% probe
    // accuracy (see CHANGELOG) — well above the <1% random-chance floor. Anything
    // at or above 35% means the model has memorised enough names-facts bindings
    // for the Phase 7 forgetting delta to be meaningful.
    if report.probe_accuracy >= 0.35 {
        println!(
            "✅  Stage 1 baseline recorded: {:.1}% — ready for Phase 6 (Stage 2 training).",
            report.probe_accuracy * 100.0
        );
    } else {
        println!(
            "⚠️  probe_accuracy {:.1}% is below 35%. Consider training more steps \
             (default is 2000) before moving to Phase 6.",
            report.probe_accuracy * 100.0
        );
    }
}
