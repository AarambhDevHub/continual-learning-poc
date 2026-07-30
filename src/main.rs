mod config;
mod dataset;
mod error;
mod model;
mod tokenizer;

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
  Phase 3   Model architecture (decoder transformer)
  Phase 4   Stage 1 training + checkpoint save
  Phase 5   Evaluation harness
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
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::GenerateData(args) => cmd_generate_data(args),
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
