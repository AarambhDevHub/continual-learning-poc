# Changelog

## [Unreleased]

### Added

- **Phase 1 — Tokenizer** (`src/tokenizer.rs`)
  - `BpeTokenizer` struct wrapping `tokenizers = "0.22"` (HuggingFace tokenizers crate).
  - `BpeTokenizer::train(corpus_path, vocab_size)` — trains a BPE tokenizer from a
    plain-text corpus file using `BpeTrainerBuilder`. Uses GPT-2–style **ByteLevel**
    pre-tokenization (`add_prefix_space = false`) so `encode → decode` is an exact
    round-trip for any UTF-8 input including apostrophes and punctuation.
  - `BpeTokenizer::from_pretrained(path)` — loads a saved `tokenizer.json` (standard
    HuggingFace format, reloadable by any compatible tooling).
  - `BpeTokenizer::encode(&str) → Vec<u32>` — text to token IDs.
  - `BpeTokenizer::decode(&[u32]) → String` — token IDs back to text; special tokens
    are skipped automatically.
  - `BpeTokenizer::save(path)` — writes compact `tokenizer.json`.
  - `BpeTokenizer::vocab_size() → usize` — includes all added special tokens.
  - Three reserved special tokens with stable IDs across `train()` and
    `from_pretrained()`: `<|endoftext|>=0`, `<|pad|>=1`, `<|bos|>=2`.
  - Public constants `EOT_TOKEN`, `PAD_TOKEN`, `BOS_TOKEN`, `EOT_ID`, `PAD_ID`,
    `BOS_ID` exported for use by downstream modules (Dataset, Training, Eval).
  - Manual `Debug` impl (`BpeTokenizer { vocab_size: N }`) since the inner
    `tokenizers::Tokenizer` type is not `Clone` or `Debug` by default.
  - 3 unit tests covering all ROADMAP §Phase 1 requirements:
    - `test_train_vocab_size` — asserts trained vocab is within `[3, requested]`.
    - `test_encode_decode_roundtrip` — exact-match round-trip on `"Alice's favorite color is blue"`.
    - `test_special_token_ids_stable` — IDs 0/1/2 preserved after `save → from_pretrained`.
    - Tests use per-test isolated temp directories to be safe under parallel execution.
  - `src/main.rs` — added `mod tokenizer;` module declaration.

---

## [0.1.0] - 2026-07-27


### Added

- **Phase 0 — Project Setup + Core Types**
  - Single binary crate with `Cargo.toml` and all pinned dependencies (`candle-core`,
    `candle-nn`, `tokenizers`, `safetensors`, `serde`, `serde_json`, `clap`, `anyhow`,
    `thiserror`, `rand`, `tracing`, `tracing-subscriber`).
  - `src/config.rs` — `ModelConfig` with `nano()` (4 layers, 128 embd, ~1.5M params)
    and `small()` (6 layers, 256 embd, ~7.4M params) presets, plus JSON
    save/load and `TrainConfig` with sensible defaults.
  - `src/error.rs` — `PocError` enum (Config, Candle, Io, Json, Tokenizer,
    Checkpoint variants) and `pub type Result<T>`.
  - `src/main.rs` — binary entry point with module declarations.
  - 3 unit tests covering `nano()`/`small()` field values and JSON
    save/load round-trip.

- **GitHub repository files**
  - `.github/workflows/ci.yml` — MSRV (1.89) check, stable quality gates (fmt,
    check, clippy, test, release build, CLI smoke), RustSec audit.
  - `.github/workflows/release.yml` — tag-gated v1.0.0 release workflow with
    validation and GitHub Release creation.
  - `.github/ISSUE_TEMPLATE/bug_report.md`, `feature_request.md`.
  - `.github/PULL_REQUEST_TEMPLATE.md`.
  - `.github/FUNDING.yml` — sponsor links.
  - `.github/release-notes/v1.0.0.md` — placeholder release notes.
  - `CHANGELOG.md` — this file.
