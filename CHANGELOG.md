# Changelog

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
