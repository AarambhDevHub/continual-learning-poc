# ROADMAP.md — continual-learning-poc

> Step-by-step build plan for a research testbed, not a product. Every phase ends with
> working, testable code. Start Phase 0 today on your i3. No GPU required at any point.

---

## How to Read This Roadmap

Each phase has:
- **Goal** — exactly what you will have when this phase is done
- **Tasks** — the checklist to follow, in order
- **Tests** — what you write to prove it works
- **Milestone** — how you know you are done

Work top to bottom. Phases 8–11 (mitigation strategies) can be done in any order once
Phase 7 is complete — each is independent and compares against the same Phase 6 baseline.

---

## Phase Map (Quick Reference)

```
Phase 0  →  Project setup + core types              (1 day)     [i3]  ✅ DONE
Phase 1  →  Tokenizer                                (1–2 days)  [i3]  ✅ DONE
Phase 2  →  Dataset generator (names-facts + probes) (2–3 days)  [i3]  ✅ DONE
Phase 3  →  Model architecture                       (3–4 days)  [i3]  ✅ DONE
Phase 4  →  Stage 1 training + checkpoint save       (3–4 days)  [i3]  ✅ DONE
Phase 5  →  Evaluation harness                       (2 days)    [i3]  ✅ DONE
Phase 6  →  Stage 2 corpus + naive continual training (2–3 days) [i3]  ← NEXT
Phase 7  →  Forgetting measurement                   (1–2 days)  [i3]
Phase 8  →  Mitigation: replay buffer                (2–3 days)  [i3]
Phase 9  →  Mitigation: partial freeze               (2 days)    [i3]
Phase 10 →  Mitigation: LoRA/DoRA adapter            (3–4 days)  [i3]
Phase 11 →  Mitigation: EWC-lite (stretch)            (3–4 days)  [i3]
Phase 12 →  Comparison report                        (2–3 days)  [i3]
```

> **Bug-fix sprint completed** — a full audit of Phases 0–5 found and fixed 13
> bugs (config schema, warmup clamping, eval threshold, doc mismatches, code
> quality). See CHANGELOG.md `[Unreleased] → Fixed` for details. No Phase 6+
> features were added. 38/38 tests pass.

**Total realistic estimate: 25–36 days** — deliberately a fraction of aarambh-ai's
timeline, because the entire point of this project is to answer one question quickly,
not to ship a product.

---

## `Cargo.toml` (write this first, never change it)

```toml
[package]
name = "continual-learning-poc"
version = "0.1.0"
edition = "2021"

[dependencies]
candle-core        = "0.10"
candle-nn          = "0.10"
tokenizers         = "0.22"
safetensors        = "0.8"
serde              = { version = "1", features = ["derive"] }
serde_json         = "1"
clap               = { version = "4", features = ["derive"] }
anyhow             = "1"
thiserror          = "2"
rand               = "0.8"
tracing            = "0.1"
tracing-subscriber = "0.3"
```

No workspace — this is a single binary crate. See ARCHITECTURE.md Section 4 for the
full module layout.

---

## Phase 0 — Project Setup + Core Types

**Duration:** 1 day | **Hardware:** i3

### Goal
`cargo check` passes with zero errors. `config.rs` and `error.rs` are complete.

### Tasks
```
[x] cargo new --bin continual-learning-poc
[x] src/config.rs
      ModelConfig { n_layer, n_embd, n_head, ffn_dim, vocab_size,
                     max_seq_len, norm_eps, tie_embeddings }
      impl ModelConfig {
        fn nano() -> Self   // 4 layers, 128 embd, 4 heads, ~1.5M params
        fn small() -> Self  // 6 layers, 256 embd, 8 heads, ~7.4M params
        fn from_json(path) -> Result<Self>
        fn save_json(&self, path) -> Result<()>
      }
      TrainConfig { lr, batch_size, max_steps, warmup_steps,
                     eval_steps, checkpoint_dir }
[x] src/error.rs
      PocError { Config(String), Candle(#[from] candle_core::Error),
                 Io(#[from] std::io::Error), Json(#[from] serde_json::Error),
                 Tokenizer(String), Checkpoint(String) }
      pub type Result<T> = std::result::Result<T, PocError>;
```

### Tests
```
[x] ModelConfig::nano() and ::small() produce expected field values
[x] round-trip: config.save_json() → from_json() equals original
```

### Milestone
```
[x] cargo check passes.
[x] git init && git commit -m "chore: Phase 0 — project setup, ModelConfig, error types"
```

---

## Phase 1 — Tokenizer

**Duration:** 1–2 days | **Hardware:** i3

### Goal
A trainable BPE tokenizer that round-trips encode/decode correctly on the Stage 1
vocabulary (fictional names + attribute words).

### Tasks
```
[x] src/tokenizer.rs
      BpeTokenizer wraps `tokenizers::Tokenizer`
      fn train(corpus_path: &Path, vocab_size: usize) -> Result<Self>
          // delegates to tokenizers::trainers::BpeTrainer, reserves
          // <|endoftext|>=0, <|pad|>=1, <|bos|>=2
          // GPT-2 style ByteLevel pre-tokenizer (add_prefix_space=false)
          // for exact encode→decode round-trip on any UTF-8 input
      fn from_pretrained(tokenizer_json_path: &Path) -> Result<Self>
      fn encode(&self, text: &str) -> Result<Vec<u32>>
      fn decode(&self, ids: &[u32]) -> Result<String>
      fn save(&self, path: &Path) -> Result<()>   // writes tokenizer.json
      fn vocab_size(&self) -> usize
      // also exported: EOT_TOKEN/PAD_TOKEN/BOS_TOKEN, EOT_ID/PAD_ID/BOS_ID
```

### Tests
```
[x] train on a small sample corpus, vocab_size matches config
[x] encode("Alice's favorite color is blue") → decode(ids) == original text
[x] special token IDs (0, 1, 2) are stable across train() and from_pretrained()
```

### Milestone
```
[x] cargo test tokenizer:: — all 3 pass (6/6 total including Phase 0).
[x] git commit -m "feat: Phase 1 — BPE tokenizer train/load/encode/decode"
```

---

## Phase 2 — Dataset Generator (Names-Facts + Probes)

**Duration:** 2–3 days | **Hardware:** i3

### Goal
A programmatic generator producing the Stage 1 training corpus, a held-out probe set,
and a separate Stage 1 **forgetting-probe** set — all saved as `.jsonl`.

### Tasks
```
[x] src/dataset/names_facts.rs
      NAME_LIST: ~200 fictional first names (tabular layout, #[rustfmt::skip])
      ATTRIBUTE_TEMPLATES:
          "{name}'s favorite color is {value}."
          "{name}'s hobby is {value}."
          "{name} works as a {value}."
          "{name}'s pet is a {value}."
      fn generate_corpus(n_examples: usize, seed: u64) -> Vec<Example>
      fn split_train_probe(examples, probe_fraction: f32, seed: u64) -> (Vec<Example>, Vec<Example>)
      fn to_cloze_probes(examples: &[Example]) -> Vec<ClozeProbe>
          // "Alice's favorite color is" -> expected " blue"  (leading space for ByteLevel tokenizer)
      fn write_jsonl / read_jsonl  (generic .jsonl I/O)
      NamesFactsCorpus { train, probe, forgetting_probe } + generate() + save()
[x] Generate and save (via NamesFactsCorpus::save()):
      data/stage1_names_facts.jsonl   (train set)
      data/stage1_probes.jsonl        (held-out generalization probes)
      data/stage1_forgetting_probes.jsonl  (fixed training-sentence subset, re-evaluated after Stage 2)
```

### Tests
```
[x] generate_corpus(n, seed) is deterministic for a fixed seed
[x] train/probe split has no overlapping (name, attribute) pairs
[x] cloze probes strip exactly the expected value, prompt reconstructs cleanly
[x] write_jsonl → read_jsonl round-trip preserves all fields (bonus)
[x] NamesFactsCorpus::generate sizes and forgetting probe subset correctness (bonus)
```

### Milestone
```
[x] data/stage1_*.jsonl generated and load back via serde_json without error.
[x] 11/11 tests pass (Phase 0 + Phase 1 + Phase 2)
[x] cargo clippy -- -D warnings clean
[x] git commit -m "feat: Phase 2 — synthetic names-facts corpus + probe generator"
```

---

## Phase 3 — Model Architecture

**Duration:** 3–4 days | **Hardware:** i3 ✅ **DONE**

### Goal
Full forward pass works end-to-end on random weights: token IDs in, `[batch, seq,
vocab_size]` logits out, for both `nano` and `small` configs.

### Tasks
```
[x] src/model/embedding.rs
      TokenPositionEmbedding { token_embed, position_embed }
      fn forward(&self, token_ids: &Tensor) -> Result<Tensor>
[x] src/model/attention.rs
      CausalSelfAttention { wq, wk, wv, wo, n_head }
      fn forward(&self, x: &Tensor) -> Result<Tensor>   // causal mask applied internally
[x] src/model/ffn.rs
      SwiGluFfn { w_gate, w_up, w_down }
      fn forward(&self, x: &Tensor) -> Result<Tensor>
[x] src/model/block.rs
      TransformerBlock { norm1, attn, norm2, ffn }
      fn forward(&self, x: &Tensor) -> Result<Tensor>  // pre-norm + residual, both sublayers
[x] src/model/transformer.rs
      PocModel { embedding, blocks: Vec<TransformerBlock>, final_norm, lm_head }
      fn forward(&self, token_ids: &Tensor) -> Result<Tensor>
      fn new(config: &ModelConfig, vb: VarBuilder) -> Result<Self>
```

### Tests
```
[x] forward pass output shape == [batch, seq_len, vocab_size] for both configs
[x] causal mask verified: logits at position i unaffected by token at position i+1
[x] no NaNs/Infs in output on random input
```

### Milestone
```
[x] cargo test model:: — 27/27 pass on nano and small configs
[x] git commit -m "feat: Phase 3 — decoder-only transformer forward pass"
[ ] git tag v0.3.0  ← pending merge to main
```

---

## Phase 4 — Stage 1 Training + Checkpoint Save

**Duration:** 3–4 days | **Hardware:** i3

### Goal
Stage 1 training loop converges on the names-facts corpus; checkpoint saves as real
`model.safetensors` + `config.json` + `tokenizer.json`, and reloads bit-identical.

### Tasks
```
[x] src/checkpoint.rs
      fn save_checkpoint(vm: &VarMap, config: &ModelConfig,
                          tokenizer: &BpeTokenizer, dir: &Path) -> Result<()>
          // vm.save(dir.join("model.safetensors"))
          // config.save_json(dir.join("config.json"))
          // tokenizer.save(dir.join("tokenizer.json"))
      fn load_checkpoint(dir: &Path, device: &Device)
          -> Result<(ModelConfig, BpeTokenizer, VarBuilder<'static>)>
[x] src/train.rs
      Trainer { model, vm: VarMap, optimizer: AdamW, cfg: TrainConfig, model_cfg, step }
      fn train_stage1(corpus_path, tokenizer, model_config, train_config) -> Result<(Trainer, Vec<f32>)>
      fn step_batch(&mut self, input_ids, target_ids) -> Result<f32>   // returns loss
[x] main.rs: `train-stage1` CLI subcommand
```

### Tests
```
[x] loss decreases monotonically (smoothed) over a short training run
[x] save_checkpoint → load_checkpoint produces identical logits on a fixed input
[x] checkpoints/stage1/ contains exactly model.safetensors, config.json, tokenizer.json
```

### Milestone
```
✅ cargo run --release -- train-stage1 --config nano --steps 200
   first step loss : 41.78
   last  step loss : 10.44
   checkpoints/stage1/model.safetensors  5.1 MB
   checkpoints/stage1/config.json          160 B
   checkpoints/stage1/tokenizer.json      15 KB

✅ 32/32 tests pass, 0 clippy warnings
✅ git commit -m "feat: Phase 4 — Stage 1 training loop, real checkpoint save/load"
[ ] git tag v0.4.0  ← pending merge to main
```

---

## Phase 5 — Evaluation Harness ✅ DONE

**Duration:** 2 days | **Hardware:** i3

### Goal
A reusable eval function that scores probe accuracy and perplexity against any
checkpoint — this becomes the tool every later phase depends on.

### Tasks
```
[x] src/eval.rs
      fn probe_accuracy(model, tokenizer, probes: &[ClozeProbe]) -> EvalReport
          // greedy first-token exact-match; correct = predicted.trim() == expected.trim()
      fn perplexity(model, tokenizer, examples: &[Example]) -> f32
          // token-length-weighted CE, batch=1, returns exp(mean_nll)
      fn run_eval(checkpoint_dir, probe_path, device) -> EvalReport
          // load_checkpoint → probe_accuracy + perplexity in one call
      struct EvalReport { probe_accuracy, perplexity, n_correct, n_total, results }
      struct ProbeResult { name, attribute, prompt, expected, predicted, correct }
[x] main.rs: `eval` CLI subcommand — --checkpoint, --probes, --verbose
    prints probe_accuracy %, perplexity, per-probe ✅/❌ table
```

### Tests
```
[x] test_probe_accuracy_trained_model — 300-step fixture model → ≥90%
[x] test_probe_accuracy_random_init   — random-init → <50% (sanity floor)
[x] test_perplexity_decreases_with_training — ppl(trained) < ppl(random)
[x] test_eval_report_fields — n_correct + n_wrong == n_total; accuracy field consistent
[x] test_run_eval_round_trip — save checkpoint → run_eval → finite ppl, n_total > 0
✅ 37/37 tests pass · 0 clippy warnings
```

### Milestone
```
cargo run --release -- eval \
    --checkpoint checkpoints/stage1 \
    --probes data/stage1_forgetting_probes.jsonl
probe_accuracy :   44.0%   (44 / 100)
perplexity     :   14.471

✅ Stage 1 baseline recorded — 44% is the reference for every later forgetting measurement.
   (Higher accuracy requires more training steps; 44% is sufficient for Phase 6–7 delta.)
✅ git commit -m "feat: Phase 5 — evaluation harness, Stage 1 baseline recorded"
[ ] git tag v0.5.0  ← pending merge to main
```

---

## Phase 6 — Stage 2 Corpus + Naive Continual Training

**Duration:** 2–3 days | **Hardware:** i3

### Goal
A disjoint-domain Stage 2 corpus exists, and a naive (unprotected) continual-training
run — warm-started from Stage 1 — completes and saves its own checkpoint.

### Tasks
```
[ ] src/dataset/stage2_corpus.rs
      fn generate_stage2_corpus(n_examples, seed) -> Vec<Example>
          // disjoint domain from Stage 1 — e.g. capital-city facts or arithmetic
      data/stage2_corpus.jsonl
[ ] src/train.rs
      fn train_stage2(base_checkpoint_dir, stage2_dataset_path,
                       train_config, mitigation: Mitigation::None) -> Result<PocModel>
          // loads Stage 1 checkpoint as starting weights (warm start, not random init)
[ ] main.rs: `train-stage2 --strategy naive` CLI subcommand
```

### Tests
```
[ ] Stage 2 loss decreases — the model is learning the new corpus
[ ] Stage 2 starting weights match Stage 1's saved weights exactly (warm-start check)
```

### Milestone
```
cargo run -- train-stage2 --strategy naive --steps 1000
checkpoints/stage2_naive/ exists.
git commit -m "feat: Phase 6 — Stage 2 corpus, naive warm-started continual training"
git tag v0.6.0
```

---

## Phase 7 — Forgetting Measurement

**Duration:** 1–2 days | **Hardware:** i3

### Goal
The actual forgetting number exists: Stage 1 probe accuracy, before vs. after Stage 2,
for the naive baseline.

### Tasks
```
[ ] src/eval.rs
      fn forgetting_report(stage1_accuracy: f32, stage2_checkpoint_dir,
                            stage1_probes, stage2_probes) -> ForgettingReport
      struct ForgettingReport {
          stage1_baseline_accuracy: f32,
          stage1_post_stage2_accuracy: f32,
          stage1_retention_pct: f32,       // post / baseline
          stage2_acquisition_accuracy: f32,
      }
[ ] main.rs: `report` CLI subcommand — prints ForgettingReport as a table
```

### Tests
```
[ ] report on checkpoints/stage2_naive/ shows retention < 100% (forgetting is observed)
[ ] report handles a checkpoint with zero forgetting gracefully (retention == 100%)
```

### Milestone
```
cargo run -- report --checkpoint checkpoints/stage2_naive
Naive baseline forgetting number recorded — every mitigation strategy below is judged
against this number.
git commit -m "feat: Phase 7 — forgetting measurement, naive baseline recorded"
git tag v0.7.0
```

---

## Phase 8 — Mitigation: Replay Buffer

**Duration:** 2–3 days | **Hardware:** i3

### Goal
Stage 2 training mixes a configurable fraction of Stage 1 data back into every batch.

### Tasks
```
[ ] src/mitigation/replay.rs
      ReplayBuffer { stage1_examples: Vec<Example>, replay_fraction: f32 }
      fn mixed_batch(&self, stage2_batch, rng) -> Batch
          // replaces replay_fraction of the batch with sampled Stage 1 examples
[ ] main.rs: `train-stage2 --strategy replay --replay-fraction 0.2`
```

### Tests
```
[ ] mixed_batch respects replay_fraction within tolerance across many samples
[ ] replay examples are drawn from stage1_examples only, never Stage 2 data
```

### Milestone
```
cargo run -- train-stage2 --strategy replay --replay-fraction 0.2 --steps 1000
cargo run -- report --checkpoint checkpoints/stage2_replay
Retention compared against the Phase 7 naive baseline.
git commit -m "feat: Phase 8 — replay buffer mitigation"
git tag v0.8.0
```

---

## Phase 9 — Mitigation: Partial Freeze / Differential LR

**Duration:** 2 days | **Hardware:** i3

### Goal
Stage 2 training freezes early transferred layers and only updates late layers + head
at full learning rate.

### Tasks
```
[ ] src/mitigation/freeze.rs
      FreezePolicy { frozen_layer_indices: Vec<usize>, frozen_lr_scale: f32 }
      fn apply(&self, model, optimizer) -> Result<()>
          // zero (or scale down) gradients on frozen parameter groups before the AdamW step
[ ] main.rs: `train-stage2 --strategy freeze --freeze-layers 0,1`
```

### Tests
```
[ ] frozen layer weights are bit-identical before and after a Stage 2 training run
[ ] unfrozen layer weights change as expected
```

### Milestone
```
cargo run -- train-stage2 --strategy freeze --freeze-layers 0,1 --steps 1000
cargo run -- report --checkpoint checkpoints/stage2_freeze
git commit -m "feat: Phase 9 — partial layer freeze mitigation"
git tag v0.9.0
```

---

## Phase 10 — Mitigation: LoRA/DoRA Adapter

**Duration:** 3–4 days | **Hardware:** i3

### Goal
Stage 2 trains only a small low-rank adapter; the entire Stage 1 base model stays
frozen and untouched — the strategy expected to show the least forgetting.

### Tasks
```
[ ] src/mitigation/lora.rs
      LoraAdapter { rank: usize, alpha: f32, a: Tensor, b: Tensor }
      fn inject(model: &mut PocModel, rank: usize) -> Result<Vec<LoraAdapter>>
          // attaches low-rank adapters to attention projection weights
      fn merge(model: &mut PocModel, adapters: &[LoraAdapter]) -> Result<()>
          // for saving a merged checkpoint if desired
[ ] main.rs: `train-stage2 --strategy lora --rank 8`
```

### Tests
```
[ ] base model weights are bit-identical before and after Stage 2 with LoRA
[ ] only adapter A/B matrices receive nonzero gradients during Stage 2
```

### Milestone
```
cargo run -- train-stage2 --strategy lora --rank 8 --steps 1000
cargo run -- report --checkpoint checkpoints/stage2_lora
Expect retention close to 100% — this is the strategy the others are measured against
for the "how close to zero forgetting can we get" question.
git commit -m "feat: Phase 10 — LoRA adapter mitigation"
git tag v0.10.0
```

---

## Phase 11 — Mitigation: EWC-lite (Stretch)

**Duration:** 3–4 days | **Hardware:** i3

### Goal
A diagonal Fisher-information approximation, computed from Stage 1, penalizes Stage 2
updates to parameters that mattered most for Stage 1.

### Tasks
```
[ ] src/mitigation/ewc.rs
      fn estimate_fisher_diag(model, stage1_dataset) -> Tensor   // per-parameter importance
      EwcPenalty { fisher_diag: Tensor, stage1_weights: Tensor, lambda: f32 }
      fn penalty_loss(&self, current_weights: &Tensor) -> Result<Tensor>
          // lambda * sum(fisher_diag * (current - stage1)^2)
[ ] main.rs: `train-stage2 --strategy ewc --lambda 1000`
```

### Tests
```
[ ] fisher_diag is non-negative and correlates with parameters used most in Stage 1
[ ] increasing lambda increases Stage 1 retention and decreases Stage 2 acquisition
    (the tradeoff curve should be visible, not flat)
```

### Milestone
```
cargo run -- train-stage2 --strategy ewc --lambda 1000 --steps 1000
cargo run -- report --checkpoint checkpoints/stage2_ewc
git commit -m "feat: Phase 11 — EWC-lite mitigation (stretch goal)"
git tag v0.11.0
```

---

## Phase 12 — Comparison Report

**Duration:** 2–3 days | **Hardware:** i3

### Goal
A single summary comparing every mitigation strategy tried, ready to write up or turn
into content.

### Tasks
```
[ ] main.rs: `report --all` — runs eval across every checkpoints/stage2_* directory
[ ] Output: a table of strategy × (Stage 1 retention %, Stage 2 acquisition %, params trained)
[ ] README.md summarizing findings, referencing this table
```

### Tests
```
[ ] `report --all` runs against every existing checkpoint without needing retraining
```

### Milestone
```
cargo run -- report --all
Final comparison table produced — naive vs. replay vs. freeze vs. LoRA vs. EWC-lite.
git commit -m "docs: Phase 12 — final comparison report across all mitigation strategies"
git tag v1.0.0
```

---

## Complete Phase Summary

| # | Phase | Key Deliverable | Duration |
|---|---|---|---|
| 0 | Setup + Core Types | `cargo check` passes | 1 day |
| 1 | Tokenizer | Encode/decode round-trip works | 1–2 days |
| 2 | Dataset Generator | Stage 1 corpus + probe sets saved | 2–3 days |
| 3 | Model Architecture | Forward pass produces valid logits | 3–4 days |
| 4 | Stage 1 Training | Real checkpoint saved, reloads bit-identical | 3–4 days |
| 5 | Evaluation Harness | Stage 1 baseline accuracy recorded | 2 days |
| 6 | Stage 2 + Naive Training | Warm-started checkpoint saved | 2–3 days |
| 7 | Forgetting Measurement | Naive baseline forgetting number recorded | 1–2 days |
| 8 | Replay Mitigation | Retention vs. naive baseline compared | 2–3 days |
| 9 | Freeze Mitigation | Retention vs. naive baseline compared | 2 days |
| 10 | LoRA Mitigation | Retention vs. naive baseline compared | 3–4 days |
| 11 | EWC-lite Mitigation (stretch) | Tradeoff curve vs. lambda observed | 3–4 days |
| 12 | Comparison Report | Full strategy comparison table | 2–3 days |

**Total realistic estimate: 25–36 days**

---

## Dependency Policy

| Dependency | Used For |
|---|---|
| `candle-core`, `candle-nn` | Tensor backend, model, training |
| `tokenizers` | BPE train + load |
| `safetensors` | Checkpoint format |
| `serde`, `serde_json` | `config.json` and `.jsonl` dataset files |
| `clap` | CLI subcommands |
| `rand` | Corpus generation, replay sampling |
| `tracing` | Training/eval logging |

**Forbidden:** PyTorch bindings, ONNX Runtime, Python FFI — same policy as aarambh-ai.
All computation goes through `candle`.
