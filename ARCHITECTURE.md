# ARCHITECTURE.md — continual-learning-poc

> A small, from-scratch decoder-only transformer in Rust using `candle`, built as a
> research testbed for one question: if we warm-start a trained model into a new
> training run instead of retraining from scratch, how much of what it already knew
> survives? Trains on a names-facts corpus, saves real `.safetensors` / `config.json` /
> `tokenizer.json` artifacts like a production release, then gets continually trained
> and measured for catastrophic forgetting.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Design Philosophy](#2-design-philosophy)
3. [Dependency Versions & Toolchain](#3-dependency-versions--toolchain)
4. [Project Structure — Single Crate](#4-project-structure--single-crate)
5. [The Full Journey: Token → Output](#5-the-full-journey-token--output)
   - 5.1 Tokenization
   - 5.2 Token + Position Embedding
   - 5.3 RMSNorm
   - 5.4 Causal Multi-Head Self-Attention
   - 5.5 SwiGLU Feed-Forward Network
   - 5.6 Residual Connections & Pre-Norm Layout
   - 5.7 Final Norm & Output Head
6. [Model Configurations](#6-model-configurations)
7. [Checkpoint Format — Real Model Artifacts](#7-checkpoint-format--real-model-artifacts)
8. [Dataset Design — Names-Facts Corpus & Probes](#8-dataset-design--names-facts-corpus--probes)
9. [Training Pipeline — Stage 1 & Stage 2](#9-training-pipeline--stage-1--stage-2)
10. [Continual Learning Harness — Mitigation Strategies](#10-continual-learning-harness--mitigation-strategies)
11. [Module-by-Module Reference](#11-module-by-module-reference)
12. [Data Flow](#12-data-flow)
13. [Memory & Compute Estimates](#13-memory--compute-estimates)
14. [Hardware Strategy](#14-hardware-strategy)

---

## 1. Project Overview

**continual-learning-poc** is a small decoder-only transformer, written from scratch in
Rust with `candle-core` / `candle-nn`, built for one purpose: to study catastrophic
forgetting and continual learning empirically, on hardware you already own.

### What it is

- A tiny decoder-only transformer (same family as aarambh-ai, GPT, LLaMA — scaled way down)
- Trained in two stages: Stage 1 on a names-facts corpus, Stage 2 on a disjoint corpus
- Saved after Stage 1 as **real model artifacts** — `model.safetensors`, `config.json`,
  `tokenizer.json` — exactly like a checkpoint you'd pull from HuggingFace
- Stage 2 **warm-starts** from the Stage 1 checkpoint instead of random init
- An evaluation harness that measures Stage 1 probe accuracy before and after Stage 2 —
  the delta is the forgetting measurement
- A small library of mitigation strategies (replay, partial freeze, LoRA adapter,
  EWC-lite) that each get compared against the naive continual-training baseline

### What it is not

This is not aarambh-ai. It does not aim for production quality, multi-scale configs,
quantisation, or a public release. It is a standalone research sandbox — small enough
to train a full experiment in minutes on an i3 laptop, so the forgetting effect can be
observed and re-measured quickly across many mitigation attempts.

### The research question

> If Stage 2 starts from Stage 1's trained weights instead of random weights, and we
> only touch the weights needed to learn Stage 2 — how much of Stage 1's knowledge
> survives, and which mitigation strategy preserves the most of it for the least cost?

---

## 2. Design Philosophy

| Goal | Decision |
|---|---|
| Fast iteration over production polish | Single crate, no workspace, no multi-scale configs |
| Forgetting must be measurable, not vibes-based | Dataset is probe-based (checkable completions), not free-form text |
| Real artifacts, not toy in-memory tensors | Every checkpoint is `.safetensors` + `config.json` + `tokenizer.json` |
| Warm-start is the default, not an afterthought | Stage 2 always loads Stage 1's checkpoint; random-init Stage 2 is only a control run |
| One mitigation technique at a time | Each strategy (replay, freeze, LoRA, EWC-lite) is isolated and independently toggleable via CLI flag |
| CPU-first | Full experiment loop (Stage 1 → Stage 2 → eval) must run on i3/8GB with no GPU |
| Same architectural vocabulary as aarambh-ai | RMSNorm, SwiGLU, pre-norm — familiar building blocks, no new concepts to learn |
| No GQA, no RoPE | Overkill at this scale; standard MHA + learned absolute position embeddings keep the model simple to reason about |
| No production release policy | Unlike aarambh-ai's source-only policy, saving real trained weights is the entire point here |

---

## 3. Dependency Versions & Toolchain

> Pin these versions. Same toolchain assumptions as aarambh-ai.

### Rust Toolchain

```
MSRV:    rustup override set 1.89.0
stable:  rustup override set stable     ← recommended for development
```

### Dependency Versions

```toml
candle-core    = "0.10"
candle-nn      = "0.10"
tokenizers     = "0.22"
safetensors    = "0.8"
serde          = { version = "1", features = ["derive"] }
serde_json     = "1"
clap           = { version = "4", features = ["derive"] }
anyhow         = "1"
thiserror      = "2"
rand           = "0.8"
tracing        = "0.1"
tracing-subscriber = "0.3"
```

No `tokio`, no `axum`, no CUDA kernels, no rayon-parallel data loading — this project
never needs to serve, stream, or scale beyond a single CPU process.

---

## 4. Project Structure — Single Crate

Unlike aarambh-ai's 17-crate workspace, this is deliberately **one crate**. A research
POC that studies forgetting doesn't need crate-boundary discipline — it needs to be easy
to change quickly.

```
continual-learning-poc/
├── Cargo.toml
├── ARCHITECTURE.md                  ← this file
├── ROADMAP.md                       ← phased build plan
├── src/
│   ├── main.rs                      ← CLI: train-stage1 / train-stage2 / eval / report
│   ├── config.rs                    ← ModelConfig, TrainConfig
│   ├── error.rs                     ← PocError, Result<T>
│   ├── tokenizer.rs                 ← BPE train/load (wraps `tokenizers` crate)
│   ├── dataset/
│   │   ├── mod.rs
│   │   ├── names_facts.rs           ← synthetic Stage 1 corpus + probe generator
│   │   └── stage2_corpus.rs         ← synthetic Stage 2 corpus (disjoint domain)
│   ├── model/
│   │   ├── mod.rs
│   │   ├── embedding.rs             ← token + position embedding
│   │   ├── attention.rs             ← causal multi-head self-attention
│   │   ├── ffn.rs                   ← SwiGLU feed-forward
│   │   ├── block.rs                 ← TransformerBlock (attn + ffn + residual + norm)
│   │   └── transformer.rs           ← full model: embed → blocks → norm → head
│   ├── checkpoint.rs                ← save/load .safetensors + config.json + tokenizer.json
│   ├── train.rs                     ← training loop, shared by Stage 1 and Stage 2
│   ├── mitigation/
│   │   ├── mod.rs
│   │   ├── replay.rs                ← replay buffer mixing Stage 1 data into Stage 2
│   │   ├── freeze.rs                ← partial layer freeze / differential LR
│   │   ├── lora.rs                  ← LoRA/DoRA adapter for Stage 2 only
│   │   └── ewc.rs                   ← EWC-lite: Fisher-weighted parameter penalty
│   └── eval.rs                      ← probe accuracy + perplexity, forgetting report
├── data/
│   ├── stage1_names_facts.jsonl
│   ├── stage1_probes.jsonl          ← held-out, never trained on
│   └── stage2_corpus.jsonl
└── checkpoints/
    ├── stage1/                      ← model.safetensors, config.json, tokenizer.json
    └── stage2_<strategy>/           ← one folder per mitigation strategy tested
```

---

## 5. The Full Journey: Token → Output

### 5.1 Tokenization

A small BPE tokenizer trained on the combined Stage 1 + Stage 2 vocabulary (names,
attributes, and Stage 2 domain words), via `tokenizers::trainers::BpeTrainer` —
delegated the same way aarambh-ai delegates BPE training. Vocab size is small on
purpose: 2,000–4,000 tokens is enough to cover synthetic names and facts without the
tokenizer itself becoming a confound in the forgetting measurement.

Reserved special tokens: `<|endoftext|>` = 0, `<|pad|>` = 1, `<|bos|>` = 2. No thinking
tokens, no chat-role tokens — this project has no chat interface.

### 5.2 Token + Position Embedding

`Embedding(vocab_size, n_embd)` for tokens, plus a **learned absolute position
embedding** `Embedding(max_seq_len, n_embd)` — not RoPE. At a 64–128 token context
length, RoPE's long-context benefits don't apply, and a learned table is one fewer
moving part when the goal is isolating forgetting behavior, not positional encoding.

### 5.3 RMSNorm

Same as aarambh-ai: `x / rms(x) * weight`, no bias, no mean-subtraction. Applied
pre-norm (before attention and before the FFN, not after).

### 5.4 Causal Multi-Head Self-Attention

Standard multi-head attention with a causal mask — **no GQA**. GQA exists to shrink
KV-cache memory during long-context inference; at 128 tokens and a few million
parameters, the KV cache is already negligible, so plain MHA keeps the implementation
(and the mental model of "which weights are Stage-2-new vs Stage-1-transferred")
simpler.

```
Q, K, V = x @ Wq, x @ Wk, x @ Wv          (n_head heads, head_dim = n_embd / n_head)
scores  = (Q @ K^T) / sqrt(head_dim)  + causal_mask
attn    = softmax(scores) @ V
out     = attn @ Wo
```

### 5.5 SwiGLU Feed-Forward Network

Same gated FFN as aarambh-ai, at a smaller width:

```
ffn(x) = (silu(x @ Wgate) * (x @ Wup)) @ Wdown
```

### 5.6 Residual Connections & Pre-Norm Layout

```
x = x + attention(rmsnorm(x))
x = x + ffn(rmsnorm(x))
```

### 5.7 Final Norm & Output Head

A final `RMSNorm`, then a linear head `n_embd → vocab_size`. Weight-tied with the
token embedding by default (halves the parameter count at this scale, and ties Stage 1
and Stage 2 output behavior to the same embedding table — relevant when measuring
whether Stage 2 training disturbs Stage 1's token representations).

---

## 6. Model Configurations

Two configs, both small enough to train on CPU in minutes:

| Config | n_layer | n_embd | n_head | ffn_dim | max_seq_len | vocab_size | Params (approx) |
|---|---|---|---|---|---|---|---|
| `nano`  | 4 | 128 | 4 | 512  | 64  | ~2,000 | ~1.5M |
| `small` | 6 | 256 | 8 | 1024 | 128 | ~4,000 | ~7.4M |

`nano` is the default for fast experiment iteration — every mitigation strategy should
be tried on `nano` first. `small` exists to check whether forgetting severity changes
with model size, mirroring the scale-dependence question the wider literature asks
about 1B–7B models, just at a size that still fits comfortably on an i3.

---

## 7. Checkpoint Format — Real Model Artifacts

This is the part that differs most from aarambh-ai's release policy. aarambh-ai ships
**source only, zero model artifacts**. This project's entire point is the opposite:
save real, loadable weights after every stage.

Each checkpoint directory contains:

```
checkpoints/stage1/
├── model.safetensors      ← all trained tensors, saved via candle_core::safetensors::save
├── config.json             ← ModelConfig, HF-style field names
└── tokenizer.json          ← trained BPE tokenizer, loadable via `tokenizers` crate
```

`config.json` schema:

```json
{
  "architecture": "continual-learning-poc-decoder",
  "n_layer": 4,
  "n_embd": 128,
  "n_head": 4,
  "ffn_dim": 512,
  "vocab_size": 2000,
  "max_position_embeddings": 64,
  "norm_eps": 1e-5,
  "tie_embeddings": true
}
```

Stage 2 checkpoints follow the same format, one directory per mitigation strategy —
`checkpoints/stage2_naive/`, `checkpoints/stage2_replay/`, `checkpoints/stage2_lora/`,
etc. — so any checkpoint can be reloaded and re-evaluated independently at any time.

---

## 8. Dataset Design — Names-Facts Corpus & Probes

Forgetting has to be **measured**, not eyeballed from generated text. That means Stage
1's data needs a checkable ground truth.

### Stage 1: names-facts corpus

Synthetic sentences pairing a fictional name with one fact:

```
"Alice's favorite color is blue."
"Raj's hobby is painting."
"Maria works as a teacher."
"Kenji's pet is a cat."
```

Generated programmatically from a name list × an attribute-category list × a value
list, so the corpus size and difficulty are fully controllable. Split into:

- **Train set** — sentences the model is actually trained on
- **Probe set** — held-out (name, attribute) pairs never seen during training, used
  to measure generalization within Stage 1 itself, separately from forgetting

### Stage 1 forgetting probes

A fixed subset of **training** sentences, turned into cloze-style prompts:

```
prompt:    "Alice's favorite color is"
expected:  "blue"
```

These are the sentences re-evaluated after Stage 2 — the delta between pre-Stage-2 and
post-Stage-2 accuracy on this exact set is the forgetting number.

### Stage 2: disjoint-domain corpus

A second synthetic corpus in a different domain — e.g. simple capital-city facts or
arithmetic sentences — chosen specifically to share little vocabulary with Stage 1, so
any accuracy drop on Stage 1 probes can be attributed to interference from Stage 2
training, not natural data overlap.

---

## 9. Training Pipeline — Stage 1 & Stage 2

### Stage 1 — from scratch

```
random init  →  train on names-facts corpus  →  save checkpoints/stage1/
```
Standard AdamW, small learning rate, trained to near-ceiling accuracy on the Stage 1
probe set (this is the baseline every Stage 2 run gets compared against).

### Stage 2 — warm-started, naive baseline

```
load checkpoints/stage1/  →  continue training on Stage 2 corpus only  →  save checkpoints/stage2_naive/
```
No mitigation. This run is expected to show the largest Stage 1 accuracy drop — it's
the control that every mitigation strategy has to beat.

### Stage 2 — with mitigation

Same warm-start, but training goes through one of the strategies in
[Section 10](#10-continual-learning-harness--mitigation-strategies), selected via a CLI
flag. Each produces its own checkpoint directory and its own forgetting report.

---

## 10. Continual Learning Harness — Mitigation Strategies

| Strategy | Module | Mechanism |
|---|---|---|
| Naive (baseline/control) | `train.rs` | Warm-start, train on Stage 2 only, no protection |
| Replay | `mitigation/replay.rs` | Mix a configurable fraction of Stage 1 training data into each Stage 2 batch |
| Partial freeze | `mitigation/freeze.rs` | Freeze embedding + early blocks; train only late blocks + head at full LR |
| LoRA adapter | `mitigation/lora.rs` | Freeze the entire Stage 1 base model; train only a low-rank adapter for Stage 2 |
| EWC-lite | `mitigation/ewc.rs` | Estimate per-parameter importance (diagonal Fisher approx) from Stage 1, penalize movement of high-importance weights during Stage 2 |

Every strategy is compared on the same two numbers, produced by `eval.rs`:

- **Stage 1 retention** — probe accuracy after Stage 2, relative to the Stage 1 baseline
- **Stage 2 acquisition** — probe accuracy on the new corpus

A strategy is "working" if it keeps Stage 1 retention high without tanking Stage 2
acquisition — that tradeoff, made visible per strategy, is the actual output of this
research project.

---

## 11. Module-by-Module Reference

| Module | Key Types | Depends On |
|---|---|---|
| `config` | `ModelConfig`, `TrainConfig` | — |
| `tokenizer` | `BpeTokenizer` | `tokenizers` |
| `dataset::names_facts` | `NamesFactsCorpus`, `ProbeSet` | `tokenizer` |
| `dataset::stage2_corpus` | `Stage2Corpus` | `tokenizer` |
| `model::*` | `TransformerBlock`, `PocModel` | `candle-core`, `candle-nn` |
| `checkpoint` | `save_checkpoint()`, `load_checkpoint()` | `model`, `safetensors` |
| `train` | `Trainer`, `AdamW` loop | `model`, `dataset`, `checkpoint` |
| `mitigation::*` | `ReplayBuffer`, `FreezePolicy`, `LoraAdapter`, `EwcPenalty` | `model`, `train` |
| `eval` | `ProbeAccuracy`, `ForgettingReport` | `model`, `dataset`, `checkpoint` |

---

## 12. Data Flow

```
Stage 1 corpus (names-facts)
   │
   ▼ tokenizer
Token IDs
   │
   ▼ model (random init)
Logits ──▶ train.rs (AdamW) ──▶ checkpoints/stage1/ (safetensors + config + tokenizer)
   │
   ▼ eval.rs
Stage 1 baseline probe accuracy  ◀── recorded once, compared against every Stage 2 run

checkpoints/stage1/
   │
   ▼ load (warm start)
Stage 2 corpus (disjoint domain)
   │
   ▼ train.rs + [selected mitigation/*]
checkpoints/stage2_<strategy>/
   │
   ▼ eval.rs (re-run on Stage 1 probes + Stage 2 probes)
Forgetting report: Stage 1 retention %, Stage 2 acquisition %, per strategy
```

---

## 13. Memory & Compute Estimates

### Training memory (F32, per config)

| Config | Weights | Gradients | AdamW states | Activations | Total |
|---|---|---|---|---|---|
| `nano`  | ~6 MB  | ~6 MB  | ~24 MB  | ~5 MB  | ~40 MB  |
| `small` | ~30 MB | ~30 MB | ~120 MB | ~20 MB | ~200 MB |

Both configs fit comfortably inside the 8 GB i3 budget with room to spare — this
project was sized specifically so that memory is never the bottleneck; iteration speed
on mitigation strategies is.

### Expected training time (i3-1115G4, CPU, `nano` config)

| Run | Steps | Expected time |
|---|---|---|
| Stage 1 (from scratch) | ~2,000 | 5–15 minutes |
| Stage 2 (any strategy) | ~1,000 | 3–8 minutes |
| Full eval pass | — | <1 minute |

A complete Stage 1 → Stage 2 → eval cycle should finish well under 30 minutes, which
is what makes trying five different mitigation strategies in a single sitting realistic.

---

## 14. Hardware Strategy

### Local machine (i3-1115G4, 8 GB RAM, Pop OS)

**Use exclusively.** This entire project is scoped to never need Kaggle. Both configs
train, checkpoint, warm-start, and evaluate entirely on CPU. If `small`-config
experiments ever feel slow, Kaggle's free T4/P100 sessions (already used for aarambh-ai)
are available as a fallback — but the project's design goal is to not need them.

**Recommended `nano` training config:**
```toml
batch_size       = 8
grad_accum_steps = 1
max_seq_len      = 64
learning_rate    = 5e-3
max_steps        = 2000
warmup_steps     = 200
device           = "cpu"
dtype            = "f32"
eval_steps       = 200
```

> **Note:** `learning_rate` and `warmup_steps` differ from the original draft
> of this section. The actual BPE tokenizer produces ~669 tokens (not 2 000)
> on the 640-sentence corpus, so the effective model is smaller and absorbs a
> larger LR without instability; `warmup_steps = 200` gives a smoother ramp
> (10% of `max_steps`). These values are the `TrainConfig::default()`.
