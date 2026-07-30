# continual-learning-poc

> A small, from-scratch decoder-only transformer in Rust (`candle`), built to study one
> question: if a trained model is warm-started into a new training run instead of being
> retrained from scratch, how much of what it already knew survives — and which
> mitigation strategy preserves the most of it?

This is a **research sandbox**, not a product. It trains a tiny transformer on a
synthetic names-facts corpus, saves it as real model artifacts (`.safetensors` +
`config.json` + `tokenizer.json`), then continues training it on a second, disjoint
corpus while measuring catastrophic forgetting against several mitigation techniques.

---

## Table of Contents

- [The Research Question](#the-research-question)
- [Quickstart](#quickstart)
- [Project Structure](#project-structure)
- [Mitigation Strategies Compared](#mitigation-strategies-compared)
- [Documentation](#documentation)
- [Status](#status)
- [Contributing](#contributing)
- [License](#license)
- [Support This Project](#support-this-project)

---

## The Research Question

> Stage 1 trains a model on names-facts and saves a real checkpoint. Stage 2 loads that
> checkpoint and continues training on a different corpus. How much of Stage 1's
> knowledge is still there afterward — and does that change depending on whether Stage 2
> uses plain fine-tuning, replay, partial freezing, a LoRA adapter, or an EWC-style
> penalty?

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full technical design and
[ROADMAP.md](./ROADMAP.md) for the phased build plan.

---

## Quickstart

```bash
git clone https://github.com/AarambhDevHub/continual-learning-poc.git
cd continual-learning-poc
cargo build --release
```

```bash
# Stage 1 — train from scratch on the names-facts corpus, save a real checkpoint
cargo run --release -- train-stage1 --config nano --steps 2000

# Baseline eval — record Stage 1 probe accuracy before any continual training
cargo run --release -- eval --checkpoint checkpoints/stage1 \
    --probes data/stage1_forgetting_probes.jsonl

# Stage 2 — warm-start from Stage 1, continue training on a disjoint corpus
cargo run --release -- train-stage2 --strategy naive --steps 1000

# Forgetting report — Stage 1 retention vs. Stage 2 acquisition
cargo run --release -- report --checkpoint checkpoints/stage2_naive

# Compare every mitigation strategy tried so far
cargo run --release -- report --all
```

No GPU required — the whole loop is sized to run comfortably on an 8 GB CPU-only
laptop in well under 30 minutes per experiment.

---

## Project Structure

```
continual-learning-poc/
├── src/
│   ├── model/              # decoder-only transformer (Phase 3 ✅)
│   │   ├── embedding.rs    #   TokenPositionEmbedding
│   │   ├── attention.rs    #   CausalSelfAttention (MHA + causal mask)
│   │   ├── ffn.rs          #   SwiGluFfn
│   │   ├── block.rs        #   TransformerBlock (pre-norm + residual)
│   │   └── transformer.rs  #   PocModel (full pipeline)
│   ├── dataset/            # synthetic names-facts + Stage 2 corpus generators
│   ├── mitigation/         # replay, freeze, LoRA, EWC-lite  (Phase 8–11)
│   ├── train.rs            # AdamW training loop + Trainer struct (Phase 4 ✅)
│   ├── eval.rs             # (Phase 5)
│   └── checkpoint.rs       # save/load .safetensors + config + tokenizer (Phase 4 ✅)
├── data/                   # generated .jsonl corpora and probes
└── checkpoints/            # saved model.safetensors + config.json + tokenizer.json
```

Full breakdown in [ARCHITECTURE.md](./ARCHITECTURE.md#4-project-structure--single-crate).

---

## Mitigation Strategies Compared

| Strategy | Idea |
|---|---|
| Naive (baseline) | Warm-start, then fine-tune on Stage 2 with no protection |
| Replay | Mix Stage 1 data back into Stage 2 batches |
| Partial freeze | Freeze early layers, train only late layers + head |
| LoRA adapter | Freeze the base model entirely, train a small adapter |
| EWC-lite | Penalize movement of parameters that mattered most in Stage 1 |

Details and expected tradeoffs in
[ARCHITECTURE.md §10](./ARCHITECTURE.md#10-continual-learning-harness--mitigation-strategies).

---

## Documentation

- [ARCHITECTURE.md](./ARCHITECTURE.md) — model design, checkpoint format, dataset design, data flow
- [ROADMAP.md](./ROADMAP.md) — phased build plan with goals, tasks, tests, and milestones
- [CHANGELOG.md](./CHANGELOG.md) — release history

## Status

Active research project. **Phase 4 (Stage 1 Training + Checkpoint Save) is complete** —
the training loop converges on the names-facts corpus, saves a real checkpoint
(`model.safetensors` + `config.json` + `tokenizer.json`), and reloads bit-identical.
32/32 tests pass. A PR is open for review.

| Phase | Description | Status |
|---|---|---|
| 0 | Project setup + core types | ✅ Done |
| 1 | BPE tokenizer | ✅ Done |
| 2 | Dataset generator (names-facts + probes) | ✅ Done |
| 3 | Model architecture | ✅ Done |
| **4** | **Stage 1 training + checkpoint save** | ✅ **Done** |
| 5 | Evaluation harness | 🔜 Next |
| 6 | Stage 2 corpus + naive continual training | ⬜ Planned |
| 7 | Forgetting measurement | ⬜ Planned |
| 8 | Mitigation: replay buffer | ⬜ Planned |
| 9 | Mitigation: partial freeze | ⬜ Planned |
| 10 | Mitigation: LoRA/DoRA adapter | ⬜ Planned |
| 11 | Mitigation: EWC-lite (stretch) | ⬜ Planned |
| 12 | Comparison report | ⬜ Planned |

Follow [ROADMAP.md](./ROADMAP.md) for per-phase task checklists and milestones.

## Contributing

Contributions, issue reports, and forgetting-mitigation ideas are welcome. See
[CONTRIBUTING.md](./CONTRIBUTING.md) for setup instructions and coding conventions.

## License

Licensed under the [MIT License](./LICENSE).

---

## Support This Project

This project is developed and maintained independently, in the open, alongside the
rest of the [Aarambh Dev Hub](https://github.com/AarambhDevHub) projects. If it's
useful to you and you'd like to support continued development:

- ☕ [Buy Me a Coffee](https://buymeacoffee.com/aarambhdevhub)
- 💖 [GitHub Sponsors](https://github.com/sponsors/aarambh-darshan)
- 🇮🇳 [Razorpay](https://razorpay.me/@aarambhdevhub) (India)

Thanks for checking this project out — happy coding!