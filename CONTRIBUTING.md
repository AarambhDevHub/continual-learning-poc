# Contributing to continual-learning-poc

Thanks for considering a contribution. This is a research project studying catastrophic
forgetting and continual learning, so contributions that add rigor, new mitigation
strategies, or clearer measurement are especially welcome — but typo fixes, doc
improvements, and test coverage matter too.

---

## Getting Started

```bash
git clone https://github.com/AarambhDevHub/continual-learning-poc.git
cd continual-learning-poc
rustup override set stable
cargo build
cargo test
```

No GPU is required. The entire experiment loop (Stage 1 → Stage 2 → eval) is sized to
run on an 8 GB CPU-only machine in well under 30 minutes.

Read [ARCHITECTURE.md](./ARCHITECTURE.md) before making structural changes, and check
[ROADMAP.md](./ROADMAP.md) to see which phase is currently active — please open an
issue before starting work on a phase that isn't yet in progress, to avoid duplicate
effort.

---

## Code Style

- Run `cargo fmt` before committing.
- Run `cargo clippy --all-targets -- -D warnings` and fix anything it flags.
- Keep modules matching the layout in `ARCHITECTURE.md` §4 — new mitigation strategies
  go in `src/mitigation/`, new dataset generators in `src/dataset/`.
- Prefer small, focused pull requests over large ones — one phase or one mitigation
  strategy per PR is a good default size.

## Commit Messages

This project uses [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add EWC-lite mitigation strategy
fix: correct probe accuracy exact-match on multi-token completions
docs: update ARCHITECTURE.md checkpoint format section
test: add warm-start bit-identity check for Stage 2
chore: bump candle-core to 0.10.1
```

## Tests

- New model or training code needs at least one test proving correctness (shape
  checks, causal-mask verification, checkpoint round-trip, etc. — see existing tests
  for the pattern).
- New mitigation strategies should include a test that the mechanism actually does what
  it claims (e.g. frozen weights are provably unchanged, replay ratio is respected).

## Reporting Issues

- **Bugs** — open an issue with steps to reproduce, your config (`nano`/`small`), and
  the command you ran.
- **New mitigation ideas** — open an issue describing the technique and, if you have
  one, a link to the relevant paper. These are very welcome even without an
  implementation attached.
- **Questions** — GitHub Discussions, or the Aarambh Dev Hub Discord community.

## Pull Request Process

1. Fork the repo and create a branch off `main`.
2. Make your changes, following the code style and commit conventions above.
3. Ensure `cargo fmt --check`, `cargo clippy`, and `cargo test` all pass.
4. Open a PR describing what changed and, if applicable, what it does to the Stage 1
   retention / Stage 2 acquisition numbers.
5. Be responsive to review feedback — this is a small project maintained in spare time,
   so review may take a few days.

Thanks for contributing — happy coding!