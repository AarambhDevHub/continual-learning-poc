//! `src/dataset/mod.rs` — Dataset module for continual-learning-poc.
//!
//! Currently exposes:
//! - [`names_facts`] — Stage 1 synthetic corpus generator + probe builder
//!
//! Phase 6 will add `stage2_corpus` here.

pub mod names_facts;

#[allow(unused_imports)]
pub use names_facts::{ClozeProbe, Example, NamesFactsCorpus};
