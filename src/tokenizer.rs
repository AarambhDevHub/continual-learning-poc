//! `src/tokenizer.rs` — BPE tokenizer for continual-learning-poc.
//!
//! Wraps [`tokenizers::Tokenizer`] (HuggingFace `tokenizers = "0.22"`) and exposes a
//! small, focused API:
//!
//! - [`BpeTokenizer::train`]           — train BPE from a plain-text corpus file
//! - [`BpeTokenizer::from_pretrained`] — load a saved `tokenizer.json`
//! - [`BpeTokenizer::encode`]          — text → `Vec<u32>` token IDs
//! - [`BpeTokenizer::decode`]          — `&[u32]` → `String`
//! - [`BpeTokenizer::save`]            — write `tokenizer.json` (HuggingFace format)
//! - [`BpeTokenizer::vocab_size`]      — total vocabulary size including special tokens
//!
//! # Special tokens (fixed, per ARCHITECTURE.md §5.1)
//!
//! | Token             | ID |
//! |-------------------|----|
//! | `<\|endoftext\|>` |  0 |
//! | `<\|pad\|>`       |  1 |
//! | `<\|bos\|>`       |  2 |
//!
//! These are registered with the trainer *before* any BPE merges, so they always
//! occupy IDs 0, 1, and 2 regardless of corpus content.

// These public items are the Phase 1 API; they will be consumed by Phase 2+
// (dataset, training, eval). Until those modules exist, suppress dead_code so
// `cargo clippy -- -D warnings` passes without hiding real future bugs.
#![allow(dead_code)]

use std::path::Path;

use tokenizers::{
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{BpeTrainer, BpeTrainerBuilder, BPE},
    pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer,
    AddedToken, DecoderWrapper, NormalizerWrapper, PostProcessorWrapper, PreTokenizerWrapper,
    Tokenizer, TokenizerImpl,
};

use crate::error::{PocError, Result};

// ---------------------------------------------------------------------------
// Special token constants
// ---------------------------------------------------------------------------

pub const EOT_TOKEN: &str = "<|endoftext|>";
pub const PAD_TOKEN: &str = "<|pad|>";
pub const BOS_TOKEN: &str = "<|bos|>";

pub const EOT_ID: u32 = 0;
pub const PAD_ID: u32 = 1;
pub const BOS_ID: u32 = 2;

// ---------------------------------------------------------------------------
// BpeTokenizer
// ---------------------------------------------------------------------------

/// A trained BPE tokenizer backed by the HuggingFace `tokenizers` crate.
///
/// Not `Clone` or `Debug` by derive (the inner type is neither); a manual `Debug`
/// impl is provided that prints the vocab size only.
pub struct BpeTokenizer {
    inner: Tokenizer,
}

impl std::fmt::Debug for BpeTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BpeTokenizer {{ vocab_size: {} }}", self.vocab_size())
    }
}

impl BpeTokenizer {
    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------

    /// Train a new BPE tokenizer from a plain-text corpus file (one sentence per line).
    ///
    /// Special tokens are reserved as IDs 0, 1, 2 — they are added to the trainer
    /// *before* BPE merges so they can never be displaced by a learned merge rule.
    ///
    /// Uses GPT-2–style ByteLevel pre-tokenization so that encode→decode is an
    /// exact round-trip for any UTF-8 text, including apostrophes and punctuation.
    ///
    /// # Arguments
    ///
    /// * `corpus_path` — path to a UTF-8 plain-text file (one document/sentence per line)
    /// * `vocab_size`  — upper bound on vocabulary size (actual size may be slightly
    ///   smaller if the corpus is very short)
    pub fn train(corpus_path: &Path, vocab_size: usize) -> Result<Self> {
        // Build the special-token list in the exact order that sets their IDs.
        // The `tokenizers` crate assigns IDs to special tokens in the order they are
        // added to the trainer, starting from 0.
        let special_tokens = vec![
            AddedToken::from(EOT_TOKEN, true), // id 0
            AddedToken::from(PAD_TOKEN, true), // id 1
            AddedToken::from(BOS_TOKEN, true), // id 2
        ];

        let mut trainer: BpeTrainer = BpeTrainerBuilder::new()
            .vocab_size(vocab_size)
            .show_progress(false) // silence stdout in tests / CI
            .special_tokens(special_tokens)
            .build();

        // `train_from_files` has the bound `T: Trainer<Model = M>`.
        // `BpeTrainer` implements `Trainer<Model = BPE>`, so we must use
        // `TokenizerImpl<BPE, ...>`. After training we convert to the public
        // `Tokenizer` type (which wraps `TokenizerImpl<ModelWrapper, ...>`) via
        // the blanket `From` impl that requires `BPE: Into<ModelWrapper>` — which
        // is satisfied through the `impl_enum_from!` macro in the crate.
        let corpus_str = corpus_path
            .to_str()
            .ok_or_else(|| {
                PocError::Tokenizer(format!(
                    "corpus path is not valid UTF-8: {}",
                    corpus_path.display()
                ))
            })?
            .to_string();

        let mut tokenizer_impl: TokenizerImpl<
            BPE,
            NormalizerWrapper,
            PreTokenizerWrapper,
            PostProcessorWrapper,
            DecoderWrapper,
        > = TokenizerImpl::new(BPE::default());

        // GPT-2–style ByteLevel pre-tokenizer + decoder:
        // - Pre-tokenizer maps every byte to a visible Unicode char, so BPE
        //   never sees raw whitespace/apostrophes as word boundaries.
        // - Decoder inverts the byte mapping → perfect round-trip for any text.
        // - add_prefix_space(false): no leading space injected, so encode→decode
        //   produces the exact same string that was fed in.
        tokenizer_impl.with_pre_tokenizer(Some(
            ByteLevelPreTokenizer::default().add_prefix_space(false),
        ));
        tokenizer_impl.with_decoder(Some(ByteLevelDecoder::default()));

        tokenizer_impl
            .train_from_files(&mut trainer, vec![corpus_str])
            .map_err(|e| PocError::Tokenizer(e.to_string()))?;

        // Convert TokenizerImpl<BPE, ...> → Tokenizer (TokenizerImpl<ModelWrapper, ...>)
        let tokenizer: Tokenizer = tokenizer_impl.into();

        Ok(Self { inner: tokenizer })
    }

    /// Load a previously saved `tokenizer.json`.
    pub fn from_pretrained(tokenizer_json_path: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(tokenizer_json_path)
            .map_err(|e| PocError::Tokenizer(e.to_string()))?;
        Ok(Self { inner: tok })
    }

    // -----------------------------------------------------------------------
    // Core operations
    // -----------------------------------------------------------------------

    /// Encode a string to a sequence of token IDs.
    ///
    /// Special tokens are **not** automatically prepended; callers that need a BOS
    /// token should prepend [`BOS_ID`] manually.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false) // false = do not add special tokens automatically
            .map_err(|e| PocError::Tokenizer(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Decode a sequence of token IDs back to a string.
    ///
    /// Special tokens are skipped during decoding.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, true) // true = skip_special_tokens
            .map_err(|e| PocError::Tokenizer(e.to_string()))
    }

    /// Save the tokenizer as `tokenizer.json` at the given path.
    ///
    /// The file is written in the standard HuggingFace tokenizer format and is
    /// reloadable via [`BpeTokenizer::from_pretrained`] or any HuggingFace-compatible
    /// loader.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.inner
            .save(path, false) // false = compact JSON (not pretty-printed)
            .map_err(|e| PocError::Tokenizer(e.to_string()))
    }

    /// Total vocabulary size, including the three reserved special tokens.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true) // true = include added tokens
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    /// Create a uniquely named temp directory for a single test and write `corpus.txt`.
    /// Returns `(corpus_path, test_dir)`.  Callers clean up `test_dir` at the end.
    /// Each test gets its own directory so parallel test execution cannot cause
    /// one test's cleanup to delete another test's files.
    fn setup_corpus(test_name: &str, content: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("clpoc_tok_{}", test_name));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("corpus.txt");
        let mut f = fs::File::create(&path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        (path, dir)
    }

    /// ROADMAP §Phase 1 test 1:
    /// "train on a small sample corpus, vocab_size matches config"
    ///
    /// BPE vocab size is an upper bound; the actual size may be slightly smaller when
    /// the corpus is tiny, so we assert vocab_size >= 3 (at minimum the three special
    /// tokens are present) and <= requested_size.
    #[test]
    fn test_train_vocab_size() -> Result<()> {
        let requested = 200_usize;
        let corpus = "Alice's favorite color is blue.\n\
                      Raj's hobby is painting.\n\
                      Maria works as a teacher.\n\
                      Kenji's pet is a cat.\n\
                      Bob likes running in the park every morning.\n\
                      Priya's favorite food is rice and curry.\n\
                      Sam's job is software engineer.\n\
                      Lena plays the piano beautifully.\n";

        let (path, dir) = setup_corpus("vocab_size", corpus);
        let tok = BpeTokenizer::train(&path, requested)?;

        // Must have at least the 3 special tokens.
        assert!(
            tok.vocab_size() >= 3,
            "expected at least 3 tokens, got {}",
            tok.vocab_size()
        );
        // Must not exceed the requested upper bound.
        assert!(
            tok.vocab_size() <= requested,
            "vocab_size {} exceeds requested {}",
            tok.vocab_size(),
            requested
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    /// ROADMAP §Phase 1 test 2:
    /// "encode(\"Alice's favorite color is blue\") → decode(ids) == original text"
    #[test]
    fn test_encode_decode_roundtrip() -> Result<()> {
        let corpus = "Alice's favorite color is blue.\n\
                      Raj's hobby is painting.\n\
                      Maria works as a teacher.\n\
                      Kenji's pet is a cat.\n\
                      Bob likes running every day.\n\
                      Priya cooks delicious food daily.\n";

        let (path, dir) = setup_corpus("roundtrip", corpus);
        let tok = BpeTokenizer::train(&path, 500)?;

        let original = "Alice's favorite color is blue";
        let ids = tok.encode(original)?;
        assert!(
            !ids.is_empty(),
            "encode returned empty token list for non-empty input"
        );

        let decoded = tok.decode(&ids)?;
        assert_eq!(
            decoded, original,
            "round-trip failed:\n  original: {:?}\n  decoded:  {:?}",
            original, decoded
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    /// ROADMAP §Phase 1 test 3:
    /// "special token IDs (0, 1, 2) are stable across train() and from_pretrained()"
    ///
    /// After training, EOT=0, PAD=1, BOS=2.
    /// After save → from_pretrained, the same IDs are preserved.
    #[test]
    fn test_special_token_ids_stable() -> Result<()> {
        let corpus = "Alice's favorite color is blue.\n\
                      Raj's hobby is painting.\n\
                      Maria works as a teacher.\n\
                      Kenji's pet is a cat.\n";

        let (corpus_path, dir) = setup_corpus("special_ids", corpus);
        let tok = BpeTokenizer::train(&corpus_path, 300)?;

        // --- Check IDs immediately after training ---
        let eot_ids = tok.encode(EOT_TOKEN)?;
        let pad_ids = tok.encode(PAD_TOKEN)?;
        let bos_ids = tok.encode(BOS_TOKEN)?;

        assert_eq!(
            eot_ids,
            vec![EOT_ID],
            "<|endoftext|> should have id {EOT_ID} after training, got {:?}",
            eot_ids
        );
        assert_eq!(
            pad_ids,
            vec![PAD_ID],
            "<|pad|> should have id {PAD_ID} after training, got {:?}",
            pad_ids
        );
        assert_eq!(
            bos_ids,
            vec![BOS_ID],
            "<|bos|> should have id {BOS_ID} after training, got {:?}",
            bos_ids
        );

        // --- Save into the same test dir, reload, and check IDs again ---
        let tok_path = dir.join("tokenizer.json");
        tok.save(&tok_path)?;

        let tok2 = BpeTokenizer::from_pretrained(&tok_path)?;

        let eot_ids2 = tok2.encode(EOT_TOKEN)?;
        let pad_ids2 = tok2.encode(PAD_TOKEN)?;
        let bos_ids2 = tok2.encode(BOS_TOKEN)?;

        assert_eq!(
            eot_ids2,
            vec![EOT_ID],
            "<|endoftext|> id changed after reload: {:?}",
            eot_ids2
        );
        assert_eq!(
            pad_ids2,
            vec![PAD_ID],
            "<|pad|> id changed after reload: {:?}",
            pad_ids2
        );
        assert_eq!(
            bos_ids2,
            vec![BOS_ID],
            "<|bos|> id changed after reload: {:?}",
            bos_ids2
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
