//! `src/model/embedding.rs` — token + absolute position embeddings.
#![allow(dead_code)]
//!
//! Implements ARCHITECTURE.md §5.2:
//!
//! > `Embedding(vocab_size, n_embd)` for tokens, plus a **learned absolute
//! > position embedding** `Embedding(max_seq_len, n_embd)` — not RoPE.
//!
//! The two embedding tables are summed element-wise before the first
//! transformer block:
//!
//! ```text
//! out[b, t, :] = token_embed[token_ids[b, t]] + position_embed[t]
//! ```
//!
//! No dropout is applied — the model is tiny and this is a research POC.

use candle_core::{DType, Device, Tensor};
use candle_nn::{embedding, Embedding, Module, VarBuilder};

use crate::config::ModelConfig;
use crate::error::Result;

// ---------------------------------------------------------------------------
// TokenPositionEmbedding
// ---------------------------------------------------------------------------

/// Combined token + absolute position embedding table.
///
/// Holds two independently trained [`Embedding`] matrices:
/// - `token_embed`: `[vocab_size, n_embd]` — maps each token ID to a vector
/// - `position_embed`: `[max_seq_len, n_embd]` — maps each sequence position
///   (0..max_seq_len) to a learned offset vector
///
/// Their sum is the input to the first [`TransformerBlock`](super::block::TransformerBlock).
#[allow(dead_code)]
pub struct TokenPositionEmbedding {
    token_embed: Embedding,
    position_embed: Embedding,
    max_seq_len: usize,
}

impl TokenPositionEmbedding {
    /// Construct embedding tables from a [`VarBuilder`].
    ///
    /// Tensor names written into the checkpoint:
    /// - `embedding.token_embed.weight`    — `[vocab_size, n_embd]`
    /// - `embedding.position_embed.weight` — `[max_seq_len, n_embd]`
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("embedding");
        let token_embed = embedding(cfg.vocab_size, cfg.n_embd, vb.pp("token_embed"))?;
        let position_embed = embedding(cfg.max_seq_len, cfg.n_embd, vb.pp("position_embed"))?;
        Ok(Self {
            token_embed,
            position_embed,
            max_seq_len: cfg.max_seq_len,
        })
    }

    /// Forward pass: sum token embeddings and position embeddings.
    ///
    /// # Arguments
    ///
    /// - `token_ids`: integer tensor of shape `[batch, seq_len]`; values in
    ///   `[0, vocab_size)`. Sequences longer than `max_seq_len` are an error.
    ///
    /// # Returns
    ///
    /// Float tensor of shape `[batch, seq_len, n_embd]`.
    pub fn forward(&self, token_ids: &Tensor) -> Result<Tensor> {
        let (_batch, seq_len) = token_ids.dims2()?;
        if seq_len > self.max_seq_len {
            return Err(crate::error::PocError::Config(format!(
                "seq_len {seq_len} exceeds max_seq_len {} — truncate the input before the forward pass",
                self.max_seq_len
            )));
        }

        // Token embedding lookup: [B, T] → [B, T, C]
        let tok_emb = self.token_embed.forward(token_ids)?;

        // Build position indices [0, 1, …, T-1] on the same device as input.
        let device: &Device = token_ids.device();
        let pos_ids = Tensor::arange(0u32, seq_len as u32, device)?.to_dtype(DType::U32)?;

        // Position embedding lookup: [T] → [T, C] → [1, T, C].
        let pos_emb = self.position_embed.forward(&pos_ids)?.unsqueeze(0)?;

        // Expand [1, T, C] → [B, T, C] before adding (candle requires matching shapes).
        let (batch, seq, n_embd) = tok_emb.dims3()?;
        let pos_emb = pos_emb.expand((batch, seq, n_embd))?;

        // Element-wise sum: [B, T, C] + [B, T, C] → [B, T, C].
        Ok((tok_emb + pos_emb)?)
    }

    /// Return a reference to the underlying token embedding weight tensor.
    ///
    /// Used by [`PocModel`](super::transformer::PocModel) to implement weight
    /// tying between the input embedding and the output LM head.
    pub fn token_weight(&self) -> &Tensor {
        self.token_embed.embeddings()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;

    fn make_vb(device: &Device) -> VarBuilder<'static> {
        let vm = VarMap::new();
        VarBuilder::from_varmap(&vm, DType::F32, device)
    }

    #[test]
    fn test_embedding_output_shape_nano() -> Result<()> {
        let cfg = ModelConfig::nano();
        let device = Device::Cpu;
        let vb = make_vb(&device);
        let emb = TokenPositionEmbedding::new(&cfg, vb)?;

        // [batch=2, seq=8] → [2, 8, 128]
        let ids = Tensor::zeros((2usize, 8usize), DType::U32, &device)?;
        let out = emb.forward(&ids)?;
        assert_eq!(out.dims(), &[2, 8, cfg.n_embd]);
        Ok(())
    }

    #[test]
    fn test_embedding_output_shape_small() -> Result<()> {
        let cfg = ModelConfig::small();
        let device = Device::Cpu;
        let vb = make_vb(&device);
        let emb = TokenPositionEmbedding::new(&cfg, vb)?;

        // [batch=1, seq=16] → [1, 16, 256]
        let ids = Tensor::zeros((1usize, 16usize), DType::U32, &device)?;
        let out = emb.forward(&ids)?;
        assert_eq!(out.dims(), &[1, 16, cfg.n_embd]);
        Ok(())
    }
}
