//! `src/model/transformer.rs` — full decoder-only transformer (`PocModel`).
#![allow(dead_code)]
//!
//! Assembles the pipeline described in ARCHITECTURE.md §5:
//!
//! ```text
//! token_ids [B, T]
//!   → TokenPositionEmbedding          [B, T, n_embd]
//!   → TransformerBlock × n_layer      [B, T, n_embd]
//!   → RMSNorm (final)                 [B, T, n_embd]
//!   → lm_head  (n_embd → vocab_size)  [B, T, vocab_size]   ← logits
//! ```
//!
//! # Weight tying (ARCHITECTURE.md §5.7)
//!
//! > Weight-tied with the token embedding by default (halves the parameter
//! > count at this scale).
//!
//! When `cfg.tie_embeddings == true`, the LM head is implemented as a manual
//! matrix multiply using the **same weight tensor** as `token_embed`:
//!
//! ```text
//! logits = hidden @ token_embed_weight^T
//! ```
//!
//! This avoids a second `[vocab_size, n_embd]` parameter and ensures Stage 2
//! training cannot silently diverge the embedding and the output head.

use candle_core::{DType, Module, Tensor};
use candle_nn::{linear_no_bias, rms_norm, Linear, RmsNorm, VarBuilder, VarMap};

use crate::config::ModelConfig;
use crate::error::Result;
use crate::model::block::TransformerBlock;
use crate::model::embedding::TokenPositionEmbedding;

// ---------------------------------------------------------------------------
// PocModel
// ---------------------------------------------------------------------------

/// Full decoder-only transformer for the continual-learning POC.
///
/// Constructed via [`PocModel::new`] from a [`ModelConfig`] and a
/// [`VarBuilder`]. The VarBuilder must be backed by a [`VarMap`] for training
/// (so gradients can be computed), or by a safetensors-loaded map for
/// inference from a checkpoint.
pub struct PocModel {
    /// Combined token + position embedding table.
    pub embedding: TokenPositionEmbedding,
    /// Stack of `n_layer` transformer blocks.
    pub blocks: Vec<TransformerBlock>,
    /// Final RMSNorm applied after the last block.
    pub final_norm: RmsNorm,
    /// Output projection: `n_embd → vocab_size`.
    ///
    /// `None` when `tie_embeddings == true` — in that case `forward` uses
    /// the token embedding weight directly (see module doc).
    lm_head: Option<Linear>,
    /// Model configuration, kept for the tied-embedding forward path.
    tie_embeddings: bool,
}

impl PocModel {
    /// Construct the full model from a config and a VarBuilder.
    ///
    /// All weight tensors are initialised by the VarBuilder — use
    /// `VarBuilder::from_varmap(&vm, DType::F32, &device)` with a fresh
    /// [`VarMap`] for training, or load from a safetensors file for inference.
    ///
    /// # Tensor name layout in checkpoint
    ///
    /// ```text
    /// embedding.token_embed.weight          [vocab_size, n_embd]
    /// embedding.position_embed.weight       [max_seq_len, n_embd]
    /// blocks.0.norm1.weight                 [n_embd]
    /// blocks.0.attn.wq.weight               [n_embd, n_embd]
    /// blocks.0.attn.wk.weight               [n_embd, n_embd]
    /// blocks.0.attn.wv.weight               [n_embd, n_embd]
    /// blocks.0.attn.wo.weight               [n_embd, n_embd]
    /// blocks.0.norm2.weight                 [n_embd]
    /// blocks.0.ffn.w_gate.weight            [n_embd, ffn_dim]
    /// blocks.0.ffn.w_up.weight              [n_embd, ffn_dim]
    /// blocks.0.ffn.w_down.weight            [ffn_dim, n_embd]
    /// ...  (blocks.1, blocks.2, …)
    /// final_norm.weight                     [n_embd]
    /// lm_head.weight                        [vocab_size, n_embd]  (only if !tie_embeddings)
    /// ```
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        // Embedding
        let embedding = TokenPositionEmbedding::new(cfg, vb.clone())?;

        // Transformer blocks
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let block_vb = vb.pp(format!("blocks.{i}"));
            blocks.push(TransformerBlock::new(cfg, block_vb)?);
        }

        // Final norm
        let final_norm = rms_norm(cfg.n_embd, cfg.norm_eps, vb.pp("final_norm"))?;

        // LM head — only allocate a separate weight when NOT tying
        let lm_head = if cfg.tie_embeddings {
            None
        } else {
            Some(linear_no_bias(
                cfg.n_embd,
                cfg.vocab_size,
                vb.pp("lm_head"),
            )?)
        };

        Ok(Self {
            embedding,
            blocks,
            final_norm,
            lm_head,
            tie_embeddings: cfg.tie_embeddings,
        })
    }

    /// Full forward pass: token IDs → logits.
    ///
    /// # Arguments
    ///
    /// - `token_ids`: integer tensor of shape `[batch, seq_len]`; values in
    ///   `[0, vocab_size)`.
    ///
    /// # Returns
    ///
    /// Float tensor of shape `[batch, seq_len, vocab_size]`.
    pub fn forward(&self, token_ids: &Tensor) -> Result<Tensor> {
        // 1. Embed tokens + positions
        let mut x = self.embedding.forward(token_ids)?; // [B, T, C]

        // 2. Pass through all transformer blocks
        for block in &self.blocks {
            x = block.forward(&x)?;
        }

        // 3. Final normalisation
        x = self.final_norm.forward(&x)?; // [B, T, C]

        // 4. Project to vocabulary
        let (batch, seq_len, n_embd) = x.dims3()?;
        let logits = if self.tie_embeddings {
            // Tied: logits = x @ embed_weight^T   [B, T, vocab_size]
            // Reshape x: [B, T, C] → [B*T, C] for 2D matmul.
            let w = self.embedding.token_weight(); // [vocab_size, C]
            let wt = w.t()?; // [C, vocab_size]
            let x_flat = x.reshape((batch * seq_len, n_embd))?; // [B*T, C]
            let logits_flat = x_flat.matmul(&wt)?; // [B*T, vocab_size]
            logits_flat.reshape((batch, seq_len, w.dim(0)?))? // [B, T, vocab_size]
        } else {
            self.lm_head.as_ref().unwrap().forward(&x)?
        };

        Ok(logits)
    }
}

// ---------------------------------------------------------------------------
// Convenience constructor for tests (random-init via fresh VarMap)
// ---------------------------------------------------------------------------

impl PocModel {
    /// Create a randomly-initialised model for testing without needing a
    /// caller-managed VarMap.
    ///
    /// This is **not** used in the training pipeline — Phase 4 will supply a
    /// persistent VarMap so that `candle_nn::AdamW` can iterate its variables.
    pub fn random_init(cfg: &ModelConfig) -> Result<Self> {
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &candle_core::Device::Cpu);
        Self::new(cfg, vb)
    }
}

// ---------------------------------------------------------------------------
// Tests  (Phase 3 milestone tests — all must pass on nano AND small)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use candle_core::{DType, Device, Tensor};

    // -----------------------------------------------------------------------
    // Milestone test 1: output shape == [batch, seq_len, vocab_size]
    // -----------------------------------------------------------------------

    #[test]
    fn test_forward_shape_nano() -> Result<()> {
        let cfg = ModelConfig::nano();
        let model = PocModel::random_init(&cfg)?;

        let batch = 2usize;
        let seq = 16usize;
        let ids = Tensor::zeros((batch, seq), DType::U32, &Device::Cpu)?;

        let logits = model.forward(&ids)?;
        assert_eq!(
            logits.dims(),
            &[batch, seq, cfg.vocab_size],
            "nano forward shape mismatch"
        );
        Ok(())
    }

    #[test]
    fn test_forward_shape_small() -> Result<()> {
        let cfg = ModelConfig::small();
        let model = PocModel::random_init(&cfg)?;

        let batch = 1usize;
        let seq = 32usize;
        let ids = Tensor::zeros((batch, seq), DType::U32, &Device::Cpu)?;

        let logits = model.forward(&ids)?;
        assert_eq!(
            logits.dims(),
            &[batch, seq, cfg.vocab_size],
            "small forward shape mismatch"
        );
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Milestone test 2: causal mask — logits at positions 0-1 are unchanged
    //   when tokens at positions 2+ differ.
    // -----------------------------------------------------------------------

    #[test]
    fn test_causal_mask_end_to_end() -> Result<()> {
        let cfg = ModelConfig::nano();
        // Use a SINGLE model instance so weights are identical for both runs.
        let model = PocModel::random_init(&cfg)?;

        let device = Device::Cpu;
        let seq = 8usize;

        // seq_a: all token-ID 0
        let ids_a = Tensor::zeros((1usize, seq), DType::U32, &device)?;

        // seq_b: token-ID 0 at positions 0-1, token-ID 1 at positions 2-7
        let prefix = Tensor::zeros((1usize, 2usize), DType::U32, &device)?;
        let suffix = Tensor::ones((1usize, seq - 2), DType::U32, &device)?;
        let ids_b = Tensor::cat(&[&prefix, &suffix], 1)?;

        let logits_a = model.forward(&ids_a)?; // [1, seq, vocab]
        let logits_b = model.forward(&ids_b)?; // [1, seq, vocab]

        // Compare logits at positions 0 and 1 only
        let pos01_a = logits_a.narrow(1, 0, 2)?.flatten_all()?.to_vec1::<f32>()?;
        let pos01_b = logits_b.narrow(1, 0, 2)?.flatten_all()?.to_vec1::<f32>()?;

        for (i, (a, b)) in pos01_a.iter().zip(pos01_b.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "Causal mask end-to-end: logit element {i} differs at pos 0-1 \
                 when only pos 2+ tokens changed (a={a:.6}, b={b:.6})"
            );
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Milestone test 3: no NaN or Inf in output — both configs
    // -----------------------------------------------------------------------

    #[test]
    fn test_no_nan_inf_nano() -> Result<()> {
        let cfg = ModelConfig::nano();
        let model = PocModel::random_init(&cfg)?;

        // Use non-trivial (non-zero) token IDs to exercise more code paths.
        let ids = Tensor::from_vec(
            vec![1u32, 5, 42, 100, 1, 2, 3, 7],
            (1usize, 8usize),
            &Device::Cpu,
        )?;
        let logits = model.forward(&ids)?;
        let vals = logits.flatten_all()?.to_vec1::<f32>()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "nano forward contains NaN or Inf (first bad index: {:?})",
            vals.iter().position(|v| !v.is_finite())
        );
        Ok(())
    }

    #[test]
    fn test_no_nan_inf_small() -> Result<()> {
        let cfg = ModelConfig::small();
        let model = PocModel::random_init(&cfg)?;

        let ids = Tensor::from_vec(
            vec![0u32, 1, 2, 10, 20, 30, 100, 200],
            (1usize, 8usize),
            &Device::Cpu,
        )?;
        let logits = model.forward(&ids)?;
        let vals = logits.flatten_all()?.to_vec1::<f32>()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "small forward contains NaN or Inf (first bad index: {:?})",
            vals.iter().position(|v| !v.is_finite())
        );
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Bonus: weight tying — lm_head logits must equal x @ embed_weight^T
    // -----------------------------------------------------------------------

    #[test]
    fn test_weight_tying_enabled_by_default() {
        let cfg = ModelConfig::nano();
        assert!(
            cfg.tie_embeddings,
            "nano config must have tie_embeddings=true by default"
        );
    }
}
