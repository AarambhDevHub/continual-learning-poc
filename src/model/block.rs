//! `src/model/block.rs` — single transformer decoder block.
#![allow(dead_code)]
//!
//! Implements ARCHITECTURE.md §5.6, the pre-norm + residual layout:
//!
//! ```text
//! x = x + attention(rmsnorm(x))
//! x = x + ffn(rmsnorm(x))
//! ```
//!
//! Both sublayers (attention and FFN) are applied with the same pattern:
//! normalise the input first (pre-norm), apply the sublayer, then add the
//! original input back (residual connection).
//!
//! RMSNorm (ARCHITECTURE.md §5.3): `x / rms(x) * weight`, no bias, no
//! mean-subtraction. `candle_nn::rms_norm` provides this directly.

use candle_core::Module;
use candle_core::Tensor;
use candle_nn::{rms_norm, RmsNorm, VarBuilder};

use crate::config::ModelConfig;
use crate::error::Result;
use crate::model::attention::CausalSelfAttention;
use crate::model::ffn::SwiGluFfn;

// ---------------------------------------------------------------------------
// TransformerBlock
// ---------------------------------------------------------------------------

/// One decoder block: pre-norm RMSNorm → attention → residual,
/// then pre-norm RMSNorm → SwiGLU FFN → residual.
///
/// Holds four sub-modules:
/// - `norm1`: RMSNorm applied before the attention sublayer
/// - `attn`:  [`CausalSelfAttention`]
/// - `norm2`: RMSNorm applied before the FFN sublayer
/// - `ffn`:   [`SwiGluFfn`]
pub struct TransformerBlock {
    norm1: RmsNorm,
    attn: CausalSelfAttention,
    norm2: RmsNorm,
    ffn: SwiGluFfn,
}

impl TransformerBlock {
    /// Construct a single transformer block from a [`VarBuilder`].
    ///
    /// Tensor names written into the checkpoint (block index `i`):
    /// - `blocks.{i}.norm1.weight` — `[n_embd]`
    /// - `blocks.{i}.attn.wq/wk/wv/wo.weight`
    /// - `blocks.{i}.norm2.weight` — `[n_embd]`
    /// - `blocks.{i}.ffn.w_gate/w_up/w_down.weight`
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let norm1 = rms_norm(cfg.n_embd, cfg.norm_eps, vb.pp("norm1"))?;
        let attn = CausalSelfAttention::new(cfg, vb.clone())?;
        let norm2 = rms_norm(cfg.n_embd, cfg.norm_eps, vb.pp("norm2"))?;
        let ffn = SwiGluFfn::new(cfg, vb.clone())?;
        Ok(Self {
            norm1,
            attn,
            norm2,
            ffn,
        })
    }

    /// Forward pass: pre-norm + residual for both attention and FFN.
    ///
    /// # Arguments
    ///
    /// - `x`: float tensor of shape `[batch, seq_len, n_embd]`
    ///
    /// # Returns
    ///
    /// Float tensor of the same shape `[batch, seq_len, n_embd]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Attention sublayer: pre-norm → attn → residual
        let attn_out = self.attn.forward(&self.norm1.forward(x)?)?;
        let x = (x + attn_out)?;

        // FFN sublayer: pre-norm → ffn → residual
        let ffn_out = self.ffn.forward(&self.norm2.forward(&x)?)?;
        Ok((x + ffn_out)?)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::VarMap;

    fn make_vb(device: &Device) -> VarBuilder<'static> {
        let vm = VarMap::new();
        VarBuilder::from_varmap(&vm, DType::F32, device)
    }

    #[test]
    fn test_block_output_shape_nano() -> Result<()> {
        let cfg = ModelConfig::nano();
        let device = Device::Cpu;
        let vb = make_vb(&device);
        let block = TransformerBlock::new(&cfg, vb)?;

        let x = Tensor::zeros((2usize, 8usize, cfg.n_embd), DType::F32, &device)?;
        let out = block.forward(&x)?;
        // Shape must be preserved — transformer blocks don't change dimensions
        assert_eq!(out.dims(), &[2, 8, cfg.n_embd]);
        Ok(())
    }

    #[test]
    fn test_block_output_shape_small() -> Result<()> {
        let cfg = ModelConfig::small();
        let device = Device::Cpu;
        let vb = make_vb(&device);
        let block = TransformerBlock::new(&cfg, vb)?;

        let x = Tensor::zeros((1usize, 16usize, cfg.n_embd), DType::F32, &device)?;
        let out = block.forward(&x)?;
        assert_eq!(out.dims(), &[1, 16, cfg.n_embd]);
        Ok(())
    }

    #[test]
    fn test_block_no_nan_nano() -> Result<()> {
        let cfg = ModelConfig::nano();
        let device = Device::Cpu;
        let vb = make_vb(&device);
        let block = TransformerBlock::new(&cfg, vb)?;

        let x = Tensor::zeros((1usize, 4usize, cfg.n_embd), DType::F32, &device)?;
        let out = block.forward(&x)?;
        let vals = out.flatten_all()?.to_vec1::<f32>()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "Block output contains NaN or Inf"
        );
        Ok(())
    }
}
