//! `src/model/ffn.rs` — SwiGLU feed-forward network.
#![allow(dead_code)]
//!
//! Implements ARCHITECTURE.md §5.5:
//!
//! ```text
//! ffn(x) = (silu(x @ W_gate) * (x @ W_up)) @ W_down
//! ```
//!
//! All three projections use **no bias** (`linear_no_bias`), matching the
//! LLaMA/aarambh-ai convention used throughout this project.
//!
//! # Parameter count (nano config)
//!
//! - `W_gate`: `[128, 512]` = 65 536 params
//! - `W_up`:   `[128, 512]` = 65 536 params
//! - `W_down`: `[512, 128]` = 65 536 params
//!
//! Total per block: 196 608 params × 4 blocks = 786 432 params from FFN alone.

use candle_core::Tensor;
use candle_nn::{linear_no_bias, ops::silu, Linear, Module, VarBuilder};

use crate::config::ModelConfig;
use crate::error::Result;

// ---------------------------------------------------------------------------
// SwiGluFfn
// ---------------------------------------------------------------------------

/// SwiGLU gated feed-forward network.
///
/// Uses three weight matrices (no bias) arranged as a gated linear unit:
///
/// ```text
/// gate_branch = silu(x @ W_gate)   // [B, T, ffn_dim]
/// up_branch   = x @ W_up           // [B, T, ffn_dim]
/// out         = (gate_branch * up_branch) @ W_down  // [B, T, n_embd]
/// ```
///
/// The gating mechanism (SiLU × linear) gives the model a smooth nonlinearity
/// without the parameter overhead of a separate gating network.
pub struct SwiGluFfn {
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,
}

impl SwiGluFfn {
    /// Construct the FFN from a [`VarBuilder`].
    ///
    /// Tensor names written into the checkpoint (when used inside a block at
    /// index `i`):
    /// - `blocks.{i}.ffn.w_gate.weight` — `[n_embd, ffn_dim]`
    /// - `blocks.{i}.ffn.w_up.weight`   — `[n_embd, ffn_dim]`
    /// - `blocks.{i}.ffn.w_down.weight` — `[ffn_dim, n_embd]`
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("ffn");
        let w_gate = linear_no_bias(cfg.n_embd, cfg.ffn_dim, vb.pp("w_gate"))?;
        let w_up = linear_no_bias(cfg.n_embd, cfg.ffn_dim, vb.pp("w_up"))?;
        let w_down = linear_no_bias(cfg.ffn_dim, cfg.n_embd, vb.pp("w_down"))?;
        Ok(Self {
            w_gate,
            w_up,
            w_down,
        })
    }

    /// Forward pass: apply the SwiGLU gate and project back to `n_embd`.
    ///
    /// # Arguments
    ///
    /// - `x`: float tensor of shape `[batch, seq_len, n_embd]`
    ///
    /// # Returns
    ///
    /// Float tensor of shape `[batch, seq_len, n_embd]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // gate branch: silu(x W_gate)
        let gate = silu(&self.w_gate.forward(x)?)?;
        // up branch: x W_up  (plain linear, no activation)
        let up = self.w_up.forward(x)?;
        // element-wise product, then project down
        let hidden = (gate * up)?;
        Ok(self.w_down.forward(&hidden)?)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    fn make_vb(device: &Device) -> VarBuilder<'static> {
        let vm = VarMap::new();
        VarBuilder::from_varmap(&vm, DType::F32, device)
    }

    #[test]
    fn test_ffn_output_shape_nano() -> Result<()> {
        let cfg = ModelConfig::nano();
        let device = Device::Cpu;
        let vb = make_vb(&device);
        let ffn = SwiGluFfn::new(&cfg, vb)?;

        let x = Tensor::zeros((2usize, 8usize, cfg.n_embd), DType::F32, &device)?;
        let out = ffn.forward(&x)?;
        // Output shape must be identical to input shape
        assert_eq!(out.dims(), &[2, 8, cfg.n_embd]);
        Ok(())
    }

    #[test]
    fn test_ffn_no_nan() -> Result<()> {
        use candle_core::Device;
        let cfg = ModelConfig::nano();
        let device = Device::Cpu;
        let vb = make_vb(&device);
        let ffn = SwiGluFfn::new(&cfg, vb)?;

        // Random-ish input (zeros are boring but safe)
        let x = Tensor::zeros((1usize, 4usize, cfg.n_embd), DType::F32, &device)?;
        let out = ffn.forward(&x)?;
        let vals = out.flatten_all()?.to_vec1::<f32>()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "FFN output contains NaN or Inf"
        );
        Ok(())
    }
}
