//! `src/model/attention.rs` — causal multi-head self-attention.
#![allow(dead_code)]
//!
//! Implements ARCHITECTURE.md §5.4:
//!
//! ```text
//! Q, K, V = x @ Wq, x @ Wk, x @ Wv     (n_head heads, head_dim = n_embd / n_head)
//! scores  = (Q @ K^T) / sqrt(head_dim) + causal_mask
//! attn    = softmax(scores) @ V
//! out     = attn @ Wo
//! ```
//!
//! No GQA — every head has its own distinct K and V, keeping the weight layout
//! simple and the forgetting-measurement clean (every weight tensor maps 1:1 to
//! a Stage 1 vs Stage 2 contribution).
//!
//! # Causal mask
//!
//! Built lazily in `forward` from `token_ids.device()` so it automatically lives
//! on the same device as the activations. The mask is an additive mask (−∞ for
//! positions that should be blocked) applied **before** softmax, so attended
//! positions score near 1.0 and blocked positions score near 0.0.

use candle_core::{DType, Device, Tensor};
use candle_nn::{linear_no_bias, ops::softmax, Linear, Module, VarBuilder};

use crate::config::ModelConfig;
use crate::error::Result;

// ---------------------------------------------------------------------------
// CausalSelfAttention
// ---------------------------------------------------------------------------

/// Standard multi-head self-attention with a causal (autoregressive) mask.
///
/// All four projection matrices (`Wq`, `Wk`, `Wv`, `Wo`) use **no bias**,
/// following the LLaMA/aarambh-ai convention. The causal mask is constructed
/// inside `forward` so it is always on the correct device.
pub struct CausalSelfAttention {
    wq: Linear, // [n_embd, n_embd]
    wk: Linear, // [n_embd, n_embd]
    wv: Linear, // [n_embd, n_embd]
    wo: Linear, // [n_embd, n_embd]
    n_head: usize,
    head_dim: usize,
}

impl CausalSelfAttention {
    /// Construct attention from a [`VarBuilder`].
    ///
    /// Tensor names written into the checkpoint (block index `i`):
    /// - `blocks.{i}.attn.wq.weight` — `[n_embd, n_embd]`
    /// - `blocks.{i}.attn.wk.weight` — `[n_embd, n_embd]`
    /// - `blocks.{i}.attn.wv.weight` — `[n_embd, n_embd]`
    /// - `blocks.{i}.attn.wo.weight` — `[n_embd, n_embd]`
    ///
    /// # Panics
    ///
    /// Panics if `n_embd % n_head != 0`.
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        assert_eq!(
            cfg.n_embd % cfg.n_head,
            0,
            "n_embd ({}) must be divisible by n_head ({})",
            cfg.n_embd,
            cfg.n_head
        );
        let vb = vb.pp("attn");
        let wq = linear_no_bias(cfg.n_embd, cfg.n_embd, vb.pp("wq"))?;
        let wk = linear_no_bias(cfg.n_embd, cfg.n_embd, vb.pp("wk"))?;
        let wv = linear_no_bias(cfg.n_embd, cfg.n_embd, vb.pp("wv"))?;
        let wo = linear_no_bias(cfg.n_embd, cfg.n_embd, vb.pp("wo"))?;
        Ok(Self {
            wq,
            wk,
            wv,
            wo,
            n_head: cfg.n_head,
            head_dim: cfg.n_embd / cfg.n_head,
        })
    }

    /// Forward pass: multi-head attention with causal mask.
    ///
    /// # Arguments
    ///
    /// - `x`: float tensor of shape `[batch, seq_len, n_embd]`
    ///
    /// # Returns
    ///
    /// Float tensor of shape `[batch, seq_len, n_embd]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, seq_len, _n_embd) = x.dims3()?;
        let device: &Device = x.device();

        // ----------------------------------------------------------------
        // 1. Project x → Q, K, V  [B, T, n_embd]
        // ----------------------------------------------------------------
        let q = self.wq.forward(x)?; // [B, T, C]
        let k = self.wk.forward(x)?; // [B, T, C]
        let v = self.wv.forward(x)?; // [B, T, C]

        // ----------------------------------------------------------------
        // 2. Split heads: [B, T, C] → [B, n_head, T, head_dim]
        // ----------------------------------------------------------------
        let q = q
            .reshape((batch, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)? // [B, n_head, T, head_dim]
            .contiguous()?;
        let k = k
            .reshape((batch, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((batch, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // ----------------------------------------------------------------
        // 3. Scaled dot-product scores  [B, n_head, T, T]
        // ----------------------------------------------------------------
        let scale = (self.head_dim as f64).sqrt();
        // k transposed: [B, n_head, head_dim, T]
        let k_t = k.transpose(2, 3)?;
        let scores = (q.matmul(&k_t)? / scale)?; // [B, n_head, T, T]

        // ----------------------------------------------------------------
        // 4. Causal mask: add -inf to upper triangle (future positions).
        //    Build [1, 1, T, T] mask, then expand to [B, n_head, T, T].
        // ----------------------------------------------------------------
        let mask = causal_mask(seq_len, device)?; // [1, 1, T, T]
                                                  // Expand to match scores shape exactly before adding.
        let mask = mask.expand((batch, self.n_head, seq_len, seq_len))?;
        let scores = (scores + mask)?; // [B, n_head, T, T]

        // ----------------------------------------------------------------
        // 5. Softmax + weighted sum of values
        // ----------------------------------------------------------------
        let attn_weights = softmax(&scores, 3)?; // softmax over last dim (keys)
        let attn_out = attn_weights.matmul(&v)?; // [B, n_head, T, head_dim]

        // ----------------------------------------------------------------
        // 6. Merge heads: [B, n_head, T, head_dim] → [B, T, n_embd]
        // ----------------------------------------------------------------
        let out = attn_out
            .transpose(1, 2)? // [B, T, n_head, head_dim]
            .contiguous()?
            .reshape((batch, seq_len, self.n_head * self.head_dim))?;

        // ----------------------------------------------------------------
        // 7. Output projection
        // ----------------------------------------------------------------
        Ok(self.wo.forward(&out)?)
    }
}

// ---------------------------------------------------------------------------
// Causal mask helper
// ---------------------------------------------------------------------------

/// Build an additive causal mask of shape `[1, 1, T, T]`.
///
/// - Positions on or below the diagonal → `0.0` (these attend normally)
/// - Positions above the diagonal → `f32::NEG_INFINITY` (masked out)
///
/// Broadcasting over the batch and head dimensions happens automatically
/// in `forward`.
fn causal_mask(seq_len: usize, device: &Device) -> Result<Tensor> {
    // Build a [T, T] matrix where entry (i, j) is:
    //   0.0  if j <= i  (current or past position — allowed)
    //  -inf  if j >  i  (future position — masked)
    let mask_data: Vec<f32> = (0..seq_len)
        .flat_map(|row| {
            (0..seq_len).map(move |col| {
                if col <= row {
                    0.0_f32
                } else {
                    f32::NEG_INFINITY
                }
            })
        })
        .collect();

    let mask = Tensor::from_vec(mask_data, (seq_len, seq_len), device)?.to_dtype(DType::F32)?;

    // Reshape to [1, 1, T, T] so it broadcasts over [B, n_head, T, T]
    Ok(mask.unsqueeze(0)?.unsqueeze(0)?)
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
    fn test_attention_output_shape_nano() -> Result<()> {
        let cfg = ModelConfig::nano();
        let device = Device::Cpu;
        let vb = make_vb(&device);
        let attn = CausalSelfAttention::new(&cfg, vb)?;

        let x = Tensor::zeros((2usize, 8usize, cfg.n_embd), DType::F32, &device)?;
        let out = attn.forward(&x)?;
        assert_eq!(out.dims(), &[2, 8, cfg.n_embd]);
        Ok(())
    }

    /// Causal mask correctness: logits at positions 0 and 1 must not change
    /// when we replace tokens at positions 2+ with different values.
    ///
    /// This test uses attention in isolation (wrapped in a trivial identity
    /// embedding) to isolate the mask behaviour from the rest of the model.
    #[test]
    fn test_causal_mask_isolation() -> Result<()> {
        let cfg = ModelConfig::nano();
        let device = Device::Cpu;
        // Use the SAME VarMap for both runs so weights are identical.
        let vm = VarMap::new();
        let vb_a = VarBuilder::from_varmap(&vm, DType::F32, &device);
        let attn = CausalSelfAttention::new(&cfg, vb_a)?;

        let t = 6usize;
        let c = cfg.n_embd;

        // seq_a: all-zero input
        let seq_a = Tensor::zeros((1usize, t, c), DType::F32, &device)?;
        // seq_b: same as seq_a at positions 0-1, different (ones) at 2+
        let prefix = Tensor::zeros((1usize, 2usize, c), DType::F32, &device)?;
        let suffix = Tensor::ones((1usize, t - 2, c), DType::F32, &device)?;
        let seq_b = Tensor::cat(&[&prefix, &suffix], 1)?;

        let out_a = attn.forward(&seq_a)?; // [1, t, C]
        let out_b = attn.forward(&seq_b)?; // [1, t, C]

        // Slice positions 0 and 1 from each output
        let pos01_a = out_a.narrow(1, 0, 2)?; // [1, 2, C]
        let pos01_b = out_b.narrow(1, 0, 2)?; // [1, 2, C]

        let a_vals = pos01_a.flatten_all()?.to_vec1::<f32>()?;
        let b_vals = pos01_b.flatten_all()?.to_vec1::<f32>()?;

        for (a, b) in a_vals.iter().zip(b_vals.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "Causal mask violated: pos 0-1 output differs when pos 2+ input changes \
                 (a={a}, b={b})"
            );
        }
        Ok(())
    }

    #[test]
    fn test_attention_no_nan_nano() -> Result<()> {
        let cfg = ModelConfig::nano();
        let device = Device::Cpu;
        let vb = make_vb(&device);
        let attn = CausalSelfAttention::new(&cfg, vb)?;

        let x = Tensor::zeros((1usize, 4usize, cfg.n_embd), DType::F32, &device)?;
        let out = attn.forward(&x)?;
        let vals = out.flatten_all()?.to_vec1::<f32>()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "Attention output contains NaN or Inf"
        );
        Ok(())
    }
}
