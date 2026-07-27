use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::error::Result;

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub norm_eps: f64,
    pub tie_embeddings: bool,
}

#[allow(dead_code)]
impl ModelConfig {
    pub fn nano() -> Self {
        Self {
            n_layer: 4,
            n_embd: 128,
            n_head: 4,
            ffn_dim: 512,
            vocab_size: 2000,
            max_seq_len: 64,
            norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    pub fn small() -> Self {
        Self {
            n_layer: 6,
            n_embd: 256,
            n_head: 8,
            ffn_dim: 1024,
            vocab_size: 4000,
            max_seq_len: 128,
            norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    pub fn from_json(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&content)?)
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let content = serde_json::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainConfig {
    pub lr: f64,
    pub batch_size: usize,
    pub max_steps: usize,
    pub warmup_steps: usize,
    pub eval_steps: usize,
    pub checkpoint_dir: String,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            lr: 3e-3,
            batch_size: 8,
            max_steps: 2000,
            warmup_steps: 100,
            eval_steps: 200,
            checkpoint_dir: "checkpoints/stage1".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nano_values() {
        let cfg = ModelConfig::nano();
        assert_eq!(cfg.n_layer, 4);
        assert_eq!(cfg.n_embd, 128);
        assert_eq!(cfg.n_head, 4);
        assert_eq!(cfg.ffn_dim, 512);
        assert_eq!(cfg.vocab_size, 2000);
        assert_eq!(cfg.max_seq_len, 64);
        assert_eq!(cfg.norm_eps, 1e-5);
        assert!(cfg.tie_embeddings);
    }

    #[test]
    fn test_small_values() {
        let cfg = ModelConfig::small();
        assert_eq!(cfg.n_layer, 6);
        assert_eq!(cfg.n_embd, 256);
        assert_eq!(cfg.n_head, 8);
        assert_eq!(cfg.ffn_dim, 1024);
        assert_eq!(cfg.vocab_size, 4000);
        assert_eq!(cfg.max_seq_len, 128);
        assert_eq!(cfg.norm_eps, 1e-5);
        assert!(cfg.tie_embeddings);
    }

    #[test]
    fn test_round_trip_json() -> Result<()> {
        let dir = std::env::temp_dir().join("continual_learning_test_roundtrip");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.json");
        let original = ModelConfig::nano();
        original.save_json(&path)?;
        let loaded = ModelConfig::from_json(&path)?;
        assert_eq!(original, loaded);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
