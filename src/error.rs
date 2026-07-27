use thiserror::Error;

#[allow(dead_code)]
#[derive(Error, Debug)]
pub enum PocError {
    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Candle error: {0}")]
    Candle(#[from] candle_core::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Tokenizer error: {0}")]
    Tokenizer(String),

    #[error("Checkpoint error: {0}")]
    Checkpoint(String),
}

#[allow(dead_code)]
pub type Result<T> = std::result::Result<T, PocError>;
