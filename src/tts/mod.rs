//! TTS engines: Microsoft Edge-TTS (default, zero API key), Alibaba Cloud DashScope CosyVoice, and offline mock.

pub mod aliyun;
pub mod edge;

use std::sync::Arc;

use async_trait::async_trait;
use thiserror::Error;

use crate::config::TTSConfig;

pub use aliyun::AliyunDashScopeTTSEngine;
pub use edge::EdgeTTSEngine;

#[derive(Debug, Error)]
pub enum TTSError {
    #[error("{0}")]
    Failed(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    Mp3,
    Wav,
    Pcm,
}

#[derive(Debug, Clone)]
pub struct TTSAudio {
    pub data: Vec<u8>,
    pub format: AudioFormat,
    pub sample_rate: u32,
    pub channels: u16,
}

#[derive(Debug, Clone, Default)]
pub struct TTSOptions {
    pub voice: Option<String>,
    pub rate: Option<String>,
    pub pitch: Option<String>,
    pub volume: Option<String>,
}

#[async_trait]
pub trait TTSEngine: Send + Sync {
    fn name(&self) -> &str;
    async fn synthesize(&self, text: &str) -> Result<TTSAudio, TTSError>;
    async fn synthesize_with_options(
        &self,
        text: &str,
        _options: &TTSOptions,
    ) -> Result<TTSAudio, TTSError> {
        self.synthesize(text).await
    }
}

/// Offline fallback / unit-test engine that generates a short soft chime PCM16.
pub struct MockToneTTSEngine;

#[async_trait]
impl TTSEngine for MockToneTTSEngine {
    fn name(&self) -> &str {
        "mock"
    }

    async fn synthesize(&self, _text: &str) -> Result<TTSAudio, TTSError> {
        let sample_rate = 24000u32;
        let n = (sample_rate as f64 * 0.25) as usize;
        let mut pcm = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (0.15 * 32767.0 * (2.0 * std::f64::consts::PI * 660.0 * i as f64 / sample_rate as f64).sin())
                as i16;
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        Ok(TTSAudio {
            data: pcm,
            format: AudioFormat::Pcm,
            sample_rate,
            channels: 1,
        })
    }
}

pub fn build_tts_engine(config: TTSConfig) -> Result<Arc<dyn TTSEngine>, TTSError> {
    match config.provider.trim().to_ascii_lowercase().as_str() {
        "edge" => Ok(Arc::new(EdgeTTSEngine::new(config))),
        "aliyun" | "dashscope" | "cosyvoice" => Ok(Arc::new(AliyunDashScopeTTSEngine::new(config))),
        "mock" | "tone" => Ok(Arc::new(MockToneTTSEngine)),
        other => Err(TTSError::Failed(format!("不支持的 TTS 提供方: {other:?}"))),
    }
}
