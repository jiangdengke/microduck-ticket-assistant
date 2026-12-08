//! Abstract ASR engine interface, keyword matcher, and builder.

pub mod aliyun;

use std::sync::{Arc, LazyLock};

use async_trait::async_trait;
use regex::Regex;
use thiserror::Error;

use crate::config::ASRConfig;

pub use aliyun::AliyunOmniASREngine;

#[derive(Debug, Error)]
pub enum ASRError {
    #[error("{0}")]
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct ASRResult {
    pub text: String,
    pub provider: String,
    pub latency_ms: u64,
}

/// Return the first matching keyword (case/whitespace/punctuation tolerant), or `None`.
pub fn match_keywords<'a>(transcript: &str, keywords: &'a [String]) -> Option<&'a str> {
    static RE_STRIP: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"[\s，。！？,.!?;；：:、"'‘’“”]+"#).unwrap());
    static RE_WS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());

    if transcript.is_empty() || keywords.is_empty() {
        return None;
    }
    let normalized = RE_STRIP.replace_all(transcript, "").to_lowercase();
    if normalized.is_empty() {
        return None;
    }
    for kw in keywords {
        let token = RE_WS.replace_all(kw, "").to_lowercase();
        if !token.is_empty() && normalized.contains(&token) {
            return Some(kw.as_str());
        }
    }
    None
}

#[async_trait]
pub trait ASREngine: Send + Sync {
    fn name(&self) -> &str;
    async fn transcribe(&self, wav_bytes: &[u8]) -> Result<ASRResult, ASRError>;
}

pub fn build_asr_engine(config: ASRConfig) -> Result<Option<Arc<dyn ASREngine>>, ASRError> {
    match config.provider.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" | "" => Ok(None),
        "auto" | "aliyun" | "aliyun_omni" => {
            if !config.api_key.is_empty() {
                Ok(Some(Arc::new(AliyunOmniASREngine::new(config))))
            } else {
                Ok(None)
            }
        }
        other => Err(ASRError::Failed(format!("不支持的 ASR 提供方: {other:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_keyword_matching() {
        let kws: Vec<String> = ["机票", "登机牌", "boarding pass"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(match_keywords("帮我看一下这张机票。", &kws), Some("机票"));
        assert_eq!(
            match_keywords("Check my Boarding Pass!", &kws),
            Some("boarding pass")
        );
        assert_eq!(match_keywords("今天中午吃什么呢？", &kws), None);
    }
}
