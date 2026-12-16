//! Alibaba Cloud Bailian fast audio transcription via `qwen3-omni-flash` SSE.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Value, json};
use tracing::debug;

use crate::config::ASRConfig;

use super::{ASREngine, ASRError, ASRResult};

#[async_trait]
pub trait SsePoster: Send + Sync {
    async fn post_sse(
        &self,
        url: &str,
        headers: &[(String, String)],
        payload: &Value,
        timeout: Duration,
    ) -> Result<String, ASRError>;
}

struct ReqwestSsePoster {
    client: reqwest::Client,
}

impl ReqwestSsePoster {
    fn new() -> Self {
        Self {
            client: reqwest::Client::new(),
        }
    }
}

#[async_trait]
impl SsePoster for ReqwestSsePoster {
    async fn post_sse(
        &self,
        url: &str,
        headers: &[(String, String)],
        payload: &Value,
        timeout: Duration,
    ) -> Result<String, ASRError> {
        let mut req = self.client.post(url).timeout(timeout).json(payload);
        for (k, v) in headers {
            if k.eq_ignore_ascii_case("content-type") {
                continue;
            }
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ASRError::Failed(format!("无法连接百炼语音识别接口: {e}")))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let detail: String = text.trim().chars().take(200).collect();
            return Err(ASRError::Failed(format!(
                "百炼语音识别请求失败 (HTTP {}): {}",
                status.as_u16(),
                detail
            )));
        }
        Ok(text)
    }
}

/// Extract concatenated assistant delta text from an OpenAI-compatible SSE stream (or plain JSON).
pub fn parse_sse_text(raw: &str) -> String {
    let stripped = raw.trim();
    if stripped.starts_with('{') {
        if let Ok(data) = serde_json::from_str::<Value>(stripped) {
            return data
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .trim()
                .to_owned();
        }
        return String::new();
    }

    let mut parts = String::new();
    for line in raw.lines() {
        let line = line.trim();
        let Some(data_str) = line.strip_prefix("data:") else {
            continue;
        };
        let data_str = data_str.trim();
        if data_str.is_empty() || data_str == "[DONE]" {
            continue;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(data_str) else {
            continue;
        };
        if let Some(content) = chunk
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(|c| c.as_str())
        {
            parts.push_str(content);
        }
    }
    parts.trim().to_owned()
}

pub struct AliyunOmniASREngine {
    config: ASRConfig,
    poster: Arc<dyn SsePoster>,
}

impl AliyunOmniASREngine {
    pub fn new(config: ASRConfig) -> Self {
        Self {
            config,
            poster: Arc::new(ReqwestSsePoster::new()),
        }
    }

    pub fn with_poster(config: ASRConfig, poster: Arc<dyn SsePoster>) -> Self {
        Self { config, poster }
    }
}

#[async_trait]
impl ASREngine for AliyunOmniASREngine {
    fn name(&self) -> &str {
        "aliyun_omni"
    }

    async fn transcribe(&self, wav_bytes: &[u8]) -> Result<ASRResult, ASRError> {
        let provider = format!("aliyun_asr:{}", self.config.model);
        if wav_bytes.is_empty() {
            return Ok(ASRResult {
                text: String::new(),
                provider,
                latency_ms: 0,
            });
        }
        if self.config.api_key.is_empty() {
            return Err(ASRError::Failed(
                "未配置 DASHSCOPE_API_KEY，无法调用阿里云语音识别".into(),
            ));
        }

        let t0 = Instant::now();
        let b64 = BASE64.encode(wav_bytes);
        let payload = json!({
            "model": self.config.model,
            "modalities": ["text"],
            "stream": true,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": format!("data:audio/wav;base64,{b64}"),
                                "format": "wav"
                            }
                        },
                        {
                            "type": "text",
                            "text": "请准确转写这段音频中的人类说话内容（包括轻声、远距离或带轻微背景噪音的中文/英文人声），直接输出逐字文本，不要回答、不要解释；仅当整段音频完全没有任何人声（只有纯环境噪音、脚步声或机械声）时输出空字符串。"
                        }
                    ]
                }
            ]
        });
        let headers = vec![
            (
                "Authorization".into(),
                format!("Bearer {}", self.config.api_key.trim()),
            ),
            ("Content-Type".into(), "application/json".into()),
        ];

        let raw = self
            .poster
            .post_sse(
                &self.config.endpoint,
                &headers,
                &payload,
                Duration::from_secs_f64(self.config.timeout_s.max(1.0)),
            )
            .await?;
        let text = parse_sse_text(&raw);
        let latency_ms = t0.elapsed().as_millis() as u64;
        debug!(
            "百炼语音转写 ({}, {}ms): {:?}",
            self.config.model, latency_ms, text
        );
        Ok(ASRResult {
            text,
            provider,
            latency_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeSse(String);

    #[async_trait]
    impl SsePoster for FakeSse {
        async fn post_sse(
            &self,
            _url: &str,
            _headers: &[(String, String)],
            _payload: &Value,
            _timeout: Duration,
        ) -> Result<String, ASRError> {
            Ok(self.0.clone())
        }
    }

    #[tokio::test]
    async fn test_sse_asr_parsing() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"帮我看\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"这张登机牌。\"}}]}\n",
            "data: [DONE]\n"
        );
        let cfg = ASRConfig {
            api_key: "sk-test".into(),
            ..Default::default()
        };
        let engine = AliyunOmniASREngine::with_poster(cfg, Arc::new(FakeSse(sse.into())));
        let res = engine.transcribe(b"RIFFfakewav").await.unwrap();
        assert_eq!(res.text, "帮我看这张登机牌。");
    }
}
