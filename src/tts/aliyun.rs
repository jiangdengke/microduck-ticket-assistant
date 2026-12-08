//! Native Rust Alibaba Cloud DashScope CosyVoice WebSocket TTS engine (zero Python SDK).
//! Implements DashScope's `run-task` -> `task-started` -> `continue-task` -> `finish-task` duplex protocol.

use std::time::Duration;

use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tracing::info;
use uuid::Uuid;

use crate::config::TTSConfig;

use super::{AudioFormat, TTSAudio, TTSEngine, TTSError};

pub struct AliyunDashScopeTTSEngine {
    config: TTSConfig,
}

impl AliyunDashScopeTTSEngine {
    pub fn new(config: TTSConfig) -> Self {
        Self { config }
    }

    pub fn build_run_task_frame(&self, task_id: &str) -> Value {
        json!({
            "header": {
                "action": "run-task",
                "task_id": task_id,
                "streaming": "duplex"
            },
            "payload": {
                "task_group": "audio",
                "task": "tts",
                "function": "SpeechSynthesizer",
                "model": self.config.aliyun_model,
                "parameters": {
                    "text_type": "PlainText",
                    "voice": self.config.aliyun_voice,
                    "format": "pcm",
                    "sample_rate": 24000,
                    "volume": 50,
                    "rate": 1,
                    "pitch": 1
                },
                "input": {}
            }
        })
    }

    pub fn build_continue_task_frame(task_id: &str, text: &str) -> Value {
        json!({
            "header": {
                "action": "continue-task",
                "task_id": task_id,
                "streaming": "duplex"
            },
            "payload": {
                "input": {
                    "text": text
                }
            }
        })
    }

    pub fn build_finish_task_frame(task_id: &str) -> Value {
        json!({
            "header": {
                "action": "finish-task",
                "task_id": task_id,
                "streaming": "duplex"
            },
            "payload": {
                "input": {}
            }
        })
    }
}

#[async_trait]
impl TTSEngine for AliyunDashScopeTTSEngine {
    fn name(&self) -> &str {
        "aliyun_dashscope"
    }

    async fn synthesize(&self, text: &str) -> Result<TTSAudio, TTSError> {
        let cleaned: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.is_empty() {
            return Err(TTSError::Failed("TTS 文本为空".into()));
        }
        if self.config.aliyun_api_key.trim().is_empty() {
            return Err(TTSError::Failed(
                "未配置 DASHSCOPE_API_KEY / ALIYUN_TTS_API_KEY".into(),
            ));
        }

        let ws_url = if self.config.aliyun_ws_url.trim().is_empty() {
            "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
        } else {
            self.config.aliyun_ws_url.trim()
        };
        let mut req = ws_url
            .into_client_request()
            .map_err(|e| TTSError::Failed(format!("构造 DashScope TTS 请求失败: {e}")))?;
        let headers = req.headers_mut();
        headers.insert(
            "Authorization",
            format!("bearer {}", self.config.aliyun_api_key.trim())
                .parse()
                .map_err(|e| TTSError::Failed(format!("无效的 API Key 头: {e}")))?,
        );
        if !self.config.aliyun_workspace_id.trim().is_empty()
            && let Ok(v) = self.config.aliyun_workspace_id.trim().parse()
        {
            headers.insert("X-DashScope-WorkSpace", v);
        }

        let timeout = Duration::from_secs_f64(self.config.timeout_s.max(5.0));
        let fut = async {
            let (mut ws, _) = tokio_tungstenite::connect_async(req)
                .await
                .map_err(|e| TTSError::Failed(format!("连接阿里云 DashScope TTS 失败: {e}")))?;

            let task_id = Uuid::new_v4().simple().to_string();
            let run_frame = self.build_run_task_frame(&task_id).to_string();
            ws.send(Message::Text(run_frame.into()))
                .await
                .map_err(|e| TTSError::Failed(format!("发送 run-task 失败: {e}")))?;

            let mut pcm_bytes = Vec::with_capacity(65536);
            let mut text_sent = false;
            while let Some(item) = ws.next().await {
                let msg = item
                    .map_err(|e| TTSError::Failed(format!("接收 DashScope TTS 帧失败: {e}")))?;
                match msg {
                    Message::Binary(bin) => {
                        pcm_bytes.extend_from_slice(&bin);
                    }
                    Message::Text(txt) => {
                        let ev: Value = serde_json::from_str(&txt).unwrap_or(Value::Null);
                        let event_name = ev
                            .get("header")
                            .and_then(|h| h.get("event"))
                            .and_then(|e| e.as_str())
                            .unwrap_or("");
                        match event_name {
                            "task-started" if !text_sent => {
                                let cont = Self::build_continue_task_frame(&task_id, &cleaned)
                                    .to_string();
                                ws.send(Message::Text(cont.into())).await.map_err(|e| {
                                    TTSError::Failed(format!("发送 continue-task 失败: {e}"))
                                })?;
                                let fin = Self::build_finish_task_frame(&task_id).to_string();
                                ws.send(Message::Text(fin.into())).await.map_err(|e| {
                                    TTSError::Failed(format!("发送 finish-task 失败: {e}"))
                                })?;
                                text_sent = true;
                            }
                            "task-finished" => break,
                            "task-failed" => {
                                let code = ev
                                    .get("header")
                                    .and_then(|h| h.get("error_code"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("unknown");
                                let msg = ev
                                    .get("header")
                                    .and_then(|h| h.get("error_message"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("合成失败");
                                return Err(TTSError::Failed(format!(
                                    "阿里云 DashScope TTS 失败 ({code}): {msg}"
                                )));
                            }
                            _ => {}
                        }
                    }
                    Message::Ping(p) => {
                        let _ = ws.send(Message::Pong(p)).await;
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
            let _ = ws.close(None).await;
            if pcm_bytes.is_empty() {
                return Err(TTSError::Failed("阿里云 DashScope TTS 未返回音频数据".into()));
            }
            Ok(pcm_bytes)
        };

        let pcm = tokio::time::timeout(timeout, fut)
            .await
            .map_err(|_| TTSError::Failed("阿里云 DashScope TTS 合成超时".into()))??;

        info!(
            "阿里云 TTS 合成完成: {} 字 -> {} bytes PCM24k",
            cleaned.chars().count(),
            pcm.len()
        );
        Ok(TTSAudio {
            data: pcm,
            format: AudioFormat::Pcm,
            sample_rate: 24000,
            channels: 1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dashscope_cosyvoice_protocol_frames() {
        let cfg = TTSConfig {
            aliyun_model: "cosyvoice-v1".into(),
            aliyun_voice: "longxiaochun".into(),
            ..Default::default()
        };
        let engine = AliyunDashScopeTTSEngine::new(cfg);

        let run = engine.build_run_task_frame("tid123");
        assert_eq!(run["header"]["action"], "run-task");
        assert_eq!(run["header"]["task_id"], "tid123");
        assert_eq!(run["payload"]["model"], "cosyvoice-v1");
        assert_eq!(run["payload"]["parameters"]["voice"], "longxiaochun");
        assert_eq!(run["payload"]["parameters"]["format"], "pcm");
        assert_eq!(run["payload"]["parameters"]["sample_rate"], 24000);

        let cont = AliyunDashScopeTTSEngine::build_continue_task_frame("tid123", "尊敬的旅客您好");
        assert_eq!(cont["header"]["action"], "continue-task");
        assert_eq!(cont["payload"]["input"]["text"], "尊敬的旅客您好");

        let fin = AliyunDashScopeTTSEngine::build_finish_task_frame("tid123");
        assert_eq!(fin["header"]["action"], "finish-task");
    }
}
