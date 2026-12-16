//! Alibaba Cloud Bailian Agent (`apps/{app_id}/completion`) & Qwen-VL recognizer.

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use regex::Regex;
use serde_json::{Value, json};
use tracing::info;

use crate::config::AgentConfig;

use super::{
    FlightTicketInfo, TicketRecognitionError, TicketRecognitionRequest, TicketRecognitionResult,
    TicketRecognizer,
};

#[async_trait]
pub trait JsonHttpPoster: Send + Sync {
    async fn post_json(
        &self,
        url: &str,
        headers: &[(String, String)],
        payload: &Value,
        timeout: Duration,
    ) -> Result<Value, TicketRecognitionError>;
}

struct ReqwestJsonPoster {
    client: reqwest::Client,
}

impl ReqwestJsonPoster {
    fn new() -> Self {
        Self {
            client: reqwest::Client::new(),
        }
    }
}

#[async_trait]
impl JsonHttpPoster for ReqwestJsonPoster {
    async fn post_json(
        &self,
        url: &str,
        headers: &[(String, String)],
        payload: &Value,
        timeout: Duration,
    ) -> Result<Value, TicketRecognitionError> {
        let mut req = self
            .client
            .post(url)
            .header("User-Agent", "microduck-ticket-assistant/0.2")
            .timeout(timeout)
            .json(payload);
        for (k, v) in headers {
            // `.json(payload)` already sets `Content-Type: application/json`; avoid duplicate
            // Content-Type headers that trigger HTTP 415 on strict APIs (e.g. DeepSeek official).
            if k.eq_ignore_ascii_case("content-type") {
                continue;
            }
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req.send().await.map_err(|e| {
            TicketRecognitionError::Failed(format!("无法连接阿里云百炼接口，请检查鸭子网络: {e}"))
        })?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let hint = match status.as_u16() {
                401 => "阿里云百炼 API Key 无效或已过期，请检查 DASHSCOPE_API_KEY".to_owned(),
                403 => "阿里云百炼无权访问该应用或模型，请检查权限与空间配置".to_owned(),
                404 => "阿里云百炼模型或应用 ID 不存在，请核对 ALIYUN_VL_MODEL / ALIYUN_AGENT_APP_ID"
                    .to_owned(),
                429 => "阿里云百炼调用频次或额度受限".to_owned(),
                code => format!("阿里云百炼请求失败 (HTTP {code})"),
            };
            let detail: String = text.trim().chars().take(220).collect();
            let msg = if detail.is_empty() {
                hint
            } else {
                format!("{hint}：{detail}")
            };
            return Err(TicketRecognitionError::Failed(msg));
        }
        let parsed: Value = serde_json::from_str(&text)
            .map_err(|e| TicketRecognitionError::Failed(format!("阿里云百炼返回了非 JSON 内容: {e}")))?;
        if !parsed.is_object() {
            return Err(TicketRecognitionError::Failed("阿里云百炼返回结构无效".into()));
        }
        Ok(parsed)
    }
}

const FIELD_ALIASES: &[(&str, &[&str])] = &[
    ("passenger_name", &["passenger_name", "passenger", "name", "旅客姓名", "乘客姓名", "姓名"]),
    ("airline", &["airline", "carrier", "航空公司", "航司"]),
    ("flight_number", &["flight_number", "flight_no", "flightNo", "flight", "航班号", "航班"]),
    ("flight_date", &["flight_date", "date", "航班日期", "日期"]),
    ("departure_city", &["departure_city", "origin_city", "出发城市"]),
    ("departure_airport", &["departure_airport", "departure", "origin", "from", "出发机场", "始发站", "起飞机场"]),
    ("departure_code", &["departure_code", "from_code", "出发三字码"]),
    ("arrival_city", &["arrival_city", "destination_city", "到达城市"]),
    ("arrival_airport", &["arrival_airport", "arrival", "destination", "to", "到达机场", "目的站", "降落机场"]),
    ("arrival_code", &["arrival_code", "to_code", "到达三字码"]),
    ("departure_time", &["departure_time", "起飞时间"]),
    ("boarding_time", &["boarding_time", "登机时间"]),
    ("terminal", &["terminal", "航站楼"]),
    ("gate", &["gate", "boarding_gate", "登机口"]),
    ("seat", &["seat", "seat_no", "seatNo", "座位号", "座位"]),
    ("boarding_group", &["boarding_group", "zone", "cabin", "登机区", "舱位"]),
];

fn extract_json_object(text: &str) -> Option<serde_json::Map<String, Value>> {
    static RE_FENCED: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?is)```(?:json)?\s*(\{.*?\})\s*```").unwrap());

    let cleaned = text.trim();
    if cleaned.is_empty() {
        return None;
    }

    let mut candidates: Vec<&str> = Vec::new();
    if let Some(caps) = RE_FENCED.captures(cleaned)
        && let Some(m) = caps.get(1)
    {
        candidates.push(m.as_str());
    }
    candidates.push(cleaned);
    if let (Some(start), Some(end)) = (cleaned.find('{'), cleaned.rfind('}'))
        && end > start
    {
        candidates.push(&cleaned[start..=end]);
    }

    for item in candidates {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(item) {
            return Some(map);
        }
    }
    None
}

fn clean_markdown_for_tts(text: &str) -> String {
    static RE_FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)```.*?```").unwrap());
    static RE_MD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[#*`>_~]").unwrap());
    static RE_WS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());

    let out = RE_FENCE.replace_all(text, " ");
    let out = RE_MD.replace_all(&out, "");
    RE_WS.replace_all(&out, " ").trim().to_owned()
}

fn value_to_nonempty_string(v: &Value) -> Option<String> {
    let s = match v {
        Value::Null => return None,
        Value::String(s) => s.trim().to_owned(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    };
    if s.is_empty() { None } else { Some(s) }
}

/// Convert raw Bailian Agent text (JSON or plain Chinese) into `TicketRecognitionResult`.
pub fn parse_agent_output(
    text: &str,
    provider: &str,
    raw_response: Value,
) -> TicketRecognitionResult {
    if let Some(payload) = extract_json_object(text) {
        let source = payload
            .get("ticket")
            .and_then(|v| v.as_object())
            .unwrap_or(&payload);

        let mut fields: BTreeMap<&str, String> = BTreeMap::new();
        for &(field_name, aliases) in FIELD_ALIASES {
            for &alias in aliases {
                if let Some(val) = source.get(alias).and_then(value_to_nonempty_string) {
                    fields.insert(field_name, val);
                    break;
                }
            }
        }

        let ticket = FlightTicketInfo {
            passenger_name: fields.remove("passenger_name").unwrap_or_default(),
            airline: fields.remove("airline").unwrap_or_default(),
            flight_number: fields.remove("flight_number").unwrap_or_default(),
            flight_date: fields.remove("flight_date").unwrap_or_default(),
            departure_city: fields.remove("departure_city").unwrap_or_default(),
            departure_airport: fields.remove("departure_airport").unwrap_or_default(),
            departure_code: fields.remove("departure_code").unwrap_or_default(),
            arrival_city: fields.remove("arrival_city").unwrap_or_default(),
            arrival_airport: fields.remove("arrival_airport").unwrap_or_default(),
            arrival_code: fields.remove("arrival_code").unwrap_or_default(),
            departure_time: fields.remove("departure_time").unwrap_or_default(),
            boarding_time: fields.remove("boarding_time").unwrap_or_default(),
            terminal: fields.remove("terminal").unwrap_or_default(),
            gate: fields.remove("gate").unwrap_or_default(),
            seat: fields.remove("seat").unwrap_or_default(),
            boarding_group: fields.remove("boarding_group").unwrap_or_default(),
            raw_text: text.to_owned(),
            extra: BTreeMap::new(),
        };

        let recognized = match payload.get("recognized").and_then(|v| v.as_bool()) {
            Some(flag) => flag,
            None => ticket.has_key_info(),
        };
        let speech_text = ["speech_text", "speech", "播报文案", "summary"]
            .iter()
            .find_map(|k| payload.get(*k).and_then(value_to_nonempty_string))
            .unwrap_or_default();

        // Always render deterministically from FlightTicketInfo when recognized so privacy & greeting rules hold.
        let final_speech = if recognized && ticket.has_key_info() {
            ticket.to_speech_text()
        } else if !speech_text.is_empty() {
            speech_text
        } else if ticket.has_key_info() {
            ticket.to_speech_text()
        } else {
            String::new()
        };

        let opt_ticket = if ticket.has_key_info() {
            Some(ticket)
        } else {
            None
        };

        return TicketRecognitionResult {
            recognized,
            ticket: opt_ticket,
            speech_text: final_speech,
            provider: provider.to_owned(),
            is_placeholder: false,
            raw_response,
            error: String::new(),
        };
    }

    let spoken = clean_markdown_for_tts(text);
    if spoken.is_empty() {
        return TicketRecognitionResult {
            recognized: false,
            ticket: None,
            speech_text: String::new(),
            provider: provider.to_owned(),
            is_placeholder: false,
            raw_response,
            error: "阿里云百炼返回内容为空".into(),
        };
    }
    let not_found = ["未识别到", "没有识别到", "未检测到机票", "无法辨认", "不是机票"]
        .iter()
        .any(|hint| spoken.contains(hint));
    TicketRecognitionResult {
        recognized: !not_found,
        ticket: Some(FlightTicketInfo {
            raw_text: text.to_owned(),
            ..Default::default()
        }),
        speech_text: spoken,
        provider: provider.to_owned(),
        is_placeholder: false,
        raw_response,
        error: String::new(),
    }
}

pub struct AliyunAgentTicketRecognizer {
    config: AgentConfig,
    poster: Arc<dyn JsonHttpPoster>,
}

impl AliyunAgentTicketRecognizer {
    pub fn new(config: AgentConfig) -> Self {
        Self {
            config,
            poster: Arc::new(ReqwestJsonPoster::new()),
        }
    }

    pub fn with_poster(config: AgentConfig, poster: Arc<dyn JsonHttpPoster>) -> Self {
        Self { config, poster }
    }

    fn select_image_data_urls(&self, request: &TicketRecognitionRequest) -> Vec<String> {
        let count = self.config.max_images.max(1);
        let start = request.frames.len().saturating_sub(count);
        request.frames[start..]
            .iter()
            .map(|frame| format!("data:image/png;base64,{}", BASE64.encode(&frame.png_bytes)))
            .collect()
    }

    fn auth_headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![
            (
                "Authorization".into(),
                format!("Bearer {}", self.config.api_key.trim()),
            ),
            ("Content-Type".into(), "application/json".into()),
        ];
        if !self.config.workspace_id.trim().is_empty() {
            headers.push((
                "X-DashScope-WorkSpace".into(),
                self.config.workspace_id.trim().to_owned(),
            ));
        }
        headers
    }

    async fn call_bailian_app(
        &self,
        request: &TicketRecognitionRequest,
    ) -> Result<TicketRecognitionResult, TicketRecognitionError> {
        let url = self
            .config
            .endpoint
            .replace("{app_id}", self.config.app_id.trim());
        let headers = self.auth_headers();
        let prompt_text = if request.user_prompt.trim().is_empty() {
            "请识别图片中的机票或登机牌信息并给出简短中文播报。"
        } else {
            request.user_prompt.trim()
        };
        let image_list = self.select_image_data_urls(request);
        let payload = json!({
            "input": {
                "prompt": prompt_text,
                "image_list": image_list,
            },
            "parameters": {}
        });
        info!(
            "调用阿里云百炼智能体应用: app_id={}, images={}",
            self.config.app_id,
            image_list.len()
        );
        let response = self
            .poster
            .post_json(
                &url,
                &headers,
                &payload,
                Duration::from_secs_f64(self.config.timeout_s.max(1.0)),
            )
            .await?;

        if let (Some(code), Some(message)) = (
            response.get("code").and_then(|v| v.as_str()),
            response.get("message").and_then(|v| v.as_str()),
        ) && !code.is_empty()
            && !message.is_empty()
        {
            return Err(TicketRecognitionError::Failed(format!(
                "百炼应用返回错误 ({code}): {message}"
            )));
        }

        let text = response
            .get("output")
            .and_then(|o| o.get("text"))
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .trim()
            .to_owned();
        if text.is_empty() {
            return Err(TicketRecognitionError::Failed(
                "百炼应用未返回 output.text，请检查应用编排与发布状态".into(),
            ));
        }
        info!(
            "阿里云百炼智能体返回成功: request_id={}, len={}",
            response
                .get("request_id")
                .and_then(|v| v.as_str())
                .unwrap_or(""),
            text.len()
        );
        Ok(parse_agent_output(&text, "aliyun_bailian_app", response))
    }

    fn vl_api_key(&self) -> &str {
        if !self.config.vl_api_key.trim().is_empty() {
            self.config.vl_api_key.trim()
        } else {
            self.config.api_key.trim()
        }
    }

    fn vl_auth_headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![
            (
                "Authorization".into(),
                format!("Bearer {}", self.vl_api_key()),
            ),
            ("Content-Type".into(), "application/json".into()),
        ];
        if self.config.vl_endpoint.contains("dashscope.aliyuncs.com")
            && !self.config.workspace_id.trim().is_empty()
        {
            headers.push((
                "X-DashScope-WorkSpace".into(),
                self.config.workspace_id.trim().to_owned(),
            ));
        }
        headers
    }

    async fn call_qwen_vl(
        &self,
        request: &TicketRecognitionRequest,
    ) -> Result<TicketRecognitionResult, TicketRecognitionError> {
        let headers = self.vl_auth_headers();
        let images = self.select_image_data_urls(request);
        let mut content: Vec<Value> = images
            .iter()
            .map(|url| json!({ "type": "image_url", "image_url": { "url": url } }))
            .collect();
        let prompt_text = if request.user_prompt.trim().is_empty() {
            "请提取图片中的机票或登机牌信息。"
        } else {
            request.user_prompt.trim()
        };
        content.push(json!({ "type": "text", "text": prompt_text }));

        let is_dashscope = self.config.vl_endpoint.contains("dashscope.aliyuncs.com");
        let mut payload = json!({
            "model": self.config.vl_model,
            "messages": [
                { "role": "system", "content": self.config.system_prompt },
                { "role": "user", "content": content }
            ],
            "temperature": 0.1
        });
        if !is_dashscope {
            payload["thinking"] = json!({ "type": "disabled" });
        }
        info!(
            "调用视觉识别模型: model={}, images={}",
            self.config.vl_model,
            images.len()
        );
        let response = self
            .poster
            .post_json(
                &self.config.vl_endpoint,
                &headers,
                &payload,
                Duration::from_secs_f64(self.config.timeout_s.max(1.0)),
            )
            .await?;

        let text = response
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .ok_or_else(|| TicketRecognitionError::Failed("视觉识别模型返回格式异常".into()))?
            .trim()
            .to_owned();

        info!("视觉识别模型返回成功: model={}, len={}", self.config.vl_model, text.len());
        let provider = format!("vision_vl:{}", self.config.vl_model);
        Ok(parse_agent_output(&text, &provider, response))
    }

    fn placeholder_response(&self, request: &TicketRecognitionRequest) -> TicketRecognitionResult {
        let latest = request.frames.last().unwrap();
        info!(
            "[AliyunAgent 占位] 未配置百炼凭据，收到 {} 帧图像（最新 {}x{}, {} bytes），trigger={}",
            request.frames.len(),
            latest.width,
            latest.height,
            latest.png_bytes.len(),
            request.trigger_source
        );
        let demo = request.demo || self.config.demo_mode;
        if demo {
            let sample = FlightTicketInfo {
                passenger_name: "张先生".into(),
                airline: "中国东方航空".into(),
                flight_number: "MU5101".into(),
                flight_date: "12月2日".into(),
                departure_airport: "上海虹桥".into(),
                arrival_airport: "北京首都".into(),
                terminal: "T2".into(),
                gate: "A12".into(),
                boarding_time: "14点20分".into(),
                seat: "18A".into(),
                ..Default::default()
            };
            let speech = sample.to_speech_text();
            return TicketRecognitionResult {
                recognized: true,
                ticket: Some(sample),
                speech_text: speech,
                provider: "aliyun_placeholder_demo".into(),
                is_placeholder: true,
                raw_response: json!({
                    "frame_count": request.frames.len(),
                    "latest_size": [latest.width, latest.height],
                }),
                error: String::new(),
            };
        }
        TicketRecognitionResult {
            recognized: false,
            ticket: None,
            speech_text: format!(
                "已成功拍摄{}张画面，但尚未配置阿里云百炼密钥。请在鸭子的环境配置文件中填写 API Key 和应用 ID 后重启服务。",
                request.frames.len()
            ),
            provider: "aliyun_placeholder".into(),
            is_placeholder: true,
            raw_response: json!({
                "frame_count": request.frames.len(),
                "latest_size": [latest.width, latest.height],
            }),
            error: String::new(),
        }
    }
}

#[async_trait]
impl TicketRecognizer for AliyunAgentTicketRecognizer {
    fn active_mode(&self) -> String {
        match self.config.provider.trim().to_ascii_lowercase().as_str() {
            "aliyun_placeholder" | "placeholder" | "mock" => "placeholder".into(),
            "aliyun_app" | "aliyun_dashscope" | "bailian_app" => {
                if !self.config.api_key.is_empty() && !self.config.app_id.is_empty() {
                    "aliyun_app".into()
                } else {
                    "placeholder".into()
                }
            }
            "aliyun_vl" | "qwen_vl" | "vision_vl" => {
                if !self.vl_api_key().is_empty() {
                    "aliyun_vl".into()
                } else {
                    "placeholder".into()
                }
            }
            _ => {
                if !self.config.api_key.is_empty() && !self.config.app_id.is_empty() {
                    "aliyun_app".into()
                } else if !self.vl_api_key().is_empty() {
                    "aliyun_vl".into()
                } else {
                    "placeholder".into()
                }
            }
        }
    }

    async fn recognize(
        &self,
        request: &TicketRecognitionRequest,
    ) -> Result<TicketRecognitionResult, TicketRecognitionError> {
        if request.frames.is_empty() {
            return Ok(TicketRecognitionResult {
                recognized: false,
                ticket: None,
                speech_text: String::new(),
                provider: "aliyun_agent".into(),
                is_placeholder: false,
                raw_response: Value::Null,
                error: "未收到相机图像帧".into(),
            });
        }
        match self.active_mode().as_str() {
            "aliyun_app" => self.call_bailian_app(request).await,
            "aliyun_vl" => self.call_qwen_vl(request).await,
            _ => Ok(self.placeholder_response(request)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use crate::hardware::camera::CameraFrame;

    type CapturedPost = (String, Vec<(String, String)>, Value);

    struct FakePoster {
        response: Value,
        captured: Mutex<Option<CapturedPost>>,
    }

    #[async_trait]
    impl JsonHttpPoster for FakePoster {
        async fn post_json(
            &self,
            url: &str,
            headers: &[(String, String)],
            payload: &Value,
            _timeout: Duration,
        ) -> Result<Value, TicketRecognitionError> {
            *self.captured.lock().unwrap() =
                Some((url.to_owned(), headers.to_vec(), payload.clone()));
            Ok(self.response.clone())
        }
    }

    fn dummy_frame() -> CameraFrame {
        CameraFrame {
            png_bytes: vec![0x89, b'P', b'N', b'G'],
            width: 16,
            height: 12,
            captured_at: 1.0,
            source: "test".into(),
        }
    }

    #[tokio::test]
    async fn test_placeholder_and_demo_mode() {
        let cfg = AgentConfig::default();
        let rec = AliyunAgentTicketRecognizer::new(cfg);
        assert_eq!(rec.active_mode(), "placeholder");

        let req = TicketRecognitionRequest::new(vec![dummy_frame()]);
        let res = rec.recognize(&req).await.unwrap();
        assert!(res.is_placeholder);
        assert!(!res.recognized);
        assert!(res.resolved_speech_text().contains("尚未配置阿里云百炼密钥"));

        let mut demo_req = req;
        demo_req.demo = true;
        let demo_res = rec.recognize(&demo_req).await.unwrap();
        assert!(demo_res.is_placeholder);
        assert!(demo_res.recognized);
        assert_eq!(demo_res.ticket.as_ref().unwrap().flight_number, "MU5101");
    }

    #[tokio::test]
    async fn test_bailian_app_request_and_privacy_enforced_parse() {
        let poster = Arc::new(FakePoster {
            response: json!({
                "request_id": "req-123",
                "output": {
                    "text": "```json\n{\"recognized\": true, \"航班号\": \"HO1251\", \"出发机场\": \"上海浦东\", \"到达机场\": \"深圳宝安\", \"登机口\": \"D203\", \"座位号\": \"11A\", \"speech_text\": \"从上海浦东飞往深圳宝安，座位11A\"}\n```"
                }
            }),
            captured: Mutex::new(None),
        });

        let cfg = AgentConfig {
            api_key: "sk-test-key".into(),
            app_id: "app-9988".into(),
            workspace_id: "ws-01".into(),
            ..Default::default()
        };

        let rec = AliyunAgentTicketRecognizer::with_poster(cfg, poster.clone());
        assert_eq!(rec.active_mode(), "aliyun_app");

        let mut req = TicketRecognitionRequest::new(vec![dummy_frame()]);
        req.user_prompt = "提取机票".into();
        let res = rec.recognize(&req).await.unwrap();

        let (url, headers, payload) = poster.captured.lock().unwrap().clone().unwrap();
        assert_eq!(
            url,
            "https://dashscope.aliyuncs.com/api/v1/apps/app-9988/completion"
        );
        assert!(headers.iter().any(|(k, v)| k == "Authorization" && v == "Bearer sk-test-key"));
        assert!(headers.iter().any(|(k, v)| k == "X-DashScope-WorkSpace" && v == "ws-01"));
        let imgs = payload["input"]["image_list"].as_array().unwrap();
        assert_eq!(imgs.len(), 1);
        assert!(imgs[0].as_str().unwrap().starts_with("data:image/png;base64,"));

        assert!(res.recognized);
        assert!(!res.is_placeholder);
        assert_eq!(res.provider, "aliyun_bailian_app");
        assert_eq!(res.ticket.as_ref().unwrap().flight_number, "HO1251");
        assert_eq!(res.ticket.as_ref().unwrap().gate, "D203");
        let spoken = res.resolved_speech_text();
        assert!(spoken.contains("尊敬的旅客您好"));
        assert!(spoken.contains("HO1251"));
        assert!(spoken.contains("D203"));
        for forbidden in ["上海浦东", "深圳宝安", "11A", "座位"] {
            assert!(!spoken.contains(forbidden));
        }
    }

    #[tokio::test]
    async fn test_qwen_vl_fallback_and_plain_text_reply() {
        let poster = Arc::new(FakePoster {
            response: json!({
                "choices": [
                    { "message": { "content": "**航班 MU5101**，请前往 **T2 航站楼 A12 登机口** 登机。" } }
                ]
            }),
            captured: Mutex::new(None),
        });

        let cfg = AgentConfig {
            api_key: "sk-only-key".into(),
            app_id: String::new(),
            ..Default::default()
        };
        let expected_url = cfg.vl_endpoint.clone();

        let rec = AliyunAgentTicketRecognizer::with_poster(cfg, poster.clone());
        assert_eq!(rec.active_mode(), "aliyun_vl");

        let res = rec
            .recognize(&TicketRecognitionRequest::new(vec![dummy_frame()]))
            .await
            .unwrap();
        let (url, _, _) = poster.captured.lock().unwrap().clone().unwrap();
        assert_eq!(url, expected_url);
        assert!(res.recognized);
        assert_eq!(
            res.resolved_speech_text(),
            "航班 MU5101，请前往 T2 航站楼 A12 登机口 登机。"
        );

        // Custom OpenAI-compatible vision gateway (e.g. cn:deepseek-v4.1-flash)
        let custom_cfg = AgentConfig {
            vl_api_key: "sk-custom-vl".into(),
            vl_endpoint: "https://example.com/v1/chat/completions".into(),
            vl_model: "cn:deepseek-v4.1-flash".into(),
            workspace_id: "ws-ignored".into(),
            ..Default::default()
        };
        let custom_rec = AliyunAgentTicketRecognizer::with_poster(custom_cfg, poster.clone());
        assert_eq!(custom_rec.active_mode(), "aliyun_vl");
        let _ = custom_rec
            .recognize(&TicketRecognitionRequest::new(vec![dummy_frame()]))
            .await
            .unwrap();
        let (curl, cheaders, cpayload) = poster.captured.lock().unwrap().clone().unwrap();
        assert_eq!(curl, "https://example.com/v1/chat/completions");
        assert!(cheaders.iter().any(|(k, v)| k == "Authorization" && v == "Bearer sk-custom-vl"));
        assert!(!cheaders.iter().any(|(k, _)| k == "X-DashScope-WorkSpace"));
        assert_eq!(cpayload["thinking"]["type"], "disabled");
    }
}
