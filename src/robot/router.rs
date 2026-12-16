//! Bailian LLM Function Calling action router (`qwen-flash`), mirroring Microduck Console V315's
//! tool-driven voice-to-action selection (no hardcoded keyword scripts for robot movements).

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{Value, json};
use thiserror::Error;
use tracing::{debug, info};

use crate::agent::aliyun::JsonHttpPoster;
use crate::config::RobotConfig;

use super::{RobotCatalog, RobotMode};

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("{0}")]
    Failed(String),
}

#[derive(Debug, Clone)]
pub enum RouteDecision {
    ScanTicket {
        user_prompt: String,
    },
    RobotAction {
        tool: String,
        arguments: Value,
        latency_ms: u64,
    },
    StaySilent {
        latency_ms: u64,
    },
}

#[derive(Debug, Clone)]
pub struct ConversationTurn {
    pub user: String,
    pub assistant: String,
    pub at: Instant,
}

#[async_trait]
pub trait ActionRouter: Send + Sync {
    fn model_name(&self) -> &str;
    async fn route(
        &self,
        transcript: &str,
        catalog: &RobotCatalog,
        head_rad: f64,
    ) -> Result<RouteDecision, RouterError>;

    async fn route_with_history(
        &self,
        transcript: &str,
        catalog: &RobotCatalog,
        head_rad: f64,
        _history: &[ConversationTurn],
    ) -> Result<RouteDecision, RouterError> {
        self.route(transcript, catalog, head_rad).await
    }

    async fn route_with_context(
        &self,
        transcript: &str,
        catalog: &RobotCatalog,
        head_rad: f64,
        history: &[ConversationTurn],
        _allow_chat: bool,
    ) -> Result<RouteDecision, RouterError> {
        self.route_with_history(transcript, catalog, head_rad, history)
            .await
    }

    async fn route_with_mode(
        &self,
        transcript: &str,
        catalog: &RobotCatalog,
        head_rad: f64,
        history: &[ConversationTurn],
        allow_chat: bool,
        _mode: RobotMode,
    ) -> Result<RouteDecision, RouterError> {
        self.route_with_context(transcript, catalog, head_rad, history, allow_chat)
            .await
    }
}

struct ReqwestRouterPoster {
    client: reqwest::Client,
}

#[async_trait]
impl JsonHttpPoster for ReqwestRouterPoster {
    async fn post_json(
        &self,
        url: &str,
        headers: &[(String, String)],
        payload: &Value,
        timeout: Duration,
    ) -> Result<Value, crate::agent::TicketRecognitionError> {
        let mut req = self
            .client
            .post(url)
            .header("User-Agent", "microduck-ticket-assistant/0.2")
            .timeout(timeout)
            .json(payload);
        for (k, v) in headers {
            // `.json(payload)` already sets `Content-Type: application/json`; appending a second
            // one triggers HTTP 415 on strict servers like DeepSeek's official API.
            if k.eq_ignore_ascii_case("content-type") {
                continue;
            }
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req.send().await.map_err(|e| {
            crate::agent::TicketRecognitionError::Failed(format!("无法连接百炼动作路由接口: {e}"))
        })?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let detail: String = text.trim().chars().take(200).collect();
            return Err(crate::agent::TicketRecognitionError::Failed(format!(
                "百炼动作路由请求失败 (HTTP {}): {detail}",
                status.as_u16()
            )));
        }
        serde_json::from_str(&text).map_err(|e| {
            crate::agent::TicketRecognitionError::Failed(format!("百炼动作路由返回非 JSON: {e}"))
        })
    }
}

const ROUTER_SYSTEM_PROMPT: &str = concat!(
    "【身份定位】你是 Microduck 实体小鸭机器人（机场贵宾休息室机票助手 + 灵动贴心的桌面/地面互动伙伴）的大脑与语音指令路由器。",
    "你的性格机灵、俏皮、有温度，能结合最近几轮对话和动作上下文精准理解用户意图，并只通过调用最合适的工具回应。\n",
    "【工具选择规则】\n",
    "1. 机票/登机牌/航班/登机口/查票相关请求 -> 必须调用 scan_ticket。\n",
    "2. 明确要求做情绪或互动动作（点头、快速点头、摇头、同意、听懂了吗、否认、好奇、思考、难过、伤心欲绝、生气、兴奋、大笑、调皮、卖萌、不服气、不耐烦）-> 优先调用 express_emotion。\n",
    "3. 身体动作技能（翻滚 roulade、左脚踢 kick_left、右脚踢 kick_right、滑轮站立 roller_stand、装死 play_dead、低头捡物 ground_pick）-> 调用 perform_skill。\n",
    "3b. 自定义特色编排动作（鞠躬欢迎/鞠躬/欢迎客人 bow_welcome、左右张望/东张西望/看看四周 look_around、害羞/不好意思/扭捏 shy、跳舞/扭屁股/跳个舞 dance_wiggle、嘲讽/挑衅/你过来啊/勾手指挑衅/学沈腾嘲讽 taunt_come_here）-> 必须调用 perform_custom_action（注意：用户说“嘲讽/挑衅/你过来啊”一律用 taunt_come_here，不要用 mock）。\n",
    "3c. 摄像头视觉追踪与持续跟随：让小鸭一直看着自己（“看着我”“开启眼神追踪”“盯人模式”“盯着我看”）-> 调用 start_eye_tracking；让小鸭一次性走过来找自己（“小鸭过来”“过来找我”“走到我身边来”“来我这儿”）-> 调用 come_to_me；让小鸭持续跟着自己走路（“跟着我”“跟我走”“跟着我走”“陪我走”“陪我散步”“开启跟随”）-> 调用 follow_me；要求停止追踪或跟随（“别看了”“别跟了”“停止跟随”“关闭追踪”“退出追踪”“不用过来了”）-> 调用 stop_tracking。\n",
    "4. 坐下/蹲下 -> 调用 sit_down；站起来/起立/起身 -> 调用 stand_up。\n",
    "5. 行走/前进/后退/侧移/左转/右转/转圈 -> 调用 walk_short，注意实机最大转向角速度为 ±1.0 rad/s：向右转 90° 给 vx=0, vy=0, vyaw=-1.0, seconds=2.3；向左转 90° 给 vyaw=1.0, seconds=2.3；向后转 180° 给 vyaw=1.0, seconds=4.2；往前走两步给 vx=0.22, seconds=1.8；若用户基于上轮追控说“再转一点/再走一点/少转一点”，请参考上下文方向给出较短时长（约 1.0~1.4s）。\n",
    "6. 停下/别动/站住 -> 调用 stop_moving。\n",
    "7. 明确的头部朝向（抬头 head_pitch<0、低头 head_pitch>0、向左看 head_yaw>0、向右看 head_yaw<0、歪头 head_roll、头回正全 0）-> 调用 head_pose 或 head_expression。\n",
    "8. 张嘴/闭嘴 -> 调用 mouth_pose；身体升降/倾斜 -> 调用 body_pose。\n",
    "9. 连续多步动作连招（如“先坐下，然后翻滚一下，然后再坐下”“点头后往前走两步再转一圈”）-> 调用 run_sequence，按顺序把每步填入 steps 数组；单步动作不要用 run_sequence，直接调单个工具。\n",
    "10. 明确要求上力/使能/回HOME/开机启动运动（如“小鸭使能”“小鸭开机”“小鸭启动”“开始干活”“上力站好”“回HOME”）-> 调用 enable_robot；注意：若只是陈述、询问或讨论使能（如“它现在还没有使能”“怎么使能”“使能了吗”），严禁调用 enable_robot，可用 reply_and_react 回答或 stay_silent。\n",
    "11. 明确要求卸力/取消使能/关闭力矩/放松休息（如“小鸭卸力”“卸力”“取消使能”“小鸭休息”“小鸭下班”“放松休息”）-> 调用 relax_robot。\n",
    "12. 自然对话与互动回复：仅当工具列表提供了 reply_and_react 且对方明确是在和小鸭对话、提问、吐槽、夸奖、开玩笑或延续上轮和小鸭的话题时，调用 reply_and_react 用 6~24 字灵动、自然、有温度的小鸭口吻简短回复（禁止书面语/列表/emoji），并配一个最贴切的 emotion。\n",
    "13. 严格防插嘴：凡是办公室/旁人彼此对话（如“你先去上厕所”“高架堵死了”“把文件发我”）、路人简短应答（如“对”“知道了”“好的”“嗯嗯”“行”）、电视/手机/广播语音、环境杂音、无意义单字语气词或括号里的非人声提示 -> 必须调用 stay_silent，绝不可调用 reply_and_react 或 express_emotion 乱接话。"
);

pub struct BailianActionRouter {
    config: RobotConfig,
    api_key: String,
    workspace_id: String,
    poster: Arc<dyn JsonHttpPoster>,
}

impl BailianActionRouter {
    pub fn new(config: RobotConfig, api_key: String, workspace_id: String) -> Self {
        Self {
            config,
            api_key,
            workspace_id,
            poster: Arc::new(ReqwestRouterPoster {
                client: reqwest::Client::new(),
            }),
        }
    }

    pub fn with_poster(
        config: RobotConfig,
        api_key: String,
        workspace_id: String,
        poster: Arc<dyn JsonHttpPoster>,
    ) -> Self {
        Self {
            config,
            api_key,
            workspace_id,
            poster,
        }
    }
}

#[async_trait]
impl ActionRouter for BailianActionRouter {
    fn model_name(&self) -> &str {
        &self.config.router_model
    }

    async fn route(
        &self,
        transcript: &str,
        catalog: &RobotCatalog,
        head_rad: f64,
    ) -> Result<RouteDecision, RouterError> {
        self.route_with_history(transcript, catalog, head_rad, &[])
            .await
    }

    async fn route_with_history(
        &self,
        transcript: &str,
        catalog: &RobotCatalog,
        head_rad: f64,
        history: &[ConversationTurn],
    ) -> Result<RouteDecision, RouterError> {
        self.route_with_context(transcript, catalog, head_rad, history, true)
            .await
    }

    async fn route_with_context(
        &self,
        transcript: &str,
        catalog: &RobotCatalog,
        head_rad: f64,
        history: &[ConversationTurn],
        allow_chat: bool,
    ) -> Result<RouteDecision, RouterError> {
        self.route_with_mode(
            transcript,
            catalog,
            head_rad,
            history,
            allow_chat,
            RobotMode::Leisure,
        )
        .await
    }

    async fn route_with_mode(
        &self,
        transcript: &str,
        catalog: &RobotCatalog,
        head_rad: f64,
        history: &[ConversationTurn],
        allow_chat: bool,
        mode: RobotMode,
    ) -> Result<RouteDecision, RouterError> {
        let cleaned = transcript.trim();
        if cleaned.is_empty() {
            return Ok(RouteDecision::StaySilent { latency_ms: 0 });
        }
        if self.api_key.trim().is_empty() {
            return Err(RouterError::Failed(
                "未配置 DASHSCOPE_API_KEY，无法调用百炼动作路由".into(),
            ));
        }

        let allow_react = allow_chat && self.config.chat_react_enabled;
        let allow_reply = allow_chat && self.config.chat_reply_enabled;
        let tools = catalog.to_openai_tools_for_mode(
            head_rad,
            true,
            self.config.allow_voice_enable,
            allow_react,
            allow_reply,
            mode,
        );
        let mode_prompt_addon = match mode {
            RobotMode::Work => concat!(
                "\n【当前运行模式：工作模式（work）】\n",
                "桌面安全保护已开启：当前工具列表仅包含抬头/低头/转头/歪头、官方表情、张嘴、原地眼神追踪、语音对话、查机票、使能/卸力与模式切换；已隐藏行走、转向、跟随、过来找我、坐下/站起、翻滚/踢腿与全身编排动作。\n",
                "- 仅当用户明确说切换/进入/开启休闲模式（或娱乐/玩耍/自由模式）时，调用 set_robot_mode(mode=\"leisure\")；说切回工作模式时调用 set_robot_mode(mode=\"work\")。\n",
                "- 若用户只是要求往前走、转向、跟着我、过来、坐下、翻滚、跳舞等休闲模式动作，但没有要求切换模式：严禁擅自调用 set_robot_mode 解锁，请直接调用 reply_and_react 礼貌提醒（例如：“我现在是工作模式不能乱走动，说切换休闲模式就可以啦。”）。"
            ),
            RobotMode::Leisure => concat!(
                "\n【当前运行模式：休闲模式（leisure）】\n",
                "走动、转向、跟随、过来找我、坐下/站起、翻滚/踢腿与自定义编排动作已全部解锁；若用户明确说切回工作模式/桌面模式/办公模式，请调用 set_robot_mode(mode=\"work\")。"
            ),
        };
        let system_prompt = format!("{ROUTER_SYSTEM_PROMPT}{mode_prompt_addon}");
        let is_dashscope = self
            .config
            .router_endpoint
            .contains("dashscope.aliyuncs.com");
        let mut messages = Vec::with_capacity(2 + history.len() * 2);
        messages.push(json!({ "role": "system", "content": system_prompt }));
        for turn in history {
            messages.push(json!({ "role": "user", "content": turn.user }));
            messages.push(json!({ "role": "assistant", "content": turn.assistant }));
        }
        messages.push(json!({ "role": "user", "content": cleaned }));

        let mut payload = json!({
            "model": self.config.router_model,
            "temperature": if allow_reply { 0.25 } else { 0.0 },
            "messages": messages,
            "tools": tools,
            "tool_choice": "required"
        });
        if is_dashscope {
            payload["enable_thinking"] = json!(false);
        } else {
            payload["thinking"] = json!({ "type": "disabled" });
        }

        let mut headers = vec![
            (
                "Authorization".into(),
                format!("Bearer {}", self.api_key.trim()),
            ),
            ("Content-Type".into(), "application/json".into()),
        ];
        if is_dashscope && !self.workspace_id.trim().is_empty() {
            headers.push((
                "X-DashScope-WorkSpace".into(),
                self.workspace_id.trim().to_owned(),
            ));
        }

        let t0 = Instant::now();
        let resp = self
            .poster
            .post_json(
                &self.config.router_endpoint,
                &headers,
                &payload,
                Duration::from_secs_f64(self.config.router_timeout_s.max(2.0)),
            )
            .await
            .map_err(|e| RouterError::Failed(e.to_string()))?;
        let latency_ms = t0.elapsed().as_millis() as u64;

        let tool_calls = resp
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("tool_calls"))
            .and_then(|tc| tc.as_array());

        let Some(calls) = tool_calls.filter(|arr| !arr.is_empty()) else {
            debug!("百炼动作路由未返回 tool_calls ({latency_ms}ms)，静默忽略");
            return Ok(RouteDecision::StaySilent { latency_ms });
        };

        let parse_call = |call: &Value| -> (String, Value) {
            let name = call
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("stay_silent")
                .to_owned();
            let raw_args = call
                .get("function")
                .and_then(|f| f.get("arguments"))
                .cloned()
                .unwrap_or(Value::Null);
            let arguments = match raw_args {
                Value::String(s) => serde_json::from_str::<Value>(&s).unwrap_or_else(|_| json!({})),
                Value::Object(map) => Value::Object(map),
                _ => json!({}),
            };
            (name, arguments)
        };

        // If the LLM returned multiple consecutive tool calls instead of `run_sequence`,
        // automatically pack eligible motion tools into a `run_sequence` combo!
        if calls.len() > 1 {
            let mut packed = Vec::new();
            for call in calls {
                let (name, args) = parse_call(call);
                if matches!(
                    name.as_str(),
                    "express_emotion"
                        | "perform_skill"
                        | "perform_custom_action"
                        | "sit_down"
                        | "stand_up"
                        | "walk_short"
                        | "stop_moving"
                        | "head_pose"
                        | "head_expression"
                        | "body_pose"
                        | "mouth_pose"
                        | "wait"
                ) {
                    packed.push(json!({ "tool": name, "arguments": args }));
                }
            }
            if packed.len() > 1 {
                let arguments = json!({ "steps": packed });
                info!(
                    "百炼动作路由 ({}, {}ms): {:?} -> run_sequence(自动合并 {} 个并发工具调用)",
                    self.config.router_model,
                    latency_ms,
                    cleaned,
                    packed.len()
                );
                return Ok(RouteDecision::RobotAction {
                    tool: "run_sequence".into(),
                    arguments,
                    latency_ms,
                });
            }
        }

        let (name, arguments) = parse_call(&calls[0]);

        info!(
            "百炼动作路由 ({}, {}ms): {:?} -> {}({})",
            self.config.router_model, latency_ms, cleaned, name, arguments
        );

        match name.as_str() {
            "stay_silent" | "" => Ok(RouteDecision::StaySilent { latency_ms }),
            "scan_ticket" => Ok(RouteDecision::ScanTicket {
                user_prompt: format!(
                    "用户语音指令：「{cleaned}」。请从相机画面中提取机票或登机牌信息并简短中文播报。"
                ),
            }),
            other => Ok(RouteDecision::RobotAction {
                tool: other.to_owned(),
                arguments,
                latency_ms,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct FakeRouterPoster {
        response: Value,
        captured: Mutex<Option<Value>>,
    }

    #[async_trait]
    impl JsonHttpPoster for FakeRouterPoster {
        async fn post_json(
            &self,
            _url: &str,
            _headers: &[(String, String)],
            payload: &Value,
            _timeout: Duration,
        ) -> Result<Value, crate::agent::TicketRecognitionError> {
            *self.captured.lock().unwrap() = Some(payload.clone());
            Ok(self.response.clone())
        }
    }

    #[tokio::test]
    async fn test_bailian_action_router_parses_walk_and_stay_silent() {
        let cat = RobotCatalog::from_robot_skills_report(&json!({
            "built_in": ["sit_toggle"],
            "skills": [{"name": "roulade", "duration": 3.0}],
            "expressions": [
                {"name": "yes", "label": "点头", "meaning": "肯定", "skill": "emotion_yes", "silent_skill": "emotion_silent_yes", "silent": false, "seconds": 1.5}
            ]
        }))
        .unwrap();

        let poster = Arc::new(FakeRouterPoster {
            response: json!({
                "choices": [{
                    "message": {
                        "tool_calls": [{
                            "type": "function",
                            "function": {
                                "name": "walk_short",
                                "arguments": "{\"vx\": 0.15, \"vy\": 0, \"vyaw\": 0, \"seconds\": 1.5}"
                            }
                        }]
                    }
                }]
            }),
            captured: Mutex::new(None),
        });
        let router = BailianActionRouter::with_poster(
            RobotConfig::default(),
            "sk-test".into(),
            String::new(),
            poster.clone(),
        );
        let decision = router.route("往前走两步", &cat, 2.5).await.unwrap();
        match decision {
            RouteDecision::RobotAction {
                tool, arguments, ..
            } => {
                assert_eq!(tool, "walk_short");
                assert_eq!(arguments["vx"], 0.15);
                assert_eq!(arguments["seconds"], 1.5);
            }
            other => panic!("unexpected decision: {other:?}"),
        }
        let sent = poster.captured.lock().unwrap().clone().unwrap();
        assert_eq!(sent["tool_choice"], "required");
        assert_eq!(sent["enable_thinking"], false);
        assert!(sent["tools"].as_array().unwrap().len() >= 6);

        // Non-DashScope OpenAI-compatible gateway uses `thinking: { type: "disabled" }`
        let custom_cfg = RobotConfig {
            router_endpoint: "https://example.com/v1/chat/completions".into(),
            router_model: "cn:deepseek-v4.1-flash".into(),
            ..Default::default()
        };
        let custom_router =
            BailianActionRouter::with_poster(custom_cfg, "sk-custom".into(), String::new(), poster.clone());
        let _ = custom_router.route("往前走两步", &cat, 2.5).await.unwrap();
        let sent_custom = poster.captured.lock().unwrap().clone().unwrap();
        assert_eq!(sent_custom["thinking"]["type"], "disabled");
        assert!(sent_custom.get("enable_thinking").is_none());

        // Multiple tool_calls in one reply auto-pack into run_sequence
        let multi_poster = Arc::new(FakeRouterPoster {
            response: json!({
                "choices": [{
                    "message": {
                        "tool_calls": [
                            {"type": "function", "function": {"name": "sit_down", "arguments": "{}"}},
                            {"type": "function", "function": {"name": "perform_skill", "arguments": "{\"skill\":\"roulade\"}"}},
                            {"type": "function", "function": {"name": "sit_down", "arguments": "{}"}}
                        ]
                    }
                }]
            }),
            captured: Mutex::new(None),
        });
        let multi_router = BailianActionRouter::with_poster(
            RobotConfig::default(),
            "sk-test".into(),
            String::new(),
            multi_poster,
        );
        match multi_router.route("坐下翻滚再坐下", &cat, 2.5).await.unwrap() {
            RouteDecision::RobotAction {
                tool, arguments, ..
            } => {
                assert_eq!(tool, "run_sequence");
                assert_eq!(arguments["steps"].as_array().unwrap().len(), 3);
                assert_eq!(arguments["steps"][1]["arguments"]["skill"], "roulade");
            }
            other => panic!("expected run_sequence, got {other:?}"),
        }

        // Work Mode route omits walking/body skills and injects Work Mode prompt rules
        let work_poster = Arc::new(FakeRouterPoster {
            response: json!({
                "choices": [{
                    "message": {
                        "tool_calls": [{
                            "type": "function",
                            "function": {
                                "name": "reply_and_react",
                                "arguments": "{\"speech\": \"我现在是工作模式不能乱走动，说切换休闲模式就可以啦。\", \"emotion\": \"curious\"}"
                            }
                        }]
                    }
                }]
            }),
            captured: Mutex::new(None),
        });
        let work_router = BailianActionRouter::with_poster(
            RobotConfig::default(),
            "sk-test".into(),
            String::new(),
            work_poster.clone(),
        );
        let work_dec = work_router
            .route_with_mode("帮我往前面溜达几步", &cat, 2.5, &[], true, RobotMode::Work)
            .await
            .unwrap();
        match work_dec {
            RouteDecision::RobotAction { tool, .. } => assert_eq!(tool, "reply_and_react"),
            other => panic!("expected reply_and_react, got {other:?}"),
        }
        let sent_work = work_poster.captured.lock().unwrap().clone().unwrap();
        let sent_names: Vec<&str> = sent_work["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        assert!(!sent_names.contains(&"walk_short"));
        assert!(!sent_names.contains(&"perform_skill"));
        assert!(!sent_names.contains(&"follow_me"));
        assert!(sent_names.contains(&"set_robot_mode"));
        assert!(sent_names.contains(&"express_emotion"));
        assert!(
            sent_work["messages"][0]["content"]
                .as_str()
                .unwrap()
                .contains("当前运行模式：工作模式")
        );
    }
}
