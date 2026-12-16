//! Lightweight `axum` HTTP control & inspection server (:8095).
//! Exposes `GET /`, `GET /health`, `GET /frame`, `GET /audio/latest`, `POST /trigger`, `POST /speak`,
//! plus robot action endpoints: `GET /robot/status`, `POST /robot/action`, `POST /robot/sequence`,
//! `POST /robot/voice-route`, `POST /robot/enable`, `POST /robot/relax`, `POST /robot/home`.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tracing::info;

use crate::config::ServerConfig;
use crate::pipeline::{PipelineError, TicketAssistantPipeline};
use crate::robot::{RobotError, RobotMode, SequenceStep, TrackMode};

#[derive(Debug, Default, Deserialize)]
struct TriggerBody {
    prompt: Option<String>,
    #[serde(default)]
    demo: bool,
    announce: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct SpeakBody {
    #[serde(default)]
    text: String,
}

#[derive(Debug, Default, Deserialize)]
struct RobotActionBody {
    #[serde(default)]
    tool: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Default, Deserialize)]
struct RobotSequenceBody {
    #[serde(default)]
    steps: Vec<SequenceStep>,
}

#[derive(Debug, Default, Deserialize)]
struct VoiceRouteBody {
    #[serde(default)]
    text: String,
    #[serde(default)]
    execute: bool,
}

#[derive(Debug, Default, Deserialize)]
struct RobotModeBody {
    #[serde(default)]
    mode: String,
}

fn no_store_json(status: StatusCode, payload: Value) -> Response {
    let mut resp = (status, Json(payload)).into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

fn no_store_bytes(status: StatusCode, content_type: &'static str, data: Vec<u8>) -> Response {
    let mut resp = (status, data).into_response();
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

async fn handle_health(State(pipeline): State<Arc<TicketAssistantPipeline>>) -> Response {
    no_store_json(StatusCode::OK, pipeline.status())
}

async fn handle_frame(State(pipeline): State<Arc<TicketAssistantPipeline>>) -> Response {
    match pipeline.camera.capture_png().await {
        Ok(frame) => no_store_bytes(StatusCode::OK, "image/png", frame.png_bytes),
        Err(e) => no_store_json(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "error": e.to_string() }),
        ),
    }
}

async fn handle_audio_latest(State(pipeline): State<Arc<TicketAssistantPipeline>>) -> Response {
    match pipeline.microphone.latest_segment() {
        Some(seg) => no_store_bytes(StatusCode::OK, "audio/wav", seg.wav_bytes),
        None => no_store_json(
            StatusCode::NOT_FOUND,
            json!({ "error": "尚未录到有效语音段" }),
        ),
    }
}

async fn handle_trigger(
    State(pipeline): State<Arc<TicketAssistantPipeline>>,
    body: Option<Json<TriggerBody>>,
) -> Response {
    let req = body.map(|b| b.0).unwrap_or_default();
    match pipeline
        .trigger_ticket_scan("http_manual", None, req.prompt, req.demo, req.announce)
        .await
    {
        Ok(record) => no_store_json(
            StatusCode::OK,
            json!({ "ok": true, "run": record.to_json() }),
        ),
        Err(PipelineError::Busy) => no_store_json(
            StatusCode::CONFLICT,
            json!({ "ok": false, "error": PipelineError::Busy.to_string() }),
        ),
        Err(e) => no_store_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({ "ok": false, "error": e.to_string() }),
        ),
    }
}

async fn handle_speak(
    State(pipeline): State<Arc<TicketAssistantPipeline>>,
    Json(body): Json<SpeakBody>,
) -> Response {
    let text = body.text.trim().to_owned();
    if text.is_empty() {
        return no_store_json(
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": "缺少 text 参数" }),
        );
    }
    match pipeline.speak_text(&text).await {
        Ok(()) => no_store_json(
            StatusCode::OK,
            json!({ "ok": true, "spoken_text": text }),
        ),
        Err(e) => no_store_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({ "ok": false, "error": e.to_string() }),
        ),
    }
}

async fn handle_robot_status(State(pipeline): State<Arc<TicketAssistantPipeline>>) -> Response {
    no_store_json(StatusCode::OK, pipeline.robot_status().await)
}

async fn handle_robot_mode_get(State(pipeline): State<Arc<TicketAssistantPipeline>>) -> Response {
    let payload = pipeline.robot_mode_info();
    let status = if payload.get("enabled").and_then(|v| v.as_bool()) == Some(true) {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    no_store_json(status, payload)
}

async fn handle_robot_mode_set(
    State(pipeline): State<Arc<TicketAssistantPipeline>>,
    Json(body): Json<RobotModeBody>,
) -> Response {
    let raw = body.mode.trim();
    if raw.is_empty() {
        return no_store_json(
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": "缺少 mode 参数（可选 work 或 leisure）" }),
        );
    }
    let Some(mode) = RobotMode::from_str_loose(raw) else {
        return no_store_json(
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": format!("无效模式：{raw}（可选 work 或 leisure）") }),
        );
    };
    match pipeline.set_robot_mode(mode).await {
        Ok(payload) => no_store_json(StatusCode::OK, payload),
        Err(RobotError::Denied(msg)) => {
            no_store_json(StatusCode::CONFLICT, json!({ "ok": false, "error": msg }))
        }
        Err(RobotError::Transport(msg)) => no_store_json(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "ok": false, "error": msg }),
        ),
    }
}

async fn handle_robot_action(
    State(pipeline): State<Arc<TicketAssistantPipeline>>,
    Json(body): Json<RobotActionBody>,
) -> Response {
    let tool = body.tool.trim().to_owned();
    if tool.is_empty() {
        return no_store_json(
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": "缺少 tool 参数" }),
        );
    }
    let args = if body.arguments.is_null() {
        json!({})
    } else {
        body.arguments
    };
    match pipeline.execute_robot_tool(&tool, &args).await {
        Ok(rec) => no_store_json(
            StatusCode::OK,
            json!({ "ok": true, "execution": rec }),
        ),
        Err(RobotError::Denied(msg)) => no_store_json(
            StatusCode::CONFLICT,
            json!({ "ok": false, "error": msg }),
        ),
        Err(RobotError::Transport(msg)) => no_store_json(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "ok": false, "error": msg }),
        ),
    }
}

async fn handle_robot_sequence(
    State(pipeline): State<Arc<TicketAssistantPipeline>>,
    Json(body): Json<RobotSequenceBody>,
) -> Response {
    if body.steps.is_empty() {
        return no_store_json(
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": "缺少 steps 动作序列数组" }),
        );
    }
    match pipeline.execute_robot_sequence(&body.steps).await {
        Ok(rec) => no_store_json(StatusCode::OK, json!({ "ok": true, "execution": rec })),
        Err(RobotError::Denied(msg)) => {
            no_store_json(StatusCode::CONFLICT, json!({ "ok": false, "error": msg }))
        }
        Err(RobotError::Transport(msg)) => no_store_json(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "ok": false, "error": msg }),
        ),
    }
}

async fn handle_robot_voice_route(
    State(pipeline): State<Arc<TicketAssistantPipeline>>,
    Json(body): Json<VoiceRouteBody>,
) -> Response {
    match pipeline.route_voice_text(&body.text, body.execute).await {
        Ok(payload) => {
            let status = if payload.get("ok").and_then(|v| v.as_bool()) == Some(false) {
                StatusCode::CONFLICT
            } else {
                StatusCode::OK
            };
            no_store_json(status, payload)
        }
        Err(msg) => {
            let status = if msg.contains("缺少") {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            };
            no_store_json(status, json!({ "ok": false, "error": msg }))
        }
    }
}

async fn handle_robot_enable(State(pipeline): State<Arc<TicketAssistantPipeline>>) -> Response {
    match pipeline.enable_robot_motion().await {
        Ok(rec) => no_store_json(StatusCode::OK, json!({ "ok": true, "execution": rec })),
        Err(RobotError::Denied(msg)) => {
            no_store_json(StatusCode::CONFLICT, json!({ "ok": false, "error": msg }))
        }
        Err(RobotError::Transport(msg)) => no_store_json(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "ok": false, "error": msg }),
        ),
    }
}

async fn handle_robot_relax(State(pipeline): State<Arc<TicketAssistantPipeline>>) -> Response {
    match pipeline.relax_robot_motion().await {
        Ok(rec) => no_store_json(StatusCode::OK, json!({ "ok": true, "execution": rec })),
        Err(RobotError::Denied(msg)) => {
            no_store_json(StatusCode::CONFLICT, json!({ "ok": false, "error": msg }))
        }
        Err(RobotError::Transport(msg)) => no_store_json(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "ok": false, "error": msg }),
        ),
    }
}

async fn handle_robot_home(State(pipeline): State<Arc<TicketAssistantPipeline>>) -> Response {
    match pipeline.operator_home().await {
        Ok(res) => no_store_json(StatusCode::OK, json!({ "ok": true, "result": res })),
        Err(RobotError::Denied(msg)) => {
            no_store_json(StatusCode::CONFLICT, json!({ "ok": false, "error": msg }))
        }
        Err(RobotError::Transport(msg)) => no_store_json(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "ok": false, "error": msg }),
        ),
    }
}

async fn handle_robot_track_status(
    State(pipeline): State<Arc<TicketAssistantPipeline>>,
) -> Response {
    no_store_json(StatusCode::OK, pipeline.tracker_status())
}

async fn handle_robot_track_start(
    State(pipeline): State<Arc<TicketAssistantPipeline>>,
    body: axum::body::Bytes,
) -> Response {
    let payload: Value = if body.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(_) => {
                return no_store_json(
                    StatusCode::BAD_REQUEST,
                    json!({ "ok": false, "error": "请求体必须为合法 JSON" }),
                );
            }
        }
    };
    let mode_raw = payload
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("eye");
    let Some(mode) = TrackMode::from_str_loose(mode_raw) else {
        return no_store_json(
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": format!("无效追踪模式：{mode_raw}（可选 eye、come 或 follow）") }),
        );
    };
    match pipeline.start_visual_tracking(mode).await {
        Ok(rec) => no_store_json(StatusCode::OK, json!({ "ok": true, "execution": rec })),
        Err(RobotError::Denied(msg)) => {
            no_store_json(StatusCode::CONFLICT, json!({ "ok": false, "error": msg }))
        }
        Err(RobotError::Transport(msg)) => no_store_json(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "ok": false, "error": msg }),
        ),
    }
}

async fn handle_robot_track_stop(
    State(pipeline): State<Arc<TicketAssistantPipeline>>,
) -> Response {
    let rec = pipeline.stop_visual_tracking("HTTP 手动停止追踪").await;
    no_store_json(StatusCode::OK, json!({ "ok": true, "execution": rec }))
}

pub fn build_router(pipeline: Arc<TicketAssistantPipeline>) -> Router {
    Router::new()
        .route("/", get(handle_health))
        .route("/health", get(handle_health))
        .route("/frame", get(handle_frame))
        .route("/audio/latest", get(handle_audio_latest))
        .route("/trigger", post(handle_trigger))
        .route("/speak", post(handle_speak))
        .route("/robot/status", get(handle_robot_status))
        .route("/robot/mode", get(handle_robot_mode_get).post(handle_robot_mode_set))
        .route("/robot/action", post(handle_robot_action))
        .route("/robot/sequence", post(handle_robot_sequence))
        .route("/robot/voice-route", post(handle_robot_voice_route))
        .route("/robot/enable", post(handle_robot_enable))
        .route("/robot/relax", post(handle_robot_relax))
        .route("/robot/home", post(handle_robot_home))
        .route("/robot/track/status", get(handle_robot_track_status))
        .route("/robot/track/start", post(handle_robot_track_start))
        .route("/robot/track/stop", post(handle_robot_track_stop))
        .with_state(pipeline)
}

pub struct ControlHTTPServer {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: Option<JoinHandle<()>>,
}

impl ControlHTTPServer {
    pub async fn start(
        config: &ServerConfig,
        pipeline: Arc<TicketAssistantPipeline>,
    ) -> Result<Self, std::io::Error> {
        let bind_str = format!("{}:{}", config.host, config.port);
        let listener = TcpListener::bind(&bind_str).await?;
        let addr = listener.local_addr()?;
        let router = build_router(pipeline);
        let (tx, rx) = oneshot::channel::<()>();

        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });

        info!(
            "HTTP 控制接口已启动: http://{}:{} (GET /health, POST /trigger, POST /speak, GET /frame, GET /robot/status, GET/POST /robot/mode, POST /robot/action, POST /robot/voice-route)",
            addr.ip(),
            addr.port()
        );
        Ok(Self {
            addr,
            shutdown_tx: Some(tx),
            handle: Some(handle),
        })
    }

    pub fn bound_address(&self) -> SocketAddr {
        self.addr
    }

    pub async fn stop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), handle).await;
        }
    }
}
