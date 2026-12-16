//! Core async orchestration pipeline:
//! Mic VAD -> Soft Ack Chime / ASR Keyword Gate -> Parallel Cached Prompt + Camera Capture ->
//! Aliyun Bailian Agent -> V17 Lounge Distance -> TTS -> HAT Speaker (with echo suppression).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chrono::Local;
use serde_json::{Value, json};
use thiserror::Error;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

use crate::agent::{
    FlightTicketInfo, TicketRecognitionRequest, TicketRecognitionResult, TicketRecognizer,
    build_ticket_recognizer,
};
use crate::asr::{ASREngine, build_asr_engine, match_keywords};
use crate::config::AppConfig;
use crate::hardware::speaker::{decode_mp3_symphonia, unpack_wav_pcm16};
use crate::hardware::{
    CameraFrame, CameraProvider, CameraStream, MicrophoneProvider, MicrophoneStream,
    SpeakerBackend, SpeakerPlayer, SpeechSegment, TofProvider, TofStream,
    build_soft_ack_tone_pcm16,
};
use crate::lounge::{LoungeDistanceCatalog, extract_gate_from_text};
use crate::robot::{
    ActionExecutionRecord, ActionRouter, BailianActionRouter, CUSTOM_ACTIONS, ConversationTurn,
    OnTrackComplete, RobotActionGate, RobotError, RobotMode, RouteDecision, SequenceStep,
    TrackMode, TrackOutcome, VisualTracker, WORK_MODE_ALLOWED_TOOLS, WORK_MODE_BLOCKED_TOOLS,
    contains_wake_word, find_custom_action, has_explicit_robot_command_hint, is_asr_noise_or_meta,
    is_pure_wake_call, is_wake_or_noise_only, match_dismiss_chat_phrase, match_fast_robot_command,
    match_followup_robot_command, match_instant_relax_phrase, match_mode_switch_phrase,
    match_stop_tracking_phrase, match_voice_enable_phrase,
};
use crate::tts::{AudioFormat, TTSAudio, TTSEngine, TTSOptions, build_tts_engine};

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("当前正在执行机票识别或播报，请稍后再试")]
    Busy,
    #[error("{0}")]
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct RunRecord {
    pub trigger_source: String,
    pub started_at: f64,
    pub finished_at: f64,
    pub frame_count: usize,
    pub audio_bytes: usize,
    pub result: TicketRecognitionResult,
    pub spoken_text: String,
    pub speak_error: String,
}

impl RunRecord {
    pub fn to_json(&self) -> Value {
        json!({
            "trigger_source": self.trigger_source,
            "started_at": (self.started_at * 1000.0).round() / 1000.0,
            "finished_at": (self.finished_at * 1000.0).round() / 1000.0,
            "elapsed_ms": ((self.finished_at - self.started_at) * 1000.0).round() as i64,
            "frame_count": self.frame_count,
            "audio_bytes": self.audio_bytes,
            "result": self.result.to_public_json(),
            "spoken_text": self.spoken_text,
            "speak_error": self.speak_error,
        })
    }
}

#[derive(Debug, Default)]
struct PipelineState {
    phase: String,
    last_error: String,
    last_run: Option<RunRecord>,
    run_count: u64,
    last_transcript: String,
    last_keyword: String,
    last_transcript_at: f64,
    last_action: Option<ActionExecutionRecord>,
    last_action_at: f64,
}

fn is_generic_wake_keyword(kw: &str) -> bool {
    matches!(kw.trim(), "小鸭" | "识别")
}

fn effective_chat_chars(text: &str) -> usize {
    text.chars()
        .filter(|c| !c.is_whitespace() && !c.is_ascii_punctuation() && !"。！？，、；：“”‘’（）【】《》—…·".contains(*c))
        .count()
}

fn format_denied_speech(reason: &str, allow_voice_enable: bool) -> &'static str {
    if reason.contains("当前处于工作模式") {
        return "我现在是工作模式不能乱走动，说切换休闲模式就可以啦。";
    }
    if reason.contains("尚未回 HOME")
        || reason.contains("舵机力矩")
        || reason.contains("运动策略")
        || reason.contains("控制阶段")
        || reason.contains("运动模式")
    {
        if allow_voice_enable {
            "我还没有启动，请放平后说小鸭开机或小鸭使能。"
        } else {
            "我还没有站稳，请先帮我回 HOME 后再做动作。"
        }
    } else if reason.contains("实体手柄") || reason.contains("租约") {
        "手柄正在占用中，暂时不能执行这个动作。"
    } else if reason.contains("未连接") || reason.contains("无法连接") {
        "动作服务暂未连接，请稍后再试。"
    } else if reason.contains("已有动作") || reason.contains("正在执行") {
        "我正在做上一个动作，请稍等一下。"
    } else {
        "这个动作暂时无法执行。"
    }
}

fn format_mode_switch_speech(mode: RobotMode, changed: bool) -> &'static str {
    match (mode, changed) {
        (RobotMode::Work, true) => "已切换到工作模式，现在只做抬头、表情和查机票，不会乱走动啦。",
        (RobotMode::Work, false) => "我现在已经是工作模式啦。",
        (RobotMode::Leisure, true) => "已切换到休闲模式，走动、跟随和大动作全部解锁啦！",
        (RobotMode::Leisure, false) => "我现在已经是休闲模式啦。",
    }
}

fn unix_now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub struct TicketAssistantPipeline {
    pub config: AppConfig,
    pub microphone: Arc<dyn MicrophoneProvider>,
    pub camera: Arc<dyn CameraProvider>,
    pub speaker: Arc<dyn SpeakerBackend>,
    pub recognizer: Arc<dyn TicketRecognizer>,
    pub asr: Option<Arc<dyn ASREngine>>,
    pub tts: Arc<dyn TTSEngine>,
    pub lounge_catalog: Option<LoungeDistanceCatalog>,
    pub robot_gate: Option<Arc<RobotActionGate>>,
    pub action_router: Option<Arc<dyn ActionRouter>>,
    pub tof_stream: Option<Arc<TofStream>>,
    pub visual_tracker: Option<Arc<VisualTracker>>,

    state: StdMutex<PipelineState>,
    busy_lock: Mutex<()>,
    asr_lock: Mutex<()>,
    pending_voice_segment: StdMutex<Option<SpeechSegment>>,
    prompt_cache: Mutex<Option<(String, TTSAudio)>>,
    wake_ack_cache: Mutex<Option<(String, TTSAudio)>>,
    ack_tone_pcm: Vec<u8>,
    last_trigger_mono: StdMutex<Option<Instant>>,
    last_chat_react_mono: StdMutex<Option<Instant>>,
    last_wake_ack_mono: StdMutex<Option<Instant>>,
    last_listening_head_mono: StdMutex<Option<Instant>>,
    chat_window_until: StdMutex<Option<Instant>>,
    conversation_history: StdMutex<VecDeque<ConversationTurn>>,
    started: AtomicBool,
}

impl TicketAssistantPipeline {
    pub fn new(config: AppConfig) -> Result<Arc<Self>, PipelineError> {
        let microphone: Arc<dyn MicrophoneProvider> = Arc::new(
            MicrophoneStream::new(config.audio.clone())
                .map_err(|e| PipelineError::Failed(e.to_string()))?,
        );
        let camera: Arc<dyn CameraProvider> = Arc::new(CameraStream::new(config.camera.clone()));
        let speaker: Arc<dyn SpeakerBackend> = Arc::new(
            SpeakerPlayer::new(config.audio.clone())
                .map_err(|e| PipelineError::Failed(e.to_string()))?,
        );
        let recognizer = build_ticket_recognizer(config.agent.clone());
        let asr = build_asr_engine(config.asr.clone())
            .map_err(|e| PipelineError::Failed(e.to_string()))?;
        let tts = build_tts_engine(config.tts.clone())
            .map_err(|e| PipelineError::Failed(e.to_string()))?;

        let (robot_gate, action_router) = if config.robot.enabled {
            let gate = Arc::new(RobotActionGate::new(config.robot.clone()));
            let api_key = if !config.robot.router_api_key.trim().is_empty() {
                config.robot.router_api_key.clone()
            } else if !config.agent.api_key.trim().is_empty() {
                config.agent.api_key.clone()
            } else {
                config.asr.api_key.clone()
            };
            let router: Option<Arc<dyn ActionRouter>> = if !api_key.trim().is_empty() {
                Some(Arc::new(BailianActionRouter::new(
                    config.robot.clone(),
                    api_key,
                    config.agent.workspace_id.clone(),
                )))
            } else {
                warn!("已启用机器人动作模块但未配置动作路由 API Key，语音大模型动作路由不可用（仅保留 HTTP 手动动作接口）");
                None
            };
            (Some(gate), router)
        } else {
            (None, None)
        };

        Ok(Self::with_robot_components(
            config,
            microphone,
            camera,
            speaker,
            recognizer,
            asr,
            tts,
            robot_gate,
            action_router,
        ))
    }

    pub fn with_components(
        config: AppConfig,
        microphone: Arc<dyn MicrophoneProvider>,
        camera: Arc<dyn CameraProvider>,
        speaker: Arc<dyn SpeakerBackend>,
        recognizer: Arc<dyn TicketRecognizer>,
        asr: Option<Arc<dyn ASREngine>>,
        tts: Arc<dyn TTSEngine>,
    ) -> Arc<Self> {
        Self::with_robot_components(
            config, microphone, camera, speaker, recognizer, asr, tts, None, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_robot_components(
        config: AppConfig,
        microphone: Arc<dyn MicrophoneProvider>,
        camera: Arc<dyn CameraProvider>,
        speaker: Arc<dyn SpeakerBackend>,
        recognizer: Arc<dyn TicketRecognizer>,
        asr: Option<Arc<dyn ASREngine>>,
        tts: Arc<dyn TTSEngine>,
        robot_gate: Option<Arc<RobotActionGate>>,
        action_router: Option<Arc<dyn ActionRouter>>,
    ) -> Arc<Self> {
        let lounge_catalog = if config.lounge.enabled {
            let path = if config.lounge.data_path.trim().is_empty() {
                None
            } else {
                Some(Path::new(config.lounge.data_path.trim()))
            };
            Some(LoungeDistanceCatalog::from_file(
                path,
                &config.lounge.current_lounge,
                config.lounge.walk_speed_m_per_min,
            ))
        } else {
            None
        };

        let ack_tone_pcm = if config.voice_ack_cue_enabled {
            build_soft_ack_tone_pcm16(
                config.audio.speaker_sample_rate,
                config.voice_ack_cue_volume,
            )
        } else {
            Vec::new()
        };

        let (tof_stream, visual_tracker) = if let Some(gate) = &robot_gate {
            let tof = TofStream::new(&config.robot.tof_socket_path);
            let tof_dyn: Arc<dyn TofProvider> = tof.clone();
            let tracker = VisualTracker::new(Arc::clone(gate), Arc::clone(&camera), tof_dyn);
            let mic_for_tracker = Arc::clone(&microphone);
            tracker.set_on_motion_guard(Arc::new(move |moving| {
                mic_for_tracker.set_motion_noise_guard(moving);
            }));
            (Some(tof), Some(tracker))
        } else {
            (None, None)
        };

        Arc::new(Self {
            config,
            microphone,
            camera,
            speaker,
            recognizer,
            asr,
            tts,
            lounge_catalog,
            robot_gate,
            action_router,
            tof_stream,
            visual_tracker,
            state: StdMutex::new(PipelineState {
                phase: "idle".into(),
                ..Default::default()
            }),
            busy_lock: Mutex::new(()),
            asr_lock: Mutex::new(()),
            pending_voice_segment: StdMutex::new(None),
            prompt_cache: Mutex::new(None),
            wake_ack_cache: Mutex::new(None),
            ack_tone_pcm,
            last_trigger_mono: StdMutex::new(None),
            last_chat_react_mono: StdMutex::new(None),
            last_wake_ack_mono: StdMutex::new(None),
            last_listening_head_mono: StdMutex::new(None),
            chat_window_until: StdMutex::new(None),
            conversation_history: StdMutex::new(VecDeque::new()),
            started: AtomicBool::new(false),
        })
    }

    pub async fn start(self: &Arc<Self>, enable_microphone: bool) -> Result<(), PipelineError> {
        if self.started.load(Ordering::SeqCst) {
            return Ok(());
        }
        self.camera.start().await;

        if let Some(tof) = &self.tof_stream {
            tof.start();
        }
        if let Some(gate) = &self.robot_gate
            && let Err(e) = gate.refresh_catalog().await
        {
            warn!("启动时加载 robotd 动作清单失败（稍后会在收到指令时重试）: {e}");
        }

        let weak = Arc::downgrade(self);
        let rt = tokio::runtime::Handle::current();
        self.microphone.set_on_speech(Arc::new(move |seg| {
            if let Some(pipe) = weak.upgrade() {
                rt.spawn(async move {
                    pipe.handle_voice_segment(seg).await;
                });
            }
        }));
        if self.robot_gate.is_some() && self.config.robot.listening_head_up_enabled {
            let weak_start = Arc::downgrade(self);
            let rt_start = tokio::runtime::Handle::current();
            self.microphone.set_on_speech_start(Arc::new(move || {
                if let Some(pipe) = weak_start.upgrade() {
                    rt_start.spawn(async move {
                        pipe.ensure_listening_head_up(false).await;
                    });
                }
            }));
        }

        if enable_microphone {
            self.microphone
                .start()
                .await
                .map_err(|e| PipelineError::Failed(e.to_string()))?;
            self.set_phase("listening");
            if self.robot_gate.is_some() && self.config.robot.listening_head_up_enabled {
                let pipe = Arc::clone(self);
                tokio::spawn(async move {
                    pipe.ensure_listening_head_up(true).await;
                });
            }
        } else {
            self.set_phase("idle");
        }
        self.started.store(true, Ordering::SeqCst);

        if self.config.announce_before_scan && !self.config.scanning_prompt_text.trim().is_empty() {
            let pipe = Arc::clone(self);
            let prompt = self.config.scanning_prompt_text.clone();
            tokio::spawn(async move {
                match pipe.get_or_synthesize_prompt(&prompt).await {
                    Ok(Some(audio)) => {
                        info!("提示语 TTS 缓存预热完成 ({} bytes)", audio.data.len());
                    }
                    Ok(None) => {}
                    Err(e) => {
                        debug!("提示语 TTS 预热跳过（首次触发时会自动重试）: {e}");
                    }
                }
            });
        }

        if self.robot_gate.is_some() && !self.config.robot.wake_ack_text.trim().is_empty() {
            let pipe = Arc::clone(self);
            let wake_text = self.config.robot.wake_ack_text.trim().to_owned();
            tokio::spawn(async move {
                match pipe.get_or_synthesize_wake_ack(&wake_text).await {
                    Ok(Some(audio)) => {
                        info!("唤醒应答 TTS 缓存预热完成 ({:?}, {} bytes)", wake_text, audio.data.len());
                    }
                    Ok(None) => {}
                    Err(e) => {
                        debug!("唤醒应答 TTS 预热跳过: {e}");
                    }
                }
            });
        }

        Ok(())
    }

    pub async fn stop(&self) {
        if !self.started.swap(false, Ordering::SeqCst) {
            return;
        }
        if let Some(tracker) = &self.visual_tracker {
            tracker.stop("服务停止").await;
        }
        if let Some(tof) = &self.tof_stream {
            tof.stop();
        }
        self.speaker.stop_current().await;
        self.microphone.stop().await;
        self.camera.stop().await;
        self.set_phase("idle");
    }

    pub fn status(&self) -> Value {
        let (
            phase,
            last_error,
            last_run,
            run_count,
            last_transcript,
            last_keyword,
            last_ts,
            last_action,
            last_action_at,
        ) = {
            let s = self.state.lock().unwrap();
            (
                s.phase.clone(),
                s.last_error.clone(),
                s.last_run.as_ref().map(|r| r.to_json()),
                s.run_count,
                s.last_transcript.clone(),
                s.last_keyword.clone(),
                s.last_transcript_at,
                s.last_action.clone(),
                s.last_action_at,
            )
        };
        let level = self.microphone.latest_level();
        let frame = self.camera.latest_frame();
        let (lounge_enabled, cur_lounge, lounges, gate_count) = match &self.lounge_catalog {
            Some(c) => (
                true,
                c.current_lounge.clone(),
                c.lounge_ids(),
                c.gate_count(),
            ),
            None => (false, "disabled".into(), Vec::new(), 0),
        };
        let robot_summary = match &self.robot_gate {
            Some(gate) => {
                let cat = gate.catalog();
                let mode = gate.mode();
                json!({
                    "enabled": true,
                    "mode": mode.as_str(),
                    "mode_label": mode.label(),
                    "router_enabled": self.action_router.is_some(),
                    "router_model": self.action_router.as_ref().map(|r| r.model_name()).unwrap_or("disabled"),
                    "expressions_count": cat.expressions.len(),
                    "skills_count": cat.skills.len(),
                    "head_axes_count": cat.head_limits.len(),
                    "last_action": last_action,
                    "last_action_at": if last_action_at > 0.0 {
                        Some((last_action_at * 1000.0).round() / 1000.0)
                    } else {
                        None
                    },
                })
            }
            None => json!({
                "enabled": false,
                "mode": "disabled",
                "mode_label": "未启用",
                "router_enabled": false,
                "router_model": "disabled",
                "expressions_count": 0,
                "skills_count": 0,
                "head_axes_count": 0,
                "last_action": Value::Null,
                "last_action_at": Value::Null,
            }),
        };

        json!({
            "running": self.started.load(Ordering::SeqCst),
            "phase": phase,
            "run_count": run_count,
            "last_error": last_error,
            "last_run": last_run,
            "microphone": {
                "running": self.microphone.is_running(),
                "device": self.microphone.device(),
                "vad_enabled": self.config.audio.vad_enabled,
                "vad_backend": self.microphone.vad_backend(),
                "level": level.map(|l| json!({
                    "rms": l.rms,
                    "dbfs": l.dbfs,
                    "noise_floor": l.noise_floor,
                    "threshold": l.threshold,
                    "speaking": l.speaking,
                    "speech_prob": l.speech_prob,
                })),
            },
            "camera": {
                "keep_alive": self.config.camera.keep_alive,
                "capture_status": self.camera.capture_status(),
                "latest_frame": frame.map(|f| json!({
                    "width": f.width,
                    "height": f.height,
                    "bytes": f.png_bytes.len(),
                    "captured_at": (f.captured_at * 1000.0).round() / 1000.0,
                })),
            },
            "agent": {
                "active_mode": self.recognizer.active_mode(),
                "has_api_key": !self.config.agent.api_key.is_empty(),
                "has_app_id": !self.config.agent.app_id.is_empty(),
            },
            "asr": {
                "enabled": self.asr.is_some(),
                "provider": self.asr.as_ref().map(|a| a.name()).unwrap_or("disabled"),
                "keyword_required": self.config.asr.keyword_required,
                "keywords": self.config.asr.keywords,
                "last_transcript": last_transcript,
                "last_keyword": last_keyword,
                "last_transcript_at": if last_ts > 0.0 {
                    Some((last_ts * 1000.0).round() / 1000.0)
                } else {
                    None
                },
            },
            "tts": {
                "provider": self.tts.name(),
            },
            "lounge": {
                "enabled": lounge_enabled,
                "current_lounge": cur_lounge,
                "lounges": lounges,
                "gate_count": gate_count,
            },
            "robot": robot_summary,
            "config": self.config.redacted(),
        })
    }

    pub async fn robot_status(&self) -> Value {
        let Some(gate) = &self.robot_gate else {
            return json!({
                "enabled": false,
                "connected": false,
                "motion_ready": false,
                "error": "机器人动作模块未启用"
            });
        };
        if gate.catalog().is_empty() {
            let _ = gate.refresh_catalog().await;
        }
        let readiness = gate.readiness().await;
        let catalog = gate.catalog();
        let (last_action, last_action_at) = {
            let s = self.state.lock().unwrap();
            (s.last_action.clone(), s.last_action_at)
        };
        let chat_rem = self.chat_window_remaining_s();
        let mode = gate.mode();
        json!({
            "enabled": true,
            "mode": mode.as_str(),
            "mode_label": mode.label(),
            "default_mode": self.config.robot.default_mode,
            "router_enabled": self.action_router.is_some(),
            "router_model": self.action_router.as_ref().map(|r| r.model_name()).unwrap_or("disabled"),
            "chat_wake_required": self.config.robot.chat_wake_required,
            "chat_window_active": chat_rem > 0.0,
            "chat_window_remaining_s": (chat_rem * 10.0).round() / 10.0,
            "head_rad": gate.head_rad(),
            "readiness": readiness,
            "catalog": catalog,
            "custom_actions": CUSTOM_ACTIONS,
            "tracker": self.tracker_status(),
            "last_action": last_action,
            "last_action_at": if last_action_at > 0.0 {
                Some((last_action_at * 1000.0).round() / 1000.0)
            } else {
                None
            },
        })
    }

    pub fn robot_mode(&self) -> Option<RobotMode> {
        self.robot_gate.as_ref().map(|g| g.mode())
    }

    pub fn robot_mode_info(&self) -> Value {
        let Some(gate) = &self.robot_gate else {
            return json!({
                "ok": false,
                "enabled": false,
                "error": "机器人动作模块未启用"
            });
        };
        let mode = gate.mode();
        json!({
            "ok": true,
            "enabled": true,
            "mode": mode.as_str(),
            "label": mode.label(),
            "default_mode": self.config.robot.default_mode,
            "work_allowed_tools": WORK_MODE_ALLOWED_TOOLS,
            "work_blocked_tools": WORK_MODE_BLOCKED_TOOLS,
        })
    }

    pub async fn set_robot_mode(&self, mode: RobotMode) -> Result<Value, RobotError> {
        let Some(gate) = &self.robot_gate else {
            return Err(RobotError::Transport("机器人动作模块未启用".into()));
        };
        let prev = gate.set_mode(mode);
        let mut stopped_tracking = false;
        if mode == RobotMode::Work {
            gate.cancel_active_sequence();
            if let Some(t) = &self.visual_tracker
                && t.is_active()
            {
                let active_track = t.status().mode;
                if active_track.is_some_and(|tm| !mode.is_track_mode_allowed(tm)) {
                    self.stop_visual_tracking("切换至工作模式自动停止移动追踪")
                        .await;
                    stopped_tracking = true;
                }
            }
        }
        let changed = prev != mode;
        let rec = ActionExecutionRecord {
            tool: "set_robot_mode".into(),
            arguments: json!({
                "mode": mode.as_str(),
                "previous_mode": prev.as_str(),
                "changed": changed,
                "stopped_tracking": stopped_tracking,
            }),
            accepted: true,
            status: if changed {
                "mode_changed"
            } else {
                "already_in_mode"
            }
            .into(),
            message: if changed {
                format!("已切换至{}", mode.label())
            } else {
                format!("当前已处于{}", mode.label())
            },
            audible: false,
        };
        if let Ok(mut s) = self.state.lock() {
            s.last_action = Some(rec.clone());
            s.last_action_at = unix_now_f64();
        }
        Ok(json!({
            "ok": true,
            "mode": mode.as_str(),
            "label": mode.label(),
            "previous_mode": prev.as_str(),
            "changed": changed,
            "stopped_tracking": stopped_tracking,
            "execution": rec,
        }))
    }

    pub fn is_tracking_active(&self) -> bool {
        self.visual_tracker
            .as_ref()
            .is_some_and(|t| t.is_active())
    }

    pub fn tracker_status(&self) -> Value {
        match &self.visual_tracker {
            Some(t) => serde_json::to_value(t.status()).unwrap_or(Value::Null),
            None => json!({ "active": false, "phase": "disabled" }),
        }
    }

    pub async fn start_visual_tracking(
        self: &Arc<Self>,
        mode: TrackMode,
    ) -> Result<ActionExecutionRecord, RobotError> {
        let Some(tracker) = &self.visual_tracker else {
            return Err(RobotError::Transport("机器人视觉追踪模块未启用".into()));
        };
        let weak = Arc::downgrade(self);
        let rt = tokio::runtime::Handle::current();
        let on_done: OnTrackComplete = Arc::new(move |done_mode, outcome| {
            let Some(pipe) = weak.upgrade() else {
                return;
            };
            let speech = match (done_mode, outcome) {
                (TrackMode::ComeToMe, TrackOutcome::Arrived) => Some("我过来啦！"),
                (TrackMode::ComeToMe, TrackOutcome::NotFound) => Some("我转了一圈，没找到你呀。"),
                (TrackMode::FollowMe, TrackOutcome::NotFound) => Some("跟丢啦，找不到你了。"),
                _ => None,
            };
            rt.spawn(async move {
                pipe.ensure_listening_head_up(true).await;
                if let Some(line) = speech
                    && let Err(e) = pipe.speak_text(line).await
                {
                    debug!("视觉追踪状态播报失败: {e}");
                }
            });
        });

        let st = tracker.start(mode, Some(on_done)).await?;
        let tool_name = match mode {
            TrackMode::EyeTrack => "start_eye_tracking",
            TrackMode::ComeToMe => "come_to_me",
            TrackMode::FollowMe => "follow_me",
        };
        let rec = ActionExecutionRecord {
            tool: tool_name.into(),
            arguments: json!({ "mode": mode, "status": st }),
            accepted: true,
            status: "started".into(),
            message: format!("已启动{}", mode.label()),
            audible: false,
        };
        if let Ok(mut s) = self.state.lock() {
            s.last_action = Some(rec.clone());
            s.last_action_at = unix_now_f64();
        }
        Ok(rec)
    }

    pub async fn stop_visual_tracking(&self, reason: &str) -> ActionExecutionRecord {
        let stopped = match &self.visual_tracker {
            Some(t) => t.stop(reason).await,
            None => false,
        };
        if stopped {
            self.ensure_listening_head_up(true).await;
        }
        let rec = ActionExecutionRecord {
            tool: "stop_tracking".into(),
            arguments: json!({ "reason": reason, "was_active": stopped }),
            accepted: true,
            status: if stopped { "stopped" } else { "already_idle" }.into(),
            message: if stopped {
                "已停止视觉追踪".into()
            } else {
                "当前未处于视觉追踪状态".into()
            },
            audible: false,
        };
        if let Ok(mut s) = self.state.lock() {
            s.last_action = Some(rec.clone());
            s.last_action_at = unix_now_f64();
        }
        rec
    }

    pub async fn execute_robot_tool(
        &self,
        tool: &str,
        args: &Value,
    ) -> Result<ActionExecutionRecord, RobotError> {
        let Some(gate) = &self.robot_gate else {
            return Err(RobotError::Transport("机器人动作模块未启用".into()));
        };
        if tool == "set_robot_mode" {
            let raw_mode = args
                .get("mode")
                .and_then(|v| v.as_str())
                .ok_or_else(|| RobotError::Denied("缺少 mode 参数（可选 work 或 leisure）".into()))?;
            let target = RobotMode::from_str_loose(raw_mode).ok_or_else(|| {
                RobotError::Denied(format!("无效模式：{raw_mode}（可选 work 或 leisure）"))
            })?;
            let payload = self.set_robot_mode(target).await?;
            let rec: ActionExecutionRecord = serde_json::from_value(payload["execution"].clone())
                .unwrap_or_else(|_| ActionExecutionRecord {
                    tool: "set_robot_mode".into(),
                    arguments: json!({ "mode": target.as_str() }),
                    accepted: true,
                    status: "mode_changed".into(),
                    message: format!("已切换至{}", target.label()),
                    audible: false,
                });
            return Ok(rec);
        }
        if let Err(e) = gate.check_tool_allowed(tool, args) {
            if let Ok(mut s) = self.state.lock() {
                s.last_action = Some(ActionExecutionRecord {
                    tool: tool.to_owned(),
                    arguments: args.clone(),
                    accepted: false,
                    status: "denied".into(),
                    message: e.to_string(),
                    audible: false,
                });
                s.last_action_at = unix_now_f64();
                s.last_error = e.to_string();
            }
            return Err(e);
        }
        if let Some(t) = &self.visual_tracker
            && t.is_active()
        {
            t.stop("切换到新机器人动作").await;
        }
        let _busy = self
            .busy_lock
            .try_lock()
            .map_err(|_| RobotError::Denied("当前正在执行机票识别或其他动作，请稍后再试".into()))?;

        let prev_phase = self.get_phase();
        self.set_phase("acting");
        let (res, audible) = if tool == "run_sequence" {
            match RobotActionGate::parse_sequence_steps(args) {
                Ok(steps) => {
                    let r = gate
                        .execute_sequence(&steps, |suppress| {
                            if suppress {
                                self.microphone.begin_suppress();
                            } else {
                                self.microphone.end_suppress(None);
                            }
                        })
                        .await;
                    let aud = r.as_ref().map(|rec| rec.audible).unwrap_or(false);
                    (r, aud)
                }
                Err(e) => (Err(e), false),
            }
        } else {
            let sync_speech_spec = if tool == "perform_custom_action" {
                args.get("action")
                    .and_then(|v| v.as_str())
                    .and_then(find_custom_action)
                    .and_then(|s| s.sync_speech)
            } else {
                None
            };

            let (r, audible) = if let Some(speech_spec) = sync_speech_spec {
                if gate.readiness().await.motion_ready {
                    let opts = TTSOptions {
                        voice: speech_spec.voice.map(str::to_owned),
                        rate: speech_spec.rate.map(str::to_owned),
                        pitch: speech_spec.pitch.map(str::to_owned),
                        volume: speech_spec.volume.map(str::to_owned),
                    };
                    let pre_audio = match self
                        .tts
                        .synthesize_with_options(speech_spec.text, &opts)
                        .await
                    {
                        Ok(a) => Some(a),
                        Err(e) => {
                            warn!("自定义动作同步台词 TTS 合成失败（仅执行动作）: {e}");
                            None
                        }
                    };
                    if let Some(audio) = pre_audio {
                        self.microphone.begin_suppress();
                        let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
                        let delay_ms = speech_spec.delay_ms;
                        let motion_fut = async {
                            let res = gate.execute_tool(tool, args).await;
                            if res.is_err() {
                                let _ = cancel_tx.send(());
                            }
                            res
                        };
                        let audio_fut = async {
                            tokio::select! {
                                _ = cancel_rx => {
                                    self.speaker.stop_current().await;
                                }
                                _ = async {
                                    if delay_ms > 0 {
                                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                                    }
                                    if let Err(e) = self.play_tts_with_lip_sync(&audio).await {
                                        debug!("自定义动作同步台词对口型播放失败: {e}");
                                    }
                                } => {}
                            }
                        };
                        let (r, _) = tokio::join!(motion_fut, audio_fut);
                        self.microphone.end_suppress(None);
                        (r, true)
                    } else {
                        (gate.execute_tool(tool, args).await, false)
                    }
                } else {
                    (gate.execute_tool(tool, args).await, false)
                }
            } else {
                let aud = gate.is_tool_audible(tool, args);
                let walks = tool == "walk_short";
                if aud {
                    self.microphone.begin_suppress();
                }
                if walks {
                    self.microphone.set_motion_noise_guard(true);
                }
                let r = gate.execute_tool(tool, args).await;
                if walks {
                    self.microphone.set_motion_noise_guard(false);
                }
                if aud {
                    self.microphone.end_suppress(None);
                }
                (r, aud)
            };

            if r.is_ok()
                && tool == "perform_custom_action"
                && let Some(speech) = args
                    .get("action")
                    .and_then(|v| v.as_str())
                    .and_then(find_custom_action)
                    .and_then(|s| s.epilogue_speech)
                && let Err(se) = self.speak_text(speech).await
            {
                debug!("自定义动作结束播报失败: {se}");
            }
            (r, audible)
        };

        let record_for_state = match &res {
            Ok(rec) => rec.clone(),
            Err(e) => ActionExecutionRecord {
                tool: tool.to_owned(),
                arguments: args.clone(),
                accepted: false,
                status: "denied".into(),
                message: e.to_string(),
                audible,
            },
        };
        {
            let mut s = self.state.lock().unwrap();
            s.last_action = Some(record_for_state);
            s.last_action_at = unix_now_f64();
            if let Err(ref e) = res {
                s.last_error = e.to_string();
            }
        }
        let next_phase = if self.microphone.is_running() {
            "listening".into()
        } else if prev_phase != "acting" {
            prev_phase
        } else {
            "idle".into()
        };
        self.set_phase(&next_phase);
        res
    }

    pub async fn execute_robot_sequence(
        &self,
        steps: &[SequenceStep],
    ) -> Result<ActionExecutionRecord, RobotError> {
        self.execute_robot_tool("run_sequence", &json!({ "steps": steps }))
            .await
    }

    pub async fn route_voice_text(
        self: &Arc<Self>,
        text: &str,
        execute: bool,
    ) -> Result<Value, String> {
        let cleaned = text.trim();
        if cleaned.is_empty() {
            return Err("缺少 text 参数".into());
        }
        let Some(gate) = &self.robot_gate else {
            return Err("机器人动作模块未启用".into());
        };
        let Some(router) = &self.action_router else {
            return Err("百炼大模型动作路由器未启用（缺少 DASHSCOPE_API_KEY）".into());
        };
        if gate.catalog().is_empty() {
            let _ = gate.refresh_catalog().await;
        }
        let catalog = gate.catalog();
        if match_instant_relax_phrase(cleaned) {
            let mut resp = json!({
                "ok": true,
                "text": cleaned,
                "fast_path": true,
                "decision": "robot_action",
                "tool": "relax_robot",
                "arguments": {},
                "executed": false,
            });
            if execute {
                match self.relax_robot_motion().await {
                    Ok(rec) => {
                        resp["executed"] = json!(true);
                        resp["execution"] = serde_json::to_value(&rec).unwrap_or(Value::Null);
                    }
                    Err(e) => {
                        resp["ok"] = json!(false);
                        resp["error"] = json!(e.to_string());
                    }
                }
            }
            return Ok(resp);
        }

        if let Some(target_mode) = match_mode_switch_phrase(cleaned) {
            let mut resp = json!({
                "ok": true,
                "text": cleaned,
                "fast_path": true,
                "decision": "robot_action",
                "tool": "set_robot_mode",
                "arguments": { "mode": target_mode.as_str() },
                "executed": false,
            });
            if execute {
                match self.set_robot_mode(target_mode).await {
                    Ok(info) => {
                        resp["executed"] = json!(true);
                        resp["mode"] = info["mode"].clone();
                        resp["label"] = info["label"].clone();
                        resp["execution"] = info["execution"].clone();
                    }
                    Err(e) => {
                        resp["ok"] = json!(false);
                        resp["error"] = json!(e.to_string());
                    }
                }
            }
            return Ok(resp);
        }

        if is_wake_or_noise_only(cleaned) {
            return Ok(json!({
                "ok": true,
                "text": cleaned,
                "fast_path": true,
                "decision": "stay_silent",
                "executed": false,
            }));
        }

        let fast_keywords: Vec<String> = self
            .config
            .asr
            .keywords
            .iter()
            .filter(|kw| !is_generic_wake_keyword(kw))
            .cloned()
            .collect();
        if let Some(kw) = match_keywords(cleaned, &fast_keywords) {
            let mut resp = json!({
                "ok": true,
                "text": cleaned,
                "fast_path": true,
                "matched_keyword": kw,
                "decision": "scan_ticket",
                "executed": false,
            });
            if execute {
                match self
                    .trigger_ticket_scan(
                        &format!("http_voice_route:{kw}"),
                        None,
                        Some(format!(
                            "用户语音指令：「{cleaned}」。请从相机画面中提取机票或登机牌信息并简短中文播报。"
                        )),
                        false,
                        None,
                    )
                    .await
                {
                    Ok(rec) => {
                        resp["executed"] = json!(true);
                        resp["run"] = rec.to_json();
                    }
                    Err(e) => {
                        resp["ok"] = json!(false);
                        resp["error"] = json!(e.to_string());
                    }
                }
            }
            return Ok(resp);
        }

        let (last_act, last_age) = self.last_action_snapshot();
        if let Some((tool, arguments)) =
            match_followup_robot_command(cleaned, last_act.as_ref(), last_age).or_else(|| {
                match_fast_robot_command(
                    cleaned,
                    self.is_tracking_active(),
                    self.config.robot.allow_voice_enable,
                )
            })
        {
            let mut resp = json!({
                "ok": true,
                "text": cleaned,
                "fast_path": true,
                "decision": "robot_action",
                "tool": tool,
                "arguments": arguments,
                "executed": false,
            });
            if execute {
                let exec_res = match tool.as_str() {
                    "enable_robot" => {
                        if !self.config.robot.allow_voice_enable
                            || !match_voice_enable_phrase(cleaned)
                        {
                            Err(RobotError::Denied(
                                "语音使能双保险拦截：原话未命中明确使能口令或已关闭语音使能"
                                    .into(),
                            ))
                        } else {
                            self.enable_robot_motion().await
                        }
                    }
                    "relax_robot" => self.relax_robot_motion().await,
                    "start_eye_tracking" => {
                        self.start_visual_tracking(TrackMode::EyeTrack).await
                    }
                    "come_to_me" => self.start_visual_tracking(TrackMode::ComeToMe).await,
                    "follow_me" => self.start_visual_tracking(TrackMode::FollowMe).await,
                    "stop_tracking" => {
                        Ok(self.stop_visual_tracking("HTTP 路由停止追踪").await)
                    }
                    _ => self.execute_robot_tool(&tool, &arguments).await,
                };
                match exec_res {
                    Ok(rec) => {
                        resp["executed"] = json!(true);
                        resp["execution"] = serde_json::to_value(&rec).unwrap_or(Value::Null);
                    }
                    Err(e) => {
                        resp["ok"] = json!(false);
                        resp["executed"] = json!(false);
                        resp["error"] = json!(e.to_string());
                    }
                }
            }
            return Ok(resp);
        }

        let history = self.recent_turns();
        let decision = router
            .route_with_mode(cleaned, &catalog, gate.head_rad(), &history, true, gate.mode())
            .await
            .map_err(|e| e.to_string())?;
        match decision {
            RouteDecision::StaySilent { latency_ms } => Ok(json!({
                "ok": true,
                "text": cleaned,
                "fast_path": false,
                "router_model": router.model_name(),
                "latency_ms": latency_ms,
                "decision": "stay_silent",
                "executed": false,
            })),
            RouteDecision::ScanTicket { user_prompt } => {
                let mut resp = json!({
                    "ok": true,
                    "text": cleaned,
                    "fast_path": false,
                    "router_model": router.model_name(),
                    "decision": "scan_ticket",
                    "executed": false,
                });
                if execute {
                    match self
                        .trigger_ticket_scan("http_voice_route:llm", None, Some(user_prompt), false, None)
                        .await
                    {
                        Ok(rec) => {
                            resp["executed"] = json!(true);
                            resp["run"] = rec.to_json();
                        }
                        Err(e) => {
                            resp["ok"] = json!(false);
                            resp["error"] = json!(e.to_string());
                        }
                    }
                }
                Ok(resp)
            }
            RouteDecision::RobotAction {
                tool,
                arguments,
                latency_ms,
            } => {
                let mut resp = json!({
                    "ok": true,
                    "text": cleaned,
                    "fast_path": false,
                    "router_model": router.model_name(),
                    "latency_ms": latency_ms,
                    "decision": "robot_action",
                    "tool": tool,
                    "arguments": arguments,
                    "executed": false,
                });
                if execute {
                    let exec_res = match tool.as_str() {
                        "enable_robot" => {
                            if !self.config.robot.allow_voice_enable
                                || !match_voice_enable_phrase(cleaned)
                            {
                                Err(RobotError::Denied(
                                    "语音使能双保险拦截：原话未命中明确使能口令或已关闭语音使能"
                                        .into(),
                                ))
                            } else {
                                self.enable_robot_motion().await
                            }
                        }
                        "relax_robot" => self.relax_robot_motion().await,
                        "start_eye_tracking" => {
                            self.start_visual_tracking(TrackMode::EyeTrack).await
                        }
                        "come_to_me" => self.start_visual_tracking(TrackMode::ComeToMe).await,
                        "follow_me" => self.start_visual_tracking(TrackMode::FollowMe).await,
                        "stop_tracking" => {
                            Ok(self.stop_visual_tracking("HTTP 路由停止追踪").await)
                        }
                        "reply_and_react" => {
                            self.execute_reply_and_react(gate, cleaned, &arguments).await
                        }
                        "set_robot_mode" => self.execute_robot_tool(&tool, &arguments).await,
                        _ => self.execute_robot_tool(&tool, &arguments).await,
                    };
                    match exec_res {
                        Ok(rec) => {
                            resp["executed"] = json!(true);
                            resp["execution"] = serde_json::to_value(&rec).unwrap_or(Value::Null);
                        }
                        Err(e) => {
                            resp["ok"] = json!(false);
                            resp["executed"] = json!(false);
                            resp["error"] = json!(e.to_string());
                        }
                    }
                }
                Ok(resp)
            }
        }
    }

    pub async fn operator_relax(&self) -> Result<Value, RobotError> {
        let Some(gate) = &self.robot_gate else {
            return Err(RobotError::Transport("机器人动作模块未启用".into()));
        };
        gate.operator_relax().await
    }

    pub async fn operator_home(&self) -> Result<Value, RobotError> {
        let Some(gate) = &self.robot_gate else {
            return Err(RobotError::Transport("机器人动作模块未启用".into()));
        };
        gate.operator_home().await
    }

    /// Full two-step gamepad-free enable (`robot.init` + wait `homed` + `robot.enable(on=true)`).
    pub async fn enable_robot_motion(&self) -> Result<ActionExecutionRecord, RobotError> {
        let Some(gate) = &self.robot_gate else {
            return Err(RobotError::Transport("机器人动作模块未启用".into()));
        };
        let _busy = self
            .busy_lock
            .try_lock()
            .map_err(|_| RobotError::Denied("当前正在执行其他任务，请稍后再试".into()))?;

        let prev_phase = self.get_phase();
        self.set_phase("enabling");
        let res = gate.enable_motion().await;
        if res.is_ok() {
            self.ensure_listening_head_up(true).await;
        }
        let record = match &res {
            Ok(rec) => rec.clone(),
            Err(e) => ActionExecutionRecord {
                tool: "enable_robot".into(),
                arguments: json!({}),
                accepted: false,
                status: "denied".into(),
                message: e.to_string(),
                audible: false,
            },
        };
        {
            let mut s = self.state.lock().unwrap();
            s.last_action = Some(record);
            s.last_action_at = unix_now_f64();
            if let Err(ref e) = res {
                s.last_error = e.to_string();
            }
        }
        let next_phase = if self.microphone.is_running() {
            "listening".into()
        } else if prev_phase != "enabling" {
            prev_phase
        } else {
            "idle".into()
        };
        self.set_phase(&next_phase);
        res
    }

    /// Immediate emergency torque-off (`robot.relax`), never blocked by `busy_lock`.
    pub async fn relax_robot_motion(&self) -> Result<ActionExecutionRecord, RobotError> {
        if let Some(t) = &self.visual_tracker
            && t.is_active()
        {
            t.stop("急停卸力中断追踪").await;
        }
        let Some(gate) = &self.robot_gate else {
            return Err(RobotError::Transport("机器人动作模块未启用".into()));
        };
        let res = gate.relax_motion().await;
        let record = match &res {
            Ok(rec) => rec.clone(),
            Err(e) => ActionExecutionRecord {
                tool: "relax_robot".into(),
                arguments: json!({}),
                accepted: false,
                status: "denied".into(),
                message: e.to_string(),
                audible: false,
            },
        };
        {
            let mut s = self.state.lock().unwrap();
            s.last_action = Some(record);
            s.last_action_at = unix_now_f64();
        }
        res
    }

    async fn play_tts_with_lip_sync(&self, audio: &TTSAudio) -> Result<(), String> {
        let want_lip_sync =
            self.robot_gate.is_some() && self.config.robot.speech_mouth_enabled;
        if !want_lip_sync {
            return self
                .speaker
                .play_audio(
                    &audio.data,
                    audio.format,
                    Some(audio.sample_rate),
                    Some(audio.channels),
                )
                .await
                .map_err(|e| e.to_string());
        }

        // Decode MP3 once so Symphonia isn't invoked twice and lip-sync aligns with ALSA start.
        let (play_bytes, play_fmt, play_rate, play_ch, pcm_for_mouth) = match audio.format {
            AudioFormat::Mp3 => {
                let mp3_owned = audio.data.clone();
                match tokio::task::spawn_blocking(move || decode_mp3_symphonia(&mp3_owned)).await {
                    Ok(Ok((pcm, rate, ch))) => {
                        let mouth_pcm = pcm.clone();
                        (pcm, AudioFormat::Pcm, rate, ch, Some((mouth_pcm, rate, ch)))
                    }
                    _ => (
                        audio.data.clone(),
                        AudioFormat::Mp3,
                        audio.sample_rate,
                        audio.channels,
                        None,
                    ),
                }
            }
            AudioFormat::Wav => {
                let mouth = unpack_wav_pcm16(&audio.data).ok();
                (
                    audio.data.clone(),
                    AudioFormat::Wav,
                    audio.sample_rate,
                    audio.channels,
                    mouth,
                )
            }
            AudioFormat::Pcm => (
                audio.data.clone(),
                AudioFormat::Pcm,
                audio.sample_rate,
                audio.channels,
                Some((audio.data.clone(), audio.sample_rate, audio.channels)),
            ),
        };

        let mouth_handle = if let (Some(gate), Some((pcm, rate, ch))) =
            (&self.robot_gate, &pcm_for_mouth)
        {
            gate.start_speech_mouth_sync(pcm, *rate, *ch).await
        } else {
            None
        };

        let res = self
            .speaker
            .play_audio(&play_bytes, play_fmt, Some(play_rate), Some(play_ch))
            .await
            .map_err(|e| e.to_string());

        if let Some(handle) = mouth_handle {
            handle.finish().await;
        }
        res
    }

    async fn get_or_synthesize_wake_ack(&self, text: &str) -> Result<Option<TTSAudio>, String> {
        let cleaned = text.trim();
        if cleaned.is_empty() {
            return Ok(None);
        }
        {
            let guard = self.wake_ack_cache.lock().await;
            if let Some((cached_text, audio)) = guard.as_ref()
                && cached_text == cleaned
            {
                return Ok(Some(audio.clone()));
            }
        }
        let audio = self
            .tts
            .synthesize(cleaned)
            .await
            .map_err(|e| e.to_string())?;
        let mut guard = self.wake_ack_cache.lock().await;
        *guard = Some((cleaned.to_owned(), audio.clone()));
        Ok(Some(audio))
    }

    async fn play_cached_wake_ack(&self) {
        let wake_text = self.config.robot.wake_ack_text.trim().to_owned();
        if wake_text.is_empty() {
            return;
        }
        if let Ok(slot) = self.last_wake_ack_mono.lock()
            && let Some(prev) = *slot
            && prev.elapsed() < Duration::from_millis(3500)
        {
            return;
        }
        if let Ok(mut slot) = self.last_wake_ack_mono.lock() {
            *slot = Some(Instant::now());
        }
        if let Ok(Some(audio)) = self.get_or_synthesize_wake_ack(&wake_text).await {
            self.microphone.begin_suppress();
            let _ = self.play_tts_with_lip_sync(&audio).await;
            self.microphone.end_suppress(Some(0.35));
        }
    }

    async fn ensure_listening_head_up_with_roll(&self, force: bool, roll_rad: f64) {
        if !self.config.robot.listening_head_up_enabled || self.is_tracking_active() {
            return;
        }
        let Some(gate) = &self.robot_gate else {
            return;
        };
        if !force
            && roll_rad.abs() < 1e-3
            && let Ok(slot) = self.last_listening_head_mono.lock()
            && let Some(prev) = *slot
            && prev.elapsed() < Duration::from_millis(2500)
        {
            return;
        }
        if gate.apply_listening_head_pose_with_roll(roll_rad).await
            && let Ok(mut slot) = self.last_listening_head_mono.lock()
        {
            *slot = Some(Instant::now());
        }
    }

    async fn ensure_listening_head_up(&self, force: bool) {
        self.ensure_listening_head_up_with_roll(force, 0.0).await;
    }

    fn chat_window_remaining_s(&self) -> f64 {
        let now = Instant::now();
        self.chat_window_until
            .lock()
            .ok()
            .and_then(|slot| *slot)
            .and_then(|until| until.checked_duration_since(now))
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }

    fn is_chat_window_active(&self) -> bool {
        self.chat_window_remaining_s() > 0.0
    }

    fn refresh_chat_window(&self) {
        let secs = self.config.robot.chat_window_s;
        if secs <= 0.0 {
            return;
        }
        let dur = Duration::from_secs_f64(secs.clamp(1.0, 300.0));
        if let Ok(mut slot) = self.chat_window_until.lock() {
            *slot = Some(Instant::now() + dur);
        }
    }

    fn close_chat_window(&self) {
        if let Ok(mut slot) = self.chat_window_until.lock() {
            *slot = None;
        }
    }

    fn record_turn(&self, user: &str, assistant: &str) {
        let max_turns = self.config.robot.context_turns;
        if max_turns == 0 {
            return;
        }
        let ttl = Duration::from_secs_f64(self.config.robot.context_ttl_s.max(5.0));
        if let Ok(mut hist) = self.conversation_history.lock() {
            while let Some(front) = hist.front() {
                if front.at.elapsed() > ttl {
                    hist.pop_front();
                } else {
                    break;
                }
            }
            hist.push_back(ConversationTurn {
                user: user.trim().to_owned(),
                assistant: assistant.trim().to_owned(),
                at: Instant::now(),
            });
            while hist.len() > max_turns {
                hist.pop_front();
            }
        }
    }

    fn recent_turns(&self) -> Vec<ConversationTurn> {
        let max_turns = self.config.robot.context_turns;
        if max_turns == 0 {
            return Vec::new();
        }
        let ttl = Duration::from_secs_f64(self.config.robot.context_ttl_s.max(5.0));
        self.conversation_history
            .lock()
            .map(|h| {
                h.iter()
                    .filter(|t| t.at.elapsed() <= ttl)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    fn last_action_snapshot(&self) -> (Option<ActionExecutionRecord>, f64) {
        let Ok(s) = self.state.lock() else {
            return (None, f64::INFINITY);
        };
        if s.last_action_at <= 0.0 {
            return (None, f64::INFINITY);
        }
        let age = (unix_now_f64() - s.last_action_at).max(0.0);
        (s.last_action.clone(), age)
    }

    async fn execute_reply_and_react(
        &self,
        gate: &Arc<RobotActionGate>,
        transcript: &str,
        arguments: &Value,
    ) -> Result<ActionExecutionRecord, RobotError> {
        let raw_speech = arguments
            .get("speech")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let speech: String = raw_speech
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(80)
            .collect();
        let emotion = arguments
            .get("emotion")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|e| !e.is_empty())
            .map(str::to_owned);

        if speech.is_empty() {
            return Err(RobotError::Denied("reply_and_react 缺少回复文本".into()));
        }

        let summary = match &emotion {
            Some(em) => format!("{speech} [表情:{em}]"),
            None => speech.clone(),
        };
        self.record_turn(transcript, &summary);

        // During active tracking (EyeTrack / FollowMe), keep visual lock uninterrupted and
        // speak with real-time beak lip-sync!
        // When `listening_head_up_enabled` is true, keep the head lifted UP looking at the speaker
        // throughout the entire spoken reply (optionally with a cute upward-looking head_roll tilt)
        // instead of letting `robotd` built-in `emotion_silent_*` drag the head down to neutral!
        if !self.is_tracking_active()
            && self.config.robot.listening_head_up_enabled
            && gate.readiness().await.motion_ready
        {
            let roll_rad = match emotion.as_deref() {
                Some("curious" | "mmh") => -0.22,
                Some("excited" | "laugh" | "mock") => 0.18,
                Some("sad" | "defiant") => 0.22,
                _ => 0.0,
            };
            let (tts_res, _) = tokio::join!(
                self.tts.synthesize(&speech),
                self.ensure_listening_head_up_with_roll(true, roll_rad),
            );
            match tts_res {
                Ok(audio) => {
                    let prev_phase = self.get_phase();
                    self.set_phase("speaking");
                    self.microphone.begin_suppress();
                    if let Err(e) = self.play_tts_with_lip_sync(&audio).await {
                        debug!("口语对话播报失败: {e}");
                    }
                    self.microphone.end_suppress(None);
                    let next_phase = if self.microphone.is_running() {
                        "listening".into()
                    } else if prev_phase != "speaking" {
                        prev_phase
                    } else {
                        "idle".into()
                    };
                    self.set_phase(&next_phase);
                }
                Err(e) => debug!("口语对话 TTS 合成失败: {e}"),
            }
            if roll_rad.abs() > 1e-3 {
                self.ensure_listening_head_up(true).await;
            }
        } else if !self.is_tracking_active()
            && let Some(em) = emotion.as_deref()
            && gate.readiness().await.motion_ready
        {
            let react_args = json!({ "emotion": em, "silent": true });
            let speak_fut = self.speak_text(&speech);
            let react_fut = self.execute_robot_tool("chat_react", &react_args);
            let (sr, _) = tokio::join!(speak_fut, react_fut);
            if let Err(e) = sr {
                debug!("口语对话播报失败: {e}");
            }
        } else if let Err(e) = self.speak_text(&speech).await {
            debug!("口语对话播报失败: {e}");
        }

        let rec = ActionExecutionRecord {
            tool: "reply_and_react".into(),
            arguments: arguments.clone(),
            accepted: true,
            status: "spoken".into(),
            message: summary,
            audible: true,
        };
        if let Ok(mut s) = self.state.lock() {
            s.last_action = Some(rec.clone());
            s.last_action_at = unix_now_f64();
        }
        Ok(rec)
    }

    pub async fn speak_text(&self, text: &str) -> Result<(), PipelineError> {
        let cleaned: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.is_empty() {
            return Ok(());
        }
        let prev_phase = self.get_phase();
        self.set_phase("speaking");
        self.microphone.begin_suppress();
        let res = async {
            let (tts_res, _) = tokio::join!(
                self.tts.synthesize(&cleaned),
                self.ensure_listening_head_up(true),
            );
            let audio = tts_res.map_err(|e| PipelineError::Failed(e.to_string()))?;
            self.play_tts_with_lip_sync(&audio)
                .await
                .map_err(PipelineError::Failed)
        }
        .await;
        self.microphone.end_suppress(None);
        let next_phase = if self.microphone.is_running() {
            "listening".into()
        } else if prev_phase != "speaking" {
            prev_phase
        } else {
            "idle".into()
        };
        self.set_phase(&next_phase);
        res
    }

    async fn get_or_synthesize_prompt(&self, text: &str) -> Result<Option<TTSAudio>, String> {
        let cleaned: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.is_empty() {
            return Ok(None);
        }
        let mut cache = self.prompt_cache.lock().await;
        if let Some((cached_text, cached_audio)) = cache.as_ref()
            && cached_text == &cleaned
        {
            return Ok(Some(cached_audio.clone()));
        }
        let audio = self
            .tts
            .synthesize(&cleaned)
            .await
            .map_err(|e| e.to_string())?;
        *cache = Some((cleaned, audio.clone()));
        Ok(Some(audio))
    }

    async fn play_cached_prompt(&self, text: &str) -> Result<(), String> {
        let (audio_res, _) = tokio::join!(
            self.get_or_synthesize_prompt(text),
            self.ensure_listening_head_up(true),
        );
        let Some(audio) = audio_res? else {
            return Ok(());
        };
        self.microphone.begin_suppress();
        let res = self.play_tts_with_lip_sync(&audio).await;
        self.microphone.end_suppress(None);
        res
    }

    async fn play_voice_ack_cue(&self) {
        if self.ack_tone_pcm.is_empty() {
            return;
        }
        self.microphone.begin_suppress();
        if let Err(e) = self
            .speaker
            .play_audio(
                &self.ack_tone_pcm,
                AudioFormat::Pcm,
                Some(self.config.audio.speaker_sample_rate),
                Some(1),
            )
            .await
        {
            debug!("收音提示音播放跳过: {e}");
        }
        self.microphone.end_suppress(Some(0.35));
    }

    pub async fn trigger_ticket_scan(
        self: &Arc<Self>,
        trigger_source: &str,
        audio_wav: Option<Vec<u8>>,
        user_prompt: Option<String>,
        demo: bool,
        announce: Option<bool>,
    ) -> Result<RunRecord, PipelineError> {
        if let Some(t) = &self.visual_tracker
            && t.is_active()
        {
            t.stop("切换为机票视觉识别").await;
        }
        let _busy = self
            .busy_lock
            .try_lock()
            .map_err(|_| PipelineError::Busy)?;

        let started_at = unix_now_f64();
        if let Ok(mut slot) = self.last_trigger_mono.lock() {
            *slot = Some(Instant::now());
        }

        let should_announce = announce.unwrap_or(self.config.announce_before_scan);
        let mut announce_handle: Option<JoinHandle<()>> = None;
        if should_announce && !self.config.scanning_prompt_text.trim().is_empty() {
            let pipe = Arc::clone(self);
            let prompt_text = self.config.scanning_prompt_text.clone();
            announce_handle = Some(tokio::spawn(async move {
                if let Err(e) = pipe.play_cached_prompt(&prompt_text).await {
                    warn!("开始提示语播报失败（继续识别）: {e}");
                }
            }));
        }

        let flow_res: Result<RunRecord, PipelineError> = async {
            // 1. Capture upright PNG frame(s) IMMEDIATELY (parallel with cached prompt)
            self.set_phase("capturing");
            let frames = self
                .camera
                .capture_burst(None, None)
                .await
                .map_err(|e| PipelineError::Failed(e.to_string()))?;
            self.maybe_save_artifacts(&frames, audio_wav.as_deref());

            // 2. Extract flight ticket info via Aliyun Agent / Qwen-VL
            self.set_phase("recognizing");
            let request = TicketRecognitionRequest {
                frames: frames.clone(),
                trigger_source: trigger_source.to_owned(),
                audio_wav: audio_wav.clone(),
                user_prompt: user_prompt
                    .unwrap_or_else(|| "请从相机画面中提取机票或登机牌信息。".into()),
                demo,
            };
            let mut result = self
                .recognizer
                .recognize(&request)
                .await
                .map_err(|e| PipelineError::Failed(e.to_string()))?;
            let spoken_text = self.enrich_with_lounge_distance(&mut result);

            // Ensure initial announcement finished before speaking final result
            if let Some(handle) = announce_handle.take()
                && tokio::time::timeout(Duration::from_secs(15), handle)
                    .await
                    .is_err()
            {
                if let Some(tracker) = &self.visual_tracker {
            tracker.stop("服务停止").await;
        }
        if let Some(tof) = &self.tof_stream {
            tof.stop();
        }
        self.speaker.stop_current().await;
            }

            // 3. Synthesize speech via TTS and play out of HAT speaker
            let speak_error = match self.speak_text(&spoken_text).await {
                Ok(()) => String::new(),
                Err(e) => {
                    error!("TTS 或扬声器播报失败: {e}");
                    e.to_string()
                }
            };

            let record = RunRecord {
                trigger_source: trigger_source.to_owned(),
                started_at,
                finished_at: unix_now_f64(),
                frame_count: frames.len(),
                audio_bytes: audio_wav.as_ref().map(|b| b.len()).unwrap_or(0),
                result: result.clone(),
                spoken_text,
                speak_error: speak_error.clone(),
            };
            {
                let mut s = self.state.lock().unwrap();
                s.last_run = Some(record.clone());
                s.run_count += 1;
                s.last_error = if !speak_error.is_empty() {
                    speak_error
                } else {
                    result.error
                };
            }
            self.set_phase(if self.microphone.is_running() {
                "listening"
            } else {
                "idle"
            });
            Ok(record)
        }
        .await;

        if let Err(ref e) = flow_res {
            if let Some(handle) = announce_handle.take() {
                let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
            }
            if let Ok(mut s) = self.state.lock() {
                s.last_error = e.to_string();
                s.phase = "error".into();
            }
        }
        flow_res
    }

    pub fn enrich_with_lounge_distance(&self, result: &mut TicketRecognitionResult) -> String {
        let base_speech = result.resolved_speech_text();
        let Some(catalog) = &self.lounge_catalog else {
            return base_speech;
        };
        if !result.recognized {
            return base_speech;
        }

        let raw_gate = result
            .ticket
            .as_ref()
            .map(|t| t.gate.as_str())
            .filter(|g| !g.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| extract_gate_from_text(&base_speech));
        if raw_gate.is_empty() {
            return base_speech;
        }

        let Some(info) = catalog.lookup_gate(&raw_gate, None) else {
            return base_speech;
        };

        let ticket = result.ticket.get_or_insert_with(|| FlightTicketInfo {
            gate: info.target.clone(),
            ..Default::default()
        });
        if let Ok(v) = serde_json::to_value(&info) {
            ticket.extra.insert("lounge_distance".into(), v);
        }
        info!(
            "已附加休息室测距信息: {} -> {} ({}米, 约{}分钟)",
            info.spoken_lounge_name, info.target, info.distance_m, info.walk_minutes
        );

        // Avoid duplicating if upstream agent already spoke exact lounge meters.
        if base_speech.contains('米')
            && (base_speech.contains("休息室") || base_speech.contains("步行"))
        {
            return base_speech;
        }

        let clause = catalog.format_for_speech(&info);
        let mut trimmed = base_speech.trim_end().to_owned();
        if let Some(last) = trimmed.chars().last()
            && !matches!(last, '。' | '！' | '？' | '.' | '!' | '?')
        {
            trimmed.push('。');
        }
        let enriched = format!("{trimmed}{clause}");
        result.speech_text = enriched.clone();
        enriched
    }

    pub async fn handle_voice_segment(self: &Arc<Self>, segment: SpeechSegment) {
        let Ok(_asr_guard) = self.asr_lock.try_lock() else {
            // Latest-wins 1-slot buffer: never drop a follow-up command spoken right after a
            // wake word or while the previous utterance is still in ASR/LLM/action!
            if let Ok(mut slot) = self.pending_voice_segment.lock() {
                *slot = Some(segment);
            }
            debug!("上一句语音仍在处理，已缓存最新语音段待立即接续");
            return;
        };

        let mut next_seg = Some(segment);
        while let Some(seg) = next_seg {
            self.process_single_voice_segment(seg).await;
            next_seg = self
                .pending_voice_segment
                .lock()
                .ok()
                .and_then(|mut s| s.take());
        }
    }

    async fn dispatch_voice_robot_action(
        self: &Arc<Self>,
        gate: &Arc<RobotActionGate>,
        transcript: &str,
        tool: &str,
        arguments: &Value,
    ) {
        if let Ok(mut s) = self.state.lock() {
            s.last_keyword = format!("robot:{tool}");
        }
        if tool == "enable_robot" {
            if !self.config.robot.allow_voice_enable || !match_voice_enable_phrase(transcript) {
                warn!(
                    "语音使能双保险拦截（忽略大模型误触发）: allow={} transcript={:?}",
                    self.config.robot.allow_voice_enable, transcript
                );
                return;
            }
            let pre = gate.readiness().await;
            if pre.motion_ready {
                if self.is_tracking_active() {
                    debug!("视觉追踪进行中忽略重复的 enable_robot 提示");
                } else {
                    info!("机器人已处于使能就绪状态，无需重复上力");
                    let _ = self.speak_text("我已经是使能状态了。").await;
                }
                return;
            }
            let warning = self.config.robot.enable_warning_text.trim().to_owned();
            if !warning.is_empty()
                && let Err(se) = self.speak_text(&warning).await
            {
                debug!("播报使能前安全提示失败（继续上力）: {se}");
            }
            match self.enable_robot_motion().await {
                Ok(rec) => {
                    info!("语音触发两步使能完成: {}", rec.message);
                    if rec.status == "already_enabled" {
                        let _ = self.speak_text("我已经是使能状态了。").await;
                    } else {
                        let _ = self.speak_text("已使能就绪。").await;
                    }
                }
                Err(e) => {
                    warn!("语音触发两步使能失败: {e}");
                    if self.config.robot.speak_on_denied {
                        let _ = self
                            .speak_text("使能失败，请检查小鸭姿态后重试。")
                            .await;
                    }
                }
            }
            return;
        }
        if tool == "relax_robot" {
            self.close_chat_window();
            match self.relax_robot_motion().await {
                Ok(rec) => {
                    info!("语音触发卸力完成: {}", rec.message);
                    let _ = self.speak_text("已卸力放松。").await;
                }
                Err(e) => {
                    warn!("语音触发卸力失败: {e}");
                }
            }
            return;
        }
        if tool == "set_robot_mode" {
            let raw_mode = arguments
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let Some(target_mode) = RobotMode::from_str_loose(raw_mode) else {
                warn!("大模型返回无效模式参数: {raw_mode:?}");
                return;
            };
            match self.set_robot_mode(target_mode).await {
                Ok(info) => {
                    let changed = info
                        .get("changed")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let speech = format_mode_switch_speech(target_mode, changed);
                    info!("语音触发模式切换完成: {} ({})", target_mode.label(), target_mode.as_str());
                    self.record_turn(transcript, speech);
                    let _ = self.speak_text(speech).await;
                }
                Err(e) => {
                    warn!("语音触发模式切换失败: {e}");
                }
            }
            return;
        }
        if matches!(tool, "start_eye_tracking" | "come_to_me" | "follow_me") {
            let mode = match tool {
                "come_to_me" => TrackMode::ComeToMe,
                "follow_me" => TrackMode::FollowMe,
                _ => TrackMode::EyeTrack,
            };
            match self.start_visual_tracking(mode).await {
                Ok(rec) => {
                    info!("语音触发视觉追踪已启动: {} ({})", rec.tool, rec.message);
                    self.record_turn(transcript, &format!("[已启动{}]", mode.label()));
                    if mode == TrackMode::FollowMe {
                        let pipe = Arc::clone(self);
                        tokio::spawn(async move {
                            let _ = pipe.speak_text("好的，我跟着你走！").await;
                        });
                    }
                }
                Err(e) => {
                    warn!("语音触发视觉追踪被拦截/失败: {e}");
                    if self.config.robot.speak_on_denied {
                        let hint = format_denied_speech(
                            &e.to_string(),
                            self.config.robot.allow_voice_enable,
                        );
                        let _ = self.speak_text(hint).await;
                    }
                }
            }
            return;
        }
        if tool == "stop_tracking" {
            let rec = self.stop_visual_tracking("语音指令停止追踪").await;
            info!("语音触发停止视觉追踪: {}", rec.message);
            self.record_turn(transcript, "[已停止追踪]");
            if rec.status == "stopped" {
                let _ = self.speak_text("好的，已停下。").await;
            }
            return;
        }
        if tool == "reply_and_react" {
            if !self.config.robot.chat_reply_enabled {
                debug!("自然口语对话已关闭，跳过 reply_and_react");
                return;
            }
            match self.execute_reply_and_react(gate, transcript, arguments).await {
                Ok(rec) => info!("自然口语对话完成: {} ({:?})", rec.message, transcript),
                Err(e) => debug!("自然口语对话跳过: {e}"),
            }
            self.ensure_listening_head_up(true).await;
            return;
        }
        if tool == "chat_react" {
            if self.is_tracking_active() {
                debug!("视觉追踪进行中，跳过正常聊天附和表情");
                return;
            }
            if !self.config.robot.chat_react_enabled {
                debug!("聊天附和表情已关闭，静默忽略");
                return;
            }
            let eff_chars = effective_chat_chars(transcript);
            if eff_chars < self.config.robot.chat_react_min_chars {
                debug!(
                    "语音内容过短（{}字 < {}），跳过聊天附和表情: {:?}",
                    eff_chars, self.config.robot.chat_react_min_chars, transcript
                );
                return;
            }
            if let Ok(slot) = self.last_chat_react_mono.lock()
                && let Some(prev) = *slot
                && prev.elapsed().as_secs_f64() < self.config.robot.chat_react_cooldown_s
            {
                debug!(
                    "聊天附和表情处于冷却期（{:.1}s），跳过本次附和",
                    self.config.robot.chat_react_cooldown_s
                );
                return;
            }
            // Never nag aloud when unhomed/disabled during casual human chat!
            if !gate.readiness().await.motion_ready {
                debug!("正常聊天附和跳过：机器人当前未使能（静默不打扰）");
                return;
            }
            if let Ok(mut slot) = self.last_chat_react_mono.lock() {
                *slot = Some(Instant::now());
            }
            match self.execute_robot_tool("chat_react", arguments).await {
                Ok(rec) => info!("聊天微表情附和完成: {} ({:?})", rec.message, transcript),
                Err(e) => debug!("聊天微表情附和跳过（静默不播报）: {e}"),
            }
            self.ensure_listening_head_up(true).await;
            return;
        }
        match self.execute_robot_tool(tool, arguments).await {
            Ok(rec) => {
                info!("语音触发机器人动作完成: {} ({})", rec.tool, rec.message);
                self.record_turn(
                    transcript,
                    &format!("[已执行 {}: {} ({})]", rec.tool, rec.arguments, rec.message),
                );
                if !matches!(tool, "head_pose" | "head_expression" | "sit_down") {
                    self.ensure_listening_head_up(true).await;
                }
            }
            Err(e) => {
                warn!("语音触发机器人动作被拦截/失败: {e}");
                if self.config.robot.speak_on_denied {
                    let hint = format_denied_speech(
                        &e.to_string(),
                        self.config.robot.allow_voice_enable,
                    );
                    if let Err(se) = self.speak_text(hint).await {
                        debug!("播报动作拦截提示失败: {se}");
                    }
                }
            }
        }
    }

    async fn process_single_voice_segment(self: &Arc<Self>, segment: SpeechSegment) {
        if self.busy_lock.try_lock().is_err() {
            debug!("业务流程执行中，忽略重叠语音触发");
            return;
        }

        let mut trigger_source = "voice_vad".to_owned();
        let mut user_prompt: Option<String> = None;
        let mut cue_handle: Option<JoinHandle<()>> = None;

        if self.config.asr.keyword_required {
            let Some(asr) = &self.asr else {
                warn!("已开启关键词触发，但未配置 ASR 密钥，忽略本次语音触发");
                return;
            };
            if self.config.voice_ack_cue_enabled {
                let pipe = Arc::clone(self);
                cue_handle = Some(tokio::spawn(async move {
                    pipe.play_voice_ack_cue().await;
                }));
            }

            let asr_res = match asr.transcribe(&segment.wav_bytes).await {
                Ok(r) => r,
                Err(e) => {
                    error!("语音触发流程失败: {e}");
                    if let Some(h) = cue_handle {
                        let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                    }
                    return;
                }
            };
            let transcript = asr_res.text.trim().to_owned();
            // 0ms emergency relax fast-path before LLM or ticket routing
            if self.robot_gate.is_some() && match_instant_relax_phrase(&transcript) {
                self.close_chat_window();
                info!(
                    "语音命中即时卸力口令 ({}ms): {:?} -> 立即执行 robot.relax",
                    asr_res.latency_ms, transcript
                );
                {
                    let mut s = self.state.lock().unwrap();
                    s.last_transcript = transcript.clone();
                    s.last_keyword = "robot:relax_robot".into();
                    s.last_transcript_at = unix_now_f64();
                }
                if let Some(h) = cue_handle {
                    let _ = tokio::time::timeout(Duration::from_millis(800), h).await;
                }
                match self.relax_robot_motion().await {
                    Ok(_) => {
                        let _ = self.speak_text("已卸力放松。").await;
                    }
                    Err(e) => warn!("语音即时卸力失败: {e}"),
                }
                return;
            }
            // 0ms fast-path voice mode switch (Work <-> Leisure), works even while tracking/walking
            if self.robot_gate.is_some()
                && let Some(target_mode) = match_mode_switch_phrase(&transcript)
            {
                info!(
                    "语音命中 0ms 模式切换口令 ({}ms): {:?} -> {} ({})",
                    asr_res.latency_ms,
                    transcript,
                    target_mode.label(),
                    target_mode.as_str()
                );
                {
                    let mut s = self.state.lock().unwrap();
                    s.last_transcript = transcript.clone();
                    s.last_keyword = format!("robot:set_robot_mode:{}", target_mode.as_str());
                    s.last_transcript_at = unix_now_f64();
                }
                if let Some(h) = cue_handle {
                    let _ = tokio::time::timeout(Duration::from_millis(800), h).await;
                }
                match self.set_robot_mode(target_mode).await {
                    Ok(info) => {
                        let changed = info
                            .get("changed")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(true);
                        let speech = format_mode_switch_speech(target_mode, changed);
                        self.record_turn(&transcript, speech);
                        let _ = self.speak_text(speech).await;
                        self.refresh_chat_window();
                    }
                    Err(e) => warn!("语音切换模式失败: {e}"),
                }
                return;
            }
            // 0ms fast-path voice interrupt while eye-tracking, come-to-me, or follow-me is active
            if self.is_tracking_active() && match_stop_tracking_phrase(&transcript) {
                info!(
                    "语音命中即时停止追踪口令 ({}ms): {:?} -> 立即停步回正",
                    asr_res.latency_ms, transcript
                );
                {
                    let mut s = self.state.lock().unwrap();
                    s.last_transcript = transcript.clone();
                    s.last_keyword = "robot:stop_tracking".into();
                    s.last_transcript_at = unix_now_f64();
                }
                if let Some(h) = cue_handle {
                    let _ = tokio::time::timeout(Duration::from_millis(600), h).await;
                }
                self.stop_visual_tracking("语音口令立即停止").await;
                let _ = self.speak_text("好的，已停下。").await;
                return;
            }

            let robot_routing = self.robot_gate.is_some() && self.action_router.is_some();
            // 0ms drop for non-speech ASR noise & meta-comments (e.g. "（无清晰人类说话内容）", "。").
            if robot_routing && is_asr_noise_or_meta(&transcript) {
                info!(
                    "非人声/元文本 ({}ms): {:?} -> 0ms 静默过滤",
                    asr_res.latency_ms,
                    if transcript.is_empty() {
                        "(空)"
                    } else {
                        transcript.as_str()
                    }
                );
                {
                    let mut s = self.state.lock().unwrap();
                    s.last_transcript = transcript;
                    s.last_keyword = String::new();
                    s.last_transcript_at = unix_now_f64();
                }
                if let Some(h) = cue_handle {
                    let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                }
                return;
            }
            // 0ms dismiss phrase: immediately close the active conversation window without talking back.
            if robot_routing
                && (self.is_chat_window_active() || contains_wake_word(&transcript))
                && match_dismiss_chat_phrase(&transcript)
            {
                self.close_chat_window();
                info!(
                    "语音命中静默/退下口令 ({}ms): {:?} -> 立即关闭连续对话窗口",
                    asr_res.latency_ms, transcript
                );
                {
                    let mut s = self.state.lock().unwrap();
                    s.last_transcript = transcript;
                    s.last_keyword = "robot:dismiss_chat".into();
                    s.last_transcript_at = unix_now_f64();
                }
                if let Some(h) = cue_handle {
                    let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                }
                return;
            }
            // 0ms wake-word handling: if a follow-up command is already queued, skip speaking and
            // execute it immediately; otherwise answer warmly with pre-cached "在呢！" when idle,
            // and open/refresh the active conversation window for effortless multi-turn chat!
            if robot_routing && is_pure_wake_call(&transcript) {
                let has_pending = self
                    .pending_voice_segment
                    .lock()
                    .map(|g| g.is_some())
                    .unwrap_or(false);
                info!(
                    "纯唤醒词 ({}ms): {:?} -> 0ms 响应并开启 {:.0}s 连续对话窗口 (pending={})",
                    asr_res.latency_ms,
                    transcript,
                    self.config.robot.chat_window_s.max(0.0),
                    has_pending
                );
                {
                    let mut s = self.state.lock().unwrap();
                    s.last_transcript = transcript.clone();
                    s.last_keyword = "robot:wake_ack".into();
                    s.last_transcript_at = unix_now_f64();
                }
                if let Some(h) = cue_handle {
                    let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                }
                if !has_pending && !self.is_tracking_active() {
                    self.ensure_listening_head_up(true).await;
                    self.play_cached_wake_ack().await;
                    self.record_turn(&transcript, self.config.robot.wake_ack_text.trim());
                }
                self.refresh_chat_window();
                return;
            }

            let fast_keywords: Vec<String> = if robot_routing {
                self.config
                    .asr
                    .keywords
                    .iter()
                    .filter(|kw| !is_generic_wake_keyword(kw))
                    .cloned()
                    .collect()
            } else {
                self.config.asr.keywords.clone()
            };
            let matched = match_keywords(&transcript, &fast_keywords).map(str::to_owned);
            {
                let mut s = self.state.lock().unwrap();
                s.last_transcript = transcript.clone();
                s.last_keyword = matched.clone().unwrap_or_default();
                s.last_transcript_at = unix_now_f64();
            }

            let (last_act, last_age) = self.last_action_snapshot();
            if let Some(kw) = matched {
                info!(
                    "语音转写命中机票关键词 [{}] ({}ms): {:?} -> 快速触发机票识别",
                    kw, asr_res.latency_ms, transcript
                );
                trigger_source = format!("voice_keyword:{kw}");
                user_prompt = Some(format!(
                    "用户语音指令：「{transcript}」。请从相机画面中提取机票或登机牌信息并简短中文播报。"
                ));
            } else if let Some(gate) = &self.robot_gate
                && let Some((tool, arguments)) =
                    match_followup_robot_command(&transcript, last_act.as_ref(), last_age)
                        .or_else(|| {
                            match_fast_robot_command(
                                &transcript,
                                self.is_tracking_active(),
                                self.config.robot.allow_voice_enable,
                            )
                        })
            {
                info!(
                    "语音命中 0ms 本地直通指令 (ASR {}ms): {:?} -> {}({})",
                    asr_res.latency_ms, transcript, tool, arguments
                );
                if let Some(h) = cue_handle {
                    let _ = tokio::time::timeout(Duration::from_millis(800), h).await;
                }
                if gate.catalog().is_empty() {
                    let _ = gate.refresh_catalog().await;
                }
                self.dispatch_voice_robot_action(gate, &transcript, &tool, &arguments)
                    .await;
                if tool == "relax_robot" {
                    self.close_chat_window();
                } else if tool != "stop_tracking" {
                    self.refresh_chat_window();
                }
                return;
            } else if let (Some(gate), Some(router)) = (&self.robot_gate, &self.action_router) {
                if transcript.is_empty() {
                    info!("语音转写为空 ({}ms)，静默忽略", asr_res.latency_ms);
                    if let Some(h) = cue_handle {
                        let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                    }
                    return;
                }
                let has_wake = contains_wake_word(&transcript);
                let in_window = self.is_chat_window_active();
                let allow_chat = !self.config.robot.chat_wake_required || has_wake || in_window;
                let explicit_hint = has_explicit_robot_command_hint(&transcript);
                if !allow_chat && !explicit_hint {
                    info!(
                        "待机静默拦截（未唤醒且非显式指令, {}ms）: {:?} -> 0ms 忽略",
                        asr_res.latency_ms, transcript
                    );
                    if let Some(h) = cue_handle {
                        let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                    }
                    return;
                }
                if gate.catalog().is_empty() {
                    let _ = gate.refresh_catalog().await;
                }
                let catalog = gate.catalog();
                let history = self.recent_turns();
                match router
                    .route_with_mode(
                        &transcript,
                        &catalog,
                        gate.head_rad(),
                        &history,
                        allow_chat,
                        gate.mode(),
                    )
                    .await
                {
                    Ok(RouteDecision::StaySilent { latency_ms }) => {
                        info!(
                            "语音经大模型路由判定为静默忽略 (ASR {}ms + LLM {}ms): {:?}",
                            asr_res.latency_ms, latency_ms, transcript
                        );
                        if let Some(h) = cue_handle {
                            let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                        }
                        return;
                    }
                    Ok(RouteDecision::ScanTicket { user_prompt: prompt }) => {
                        info!(
                            "语音经大模型路由命中机票识别 (ASR {}ms): {:?}",
                            asr_res.latency_ms, transcript
                        );
                        if let Ok(mut s) = self.state.lock() {
                            s.last_keyword = "llm:scan_ticket".into();
                        }
                        trigger_source = "voice_llm:scan_ticket".into();
                        user_prompt = Some(prompt);
                    }
                    Ok(RouteDecision::RobotAction {
                        tool,
                        arguments,
                        latency_ms,
                    }) => {
                        if !allow_chat && matches!(tool.as_str(), "reply_and_react" | "chat_react") {
                            info!(
                                "待机拦截闲聊工具 ({tool}, ASR {}ms + LLM {}ms): {:?}",
                                asr_res.latency_ms, latency_ms, transcript
                            );
                            if let Some(h) = cue_handle {
                                let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                            }
                            return;
                        }
                        info!(
                            "语音经大模型路由命中机器人动作 (ASR {}ms + LLM {}ms, chat_window={}): {:?} -> {}({})",
                            asr_res.latency_ms, latency_ms, in_window, transcript, tool, arguments
                        );
                        if let Some(h) = cue_handle {
                            let _ = tokio::time::timeout(Duration::from_millis(1500), h).await;
                        }
                        self.dispatch_voice_robot_action(gate, &transcript, &tool, &arguments)
                            .await;
                        if tool == "relax_robot" {
                            self.close_chat_window();
                        } else if allow_chat
                            || has_wake
                            || matches!(
                                tool.as_str(),
                                "walk_short"
                                    | "sit_down"
                                    | "stand_up"
                                    | "perform_skill"
                                    | "perform_custom_action"
                                    | "run_sequence"
                                    | "follow_me"
                                    | "come_to_me"
                                    | "start_eye_tracking"
                                    | "enable_robot"
                                    | "set_robot_mode"
                            )
                        {
                            self.refresh_chat_window();
                        }
                        return;
                    }
                    Err(e) => {
                        warn!("百炼大模型动作路由失败（跳过本次触发）: {e}");
                        if let Some(h) = cue_handle {
                            let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                        }
                        return;
                    }
                }
            } else {
                info!(
                    "语音转写未命中关键词，忽略 ({}ms): {:?}",
                    asr_res.latency_ms,
                    if transcript.is_empty() {
                        "(空)"
                    } else {
                        transcript.as_str()
                    }
                );
                if let Some(h) = cue_handle {
                    let _ = tokio::time::timeout(Duration::from_secs(1), h).await;
                }
                return;
            }
        }

        if let Ok(slot) = self.last_trigger_mono.lock()
            && let Some(prev) = *slot
            && prev.elapsed().as_secs_f64() < self.config.trigger_cooldown_s
        {
            debug!(
                "机票识别触发处于冷却期，忽略本次语音触发 ({:.2}s)",
                segment.duration_s
            );
            return;
        }

        if let Some(h) = cue_handle {
            let _ = tokio::time::timeout(Duration::from_millis(1500), h).await;
        }

        match self
            .trigger_ticket_scan(
                &trigger_source,
                Some(segment.wav_bytes),
                user_prompt,
                false,
                None,
            )
            .await
        {
            Ok(rec) => info!("语音触发识别完成: {}", rec.spoken_text),
            Err(e) => error!("语音触发流程失败: {e}"),
        }
    }

    fn maybe_save_artifacts(&self, frames: &[CameraFrame], audio_wav: Option<&[u8]>) {
        if self.config.save_artifacts_dir.trim().is_empty() {
            return;
        }
        let out_dir = PathBuf::from(self.config.save_artifacts_dir.trim());
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            warn!("创建调试帧目录失败: {e}");
            return;
        }
        let stamp = Local::now().format("%Y%m%d-%H%M%S").to_string();
        for (i, frame) in frames.iter().enumerate() {
            let path = out_dir.join(format!("{stamp}-frame{}.png", i + 1));
            if let Err(e) = std::fs::write(&path, &frame.png_bytes) {
                warn!("保存调试帧失败 ({}): {e}", path.display());
            }
        }
        if let Some(wav) = audio_wav {
            let path = out_dir.join(format!("{stamp}-voice.wav"));
            if let Err(e) = std::fs::write(&path, wav) {
                warn!("保存调试录音失败 ({}): {e}", path.display());
            }
        }
    }

    fn set_phase(&self, phase: &str) {
        if let Ok(mut s) = self.state.lock() {
            s.phase = phase.to_owned();
        }
    }

    fn get_phase(&self) -> String {
        self.state
            .lock()
            .map(|s| s.phase.clone())
            .unwrap_or_else(|_| "idle".into())
    }
}
