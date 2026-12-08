//! Core async orchestration pipeline:
//! Mic VAD -> Soft Ack Chime / ASR Keyword Gate -> Parallel Cached Prompt + Camera Capture ->
//! Aliyun Bailian Agent -> V17 Lounge Distance -> TTS -> HAT Speaker (with echo suppression).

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
use crate::hardware::{
    CameraFrame, CameraProvider, CameraStream, MicrophoneProvider, MicrophoneStream,
    SpeakerBackend, SpeakerPlayer, SpeechSegment, build_soft_ack_tone_pcm16,
};
use crate::lounge::{LoungeDistanceCatalog, extract_gate_from_text};
use crate::tts::{AudioFormat, TTSAudio, TTSEngine, build_tts_engine};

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

    state: StdMutex<PipelineState>,
    busy_lock: Mutex<()>,
    asr_lock: Mutex<()>,
    prompt_cache: Mutex<Option<(String, TTSAudio)>>,
    ack_tone_pcm: Vec<u8>,
    last_trigger_mono: StdMutex<Option<Instant>>,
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

        Ok(Self::with_components(
            config, microphone, camera, speaker, recognizer, asr, tts,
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

        let ack_tone_pcm = build_soft_ack_tone_pcm16(
            config.audio.speaker_sample_rate,
            config.voice_ack_cue_volume,
        );

        Arc::new(Self {
            config,
            microphone,
            camera,
            speaker,
            recognizer,
            asr,
            tts,
            lounge_catalog,
            state: StdMutex::new(PipelineState {
                phase: "idle".into(),
                ..Default::default()
            }),
            busy_lock: Mutex::new(()),
            asr_lock: Mutex::new(()),
            prompt_cache: Mutex::new(None),
            ack_tone_pcm,
            last_trigger_mono: StdMutex::new(None),
            started: AtomicBool::new(false),
        })
    }

    pub async fn start(self: &Arc<Self>, enable_microphone: bool) -> Result<(), PipelineError> {
        if self.started.load(Ordering::SeqCst) {
            return Ok(());
        }
        self.camera.start().await;

        let weak = Arc::downgrade(self);
        let rt = tokio::runtime::Handle::current();
        self.microphone.set_on_speech(Arc::new(move |seg| {
            if let Some(pipe) = weak.upgrade() {
                rt.spawn(async move {
                    pipe.handle_voice_segment(seg).await;
                });
            }
        }));

        if enable_microphone {
            self.microphone
                .start()
                .await
                .map_err(|e| PipelineError::Failed(e.to_string()))?;
            self.set_phase("listening");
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

        Ok(())
    }

    pub async fn stop(&self) {
        if !self.started.swap(false, Ordering::SeqCst) {
            return;
        }
        self.speaker.stop_current().await;
        self.microphone.stop().await;
        self.camera.stop().await;
        self.set_phase("idle");
    }

    pub fn status(&self) -> Value {
        let (phase, last_error, last_run, run_count, last_transcript, last_keyword, last_ts) = {
            let s = self.state.lock().unwrap();
            (
                s.phase.clone(),
                s.last_error.clone(),
                s.last_run.as_ref().map(|r| r.to_json()),
                s.run_count,
                s.last_transcript.clone(),
                s.last_keyword.clone(),
                s.last_transcript_at,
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
            "config": self.config.redacted(),
        })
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
            let audio = self
                .tts
                .synthesize(&cleaned)
                .await
                .map_err(|e| PipelineError::Failed(e.to_string()))?;
            self.speaker
                .play_audio(
                    &audio.data,
                    audio.format,
                    Some(audio.sample_rate),
                    Some(audio.channels),
                )
                .await
                .map_err(|e| PipelineError::Failed(e.to_string()))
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
        let Some(audio) = self.get_or_synthesize_prompt(text).await? else {
            return Ok(());
        };
        self.microphone.begin_suppress();
        let res = self
            .speaker
            .play_audio(
                &audio.data,
                audio.format,
                Some(audio.sample_rate),
                Some(audio.channels),
            )
            .await
            .map_err(|e| e.to_string());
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
        if let Ok(slot) = self.last_trigger_mono.lock()
            && let Some(prev) = *slot
            && prev.elapsed().as_secs_f64() < self.config.trigger_cooldown_s
        {
            debug!(
                "语音触发处于冷却期，忽略本次语音段 ({:.2}s)",
                segment.duration_s
            );
            return;
        }
        if self.busy_lock.try_lock().is_err() {
            debug!("业务流程执行中，忽略重叠语音触发");
            return;
        }
        let Ok(_asr_guard) = self.asr_lock.try_lock() else {
            debug!("上一句语音仍在转写，忽略重叠片段");
            return;
        };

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
            let matched = match_keywords(&transcript, &self.config.asr.keywords).map(str::to_owned);
            {
                let mut s = self.state.lock().unwrap();
                s.last_transcript = transcript.clone();
                s.last_keyword = matched.clone().unwrap_or_default();
                s.last_transcript_at = unix_now_f64();
            }
            let Some(kw) = matched else {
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
            };
            info!(
                "语音转写命中关键词 [{}] ({}ms): {:?} -> 触发机票识别",
                kw, asr_res.latency_ms, transcript
            );
            trigger_source = format!("voice_keyword:{kw}");
            user_prompt = Some(format!(
                "用户语音指令：「{transcript}」。请从相机画面中提取机票或登机牌信息并简短中文播报。"
            ));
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
