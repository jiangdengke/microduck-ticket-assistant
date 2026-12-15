//! HAT ALSA microphone stream + Silero ONNX neural VAD (`ort` dynamic loader) + adaptive energy fallback.

use std::collections::VecDeque;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex as StdMutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, ValueType};
use regex::Regex;
use serde::Serialize;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::{Mutex, Notify, broadcast};
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

use super::denoise::{SpectralDenoiser, boost_pcm16_soft_limit};
use crate::config::AudioConfig;
use crate::hardware::speaker::find_in_path;

static EMBEDDED_SILERO_MODEL: &[u8] = include_bytes!("../../assets/silero_vad.onnx");

#[derive(Debug, Error)]
pub enum MicrophoneError {
    #[error("{0}")]
    Failed(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct AudioLevel {
    pub rms: f64,
    pub peak: f64,
    pub dbfs: f64,
    pub noise_floor: f64,
    pub threshold: f64,
    pub speaking: bool,
    pub timestamp: f64,
    pub speech_prob: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct SpeechSegment {
    pub pcm16: Vec<u8>,
    pub wav_bytes: Vec<u8>,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_s: f64,
    pub peak_dbfs: f64,
    pub rms_dbfs: f64,
    pub captured_at: f64,
}

fn unix_now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn round_dp(v: f64, dp: i32) -> f64 {
    let f = 10f64.powi(dp);
    (v * f).round() / f
}

/// Resolve the HAT ALSA device name (default: `plughw:aic3104`).
pub fn resolve_hat_device(voice_device_json: &str, override_dev: &str) -> Result<String, MicrophoneError> {
    static RE_DEV: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(?:(?:plug)?hw:[A-Za-z0-9_,.-]+|default)$").unwrap());
    static RE_CARD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Za-z0-9_-]+$").unwrap());

    if !override_dev.is_empty() {
        if !RE_DEV.is_match(override_dev) {
            return Err(MicrophoneError::Failed(format!(
                "无效的 ALSA 设备名称: {override_dev:?}"
            )));
        }
        return Ok(override_dev.to_owned());
    }
    let mut card = "aic3104".to_owned();
    if let Ok(raw) = fs::read_to_string(voice_device_json)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(cand) = val.get("card").and_then(|v| v.as_str())
        && RE_CARD.is_match(cand)
    {
        card = cand.to_owned();
    }
    Ok(format!("plughw:{card}"))
}

/// Wrap raw signed 16-bit LE PCM bytes into an in-memory RIFF/WAV container.
pub fn pcm16_to_wav(pcm16: &[u8], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_len = pcm16.len() as u32;
    let byte_rate = sample_rate * channels as u32 * 2;
    let block_align = channels * 2;
    let mut out = Vec::with_capacity(44 + pcm16.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.saturating_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm16);
    out
}

/// Remove DC offset and gently boost quiet far-field speech for cleaner ASR.
pub fn normalize_pcm16_for_asr(pcm16: &[u8], target_peak: f64, max_gain: f64) -> Vec<u8> {
    if pcm16.is_empty() || !pcm16.len().is_multiple_of(2) {
        return pcm16.to_vec();
    }
    let n = pcm16.len() / 2;
    let mut samples = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for chunk in pcm16.as_chunks::<2>().0 {
        let s = i16::from_le_bytes(*chunk) as f64;
        sum += s;
        samples.push(s);
    }
    let mean = sum / n as f64;
    let mut peak = 0.0f64;
    for s in &mut samples {
        *s -= mean;
        let a = s.abs();
        if a > peak {
            peak = a;
        }
    }
    let peak_norm = peak / 32768.0;
    let gain = if peak_norm < 0.003 || peak_norm >= target_peak {
        1.0
    } else {
        (target_peak / peak_norm).min(max_gain)
    };
    let mut out = Vec::with_capacity(pcm16.len());
    for s in samples {
        let v = (s * gain).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Extract `'left'` (ch 0) or `'right'` (ch 1) mono S16_LE PCM from interleaved stereo S16_LE.
pub fn extract_channel_s16le(stereo_pcm16: &[u8], channel: &str) -> Vec<u8> {
    if stereo_pcm16.len() < 4 {
        return Vec::new();
    }
    let (frames, _) = stereo_pcm16.as_chunks::<4>();
    let offset = if channel == "right" { 2 } else { 0 };
    let mut out = Vec::with_capacity(frames.len() * 2);
    for frame in frames {
        out.push(frame[offset]);
        out.push(frame[offset + 1]);
    }
    out
}

/// Compute DC-removed AC `(rms, peak, dbfs)` normalized to `0..=1` for a PCM16 chunk.
pub fn measure_pcm16(pcm16: &[u8]) -> (f64, f64, f64) {
    if pcm16.is_empty() || !pcm16.len().is_multiple_of(2) {
        return (0.0, 0.0, -96.0);
    }
    let n = pcm16.len() / 2;
    let mut sum = 0.0f64;
    for chunk in pcm16.as_chunks::<2>().0 {
        sum += i16::from_le_bytes(*chunk) as f64;
    }
    let mean = sum / n as f64;
    let mut energy = 0.0f64;
    let mut peak_ac = 0.0f64;
    for chunk in pcm16.as_chunks::<2>().0 {
        let centered = i16::from_le_bytes(*chunk) as f64 - mean;
        energy += centered * centered;
        let a = centered.abs();
        if a > peak_ac {
            peak_ac = a;
        }
    }
    let rms = (energy / n as f64).sqrt() / 32768.0;
    let peak = (peak_ac / 32768.0).min(1.0);
    let dbfs = (20.0 * rms.max(1e-12).log10()).max(-96.0);
    (rms, peak, dbfs)
}

/// Pluggable 32ms neural speech probability detector (512 samples @ 16kHz S16_LE = 1024 bytes).
pub trait SpeechDetector: Send {
    fn process_chunk(&mut self, chunk_1024_bytes: &[u8]) -> f32;
    fn reset(&mut self);
}

fn ort_dylib_name() -> String {
    match std::env::var("ORT_DYLIB_PATH") {
        Ok(p) if !p.is_empty() => p,
        _ => {
            if cfg!(target_os = "windows") {
                "onnxruntime.dll".into()
            } else if cfg!(any(target_os = "macos", target_os = "ios")) {
                "libonnxruntime.dylib".into()
            } else {
                "libonnxruntime.so".into()
            }
        }
    }
}

/// Mirror of Microduck `duck-control/src/policy.rs::ensure_runtime`: probe with `libloading`
/// before calling `ort`, so a missing dylib degrades cleanly instead of panicking.
pub(crate) fn probe_onnx_runtime() -> Result<(), String> {
    static PROBE: OnceLock<Result<(), String>> = OnceLock::new();
    PROBE
        .get_or_init(|| {
            let name = ort_dylib_name();
            match unsafe { libloading::Library::new(&name) } {
                Ok(lib) => {
                    std::mem::forget(lib);
                    Ok(())
                }
                Err(e) => Err(format!("未找到 ONNX Runtime ({name}): {e}")),
            }
        })
        .clone()
}

pub struct OrtSileroVad {
    session: Session,
    state: Vec<f32>,
    context: [f32; 64],
    sr_is_scalar: bool,
}

impl OrtSileroVad {
    pub fn load(model_path: Option<&Path>) -> Result<Self, String> {
        probe_onnx_runtime()?;
        let owned_bytes: Option<Vec<u8>> = match model_path {
            Some(p) if !p.as_os_str().is_empty() => {
                Some(fs::read(p).map_err(|e| format!("读取 Silero 模型失败 ({}): {e}", p.display()))?)
            }
            _ => None,
        };
        let bytes: &[u8] = owned_bytes.as_deref().unwrap_or(EMBEDDED_SILERO_MODEL);

        // Guard against any ort version-mismatch panic inside lazy setup_api.
        let built = catch_unwind(AssertUnwindSafe(|| -> Result<Self, String> {
            let session = Session::builder()
                .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
                .and_then(|b| b.with_intra_threads(1))
                .and_then(|b| b.with_inter_threads(1))
                .and_then(|b| b.commit_from_memory(bytes))
                .map_err(|e| format!("加载 Silero ONNX 会话失败: {e}"))?;

            let sr_is_scalar = session
                .inputs()
                .iter()
                .find(|o| o.name() == "sr")
                .map(|o| match o.dtype() {
                    ValueType::Tensor { shape, .. } => shape.is_empty(),
                    _ => true,
                })
                .unwrap_or(true);

            let mut vad = Self {
                session,
                state: vec![0.0f32; 2 * 128],
                context: [0.0f32; 64],
                sr_is_scalar,
            };
            // Warm up once to verify ORT ABI & tensors work end-to-end.
            let zeros = [0u8; AdaptiveEnergyVAD::SILERO_CHUNK_BYTES];
            let prob = vad.run_chunk_inner(&zeros)?;
            if !prob.is_finite() {
                return Err("Silero 预热输出非有限数值".into());
            }
            vad.reset();
            Ok(vad)
        }));

        match built {
            Ok(res) => res,
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_owned())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "ort panicked".into());
                Err(format!("ONNX Runtime 初始化异常: {msg}"))
            }
        }
    }

    fn run_chunk_inner(&mut self, chunk_1024_bytes: &[u8]) -> Result<f32, String> {
        let mut input = Vec::with_capacity(64 + 512);
        input.extend_from_slice(&self.context);
        for pair in chunk_1024_bytes.as_chunks::<2>().0.iter().take(512) {
            let s = i16::from_le_bytes(*pair) as f32 / 32768.0;
            input.push(s);
        }
        while input.len() < 576 {
            input.push(0.0);
        }
        self.context.copy_from_slice(&input[512..576]);

        let input_tensor = Tensor::from_array(([1usize, 576], input))
            .map_err(|e| format!("构造 input 张量失败: {e}"))?;
        let state_tensor = Tensor::from_array(([2usize, 1, 128], self.state.clone()))
            .map_err(|e| format!("构造 state 张量失败: {e}"))?;
        let sr_tensor = if self.sr_is_scalar {
            Tensor::from_array(([] as [usize; 0], vec![16000i64]))
        } else {
            Tensor::from_array(([1usize], vec![16000i64]))
        }
        .map_err(|e| format!("构造 sr 张量失败: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "input" => &input_tensor,
                "state" => &state_tensor,
                "sr" => &sr_tensor
            ])
            .map_err(|e| format!("Silero 推理失败: {e}"))?;

        let (_, probs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("提取 Silero output 失败: {e}"))?;
        let prob = probs.first().copied().unwrap_or(0.0);

        let (_, next_state) = outputs[1]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("提取 Silero stateN 失败: {e}"))?;
        if next_state.len() == self.state.len() {
            self.state.copy_from_slice(next_state);
        }
        Ok(prob)
    }
}

impl SpeechDetector for OrtSileroVad {
    fn process_chunk(&mut self, chunk_1024_bytes: &[u8]) -> f32 {
        match self.run_chunk_inner(chunk_1024_bytes) {
            Ok(p) => p,
            Err(e) => {
                debug!("Silero 单帧推理失败: {e}");
                0.0
            }
        }
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }
}

/// Voice Activity Detector with Silero neural speech backend (`auto`) + adaptive hysteresis energy fallback.
pub struct AdaptiveEnergyVAD {
    config: AudioConfig,
    frame_ms: u32,
    sample_rate: u32,
    channels: u16,
    preroll_cap: usize,
    preroll: VecDeque<Vec<u8>>,
    noise_floor: f64,
    in_speech: bool,
    consecutive_voice: usize,
    silence_frames: usize,
    speech_chunks: Vec<Vec<u8>>,
    speech_frames: usize,
    voiced_windows: usize,
    silence_limit: usize,
    min_speech_frames: usize,
    max_speech_frames: usize,
    silero: Option<Box<dyn SpeechDetector>>,
    silero_buf: Vec<u8>,
    last_speech_prob: f32,
    backend: String,
}

impl AdaptiveEnergyVAD {
    pub const SILERO_CHUNK_BYTES: usize = 1024; // 512 samples @ 16kHz mono S16_LE (32ms)

    pub fn new(config: AudioConfig) -> Self {
        let backend_pref = config.vad_backend.trim().to_ascii_lowercase();
        let detector: Option<Box<dyn SpeechDetector>> = if matches!(
            backend_pref.as_str(),
            "auto" | "silero" | ""
        ) && config.mic_sample_rate == 16000
            && config.mic_channels == 1
        {
            let model_path = if config.vad_model_path.trim().is_empty() {
                None
            } else {
                Some(Path::new(config.vad_model_path.trim()))
            };
            match OrtSileroVad::load(model_path) {
                Ok(vad) => Some(Box::new(vad)),
                Err(e) => {
                    if backend_pref == "silero" {
                        warn!("无法加载 Silero 神经网络 VAD，回退能量 VAD: {e}");
                    } else {
                        debug!("未启用 Silero ONNX VAD，使用能量 VAD: {e}");
                    }
                    None
                }
            }
        } else {
            None
        };
        Self::with_detector(config, detector)
    }

    pub fn with_detector(
        config: AudioConfig,
        detector: Option<Box<dyn SpeechDetector>>,
    ) -> Self {
        let frame_ms = config.mic_frame_ms.max(10);
        let sample_rate = config.mic_sample_rate;
        let channels = config.mic_channels;
        let preroll_cap = ((config.vad_preroll_ms / frame_ms) as usize).max(1);
        let silence_limit = ((config.vad_silence_ms / frame_ms) as usize).max(1);
        let min_speech_frames = ((config.vad_min_speech_ms / frame_ms) as usize).max(1);
        let max_speech_frames =
            ((config.vad_max_speech_ms / frame_ms) as usize).max(min_speech_frames);
        let noise_floor = (config.vad_min_rms * 0.4).max(0.002);
        let backend = if detector.is_some() {
            "silero".into()
        } else {
            "energy".into()
        };

        Self {
            config,
            frame_ms,
            sample_rate,
            channels,
            preroll_cap,
            preroll: VecDeque::with_capacity(preroll_cap + 1),
            noise_floor,
            in_speech: false,
            consecutive_voice: 0,
            silence_frames: 0,
            speech_chunks: Vec::new(),
            speech_frames: 0,
            voiced_windows: 0,
            silence_limit,
            min_speech_frames,
            max_speech_frames,
            silero: detector,
            silero_buf: Vec::with_capacity(Self::SILERO_CHUNK_BYTES * 2),
            last_speech_prob: 0.0,
            backend,
        }
    }

    pub fn backend(&self) -> &str {
        &self.backend
    }

    pub fn noise_floor(&self) -> f64 {
        self.noise_floor
    }

    pub fn threshold(&self) -> f64 {
        if self.silero.is_some() {
            // Trust Silero neural speech detection down to far-field / low-SNR levels;
            // only enforce the static floor guard (`vad_min_rms`) so servo hum does not lock out speech.
            self.config.vad_min_rms
        } else {
            self.config
                .vad_min_rms
                .max(self.noise_floor * self.config.vad_noise_multiplier)
        }
    }

    pub fn sustain_threshold(&self) -> f64 {
        let ratio = self.config.vad_sustain_ratio.clamp(0.4, 1.0);
        (self.config.vad_min_rms * ratio)
            .max(self.noise_floor * (self.config.vad_noise_multiplier * ratio).max(1.15))
    }

    pub fn is_speaking(&self) -> bool {
        self.in_speech
    }

    pub fn last_speech_prob(&self) -> f32 {
        self.last_speech_prob
    }

    pub fn reset(&mut self, reset_neural: bool) {
        self.preroll.clear();
        self.in_speech = false;
        self.consecutive_voice = 0;
        self.silence_frames = 0;
        self.speech_chunks.clear();
        self.speech_frames = 0;
        self.voiced_windows = 0;
        if reset_neural && let Some(silero) = &mut self.silero {
            self.silero_buf.clear();
            self.last_speech_prob = 0.0;
            silero.reset();
        }
    }

    pub fn calibrate_noise(&mut self, pcm16: &[u8]) {
        let (rms, _, _) = measure_pcm16(pcm16);
        if rms > 0.0 {
            self.noise_floor = (0.75 * self.noise_floor + 0.25 * rms).max(0.001);
        }
    }

    fn eval_silero(&mut self, pcm16: &[u8]) -> (f32, bool) {
        let Some(silero) = &mut self.silero else {
            return (0.0, false);
        };
        self.silero_buf.extend_from_slice(pcm16);
        let mut evaluated = false;
        let mut best_prob = self.last_speech_prob;
        while self.silero_buf.len() >= Self::SILERO_CHUNK_BYTES {
            let window: Vec<u8> = self
                .silero_buf
                .drain(..Self::SILERO_CHUNK_BYTES)
                .collect();
            let prob = silero.process_chunk(&window);
            self.last_speech_prob = prob;
            best_prob = if !evaluated { prob } else { best_prob.max(prob) };
            evaluated = true;
        }
        (best_prob, evaluated)
    }

    pub fn process(
        &mut self,
        pcm16: &[u8],
        now: Option<f64>,
        suppressed: bool,
    ) -> (AudioLevel, Option<SpeechSegment>) {
        self.process_with_guard(pcm16, now, suppressed, false)
    }

    pub fn process_with_guard(
        &mut self,
        pcm16: &[u8],
        now: Option<f64>,
        suppressed: bool,
        motion_noise_guard: bool,
    ) -> (AudioLevel, Option<SpeechSegment>) {
        let ts = now.unwrap_or_else(unix_now_f64);
        let (rms, peak, dbfs) = measure_pcm16(pcm16);

        if suppressed {
            if self.in_speech
                || self.consecutive_voice > 0
                || !self.silero_buf.is_empty()
                || self.last_speech_prob > 0.0
            {
                self.reset(true);
            }
            let level = AudioLevel {
                rms: round_dp(rms, 6),
                peak: round_dp(peak, 6),
                dbfs: round_dp(dbfs, 1),
                noise_floor: round_dp(self.noise_floor, 6),
                threshold: round_dp(self.threshold(), 6),
                speaking: false,
                timestamp: ts,
                speech_prob: if self.silero.is_some() {
                    Some(0.0)
                } else {
                    None
                },
            };
            return (level, None);
        }

        let mut start_thresh = self.threshold();
        let keep_thresh = self.sustain_threshold();
        let use_silero = self.silero.is_some();
        let (win_prob, win_ran) = if use_silero {
            self.eval_silero(pcm16)
        } else {
            (0.0, false)
        };
        let cur_prob = if use_silero {
            Some((self.last_speech_prob * 1000.0).round() / 1000.0)
        } else {
            None
        };
        let mut start_prob = self.config.vad_speech_prob_start;
        let mut sustain_prob = self.config.vad_speech_prob_sustain;
        if motion_noise_guard {
            // While the duck's legs are actively stepping/turning, gently tighten VAD onset
            // so rhythmic footstep thuds don't spam empty ASR requests while normal voice commands
            // ("停下 / 别跟了 / 卸力") still pass effortlessly.
            start_prob = (start_prob + 0.12).min(0.65);
            sustain_prob = (sustain_prob + 0.08).min(0.35);
            start_thresh = (start_thresh * 2.0).max(0.006);
        }

        let mut segment = None;
        if !self.in_speech {
            if self.preroll.len() >= self.preroll_cap {
                self.preroll.pop_front();
            }
            self.preroll.push_back(pcm16.to_vec());

            let is_onset = if use_silero {
                win_prob >= start_prob && rms >= start_thresh
            } else {
                rms >= start_thresh
            };
            if is_onset {
                self.consecutive_voice += 1;
                if self.consecutive_voice >= self.config.vad_start_frames {
                    self.in_speech = true;
                    self.silence_frames = 0;
                    self.voiced_windows = if use_silero { 1 } else { 0 };
                    self.speech_chunks = self.preroll.drain(..).collect();
                    self.speech_frames = self.speech_chunks.len();
                }
            } else {
                self.consecutive_voice = 0;
                if !use_silero
                    || (self.last_speech_prob < 0.25 && rms < self.noise_floor * 2.5)
                {
                    let alpha = if rms > self.noise_floor { 0.05 } else { 0.12 };
                    self.noise_floor = ((1.0 - alpha) * self.noise_floor + alpha * rms).max(0.001);
                }
            }
        } else {
            self.speech_chunks.push(pcm16.to_vec());
            self.speech_frames += 1;
            if use_silero && win_ran && win_prob >= start_prob {
                self.voiced_windows += 1;
            }
            let is_active = if use_silero {
                win_prob >= sustain_prob
            } else {
                rms >= keep_thresh
            };
            if is_active {
                self.silence_frames = 0;
            } else {
                self.silence_frames += 1;
            }

            let ended =
                self.silence_frames >= self.silence_limit || self.speech_frames >= self.max_speech_frames;
            if ended {
                let hit_max = self.speech_frames >= self.max_speech_frames
                    && self.silence_frames < self.silence_limit;
                let keep_tail = self.silence_frames.min((250 / self.frame_ms) as usize);
                let trim = self.silence_frames.saturating_sub(keep_tail);
                let useful_len = self.speech_chunks.len().saturating_sub(trim);
                let useful_chunks = self.speech_chunks[..useful_len].to_vec();
                let active_frames = useful_chunks.len();
                let voiced_windows = self.voiced_windows;
                self.reset(use_silero);

                let min_windows = if use_silero {
                    self.config.vad_min_speech_chunks + usize::from(motion_noise_guard)
                } else {
                    0
                };
                if active_frames >= self.min_speech_frames && voiced_windows >= min_windows {
                    let total_len: usize = useful_chunks.iter().map(|c| c.len()).sum();
                    let mut raw = Vec::with_capacity(total_len);
                    for c in useful_chunks {
                        raw.extend_from_slice(&c);
                    }
                    let (seg_rms, seg_peak, seg_dbfs) = measure_pcm16(&raw);
                    if hit_max && !use_silero {
                        self.noise_floor = self.noise_floor.max(seg_rms * 0.85);
                    }
                    let peak_dbfs = (20.0 * seg_peak.max(1e-12).log10()).max(-96.0);
                    let duration_s =
                        raw.len() as f64 / (self.sample_rate as f64 * self.channels as f64 * 2.0);
                    let clean_pcm = normalize_pcm16_for_asr(&raw, 0.85, 16.0);
                    let wav_bytes = pcm16_to_wav(&clean_pcm, self.sample_rate, self.channels);
                    segment = Some(SpeechSegment {
                        pcm16: raw,
                        wav_bytes,
                        sample_rate: self.sample_rate,
                        channels: self.channels,
                        duration_s: round_dp(duration_s, 3),
                        peak_dbfs: round_dp(peak_dbfs, 1),
                        rms_dbfs: round_dp(seg_dbfs, 1),
                        captured_at: ts,
                    });
                }
            }
        }

        let level = AudioLevel {
            rms: round_dp(rms, 6),
            peak: round_dp(peak, 6),
            dbfs: round_dp(dbfs, 1),
            noise_floor: round_dp(self.noise_floor, 6),
            threshold: round_dp(start_thresh, 6),
            speaking: self.in_speech,
            timestamp: ts,
            speech_prob: cur_prob,
        };
        (level, segment)
    }
}

pub type SpeechCallback = Arc<dyn Fn(SpeechSegment) + Send + Sync>;
pub type SpeechStartCallback = Arc<dyn Fn() + Send + Sync>;

#[async_trait]
pub trait MicrophoneProvider: Send + Sync {
    fn device(&self) -> &str;
    fn is_running(&self) -> bool;
    fn vad_backend(&self) -> String;
    fn latest_level(&self) -> Option<AudioLevel>;
    fn latest_segment(&self) -> Option<SpeechSegment>;
    fn set_on_speech(&self, cb: SpeechCallback);
    /// Optional lightweight hook fired when VAD transitions from silence to active speech onset.
    fn set_on_speech_start(&self, _cb: SpeechStartCallback) {}
    async fn start(&self) -> Result<(), MicrophoneError>;
    async fn stop(&self);
    fn begin_suppress(&self);
    fn end_suppress(&self, cooldown_s: Option<f64>);
    /// Tighten VAD onset while the robot is actively stepping/turning to suppress footstep noise.
    fn set_motion_noise_guard(&self, _active: bool) {}
    async fn record_once(&self, seconds: f64) -> Result<SpeechSegment, MicrophoneError>;
}

struct SuppressState {
    depth: usize,
    until: Option<Instant>,
    warmup_calibrate_after: Option<Instant>,
    warmup_until: Option<Instant>,
}

pub struct MicrophoneStream {
    config: AudioConfig,
    device: String,
    capture_channel: String,
    raw_channels: u16,
    raw_frame_bytes: usize,
    vad_backend_name: Arc<RwLock<String>>,
    on_speech: Arc<RwLock<Option<SpeechCallback>>>,
    on_speech_start: Arc<RwLock<Option<SpeechStartCallback>>>,
    raw_tx: broadcast::Sender<Vec<u8>>,
    running: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    stop_notify: Arc<Notify>,
    suppress: Arc<StdMutex<SuppressState>>,
    motion_guard: Arc<AtomicBool>,
    latest_level: Arc<RwLock<Option<AudioLevel>>>,
    latest_segment: Arc<RwLock<Option<SpeechSegment>>>,
    task: Mutex<Option<JoinHandle<()>>>,
}

impl MicrophoneStream {
    pub fn new(config: AudioConfig) -> Result<Self, MicrophoneError> {
        let device = resolve_hat_device(&config.voice_device_json, &config.alsa_device)?;
        let mode = config.mic_capture_channel.trim().to_ascii_lowercase();
        let capture_channel = if mode == "right" || mode == "left" {
            mode
        } else {
            "mono".into()
        };
        let raw_channels = if capture_channel == "right" || capture_channel == "left" {
            2
        } else {
            config.mic_channels
        };
        let raw_frame_bytes = (config.mic_sample_rate as usize
            * raw_channels as usize
            * 2
            * config.mic_frame_ms as usize)
            / 1000;
        let (raw_tx, _) = broadcast::channel(64);
        let initial_backend = config.vad_backend.clone();
        Ok(Self {
            config,
            device,
            capture_channel,
            raw_channels,
            raw_frame_bytes,
            vad_backend_name: Arc::new(RwLock::new(initial_backend)),
            on_speech: Arc::new(RwLock::new(None)),
            on_speech_start: Arc::new(RwLock::new(None)),
            raw_tx,
            running: Arc::new(AtomicBool::new(false)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            stop_notify: Arc::new(Notify::new()),
            suppress: Arc::new(StdMutex::new(SuppressState {
                depth: 0,
                until: None,
                warmup_calibrate_after: None,
                warmup_until: None,
            })),
            motion_guard: Arc::new(AtomicBool::new(false)),
            latest_level: Arc::new(RwLock::new(None)),
            latest_segment: Arc::new(RwLock::new(None)),
            task: Mutex::new(None),
        })
    }

    async fn configure_hat_mixer(device: &str, config: &AudioConfig) {
        if !device.ends_with("aic3104") {
            return;
        }
        let Some(amixer) = find_in_path("amixer") else {
            return;
        };
        if config.mic_enable_hpf {
            // `ADC HPF Cut-off` has 2 enum items (Left, Right); set BOTH to `1` (`0.0045xFs` ≈ 72Hz)
            // so the Right channel (`Mic3R`) actually enables hardware HPF instead of staying Disabled!
            let _ = tokio::time::timeout(
                Duration::from_secs(3),
                Command::new(&amixer)
                    .args(["-c", "aic3104", "cset", "name=ADC HPF Cut-off", "1,1"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status(),
            )
            .await;
        }
        let pga = config.mic_pga_volume;
        if (1..=119).contains(&pga) {
            let val = format!("{pga},{pga}");
            let _ = tokio::time::timeout(
                Duration::from_secs(3),
                Command::new(&amixer)
                    .args(["-c", "aic3104", "cset", "name=PGA Capture Volume", &val])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status(),
            )
            .await;
        }
    }
}

#[async_trait]
impl MicrophoneProvider for MicrophoneStream {
    fn device(&self) -> &str {
        &self.device
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    fn vad_backend(&self) -> String {
        self.vad_backend_name
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "energy".into())
    }

    fn latest_level(&self) -> Option<AudioLevel> {
        self.latest_level.read().ok().and_then(|g| g.clone())
    }

    fn latest_segment(&self) -> Option<SpeechSegment> {
        self.latest_segment.read().ok().and_then(|g| g.clone())
    }

    fn set_on_speech(&self, cb: SpeechCallback) {
        if let Ok(mut slot) = self.on_speech.write() {
            *slot = Some(cb);
        }
    }

    fn set_on_speech_start(&self, cb: SpeechStartCallback) {
        if let Ok(mut slot) = self.on_speech_start.write() {
            *slot = Some(cb);
        }
    }

    async fn start(&self) -> Result<(), MicrophoneError> {
        if self.is_running() {
            return Ok(());
        }
        let arecord = find_in_path("arecord")
            .ok_or_else(|| MicrophoneError::Failed("系统缺少 arecord 命令，无法接管 ALSA 麦克风".into()))?;

        Self::configure_hat_mixer(&self.device, &self.config).await;

        let vad_cfg = self.config.clone();
        let vad = tokio::task::spawn_blocking(move || AdaptiveEnergyVAD::new(vad_cfg))
            .await
            .map_err(|e| MicrophoneError::Failed(format!("初始化 VAD 失败: {e}")))?;
        let backend_name = vad.backend().to_owned();
        if let Ok(mut w) = self.vad_backend_name.write() {
            *w = backend_name.clone();
        }

        self.stop_flag.store(false, Ordering::SeqCst);
        self.running.store(true, Ordering::SeqCst);

        let config = self.config.clone();
        let device = self.device.clone();
        let capture_channel = self.capture_channel.clone();
        let raw_channels = self.raw_channels;
        let raw_frame_bytes = self.raw_frame_bytes;
        let on_speech = self.on_speech.clone();
        let on_speech_start = self.on_speech_start.clone();
        let raw_tx = self.raw_tx.clone();
        let running = self.running.clone();
        let stop_flag = self.stop_flag.clone();
        let stop_notify = self.stop_notify.clone();
        let suppress = self.suppress.clone();
        let motion_guard = self.motion_guard.clone();
        let latest_level = self.latest_level.clone();
        let latest_segment = self.latest_segment.clone();

        info!(
            "HAT 麦克风已接管: device={} channel={} rate={}Hz frame={}ms vad={}",
            device, capture_channel, config.mic_sample_rate, config.mic_frame_ms, backend_name
        );

        let handle = tokio::spawn(async move {
            let mut vad = vad;
            while !stop_flag.load(Ordering::Relaxed) {
                if config.mic_warmup_s > 0.0
                    && let Ok(mut s) = suppress.lock()
                {
                    let now = Instant::now();
                    let cal = now + Duration::from_secs_f64((config.mic_warmup_s * 0.4).min(0.35));
                    let until = now + Duration::from_secs_f64(config.mic_warmup_s);
                    s.warmup_calibrate_after = Some(cal);
                    s.warmup_until = Some(until);
                    s.until = Some(s.until.map_or(until, |prev| prev.max(until)));
                }

                let mut child = match Command::new(&arecord)
                    .args([
                        "-q",
                        "-D",
                        &device,
                        "-t",
                        "raw",
                        "-f",
                        "S16_LE",
                        "-c",
                        &raw_channels.to_string(),
                        "-r",
                        &config.mic_sample_rate.to_string(),
                        "--buffer-time=120000",
                        "--period-time=20000",
                    ])
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                {
                    Ok(c) => c,
                    Err(e) => {
                        error!("启动 arecord 失败: {e}，2 秒后重试");
                        tokio::select! {
                            _ = tokio::time::sleep(Duration::from_secs(2)) => continue,
                            _ = stop_notify.notified() => break,
                        }
                    }
                };

                let mut stdout = child.stdout.take().unwrap();
                let stderr = child.stderr.take().unwrap();
                let stderr_buf = Arc::new(StdMutex::new(VecDeque::<String>::with_capacity(8)));
                let stderr_buf_clone = stderr_buf.clone();
                let stderr_task = tokio::spawn(async move {
                    let mut lines = BufReader::new(stderr).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        let t = line.trim();
                        if !t.is_empty()
                            && let Ok(mut q) = stderr_buf_clone.lock()
                        {
                            if q.len() >= 8 {
                                q.pop_front();
                            }
                            q.push_back(t.chars().take(300).collect());
                        }
                    }
                });

                let mut buf = Vec::with_capacity(raw_frame_bytes * 4);
                let mut read_tmp = vec![0u8; (raw_frame_bytes * 4).max(4096)];
                let mut denoiser = SpectralDenoiser::new();

                loop {
                    let n = tokio::select! {
                        _ = stop_notify.notified() => {
                            let _ = child.kill().await;
                            break;
                        }
                        res = stdout.read(&mut read_tmp) => {
                            match res {
                                Ok(0) => break,
                                Ok(n) => n,
                                Err(e) => {
                                    error!("读取麦克风音频流失败: {e}");
                                    break;
                                }
                            }
                        }
                    };
                    buf.extend_from_slice(&read_tmp[..n]);
                    while buf.len() >= raw_frame_bytes {
                        let raw_frame: Vec<u8> = buf.drain(..raw_frame_bytes).collect();
                        let frame = if capture_channel == "right" || capture_channel == "left" {
                            extract_channel_s16le(&raw_frame, &capture_channel)
                        } else {
                            raw_frame
                        };

                        let (calibrating, suppressed) = {
                            let now = Instant::now();
                            let s = suppress.lock().unwrap();
                            let cal = s.depth == 0
                                && s.warmup_calibrate_after.is_some_and(|a| now >= a)
                                && s.warmup_until.is_some_and(|u| now < u);
                            let sup = s.depth > 0 || s.until.is_some_and(|u| now < u);
                            (cal, sup)
                        };

                        // Suppress stationary chassis/servo/fan hum BEFORE Silero VAD & ASR,
                        // freezing noise PSD during TTS playback or active human speech.
                        let allow_noise_update = calibrating
                            || (!suppressed && !vad.is_speaking() && vad.last_speech_prob() < 0.12);
                        let denoised = denoiser.process_pcm16(&frame, allow_noise_update);
                        let clean_frame = boost_pcm16_soft_limit(&denoised, 2.5);
                        let _ = raw_tx.send(clean_frame.clone());

                        if calibrating {
                            vad.calibrate_noise(&clean_frame);
                        }
                        let motion_active = motion_guard.load(Ordering::Relaxed);
                        let was_speaking = vad.is_speaking();
                        let (level, maybe_seg) =
                            vad.process_with_guard(&clean_frame, None, suppressed, motion_active);
                        if !was_speaking
                            && level.speaking
                            && config.vad_enabled
                            && let Some(cb) = on_speech_start.read().ok().and_then(|g| g.clone())
                        {
                            cb();
                        }
                        if let Ok(mut w) = latest_level.write() {
                            *w = Some(level);
                        }
                        if let Some(seg) = maybe_seg {
                            if let Ok(mut w) = latest_segment.write() {
                                *w = Some(seg.clone());
                            }
                            info!(
                                "VAD 检测到语音段: {:.2}s (rms={:.1} dBFS, peak={:.1} dBFS)",
                                seg.duration_s, seg.rms_dbfs, seg.peak_dbfs
                            );
                            if config.vad_enabled
                                && let Some(cb) = on_speech.read().ok().and_then(|g| g.clone())
                            {
                                cb(seg);
                            }
                        }
                    }
                }

                let status = child.wait().await.ok();
                stderr_task.abort();
                if stop_flag.load(Ordering::Relaxed) {
                    break;
                }
                let detail = stderr_buf
                    .lock()
                    .map(|q| q.iter().cloned().collect::<Vec<_>>().join("; "))
                    .unwrap_or_default();
                error!(
                    "arecord 意外退出 (rc={:?}): {}，2 秒后自动重连",
                    status.and_then(|s| s.code()),
                    detail
                );
                vad.reset(true);
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(2)) => {},
                    _ = stop_notify.notified() => break,
                }
            }
            running.store(false, Ordering::SeqCst);
        });

        *self.task.lock().await = Some(handle);
        Ok(())
    }

    async fn stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        self.stop_notify.notify_waiters();
        if let Some(handle) = self.task.lock().await.take() {
            let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
        }
        self.running.store(false, Ordering::SeqCst);
    }

    fn begin_suppress(&self) {
        if let Ok(mut s) = self.suppress.lock() {
            s.depth += 1;
        }
    }

    fn end_suppress(&self, cooldown_s: Option<f64>) {
        let delay = cooldown_s
            .unwrap_or(self.config.post_speak_cooldown_s)
            .max(0.0);
        if let Ok(mut s) = self.suppress.lock() {
            s.depth = s.depth.saturating_sub(1);
            let until = Instant::now() + Duration::from_secs_f64(delay);
            s.until = Some(s.until.map_or(until, |prev| prev.max(until)));
        }
    }

    fn set_motion_noise_guard(&self, active: bool) {
        self.motion_guard.store(active, Ordering::Relaxed);
    }

    async fn record_once(&self, seconds: f64) -> Result<SpeechSegment, MicrophoneError> {
        if seconds <= 0.0 {
            return Err(MicrophoneError::Failed("录音时长必须大于 0".into()));
        }
        let target_bytes = (self.config.mic_sample_rate as f64
            * self.config.mic_channels as f64
            * 2.0
            * seconds) as usize;
        let was_running = self.is_running();
        let mut rx = self.raw_tx.subscribe();
        if !was_running {
            self.start().await?;
        }
        let mut raw = Vec::with_capacity(target_bytes);
        let res = tokio::time::timeout(
            Duration::from_secs_f64(seconds + 3.0),
            async {
                while raw.len() < target_bytes {
                    match rx.recv().await {
                        Ok(chunk) => raw.extend_from_slice(&chunk),
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
            },
        )
        .await;
        if !was_running {
            self.stop().await;
        }
        if res.is_err() || raw.len() < target_bytes {
            return Err(MicrophoneError::Failed("麦克风录音超时，请检查 HAT 声卡连接".into()));
        }
        raw.truncate(target_bytes);
        let (_, peak, dbfs) = measure_pcm16(&raw);
        let peak_dbfs = (20.0 * peak.max(1e-12).log10()).max(-96.0);
        let duration_s = raw.len() as f64
            / (self.config.mic_sample_rate as f64 * self.config.mic_channels as f64 * 2.0);
        let wav_bytes = pcm16_to_wav(&raw, self.config.mic_sample_rate, self.config.mic_channels);
        Ok(SpeechSegment {
            pcm16: raw,
            wav_bytes,
            sample_rate: self.config.mic_sample_rate,
            channels: self.config.mic_channels,
            duration_s: round_dp(duration_s, 3),
            peak_dbfs: round_dp(peak_dbfs, 1),
            rms_dbfs: round_dp(dbfs, 1),
            captured_at: unix_now_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicUsize};

    pub(crate) fn sine_pcm16(amp: f64, duration_ms: u32, rate: u32) -> Vec<u8> {
        let n = (rate * duration_ms / 1000) as usize;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (amp * 32767.0 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / rate as f64).sin())
                as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_dc_offset_removed_and_right_channel_extraction() {
        let mut dc_only = Vec::with_capacity(320 * 2);
        for _ in 0..320 {
            dc_only.extend_from_slice(&(-12000i16).to_le_bytes());
        }
        let (rms, peak, dbfs) = measure_pcm16(&dc_only);
        assert!(rms.abs() < 1e-6);
        assert!(peak.abs() < 1e-6);
        assert!(dbfs <= -90.0);

        let stereo_samples: [i16; 8] = [0, 1000, 0, -2000, 0, 3000, 0, -4000];
        let mut stereo = Vec::new();
        for s in stereo_samples {
            stereo.extend_from_slice(&s.to_le_bytes());
        }
        let right = extract_channel_s16le(&stereo, "right");
        let left = extract_channel_s16le(&stereo, "left");
        let right_i16: Vec<i16> = right
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        let left_i16: Vec<i16> = left
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(right_i16, vec![1000, -2000, 3000, -4000]);
        assert_eq!(left_i16, vec![0, 0, 0, 0]);
    }

    #[test]
    fn test_vad_detects_speech_and_respects_suppression() {
        let cfg = AudioConfig {
            vad_backend: "energy".into(),
            vad_start_frames: 3,
            vad_silence_ms: 200,
            vad_min_speech_ms: 120,
            ..Default::default()
        };
        let mut vad = AdaptiveEnergyVAD::with_detector(cfg, None);

        let quiet = sine_pcm16(0.001, 20, 16000);
        let loud = sine_pcm16(0.25, 20, 16000);

        for _ in 0..10 {
            assert!(vad.process(&quiet, None, false).1.is_none());
        }
        for _ in 0..15 {
            assert!(vad.process(&loud, None, true).1.is_none());
            assert!(!vad.is_speaking());
        }

        let mut emitted = Vec::new();
        for _ in 0..15 {
            if let Some(seg) = vad.process(&loud, None, false).1 {
                emitted.push(seg);
            }
        }
        for _ in 0..15 {
            if let Some(seg) = vad.process(&quiet, None, false).1 {
                emitted.push(seg);
            }
        }
        assert_eq!(emitted.len(), 1);
        assert!(emitted[0].duration_s > 0.2);
        assert!(emitted[0].wav_bytes.starts_with(b"RIFF"));
    }

    #[test]
    fn test_vad_hysteresis_keeps_soft_syllables() {
        let cfg = AudioConfig {
            vad_backend: "energy".into(),
            vad_min_rms: 0.013,
            vad_sustain_ratio: 0.72,
            vad_start_frames: 3,
            vad_silence_ms: 200,
            vad_min_speech_ms: 200,
            ..Default::default()
        };
        let mut vad = AdaptiveEnergyVAD::with_detector(cfg, None);

        let noise = sine_pcm16(0.005, 20, 16000);
        let onset = sine_pcm16(0.030, 20, 16000);
        let soft = sine_pcm16(0.016, 20, 16000);

        for _ in 0..10 {
            vad.process(&noise, None, false);
        }
        for _ in 0..5 {
            vad.process(&onset, None, false);
        }
        assert!(vad.is_speaking());
        for _ in 0..20 {
            assert!(vad.process(&soft, None, false).1.is_none());
            assert!(vad.is_speaking());
        }
        let mut emitted = Vec::new();
        for _ in 0..15 {
            if let Some(seg) = vad.process(&noise, None, false).1 {
                emitted.push(seg);
            }
        }
        assert_eq!(emitted.len(), 1);
        assert!(emitted[0].duration_s >= 0.5);
    }

    #[test]
    fn test_silero_neural_vad_rejects_loud_noise_and_captures_speech() {
        struct FakeSilero {
            prob_bits: Arc<AtomicU32>,
            resets: Arc<AtomicUsize>,
        }
        impl SpeechDetector for FakeSilero {
            fn process_chunk(&mut self, chunk: &[u8]) -> f32 {
                assert_eq!(chunk.len(), 1024);
                f32::from_bits(self.prob_bits.load(Ordering::Relaxed))
            }
            fn reset(&mut self) {
                self.resets.fetch_add(1, Ordering::Relaxed);
            }
        }

        let prob_bits = Arc::new(AtomicU32::new(0.01f32.to_bits()));
        let resets = Arc::new(AtomicUsize::new(0));

        let cfg = AudioConfig {
            vad_start_frames: 3,
            vad_silence_ms: 200,
            vad_min_speech_ms: 160,
            vad_min_speech_chunks: 3,
            ..Default::default()
        };

        let mut vad = AdaptiveEnergyVAD::with_detector(
            cfg,
            Some(Box::new(FakeSilero {
                prob_bits: prob_bits.clone(),
                resets: resets.clone(),
            })),
        );
        assert_eq!(vad.backend(), "silero");

        let noise = sine_pcm16(0.030, 20, 16000);
        let loud_bump = sine_pcm16(0.80, 20, 16000);
        let speech = sine_pcm16(0.08, 20, 16000);

        for _ in 0..15 {
            vad.calibrate_noise(&noise);
        }

        // Loud non-speech bump (prob=0.01) must never trigger or inflate noise_floor
        prob_bits.store(0.01f32.to_bits(), Ordering::Relaxed);
        let floor_before = vad.noise_floor();
        for _ in 0..30 {
            let (lvl, seg) = vad.process(&loud_bump, None, false);
            assert!(seg.is_none());
            assert!(!lvl.speaking);
        }
        assert!((vad.noise_floor() - floor_before).abs() < 1e-4);

        // Real speech (prob=0.95) followed by silence emits one segment
        prob_bits.store(0.95f32.to_bits(), Ordering::Relaxed);
        let mut emitted = Vec::new();
        for _ in 0..20 {
            if let Some(seg) = vad.process(&speech, None, false).1 {
                emitted.push(seg);
            }
        }
        assert!(vad.is_speaking());
        prob_bits.store(0.05f32.to_bits(), Ordering::Relaxed);
        for _ in 0..15 {
            if let Some(seg) = vad.process(&noise, None, false).1 {
                emitted.push(seg);
            }
        }
        assert_eq!(emitted.len(), 1);
        assert!(emitted[0].duration_s > 0.25);
        assert!(resets.load(Ordering::Relaxed) >= 1);

        // Far-field speech inside servo hum (same RMS as noise_floor, Silero prob=0.72) must STILL trigger!
        prob_bits.store(0.72f32.to_bits(), Ordering::Relaxed);
        let mut far_emitted = Vec::new();
        for _ in 0..16 {
            if let Some(seg) = vad.process(&noise, None, false).1 {
                far_emitted.push(seg);
            }
        }
        assert!(vad.is_speaking(), "far-field speech inside servo hum should trigger Silero VAD");
        prob_bits.store(0.05f32.to_bits(), Ordering::Relaxed);
        for _ in 0..15 {
            if let Some(seg) = vad.process(&noise, None, false).1 {
                far_emitted.push(seg);
            }
        }
        assert_eq!(far_emitted.len(), 1);
    }
}
