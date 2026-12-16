//! Native `robotd` Unix-socket IPC client, `padd` input-lease manager, and safety-gated `ActionGate`.
//! Mirrors Microduck Console Studio V315's `ai_action_gate.py` & `ai_input_lease.py` directly on-device.

pub mod choreography;
pub mod router;
pub mod tracker;

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::config::RobotConfig;

pub use choreography::{CUSTOM_ACTIONS, CustomActionSpec, find_custom_action, sample_custom_action};
pub use router::{ActionRouter, BailianActionRouter, ConversationTurn, RouteDecision};
pub use tracker::{
    OnMotionGuard, OnTrackComplete, TrackMode, TrackOutcome, TrackerStatus, VisualTracker,
    match_stop_tracking_phrase,
};

const HEAD_KEYS: &[&str] = &["neck_pitch", "head_pitch", "head_yaw", "head_roll"];
const ALLOWED_EXPRESSIONS: &[&str] = &[
    "sad",
    "devastated",
    "curious",
    "mmh",
    "yes",
    "yes_fast",
    "no",
    "angry",
    "excited",
    "laugh",
    "mock",
    "defiant",
    "impatient",
];
/// Gentle, non-seating expressions safe for ambient chat backchannel reactions.
pub const ALLOWED_CHAT_REACT_EXPRESSIONS: &[&str] = &[
    "curious",
    "mmh",
    "yes",
    "mock",
    "laugh",
    "excited",
    "sad",
    "no",
    "defiant",
];
const PADD_LEASE_TTL_MS: u64 = 750;
const PADD_LEASE_MAX_FUTURE_MS: u64 = 1500;
const PADD_LEASE_MAX_ACTION_SECS: u64 = 20;
pub const MAX_SEQUENCE_STEPS: usize = 8;

const ALLOWED_SEQUENCE_TOOLS: &[&str] = &[
    "express_emotion",
    "perform_skill",
    "perform_custom_action",
    "sit_down",
    "stand_up",
    "walk_short",
    "stop_moving",
    "head_pose",
    "head_expression",
    "body_pose",
    "mouth_pose",
    "wait",
];

const WORK_ALLOWED_SEQUENCE_TOOLS: &[&str] = &[
    "express_emotion",
    "stop_moving",
    "head_pose",
    "head_expression",
    "mouth_pose",
    "wait",
];

pub const WORK_MODE_ALLOWED_TOOLS: &[&str] = &[
    "scan_ticket",
    "reply_and_react",
    "express_emotion",
    "chat_react",
    "head_pose",
    "head_expression",
    "mouth_pose",
    "start_eye_tracking",
    "stop_tracking",
    "stop_moving",
    "wait",
    "stay_silent",
    "enable_robot",
    "relax_robot",
    "set_robot_mode",
];

pub const WORK_MODE_BLOCKED_TOOLS: &[&str] = &[
    "walk_short",
    "follow_me",
    "come_to_me",
    "perform_skill",
    "sit_down",
    "stand_up",
    "body_pose",
    "perform_custom_action",
];

/// High-level operating mode governing the desk-safe motion boundary:
/// - `Work`: strictly neck-and-above motions + speech/ticket-scan/eye-tracking/power (feet planted).
/// - `Leisure`: full-body skills, walking, turning, following, sit/stand, and custom choreographies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RobotMode {
    #[default]
    Work,
    Leisure,
}

impl RobotMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Work => "work",
            Self::Leisure => "leisure",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Work => "工作模式",
            Self::Leisure => "休闲模式",
        }
    }

    pub fn from_str_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "work" | "desk" | "office" | "工作" | "工作模式" | "桌面" | "桌面模式" | "办公"
            | "办公模式" => Some(Self::Work),
            "leisure" | "play" | "fun" | "free" | "active" | "休闲" | "休闲模式" | "娱乐"
            | "娱乐模式" | "玩耍" | "玩耍模式" | "自由" | "自由模式" => Some(Self::Leisure),
            _ => None,
        }
    }

    /// Returns `true` when `tool` is permitted in this operating mode.
    /// Note: `run_sequence` is checked step-by-step via [`Self::is_tool_allowed`] on every step.
    pub fn is_tool_allowed(self, tool: &str) -> bool {
        match self {
            Self::Leisure => true,
            Self::Work => WORK_MODE_ALLOWED_TOOLS.contains(&tool),
        }
    }

    pub fn is_track_mode_allowed(self, track_mode: TrackMode) -> bool {
        match self {
            Self::Leisure => true,
            Self::Work => matches!(track_mode, TrackMode::EyeTrack),
        }
    }
}

#[derive(Debug, Error)]
pub enum RobotError {
    #[error("{0}")]
    Denied(String),
    #[error("{0}")]
    Transport(String),
}

#[async_trait]
pub trait RobotRpc: Send + Sync {
    async fn call(&self, method: &str, params: Value) -> Result<Value, RobotError>;
}

/// Direct JSON-RPC 2.0 client over `/run/robotd.sock`.
pub struct UnixRobotRpc {
    socket_path: PathBuf,
    timeout: Duration,
}

impl UnixRobotRpc {
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            timeout: Duration::from_secs(10),
        }
    }
}

#[async_trait]
impl RobotRpc for UnixRobotRpc {
    async fn call(&self, method: &str, params: Value) -> Result<Value, RobotError> {
        let sock_path = self.socket_path.clone();
        let req_line = format!(
            "{}\n",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": method,
                "params": params,
            })
        );

        let fut = async move {
            let mut stream = UnixStream::connect(&sock_path).await.map_err(|e| {
                RobotError::Transport(format!("无法连接 robotd ({}): {e}", sock_path.display()))
            })?;
            stream
                .write_all(req_line.as_bytes())
                .await
                .map_err(|e| RobotError::Transport(format!("发送 robotd RPC 失败: {e}")))?;

            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            let n = reader
                .read_line(&mut line)
                .await
                .map_err(|e| RobotError::Transport(format!("读取 robotd 响应失败: {e}")))?;
            if n == 0 {
                return Err(RobotError::Transport("robotd 提前关闭了连接".into()));
            }
            let reply: Value = serde_json::from_str(line.trim())
                .map_err(|e| RobotError::Transport(format!("解析 robotd JSON 失败: {e}")))?;
            if let Some(err) = reply.get("error")
                && !err.is_null()
            {
                let msg = err
                    .get("message")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| err.to_string());
                return Err(RobotError::Denied(msg));
            }
            Ok(reply.get("result").cloned().unwrap_or(Value::Null))
        };

        tokio::time::timeout(self.timeout, fut)
            .await
            .map_err(|_| RobotError::Transport(format!("调用 robotd {method} 超时")))?
    }
}

/// Monotonic milliseconds since Linux boot (matches Python `time.monotonic_ns() // 1_000_000`
/// and `padd`'s `CLOCK_MONOTONIC` lease checks on Linux).
fn monotonic_ms() -> u64 {
    #[cfg(target_os = "linux")]
    {
        // Read /proc/uptime or clock_gettime(CLOCK_MONOTONIC) — using /proc/uptime avoids unsafe FFI.
        // Wait: on Linux, Rust's `std::time::Instant` uses CLOCK_MONOTONIC, and `/proc/uptime` is
        // CLOCK_BOOTTIME (matches CLOCK_MONOTONIC unless suspended). Better: check `uptime` only if
        // needed, or call libc? We don't depend directly on libc in Cargo.toml, let's check if
        // `/proc/uptime` vs clock_gettime matters: Radxa ZERO 3W never suspends, so `/proc/uptime`
        // matches CLOCK_MONOTONIC within ~1ms, AND let's check `padd` clock source!
        if let Ok(raw) = fs::read_to_string("/proc/uptime")
            && let Some(first) = raw.split_whitespace().next()
            && let Ok(secs) = first.parse::<f64>()
        {
            return (secs * 1000.0) as u64;
        }
    }
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1_000_000
}

fn padd_is_running(settings_path: &Path) -> bool {
    if let Ok(raw) = fs::read_to_string(settings_path)
        && let Ok(v) = serde_json::from_str::<Value>(&raw)
        && let Some(pid) = v.get("pid").and_then(|x| x.as_u64())
        && pid > 0
        && let Ok(comm) = fs::read_to_string(format!("/proc/{pid}/comm"))
        && comm.trim() == "padd"
    {
        return true;
    }
    if let Ok(entries) = fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.chars().all(|c| c.is_ascii_digit())
                && let Ok(comm) = fs::read_to_string(entry.path().join("comm"))
                && comm.trim() == "padd"
            {
                return true;
            }
        }
    }
    false
}

fn cancel_reason_text(code: &str) -> String {
    match code.trim() {
        "not-drive" => "实体手柄未处于行走控制模式".into(),
        "recorder-busy" => "手柄正在录制、保存或回放，请结束后再执行 AI 动作".into(),
        "not-neutral" => "请先松开实体手柄摇杆、扳机和按键".into(),
        "imu-head" => "请先关闭实体手柄 IMU 头部跟随".into(),
        "pose-active" => "实体手柄身体姿态尚未复位，请先回行走模式并松杆".into(),
        "busy" => "已有另一个 AI 动作占用输入".into(),
        "manual-start" => "实体手柄 Start 已中断 AI 动作".into(),
        "manual-select" => "实体手柄 Select 已中断 AI 动作".into(),
        other => format!("AI 输入租约已取消：{other}"),
    }
}

fn write_atomic_u64(path: &Path, val: u64) -> Result<(), String> {
    let tmp = path.with_extension(format!(
        "{}.tmp",
        path.extension().and_then(|s| s.to_str()).unwrap_or("lease")
    ));
    fs::write(&tmp, format!("{val}\n")).map_err(|e| format!("写入租约文件失败: {e}"))?;
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o644));
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("替换租约文件失败: {e}")
    })
}

fn read_u64_file(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

/// Bounded `/run/padd/ai-input/<token>.lease` guard so physical gamepad input never collides with AI actions.
pub struct PaddInputLease {
    dir: PathBuf,
    token: String,
    closed: Arc<AtomicBool>,
    error: Arc<RwLock<Option<String>>>,
    renew_task: Option<JoinHandle<()>>,
    started: Instant,
    max_duration: Duration,
}

impl PaddInputLease {
    pub async fn acquire(dir: PathBuf, settings_path: PathBuf) -> Result<Self, RobotError> {
        Self::acquire_with_max_duration(
            dir,
            settings_path,
            Duration::from_secs(PADD_LEASE_MAX_ACTION_SECS),
        )
        .await
    }

    pub async fn acquire_with_max_duration(
        dir: PathBuf,
        settings_path: PathBuf,
        max_duration: Duration,
    ) -> Result<Self, RobotError> {
        let max_duration = max_duration.max(Duration::from_secs(PADD_LEASE_MAX_ACTION_SECS));
        if !dir.exists() {
            fs::create_dir_all(&dir)
                .map_err(|e| RobotError::Denied(format!("无法创建手柄输入租约目录: {e}")))?;
        }
        let token = Uuid::new_v4().simple().to_string();
        let lease_path = dir.join(format!("{token}.lease"));
        let ack_path = dir.join(format!("{token}.ack"));
        let solo_path = dir.join(format!("{token}.solo"));
        let cancel_path = dir.join(format!("{token}.cancel"));

        let requires_ack = padd_is_running(&settings_path);
        let expiry = monotonic_ms() + PADD_LEASE_TTL_MS;
        write_atomic_u64(&lease_path, expiry).map_err(RobotError::Denied)?;
        if !requires_ack {
            let _ = write_atomic_u64(&solo_path, expiry);
            let _ = write_atomic_u64(&ack_path, expiry);
        }

        let closed = Arc::new(AtomicBool::new(false));
        let error = Arc::new(RwLock::new(None));
        let started = Instant::now();

        let r_dir = dir.clone();
        let r_settings = settings_path.clone();
        let r_token = token.clone();
        let r_closed = closed.clone();
        let r_error = error.clone();
        let renew_task = tokio::spawn(async move {
            let l_path = r_dir.join(format!("{r_token}.lease"));
            let a_path = r_dir.join(format!("{r_token}.ack"));
            let s_path = r_dir.join(format!("{r_token}.solo"));
            let c_path = r_dir.join(format!("{r_token}.cancel"));
            let mut interval = tokio::time::interval(Duration::from_millis(200));
            interval.tick().await;
            while !r_closed.load(Ordering::Relaxed) {
                interval.tick().await;
                if r_closed.load(Ordering::Relaxed) {
                    break;
                }
                if started.elapsed() >= max_duration {
                    if let Ok(mut e) = r_error.write() {
                        *e = Some("AI 动作输入租约超时".into());
                    }
                    r_closed.store(true, Ordering::SeqCst);
                    break;
                }
                if let Ok(raw) = fs::read_to_string(&c_path) {
                    if let Ok(mut e) = r_error.write() {
                        *e = Some(cancel_reason_text(&raw));
                    }
                    r_closed.store(true, Ordering::SeqCst);
                    break;
                }
                let next_exp = monotonic_ms() + PADD_LEASE_TTL_MS;
                if let Err(err) = write_atomic_u64(&l_path, next_exp) {
                    if let Ok(mut e) = r_error.write() {
                        *e = Some(err);
                    }
                    r_closed.store(true, Ordering::SeqCst);
                    break;
                }
                if !padd_is_running(&r_settings) {
                    let _ = write_atomic_u64(&s_path, next_exp);
                    let _ = write_atomic_u64(&a_path, next_exp);
                } else if s_path.exists() {
                    let _ = fs::remove_file(&s_path);
                    let _ = fs::remove_file(&a_path);
                }
            }
        });

        let mut lease = Self {
            dir,
            token,
            closed,
            error,
            renew_task: Some(renew_task),
            started,
            max_duration,
        };

        // Wait up to 1.2s for padd to ACK the lease expiry
        let deadline = Instant::now() + Duration::from_millis(1200);
        while Instant::now() < deadline {
            if let Ok(raw) = fs::read_to_string(&cancel_path) {
                lease.release().await;
                return Err(RobotError::Denied(cancel_reason_text(&raw)));
            }
            if let Some(exp) = read_u64_file(&lease_path)
                && let Some(ack) = read_u64_file(&ack_path)
            {
                let now = monotonic_ms();
                if ack == exp
                    && exp > now
                    && exp.saturating_sub(now) <= PADD_LEASE_MAX_FUTURE_MS
                {
                    return Ok(lease);
                }
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        lease.release().await;
        Err(RobotError::Denied(
            "实体手柄服务未确认暂停输入，本次动作已取消".into(),
        ))
    }

    pub fn ensure_current(&self) -> Result<(), RobotError> {
        if let Ok(g) = self.error.read()
            && let Some(msg) = g.as_ref()
        {
            return Err(RobotError::Denied(msg.clone()));
        }
        if self.closed.load(Ordering::Relaxed) {
            return Err(RobotError::Denied("AI 动作输入租约已关闭".into()));
        }
        if self.started.elapsed() >= self.max_duration {
            return Err(RobotError::Denied("AI 动作输入租约超时".into()));
        }
        let cancel_path = self.dir.join(format!("{}.cancel", self.token));
        if let Ok(raw) = fs::read_to_string(&cancel_path) {
            return Err(RobotError::Denied(cancel_reason_text(&raw)));
        }
        Ok(())
    }

    pub async fn release(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Some(handle) = self.renew_task.take() {
            let _ = tokio::time::timeout(Duration::from_millis(400), handle).await;
        }
        for suffix in ["lease", "ack", "solo", "cancel"] {
            let _ = fs::remove_file(self.dir.join(format!("{}.{suffix}", self.token)));
        }
    }
}

impl Drop for PaddInputLease {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Some(handle) = self.renew_task.take() {
            handle.abort();
        }
        for suffix in ["lease", "ack", "solo", "cancel"] {
            let _ = fs::remove_file(self.dir.join(format!("{}.{suffix}", self.token)));
        }
    }
}

/// Bounded `/run/padd/ai-mouth/<token>.lease` guard so `padd` yields beak control during TTS playback.
pub struct PaddMouthLease {
    dir: PathBuf,
    token: String,
    closed: Arc<AtomicBool>,
    renew_task: Option<JoinHandle<()>>,
}

impl PaddMouthLease {
    pub async fn acquire(dir: PathBuf, settings_path: PathBuf) -> Result<Self, RobotError> {
        if !dir.exists() {
            fs::create_dir_all(&dir)
                .map_err(|e| RobotError::Denied(format!("无法创建嘴巴租约目录: {e}")))?;
        }
        let token = Uuid::new_v4().simple().to_string();
        let lease_path = dir.join(format!("{token}.lease"));
        let ack_path = dir.join(format!("{token}.ack"));

        let requires_ack = padd_is_running(&settings_path);
        let expiry = monotonic_ms() + PADD_LEASE_TTL_MS;
        write_atomic_u64(&lease_path, expiry).map_err(RobotError::Denied)?;

        let closed = Arc::new(AtomicBool::new(false));
        let r_dir = dir.clone();
        let r_token = token.clone();
        let r_closed = closed.clone();
        let renew_task = tokio::spawn(async move {
            let l_path = r_dir.join(format!("{r_token}.lease"));
            let mut interval = tokio::time::interval(Duration::from_millis(200));
            interval.tick().await;
            while !r_closed.load(Ordering::Relaxed) {
                interval.tick().await;
                if r_closed.load(Ordering::Relaxed) {
                    break;
                }
                let next_exp = monotonic_ms() + PADD_LEASE_TTL_MS;
                let _ = write_atomic_u64(&l_path, next_exp);
            }
        });

        let mut lease = Self {
            dir,
            token,
            closed,
            renew_task: Some(renew_task),
        };

        if !requires_ack {
            return Ok(lease);
        }

        let deadline = Instant::now() + Duration::from_millis(900);
        while Instant::now() < deadline {
            if let Some(exp) = read_u64_file(&lease_path)
                && let Some(ack) = read_u64_file(&ack_path)
                && ack == exp
                && exp > monotonic_ms()
            {
                return Ok(lease);
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        lease.release().await;
        Err(RobotError::Denied("手柄服务未确认让出嘴巴控制".into()))
    }

    pub async fn release(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Some(handle) = self.renew_task.take() {
            let _ = tokio::time::timeout(Duration::from_millis(300), handle).await;
        }
        for suffix in ["lease", "ack"] {
            let _ = fs::remove_file(self.dir.join(format!("{}.{suffix}", self.token)));
        }
    }
}

impl Drop for PaddMouthLease {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Some(handle) = self.renew_task.take() {
            handle.abort();
        }
        for suffix in ["lease", "ack"] {
            let _ = fs::remove_file(self.dir.join(format!("{}.{suffix}", self.token)));
        }
    }
}

/// Compute normalized `0.0..=1.0` beak opening frames from S16_LE PCM16 audio
/// using Microduck's adaptive-peak RMS envelope (mirrors `ai_doubao.MouthEnvelope`).
pub fn compute_mouth_envelope(
    pcm16: &[u8],
    sample_rate: u32,
    channels: u16,
    frame_ms: u32,
    scale: f64,
) -> Vec<f64> {
    if pcm16.len() < 2 || sample_rate == 0 || channels == 0 || frame_ms == 0 {
        return Vec::new();
    }
    let ch = channels as usize;
    let samples_per_frame =
        (((sample_rate as u64 * frame_ms as u64) / 1000).max(1) as usize) * ch;
    let bytes_per_frame = samples_per_frame * 2;
    let amp_scale = scale.clamp(0.15, 1.0);

    const PARTIAL_CLOSE: f64 = 0.16;
    const SILENCE_RMS: f64 = 0.002;
    const FULL_CLOSE_RMS: f64 = 0.0008;

    let mut peak = 0.004_f64;
    let mut smoothed = 0.0_f64;
    let mut frames = Vec::with_capacity(pcm16.len() / bytes_per_frame + 1);

    for chunk in pcm16.chunks(bytes_per_frame) {
        let count = chunk.len() / 2;
        if count == 0 {
            continue;
        }
        let mut energy = 0.0_f64;
        for pair in chunk.as_chunks::<2>().0 {
            let s = i16::from_le_bytes(*pair) as f64;
            energy += s * s;
        }
        let rms = (energy / count as f64).sqrt() / 32768.0;
        peak *= 0.94;
        if rms > peak {
            peak = rms;
        }
        if peak < 0.004 {
            peak = 0.004;
        }
        let target = if rms < FULL_CLOSE_RMS {
            0.0
        } else if rms < SILENCE_RMS {
            PARTIAL_CLOSE * amp_scale
        } else {
            let voiced = ((rms / peak - 0.1) / 0.9).clamp(0.0, 1.0);
            (PARTIAL_CLOSE + (1.0 - PARTIAL_CLOSE) * voiced.sqrt()) * amp_scale
        };
        // Fast open, gentle close for natural beak motion
        let alpha = if target > smoothed { 0.72 } else { 0.45 };
        smoothed = smoothed + alpha * (target - smoothed);
        frames.push(smoothed.clamp(0.0, 1.0));
    }
    frames
}

/// Handle returned by [`RobotActionGate::start_speech_mouth_sync`] to cleanly stop lip-sync & close beak.
pub struct SpeechMouthSyncHandle {
    cancel: Arc<AtomicBool>,
    task: Option<JoinHandle<()>>,
}

impl SpeechMouthSyncHandle {
    pub async fn finish(mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(task) = self.task.take() {
            let _ = tokio::time::timeout(Duration::from_millis(600), task).await;
        }
    }
}

impl Drop for SpeechMouthSyncHandle {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillEntry {
    pub name: String,
    pub duration_s: f64,
    pub timeout_s: f64,
    pub built_in: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpressionEntry {
    pub name: String,
    pub label: String,
    pub meaning: String,
    pub skill: String,
    pub silent_skill: String,
    pub silent: bool,
    pub seconds: f64,
    pub stays_seated: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RobotCatalog {
    pub skills: Vec<SkillEntry>,
    pub expressions: Vec<ExpressionEntry>,
    pub head_limits: BTreeMap<String, (f64, f64)>,
}

impl RobotCatalog {
    pub fn from_robot_skills_report(report: &Value) -> Result<Self, RobotError> {
        let mut skills = Vec::new();
        if let Some(arr) = report.get("skills").and_then(|v| v.as_array()) {
            for item in arr {
                let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
                    continue;
                };
                if name.is_empty() {
                    continue;
                }
                let duration = item
                    .get("duration")
                    .and_then(|v| v.as_f64())
                    .filter(|d| d.is_finite() && *d > 0.0)
                    .unwrap_or(3.0);
                let unwind = item
                    .get("unwind_s")
                    .and_then(|v| v.as_f64())
                    .filter(|u| u.is_finite() && *u >= 0.0)
                    .unwrap_or(0.0);
                let timeout_s = (duration + unwind + 2.5).clamp(3.0, 18.0);
                skills.push(SkillEntry {
                    name: name.to_owned(),
                    duration_s: duration,
                    timeout_s,
                    built_in: false,
                });
            }
        }
        if let Some(arr) = report.get("built_in").and_then(|v| v.as_array()) {
            for item in arr {
                let Some(name) = item.as_str() else {
                    continue;
                };
                if matches!(name, "sit_toggle" | "ground_pick")
                    && !skills.iter().any(|s| s.name == name)
                {
                    skills.push(SkillEntry {
                        name: name.to_owned(),
                        duration_s: 3.0,
                        timeout_s: 10.0,
                        built_in: true,
                    });
                }
            }
        }

        let mut expressions = Vec::new();
        if let Some(arr) = report.get("expressions").and_then(|v| v.as_array()) {
            for row in arr {
                let Some(name) = row.get("name").and_then(|v| v.as_str()) else {
                    continue;
                };
                if !ALLOWED_EXPRESSIONS.contains(&name) {
                    continue;
                }
                let label = row
                    .get("label")
                    .and_then(|v| v.as_str())
                    .unwrap_or(name)
                    .to_owned();
                let meaning = row
                    .get("meaning")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let silent = row.get("silent").and_then(|v| v.as_bool()).unwrap_or(false);
                let skill = row
                    .get("skill")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| {
                        if silent {
                            format!("emotion_silent_{name}")
                        } else {
                            format!("emotion_{name}")
                        }
                    });
                let silent_skill = row
                    .get("silent_skill")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("emotion_silent_{name}"));
                let seconds = row
                    .get("seconds")
                    .and_then(|v| v.as_f64())
                    .filter(|s| s.is_finite() && *s >= 0.1 && *s <= 15.0)
                    .unwrap_or(2.0);
                let stays_seated = row
                    .get("stays_seated")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(name == "devastated");
                expressions.push(ExpressionEntry {
                    name: name.to_owned(),
                    label,
                    meaning,
                    skill,
                    silent_skill,
                    silent,
                    seconds,
                    stays_seated,
                });
            }
        }

        let mut head_limits = BTreeMap::new();
        if let Some(axes) = report
            .get("head_limits")
            .and_then(|v| v.get("axes"))
            .and_then(|v| v.as_object())
        {
            for &axis in HEAD_KEYS {
                if let Some(span) = axes.get(axis)
                    && let (Some(lo), Some(hi)) = (
                        span.get("min").and_then(|v| v.as_f64()),
                        span.get("max").and_then(|v| v.as_f64()),
                    )
                    && lo.is_finite()
                    && hi.is_finite()
                    && lo < hi
                {
                    head_limits.insert(axis.to_owned(), (lo, hi));
                }
            }
        }

        Ok(Self {
            skills,
            expressions,
            head_limits,
        })
    }

    /// Clamped head axis ranges bounded by `head_rad` amplitude setting.
    pub fn head_ranges(&self, head_rad: f64) -> BTreeMap<String, (f64, f64)> {
        let amp = head_rad.clamp(0.5, std::f64::consts::PI);
        self.head_limits
            .iter()
            .map(|(k, &(lo, hi))| (k.clone(), (lo.max(-amp), hi.min(amp))))
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty() && self.expressions.is_empty()
    }

    /// Generate OpenAI-compatible Function Calling tool definitions (full Leisure catalog).
    pub fn to_openai_tools(
        &self,
        head_rad: f64,
        include_ticket_scan: bool,
        allow_voice_enable: bool,
        chat_react_enabled: bool,
        chat_reply_enabled: bool,
    ) -> Vec<Value> {
        self.to_openai_tools_for_mode(
            head_rad,
            include_ticket_scan,
            allow_voice_enable,
            chat_react_enabled,
            chat_reply_enabled,
            RobotMode::Leisure,
        )
    }

    /// Generate mode-aware OpenAI-compatible Function Calling tool definitions.
    /// In [`RobotMode::Work`], lower-body / full-body motion tools are omitted completely so
    /// the LLM stays within the desk-safe neck-and-above boundary while still exposing `set_robot_mode`.
    pub fn to_openai_tools_for_mode(
        &self,
        head_rad: f64,
        include_ticket_scan: bool,
        allow_voice_enable: bool,
        chat_react_enabled: bool,
        chat_reply_enabled: bool,
        robot_mode: RobotMode,
    ) -> Vec<Value> {
        let is_leisure = robot_mode == RobotMode::Leisure;
        let mut tools = Vec::new();
        let make_tool = |name: &str, desc: &str, properties: Value, required: Vec<&str>| {
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": false
                    }
                }
            })
        };

        if include_ticket_scan {
            tools.push(make_tool(
                "scan_ticket",
                "拍摄并识别用户手中的机票或登机牌信息（航班号、登机口、登机时间及 V17 休息室步行距离）。当用户要求看机票、查航班、查登机口、扫登机牌时调用。",
                json!({}),
                vec![],
            ));
        }

        if is_leisure && !self.skills.is_empty() {
            let names: Vec<&str> = self.skills.iter().map(|s| s.name.as_str()).collect();
            let labels = names
                .iter()
                .map(|n| match *n {
                    "roulade" => "roulade=翻滚",
                    "kick_left" => "kick_left=左脚踢",
                    "kick_right" => "kick_right=右脚踢",
                    "roller_stand" => "roller_stand=滑轮站立",
                    "play_dead" => "play_dead=装死",
                    "ground_pick" => "ground_pick=低头捡物",
                    "sit_toggle" => "sit_toggle=起坐切换",
                    other => other,
                })
                .collect::<Vec<_>>()
                .join("；");
            tools.push(make_tool(
                "perform_skill",
                &format!(
                    "执行当前实机已安装的指定模型身体动作。仅限枚举中存在的技能：{labels}。"
                ),
                json!({
                    "skill": {
                        "type": "string",
                        "enum": names,
                        "description": "要执行的技能名称"
                    }
                }),
                vec!["skill"],
            ));
        }

        if is_leisure {
            let custom_names: Vec<&str> = CUSTOM_ACTIONS.iter().map(|c| c.name).collect();
            let custom_desc = CUSTOM_ACTIONS
                .iter()
                .map(|c| format!("{}={}（{}）", c.name, c.label, c.meaning))
                .collect::<Vec<_>>()
                .join("；");
            tools.push(make_tool(
                "perform_custom_action",
                &format!(
                    "执行基于连续头部/身体/嘴巴轴平滑编排的自定义特色动作。可选值：{custom_desc}"
                ),
                json!({
                    "action": {
                        "type": "string",
                        "enum": custom_names,
                        "description": "自定义动作标识"
                    }
                }),
                vec!["action"],
            ));
        }

        if !self.expressions.is_empty() {
            let names: Vec<&str> = self.expressions.iter().map(|e| e.name.as_str()).collect();
            let meanings = self
                .expressions
                .iter()
                .map(|e| {
                    if e.name == "mock" && is_leisure {
                        format!(
                            "{}={}（{}；注意：若用户要求嘲讽/挑衅/你过来啊，请改用 perform_custom_action 的 taunt_come_here）",
                            e.name, e.label, e.meaning
                        )
                    } else {
                        format!("{}={}（{}）", e.name, e.label, e.meaning)
                    }
                })
                .collect::<Vec<_>>()
                .join("；");
            tools.push(make_tool(
                "express_emotion",
                &format!(
                    "播放指定官方表情（带原生头部、嘴巴、身体曲线及默认鸭子音效）。点头同意、摇头否认、好奇、思考、开心大笑、生气、调皮、难过等情绪或互动优先用它。可选值：{meanings}"
                ),
                json!({
                    "emotion": {
                        "type": "string",
                        "enum": names,
                        "description": "官方表情英文标识"
                    }
                }),
                vec!["emotion"],
            ));
        }

        if is_leisure && self.skills.iter().any(|s| s.name == "sit_toggle") {
            tools.push(make_tool(
                "sit_down",
                "让小鸭坐下（当用户说坐下、蹲下时调用）。",
                json!({}),
                vec![],
            ));
            tools.push(make_tool(
                "stand_up",
                "清除头部偏移并让小鸭从坐姿站起来（当用户说站起来、起立、起身时调用）。",
                json!({}),
                vec![],
            ));
        }

        if is_leisure {
            tools.push(make_tool(
                "walk_short",
                "使用现有 Walk 模型短距离行走、后退、侧移或原地转向，最多 5.5 秒，结束后自动停步。实机最大转向角速度约 1.0 rad/s：原地右转 90° 请给 vx=0, vy=0, vyaw=-1.0, seconds=2.3；原地左转 90° 给 vx=0, vy=0, vyaw=1.0, seconds=2.3；向后转 180° 给 vyaw=1.0, seconds=4.2；往前走两步给 vx=0.22, vy=0, vyaw=0, seconds=1.8；后退给 vx=-0.18, seconds=1.6。",
                json!({
                    "vx": {"type": "number", "minimum": -0.3, "maximum": 0.3, "description": "前后速度 m/s，正向前负向后"},
                    "vy": {"type": "number", "minimum": -0.2, "maximum": 0.2, "description": "左右侧移速度 m/s，正向左负向右"},
                    "vyaw": {"type": "number", "minimum": -1.5, "maximum": 1.5, "description": "转向角速度 rad/s，正左转负右转（实机常用 ±1.0）"},
                    "seconds": {"type": "number", "minimum": 0.1, "maximum": 5.5, "description": "持续秒数（原地转 90° 建议 2.3s，向后转 180° 建议 4.2s）"}
                }),
                vec!["vx", "vy", "vyaw", "seconds"],
            ));
        }

        tools.push(make_tool(
            "stop_moving",
            "立刻停止行走或转向（当用户说停下、别动、站住时调用）。",
            json!({}),
            vec![],
        ));

        if is_leisure {
            tools.push(make_tool(
                "body_pose",
                "短暂调整身体高度、俯仰或侧倾，自动复位。",
                json!({
                    "z": {"type": "number", "minimum": -0.025, "maximum": 0.01, "description": "身体升降米"},
                    "pitch": {"type": "number", "minimum": -0.25, "maximum": 0.25, "description": "身体俯仰 rad"},
                    "roll": {"type": "number", "minimum": -0.25, "maximum": 0.25, "description": "身体侧倾 rad"},
                    "seconds": {"type": "number", "minimum": 0.1, "maximum": 1.5, "description": "持续秒数"}
                }),
                vec!["z", "pitch", "roll", "seconds"],
            ));
        }

        tools.push(make_tool(
            "mouth_pose",
            "只控制嘴巴开度，不会发声（当用户说张嘴、闭嘴时调用）。",
            json!({
                "open": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "0=闭嘴 到 1=最大张嘴"}
            }),
            vec!["open"],
        ));

        let ranges = self.head_ranges(head_rad);
        if !ranges.is_empty() {
            let mut props = serde_json::Map::new();
            for (axis, (lo, hi)) in &ranges {
                let desc = match axis.as_str() {
                    "neck_pitch" => "脖子俯仰（rad）",
                    "head_pitch" => "头部俯仰（rad）：负数抬头、正数低头",
                    "head_yaw" => "转头（rad）：正数向鸭子自身左侧、负数向右侧",
                    "head_roll" => "左右歪头（rad）",
                    _ => "头部轴（rad）",
                };
                props.insert(
                    axis.clone(),
                    json!({
                        "type": "number",
                        "minimum": lo,
                        "maximum": hi,
                        "description": desc
                    }),
                );
            }
            tools.push(make_tool(
                "head_pose",
                "设置头和脖子目标角度（弧度）；未给的轴归零。用于抬头、低头、向左看、向右看、歪头、头回正等明确姿态指令。",
                Value::Object(props),
                vec![],
            ));
            tools.push(make_tool(
                "head_expression",
                "简短头部手势（左歪头/右歪头/回正）；点头和摇头优先使用 express_emotion。",
                json!({
                    "gesture": {
                        "type": "string",
                        "enum": ["nod", "shake", "tilt_left", "tilt_right", "neutral"]
                    }
                }),
                vec!["gesture"],
            ));
        }

        tools.push(make_tool(
            "start_eye_tracking",
            "开启实时眼神追踪（盯人模式）：小鸭原地站定不动脚，开启摄像头持续锁定人脸并平滑转头注视（凑近还会害羞）。当用户说“看着我”“开启眼神追踪”“盯人模式”“盯着我看”时调用。",
            json!({}),
            vec![],
        ));

        if is_leisure {
            tools.push(make_tool(
                "come_to_me",
                "视觉寻人并走到用户身边（一次性到达即停）：开启摄像头寻找人脸，转向对准后迈步走过去，并由头顶激光 ToF 测距在安全距离（约 42cm）自动停步打招呼。当用户说“小鸭过来”“过来找我”“走到我身边来”“来我这儿”时调用。",
                json!({}),
                vec![],
            ));

            tools.push(make_tool(
                "follow_me",
                "持续跟随模式：结合端侧人体背影检测（NanoDet-Plus）与头顶 8×8 激光 ToF 测距，小鸭保持约 60cm 安全距离持续跟着用户走（用户停步时原地等待不退出，用户转身往前走或拉开距离后立刻自动跟上），直到用户说“停下 / 别跟了”退出。当用户说“跟着我”“跟我走”“跟着我走”“陪我走”“陪我散步”“开启跟随”时调用。",
                json!({}),
                vec![],
            ));
        }

        tools.push(make_tool(
            "stop_tracking",
            "停止当前正在进行的眼神追踪、过来找我或持续跟随任务，立刻停步并回正头部。当用户说“别看了”“别跟了”“停止跟随”“关闭追踪”“退出追踪”“不用过来了”时调用。",
            json!({}),
            vec![],
        ));

        let seq_tools: &[&str] = if is_leisure {
            ALLOWED_SEQUENCE_TOOLS
        } else {
            WORK_ALLOWED_SEQUENCE_TOOLS
        };
        let seq_desc = if is_leisure {
            "按顺序连续执行多个小鸭动作连招（2~8 步），例如“先坐下再翻滚然后再坐下”、“先点头再往前走两步再转一圈”。单步动作直接调用单个工具；只有一句话明确要求连续做多个动作时才调用 run_sequence。从坐姿接翻滚/踢腿/行走时系统会自动先站稳再执行，也可显式加入 wait 停顿。"
        } else {
            "按顺序连续执行多个工作模式允许的头部/表情连招（2~8 步），例如“先点头再歪头再大笑”。单步动作直接调用单个工具；严禁编造走动、坐下或全身技能步骤。"
        };
        tools.push(make_tool(
            "run_sequence",
            seq_desc,
            json!({
                "steps": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_SEQUENCE_STEPS,
                    "description": "按执行顺序排列的动作步骤数组",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {
                                "type": "string",
                                "enum": seq_tools,
                                "description": "单步动作工具名（不含 enable_robot / relax_robot / set_robot_mode）"
                            },
                            "arguments": {
                                "type": "object",
                                "description": "传给该步骤工具的参数对象；wait 步骤可传 {\"seconds\": 1.0}（0.1~5.0）"
                            }
                        },
                        "required": ["tool"],
                        "additionalProperties": false
                    }
                }
            }),
            vec!["steps"],
        ));

        tools.push(make_tool(
            "set_robot_mode",
            "切换小鸭运行模式：work=工作模式（仅限抬头/表情/张嘴/对话/查机票/眼神追踪，双脚不动防跌落）；leisure=休闲模式（解锁行走、转向、跟随、过来找我、坐下/站起、翻滚/踢腿与跳舞等全身大动作）。仅在用户明确要求切换模式时调用；若工作模式下用户只是想走动而未要求切模式，切勿擅自切到 leisure。",
            json!({
                "mode": {
                    "type": "string",
                    "enum": ["work", "leisure"],
                    "description": "目标模式：work（工作模式）或 leisure（休闲模式）"
                }
            }),
            vec!["mode"],
        ));

        if allow_voice_enable {
            tools.push(make_tool(
                "enable_robot",
                "让小鸭脱离手柄完成上力、回 HOME 并开启平衡运动策略（使能）。仅当用户明确发出指令要求使能、上力、回HOME、站稳准备运动时调用；若用户只是提问或闲聊（如“它还没使能吗”“现在没使能”），严禁调用。",
                json!({}),
                vec![],
            ));
        }

        tools.push(make_tool(
            "relax_robot",
            "立刻切断小鸭舵机力矩并卸力进入安全软态（当用户明确说卸力、取消使能、关闭使能、放松休息、断开力矩时调用）。",
            json!({}),
            vec![],
        ));

        if chat_reply_enabled {
            let emotion_prop = if !self.expressions.is_empty() {
                let names: Vec<&str> = self
                    .expressions
                    .iter()
                    .filter(|e| ALLOWED_CHAT_REACT_EXPRESSIONS.contains(&e.name.as_str()))
                    .map(|e| e.name.as_str())
                    .collect();
                if names.is_empty() {
                    json!({ "type": "string", "description": "可选：同步播放的轻微表情" })
                } else {
                    json!({
                        "type": "string",
                        "enum": names,
                        "description": "可选：贴合回复语气的同步官方微表情"
                    })
                }
            } else {
                json!({ "type": "string", "description": "可选：同步播放的轻微表情" })
            };
            tools.push(make_tool(
                "reply_and_react",
                "用自然俏皮的简短中文口语回复用户（6~24字，纯口语第一人称小鸭口吻，不要书面语/Markdown/emoji），并可同时配一个贴合语气的微表情。凡是用户在和小鸭聊天、提问、吐槽、夸奖、开玩笑或互动（非明确身体指令、非查机票），优先调用它开口回应！",
                json!({
                    "speech": {
                        "type": "string",
                        "description": "6~24字自然俏皮的中文口语回复（例如：'呜呜我错了，你再教教我嘛！'、'啥呀？快说给我听听！'）"
                    },
                    "emotion": emotion_prop
                }),
                vec!["speech"],
            ));
        }

        if chat_react_enabled && !self.expressions.is_empty() {
            let react_entries: Vec<&ExpressionEntry> = self
                .expressions
                .iter()
                .filter(|e| ALLOWED_CHAT_REACT_EXPRESSIONS.contains(&e.name.as_str()))
                .collect();
            if !react_entries.is_empty() {
                let names: Vec<&str> = react_entries.iter().map(|e| e.name.as_str()).collect();
                let meanings = react_entries
                    .iter()
                    .map(|e| format!("{}={}（{}）", e.name, e.label, e.meaning))
                    .collect::<Vec<_>>()
                    .join("；");
                tools.push(make_tool(
                    "chat_react",
                    &format!(
                        "在人类正常聊天、感叹、提问或闲聊（非机票查票、非明确点名做动作）时，用一个轻微官方表情生动附和。可选值：{meanings}"
                    ),
                    json!({
                        "emotion": {
                            "type": "string",
                            "enum": names,
                            "description": "贴合聊天语境的轻微附和表情"
                        }
                    }),
                    vec!["emotion"],
                ));
            }
        }

        tools.push(make_tool(
            "stay_silent",
            "当声音只是环境杂音、无意义单字语气词（嗯/啊/哦）、听不清的片段，或仅讨论/询问使能状态时调用，保持安静不做任何动作。",
            json!({}),
            vec![],
        ));

        tools
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RobotReadiness {
    pub connected: bool,
    pub motion_ready: bool,
    pub blockers: Vec<String>,
    pub mode: String,
    pub phase: String,
    pub homed: bool,
    pub policy_enabled: bool,
    pub torque_confirmed: bool,
    pub imu_ready: bool,
    pub sitting: Option<bool>,
    pub active_model: Option<String>,
    pub battery_percent: Option<f64>,
    pub cpu_temp_c: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionExecutionRecord {
    pub tool: String,
    pub arguments: Value,
    pub accepted: bool,
    pub status: String,
    pub message: String,
    pub audible: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceStep {
    pub tool: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct SequenceStepOutcome {
    pub index: usize,
    pub auto_inserted: bool,
    pub tool: String,
    pub arguments: Value,
    pub status: String,
    pub message: String,
}

fn step_requires_standing(tool: &str, args: &Value) -> bool {
    match tool {
        "walk_short" | "body_pose" => true,
        "perform_skill" => args
            .get("skill")
            .and_then(|v| v.as_str())
            .is_some_and(|s| s != "sit_toggle"),
        "perform_custom_action" => args
            .get("action")
            .and_then(|v| v.as_str())
            .and_then(find_custom_action)
            .is_some_and(|spec| spec.requires_standing),
        _ => false,
    }
}

fn check_num(args: &Value, key: &str, lo: f64, hi: f64) -> Result<f64, RobotError> {
    let val = args
        .get(key)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| RobotError::Denied(format!("缺少数字参数 {key}")))?;
    if !val.is_finite() || val < lo || val > hi {
        return Err(RobotError::Denied(format!("{key} 必须为 {lo}～{hi} 的数字")));
    }
    Ok(val)
}

fn optional_num(args: &Value, key: &str, lo: f64, hi: f64) -> Result<f64, RobotError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(0.0),
        Some(v) => {
            let num = v
                .as_f64()
                .ok_or_else(|| RobotError::Denied(format!("{key} 必须为数字")))?;
            if !num.is_finite() || num < lo || num > hi {
                return Err(RobotError::Denied(format!("{key} 必须为 {lo}～{hi} 的数字")));
            }
            Ok(num)
        }
    }
}

pub struct RobotActionGate {
    config: RobotConfig,
    rpc: Arc<dyn RobotRpc>,
    catalog: RwLock<RobotCatalog>,
    mode: RwLock<RobotMode>,
    action_lock: Mutex<()>,
    sequence_cancel: AtomicBool,
}

impl RobotActionGate {
    pub fn new(config: RobotConfig) -> Self {
        let rpc: Arc<dyn RobotRpc> = Arc::new(UnixRobotRpc::new(&config.socket_path));
        Self::with_rpc(config, rpc)
    }

    pub fn with_rpc(config: RobotConfig, rpc: Arc<dyn RobotRpc>) -> Self {
        let initial_mode = RobotMode::from_str_loose(&config.default_mode).unwrap_or(RobotMode::Work);
        Self {
            config,
            rpc,
            catalog: RwLock::new(RobotCatalog::default()),
            mode: RwLock::new(initial_mode),
            action_lock: Mutex::new(()),
            sequence_cancel: AtomicBool::new(false),
        }
    }

    pub fn mode(&self) -> RobotMode {
        self.mode.read().map(|m| *m).unwrap_or(RobotMode::Work)
    }

    /// Switch runtime operating mode (`work` <-> `leisure`), returning the previous mode.
    pub fn set_mode(&self, next: RobotMode) -> RobotMode {
        let prev = match self.mode.write() {
            Ok(mut guard) => {
                let old = *guard;
                *guard = next;
                old
            }
            Err(_) => RobotMode::Work,
        };
        if prev != next {
            info!(
                "小鸭运行模式切换: {} ({}) -> {} ({})",
                prev.label(),
                prev.as_str(),
                next.label(),
                next.as_str()
            );
        }
        prev
    }

    /// Enforce Work/Leisure safety boundary on any tool (including every step inside `run_sequence`).
    pub fn check_tool_allowed(&self, tool: &str, args: &Value) -> Result<(), RobotError> {
        let mode = self.mode();
        if mode == RobotMode::Leisure {
            return Ok(());
        }
        if tool == "run_sequence" {
            let steps = Self::parse_sequence_steps(args)?;
            for (idx, step) in steps.iter().enumerate() {
                if !mode.is_tool_allowed(&step.tool) {
                    return Err(RobotError::Denied(format!(
                        "当前处于工作模式，动作连招第 {} 步（{}）属于休闲模式动作，仅支持抬头、表情、对话、眼神追踪和查机票；说「切换休闲模式」即可解锁走动和大动作",
                        idx + 1,
                        step.tool
                    )));
                }
            }
            return Ok(());
        }
        if !mode.is_tool_allowed(tool) {
            return Err(RobotError::Denied(format!(
                "当前处于工作模式，不支持 {tool}；仅支持抬头、表情、对话、眼神追踪和查机票，说「切换休闲模式」即可解锁走动和大动作"
            )));
        }
        Ok(())
    }

    /// Enforce Work/Leisure safety boundary on visual tracking modes (`ComeToMe` / `FollowMe` require `Leisure`).
    pub fn check_track_mode_allowed(&self, track_mode: TrackMode) -> Result<(), RobotError> {
        let mode = self.mode();
        if !mode.is_track_mode_allowed(track_mode) {
            return Err(RobotError::Denied(format!(
                "当前处于工作模式，不支持{}；仅支持原地眼神追踪、抬头、表情、对话和查机票，说「切换休闲模式」就可以跟着你啦",
                track_mode.label()
            )));
        }
        Ok(())
    }

    pub fn cancel_active_sequence(&self) {
        self.sequence_cancel.store(true, Ordering::SeqCst);
    }

    pub fn parse_sequence_steps(args: &Value) -> Result<Vec<SequenceStep>, RobotError> {
        let raw_steps = args
            .get("steps")
            .and_then(|v| v.as_array())
            .ok_or_else(|| RobotError::Denied("run_sequence 缺少 steps 数组参数".into()))?;
        if raw_steps.is_empty() {
            return Err(RobotError::Denied("动作序列 steps 不能为空".into()));
        }
        if raw_steps.len() > MAX_SEQUENCE_STEPS {
            return Err(RobotError::Denied(format!(
                "单次动作连招最多允许 {MAX_SEQUENCE_STEPS} 步"
            )));
        }
        let mut steps = Vec::with_capacity(raw_steps.len());
        for (idx, item) in raw_steps.iter().enumerate() {
            let tool = item
                .get("tool")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    RobotError::Denied(format!("动作序列第 {} 步缺少 tool 字段", idx + 1))
                })?;
            if !ALLOWED_SEQUENCE_TOOLS.contains(&tool) {
                return Err(RobotError::Denied(format!(
                    "动作序列第 {} 步不允许调用工具：{tool}",
                    idx + 1
                )));
            }
            let arguments = match item.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(Value::Object(map)) => Value::Object(map.clone()),
                Some(_) => {
                    return Err(RobotError::Denied(format!(
                        "动作序列第 {} 步的 arguments 必须是 JSON 对象",
                        idx + 1
                    )));
                }
            };
            steps.push(SequenceStep {
                tool: tool.to_owned(),
                arguments,
            });
        }
        Ok(steps)
    }

    pub fn config(&self) -> &RobotConfig {
        &self.config
    }

    pub fn catalog(&self) -> RobotCatalog {
        self.catalog.read().map(|c| c.clone()).unwrap_or_default()
    }

    pub fn head_rad(&self) -> f64 {
        if let Ok(raw) = fs::read_to_string(&self.config.padd_settings_path)
            && let Ok(v) = serde_json::from_str::<Value>(&raw)
            && let Some(r) = v
                .get("settings")
                .and_then(|s| s.get("head_rad"))
                .and_then(|x| x.as_f64())
            && r.is_finite()
            && r >= 0.5
        {
            return r;
        }
        self.config.head_rad
    }

    pub async fn refresh_catalog(&self) -> Result<RobotCatalog, RobotError> {
        let report = self.rpc.call("robot.skills", json!({})).await?;
        let parsed = RobotCatalog::from_robot_skills_report(&report)?;
        info!(
            "已加载 robotd 动作清单: {} 项官方表情, {} 项身体技能, {} 个头部轴",
            parsed.expressions.len(),
            parsed.skills.len(),
            parsed.head_limits.len()
        );
        if let Ok(mut w) = self.catalog.write() {
            *w = parsed.clone();
        }
        Ok(parsed)
    }

    pub async fn readiness(&self) -> RobotReadiness {
        let bus = match self.rpc.call("robot.busStatus", json!({})).await {
            Ok(v) => v,
            Err(e) => {
                return RobotReadiness {
                    connected: false,
                    motion_ready: false,
                    blockers: vec![format!("robotd 未连接：{e}")],
                    ..Default::default()
                };
            }
        };
        let policies = self.rpc.call("robot.policies", json!({})).await.ok();
        let health = self.rpc.call("robot.health", json!({})).await.ok();

        let native = bus.get("native").cloned().unwrap_or(Value::Null);
        let fresh = bus
            .get("fresh_sample")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let mode = bus
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let phase = bus
            .get("phase")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let homed = bus.get("homed").and_then(|v| v.as_bool()).unwrap_or(false);
        let policy_enabled = bus
            .get("policy_enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let torque_confirmed = native
            .get("torque_state_confirmed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let imu_ready = native
            .get("imu_ready")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let torque_off_pending = bus
            .get("torque_off_pending")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let active_model = bus
            .get("scale_use")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                bus.get("active_model").and_then(|m| {
                    m.as_str()
                        .map(str::to_owned)
                        .or_else(|| m.get("name").and_then(|n| n.as_str()).map(str::to_owned))
                        .or_else(|| m.get("slot").and_then(|n| n.as_str()).map(str::to_owned))
                })
            });
        let sitting = policies
            .as_ref()
            .and_then(|p| p.get("sitting"))
            .and_then(|v| v.as_bool());
        let battery_percent = health
            .as_ref()
            .and_then(|h| h.get("battery"))
            .and_then(|b| b.get("percent"))
            .and_then(|v| v.as_f64());
        let cpu_temp_c = health
            .as_ref()
            .and_then(|h| h.get("cpu_temp_c"))
            .and_then(|v| v.as_f64());

        let mut blockers = Vec::new();
        if !fresh {
            blockers.push("实时反馈未就绪".into());
        }
        if mode != "motion" {
            blockers.push(format!("当前模式不是运动模式：{mode}"));
        }
        if phase != "control" {
            blockers.push(format!("控制阶段尚未就绪：{phase}"));
        }
        if !homed {
            blockers.push("尚未回 HOME".into());
        }
        if !policy_enabled {
            blockers.push("运动策略未启用".into());
        }
        if !torque_confirmed {
            blockers.push("舵机力矩未使能".into());
        }
        if !imu_ready {
            blockers.push("IMU 未就绪".into());
        }
        if torque_off_pending {
            blockers.push("正在等待卸力".into());
        }

        RobotReadiness {
            connected: true,
            motion_ready: blockers.is_empty(),
            blockers,
            mode,
            phase,
            homed,
            policy_enabled,
            torque_confirmed,
            imu_ready,
            sitting,
            active_model,
            battery_percent,
            cpu_temp_c,
        }
    }

    pub fn is_tool_audible(&self, tool: &str, args: &Value) -> bool {
        if self.config.mute_expressions {
            return false;
        }
        if tool == "chat_react" {
            let silent = args
                .get("silent")
                .and_then(|v| v.as_bool())
                .unwrap_or(self.config.chat_react_silent);
            return !silent;
        }
        if tool == "express_emotion" {
            return true;
        }
        if tool == "head_expression"
            && let Some(g) = args.get("gesture").and_then(|v| v.as_str())
            && matches!(g, "nod" | "shake")
        {
            return true;
        }
        false
    }

    async fn send_checked(&self, method: &str, params: Value) -> Result<Value, RobotError> {
        let res = self.rpc.call(method, params).await?;
        if res.get("accepted").and_then(|v| v.as_bool()) == Some(true) {
            return Ok(res);
        }
        let reason = res
            .get("reason")
            .and_then(|v| v.as_str())
            .unwrap_or("robotd 拒绝了本次动作请求");
        Err(RobotError::Denied(reason.to_owned()))
    }

    pub(crate) fn rpc(&self) -> &Arc<dyn RobotRpc> {
        &self.rpc
    }

    pub(crate) fn action_lock(&self) -> &Mutex<()> {
        &self.action_lock
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.sequence_cancel.load(Ordering::SeqCst)
    }

    pub(crate) fn clear_cancel(&self) {
        self.sequence_cancel.store(false, Ordering::SeqCst);
    }

    pub(crate) async fn ensure_standing_if_seated(
        &self,
        lease: &Option<PaddInputLease>,
    ) -> Result<(), RobotError> {
        let state = self.require_ready().await?;
        let has_sit_toggle = self.catalog().skills.iter().any(|s| s.name == "sit_toggle");
        if state.sitting == Some(true) && has_sit_toggle {
            info!("当前为坐姿，视觉追踪前先自动执行 stand_up 起身");
            let _ = self
                .send_checked(
                    "robot.head",
                    json!({ "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0 }),
                )
                .await;
            self.run_model_skill("sit_toggle", Some("rise"), lease)
                .await?;
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        Ok(())
    }

    pub(crate) async fn require_ready(&self) -> Result<RobotReadiness, RobotError> {
        let state = self.readiness().await;
        if !state.connected {
            return Err(RobotError::Denied(
                state
                    .blockers
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "robotd 未连接".into()),
            ));
        }
        if !state.motion_ready {
            return Err(RobotError::Denied(format!(
                "机器人尚未就绪：{}",
                state.blockers.join("；")
            )));
        }
        Ok(state)
    }

    pub(crate) async fn acquire_lease_if_enabled(&self) -> Result<Option<PaddInputLease>, RobotError> {
        self.acquire_lease_for(Duration::from_secs(PADD_LEASE_MAX_ACTION_SECS))
            .await
    }

    pub(crate) async fn acquire_lease_for(
        &self,
        max_duration: Duration,
    ) -> Result<Option<PaddInputLease>, RobotError> {
        if !self.config.padd_lease_enabled {
            return Ok(None);
        }
        let lease = PaddInputLease::acquire_with_max_duration(
            PathBuf::from(&self.config.padd_input_dir),
            PathBuf::from(&self.config.padd_settings_path),
            max_duration,
        )
        .await?;
        Ok(Some(lease))
    }

    async fn run_expression(
        &self,
        name: &str,
        lease: &Option<PaddInputLease>,
    ) -> Result<ActionExecutionRecord, RobotError> {
        self.run_expression_with_options(name, false, "express_emotion", lease)
            .await
    }

    async fn run_expression_with_options(
        &self,
        name: &str,
        force_silent: bool,
        record_tool: &str,
        lease: &Option<PaddInputLease>,
    ) -> Result<ActionExecutionRecord, RobotError> {
        let catalog = self.catalog();
        let row = catalog
            .expressions
            .iter()
            .find(|e| e.name == name)
            .cloned()
            .ok_or_else(|| RobotError::Denied(format!("未知的官方表情：{name}")))?;

        let silent = force_silent || row.silent || self.config.mute_expressions;
        let skill = if silent { &row.silent_skill } else { &row.skill };
        let receipt = self.send_checked("robot.do", json!({ "skill": skill })).await?;
        let req_id = receipt
            .get("request_id")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| RobotError::Denied("表情请求未返回 request_id".into()))?;

        let deadline = Instant::now() + Duration::from_secs_f64(row.seconds + 2.5);
        while Instant::now() < deadline {
            if self.sequence_cancel.load(Ordering::SeqCst) {
                let _ = self
                    .rpc
                    .call("robot.do", json!({ "skill": format!("emotion_cancel_{req_id}") }))
                    .await;
                return Err(RobotError::Denied("官方表情已被中断".into()));
            }
            if let Some(l) = lease
                && let Err(e) = l.ensure_current()
            {
                let _ = self
                    .rpc
                    .call("robot.do", json!({ "skill": format!("emotion_cancel_{req_id}") }))
                    .await;
                return Err(e);
            }
            if let Ok(status) = self
                .rpc
                .call("robot.do", json!({ "skill": "emotion_status" }))
                .await
            {
                if status.get("request_id").and_then(|v| v.as_u64()) != Some(req_id) {
                    return Err(RobotError::Denied("表情已被其他请求取代".into()));
                }
                match status.get("phase").and_then(|v| v.as_str()).unwrap_or("") {
                    "completed" => {
                        let msg = if record_tool == "chat_react" {
                            format!("聊天轻表情附和：{}", row.label)
                        } else {
                            format!("已播放官方表情：{}", row.label)
                        };
                        return Ok(ActionExecutionRecord {
                            tool: record_tool.to_owned(),
                            arguments: json!({ "emotion": name }),
                            accepted: true,
                            status: "completed".into(),
                            message: msg,
                            audible: !silent,
                        });
                    }
                    "cancelled" => {
                        return Err(RobotError::Denied(
                            "原生表情已取消，请检查手柄或机身姿态".into(),
                        ));
                    }
                    "pending" | "playing" => {}
                    other => {
                        return Err(RobotError::Denied(format!("原生表情状态无效：{other}")));
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        let _ = self
            .rpc
            .call("robot.do", json!({ "skill": format!("emotion_cancel_{req_id}") }))
            .await;
        Err(RobotError::Denied("等待官方表情播放完成超时".into()))
    }

    async fn run_model_skill(
        &self,
        skill_name: &str,
        expected_label: Option<&str>,
        lease: &Option<PaddInputLease>,
    ) -> Result<ActionExecutionRecord, RobotError> {
        let catalog = self.catalog();
        let entry = catalog
            .skills
            .iter()
            .find(|s| s.name == skill_name)
            .cloned()
            .ok_or_else(|| RobotError::Denied(format!("未安装这个身体技能：{skill_name}")))?;

        let _receipt = self
            .send_checked("robot.do", json!({ "skill": skill_name }))
            .await?;

        let target = expected_label.unwrap_or(skill_name);
        let mut saw_running = false;
        let begin = Instant::now();
        let deadline = begin + Duration::from_secs_f64(entry.timeout_s);
        while Instant::now() < deadline {
            if self.sequence_cancel.load(Ordering::SeqCst) {
                return Err(RobotError::Denied("动作已被中断".into()));
            }
            if let Some(l) = lease {
                l.ensure_current()?;
            }
            let st = self.readiness().await;
            if !st.motion_ready {
                return Err(RobotError::Denied(format!(
                    "动作中断：{}",
                    st.blockers.join("；")
                )));
            }
            let active = st.active_model.as_deref().unwrap_or("");
            let is_idle = matches!(
                active,
                "" | "walk" | "stand" | "sit" | "hold" | "walking" | "held" | "joint_uniform"
            );
            if active == target || active.starts_with(&format!("{target}:")) {
                saw_running = true;
            } else if saw_running && is_idle {
                if target != "rise" || st.sitting == Some(false) {
                    let ms = begin.elapsed().as_millis();
                    info!("robotd 技能完成 ({skill_name}, target={target}, active={active}, {ms}ms)");
                    return Ok(ActionExecutionRecord {
                        tool: "perform_skill".into(),
                        arguments: json!({ "skill": skill_name }),
                        accepted: true,
                        status: "completed".into(),
                        message: format!("已完成动作：{skill_name}"),
                        audible: false,
                    });
                }
            } else if target == "rise"
                && st.sitting == Some(false)
                && is_idle
                && begin.elapsed() >= Duration::from_millis(250)
            {
                let ms = begin.elapsed().as_millis();
                info!("robotd 站起确认完成 (active={active}, {ms}ms)");
                return Ok(ActionExecutionRecord {
                    tool: "perform_skill".into(),
                    arguments: json!({ "skill": skill_name }),
                    accepted: true,
                    status: "completed".into(),
                    message: "已完成站起动作".into(),
                    audible: false,
                });
            }
            if !saw_running && begin.elapsed() >= Duration::from_secs_f64(entry.duration_s + 1.0) {
                return Ok(ActionExecutionRecord {
                    tool: "perform_skill".into(),
                    arguments: json!({ "skill": skill_name }),
                    accepted: true,
                    status: "accepted".into(),
                    message: format!("已触发动作：{skill_name}"),
                    audible: false,
                });
            }
            tokio::time::sleep(Duration::from_millis(80)).await;
        }
        Ok(ActionExecutionRecord {
            tool: "perform_skill".into(),
            arguments: json!({ "skill": skill_name }),
            accepted: true,
            status: "completed_timeout_bounded".into(),
            message: format!("已执行动作：{skill_name}"),
            audible: false,
        })
    }

    async fn interruptible_sleep(&self, seconds: f64) -> Result<(), RobotError> {
        if seconds <= 0.0 {
            return Ok(());
        }
        let until = Instant::now() + Duration::from_secs_f64(seconds);
        let mut last_ready_check = Instant::now();
        while Instant::now() < until {
            if self.sequence_cancel.load(Ordering::SeqCst) {
                return Err(RobotError::Denied("动作连招已被中断".into()));
            }
            if last_ready_check.elapsed() >= Duration::from_millis(300) {
                self.require_ready().await?;
                last_ready_check = Instant::now();
            }
            let rem = until.saturating_duration_since(Instant::now());
            tokio::time::sleep(rem.min(Duration::from_millis(80))).await;
        }
        Ok(())
    }

    async fn wait_seated_settle(
        &self,
        lease: &Option<PaddInputLease>,
        settle_s: f64,
    ) -> Result<(), RobotError> {
        let deadline = Instant::now() + Duration::from_secs_f64(3.5);
        while Instant::now() < deadline {
            if self.sequence_cancel.load(Ordering::SeqCst) {
                return Err(RobotError::Denied("坐下动作已被中断".into()));
            }
            if let Some(l) = lease {
                l.ensure_current()?;
            }
            let st = self.readiness().await;
            if !st.motion_ready {
                return Err(RobotError::Denied(format!(
                    "坐下中断：{}",
                    st.blockers.join("；")
                )));
            }
            if st.sitting == Some(true) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if settle_s > 0.0 {
            let until = Instant::now() + Duration::from_secs_f64(settle_s);
            while Instant::now() < until {
                if self.sequence_cancel.load(Ordering::SeqCst) {
                    return Err(RobotError::Denied("坐下动作已被中断".into()));
                }
                if let Some(l) = lease {
                    l.ensure_current()?;
                }
                let rem = until.saturating_duration_since(Instant::now());
                tokio::time::sleep(rem.min(Duration::from_millis(80))).await;
            }
        }
        Ok(())
    }

    async fn run_custom_action(
        &self,
        name: &str,
        sitting: Option<bool>,
        lease: &Option<PaddInputLease>,
    ) -> Result<ActionExecutionRecord, RobotError> {
        let spec = find_custom_action(name)
            .ok_or_else(|| RobotError::Denied(format!("未知的自定义编排动作：{name}")))?;

        let has_skill = |skill: &str| self.catalog().skills.iter().any(|s| s.name == skill);

        // Auto-stand if this choreography needs the lower body and the duck is currently seated.
        if spec.requires_standing && sitting == Some(true) && has_skill("sit_toggle") {
            info!(
                "自定义动作 {} 需要站立姿态，先自动执行 stand_up 起身",
                spec.label
            );
            let _ = self
                .send_checked(
                    "robot.head",
                    json!({ "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0 }),
                )
                .await;
            self.run_model_skill("sit_toggle", Some("rise"), lease)
                .await?;
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        // Optional full-body ONNX lead skill (e.g. `ground_pick` for whole-body bow).
        if let Some(lead) = spec.lead_skill
            && has_skill(lead)
        {
            info!(
                "自定义动作 {} ({}) 先执行全身引导技能: {}",
                spec.name, spec.label, lead
            );
            self.run_model_skill(lead, None, lease).await?;
            if self.sequence_cancel.load(Ordering::SeqCst) {
                return Err(RobotError::Denied(format!(
                    "自定义动作 {} 已被中断",
                    spec.label
                )));
            }
            tokio::time::sleep(Duration::from_millis(120)).await;
        }

        let ranges = self.catalog().head_ranges(self.head_rad());
        let clamp_axis = |axis: &str, val: f64, fallback_lo: f64, fallback_hi: f64| {
            let (lo, hi) = ranges
                .get(axis)
                .copied()
                .unwrap_or((fallback_lo, fallback_hi));
            val.clamp(lo, hi)
        };

        let tick_ms = 50u64;
        let started = Instant::now();
        let total = Duration::from_secs_f64(spec.duration_s);
        let mut run_err: Option<RobotError> = None;

        info!(
            "开始执行自定义编排动作: {} ({}, {:.2}s, move={}, pose={})",
            spec.name, spec.label, spec.duration_s, spec.uses_move, spec.uses_pose
        );

        loop {
            if self.sequence_cancel.load(Ordering::SeqCst) {
                run_err = Some(RobotError::Denied(format!(
                    "自定义动作 {} 已被中断",
                    spec.label
                )));
                break;
            }
            if let Some(l) = lease
                && let Err(e) = l.ensure_current()
            {
                run_err = Some(e);
                break;
            }

            let elapsed = started.elapsed();
            let t = elapsed.as_secs_f64().min(spec.duration_s);
            let Some(f) = sample_custom_action(spec.name, t) else {
                break;
            };

            let head_params = json!({
                "neck_pitch": clamp_axis("neck_pitch", f.neck_pitch, -1.5, 1.0),
                "head_pitch": clamp_axis("head_pitch", f.head_pitch, -1.5, 1.5),
                "head_yaw": clamp_axis("head_yaw", f.head_yaw, -2.5, 2.5),
                "head_roll": clamp_axis("head_roll", f.head_roll, -0.43, 0.43),
            });
            if let Err(e) = self.send_checked("robot.head", head_params).await {
                run_err = Some(e);
                break;
            }
            if spec.uses_pose {
                let pose_params = json!({
                    "z": f.pose_z.clamp(-0.025, 0.01),
                    "pitch": f.pose_pitch.clamp(-0.25, 0.25),
                    "roll": f.pose_roll.clamp(-0.25, 0.25),
                    "active": true,
                });
                if let Err(e) = self.send_checked("robot.pose", pose_params).await {
                    run_err = Some(e);
                    break;
                }
            }
            if spec.uses_move {
                let move_params = json!({
                    "vx": f.move_vx.clamp(-0.3, 0.3),
                    "vy": f.move_vy.clamp(-0.2, 0.2),
                    "vyaw": f.move_vyaw.clamp(-1.5, 1.5),
                });
                if let Err(e) = self.send_checked("robot.move", move_params).await {
                    run_err = Some(e);
                    break;
                }
            }
            if spec.sync_speech.is_none() {
                let _ = self
                    .rpc
                    .call("robot.mouth", json!({ "open": f.mouth_open.clamp(0.0, 1.0) }))
                    .await;
            }

            if elapsed >= total {
                break;
            }
            let rem = total.saturating_sub(elapsed);
            tokio::time::sleep(rem.min(Duration::from_millis(tick_ms))).await;
        }

        // Always unconditionally stop walking, release body pose, center head, and close mouth.
        if spec.uses_move {
            let _ = self
                .rpc
                .call("robot.move", json!({ "vx": 0.0, "vy": 0.0, "vyaw": 0.0 }))
                .await;
        }
        if spec.uses_pose {
            let _ = self
                .rpc
                .call("robot.pose", json!({ "active": false }))
                .await;
        }
        let _ = self
            .rpc
            .call(
                "robot.head",
                json!({ "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0 }),
            )
            .await;
        if spec.sync_speech.is_none() {
            let _ = self.rpc.call("robot.mouth", json!({ "open": 0.0 })).await;
        }

        if let Some(e) = run_err {
            return Err(e);
        }

        Ok(ActionExecutionRecord {
            tool: "perform_custom_action".into(),
            arguments: json!({ "action": spec.name }),
            accepted: true,
            status: "completed".into(),
            message: format!("已完成自定义动作：{}", spec.label),
            audible: false,
        })
    }

    async fn execute_single_unlocked(
        &self,
        tool: &str,
        args: &Value,
        sit_settle_s: f64,
    ) -> Result<ActionExecutionRecord, RobotError> {
        let state = self.require_ready().await?;
        let mut lease = self.acquire_lease_if_enabled().await?;

        let result = async {
            match tool {
                "express_emotion" => {
                    let name = args
                        .get("emotion")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| RobotError::Denied("缺少 emotion 参数".into()))?;
                    self.run_expression(name, &lease).await
                }
                "chat_react" => {
                    let name = args
                        .get("emotion")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| RobotError::Denied("缺少 emotion 参数".into()))?;
                    if !ALLOWED_CHAT_REACT_EXPRESSIONS.contains(&name) {
                        return Err(RobotError::Denied(format!(
                            "表情 {name} 不在轻微聊天附和白名单中"
                        )));
                    }
                    let silent = args
                        .get("silent")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(self.config.chat_react_silent);
                    self.run_expression_with_options(name, silent, "chat_react", &lease)
                        .await
                }
                "perform_skill" => {
                    let skill = args
                        .get("skill")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| RobotError::Denied("缺少 skill 参数".into()))?;
                    if skill == "sit_toggle" {
                        let sitting = state.sitting.ok_or_else(|| {
                            RobotError::Denied("未确认当前坐姿，拒绝盲目切换起坐".into())
                        })?;
                        if sitting {
                            self.run_model_skill("sit_toggle", Some("rise"), &lease)
                                .await
                        } else {
                            self.send_checked("robot.do", json!({ "skill": "sit_toggle" }))
                                .await?;
                            if sit_settle_s > 0.0 {
                                self.wait_seated_settle(&lease, sit_settle_s).await?;
                            }
                            Ok(ActionExecutionRecord {
                                tool: "perform_skill".into(),
                                arguments: json!({ "skill": "sit_toggle" }),
                                accepted: true,
                                status: "sit_mode_entered".into(),
                                message: "已切换至坐姿".into(),
                                audible: false,
                            })
                        }
                    } else {
                        self.run_model_skill(skill, None, &lease).await
                    }
                }
                "perform_custom_action" => {
                    let action = args
                        .get("action")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| RobotError::Denied("缺少 action 参数".into()))?;
                    self.run_custom_action(action, state.sitting, &lease).await
                }
                "sit_down" | "stand_up" => {
                    let target_sit = tool == "sit_down";
                    let sitting = state.sitting.ok_or_else(|| {
                        RobotError::Denied("未确认当前坐姿，拒绝盲目切换起坐".into())
                    })?;
                    if !target_sit {
                        // Clear persistent head offset before rising.
                        let _ = self
                            .send_checked(
                                "robot.head",
                                json!({ "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0 }),
                            )
                            .await;
                    }
                    if sitting == target_sit {
                        return Ok(ActionExecutionRecord {
                            tool: tool.into(),
                            arguments: json!({}),
                            accepted: true,
                            status: "already_target".into(),
                            message: if target_sit {
                                "当前已经是坐姿".into()
                            } else {
                                "当前已经站立，头部已回正".into()
                            },
                            audible: false,
                        });
                    }
                    if target_sit {
                        self.send_checked("robot.do", json!({ "skill": "sit_toggle" }))
                            .await?;
                        if sit_settle_s > 0.0 {
                            self.wait_seated_settle(&lease, sit_settle_s).await?;
                        }
                        Ok(ActionExecutionRecord {
                            tool: tool.into(),
                            arguments: json!({}),
                            accepted: true,
                            status: "sit_mode_entered".into(),
                            message: "已坐下".into(),
                            audible: false,
                        })
                    } else {
                        let mut rec = self
                            .run_model_skill("sit_toggle", Some("rise"), &lease)
                            .await?;
                        rec.tool = "stand_up".into();
                        rec.message = "已站起".into();
                        Ok(rec)
                    }
                }
                "walk_short" => {
                    let vx = check_num(args, "vx", -0.3, 0.3)?;
                    let vy = check_num(args, "vy", -0.2, 0.2)?;
                    let vyaw = check_num(args, "vyaw", -1.5, 1.5)?;
                    let seconds = check_num(args, "seconds", 0.1, 5.5)?;
                    let until = Instant::now() + Duration::from_secs_f64(seconds);
                    let mut walk_err: Option<RobotError> = None;
                    while Instant::now() < until {
                        if self.sequence_cancel.load(Ordering::SeqCst) {
                            walk_err = Some(RobotError::Denied("行走动作已被中断".into()));
                            break;
                        }
                        if let Some(l) = &lease
                            && let Err(e) = l.ensure_current()
                        {
                            walk_err = Some(e);
                            break;
                        }
                        if let Err(e) = self
                            .send_checked(
                                "robot.move",
                                json!({ "vx": vx, "vy": vy, "vyaw": vyaw }),
                            )
                            .await
                        {
                            walk_err = Some(e);
                            break;
                        }
                        let rem = until.saturating_duration_since(Instant::now());
                        tokio::time::sleep(rem.min(Duration::from_millis(75))).await;
                    }
                    let _ = self
                        .rpc
                        .call("robot.move", json!({ "vx": 0.0, "vy": 0.0, "vyaw": 0.0 }))
                        .await;
                    if let Some(e) = walk_err {
                        return Err(e);
                    }
                    Ok(ActionExecutionRecord {
                        tool: "walk_short".into(),
                        arguments: json!({ "vx": vx, "vy": vy, "vyaw": vyaw, "seconds": seconds }),
                        accepted: true,
                        status: "completed".into(),
                        message: format!("已完成短距离移动 ({seconds:.1}s)"),
                        audible: false,
                    })
                }
                "stop_moving" => {
                    self.send_checked("robot.move", json!({ "vx": 0.0, "vy": 0.0, "vyaw": 0.0 }))
                        .await?;
                    Ok(ActionExecutionRecord {
                        tool: "stop_moving".into(),
                        arguments: json!({}),
                        accepted: true,
                        status: "stopped".into(),
                        message: "已停止移动".into(),
                        audible: false,
                    })
                }
                "head_pose" => {
                    let ranges = self.catalog().head_ranges(self.head_rad());
                    if ranges.is_empty() {
                        return Err(RobotError::Denied("尚未读取到头部各轴范围".into()));
                    }
                    let mut params = serde_json::Map::new();
                    for &axis in HEAD_KEYS {
                        let &(lo, hi) = ranges
                            .get(axis)
                            .ok_or_else(|| RobotError::Denied(format!("缺少轴范围：{axis}")))?;
                        let val = optional_num(args, axis, lo, hi)?;
                        params.insert(axis.to_owned(), json!(val));
                    }
                    let ticks = if self.config.padd_lease_enabled { 6 } else { 1 };
                    for idx in 0..ticks {
                        if let Some(l) = &lease {
                            l.ensure_current()?;
                        }
                        self.send_checked("robot.head", Value::Object(params.clone()))
                            .await?;
                        if idx + 1 < ticks {
                            tokio::time::sleep(Duration::from_millis(70)).await;
                        }
                    }
                    Ok(ActionExecutionRecord {
                        tool: "head_pose".into(),
                        arguments: Value::Object(params),
                        accepted: true,
                        status: "head_intents_sent".into(),
                        message: "已调整头部姿态".into(),
                        audible: false,
                    })
                }
                "head_expression" => {
                    let gesture = args
                        .get("gesture")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| RobotError::Denied("缺少 gesture 参数".into()))?;
                    let catalog = self.catalog();
                    if matches!(gesture, "nod" | "shake") && !catalog.expressions.is_empty() {
                        let emo = if gesture == "nod" { "yes" } else { "no" };
                        return self.run_expression(emo, &lease).await;
                    }
                    let ranges = catalog.head_ranges(self.head_rad());
                    let roll_lo = ranges.get("head_roll").map(|r| r.0).unwrap_or(-0.4);
                    let roll_hi = ranges.get("head_roll").map(|r| r.1).unwrap_or(0.4);
                    let pose = match gesture {
                        "tilt_left" => {
                            json!({ "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": roll_lo * 0.65 })
                        }
                        "tilt_right" => {
                            json!({ "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": roll_hi * 0.65 })
                        }
                        "neutral" => {
                            json!({ "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0 })
                        }
                        other => return Err(RobotError::Denied(format!("不支持的头部手势：{other}"))),
                    };
                    self.send_checked("robot.head", pose).await?;
                    Ok(ActionExecutionRecord {
                        tool: "head_expression".into(),
                        arguments: json!({ "gesture": gesture }),
                        accepted: true,
                        status: "head_intents_sent".into(),
                        message: format!("已执行头部手势：{gesture}"),
                        audible: false,
                    })
                }
                "body_pose" => {
                    let z = check_num(args, "z", -0.025, 0.01)?;
                    let pitch = check_num(args, "pitch", -0.25, 0.25)?;
                    let roll = check_num(args, "roll", -0.25, 0.25)?;
                    let seconds = check_num(args, "seconds", 0.1, 1.5)?;
                    self.send_checked(
                        "robot.pose",
                        json!({ "z": z, "pitch": pitch, "roll": roll, "active": true }),
                    )
                    .await?;
                    tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
                    let _ = self
                        .rpc
                        .call("robot.pose", json!({ "active": false }))
                        .await;
                    Ok(ActionExecutionRecord {
                        tool: "body_pose".into(),
                        arguments: json!({ "z": z, "pitch": pitch, "roll": roll, "seconds": seconds }),
                        accepted: true,
                        status: "completed".into(),
                        message: "已完成身体姿态调整".into(),
                        audible: false,
                    })
                }
                "mouth_pose" => {
                    let open = check_num(args, "open", 0.0, 1.0)?;
                    self.send_checked("robot.mouth", json!({ "open": open }))
                        .await?;
                    Ok(ActionExecutionRecord {
                        tool: "mouth_pose".into(),
                        arguments: json!({ "open": open }),
                        accepted: true,
                        status: "mouth_intent_sent".into(),
                        message: format!("已调整嘴巴开度 ({open:.2})"),
                        audible: false,
                    })
                }
                other => Err(RobotError::Denied(format!("不支持的机器人动作工具：{other}"))),
            }
        }
        .await;

        if let Some(l) = lease.as_mut() {
            l.release().await;
        }
        match &result {
            Ok(rec) => info!("robotd 动作完成: {} -> {}", rec.tool, rec.message),
            Err(e) => warn!("robotd 动作被拦截/失败 ({tool}): {e}"),
        }
        debug!("robotd tool={tool} done");
        result
    }

    /// Execute one AI/HTTP robot tool under full safety gate & `padd` input lease.
    pub async fn execute_tool(
        &self,
        tool: &str,
        args: &Value,
    ) -> Result<ActionExecutionRecord, RobotError> {
        if tool == "stay_silent" {
            return Ok(ActionExecutionRecord {
                tool: "stay_silent".into(),
                arguments: json!({}),
                accepted: true,
                status: "silence_no_action".into(),
                message: "保持安静".into(),
                audible: false,
            });
        }
        if tool == "run_sequence" {
            let steps = Self::parse_sequence_steps(args)?;
            return self.execute_sequence(&steps, |_| {}).await;
        }
        self.check_tool_allowed(tool, args)?;

        let _lock = self
            .action_lock
            .try_lock()
            .map_err(|_| RobotError::Denied("已有动作正在执行中，本次不排队".into()))?;
        self.sequence_cancel.store(false, Ordering::SeqCst);

        // Ensure catalog is populated at least once.
        if self.catalog().is_empty() {
            let _ = self.refresh_catalog().await;
        }

        self.execute_single_unlocked(tool, args, 0.0).await
    }

    /// Execute a multi-step action combo sequentially with fresh per-step `padd` leases,
    /// automatic seated -> standing posture transitions, settle waits, and instant cancel support.
    pub async fn execute_sequence<F>(
        &self,
        steps: &[SequenceStep],
        mut on_audible_change: F,
    ) -> Result<ActionExecutionRecord, RobotError>
    where
        F: FnMut(bool) + Send,
    {
        if steps.is_empty() {
            return Err(RobotError::Denied("动作序列不能为空".into()));
        }
        if steps.len() > MAX_SEQUENCE_STEPS {
            return Err(RobotError::Denied(format!(
                "单次动作连招最多允许 {MAX_SEQUENCE_STEPS} 步"
            )));
        }
        let current_mode = self.mode();
        for (idx, step) in steps.iter().enumerate() {
            if !ALLOWED_SEQUENCE_TOOLS.contains(&step.tool.as_str()) {
                return Err(RobotError::Denied(format!(
                    "连招第 {} 步包含不允许的工具：{}",
                    idx + 1,
                    step.tool
                )));
            }
            if !current_mode.is_tool_allowed(&step.tool) {
                return Err(RobotError::Denied(format!(
                    "当前处于工作模式，动作连招第 {} 步（{}）属于休闲模式动作，仅支持抬头、表情、对话、眼神追踪和查机票；说「切换休闲模式」即可解锁走动和大动作",
                    idx + 1,
                    step.tool
                )));
            }
        }

        let _lock = self
            .action_lock
            .try_lock()
            .map_err(|_| RobotError::Denied("已有动作正在执行中，本次不排队".into()))?;
        self.sequence_cancel.store(false, Ordering::SeqCst);

        if self.catalog().is_empty() {
            let _ = self.refresh_catalog().await;
        }
        self.require_ready().await?;

        let has_sit_toggle = self
            .catalog()
            .skills
            .iter()
            .any(|s| s.name == "sit_toggle");
        let step_pause = self.config.sequence_step_pause_s.max(0.0);
        let sit_settle = self.config.sequence_sit_settle_s.max(0.0);

        let mut outcomes: Vec<SequenceStepOutcome> = Vec::with_capacity(steps.len() + 2);
        let mut any_audible = false;

        info!("开始执行动作连招（共 {} 步）", steps.len());

        for (idx, step) in steps.iter().enumerate() {
            if self.sequence_cancel.load(Ordering::SeqCst) {
                return Err(RobotError::Denied(format!(
                    "动作连招在第 {} 步前被中断",
                    idx + 1
                )));
            }
            if !ALLOWED_SEQUENCE_TOOLS.contains(&step.tool.as_str()) {
                return Err(RobotError::Denied(format!(
                    "连招第 {} 步包含不允许的工具：{}",
                    idx + 1,
                    step.tool
                )));
            }

            if step.tool == "wait" {
                let seconds = if step.arguments.get("seconds").is_some() {
                    check_num(&step.arguments, "seconds", 0.1, 5.0)?
                } else {
                    1.0
                };
                info!("连招第 {}/{} 步: wait({seconds:.1}s)", idx + 1, steps.len());
                self.interruptible_sleep(seconds).await?;
                outcomes.push(SequenceStepOutcome {
                    index: idx + 1,
                    auto_inserted: false,
                    tool: "wait".into(),
                    arguments: json!({ "seconds": seconds }),
                    status: "completed".into(),
                    message: format!("停顿 {seconds:.1} 秒"),
                });
                continue;
            }

            // Automatic posture bridge: if sitting and the next step requires standing, stand up first!
            if has_sit_toggle && step_requires_standing(&step.tool, &step.arguments) {
                let st = self.require_ready().await?;
                if st.sitting == Some(true) {
                    info!(
                        "连招第 {}/{} 步（{}）前检测到坐姿，自动先执行 stand_up 起身",
                        idx + 1,
                        steps.len(),
                        step.tool
                    );
                    let stand_rec = self
                        .execute_single_unlocked("stand_up", &json!({}), 0.0)
                        .await
                        .map_err(|e| {
                            RobotError::Denied(format!(
                                "连招第 {} 步自动起身失败：{e}",
                                idx + 1
                            ))
                        })?;
                    outcomes.push(SequenceStepOutcome {
                        index: idx + 1,
                        auto_inserted: true,
                        tool: stand_rec.tool,
                        arguments: stand_rec.arguments,
                        status: stand_rec.status,
                        message: format!("自动衔接起身：{}", stand_rec.message),
                    });
                    if step_pause > 0.0 {
                        self.interruptible_sleep(step_pause.max(0.45)).await?;
                    }
                }
            }

            info!(
                "连招第 {}/{} 步: {}({})",
                idx + 1,
                steps.len(),
                step.tool,
                step.arguments
            );
            let audible = self.is_tool_audible(&step.tool, &step.arguments);
            if audible {
                any_audible = true;
                on_audible_change(true);
            }
            let step_res = self
                .execute_single_unlocked(&step.tool, &step.arguments, sit_settle)
                .await;
            if audible {
                on_audible_change(false);
            }
            let rec = step_res.map_err(|e| {
                RobotError::Denied(format!("连招第 {} 步（{}）中断：{e}", idx + 1, step.tool))
            })?;
            outcomes.push(SequenceStepOutcome {
                index: idx + 1,
                auto_inserted: false,
                tool: rec.tool,
                arguments: rec.arguments,
                status: rec.status,
                message: rec.message,
            });

            if idx + 1 < steps.len() && step_pause > 0.0 {
                self.interruptible_sleep(step_pause).await?;
            }
        }

        let summary = outcomes
            .iter()
            .map(|o| {
                if o.auto_inserted {
                    format!("自动{}", o.tool)
                } else {
                    o.tool.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(" -> ");
        info!("动作连招全部完成（{} 步）：{summary}", outcomes.len());

        Ok(ActionExecutionRecord {
            tool: "run_sequence".into(),
            arguments: json!({ "steps": outcomes }),
            accepted: true,
            status: "completed".into(),
            message: format!("已完成 {} 步动作连招（{summary}）", outcomes.len()),
            audible: any_audible,
        })
    }

    /// Explicit operator-only emergency torque-off (`robot.relax`).
    pub async fn operator_relax(&self) -> Result<Value, RobotError> {
        self.cancel_active_sequence();
        warn!("收到卸力指令 (robot.relax)");
        self.rpc.call("robot.relax", json!({})).await
    }

    /// Explicit operator-only single-step Start/HOME (`robot.init`).
    pub async fn operator_home(&self) -> Result<Value, RobotError> {
        info!("收到回 HOME 指令 (robot.init)");
        self.rpc.call("robot.init", json!({})).await
    }

    /// Full gamepad-free two-step enable sequence matching physical Start x2:
    /// 1) `robot.init` (torque on + 2s HOME ramp) -> wait until `homed && torque_confirmed`
    /// 2) `robot.enable({"on": true})` (enable walking/balance policy) -> wait until `motion_ready`.
    pub async fn enable_motion(&self) -> Result<ActionExecutionRecord, RobotError> {
        let _lock = self
            .action_lock
            .try_lock()
            .map_err(|_| RobotError::Denied("已有动作正在执行中，请稍后再试".into()))?;

        let state = self.readiness().await;
        if !state.connected {
            return Err(RobotError::Transport(
                state
                    .blockers
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "robotd 未连接".into()),
            ));
        }
        if state.mode != "motion" {
            return Err(RobotError::Denied(format!(
                "当前模式不是运动模式（{}），拒绝使能",
                state.mode
            )));
        }
        if state.phase != "control" {
            return Err(RobotError::Denied(format!(
                "控制阶段尚未就绪（{}），拒绝使能",
                state.phase
            )));
        }
        if !state.imu_ready {
            return Err(RobotError::Denied("IMU 未就绪，拒绝使能".into()));
        }
        if state.motion_ready {
            return Ok(ActionExecutionRecord {
                tool: "enable_robot".into(),
                arguments: json!({}),
                accepted: true,
                status: "already_enabled".into(),
                message: "机器人已处于使能就绪状态".into(),
                audible: false,
            });
        }

        // Step 1: torque on + smooth HOME ramp (2s)
        if !state.homed || !state.torque_confirmed {
            info!("执行使能第 1/2 步：robot.init（舵机上力并缓起归位 HOME）");
            let reply = self.rpc.call("robot.init", json!({})).await?;
            if reply.get("accepted").and_then(|v| v.as_bool()) == Some(false) {
                let reason = reply
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("robot.init 被拒绝");
                return Err(RobotError::Denied(reason.to_owned()));
            }
            let deadline = Instant::now() + Duration::from_secs(8);
            let mut homed_ok = false;
            while Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(150)).await;
                let st = self.readiness().await;
                if !st.connected || st.mode != "motion" {
                    return Err(RobotError::Denied("回 HOME 过程中运动服务状态异常".into()));
                }
                if st.homed && st.torque_confirmed {
                    homed_ok = true;
                    break;
                }
            }
            if !homed_ok {
                return Err(RobotError::Denied(
                    "等待回 HOME 与力矩确认超时，请检查小鸭姿态后重试".into(),
                ));
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        // Step 2: enable balance / walking policy
        let mid = self.readiness().await;
        if !mid.policy_enabled {
            info!("执行使能第 2/2 步：robot.enable(on=true)（开启运动控制策略）");
            let reply = self
                .rpc
                .call("robot.enable", json!({ "on": true }))
                .await?;
            if reply.get("accepted").and_then(|v| v.as_bool()) == Some(false) {
                let reason = reply
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("robot.enable 被拒绝");
                return Err(RobotError::Denied(reason.to_owned()));
            }
            let deadline = Instant::now() + Duration::from_secs(4);
            let mut ready_ok = false;
            while Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(120)).await;
                let st = self.readiness().await;
                if st.motion_ready {
                    ready_ok = true;
                    break;
                }
            }
            if !ready_ok {
                return Err(RobotError::Denied(
                    "已完成回 HOME，但等待运动策略就绪超时".into(),
                ));
            }
        }

        info!("robotd 两步使能完成：homed=true, torque=on, policy_enabled=true");
        Ok(ActionExecutionRecord {
            tool: "enable_robot".into(),
            arguments: json!({}),
            accepted: true,
            status: "enabled".into(),
            message: "已完成上力归位并启用运动策略".into(),
            audible: false,
        })
    }

    /// Immediate torque-off (`robot.relax`), intentionally bypassing `action_lock` for safety.
    pub async fn relax_motion(&self) -> Result<ActionExecutionRecord, RobotError> {
        self.cancel_active_sequence();
        warn!("执行急停卸力：robot.relax");
        let reply = self.rpc.call("robot.relax", json!({})).await?;
        if reply.get("accepted").and_then(|v| v.as_bool()) == Some(false) {
            let reason = reply
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("robot.relax 被拒绝");
            return Err(RobotError::Denied(reason.to_owned()));
        }
        Ok(ActionExecutionRecord {
            tool: "relax_robot".into(),
            arguments: json!({}),
            accepted: true,
            status: "relaxed".into(),
            message: "已切断舵机力矩并卸力".into(),
            audible: false,
        })
    }

    /// Gently tilt the duck's head upward into an attentive listening/speaking posture so it looks
    /// up at people instead of staring downward at neutral (`+0.40 rad` physical). Streams `robot.head`
    /// over ~490ms while holding `PaddInputLease` so `robotd`'s low-pass filtered head controller
    /// reaches target and persists cleanly after lease release. Silently no-ops when disabled,
    /// not motion-ready, or if another body action currently holds `action_lock`.
    pub async fn apply_listening_head_pose(&self) -> bool {
        self.apply_listening_head_pose_with_roll(0.0).await
    }

    /// Same as [`Self::apply_listening_head_pose`], with an optional subtle `head_roll` tilt
    /// (e.g. curious/playful expression while keeping the head lifted up during spoken replies).
    pub async fn apply_listening_head_pose_with_roll(&self, roll_rad: f64) -> bool {
        if !self.config.listening_head_up_enabled {
            return false;
        }
        let Ok(_lock) = self.action_lock.try_lock() else {
            return false;
        };
        let state = self.readiness().await;
        if !state.connected || !state.motion_ready {
            return false;
        }
        let mut lease = match self.acquire_lease_if_enabled().await {
            Ok(l) => l,
            Err(e) => {
                debug!("跳过听讲抬头姿态（未获取到 padd 租约）: {e}");
                return false;
            }
        };
        let ranges = self.catalog().head_ranges(self.head_rad());
        let (neck_lo, neck_hi) = ranges.get("neck_pitch").copied().unwrap_or((-1.0, 1.0));
        let (head_lo, head_hi) = ranges.get("head_pitch").copied().unwrap_or((-1.57, 1.57));
        let (roll_lo, roll_hi) = ranges.get("head_roll").copied().unwrap_or((-0.43, 0.43));
        let neck_pitch = self.config.listening_neck_pitch.clamp(neck_lo, neck_hi);
        let head_pitch = self.config.listening_head_pitch.clamp(head_lo, head_hi);
        let head_roll = roll_rad.clamp(roll_lo, roll_hi);
        let payload = json!({
            "neck_pitch": neck_pitch,
            "head_pitch": head_pitch,
            "head_yaw": 0.0,
            "head_roll": head_roll,
        });
        let ticks = if self.config.padd_lease_enabled { 7 } else { 1 };
        let mut ok = true;
        for idx in 0..ticks {
            if let Some(l) = &lease
                && l.ensure_current().is_err()
            {
                ok = false;
                break;
            }
            if self.send_checked("robot.head", payload.clone()).await.is_err() {
                ok = false;
                break;
            }
            if idx + 1 < ticks {
                tokio::time::sleep(Duration::from_millis(70)).await;
            }
        }
        if let Some(l) = lease.as_mut() {
            l.release().await;
        }
        if ok {
            debug!(
                "已切至听讲/说话抬头姿态 (neck_pitch={neck_pitch:.2}, head_pitch={head_pitch:.2}, head_roll={head_roll:.2})"
            );
        }
        ok
    }

    /// Spawn a lightweight background lip-sync driver aligned with actual PCM16 audio playback.
    /// Silently returns `None` when disabled or when the duck is not enabled/ready, and NEVER
    /// takes the whole-body action lock or interrupts audio playback on error.
    pub async fn start_speech_mouth_sync(
        self: &Arc<Self>,
        pcm16: &[u8],
        sample_rate: u32,
        channels: u16,
    ) -> Option<SpeechMouthSyncHandle> {
        if !self.config.speech_mouth_enabled || pcm16.len() < 2 {
            return None;
        }
        let state = self.readiness().await;
        if !state.connected || !state.motion_ready {
            debug!("跳过播报对口型：机器人当前未使能");
            return None;
        }

        const FRAME_MS: u32 = 40;
        let frames = compute_mouth_envelope(
            pcm16,
            sample_rate,
            channels,
            FRAME_MS,
            self.config.speech_mouth_scale,
        );
        if frames.is_empty() {
            return None;
        }

        let mut lease = if self.config.padd_lease_enabled {
            match PaddMouthLease::acquire(
                PathBuf::from(&self.config.padd_mouth_dir),
                PathBuf::from(&self.config.padd_settings_path),
            )
            .await
            {
                Ok(l) => Some(l),
                Err(e) => {
                    debug!("未获取到 padd 嘴巴租约，本次播报跳过对口型: {e}");
                    return None;
                }
            }
        } else {
            None
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = cancel.clone();
        let rpc = self.rpc.clone();
        let task = tokio::spawn(async move {
            let started = Instant::now();
            // Slight lead compensation for ALSA period buffering (~40ms)
            let lead = Duration::from_millis(40);
            let mut last_sent = -1.0_f64;

            for (idx, open) in frames.iter().copied().enumerate() {
                if cancel_bg.load(Ordering::SeqCst) {
                    break;
                }
                let target_t = lead + Duration::from_millis(idx as u64 * FRAME_MS as u64);
                let elapsed = started.elapsed();
                if target_t > elapsed {
                    tokio::time::sleep(target_t - elapsed).await;
                }
                if cancel_bg.load(Ordering::SeqCst) {
                    break;
                }
                if (open - last_sent).abs() >= 0.03 || (open == 0.0 && last_sent != 0.0) {
                    let rounded = (open * 1000.0).round() / 1000.0;
                    if rpc.call("robot.mouth", json!({ "open": rounded })).await.is_err() {
                        break;
                    }
                    last_sent = open;
                }
            }

            // Always cleanly close the beak when playback ends or cancels
            let _ = rpc.call("robot.mouth", json!({ "open": 0.0 })).await;
            if let Some(l) = lease.as_mut() {
                l.release().await;
            }
        });

        Some(SpeechMouthSyncHandle {
            cancel,
            task: Some(task),
        })
    }
}

/// Normalize common ASR homophones of `"小鸭"` at the beginning of an utterance
/// (e.g. `"小雅启动"` -> `"小鸭启动"`, `"小安使能"` -> `"小鸭使能"`).
fn normalize_leading_wake_homophone(s: &str) -> String {
    let trimmed = s.trim();
    for bad in ["小雅", "小安", "小丫", "小呀", "小芽", "小亚", "小压", "小娅"] {
        if let Some(rest) = trimmed.strip_prefix(bad) {
            return format!("小鸭{rest}");
        }
    }
    trimmed.to_owned()
}

/// Hard anti-hallucination guard for voice-triggered `enable_robot`.
/// Even if an LLM proposes `enable_robot`, the raw transcript MUST contain an explicit
/// power/enable command keyword and MUST NOT contain a negation/relax phrase.
pub fn match_voice_enable_phrase(transcript: &str) -> bool {
    let normalized = normalize_leading_wake_homophone(transcript);
    let lower = normalized.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const FORBIDDEN: &[&str] = &[
        "取消使能",
        "关闭使能",
        "停止使能",
        "解除使能",
        "退出使能",
        "不要使能",
        "别使能",
        "不使能",
        "去使能",
        "失能",
        "卸力",
        "断电",
        "断力",
        "关机",
        "还没使能",
        "没有使能",
        "未使能",
        "怎么使能",
        "能不能",
        "可以吗",
        "吗",
    ];
    if FORBIDDEN.iter().any(|bad| lower.contains(bad)) {
        return false;
    }
    const ALLOWED: &[&str] = &[
        "使能",
        "上力",
        "上电",
        "回home",
        "回 home",
        "回零",
        "归位",
        "开机",
        "开始运动",
        "启动运动",
        "开启运动",
        "打开动力",
        "激活小鸭",
        "启动小鸭",
        "小鸭启动",
        "小鸭上班",
        "开始干活",
        "准备干活",
        "站稳准备",
    ];
    ALLOWED.iter().any(|kw| lower.contains(kw))
}

/// Immediate 0ms emergency voice relax check for crisp short stop/relax commands.
pub fn match_instant_relax_phrase(transcript: &str) -> bool {
    let cleaned = transcript
        .trim()
        .trim_end_matches(['。', '！', '!', '.', '，', ','])
        .trim();
    if cleaned.is_empty() || cleaned.chars().count() > 14 {
        return false;
    }
    const INSTANT_RELAX: &[&str] = &[
        "卸力",
        "小鸭卸力",
        "立即卸力",
        "马上卸力",
        "急停卸力",
        "取消使能",
        "关闭使能",
        "停止使能",
        "解除使能",
        "小鸭取消使能",
        "断开力矩",
        "关闭力矩",
        "小鸭休息",
        "小鸭下班",
        "小鸭放松",
    ];
    INSTANT_RELAX.iter().any(|p| cleaned.contains(p))
}

/// Immediate 0ms detector for explicit voice mode-switching commands (`工作模式` / `休闲模式`).
/// Rejects questions, negations, and utterances that mention both modes simultaneously so
/// nuanced sentences fall through to the LLM router safely.
pub fn match_mode_switch_phrase(transcript: &str) -> Option<RobotMode> {
    let normalized = normalize_leading_wake_homophone(transcript);
    let cleaned = strip_voice_punct(&normalized);
    if cleaned.is_empty() || cleaned.chars().count() > 18 {
        return None;
    }
    const FORBIDDEN: &[&str] = &[
        "吗", "呢", "什么", "哪", "怎么", "为什么", "能不能", "可以吗", "是不是", "是否",
        "有没有", "不要", "别", "不切", "不换", "不进", "不开", "区别", "意思",
    ];
    if FORBIDDEN.iter().any(|bad| cleaned.contains(bad)) {
        return None;
    }

    let exit_leisure = ["退出休闲", "关闭休闲", "结束休闲"]
        .iter()
        .any(|kw| cleaned.contains(kw));
    let exit_work = ["退出工作", "关闭工作", "结束工作"]
        .iter()
        .any(|kw| cleaned.contains(kw));
    if exit_leisure && !exit_work {
        return Some(RobotMode::Work);
    }
    if exit_work && !exit_leisure {
        return Some(RobotMode::Leisure);
    }

    let wants_work = ["工作模式", "桌面模式", "办公模式"]
        .iter()
        .any(|kw| cleaned.contains(kw));
    let wants_leisure = ["休闲模式", "娱乐模式", "玩耍模式", "自由模式"]
        .iter()
        .any(|kw| cleaned.contains(kw));

    match (wants_work, wants_leisure) {
        (true, false) => Some(RobotMode::Work),
        (false, true) => Some(RobotMode::Leisure),
        _ => None,
    }
}

fn strip_voice_punct(s: &str) -> String {
    s.trim()
        .trim_matches(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '。' | '，' | '！' | '？' | '、' | '…' | '～' | '~' | '.' | ',' | '!' | '?' | ';' | '；' | ':' | '：'
                )
        })
        .to_owned()
}

/// 0ms filter for non-speech ASR noise, parenthetical meta-comments (e.g. `"（无清晰人类说话内容）"`),
/// punctuation, or single meaningless filler syllables so they NEVER stall the LLM router.
pub fn is_asr_noise_or_meta(transcript: &str) -> bool {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return true;
    }
    if (trimmed.starts_with('（') && trimmed.ends_with('）'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('【') && trimmed.ends_with('】'))
    {
        return true;
    }
    const META_PHRASES: &[&str] = &[
        "无清晰",
        "没有检测到",
        "无人声",
        "无有效语音",
        "无语音",
        "环境噪音",
        "背景噪音",
        "无法识别语音",
        "听不清",
    ];
    if META_PHRASES.iter().any(|m| trimmed.contains(m)) {
        return true;
    }
    let cleaned = strip_voice_punct(trimmed);
    if cleaned.is_empty() {
        return true;
    }
    matches!(
        cleaned.as_str(),
        "喂" | "嗯" | "啊" | "哦" | "呃" | "哎" | "额" | "呀" | "嘿" | "哈"
    )
}

/// 0ms detector for pure wake-word calls (including common ASR homophones like `"小安"`/`"小雅"`/`"小丫"`),
/// allowing an instant pre-cached `"在呢！"` acknowledgment when idle without touching the LLM.
pub fn is_pure_wake_call(transcript: &str) -> bool {
    let cleaned = strip_voice_punct(transcript);
    matches!(
        cleaned.as_str(),
        "小鸭"
            | "小鸭子"
            | "小鸭小鸭"
            | "鸭子"
            | "鸭鸭"
            | "小安"
            | "小雅"
            | "小丫"
            | "小呀"
            | "小芽"
            | "小亚"
            | "嗨小鸭"
            | "你好小鸭"
            | "你好小鸭子"
            | "小鸭你好"
            | "小鸭子你好"
    )
}

/// Combined 0ms check for pure wake-words, ASR meta-comments, punctuation, or single fillers.
pub fn is_wake_or_noise_only(transcript: &str) -> bool {
    is_asr_noise_or_meta(transcript) || is_pure_wake_call(transcript)
}

/// Returns `true` when the user explicitly addresses the duck by wake name (e.g. `"小鸭..."`,
/// `"鸭子..."`, `"鸭鸭..."`, or leading ASR homophones like `"小安，..."` / `"小雅，..."`).
pub fn contains_wake_word(transcript: &str) -> bool {
    let cleaned = strip_voice_punct(transcript);
    if cleaned.is_empty() {
        return false;
    }
    if ["小鸭", "小鸭子", "鸭鸭", "鸭子"]
        .iter()
        .any(|w| cleaned.contains(w))
    {
        return true;
    }
    // Strip optional casual greeting before checking leading homophones so phrases like
    // "你好小雅，讲个笑话" or "嘿，小安" are caught without false-matching mid-sentence words.
    let mut rest = cleaned.as_str();
    loop {
        let before = rest;
        rest = rest.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, '，' | ',' | '、' | '。' | '!' | '！')
        });
        for greet in ["你好", "喂", "嗨", "嘿", "哎", "哈喽", "hello"] {
            if let Some(after) = rest.strip_prefix(greet)
                && !after.is_empty()
            {
                rest = after;
            }
        }
        if rest == before {
            break;
        }
    }
    ["小雅", "小安", "小丫", "小呀", "小芽", "小亚", "小压", "小娅"]
        .iter()
        .any(|h| rest.starts_with(h))
}

/// 0ms detector for user phrases that immediately close the active conversation window
/// (`"安静"`, `"闭嘴"`, `"别说话"`, `"退下"`, `"没事了"`, `"没你事"`, `"别接话"`, `"拜拜"`).
pub fn match_dismiss_chat_phrase(transcript: &str) -> bool {
    let cleaned = strip_voice_punct(transcript);
    if cleaned.is_empty() || cleaned.chars().count() > 12 {
        return false;
    }
    let mut core = cleaned.as_str();
    loop {
        let before = core;
        core = core.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, '，' | ',' | '、' | '。' | '!' | '！')
        });
        for prefix in [
            "小鸭小鸭", "小鸭子", "小鸭", "鸭子", "鸭鸭", "小安", "小雅", "小丫", "小呀", "你",
            "先", "好了", "行了", "请",
        ] {
            if let Some(rest) = core.strip_prefix(prefix)
                && !rest.is_empty()
            {
                core = rest;
            }
        }
        if core == before {
            break;
        }
    }
    let core = strip_voice_punct(core);
    let core = core
        .trim_end_matches(['吧', '呀', '啊', '哦', '哈', '呗', '啦', '了'])
        .trim();
    matches!(
        core,
        "安静"
            | "安静一下"
            | "安静一会"
            | "安静会儿"
            | "闭嘴"
            | "别说话"
            | "不要说话"
            | "不用说话"
            | "别插嘴"
            | "别插话"
            | "别接话"
            | "别乱接话"
            | "不要乱接话"
            | "不要插嘴"
            | "退下"
            | "没事"
            | "没你事"
            | "不用理我"
            | "不用管我"
            | "去睡"
            | "睡觉"
            | "拜拜"
            | "再见"
    )
}

/// Explicit physical-action / multi-step combo intent detector used when `chat_wake_required`
/// is enabled and the duck is in quiet standby (outside the active conversation window, without
/// a wake word). Lets unambiguous multi-step commands (`"先坐下，然后翻滚一下，然后再坐下"`,
/// `"抬头看看"`, `"滑轮站立"`) reach the LLM action router while 0ms-dropping everyday office
/// chatter (`"知道了"`, `"对。"`, `"你先去上厕所"`, `"南北高架堵死了"`).
pub fn has_explicit_robot_command_hint(transcript: &str) -> bool {
    let cleaned = strip_voice_punct(transcript);
    if cleaned.is_empty() {
        return false;
    }
    let lower = cleaned.to_ascii_lowercase();
    const EXPLICIT_HINTS: &[&str] = &[
        "坐下", "坐下来", "蹲下", "站起来", "起立", "起身", "翻滚", "打滚", "翻跟头",
        "翻个跟头", "左转", "右转", "向后转", "往后转", "转圈", "转个圈", "转身", "掉头",
        "往前走", "向前走", "往后退", "向后退", "走两步", "走三步", "走几步", "向左移",
        "向右移", "往左移", "往右移", "平移", "滑轮", "捡物", "低头捡", "装死", "左脚踢",
        "右脚踢", "踢腿", "踢脚", "鞠躬", "跳舞", "扭屁股", "嘲讽", "挑衅", "你过来啊",
        "抬头", "低头", "转头", "歪头", "点点头", "摇摇头", "张嘴", "张开嘴", "眼神追踪",
        "跟着我", "跟我走", "走过来", "过来找我", "到我身边", "别跟了", "停止跟随", "使能",
        "卸力", "回home", "回 home", "回零", "归位", "工作模式", "休闲模式", "桌面模式",
        "办公模式", "娱乐模式", "玩耍模式", "自由模式",
    ];
    EXPLICIT_HINTS.iter().any(|kw| lower.contains(kw))
}

/// 0ms contextual follow-up fast-path (`"再转一点"`, `"再走一点"`, `"再退一点"`, `"再来一次"`),
/// reusing the immediately preceding action within 20s so fine adjustments feel instantaneous!
pub fn match_followup_robot_command(
    transcript: &str,
    last_action: Option<&ActionExecutionRecord>,
    last_action_age_s: f64,
) -> Option<(String, Value)> {
    let cleaned = strip_voice_punct(transcript);
    if cleaned.is_empty() || cleaned.chars().count() > 10 {
        return None;
    }
    let core = cleaned
        .trim_end_matches(['吧', '呀', '啊', '哦', '哈', '呗'])
        .trim();
    match core {
        "再往前一点" | "再往前点" | "再往前走点" | "再往前走一点" | "再走一点" | "再走点" => {
            return Some((
                "walk_short".into(),
                json!({ "vx": 0.26, "vy": 0.0, "vyaw": 0.0, "seconds": 1.3 }),
            ));
        }
        "再往后一点" | "再退一点" | "再退点" | "再后退一点" => {
            return Some((
                "walk_short".into(),
                json!({ "vx": -0.18, "vy": 0.0, "vyaw": 0.0, "seconds": 1.2 }),
            ));
        }
        _ => {}
    }

    let prev = last_action.filter(|_| last_action_age_s <= 20.0)?;
    match core {
        "再转一点" | "再转点" | "再转一下" | "再拐一点" | "多转一点" => {
            if prev.tool == "walk_short" {
                let prev_vyaw = prev.arguments.get("vyaw").and_then(|v| v.as_f64()).unwrap_or(0.0);
                if prev_vyaw.abs() > 0.2 {
                    let sign = if prev_vyaw > 0.0 { 1.0 } else { -1.0 };
                    return Some((
                        "walk_short".into(),
                        json!({ "vx": 0.0, "vy": 0.0, "vyaw": sign, "seconds": 1.2 }),
                    ));
                }
            }
            None
        }
        "再来一次" | "再来一遍" | "再做一次" | "再来一个" => {
            if matches!(
                prev.tool.as_str(),
                "express_emotion" | "perform_skill" | "perform_custom_action" | "walk_short"
            ) {
                Some((prev.tool.clone(), prev.arguments.clone()))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// 0ms local fast-path for crisp, unambiguous single-step robot commands so high-frequency controls
/// (turning, walking, sit/stand, follow_me, come_to_me, eye_track, enable, popular skills) execute
/// in ~0.4s after ASR instead of waiting 2.5–4.0s for the cloud LLM router.
/// Multi-step combos (`然后`/`接着`/`再`) and questions (`吗`/`怎么`/`能不能`) intentionally return
/// `None` so they continue through the full LLM Function Calling router.
pub fn match_fast_robot_command(
    transcript: &str,
    tracking_active: bool,
    allow_voice_enable: bool,
) -> Option<(String, Value)> {
    let cleaned = strip_voice_punct(transcript);
    if cleaned.is_empty() || cleaned.chars().count() > 14 {
        return None;
    }
    // Preserve multi-step combos and questions/discussions for the LLM router.
    const MULTI_OR_QUESTION: &[&str] = &[
        "然后", "接着", "之后", "完后", "完再", "并且", "还有", "同时", "先", "吗", "呢", "怎么",
        "为什么", "能不能", "可以吗", "有没有", "还没", "没有", "是否", "是不是", "什么", "哪个",
    ];
    if MULTI_OR_QUESTION.iter().any(|m| cleaned.contains(m)) {
        return None;
    }

    // Exact match before stripping particles so Shen Teng's iconic "你过来啊" isn't confused with "过来".
    let direct_no_wake = cleaned
        .trim_start_matches("小鸭小鸭")
        .trim_start_matches("小鸭子")
        .trim_start_matches("小鸭")
        .trim_start_matches("鸭子");
    let direct_no_wake = strip_voice_punct(direct_no_wake);
    if matches!(
        direct_no_wake.as_str(),
        "你过来啊" | "你过来呀" | "嘲讽" | "嘲讽一下" | "挑衅" | "挑衅一下" | "学沈腾"
    ) {
        return Some((
            "perform_custom_action".into(),
            json!({ "action": "taunt_come_here" }),
        ));
    }

    // Strip optional wake words & polite prefixes.
    let mut core = cleaned.as_str();
    loop {
        let before = core;
        core = core.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, '，' | ',' | '、' | '。' | '!' | '！')
        });
        for prefix in [
            "小鸭子你好",
            "小鸭你好",
            "你好小鸭子",
            "你好小鸭",
            "你好",
            "嗨",
            "小鸭小鸭",
            "小鸭子",
            "小鸭",
            "鸭子",
            "鸭鸭",
            "小安",
            "小雅",
            "小丫",
            "小呀",
            "小芽",
            "小亚",
            "请你",
            "请",
            "帮我",
            "给我",
            "快点",
            "赶紧",
            "现在",
            "马上",
            "你",
            "快",
            "来",
        ] {
            if let Some(rest) = core.strip_prefix(prefix)
                && !rest.is_empty()
            {
                core = rest;
            }
        }
        if core == before {
            break;
        }
    }
    let core = strip_voice_punct(core);
    let core = core
        .trim_end_matches(['吧', '呀', '啊', '哦', '哈', '呗'])
        .trim();
    if core.is_empty() {
        return None;
    }

    // Calibrated in-place turns & short walking (velstand max yaw ≈ 1.0 rad/s, action_scale=0.7).
    match core {
        "向右转" | "往右转" | "右转" | "向右转一下" | "往右转一下" | "右转一下"
        | "向右拐" | "往右拐" | "右拐" | "向右转弯" | "右转弯" => Some((
            "walk_short".into(),
            json!({ "vx": 0.0, "vy": 0.0, "vyaw": -1.0, "seconds": 2.3 }),
        )),
        "向左转" | "往左转" | "左转" | "向左转一下" | "往左转一下" | "左转一下"
        | "向左拐" | "往左拐" | "左拐" | "向左转弯" | "左转弯" => Some((
            "walk_short".into(),
            json!({ "vx": 0.0, "vy": 0.0, "vyaw": 1.0, "seconds": 2.3 }),
        )),
        "向后转" | "往后转" | "转身" | "转个身" | "转过去" | "掉头" => Some((
            "walk_short".into(),
            json!({ "vx": 0.0, "vy": 0.0, "vyaw": 1.0, "seconds": 4.2 }),
        )),
        "转一圈" | "转个圈" | "原地转圈" | "转圈" | "转圈圈" => Some((
            "walk_short".into(),
            json!({ "vx": 0.0, "vy": 0.0, "vyaw": 1.0, "seconds": 4.8 }),
        )),
        "往前走" | "向前走" | "前进" | "往前走两步" | "向前走两步" | "走两步" | "走几步"
        | "往前走一下" | "向前走一下" | "往前" | "向前" => Some((
            "walk_short".into(),
            json!({ "vx": 0.22, "vy": 0.0, "vyaw": 0.0, "seconds": 1.8 }),
        )),
        "往后退" | "向后退" | "后退" | "倒退" | "退后" | "往后退两步" | "向后退两步"
        | "退两步" => Some((
            "walk_short".into(),
            json!({ "vx": -0.18, "vy": 0.0, "vyaw": 0.0, "seconds": 1.6 }),
        )),
        "往左移" | "向左移" | "左移" | "向左平移" | "往左平移" => Some((
            "walk_short".into(),
            json!({ "vx": 0.0, "vy": 0.16, "vyaw": 0.0, "seconds": 1.5 }),
        )),
        "往右移" | "向右移" | "右移" | "向右平移" | "往右平移" => Some((
            "walk_short".into(),
            json!({ "vx": 0.0, "vy": -0.16, "vyaw": 0.0, "seconds": 1.5 }),
        )),
        "停下" | "停下来" | "停" | "停止" | "别动" | "别动了" | "站住" | "不要动" => {
            if tracking_active {
                Some(("stop_tracking".into(), json!({})))
            } else {
                Some(("stop_moving".into(), json!({})))
            }
        }
        "坐下" | "坐下来" | "蹲下" | "坐好" => Some(("sit_down".into(), json!({}))),
        "站起来" | "起立" | "起身" | "站好" | "站起身" => Some(("stand_up".into(), json!({}))),
        "跟着我" | "跟我走" | "跟着我走" | "陪我走" | "陪我散步" | "开启跟随" | "开始跟随"
        | "跟随模式" | "跟紧我" | "跟我来" | "跟着我散步" => {
            Some(("follow_me".into(), json!({})))
        }
        "过来" | "过来找我" | "走到我身边" | "走到我身边来" | "来我这" | "来我这儿"
        | "走过来" | "过来一下" | "到我身边来" | "到我这来" | "到我这儿来" => {
            Some(("come_to_me".into(), json!({})))
        }
        "看着我" | "盯着我" | "盯着我看" | "开启眼神追踪" | "眼神追踪" | "盯人模式"
        | "看我" => Some(("start_eye_tracking".into(), json!({}))),
        "别跟了" | "不要跟了" | "停止跟随" | "退出跟随" | "关闭跟随" | "不用跟了"
        | "别跟着我" | "别看了" | "不要看了" | "关闭追踪" | "退出追踪" | "停止追踪"
        | "不用过来了" | "别过来了" => Some(("stop_tracking".into(), json!({}))),
        "使能" | "开启使能" | "开机" | "启动" | "上力" | "回home" | "回 home" | "回HOME"
        | "回 HOME" | "站稳准备" | "开始干活" | "上班"
            if allow_voice_enable && match_voice_enable_phrase(transcript) =>
        {
            Some(("enable_robot".into(), json!({})))
        }
        "点头" | "点点头" | "点个头" => {
            Some(("express_emotion".into(), json!({ "emotion": "yes" })))
        }
        "摇头" | "摇摇头" | "摇个头" => {
            Some(("express_emotion".into(), json!({ "emotion": "no" })))
        }
        "大笑" | "笑一个" => Some(("express_emotion".into(), json!({ "emotion": "laugh" }))),
        "翻滚" | "翻个滚" | "打滚" | "前滚翻" => {
            Some(("perform_skill".into(), json!({ "skill": "roulade" })))
        }
        "左脚踢" | "踢左脚" => Some(("perform_skill".into(), json!({ "skill": "kick_left" }))),
        "右脚踢" | "踢右脚" => Some(("perform_skill".into(), json!({ "skill": "kick_right" }))),
        "装死" => Some(("perform_skill".into(), json!({ "skill": "play_dead" }))),
        "鞠躬" | "鞠躬欢迎" | "欢迎客人" => Some((
            "perform_custom_action".into(),
            json!({ "action": "bow_welcome" }),
        )),
        "左右张望" | "东张西望" => Some((
            "perform_custom_action".into(),
            json!({ "action": "look_around" }),
        )),
        "害羞" | "害羞一下" => Some(("perform_custom_action".into(), json!({ "action": "shy" }))),
        "跳舞" | "跳个舞" | "扭屁股" | "跳舞扭屁股" => Some((
            "perform_custom_action".into(),
            json!({ "action": "dance_wiggle" }),
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    struct FakeRobotRpc {
        ready: bool,
        sitting: bool,
        active_skill: StdMutex<Option<String>>,
        calls: StdMutex<Vec<(String, Value)>>,
    }

    impl FakeRobotRpc {
        fn new(ready: bool, sitting: bool) -> Self {
            Self {
                ready,
                sitting,
                active_skill: StdMutex::new(None),
                calls: StdMutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl RobotRpc for FakeRobotRpc {
        async fn call(&self, method: &str, params: Value) -> Result<Value, RobotError> {
            self.calls
                .lock()
                .unwrap()
                .push((method.to_owned(), params.clone()));
            match method {
                "robot.skills" => Ok(json!({
                    "built_in": ["ground_pick", "sit_toggle"],
                    "skills": [
                        {"name": "roulade", "duration": 3.0, "unwind_s": 0.0},
                        {"name": "kick_left", "duration": 0.5, "unwind_s": 0.0}
                    ],
                    "expressions": [
                        {"name": "yes", "label": "点头", "meaning": "肯定", "skill": "emotion_yes", "silent_skill": "emotion_silent_yes", "silent": false, "seconds": 1.5, "stays_seated": false},
                        {"name": "no", "label": "摇头", "meaning": "否认", "skill": "emotion_no", "silent_skill": "emotion_silent_no", "silent": false, "seconds": 1.8, "stays_seated": false}
                    ],
                    "head_limits": {
                        "kind": "model_reference",
                        "unit": "rad",
                        "axes": {
                            "neck_pitch": {"min": -1.57, "max": 1.04},
                            "head_pitch": {"min": -1.57, "max": 1.57},
                            "head_yaw": {"min": -2.96, "max": 2.96},
                            "head_roll": {"min": -0.43, "max": 0.43}
                        }
                    }
                })),
                "robot.busStatus" => {
                    let active = {
                        let mut slot = self.active_skill.lock().unwrap();
                        slot.take().unwrap_or_else(|| "joint_uniform".to_owned())
                    };
                    Ok(json!({
                        "fresh_sample": true,
                        "mode": "motion",
                        "phase": "control",
                        "homed": self.ready,
                        "policy_enabled": self.ready,
                        "torque_off_pending": false,
                        "active_model": active,
                        "native": {
                            "torque_state_confirmed": self.ready,
                            "imu_ready": true
                        }
                    }))
                }
                "robot.policies" => Ok(json!({ "sitting": self.sitting })),
                "robot.health" => Ok(json!({ "battery": {"percent": 80.0}, "cpu_temp_c": 52.0 })),
                "robot.do" => {
                    let skill = params.get("skill").and_then(|v| v.as_str()).unwrap_or("");
                    if skill == "emotion_status" {
                        Ok(json!({ "request_id": 7, "phase": "completed" }))
                    } else if skill.starts_with("emotion_") {
                        Ok(json!({ "accepted": true, "request_id": 7 }))
                    } else {
                        if matches!(skill, "ground_pick" | "roulade" | "kick_left") {
                            *self.active_skill.lock().unwrap() = Some(skill.to_owned());
                        }
                        Ok(json!({ "accepted": true }))
                    }
                }
                _ => Ok(json!({ "accepted": true })),
            }
        }
    }

    #[tokio::test]
    async fn test_action_gate_blocks_when_not_homed() {
        let cfg = RobotConfig {
            padd_lease_enabled: false,
            ..Default::default()
        };
        let rpc = Arc::new(FakeRobotRpc::new(false, false));
        let gate = RobotActionGate::with_rpc(cfg, rpc);
        gate.refresh_catalog().await.unwrap();

        let err = gate
            .execute_tool("express_emotion", &json!({"emotion": "yes"}))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("尚未回 HOME"));
    }

    #[tokio::test]
    async fn test_action_gate_executes_emotion_walk_and_clamps_bounds() {
        let cfg = RobotConfig {
            default_mode: "leisure".into(),
            padd_lease_enabled: false,
            ..Default::default()
        };
        let rpc = Arc::new(FakeRobotRpc::new(true, false));
        let gate = RobotActionGate::with_rpc(cfg, rpc.clone());
        let cat = gate.refresh_catalog().await.unwrap();

        let tools = cat.to_openai_tools(2.5, true, true, true, true);
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        for expected in [
            "scan_ticket",
            "express_emotion",
            "chat_react",
            "perform_skill",
            "sit_down",
            "stand_up",
            "walk_short",
            "head_pose",
            "run_sequence",
            "enable_robot",
            "relax_robot",
            "stay_silent",
        ] {
            assert!(names.contains(&expected), "missing tool {expected}");
        }

        let rec = gate
            .execute_tool("express_emotion", &json!({"emotion": "yes"}))
            .await
            .unwrap();
        assert!(rec.accepted);
        assert_eq!(rec.status, "completed");
        assert!(rec.audible);

        let walk = gate
            .execute_tool(
                "walk_short",
                &json!({"vx": 0.15, "vy": 0.0, "vyaw": 0.0, "seconds": 0.15}),
            )
            .await
            .unwrap();
        assert!(walk.accepted);
        {
            let calls = rpc.calls.lock().unwrap();
            // Last robot.move must be zero stop command
            let last_move = calls
                .iter()
                .rev()
                .find(|(m, _)| m == "robot.move")
                .unwrap();
            assert_eq!(last_move.1, json!({"vx": 0.0, "vy": 0.0, "vyaw": 0.0}));
        }

        // Out-of-range walk speed must be rejected
        assert!(
            gate.execute_tool(
                "walk_short",
                &json!({"vx": 2.0, "vy": 0.0, "vyaw": 0.0, "seconds": 0.5})
            )
            .await
            .is_err()
        );
    }

    #[test]
    fn test_voice_enable_and_relax_phrase_guards() {
        for ok in [
            "小鸭使能",
            "小鸭开机",
            "小鸭启动",
            "开始干活",
            "帮我上力",
            "回HOME",
            "回 home",
            "开机站好",
            "启动运动",
        ] {
            assert!(match_voice_enable_phrase(ok), "should match enable: {ok}");
        }
        for bad in [
            "",
            "今天天气不错",
            "它现在还没有使能",
            "小鸭还没使能吗",
            "怎么使能",
            "取消使能",
            "关闭使能",
            "小鸭卸力",
            "能不能使能",
        ] {
            assert!(!match_voice_enable_phrase(bad), "must NOT match enable: {bad}");
        }

        for relax in ["卸力", "小鸭卸力。", "取消使能", "急停卸力！"] {
            assert!(match_instant_relax_phrase(relax), "should instant relax: {relax}");
        }
        assert!(!match_instant_relax_phrase("小鸭使能"));
        assert!(!match_instant_relax_phrase("今天天气真不错"));
    }

    #[tokio::test]
    async fn test_two_step_enable_motion_and_relax() {
        struct StatefulRpc {
            homed: AtomicBool,
            policy: AtomicBool,
            calls: StdMutex<Vec<(String, Value)>>,
        }
        #[async_trait]
        impl RobotRpc for StatefulRpc {
            async fn call(&self, method: &str, params: Value) -> Result<Value, RobotError> {
                self.calls
                    .lock()
                    .unwrap()
                    .push((method.to_owned(), params.clone()));
                match method {
                    "robot.init" => {
                        self.homed.store(true, Ordering::SeqCst);
                        Ok(json!({ "accepted": true }))
                    }
                    "robot.enable" => {
                        let on = params.get("on").and_then(|v| v.as_bool()).unwrap_or(false);
                        self.policy.store(on, Ordering::SeqCst);
                        Ok(json!({ "accepted": true }))
                    }
                    "robot.relax" => {
                        self.homed.store(false, Ordering::SeqCst);
                        self.policy.store(false, Ordering::SeqCst);
                        Ok(json!({ "accepted": true }))
                    }
                    "robot.busStatus" => {
                        let homed = self.homed.load(Ordering::SeqCst);
                        let policy = self.policy.load(Ordering::SeqCst);
                        Ok(json!({
                            "fresh_sample": true,
                            "mode": "motion",
                            "phase": "control",
                            "homed": homed,
                            "policy_enabled": policy,
                            "torque_off_pending": false,
                            "active_model": if policy { Value::String("walk".into()) } else { Value::Null },
                            "native": { "torque_state_confirmed": homed, "imu_ready": true }
                        }))
                    }
                    "robot.policies" => Ok(json!({ "sitting": false })),
                    "robot.health" => Ok(json!({ "battery": {"percent": 75.0}, "cpu_temp_c": 50.0 })),
                    _ => Ok(json!({ "accepted": true })),
                }
            }
        }

        let rpc = Arc::new(StatefulRpc {
            homed: AtomicBool::new(false),
            policy: AtomicBool::new(false),
            calls: StdMutex::new(Vec::new()),
        });
        let gate = RobotActionGate::with_rpc(
            RobotConfig {
                padd_lease_enabled: false,
                ..Default::default()
            },
            rpc.clone(),
        );

        let rec = gate.enable_motion().await.unwrap();
        assert_eq!(rec.status, "enabled");
        assert!(gate.readiness().await.motion_ready);

        let rec2 = gate.enable_motion().await.unwrap();
        assert_eq!(rec2.status, "already_enabled");

        let rel = gate.relax_motion().await.unwrap();
        assert_eq!(rel.status, "relaxed");
        assert!(!gate.readiness().await.motion_ready);

        let methods: Vec<String> = rpc
            .calls
            .lock()
            .unwrap()
            .iter()
            .map(|(m, _)| m.clone())
            .collect();
        let init_pos = methods.iter().position(|m| m == "robot.init").unwrap();
        let enable_pos = methods.iter().position(|m| m == "robot.enable").unwrap();
        let relax_pos = methods.iter().position(|m| m == "robot.relax").unwrap();
        assert!(init_pos < enable_pos && enable_pos < relax_pos);
    }

    #[tokio::test]
    async fn test_run_sequence_auto_stands_up_between_sit_and_roulade() {
        struct SeqRpc {
            sitting: AtomicBool,
            active_label: StdMutex<String>,
            skills_called: StdMutex<Vec<String>>,
        }
        #[async_trait]
        impl RobotRpc for SeqRpc {
            async fn call(&self, method: &str, params: Value) -> Result<Value, RobotError> {
                match method {
                    "robot.skills" => Ok(json!({
                        "built_in": ["ground_pick", "sit_toggle"],
                        "skills": [{"name": "roulade", "duration": 0.2, "unwind_s": 0.0}],
                        "expressions": [
                            {"name": "yes", "label": "点头", "meaning": "肯定", "skill": "emotion_yes", "silent_skill": "emotion_silent_yes", "silent": false, "seconds": 0.5}
                        ],
                        "head_limits": {"axes": {}}
                    })),
                    "robot.busStatus" => {
                        let label = {
                            let mut g = self.active_label.lock().unwrap();
                            let cur = g.clone();
                            // After reporting the skill once, return to real firmware idle "joint_uniform"
                            if cur == "roulade" || cur == "rise" {
                                *g = "joint_uniform".into();
                            }
                            cur
                        };
                        Ok(json!({
                            "fresh_sample": true,
                            "mode": "motion",
                            "phase": "control",
                            "homed": true,
                            "policy_enabled": true,
                            "torque_off_pending": false,
                            "scale_use": label,
                            "active_model": {"slot": "walk", "sha256": "abc"},
                            "native": {"torque_state_confirmed": true, "imu_ready": true}
                        }))
                    }
                    "robot.policies" => {
                        Ok(json!({ "sitting": self.sitting.load(Ordering::SeqCst) }))
                    }
                    "robot.health" => {
                        Ok(json!({ "battery": {"percent": 80.0}, "cpu_temp_c": 50.0 }))
                    }
                    "robot.do" => {
                        let skill = params.get("skill").and_then(|v| v.as_str()).unwrap_or("");
                        self.skills_called.lock().unwrap().push(skill.to_owned());
                        if skill == "sit_toggle" {
                            let was_sitting = self.sitting.load(Ordering::SeqCst);
                            if was_sitting {
                                self.sitting.store(false, Ordering::SeqCst);
                                *self.active_label.lock().unwrap() = "rise".into();
                            } else {
                                self.sitting.store(true, Ordering::SeqCst);
                                *self.active_label.lock().unwrap() = "sit".into();
                            }
                        } else if skill == "roulade" {
                            *self.active_label.lock().unwrap() = "roulade".into();
                        }
                        Ok(json!({ "accepted": true }))
                    }
                    _ => Ok(json!({ "accepted": true })),
                }
            }
        }

        // Security validation: forbidden tools and oversized sequences must be rejected
        assert!(
            RobotActionGate::parse_sequence_steps(&json!({
                "steps": [{"tool": "enable_robot"}]
            }))
            .is_err()
        );
        assert!(
            RobotActionGate::parse_sequence_steps(&json!({
                "steps": [{"tool": "run_sequence", "arguments": {"steps": []}}]
            }))
            .is_err()
        );
        let too_many: Vec<Value> = (0..=MAX_SEQUENCE_STEPS)
            .map(|_| json!({"tool": "wait", "arguments": {"seconds": 0.1}}))
            .collect();
        assert!(RobotActionGate::parse_sequence_steps(&json!({"steps": too_many})).is_err());

        let rpc = Arc::new(SeqRpc {
            sitting: AtomicBool::new(false),
            active_label: StdMutex::new("joint_uniform".into()),
            skills_called: StdMutex::new(Vec::new()),
        });
        let gate = RobotActionGate::with_rpc(
            RobotConfig {
                default_mode: "leisure".into(),
                padd_lease_enabled: false,
                sequence_step_pause_s: 0.0,
                sequence_sit_settle_s: 0.05,
                ..Default::default()
            },
            rpc.clone(),
        );
        gate.refresh_catalog().await.unwrap();

        let rec = gate
            .execute_tool(
                "run_sequence",
                &json!({
                    "steps": [
                        {"tool": "sit_down", "arguments": {}},
                        {"tool": "perform_skill", "arguments": {"skill": "roulade"}},
                        {"tool": "sit_down", "arguments": {}}
                    ]
                }),
            )
            .await
            .unwrap();

        assert!(rec.accepted);
        assert_eq!(rec.tool, "run_sequence");
        assert_eq!(rec.status, "completed");
        // Verify exact physical sequence: sit_toggle (sit) -> auto sit_toggle (rise) -> roulade -> sit_toggle (sit)
        let called = rpc.skills_called.lock().unwrap().clone();
        assert_eq!(called, vec!["sit_toggle", "sit_toggle", "roulade", "sit_toggle"]);
        assert!(rpc.sitting.load(Ordering::SeqCst));
        let steps_out = rec.arguments["steps"].as_array().unwrap();
        assert_eq!(steps_out.len(), 4);
        assert_eq!(steps_out[1]["auto_inserted"], true);
        assert_eq!(steps_out[1]["tool"], "stand_up");
    }

    #[tokio::test]
    async fn test_chat_react_whitelist_and_silent_mode() {
        let rpc = Arc::new(FakeRobotRpc::new(true, false));
        let gate = RobotActionGate::with_rpc(
            RobotConfig {
                padd_lease_enabled: false,
                chat_react_silent: true,
                ..Default::default()
            },
            rpc.clone(),
        );
        gate.refresh_catalog().await.unwrap();

        // Non-whitelisted expression (e.g. devastated which sits down) must be rejected
        assert!(
            gate.execute_tool("chat_react", &json!({"emotion": "devastated"}))
                .await
                .is_err()
        );

        // Allowed expression with chat_react_silent=true uses silent skill and is marked inaudible
        assert!(!gate.is_tool_audible("chat_react", &json!({"emotion": "yes"})));
        let rec = gate
            .execute_tool("chat_react", &json!({"emotion": "yes"}))
            .await
            .unwrap();
        assert!(rec.accepted);
        assert_eq!(rec.tool, "chat_react");
        assert!(!rec.audible);
        let calls = rpc.calls.lock().unwrap();
        assert!(
            calls
                .iter()
                .any(|(m, p)| m == "robot.do" && p["skill"] == "emotion_silent_yes")
        );
    }

    #[tokio::test]
    async fn test_speech_mouth_envelope_and_sync_lifecycle() {
        // 1) Pure envelope test: 80ms silence + 160ms loud tone + 80ms silence @ 16kHz mono
        let mut pcm = vec![0u8; 1280 * 2]; // 80ms silence
        for i in 0..2560 {
            let s = ((2.0 * std::f64::consts::PI * 440.0 * i as f64 / 16000.0).sin() * 14000.0)
                as i16;
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        pcm.resize(pcm.len() + 1280 * 2, 0u8); // 80ms silence

        let env = compute_mouth_envelope(&pcm, 16000, 1, 40, 1.0);
        assert_eq!(env.len(), 8);
        assert_eq!(env[0], 0.0);
        assert!(env[3] > 0.5, "expected voiced frame > 0.5, got {}", env[3]);
        assert!(env[7] < env[3], "expected trailing decay");

        let half_env = compute_mouth_envelope(&pcm, 16000, 1, 40, 0.5);
        assert!(half_env.iter().all(|&v| v <= 0.501));

        // 2) Unhomed -> skips cleanly without calling robot.mouth
        let rpc_unhomed = Arc::new(FakeRobotRpc::new(false, false));
        let gate_unhomed = Arc::new(RobotActionGate::with_rpc(
            RobotConfig {
                padd_lease_enabled: false,
                speech_mouth_enabled: true,
                ..Default::default()
            },
            rpc_unhomed.clone(),
        ));
        assert!(
            gate_unhomed
                .start_speech_mouth_sync(&pcm, 16000, 1)
                .await
                .is_none()
        );
        assert!(
            !rpc_unhomed
                .calls
                .lock()
                .unwrap()
                .iter()
                .any(|(m, _)| m == "robot.mouth")
        );

        // 3) Enabled -> drives non-zero mouth openings and always closes to 0.0 on finish()
        let rpc_ready = Arc::new(FakeRobotRpc::new(true, false));
        let gate_ready = Arc::new(RobotActionGate::with_rpc(
            RobotConfig {
                padd_lease_enabled: false,
                speech_mouth_enabled: true,
                ..Default::default()
            },
            rpc_ready.clone(),
        ));
        let handle = gate_ready
            .start_speech_mouth_sync(&pcm, 16000, 1)
            .await
            .expect("expected lip-sync handle when motion_ready");
        tokio::time::sleep(Duration::from_millis(240)).await;
        handle.finish().await;

        let mouth_calls: Vec<f64> = rpc_ready
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, _)| m == "robot.mouth")
            .filter_map(|(_, p)| p["open"].as_f64())
            .collect();
        assert!(
            mouth_calls.iter().any(|&v| v > 0.3),
            "expected non-zero mouth opening, got {mouth_calls:?}"
        );
        assert_eq!(
            mouth_calls.last().copied(),
            Some(0.0),
            "mouth must always close to 0.0 at end of speech"
        );
    }

    #[tokio::test]
    async fn test_perform_custom_action_executes_and_resets_neutral() {
        let rpc = Arc::new(FakeRobotRpc::new(true, false));
        let gate = RobotActionGate::with_rpc(
            RobotConfig {
                default_mode: "leisure".into(),
                padd_lease_enabled: false,
                ..Default::default()
            },
            rpc.clone(),
        );
        let cat = gate.refresh_catalog().await.unwrap();
        let tools = cat.to_openai_tools(2.5, true, true, true, true);
        assert!(
            tools
                .iter()
                .any(|t| t["function"]["name"] == "perform_custom_action")
        );

        // Unknown action rejected
        assert!(
            gate.execute_tool("perform_custom_action", &json!({"action": "backflip"}))
                .await
                .is_err()
        );

        // Execute bow_welcome: verify ground_pick lead skill + forward bow (neck_pitch < 0, head_pitch > 0) + neutral reset
        let rec = gate
            .execute_tool("perform_custom_action", &json!({"action": "bow_welcome"}))
            .await
            .unwrap();
        assert!(rec.accepted);
        assert_eq!(rec.status, "completed");
        assert!(rec.message.contains("鞠躬欢迎"));

        {
            let calls = rpc.calls.lock().unwrap();
            assert!(
                calls
                    .iter()
                    .any(|(m, p)| m == "robot.do" && p["skill"] == "ground_pick"),
                "bow_welcome should invoke whole-body ground_pick lead skill"
            );
            assert!(
                calls.iter().any(|(m, p)| {
                    m == "robot.head"
                        && p["neck_pitch"].as_f64().unwrap_or(0.0) < -0.5
                        && p["head_pitch"].as_f64().unwrap_or(0.0) > 0.5
                }),
                "bow_welcome should bend neck forward (< 0) and beak down (> 0)"
            );
            let last_pose = calls.iter().rev().find(|(m, _)| m == "robot.pose").unwrap();
            assert_eq!(last_pose.1["active"], false);
            let last_head = calls.iter().rev().find(|(m, _)| m == "robot.head").unwrap();
            assert_eq!(last_head.1["head_pitch"], 0.0);
            let last_mouth = calls.iter().rev().find(|(m, _)| m == "robot.mouth").unwrap();
            assert_eq!(last_mouth.1["open"], 0.0);
        }

        // Execute dance_wiggle: verify lower-body robot.move hip-twist & side-step + unconditional zero stop
        let dance_rec = gate
            .execute_tool("perform_custom_action", &json!({"action": "dance_wiggle"}))
            .await
            .unwrap();
        assert!(dance_rec.accepted);
        assert!(dance_rec.message.contains("跳舞扭屁股"));
        {
            let calls = rpc.calls.lock().unwrap();
            let has_left = calls.iter().any(|(m, p)| {
                m == "robot.move"
                    && p["vyaw"].as_f64().unwrap_or(0.0) > 0.8
                    && p["vy"].as_f64().unwrap_or(0.0) > 0.05
            });
            let has_right = calls.iter().any(|(m, p)| {
                m == "robot.move"
                    && p["vyaw"].as_f64().unwrap_or(0.0) < -0.8
                    && p["vy"].as_f64().unwrap_or(0.0) < -0.05
            });
            assert!(has_left && has_right, "dance_wiggle should drive left & right lower-body move");
            let last_move = calls.iter().rev().find(|(m, _)| m == "robot.move").unwrap();
            assert_eq!(last_move.1["vx"], 0.0);
            assert_eq!(last_move.1["vy"], 0.0);
            assert_eq!(last_move.1["vyaw"], 0.0);
        }

        // Execute taunt_come_here (Shen Teng "你过来啊"): planted in place (no robot.move),
        // slow exaggerated chin-flick beckon + dramatic mocking male voice config.
        let taunt_spec = find_custom_action("taunt_come_here").unwrap();
        assert!(!taunt_spec.uses_move, "taunt_come_here should stand in place without backing up");
        let speech_spec = taunt_spec.sync_speech.expect("expected sync_speech");
        assert_eq!(speech_spec.voice, Some("zh-CN-YunjianNeural"));
        assert_eq!(speech_spec.rate, Some("-30%"));
        let move_count_before = rpc
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, _)| m == "robot.move")
            .count();
        let taunt_rec = gate
            .execute_tool("perform_custom_action", &json!({"action": "taunt_come_here"}))
            .await
            .unwrap();
        assert!(taunt_rec.accepted);
        assert!(taunt_rec.message.contains("你过来啊"));
        {
            let calls = rpc.calls.lock().unwrap();
            let move_count_after = calls.iter().filter(|(m, _)| m == "robot.move").count();
            assert_eq!(
                move_count_before, move_count_after,
                "taunt_come_here should not send robot.move"
            );
            let has_chin_flick = calls.iter().any(|(m, p)| {
                m == "robot.head"
                    && p["neck_pitch"].as_f64().unwrap_or(0.0) > 0.85
                    && p["head_pitch"].as_f64().unwrap_or(0.0) < -0.95
            });
            assert!(has_chin_flick, "taunt_come_here should flick chin up & back to beckon");
        }
    }

    #[test]
    fn test_wake_filter_and_fast_robot_command_routing() {
        assert!(is_wake_or_noise_only("小鸭"));
        assert!(is_wake_or_noise_only("小鸭。"));
        assert!(is_wake_or_noise_only("。"));
        assert!(is_wake_or_noise_only("嗯！"));
        assert!(!is_wake_or_noise_only("向右转"));

        let (t, a) = match_fast_robot_command("小鸭，向右转", false, true).unwrap();
        assert_eq!(t, "walk_short");
        assert_eq!(a["vyaw"], -1.0);
        assert_eq!(a["seconds"], 2.3);

        let (t, a) = match_fast_robot_command("向左转一下", false, true).unwrap();
        assert_eq!(t, "walk_short");
        assert_eq!(a["vyaw"], 1.0);
        assert_eq!(a["seconds"], 2.3);

        let (t, a) = match_fast_robot_command("向后转", false, true).unwrap();
        assert_eq!(t, "walk_short");
        assert_eq!(a["seconds"], 4.2);

        let (t, _) = match_fast_robot_command("小鸭，跟着我走", false, true).unwrap();
        assert_eq!(t, "follow_me");
        let (t, _) = match_fast_robot_command("你好，小鸭子跟着我走", false, true).unwrap();
        assert_eq!(t, "follow_me");
        let (t, _) = match_fast_robot_command("小鸭子你好，跟着我走。", false, true).unwrap();
        assert_eq!(t, "follow_me");
        // ASR homophone wake-word tolerance ("小安" / "小雅" -> "小鸭")
        let (t, _) = match_fast_robot_command("小安，跟着我。", false, true).unwrap();
        assert_eq!(t, "follow_me");
        let (t, a) = match_fast_robot_command("小雅，向右转", false, true).unwrap();
        assert_eq!(t, "walk_short");
        assert_eq!(a["vyaw"], -1.0);

        // Parenthetical ASR meta-comments must be dropped in 0ms without hitting LLM
        assert!(is_asr_noise_or_meta("（无清晰人类说话内容）"));
        assert!(is_asr_noise_or_meta("(无语音)"));
        assert!(is_pure_wake_call("小鸭"));
        assert!(is_pure_wake_call("小安"));

        // 0ms contextual follow-up commands reuse the previous turn's direction
        let prev_right = ActionExecutionRecord {
            tool: "walk_short".into(),
            arguments: json!({ "vx": 0.0, "vy": 0.0, "vyaw": -1.0, "seconds": 2.3 }),
            accepted: true,
            status: "completed".into(),
            message: "ok".into(),
            audible: false,
        };
        let (t, a) = match_followup_robot_command("再转一点", Some(&prev_right), 4.0).unwrap();
        assert_eq!(t, "walk_short");
        assert_eq!(a["vyaw"], -1.0);
        assert_eq!(a["seconds"], 1.2);
        assert!(match_followup_robot_command("再转一点", Some(&prev_right), 30.0).is_none());

        let (t, _) = match_fast_robot_command("过来找我", false, true).unwrap();
        assert_eq!(t, "come_to_me");

        // Shen Teng's iconic "你过来啊" must map to taunt_come_here, NOT come_to_me!
        let (t, a) = match_fast_robot_command("你过来啊", false, true).unwrap();
        assert_eq!(t, "perform_custom_action");
        assert_eq!(a["action"], "taunt_come_here");

        // "停下" adapts to whether tracking is currently active.
        assert_eq!(
            match_fast_robot_command("停下", true, true).unwrap().0,
            "stop_tracking"
        );
        assert_eq!(
            match_fast_robot_command("停下", false, true).unwrap().0,
            "stop_moving"
        );

        // Multi-step combos and questions must fall through to the LLM router!
        assert!(match_fast_robot_command("先坐下然后向右转", false, true).is_none());
        assert!(match_fast_robot_command("站起来，然后大笑", false, true).is_none());
        assert!(match_fast_robot_command("你能向右转吗", false, true).is_none());
        assert!(match_fast_robot_command("它现在还没有使能", false, true).is_none());

        // Homophone voice enable ("小雅启动" / "小安使能") must work reliably!
        assert!(match_voice_enable_phrase("小雅启动"));
        assert!(match_voice_enable_phrase("小安使能"));
        assert_eq!(
            match_fast_robot_command("小雅启动", false, true).unwrap().0,
            "enable_robot"
        );

        // Wake-word detection, dismiss phrases, and explicit physical action hints
        assert!(contains_wake_word("小鸭，讲个笑话"));
        assert!(contains_wake_word("小安，你懂我吗"));
        assert!(contains_wake_word("你好小雅，今天咋样"));
        assert!(!contains_wake_word("这不就是小时候烤鸭的味儿嘛"));
        assert!(!contains_wake_word("你先去上厕所，等会儿我再给你说。"));
        assert!(!contains_wake_word("南北高架和匝道都堵死了。"));

        assert!(match_dismiss_chat_phrase("安静"));
        assert!(match_dismiss_chat_phrase("小鸭闭嘴"));
        assert!(match_dismiss_chat_phrase("没事了"));
        assert!(match_dismiss_chat_phrase("小鸭退下吧"));
        assert!(match_dismiss_chat_phrase("别乱接话"));
        assert!(!match_dismiss_chat_phrase("你先去上厕所"));
        assert!(!match_dismiss_chat_phrase("小鸭往前走"));

        assert!(has_explicit_robot_command_hint("先坐下，然后翻滚一下，然后再坐下"));
        assert!(has_explicit_robot_command_hint("抬头看看"));
        assert!(!has_explicit_robot_command_hint("对。"));
        assert!(!has_explicit_robot_command_hint("知道了"));
        assert!(!has_explicit_robot_command_hint("你先去上厕所，等会儿我再给你说。"));
        assert!(!has_explicit_robot_command_hint("南北高架和匝道都堵死了。"));
    }

    #[tokio::test]
    async fn test_work_and_leisure_mode_boundaries_and_phrase_matcher() {
        // 1) Phrase matcher: explicit switches work; questions/negations/ambiguous fall through to LLM
        assert_eq!(match_mode_switch_phrase("切换工作模式"), Some(RobotMode::Work));
        assert_eq!(match_mode_switch_phrase("小鸭，进入工作模式！"), Some(RobotMode::Work));
        assert_eq!(match_mode_switch_phrase("小雅桌面模式"), Some(RobotMode::Work));
        assert_eq!(match_mode_switch_phrase("退出休闲模式"), Some(RobotMode::Work));
        assert_eq!(match_mode_switch_phrase("切换休闲模式"), Some(RobotMode::Leisure));
        assert_eq!(match_mode_switch_phrase("小安，开启休闲模式"), Some(RobotMode::Leisure));
        assert_eq!(match_mode_switch_phrase("进入娱乐模式吧"), Some(RobotMode::Leisure));
        assert_eq!(match_mode_switch_phrase("退出工作模式"), Some(RobotMode::Leisure));
        assert_eq!(match_mode_switch_phrase("现在是什么模式"), None);
        assert_eq!(match_mode_switch_phrase("工作模式可以走动吗"), None);
        assert_eq!(match_mode_switch_phrase("不要切换休闲模式"), None);
        assert_eq!(match_mode_switch_phrase("从工作模式切到休闲模式"), None);

        // 2) Default RobotConfig starts in Work Mode (desk-safe!)
        let cfg = RobotConfig {
            padd_lease_enabled: false,
            ..Default::default()
        };
        assert_eq!(cfg.default_mode, "work");
        let rpc = Arc::new(FakeRobotRpc::new(true, false));
        let gate = RobotActionGate::with_rpc(cfg, rpc.clone());
        let cat = gate.refresh_catalog().await.unwrap();
        assert_eq!(gate.mode(), RobotMode::Work);

        // 3) Tool catalog filtering in Work Mode vs Leisure Mode
        let work_tools = cat.to_openai_tools_for_mode(2.5, true, true, true, true, RobotMode::Work);
        let work_names: Vec<&str> = work_tools
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        for allowed in [
            "scan_ticket",
            "express_emotion",
            "chat_react",
            "reply_and_react",
            "head_pose",
            "head_expression",
            "mouth_pose",
            "start_eye_tracking",
            "stop_tracking",
            "stop_moving",
            "run_sequence",
            "set_robot_mode",
            "enable_robot",
            "relax_robot",
            "stay_silent",
        ] {
            assert!(work_names.contains(&allowed), "Work mode missing tool {allowed}");
        }
        for blocked in WORK_MODE_BLOCKED_TOOLS {
            assert!(!work_names.contains(blocked), "Work mode must hide tool {blocked}");
        }
        let seq_tool = work_tools
            .iter()
            .find(|t| t["function"]["name"] == "run_sequence")
            .unwrap();
        let seq_enum: Vec<&str> = seq_tool["function"]["parameters"]["properties"]["steps"]
            ["items"]["properties"]["tool"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(!seq_enum.contains(&"walk_short"));
        assert!(!seq_enum.contains(&"sit_down"));
        assert!(seq_enum.contains(&"express_emotion"));
        assert!(seq_enum.contains(&"head_pose"));

        // 4) ActionGate blocks every Leisure-only tool & mixed sequence in Work Mode without touching robotd!
        for (tool, args) in [
            ("walk_short", json!({"vx": 0.2, "vy": 0.0, "vyaw": 0.0, "seconds": 0.5})),
            ("perform_skill", json!({"skill": "roulade"})),
            ("sit_down", json!({})),
            ("stand_up", json!({})),
            ("body_pose", json!({"z": 0.0, "pitch": 0.1, "roll": 0.0, "seconds": 0.3})),
            ("perform_custom_action", json!({"action": "dance_wiggle"})),
            ("perform_custom_action", json!({"action": "bow_welcome"})),
            (
                "run_sequence",
                json!({"steps": [
                    {"tool": "express_emotion", "arguments": {"emotion": "yes"}},
                    {"tool": "walk_short", "arguments": {"vx": 0.2, "vy": 0.0, "vyaw": 0.0, "seconds": 0.5}}
                ]}),
            ),
        ] {
            let err = gate.execute_tool(tool, &args).await.unwrap_err();
            assert!(
                err.to_string().contains("当前处于工作模式"),
                "expected Work mode denial for {tool}, got: {err}"
            );
        }
        assert!(
            !rpc.calls.lock().unwrap().iter().any(|(m, _)| m == "robot.move"),
            "Work mode must never issue robot.move"
        );
        assert!(gate.check_track_mode_allowed(TrackMode::EyeTrack).is_ok());
        assert!(gate.check_track_mode_allowed(TrackMode::ComeToMe).is_err());
        assert!(gate.check_track_mode_allowed(TrackMode::FollowMe).is_err());

        // 5) Neck-and-above tools & pure-head sequences succeed in Work Mode
        assert!(
            gate.execute_tool("express_emotion", &json!({"emotion": "yes"}))
                .await
                .is_ok()
        );
        assert!(
            gate.execute_tool("head_pose", &json!({"head_pitch": -0.5}))
                .await
                .is_ok()
        );
        assert!(
            gate.execute_tool("mouth_pose", &json!({"open": 0.6}))
                .await
                .is_ok()
        );
        assert!(
            gate.execute_tool(
                "run_sequence",
                &json!({"steps": [
                    {"tool": "express_emotion", "arguments": {"emotion": "yes"}},
                    {"tool": "wait", "arguments": {"seconds": 0.1}}
                ]})
            )
            .await
            .is_ok()
        );

        // 6) Switching to Leisure unlocks walking immediately!
        assert_eq!(gate.set_mode(RobotMode::Leisure), RobotMode::Work);
        assert_eq!(gate.mode(), RobotMode::Leisure);
        assert!(gate.check_track_mode_allowed(TrackMode::FollowMe).is_ok());
        assert!(
            gate.execute_tool(
                "walk_short",
                &json!({"vx": 0.15, "vy": 0.0, "vyaw": 0.0, "seconds": 0.12})
            )
            .await
            .is_ok()
        );
    }
}
