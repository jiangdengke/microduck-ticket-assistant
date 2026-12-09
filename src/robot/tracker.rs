//! Closed-loop visual servoing controller for Microduck:
//! - `TrackMode::EyeTrack`: pure 4-axis head gaze locking onto the nearest person's face + close-up
//!   ToF shy reaction (feet stay planted; safe on desk or floor).
//! - `TrackMode::ComeToMe`: search for face -> lock head gaze -> steer & walk toward person ->
//!   dual safety brake via VL53L5CX 8×8 laser ToF (`<= 420 mm`) + visual face-height backup (`>= 0.38`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::json;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::hardware::{CameraProvider, TofProvider};
use crate::vision::{FaceDetection, FaceDetector, YuNetFaceDetector, select_primary_face};

use super::{RobotActionGate, RobotError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackMode {
    EyeTrack,
    ComeToMe,
}

impl TrackMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::EyeTrack => "眼神追踪",
            Self::ComeToMe => "过来找我",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "eye" | "eye_track" | "eyetrack" | "gaze" | "look" => Some(Self::EyeTrack),
            "come" | "come_to_me" | "cometome" | "approach" | "follow" => Some(Self::ComeToMe),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackOutcome {
    Arrived,
    NotFound,
    Interrupted,
    Timeout,
    LeaseRevoked,
    Failed(String),
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct TrackerStatus {
    pub active: bool,
    pub mode: Option<TrackMode>,
    pub phase: String,
    pub fps: f64,
    pub frames_processed: u64,
    pub face: Option<FaceDetection>,
    pub tof_front_mm: Option<f64>,
    pub tof_upper_mm: Option<f64>,
    pub head_yaw: f64,
    pub head_pitch: f64,
    pub head_roll: f64,
    pub cmd_vx: f64,
    pub cmd_vyaw: f64,
    pub elapsed_s: f64,
    pub stop_reason: String,
}

/// Callback invoked asynchronously when a tracking session ends (e.g. to speak "我过来啦！" on arrival).
pub type OnTrackComplete = Arc<dyn Fn(TrackMode, TrackOutcome) + Send + Sync>;

type DetectorFactory = Arc<dyn Fn(f32) -> Result<Box<dyn FaceDetector>, String> + Send + Sync>;

pub struct VisualTracker {
    gate: Arc<RobotActionGate>,
    camera: Arc<dyn CameraProvider>,
    tof: Arc<dyn TofProvider>,
    detector_factory: DetectorFactory,
    status: Arc<RwLock<TrackerStatus>>,
    cancel_flag: Arc<AtomicBool>,
    active_flag: Arc<AtomicBool>,
    task: Mutex<Option<JoinHandle<()>>>,
}

impl VisualTracker {
    pub fn new(
        gate: Arc<RobotActionGate>,
        camera: Arc<dyn CameraProvider>,
        tof: Arc<dyn TofProvider>,
    ) -> Arc<Self> {
        let factory: DetectorFactory = Arc::new(|threshold| {
            YuNetFaceDetector::load(threshold, 0.35).map(|d| Box::new(d) as Box<dyn FaceDetector>)
        });
        Self::with_detector_factory(gate, camera, tof, factory)
    }

    pub fn with_detector_factory(
        gate: Arc<RobotActionGate>,
        camera: Arc<dyn CameraProvider>,
        tof: Arc<dyn TofProvider>,
        detector_factory: DetectorFactory,
    ) -> Arc<Self> {
        Arc::new(Self {
            gate,
            camera,
            tof,
            detector_factory,
            status: Arc::new(RwLock::new(TrackerStatus {
                phase: "idle".into(),
                ..Default::default()
            })),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            active_flag: Arc::new(AtomicBool::new(false)),
            task: Mutex::new(None),
        })
    }

    pub fn is_active(&self) -> bool {
        self.active_flag.load(Ordering::SeqCst)
    }

    pub fn status(&self) -> TrackerStatus {
        let mut st = self.status.read().map(|g| g.clone()).unwrap_or_default();
        if let Some(snap) = self.tof.latest() {
            st.tof_front_mm = snap.front_distance_mm();
            st.tof_upper_mm = snap.upper_center_distance_mm();
        }
        st
    }

    /// Immediately signal the active tracker to stop, and wait up to 2.5s for clean hardware reset.
    pub async fn stop(&self, reason: &str) -> bool {
        let was_active = self.active_flag.load(Ordering::SeqCst);
        self.cancel_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.task.lock().await.take() {
            let _ = tokio::time::timeout(Duration::from_millis(2500), handle).await;
        }
        if was_active {
            info!("视觉追踪已停止: {reason}");
            if let Ok(mut w) = self.status.write() {
                w.active = false;
                w.phase = "idle".into();
                w.stop_reason = reason.to_owned();
                w.cmd_vx = 0.0;
                w.cmd_vyaw = 0.0;
            }
        }
        was_active
    }

    /// Start `EyeTrack` or `ComeToMe` in a background task. If another tracking session is active,
    /// stops it cleanly first so camera & `padd` leases hand over smoothly.
    pub async fn start(
        self: &Arc<Self>,
        mode: TrackMode,
        on_complete: Option<OnTrackComplete>,
    ) -> Result<TrackerStatus, RobotError> {
        self.stop("切换到新追踪模式").await;

        // Pre-flight readiness check before spawning so callers get immediate denial feedback!
        let _state = self.gate.require_ready().await?;
        if self.gate.catalog().is_empty() {
            let _ = self.gate.refresh_catalog().await;
        }

        // Load YuNet detector synchronously in blocking pool so model errors surface immediately.
        let threshold = self.gate.config().track_face_threshold;
        let factory = Arc::clone(&self.detector_factory);
        let detector = tokio::task::spawn_blocking(move || factory(threshold))
            .await
            .map_err(|e| RobotError::Denied(format!("人脸检测器加载任务失败: {e}")))?
            .map_err(|e| RobotError::Denied(format!("本地人脸检测器未就绪：{e}")))?;

        self.cancel_flag.store(false, Ordering::SeqCst);
        self.active_flag.store(true, Ordering::SeqCst);
        {
            let mut w = self.status.write().unwrap();
            *w = TrackerStatus {
                active: true,
                mode: Some(mode),
                phase: "starting".into(),
                ..Default::default()
            };
        }

        let tracker = Arc::clone(self);
        let handle = tokio::spawn(async move {
            let outcome = tracker.run_loop(mode, detector).await;
            tracker.active_flag.store(false, Ordering::SeqCst);
            if let Some(cb) = on_complete {
                cb(mode, outcome);
            }
        });
        *self.task.lock().await = Some(handle);
        Ok(self.status())
    }

    async fn run_loop(&self, mode: TrackMode, detector: Box<dyn FaceDetector>) -> TrackOutcome {
        let Ok(_action_guard) = self.gate.action_lock().try_lock() else {
            self.finish_status("idle", "已有动作正在执行中");
            return TrackOutcome::Failed("已有动作正在执行中".into());
        };
        self.gate.clear_cancel();

        let mut lease = match self.gate.acquire_lease_if_enabled().await {
            Ok(l) => l,
            Err(e) => {
                self.finish_status("idle", &e.to_string());
                return TrackOutcome::Failed(e.to_string());
            }
        };

        // For ComeToMe, auto-stand first if currently seated.
        if mode == TrackMode::ComeToMe
            && let Err(e) = self.gate.ensure_standing_if_seated(&lease).await
        {
            if let Some(l) = lease.as_mut() {
                l.release().await;
            }
            self.finish_status("idle", &e.to_string());
            return TrackOutcome::Failed(e.to_string());
        }

        let mut frame_source = match self.camera.acquire_raw_stream().await {
            Ok(s) => s,
            Err(e) => {
                if let Some(l) = lease.as_mut() {
                    l.release().await;
                }
                let msg = format!("唤醒摄像头失败：{e}");
                warn!("{msg}");
                self.finish_status("idle", &msg);
                return TrackOutcome::Failed(msg);
            }
        };

        let cfg = self.gate.config().clone();
        let max_dur = Duration::from_secs_f64(match mode {
            TrackMode::EyeTrack => cfg.eye_track_max_s.max(5.0),
            TrackMode::ComeToMe => cfg.come_to_me_max_s.max(3.0),
        });
        let started = Instant::now();
        let mut head_yaw = 0.0_f64;
        let mut head_pitch = if mode == TrackMode::ComeToMe { -0.35 } else { -0.20 };
        let mut head_roll = 0.0_f64;
        let mut smoothed_face: Option<(f32, f32)> = None;
        let mut last_seen_at: Option<Instant> = None;
        let mut lost_since = Instant::now();
        let mut close_brake_streak: u8 = 0;
        let mut visual_brake_streak: u8 = 0;
        let mut shy_near_since: Option<Instant> = None;
        let mut shy_until: Option<Instant> = None;
        let mut last_shy_at: Option<Instant> = None;
        let mut frames_processed: u64 = 0;
        let mut fps_ema = 0.0_f64;

        // Share detector cleanly with `spawn_blocking` across ticks.
        let detector_arc = Arc::new(std::sync::Mutex::new(detector));

        info!(
            "开始视觉追踪模式: {} (上限 {:.0}s, ToF 刹车 <= {:.0}mm)",
            mode.label(),
            max_dur.as_secs_f64(),
            cfg.come_stop_tof_mm
        );

        let mut outcome = TrackOutcome::Timeout;
        let mut stop_reason = "达到最长运行时间自动停止".to_owned();

        // Send initial attentive head pose.
        let _ = self
            .send_head(head_yaw, head_pitch, head_roll)
            .await;

        while started.elapsed() < max_dur {
            let tick_start = Instant::now();
            if self.cancel_flag.load(Ordering::SeqCst) || self.gate.is_cancelled() {
                outcome = TrackOutcome::Interrupted;
                stop_reason = "已被语音或手动指令停止".into();
                break;
            }
            if let Some(l) = &lease
                && let Err(e) = l.ensure_current()
            {
                outcome = TrackOutcome::LeaseRevoked;
                stop_reason = e.to_string();
                break;
            }

            let raw = match frame_source.next_uyvy().await {
                Ok(f) => f,
                Err(e) => {
                    debug!("读取原始帧失败（重试）: {e}");
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    continue;
                }
            };

            let det_handle = Arc::clone(&detector_arc);
            let faces_res = tokio::task::spawn_blocking(move || {
                let mut guard = det_handle.lock().unwrap();
                guard.detect_uyvy(&raw)
            })
            .await;
            let faces = match faces_res {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => {
                    outcome = TrackOutcome::Failed(e.clone());
                    stop_reason = e;
                    break;
                }
                Err(e) => {
                    let msg = format!("人脸推理线程异常: {e}");
                    outcome = TrackOutcome::Failed(msg.clone());
                    stop_reason = msg;
                    break;
                }
            };

            frames_processed += 1;
            let primary = select_primary_face(&faces, smoothed_face);
            let tof_snap = self.tof.latest();
            let tof_front_mm = tof_snap.as_ref().and_then(|s| s.front_distance_mm());
            let tof_upper_mm = tof_snap.as_ref().and_then(|s| s.upper_center_distance_mm());

            let mut cmd_vx = 0.0_f64;
            let mut cmd_vyaw = 0.0_f64;
            let phase: &str;

            if let Some(face) = primary {
                last_seen_at = Some(Instant::now());
                let (scx, scy) = match smoothed_face {
                    Some((px, py)) => (0.55 * face.cx + 0.45 * px, 0.55 * face.cy + 0.45 * py),
                    None => (face.cx, face.cy),
                };
                smoothed_face = Some((scx, scy));
                let ex = scx as f64 - 0.5;
                let ey = scy as f64 - 0.5;

                match mode {
                    TrackMode::EyeTrack => {
                        // Close-up ToF shy easter egg (< 220mm for >= 0.5s, 5s cooldown).
                        let now = Instant::now();
                        let in_shy = shy_until.is_some_and(|u| now < u);
                        if !in_shy {
                            let cooldown_ok = last_shy_at
                                .map(|t| t.elapsed() >= Duration::from_secs(5))
                                .unwrap_or(true);
                            if cooldown_ok
                                && tof_upper_mm.is_some_and(|d| d <= cfg.eye_close_shy_mm)
                            {
                                let since = *shy_near_since.get_or_insert(now);
                                if since.elapsed() >= Duration::from_millis(500) {
                                    shy_until = Some(now + Duration::from_millis(1400));
                                    last_shy_at = Some(now);
                                    shy_near_since = None;
                                    info!(
                                        "眼神追踪触发近距害羞彩蛋 (ToF {:.0}mm)",
                                        tof_upper_mm.unwrap_or(0.0)
                                    );
                                }
                            } else {
                                shy_near_since = None;
                            }
                        }

                        if shy_until.is_some_and(|u| Instant::now() < u) {
                            phase = "shy_reaction";
                            let _ = self
                                .gate
                                .rpc()
                                .call(
                                    "robot.head",
                                    json!({
                                        "neck_pitch": -0.55,
                                        "head_pitch": 0.65,
                                        "head_yaw": 0.55,
                                        "head_roll": -0.30,
                                    }),
                                )
                                .await;
                        } else {
                            phase = "tracking";
                            let (ny, np, nr) = step_head_servo(head_yaw, head_pitch, ex, ey);
                            head_yaw = ny;
                            head_pitch = np;
                            head_roll = nr;
                            let _ = self.send_head(head_yaw, head_pitch, head_roll).await;
                        }
                    }
                    TrackMode::ComeToMe => {
                        // 1) Check dual safety brake BEFORE commanding forward velocity!
                        if tof_front_mm.is_some_and(|d| d <= cfg.come_stop_tof_mm) {
                            close_brake_streak = close_brake_streak.saturating_add(1);
                        } else {
                            close_brake_streak = 0;
                        }
                        if face.h >= cfg.come_stop_face_h {
                            visual_brake_streak = visual_brake_streak.saturating_add(1);
                        } else {
                            visual_brake_streak = 0;
                        }

                        let emergency_tof = tof_front_mm.is_some_and(|d| d <= 310.0);
                        if emergency_tof || close_brake_streak >= 2 || visual_brake_streak >= 2 {
                            let _ = self.send_move(0.0, 0.0).await;
                            // Look up warmly at the user on arrival!
                            let _ = self.send_head(0.0, -0.40, -0.18).await;
                            tokio::time::sleep(Duration::from_millis(250)).await;
                            outcome = TrackOutcome::Arrived;
                            stop_reason = format!(
                                "已安全走到你身边 (ToF={}mm, face_h={:.2})",
                                tof_front_mm
                                    .map(|d| format!("{d:.0}"))
                                    .unwrap_or_else(|| "-".into()),
                                face.h
                            );
                            info!("{stop_reason}");
                            break;
                        }

                        phase = "approaching";
                        let (ny, np, nr) = step_head_servo(head_yaw, head_pitch, ex, ey);
                        head_yaw = ny;
                        head_pitch = np;
                        head_roll = nr;

                        // Body heading error = current head yaw + residual horizontal image offset.
                        let total_yaw = head_yaw - 0.55 * ex;
                        if total_yaw.abs() > 0.35 {
                            // Turn in place toward user while gently centering head.
                            cmd_vx = 0.0;
                            cmd_vyaw = (1.30 * total_yaw).clamp(-1.10, 1.10);
                            head_yaw *= 0.88;
                        } else {
                            let slow_zone = tof_front_mm.is_some_and(|d| d <= cfg.come_slow_tof_mm)
                                || face.h >= (cfg.come_stop_face_h * 0.74);
                            cmd_vx = if slow_zone { 0.11 } else { 0.18 };
                            cmd_vyaw = (1.05 * total_yaw).clamp(-0.70, 0.70);
                        }
                        let _ = self.send_head(head_yaw, head_pitch, head_roll).await;
                        let _ = self.send_move(cmd_vx, cmd_vyaw).await;
                    }
                }
            } else {
                // No face in current frame.
                close_brake_streak = 0;
                visual_brake_streak = 0;
                let since_last_seen = last_seen_at
                    .map(|t| t.elapsed())
                    .unwrap_or_else(|| lost_since.elapsed());

                match mode {
                    TrackMode::EyeTrack => {
                        phase = "searching";
                        // Gently drift back toward attentive center after 2.0s without a face.
                        if since_last_seen >= Duration::from_secs(2) {
                            smoothed_face = None;
                            head_yaw *= 0.88;
                            head_pitch = head_pitch * 0.88 + (-0.20) * 0.12;
                            head_roll *= 0.85;
                            let _ = self.send_head(head_yaw, head_pitch, head_roll).await;
                        }
                    }
                    TrackMode::ComeToMe => {
                        if last_seen_at.is_some() && since_last_seen < Duration::from_millis(1100) {
                            // Brief occlusion grace period: stop walking & hold gaze steady.
                            phase = "hold_lost";
                            cmd_vx = 0.0;
                            cmd_vyaw = 0.0;
                            let _ = self.send_move(0.0, 0.0).await;
                        } else {
                            if last_seen_at.is_some() {
                                last_seen_at = None;
                                smoothed_face = None;
                                lost_since = Instant::now();
                            }
                            phase = "searching";
                            let search_s = lost_since.elapsed().as_secs_f64();
                            if search_s < 2.8 {
                                // First sweep head left-right before spinning the body.
                                cmd_vx = 0.0;
                                cmd_vyaw = 0.0;
                                head_yaw = (search_s * 2.25).sin() * 1.05;
                                head_pitch = -0.35;
                                head_roll = 0.0;
                            } else if search_s < 9.5 {
                                // Slowly rotate in place (~1 full turn) scanning for the user.
                                cmd_vx = 0.0;
                                cmd_vyaw = 0.80;
                                head_yaw = 0.0;
                                head_pitch = -0.35;
                                head_roll = 0.0;
                            } else {
                                outcome = TrackOutcome::NotFound;
                                stop_reason = "转了一圈未在视野中发现人脸".into();
                                info!("ComeToMe 结束：{stop_reason}");
                                break;
                            }
                            let _ = self.send_head(head_yaw, head_pitch, head_roll).await;
                            let _ = self.send_move(cmd_vx, cmd_vyaw).await;
                        }
                    }
                }
            }

            let dt = tick_start.elapsed().as_secs_f64().max(1e-3);
            let inst_fps = 1.0 / dt;
            fps_ema = if fps_ema <= 0.1 {
                inst_fps
            } else {
                0.25 * inst_fps + 0.75 * fps_ema
            };
            if let Ok(mut w) = self.status.write() {
                w.active = true;
                w.mode = Some(mode);
                w.phase = phase.to_owned();
                w.fps = (fps_ema * 10.0).round() / 10.0;
                w.frames_processed = frames_processed;
                w.face = primary;
                w.tof_front_mm = tof_front_mm;
                w.tof_upper_mm = tof_upper_mm;
                w.head_yaw = (head_yaw * 100.0).round() / 100.0;
                w.head_pitch = (head_pitch * 100.0).round() / 100.0;
                w.head_roll = (head_roll * 100.0).round() / 100.0;
                w.cmd_vx = (cmd_vx * 100.0).round() / 100.0;
                w.cmd_vyaw = (cmd_vyaw * 100.0).round() / 100.0;
                w.elapsed_s = (started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
            }

            // Pace loop to ~10-12 Hz so CPU stays cool and servos track smoothly.
            let min_period = Duration::from_millis(85);
            if let Some(rem) = min_period.checked_sub(tick_start.elapsed()) {
                tokio::time::sleep(rem).await;
            }
        }

        // Unconditional hardware cleanup: stop walking, recenter head, sleep camera, release lease!
        if mode == TrackMode::ComeToMe {
            let _ = self.send_move(0.0, 0.0).await;
        }
        let _ = self
            .gate
            .rpc()
            .call(
                "robot.head",
                json!({ "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0 }),
            )
            .await;
        frame_source.close().await;
        if let Some(l) = lease.as_mut() {
            l.release().await;
        }

        self.finish_status(
            if outcome == TrackOutcome::Arrived {
                "arrived"
            } else {
                "idle"
            },
            &stop_reason,
        );
        outcome
    }

    async fn send_head(&self, yaw: f64, pitch: f64, roll: f64) -> Result<(), RobotError> {
        let neck_pitch = (-0.30 * pitch).clamp(-0.35, 0.35);
        self.gate
            .rpc()
            .call(
                "robot.head",
                json!({
                    "neck_pitch": neck_pitch,
                    "head_pitch": pitch.clamp(-0.95, 0.75),
                    "head_yaw": yaw.clamp(-1.35, 1.35),
                    "head_roll": roll.clamp(-0.30, 0.30),
                }),
            )
            .await?;
        Ok(())
    }

    async fn send_move(&self, vx: f64, vyaw: f64) -> Result<(), RobotError> {
        self.gate
            .rpc()
            .call(
                "robot.move",
                json!({
                    "vx": vx.clamp(-0.25, 0.25),
                    "vy": 0.0,
                    "vyaw": vyaw.clamp(-1.20, 1.20),
                }),
            )
            .await?;
        Ok(())
    }

    fn finish_status(&self, phase: &str, reason: &str) {
        if let Ok(mut w) = self.status.write() {
            w.active = false;
            w.phase = phase.to_owned();
            w.stop_reason = reason.to_owned();
            w.cmd_vx = 0.0;
            w.cmd_vyaw = 0.0;
        }
    }
}

/// Eye-in-hand proportional visual servo step with deadzone & clamped step speed.
/// - `ex < 0` (face on left) -> positive `Δhead_yaw` (look left)
/// - `ey < 0` (face above center) -> negative `Δhead_pitch` (look up)
pub fn step_head_servo(curr_yaw: f64, curr_pitch: f64, ex: f64, ey: f64) -> (f64, f64, f64) {
    let deadzone = 0.06;
    let ex_eff = if ex.abs() < deadzone { 0.0 } else { ex };
    let ey_eff = if ey.abs() < deadzone { 0.0 } else { ey };
    let delta_yaw = (-0.42 * ex_eff).clamp(-0.18, 0.18);
    let delta_pitch = (0.36 * ey_eff).clamp(-0.14, 0.14);
    let next_yaw = (curr_yaw + delta_yaw).clamp(-1.35, 1.35);
    let next_pitch = (curr_pitch + delta_pitch).clamp(-0.95, 0.70);
    let next_roll = (-0.20 * ex).clamp(-0.22, 0.22);
    (next_yaw, next_pitch, next_roll)
}

/// 0ms fast-path phrase match for interrupting an active tracking / come-to-me loop by voice.
pub fn match_stop_tracking_phrase(transcript: &str) -> bool {
    let cleaned = transcript
        .trim()
        .trim_end_matches(['。', '！', '!', '.', '，', ','])
        .trim();
    if cleaned.is_empty() || cleaned.chars().count() > 14 {
        return false;
    }
    const STOP_PHRASES: &[&str] = &[
        "停下",
        "停下来",
        "别动",
        "别动了",
        "站住",
        "别看了",
        "不要看了",
        "别盯着我",
        "别盯了",
        "退出追踪",
        "停止追踪",
        "关闭追踪",
        "关闭眼神追踪",
        "结束追踪",
        "不用过来了",
        "别过来了",
    ];
    STOP_PHRASES.iter().any(|p| cleaned.contains(p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RobotConfig;
    use crate::hardware::{CameraError, CameraFrame, RawFrameSource, RawUyvyFrame, TofFrame, TofSnapshot};
    use crate::robot::RobotRpc;
    use async_trait::async_trait;
    use serde_json::Value;
    use std::sync::Mutex as StdMutex;

    struct MockCamera;
    struct MockRawSource;

    #[async_trait]
    impl RawFrameSource for MockRawSource {
        async fn next_uyvy(&mut self) -> Result<RawUyvyFrame, CameraError> {
            Ok(RawUyvyFrame {
                width: 16,
                height: 16,
                rotate: 0,
                uyvy: vec![128; 16 * 16 * 2],
                captured_at_us: 1,
            })
        }
        async fn close(self: Box<Self>) {}
    }

    #[async_trait]
    impl CameraProvider for MockCamera {
        async fn start(&self) {}
        async fn stop(&self) {}
        fn capture_status(&self) -> Value {
            json!({"status": "active"})
        }
        fn latest_frame(&self) -> Option<CameraFrame> {
            None
        }
        async fn capture_png(&self) -> Result<CameraFrame, CameraError> {
            Err(CameraError::Failed("unused".into()))
        }
        async fn capture_burst(&self, _: Option<usize>, _: Option<f64>) -> Result<Vec<CameraFrame>, CameraError> {
            Err(CameraError::Failed("unused".into()))
        }
        async fn acquire_raw_stream(&self) -> Result<Box<dyn RawFrameSource>, CameraError> {
            Ok(Box::new(MockRawSource))
        }
    }

    struct MockTof {
        dist_mm: StdMutex<i16>,
    }

    impl TofProvider for MockTof {
        fn latest(&self) -> Option<TofSnapshot> {
            let d = *self.dist_mm.lock().unwrap();
            Some(TofSnapshot {
                frame: TofFrame {
                    seq: 1,
                    at_us: 1,
                    rows: 8,
                    cols: 8,
                    distance_mm: vec![d; 64],
                    status: vec![5; 64],
                },
                sensor: "VL53L5CX".into(),
                received_at: Instant::now(),
            })
        }
    }

    struct MockRpc {
        calls: StdMutex<Vec<(String, Value)>>,
    }

    #[async_trait]
    impl RobotRpc for MockRpc {
        async fn call(&self, method: &str, params: Value) -> Result<Value, RobotError> {
            self.calls.lock().unwrap().push((method.to_owned(), params));
            match method {
                "robot.busStatus" => Ok(json!({
                    "fresh_sample": true,
                    "mode": "motion",
                    "phase": "control",
                    "homed": true,
                    "policy_enabled": true,
                    "torque_off_pending": false,
                    "active_model": "joint_uniform",
                    "native": {"torque_state_confirmed": true, "imu_ready": true}
                })),
                "robot.policies" => Ok(json!({"sitting": false})),
                "robot.health" => Ok(json!({"battery": {"percent": 80.0}})),
                _ => Ok(json!({"accepted": true})),
            }
        }
    }

    struct ScriptedFaceDetector {
        step: usize,
        tof: Arc<MockTof>,
    }

    impl FaceDetector for ScriptedFaceDetector {
        fn detect_uyvy(&mut self, _: &RawUyvyFrame) -> Result<Vec<FaceDetection>, String> {
            self.step += 1;
            // After 3 frames of walking forward, simulate approaching within ToF stop range (390mm).
            if self.step >= 4 {
                *self.tof.dist_mm.lock().unwrap() = 390;
            }
            Ok(vec![FaceDetection {
                cx: 0.48,
                cy: 0.42,
                w: 0.16,
                h: 0.22,
                score: 0.92,
            }])
        }
    }

    #[test]
    fn test_head_servo_direction_and_stop_phrase_guard() {
        // Face on left (ex < 0) -> yaw increases (+); face above (ey < 0) -> pitch decreases (-)
        let (yaw, pitch, _) = step_head_servo(0.0, 0.0, -0.30, -0.25);
        assert!(yaw > 0.05, "expected positive yaw for left face, got {yaw}");
        assert!(pitch < -0.05, "expected negative pitch for upper face, got {pitch}");

        // Inside deadzone -> stays unchanged
        let (yaw0, pitch0, _) = step_head_servo(0.2, -0.1, 0.03, -0.04);
        assert_eq!(yaw0, 0.2);
        assert_eq!(pitch0, -0.1);

        assert!(match_stop_tracking_phrase("停下！"));
        assert!(match_stop_tracking_phrase("别看了"));
        assert!(match_stop_tracking_phrase("不用过来了"));
        assert!(!match_stop_tracking_phrase("小鸭过来找我"));
    }

    #[tokio::test]
    async fn test_come_to_me_walks_and_brakes_on_tof() {
        let rpc = Arc::new(MockRpc {
            calls: StdMutex::new(Vec::new()),
        });
        let gate = Arc::new(RobotActionGate::with_rpc(
            RobotConfig {
                padd_lease_enabled: false,
                come_to_me_max_s: 5.0,
                come_stop_tof_mm: 420.0,
                ..Default::default()
            },
            rpc.clone(),
        ));
        let tof = Arc::new(MockTof {
            dist_mm: StdMutex::new(1100),
        });
        let tof_for_det = Arc::clone(&tof);
        let done_outcome = Arc::new(StdMutex::new(None));
        let done_capture = Arc::clone(&done_outcome);

        let tracker = VisualTracker::with_detector_factory(
            gate,
            Arc::new(MockCamera),
            tof,
            Arc::new(move |_| {
                Ok(Box::new(ScriptedFaceDetector {
                    step: 0,
                    tof: Arc::clone(&tof_for_det),
                }))
            }),
        );

        tracker
            .start(
                TrackMode::ComeToMe,
                Some(Arc::new(move |_mode, outcome| {
                    *done_capture.lock().unwrap() = Some(outcome);
                })),
            )
            .await
            .unwrap();

        let deadline = Instant::now() + Duration::from_secs(3);
        while tracker.is_active() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
        assert!(!tracker.is_active());
        assert_eq!(
            done_outcome.lock().unwrap().clone(),
            Some(TrackOutcome::Arrived)
        );

        let calls = rpc.calls.lock().unwrap();
        assert!(
            calls
                .iter()
                .any(|(m, p)| m == "robot.move" && p["vx"].as_f64().unwrap_or(0.0) > 0.10),
            "expected forward walk before ToF brake"
        );
        let last_move = calls.iter().rev().find(|(m, _)| m == "robot.move").unwrap();
        assert_eq!(last_move.1["vx"], 0.0);
        assert_eq!(last_move.1["vyaw"], 0.0);
    }
}
