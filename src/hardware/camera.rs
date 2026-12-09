//! `mediad` local camera stream manager (WS wake lease + `media.sock` AE metering + upright PNG capture).
//! Never opens `/dev/video0` directly so official previews & auto-sleep remain intact.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::{Mutex, Notify};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;
use tracing::{debug, info, warn};

use crate::config::CameraConfig;

pub const MAX_IMAGE_BYTES: usize = 6 * 1024 * 1024;
const CAMERA_TARGET_Y: f64 = 90.0;
const CAMERA_AE_DEADBAND: f64 = 0.12;
const CAMERA_METER_INTERVAL: Duration = Duration::from_millis(450);

#[derive(Debug, Error)]
pub enum CameraError {
    #[error("{0}")]
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct CameraFrame {
    pub png_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub captured_at: f64,
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct RawUyvyFrame {
    pub width: u32,
    pub height: u32,
    pub rotate: u32,
    pub uyvy: Vec<u8>,
    pub captured_at_us: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct LetterboxMeta {
    pub input_size: usize,
    pub pad_x: f32,
    pub pad_y: f32,
    pub fitted_w: f32,
    pub fitted_h: f32,
    pub upright_w: usize,
    pub upright_h: usize,
}

/// Convert a raw `mediad` UYVY frame directly into an upright, letterboxed CHW BGR `f32` tensor
/// (`[1, 3, size, size]`, values `0.0..=255.0`) for YuNet ONNX inference in a single subsampling
/// pass — matching `mediad`'s `uyvy::Turn` rotation convention without decoding full-res RGB/PNG.
pub fn letterbox_bgr_from_uyvy(frame: &RawUyvyFrame, size: usize) -> (Vec<f32>, LetterboxMeta) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let rot = frame.rotate % 360;
    let (upright_w, upright_h) = match rot {
        90 | 270 => (h, w),
        _ => (w, h),
    };
    let scale = (size as f32 / upright_w.max(1) as f32).min(size as f32 / upright_h.max(1) as f32);
    let fitted_w = ((upright_w as f32 * scale).round() as usize).clamp(1, size);
    let fitted_h = ((upright_h as f32 * scale).round() as usize).clamp(1, size);
    let pad_x = (size - fitted_w) / 2;
    let pad_y = (size - fitted_h) / 2;
    let stride = w * 2;
    let plane = size * size;

    let mut chw = vec![114.0_f32; 3 * plane];
    if w >= 2 && h >= 1 && frame.uyvy.len() >= stride {
        for y in 0..fitted_h {
            let uy = (y * upright_h) / fitted_h;
            let dst_row = (y + pad_y) * size;
            for x in 0..fitted_w {
                let ux = (x * upright_w) / fitted_w;
                let (sx, sy) = match rot {
                    90 => (uy, h.saturating_sub(1).saturating_sub(ux)),
                    180 => (
                        w.saturating_sub(1).saturating_sub(ux),
                        h.saturating_sub(1).saturating_sub(uy),
                    ),
                    270 => (w.saturating_sub(1).saturating_sub(uy), ux),
                    _ => (ux, uy),
                };
                let row = sy * stride;
                if row + stride > frame.uyvy.len() {
                    continue;
                }
                let pair = row + (sx / 2) * 4;
                if pair + 3 >= frame.uyvy.len() {
                    continue;
                }
                let luma = frame.uyvy[pair + 1 + 2 * (sx & 1)] as i32 - 16;
                let u = frame.uyvy[pair] as i32 - 128;
                let v = frame.uyvy[pair + 2] as i32 - 128;

                // BT.601 limited-range YUV -> BGR (matching Microduck ISP & OpenCV YuNet BGR input).
                let r = ((298 * luma + 409 * v + 128) >> 8).clamp(0, 255) as f32;
                let g = ((298 * luma - 100 * u - 208 * v + 128) >> 8).clamp(0, 255) as f32;
                let b = ((298 * luma + 516 * u + 128) >> 8).clamp(0, 255) as f32;

                let idx = dst_row + x + pad_x;
                chw[idx] = b;
                chw[plane + idx] = g;
                chw[2 * plane + idx] = r;
            }
        }
    }

    (
        chw,
        LetterboxMeta {
            input_size: size,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
            fitted_w: fitted_w as f32,
            fitted_h: fitted_h as f32,
            upright_w,
            upright_h,
        },
    )
}

#[async_trait]
pub trait RawFrameSource: Send {
    async fn next_uyvy(&mut self) -> Result<RawUyvyFrame, CameraError>;
    async fn close(self: Box<Self>);
}

fn unix_now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn parse_png_size(data: &[u8]) -> Result<(u32, u32), CameraError> {
    if !(45..=MAX_IMAGE_BYTES).contains(&data.len()) {
        return Err(CameraError::Failed("摄像头图片大小无效".into()));
    }
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    const IHDR_HDR: &[u8; 8] = b"\x00\x00\x00\rIHDR";
    const IEND_TAIL: &[u8; 12] = b"\x00\x00\x00\x00IEND\xaeB`\x82";
    if &data[..8] != PNG_SIG || &data[8..16] != IHDR_HDR || &data[data.len() - 12..] != IEND_TAIL {
        return Err(CameraError::Failed("摄像头未返回完整 PNG 图片".into()));
    }
    let width = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
    let height = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
    if !(1..=8192).contains(&width) || !(1..=8192).contains(&height) {
        return Err(CameraError::Failed(format!(
            "摄像头图片分辨率无效: {width}x{height}"
        )));
    }
    Ok((width, height))
}

#[async_trait]
pub trait CameraProvider: Send + Sync {
    async fn start(&self);
    async fn stop(&self);
    fn capture_status(&self) -> Value;
    fn latest_frame(&self) -> Option<CameraFrame>;
    async fn capture_png(&self) -> Result<CameraFrame, CameraError>;
    async fn capture_burst(
        &self,
        count: Option<usize>,
        interval_s: Option<f64>,
    ) -> Result<Vec<CameraFrame>, CameraError>;

    /// Acquire a live raw UYVY frame stream (holds a `mediad` wake lease until `close()`).
    async fn acquire_raw_stream(&self) -> Result<Box<dyn RawFrameSource>, CameraError> {
        Err(CameraError::Failed("当前摄像头提供者不支持原始 UYVY 实时流".into()))
    }
}

type WsStream =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

struct CameraWakeLease {
    ws: WsStream,
    session_id: String,
}

impl CameraWakeLease {
    async fn acquire(
        signalling_url: &str,
        stop_flag: &AtomicBool,
        timeout: Duration,
    ) -> Result<Self, CameraError> {
        let deadline = Instant::now() + timeout;
        let (mut ws, _) = tokio::time::timeout(
            Duration::from_secs(2),
            tokio_tungstenite::connect_async(signalling_url),
        )
        .await
        .map_err(|_| CameraError::Failed("连接 mediad 信令超时".into()))?
        .map_err(|e| CameraError::Failed(format!("连接 mediad 信令失败 ({signalling_url}): {e}")))?;

        let mut requested = false;
        let mut next_list: Option<Instant> = None;

        while !stop_flag.load(Ordering::Relaxed) && Instant::now() < deadline {
            if let Some(t) = next_list
                && Instant::now() >= t
            {
                ws.send(Message::Text(r#"{"type":"list"}"#.into()))
                    .await
                    .map_err(|e| CameraError::Failed(format!("mediad 发送 list 失败: {e}")))?;
                next_list = None;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            let step = remaining.min(Duration::from_millis(250));
            let next_msg = match tokio::time::timeout(step, ws.next()).await {
                Ok(Some(Ok(msg))) => msg,
                Ok(Some(Err(e))) => {
                    return Err(CameraError::Failed(format!("mediad 信令读取异常: {e}")));
                }
                Ok(None) => return Err(CameraError::Failed("mediad 关闭了信令连接".into())),
                Err(_) => continue,
            };

            let text = match next_msg {
                Message::Text(t) => t.to_string(),
                Message::Ping(p) => {
                    let _ = ws.send(Message::Pong(p)).await;
                    continue;
                }
                Message::Close(_) => {
                    return Err(CameraError::Failed("mediad 关闭了信令连接".into()));
                }
                _ => continue,
            };

            let event: Value = match serde_json::from_str(&text) {
                Ok(v) => v,
                Err(_) => continue,
            };
            match event.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                "welcome" => {
                    ws.send(Message::Text(r#"{"type":"list"}"#.into()))
                        .await
                        .map_err(|e| CameraError::Failed(format!("mediad 发送 list 失败: {e}")))?;
                }
                "list" if !requested => {
                    let producers = event
                        .get("producers")
                        .and_then(|v| v.as_array())
                        .cloned()
                        .unwrap_or_default();
                    if producers.is_empty() {
                        next_list = Some(Instant::now() + Duration::from_millis(250));
                        continue;
                    }
                    let peer_id = producers[0]
                        .get("id")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| CameraError::Failed("mediad 未返回有效摄像头生产者".into()))?;
                    let msg = json!({ "type": "startSession", "peerId": peer_id }).to_string();
                    ws.send(Message::Text(msg.into())).await.map_err(|e| {
                        CameraError::Failed(format!("mediad 发送 startSession 失败: {e}"))
                    })?;
                    requested = true;
                }
                "sessionStarted" => {
                    let sid = event
                        .get("sessionId")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| CameraError::Failed("mediad 返回无效 sessionId".into()))?;
                    return Ok(Self {
                        ws,
                        session_id: sid.to_owned(),
                    });
                }
                kind @ ("error" | "endSession") => {
                    let detail = event
                        .get("details")
                        .and_then(|v| v.as_str())
                        .unwrap_or(kind);
                    return Err(CameraError::Failed(format!("mediad 会话启动失败: {detail}")));
                }
                _ => {}
            }
        }

        let _ = ws.close(None).await;
        Err(CameraError::Failed("摄像头唤醒超时，请检查 mediad 与 IMX219".into()))
    }

    async fn release(mut self) {
        if !self.session_id.is_empty() {
            let msg = json!({ "type": "endSession", "sessionId": self.session_id }).to_string();
            let _ = self.ws.send(Message::Text(msg.into())).await;
        }
        let _ = self.ws.close(None).await;
    }
}

async fn read_media_sock_uyvy(sock_path: &Path) -> Result<RawUyvyFrame, CameraError> {
    let fut = async {
        let mut stream = UnixStream::connect(sock_path)
            .await
            .map_err(|e| CameraError::Failed(format!("连接 media.sock 失败: {e}")))?;
        stream
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"media.frame\",\"params\":{}}\n")
            .await
            .map_err(|e| CameraError::Failed(format!("写入 media.sock 失败: {e}")))?;

        let mut pending = Vec::with_capacity(4096);
        let mut tmp = [0u8; 65536];
        let nl_pos = loop {
            let n = stream
                .read(&mut tmp)
                .await
                .map_err(|e| CameraError::Failed(format!("读取 media.sock 失败: {e}")))?;
            if n == 0 {
                return Err(CameraError::Failed("media.sock 提前关闭".into()));
            }
            pending.extend_from_slice(&tmp[..n]);
            if let Some(pos) = pending.iter().position(|&b| b == b'\n') {
                break pos;
            }
            if pending.len() > 65536 {
                return Err(CameraError::Failed("media.sock 响应头异常".into()));
            }
        };

        let header = &pending[..nl_pos];
        let reply: Value = serde_json::from_slice(header)
            .map_err(|e| CameraError::Failed(format!("media.sock JSON 解析失败: {e}")))?;
        if let Some(err) = reply.get("error")
            && !err.is_null()
        {
            return Err(CameraError::Failed(err.to_string()));
        }
        let meta = reply.get("result").cloned().unwrap_or(Value::Null);
        let size = meta
            .get("bytes")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| CameraError::Failed("media.sock 缺少 bytes 字段".into()))?
            as usize;
        if size == 0 || size > 16 * 1024 * 1024 {
            return Err(CameraError::Failed(format!("media.sock 帧大小异常: {size}")));
        }
        let width = meta.get("width").and_then(|v| v.as_u64()).unwrap_or(1280) as u32;
        let height = meta.get("height").and_then(|v| v.as_u64()).unwrap_or(720) as u32;
        let rotate = meta.get("rotate").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let stamp = meta
            .get("captured_at_unix_us")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        let mut pixels = Vec::with_capacity(size);
        let initial = &pending[nl_pos + 1..];
        pixels.extend_from_slice(&initial[..initial.len().min(size)]);
        while pixels.len() < size {
            let n = stream
                .read(&mut tmp)
                .await
                .map_err(|e| CameraError::Failed(format!("读取像素帧失败: {e}")))?;
            if n == 0 {
                return Err(CameraError::Failed("media.sock 像素流提前结束".into()));
            }
            let need = size - pixels.len();
            pixels.extend_from_slice(&tmp[..n.min(need)]);
        }

        Ok(RawUyvyFrame {
            width,
            height,
            rotate,
            uyvy: pixels,
            captured_at_us: stamp,
        })
    };

    tokio::time::timeout(Duration::from_millis(1200), fut)
        .await
        .map_err(|_| CameraError::Failed("读取摄像头原始帧超时".into()))?
}

async fn read_media_sock_luma(sock_path: &Path) -> Result<(f64, u64), CameraError> {
    let frame = read_media_sock_uyvy(sock_path).await?;
    let mut sum: u64 = 0;
    let mut cnt: u64 = 0;
    let mut idx = 1usize;
    while idx < frame.uyvy.len() {
        sum += frame.uyvy[idx] as u64;
        cnt += 1;
        idx += 16;
    }
    let mean = sum as f64 / cnt.max(1) as f64;
    Ok((mean, frame.captured_at_us))
}

struct LiveUyvySource {
    sock_path: PathBuf,
    lease: Option<CameraWakeLease>,
}

#[async_trait]
impl RawFrameSource for LiveUyvySource {
    async fn next_uyvy(&mut self) -> Result<RawUyvyFrame, CameraError> {
        read_media_sock_uyvy(&self.sock_path).await
    }

    async fn close(mut self: Box<Self>) {
        if let Some(lease) = self.lease.take() {
            lease.release().await;
        }
    }
}

pub struct CameraStream {
    config: CameraConfig,
    client: reqwest::Client,
    stop_flag: Arc<AtomicBool>,
    stop_notify: Arc<Notify>,
    capture_lock: Mutex<()>,
    latest_frame: Arc<RwLock<Option<CameraFrame>>>,
    bg_task: Mutex<Option<JoinHandle<()>>>,
}

impl CameraStream {
    pub fn new(config: CameraConfig) -> Self {
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            config,
            client,
            stop_flag: Arc::new(AtomicBool::new(false)),
            stop_notify: Arc::new(Notify::new()),
            capture_lock: Mutex::new(()),
            latest_frame: Arc::new(RwLock::new(None)),
            bg_task: Mutex::new(None),
        }
    }

    fn is_camera_active(&self) -> bool {
        self.capture_status()
            .get("status")
            .and_then(|v| v.as_str())
            == Some("active")
    }

    async fn sleep_or_stop(&self, dur: Duration) -> bool {
        if dur.is_zero() {
            return self.stop_flag.load(Ordering::Relaxed);
        }
        tokio::select! {
            _ = tokio::time::sleep(dur) => self.stop_flag.load(Ordering::Relaxed),
            _ = self.stop_notify.notified() => true,
        }
    }

    async fn wait_active_and_ae(&self) -> Result<(), CameraError> {
        let capture_path = PathBuf::from(&self.config.capture_state_path);
        let deadline =
            Instant::now() + Duration::from_secs_f64(self.config.cold_wake_timeout_s.max(0.5));
        while capture_path.exists() && Instant::now() < deadline {
            let state = self.capture_status();
            match state.get("status").and_then(|v| v.as_str()) {
                Some("active") => break,
                Some("error") => {
                    let err = state
                        .get("error")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown");
                    return Err(CameraError::Failed(format!("IMX219 采集异常: {err}")));
                }
                _ => {
                    if self.sleep_or_stop(Duration::from_millis(50)).await {
                        return Err(CameraError::Failed("相机唤醒已中止".into()));
                    }
                }
            }
        }

        let sock_path = PathBuf::from(&self.config.media_socket_path);
        let started = Instant::now();
        let ae_min = Duration::from_secs_f64(self.config.ae_min_cold_s.max(0.0));
        let ae_limit = Duration::from_secs_f64(self.config.ae_settle_limit_s.max(0.0));

        if !sock_path.exists() {
            let _ = self.sleep_or_stop(ae_min).await;
            return Ok(());
        }

        let mut last_stamp: Option<u64> = None;
        let mut stable: u32 = 0;
        while !self.stop_flag.load(Ordering::Relaxed) && started.elapsed() < ae_limit {
            let t0 = Instant::now();
            let (mean, stamp) = match read_media_sock_luma(&sock_path).await {
                Ok(v) => v,
                Err(_) => {
                    let rem = ae_min.saturating_sub(started.elapsed());
                    let _ = self.sleep_or_stop(rem).await;
                    return Ok(());
                }
            };
            if last_stamp.is_none_or(|prev| stamp > prev) {
                last_stamp = Some(stamp);
                let in_band = (1.0 - CAMERA_TARGET_Y / mean.max(1.0)).abs() < CAMERA_AE_DEADBAND;
                stable = if in_band { stable + 1 } else { 0 };
                if stable >= 2 && started.elapsed() >= ae_min {
                    debug!(
                        "相机自动曝光已稳定 (mean_luma={:.1}, {:.2}s)",
                        mean,
                        started.elapsed().as_secs_f64()
                    );
                    return Ok(());
                }
            }
            let delay = CAMERA_METER_INTERVAL.saturating_sub(t0.elapsed());
            if self.sleep_or_stop(delay).await {
                return Ok(());
            }
        }
        Ok(())
    }

    async fn fetch_single_png(&self) -> Result<CameraFrame, CameraError> {
        let resp = self
            .client
            .get(&self.config.frame_url)
            .header("Accept", "image/png")
            .header("Cache-Control", "no-cache")
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| {
                CameraError::Failed(format!("抓取相机画面失败 ({}): {e}", self.config.frame_url))
            })?;
        let ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !ct.starts_with("image/png") {
            return Err(CameraError::Failed("mediad 未返回 image/png".into()));
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| CameraError::Failed(format!("读取相机 PNG 失败: {e}")))?
            .to_vec();
        let (width, height) = parse_png_size(&bytes)?;
        Ok(CameraFrame {
            png_bytes: bytes,
            width,
            height,
            captured_at: unix_now_f64(),
            source: "mediad_http_png".into(),
        })
    }
}

#[async_trait]
impl CameraProvider for CameraStream {
    async fn start(&self) {
        self.stop_flag.store(false, Ordering::Relaxed);
        if !self.config.keep_alive {
            info!(
                "相机流就绪（按需唤醒模式，避免板卡长时发热）: {}",
                self.config.frame_url
            );
            return;
        }
        let mut guard = self.bg_task.lock().await;
        if guard.as_ref().is_some_and(|h| !h.is_finished()) {
            return;
        }
        let cfg = self.config.clone();
        let client = self.client.clone();
        let stop_flag = self.stop_flag.clone();
        let stop_notify = self.stop_notify.clone();
        let latest = self.latest_frame.clone();
        let fps = cfg.stream_fps.max(0.1);
        let interval = Duration::from_secs_f64(1.0 / fps);

        let handle = tokio::spawn(async move {
            while !stop_flag.load(Ordering::Relaxed) {
                let lease = match CameraWakeLease::acquire(
                    &cfg.signalling_url,
                    &stop_flag,
                    Duration::from_secs_f64(cfg.cold_wake_timeout_s.max(1.0)),
                )
                .await
                {
                    Ok(l) => l,
                    Err(e) => {
                        warn!("相机常开流唤醒失败，2 秒后重试: {e}");
                        tokio::select! {
                            _ = tokio::time::sleep(Duration::from_secs(2)) => continue,
                            _ = stop_notify.notified() => return,
                        }
                    }
                };
                while !stop_flag.load(Ordering::Relaxed) {
                    let t0 = Instant::now();
                    match client
                        .get(&cfg.frame_url)
                        .header("Accept", "image/png")
                        .timeout(Duration::from_secs(5))
                        .send()
                        .await
                    {
                        Ok(resp) => {
                            if let Ok(bytes) = resp.bytes().await
                                && let Ok((w, h)) = parse_png_size(&bytes)
                            {
                                let frame = CameraFrame {
                                    png_bytes: bytes.to_vec(),
                                    width: w,
                                    height: h,
                                    captured_at: unix_now_f64(),
                                    source: "mediad_http_png".into(),
                                };
                                if let Ok(mut wguard) = latest.write() {
                                    *wguard = Some(frame);
                                }
                            }
                        }
                        Err(e) => {
                            warn!("相机常开流中断，2 秒后重连: {e}");
                            break;
                        }
                    }
                    let rest = interval.saturating_sub(t0.elapsed());
                    if !rest.is_zero() {
                        tokio::select! {
                            _ = tokio::time::sleep(rest) => {},
                            _ = stop_notify.notified() => break,
                        }
                    }
                }
                lease.release().await;
                if stop_flag.load(Ordering::Relaxed) {
                    return;
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(2)) => {},
                    _ = stop_notify.notified() => return,
                }
            }
        });
        *guard = Some(handle);
        info!("相机常开流已启动: {:.1} fps -> {}", fps, self.config.frame_url);
    }

    async fn stop(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.stop_notify.notify_waiters();
        if let Some(handle) = self.bg_task.lock().await.take() {
            let _ = tokio::time::timeout(Duration::from_secs(3), handle).await;
        }
    }

    fn capture_status(&self) -> Value {
        match std::fs::read_to_string(&self.config.capture_state_path) {
            Ok(raw) => serde_json::from_str(&raw)
                .unwrap_or_else(|_| json!({"active": null, "status": "unknown", "error": null})),
            Err(_) => json!({"active": null, "status": "unknown", "error": null}),
        }
    }

    fn latest_frame(&self) -> Option<CameraFrame> {
        self.latest_frame.read().ok().and_then(|g| g.clone())
    }

    async fn capture_png(&self) -> Result<CameraFrame, CameraError> {
        let mut frames = self.capture_burst(Some(1), Some(0.0)).await?;
        frames
            .pop()
            .ok_or_else(|| CameraError::Failed("未能抓拍到图像".into()))
    }

    async fn capture_burst(
        &self,
        count: Option<usize>,
        interval_s: Option<f64>,
    ) -> Result<Vec<CameraFrame>, CameraError> {
        let n = count.unwrap_or(self.config.burst_frames).max(1);
        let gap = Duration::from_secs_f64(interval_s.unwrap_or(self.config.burst_interval_s).max(0.0));
        let _guard = self.capture_lock.lock().await;

        let cold = !self.is_camera_active();
        let lease = if cold {
            Some(
                CameraWakeLease::acquire(
                    &self.config.signalling_url,
                    &self.stop_flag,
                    Duration::from_secs_f64(self.config.cold_wake_timeout_s.max(1.0)),
                )
                .await?,
            )
        } else {
            None
        };

        let result = async {
            if cold {
                self.wait_active_and_ae().await?;
            }
            let mut captured = Vec::with_capacity(n);
            for idx in 0..n {
                if idx > 0 && !gap.is_zero() && self.sleep_or_stop(gap).await {
                    return Err(CameraError::Failed("相机采集已中止".into()));
                }
                let frame = self.fetch_single_png().await?;
                if let Ok(mut w) = self.latest_frame.write() {
                    *w = Some(frame.clone());
                }
                captured.push(frame);
            }
            Ok(captured)
        }
        .await;

        if let Some(l) = lease {
            l.release().await;
        }
        result
    }

    async fn acquire_raw_stream(&self) -> Result<Box<dyn RawFrameSource>, CameraError> {
        let sock_path = PathBuf::from(&self.config.media_socket_path);
        if !sock_path.exists() {
            return Err(CameraError::Failed(format!(
                "未找到 mediad 原始帧套接字：{}",
                sock_path.display()
            )));
        }
        let lease = CameraWakeLease::acquire(
            &self.config.signalling_url,
            &self.stop_flag,
            Duration::from_secs_f64(self.config.cold_wake_timeout_s.max(2.0)),
        )
        .await?;

        let capture_path = PathBuf::from(&self.config.capture_state_path);
        let deadline =
            Instant::now() + Duration::from_secs_f64(self.config.cold_wake_timeout_s.max(2.0));
        while capture_path.exists() && Instant::now() < deadline {
            match self.capture_status().get("status").and_then(|v| v.as_str()) {
                Some("active") => break,
                Some("error") => {
                    lease.release().await;
                    return Err(CameraError::Failed("IMX219 相机启动失败".into()));
                }
                _ => {
                    if self.sleep_or_stop(Duration::from_millis(50)).await {
                        lease.release().await;
                        return Err(CameraError::Failed("相机唤醒已中止".into()));
                    }
                }
            }
        }
        // Brief exposure warmup so first tracked frame isn't pitch black.
        let _ = self.sleep_or_stop(Duration::from_millis(350)).await;
        Ok(Box::new(LiveUyvySource {
            sock_path,
            lease: Some(lease),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn make_minimal_png(width: u32, height: u32) -> Vec<u8> {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc: u32 = 0xFFFFFFFF;
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    if crc & 1 != 0 {
                        crc = (crc >> 1) ^ 0xEDB88320;
                    } else {
                        crc >>= 1;
                    }
                }
            }
            !crc
        }
        fn chunk(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
            let mut body = Vec::with_capacity(4 + payload.len());
            body.extend_from_slice(tag);
            body.extend_from_slice(payload);
            let mut out = Vec::with_capacity(12 + payload.len());
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            out.extend_from_slice(&body);
            out.extend_from_slice(&crc32(&body).to_be_bytes());
            out
        }
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        out.extend_from_slice(&chunk(b"IHDR", &ihdr));
        out.extend_from_slice(&chunk(b"IDAT", &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01]));
        out.extend_from_slice(&chunk(b"IEND", &[]));
        out
    }

    #[test]
    fn test_png_size_validation() {
        let png = make_minimal_png(64, 48);
        assert_eq!(parse_png_size(&png).unwrap(), (64, 48));
        assert!(parse_png_size(b"not a png").is_err());
    }

    #[test]
    fn test_letterbox_bgr_from_uyvy_rotates_and_preserves_aspect() {
        // 4x2 neutral-grey UYVY frame (Y=128, U=128, V=128) rotated 90° -> upright 2x4 portrait.
        let frame = RawUyvyFrame {
            width: 4,
            height: 2,
            rotate: 90,
            uyvy: vec![128u8; 4 * 2 * 2],
            captured_at_us: 1,
        };
        let (chw, meta) = letterbox_bgr_from_uyvy(&frame, 32);
        assert_eq!(chw.len(), 3 * 32 * 32);
        assert_eq!((meta.upright_w, meta.upright_h), (2, 4));
        assert_eq!(meta.fitted_w, 16.0);
        assert_eq!(meta.fitted_h, 32.0);
        assert_eq!(meta.pad_x, 8.0);
        assert_eq!(meta.pad_y, 0.0);
    }
}
