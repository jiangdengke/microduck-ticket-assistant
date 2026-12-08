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

async fn read_media_sock_luma(sock_path: &Path) -> Result<(f64, u64), CameraError> {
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
        let stamp = meta
            .get("captured_at_unix_us")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        let mut pixels = pending[nl_pos + 1..].to_vec();
        while pixels.len() < size {
            let n = stream
                .read(&mut tmp)
                .await
                .map_err(|e| CameraError::Failed(format!("读取像素帧失败: {e}")))?;
            if n == 0 {
                return Err(CameraError::Failed("media.sock 像素流提前结束".into()));
            }
            pixels.extend_from_slice(&tmp[..n]);
        }

        let mut sum: u64 = 0;
        let mut cnt: u64 = 0;
        let mut idx = 1usize;
        while idx < size {
            sum += pixels[idx] as u64;
            cnt += 1;
            idx += 16;
        }
        let mean = sum as f64 / cnt.max(1) as f64;
        Ok((mean, stamp))
    };

    tokio::time::timeout(Duration::from_millis(1200), fut)
        .await
        .map_err(|_| CameraError::Failed("摄像头测光超时".into()))?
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
}
