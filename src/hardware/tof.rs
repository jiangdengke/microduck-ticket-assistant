//! ST VL53L5CX / VL53L8CX 8×8 head ToF laser depth sensor client (`/run/tofd/tof.sock`).
//! Subscribes to `tof.stream` (15 Hz) and filters out head-bezel & floor edge zones to provide
//! reliable forward distance readings for visual tracking safety braking and close-up reactions.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

/// Maximum age before a cached ToF reading is considered stale.
const TOF_STALE_AFTER: Duration = Duration::from_millis(800);

#[derive(Debug, Clone, Copy, Serialize)]
pub struct TofTarget {
    /// Foreground cluster distance in mm (30th percentile of foreground hits).
    pub distance_mm: f64,
    /// Normalized horizontal center in `0.0..=1.0` (`0.0` = left edge, `0.5` = center, `1.0` = right edge).
    pub cx: f32,
    /// Number of valid 8×8 zones belonging to the foreground cluster.
    pub cell_count: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TofFrame {
    pub seq: u64,
    pub at_us: u64,
    pub rows: u8,
    pub cols: u8,
    pub distance_mm: Vec<i16>,
    pub status: Vec<u8>,
}

impl TofFrame {
    /// Clean forward obstacle/human distance in mm from the central zones, ignoring:
    /// - outer right bezel columns (`cols >= 6`, which often see 30–80mm plastic edge reflections)
    /// - bottom floor rows (`rows >= 6`, which see desk/floor surface at ~350mm)
    /// - invalid ST status codes (only ST status `5` and `9` are valid ranging hits)
    /// - `< 90 mm` near-field housing reflections and `> 4000 mm` out-of-range noise.
    ///
    /// Returns the 30th-percentile distance among valid central hits (robust against single noisy
    /// pixels while reacting promptly when a person or obstacle enters the center field).
    pub fn front_distance_mm(&self) -> Option<f64> {
        self.window_percentile_mm(1..=5, 1..=5, 0.30, 90)
    }

    /// Upper-center distance in mm for close-up face/hand proximity checks (e.g. eye-tracking shy egg).
    pub fn upper_center_distance_mm(&self) -> Option<f64> {
        self.window_percentile_mm(0..=4, 1..=5, 0.35, 80)
    }

    /// Estimate the nearest foreground person/leg cluster across valid non-bezel, non-floor zones
    /// (`rows 0..=4`, `cols 0..=5`, distances `150..=2200mm`) for close-range backup steering in
    /// `FollowMe` mode when only the user's legs/back fill the camera view.
    pub fn foreground_target(&self) -> Option<TofTarget> {
        let rows = self.rows as usize;
        let cols = self.cols as usize;
        if rows < 6 || cols < 6 || self.distance_mm.len() < rows * cols || self.status.len() < rows * cols {
            return None;
        }
        let mut hits: Vec<(usize, i16)> = Vec::with_capacity(30);
        for r in 0..=4 {
            for c in 0..=5 {
                let idx = r * cols + c;
                let st = self.status[idx];
                let d = self.distance_mm[idx];
                if matches!(st, 5 | 9) && (150..=2200).contains(&d) {
                    hits.push((c, d));
                }
            }
        }
        if hits.len() < 3 {
            return None;
        }
        let mut dists: Vec<i16> = hits.iter().map(|&(_, d)| d).collect();
        dists.sort_unstable();
        let near_pos = ((dists.len() - 1) as f64 * 0.20).round() as usize;
        let d_near = dists[near_pos.min(dists.len() - 1)];

        // Gather all zones belonging to the foreground cluster within +320mm of nearest hit.
        let mut fg_dists = Vec::with_capacity(hits.len());
        let mut weighted_col = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for &(c, d) in &hits {
            if d <= d_near.saturating_add(320) {
                fg_dists.push(d);
                let w = 1.0 / (d.max(150) as f64);
                let col_norm = (c as f64 + 0.5) / 6.0;
                weighted_col += col_norm * w;
                weight_sum += w;
            }
        }
        if fg_dists.len() < 3 || weight_sum <= 1e-9 {
            return None;
        }
        fg_dists.sort_unstable();
        let p30 = ((fg_dists.len() - 1) as f64 * 0.30).round() as usize;
        let distance_mm = fg_dists[p30.min(fg_dists.len() - 1)] as f64;
        let cx = (weighted_col / weight_sum).clamp(0.0, 1.0) as f32;
        Some(TofTarget {
            distance_mm,
            cx,
            cell_count: fg_dists.len(),
        })
    }

    fn window_percentile_mm(
        &self,
        row_range: std::ops::RangeInclusive<usize>,
        col_range: std::ops::RangeInclusive<usize>,
        quantile: f64,
        min_valid_mm: i16,
    ) -> Option<f64> {
        let rows = self.rows as usize;
        let cols = self.cols as usize;
        if rows == 0 || cols == 0 || self.distance_mm.len() < rows * cols || self.status.len() < rows * cols {
            return None;
        }
        let mut samples = Vec::with_capacity(25);
        for r in row_range {
            if r >= rows {
                continue;
            }
            for c in col_range.clone() {
                if c >= cols {
                    continue;
                }
                let idx = r * cols + c;
                let st = self.status[idx];
                let d = self.distance_mm[idx];
                // ST VL53L5CX/L8CX valid target status codes: 5 (valid) or 9 (valid large pulse).
                if matches!(st, 5 | 9) && d >= min_valid_mm && d <= 4000 {
                    samples.push(d);
                }
            }
        }
        if samples.len() < 2 {
            return None;
        }
        samples.sort_unstable();
        let pos = ((samples.len() - 1) as f64 * quantile.clamp(0.0, 1.0)).round() as usize;
        Some(samples[pos.min(samples.len() - 1)] as f64)
    }
}

#[derive(Debug, Clone)]
pub struct TofSnapshot {
    pub frame: TofFrame,
    pub sensor: String,
    pub received_at: Instant,
}

impl TofSnapshot {
    pub fn is_fresh(&self) -> bool {
        self.received_at.elapsed() <= TOF_STALE_AFTER
    }

    pub fn front_distance_mm(&self) -> Option<f64> {
        if self.is_fresh() {
            self.frame.front_distance_mm()
        } else {
            None
        }
    }

    pub fn upper_center_distance_mm(&self) -> Option<f64> {
        if self.is_fresh() {
            self.frame.upper_center_distance_mm()
        } else {
            None
        }
    }

    pub fn foreground_target(&self) -> Option<TofTarget> {
        if self.is_fresh() {
            self.frame.foreground_target()
        } else {
            None
        }
    }
}

pub trait TofProvider: Send + Sync {
    fn latest(&self) -> Option<TofSnapshot>;
}

/// Live background subscriber to `/run/tofd/tof.sock` (`tof.stream`).
pub struct TofStream {
    socket_path: PathBuf,
    latest: Arc<RwLock<Option<TofSnapshot>>>,
    stop_flag: Arc<AtomicBool>,
    task: std::sync::Mutex<Option<JoinHandle<()>>>,
}

impl TofStream {
    pub fn new(socket_path: impl Into<PathBuf>) -> Arc<Self> {
        Arc::new(Self {
            socket_path: socket_path.into(),
            latest: Arc::new(RwLock::new(None)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            task: std::sync::Mutex::new(None),
        })
    }

    pub fn start(self: &Arc<Self>) {
        let mut slot = self.task.lock().unwrap();
        if slot.is_some() {
            return;
        }
        self.stop_flag.store(false, Ordering::SeqCst);
        let socket_path = self.socket_path.clone();
        let latest = Arc::clone(&self.latest);
        let stop_flag = Arc::clone(&self.stop_flag);
        *slot = Some(tokio::spawn(async move {
            run_tof_loop(socket_path, latest, stop_flag).await;
        }));
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.task.lock().unwrap().take() {
            handle.abort();
        }
    }
}

impl Drop for TofStream {
    fn drop(&mut self) {
        self.stop();
    }
}

impl TofProvider for TofStream {
    fn latest(&self) -> Option<TofSnapshot> {
        self.latest.read().ok().and_then(|g| g.clone())
    }
}

async fn run_tof_loop(
    socket_path: PathBuf,
    latest: Arc<RwLock<Option<TofSnapshot>>>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut logged_missing = false;
    while !stop_flag.load(Ordering::Relaxed) {
        if !socket_path.exists() {
            if !logged_missing {
                debug!("ToF 套接字不存在（稍后自动重试）: {}", socket_path.display());
                logged_missing = true;
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
            continue;
        }
        logged_missing = false;

        match stream_once(&socket_path, &latest, &stop_flag).await {
            Ok(()) => break,
            Err(e) => {
                if !stop_flag.load(Ordering::Relaxed) {
                    warn!("ToF 激光测距连接断开（1s 后重连）: {e}");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
    }
}

async fn stream_once(
    socket_path: &PathBuf,
    latest: &Arc<RwLock<Option<TofSnapshot>>>,
    stop_flag: &Arc<AtomicBool>,
) -> Result<(), String> {
    let stream = tokio::time::timeout(Duration::from_secs(2), UnixStream::connect(socket_path))
        .await
        .map_err(|_| "连接 tof.sock 超时".to_owned())?
        .map_err(|e| format!("连接 tof.sock 失败: {e}"))?;

    let (read_half, mut write_half) = stream.into_split();
    write_half
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tof.stream\",\"params\":{}}\n")
        .await
        .map_err(|e| format!("订阅 tof.stream 失败: {e}"))?;

    let mut reader = BufReader::new(read_half);
    let mut line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(2), reader.read_line(&mut line))
        .await
        .map_err(|_| "等待 tof.stream 响应超时".to_owned())?
        .map_err(|e| format!("读取 tof.stream 响应失败: {e}"))?;
    if n == 0 {
        return Err("tofd 提前关闭连接".into());
    }
    let sub_reply: Value =
        serde_json::from_str(line.trim()).map_err(|e| format!("tof.stream JSON 解析失败: {e}"))?;
    let result = sub_reply
        .get("result")
        .ok_or_else(|| format!("tof.stream 订阅被拒: {}", line.trim()))?;
    if result.get("accepted").and_then(|v| v.as_bool()) != Some(true) {
        return Err(format!("tof.stream 未接受订阅: {result}"));
    }
    let sensor = result
        .get("sensor")
        .and_then(|v| v.as_str())
        .unwrap_or("ToF")
        .to_owned();
    let hz = result.get("hz").and_then(|v| v.as_u64()).unwrap_or(15);
    info!("已订阅头部激光 ToF 测距流: {} ({}Hz, {})", sensor, hz, socket_path.display());

    while !stop_flag.load(Ordering::Relaxed) {
        line.clear();
        let read_res = tokio::time::timeout(Duration::from_secs(3), reader.read_line(&mut line)).await;
        match read_res {
            Ok(Ok(0)) => return Err("tofd 流结束".into()),
            Ok(Ok(_)) => {
                let Ok(msg) = serde_json::from_str::<Value>(line.trim()) else {
                    continue;
                };
                if msg.get("method").and_then(|v| v.as_str()) != Some("tof.frame") {
                    continue;
                }
                if let Some(params) = msg.get("params")
                    && let Ok(frame) = serde_json::from_value::<TofFrame>(params.clone())
                    && let Ok(mut w) = latest.write()
                {
                    *w = Some(TofSnapshot {
                        frame,
                        sensor: sensor.clone(),
                        received_at: Instant::now(),
                    });
                }
            }
            Ok(Err(e)) => return Err(format!("读取 tof.frame 失败: {e}")),
            Err(_) => {
                // Idle timeout: sensor may not have data momentarily; keep waiting if still open.
                continue;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_front_distance_excludes_bezel_and_floor_zones() {
        // Real 8x8 frame captured from Microduck VL53L5CX (cols 6..7 see 31-56mm bezel, rows 6..7 see ~350mm table).
        let frame = TofFrame {
            seq: 1,
            at_us: 1000,
            rows: 8,
            cols: 8,
            distance_mm: vec![
                608, 4068, 1236, 1092, 1159, 1236, 55, 35,
                894, 410, 1155, 1131, 1139, 1224, 56, 35,
                468, 513, 579, 1185, 1220, 1252, 46, 31,
                866, 603, 491, 661, 1177, 1198, 80, 31,
                568, 578, 591, 647, 595, 606, 647, 38,
                486, 489, 503, 483, 508, 493, 494, 53,
                391, 396, 404, 411, 413, 416, 405, 406,
                360, 369, 348, 356, 352, 349, 346, 364,
            ],
            status: vec![5; 64],
        };

        let front = frame.front_distance_mm().expect("expected valid center distance");
        // Must NOT return bezel 31-56mm or floor 346mm!
        assert!((480.0..=700.0).contains(&front), "unexpected front distance: {front}");

        // Invalid status codes must be ignored.
        let bad = TofFrame {
            rows: 8,
            cols: 8,
            distance_mm: vec![300; 64],
            status: vec![0; 64],
            ..Default::default()
        };
        assert!(bad.front_distance_mm().is_none());
        assert!(bad.foreground_target().is_none());

        // Foreground cluster on the right (cols 4..5 @ ~750mm) against a 2800mm far wall.
        let mut right_person = TofFrame {
            rows: 8,
            cols: 8,
            distance_mm: vec![2800; 64],
            status: vec![5; 64],
            ..Default::default()
        };
        for r in 1..=5 {
            right_person.distance_mm[r * 8 + 4] = 740;
            right_person.distance_mm[r * 8 + 5] = 780;
            // Right housing bezel reflection must be ignored.
            right_person.distance_mm[r * 8 + 6] = 45;
            right_person.distance_mm[r * 8 + 7] = 35;
        }
        let fg = right_person
            .foreground_target()
            .expect("expected right foreground cluster");
        assert!((720.0..=820.0).contains(&fg.distance_mm));
        assert!(fg.cx > 0.70, "expected right-biased centroid, got {}", fg.cx);
        assert!(fg.cell_count >= 6);
    }
}
