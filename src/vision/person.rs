//! Lightweight on-device person / back-view body detector using Megvii YOLOX-Nano
//! (`yolox_nano.onnx`, ~3.5 MB, Apache-2.0) via dynamic `ort` (`libonnxruntime.so`).
//! Detects full bodies, backs, sides, and lower-body silhouettes (COCO class 0 = `person`)
//! so `FollowMe` can keep tracking even when the user turns around and walks away.

use std::panic::{AssertUnwindSafe, catch_unwind};

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::Serialize;

use crate::hardware::microphone::probe_onnx_runtime;
use crate::hardware::{LetterboxMeta, RawUyvyFrame, letterbox_bgr_from_uyvy};

const EMBEDDED_YOLOX_NANO_MODEL: &[u8] = include_bytes!("../../assets/yolox_nano.onnx");
pub const YOLOX_INPUT_SIZE: usize = 416;
const YOLOX_STRIDES: [usize; 3] = [8, 16, 32];
const YOLOX_NUM_FIELDS: usize = 85; // 4 bbox + 1 obj + 80 COCO classes (class 0 = person)

#[derive(Debug, Clone, Copy, Serialize)]
pub struct PersonDetection {
    /// Normalized center X in upright image (`0.0` = left edge, `0.5` = center, `1.0` = right edge).
    pub cx: f32,
    /// Normalized center Y in upright image (`0.0` = top edge, `0.5` = center, `1.0` = bottom edge).
    pub cy: f32,
    /// Normalized bounding box width (`0.0..=1.0`).
    pub w: f32,
    /// Normalized bounding box height (`0.0..=1.0`).
    pub h: f32,
    /// Combined YOLOX person confidence (`obj * cls_person`) in `0.0..=1.0`.
    pub score: f32,
}

impl PersonDetection {
    pub fn area(&self) -> f32 {
        (self.w * self.h).max(0.0)
    }

    pub fn iou(&self, other: &Self) -> f32 {
        let ax1 = self.cx - self.w * 0.5;
        let ay1 = self.cy - self.h * 0.5;
        let ax2 = self.cx + self.w * 0.5;
        let ay2 = self.cy + self.h * 0.5;

        let bx1 = other.cx - other.w * 0.5;
        let by1 = other.cy - other.h * 0.5;
        let bx2 = other.cx + other.w * 0.5;
        let by2 = other.cy + other.h * 0.5;

        let ix1 = ax1.max(bx1);
        let iy1 = ay1.max(by1);
        let ix2 = ax2.min(bx2);
        let iy2 = ay2.min(by2);
        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        if inter <= 0.0 {
            return 0.0;
        }
        let union = self.area() + other.area() - inter;
        if union <= 1e-9 { 0.0 } else { inter / union }
    }
}

pub trait PersonDetector: Send {
    fn detect_uyvy(&mut self, frame: &RawUyvyFrame) -> Result<Vec<PersonDetection>, String>;
}

pub struct YoloxPersonDetector {
    session: Session,
    score_threshold: f32,
    nms_threshold: f32,
}

impl YoloxPersonDetector {
    pub fn load(score_threshold: f32, nms_threshold: f32) -> Result<Self, String> {
        probe_onnx_runtime()?;
        let built = catch_unwind(AssertUnwindSafe(|| -> Result<Self, String> {
            let session = Session::builder()
                .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
                .and_then(|b| b.with_intra_threads(2))
                .and_then(|b| b.with_inter_threads(1))
                .and_then(|b| b.commit_from_memory(EMBEDDED_YOLOX_NANO_MODEL))
                .map_err(|e| format!("加载 YOLOX-Nano 人体检测 ONNX 失败: {e}"))?;

            let mut det = Self {
                session,
                score_threshold: score_threshold.clamp(0.15, 0.90),
                nms_threshold: nms_threshold.clamp(0.15, 0.85),
            };
            let dummy = vec![114.0_f32; 3 * YOLOX_INPUT_SIZE * YOLOX_INPUT_SIZE];
            let meta = LetterboxMeta {
                input_size: YOLOX_INPUT_SIZE,
                pad_x: 0.0,
                pad_y: 0.0,
                fitted_w: YOLOX_INPUT_SIZE as f32,
                fitted_h: YOLOX_INPUT_SIZE as f32,
                upright_w: YOLOX_INPUT_SIZE,
                upright_h: YOLOX_INPUT_SIZE,
            };
            let _ = det.run_chw_bgr(dummy, meta)?;
            Ok(det)
        }));

        match built {
            Ok(res) => res,
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_owned())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "ort panicked".into());
                Err(format!("YOLOX-Nano ONNX 初始化异常: {msg}"))
            }
        }
    }

    pub fn run_chw_bgr(
        &mut self,
        chw_bgr: Vec<f32>,
        meta: LetterboxMeta,
    ) -> Result<Vec<PersonDetection>, String> {
        let size = meta.input_size;
        let input_tensor = Tensor::from_array(([1usize, 3, size, size], chw_bgr))
            .map_err(|e| format!("构造 YOLOX input 张量失败: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["images" => &input_tensor])
            .map_err(|e| format!("YOLOX 推理失败: {e}"))?;
        let (_, data) = outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("提取 YOLOX output 失败: {e}"))?;

        let candidates = decode_yolox_person(data, size, meta, self.score_threshold);
        Ok(nms_persons(candidates, self.nms_threshold))
    }
}

impl PersonDetector for YoloxPersonDetector {
    fn detect_uyvy(&mut self, frame: &RawUyvyFrame) -> Result<Vec<PersonDetection>, String> {
        let (chw, meta) = letterbox_bgr_from_uyvy(frame, YOLOX_INPUT_SIZE);
        self.run_chw_bgr(chw, meta)
    }
}

/// Decode Megvii YOLOX anchor-free output `[1, 3549, 85]` filtering strictly for COCO class 0 (`person`).
pub fn decode_yolox_person(
    output: &[f32],
    input_size: usize,
    meta: LetterboxMeta,
    score_threshold: f32,
) -> Vec<PersonDetection> {
    let fw = meta.fitted_w.max(1.0);
    let fh = meta.fitted_h.max(1.0);
    let mut out = Vec::new();
    let mut anchor_idx = 0usize;

    for &stride in &YOLOX_STRIDES {
        let rows = input_size / stride;
        let cols = input_size / stride;
        let s = stride as f32;
        for r in 0..rows {
            for c in 0..cols {
                let base = anchor_idx * YOLOX_NUM_FIELDS;
                anchor_idx += 1;
                if base + 6 > output.len() {
                    return out;
                }
                let obj = output[base + 4];
                if obj < score_threshold {
                    continue;
                }
                let person_cls = output[base + 5];
                let score = (obj * person_cls).clamp(0.0, 1.0);
                if score < score_threshold {
                    continue;
                }
                let cx_in = (output[base] + c as f32) * s;
                let cy_in = (output[base + 1] + r as f32) * s;
                let w_in = output[base + 2].clamp(-6.0, 6.0).exp() * s;
                let h_in = output[base + 3].clamp(-6.0, 6.0).exp() * s;

                let norm_cx = ((cx_in - meta.pad_x) / fw).clamp(0.0, 1.0);
                let norm_cy = ((cy_in - meta.pad_y) / fh).clamp(0.0, 1.0);
                let norm_w = (w_in / fw).clamp(0.0, 1.0);
                let norm_h = (h_in / fh).clamp(0.0, 1.0);
                if norm_w < 0.035 || norm_h < 0.07 {
                    continue;
                }
                out.push(PersonDetection {
                    cx: norm_cx,
                    cy: norm_cy,
                    w: norm_w,
                    h: norm_h,
                    score,
                });
            }
        }
    }
    out
}

pub fn nms_persons(mut boxes: Vec<PersonDetection>, iou_threshold: f32) -> Vec<PersonDetection> {
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<PersonDetection> = Vec::new();
    for cand in boxes {
        if kept.iter().all(|k| k.iou(&cand) < iou_threshold) {
            kept.push(cand);
        }
    }
    kept
}

/// Select the primary walking person to follow: favors prominent/close silhouettes near center
/// with strong temporal stickiness (`1.6x`) so background passersby don't hijack the lock.
pub fn select_primary_person(
    persons: &[PersonDetection],
    prev_center: Option<(f32, f32)>,
) -> Option<PersonDetection> {
    persons.iter().copied().max_by(|a, b| {
        let rank = |p: &PersonDetection| -> f32 {
            let center_dist = ((p.cx - 0.5).powi(2) + (p.cy - 0.5).powi(2)).sqrt();
            let center_weight = 1.0 - 0.30 * center_dist.min(1.0);
            let sticky = match prev_center {
                Some((px, py)) => {
                    let d = ((p.cx - px).powi(2) + (p.cy - py).powi(2)).sqrt();
                    if d < 0.28 { 1.60 } else { 1.0 }
                }
                None => 1.0,
            };
            p.area() * center_weight * sticky * (0.45 + 0.55 * p.score)
        };
        rank(a).total_cmp(&rank(b))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_yolox_person_decode_nms_and_sticky_selection() {
        let meta = LetterboxMeta {
            input_size: 416,
            pad_x: 0.0,
            pad_y: 52.0,
            fitted_w: 416.0,
            fitted_h: 312.0,
            upright_w: 640,
            upright_h: 480,
        };
        // 52*52 + 26*26 + 13*13 = 3549 anchors * 85 fields
        let mut out = vec![0.0_f32; 3549 * 85];
        // Put a strong person on stride 32 grid (starts at 2704 + 676 = 3380), cell (r=6, c=6)
        let idx1 = 3380 + 6 * 13 + 6;
        let b1 = idx1 * 85;
        out[b1] = 0.5;
        out[b1 + 1] = 0.5;
        out[b1 + 2] = (140.0_f32 / 32.0).ln();
        out[b1 + 3] = (240.0_f32 / 32.0).ln();
        out[b1 + 4] = 0.90;
        out[b1 + 5] = 0.85; // class 0 = person

        // Overlapping weaker duplicate at cell (r=6, c=5) -> suppressed by NMS
        let idx2 = 3380 + 6 * 13 + 5;
        let b2 = idx2 * 85;
        out[b2] = 1.4;
        out[b2 + 1] = 0.5;
        out[b2 + 2] = (140.0_f32 / 32.0).ln();
        out[b2 + 3] = (240.0_f32 / 32.0).ln();
        out[b2 + 4] = 0.70;
        out[b2 + 5] = 0.75;

        // Non-person object (class 16 = dog, class 0 = 0.05) -> ignored
        let idx3 = 3380 + 6 * 13 + 1;
        let b3 = idx3 * 85;
        out[b3 + 2] = 1.5;
        out[b3 + 3] = 1.5;
        out[b3 + 4] = 0.95;
        out[b3 + 5] = 0.05;
        out[b3 + 5 + 16] = 0.95;

        let raw = decode_yolox_person(&out, 416, meta, 0.40);
        assert_eq!(raw.len(), 2);
        let kept = nms_persons(raw, 0.45);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].cx - 0.5).abs() < 0.04);
        assert!(kept[0].h > 0.65);

        // Sticky selection keeps tracking user on right even when a slightly larger bystander enters on left.
        let bystander = PersonDetection {
            cx: 0.18,
            cy: 0.55,
            w: 0.30,
            h: 0.72,
            score: 0.82,
        };
        let tracked = PersonDetection {
            cx: 0.68,
            cy: 0.55,
            w: 0.27,
            h: 0.68,
            score: 0.80,
        };
        let chosen = select_primary_person(&[bystander, tracked], Some((0.66, 0.54))).unwrap();
        assert!((chosen.cx - 0.68).abs() < 1e-4);
    }

    #[test]
    fn test_yolox_embedded_model_loads_when_ort_present() {
        assert!(EMBEDDED_YOLOX_NANO_MODEL.len() > 3_000_000);
        if probe_onnx_runtime().is_ok() {
            let mut det = YoloxPersonDetector::load(0.40, 0.45).expect("load YOLOX-Nano");
            let frame = RawUyvyFrame {
                width: 64,
                height: 48,
                rotate: 0,
                uyvy: vec![128; 64 * 48 * 2],
                captured_at_us: 1,
            };
            let persons = det.detect_uyvy(&frame).expect("infer blank frame");
            assert!(persons.is_empty());
        }
    }
}
