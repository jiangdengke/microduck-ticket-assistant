//! Lightweight on-device person / back-view body detector using RangiLyu NanoDet-Plus-m 320×320
//! (`nanodet_plus_m_320.onnx`, ~4.6 MB, Apache-2.0, ShuffleNetV2 + LeakyReLU) via dynamic `ort`
//! (`libonnxruntime.so`). Designed to run ~2.5–3× faster and much cooler than 416×416 YOLOX on
//! Radxa ZERO 3W (RK3566) while detecting full bodies, backs, sides, and lower-body silhouettes
//! (COCO class 0 = `person`).

use std::panic::{AssertUnwindSafe, catch_unwind};

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::Serialize;

use crate::hardware::microphone::probe_onnx_runtime;
use crate::hardware::{LetterboxMeta, RawUyvyFrame, letterbox_bgr_from_uyvy};

const EMBEDDED_NANODET_MODEL: &[u8] = include_bytes!("../../assets/nanodet_plus_m_320.onnx");
pub const NANODET_INPUT_SIZE: usize = 320;
const NANODET_STRIDES: [usize; 4] = [8, 16, 32, 64];
const NANODET_NUM_CLASSES: usize = 80;
const NANODET_REG_MAX: usize = 7; // 8 DFL bins per side -> 32 bbox logits
const NANODET_NUM_FIELDS: usize = NANODET_NUM_CLASSES + 4 * (NANODET_REG_MAX + 1); // 112
const NANODET_BGR_MEAN: [f32; 3] = [103.53, 116.28, 123.675];
const NANODET_BGR_INV_STD: [f32; 3] = [1.0 / 57.375, 1.0 / 57.12, 1.0 / 58.395];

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
    /// NanoDet-Plus person class probability (`sigmoid(cls_0)`) in `0.0..=1.0`.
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

pub struct NanoDetPersonDetector {
    session: Session,
    score_threshold: f32,
    nms_threshold: f32,
}

impl NanoDetPersonDetector {
    pub fn load(score_threshold: f32, nms_threshold: f32) -> Result<Self, String> {
        probe_onnx_runtime()?;
        let built = catch_unwind(AssertUnwindSafe(|| -> Result<Self, String> {
            let session = Session::builder()
                .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
                .and_then(|b| b.with_intra_threads(2))
                .and_then(|b| b.with_inter_threads(1))
                .and_then(|b| b.commit_from_memory(EMBEDDED_NANODET_MODEL))
                .map_err(|e| format!("加载 NanoDet-Plus 人体检测 ONNX 失败: {e}"))?;

            let mut det = Self {
                session,
                score_threshold: score_threshold.clamp(0.15, 0.90),
                nms_threshold: nms_threshold.clamp(0.15, 0.85),
            };
            let dummy = vec![0.0_f32; 3 * NANODET_INPUT_SIZE * NANODET_INPUT_SIZE];
            let meta = LetterboxMeta {
                input_size: NANODET_INPUT_SIZE,
                pad_x: 0.0,
                pad_y: 0.0,
                fitted_w: NANODET_INPUT_SIZE as f32,
                fitted_h: NANODET_INPUT_SIZE as f32,
                upright_w: NANODET_INPUT_SIZE,
                upright_h: NANODET_INPUT_SIZE,
            };
            let _ = det.run_normalized_chw(dummy, meta)?;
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
                Err(format!("NanoDet-Plus ONNX 初始化异常: {msg}"))
            }
        }
    }

    pub fn run_normalized_chw(
        &mut self,
        chw_norm: Vec<f32>,
        meta: LetterboxMeta,
    ) -> Result<Vec<PersonDetection>, String> {
        let size = meta.input_size;
        let input_tensor = Tensor::from_array(([1usize, 3, size, size], chw_norm))
            .map_err(|e| format!("构造 NanoDet input 张量失败: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["data" => &input_tensor])
            .map_err(|e| format!("NanoDet 推理失败: {e}"))?;
        let (_, data) = outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("提取 NanoDet output 失败: {e}"))?;

        let candidates = decode_nanodet_person(data, size, meta, self.score_threshold);
        Ok(nms_persons(candidates, self.nms_threshold))
    }
}

impl PersonDetector for NanoDetPersonDetector {
    fn detect_uyvy(&mut self, frame: &RawUyvyFrame) -> Result<Vec<PersonDetection>, String> {
        let (mut chw, meta) = letterbox_bgr_from_uyvy(frame, NANODET_INPUT_SIZE);
        let plane = NANODET_INPUT_SIZE * NANODET_INPUT_SIZE;
        for ch in 0..3 {
            let mean = NANODET_BGR_MEAN[ch];
            let inv_std = NANODET_BGR_INV_STD[ch];
            for px in &mut chw[ch * plane..(ch + 1) * plane] {
                *px = (*px - mean) * inv_std;
            }
        }
        self.run_normalized_chw(chw, meta)
    }
}

fn dfl_expectation(logits: &[f32]) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut exp_sum = 0.0_f32;
    let mut weighted = 0.0_f32;
    for (k, &v) in logits.iter().enumerate() {
        let w = (v - max_v).exp();
        exp_sum += w;
        weighted += (k as f32) * w;
    }
    if exp_sum <= 1e-9 {
        0.0
    } else {
        weighted / exp_sum
    }
}

/// Decode RangiLyu NanoDet-Plus-m 320×320 output `[1, 2125, 112]` filtering strictly for
/// COCO class 0 (`person`). Layout per anchor: `80` sigmoided class scores + `4 × 8` DFL logits.
pub fn decode_nanodet_person(
    output: &[f32],
    input_size: usize,
    meta: LetterboxMeta,
    score_threshold: f32,
) -> Vec<PersonDetection> {
    let fw = meta.fitted_w.max(1.0);
    let fh = meta.fitted_h.max(1.0);
    let mut out = Vec::new();
    let mut anchor_idx = 0usize;
    let bins = NANODET_REG_MAX + 1;

    for &stride in &NANODET_STRIDES {
        let rows = input_size.div_ceil(stride);
        let cols = input_size.div_ceil(stride);
        let s = stride as f32;
        for r in 0..rows {
            let ct_y = r as f32 * s;
            for c in 0..cols {
                let base = anchor_idx * NANODET_NUM_FIELDS;
                anchor_idx += 1;
                if base + NANODET_NUM_FIELDS > output.len() {
                    return out;
                }
                let score = output[base].clamp(0.0, 1.0);
                if score < score_threshold {
                    continue;
                }
                let reg = &output[base + NANODET_NUM_CLASSES..base + NANODET_NUM_FIELDS];
                let dl = dfl_expectation(&reg[0..bins]) * s;
                let dt = dfl_expectation(&reg[bins..2 * bins]) * s;
                let dr = dfl_expectation(&reg[2 * bins..3 * bins]) * s;
                let db = dfl_expectation(&reg[3 * bins..4 * bins]) * s;

                let ct_x = c as f32 * s;
                let x1 = (ct_x - dl).clamp(0.0, input_size as f32);
                let y1 = (ct_y - dt).clamp(0.0, input_size as f32);
                let x2 = (ct_x + dr).clamp(0.0, input_size as f32);
                let y2 = (ct_y + db).clamp(0.0, input_size as f32);
                if x2 <= x1 || y2 <= y1 {
                    continue;
                }

                let nx1 = ((x1 - meta.pad_x) / fw).clamp(0.0, 1.0);
                let ny1 = ((y1 - meta.pad_y) / fh).clamp(0.0, 1.0);
                let nx2 = ((x2 - meta.pad_x) / fw).clamp(0.0, 1.0);
                let ny2 = ((y2 - meta.pad_y) / fh).clamp(0.0, 1.0);
                let norm_w = (nx2 - nx1).clamp(0.0, 1.0);
                let norm_h = (ny2 - ny1).clamp(0.0, 1.0);
                if norm_w < 0.035 || norm_h < 0.07 {
                    continue;
                }
                out.push(PersonDetection {
                    cx: (nx1 + nx2) * 0.5,
                    cy: (ny1 + ny2) * 0.5,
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
    fn test_nanodet_person_decode_nms_and_sticky_selection() {
        let meta = LetterboxMeta {
            input_size: 320,
            pad_x: 70.0,
            pad_y: 0.0,
            fitted_w: 180.0,
            fitted_h: 320.0,
            upright_w: 720,
            upright_h: 1280,
        };
        // 40*40 + 20*20 + 10*10 + 5*5 = 2125 anchors * 112 fields
        let mut out = vec![0.0_f32; 2125 * 112];
        // Stride 32 starts at 1600 + 400 = 2000; cell (r=5, c=5) -> ct=(160, 160) -> norm (0.5, 0.5)
        let idx1 = 2000 + 5 * 10 + 5;
        let b1 = idx1 * 112;
        out[b1] = 0.84; // class 0 = person
        // Set sharp DFL peak at bin 2 for left/right (64px) and bin 3 for top/bottom (96px)
        out[b1 + 80 + 2] = 10.0; // left
        out[b1 + 88 + 3] = 10.0; // top
        out[b1 + 96 + 2] = 10.0; // right
        out[b1 + 104 + 3] = 10.0; // bottom

        // Heavily overlapping weaker duplicate right next to it -> suppressed by NMS
        let idx2 = 2000 + 5 * 10 + 4;
        let b2 = idx2 * 112;
        out[b2] = 0.62;
        out[b2 + 80 + 1] = 10.0;
        out[b2 + 88 + 3] = 10.0;
        out[b2 + 96 + 3] = 10.0;
        out[b2 + 104 + 3] = 10.0;

        // Non-person class (class 16 = dog, class 0 = 0.05) -> ignored
        let idx3 = 2000 + 2 * 10 + 2;
        let b3 = idx3 * 112;
        out[b3] = 0.05;
        out[b3 + 16] = 0.95;

        let raw = decode_nanodet_person(&out, 320, meta, 0.35);
        assert_eq!(raw.len(), 2);
        let kept = nms_persons(raw, 0.45);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].cx - 0.5).abs() < 0.05, "cx={}", kept[0].cx);
        assert!(kept[0].h > 0.55, "h={}", kept[0].h);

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
    fn test_nanodet_embedded_model_loads_when_ort_present() {
        assert!(EMBEDDED_NANODET_MODEL.len() > 4_000_000);
        if probe_onnx_runtime().is_ok() {
            let mut det = NanoDetPersonDetector::load(0.35, 0.45).expect("load NanoDet-Plus");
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
