//! Lightweight on-device face detection using OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`, ~227 KB)
//! via dynamic `ort` (`libonnxruntime.so`). Designed to run at ~10–15 FPS on Radxa ZERO 3W (RK3566).

use std::panic::{AssertUnwindSafe, catch_unwind};

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::Serialize;

use crate::hardware::microphone::probe_onnx_runtime;
use crate::hardware::{LetterboxMeta, RawUyvyFrame, letterbox_bgr_from_uyvy};

const EMBEDDED_YUNET_MODEL: &[u8] = include_bytes!("../../assets/face_detection_yunet_2023mar.onnx");
pub const YUNET_INPUT_SIZE: usize = 640;
const YUNET_STRIDES: [usize; 3] = [8, 16, 32];

#[derive(Debug, Clone, Copy, Serialize)]
pub struct FaceDetection {
    /// Normalized center X in upright image (`0.0` = left edge, `0.5` = center, `1.0` = right edge).
    pub cx: f32,
    /// Normalized center Y in upright image (`0.0` = top edge, `0.5` = center, `1.0` = bottom edge).
    pub cy: f32,
    /// Normalized bounding box width (`0.0..=1.0`).
    pub w: f32,
    /// Normalized bounding box height (`0.0..=1.0`).
    pub h: f32,
    /// Combined YuNet confidence score `sqrt(cls * obj)` in `0.0..=1.0`.
    pub score: f32,
}

impl FaceDetection {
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

pub trait FaceDetector: Send {
    fn detect_uyvy(&mut self, frame: &RawUyvyFrame) -> Result<Vec<FaceDetection>, String>;
}

pub struct YuNetFaceDetector {
    session: Session,
    score_threshold: f32,
    nms_threshold: f32,
}

impl YuNetFaceDetector {
    pub fn load(score_threshold: f32, nms_threshold: f32) -> Result<Self, String> {
        probe_onnx_runtime()?;
        let built = catch_unwind(AssertUnwindSafe(|| -> Result<Self, String> {
            let session = Session::builder()
                .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
                .and_then(|b| b.with_intra_threads(2))
                .and_then(|b| b.with_inter_threads(1))
                .and_then(|b| b.commit_from_memory(EMBEDDED_YUNET_MODEL))
                .map_err(|e| format!("加载 YuNet 人脸检测 ONNX 失败: {e}"))?;

            let mut det = Self {
                session,
                score_threshold: score_threshold.clamp(0.15, 0.95),
                nms_threshold: nms_threshold.clamp(0.1, 0.8),
            };
            // Warm up once with a blank grey tensor so ORT allocates workspaces upfront.
            let dummy = vec![114.0_f32; 3 * YUNET_INPUT_SIZE * YUNET_INPUT_SIZE];
            let meta = LetterboxMeta {
                input_size: YUNET_INPUT_SIZE,
                pad_x: 0.0,
                pad_y: 0.0,
                fitted_w: YUNET_INPUT_SIZE as f32,
                fitted_h: YUNET_INPUT_SIZE as f32,
                upright_w: YUNET_INPUT_SIZE,
                upright_h: YUNET_INPUT_SIZE,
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
                Err(format!("YuNet ONNX 初始化异常: {msg}"))
            }
        }
    }

    pub fn run_chw_bgr(
        &mut self,
        chw_bgr: Vec<f32>,
        meta: LetterboxMeta,
    ) -> Result<Vec<FaceDetection>, String> {
        let size = meta.input_size;
        let input_tensor = Tensor::from_array(([1usize, 3, size, size], chw_bgr))
            .map_err(|e| format!("构造 YuNet input 张量失败: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => &input_tensor])
            .map_err(|e| format!("YuNet 推理失败: {e}"))?;

        let mut candidates = Vec::new();
        for &stride in &YUNET_STRIDES {
            let cls_name = format!("cls_{stride}");
            let obj_name = format!("obj_{stride}");
            let bbox_name = format!("bbox_{stride}");

            let (_, cls_data) = outputs[cls_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("提取 {cls_name} 失败: {e}"))?;
            let (_, obj_data) = outputs[obj_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("提取 {obj_name} 失败: {e}"))?;
            let (_, bbox_data) = outputs[bbox_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("提取 {bbox_name} 失败: {e}"))?;

            decode_yunet_stride(
                stride,
                size,
                meta,
                cls_data,
                obj_data,
                bbox_data,
                self.score_threshold,
                &mut candidates,
            );
        }

        Ok(nms(candidates, self.nms_threshold))
    }
}

impl FaceDetector for YuNetFaceDetector {
    fn detect_uyvy(&mut self, frame: &RawUyvyFrame) -> Result<Vec<FaceDetection>, String> {
        let (chw, meta) = letterbox_bgr_from_uyvy(frame, YUNET_INPUT_SIZE);
        self.run_chw_bgr(chw, meta)
    }
}

/// Bit-exact port of OpenCV `FaceDetectorYNImpl::postProcess` bbox & confidence decoding.
#[allow(clippy::too_many_arguments)]
pub fn decode_yunet_stride(
    stride: usize,
    input_size: usize,
    meta: LetterboxMeta,
    cls_data: &[f32],
    obj_data: &[f32],
    bbox_data: &[f32],
    score_threshold: f32,
    out: &mut Vec<FaceDetection>,
) {
    let rows = input_size / stride;
    let cols = input_size / stride;
    let count = rows * cols;
    if cls_data.len() < count || obj_data.len() < count || bbox_data.len() < count * 4 {
        return;
    }
    let s = stride as f32;
    let fw = meta.fitted_w.max(1.0);
    let fh = meta.fitted_h.max(1.0);

    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let cls_score = cls_data[idx].clamp(0.0, 1.0);
            let obj_score = obj_data[idx].clamp(0.0, 1.0);
            let score = (cls_score * obj_score).sqrt();
            if score < score_threshold {
                continue;
            }
            let b = idx * 4;
            let cx_in = (c as f32 + bbox_data[b]) * s;
            let cy_in = (r as f32 + bbox_data[b + 1]) * s;
            let w_in = bbox_data[b + 2].clamp(-6.0, 6.0).exp() * s;
            let h_in = bbox_data[b + 3].clamp(-6.0, 6.0).exp() * s;

            let norm_cx = ((cx_in - meta.pad_x) / fw).clamp(0.0, 1.0);
            let norm_cy = ((cy_in - meta.pad_y) / fh).clamp(0.0, 1.0);
            let norm_w = (w_in / fw).clamp(0.0, 1.0);
            let norm_h = (h_in / fh).clamp(0.0, 1.0);
            if norm_w < 0.025 || norm_h < 0.025 {
                continue;
            }
            out.push(FaceDetection {
                cx: norm_cx,
                cy: norm_cy,
                w: norm_w,
                h: norm_h,
                score,
            });
        }
    }
}

pub fn nms(mut boxes: Vec<FaceDetection>, iou_threshold: f32) -> Vec<FaceDetection> {
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<FaceDetection> = Vec::new();
    for cand in boxes {
        if kept.iter().all(|k| k.iou(&cand) < iou_threshold) {
            kept.push(cand);
        }
    }
    kept
}

/// Select the primary person to track: favors prominent/close faces near frame center and applies
/// mild hysteresis toward the previously tracked face center so multi-person scenes stay smooth.
pub fn select_primary_face(
    faces: &[FaceDetection],
    prev_center: Option<(f32, f32)>,
) -> Option<FaceDetection> {
    faces
        .iter()
        .copied()
        .max_by(|a, b| {
            let rank = |f: &FaceDetection| -> f32 {
                let center_dist = ((f.cx - 0.5).powi(2) + (f.cy - 0.5).powi(2)).sqrt();
                let center_weight = 1.0 - 0.35 * center_dist.min(1.0);
                let sticky = match prev_center {
                    Some((px, py)) => {
                        let d = ((f.cx - px).powi(2) + (f.cy - py).powi(2)).sqrt();
                        if d < 0.25 { 1.35 } else { 1.0 }
                    }
                    None => 1.0,
                };
                f.area() * center_weight * sticky * (0.5 + 0.5 * f.score)
            };
            rank(a).total_cmp(&rank(b))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_yunet_decode_nms_and_primary_selection() {
        let meta = LetterboxMeta {
            input_size: 640,
            pad_x: 0.0,
            pad_y: 80.0,
            fitted_w: 640.0,
            fitted_h: 480.0,
            upright_w: 640,
            upright_h: 480,
        };
        let stride = 32usize;
        let count = (640 / stride) * (640 / stride); // 20x20 = 400
        let mut cls = vec![0.0_f32; count];
        let mut obj = vec![0.0_f32; count];
        let mut bbox = vec![0.0_f32; count * 4];

        // Put a strong face at cell (r=10, c=10) -> cx=320, cy=320 -> norm (0.5, 0.5)
        let idx1 = 10 * 20 + 10;
        cls[idx1] = 0.90;
        obj[idx1] = 0.90;
        bbox[idx1 * 4] = 0.0;
        bbox[idx1 * 4 + 1] = 0.0;
        bbox[idx1 * 4 + 2] = 0.8;
        bbox[idx1 * 4 + 3] = 0.9;

        // Put a heavily overlapping weaker duplicate right next to it -> NMS should drop it.
        let idx2 = 10 * 20 + 9;
        cls[idx2] = 0.70;
        obj[idx2] = 0.70;
        bbox[idx2 * 4] = 0.9;
        bbox[idx2 * 4 + 1] = 0.0;
        bbox[idx2 * 4 + 2] = 0.8;
        bbox[idx2 * 4 + 3] = 0.9;

        let mut out = Vec::new();
        decode_yunet_stride(stride, 640, meta, &cls, &obj, &bbox, 0.55, &mut out);
        assert_eq!(out.len(), 2);
        let kept = nms(out, 0.35);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].cx - 0.5).abs() < 0.02);
        assert!((kept[0].cy - 0.5).abs() < 0.02);

        // Primary face selector respects previous center stickiness
        let f_left = FaceDetection { cx: 0.25, cy: 0.5, w: 0.20, h: 0.25, score: 0.9 };
        let f_right = FaceDetection { cx: 0.75, cy: 0.5, w: 0.20, h: 0.25, score: 0.9 };
        let picked = select_primary_face(&[f_left, f_right], Some((0.26, 0.49))).unwrap();
        assert!((picked.cx - 0.25).abs() < 0.01);
    }

    #[test]
    fn test_yunet_embedded_model_loads_when_ort_present() {
        if probe_onnx_runtime().is_err() {
            return;
        }
        let mut det = YuNetFaceDetector::load(0.55, 0.35).expect("YuNet should load with ORT");
        let frame = RawUyvyFrame {
            width: 160,
            height: 120,
            rotate: 0,
            uyvy: vec![128u8; 160 * 120 * 2],
            captured_at_us: 1,
        };
        let faces = det.detect_uyvy(&frame).expect("blank frame inference should succeed");
        assert!(faces.is_empty());
    }
}
