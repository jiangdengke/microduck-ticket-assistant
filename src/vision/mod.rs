//! On-device real-time local vision modules (YuNet ONNX face detection via `libonnxruntime.so`).

pub mod face;

pub use face::{FaceDetection, FaceDetector, YuNetFaceDetector, select_primary_face};
