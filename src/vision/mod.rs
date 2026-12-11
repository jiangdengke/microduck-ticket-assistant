//! On-device real-time local vision modules (YuNet face & YOLOX-Nano person detection via `libonnxruntime.so`).

pub mod face;
pub mod person;

pub use face::{FaceDetection, FaceDetector, YuNetFaceDetector, select_primary_face};
pub use person::{PersonDetection, PersonDetector, YoloxPersonDetector, select_primary_person};
