//! On-device real-time local vision modules (YuNet face & NanoDet-Plus person detection via `libonnxruntime.so`).

pub mod face;
pub mod person;

pub use face::{FaceDetection, FaceDetector, YuNetFaceDetector, select_primary_face};
pub use person::{NanoDetPersonDetector, PersonDetection, PersonDetector, select_primary_person};
