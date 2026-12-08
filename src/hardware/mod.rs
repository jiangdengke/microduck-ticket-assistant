//! Hardware abstraction layer for Radxa ZERO 3W HAT audio & mediad camera.

pub mod camera;
pub mod microphone;
pub mod speaker;

pub use camera::{CameraError, CameraFrame, CameraProvider, CameraStream, parse_png_size};
pub use microphone::{
    AdaptiveEnergyVAD, AudioLevel, MicrophoneError, MicrophoneProvider, MicrophoneStream,
    SpeechDetector, SpeechSegment, extract_channel_s16le, measure_pcm16, normalize_pcm16_for_asr,
    pcm16_to_wav, resolve_hat_device,
};
pub use speaker::{SpeakerBackend, SpeakerError, SpeakerPlayer, build_soft_ack_tone_pcm16};
