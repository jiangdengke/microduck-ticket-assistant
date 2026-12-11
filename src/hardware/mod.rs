//! Hardware abstraction layer for Radxa ZERO 3W HAT audio & mediad camera.

pub mod camera;
pub mod denoise;
pub mod microphone;
pub mod speaker;
pub mod tof;

pub use camera::{
    CameraError, CameraFrame, CameraProvider, CameraStream, LetterboxMeta, RawFrameSource,
    RawUyvyFrame, letterbox_bgr_from_uyvy, parse_png_size,
};
pub use denoise::{SpectralDenoiser, boost_pcm16_soft_limit};
pub use microphone::{
    AdaptiveEnergyVAD, AudioLevel, MicrophoneError, MicrophoneProvider, MicrophoneStream,
    SpeechDetector, SpeechSegment, extract_channel_s16le, measure_pcm16, normalize_pcm16_for_asr,
    pcm16_to_wav, resolve_hat_device,
};
pub use speaker::{SpeakerBackend, SpeakerError, SpeakerPlayer, build_soft_ack_tone_pcm16};
pub use tof::{TofFrame, TofProvider, TofSnapshot, TofStream, TofTarget};
