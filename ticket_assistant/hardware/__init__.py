"""Hardware drivers for Microduck Radxa ZERO 3W + HAT."""
from .camera import CameraError, CameraFrame, CameraStream
from .microphone import AudioLevel, MicrophoneError, MicrophoneStream, SpeechSegment, pcm16_to_wav, resolve_hat_device
from .speaker import SpeakerError, SpeakerPlayer, build_soft_ack_tone_pcm16

__all__ = [
    "AudioLevel",
    "CameraError",
    "CameraFrame",
    "CameraStream",
    "MicrophoneError",
    "MicrophoneStream",
    "SpeakerError",
    "SpeakerPlayer",
    "SpeechSegment",
    "build_soft_ack_tone_pcm16",
    "pcm16_to_wav",
    "resolve_hat_device",
]
