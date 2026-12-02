"""Abstract TTS engine contract and lightweight offline mock engine."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import struct
from typing import Literal


class TTSError(RuntimeError):
    """Raised when text-to-speech synthesis fails."""


@dataclass(slots=True)
class TTSAudio:
    """Encoded or raw audio synthesized by a TTSEngine."""

    data: bytes
    format: Literal["mp3", "wav", "pcm"]
    sample_rate: int = 24000
    channels: int = 1


class TTSEngine(ABC):
    """Abstract base class for pluggable TTS engines."""

    name: str = "base"

    @abstractmethod
    def synthesize(self, text: str) -> TTSAudio:
        """Convert text into playable audio bytes."""


class MockToneTTSEngine(TTSEngine):
    """Offline fallback / unit-test engine that generates a short soft chime PCM16."""

    name = "mock"

    def synthesize(self, text: str) -> TTSAudio:
        sample_rate = 24000
        duration_s = 0.25
        n = int(sample_rate * duration_s)
        samples = [
            int(0.15 * 32767 * math.sin(2.0 * math.pi * 660.0 * i / sample_rate))
            for i in range(n)
        ]
        pcm = struct.pack(f"<{n}h", *samples)
        return TTSAudio(data=pcm, format="pcm", sample_rate=sample_rate, channels=1)
