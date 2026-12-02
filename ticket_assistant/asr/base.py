"""Abstract ASR engine interface and keyword matcher."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import re


class ASRError(RuntimeError):
    """Raised when speech-to-text transcription fails."""


@dataclass(slots=True)
class ASRResult:
    text: str
    provider: str = ""
    latency_ms: int = 0


def match_keywords(transcript: str, keywords: list[str] | tuple[str, ...]) -> str | None:
    """Return the first matching keyword (case/whitespace/punctuation tolerant), or None."""
    if not transcript or not keywords:
        return None
    normalized = re.sub(r"[\s，。！？,.!?;；：:、\"'‘’“”]+", "", transcript).lower()
    if not normalized:
        return None
    for kw in keywords:
        token = re.sub(r"\s+", "", kw).lower()
        if token and token in normalized:
            return kw
    return None


class ASREngine(ABC):
    """Abstract base class for speech-to-text transcription."""

    name: str = "base"

    @abstractmethod
    def transcribe(self, wav_bytes: bytes) -> ASRResult:
        """Transcribe a 16kHz mono WAV clip into text."""
