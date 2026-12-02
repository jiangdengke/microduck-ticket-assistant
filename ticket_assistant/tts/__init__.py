"""TTS engines (Edge-TTS ready now + Alibaba Cloud DashScope TTS plugin interface)."""
from .aliyun import AliyunDashScopeTTSEngine
from .base import MockToneTTSEngine, TTSAudio, TTSEngine, TTSError
from .edge import EdgeTTSEngine
from ..config import TTSConfig


def build_tts_engine(config: TTSConfig) -> TTSEngine:
    provider = config.provider.strip().lower()
    if provider == "edge":
        return EdgeTTSEngine(config)
    if provider in ("aliyun", "dashscope", "cosyvoice"):
        return AliyunDashScopeTTSEngine(config)
    if provider in ("mock", "tone"):
        return MockToneTTSEngine()
    raise TTSError(f"不支持的 TTS 提供方: {config.provider!r}")


__all__ = [
    "AliyunDashScopeTTSEngine",
    "EdgeTTSEngine",
    "MockToneTTSEngine",
    "TTSAudio",
    "TTSEngine",
    "TTSError",
    "build_tts_engine",
]
