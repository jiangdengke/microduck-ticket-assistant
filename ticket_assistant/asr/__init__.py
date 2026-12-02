"""Speech-to-text (ASR) & keyword gate for voice-triggered ticket scanning."""
from .aliyun import AliyunOmniASREngine
from .base import ASREngine, ASRError, ASRResult, match_keywords
from ..config import ASRConfig


def build_asr_engine(config: ASRConfig) -> ASREngine | None:
    provider = config.provider.strip().lower()
    if provider in ("none", "off", "disabled", ""):
        return None
    if provider in ("auto", "aliyun", "aliyun_omni"):
        if config.api_key:
            return AliyunOmniASREngine(config)
        return None
    raise ASRError(f"不支持的 ASR 提供方: {config.provider!r}")


__all__ = [
    "ASREngine",
    "ASRError",
    "ASRResult",
    "AliyunOmniASREngine",
    "build_asr_engine",
    "match_keywords",
]
