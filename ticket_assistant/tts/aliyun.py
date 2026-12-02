"""Alibaba Cloud DashScope (CosyVoice / Qwen-TTS) plugin skeleton."""
from __future__ import annotations

import logging

from ..config import TTSConfig
from .base import TTSAudio, TTSEngine, TTSError

logger = logging.getLogger(__name__)


class AliyunDashScopeTTSEngine(TTSEngine):
    """Ready-to-enable plugin for Alibaba Cloud DashScope CosyVoice TTS.

    启用步骤：
    1. 安装 SDK：`pip install dashscope`
    2. 设置环境变量：`TTS_PROVIDER=aliyun` 与 `DASHSCOPE_API_KEY=<你的Key>`
    3. 可选配置：`ALIYUN_TTS_MODEL=cosyvoice-v1`、`ALIYUN_TTS_VOICE=longxiaochun`
    """

    name = "aliyun_dashscope"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config

    def synthesize(self, text: str) -> TTSAudio:
        cleaned = " ".join((text or "").split())
        if not cleaned:
            raise TTSError("TTS 文本为空")
        if not self.config.aliyun_api_key:
            raise TTSError("未配置 DASHSCOPE_API_KEY / ALIYUN_TTS_API_KEY")
        try:
            import dashscope  # type: ignore[import-not-found]
            from dashscope.audio.tts_v2 import AudioFormat, SpeechSynthesizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TTSError("未安装 dashscope，请执行 pip install dashscope") from exc

        dashscope.api_key = self.config.aliyun_api_key
        try:
            synthesizer = SpeechSynthesizer(
                model=self.config.aliyun_model,
                voice=self.config.aliyun_voice,
                format=AudioFormat.PCM_24000HZ_MONO_16BIT,
            )
            audio = synthesizer.call(cleaned)
        except Exception as exc:
            raise TTSError(f"阿里云 DashScope TTS 合成失败: {exc}") from exc

        if not audio:
            raise TTSError("阿里云 DashScope TTS 未返回音频数据")
        logger.info("阿里云 TTS 合成完成: %d 字 -> %d bytes PCM24k", len(cleaned), len(audio))
        return TTSAudio(data=bytes(audio), format="pcm", sample_rate=24000, channels=1)
