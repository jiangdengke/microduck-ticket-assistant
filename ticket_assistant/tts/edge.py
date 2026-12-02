"""Microsoft Edge neural TTS engine (zero API key, ready out of the box)."""
from __future__ import annotations

import asyncio
import logging

from ..config import TTSConfig
from .base import TTSAudio, TTSEngine, TTSError

logger = logging.getLogger(__name__)


class EdgeTTSEngine(TTSEngine):
    """Synthesize Chinese speech via `edge-tts` into MP3 bytes."""

    name = "edge"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config

    def synthesize(self, text: str) -> TTSAudio:
        cleaned = " ".join((text or "").split())
        if not cleaned:
            raise TTSError("TTS 文本为空")
        try:
            import edge_tts  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TTSError("未安装 edge-tts，请在虚拟环境中执行 pip install edge-tts") from exc

        async def _run() -> bytes:
            communicate = edge_tts.Communicate(
                text=cleaned,
                voice=self.config.edge_voice,
                rate=self.config.edge_rate,
                volume=self.config.edge_volume,
            )
            chunks: list[bytes] = []
            async for item in communicate.stream():
                if item.get("type") == "audio":
                    chunks.append(item["data"])
            return b"".join(chunks)

        try:
            mp3_bytes = asyncio.run(asyncio.wait_for(_run(), timeout=self.config.timeout_s))
        except Exception as exc:
            raise TTSError(f"edge-tts 合成失败: {exc}") from exc

        if not mp3_bytes:
            raise TTSError("edge-tts 未返回任何音频数据")
        logger.info("edge-tts 合成完成: %d 字 -> %d bytes MP3 (%s)", len(cleaned), len(mp3_bytes), self.config.edge_voice)
        return TTSAudio(data=mp3_bytes, format="mp3", sample_rate=24000, channels=1)
