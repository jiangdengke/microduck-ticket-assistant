"""Alibaba Cloud Bailian fast audio transcription via qwen3-omni-flash (pure stdlib HTTP)."""
from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from ..config import ASRConfig
from .base import ASREngine, ASRError, ASRResult

logger = logging.getLogger(__name__)


def _default_post_sse(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> str:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read(512 * 1024).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(1024).decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        exc.close()
        raise ASRError(f"百炼语音识别请求失败 (HTTP {exc.code}): {detail[:200]}") from None
    except (OSError, urllib.error.URLError) as exc:
        raise ASRError(f"无法连接百炼语音识别接口: {exc}") from None


def _parse_sse_text(raw: str) -> str:
    """Extract concatenated assistant delta text from an OpenAI-compatible SSE stream (or plain JSON)."""
    stripped = raw.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            return str(data["choices"][0]["message"]["content"]).strip()
        except Exception:
            return ""
    parts: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            chunk = json.loads(data_str)
        except ValueError:
            continue
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str):
            parts.append(content)
    return "".join(parts).strip()


class AliyunOmniASREngine(ASREngine):
    """Fast Chinese/English speech transcription using Bailian `qwen3-omni-flash`."""

    name = "aliyun_omni"

    def __init__(
        self,
        config: ASRConfig,
        *,
        http_post: Callable[[str, dict[str, str], dict[str, Any], float], str] | None = None,
    ) -> None:
        self.config = config
        self._post_sse = http_post or _default_post_sse

    def transcribe(self, wav_bytes: bytes) -> ASRResult:
        if not wav_bytes:
            return ASRResult(text="", provider=f"aliyun_asr:{self.config.model}", latency_ms=0)
        if not self.config.api_key:
            raise ASRError("未配置 DASHSCOPE_API_KEY，无法调用阿里云语音识别")

        t0 = time.monotonic()
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        payload: dict[str, Any] = {
            "model": self.config.model,
            "modalities": ["text"],
            "stream": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": f"data:audio/wav;base64,{b64}",
                                "format": "wav",
                            },
                        },
                        {
                            "type": "text",
                            "text": "请仅输出这段语音的逐字转写文本，不要回答、不要添加解释；如果没有人声或听不清请输出空字符串。",
                        },
                    ],
                }
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.config.api_key.strip()}",
            "Content-Type": "application/json",
        }
        raw = self._post_sse(self.config.endpoint, headers, payload, self.config.timeout_s)
        text = _parse_sse_text(raw)
        latency_ms = round((time.monotonic() - t0) * 1000)
        logger.debug("百炼语音转写 (%s, %dms): %r", self.config.model, latency_ms, text)
        return ASRResult(text=text, provider=f"aliyun_asr:{self.config.model}", latency_ms=latency_ms)
