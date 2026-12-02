"""Alibaba Cloud Bailian Agent & Qwen-VL flight ticket recognizer (pure stdlib HTTP)."""
from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any, Callable
import urllib.error
import urllib.request

from ..config import AgentConfig
from .base import (
    FlightTicketInfo,
    TicketRecognitionError,
    TicketRecognitionRequest,
    TicketRecognitionResult,
    TicketRecognizer,
)

logger = logging.getLogger(__name__)

# Support both English and Chinese field aliases returned by Bailian Agents.
_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "passenger_name": ("passenger_name", "passenger", "name", "旅客姓名", "乘客姓名", "姓名"),
    "airline": ("airline", "carrier", "航空公司", "航司"),
    "flight_number": ("flight_number", "flight_no", "flightNo", "flight", "航班号", "航班"),
    "flight_date": ("flight_date", "date", "航班日期", "日期"),
    "departure_city": ("departure_city", "origin_city", "出发城市"),
    "departure_airport": ("departure_airport", "departure", "origin", "from", "出发机场", "始发站", "起飞机场"),
    "departure_code": ("departure_code", "from_code", "出发三字码"),
    "arrival_city": ("arrival_city", "destination_city", "到达城市"),
    "arrival_airport": ("arrival_airport", "arrival", "destination", "to", "到达机场", "目的站", "降落机场"),
    "arrival_code": ("arrival_code", "to_code", "到达三字码"),
    "departure_time": ("departure_time", "起飞时间"),
    "boarding_time": ("boarding_time", "登机时间"),
    "terminal": ("terminal", "航站楼"),
    "gate": ("gate", "boarding_gate", "登机口"),
    "seat": ("seat", "seat_no", "seatNo", "座位号", "座位"),
    "boarding_group": ("boarding_group", "zone", "cabin", "登机区", "舱位"),
}


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from raw text or a ```json ... ``` fenced block."""
    cleaned = text.strip()
    if not cleaned:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S | re.I)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for item in candidates:
        try:
            parsed = json.loads(item)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            continue
    return None


def _clean_markdown_for_tts(text: str) -> str:
    """Strip common Markdown formatting so TTS reads cleanly."""
    out = re.sub(r"```.*?```", " ", text, flags=re.S)
    out = re.sub(r"[#*`>_~]", "", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def parse_agent_output(text: str, *, provider: str, raw_response: dict[str, Any]) -> TicketRecognitionResult:
    """Convert raw Bailian Agent text (JSON or plain Chinese) into TicketRecognitionResult."""
    payload = _extract_json_object(text)
    if payload is not None:
        source = payload.get("ticket") if isinstance(payload.get("ticket"), dict) else payload
        kwargs: dict[str, str] = {}
        for field_name, aliases in _FIELD_ALIASES.items():
            for alias in aliases:
                value = source.get(alias)
                if value is not None and str(value).strip():
                    kwargs[field_name] = str(value).strip()
                    break
        ticket = FlightTicketInfo(**kwargs, raw_text=text)
        recognized_flag = payload.get("recognized")
        recognized = bool(recognized_flag) if isinstance(recognized_flag, bool) else ticket.has_key_info()
        speech_text = str(
            payload.get("speech_text")
            or payload.get("speech")
            or payload.get("播报文案")
            or payload.get("summary")
            or ""
        ).strip()
        # When structured ticket fields are recognized, always render speech deterministically
        # from FlightTicketInfo.to_speech_text() so privacy & greeting rules are strictly enforced.
        if recognized and ticket.has_key_info():
            final_speech = ticket.to_speech_text()
        else:
            final_speech = speech_text or (ticket.to_speech_text() if ticket.has_key_info() else "")
        return TicketRecognitionResult(
            recognized=recognized,
            ticket=ticket if ticket.has_key_info() else None,
            speech_text=final_speech,
            provider=provider,
            is_placeholder=False,
            raw_response=raw_response,
        )

    spoken = _clean_markdown_for_tts(text)
    if not spoken:
        return TicketRecognitionResult(
            recognized=False,
            provider=provider,
            raw_response=raw_response,
            error="阿里云百炼返回内容为空",
        )
    not_found = any(hint in spoken for hint in ("未识别到", "没有识别到", "未检测到机票", "无法辨认", "不是机票"))
    return TicketRecognitionResult(
        recognized=not not_found,
        ticket=FlightTicketInfo(raw_text=text),
        speech_text=spoken,
        provider=provider,
        is_placeholder=False,
        raw_response=raw_response,
    )


def _default_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read(2 * 1024 * 1024)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(4096).decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        exc.close()
        hint = {
            401: "阿里云百炼 API Key 无效或已过期，请检查 DASHSCOPE_API_KEY",
            403: "阿里云百炼无权访问该应用或模型，请检查权限与空间配置",
            404: "阿里云百炼模型或应用 ID 不存在，请核对 ALIYUN_VL_MODEL / ALIYUN_AGENT_APP_ID",
            429: "阿里云百炼调用频次或额度受限",
        }.get(exc.code, f"阿里云百炼请求失败 (HTTP {exc.code})")
        raise TicketRecognitionError(f"{hint}" + (f"：{detail[:220]}" if detail else "")) from None
    except (OSError, urllib.error.URLError) as exc:
        raise TicketRecognitionError(f"无法连接阿里云百炼接口，请检查鸭子网络: {exc}") from None

    try:
        parsed = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise TicketRecognitionError(f"阿里云百炼返回了非 JSON 内容: {exc}") from None
    if not isinstance(parsed, dict):
        raise TicketRecognitionError("阿里云百炼返回结构无效")
    return parsed


class AliyunAgentTicketRecognizer(TicketRecognizer):
    """Alibaba Cloud Bailian Agent (`apps/{app_id}/completion`) & Qwen-VL recognizer.

    自动路由规则（`provider="auto"`）：
    1. 配置了 `DASHSCOPE_API_KEY` + `ALIYUN_AGENT_APP_ID`：
       调用阿里云百炼智能体应用接口 `POST https://dashscope.aliyuncs.com/api/v1/apps/{app_id}/completion`，
       通过 `input.image_list` 传入 `data:image/png;base64,...`。
    2. 仅配置了 `DASHSCOPE_API_KEY`（未配 `ALIYUN_AGENT_APP_ID`）：
       调用阿里云百炼 OpenAI 兼容多模态模型接口（默认 `qwen-vl-max`）直接识别机票。
    3. 二者均未配置：
       安全回退到占位模式（不报错崩溃，语音提示填写凭据；`demo=True` 时播报模拟航班）。
    """

    def __init__(
        self,
        config: AgentConfig,
        *,
        http_post: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config
        self._post_json = http_post or _default_post_json

    def active_mode(self) -> str:
        provider = self.config.provider.strip().lower()
        if provider in ("aliyun_placeholder", "placeholder", "mock"):
            return "placeholder"
        if provider in ("aliyun_app", "aliyun_dashscope", "bailian_app"):
            if self.config.api_key and self.config.app_id:
                return "aliyun_app"
            return "placeholder"
        if provider in ("aliyun_vl", "qwen_vl"):
            if self.config.api_key:
                return "aliyun_vl"
            return "placeholder"
        # "auto"
        if self.config.api_key and self.config.app_id:
            return "aliyun_app"
        if self.config.api_key:
            return "aliyun_vl"
        return "placeholder"

    def recognize(self, request: TicketRecognitionRequest) -> TicketRecognitionResult:
        if not request.frames:
            return TicketRecognitionResult(recognized=False, provider="aliyun_agent", error="未收到相机图像帧")

        mode = self.active_mode()
        if mode == "aliyun_app":
            return self._call_bailian_app(request)
        if mode == "aliyun_vl":
            return self._call_qwen_vl(request)
        return self._placeholder_response(request)

    def _select_image_data_urls(self, request: TicketRecognitionRequest) -> list[str]:
        count = max(1, int(self.config.max_images))
        chosen = request.frames[-count:]
        return [
            "data:image/png;base64," + base64.b64encode(frame.png_bytes).decode("ascii")
            for frame in chosen
        ]

    def _call_bailian_app(self, request: TicketRecognitionRequest) -> TicketRecognitionResult:
        url = self.config.endpoint.format(app_id=self.config.app_id.strip())
        headers = {
            "Authorization": f"Bearer {self.config.api_key.strip()}",
            "Content-Type": "application/json",
        }
        if self.config.workspace_id.strip():
            headers["X-DashScope-WorkSpace"] = self.config.workspace_id.strip()

        prompt_text = request.user_prompt.strip() or "请识别图片中的机票或登机牌信息并给出简短中文播报。"
        image_list = self._select_image_data_urls(request)
        payload: dict[str, Any] = {
            "input": {
                "prompt": prompt_text,
                "image_list": image_list,
            },
            "parameters": {},
        }
        logger.info("调用阿里云百炼智能体应用: app_id=%s, images=%d", self.config.app_id, len(image_list))
        response = self._post_json(url, headers, payload, self.config.timeout_s)

        if response.get("code") and response.get("message"):
            raise TicketRecognitionError(f"百炼应用返回错误 ({response['code']}): {response['message']}")
        output = response.get("output") or {}
        text = str(output.get("text") or "").strip()
        if not text:
            raise TicketRecognitionError("百炼应用未返回 output.text，请检查应用编排与发布状态")

        logger.info("阿里云百炼智能体返回成功: request_id=%s, len=%d", response.get("request_id", ""), len(text))
        return parse_agent_output(text, provider="aliyun_bailian_app", raw_response=response)

    def _call_qwen_vl(self, request: TicketRecognitionRequest) -> TicketRecognitionResult:
        headers = {
            "Authorization": f"Bearer {self.config.api_key.strip()}",
            "Content-Type": "application/json",
        }
        if self.config.workspace_id.strip():
            headers["X-DashScope-WorkSpace"] = self.config.workspace_id.strip()

        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": data_url}}
            for data_url in self._select_image_data_urls(request)
        ]
        content.append({"type": "text", "text": request.user_prompt.strip() or "请提取图片中的机票或登机牌信息。"})
        payload: dict[str, Any] = {
            "model": self.config.vl_model,
            "messages": [
                {"role": "system", "content": self.config.system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": 0.1,
        }
        logger.info("调用阿里云百炼视觉模型: model=%s, images=%d", self.config.vl_model, len(content) - 1)
        response = self._post_json(self.config.vl_endpoint, headers, payload, self.config.timeout_s)

        try:
            text = str(response["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise TicketRecognitionError(f"百炼视觉模型返回格式异常: {exc}") from None

        logger.info("阿里云百炼视觉模型返回成功: len=%d", len(text))
        return parse_agent_output(text, provider=f"aliyun_vl:{self.config.vl_model}", raw_response=response)

    def _placeholder_response(self, request: TicketRecognitionRequest) -> TicketRecognitionResult:
        latest = request.frames[-1]
        logger.info(
            "[AliyunAgent 占位] 未配置百炼凭据，收到 %d 帧图像（最新 %dx%d, %d bytes），trigger=%s",
            len(request.frames),
            latest.width,
            latest.height,
            len(latest.png_bytes),
            request.trigger_source,
        )
        demo = bool(request.metadata.get("demo")) or self.config.demo_mode
        if demo:
            sample = FlightTicketInfo(
                passenger_name="张先生",
                airline="中国东方航空",
                flight_number="MU5101",
                flight_date="12月2日",
                departure_airport="上海虹桥",
                arrival_airport="北京首都",
                terminal="T2",
                gate="A12",
                boarding_time="14点20分",
                seat="18A",
            )
            return TicketRecognitionResult(
                recognized=True,
                ticket=sample,
                speech_text=sample.to_speech_text(),
                provider="aliyun_placeholder_demo",
                is_placeholder=True,
                raw_response={"frame_count": len(request.frames), "latest_size": [latest.width, latest.height]},
            )
        return TicketRecognitionResult(
            recognized=False,
            ticket=None,
            speech_text=(
                f"已成功拍摄{len(request.frames)}张画面，但尚未配置阿里云百炼密钥。"
                "请在鸭子的环境配置文件中填写 API Key 和应用 ID 后重启服务。"
            ),
            provider="aliyun_placeholder",
            is_placeholder=True,
            raw_response={"frame_count": len(request.frames), "latest_size": [latest.width, latest.height]},
        )


def build_ticket_recognizer(config: AgentConfig) -> TicketRecognizer:
    return AliyunAgentTicketRecognizer(config)
