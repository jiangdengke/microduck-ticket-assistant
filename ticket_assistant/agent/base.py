"""Data contracts and abstract interface for flight ticket recognition."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import re
from typing import Any

from ..hardware.camera import CameraFrame


def _render_chinese_hm(hour: int, minute: int) -> str | None:
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    if minute == 0:
        return f"{hour}点整"
    if minute < 10:
        return f"{hour}点0{minute}分"
    return f"{hour}点{minute}分"


def format_spoken_time(raw: str) -> str:
    """Convert raw boarding-pass time strings (e.g. '1810', '07:45', '1900') into natural Chinese speech."""
    text = (raw or "").strip()
    if not text:
        return ""

    # 1) Pure 4-digit IATA/boarding-pass time: "1810" -> "18点10分", "1900" -> "19点整"
    m = re.fullmatch(r"(\d{2})(\d{2})", text)
    if m:
        rendered = _render_chinese_hm(int(m.group(1)), int(m.group(2)))
        if rendered:
            return rendered

    # 2) HH:MM / H:MM / HH：MM / HH.MM (optional AM/PM or leading date)
    m = re.search(r"(?:^|\s)(\d{1,2})\s*[:：.]\s*(\d{2})(?:\s*(AM|PM))?(?:$|\s)", text, flags=re.IGNORECASE)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2))
        ampm = (m.group(3) or "").upper()
        if ampm == "PM" and 1 <= hour <= 11:
            hour += 12
        elif ampm == "AM" and hour == 12:
            hour = 0
        rendered = _render_chinese_hm(hour, minute)
        if rendered:
            return rendered

    # 3) Chinese time: "18点10分" / "09时00分" / "18点"
    m = re.fullmatch(r"(\d{1,2})\s*[点时]\s*(?:(\d{1,2})\s*分?|整)?", text)
    if m:
        hour = int(m.group(1))
        minute = int(m.group(2)) if m.group(2) is not None else 0
        rendered = _render_chinese_hm(hour, minute)
        if rendered:
            return rendered

    # 4) Trailing 4-digit time after a date token (e.g. "21FEB 1810")
    m = re.search(r"\s(\d{2})(\d{2})$", text)
    if m:
        rendered = _render_chinese_hm(int(m.group(1)), int(m.group(2)))
        if rendered:
            return rendered

    return text


class TicketRecognitionError(RuntimeError):
    """Raised when the remote ticket recognition agent fails."""


@dataclass
class FlightTicketInfo:
    """Structured flight ticket / boarding pass information."""

    passenger_name: str = ""
    airline: str = ""
    flight_number: str = ""
    flight_date: str = ""
    departure_city: str = ""
    departure_airport: str = ""
    departure_code: str = ""
    arrival_city: str = ""
    arrival_airport: str = ""
    arrival_code: str = ""
    departure_time: str = ""
    boarding_time: str = ""
    terminal: str = ""
    gate: str = ""
    seat: str = ""
    boarding_group: str = ""
    raw_text: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def has_key_info(self) -> bool:
        return bool(self.flight_number or self.gate or self.seat or self.departure_city or self.arrival_city)

    def to_speech_text(self) -> str:
        """Render a concise, natural Chinese spoken announcement (omitting route and seat for privacy)."""
        if not self.has_key_info() and not self.passenger_name:
            return "未从画面中识别到清晰的机票信息，请将登机牌正对摄像头后再试。"

        parts: list[str] = []
        if self.passenger_name:
            parts.append(f"尊敬的{self.passenger_name}旅客您好")
        else:
            parts.append("尊敬的旅客您好")

        airline = self.airline.strip()
        flight_no = self.flight_number.strip()
        if airline and flight_no:
            if flight_no.upper().startswith(airline.upper()):
                flight_desc = flight_no
            elif airline[-1].isascii() and airline[-1].isalnum() and flight_no[0].isascii() and flight_no[0].isalnum():
                flight_desc = f"{airline} {flight_no}"
            else:
                flight_desc = f"{airline}{flight_no}"
        else:
            flight_desc = flight_no or airline

        if flight_desc:
            parts.append(f"您乘坐的是{flight_desc}航班")
        if self.terminal:
            parts.append(f"{self.terminal}航站楼")
        if self.gate:
            parts.append(f"登机口{self.gate}")
        if self.boarding_time:
            parts.append(f"登机时间为{format_spoken_time(self.boarding_time)}")
        elif self.departure_time:
            parts.append(f"起飞时间为{format_spoken_time(self.departure_time)}")

        return "，".join(parts) + "。"


@dataclass
class TicketRecognitionRequest:
    """Inputs passed from the hardware pipeline to the recognition agent."""

    frames: list[CameraFrame]
    trigger_source: str = "manual"      # "voice_vad" | "http_manual" | "cli"
    audio_wav: bytes | None = None      # Optional speech clip from HAT microphone
    user_prompt: str = "请从相机画面中提取机票或登机牌信息。"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TicketRecognitionResult:
    """Normalized output returned by a TicketRecognizer."""

    recognized: bool
    ticket: FlightTicketInfo | None = None
    speech_text: str = ""
    provider: str = ""
    is_placeholder: bool = False
    raw_response: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def resolved_speech_text(self) -> str:
        if self.speech_text.strip():
            return self.speech_text.strip()
        if self.ticket is not None:
            return self.ticket.to_speech_text()
        if self.error:
            return f"机票识别失败：{self.error}"
        return "暂时没有识别到机票信息，请调整角度后重试。"

    def to_dict(self) -> dict[str, Any]:
        return {
            "recognized": self.recognized,
            "ticket": self.ticket.to_dict() if self.ticket else None,
            "speech_text": self.resolved_speech_text(),
            "provider": self.provider,
            "is_placeholder": self.is_placeholder,
            "error": self.error,
        }


class TicketRecognizer(ABC):
    """Abstract base class for flight ticket extraction agents."""

    @abstractmethod
    def recognize(self, request: TicketRecognitionRequest) -> TicketRecognitionResult:
        """Extract flight ticket info from camera PNG frame(s) and optional mic audio."""
