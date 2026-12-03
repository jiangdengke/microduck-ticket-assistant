"""Flight ticket recognition agent interfaces."""
from .aliyun_agent import AliyunAgentTicketRecognizer, build_ticket_recognizer
from .base import (
    FlightTicketInfo,
    TicketRecognitionError,
    TicketRecognitionRequest,
    TicketRecognitionResult,
    TicketRecognizer,
    format_spoken_time,
)

__all__ = [
    "AliyunAgentTicketRecognizer",
    "FlightTicketInfo",
    "TicketRecognitionError",
    "TicketRecognitionRequest",
    "TicketRecognitionResult",
    "TicketRecognizer",
    "build_ticket_recognizer",
    "format_spoken_time",
]
