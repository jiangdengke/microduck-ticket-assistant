"""Flight ticket recognition agent interfaces."""
from .aliyun_agent import AliyunAgentTicketRecognizer, build_ticket_recognizer
from .base import (
    FlightTicketInfo,
    TicketRecognitionError,
    TicketRecognitionRequest,
    TicketRecognitionResult,
    TicketRecognizer,
)

__all__ = [
    "AliyunAgentTicketRecognizer",
    "FlightTicketInfo",
    "TicketRecognitionError",
    "TicketRecognitionRequest",
    "TicketRecognitionResult",
    "TicketRecognizer",
    "build_ticket_recognizer",
]
