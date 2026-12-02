"""Lightweight stdlib HTTP control & inspection server for the ticket assistant."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading
from typing import Any

from .config import ServerConfig
from .pipeline import TicketAssistantPipeline

logger = logging.getLogger(__name__)


class ControlHTTPServer:
    """Exposes /health, /trigger, /speak, /frame, and /audio/latest on the duck."""

    def __init__(self, config: ServerConfig, pipeline: TicketAssistantPipeline) -> None:
        self.config = config
        self.pipeline = pipeline
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_address(self) -> tuple[str, int] | None:
        if not self._httpd:
            return None
        host, port = self._httpd.server_address[:2]
        return str(host), int(port)

    def start(self) -> None:
        pipeline = self.pipeline

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                logger.debug("HTTP %s - " + fmt, self.address_string(), *args)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                if length > 65536:
                    raise ValueError("请求体过大")
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON 请求体必须是对象")
                return data

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/health"):
                    self._send_json(200, pipeline.status())
                elif path == "/frame":
                    try:
                        frame = pipeline.camera.capture_png()
                        self._send_bytes(200, "image/png", frame.png_bytes)
                    except Exception as exc:
                        self._send_json(503, {"error": str(exc)})
                elif path == "/audio/latest":
                    seg = pipeline.microphone.latest_segment
                    if seg is None:
                        self._send_json(404, {"error": "尚未录到有效语音段"})
                    else:
                        self._send_bytes(200, "audio/wav", seg.wav_bytes)
                else:
                    self._send_json(404, {"error": f"未知接口: {path}"})

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(400, {"error": f"无效请求: {exc}"})
                    return

                if path == "/trigger":
                    try:
                        record = pipeline.trigger_ticket_scan(
                            trigger_source="http_manual",
                            user_prompt=body.get("prompt"),
                            demo=bool(body.get("demo", False)),
                            announce=body.get("announce"),
                        )
                        self._send_json(200, {"ok": True, "run": record.to_dict()})
                    except RuntimeError as exc:
                        self._send_json(409, {"ok": False, "error": str(exc)})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                elif path == "/speak":
                    text = str(body.get("text", "")).strip()
                    if not text:
                        self._send_json(400, {"ok": False, "error": "缺少 text 参数"})
                        return
                    try:
                        pipeline.speak_text(text)
                        self._send_json(200, {"ok": True, "spoken_text": text})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                else:
                    self._send_json(404, {"error": f"未知接口: {path}"})

        self._httpd = ThreadingHTTPServer((self.config.host, self.config.port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="ticket-http-server", daemon=True)
        self._thread.start()
        host, port = self.bound_address or (self.config.host, self.config.port)
        logger.info("HTTP 控制接口已启动: http://%s:%d (GET /health, POST /trigger, POST /speak, GET /frame)", host, port)

    def stop(self) -> None:
        httpd, self._httpd = self._httpd, None
        if httpd:
            httpd.shutdown()
            httpd.server_close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
