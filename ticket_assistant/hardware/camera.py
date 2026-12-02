"""mediad camera stream manager (stdlib-only WS wake lease + AE metering + upright PNG capture)."""
from __future__ import annotations

import base64
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import socket
import struct
import threading
import time
from typing import Iterator
import urllib.error
import urllib.parse
import urllib.request

from ..config import CameraConfig

logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 6 * 1024 * 1024
CAMERA_TARGET_Y = 90.0
CAMERA_AE_DEADBAND = 0.12
CAMERA_METER_INTERVAL = 0.45
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class CameraError(RuntimeError):
    """Raised when camera wake, metering, or PNG capture fails."""


@dataclass(slots=True)
class CameraFrame:
    """One upright PNG frame captured from mediad."""

    png_bytes: bytes
    width: int
    height: int
    captured_at: float
    source: str = "mediad_http_png"


def parse_png_size(data: bytes) -> tuple[int, int]:
    if not isinstance(data, bytes) or not (45 <= len(data) <= MAX_IMAGE_BYTES):
        raise CameraError("摄像头图片大小无效")
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[8:16] != b"\x00\x00\x00\rIHDR" or data[-12:] != b"\x00\x00\x00\x00IEND\xaeB`\x82":
        raise CameraError("摄像头未返回完整 PNG 图片")
    width, height = struct.unpack(">II", data[16:24])
    if not (1 <= width <= 8192 and 1 <= height <= 8192):
        raise CameraError(f"摄像头图片分辨率无效: {width}x{height}")
    return width, height


class _SimpleWSClient:
    """Minimal RFC 6455 text WebSocket client over plain TCP (stdlib only, for local ws://127.0.0.1:8443)."""

    def __init__(self, url: str, timeout: float = 3.0) -> None:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "ws":
            raise CameraError(f"仅支持局域网/本机 ws:// 信令地址，收到: {url}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8443
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))
        self._buf = bytearray()
        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                self.close()
                raise CameraError("mediad 信令握手提前断开")
            self._buf.extend(chunk)
        header_bytes, _, rest = self._buf.partition(b"\r\n\r\n")
        self._buf = bytearray(rest)
        header_text = header_bytes.decode("latin1")
        status_line = header_text.splitlines()[0] if header_text else ""
        if " 101 " not in status_line:
            self.close()
            raise CameraError(f"mediad 信令握手失败: {status_line}")
        expected_accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        if expected_accept not in header_text:
            self.close()
            raise CameraError("mediad 信令 Sec-WebSocket-Accept 校验失败")

    def settimeout(self, timeout: float) -> None:
        self._sock.settimeout(timeout)

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])  # FIN + text frame
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise EOFError("WebSocket 已关闭")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def recv_text(self) -> str:
        while True:
            b1, b2 = self._read_exact(2)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                (length,) = struct.unpack("!H", self._read_exact(2))
            elif length == 127:
                (length,) = struct.unpack("!Q", self._read_exact(8))
            mask = self._read_exact(4) if masked else b""
            payload = self._read_exact(length)
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x9:  # Ping -> Pong
                self._send_pong(payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode == 0x8:  # Close
                raise EOFError("mediad 关闭了信令连接")
            if opcode == 0x1:  # Text
                return payload.decode("utf-8", errors="replace")

    def _send_pong(self, payload: bytes) -> None:
        mask = os.urandom(4)
        header = bytes([0x8A, 0x80 | len(payload)]) + mask
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(header + masked)

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class _CameraWakeLease:
    """Acquire a receive-only signalling session on mediad :8443 so on-demand capture wakes up."""

    def __init__(self, signalling_url: str, stop_event: threading.Event, timeout_s: float = 6.0) -> None:
        self.url = signalling_url
        self.stop_event = stop_event
        self.timeout_s = timeout_s
        self._ws: _SimpleWSClient | None = None
        self._session_id: str | None = None

    def __enter__(self) -> "_CameraWakeLease":
        try:
            self._ws = _SimpleWSClient(self.url, timeout=2.0)
            self._ws.settimeout(0.25)
            deadline = time.monotonic() + self.timeout_s
            requested = False
            next_list: float | None = None
            while not self.stop_event.is_set() and time.monotonic() < deadline:
                if next_list is not None and time.monotonic() >= next_list:
                    self._ws.send_text('{"type":"list"}')
                    next_list = None
                try:
                    raw = self._ws.recv_text()
                except socket.timeout:
                    continue
                event = json.loads(raw)
                kind = event.get("type")
                if kind == "welcome":
                    self._ws.send_text('{"type":"list"}')
                elif kind == "list" and not requested:
                    producers = event.get("producers") or []
                    if not producers:
                        next_list = time.monotonic() + 0.25
                        continue
                    peer_id = producers[0].get("id")
                    if not isinstance(peer_id, str):
                        raise CameraError("mediad 未返回有效摄像头生产者")
                    self._ws.send_text(json.dumps({"type": "startSession", "peerId": peer_id}))
                    requested = True
                elif kind == "sessionStarted":
                    sid = event.get("sessionId")
                    if not isinstance(sid, str):
                        raise CameraError("mediad 返回无效 sessionId")
                    self._session_id = sid
                    return self
                elif kind in ("error", "endSession"):
                    raise CameraError(f"mediad 会话启动失败: {event.get('details') or kind}")
            raise CameraError("摄像头唤醒超时，请检查 mediad 与 IMX219")
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_: object) -> None:
        ws, self._ws = self._ws, None
        sid, self._session_id = self._session_id, None
        if ws is not None:
            if sid:
                try:
                    ws.send_text(json.dumps({"type": "endSession", "sessionId": sid}))
                except Exception:
                    pass
            ws.close()


def _read_media_sock_luma(sock_path: Path, stop_event: threading.Event) -> tuple[float, int]:
    """Read one raw UYVY frame off /run/mediad/media.sock and return (mean_luma, captured_at_unix_us)."""
    deadline = time.monotonic() + 1.2
    pending = bytearray()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        stream.settimeout(0.2)
        stream.connect(str(sock_path))
        stream.sendall(b'{"jsonrpc":"2.0","id":1,"method":"media.frame","params":{}}\n')

        def _more() -> bytes:
            while not stop_event.is_set():
                if time.monotonic() >= deadline:
                    raise TimeoutError("摄像头测光超时")
                try:
                    chunk = stream.recv(65536)
                    if not chunk:
                        raise CameraError("media.sock 提前关闭")
                    return chunk
                except socket.timeout:
                    continue
            raise CameraError("采集已停止")

        while b"\n" not in pending:
            pending.extend(_more())
            if len(pending) > 65536:
                raise CameraError("media.sock 响应头异常")
        header, _, pixels = pending.partition(b"\n")
        reply = json.loads(header)
        if reply.get("error"):
            raise CameraError(str(reply["error"]))
        meta = reply.get("result") or {}
        size = int(meta["bytes"])
        stamp = int(meta["captured_at_unix_us"])
        while len(pixels) < size:
            pixels.extend(_more())
        samples = pixels[1:size:16]
        mean = sum(samples) / max(1, len(samples))
        return mean, stamp


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


class CameraStream:
    """mediad camera manager supporting both on-demand wake and continuous background streaming."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._stop_event = threading.Event()
        self._capture_lock = threading.Lock()
        self._latest_frame: CameraFrame | None = None
        self._thread: threading.Thread | None = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    @property
    def latest_frame(self) -> CameraFrame | None:
        return self._latest_frame

    def capture_status(self) -> dict[str, object]:
        path = Path(self.config.capture_state_path)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"active": None, "status": "unknown", "error": None}

    def is_camera_active(self) -> bool:
        return self.capture_status().get("status") == "active"

    def start(self) -> None:
        self._stop_event.clear()
        if not self.config.keep_alive:
            logger.info("相机流就绪（按需唤醒模式，避免板卡长时发热）: %s", self.config.frame_url)
            return
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._keep_alive_loop, name="mediad-camera-stream", daemon=True)
        self._thread.start()
        logger.info("相机常开流已启动: %.1f fps -> %s", self.config.stream_fps, self.config.frame_url)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=3.0)
        self._thread = None

    def capture_png(self) -> CameraFrame:
        """Capture one fresh, upright PNG frame (auto-wakes mediad and waits for AE if sleeping)."""
        frames = self.capture_burst(count=1, interval_s=0.0)
        return frames[0]

    def capture_burst(self, count: int | None = None, interval_s: float | None = None) -> list[CameraFrame]:
        """Capture 1..N sequential upright PNG frames under one wake lease."""
        n = max(1, count if count is not None else self.config.burst_frames)
        gap = max(0.0, interval_s if interval_s is not None else self.config.burst_interval_s)
        with self._capture_lock:
            cold = not self.is_camera_active()
            lease_ctx = (
                _CameraWakeLease(self.config.signalling_url, self._stop_event, self.config.cold_wake_timeout_s)
                if cold
                else nullcontext()
            )
            with lease_ctx:
                if cold:
                    self._wait_active_and_ae()
                captured: list[CameraFrame] = []
                for idx in range(n):
                    if idx > 0 and gap > 0:
                        if self._stop_event.wait(gap):
                            raise CameraError("相机采集已中止")
                    frame = self._fetch_single_png()
                    self._latest_frame = frame
                    captured.append(frame)
                return captured

    def iter_frames(self, fps: float = 1.0, max_frames: int | None = None) -> Iterator[CameraFrame]:
        """Yield continuous upright PNG frames under a single wake lease."""
        interval = 1.0 / max(0.1, fps)
        produced = 0
        cold = not self.is_camera_active()
        lease_ctx = (
            _CameraWakeLease(self.config.signalling_url, self._stop_event, self.config.cold_wake_timeout_s)
            if cold
            else nullcontext()
        )
        with lease_ctx:
            if cold:
                self._wait_active_and_ae()
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                frame = self._fetch_single_png()
                self._latest_frame = frame
                produced += 1
                yield frame
                if max_frames is not None and produced >= max_frames:
                    return
                rest = interval - (time.monotonic() - t0)
                if rest > 0 and self._stop_event.wait(rest):
                    return

    def _wait_active_and_ae(self) -> None:
        capture_path = Path(self.config.capture_state_path)
        deadline = time.monotonic() + self.config.cold_wake_timeout_s
        while capture_path.exists() and time.monotonic() < deadline:
            state = self.capture_status()
            if state.get("status") == "active":
                break
            if state.get("status") == "error":
                raise CameraError(f"IMX219 采集异常: {state.get('error')}")
            if self._stop_event.wait(0.05):
                raise CameraError("相机唤醒已中止")

        sock_path = Path(self.config.media_socket_path)
        started = time.monotonic()
        if not sock_path.exists():
            self._stop_event.wait(self.config.ae_min_cold_s)
            return

        last_stamp: int | None = None
        stable = 0
        while not self._stop_event.is_set() and (time.monotonic() - started) < self.config.ae_settle_limit_s:
            t0 = time.monotonic()
            try:
                mean, stamp = _read_media_sock_luma(sock_path, self._stop_event)
            except Exception:
                self._stop_event.wait(max(0.0, self.config.ae_min_cold_s - (time.monotonic() - started)))
                return
            if last_stamp is None or stamp > last_stamp:
                last_stamp = stamp
                in_band = abs(1.0 - CAMERA_TARGET_Y / max(1.0, mean)) < CAMERA_AE_DEADBAND
                stable = stable + 1 if in_band else 0
                if stable >= 2 and (time.monotonic() - started) >= self.config.ae_min_cold_s:
                    logger.debug("相机自动曝光已稳定 (mean_luma=%.1f, %.2fs)", mean, time.monotonic() - started)
                    return
            delay = max(0.0, CAMERA_METER_INTERVAL - (time.monotonic() - t0))
            if self._stop_event.wait(delay):
                return

    def _fetch_single_png(self) -> CameraFrame:
        req = urllib.request.Request(
            self.config.frame_url,
            headers={"Accept": "image/png", "Cache-Control": "no-cache"},
        )
        try:
            with self._opener.open(req, timeout=5.0) as resp:
                if resp.headers.get_content_type() != "image/png":
                    raise CameraError("mediad 未返回 image/png")
                data = resp.read(MAX_IMAGE_BYTES + 1)
        except (OSError, urllib.error.URLError) as exc:
            raise CameraError(f"抓取相机画面失败 ({self.config.frame_url}): {exc}") from exc
        width, height = parse_png_size(data)
        return CameraFrame(png_bytes=data, width=width, height=height, captured_at=time.time())

    def _keep_alive_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                for _frame in self.iter_frames(fps=self.config.stream_fps):
                    if self._stop_event.is_set():
                        return
            except Exception as exc:
                logger.warning("相机常开流中断，2 秒后重连: %s", exc)
                if self._stop_event.wait(2.0):
                    return
