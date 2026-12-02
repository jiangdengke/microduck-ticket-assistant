"""HAT ALSA speaker playback with zero-extra-dependency GStreamer MP3 decoding."""
from __future__ import annotations

import io
import logging
import math
import shutil
import struct
import subprocess
import threading
import wave

from ..config import AudioConfig
from .microphone import resolve_hat_device

logger = logging.getLogger(__name__)


def build_soft_ack_tone_pcm16(sample_rate: int = 24000, volume: float = 0.12) -> bytes:
    """Build a gentle, short (~125ms) soft chime in S16_LE PCM16 for voice capture feedback."""
    amp = max(0.0, min(0.5, float(volume)))
    pad_samples = max(1, int(sample_rate * 0.015))   # 15ms leading/trailing silence avoids ALSA click
    tone_samples = max(1, int(sample_rate * 0.095))  # 95ms warm harmonic ping
    fade_in = max(1, int(sample_rate * 0.010))       # 10ms smooth rise

    samples = [0] * pad_samples
    for i in range(tone_samples):
        t = i / float(sample_rate)
        env = math.sin(0.5 * math.pi * i / fade_in) if i < fade_in else math.exp(-32.0 * (i - fade_in) / sample_rate)
        # Soft A5 (880 Hz) + gentle 25% E6 (1320 Hz) fifth harmonic
        wave_val = 0.80 * math.sin(2.0 * math.pi * 880.0 * t) + 0.20 * math.sin(2.0 * math.pi * 1320.0 * t)
        val = int(round(32767.0 * amp * env * wave_val))
        samples.append(max(-32768, min(32767, val)))
    samples.extend([0] * pad_samples)
    return struct.pack(f"<{len(samples)}h", *samples)


class SpeakerError(RuntimeError):
    """Raised when audio decoding or ALSA playback fails."""


class SpeakerPlayer:
    """Thread-safe HAT speaker playback via `aplay` (and GStreamer/ffmpeg MP3 decode)."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self.device = resolve_hat_device(config.voice_device_json, config.alsa_device)
        self._lock = threading.Lock()
        self._active_procs: list[subprocess.Popen[bytes]] = []
        self._cancel_event = threading.Event()

    def stop_current(self) -> None:
        """Interrupt any currently playing audio."""
        self._cancel_event.set()
        for proc in list(self._active_procs):
            try:
                if proc.poll() is None:
                    proc.terminate()
            except OSError:
                pass

    def play_audio(self, data: bytes, fmt: str, sample_rate: int | None = None, channels: int | None = None) -> None:
        """Play MP3, WAV, or raw PCM16 audio out of the duck's HAT speaker."""
        fmt_norm = fmt.lower().strip()
        if fmt_norm == "mp3":
            pcm = self.decode_mp3_to_pcm16(
                data,
                sample_rate=sample_rate or self.config.speaker_sample_rate,
                channels=channels or self.config.speaker_channels,
            )
            self.play_pcm16(
                pcm,
                sample_rate=sample_rate or self.config.speaker_sample_rate,
                channels=channels or self.config.speaker_channels,
            )
        elif fmt_norm == "wav":
            pcm, wav_rate, wav_channels = self._unpack_wav(data)
            self.play_pcm16(pcm, sample_rate=wav_rate, channels=wav_channels)
        elif fmt_norm in ("pcm", "pcm16", "raw"):
            self.play_pcm16(
                data,
                sample_rate=sample_rate or self.config.speaker_sample_rate,
                channels=channels or self.config.speaker_channels,
            )
        else:
            raise SpeakerError(f"不支持的音频格式: {fmt!r}")

    def play_pcm16(self, pcm16: bytes, sample_rate: int | None = None, channels: int | None = None) -> None:
        """Play signed 16-bit LE PCM through ALSA `aplay`."""
        if not pcm16:
            return
        if len(pcm16) % 2:
            pcm16 = pcm16[:-1]
        aplay = shutil.which("aplay")
        if not aplay:
            raise SpeakerError("系统缺少 aplay 命令，无法通过 HAT 扬声器播报")

        rate = sample_rate or self.config.speaker_sample_rate
        ch = channels or self.config.speaker_channels
        argv = [
            aplay,
            "-q",
            "-D",
            self.device,
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-c",
            str(ch),
            "-r",
            str(rate),
            "--buffer-time=120000",
            "--period-time=20000",
        ]
        duration_s = len(pcm16) / float(rate * ch * 2)
        with self._lock:
            self._cancel_event.clear()
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self._active_procs = [proc]
            try:
                _, stderr = proc.communicate(input=pcm16, timeout=max(10.0, duration_s + 8.0))
                if proc.returncode and not self._cancel_event.is_set():
                    msg = stderr.decode("utf-8", errors="replace").strip()
                    raise SpeakerError(f"HAT 扬声器播放失败 (rc={proc.returncode}): {msg}")
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                proc.wait(timeout=1.0)
                raise SpeakerError("HAT 扬声器播放超时") from exc
            finally:
                self._active_procs = []

    @staticmethod
    def _unpack_wav(wav_bytes: bytes) -> tuple[bytes, int, int]:
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                if wf.getsampwidth() != 2:
                    raise SpeakerError(f"仅支持 16-bit WAV，收到 {wf.getsampwidth() * 8}-bit")
                return wf.readframes(wf.getnframes()), wf.getframerate(), wf.getnchannels()
        except wave.Error as exc:
            raise SpeakerError(f"无效的 WAV 数据: {exc}") from exc

    @staticmethod
    def decode_mp3_to_pcm16(mp3_bytes: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
        """Decode MP3 bytes to S16_LE PCM using preinstalled GStreamer (or ffmpeg/mpg123 fallback)."""
        if not mp3_bytes:
            return b""
        gst = shutil.which("gst-launch-1.0")
        if gst:
            caps = f"audio/x-raw,format=S16LE,channels={channels},rate={sample_rate}"
            argv = [
                gst,
                "-q",
                "fdsrc",
                "!",
                "mpegaudioparse",
                "!",
                "mpg123audiodec",
                "!",
                "audioconvert",
                "!",
                "audioresample",
                "!",
                caps,
                "!",
                "fdsink",
                "fd=1",
            ]
            proc = subprocess.run(argv, input=mp3_bytes, capture_output=True, timeout=20)
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            logger.warning("gst-launch-1.0 解码 MP3 失败，尝试回退解码器: %s", err)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            argv = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                str(channels),
                "-ar",
                str(sample_rate),
                "pipe:1",
            ]
            proc = subprocess.run(argv, input=mp3_bytes, capture_output=True, timeout=20)
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SpeakerError(f"ffmpeg 解码 MP3 失败: {err}")

        mpg123 = shutil.which("mpg123")
        if mpg123:
            argv = [mpg123, "-q", "-s", "-r", str(sample_rate), "-m" if channels == 1 else "--stereo", "-"]
            proc = subprocess.run(argv, input=mp3_bytes, capture_output=True, timeout=20)
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SpeakerError(f"mpg123 解码 MP3 失败: {err}")

        raise SpeakerError("缺少可用的 MP3 解码器（需要 gst-launch-1.0 + mpg123audiodec、ffmpeg 或 mpg123）")
