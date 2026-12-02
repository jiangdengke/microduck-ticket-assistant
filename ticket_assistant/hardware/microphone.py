"""HAT ALSA microphone stream + adaptive noise-floor VAD for Radxa ZERO 3W."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import select
import shutil
import struct
import subprocess
import threading
import time
from typing import Any, Callable
import wave

from ..config import AudioConfig

logger = logging.getLogger(__name__)


class MicrophoneError(RuntimeError):
    """Raised when HAT microphone capture cannot start or fails."""


@dataclass(slots=True)
class AudioLevel:
    rms: float
    peak: float
    dbfs: float
    noise_floor: float
    threshold: float
    speaking: bool
    timestamp: float
    speech_prob: float | None = None


@dataclass(slots=True)
class SpeechSegment:
    """One complete utterance captured by VAD."""

    pcm16: bytes
    wav_bytes: bytes
    sample_rate: int
    channels: int
    duration_s: float
    peak_dbfs: float
    rms_dbfs: float
    captured_at: float


def resolve_hat_device(voice_device_json: str = "/opt/robot/feetech-ft5-r5/voice-device.json", override: str = "") -> str:
    """Resolve the HAT ALSA device name (default: plughw:aic3104)."""
    if override:
        if not re.fullmatch(r"(?:plug)?hw:[A-Za-z0-9_,.-]+|default", override):
            raise MicrophoneError(f"无效的 ALSA 设备名称: {override!r}")
        return override
    card = "aic3104"
    try:
        data = json.loads(Path(voice_device_json).read_text(encoding="utf-8"))
        candidate = data.get("card")
        if isinstance(candidate, str) and re.fullmatch(r"[A-Za-z0-9_-]+", candidate):
            card = candidate
    except (OSError, ValueError, KeyError):
        pass
    return f"plughw:{card}"


def pcm16_to_wav(pcm16: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw signed 16-bit LE PCM bytes into an in-memory WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def normalize_pcm16_for_asr(pcm16: bytes, target_peak: float = 0.65, max_gain: float = 4.5) -> bytes:
    """Remove DC offset and gently boost quiet far-field speech for cleaner ASR."""
    if not pcm16 or len(pcm16) % 2:
        return pcm16
    n = len(pcm16) // 2
    samples = struct.unpack(f"<{n}h", pcm16)
    mean = sum(samples) / n
    centered = [s - mean for s in samples]
    peak = max((abs(v) for v in centered), default=0.0) / 32768.0
    if peak < 0.01:
        gain = 1.0
    elif peak < target_peak:
        gain = min(max_gain, target_peak / peak)
    else:
        gain = 1.0
    out = [max(-32768, min(32767, int(round(v * gain)))) for v in centered]
    return struct.pack(f"<{n}h", *out)


def extract_channel_s16le(stereo_pcm16: bytes, channel: str) -> bytes:
    """Extract 'left' (ch 0) or 'right' (ch 1) mono S16_LE PCM from interleaved stereo S16_LE."""
    if len(stereo_pcm16) < 4:
        return b""
    usable = len(stereo_pcm16) - (len(stereo_pcm16) % 4)
    samples = struct.unpack(f"<{usable // 2}h", stereo_pcm16[:usable])
    offset = 1 if channel == "right" else 0
    mono = samples[offset::2]
    return struct.pack(f"<{len(mono)}h", *mono)


def measure_pcm16(pcm16: bytes) -> tuple[float, float, float]:
    """Compute DC-removed AC (rms, peak, dbfs) normalized to 0..1 for a PCM16 chunk."""
    if not pcm16 or len(pcm16) % 2:
        return 0.0, 0.0, -96.0
    n = len(pcm16) // 2
    samples = struct.unpack(f"<{n}h", pcm16)
    mean = sum(samples) / n
    energy = 0.0
    peak_ac = 0.0
    for sample in samples:
        centered = sample - mean
        energy += centered * centered
        abs_v = -centered if centered < 0.0 else centered
        if abs_v > peak_ac:
            peak_ac = abs_v
    rms = math.sqrt(energy / n) / 32768.0
    peak = min(1.0, peak_ac / 32768.0)
    dbfs = max(-96.0, 20.0 * math.log10(max(rms, 1e-12)))
    return rms, peak, dbfs


class AdaptiveEnergyVAD:
    """Voice Activity Detector with Silero neural speech backend (auto) + adaptive energy fallback."""

    SILERO_CHUNK_BYTES = 1024  # 512 samples @ 16kHz mono S16_LE (32ms)

    def __init__(self, config: AudioConfig, *, silero_detector: Any | None = None) -> None:
        self.config = config
        self.frame_ms = max(10, int(config.mic_frame_ms))
        self.sample_rate = int(config.mic_sample_rate)
        self.channels = int(config.mic_channels)
        preroll_frames = max(1, int(config.vad_preroll_ms // self.frame_ms))
        self._preroll: deque[bytes] = deque(maxlen=preroll_frames)
        self._noise_floor: float = max(0.002, config.vad_min_rms * 0.4)
        self._in_speech = False
        self._consecutive_voice = 0
        self._silence_frames = 0
        self._speech_chunks: list[bytes] = []
        self._speech_frames = 0
        self._voiced_windows = 0

        self._silence_limit = max(1, int(config.vad_silence_ms // self.frame_ms))
        self._min_speech_frames = max(1, int(config.vad_min_speech_ms // self.frame_ms))
        self._max_speech_frames = max(self._min_speech_frames, int(config.vad_max_speech_ms // self.frame_ms))

        self._silero: Any | None = None
        self._silero_buf = bytearray()
        self._last_speech_prob: float = 0.0
        self._backend = "energy"

        backend_pref = (getattr(config, "vad_backend", "auto") or "auto").strip().lower()
        if silero_detector is not None:
            self._silero = silero_detector
            self._backend = "silero"
        elif backend_pref in ("auto", "silero") and self.sample_rate == 16000 and self.channels == 1:
            try:
                from pysilero_vad import SileroVoiceActivityDetector

                self._silero = SileroVoiceActivityDetector()
                self._backend = "silero"
            except Exception as exc:
                if backend_pref == "silero":
                    logger.warning("无法加载 Silero 神经网络 VAD，回退能量 VAD: %s", exc)
                else:
                    logger.debug("未安装 pysilero_vad，使用能量 VAD: %s", exc)

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    @property
    def threshold(self) -> float:
        if self._silero is not None:
            return max(self.config.vad_min_rms, self._noise_floor * 1.25)
        return max(self.config.vad_min_rms, self._noise_floor * self.config.vad_noise_multiplier)

    @property
    def sustain_threshold(self) -> float:
        ratio = max(0.4, min(1.0, float(getattr(self.config, "vad_sustain_ratio", 0.78))))
        return max(
            self.config.vad_min_rms * ratio,
            self._noise_floor * max(1.15, self.config.vad_noise_multiplier * ratio),
        )

    @property
    def is_speaking(self) -> bool:
        return self._in_speech

    def reset(self, *, reset_neural: bool = False) -> None:
        self._preroll.clear()
        self._in_speech = False
        self._consecutive_voice = 0
        self._silence_frames = 0
        self._speech_chunks.clear()
        self._speech_frames = 0
        self._voiced_windows = 0
        if reset_neural and self._silero is not None:
            self._silero_buf.clear()
            self._last_speech_prob = 0.0
            try:
                self._silero.reset()
            except Exception:
                pass

    def calibrate_noise(self, pcm16: bytes) -> None:
        """Seed ambient noise floor from real microphone frames during post-transient warmup."""
        rms, _, _ = measure_pcm16(pcm16)
        if rms > 0.0:
            self._noise_floor = max(0.001, 0.75 * self._noise_floor + 0.25 * rms)

    def _eval_silero(self, pcm16: bytes) -> tuple[float, bool]:
        """Feed PCM16 bytes into 32ms Silero neural VAD windows; return (max_prob_or_last, evaluated)."""
        assert self._silero is not None
        self._silero_buf.extend(pcm16)
        evaluated = False
        best_prob = self._last_speech_prob
        while len(self._silero_buf) >= self.SILERO_CHUNK_BYTES:
            window = bytes(self._silero_buf[: self.SILERO_CHUNK_BYTES])
            del self._silero_buf[: self.SILERO_CHUNK_BYTES]
            prob = float(self._silero.process_chunk(window))
            self._last_speech_prob = prob
            best_prob = prob if not evaluated else max(best_prob, prob)
            evaluated = True
        return best_prob, evaluated

    def process(self, pcm16: bytes, now: float | None = None, suppressed: bool = False) -> tuple[AudioLevel, SpeechSegment | None]:
        ts = time.time() if now is None else now
        rms, peak, dbfs = measure_pcm16(pcm16)

        if suppressed:
            if self._in_speech or self._consecutive_voice or self._silero_buf or self._last_speech_prob > 0.0:
                self.reset(reset_neural=True)
            level = AudioLevel(
                rms=round(rms, 6),
                peak=round(peak, 6),
                dbfs=round(dbfs, 1),
                noise_floor=round(self._noise_floor, 6),
                threshold=round(self.threshold, 6),
                speaking=False,
                timestamp=ts,
                speech_prob=0.0 if self._silero is not None else None,
            )
            return level, None

        start_thresh = self.threshold
        keep_thresh = self.sustain_threshold
        use_silero = self._silero is not None
        win_prob = 0.0
        win_ran = False
        if use_silero:
            win_prob, win_ran = self._eval_silero(pcm16)
        cur_prob = self._last_speech_prob if use_silero else None
        start_prob = float(getattr(self.config, "vad_speech_prob_start", 0.60))
        sustain_prob = float(getattr(self.config, "vad_speech_prob_sustain", 0.35))

        segment: SpeechSegment | None = None
        if not self._in_speech:
            self._preroll.append(pcm16)
            is_onset = (
                (win_prob >= start_prob and rms >= start_thresh)
                if use_silero
                else (rms >= start_thresh)
            )
            if is_onset:
                self._consecutive_voice += 1
                if self._consecutive_voice >= self.config.vad_start_frames:
                    self._in_speech = True
                    self._silence_frames = 0
                    self._voiced_windows = 1 if use_silero else 0
                    self._speech_chunks = list(self._preroll)
                    self._speech_frames = len(self._speech_chunks)
                    self._preroll.clear()
            else:
                self._consecutive_voice = 0
                # Exponentially track steady ambient noise while idle (ignore impulsive spikes & speech).
                if not use_silero or (self._last_speech_prob < 0.25 and rms < self._noise_floor * 2.5):
                    alpha = 0.05 if rms > self._noise_floor else 0.12
                    self._noise_floor = max(0.001, (1.0 - alpha) * self._noise_floor + alpha * rms)
        else:
            self._speech_chunks.append(pcm16)
            self._speech_frames += 1
            if use_silero and win_ran and win_prob >= 0.50:
                self._voiced_windows += 1
            is_active = (win_prob >= sustain_prob) if use_silero else (rms >= keep_thresh)
            if is_active:
                self._silence_frames = 0
            else:
                self._silence_frames += 1

            ended = self._silence_frames >= self._silence_limit or self._speech_frames >= self._max_speech_frames
            if ended:
                hit_max = self._speech_frames >= self._max_speech_frames and self._silence_frames < self._silence_limit
                # Keep a 250ms trailing tail so final syllables are preserved cleanly.
                keep_tail = min(self._silence_frames, max(0, 250 // self.frame_ms))
                trim = max(0, self._silence_frames - keep_tail)
                useful_chunks = self._speech_chunks[:-trim] if trim > 0 else list(self._speech_chunks)
                active_frames = len(useful_chunks)
                voiced_windows = self._voiced_windows
                self.reset(reset_neural=use_silero)
                min_windows = int(getattr(self.config, "vad_min_speech_chunks", 4)) if use_silero else 0
                if active_frames >= self._min_speech_frames and voiced_windows >= min_windows:
                    raw = b"".join(useful_chunks)
                    seg_rms, seg_peak, seg_dbfs = measure_pcm16(raw)
                    if hit_max and not use_silero:
                        # Continuous 6s energy trigger usually means room noise rose above floor; adapt quickly.
                        self._noise_floor = max(self._noise_floor, seg_rms * 0.85)
                    peak_dbfs = max(-96.0, 20.0 * math.log10(max(seg_peak, 1e-12)))
                    duration_s = len(raw) / float(self.sample_rate * self.channels * 2)
                    clean_pcm = normalize_pcm16_for_asr(raw)
                    segment = SpeechSegment(
                        pcm16=raw,
                        wav_bytes=pcm16_to_wav(clean_pcm, self.sample_rate, self.channels),
                        sample_rate=self.sample_rate,
                        channels=self.channels,
                        duration_s=round(duration_s, 3),
                        peak_dbfs=round(peak_dbfs, 1),
                        rms_dbfs=round(seg_dbfs, 1),
                        captured_at=ts,
                    )

        level = AudioLevel(
            rms=round(rms, 6),
            peak=round(peak, 6),
            dbfs=round(dbfs, 1),
            noise_floor=round(self._noise_floor, 6),
            threshold=round(start_thresh, 6),
            speaking=self._in_speech,
            timestamp=ts,
            speech_prob=round(cur_prob, 3) if cur_prob is not None else None,
        )
        return level, segment


class MicrophoneStream:
    """Continuous HAT microphone capture via ALSA `arecord`, with VAD & raw-frame subscribers."""

    def __init__(
        self,
        config: AudioConfig,
        on_speech: Callable[[SpeechSegment], None] | None = None,
        on_level: Callable[[AudioLevel], None] | None = None,
    ) -> None:
        self.config = config
        self.device = resolve_hat_device(config.voice_device_json, config.alsa_device)
        mode = (config.mic_capture_channel or "mono").strip().lower()
        self._capture_channel = mode if mode in ("right", "left") else "mono"
        self._raw_channels = 2 if self._capture_channel in ("right", "left") else int(config.mic_channels)
        self.frame_bytes = int(config.mic_sample_rate * config.mic_channels * 2 * config.mic_frame_ms // 1000)
        self._raw_frame_bytes = int(config.mic_sample_rate * self._raw_channels * 2 * config.mic_frame_ms // 1000)
        self._vad = AdaptiveEnergyVAD(config)
        self._on_speech = on_speech
        self._on_level = on_level
        self._subscribers: list[Callable[[bytes], None]] = []
        self._sub_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stderr_lines: deque[str] = deque(maxlen=8)
        self._suppress_lock = threading.Lock()
        self._suppress_depth = 0
        self._suppress_until = 0.0
        self._warmup_calibrate_after = 0.0
        self._warmup_until = 0.0
        self._latest_level: AudioLevel | None = None
        self._latest_segment: SpeechSegment | None = None

    @property
    def latest_level(self) -> AudioLevel | None:
        return self._latest_level

    @property
    def latest_segment(self) -> SpeechSegment | None:
        return self._latest_segment

    @property
    def vad_backend(self) -> str:
        return self._vad.backend

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def subscribe(self, callback: Callable[[bytes], None]) -> Callable[[], None]:
        """Subscribe to raw 20ms PCM16 chunks (e.g. for future streaming ASR)."""
        with self._sub_lock:
            self._subscribers.append(callback)

        def unsubscribe() -> None:
            with self._sub_lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return unsubscribe

    def begin_suppress(self) -> None:
        """Pause VAD triggering while the speaker is playing (echo prevention)."""
        with self._suppress_lock:
            self._suppress_depth += 1

    def end_suppress(self, cooldown_s: float | None = None) -> None:
        """Resume VAD after playback finishes + optional acoustic decay cooldown."""
        delay = self.config.post_speak_cooldown_s if cooldown_s is None else max(0.0, cooldown_s)
        with self._suppress_lock:
            self._suppress_depth = max(0, self._suppress_depth - 1)
            self._suppress_until = max(self._suppress_until, time.monotonic() + delay)

    def _is_suppressed(self) -> bool:
        with self._suppress_lock:
            return self._suppress_depth > 0 or time.monotonic() < self._suppress_until

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._open_arecord()
        self._thread = threading.Thread(target=self._loop, name="hat-mic-stream", daemon=True)
        self._thread.start()
        logger.info(
            "HAT 麦克风已接管: device=%s channel=%s rate=%dHz frame=%dms vad=%s",
            self.device,
            self._capture_channel,
            self.config.mic_sample_rate,
            self.config.mic_frame_ms,
            self._vad.backend,
        )

    def stop(self) -> None:
        self._stop_event.set()
        self._close_arecord()
        if self._thread and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
        self._thread = None

    def record_once(self, seconds: float) -> SpeechSegment:
        """Capture a fixed duration directly from HAT microphone (blocking helper for CLI tests)."""
        if seconds <= 0:
            raise ValueError("录音时长必须大于 0")
        chunks: list[bytes] = []
        done = threading.Event()
        target_bytes = int(self.config.mic_sample_rate * self.config.mic_channels * 2 * seconds)
        captured = 0

        def _collect(chunk: bytes) -> None:
            nonlocal captured
            if done.is_set():
                return
            chunks.append(chunk)
            captured += len(chunk)
            if captured >= target_bytes:
                done.set()

        was_running = self.is_running
        unsub = self.subscribe(_collect)
        try:
            if not was_running:
                self.start()
            if not done.wait(timeout=seconds + 3.0):
                raise MicrophoneError("麦克风录音超时，请检查 HAT 声卡连接")
        finally:
            unsub()
            if not was_running:
                self.stop()

        raw = b"".join(chunks)[:target_bytes]
        rms, peak, dbfs = measure_pcm16(raw)
        peak_dbfs = max(-96.0, 20.0 * math.log10(max(peak, 1e-12)))
        return SpeechSegment(
            pcm16=raw,
            wav_bytes=pcm16_to_wav(raw, self.config.mic_sample_rate, self.config.mic_channels),
            sample_rate=self.config.mic_sample_rate,
            channels=self.config.mic_channels,
            duration_s=round(len(raw) / float(self.config.mic_sample_rate * self.config.mic_channels * 2), 3),
            peak_dbfs=round(peak_dbfs, 1),
            rms_dbfs=round(dbfs, 1),
            captured_at=time.time(),
        )

    def _configure_hat_mixer(self) -> None:
        """Apply optimal aic3104 hardware HPF & PGA capture gain when running on HAT."""
        if not self.device.endswith("aic3104"):
            return
        amixer = shutil.which("amixer")
        if not amixer:
            return
        if self.config.mic_enable_hpf:
            subprocess.run(
                [amixer, "-c", "aic3104", "sset", "ADC HPF Cut-off", "0.0045xFs"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        pga = int(self.config.mic_pga_volume)
        if 0 < pga <= 119:
            subprocess.run(
                [amixer, "-c", "aic3104", "cset", "name=PGA Capture Volume", f"{pga},{pga}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )

    def _open_arecord(self) -> None:
        executable = shutil.which("arecord")
        if not executable:
            raise MicrophoneError("系统缺少 arecord 命令，无法接管 ALSA 麦克风")
        try:
            self._configure_hat_mixer()
        except Exception as exc:
            logger.debug("配置 aic3104 麦克风增益/HPF 跳过: %s", exc)
        argv = [
            executable,
            "-q",
            "-D",
            self.device,
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-c",
            str(self._raw_channels),
            "-r",
            str(self.config.mic_sample_rate),
            "--buffer-time=120000",
            "--period-time=20000",
        ]
        self._stderr_lines.clear()
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert proc.stdout is not None and proc.stderr is not None
        os.set_blocking(proc.stdout.fileno(), False)
        self._proc = proc
        if self.config.mic_warmup_s > 0:
            now = time.monotonic()
            with self._suppress_lock:
                self._warmup_calibrate_after = now + min(0.35, self.config.mic_warmup_s * 0.4)
                self._warmup_until = now + self.config.mic_warmup_s
                self._suppress_until = max(self._suppress_until, self._warmup_until)

        def _drain_stderr() -> None:
            try:
                for line in proc.stderr:  # type: ignore[union-attr]
                    text = line.decode("utf-8", errors="replace").strip()
                    if text:
                        self._stderr_lines.append(text[:300])
            except (OSError, ValueError):
                pass

        threading.Thread(target=_drain_stderr, name="hat-mic-stderr", daemon=True).start()

    def _close_arecord(self) -> None:
        proc, self._proc = self._proc, None
        if not proc:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=0.5)
        for stream in (proc.stdout, proc.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass

    def _loop(self) -> None:
        buf = bytearray()
        last_level_emit = 0.0
        while not self._stop_event.is_set():
            proc = self._proc
            if proc is None or proc.stdout is None:
                break
            if proc.poll() is not None:
                if self._stop_event.is_set():
                    break
                detail = "; ".join(self._stderr_lines)
                logger.error("arecord 意外退出 (rc=%s): %s，2 秒后自动重连", proc.returncode, detail)
                self._close_arecord()
                if self._stop_event.wait(2.0):
                    break
                try:
                    self._open_arecord()
                    buf.clear()
                    self._vad.reset()
                except Exception as exc:
                    logger.error("重新打开麦克风失败: %s", exc)
                continue

            ready, _, _ = select.select([proc.stdout], [], [], 0.05)
            if not ready:
                continue
            try:
                chunk = os.read(proc.stdout.fileno(), max(self.frame_bytes * 4, 4096))
            except BlockingIOError:
                continue
            except OSError as exc:
                logger.error("读取麦克风音频流失败: %s", exc)
                continue
            if not chunk:
                continue

            buf.extend(chunk)
            while len(buf) >= self._raw_frame_bytes:
                raw_frame = bytes(buf[: self._raw_frame_bytes])
                del buf[: self._raw_frame_bytes]
                frame = (
                    extract_channel_s16le(raw_frame, self._capture_channel)
                    if self._capture_channel in ("right", "left")
                    else raw_frame
                )
                self._dispatch_frame(frame, last_level_emit)
                now = time.monotonic()
                if now - last_level_emit >= 0.15:
                    last_level_emit = now

    def _dispatch_frame(self, frame: bytes, last_level_emit: float) -> None:
        with self._sub_lock:
            subscribers = list(self._subscribers)
        for cb in subscribers:
            try:
                cb(frame)
            except Exception:
                logger.exception("麦克风原始帧订阅回调异常")

        now_mono = time.monotonic()
        with self._suppress_lock:
            calibrating = self._suppress_depth == 0 and self._warmup_calibrate_after <= now_mono < self._warmup_until
            suppressed = self._suppress_depth > 0 or now_mono < self._suppress_until
        if calibrating:
            self._vad.calibrate_noise(frame)
        level, segment = self._vad.process(frame, suppressed=suppressed)
        self._latest_level = level
        if self._on_level and (time.monotonic() - last_level_emit >= 0.15):
            try:
                self._on_level(level)
            except Exception:
                logger.exception("麦克风电平回调异常")

        if segment is not None:
            self._latest_segment = segment
            logger.info(
                "VAD 检测到语音段: %.2fs (rms=%.1f dBFS, peak=%.1f dBFS)",
                segment.duration_s,
                segment.rms_dbfs,
                segment.peak_dbfs,
            )
            if self.config.vad_enabled and self._on_speech is not None:
                try:
                    self._on_speech(segment)
                except Exception:
                    logger.exception("语音触发回调异常")
