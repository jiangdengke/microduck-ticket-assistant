"""Core orchestration pipeline: Mic VAD -> Camera Capture -> Aliyun Agent -> TTS -> HAT Speaker."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
from typing import Any

from .agent import (
    FlightTicketInfo,
    TicketRecognitionRequest,
    TicketRecognitionResult,
    TicketRecognizer,
    build_ticket_recognizer,
)
from .asr import ASREngine, build_asr_engine, match_keywords
from .config import AppConfig
from .hardware import (
    AudioLevel,
    CameraFrame,
    CameraStream,
    MicrophoneStream,
    SpeakerPlayer,
    SpeechSegment,
    build_soft_ack_tone_pcm16,
)
from .lounge import LoungeDistanceCatalog, extract_gate_from_text
from .tts import TTSEngine, build_tts_engine

logger = logging.getLogger(__name__)


@dataclass
class RunRecord:
    """Summary of one end-to-end ticket recognition run."""

    trigger_source: str
    started_at: float
    finished_at: float
    frame_count: int
    audio_bytes: int
    result: TicketRecognitionResult
    spoken_text: str
    speak_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger_source": self.trigger_source,
            "started_at": round(self.started_at, 3),
            "finished_at": round(self.finished_at, 3),
            "elapsed_ms": round((self.finished_at - self.started_at) * 1000),
            "frame_count": self.frame_count,
            "audio_bytes": self.audio_bytes,
            "result": self.result.to_dict(),
            "spoken_text": self.spoken_text,
            "speak_error": self.speak_error,
        }


@dataclass
class PipelineState:
    phase: str = "idle"  # idle | listening | capturing | recognizing | speaking | error
    last_error: str = ""
    last_run: RunRecord | None = None
    run_count: int = 0
    last_transcript: str = ""
    last_keyword: str = ""
    last_transcript_at: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class TicketAssistantPipeline:
    """Coordinates HAT microphone, ASR keyword gate, mediad camera, ticket agent, TTS, and HAT speaker."""

    def __init__(
        self,
        config: AppConfig,
        *,
        microphone: MicrophoneStream | None = None,
        camera: CameraStream | None = None,
        speaker: SpeakerPlayer | None = None,
        recognizer: TicketRecognizer | None = None,
        asr: ASREngine | None = None,
        tts: TTSEngine | None = None,
    ) -> None:
        self.config = config
        self.microphone = microphone or MicrophoneStream(config.audio, on_speech=self._on_voice_segment)
        self.camera = camera or CameraStream(config.camera)
        self.speaker = speaker or SpeakerPlayer(config.audio)
        self.recognizer = recognizer or build_ticket_recognizer(config.agent)
        self.asr = asr if asr is not None else build_asr_engine(config.asr)
        self.tts = tts or build_tts_engine(config.tts)
        self.lounge_catalog: LoungeDistanceCatalog | None = (
            LoungeDistanceCatalog.from_file(
                config.lounge.data_path or None,
                current_lounge=config.lounge.current_lounge,
                walk_speed_m_per_min=config.lounge.walk_speed_m_per_min,
            )
            if config.lounge.enabled
            else None
        )

        self._state_lock = threading.Lock()
        self._state = PipelineState()
        self._busy_lock = threading.Lock()
        self._asr_lock = threading.Lock()
        self._prompt_cache_lock = threading.Lock()
        self._prompt_audio_cache: tuple[str, Any] | None = None
        self._ack_tone_pcm: bytes = build_soft_ack_tone_pcm16(
            sample_rate=config.audio.speaker_sample_rate,
            volume=config.voice_ack_cue_volume,
        )
        self._last_trigger_mono = 0.0
        self._started = False

    def start(self, enable_microphone: bool = True) -> None:
        """Start camera stream manager and (optionally) HAT microphone VAD listener."""
        if self._started:
            return
        self.camera.start()
        if enable_microphone:
            self.microphone.start()
            self._set_phase("listening")
        else:
            self._set_phase("idle")
        self._started = True
        if self.config.announce_before_scan and self.config.scanning_prompt_text:
            threading.Thread(
                target=self._warm_prompt_cache,
                args=(self.config.scanning_prompt_text,),
                name="ticket-prompt-warmup",
                daemon=True,
            ).start()

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        self.speaker.stop_current()
        self.microphone.stop()
        self.camera.stop()
        self._set_phase("idle")

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            phase = self._state.phase
            last_error = self._state.last_error
            last_run = self._state.last_run.to_dict() if self._state.last_run else None
            run_count = self._state.run_count
            last_transcript = self._state.last_transcript
            last_keyword = self._state.last_keyword
            last_transcript_at = self._state.last_transcript_at
        level: AudioLevel | None = self.microphone.latest_level
        frame: CameraFrame | None = self.camera.latest_frame
        return {
            "running": self._started,
            "phase": phase,
            "run_count": run_count,
            "last_error": last_error,
            "last_run": last_run,
            "microphone": {
                "running": self.microphone.is_running,
                "device": self.microphone.device,
                "vad_enabled": self.config.audio.vad_enabled,
                "vad_backend": getattr(self.microphone, "vad_backend", "energy"),
                "level": (
                    {
                        "rms": level.rms,
                        "dbfs": level.dbfs,
                        "noise_floor": level.noise_floor,
                        "threshold": level.threshold,
                        "speaking": level.speaking,
                        "speech_prob": level.speech_prob,
                    }
                    if level
                    else None
                ),
            },
            "camera": {
                "keep_alive": self.config.camera.keep_alive,
                "capture_status": self.camera.capture_status(),
                "latest_frame": (
                    {
                        "width": frame.width,
                        "height": frame.height,
                        "bytes": len(frame.png_bytes),
                        "captured_at": round(frame.captured_at, 3),
                    }
                    if frame
                    else None
                ),
            },
            "agent": {
                "active_mode": (
                    self.recognizer.active_mode()
                    if hasattr(self.recognizer, "active_mode")
                    else self.config.agent.provider
                ),
                "has_api_key": bool(self.config.agent.api_key),
                "has_app_id": bool(self.config.agent.app_id),
            },
            "asr": {
                "enabled": self.asr is not None,
                "provider": self.asr.name if self.asr else "disabled",
                "keyword_required": self.config.asr.keyword_required,
                "keywords": list(self.config.asr.keywords),
                "last_transcript": last_transcript,
                "last_keyword": last_keyword,
                "last_transcript_at": round(last_transcript_at, 3) if last_transcript_at else None,
            },
            "tts": {"provider": self.tts.name},
            "lounge": {
                "enabled": self.lounge_catalog is not None,
                "current_lounge": self.lounge_catalog.current_lounge if self.lounge_catalog else "disabled",
                "lounges": self.lounge_catalog.lounge_ids if self.lounge_catalog else [],
                "gate_count": self.lounge_catalog.gate_count if self.lounge_catalog else 0,
            },
            "config": self.config.to_dict(),
        }

    def speak_text(self, text: str) -> None:
        """Synthesize text via configured TTS engine and play out of HAT speaker (with mic echo suppression)."""
        cleaned = " ".join((text or "").split())
        if not cleaned:
            return
        prev_phase = self._get_phase()
        self._set_phase("speaking")
        self.microphone.begin_suppress()
        try:
            audio = self.tts.synthesize(cleaned)
            self.speaker.play_audio(
                audio.data,
                audio.format,
                sample_rate=audio.sample_rate,
                channels=audio.channels,
            )
        finally:
            self.microphone.end_suppress()
            self._set_phase("listening" if self.microphone.is_running else prev_phase if prev_phase != "speaking" else "idle")

    def _get_or_synthesize_prompt(self, text: str) -> Any | None:
        cleaned = " ".join((text or "").split())
        if not cleaned:
            return None
        with self._prompt_cache_lock:
            cached = self._prompt_audio_cache
            if cached is not None and cached[0] == cleaned:
                return cached[1]
            audio = self.tts.synthesize(cleaned)
            self._prompt_audio_cache = (cleaned, audio)
            return audio

    def _warm_prompt_cache(self, text: str) -> None:
        try:
            audio = self._get_or_synthesize_prompt(text)
            if audio is not None:
                logger.info("提示语 TTS 缓存预热完成 (%d bytes)", len(audio.data))
        except Exception as exc:
            logger.debug("提示语 TTS 预热跳过（首次触发时会自动重试）: %s", exc)

    def _play_cached_prompt(self, text: str) -> None:
        """Synthesize prompt once and reuse cached audio bytes for instant zero-latency feedback."""
        audio = self._get_or_synthesize_prompt(text)
        if audio is None:
            return
        self.microphone.begin_suppress()
        try:
            self.speaker.play_audio(
                audio.data,
                audio.format,
                sample_rate=audio.sample_rate,
                channels=audio.channels,
            )
        finally:
            self.microphone.end_suppress()

    def trigger_ticket_scan(
        self,
        *,
        trigger_source: str = "manual",
        audio_wav: bytes | None = None,
        user_prompt: str | None = None,
        demo: bool = False,
        announce: bool | None = None,
    ) -> RunRecord:
        """Execute one full flow: immediate camera capture (parallel with cached prompt) -> Agent -> TTS -> Speaker."""
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("当前正在执行机票识别或播报，请稍后再试")

        started_at = time.time()
        announce_thread: threading.Thread | None = None
        try:
            self._last_trigger_mono = time.monotonic()
            should_announce = self.config.announce_before_scan if announce is None else announce
            if should_announce and self.config.scanning_prompt_text:
                prompt_text = self.config.scanning_prompt_text

                def _announce() -> None:
                    try:
                        self._play_cached_prompt(prompt_text)
                    except Exception as exc:
                        logger.warning("开始提示语播报失败（继续识别）: %s", exc)

                announce_thread = threading.Thread(target=_announce, name="ticket-prompt-announce", daemon=True)
                announce_thread.start()

            # 1. Capture upright PNG frame(s) IMMEDIATELY (do not wait for prompt speech to finish)
            self._set_phase("capturing")
            frames = self.camera.capture_burst()
            self._maybe_save_artifacts(frames, audio_wav, started_at)

            # 2. Extract flight ticket info via Aliyun Agent / Qwen-VL
            self._set_phase("recognizing")
            request = TicketRecognitionRequest(
                frames=frames,
                trigger_source=trigger_source,
                audio_wav=audio_wav,
                user_prompt=user_prompt or "请从相机画面中提取机票或登机牌信息。",
                metadata={"demo": demo},
            )
            result = self.recognizer.recognize(request)
            spoken_text = self._enrich_with_lounge_distance(result)

            # Ensure initial announcement finished before speaking the final ticket result
            if announce_thread is not None:
                announce_thread.join(timeout=15.0)
                if announce_thread.is_alive():
                    self.speaker.stop_current()
                    announce_thread.join(timeout=2.0)

            # 3. Synthesize speech via TTS and play out of HAT speaker
            speak_error = ""
            try:
                self.speak_text(spoken_text)
            except Exception as exc:
                speak_error = str(exc)
                logger.exception("TTS 或扬声器播报失败: %s", exc)

            record = RunRecord(
                trigger_source=trigger_source,
                started_at=started_at,
                finished_at=time.time(),
                frame_count=len(frames),
                audio_bytes=len(audio_wav) if audio_wav else 0,
                result=result,
                spoken_text=spoken_text,
                speak_error=speak_error,
            )
            with self._state_lock:
                self._state.last_run = record
                self._state.run_count += 1
                self._state.last_error = speak_error or result.error
            self._set_phase("listening" if self.microphone.is_running else "idle")
            return record
        except Exception as exc:
            if announce_thread is not None:
                announce_thread.join(timeout=2.0)
            with self._state_lock:
                self._state.last_error = str(exc)
            self._set_phase("error")
            raise
        finally:
            self._busy_lock.release()

    def _enrich_with_lounge_distance(self, result: TicketRecognitionResult) -> str:
        """Append exact lounge-to-gate walking distance & time when the gate matches our catalog."""
        base_speech = result.resolved_speech_text()
        if not result.recognized or self.lounge_catalog is None:
            return base_speech

        raw_gate = (result.ticket.gate if result.ticket else "") or extract_gate_from_text(base_speech)
        if not raw_gate:
            return base_speech

        info = self.lounge_catalog.lookup_gate(raw_gate)
        if info is None:
            return base_speech

        if result.ticket is None:
            result.ticket = FlightTicketInfo(gate=info.target)
        result.ticket.extra["lounge_distance"] = info.to_dict()
        logger.info(
            "已附加休息室测距信息: %s -> %s (%d米, 约%d分钟)",
            info.spoken_lounge_name,
            info.target,
            info.distance_m,
            info.walk_minutes,
        )

        # Avoid duplicating if the upstream agent already spoke exact lounge meters.
        if "米" in base_speech and ("休息室" in base_speech or "步行" in base_speech):
            return base_speech

        clause = self.lounge_catalog.format_for_speech(info)
        trimmed = base_speech.rstrip()
        if trimmed and trimmed[-1] not in "。！？.!?":
            trimmed += "。"
        enriched = f"{trimmed}{clause}"
        result.speech_text = enriched
        return enriched

    def _play_voice_ack_cue(self) -> None:
        """Play a very gentle ~95ms chime so the user immediately knows speech was captured."""
        if not self._ack_tone_pcm:
            return
        self.microphone.begin_suppress()
        try:
            self.speaker.play_audio(
                self._ack_tone_pcm,
                "pcm",
                sample_rate=self.config.audio.speaker_sample_rate,
                channels=1,
            )
        finally:
            self.microphone.end_suppress(cooldown_s=0.35)

    def _on_voice_segment(self, segment: SpeechSegment) -> None:
        """Triggered by MicrophoneStream VAD; applies ASR keyword filtering before scanning."""
        now = time.monotonic()
        if now - self._last_trigger_mono < self.config.trigger_cooldown_s:
            logger.debug("语音触发处于冷却期，忽略本次语音段 (%.2fs)", segment.duration_s)
            return
        if self._busy_lock.locked():
            logger.debug("业务流程执行中，忽略重叠语音触发")
            return

        def _worker() -> None:
            if not self._asr_lock.acquire(blocking=False):
                logger.debug("上一句语音仍在转写，忽略重叠片段")
                return
            cue_thread: threading.Thread | None = None
            try:
                user_prompt: str | None = None
                trigger_source = "voice_vad"

                if self.config.asr.keyword_required:
                    if self.asr is None:
                        logger.warning("已开启关键词触发，但未配置 ASR 密钥，忽略本次语音触发")
                        return
                    if self.config.voice_ack_cue_enabled:
                        def _cue() -> None:
                            try:
                                self._play_voice_ack_cue()
                            except Exception as exc:
                                logger.debug("收音提示音播放跳过: %s", exc)

                        cue_thread = threading.Thread(target=_cue, name="ticket-voice-ack-cue", daemon=True)
                        cue_thread.start()

                    asr_res = self.asr.transcribe(segment.wav_bytes)
                    transcript = asr_res.text.strip()
                    matched = match_keywords(transcript, self.config.asr.keywords)
                    with self._state_lock:
                        self._state.last_transcript = transcript
                        self._state.last_keyword = matched or ""
                        self._state.last_transcript_at = time.time()
                    if not matched:
                        logger.info(
                            "语音转写未命中关键词，忽略 (%dms): %r",
                            asr_res.latency_ms,
                            transcript or "(空)",
                        )
                        return
                    logger.info(
                        "语音转写命中关键词 [%s] (%dms): %r -> 触发机票识别",
                        matched,
                        asr_res.latency_ms,
                        transcript,
                    )
                    trigger_source = f"voice_keyword:{matched}"
                    user_prompt = f"用户语音指令：「{transcript}」。请从相机画面中提取机票或登机牌信息并简短中文播报。"

                if cue_thread is not None:
                    cue_thread.join(timeout=1.5)

                record = self.trigger_ticket_scan(
                    trigger_source=trigger_source,
                    audio_wav=segment.wav_bytes,
                    user_prompt=user_prompt,
                )
                logger.info("语音触发识别完成: %s", record.spoken_text)
            except Exception as exc:
                logger.error("语音触发流程失败: %s", exc)
            finally:
                if cue_thread is not None:
                    cue_thread.join(timeout=1.0)
                self._asr_lock.release()

        threading.Thread(target=_worker, name="ticket-voice-trigger", daemon=True).start()

    def _maybe_save_artifacts(self, frames: list[CameraFrame], audio_wav: bytes | None, ts: float) -> None:
        if not self.config.save_artifacts_dir:
            return
        out_dir = Path(self.config.save_artifacts_dir)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(ts))
            for i, frame in enumerate(frames):
                (out_dir / f"{stamp}-frame{i + 1}.png").write_bytes(frame.png_bytes)
            if audio_wav:
                (out_dir / f"{stamp}-voice.wav").write_bytes(audio_wav)
        except OSError as exc:
            logger.warning("保存调试帧/录音失败: %s", exc)

    def _set_phase(self, phase: str) -> None:
        with self._state_lock:
            self._state.phase = phase

    def _get_phase(self) -> str:
        with self._state_lock:
            return self._state.phase
