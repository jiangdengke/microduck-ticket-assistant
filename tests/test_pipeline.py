"""Unit tests for VAD, FlightTicketInfo, Pipeline, and HTTP server (stdlib only)."""
from __future__ import annotations

import json
import math
import struct
import threading
import time
import unittest
import urllib.request
import zlib

from ticket_assistant.agent import (
    AliyunAgentTicketRecognizer,
    FlightTicketInfo,
    TicketRecognitionRequest,
    TicketRecognitionResult,
    TicketRecognizer,
)
from ticket_assistant.asr import ASREngine, ASRResult, AliyunOmniASREngine, match_keywords
from ticket_assistant.config import AppConfig
from ticket_assistant.hardware.camera import CameraFrame, parse_png_size
from ticket_assistant.hardware.microphone import AdaptiveEnergyVAD, AudioLevel, SpeechSegment, pcm16_to_wav
from ticket_assistant.pipeline import TicketAssistantPipeline
from ticket_assistant.server import ControlHTTPServer
from ticket_assistant.tts import MockToneTTSEngine, build_tts_engine


def _make_minimal_png(width: int = 16, height: int = 12) -> bytes:
    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x80\x80\x80" * width for _ in range(height))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


def _sine_pcm16(amp: float, duration_ms: int = 20, rate: int = 16000) -> bytes:
    n = rate * duration_ms // 1000
    samples = [int(amp * 32767 * math.sin(2.0 * math.pi * 440.0 * i / rate)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


class _FakeMic:
    def __init__(self) -> None:
        self.device = "plughw:fake"
        self.is_running = False
        self.latest_level = AudioLevel(0.01, 0.02, -40.0, 0.005, 0.018, False, time.time())
        self.latest_segment: SpeechSegment | None = None
        self.suppress_events: list[str] = []

    def start(self) -> None:
        self.is_running = True

    def stop(self) -> None:
        self.is_running = False

    def begin_suppress(self) -> None:
        self.suppress_events.append("begin")

    def end_suppress(self, cooldown_s: float | None = None) -> None:
        self.suppress_events.append("end")


class _FakeCamera:
    def __init__(self) -> None:
        self.png = _make_minimal_png(32, 24)
        self.latest_frame: CameraFrame | None = None
        self.captures = 0

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def capture_status(self) -> dict[str, object]:
        return {"active": True, "status": "active", "error": None}

    def capture_png(self) -> CameraFrame:
        self.captures += 1
        frame = CameraFrame(png_bytes=self.png, width=32, height=24, captured_at=time.time())
        self.latest_frame = frame
        return frame

    def capture_burst(self, count: int | None = None, interval_s: float | None = None) -> list[CameraFrame]:
        return [self.capture_png() for _ in range(count or 2)]


class _FakeSpeaker:
    def __init__(self) -> None:
        self.played: list[tuple[str, int]] = []

    def stop_current(self) -> None:
        pass

    def play_audio(self, data: bytes, fmt: str, sample_rate: int | None = None, channels: int | None = None) -> None:
        self.played.append((fmt, len(data)))


class _CustomRecognizer(TicketRecognizer):
    def __init__(self) -> None:
        self.requests: list[TicketRecognitionRequest] = []

    def recognize(self, request: TicketRecognitionRequest) -> TicketRecognitionResult:
        self.requests.append(request)
        ticket = FlightTicketInfo(
            passenger_name="李女士",
            airline="中国国航",
            flight_number="CA1502",
            departure_airport="北京首都",
            arrival_airport="上海虹桥",
            terminal="T3",
            gate="C18",
            boarding_time="09点30分",
            seat="12C",
        )
        return TicketRecognitionResult(recognized=True, ticket=ticket, provider="test_agent")


class TicketAssistantTests(unittest.TestCase):
    def test_png_size_validation(self) -> None:
        png = _make_minimal_png(64, 48)
        self.assertEqual(parse_png_size(png), (64, 48))

    def test_dc_offset_is_removed_from_mic_rms(self) -> None:
        from ticket_assistant.hardware.microphone import measure_pcm16

        # Constant -12000 DC offset with zero AC signal should report ~0 RMS / -96 dBFS
        dc_only = struct.pack("<320h", *([-12000] * 320))
        rms, peak, dbfs = measure_pcm16(dc_only)
        self.assertAlmostEqual(rms, 0.0, places=6)
        self.assertAlmostEqual(peak, 0.0, places=6)
        self.assertLessEqual(dbfs, -90.0)

    def test_extract_right_channel_recovers_full_mic_signal(self) -> None:
        from ticket_assistant.hardware.microphone import extract_channel_s16le

        # Stereo frames: Left=0 (unwired on aic3104), Right=[1000, -2000, 3000, -4000]
        stereo = struct.pack("<8h", 0, 1000, 0, -2000, 0, 3000, 0, -4000)
        right = extract_channel_s16le(stereo, "right")
        left = extract_channel_s16le(stereo, "left")
        self.assertEqual(struct.unpack("<4h", right), (1000, -2000, 3000, -4000))
        self.assertEqual(struct.unpack("<4h", left), (0, 0, 0, 0))

    def test_vad_detects_speech_segment_and_respects_suppression(self) -> None:
        cfg = AppConfig().audio
        cfg.vad_backend = "energy"
        cfg.vad_start_frames = 3
        cfg.vad_silence_ms = 200
        cfg.vad_min_speech_ms = 120
        vad = AdaptiveEnergyVAD(cfg)

        quiet = _sine_pcm16(0.001, 20)
        loud = _sine_pcm16(0.25, 20)

        # Warm up ambient floor
        for _ in range(10):
            _, seg = vad.process(quiet)
            self.assertIsNone(seg)

        # Suppressed speech must never trigger
        for _ in range(15):
            _, seg = vad.process(loud, suppressed=True)
            self.assertIsNone(seg)
            self.assertFalse(vad.is_speaking)

        # Unsuppressed speech followed by silence emits one valid WAV segment
        emitted: list[SpeechSegment] = []
        for _ in range(15):  # 300ms voice
            _, seg = vad.process(loud)
            if seg:
                emitted.append(seg)
        for _ in range(15):  # 300ms silence -> triggers end
            _, seg = vad.process(quiet)
            if seg:
                emitted.append(seg)

        self.assertEqual(len(emitted), 1)
        self.assertGreater(emitted[0].duration_s, 0.2)
        self.assertTrue(emitted[0].wav_bytes.startswith(b"RIFF"))

    def test_vad_hysteresis_keeps_soft_syllables_without_chopping(self) -> None:
        cfg = AppConfig().audio
        cfg.vad_backend = "energy"
        cfg.vad_min_rms = 0.013
        cfg.vad_sustain_ratio = 0.72
        cfg.vad_start_frames = 3
        cfg.vad_silence_ms = 200
        cfg.vad_min_speech_ms = 200
        vad = AdaptiveEnergyVAD(cfg)

        noise = _sine_pcm16(0.005, 20)
        onset = _sine_pcm16(0.030, 20)   # rms ~0.021 > 0.013 start threshold
        soft = _sine_pcm16(0.016, 20)    # rms ~0.0113: below 0.013 start, above 0.0094 sustain!

        for _ in range(10):
            vad.process(noise)
        for _ in range(5):
            vad.process(onset)
        self.assertTrue(vad.is_speaking)
        # 20 frames (400ms) of soft syllables must stay in speech without ending!
        for _ in range(20):
            _, seg = vad.process(soft)
            self.assertIsNone(seg)
            self.assertTrue(vad.is_speaking)
        emitted = []
        for _ in range(15):
            _, seg = vad.process(noise)
            if seg:
                emitted.append(seg)
        self.assertEqual(len(emitted), 1)
        self.assertGreaterEqual(emitted[0].duration_s, 0.5)

    def test_ticket_speech_formatting(self) -> None:
        ticket = FlightTicketInfo(
            passenger_name="王先生",
            airline="南方航空",
            flight_number="CZ3524",
            departure_airport="上海虹桥",
            arrival_airport="广州白云",
            terminal="T2",
            gate="B08",
            boarding_time="16点10分",
            seat="22F",
        )
        text = ticket.to_speech_text()
        for expected in ("尊敬的王先生旅客您好", "南方航空CZ3524", "T2航站楼", "登机口B08", "16点10分"):
            self.assertIn(expected, text)
        for forbidden in ("上海虹桥", "广州白云", "飞往", "22F", "座位"):
            self.assertNotIn(forbidden, text)

        # Airline prefix already present in flight_number should not be duplicated
        dup = FlightTicketInfo(passenger_name="JOHN DOE", airline="AC", flight_number="AC 2505", gate="H22", boarding_time="07:45")
        dup_text = dup.to_speech_text()
        self.assertIn("尊敬的JOHN DOE旅客您好", dup_text)
        self.assertIn("您乘坐的是AC 2505航班", dup_text)
        self.assertIn("登机时间为7点45分", dup_text)
        self.assertNotIn("ACAC", dup_text)

        # Compact 4-digit IATA time like "1810" / "1900" / "0705" should be spoken naturally
        from ticket_assistant.agent import format_spoken_time

        self.assertEqual(format_spoken_time("1810"), "18点10分")
        self.assertEqual(format_spoken_time("1900"), "19点整")
        self.assertEqual(format_spoken_time("0705"), "7点05分")
        self.assertEqual(format_spoken_time("07:45"), "7点45分")
        self.assertEqual(format_spoken_time("2:30 PM"), "14点30分")
        self.assertEqual(format_spoken_time("21FEB 1810"), "18点10分")
        self.assertEqual(format_spoken_time("待定"), "待定")

        cz = FlightTicketInfo(
            passenger_name="陈女士",
            airline="南方航空",
            flight_number="CZ3999",
            terminal="T2",
            gate="7",
            boarding_time="1810",
            seat="50B",
        )
        self.assertEqual(
            cz.to_speech_text(),
            "尊敬的陈女士旅客您好，您乘坐的是南方航空CZ3999航班，T2航站楼，登机口7，登机时间为18点10分。",
        )

    def test_aliyun_placeholder_and_demo_mode(self) -> None:
        cfg = AppConfig().agent
        recognizer = AliyunAgentTicketRecognizer(cfg)
        frame = CameraFrame(png_bytes=_make_minimal_png(), width=16, height=12, captured_at=time.time())

        self.assertEqual(recognizer.active_mode(), "placeholder")
        res = recognizer.recognize(TicketRecognitionRequest(frames=[frame]))
        self.assertTrue(res.is_placeholder)
        self.assertFalse(res.recognized)
        self.assertIn("尚未配置阿里云百炼密钥", res.resolved_speech_text())

        demo_res = recognizer.recognize(TicketRecognitionRequest(frames=[frame], metadata={"demo": True}))
        self.assertTrue(demo_res.is_placeholder)
        self.assertTrue(demo_res.recognized)
        self.assertEqual(demo_res.ticket.flight_number, "MU5101")  # type: ignore[union-attr]
        self.assertIn("MU5101", demo_res.resolved_speech_text())

    def test_aliyun_bailian_app_api_request_and_json_parse(self) -> None:
        captured: dict[str, object] = {}

        def _fake_post(url: str, headers: dict[str, str], payload: dict[str, object], timeout_s: float) -> dict[str, object]:
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = payload
            return {
                "request_id": "req-123",
                "output": {
                    "text": '```json\n{"recognized": true, "航班号": "HO1251", "出发机场": "上海浦东", "到达机场": "深圳宝安", "登机口": "D203", "座位号": "11A", "speech_text": "从上海浦东飞往深圳宝安，座位11A"}\n```'
                },
            }

        cfg = AppConfig().agent
        cfg.api_key = "sk-test-key"
        cfg.app_id = "app-9988"
        cfg.workspace_id = "ws-01"
        recognizer = AliyunAgentTicketRecognizer(cfg, http_post=_fake_post)
        self.assertEqual(recognizer.active_mode(), "aliyun_app")

        frame = CameraFrame(png_bytes=_make_minimal_png(), width=16, height=12, captured_at=time.time())
        res = recognizer.recognize(TicketRecognitionRequest(frames=[frame], user_prompt="提取机票"))

        self.assertEqual(captured["url"], "https://dashscope.aliyuncs.com/api/v1/apps/app-9988/completion")
        headers = captured["headers"]
        assert isinstance(headers, dict)
        self.assertEqual(headers["Authorization"], "Bearer sk-test-key")
        self.assertEqual(headers["X-DashScope-WorkSpace"], "ws-01")
        payload = captured["payload"]
        assert isinstance(payload, dict)
        img_list = payload["input"]["image_list"]  # type: ignore[index]
        self.assertEqual(len(img_list), 1)
        self.assertTrue(img_list[0].startswith("data:image/png;base64,"))

        self.assertTrue(res.recognized)
        self.assertFalse(res.is_placeholder)
        self.assertEqual(res.provider, "aliyun_bailian_app")
        self.assertEqual(res.ticket.flight_number, "HO1251")  # type: ignore[union-attr]
        self.assertEqual(res.ticket.gate, "D203")  # type: ignore[union-attr]
        self.assertIn("尊敬的旅客您好", res.resolved_speech_text())
        self.assertIn("HO1251", res.resolved_speech_text())
        self.assertIn("D203", res.resolved_speech_text())
        for forbidden in ("上海浦东", "深圳宝安", "11A", "座位"):
            self.assertNotIn(forbidden, res.resolved_speech_text())

    def test_aliyun_qwen_vl_fallback_and_plain_text_reply(self) -> None:
        captured: dict[str, object] = {}

        def _fake_post(url: str, headers: dict[str, str], payload: dict[str, object], timeout_s: float) -> dict[str, object]:
            captured["url"] = url
            captured["payload"] = payload
            return {
                "choices": [
                    {"message": {"content": "**航班 MU5101**，请前往 **T2 航站楼 A12 登机口** 登机。"}}
                ]
            }

        cfg = AppConfig().agent
        cfg.api_key = "sk-only-key"
        cfg.app_id = ""
        recognizer = AliyunAgentTicketRecognizer(cfg, http_post=_fake_post)
        self.assertEqual(recognizer.active_mode(), "aliyun_vl")

        frame = CameraFrame(png_bytes=_make_minimal_png(), width=16, height=12, captured_at=time.time())
        res = recognizer.recognize(TicketRecognitionRequest(frames=[frame]))
        self.assertEqual(captured["url"], cfg.vl_endpoint)
        self.assertTrue(res.recognized)
        self.assertEqual(res.resolved_speech_text(), "航班 MU5101，请前往 T2 航站楼 A12 登机口 登机。")

    def test_dotenv_loading(self) -> None:
        import os
        import tempfile
        from pathlib import Path
        from ticket_assistant.config import load_config

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("DASHSCOPE_API_KEY=sk-from-dotenv\nALIYUN_AGENT_APP_ID=app-from-dotenv\n", encoding="utf-8")
            old_k = os.environ.pop("DASHSCOPE_API_KEY", None)
            old_a = os.environ.pop("ALIYUN_AGENT_APP_ID", None)
            try:
                cfg = load_config(env_file=env_file)
                self.assertEqual(cfg.agent.api_key, "sk-from-dotenv")
                self.assertEqual(cfg.agent.app_id, "app-from-dotenv")
                self.assertEqual(cfg.tts.aliyun_api_key, "sk-from-dotenv")
            finally:
                os.environ.pop("DASHSCOPE_API_KEY", None)
                os.environ.pop("ALIYUN_AGENT_APP_ID", None)
                if old_k is not None:
                    os.environ["DASHSCOPE_API_KEY"] = old_k
                if old_a is not None:
                    os.environ["ALIYUN_AGENT_APP_ID"] = old_a

    def test_keyword_matching_and_sse_asr_parsing(self) -> None:
        kws = ["机票", "登机牌", "boarding pass"]
        self.assertEqual(match_keywords("帮我看一下这张机票。", kws), "机票")
        self.assertEqual(match_keywords("Check my Boarding Pass!", kws), "boarding pass")
        self.assertIsNone(match_keywords("今天中午吃什么呢？", kws))

        def _fake_sse(url: str, headers: dict[str, str], payload: dict[str, object], timeout_s: float) -> str:
            return (
                'data: {"choices":[{"delta":{"content":"帮我看"}}]}\n'
                'data: {"choices":[{"delta":{"content":"这张登机牌。"}}]}\n'
                'data: [DONE]\n'
            )

        cfg = AppConfig().asr
        cfg.api_key = "sk-test"
        engine = AliyunOmniASREngine(cfg, http_post=_fake_sse)
        res = engine.transcribe(b"RIFFfakewav")
        self.assertEqual(res.text, "帮我看这张登机牌。")

    def test_voice_keyword_gate_ignores_chatter_and_triggers_on_keyword(self) -> None:
        class _FakeASR(ASREngine):
            name = "fake_asr"

            def __init__(self, texts: list[str]) -> None:
                self._texts = list(texts)

            def transcribe(self, wav_bytes: bytes) -> ASRResult:
                return ASRResult(text=self._texts.pop(0), provider="fake", latency_ms=10)

        cfg = AppConfig()
        cfg.announce_before_scan = False
        cfg.voice_ack_cue_enabled = True
        cfg.trigger_cooldown_s = 0.0
        cfg.tts.provider = "mock"
        cfg.asr.keyword_required = True
        cfg.asr.keywords = ["机票", "登机牌"]

        mic = _FakeMic()
        cam = _FakeCamera()
        spk = _FakeSpeaker()
        rec = _CustomRecognizer()
        asr = _FakeASR(["今天天气不错", "帮我查一下机票登机口"])
        pipeline = TicketAssistantPipeline(
            cfg,
            microphone=mic,  # type: ignore[arg-type]
            camera=cam,      # type: ignore[arg-type]
            speaker=spk,     # type: ignore[arg-type]
            recognizer=rec,
            asr=asr,
            tts=build_tts_engine(cfg.tts),
        )
        pipeline.start(enable_microphone=True)
        try:
            seg = SpeechSegment(b"\x00\x00", b"RIFFwav", 16000, 1, 1.0, -20.0, -25.0, time.time())
            # 1) Non-keyword speech -> plays soft ack cue only, no camera capture, no TTS reply
            pipeline._on_voice_segment(seg)
            deadline = time.monotonic() + 2.0
            while pipeline.status()["asr"]["last_transcript"] != "今天天气不错" and time.monotonic() < deadline:
                time.sleep(0.02)
            time.sleep(0.1)
            self.assertEqual(cam.captures, 0)
            self.assertEqual(len(spk.played), 1)  # soft PCM ack chime
            self.assertEqual(spk.played[0][0], "pcm")
            self.assertEqual(pipeline.status()["asr"]["last_keyword"], "")

            # 2) Keyword speech -> soft ack cue + camera + recognizer with user's transcript + TTS speaker
            pipeline._on_voice_segment(seg)
            deadline = time.monotonic() + 2.0
            while pipeline.status()["run_count"] < 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(pipeline.status()["run_count"], 1)
            self.assertEqual(pipeline.status()["asr"]["last_keyword"], "机票")
            self.assertEqual(cam.captures, 2)
            self.assertEqual(len(spk.played), 3)  # 1st cue + 2nd cue + final TTS speech
            self.assertIn("帮我查一下机票登机口", rec.requests[0].user_prompt)
        finally:
            pipeline.stop()

    def test_full_pipeline_echo_suppression_and_http_control(self) -> None:
        cfg = AppConfig()
        cfg.announce_before_scan = True
        cfg.server.host = "127.0.0.1"
        cfg.server.port = 0  # OS-assigned ephemeral port
        cfg.tts.provider = "mock"

        mic = _FakeMic()
        cam = _FakeCamera()
        spk = _FakeSpeaker()
        rec = _CustomRecognizer()
        pipeline = TicketAssistantPipeline(
            cfg,
            microphone=mic,  # type: ignore[arg-type]
            camera=cam,      # type: ignore[arg-type]
            speaker=spk,     # type: ignore[arg-type]
            recognizer=rec,
            tts=build_tts_engine(cfg.tts),
        )
        pipeline.start(enable_microphone=True)
        server = ControlHTTPServer(cfg.server, pipeline)
        server.start()
        try:
            host, port = server.bound_address  # type: ignore[misc]
            base = f"http://{host}:{port}"

            with urllib.request.urlopen(f"{base}/health", timeout=3) as r:
                health = json.loads(r.read())
            self.assertEqual(health["phase"], "listening")
            self.assertEqual(health["tts"]["provider"], "mock")

            req = urllib.request.Request(
                f"{base}/trigger",
                data=json.dumps({"prompt": "查一下登机口"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                payload = json.loads(r.read())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["run"]["result"]["ticket"]["flight_number"], "CA1502")
            self.assertEqual(len(rec.requests), 1)
            self.assertEqual(len(rec.requests[0].frames), 2)
            # Announced before scan + spoke recognition result = 2 audio plays, each wrapped with mic suppress!
            self.assertEqual(len(spk.played), 2)
            self.assertEqual(mic.suppress_events, ["begin", "end", "begin", "end"])

            with urllib.request.urlopen(f"{base}/frame", timeout=3) as r:
                self.assertEqual(r.headers.get_content_type(), "image/png")
                self.assertEqual(parse_png_size(r.read()), (32, 24))

            # Verify WAV endpoint when a voice clip exists
            wav = pcm16_to_wav(_sine_pcm16(0.1, 40))
            mic.latest_segment = SpeechSegment(b"\x00\x00", wav, 16000, 1, 0.04, -20.0, -23.0, time.time())
            with urllib.request.urlopen(f"{base}/audio/latest", timeout=3) as r:
                self.assertEqual(r.headers.get_content_type(), "audio/wav")
                self.assertTrue(r.read().startswith(b"RIFF"))
        finally:
            server.stop()
            pipeline.stop()

    def test_prompt_audio_is_cached_and_camera_captures_in_parallel(self) -> None:
        from ticket_assistant.tts import TTSAudio, TTSEngine

        events: list[tuple[str, float]] = []
        synth_calls: list[str] = []

        class _CountingTTS(TTSEngine):
            name = "counting_tts"

            def synthesize(self, text: str) -> TTSAudio:
                synth_calls.append(text)
                return TTSAudio(data=b"RIFFmock", format="wav", sample_rate=16000, channels=1)

        class _SlowPromptSpeaker(_FakeSpeaker):
            def play_audio(
                self,
                data: bytes,
                fmt: str,
                sample_rate: int | None = None,
                channels: int | None = None,
            ) -> None:
                events.append(("play_start", time.monotonic()))
                time.sleep(0.25)
                super().play_audio(data, fmt, sample_rate=sample_rate, channels=channels)
                events.append(("play_end", time.monotonic()))

        class _TimedCamera(_FakeCamera):
            def capture_burst(self, count: int | None = None, interval_s: float | None = None) -> list[CameraFrame]:
                events.append(("capture_start", time.monotonic()))
                return super().capture_burst(count=count, interval_s=interval_s)

        cfg = AppConfig()
        cfg.announce_before_scan = True
        cfg.scanning_prompt_text = "收到，马上识别。"
        cfg.trigger_cooldown_s = 0.0

        mic = _FakeMic()
        cam = _TimedCamera()
        spk = _SlowPromptSpeaker()
        rec = _CustomRecognizer()
        pipeline = TicketAssistantPipeline(
            cfg,
            microphone=mic,  # type: ignore[arg-type]
            camera=cam,      # type: ignore[arg-type]
            speaker=spk,     # type: ignore[arg-type]
            recognizer=rec,
            tts=_CountingTTS(),
        )

        # Two consecutive triggers: prompt must be synthesized only ONCE, and capture must start before prompt finishes
        pipeline.trigger_ticket_scan(trigger_source="test1")
        pipeline.trigger_ticket_scan(trigger_source="test2")

        self.assertEqual(synth_calls.count("收到，马上识别。"), 1)
        capture_t = next(t for name, t in events if name == "capture_start")
        first_play_end_t = next(t for name, t in events if name == "play_end")
        self.assertLess(capture_t, first_play_end_t)

    def test_sensitive_vad_defaults_and_soft_ack_tone(self) -> None:
        from ticket_assistant.hardware import build_soft_ack_tone_pcm16
        from ticket_assistant.hardware.microphone import measure_pcm16

        cfg = AppConfig().audio
        cfg.vad_backend = "energy"
        vad = AdaptiveEnergyVAD(cfg)
        # Seed realistic duck ambient noise floor (~0.023)
        noise = _sine_pcm16(0.032, 20)  # rms ~0.0226
        for _ in range(20):
            vad.calibrate_noise(noise)
        self.assertLess(vad.sustain_threshold, vad.threshold)
        self.assertLess(vad.threshold, 0.040)

        tone = build_soft_ack_tone_pcm16(sample_rate=24000, volume=0.12)
        self.assertGreater(len(tone), 4000)
        rms, peak, _ = measure_pcm16(tone)
        self.assertGreater(rms, 0.01)
        self.assertLessEqual(peak, 0.14)

    def test_silero_neural_vad_rejects_loud_noise_and_captures_speech(self) -> None:
        class _FakeSilero:
            def __init__(self) -> None:
                self.prob = 0.01
                self.resets = 0
                self.calls = 0

            def process_chunk(self, chunk: bytes) -> float:
                assert len(chunk) == 1024
                self.calls += 1
                return self.prob

            def reset(self) -> None:
                self.resets += 1

        cfg = AppConfig().audio
        cfg.vad_start_frames = 3
        cfg.vad_silence_ms = 200
        cfg.vad_min_speech_ms = 160
        cfg.vad_min_speech_chunks = 3
        fake_silero = _FakeSilero()
        vad = AdaptiveEnergyVAD(cfg, silero_detector=fake_silero)
        self.assertEqual(vad.backend, "silero")

        noise = _sine_pcm16(0.030, 20)   # ambient floor ~0.021
        loud_bump = _sine_pcm16(0.80, 20)  # loud -2 dBFS non-speech knock/paper rustle
        speech = _sine_pcm16(0.08, 20)   # normal voice

        for _ in range(15):
            vad.calibrate_noise(noise)

        # 1) Loud non-speech bump (prob=0.01) must NEVER trigger VAD or inflate noise_floor!
        fake_silero.prob = 0.01
        floor_before = vad.noise_floor
        for _ in range(30):
            lvl, seg = vad.process(loud_bump)
            self.assertIsNone(seg)
            self.assertFalse(lvl.speaking)
        self.assertAlmostEqual(vad.noise_floor, floor_before, places=4)

        # 2) Real human speech (prob=0.95) followed by silence emits one clean segment
        fake_silero.prob = 0.95
        emitted: list[SpeechSegment] = []
        for _ in range(20):  # 400ms speech
            _, seg = vad.process(speech)
            if seg:
                emitted.append(seg)
        self.assertTrue(vad.is_speaking)
        fake_silero.prob = 0.05
        for _ in range(15):  # 300ms silence -> ends segment
            _, seg = vad.process(noise)
            if seg:
                emitted.append(seg)
        self.assertEqual(len(emitted), 1)
        self.assertGreater(emitted[0].duration_s, 0.25)
        self.assertGreaterEqual(fake_silero.resets, 1)

    def test_lounge_distance_catalog_and_pipeline_enrichment(self) -> None:
        from ticket_assistant.lounge import LoungeDistanceCatalog

        cat = LoungeDistanceCatalog.from_file(current_lounge="V17")
        self.assertEqual(cat.lounge_ids, ["V17"])
        self.assertEqual(cat.gate_count, 30)

        # Domestic V17 gates & noisy OCR formats
        g414 = cat.lookup_gate("414号")
        self.assertIsNotNone(g414)
        assert g414 is not None
        self.assertEqual((g414.lounge_id, g414.target, g414.distance_m, g414.walk_minutes), ("V17", "414", 120, 2))
        self.assertEqual(cat.format_for_speech(g414), "从V17休息室前往414登机口距离120米，步行约2分钟。")

        g415 = cat.lookup_gate("GATE 415A")
        self.assertIsNotNone(g415)
        assert g415 is not None
        self.assertEqual((g415.lounge_id, g415.target, g415.distance_m), ("V17", "415", 150))

        g926 = cat.lookup_gate("926")
        self.assertIsNotNone(g926)
        assert g926 is not None
        self.assertEqual((g926.lounge_id, g926.distance_m, g926.walk_minutes), ("V17", 190, 3))

        # Demo test gates H22 and 7 included in V17
        gh22 = cat.lookup_gate("GATE H22")
        self.assertIsNotNone(gh22)
        assert gh22 is not None
        self.assertEqual((gh22.lounge_id, gh22.target, gh22.distance_m, gh22.walk_minutes), ("V17", "H22", 180, 3))
        self.assertEqual(cat.format_for_speech(gh22), "从V17休息室前往H22登机口距离180米，步行约3分钟。")

        for raw_g7 in ("7", "07", "7号", "GATE 7"):
            g7 = cat.lookup_gate(raw_g7)
            self.assertIsNotNone(g7)
            assert g7 is not None
            self.assertEqual((g7.lounge_id, g7.target, g7.distance_m, g7.walk_minutes), ("V17", "7", 240, 4))
            self.assertEqual(cat.format_for_speech(g7), "从V17休息室前往7登机口距离240米，步行约4分钟。")

        # Removed V23 gates & unknown gates must return None
        self.assertIsNone(cat.lookup_gate("463"))
        self.assertIsNone(cat.lookup_gate("479"))
        self.assertIsNone(cat.lookup_gate("Z99"))

        # Landmarks (V17 only)
        wc = cat.lookup_landmark("洗手间")
        self.assertIsNotNone(wc)
        assert wc is not None
        self.assertEqual((wc.lounge_id, wc.distance_m), ("V17", 280))
        self.assertIsNone(cat.lookup_landmark("边防"))

        # End-to-end pipeline enrichment for a V17 gate
        class _Gate414Recognizer(TicketRecognizer):
            def recognize(self, request: TicketRecognitionRequest) -> TicketRecognitionResult:
                ticket = FlightTicketInfo(
                    passenger_name="张先生",
                    airline="东方航空",
                    flight_number="MU5138",
                    gate="414",
                    boarding_time="10:20",
                    seat="8A",
                )
                return TicketRecognitionResult(recognized=True, ticket=ticket, provider="test_agent")

        cfg = AppConfig()
        cfg.announce_before_scan = False
        cfg.tts.provider = "mock"
        pipeline = TicketAssistantPipeline(
            cfg,
            microphone=_FakeMic(),   # type: ignore[arg-type]
            camera=_FakeCamera(),    # type: ignore[arg-type]
            speaker=_FakeSpeaker(),  # type: ignore[arg-type]
            recognizer=_Gate414Recognizer(),
            tts=build_tts_engine(cfg.tts),
        )
        record = pipeline.trigger_ticket_scan(trigger_source="test")
        self.assertIn("登机口414", record.spoken_text)
        self.assertIn("从V17休息室前往414登机口距离120米，步行约2分钟。", record.spoken_text)
        self.assertEqual(record.result.ticket.extra["lounge_distance"]["distance_m"], 120)  # type: ignore[union-attr]
        self.assertEqual(pipeline.status()["lounge"]["lounges"], ["V17"])
        self.assertEqual(pipeline.status()["lounge"]["gate_count"], 30)


if __name__ == "__main__":
    unittest.main()
