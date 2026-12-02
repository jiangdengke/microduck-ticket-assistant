"""Configuration model for the on-device Microduck ticket assistant."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any


def load_dotenv(path: str | Path) -> None:
    """Load simple KEY=VALUE lines from a .env file into os.environ (without overwriting existing vars)."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


@dataclass
class AudioConfig:
    """HAT ALSA microphone & speaker configuration."""

    voice_device_json: str = "/opt/robot/feetech-ft5-r5/voice-device.json"
    alsa_device: str = ""  # Empty = auto-detect from voice_device_json (plughw:aic3104)
    mic_sample_rate: int = 16000
    mic_channels: int = 1
    mic_capture_channel: str = "right"  # aic3104 HAT wires Mic3R to Right PGA only ("right"|"left"|"mono")
    mic_pga_volume: int = 74            # 0..119 (37.0 dB on aic3104); <=0 disables auto-setting
    mic_enable_hpf: bool = True         # Enable aic3104 hardware ADC HPF (0.0045xFs) to kill DC offset
    mic_frame_ms: int = 20
    speaker_sample_rate: int = 24000
    speaker_channels: int = 1
    # Adaptive dual-threshold (hysteresis) VAD + optional Silero neural speech VAD
    vad_enabled: bool = True
    vad_backend: str = "auto"           # "auto" (Silero neural VAD if installed, else energy) | "silero" | "energy"
    vad_speech_prob_start: float = 0.60   # Silero neural speech prob to start utterance (real speech ~0.98, noise ~0.01)
    vad_speech_prob_sustain: float = 0.35 # Silero neural speech prob to sustain utterance
    vad_min_speech_chunks: int = 4        # Minimum confirmed 32ms Silero speech chunks (>=128ms real voice)
    vad_min_rms: float = 0.015          # Start threshold floor (AC RMS 0..1)
    vad_noise_multiplier: float = 1.65  # Energy-VAD multiplier (Silero mode uses gentle 1.25x near-field floor)
    vad_sustain_ratio: float = 0.72     # Lower continue threshold while in speech (hysteresis)
    vad_start_frames: int = 3           # 60ms consecutive voice to filter clicks while staying responsive
    vad_silence_ms: int = 600           # Silence duration to end utterance (snappy response)
    vad_min_speech_ms: int = 280        # Discard clicks / short taps while keeping brief commands
    vad_max_speech_ms: int = 6000       # Cap single utterance length
    vad_preroll_ms: int = 500           # Keep 500ms before speech onset so first word is never clipped
    mic_warmup_s: float = 0.8           # Ignore aic3104 startup transient
    post_speak_cooldown_s: float = 0.7  # Suppress VAD right after speaker finishes


@dataclass
class CameraConfig:
    """mediad local camera stream configuration (never opens /dev/video0 directly)."""

    frame_url: str = "http://127.0.0.1:8080/frame"
    signalling_url: str = "ws://127.0.0.1:8443"
    capture_state_path: str = "/run/mediad/capture.json"
    media_socket_path: str = "/run/mediad/media.sock"
    keep_alive: bool = False        # False = on-demand wake & auto-sleep (cooler board)
    stream_fps: float = 1.0         # Used only when keep_alive=True
    burst_frames: int = 2           # Number of PNG frames captured per recognition trigger
    burst_interval_s: float = 0.35
    cold_wake_timeout_s: float = 6.0
    ae_settle_limit_s: float = 2.5
    ae_min_cold_s: float = 1.5


@dataclass
class AgentConfig:
    """Alibaba Cloud Bailian Agent / Qwen-VL flight ticket recognition configuration."""

    # "auto": 有 api_key + app_id 走百炼智能体应用；仅有 api_key 走百炼 Qwen-VL；均未填走占位模式
    # 也可显式指定: "aliyun_app" | "aliyun_vl" | "aliyun_placeholder"
    provider: str = "auto"
    api_key: str = ""                     # DASHSCOPE_API_KEY / ALIYUN_AGENT_API_KEY
    app_id: str = ""                      # ALIYUN_AGENT_APP_ID（百炼控制台智能体应用 ID）
    workspace_id: str = ""                # 可选：百炼业务空间 ID（X-DashScope-WorkSpace）
    endpoint: str = "https://dashscope.aliyuncs.com/api/v1/apps/{app_id}/completion"
    vl_endpoint: str = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    vl_model: str = "qwen3-vl-plus"       # 未提供 app_id 时使用的百炼视觉模型
    max_images: int = 1                   # 每次上传给百炼的最新清晰帧数（避免大图超时）
    system_prompt: str = (
        "你是机场贵宾休息室机票识别语音助手。请仔细查看图片中的机票、登机牌或行程单，提取关键信息。"
        "优先以纯 JSON 输出（不要额外解释）："
        '{"recognized":true,"passenger_name":"","airline":"","flight_number":"","flight_date":"",'
        '"departure_airport":"","arrival_airport":"","terminal":"","gate":"","boarding_time":"",'
        '"departure_time":"","seat":"","speech_text":"播报文案"}。'
        "播报文案要求：必须以「尊敬的XX旅客您好」开头（无姓名则「尊敬的旅客您好」），"
        "只播报航班号、航站楼、登机口和登机/起飞时间，严禁播报出发地、到达地（从哪飞哪）和座位号。"
        "如果画面里没有清晰机票或无法辨认，请返回 recognized=false 并在 speech_text 中礼貌提示用户对准机票重试。"
    )
    timeout_s: float = 30.0
    demo_mode: bool = False               # 仅占位模式下返回模拟机票用于播报演示


@dataclass
class ASRConfig:
    """Speech-to-text & keyword gate configuration."""

    provider: str = "auto"  # "auto" | "aliyun" | "none"
    api_key: str = ""       # Defaults to DASHSCOPE_API_KEY
    endpoint: str = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    model: str = "qwen3-omni-flash"
    timeout_s: float = 12.0
    keyword_required: bool = True
    keywords: list[str] = field(
        default_factory=lambda: [
            "机票",
            "登机牌",
            "航班",
            "登机口",
            "查票",
            "看票",
            "扫票",
            "识别",
            "座位号",
            "小鸭",
            "boarding pass",
            "ticket",
            "flight",
        ]
    )


@dataclass
class TTSConfig:
    """TTS engine configuration."""

    provider: str = "edge"                  # "edge" | "aliyun" | "mock"
    edge_voice: str = "zh-CN-XiaoxiaoNeural"
    edge_rate: str = "+0%"
    edge_volume: str = "+0%"
    aliyun_api_key: str = ""                # DASHSCOPE_API_KEY
    aliyun_model: str = "cosyvoice-v1"
    aliyun_voice: str = "longxiaochun"
    timeout_s: float = 20.0


@dataclass
class LoungeConfig:
    """Airport lounge-to-gate walking distance enrichment configuration."""

    enabled: bool = True
    current_lounge: str = "V17"       # 当前休息室 ID（默认 V17 国内休息室）
    data_path: str = ""               # Empty = built-in data/lounge_distances.json (also supports .xlsx)
    walk_speed_m_per_min: float = 75.0


@dataclass
class ServerConfig:
    """Local HTTP control & inspection server."""

    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8095


@dataclass
class AppConfig:
    """Top-level configuration."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    lounge: LoungeConfig = field(default_factory=LoungeConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    trigger_cooldown_s: float = 2.0
    announce_before_scan: bool = True
    scanning_prompt_text: str = "收到，正在识别机票信息，请稍候。"
    voice_ack_cue_enabled: bool = True   # Play a gentle ~95ms soft chime as soon as VAD captures speech
    voice_ack_cue_volume: float = 0.12   # 0.0..0.5 soft amplitude (~-18 dBFS peak)
    save_artifacts_dir: str = ""  # Optional directory to save captured frames/audio for debugging

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data["agent"]["api_key"]:
            data["agent"]["api_key"] = "***"
        if data["asr"]["api_key"]:
            data["asr"]["api_key"] = "***"
        if data["tts"]["aliyun_api_key"]:
            data["tts"]["aliyun_api_key"] = "***"
        return data


def load_config(path: str | Path | None = None, *, env_file: str | Path | None = None) -> AppConfig:
    """Load config from optional .env + JSON file and apply environment variable overrides."""
    if env_file is not None:
        load_dotenv(env_file)
    else:
        if path is not None:
            load_dotenv(Path(path).resolve().parent / ".env")
        load_dotenv(Path.cwd() / ".env")

    cfg = AppConfig()
    if path is not None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for section_name, section_obj in (
            ("audio", cfg.audio),
            ("camera", cfg.camera),
            ("agent", cfg.agent),
            ("asr", cfg.asr),
            ("tts", cfg.tts),
            ("lounge", cfg.lounge),
            ("server", cfg.server),
        ):
            section_data = raw.get(section_name)
            if isinstance(section_data, dict):
                for key, value in section_data.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, value)
        for key in (
            "trigger_cooldown_s",
            "announce_before_scan",
            "scanning_prompt_text",
            "voice_ack_cue_enabled",
            "voice_ack_cue_volume",
            "save_artifacts_dir",
        ):
            if key in raw:
                setattr(cfg, key, raw[key])

    # Environment variable overrides
    cfg.audio.alsa_device = os.environ.get("HAT_ALSA_DEVICE", cfg.audio.alsa_device)
    cfg.audio.vad_enabled = _env_bool("VAD_ENABLED", cfg.audio.vad_enabled)
    cfg.audio.vad_backend = os.environ.get("VAD_BACKEND", cfg.audio.vad_backend)
    cfg.audio.vad_min_rms = _env_float("VAD_MIN_RMS", cfg.audio.vad_min_rms)
    cfg.audio.vad_noise_multiplier = _env_float("VAD_NOISE_MULTIPLIER", cfg.audio.vad_noise_multiplier)

    cfg.camera.frame_url = os.environ.get("CAMERA_FRAME_URL", cfg.camera.frame_url)
    cfg.camera.signalling_url = os.environ.get("CAMERA_SIGNALLING_URL", cfg.camera.signalling_url)
    cfg.camera.keep_alive = _env_bool("CAMERA_KEEP_ALIVE", cfg.camera.keep_alive)
    cfg.camera.burst_frames = _env_int("CAMERA_BURST_FRAMES", cfg.camera.burst_frames)

    dashscope_key = os.environ.get("DASHSCOPE_API_KEY", "")
    cfg.agent.provider = os.environ.get("AGENT_PROVIDER", cfg.agent.provider)
    cfg.agent.api_key = os.environ.get("ALIYUN_AGENT_API_KEY", dashscope_key or cfg.agent.api_key)
    cfg.agent.app_id = os.environ.get("ALIYUN_AGENT_APP_ID", cfg.agent.app_id)
    cfg.agent.workspace_id = os.environ.get("ALIYUN_WORKSPACE_ID", cfg.agent.workspace_id)
    cfg.agent.endpoint = os.environ.get("ALIYUN_AGENT_ENDPOINT", cfg.agent.endpoint)
    cfg.agent.vl_endpoint = os.environ.get("ALIYUN_VL_ENDPOINT", cfg.agent.vl_endpoint)
    cfg.agent.vl_model = os.environ.get("ALIYUN_VL_MODEL", cfg.agent.vl_model)
    cfg.agent.max_images = _env_int("ALIYUN_MAX_IMAGES", cfg.agent.max_images)
    cfg.agent.timeout_s = _env_float("ALIYUN_AGENT_TIMEOUT_S", cfg.agent.timeout_s)
    cfg.agent.demo_mode = _env_bool("AGENT_DEMO_MODE", cfg.agent.demo_mode)

    cfg.asr.provider = os.environ.get("ASR_PROVIDER", cfg.asr.provider)
    cfg.asr.api_key = os.environ.get("ALIYUN_ASR_API_KEY", dashscope_key or cfg.agent.api_key or cfg.asr.api_key)
    cfg.asr.model = os.environ.get("ALIYUN_ASR_MODEL", cfg.asr.model)
    cfg.asr.keyword_required = _env_bool("ASR_KEYWORD_REQUIRED", cfg.asr.keyword_required)
    raw_kw = os.environ.get("TRIGGER_KEYWORDS", "").strip()
    if raw_kw:
        cfg.asr.keywords = [item.strip() for item in raw_kw.replace("，", ",").split(",") if item.strip()]

    cfg.tts.provider = os.environ.get("TTS_PROVIDER", cfg.tts.provider)
    cfg.tts.edge_voice = os.environ.get("EDGE_TTS_VOICE", cfg.tts.edge_voice)
    cfg.tts.edge_rate = os.environ.get("EDGE_TTS_RATE", cfg.tts.edge_rate)
    cfg.tts.aliyun_api_key = os.environ.get("ALIYUN_TTS_API_KEY", dashscope_key or cfg.tts.aliyun_api_key)
    cfg.tts.aliyun_model = os.environ.get("ALIYUN_TTS_MODEL", cfg.tts.aliyun_model)
    cfg.tts.aliyun_voice = os.environ.get("ALIYUN_TTS_VOICE", cfg.tts.aliyun_voice)

    cfg.lounge.enabled = _env_bool("LOUNGE_ENABLED", cfg.lounge.enabled)
    cfg.lounge.current_lounge = os.environ.get("LOUNGE_CURRENT", cfg.lounge.current_lounge)
    cfg.lounge.data_path = os.environ.get("LOUNGE_DATA_PATH", cfg.lounge.data_path)
    cfg.lounge.walk_speed_m_per_min = _env_float("LOUNGE_WALK_SPEED", cfg.lounge.walk_speed_m_per_min)

    cfg.server.enabled = _env_bool("HTTP_SERVER_ENABLED", cfg.server.enabled)
    cfg.server.host = os.environ.get("HTTP_SERVER_HOST", cfg.server.host)
    cfg.server.port = _env_int("HTTP_SERVER_PORT", cfg.server.port)
    cfg.announce_before_scan = _env_bool("ANNOUNCE_BEFORE_SCAN", cfg.announce_before_scan)
    cfg.voice_ack_cue_enabled = _env_bool("VOICE_ACK_CUE_ENABLED", cfg.voice_ack_cue_enabled)
    cfg.voice_ack_cue_volume = _env_float("VOICE_ACK_CUE_VOLUME", cfg.voice_ack_cue_volume)
    cfg.save_artifacts_dir = os.environ.get("SAVE_ARTIFACTS_DIR", cfg.save_artifacts_dir)
    return cfg
