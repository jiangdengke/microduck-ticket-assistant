//! Configuration model (.env + JSON + environment variable overrides).
//! Keeps 100% backward compatibility with the existing on-device `config.json` and `.env`.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("读取配置文件失败 ({path}): {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("解析 JSON 配置文件失败 ({path}): {source}")]
    Parse {
        path: String,
        #[source]
        source: serde_json::Error,
    },
}

/// Load simple KEY=VALUE lines from a `.env` file into a map without mutating process env
/// (and optionally apply to the lookup table where process env takes precedence).
pub fn parse_dotenv_file(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(text) = fs::read_to_string(path) else {
        return map;
    };
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let mut value = v.trim();
        if value.len() >= 2
            && ((value.starts_with('"') && value.ends_with('"'))
                || (value.starts_with('\'') && value.ends_with('\'')))
        {
            value = &value[1..value.len() - 1];
        }
        if !key.is_empty() {
            map.entry(key.to_owned()).or_insert_with(|| value.to_owned());
        }
    }
    map
}

struct EnvLookup {
    dotenv: HashMap<String, String>,
}

impl EnvLookup {
    fn get(&self, name: &str) -> Option<String> {
        if let Ok(val) = env::var(name) {
            return Some(val);
        }
        self.dotenv.get(name).cloned()
    }

    fn string(&self, name: &str, default: String) -> String {
        match self.get(name) {
            Some(v) => v,
            None => default,
        }
    }

    fn bool(&self, name: &str, default: bool) -> bool {
        match self.get(name) {
            Some(raw) if !raw.trim().is_empty() => matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            ),
            _ => default,
        }
    }

    fn usize(&self, name: &str, default: usize) -> usize {
        match self.get(name) {
            Some(raw) if !raw.trim().is_empty() => raw.trim().parse().unwrap_or(default),
            _ => default,
        }
    }

    fn u16(&self, name: &str, default: u16) -> u16 {
        match self.get(name) {
            Some(raw) if !raw.trim().is_empty() => raw.trim().parse().unwrap_or(default),
            _ => default,
        }
    }

    fn f64(&self, name: &str, default: f64) -> f64 {
        match self.get(name) {
            Some(raw) if !raw.trim().is_empty() => raw.trim().parse().unwrap_or(default),
            _ => default,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub voice_device_json: String,
    pub alsa_device: String,
    pub mic_sample_rate: u32,
    pub mic_channels: u16,
    /// `aic3104` HAT wires `Mic3R` to Right PGA only (`"right"` | `"left"` | `"mono"`).
    pub mic_capture_channel: String,
    /// `0..=119` (82 ≈ +41 dB on `aic3104` for clean far-field pickup); `<= 0` disables auto-setting.
    pub mic_pga_volume: i32,
    /// Enable `aic3104` hardware ADC HPF (`0.0045xFs`) to kill DC offset.
    pub mic_enable_hpf: bool,
    pub mic_frame_ms: u32,
    pub speaker_sample_rate: u32,
    pub speaker_channels: u16,
    pub vad_enabled: bool,
    /// `"auto"` (Silero neural VAD if ONNX Runtime available, else energy) | `"silero"` | `"energy"`.
    pub vad_backend: String,
    /// Optional external `silero_vad.onnx` path; empty uses embedded official model.
    pub vad_model_path: String,
    pub vad_speech_prob_start: f32,
    pub vad_speech_prob_sustain: f32,
    pub vad_min_speech_chunks: usize,
    pub vad_min_rms: f64,
    pub vad_noise_multiplier: f64,
    pub vad_sustain_ratio: f64,
    pub vad_start_frames: usize,
    pub vad_silence_ms: u32,
    pub vad_min_speech_ms: u32,
    pub vad_max_speech_ms: u32,
    pub vad_preroll_ms: u32,
    pub mic_warmup_s: f64,
    pub post_speak_cooldown_s: f64,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            voice_device_json: "/opt/robot/feetech-ft5-r5/voice-device.json".into(),
            alsa_device: String::new(),
            mic_sample_rate: 16000,
            mic_channels: 1,
            mic_capture_channel: "right".into(),
            mic_pga_volume: 92,
            mic_enable_hpf: true,
            mic_frame_ms: 20,
            speaker_sample_rate: 24000,
            speaker_channels: 1,
            vad_enabled: true,
            vad_backend: "auto".into(),
            vad_model_path: String::new(),
            vad_speech_prob_start: 0.28,
            vad_speech_prob_sustain: 0.15,
            vad_min_speech_chunks: 2,
            vad_min_rms: 0.0015,
            vad_noise_multiplier: 1.45,
            vad_sustain_ratio: 0.68,
            vad_start_frames: 2,
            vad_silence_ms: 650,
            vad_min_speech_ms: 180,
            vad_max_speech_ms: 6000,
            vad_preroll_ms: 650,
            mic_warmup_s: 0.8,
            post_speak_cooldown_s: 0.35,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    pub frame_url: String,
    pub signalling_url: String,
    pub capture_state_path: String,
    pub media_socket_path: String,
    pub keep_alive: bool,
    pub stream_fps: f64,
    pub burst_frames: usize,
    pub burst_interval_s: f64,
    pub cold_wake_timeout_s: f64,
    pub ae_settle_limit_s: f64,
    pub ae_min_cold_s: f64,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            frame_url: "http://127.0.0.1:8080/frame".into(),
            signalling_url: "ws://127.0.0.1:8443".into(),
            capture_state_path: "/run/mediad/capture.json".into(),
            media_socket_path: "/run/mediad/media.sock".into(),
            keep_alive: false,
            stream_fps: 1.0,
            burst_frames: 2,
            burst_interval_s: 0.35,
            cold_wake_timeout_s: 6.0,
            ae_settle_limit_s: 2.5,
            ae_min_cold_s: 1.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentConfig {
    /// `"auto"` | `"aliyun_app"` | `"aliyun_vl"` | `"aliyun_placeholder"`
    pub provider: String,
    pub api_key: String,
    pub app_id: String,
    pub workspace_id: String,
    pub endpoint: String,
    pub vl_api_key: String,
    pub vl_endpoint: String,
    pub vl_model: String,
    pub max_images: usize,
    pub system_prompt: String,
    pub timeout_s: f64,
    pub demo_mode: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            provider: "auto".into(),
            api_key: String::new(),
            app_id: String::new(),
            workspace_id: String::new(),
            endpoint: "https://dashscope.aliyuncs.com/api/v1/apps/{app_id}/completion".into(),
            vl_api_key: String::new(),
            vl_endpoint: "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
                .into(),
            vl_model: "qwen3-vl-plus".into(),
            max_images: 1,
            system_prompt: concat!(
                "你是机场贵宾休息室机票识别语音助手。请仔细查看图片中的机票、登机牌或行程单，提取关键信息。",
                "优先以纯 JSON 输出（不要额外解释）：",
                r#"{"recognized":true,"passenger_name":"","airline":"","flight_number":"","flight_date":"","departure_airport":"","arrival_airport":"","terminal":"","gate":"","boarding_time":"","departure_time":"","seat":"","speech_text":"播报文案"}。"#,
                "播报文案要求：必须以「尊敬的XX旅客您好」开头（无姓名则「尊敬的旅客您好」），",
                "只播报航班号、航站楼、登机口和登机/起飞时间，严禁播报出发地、到达地（从哪飞哪）和座位号。",
                "如果画面里没有清晰机票或无法辨认，请返回 recognized=false 并在 speech_text 中礼貌提示用户对准机票重试。"
            )
            .into(),
            timeout_s: 30.0,
            demo_mode: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ASRConfig {
    pub provider: String,
    pub api_key: String,
    pub endpoint: String,
    pub model: String,
    pub timeout_s: f64,
    pub keyword_required: bool,
    pub keywords: Vec<String>,
}

impl Default for ASRConfig {
    fn default() -> Self {
        Self {
            provider: "auto".into(),
            api_key: String::new(),
            endpoint: "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions".into(),
            model: "qwen3-omni-flash".into(),
            timeout_s: 12.0,
            keyword_required: true,
            keywords: vec![
                "机票".into(),
                "登机牌".into(),
                "航班".into(),
                "登机口".into(),
                "查票".into(),
                "看票".into(),
                "扫票".into(),
                "识别".into(),
                "座位号".into(),
                "小鸭".into(),
                "boarding pass".into(),
                "ticket".into(),
                "flight".into(),
            ],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TTSConfig {
    pub provider: String,
    pub edge_voice: String,
    pub edge_rate: String,
    pub edge_volume: String,
    pub aliyun_api_key: String,
    pub aliyun_workspace_id: String,
    pub aliyun_ws_url: String,
    pub aliyun_model: String,
    pub aliyun_voice: String,
    pub timeout_s: f64,
}

impl Default for TTSConfig {
    fn default() -> Self {
        Self {
            provider: "edge".into(),
            edge_voice: "zh-CN-XiaoxiaoNeural".into(),
            edge_rate: "+0%".into(),
            edge_volume: "+0%".into(),
            aliyun_api_key: String::new(),
            aliyun_workspace_id: String::new(),
            aliyun_ws_url: "wss://dashscope.aliyuncs.com/api-ws/v1/inference".into(),
            aliyun_model: "cosyvoice-v1".into(),
            aliyun_voice: "longxiaochun".into(),
            timeout_s: 20.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LoungeConfig {
    pub enabled: bool,
    pub current_lounge: String,
    pub data_path: String,
    pub walk_speed_m_per_min: f64,
}

impl Default for LoungeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            current_lounge: "V17".into(),
            data_path: String::new(),
            walk_speed_m_per_min: 75.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RobotConfig {
    pub enabled: bool,
    pub default_mode: String,
    pub socket_path: String,
    pub padd_input_dir: String,
    pub padd_mouth_dir: String,
    pub padd_settings_path: String,
    pub padd_lease_enabled: bool,
    pub speech_mouth_enabled: bool,
    pub speech_mouth_scale: f64,
    pub listening_head_up_enabled: bool,
    pub listening_head_pitch: f64,
    pub listening_neck_pitch: f64,
    pub mute_expressions: bool,
    pub speak_on_denied: bool,
    pub allow_voice_enable: bool,
    pub enable_warning_text: String,
    pub router_api_key: String,
    pub router_model: String,
    pub router_endpoint: String,
    pub router_timeout_s: f64,
    pub head_rad: f64,
    pub sequence_step_pause_s: f64,
    pub sequence_sit_settle_s: f64,
    pub chat_react_enabled: bool,
    pub chat_react_silent: bool,
    pub chat_react_cooldown_s: f64,
    pub chat_react_min_chars: usize,
    pub chat_reply_enabled: bool,
    pub chat_wake_required: bool,
    pub chat_window_s: f64,
    pub wake_ack_text: String,
    pub context_turns: usize,
    pub context_ttl_s: f64,
    pub tof_socket_path: String,
    pub track_face_threshold: f32,
    pub eye_track_max_s: f64,
    pub eye_close_shy_mm: f64,
    pub come_to_me_max_s: f64,
    pub come_stop_tof_mm: f64,
    pub come_slow_tof_mm: f64,
    pub come_stop_face_h: f32,
    pub follow_me_max_s: f64,
    pub follow_hold_tof_mm: f64,
    pub follow_resume_tof_mm: f64,
    pub follow_person_threshold: f32,
}

impl Default for RobotConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            default_mode: "work".into(),
            socket_path: "/run/robotd.sock".into(),
            padd_input_dir: "/run/padd/ai-input".into(),
            padd_mouth_dir: "/run/padd/ai-mouth".into(),
            padd_settings_path: "/run/padd/input-settings.json".into(),
            padd_lease_enabled: true,
            speech_mouth_enabled: true,
            speech_mouth_scale: 1.0,
            listening_head_up_enabled: true,
            listening_head_pitch: -1.15,
            listening_neck_pitch: 0.30,
            mute_expressions: false,
            speak_on_denied: true,
            allow_voice_enable: true,
            enable_warning_text: "收到，即将上力归位，请注意安全。".into(),
            router_api_key: String::new(),
            router_model: "qwen-flash".into(),
            router_endpoint: "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
                .into(),
            router_timeout_s: 15.0,
            head_rad: 2.5,
            sequence_step_pause_s: 0.35,
            sequence_sit_settle_s: 1.2,
            chat_react_enabled: true,
            chat_react_silent: false,
            chat_react_cooldown_s: 6.0,
            chat_react_min_chars: 3,
            chat_reply_enabled: true,
            chat_wake_required: false,
            chat_window_s: 25.0,
            wake_ack_text: "在呢！".into(),
            context_turns: 6,
            context_ttl_s: 90.0,
            tof_socket_path: "/run/tofd/tof.sock".into(),
            track_face_threshold: 0.55,
            eye_track_max_s: 90.0,
            eye_close_shy_mm: 220.0,
            come_to_me_max_s: 15.0,
            come_stop_tof_mm: 420.0,
            come_slow_tof_mm: 650.0,
            come_stop_face_h: 0.38,
            follow_me_max_s: 180.0,
            follow_hold_tof_mm: 600.0,
            follow_resume_tof_mm: 750.0,
            follow_person_threshold: 0.35,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub enabled: bool,
    pub host: String,
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            host: "0.0.0.0".into(),
            port: 8095,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub audio: AudioConfig,
    pub camera: CameraConfig,
    pub agent: AgentConfig,
    pub asr: ASRConfig,
    pub tts: TTSConfig,
    pub lounge: LoungeConfig,
    pub robot: RobotConfig,
    pub server: ServerConfig,
    pub trigger_cooldown_s: f64,
    pub announce_before_scan: bool,
    pub scanning_prompt_text: String,
    pub voice_ack_cue_enabled: bool,
    pub voice_ack_cue_volume: f64,
    pub save_artifacts_dir: String,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            audio: AudioConfig::default(),
            camera: CameraConfig::default(),
            agent: AgentConfig::default(),
            asr: ASRConfig::default(),
            tts: TTSConfig::default(),
            lounge: LoungeConfig::default(),
            robot: RobotConfig::default(),
            server: ServerConfig::default(),
            trigger_cooldown_s: 2.0,
            announce_before_scan: true,
            scanning_prompt_text: "收到，正在识别机票信息，请稍候。".into(),
            voice_ack_cue_enabled: false,
            voice_ack_cue_volume: 0.12,
            save_artifacts_dir: String::new(),
        }
    }
}

impl AppConfig {
    /// Produce a redacted copy safe for exposing on `GET /health`.
    pub fn redacted(&self) -> Self {
        let mut copy = self.clone();
        if !copy.agent.api_key.is_empty() {
            copy.agent.api_key = "***".into();
        }
        if !copy.agent.vl_api_key.is_empty() {
            copy.agent.vl_api_key = "***".into();
        }
        if !copy.asr.api_key.is_empty() {
            copy.asr.api_key = "***".into();
        }
        if !copy.tts.aliyun_api_key.is_empty() {
            copy.tts.aliyun_api_key = "***".into();
        }
        if !copy.robot.router_api_key.is_empty() {
            copy.robot.router_api_key = "***".into();
        }
        copy
    }
}

/// Load configuration from optional `.env` + JSON file and apply environment variable overrides.
pub fn load_config(
    config_path: Option<&Path>,
    env_file: Option<&Path>,
) -> Result<AppConfig, ConfigError> {
    let mut dotenv = HashMap::new();
    if let Some(ef) = env_file {
        dotenv = parse_dotenv_file(ef);
    } else {
        if let Some(cfg_path) = config_path
            && let Some(parent) = cfg_path.canonicalize().ok().and_then(|p| p.parent().map(Path::to_path_buf))
        {
            dotenv.extend(parse_dotenv_file(&parent.join(".env")));
        }
        if let Ok(cwd) = env::current_dir() {
            for (k, v) in parse_dotenv_file(&cwd.join(".env")) {
                dotenv.entry(k).or_insert(v);
            }
        }
    }

    let mut cfg = if let Some(path) = config_path {
        let raw = fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.display().to_string(),
            source,
        })?;
        serde_json::from_str::<AppConfig>(&raw).map_err(|source| ConfigError::Parse {
            path: path.display().to_string(),
            source,
        })?
    } else {
        AppConfig::default()
    };

    apply_env_overrides(&mut cfg, &EnvLookup { dotenv });
    Ok(cfg)
}

fn apply_env_overrides(cfg: &mut AppConfig, env: &EnvLookup) {
    cfg.audio.alsa_device = env.string("HAT_ALSA_DEVICE", cfg.audio.alsa_device.clone());
    cfg.audio.vad_enabled = env.bool("VAD_ENABLED", cfg.audio.vad_enabled);
    cfg.audio.vad_backend = env.string("VAD_BACKEND", cfg.audio.vad_backend.clone());
    cfg.audio.vad_model_path = env.string("VAD_MODEL_PATH", cfg.audio.vad_model_path.clone());
    cfg.audio.vad_min_rms = env.f64("VAD_MIN_RMS", cfg.audio.vad_min_rms);
    cfg.audio.vad_noise_multiplier =
        env.f64("VAD_NOISE_MULTIPLIER", cfg.audio.vad_noise_multiplier);

    cfg.camera.frame_url = env.string("CAMERA_FRAME_URL", cfg.camera.frame_url.clone());
    cfg.camera.signalling_url =
        env.string("CAMERA_SIGNALLING_URL", cfg.camera.signalling_url.clone());
    cfg.camera.keep_alive = env.bool("CAMERA_KEEP_ALIVE", cfg.camera.keep_alive);
    cfg.camera.burst_frames = env.usize("CAMERA_BURST_FRAMES", cfg.camera.burst_frames);

    let dashscope_key = env.get("DASHSCOPE_API_KEY").unwrap_or_default();

    cfg.agent.provider = env.string("AGENT_PROVIDER", cfg.agent.provider.clone());
    cfg.agent.api_key = env.string(
        "ALIYUN_AGENT_API_KEY",
        if !dashscope_key.is_empty() {
            dashscope_key.clone()
        } else {
            cfg.agent.api_key.clone()
        },
    );
    cfg.agent.app_id = env.string("ALIYUN_AGENT_APP_ID", cfg.agent.app_id.clone());
    cfg.agent.workspace_id = env.string("ALIYUN_WORKSPACE_ID", cfg.agent.workspace_id.clone());
    cfg.agent.endpoint = env.string("ALIYUN_AGENT_ENDPOINT", cfg.agent.endpoint.clone());
    let vl_key_fallback = if !cfg.agent.vl_api_key.trim().is_empty() {
        cfg.agent.vl_api_key.clone()
    } else {
        cfg.agent.api_key.clone()
    };
    cfg.agent.vl_api_key = env.string("ALIYUN_VL_API_KEY", vl_key_fallback);
    cfg.agent.vl_endpoint = normalize_chat_completions_url(&env.string(
        "ALIYUN_VL_ENDPOINT",
        cfg.agent.vl_endpoint.clone(),
    ));
    cfg.agent.vl_model = env.string("ALIYUN_VL_MODEL", cfg.agent.vl_model.clone());
    cfg.agent.max_images = env.usize("ALIYUN_MAX_IMAGES", cfg.agent.max_images);
    cfg.agent.timeout_s = env.f64("ALIYUN_AGENT_TIMEOUT_S", cfg.agent.timeout_s);
    cfg.agent.demo_mode = env.bool("AGENT_DEMO_MODE", cfg.agent.demo_mode);

    cfg.asr.provider = env.string("ASR_PROVIDER", cfg.asr.provider.clone());
    let asr_fallback = if !dashscope_key.is_empty() {
        dashscope_key.clone()
    } else if !cfg.agent.api_key.is_empty() {
        cfg.agent.api_key.clone()
    } else {
        cfg.asr.api_key.clone()
    };
    cfg.asr.api_key = env.string("ALIYUN_ASR_API_KEY", asr_fallback);
    cfg.asr.model = env.string("ALIYUN_ASR_MODEL", cfg.asr.model.clone());
    cfg.asr.keyword_required = env.bool("ASR_KEYWORD_REQUIRED", cfg.asr.keyword_required);
    if let Some(raw_kw) = env.get("TRIGGER_KEYWORDS") {
        let trimmed = raw_kw.trim();
        if !trimmed.is_empty() {
            cfg.asr.keywords = trimmed
                .replace('，', ",")
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }

    cfg.tts.provider = env.string("TTS_PROVIDER", cfg.tts.provider.clone());
    cfg.tts.edge_voice = env.string("EDGE_TTS_VOICE", cfg.tts.edge_voice.clone());
    cfg.tts.edge_rate = env.string("EDGE_TTS_RATE", cfg.tts.edge_rate.clone());
    cfg.tts.aliyun_api_key = env.string(
        "ALIYUN_TTS_API_KEY",
        if !dashscope_key.is_empty() {
            dashscope_key
        } else {
            cfg.tts.aliyun_api_key.clone()
        },
    );
    cfg.tts.aliyun_workspace_id = env.string(
        "ALIYUN_WORKSPACE_ID",
        if !cfg.agent.workspace_id.is_empty() {
            cfg.agent.workspace_id.clone()
        } else {
            cfg.tts.aliyun_workspace_id.clone()
        },
    );
    cfg.tts.aliyun_ws_url = env.string("ALIYUN_TTS_WS_URL", cfg.tts.aliyun_ws_url.clone());
    cfg.tts.aliyun_model = env.string("ALIYUN_TTS_MODEL", cfg.tts.aliyun_model.clone());
    cfg.tts.aliyun_voice = env.string("ALIYUN_TTS_VOICE", cfg.tts.aliyun_voice.clone());

    cfg.lounge.enabled = env.bool("LOUNGE_ENABLED", cfg.lounge.enabled);
    cfg.lounge.current_lounge = env.string("LOUNGE_CURRENT", cfg.lounge.current_lounge.clone());
    cfg.lounge.data_path = env.string("LOUNGE_DATA_PATH", cfg.lounge.data_path.clone());
    cfg.lounge.walk_speed_m_per_min =
        env.f64("LOUNGE_WALK_SPEED", cfg.lounge.walk_speed_m_per_min);

    cfg.robot.enabled = env.bool("ROBOT_ENABLED", cfg.robot.enabled);
    cfg.robot.default_mode = env.string("ROBOT_DEFAULT_MODE", cfg.robot.default_mode.clone());
    cfg.robot.socket_path = env.string("ROBOT_SOCKET_PATH", cfg.robot.socket_path.clone());
    cfg.robot.padd_input_dir = env.string("ROBOT_PADD_INPUT_DIR", cfg.robot.padd_input_dir.clone());
    cfg.robot.padd_mouth_dir = env.string("ROBOT_PADD_MOUTH_DIR", cfg.robot.padd_mouth_dir.clone());
    cfg.robot.padd_settings_path =
        env.string("ROBOT_PADD_SETTINGS_PATH", cfg.robot.padd_settings_path.clone());
    cfg.robot.padd_lease_enabled =
        env.bool("ROBOT_PADD_LEASE_ENABLED", cfg.robot.padd_lease_enabled);
    cfg.robot.speech_mouth_enabled =
        env.bool("ROBOT_SPEECH_MOUTH_ENABLED", cfg.robot.speech_mouth_enabled);
    cfg.robot.speech_mouth_scale =
        env.f64("ROBOT_SPEECH_MOUTH_SCALE", cfg.robot.speech_mouth_scale);
    cfg.robot.listening_head_up_enabled = env.bool(
        "ROBOT_LISTENING_HEAD_UP_ENABLED",
        cfg.robot.listening_head_up_enabled,
    );
    cfg.robot.listening_head_pitch =
        env.f64("ROBOT_LISTENING_HEAD_PITCH", cfg.robot.listening_head_pitch);
    cfg.robot.listening_neck_pitch =
        env.f64("ROBOT_LISTENING_NECK_PITCH", cfg.robot.listening_neck_pitch);
    cfg.robot.mute_expressions = env.bool("ROBOT_MUTE_EXPRESSIONS", cfg.robot.mute_expressions);
    cfg.robot.speak_on_denied = env.bool("ROBOT_SPEAK_ON_DENIED", cfg.robot.speak_on_denied);
    cfg.robot.allow_voice_enable =
        env.bool("ROBOT_ALLOW_VOICE_ENABLE", cfg.robot.allow_voice_enable);
    cfg.robot.enable_warning_text = env.string(
        "ROBOT_ENABLE_WARNING_TEXT",
        cfg.robot.enable_warning_text.clone(),
    );
    let router_key_fallback = if !cfg.robot.router_api_key.trim().is_empty() {
        cfg.robot.router_api_key.clone()
    } else if !cfg.agent.api_key.trim().is_empty() {
        cfg.agent.api_key.clone()
    } else {
        cfg.asr.api_key.clone()
    };
    cfg.robot.router_api_key = env.string("ROBOT_ROUTER_API_KEY", router_key_fallback);
    cfg.robot.router_model = env.string("ROBOT_ROUTER_MODEL", cfg.robot.router_model.clone());
    cfg.robot.router_endpoint = normalize_chat_completions_url(&env.string(
        "ROBOT_ROUTER_ENDPOINT",
        cfg.robot.router_endpoint.clone(),
    ));
    cfg.robot.router_timeout_s = env.f64("ROBOT_ROUTER_TIMEOUT_S", cfg.robot.router_timeout_s);
    cfg.robot.head_rad = env.f64("ROBOT_HEAD_RAD", cfg.robot.head_rad);
    cfg.robot.chat_react_enabled =
        env.bool("ROBOT_CHAT_REACT_ENABLED", cfg.robot.chat_react_enabled);
    cfg.robot.chat_react_silent = env.bool("ROBOT_CHAT_REACT_SILENT", cfg.robot.chat_react_silent);
    cfg.robot.chat_react_cooldown_s =
        env.f64("ROBOT_CHAT_REACT_COOLDOWN_S", cfg.robot.chat_react_cooldown_s);
    cfg.robot.chat_react_min_chars =
        env.usize("ROBOT_CHAT_REACT_MIN_CHARS", cfg.robot.chat_react_min_chars);
    cfg.robot.chat_reply_enabled =
        env.bool("ROBOT_CHAT_REPLY_ENABLED", cfg.robot.chat_reply_enabled);
    cfg.robot.chat_wake_required =
        env.bool("ROBOT_CHAT_WAKE_REQUIRED", cfg.robot.chat_wake_required);
    cfg.robot.chat_window_s = env.f64("ROBOT_CHAT_WINDOW_S", cfg.robot.chat_window_s);
    cfg.robot.wake_ack_text = env.string("ROBOT_WAKE_ACK_TEXT", cfg.robot.wake_ack_text.clone());
    cfg.robot.context_turns = env.usize("ROBOT_CONTEXT_TURNS", cfg.robot.context_turns);
    cfg.robot.context_ttl_s = env.f64("ROBOT_CONTEXT_TTL_S", cfg.robot.context_ttl_s);
    cfg.robot.tof_socket_path = env.string("ROBOT_TOF_SOCKET_PATH", cfg.robot.tof_socket_path.clone());
    cfg.robot.eye_track_max_s = env.f64("ROBOT_EYE_TRACK_MAX_S", cfg.robot.eye_track_max_s);
    cfg.robot.come_to_me_max_s = env.f64("ROBOT_COME_TO_ME_MAX_S", cfg.robot.come_to_me_max_s);
    cfg.robot.come_stop_tof_mm = env.f64("ROBOT_COME_STOP_TOF_MM", cfg.robot.come_stop_tof_mm);
    cfg.robot.follow_me_max_s = env.f64("ROBOT_FOLLOW_ME_MAX_S", cfg.robot.follow_me_max_s);
    cfg.robot.follow_hold_tof_mm =
        env.f64("ROBOT_FOLLOW_HOLD_TOF_MM", cfg.robot.follow_hold_tof_mm);
    cfg.robot.follow_resume_tof_mm =
        env.f64("ROBOT_FOLLOW_RESUME_TOF_MM", cfg.robot.follow_resume_tof_mm);

    cfg.server.enabled = env.bool("HTTP_SERVER_ENABLED", cfg.server.enabled);
    cfg.server.host = env.string("HTTP_SERVER_HOST", cfg.server.host.clone());
    cfg.server.port = env.u16("HTTP_SERVER_PORT", cfg.server.port);

    cfg.announce_before_scan = env.bool("ANNOUNCE_BEFORE_SCAN", cfg.announce_before_scan);
    cfg.voice_ack_cue_enabled = env.bool("VOICE_ACK_CUE_ENABLED", cfg.voice_ack_cue_enabled);
    cfg.voice_ack_cue_volume = env.f64("VOICE_ACK_CUE_VOLUME", cfg.voice_ack_cue_volume);
    cfg.save_artifacts_dir = env.string("SAVE_ARTIFACTS_DIR", cfg.save_artifacts_dir.clone());
}

pub fn normalize_chat_completions_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed.ends_with("/chat/completions") {
        return trimmed.to_owned();
    }
    if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_dotenv_loading_and_redaction() {
        let tmp = TempDir::new().unwrap();
        let env_path = tmp.path().join(".env");
        fs::write(
            &env_path,
            "# comment\nDASHSCOPE_API_KEY='sk-from-dotenv'\nALIYUN_AGENT_APP_ID=\"app-from-dotenv\"\nLOUNGE_CURRENT=V17\n",
        )
        .unwrap();

        let cfg = load_config(None, Some(&env_path)).unwrap();
        // If host shell happens not to set DASHSCOPE_API_KEY, dotenv provides it.
        if env::var("DASHSCOPE_API_KEY").is_err() {
            assert_eq!(cfg.agent.api_key, "sk-from-dotenv");
            assert_eq!(cfg.asr.api_key, "sk-from-dotenv");
            assert_eq!(cfg.tts.aliyun_api_key, "sk-from-dotenv");
        }
        if env::var("ALIYUN_AGENT_APP_ID").is_err() {
            assert_eq!(cfg.agent.app_id, "app-from-dotenv");
        }
        let redacted = cfg.redacted();
        assert_eq!(redacted.agent.api_key, "***");
        assert_eq!(redacted.asr.api_key, "***");
        assert_eq!(redacted.tts.aliyun_api_key, "***");
        assert_eq!(redacted.robot.router_api_key, "***");
        assert_eq!(
            normalize_chat_completions_url("https://example.com/"),
            "https://example.com/v1/chat/completions"
        );
        assert_eq!(
            normalize_chat_completions_url("https://example.com/v1"),
            "https://example.com/v1/chat/completions"
        );
        assert_eq!(
            normalize_chat_completions_url("https://example.com/v1/chat/completions"),
            "https://example.com/v1/chat/completions"
        );
    }

    #[test]
    fn test_config_example_json_parses_cleanly() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.example.json");
        let tmp = TempDir::new().unwrap();
        let empty_env = tmp.path().join(".env");
        let cfg = load_config(Some(&path), Some(&empty_env)).unwrap();
        assert_eq!(cfg.audio.mic_capture_channel, "right");
        assert_eq!(cfg.audio.mic_pga_volume, 92);
        assert_eq!(cfg.lounge.current_lounge, "V17");
        assert_eq!(cfg.server.port, 8095);
        assert_eq!(cfg.agent.vl_model, "qwen3-vl-plus");
        assert!(!cfg.voice_ack_cue_enabled);
    }
}
