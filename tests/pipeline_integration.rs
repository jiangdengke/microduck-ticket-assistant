//! End-to-end integration tests for TicketAssistantPipeline and ControlHTTPServer.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{Value, json};
use tempfile::TempDir;
use zip::write::SimpleFileOptions;

use microduck_ticket_assistant::agent::{
    FlightTicketInfo, TicketRecognitionError, TicketRecognitionRequest, TicketRecognitionResult,
    TicketRecognizer,
};
use microduck_ticket_assistant::asr::{ASREngine, ASRError, ASRResult};
use microduck_ticket_assistant::config::AppConfig;
use microduck_ticket_assistant::hardware::{
    AudioLevel, CameraError, CameraFrame, CameraProvider, MicrophoneError, MicrophoneProvider,
    SpeakerBackend, SpeakerError, SpeechSegment, parse_png_size, pcm16_to_wav,
};
use microduck_ticket_assistant::hardware::microphone::SpeechCallback;
use microduck_ticket_assistant::lounge::LoungeDistanceCatalog;
use microduck_ticket_assistant::pipeline::TicketAssistantPipeline;
use microduck_ticket_assistant::robot::router::{ActionRouter, RouteDecision, RouterError};
use microduck_ticket_assistant::robot::{RobotActionGate, RobotCatalog, RobotError, RobotRpc};
use microduck_ticket_assistant::server::ControlHTTPServer;
use microduck_ticket_assistant::tts::{AudioFormat, TTSAudio, TTSEngine, TTSError, build_tts_engine};

fn make_minimal_png(width: u32, height: u32) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFFFFFF;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB88320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn chunk(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(4 + payload.len());
        body.extend_from_slice(tag);
        body.extend_from_slice(payload);
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
        out
    }
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    out.extend_from_slice(&chunk(b"IHDR", &ihdr));
    out.extend_from_slice(&chunk(
        b"IDAT",
        &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
    ));
    out.extend_from_slice(&chunk(b"IEND", &[]));
    out
}

struct FakeMic {
    running: AtomicBool,
    latest_segment: Mutex<Option<SpeechSegment>>,
    suppress_events: Mutex<Vec<&'static str>>,
}

impl FakeMic {
    fn new() -> Self {
        Self {
            running: AtomicBool::new(false),
            latest_segment: Mutex::new(None),
            suppress_events: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl MicrophoneProvider for FakeMic {
    fn device(&self) -> &str {
        "plughw:fake"
    }
    fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }
    fn vad_backend(&self) -> String {
        "silero".into()
    }
    fn latest_level(&self) -> Option<AudioLevel> {
        Some(AudioLevel {
            rms: 0.01,
            peak: 0.02,
            dbfs: -40.0,
            noise_floor: 0.005,
            threshold: 0.018,
            speaking: false,
            timestamp: 1.0,
            speech_prob: Some(0.0),
        })
    }
    fn latest_segment(&self) -> Option<SpeechSegment> {
        self.latest_segment.lock().unwrap().clone()
    }
    fn set_on_speech(&self, _cb: SpeechCallback) {}
    async fn start(&self) -> Result<(), MicrophoneError> {
        self.running.store(true, Ordering::Relaxed);
        Ok(())
    }
    async fn stop(&self) {
        self.running.store(false, Ordering::Relaxed);
    }
    fn begin_suppress(&self) {
        self.suppress_events.lock().unwrap().push("begin");
    }
    fn end_suppress(&self, _cooldown_s: Option<f64>) {
        self.suppress_events.lock().unwrap().push("end");
    }
    async fn record_once(&self, _seconds: f64) -> Result<SpeechSegment, MicrophoneError> {
        unreachable!()
    }
}

type TimelineLog = Arc<Mutex<Vec<(&'static str, Instant)>>>;

struct FakeCamera {
    png: Vec<u8>,
    latest: Mutex<Option<CameraFrame>>,
    captures: AtomicUsize,
    events: Option<TimelineLog>,
}

impl FakeCamera {
    fn new() -> Self {
        Self {
            png: make_minimal_png(32, 24),
            latest: Mutex::new(None),
            captures: AtomicUsize::new(0),
            events: None,
        }
    }
}

#[async_trait]
impl CameraProvider for FakeCamera {
    async fn start(&self) {}
    async fn stop(&self) {}
    fn capture_status(&self) -> Value {
        json!({"active": true, "status": "active", "error": null})
    }
    fn latest_frame(&self) -> Option<CameraFrame> {
        self.latest.lock().unwrap().clone()
    }
    async fn capture_png(&self) -> Result<CameraFrame, CameraError> {
        self.captures.fetch_add(1, Ordering::Relaxed);
        let f = CameraFrame {
            png_bytes: self.png.clone(),
            width: 32,
            height: 24,
            captured_at: 1.0,
            source: "fake".into(),
        };
        *self.latest.lock().unwrap() = Some(f.clone());
        Ok(f)
    }
    async fn capture_burst(
        &self,
        count: Option<usize>,
        _interval_s: Option<f64>,
    ) -> Result<Vec<CameraFrame>, CameraError> {
        if let Some(ev) = &self.events {
            ev.lock().unwrap().push(("capture_start", Instant::now()));
        }
        let n = count.unwrap_or(2);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.capture_png().await?);
        }
        Ok(out)
    }
}

struct FakeSpeaker {
    played: Mutex<Vec<(AudioFormat, usize)>>,
    delay: Duration,
    events: Option<TimelineLog>,
}

impl FakeSpeaker {
    fn new() -> Self {
        Self {
            played: Mutex::new(Vec::new()),
            delay: Duration::ZERO,
            events: None,
        }
    }
}

#[async_trait]
impl SpeakerBackend for FakeSpeaker {
    async fn play_audio(
        &self,
        data: &[u8],
        format: AudioFormat,
        _sample_rate: Option<u32>,
        _channels: Option<u16>,
    ) -> Result<(), SpeakerError> {
        if let Some(ev) = &self.events {
            ev.lock().unwrap().push(("play_start", Instant::now()));
        }
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        self.played.lock().unwrap().push((format, data.len()));
        if let Some(ev) = &self.events {
            ev.lock().unwrap().push(("play_end", Instant::now()));
        }
        Ok(())
    }
    async fn stop_current(&self) {}
}

struct CustomRecognizer {
    gate: String,
    flight: String,
    requests: Mutex<Vec<TicketRecognitionRequest>>,
}

#[async_trait]
impl TicketRecognizer for CustomRecognizer {
    fn active_mode(&self) -> String {
        "test_agent".into()
    }
    async fn recognize(
        &self,
        request: &TicketRecognitionRequest,
    ) -> Result<TicketRecognitionResult, TicketRecognitionError> {
        self.requests.lock().unwrap().push(request.clone());
        let ticket = FlightTicketInfo {
            passenger_name: "李女士".into(),
            airline: "中国国航".into(),
            flight_number: self.flight.clone(),
            departure_airport: "北京首都".into(),
            arrival_airport: "上海虹桥".into(),
            terminal: "T3".into(),
            gate: self.gate.clone(),
            boarding_time: "09:30".into(),
            seat: "12C".into(),
            ..Default::default()
        };
        let speech = ticket.to_speech_text();
        Ok(TicketRecognitionResult {
            recognized: true,
            ticket: Some(ticket),
            speech_text: speech,
            provider: "test_agent".into(),
            is_placeholder: false,
            raw_response: Value::Null,
            error: String::new(),
        })
    }
}

struct FakeASR {
    texts: Mutex<VecDeque<String>>,
}

#[async_trait]
impl ASREngine for FakeASR {
    fn name(&self) -> &str {
        "fake_asr"
    }
    async fn transcribe(&self, _wav_bytes: &[u8]) -> Result<ASRResult, ASRError> {
        let text = self.texts.lock().unwrap().pop_front().unwrap_or_default();
        Ok(ASRResult {
            text,
            provider: "fake".into(),
            latency_ms: 10,
        })
    }
}

#[tokio::test]
async fn test_voice_keyword_gate_ignores_chatter_and_triggers_on_keyword() {
    let mut cfg = AppConfig {
        announce_before_scan: false,
        voice_ack_cue_enabled: true,
        trigger_cooldown_s: 0.0,
        ..Default::default()
    };
    cfg.tts.provider = "mock".into();
    cfg.asr.keyword_required = true;
    cfg.asr.keywords = vec!["机票".into(), "登机牌".into()];

    let mic = Arc::new(FakeMic::new());
    let cam = Arc::new(FakeCamera::new());
    let spk = Arc::new(FakeSpeaker::new());
    let rec = Arc::new(CustomRecognizer {
        gate: "C18".into(),
        flight: "CA1502".into(),
        requests: Mutex::new(Vec::new()),
    });
    let asr = Arc::new(FakeASR {
        texts: Mutex::new(VecDeque::from([
            "今天天气不错".into(),
            "帮我查一下机票登机口".into(),
        ])),
    });
    let tts = build_tts_engine(cfg.tts.clone()).unwrap();

    let pipeline = TicketAssistantPipeline::with_components(
        cfg,
        mic.clone(),
        cam.clone(),
        spk.clone(),
        rec.clone(),
        Some(asr),
        tts,
    );
    pipeline.start(true).await.unwrap();

    let seg = SpeechSegment {
        pcm16: vec![0, 0],
        wav_bytes: b"RIFFwav".to_vec(),
        sample_rate: 16000,
        channels: 1,
        duration_s: 1.0,
        peak_dbfs: -20.0,
        rms_dbfs: -25.0,
        captured_at: 1.0,
    };

    // 1) Non-keyword speech -> plays soft ack cue only, no camera capture
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(cam.captures.load(Ordering::Relaxed), 0);
    assert_eq!(spk.played.lock().unwrap().len(), 1);
    assert_eq!(spk.played.lock().unwrap()[0].0, AudioFormat::Pcm);
    assert_eq!(pipeline.status()["asr"]["last_transcript"], "今天天气不错");
    assert_eq!(pipeline.status()["asr"]["last_keyword"], "");

    // 2) Keyword speech -> soft ack cue + camera + recognizer + TTS
    pipeline.handle_voice_segment(seg).await;
    assert_eq!(pipeline.status()["run_count"], 1);
    assert_eq!(pipeline.status()["asr"]["last_keyword"], "机票");
    assert_eq!(cam.captures.load(Ordering::Relaxed), 2);
    assert_eq!(spk.played.lock().unwrap().len(), 3);
    assert!(
        rec.requests.lock().unwrap()[0]
            .user_prompt
            .contains("帮我查一下机票登机口")
    );

    pipeline.stop().await;
}

#[tokio::test]
async fn test_full_pipeline_echo_suppression_and_http_control() {
    let mut cfg = AppConfig {
        announce_before_scan: true,
        ..Default::default()
    };
    cfg.server.host = "127.0.0.1".into();
    cfg.server.port = 0;
    cfg.tts.provider = "mock".into();

    let mic = Arc::new(FakeMic::new());
    let cam = Arc::new(FakeCamera::new());
    let spk = Arc::new(FakeSpeaker::new());
    let rec = Arc::new(CustomRecognizer {
        gate: "414".into(),
        flight: "CA1502".into(),
        requests: Mutex::new(Vec::new()),
    });
    let tts = build_tts_engine(cfg.tts.clone()).unwrap();

    let pipeline = TicketAssistantPipeline::with_components(
        cfg.clone(),
        mic.clone(),
        cam.clone(),
        spk.clone(),
        rec.clone(),
        None,
        tts,
    );
    pipeline.start(true).await.unwrap();
    let mut server = ControlHTTPServer::start(&cfg.server, pipeline.clone())
        .await
        .unwrap();
    let addr = server.bound_address();
    let base = format!("http://{}:{}", addr.ip(), addr.port());
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // GET /health
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["phase"], "listening");
    assert_eq!(health["tts"]["provider"], "mock");
    assert_eq!(health["lounge"]["lounges"], json!(["V17"]));
    assert_eq!(health["lounge"]["gate_count"], 30);

    // POST /trigger
    let payload: Value = client
        .post(format!("{base}/trigger"))
        .json(&json!({ "prompt": "查一下登机口" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(payload["ok"], true);
    assert_eq!(payload["run"]["result"]["ticket"]["flight_number"], "CA1502");
    assert_eq!(
        payload["run"]["result"]["ticket"]["extra"]["lounge_distance"]["distance_m"],
        120
    );
    let spoken = payload["run"]["spoken_text"].as_str().unwrap();
    assert!(spoken.contains("尊敬的李女士旅客您好"));
    assert!(spoken.contains("从V17休息室前往414登机口距离120米，步行约2分钟。"));
    assert!(!spoken.contains("12C"));
    assert!(!spoken.contains("上海虹桥"));

    assert_eq!(rec.requests.lock().unwrap().len(), 1);
    assert_eq!(rec.requests.lock().unwrap()[0].frames.len(), 2);
    assert_eq!(spk.played.lock().unwrap().len(), 2);
    assert_eq!(
        *mic.suppress_events.lock().unwrap(),
        vec!["begin", "end", "begin", "end"]
    );

    // GET /frame
    let frame_resp = client.get(format!("{base}/frame")).send().await.unwrap();
    assert_eq!(frame_resp.headers()["content-type"], "image/png");
    let frame_bytes = frame_resp.bytes().await.unwrap();
    assert_eq!(parse_png_size(&frame_bytes).unwrap(), (32, 24));

    // GET /audio/latest
    let wav = pcm16_to_wav(&[0u8; 160], 16000, 1);
    *mic.latest_segment.lock().unwrap() = Some(SpeechSegment {
        pcm16: vec![0; 160],
        wav_bytes: wav,
        sample_rate: 16000,
        channels: 1,
        duration_s: 0.005,
        peak_dbfs: -96.0,
        rms_dbfs: -96.0,
        captured_at: 1.0,
    });
    let wav_resp = client
        .get(format!("{base}/audio/latest"))
        .send()
        .await
        .unwrap();
    assert_eq!(wav_resp.headers()["content-type"], "audio/wav");
    assert!(wav_resp.bytes().await.unwrap().starts_with(b"RIFF"));

    // POST /speak
    let speak_resp: Value = client
        .post(format!("{base}/speak"))
        .json(&json!({ "text": "测试播报" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(speak_resp["ok"], true);
    assert_eq!(speak_resp["spoken_text"], "测试播报");

    server.stop().await;
    pipeline.stop().await;
}

#[tokio::test]
async fn test_prompt_audio_is_cached_and_camera_captures_in_parallel() {
    struct CountingTTS {
        calls: Mutex<Vec<String>>,
    }
    #[async_trait]
    impl TTSEngine for CountingTTS {
        fn name(&self) -> &str {
            "counting_tts"
        }
        async fn synthesize(&self, text: &str) -> Result<TTSAudio, TTSError> {
            self.calls.lock().unwrap().push(text.to_owned());
            Ok(TTSAudio {
                data: pcm16_to_wav(&[0u8; 32], 16000, 1),
                format: AudioFormat::Wav,
                sample_rate: 16000,
                channels: 1,
            })
        }
    }

    let events = Arc::new(Mutex::new(Vec::new()));
    let cfg = AppConfig {
        announce_before_scan: true,
        scanning_prompt_text: "收到，马上识别。".into(),
        trigger_cooldown_s: 0.0,
        ..Default::default()
    };

    let mic = Arc::new(FakeMic::new());
    let mut cam_inner = FakeCamera::new();
    cam_inner.events = Some(events.clone());
    let cam = Arc::new(cam_inner);

    let mut spk_inner = FakeSpeaker::new();
    spk_inner.delay = Duration::from_millis(250);
    spk_inner.events = Some(events.clone());
    let spk = Arc::new(spk_inner);

    let rec = Arc::new(CustomRecognizer {
        gate: "H22".into(),
        flight: "AC2505".into(),
        requests: Mutex::new(Vec::new()),
    });
    let tts = Arc::new(CountingTTS {
        calls: Mutex::new(Vec::new()),
    });

    let pipeline = TicketAssistantPipeline::with_components(
        cfg,
        mic,
        cam,
        spk,
        rec,
        None,
        tts.clone(),
    );

    pipeline
        .trigger_ticket_scan("test1", None, None, false, None)
        .await
        .unwrap();
    pipeline
        .trigger_ticket_scan("test2", None, None, false, None)
        .await
        .unwrap();

    let prompt_count = tts
        .calls
        .lock()
        .unwrap()
        .iter()
        .filter(|s| s.as_str() == "收到，马上识别。")
        .count();
    assert_eq!(prompt_count, 1);

    let ev = events.lock().unwrap();
    let capture_t = ev
        .iter()
        .find(|(name, _)| *name == "capture_start")
        .unwrap()
        .1;
    let first_play_end_t = ev.iter().find(|(name, _)| *name == "play_end").unwrap().1;
    assert!(capture_t < first_play_end_t);
}

#[test]
fn test_xlsx_lounge_catalog_parsing() {
    let tmp = TempDir::new().unwrap();
    let xlsx_path = tmp.path().join("test_lounge.xlsx");
    {
        let file = std::fs::File::create(&xlsx_path).unwrap();
        let mut zw = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default();

        zw.start_file("xl/sharedStrings.xml", opts).unwrap();
        zw.write_all(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <si><t>起点位置</t></si>
  <si><t>V17休息室（国内）</t></si>
  <si><t>414</t></si>
  <si><t>120米</t></si>
  <si><t>中转柜台</t></si>
</sst>"#
                .as_bytes(),
        )
        .unwrap();

        zw.start_file("xl/worksheets/sheet1.xml", opts).unwrap();
        zw.write_all(
            br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="B1" t="s"><v>0</v></c></row>
    <row r="2">
      <c r="B2" t="s"><v>1</v></c>
      <c r="C2" t="s"><v>2</v></c>
      <c r="D2" t="s"><v>3</v></c>
      <c r="F2" t="s"><v>4</v></c>
      <c r="G2"><v>150</v></c>
    </row>
  </sheetData>
</worksheet>"#,
        )
        .unwrap();
        zw.finish().unwrap();
    }

    let cat = LoungeDistanceCatalog::from_file(Some(&xlsx_path), "V17", 75.0);
    assert_eq!(cat.lounge_ids(), vec!["V17"]);
    assert_eq!(cat.gate_count(), 1);
    let g = cat.lookup_gate("414", None).unwrap();
    assert_eq!(g.distance_m, 120);
    let lm = cat.lookup_landmark("中转柜台", None).unwrap();
    assert_eq!(lm.distance_m, 150);
}

#[tokio::test]
#[ignore = "requires live internet access to Microsoft Edge-TTS"]
async fn test_live_edge_tts_and_symphonia_decode() {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    let cfg = microduck_ticket_assistant::config::TTSConfig::default();
    let engine = microduck_ticket_assistant::tts::EdgeTTSEngine::new(cfg);
    let audio = engine
        .synthesize("收到，正在识别机票信息，请稍候。")
        .await
        .expect("live edge-tts synthesis failed");
    assert_eq!(audio.format, AudioFormat::Mp3);
    assert!(audio.data.len() > 5000, "unexpectedly small mp3: {}", audio.data.len());

    let (pcm, rate, ch) =
        microduck_ticket_assistant::hardware::speaker::decode_mp3_symphonia(&audio.data)
            .expect("symphonia mp3 decode failed");
    assert_eq!(rate, 24000);
    assert_eq!(ch, 1);
    assert!(pcm.len() > 40000, "unexpectedly small pcm: {}", pcm.len());
}

struct MockRobotRpc {
    ready: AtomicBool,
    calls: Mutex<Vec<(String, Value)>>,
}

impl MockRobotRpc {
    fn new(ready: bool) -> Self {
        Self {
            ready: AtomicBool::new(ready),
            calls: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl RobotRpc for MockRobotRpc {
    async fn call(&self, method: &str, params: Value) -> Result<Value, RobotError> {
        self.calls
            .lock()
            .unwrap()
            .push((method.to_owned(), params.clone()));
        let ready = self.ready.load(Ordering::Relaxed);
        match method {
            "robot.skills" => Ok(json!({
                "built_in": ["ground_pick", "sit_toggle"],
                "skills": [
                    {"name": "roulade", "duration": 3.0, "unwind_s": 0.0},
                    {"name": "kick_left", "duration": 0.5, "unwind_s": 0.0}
                ],
                "expressions": [
                    {"name": "yes", "label": "点头", "meaning": "肯定", "skill": "emotion_yes", "silent_skill": "emotion_silent_yes", "silent": false, "seconds": 1.2, "stays_seated": false},
                    {"name": "no", "label": "摇头", "meaning": "否认", "skill": "emotion_no", "silent_skill": "emotion_silent_no", "silent": false, "seconds": 1.5, "stays_seated": false},
                    {"name": "curious", "label": "好奇", "meaning": "好奇歪头", "skill": "emotion_curious", "silent_skill": "emotion_silent_curious", "silent": false, "seconds": 1.4, "stays_seated": false}
                ],
                "head_limits": {
                    "kind": "model_reference",
                    "unit": "rad",
                    "axes": {
                        "neck_pitch": {"min": -1.57, "max": 1.04},
                        "head_pitch": {"min": -1.57, "max": 1.57},
                        "head_yaw": {"min": -2.96, "max": 2.96},
                        "head_roll": {"min": -0.43, "max": 0.43}
                    }
                }
            })),
            "robot.busStatus" => Ok(json!({
                "fresh_sample": true,
                "mode": "motion",
                "phase": "control",
                "homed": ready,
                "policy_enabled": ready,
                "torque_off_pending": false,
                "active_model": "walk",
                "native": {
                    "torque_state_confirmed": ready,
                    "imu_ready": true
                }
            })),
            "robot.policies" => Ok(json!({ "sitting": false })),
            "robot.health" => Ok(json!({ "battery": {"percent": 82.0}, "cpu_temp_c": 51.5 })),
            "robot.do" => {
                let skill = params.get("skill").and_then(|v| v.as_str()).unwrap_or("");
                if skill == "emotion_status" {
                    Ok(json!({ "request_id": 11, "phase": "completed" }))
                } else if skill.starts_with("emotion_") {
                    Ok(json!({ "accepted": true, "request_id": 11 }))
                } else {
                    Ok(json!({ "accepted": true }))
                }
            }
            _ => Ok(json!({ "accepted": true })),
        }
    }
}

struct FakeActionRouter {
    seen: Mutex<Vec<String>>,
}

impl FakeActionRouter {
    fn new() -> Self {
        Self {
            seen: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl ActionRouter for FakeActionRouter {
    fn model_name(&self) -> &str {
        "fake-qwen-flash"
    }
    async fn route(
        &self,
        transcript: &str,
        _catalog: &RobotCatalog,
        _head_rad: f64,
    ) -> Result<RouteDecision, RouterError> {
        self.seen.lock().unwrap().push(transcript.to_owned());
        if transcript.contains("往前走") {
            Ok(RouteDecision::RobotAction {
                tool: "walk_short".into(),
                arguments: json!({"vx": 0.15, "vy": 0.0, "vyaw": 0.0, "seconds": 0.12}),
                latency_ms: 42,
            })
        } else if transcript.contains("点个头") {
            Ok(RouteDecision::RobotAction {
                tool: "express_emotion".into(),
                arguments: json!({"emotion": "yes"}),
                latency_ms: 35,
            })
        } else {
            Ok(RouteDecision::StaySilent { latency_ms: 20 })
        }
    }
}

#[tokio::test]
async fn test_voice_llm_robot_actions_echo_suppression_safety_and_http() {
    let mut cfg = AppConfig {
        announce_before_scan: false,
        voice_ack_cue_enabled: false,
        trigger_cooldown_s: 0.0,
        ..Default::default()
    };
    cfg.server.host = "127.0.0.1".into();
    cfg.server.port = 0;
    cfg.tts.provider = "mock".into();
    cfg.asr.keyword_required = true;
    cfg.robot.enabled = true;
    cfg.robot.default_mode = "leisure".into();
    cfg.robot.padd_lease_enabled = false;
    cfg.robot.speak_on_denied = true;

    let mic = Arc::new(FakeMic::new());
    let cam = Arc::new(FakeCamera::new());
    let spk = Arc::new(FakeSpeaker::new());
    let rec = Arc::new(CustomRecognizer {
        gate: "414".into(),
        flight: "CA1502".into(),
        requests: Mutex::new(Vec::new()),
    });
    let asr = Arc::new(FakeASR {
        texts: Mutex::new(VecDeque::from([
            "今天天气不错".into(),
            "小鸭，往前走两步".into(),
            "小鸭，点个头".into(),
            "小鸭，点个头".into(),
            "小鸭，帮我查一下机票".into(),
        ])),
    });
    let tts = build_tts_engine(cfg.tts.clone()).unwrap();
    let rpc = Arc::new(MockRobotRpc::new(true));
    let gate = Arc::new(RobotActionGate::with_rpc(cfg.robot.clone(), rpc.clone()));
    let router = Arc::new(FakeActionRouter::new());

    let pipeline = TicketAssistantPipeline::with_robot_components(
        cfg.clone(),
        mic.clone(),
        cam.clone(),
        spk.clone(),
        rec.clone(),
        Some(asr),
        tts,
        Some(gate),
        Some(router.clone()),
    );
    pipeline.start(true).await.unwrap();

    let seg = SpeechSegment {
        pcm16: vec![0, 0],
        wav_bytes: b"RIFFwav".to_vec(),
        sample_rate: 16000,
        channels: 1,
        duration_s: 1.0,
        peak_dbfs: -20.0,
        rms_dbfs: -25.0,
        captured_at: 1.0,
    };

    // 1) Irrelevant chatter -> StaySilent: no camera, no robot motion, no speech
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(cam.captures.load(Ordering::Relaxed), 0);
    assert_eq!(spk.played.lock().unwrap().len(), 0);

    // 2) "小鸭，往前走两步" -> does NOT hijack into ticket scan, runs walk_short & ends with zero stop
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(cam.captures.load(Ordering::Relaxed), 0);
    {
        let calls = rpc.calls.lock().unwrap();
        let last_move = calls
            .iter()
            .rev()
            .find(|(m, _)| m == "robot.move")
            .expect("expected robot.move calls");
        assert_eq!(last_move.1, json!({"vx": 0.0, "vy": 0.0, "vyaw": 0.0}));
    }

    // 3) "小鸭，点个头" (audible expression) -> must wrap with microphone begin_suppress/end_suppress
    let suppress_before = mic.suppress_events.lock().unwrap().len();
    pipeline.handle_voice_segment(seg.clone()).await;
    let suppress_after = mic.suppress_events.lock().unwrap().clone();
    assert_eq!(
        &suppress_after[suppress_before..],
        &["begin", "end"],
        "audible express_emotion must suppress microphone"
    );

    // 4) Unhomed safety gate: "小鸭，点个头" must be DENIED, speak polite hint, NEVER call robot.init
    rpc.ready.store(false, Ordering::Relaxed);
    let spk_before = spk.played.lock().unwrap().len();
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(
        spk.played.lock().unwrap().len(),
        spk_before + 1,
        "denied voice action should speak polite reminder"
    );
    assert!(
        !rpc.calls.lock().unwrap().iter().any(|(m, _)| m == "robot.init"),
        "AI must never auto-call robot.init"
    );

    // 5) "小鸭，帮我查一下机票" -> hits fast-path ticket keyword WITHOUT calling LLM router
    let router_calls_before = router.seen.lock().unwrap().len();
    pipeline.handle_voice_segment(seg).await;
    assert_eq!(
        router.seen.lock().unwrap().len(),
        router_calls_before,
        "explicit ticket keyword must bypass LLM router on 0ms fast path"
    );
    assert_eq!(pipeline.status()["run_count"], 1);

    // 6) HTTP endpoints: GET /robot/status and POST /robot/voice-route (dry-run execute: false)
    let mut server = ControlHTTPServer::start(&cfg.server, pipeline.clone())
        .await
        .unwrap();
    let addr = server.bound_address();
    let base = format!("http://{}:{}", addr.ip(), addr.port());
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    let status: Value = client
        .get(format!("{base}/robot/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["enabled"], true);
    assert_eq!(status["readiness"]["connected"], true);
    assert_eq!(status["readiness"]["motion_ready"], false);
    assert_eq!(status["catalog"]["expressions"].as_array().unwrap().len(), 3);

    let route_dry: Value = client
        .post(format!("{base}/robot/voice-route"))
        .json(&json!({"text": "往前走两步", "execute": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(route_dry["ok"], true);
    assert_eq!(route_dry["decision"], "robot_action");
    assert_eq!(route_dry["tool"], "walk_short");
    assert_eq!(route_dry["executed"], false);

    // Execute when unhomed -> returns 409 Conflict cleanly
    let route_exec = client
        .post(format!("{base}/robot/voice-route"))
        .json(&json!({"text": "点个头", "execute": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(route_exec.status(), reqwest::StatusCode::CONFLICT);
    let route_exec_json: Value = route_exec.json().await.unwrap();
    assert_eq!(route_exec_json["ok"], false);
    assert!(route_exec_json["error"].as_str().unwrap().contains("尚未回 HOME"));

    server.stop().await;
    pipeline.stop().await;
}

#[tokio::test]
async fn test_voice_enable_double_guard_and_instant_relax() {
    struct StatefulPowerRpc {
        homed: AtomicBool,
        policy: AtomicBool,
        calls: Mutex<Vec<String>>,
    }
    #[async_trait]
    impl RobotRpc for StatefulPowerRpc {
        async fn call(&self, method: &str, params: Value) -> Result<Value, RobotError> {
            self.calls.lock().unwrap().push(method.to_owned());
            match method {
                "robot.skills" => Ok(json!({
                    "built_in": ["sit_toggle"],
                    "skills": [],
                    "expressions": [
                        {"name": "yes", "label": "点头", "meaning": "肯定", "skill": "emotion_yes", "silent_skill": "emotion_silent_yes", "silent": false, "seconds": 1.0}
                    ],
                    "head_limits": {"axes": {}}
                })),
                "robot.init" => {
                    self.homed.store(true, Ordering::SeqCst);
                    Ok(json!({ "accepted": true }))
                }
                "robot.enable" => {
                    let on = params.get("on").and_then(|v| v.as_bool()).unwrap_or(false);
                    self.policy.store(on, Ordering::SeqCst);
                    Ok(json!({ "accepted": true }))
                }
                "robot.relax" => {
                    self.homed.store(false, Ordering::SeqCst);
                    self.policy.store(false, Ordering::SeqCst);
                    Ok(json!({ "accepted": true }))
                }
                "robot.busStatus" => {
                    let h = self.homed.load(Ordering::SeqCst);
                    let p = self.policy.load(Ordering::SeqCst);
                    Ok(json!({
                        "fresh_sample": true,
                        "mode": "motion",
                        "phase": "control",
                        "homed": h,
                        "policy_enabled": p,
                        "torque_off_pending": false,
                        "active_model": if p { Value::String("walk".into()) } else { Value::Null },
                        "native": {"torque_state_confirmed": h, "imu_ready": true}
                    }))
                }
                "robot.policies" => Ok(json!({"sitting": false})),
                "robot.health" => Ok(json!({"battery": {"percent": 70.0}, "cpu_temp_c": 50.0})),
                "robot.do" => {
                    let skill = params.get("skill").and_then(|v| v.as_str()).unwrap_or("");
                    if skill == "emotion_status" {
                        Ok(json!({"request_id": 5, "phase": "completed"}))
                    } else {
                        Ok(json!({"accepted": true, "request_id": 5}))
                    }
                }
                _ => Ok(json!({"accepted": true})),
            }
        }
    }

    struct HallucinatingEnableRouter {
        calls: AtomicUsize,
    }
    #[async_trait]
    impl ActionRouter for HallucinatingEnableRouter {
        fn model_name(&self) -> &str {
            "hallucinating-test"
        }
        async fn route(
            &self,
            transcript: &str,
            _catalog: &RobotCatalog,
            _head_rad: f64,
        ) -> Result<RouteDecision, RouterError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if transcript.contains("点个头") {
                Ok(RouteDecision::RobotAction {
                    tool: "express_emotion".into(),
                    arguments: json!({"emotion": "yes"}),
                    latency_ms: 10,
                })
            } else {
                // Intentionally always proposes enable_robot to verify Rust double-guard!
                Ok(RouteDecision::RobotAction {
                    tool: "enable_robot".into(),
                    arguments: json!({}),
                    latency_ms: 10,
                })
            }
        }
    }

    let mut cfg = AppConfig {
        announce_before_scan: false,
        voice_ack_cue_enabled: false,
        trigger_cooldown_s: 0.0,
        ..Default::default()
    };
    cfg.tts.provider = "mock".into();
    cfg.asr.keyword_required = true;
    cfg.robot.enabled = true;
    cfg.robot.padd_lease_enabled = false;
    cfg.robot.allow_voice_enable = true;

    let mic = Arc::new(FakeMic::new());
    let cam = Arc::new(FakeCamera::new());
    let spk = Arc::new(FakeSpeaker::new());
    let rec = Arc::new(CustomRecognizer {
        gate: "414".into(),
        flight: "CA1502".into(),
        requests: Mutex::new(Vec::new()),
    });
    let asr = Arc::new(FakeASR {
        texts: Mutex::new(VecDeque::from([
            "今天真开心".into(),
            "它现在还没有使能".into(),
            "小鸭使能".into(),
            "小鸭，点个头".into(),
            "小鸭卸力".into(),
        ])),
    });
    let tts = build_tts_engine(cfg.tts.clone()).unwrap();
    let rpc = Arc::new(StatefulPowerRpc {
        homed: AtomicBool::new(false),
        policy: AtomicBool::new(false),
        calls: Mutex::new(Vec::new()),
    });
    let gate = Arc::new(RobotActionGate::with_rpc(cfg.robot.clone(), rpc.clone()));
    let router = Arc::new(HallucinatingEnableRouter {
        calls: AtomicUsize::new(0),
    });

    let pipeline = TicketAssistantPipeline::with_robot_components(
        cfg,
        mic,
        cam,
        spk.clone(),
        rec,
        Some(asr),
        tts,
        Some(gate.clone()),
        Some(router.clone()),
    );
    pipeline.start(true).await.unwrap();

    let seg = SpeechSegment {
        pcm16: vec![0, 0],
        wav_bytes: b"RIFFwav".to_vec(),
        sample_rate: 16000,
        channels: 1,
        duration_s: 1.0,
        peak_dbfs: -20.0,
        rms_dbfs: -25.0,
        captured_at: 1.0,
    };

    // 1) Even if LLM hallucinates `enable_robot` on chatter or a question, Rust hard-blocks it!
    pipeline.handle_voice_segment(seg.clone()).await;
    pipeline.handle_voice_segment(seg.clone()).await;
    assert!(!rpc.homed.load(Ordering::SeqCst));
    assert!(!rpc.policy.load(Ordering::SeqCst));
    assert_eq!(spk.played.lock().unwrap().len(), 0);

    // 2) Explicit "小鸭使能" passes double guard -> speaks safety warning + runs init & enable + confirms
    pipeline.handle_voice_segment(seg.clone()).await;
    assert!(gate.readiness().await.motion_ready);
    assert_eq!(spk.played.lock().unwrap().len(), 2); // warning + ready confirmation

    // 3) Now "小鸭，点个头" works smoothly!
    pipeline.handle_voice_segment(seg.clone()).await;
    assert!(rpc.calls.lock().unwrap().iter().any(|m| m == "robot.do"));

    // 4) Instant emergency "小鸭卸力" bypasses LLM (0ms fast-path) and cuts torque immediately!
    let router_before = router.calls.load(Ordering::SeqCst);
    pipeline.handle_voice_segment(seg).await;
    assert_eq!(
        router.calls.load(Ordering::SeqCst),
        router_before,
        "instant relax must bypass LLM"
    );
    assert!(!gate.readiness().await.motion_ready);

    // 5) HTTP POST /robot/sequence runs multi-step combo & suppresses mic only during audible step
    let mut http_cfg = AppConfig::default();
    http_cfg.server.host = "127.0.0.1".into();
    http_cfg.server.port = 0;
    let mut server = ControlHTTPServer::start(&http_cfg.server, pipeline.clone())
        .await
        .unwrap();
    let addr = server.bound_address();
    let base = format!("http://{}:{}", addr.ip(), addr.port());
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // Enable via HTTP POST /robot/enable first
    let en_resp: Value = client
        .post(format!("{base}/robot/enable"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(en_resp["ok"], true);

    let seq_resp: Value = client
        .post(format!("{base}/robot/sequence"))
        .json(&json!({
            "steps": [
                {"tool": "express_emotion", "arguments": {"emotion": "yes"}},
                {"tool": "wait", "arguments": {"seconds": 0.1}}
            ]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(seq_resp["ok"], true);
    assert_eq!(seq_resp["execution"]["tool"], "run_sequence");
    assert_eq!(seq_resp["execution"]["status"], "completed");
    assert_eq!(
        seq_resp["execution"]["arguments"]["steps"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    server.stop().await;
    pipeline.stop().await;
}

#[tokio::test]
async fn test_chat_react_quiet_when_unhomed_throttled_and_min_chars() {
    struct ChatReactRouter;
    #[async_trait]
    impl ActionRouter for ChatReactRouter {
        fn model_name(&self) -> &str {
            "fake-chat-react"
        }
        async fn route(
            &self,
            _transcript: &str,
            _catalog: &RobotCatalog,
            _head_rad: f64,
        ) -> Result<RouteDecision, RouterError> {
            Ok(RouteDecision::RobotAction {
                tool: "chat_react".into(),
                arguments: json!({"emotion": "yes"}),
                latency_ms: 15,
            })
        }
    }

    let mut cfg = AppConfig {
        announce_before_scan: false,
        voice_ack_cue_enabled: false,
        trigger_cooldown_s: 0.0,
        ..Default::default()
    };
    cfg.tts.provider = "mock".into();
    cfg.asr.keyword_required = true;
    cfg.robot.enabled = true;
    cfg.robot.padd_lease_enabled = false;
    cfg.robot.chat_react_enabled = true;
    cfg.robot.chat_react_cooldown_s = 60.0;
    cfg.robot.chat_react_min_chars = 3;
    cfg.robot.chat_wake_required = false;

    let mic = Arc::new(FakeMic::new());
    let cam = Arc::new(FakeCamera::new());
    let spk = Arc::new(FakeSpeaker::new());
    let rec = Arc::new(CustomRecognizer {
        gate: "414".into(),
        flight: "CA1502".into(),
        requests: Mutex::new(Vec::new()),
    });
    let asr = Arc::new(FakeASR {
        texts: Mutex::new(VecDeque::from([
            "今天午饭吃什么好呢".into(), // 1) unhomed -> silently skipped, no speech nag
            "嗯。".into(),               // 2) enabled but too short -> skipped
            "今天天气真不错呀".into(),   // 3) enabled -> reacts with emotion_yes + mic suppress
            "那我们下午去喝咖啡吧".into(), // 4) within 60s cooldown -> skipped
        ])),
    });
    let tts = build_tts_engine(cfg.tts.clone()).unwrap();
    let rpc = Arc::new(MockRobotRpc::new(false));
    let gate = Arc::new(RobotActionGate::with_rpc(cfg.robot.clone(), rpc.clone()));

    let pipeline = TicketAssistantPipeline::with_robot_components(
        cfg,
        mic.clone(),
        cam,
        spk.clone(),
        rec,
        Some(asr),
        tts,
        Some(gate),
        Some(Arc::new(ChatReactRouter)),
    );
    pipeline.start(true).await.unwrap();

    let seg = SpeechSegment {
        pcm16: vec![0, 0],
        wav_bytes: b"RIFFwav".to_vec(),
        sample_rate: 16000,
        channels: 1,
        duration_s: 1.0,
        peak_dbfs: -20.0,
        rms_dbfs: -25.0,
        captured_at: 1.0,
    };

    // 1) Unhomed -> silent skip, zero TTS nags, zero robot.do
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(spk.played.lock().unwrap().len(), 0);
    assert!(!rpc.calls.lock().unwrap().iter().any(|(m, _)| m == "robot.do"));

    // Enable duck
    rpc.ready.store(true, Ordering::SeqCst);

    // 2) Too short ("嗯。") -> skipped
    pipeline.handle_voice_segment(seg.clone()).await;
    assert!(!rpc.calls.lock().unwrap().iter().any(|(m, _)| m == "robot.do"));

    // 3) Normal chat -> executes emotion_yes with echo suppression
    pipeline.handle_voice_segment(seg.clone()).await;
    let do_count = rpc
        .calls
        .lock()
        .unwrap()
        .iter()
        .filter(|(m, p)| m == "robot.do" && p["skill"] == "emotion_yes")
        .count();
    assert_eq!(do_count, 1);
    assert_eq!(*mic.suppress_events.lock().unwrap(), vec!["begin", "end"]);

    // 4) Follow-up chat within cooldown -> throttled, still only 1 emotion_yes
    pipeline.handle_voice_segment(seg).await;
    let do_count_after = rpc
        .calls
        .lock()
        .unwrap()
        .iter()
        .filter(|(m, p)| m == "robot.do" && p["skill"] == "emotion_yes")
        .count();
    assert_eq!(do_count_after, 1);

    pipeline.stop().await;
}

#[tokio::test]
async fn test_ticket_speech_drives_lip_sync_and_closes_mouth() {
    let mut cfg = AppConfig {
        announce_before_scan: false,
        voice_ack_cue_enabled: false,
        trigger_cooldown_s: 0.0,
        ..Default::default()
    };
    cfg.tts.provider = "mock".into();
    cfg.robot.enabled = true;
    cfg.robot.padd_lease_enabled = false;
    cfg.robot.speech_mouth_enabled = true;

    let mic = Arc::new(FakeMic::new());
    let cam = Arc::new(FakeCamera::new());
    let mut spk_inner = FakeSpeaker::new();
    // Simulate real playback time (~220ms) so lip-sync frames stream out during playback
    spk_inner.delay = Duration::from_millis(220);
    let spk = Arc::new(spk_inner);
    let rec = Arc::new(CustomRecognizer {
        gate: "H22".into(),
        flight: "AC2505".into(),
        requests: Mutex::new(Vec::new()),
    });
    let tts = build_tts_engine(cfg.tts.clone()).unwrap();
    let rpc = Arc::new(MockRobotRpc::new(true));
    let gate = Arc::new(RobotActionGate::with_rpc(cfg.robot.clone(), rpc.clone()));

    let pipeline = TicketAssistantPipeline::with_robot_components(
        cfg,
        mic,
        cam,
        spk,
        rec,
        None,
        tts,
        Some(gate),
        None,
    );
    pipeline.start(false).await.unwrap();

    pipeline
        .trigger_ticket_scan("test_lip_sync", None, None, false, Some(false))
        .await
        .unwrap();

    let mouth_vals: Vec<f64> = rpc
        .calls
        .lock()
        .unwrap()
        .iter()
        .filter(|(m, _)| m == "robot.mouth")
        .filter_map(|(_, p)| p["open"].as_f64())
        .collect();
    assert!(
        mouth_vals.iter().any(|&v| v > 0.2),
        "expected lip-sync mouth movement during ticket speech, got {mouth_vals:?}"
    );
    assert_eq!(
        mouth_vals.last().copied(),
        Some(0.0),
        "beak must close cleanly after ticket announcement"
    );

    pipeline.stop().await;
}

struct DelayedASR {
    texts: Mutex<VecDeque<String>>,
    delay: Duration,
}

#[async_trait]
impl ASREngine for DelayedASR {
    fn name(&self) -> &str {
        "delayed_fake"
    }

    async fn transcribe(&self, _audio_wav: &[u8]) -> Result<ASRResult, ASRError> {
        tokio::time::sleep(self.delay).await;
        let text = self.texts.lock().unwrap().pop_front().unwrap_or_default();
        Ok(ASRResult {
            text,
            provider: "delayed_fake".into(),
            latency_ms: self.delay.as_millis() as u64,
        })
    }
}

#[tokio::test]
async fn test_fast_path_wake_filter_and_pending_voice_queue() {
    let mut cfg = AppConfig {
        announce_before_scan: false,
        voice_ack_cue_enabled: false,
        trigger_cooldown_s: 0.0,
        ..Default::default()
    };
    cfg.tts.provider = "mock".into();
    cfg.asr.keyword_required = true;
    cfg.robot.enabled = true;
    cfg.robot.default_mode = "leisure".into();
    cfg.robot.padd_lease_enabled = false;

    let mic = Arc::new(FakeMic::new());
    let cam = Arc::new(FakeCamera::new());
    let spk = Arc::new(FakeSpeaker::new());
    let rec = Arc::new(CustomRecognizer {
        gate: "414".into(),
        flight: "CA1502".into(),
        requests: Mutex::new(Vec::new()),
    });
    let asr = Arc::new(DelayedASR {
        texts: Mutex::new(VecDeque::from([
            "小鸭".into(),
            "向右转".into(),
            "先向右转，然后大笑".into(),
        ])),
        delay: Duration::from_millis(60),
    });
    let tts = build_tts_engine(cfg.tts.clone()).unwrap();
    let rpc = Arc::new(MockRobotRpc::new(true));
    let gate = Arc::new(RobotActionGate::with_rpc(cfg.robot.clone(), rpc.clone()));
    let router = Arc::new(FakeActionRouter::new());

    let pipeline = TicketAssistantPipeline::with_robot_components(
        cfg,
        mic,
        cam,
        spk,
        rec,
        Some(asr),
        tts,
        Some(gate),
        Some(router.clone()),
    );
    pipeline.start(true).await.unwrap();

    let seg = SpeechSegment {
        pcm16: vec![0, 0],
        wav_bytes: b"RIFFwav".to_vec(),
        sample_rate: 16000,
        channels: 1,
        duration_s: 0.8,
        peak_dbfs: -20.0,
        rms_dbfs: -25.0,
        captured_at: 1.0,
    };

    // Simulate speaking "小鸭" followed 20ms later by "向右转" while ASR is still busy:
    // "小鸭" must be 0ms ignored without calling LLM, and "向右转" must be queued (NOT dropped!)
    // and execute calibrated 2.3s right turn via 0ms fast-path!
    let p1 = pipeline.clone();
    let s1 = seg.clone();
    let h1 = tokio::spawn(async move {
        p1.handle_voice_segment(s1).await;
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    pipeline.handle_voice_segment(seg.clone()).await;
    h1.await.unwrap();

    assert_eq!(
        router.seen.lock().unwrap().len(),
        0,
        "pure wake word and direct turn command must NOT call slow LLM router"
    );
    assert!(
        rpc.calls
            .lock()
            .unwrap()
            .iter()
            .any(|(m, p)| m == "robot.move" && p["vyaw"].as_f64() == Some(-1.0)),
        "queued right-turn command after wake word must execute robot.move(vyaw=-1.0)"
    );

    // Multi-step combo MUST still route through the LLM router!
    pipeline.handle_voice_segment(seg).await;
    assert_eq!(
        router.seen.lock().unwrap().len(),
        1,
        "multi-step combo must still go through LLM ActionRouter"
    );

    pipeline.stop().await;
}

struct HistoryCapturingReplyRouter {
    seen_history_lens: Mutex<Vec<usize>>,
}

#[async_trait]
impl ActionRouter for HistoryCapturingReplyRouter {
    fn model_name(&self) -> &str {
        "fake-reply-router"
    }

    async fn route(
        &self,
        _transcript: &str,
        _catalog: &RobotCatalog,
        _head_rad: f64,
    ) -> Result<RouteDecision, microduck_ticket_assistant::robot::router::RouterError> {
        Ok(RouteDecision::StaySilent { latency_ms: 1 })
    }

    async fn route_with_history(
        &self,
        transcript: &str,
        _catalog: &RobotCatalog,
        _head_rad: f64,
        history: &[microduck_ticket_assistant::robot::ConversationTurn],
    ) -> Result<RouteDecision, microduck_ticket_assistant::robot::router::RouterError> {
        self.seen_history_lens.lock().unwrap().push(history.len());
        Ok(RouteDecision::RobotAction {
            tool: "reply_and_react".into(),
            arguments: json!({
                "speech": format!("听到你说{}啦！", transcript.chars().take(6).collect::<String>()),
                "emotion": "curious"
            }),
            latency_ms: 5,
        })
    }
}

#[tokio::test]
async fn test_reply_and_react_wake_ack_meta_filter_and_multi_turn_history() {
    let mut cfg = AppConfig {
        announce_before_scan: false,
        voice_ack_cue_enabled: false,
        trigger_cooldown_s: 0.0,
        ..Default::default()
    };
    cfg.tts.provider = "mock".into();
    cfg.asr.keyword_required = true;
    cfg.robot.enabled = true;
    cfg.robot.padd_lease_enabled = false;
    cfg.robot.chat_reply_enabled = true;
    cfg.robot.chat_wake_required = true;
    cfg.robot.chat_window_s = 25.0;
    cfg.robot.wake_ack_text = "在呢！".into();

    let mic = Arc::new(FakeMic::new());
    let cam = Arc::new(FakeCamera::new());
    let spk = Arc::new(FakeSpeaker::new());
    let rec = Arc::new(CustomRecognizer {
        gate: "414".into(),
        flight: "CA1502".into(),
        requests: Mutex::new(Vec::new()),
    });
    let asr = Arc::new(FakeASR {
        texts: Mutex::new(VecDeque::from([
            "你先去上厕所，等会儿我再给你说。".into(),
            "南北高架和匝道都堵死了。".into(),
            "（无清晰人类说话内容）".into(),
            "小鸭".into(),
            "你压根儿不懂我".into(),
            "那你再猜猜".into(),
            "没事了".into(),
            "知道了".into(),
        ])),
    });
    let tts = build_tts_engine(cfg.tts.clone()).unwrap();
    let rpc = Arc::new(MockRobotRpc::new(true));
    let gate = Arc::new(RobotActionGate::with_rpc(cfg.robot.clone(), rpc.clone()));
    let router = Arc::new(HistoryCapturingReplyRouter {
        seen_history_lens: Mutex::new(Vec::new()),
    });

    let pipeline = TicketAssistantPipeline::with_robot_components(
        cfg,
        mic,
        cam,
        spk.clone(),
        rec,
        Some(asr),
        tts,
        Some(gate),
        Some(router.clone()),
    );
    pipeline.start(true).await.unwrap();

    let seg = SpeechSegment {
        pcm16: vec![0, 0],
        wav_bytes: b"RIFFwav".to_vec(),
        sample_rate: 16000,
        channels: 1,
        duration_s: 0.8,
        peak_dbfs: -20.0,
        rms_dbfs: -25.0,
        captured_at: 1.0,
    };

    // 1) Office bystander chatter while in standby -> 0ms silent drop (no LLM, no speech)
    pipeline.handle_voice_segment(seg.clone()).await;
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(router.seen_history_lens.lock().unwrap().len(), 0);
    assert_eq!(spk.played.lock().unwrap().len(), 0);
    assert_eq!(pipeline.robot_status().await["chat_window_active"], false);

    // 2) Parenthetical ASR meta-comment -> 0ms silent drop (no LLM, no speech)
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(router.seen_history_lens.lock().unwrap().len(), 0);
    assert_eq!(spk.played.lock().unwrap().len(), 0);

    // 3) Pure wake word "小鸭" -> plays cached "在呢！" at 0ms, lifts head up attentively, AND opens 25s conversation window
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(router.seen_history_lens.lock().unwrap().len(), 0);
    assert_eq!(spk.played.lock().unwrap().len(), 1);
    assert_eq!(pipeline.robot_status().await["chat_window_active"], true);
    assert!(
        rpc.calls.lock().unwrap().iter().any(|(m, p)| {
            m == "robot.head"
                && p["head_pitch"].as_f64().unwrap_or(0.0) <= -1.0
                && p["neck_pitch"].as_f64().unwrap_or(0.0) >= 0.20
        }),
        "listening/wake must tilt duck head upward to face the speaker"
    );

    // 4) Natural chat inside 25s window WITHOUT repeating "小鸭" -> calls router with 1 history turn,
    //    speaks reply_and_react while KEEPING head lifted UP (with curious roll tilt) instead of
    //    letting built-in emotion_silent_* pull the head back down!
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(*router.seen_history_lens.lock().unwrap(), vec![1]);
    assert_eq!(spk.played.lock().unwrap().len(), 2);
    assert!(
        rpc.calls.lock().unwrap().iter().any(|(m, p)| {
            m == "robot.head"
                && p["head_pitch"].as_f64().unwrap_or(0.0) <= -1.0
                && p["head_roll"].as_f64().unwrap_or(0.0).abs() >= 0.15
        }),
        "reply_and_react must keep head lifted up with expressive roll tilt while speaking"
    );
    assert!(
        !rpc.calls
            .lock()
            .unwrap()
            .iter()
            .any(|(m, p)| m == "robot.do" && p["skill"] == "emotion_silent_curious"),
        "when listening_head_up_enabled is true, speaking must not invoke emotion_silent_* that pulls head down"
    );

    // 5) Next chat turn inside 25s window receives 2 turns of multi-turn context!
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(*router.seen_history_lens.lock().unwrap(), vec![1, 2]);
    assert_eq!(spk.played.lock().unwrap().len(), 3);

    // 6) Dismiss phrase "没事了" -> 0ms closes conversation window silently (no talk-back)
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(pipeline.robot_status().await["chat_window_active"], false);
    assert_eq!(spk.played.lock().unwrap().len(), 3);

    // 7) Subsequent office chatter "知道了" -> 0ms dropped again (back in quiet standby!)
    pipeline.handle_voice_segment(seg).await;
    assert_eq!(*router.seen_history_lens.lock().unwrap(), vec![1, 2]);
    assert_eq!(spk.played.lock().unwrap().len(), 3);

    pipeline.stop().await;
}

#[tokio::test]
async fn test_work_and_leisure_mode_isolation_voice_and_http() {
    struct CapturingTTS {
        spoken: Mutex<Vec<String>>,
    }
    #[async_trait]
    impl TTSEngine for CapturingTTS {
        fn name(&self) -> &str {
            "capturing_tts"
        }
        async fn synthesize(&self, text: &str) -> Result<TTSAudio, TTSError> {
            self.spoken.lock().unwrap().push(text.to_owned());
            Ok(TTSAudio {
                data: pcm16_to_wav(&[0u8; 32], 16000, 1),
                format: AudioFormat::Wav,
                sample_rate: 16000,
                channels: 1,
            })
        }
    }

    let mut cfg = AppConfig {
        announce_before_scan: false,
        voice_ack_cue_enabled: false,
        trigger_cooldown_s: 0.0,
        ..Default::default()
    };
    cfg.server.host = "127.0.0.1".into();
    cfg.server.port = 0;
    cfg.asr.keyword_required = true;
    cfg.robot.enabled = true;
    cfg.robot.padd_lease_enabled = false;
    cfg.robot.speak_on_denied = true;
    cfg.robot.listening_head_up_enabled = false;
    cfg.robot.wake_ack_text = String::new();

    let mic = Arc::new(FakeMic::new());
    let cam = Arc::new(FakeCamera::new());
    let spk = Arc::new(FakeSpeaker::new());
    let rec = Arc::new(CustomRecognizer {
        gate: "414".into(),
        flight: "CA1502".into(),
        requests: Mutex::new(Vec::new()),
    });
    let asr = Arc::new(FakeASR {
        texts: Mutex::new(VecDeque::from([
            "往前走两步".into(),
            "跟着我".into(),
            "切换休闲模式".into(),
            "切换工作模式".into(),
        ])),
    });
    let tts = Arc::new(CapturingTTS {
        spoken: Mutex::new(Vec::new()),
    });
    let rpc = Arc::new(MockRobotRpc::new(true));
    let gate = Arc::new(RobotActionGate::with_rpc(cfg.robot.clone(), rpc.clone()));
    let router = Arc::new(FakeActionRouter::new());

    let pipeline = TicketAssistantPipeline::with_robot_components(
        cfg.clone(),
        mic,
        cam,
        spk,
        rec,
        Some(asr),
        tts.clone(),
        Some(gate),
        Some(router.clone()),
    );
    pipeline.start(true).await.unwrap();

    let mut server = ControlHTTPServer::start(&cfg.server, pipeline.clone())
        .await
        .unwrap();
    let addr = server.bound_address();
    let base = format!("http://{}:{}", addr.ip(), addr.port());
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // 1) Boots safely in Work Mode
    let mode_get: Value = client
        .get(format!("{base}/robot/mode"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mode_get["ok"], true);
    assert_eq!(mode_get["mode"], "work");
    assert_eq!(mode_get["label"], "工作模式");
    assert_eq!(pipeline.status()["robot"]["mode"], "work");
    assert_eq!(pipeline.robot_status().await["mode"], "work");

    let seg = SpeechSegment {
        pcm16: vec![0, 0],
        wav_bytes: b"RIFFwav".to_vec(),
        sample_rate: 16000,
        channels: 1,
        duration_s: 0.8,
        peak_dbfs: -20.0,
        rms_dbfs: -25.0,
        captured_at: 1.0,
    };

    // 2) Voice "往前走两步" & "跟着我" in Work Mode -> blocked with polite reminder, ZERO robot.move
    pipeline.handle_voice_segment(seg.clone()).await;
    pipeline.handle_voice_segment(seg.clone()).await;
    {
        let spoken = tts.spoken.lock().unwrap();
        assert_eq!(spoken.len(), 2);
        assert!(spoken[0].contains("工作模式") && spoken[0].contains("切换休闲模式"));
        assert!(spoken[1].contains("工作模式") && spoken[1].contains("切换休闲模式"));
    }
    assert!(
        !rpc.calls.lock().unwrap().iter().any(|(m, _)| m == "robot.move"),
        "Work Mode must never send robot.move"
    );
    assert!(!pipeline.is_tracking_active());

    // 3) HTTP Leisure actions/sequences/tracking return 409 Conflict in Work Mode
    for (path, body) in [
        (
            "/robot/action",
            json!({"tool": "walk_short", "arguments": {"vx": 0.2, "vy": 0.0, "vyaw": 0.0, "seconds": 0.2}}),
        ),
        (
            "/robot/action",
            json!({"tool": "perform_skill", "arguments": {"skill": "roulade"}}),
        ),
        (
            "/robot/action",
            json!({"tool": "perform_custom_action", "arguments": {"action": "dance_wiggle"}}),
        ),
        (
            "/robot/sequence",
            json!({"steps": [{"tool": "express_emotion", "arguments": {"emotion": "yes"}}, {"tool": "sit_down", "arguments": {}}]}),
        ),
        ("/robot/track/start", json!({"mode": "follow"})),
    ] {
        let resp = client
            .post(format!("{base}{path}"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::CONFLICT,
            "expected 409 for {path} ({body}) in Work Mode"
        );
    }

    // 4) Neck-and-above HTTP actions succeed in Work Mode
    for (path, body) in [
        (
            "/robot/action",
            json!({"tool": "head_pose", "arguments": {"head_pitch": -0.6}}),
        ),
        (
            "/robot/action",
            json!({"tool": "express_emotion", "arguments": {"emotion": "yes"}}),
        ),
        (
            "/robot/action",
            json!({"tool": "mouth_pose", "arguments": {"open": 0.5}}),
        ),
        (
            "/robot/sequence",
            json!({"steps": [{"tool": "express_emotion", "arguments": {"emotion": "yes"}}, {"tool": "wait", "arguments": {"seconds": 0.1}}]}),
        ),
    ] {
        let resp = client
            .post(format!("{base}{path}"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "expected 200 for neck-and-above {path} ({body}) in Work Mode"
        );
    }

    // 5) Voice "切换休闲模式" -> 0ms switch (zero LLM calls!) & unlocks walk_short
    pipeline.handle_voice_segment(seg.clone()).await;
    assert_eq!(router.seen.lock().unwrap().len(), 0);
    assert_eq!(pipeline.robot_status().await["mode"], "leisure");
    {
        let spoken = tts.spoken.lock().unwrap();
        assert!(spoken.last().unwrap().contains("已切换到休闲模式"));
    }

    let walk_ok = client
        .post(format!("{base}/robot/action"))
        .json(&json!({"tool": "walk_short", "arguments": {"vx": 0.15, "vy": 0.0, "vyaw": 0.0, "seconds": 0.12}}))
        .send()
        .await
        .unwrap();
    assert_eq!(walk_ok.status(), reqwest::StatusCode::OK);
    assert!(rpc.calls.lock().unwrap().iter().any(|(m, _)| m == "robot.move"));

    // 6) Voice "切换工作模式" & HTTP POST /robot/mode round-trip + dry-run voice-route
    pipeline.handle_voice_segment(seg).await;
    assert_eq!(pipeline.robot_status().await["mode"], "work");

    let mode_set: Value = client
        .post(format!("{base}/robot/mode"))
        .json(&json!({"mode": "leisure"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mode_set["ok"], true);
    assert_eq!(mode_set["mode"], "leisure");
    assert_eq!(mode_set["changed"], true);

    let mode_back: Value = client
        .post(format!("{base}/robot/mode"))
        .json(&json!({"mode": "work"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mode_back["ok"], true);
    assert_eq!(mode_back["mode"], "work");
    assert_eq!(mode_back["changed"], true);

    let route_mode: Value = client
        .post(format!("{base}/robot/voice-route"))
        .json(&json!({"text": "进入休闲模式", "execute": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(route_mode["ok"], true);
    assert_eq!(route_mode["fast_path"], true);
    assert_eq!(route_mode["tool"], "set_robot_mode");
    assert_eq!(route_mode["arguments"]["mode"], "leisure");

    server.stop().await;
    pipeline.stop().await;
}
