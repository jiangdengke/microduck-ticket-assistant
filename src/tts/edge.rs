//! Native Rust Microsoft Edge neural TTS engine (100% protocol-compatible with `edge-tts 7.4.2`,
//! including Sec-MS-GEC v2 CS64+SHA256 DRM tokens and automatic 403 Date clock-skew adjustment).

use std::sync::Mutex;
use std::sync::LazyLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use futures_util::{SinkExt, StreamExt};
use rand::RngCore;
use regex::Regex;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::{Error as WsError, Message};
use tracing::info;
use uuid::Uuid;

use crate::config::TTSConfig;

use super::{AudioFormat, TTSAudio, TTSEngine, TTSError, TTSOptions};

const BASE_URL: &str = "speech.platform.bing.com/consumer/speech/synthesize/readaloud";
const TRUSTED_CLIENT_TOKEN: &str = "6A5AA1D4EAFF4E9FB37E23D68491D6F4";
const CHROMIUM_FULL_VERSION: &str = "143.0.3650.75";
const CHROMIUM_MAJOR_VERSION: &str = "143";
const SEC_MS_GEC_VERSION: &str = "2-143.0.3650.75";
const WIN_EPOCH: f64 = 11_644_473_600.0;
const S_TO_NS: f64 = 1e9;

const SHA256_INITIAL: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];
const SHA256_STATE: [u32; 8] = [
    0xFD9FBEA2, 0x91243CE7, 0xBE499094, 0xCD2E1E0A, 0x6C006F49, 0x04BD35AB, 0xFEB0A7E4, 0x03EFFBD2,
];
const SHA256_SCHEDULE: [u32; 14] = [
    0xEB24BF9E, 0x1558691F, 0xA0C09EE2, 0x0CFA32BA, 0xA622EE8C, 0xD1DD9491, 0xC0DD25A0, 0xF9E70AB6,
    0xF0C31573, 0x7058CE4E, 0x7188E606, 0x00E5AB33, 0xD258B060, 0x72766564,
];
const SHA256_ROUND_CONSTANTS: [u32; 64] = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
];
const SHA256_ADJUSTMENT: u32 = 0xC9DC06A7;
const SHA256_SIGMA0_ADJUSTMENT: u32 = 0x059C0B80;
const SHA256_SIGMA1_ADJUSTMENT: u32 = 0x000B92C0;

const CS64_COEFFICIENTS: [(u32, u32); 14] = [
    (0xE82E91B1, 0xB32700D0),
    (0x44DE24C6, 0x88DFF51D),
    (0x3BEB65BC, 0x29514038),
    (0xC89C5933, 0xB328CBDF),
    (0x8D1EC211, 0xD405B4D5),
    (0x314EF5D5, 0x26E55F3C),
    (0xE92491B1, 0x607801C6),
    (0xF0A5B9D5, 0x82B2C1FB),
    (0x06064CF3, 0xFA51A3DA),
    (0xDA79FA60, 0x207CC464),
    (0xBED20560, 0x3C3C74F3),
    (0x89F9C9F8, 0xD2D14B61),
    (0x35FA38C6, 0xBB04A2C1),
    (0xCB49E3C6, 0xC5626167),
];
const CS64_FACTOR: u32 = 0x82893933;
const CS64_ADJUSTMENT0: u32 = 0xF2F90B1A;
const CS64_ADJUSTMENT1: u32 = 0x0B1A0000;

static CLOCK_SKEW_SECS: LazyLock<Mutex<f64>> = LazyLock::new(|| Mutex::new(0.0));

#[inline]
fn sigma0(v: u32) -> u32 {
    v.rotate_right(7) ^ v.rotate_right(18) ^ (v >> 3)
}

#[inline]
fn sigma1(v: u32) -> u32 {
    v.rotate_right(17) ^ v.rotate_right(19) ^ (v >> 10)
}

fn expand_sha256_schedule(words: &mut [u32; 64], first_word: usize) {
    for i in first_word..64 {
        let s1 = sigma1(words[i - 2]);
        let s0 = sigma0(words[i - 15]);
        words[i] = s1
            .wrapping_add(words[i - 7])
            .wrapping_add(s0)
            .wrapping_add(words[i - 16]);
    }
}

fn sha256_rounds(state: [u32; 8], words: &[u32; 64], first_round: usize) -> [u32; 8] {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
    for i in first_round..64 {
        let k = if first_round == 14 && i == 14 {
            SHA256_ADJUSTMENT
        } else {
            SHA256_ROUND_CONSTANTS[i]
        };
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = g ^ (e & (f ^ g));
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(words[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) | (c & (a | b));
        let t2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    [a, b, c, d, e, f, g, h]
}

fn sha256_init(prefix7: &[u8]) -> [u32; 8] {
    let mut words = [0u32; 64];
    words[14] = ((prefix7[0] as u32) << 16) | ((prefix7[1] as u32) << 8) | (prefix7[2] as u32);
    words[15] = u32::from_be_bytes([prefix7[3], prefix7[4], prefix7[5], prefix7[6]]);

    for i in 16..30 {
        let mut val = SHA256_SCHEDULE[i - 16];
        if i - 2 >= 14 {
            let s1 = if i == 16 {
                sigma1(words[i - 2]) ^ SHA256_SIGMA1_ADJUSTMENT
            } else {
                sigma1(words[i - 2])
            };
            val = val.wrapping_add(s1);
        }
        if i - 7 >= 14 {
            val = val.wrapping_add(words[i - 7]);
        }
        if i - 15 >= 14 {
            let s0 = if i == 29 {
                sigma0(words[i - 15]) ^ SHA256_SIGMA0_ADJUSTMENT
            } else {
                sigma0(words[i - 15])
            };
            val = val.wrapping_add(s0);
        }
        words[i] = val;
    }

    words[30] = sigma1(words[28])
        .wrapping_add(words[23])
        .wrapping_add(sigma0(words[15]))
        .wrapping_add(words[14])
        .wrapping_add(SHA256_ADJUSTMENT)
        .wrapping_sub(SHA256_ROUND_CONSTANTS[14]);
    expand_sha256_schedule(&mut words, 31);
    let working = sha256_rounds(SHA256_STATE, &words, 14);
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = SHA256_INITIAL[i].wrapping_add(working[i]);
    }
    out
}

fn sha256_drm_digest(data: &[u8]) -> [u8; 32] {
    assert!(data.len() >= 7);
    let length = 57usize + data.len();
    let pad_zeros = (55isize - (length as isize)).rem_euclid(64) as usize;
    let mut padded = Vec::with_capacity(data.len() - 7 + 1 + pad_zeros + 8);
    padded.extend_from_slice(&data[7..]);
    padded.push(0x80);
    padded.resize(padded.len() + pad_zeros, 0);
    padded.extend_from_slice(&((length as u64) * 8).to_be_bytes());

    let mut state = sha256_init(&data[..7]);
    for block in padded.as_chunks::<64>().0 {
        let mut words = [0u32; 64];
        for i in 0..16 {
            words[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        expand_sha256_schedule(&mut words, 16);
        let working = sha256_rounds(state, &words, 0);
        for i in 0..8 {
            state[i] = state[i].wrapping_add(working[i]);
        }
    }

    let mut digest = [0u8; 32];
    for (i, w) in state.iter().enumerate() {
        digest[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    digest
}

fn words_le4_even(data: &[u8]) -> Vec<u32> {
    let rem = (4 - (data.len() % 4)) % 4;
    let mut padded = Vec::with_capacity(data.len() + rem);
    padded.extend_from_slice(data);
    padded.resize(padded.len() + rem, 0);
    let mut words: Vec<u32> = padded
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if !words.len().is_multiple_of(2) {
        words.push(0);
    }
    words
}

fn cs64_digest(data: &[u8], digest: &[u8; 32]) -> (u32, u32) {
    let key_a = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) | 1;
    let key_b = u32::from_le_bytes([digest[4], digest[5], digest[6], digest[7]]) | 1;
    let factors = [
        key_a.wrapping_mul(CS64_FACTOR),
        key_b.wrapping_mul(CS64_FACTOR),
    ];
    let mut terms: Vec<u32> = CS64_COEFFICIENTS
        .iter()
        .enumerate()
        .map(|(idx, &(coeff, _))| coeff.wrapping_mul(factors[idx % 2]))
        .collect();
    let mut offsets: Vec<u32> = CS64_COEFFICIENTS.iter().map(|&(_, off)| off).collect();

    let mut prefixed = Vec::with_capacity(1 + data.len());
    prefixed.push(0);
    prefixed.extend_from_slice(data);

    for (idx, word) in words_le4_even(&prefixed).into_iter().enumerate() {
        let mut term = word.wrapping_mul(if idx % 2 == 0 { key_a } else { key_b });
        let mut offset = word
            .rotate_left(16)
            .wrapping_mul(if idx % 2 == 0 { 0xEF0569FB } else { 0xC31713DB });
        if idx == 0 {
            term = term.wrapping_add(CS64_ADJUSTMENT0.wrapping_mul(factors[0]));
            offset = offset.wrapping_add(CS64_ADJUSTMENT1);
        }
        terms.push(term);
        offsets.push(offset);
    }

    let (mut swap_acc, mut swap_last, mut state, mut acc) = (0u32, 0u32, 0u32, 0u32);
    for idx in (0..terms.len()).step_by(2) {
        let (x, y) = (terms[idx], terms[idx + 1]);
        let t = offsets[idx].wrapping_add(x).rotate_left(16);
        let q = t.wrapping_mul(0x76F50F34);
        swap_acc = swap_acc.wrapping_add(q.rotate_left(16).wrapping_mul(0xC3EFEA97).wrapping_add(q));

        let t = offsets[idx + 1].wrapping_add(y).rotate_left(16);
        let q = t.wrapping_mul(0x1881CE3C);
        swap_last = q.rotate_left(16).wrapping_mul(0x35BD1EC9).wrapping_add(q);
        swap_acc = swap_acc.wrapping_add(swap_last);

        state = state.wrapping_mul(key_a).wrapping_add(x);
        state = state.rotate_left(16).wrapping_mul(0xCF98B111);
        state = state.rotate_left(16).wrapping_mul(0x87085B9F);
        state = state.rotate_left(16).wrapping_mul(0x12CEB96D);
        state = state.rotate_left(16).wrapping_mul(0x257E1D83);
        acc = acc.wrapping_add(state);

        let t = state.wrapping_mul(key_b).wrapping_add(y);
        let t = t.rotate_left(16).wrapping_mul(0xA27416F5);
        let t = t.rotate_left(16).wrapping_mul(0xD38396FF);
        state = t
            .rotate_left(16)
            .wrapping_mul(0x7C932B89)
            .rotate_left(16)
            .wrapping_mul(0xBFA49F69);
        acc = acc.wrapping_add(state);
    }

    (swap_last ^ state, swap_acc ^ acc)
}

fn bytes_to_upper_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02X}");
    }
    s
}

/// Generate a v2 `Sec-MS-GEC` token (`"<16 hex>-<64 hex>"`) identical to `edge-tts 7.4.2`.
pub fn generate_sec_ms_gec_v2(unix_timestamp: Option<f64>) -> String {
    let skew = *CLOCK_SKEW_SECS.lock().unwrap();
    let mut ticks = unix_timestamp.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
            + skew
    });
    ticks += WIN_EPOCH;
    ticks -= ticks.rem_euclid(300.0);
    ticks *= S_TO_NS / 100.0;
    let payload = format!("{ticks:.0}{TRUSTED_CLIENT_TOKEN}");
    let digest = sha256_drm_digest(payload.as_bytes());
    let (w0, w1) = cs64_digest(payload.as_bytes(), &digest);
    let mut cs64_bytes = [0u8; 8];
    cs64_bytes[..4].copy_from_slice(&w0.to_le_bytes());
    cs64_bytes[4..].copy_from_slice(&w1.to_le_bytes());
    format!(
        "{}-{}",
        bytes_to_upper_hex(&cs64_bytes),
        bytes_to_upper_hex(&digest)
    )
}

fn generate_muid() -> String {
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut bytes);
    bytes_to_upper_hex(&bytes)
}

fn adjust_clock_skew_from_date_header(date_str: &str) -> Result<(), String> {
    let parsed = DateTime::parse_from_rfc2822(date_str)
        .map_err(|e| format!("无法解析服务端 Date 头 ({date_str}): {e}"))?;
    let server_ts = parsed.with_timezone(&Utc).timestamp() as f64;
    let mut skew = CLOCK_SKEW_SECS.lock().unwrap();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let client_ts = now + *skew;
    *skew += server_ts - client_ts;
    Ok(())
}

/// Normalize short voice names (e.g. `zh-CN-XiaoxiaoNeural`) into the long Microsoft Edge SSML voice name.
pub fn normalize_edge_voice(voice: &str) -> String {
    static RE_SHORT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^([a-z]{2,})-([A-Z]{2,})-(.+Neural)$").unwrap());
    if let Some(caps) = RE_SHORT.captures(voice.trim()) {
        let lang = &caps[1];
        let mut region = caps[2].to_owned();
        let mut name = caps[3].to_owned();
        if let Some(idx) = name.find('-') {
            region = format!("{}-{}", region, &name[..idx]);
            name = name[idx + 1..].to_owned();
        }
        return format!("Microsoft Server Speech Text to Speech Voice ({lang}-{region}, {name})");
    }
    voice.trim().to_owned()
}

fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for ch in input.chars() {
        let code = ch as u32;
        if code <= 8 || (11..=12).contains(&code) || (14..=31).contains(&code) {
            out.push(' ');
            continue;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

fn js_date_string() -> String {
    Utc::now()
        .format("%a %b %d %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)")
        .to_string()
}

fn parse_edge_headers(raw: &[u8]) -> Vec<(String, String)> {
    let text = String::from_utf8_lossy(raw);
    text.split("\r\n")
        .filter_map(|line| {
            let (k, v) = line.split_once(':')?;
            Some((k.trim().to_owned(), v.trim().to_owned()))
        })
        .collect()
}

pub struct EdgeTTSEngine {
    config: TTSConfig,
}

impl EdgeTTSEngine {
    pub fn new(config: TTSConfig) -> Self {
        Self { config }
    }

    async fn synthesize_once(
        &self,
        cleaned_text: &str,
        options: &TTSOptions,
    ) -> Result<Vec<u8>, EdgeAttemptError> {
        let conn_id = Uuid::new_v4().simple().to_string();
        let gec = generate_sec_ms_gec_v2(None);
        let url = format!(
            "wss://{BASE_URL}/edge/v1?TrustedClientToken={TRUSTED_CLIENT_TOKEN}&ConnectionId={conn_id}&Sec-MS-GEC={gec}&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}"
        );

        let mut req = url
            .into_client_request()
            .map_err(|e| EdgeAttemptError::Fatal(format!("构造 Edge-TTS 请求失败: {e}")))?;
        let ua = format!(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{CHROMIUM_MAJOR_VERSION}.0.0.0 Safari/537.36 Edg/{CHROMIUM_MAJOR_VERSION}.0.0.0"
        );
        let headers = req.headers_mut();
        headers.insert("Pragma", "no-cache".parse().unwrap());
        headers.insert("Cache-Control", "no-cache".parse().unwrap());
        headers.insert(
            "Origin",
            "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold"
                .parse()
                .unwrap(),
        );
        headers.insert("User-Agent", ua.parse().unwrap());
        headers.insert("Accept-Language", "en-US,en;q=0.9".parse().unwrap());
        headers.insert(
            "Cookie",
            format!("muid={};", generate_muid()).parse().unwrap(),
        );

        let _ = CHROMIUM_FULL_VERSION;

        let (mut ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .map_err(|e| match e {
                WsError::Http(resp) if resp.status().as_u16() == 403 => {
                    let date = resp
                        .headers()
                        .get("Date")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    EdgeAttemptError::Forbidden403(date)
                }
                other => EdgeAttemptError::Retryable(format!("连接 Edge-TTS 失败: {other}")),
            })?;

        let ts = js_date_string();
        let config_msg = format!(
            "X-Timestamp:{ts}\r\nContent-Type:application/json; charset=utf-8\r\nPath:speech.config\r\n\r\n{{\"context\":{{\"synthesis\":{{\"audio\":{{\"metadataoptions\":{{\"sentenceBoundaryEnabled\":\"true\",\"wordBoundaryEnabled\":\"false\"}},\"outputFormat\":\"audio-24khz-48kbitrate-mono-mp3\"}}}}}}}}\r\n"
        );
        ws.send(Message::Text(config_msg.into()))
            .await
            .map_err(|e| EdgeAttemptError::Retryable(format!("发送 speech.config 失败: {e}")))?;

        let voice_raw = options
            .voice
            .as_deref()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or(&self.config.edge_voice);
        let voice = normalize_edge_voice(voice_raw);
        let escaped = escape_xml(cleaned_text);
        let rate = options
            .rate
            .as_deref()
            .filter(|r| !r.trim().is_empty())
            .or_else(|| {
                let r = self.config.edge_rate.trim();
                (!r.is_empty()).then_some(r)
            })
            .unwrap_or("+0%");
        let pitch = options
            .pitch
            .as_deref()
            .filter(|p| !p.trim().is_empty())
            .unwrap_or("+0Hz");
        let volume = options
            .volume
            .as_deref()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                let v = self.config.edge_volume.trim();
                (!v.is_empty()).then_some(v)
            })
            .unwrap_or("+0%");
        let ssml = format!(
            "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'><voice name='{voice}'><prosody pitch='{pitch}' rate='{rate}' volume='{volume}'>{escaped}</prosody></voice></speak>"
        );
        let req_id = Uuid::new_v4().simple().to_string();
        let ssml_msg = format!(
            "X-RequestId:{req_id}\r\nContent-Type:application/ssml+xml\r\nX-Timestamp:{ts}Z\r\nPath:ssml\r\n\r\n{ssml}"
        );
        ws.send(Message::Text(ssml_msg.into()))
            .await
            .map_err(|e| EdgeAttemptError::Retryable(format!("发送 SSML 失败: {e}")))?;

        let mut mp3_bytes = Vec::with_capacity(32768);
        let mut turn_ended = false;
        while let Some(item) = ws.next().await {
            let msg = item
                .map_err(|e| EdgeAttemptError::Retryable(format!("接收 Edge-TTS 帧失败: {e}")))?;
            match msg {
                Message::Text(txt) => {
                    let raw = txt.as_bytes();
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdrs = parse_edge_headers(&raw[..pos]);
                        if hdrs.iter().any(|(k, v)| k == "Path" && v == "turn.end") {
                            turn_ended = true;
                            break;
                        }
                    }
                }
                Message::Binary(bin) => {
                    if bin.len() < 2 {
                        continue;
                    }
                    let hdr_len = u16::from_be_bytes([bin[0], bin[1]]) as usize;
                    let data_start = 2 + hdr_len;
                    if data_start > bin.len() {
                        continue;
                    }
                    let hdrs = parse_edge_headers(&bin[2..data_start]);
                    let is_audio = hdrs.iter().any(|(k, v)| k == "Path" && v == "audio");
                    if is_audio && data_start < bin.len() {
                        mp3_bytes.extend_from_slice(&bin[data_start..]);
                    }
                }
                Message::Close(_) => break,
                _ => {}
            }
        }
        let _ = ws.close(None).await;

        if !turn_ended || mp3_bytes.is_empty() {
            return Err(EdgeAttemptError::Retryable(
                "Edge-TTS 未完整返回音频流".into(),
            ));
        }
        Ok(mp3_bytes)
    }
}

enum EdgeAttemptError {
    Forbidden403(Option<String>),
    Retryable(String),
    Fatal(String),
}

#[async_trait]
impl TTSEngine for EdgeTTSEngine {
    fn name(&self) -> &str {
        "edge"
    }

    async fn synthesize(&self, text: &str) -> Result<TTSAudio, TTSError> {
        self.synthesize_with_options(text, &TTSOptions::default())
            .await
    }

    async fn synthesize_with_options(
        &self,
        text: &str,
        options: &TTSOptions,
    ) -> Result<TTSAudio, TTSError> {
        let cleaned: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.is_empty() {
            return Err(TTSError::Failed("TTS 文本为空".into()));
        }

        let timeout = Duration::from_secs_f64(self.config.timeout_s.max(5.0));
        let fut = async {
            let mut drm_retried = false;
            let mut retries = 0u32;
            loop {
                match self.synthesize_once(&cleaned, options).await {
                    Ok(mp3) => return Ok(mp3),
                    Err(EdgeAttemptError::Forbidden403(date_hdr)) => {
                        if drm_retried {
                            return Err(TTSError::Failed(
                                "edge-tts 鉴权失败 (HTTP 403，时钟校准重试后仍被拒)".into(),
                            ));
                        }
                        if let Some(date) = date_hdr {
                            let _ = adjust_clock_skew_from_date_header(&date);
                        }
                        drm_retried = true;
                    }
                    Err(EdgeAttemptError::Retryable(msg)) => {
                        if retries >= 2 {
                            return Err(TTSError::Failed(format!("edge-tts 合成失败: {msg}")));
                        }
                        tokio::time::sleep(Duration::from_millis(500 * (1 << retries))).await;
                        retries += 1;
                    }
                    Err(EdgeAttemptError::Fatal(msg)) => return Err(TTSError::Failed(msg)),
                }
            }
        };

        let mp3_bytes = tokio::time::timeout(timeout, fut)
            .await
            .map_err(|_| TTSError::Failed("edge-tts 合成超时".into()))??;

        let effective_voice = options
            .voice
            .as_deref()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or(&self.config.edge_voice);
        info!(
            "edge-tts 合成完成: {} 字 -> {} bytes MP3 ({}, rate={}, pitch={})",
            cleaned.chars().count(),
            mp3_bytes.len(),
            effective_voice,
            options.rate.as_deref().unwrap_or(&self.config.edge_rate),
            options.pitch.as_deref().unwrap_or("+0Hz")
        );
        Ok(TTSAudio {
            data: mp3_bytes,
            format: AudioFormat::Mp3,
            sample_rate: 24000,
            channels: 1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sec_ms_gec_v2_matches_edge_tts_7_4_2_reference_vectors() {
        assert_eq!(
            generate_sec_ms_gec_v2(Some(1700000000.0)),
            "2CD23A2CA0B2595A-F3C846C370E05F9CC83ACC5F995C5F5D87A4D0F14CE8936A0F902E64099E38A2"
        );
        assert_eq!(
            generate_sec_ms_gec_v2(Some(1796615144.0)),
            "4B308943BA189B4A-EBB4898684D731225A8DCD6D0BA6BF598025BB622AEC90740834A222BD03288F"
        );
        assert_eq!(
            generate_sec_ms_gec_v2(Some(1735689600.0)),
            "54404AFE67C9B44A-E72E51D8B4F5F75E9A96B7E20D7877227455BC310433BD30C817CD54A1D9313E"
        );
    }

    #[test]
    fn test_voice_normalization_and_xml_escape() {
        assert_eq!(
            normalize_edge_voice("zh-CN-XiaoxiaoNeural"),
            "Microsoft Server Speech Text to Speech Voice (zh-CN, XiaoxiaoNeural)"
        );
        assert_eq!(
            normalize_edge_voice("zh-CN-liaoning-XiaobeiNeural"),
            "Microsoft Server Speech Text to Speech Voice (zh-CN-liaoning, XiaobeiNeural)"
        );
        assert_eq!(escape_xml("A & B < C > D\x0bE"), "A &amp; B &lt; C &gt; D E");
    }
}
