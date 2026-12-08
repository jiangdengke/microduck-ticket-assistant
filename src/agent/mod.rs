//! Flight ticket data contracts, privacy-preserving speech formatting, and recognizer trait.

pub mod aliyun;

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use async_trait::async_trait;
use regex::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::AgentConfig;
use crate::hardware::camera::CameraFrame;

pub use aliyun::{AliyunAgentTicketRecognizer, parse_agent_output};

#[derive(Debug, Error)]
pub enum TicketRecognitionError {
    #[error("{0}")]
    Failed(String),
}

fn render_chinese_hm(hour: u32, minute: u32) -> Option<String> {
    if hour > 23 || minute > 59 {
        return None;
    }
    if minute == 0 {
        Some(format!("{hour}点整"))
    } else if minute < 10 {
        Some(format!("{hour}点0{minute}分"))
    } else {
        Some(format!("{hour}点{minute}分"))
    }
}

/// Convert raw boarding-pass time strings (e.g. `"1810"`, `"07:45"`, `"1900"`, `"2:30 PM"`, `"21FEB 1810"`)
/// into natural Chinese speech.
pub fn format_spoken_time(raw: &str) -> String {
    static RE_4DIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\d{2})(\d{2})$").unwrap());
    static RE_COLON: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:^|\s)(\d{1,2})\s*[:：.]\s*(\d{2})(?:\s*(AM|PM))?(?:$|\s)").unwrap()
    });
    static RE_CN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(\d{1,2})\s*[点时]\s*(?:(\d{1,2})\s*分?|整)?$").unwrap());
    static RE_TRAIL_4DIGIT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\s(\d{2})(\d{2})$").unwrap());

    let text = raw.trim();
    if text.is_empty() {
        return String::new();
    }

    // 1) Pure 4-digit IATA/boarding-pass time: "1810" -> "18点10分", "1900" -> "19点整"
    if let Some(caps) = RE_4DIGIT.captures(text)
        && let (Ok(h), Ok(m)) = (caps[1].parse::<u32>(), caps[2].parse::<u32>())
        && let Some(rendered) = render_chinese_hm(h, m)
    {
        return rendered;
    }

    // 2) HH:MM / H:MM / HH：MM / HH.MM (optional AM/PM or leading date)
    if let Some(caps) = RE_COLON.captures(text)
        && let (Ok(mut h), Ok(m)) = (caps[1].parse::<u32>(), caps[2].parse::<u32>())
    {
        let ampm = caps
            .get(3)
            .map(|x| x.as_str().to_ascii_uppercase())
            .unwrap_or_default();
        if ampm == "PM" && (1..=11).contains(&h) {
            h += 12;
        } else if ampm == "AM" && h == 12 {
            h = 0;
        }
        if let Some(rendered) = render_chinese_hm(h, m) {
            return rendered;
        }
    }

    // 3) Chinese time: "18点10分" / "09时00分" / "18点"
    if let Some(caps) = RE_CN.captures(text)
        && let Ok(h) = caps[1].parse::<u32>()
    {
        let m = caps
            .get(2)
            .and_then(|x| x.as_str().parse::<u32>().ok())
            .unwrap_or(0);
        if let Some(rendered) = render_chinese_hm(h, m) {
            return rendered;
        }
    }

    // 4) Trailing 4-digit time after a date token (e.g. "21FEB 1810")
    if let Some(caps) = RE_TRAIL_4DIGIT.captures(text)
        && let (Ok(h), Ok(m)) = (caps[1].parse::<u32>(), caps[2].parse::<u32>())
        && let Some(rendered) = render_chinese_hm(h, m)
    {
        return rendered;
    }

    text.to_owned()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FlightTicketInfo {
    pub passenger_name: String,
    pub airline: String,
    pub flight_number: String,
    pub flight_date: String,
    pub departure_city: String,
    pub departure_airport: String,
    pub departure_code: String,
    pub arrival_city: String,
    pub arrival_airport: String,
    pub arrival_code: String,
    pub departure_time: String,
    pub boarding_time: String,
    pub terminal: String,
    pub gate: String,
    pub seat: String,
    pub boarding_group: String,
    pub raw_text: String,
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl FlightTicketInfo {
    pub fn has_key_info(&self) -> bool {
        !self.flight_number.is_empty()
            || !self.gate.is_empty()
            || !self.seat.is_empty()
            || !self.departure_city.is_empty()
            || !self.arrival_city.is_empty()
    }

    /// Render a concise, natural Chinese spoken announcement (omitting route and seat for privacy).
    pub fn to_speech_text(&self) -> String {
        if !self.has_key_info() && self.passenger_name.is_empty() {
            return "未从画面中识别到清晰的机票信息，请将登机牌正对摄像头后再试。".into();
        }

        let mut parts: Vec<String> = Vec::new();
        if !self.passenger_name.is_empty() {
            parts.push(format!("尊敬的{}旅客您好", self.passenger_name));
        } else {
            parts.push("尊敬的旅客您好".into());
        }

        let airline = self.airline.trim();
        let flight_no = self.flight_number.trim();
        let flight_desc = if !airline.is_empty() && !flight_no.is_empty() {
            if flight_no
                .to_ascii_uppercase()
                .starts_with(&airline.to_ascii_uppercase())
            {
                flight_no.to_owned()
            } else {
                let last_ascii_alnum = airline
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
                let first_ascii_alnum = flight_no
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
                if last_ascii_alnum && first_ascii_alnum {
                    format!("{airline} {flight_no}")
                } else {
                    format!("{airline}{flight_no}")
                }
            }
        } else if !flight_no.is_empty() {
            flight_no.to_owned()
        } else {
            airline.to_owned()
        };

        if !flight_desc.is_empty() {
            parts.push(format!("您乘坐的是{flight_desc}航班"));
        }
        if !self.terminal.is_empty() {
            parts.push(format!("{}航站楼", self.terminal));
        }
        if !self.gate.is_empty() {
            parts.push(format!("登机口{}", self.gate));
        }
        if !self.boarding_time.is_empty() {
            parts.push(format!(
                "登机时间为{}",
                format_spoken_time(&self.boarding_time)
            ));
        } else if !self.departure_time.is_empty() {
            parts.push(format!(
                "起飞时间为{}",
                format_spoken_time(&self.departure_time)
            ));
        }

        format!("{}。", parts.join("，"))
    }
}

#[derive(Debug, Clone)]
pub struct TicketRecognitionRequest {
    pub frames: Vec<CameraFrame>,
    pub trigger_source: String,
    pub audio_wav: Option<Vec<u8>>,
    pub user_prompt: String,
    pub demo: bool,
}

impl TicketRecognitionRequest {
    pub fn new(frames: Vec<CameraFrame>) -> Self {
        Self {
            frames,
            trigger_source: "manual".into(),
            audio_wav: None,
            user_prompt: "请从相机画面中提取机票或登机牌信息。".into(),
            demo: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TicketRecognitionResult {
    pub recognized: bool,
    pub ticket: Option<FlightTicketInfo>,
    pub speech_text: String,
    pub provider: String,
    pub is_placeholder: bool,
    #[serde(skip_serializing)]
    pub raw_response: serde_json::Value,
    pub error: String,
}

impl TicketRecognitionResult {
    pub fn resolved_speech_text(&self) -> String {
        let trimmed = self.speech_text.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
        if let Some(ticket) = &self.ticket {
            return ticket.to_speech_text();
        }
        if !self.error.is_empty() {
            return format!("机票识别失败：{}", self.error);
        }
        "暂时没有识别到机票信息，请调整角度后重试。".into()
    }

    pub fn to_public_json(&self) -> serde_json::Value {
        serde_json::json!({
            "recognized": self.recognized,
            "ticket": self.ticket,
            "speech_text": self.resolved_speech_text(),
            "provider": self.provider,
            "is_placeholder": self.is_placeholder,
            "error": self.error,
        })
    }
}

#[async_trait]
pub trait TicketRecognizer: Send + Sync {
    fn active_mode(&self) -> String;
    async fn recognize(
        &self,
        request: &TicketRecognitionRequest,
    ) -> Result<TicketRecognitionResult, TicketRecognitionError>;
}

pub fn build_ticket_recognizer(config: AgentConfig) -> Arc<dyn TicketRecognizer> {
    Arc::new(AliyunAgentTicketRecognizer::new(config))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ticket_speech_formatting_and_time() {
        let ticket = FlightTicketInfo {
            passenger_name: "王先生".into(),
            airline: "南方航空".into(),
            flight_number: "CZ3524".into(),
            departure_airport: "上海虹桥".into(),
            arrival_airport: "广州白云".into(),
            terminal: "T2".into(),
            gate: "B08".into(),
            boarding_time: "16点10分".into(),
            seat: "22F".into(),
            ..Default::default()
        };
        let text = ticket.to_speech_text();
        for expected in [
            "尊敬的王先生旅客您好",
            "南方航空CZ3524",
            "T2航站楼",
            "登机口B08",
            "16点10分",
        ] {
            assert!(text.contains(expected), "missing {expected} in {text}");
        }
        for forbidden in ["上海虹桥", "广州白云", "飞往", "22F", "座位"] {
            assert!(!text.contains(forbidden), "forbidden {forbidden} in {text}");
        }

        let dup = FlightTicketInfo {
            passenger_name: "JOHN DOE".into(),
            airline: "AC".into(),
            flight_number: "AC 2505".into(),
            gate: "H22".into(),
            boarding_time: "07:45".into(),
            ..Default::default()
        };
        let dup_text = dup.to_speech_text();
        assert!(dup_text.contains("尊敬的JOHN DOE旅客您好"));
        assert!(dup_text.contains("您乘坐的是AC 2505航班"));
        assert!(dup_text.contains("登机时间为7点45分"));
        assert!(!dup_text.contains("ACAC"));

        assert_eq!(format_spoken_time("1810"), "18点10分");
        assert_eq!(format_spoken_time("1900"), "19点整");
        assert_eq!(format_spoken_time("0705"), "7点05分");
        assert_eq!(format_spoken_time("07:45"), "7点45分");
        assert_eq!(format_spoken_time("2:30 PM"), "14点30分");
        assert_eq!(format_spoken_time("21FEB 1810"), "18点10分");
        assert_eq!(format_spoken_time("待定"), "待定");

        let cz = FlightTicketInfo {
            passenger_name: "陈女士".into(),
            airline: "南方航空".into(),
            flight_number: "CZ3999".into(),
            terminal: "T2".into(),
            gate: "7".into(),
            boarding_time: "1810".into(),
            seat: "50B".into(),
            ..Default::default()
        };
        assert_eq!(
            cz.to_speech_text(),
            "尊敬的陈女士旅客您好，您乘坐的是南方航空CZ3999航班，T2航站楼，登机口7，登机时间为18点10分。"
        );
    }
}
