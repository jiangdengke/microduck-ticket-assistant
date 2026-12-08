//! Deterministic airport lounge-to-gate walking distance lookup (embedded JSON + external JSON/XLSX).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::sync::LazyLock;

use quick_xml::Reader;
use quick_xml::events::Event;
use regex::Regex;
use serde::{Deserialize, Serialize};
use tracing::warn;
use zip::ZipArchive;

const DEFAULT_LOUNGE_JSON: &str = include_str!("../assets/lounge_distances.json");
const XLSX_PAIRS: &[(&str, &str)] = &[("C", "D"), ("F", "G"), ("I", "J"), ("L", "M")];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateDistanceInfo {
    pub lounge_id: String,
    pub lounge_name: String,
    pub spoken_lounge_name: String,
    pub zone: String,
    pub target: String,
    pub distance_m: u32,
    pub walk_minutes: u32,
    pub is_landmark: bool,
    pub cross_zone: bool,
}

impl GateDistanceInfo {
    pub fn to_speech_clause(&self) -> String {
        let target_label = if self.is_landmark {
            self.target.clone()
        } else {
            format!("{}登机口", self.target)
        };
        if self.cross_zone {
            let zone_hint = if self.zone.is_empty() {
                String::new()
            } else {
                format!("位于{}区，", self.zone)
            };
            return format!(
                "提示：{}{}距离{}{}米，步行约{}分钟。",
                target_label, zone_hint, self.spoken_lounge_name, self.distance_m, self.walk_minutes
            );
        }
        format!(
            "从{}前往{}距离{}米，步行约{}分钟。",
            self.spoken_lounge_name, target_label, self.distance_m, self.walk_minutes
        )
    }
}

#[derive(Debug, Clone, Deserialize)]
struct LoungeFileEnvelope {
    #[serde(default)]
    lounges: Vec<LoungeEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoungeEntry {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub spoken_name: String,
    #[serde(default)]
    pub zone: String,
    #[serde(default)]
    pub gates: BTreeMap<String, u32>,
    #[serde(default)]
    pub landmarks: BTreeMap<String, u32>,
}

pub fn estimate_walk_minutes(distance_m: u32, speed_m_per_min: f64) -> u32 {
    let speed = speed_m_per_min.max(30.0);
    ((distance_m as f64 / speed).ceil() as u32).max(1)
}

pub fn normalize_gate_candidates(raw_gate: &str) -> Vec<String> {
    static RE_STRIP_LABEL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?:BOARDING\s*)?GATE|登机口|号口|号|口").unwrap());
    static RE_NON_ALNUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^A-Z0-9]+").unwrap());
    static RE_THREE_FOUR: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[A-Z]?(\d{3,4})[A-Z]?$").unwrap());

    let upper = raw_gate.trim().to_ascii_uppercase();
    if upper.is_empty() {
        return Vec::new();
    }
    let text = RE_STRIP_LABEL.replace_all(&upper, " ");
    let cleaned = RE_NON_ALNUM.replace_all(&text, " ");
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        return Vec::new();
    }

    let mut candidates = Vec::new();
    let compact: String = cleaned.split_whitespace().collect();
    if !compact.is_empty() {
        candidates.push(compact);
    }
    for token in cleaned.split_whitespace() {
        if !candidates.iter().any(|c| c == token) {
            candidates.push(token.to_owned());
        }
        if token.chars().all(|c| c.is_ascii_digit()) {
            let stripped = token.trim_start_matches('0');
            let stripped = if stripped.is_empty() { "0" } else { stripped };
            if !candidates.iter().any(|c| c == stripped) {
                candidates.push(stripped.to_owned());
            }
        }
        if let Some(caps) = RE_THREE_FOUR.captures(token)
            && let Some(num) = caps.get(1)
        {
            let s = num.as_str();
            if !candidates.iter().any(|c| c == s) {
                candidates.push(s.to_owned());
            }
        }
    }
    candidates
}

pub fn extract_gate_from_text(text: &str) -> String {
    static PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
        vec![
            Regex::new(r"(?i)登机口\s*(?:为|是|:|：)?\s*([A-Z]?\d{1,4}[A-Z]?)").unwrap(),
            Regex::new(r"(?i)([A-Z]?\d{1,4}[A-Z]?)\s*(?:号)?登机口").unwrap(),
            Regex::new(r"(?i)\bGATE\s*[:#]?\s*([A-Z]?\d{1,4}[A-Z]?)\b").unwrap(),
        ]
    });

    if text.is_empty() {
        return String::new();
    }
    for pat in PATTERNS.iter() {
        if let Some(caps) = pat.captures(text)
            && let Some(m) = caps.get(1)
        {
            return m.as_str().to_ascii_uppercase();
        }
    }
    String::new()
}

fn parse_meters(raw: &str) -> Option<u32> {
    static RE_NUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\d+(?:\.\d+)?)").unwrap());
    let caps = RE_NUM.captures(raw)?;
    let v: f64 = caps.get(1)?.as_str().parse().ok()?;
    Some(v.round().max(0.0) as u32)
}

/// Parse `休息室测离.xlsx` directly using pure-Rust `zip` + `quick-xml`.
pub fn parse_lounge_xlsx(path: &Path) -> Result<Vec<LoungeEntry>, String> {
    static RE_COL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^([A-Z]+)").unwrap());
    static RE_ID: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^([A-Za-z]+\d+)").unwrap());
    static RE_GATE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[A-Za-z]?\d+[A-Za-z]?$").unwrap());

    let file = File::open(path).map_err(|e| format!("打开 XLSX 失败: {e}"))?;
    let mut zf = ZipArchive::new(file).map_err(|e| format!("解压 XLSX 失败: {e}"))?;

    let mut shared = Vec::new();
    if let Ok(mut ss) = zf.by_name("xl/sharedStrings.xml") {
        let mut xml = String::new();
        ss.read_to_string(&mut xml)
            .map_err(|e| format!("读取 sharedStrings.xml 失败: {e}"))?;
        let mut reader = Reader::from_str(&xml);
        let mut in_si = false;
        let mut in_t = false;
        let mut cur_str = String::new();
        let mut buf = Vec::new();
        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e)) => match e.local_name().as_ref() {
                    b"si" => {
                        in_si = true;
                        cur_str.clear();
                    }
                    b"t" if in_si => in_t = true,
                    _ => {}
                },
                Ok(Event::End(e)) => match e.local_name().as_ref() {
                    b"si" => {
                        shared.push(cur_str.clone());
                        in_si = false;
                        in_t = false;
                    }
                    b"t" => in_t = false,
                    _ => {}
                },
                Ok(Event::Text(e)) if in_si && in_t => {
                    if let Ok(t) = e.unescape() {
                        cur_str.push_str(&t);
                    }
                }
                Ok(Event::Eof) => break,
                Err(e) => return Err(format!("解析 sharedStrings.xml 失败: {e}")),
                _ => {}
            }
            buf.clear();
        }
    }

    let mut sheet_xml = String::new();
    zf.by_name("xl/worksheets/sheet1.xml")
        .map_err(|e| format!("读取 sheet1.xml 失败: {e}"))?
        .read_to_string(&mut sheet_xml)
        .map_err(|e| format!("读取 sheet1.xml 内容失败: {e}"))?;

    let mut grid: BTreeMap<u32, HashMap<String, String>> = BTreeMap::new();
    let mut reader = Reader::from_str(&sheet_xml);
    let mut buf = Vec::new();
    let mut cur_row: Option<u32> = None;
    let mut cur_col = String::new();
    let mut cur_type = String::new();
    let mut cur_val = String::new();
    let mut in_v = false;
    let mut in_inline_t = false;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                b"row" => {
                    cur_row = e.attributes().flatten().find_map(|a| {
                        if a.key.as_ref() == b"r" {
                            std::str::from_utf8(&a.value).ok()?.parse::<u32>().ok()
                        } else {
                            None
                        }
                    });
                }
                b"c" => {
                    cur_col.clear();
                    cur_type.clear();
                    cur_val.clear();
                    for a in e.attributes().flatten() {
                        match a.key.as_ref() {
                            b"r" => {
                                if let Ok(s) = std::str::from_utf8(&a.value)
                                    && let Some(caps) = RE_COL.captures(s)
                                {
                                    cur_col = caps[1].to_owned();
                                }
                            }
                            b"t" => {
                                if let Ok(s) = std::str::from_utf8(&a.value) {
                                    cur_type = s.to_owned();
                                }
                            }
                            _ => {}
                        }
                    }
                }
                b"v" => in_v = true,
                b"t" if cur_type == "inlineStr" => in_inline_t = true,
                _ => {}
            },
            Ok(Event::Text(e)) if in_v || in_inline_t => {
                if let Ok(t) = e.unescape() {
                    cur_val.push_str(&t);
                }
            }
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                b"v" => in_v = false,
                b"t" => in_inline_t = false,
                b"c" => {
                    if let Some(rnum) = cur_row
                        && !cur_col.is_empty()
                    {
                        let resolved = if cur_type == "s" {
                            cur_val
                                .trim()
                                .parse::<usize>()
                                .ok()
                                .and_then(|idx| shared.get(idx))
                                .cloned()
                                .unwrap_or_default()
                        } else {
                            cur_val.clone()
                        };
                        grid.entry(rnum)
                            .or_default()
                            .insert(cur_col.clone(), resolved.trim().to_owned());
                    }
                }
                b"row" => cur_row = None,
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("解析 sheet1.xml 失败: {e}")),
            _ => {}
        }
        buf.clear();
    }

    let mut lounges: Vec<LoungeEntry> = Vec::new();
    for (_rnum, row) in grid {
        let origin: String = row
            .get("B")
            .map(|s| s.lines().collect::<String>())
            .unwrap_or_default()
            .trim()
            .to_owned();
        if origin == "起点位置" {
            continue;
        }
        if !origin.is_empty() {
            let lid = RE_ID
                .captures(&origin)
                .map(|c| c[1].to_ascii_uppercase())
                .unwrap_or_else(|| origin.clone());
            let zone = if origin.contains("国内") {
                "国内"
            } else if origin.contains("国际") {
                "国际"
            } else {
                ""
            };
            let spoken_name = if zone.is_empty() {
                origin.clone()
            } else {
                format!("{lid}{zone}休息室")
            };
            lounges.push(LoungeEntry {
                id: lid,
                name: origin,
                spoken_name,
                zone: zone.to_owned(),
                gates: BTreeMap::new(),
                landmarks: BTreeMap::new(),
            });
        }
        let Some(cur) = lounges.last_mut() else {
            continue;
        };
        for &(target_col, dist_col) in XLSX_PAIRS {
            let target: String = row
                .get(target_col)
                .map(|s| s.lines().collect::<String>())
                .unwrap_or_default()
                .trim()
                .to_owned();
            let dist = row.get(dist_col).and_then(|s| parse_meters(s));
            if target.is_empty() {
                continue;
            }
            let Some(dist) = dist else {
                continue;
            };
            if RE_GATE.is_match(&target) {
                cur.gates.insert(target.to_ascii_uppercase(), dist);
            } else {
                cur.landmarks.insert(target, dist);
            }
        }
    }

    Ok(lounges)
}

#[derive(Debug, Clone)]
pub struct LoungeDistanceCatalog {
    lounges: Vec<LoungeEntry>,
    pub current_lounge: String,
    pub walk_speed_m_per_min: f64,
    by_id: HashMap<String, usize>,
    gate_index: HashMap<String, Vec<(usize, u32)>>,
}

impl LoungeDistanceCatalog {
    pub fn new(
        lounges: Vec<LoungeEntry>,
        current_lounge: &str,
        walk_speed_m_per_min: f64,
    ) -> Self {
        let mut cur = current_lounge.trim().to_ascii_uppercase();
        if cur.is_empty() || cur == "AUTO" {
            cur = "auto".into();
        }
        let mut by_id = HashMap::new();
        let mut gate_index: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        for (idx, item) in lounges.iter().enumerate() {
            let lid = item.id.trim().to_ascii_uppercase();
            if lid.is_empty() {
                continue;
            }
            by_id.insert(lid, idx);
            for (gate, &dist) in &item.gates {
                let key = gate.trim().to_ascii_uppercase();
                gate_index.entry(key).or_default().push((idx, dist));
            }
        }
        Self {
            lounges,
            current_lounge: cur,
            walk_speed_m_per_min: walk_speed_m_per_min.max(30.0),
            by_id,
            gate_index,
        }
    }

    pub fn from_embedded(current_lounge: &str, walk_speed_m_per_min: f64) -> Self {
        let env: LoungeFileEnvelope =
            serde_json::from_str(DEFAULT_LOUNGE_JSON).unwrap_or(LoungeFileEnvelope {
                lounges: Vec::new(),
            });
        Self::new(env.lounges, current_lounge, walk_speed_m_per_min)
    }

    pub fn from_file(
        path: Option<&Path>,
        current_lounge: &str,
        walk_speed_m_per_min: f64,
    ) -> Self {
        let Some(target) = path else {
            return Self::from_embedded(current_lounge, walk_speed_m_per_min);
        };
        if !target.is_file() {
            warn!("未找到休息室测距数据文件: {}", target.display());
            return Self::new(Vec::new(), current_lounge, walk_speed_m_per_min);
        }
        let ext = target
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let lounges = if ext == "xlsx" {
            match parse_lounge_xlsx(target) {
                Ok(v) => v,
                Err(e) => {
                    warn!("解析测距 XLSX 失败 ({}): {e}", target.display());
                    Vec::new()
                }
            }
        } else {
            match fs::read_to_string(target) {
                Ok(raw) => serde_json::from_str::<LoungeFileEnvelope>(&raw)
                    .map(|e| e.lounges)
                    .or_else(|_| serde_json::from_str::<Vec<LoungeEntry>>(&raw))
                    .unwrap_or_default(),
                Err(e) => {
                    warn!("读取测距 JSON 失败 ({}): {e}", target.display());
                    Vec::new()
                }
            }
        };
        Self::new(lounges, current_lounge, walk_speed_m_per_min)
    }

    pub fn gate_count(&self) -> usize {
        self.lounges.iter().map(|l| l.gates.len()).sum()
    }

    pub fn lounge_ids(&self) -> Vec<String> {
        self.lounges
            .iter()
            .map(|l| l.id.trim().to_ascii_uppercase())
            .filter(|s| !s.is_empty())
            .collect()
    }

    pub fn lookup_gate(
        &self,
        raw_gate: &str,
        lounge_id: Option<&str>,
    ) -> Option<GateDistanceInfo> {
        let candidates = normalize_gate_candidates(raw_gate);
        if candidates.is_empty() {
            return None;
        }
        let mut preferred = lounge_id
            .unwrap_or(&self.current_lounge)
            .trim()
            .to_ascii_uppercase();
        if preferred.is_empty() || preferred == "AUTO" {
            preferred = "auto".into();
        }

        for key in candidates {
            let Some(hits) = self.gate_index.get(&key) else {
                continue;
            };
            if preferred != "auto" {
                for &(idx, dist) in hits {
                    let lounge = &self.lounges[idx];
                    if lounge.id.eq_ignore_ascii_case(&preferred) {
                        return Some(self.build_info(lounge, &key, dist, false, false));
                    }
                }
                let (idx, dist) = hits[0];
                return Some(self.build_info(&self.lounges[idx], &key, dist, false, true));
            }
            let (idx, dist) = hits[0];
            return Some(self.build_info(&self.lounges[idx], &key, dist, false, false));
        }
        None
    }

    pub fn lookup_landmark(
        &self,
        query: &str,
        lounge_id: Option<&str>,
    ) -> Option<GateDistanceInfo> {
        let q = query.trim();
        if q.is_empty() {
            return None;
        }
        let preferred = lounge_id
            .unwrap_or(&self.current_lounge)
            .trim()
            .to_ascii_uppercase();
        let mut order: Vec<usize> = Vec::with_capacity(self.lounges.len());
        if !preferred.is_empty()
            && preferred != "AUTO"
            && let Some(&idx) = self.by_id.get(&preferred)
        {
            order.push(idx);
        }
        for idx in 0..self.lounges.len() {
            if !order.contains(&idx) {
                order.push(idx);
            }
        }
        for idx in order {
            let lounge = &self.lounges[idx];
            let lid = lounge.id.trim().to_ascii_uppercase();
            for (name, &dist) in &lounge.landmarks {
                if name.contains(q) || q.contains(name.as_str()) {
                    let cross = !preferred.is_empty() && preferred != "AUTO" && lid != preferred;
                    return Some(self.build_info(lounge, name, dist, true, cross));
                }
            }
        }
        None
    }

    pub fn format_for_speech(&self, info: &GateDistanceInfo) -> String {
        info.to_speech_clause()
    }

    fn build_info(
        &self,
        lounge: &LoungeEntry,
        target: &str,
        distance_m: u32,
        is_landmark: bool,
        cross_zone: bool,
    ) -> GateDistanceInfo {
        let lid = lounge.id.trim().to_ascii_uppercase();
        let name = if lounge.name.is_empty() {
            lid.clone()
        } else {
            lounge.name.clone()
        };
        let spoken = if lounge.spoken_name.is_empty() {
            name.clone()
        } else {
            lounge.spoken_name.clone()
        };
        GateDistanceInfo {
            lounge_id: lid,
            lounge_name: name,
            spoken_lounge_name: spoken,
            zone: lounge.zone.clone(),
            target: target.to_owned(),
            distance_m,
            walk_minutes: estimate_walk_minutes(distance_m, self.walk_speed_m_per_min),
            is_landmark,
            cross_zone,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v17_catalog_gates_and_landmarks() {
        let cat = LoungeDistanceCatalog::from_embedded("V17", 75.0);
        assert_eq!(cat.lounge_ids(), vec!["V17"]);
        assert_eq!(cat.gate_count(), 30);

        let g414 = cat.lookup_gate("414号", None).unwrap();
        assert_eq!(
            (
                g414.lounge_id.as_str(),
                g414.target.as_str(),
                g414.distance_m,
                g414.walk_minutes
            ),
            ("V17", "414", 120, 2)
        );
        assert_eq!(
            cat.format_for_speech(&g414),
            "从V17休息室前往414登机口距离120米，步行约2分钟。"
        );

        let g415 = cat.lookup_gate("GATE 415A", None).unwrap();
        assert_eq!((g415.lounge_id.as_str(), g415.target.as_str(), g415.distance_m), ("V17", "415", 150));

        let g926 = cat.lookup_gate("926", None).unwrap();
        assert_eq!((g926.lounge_id.as_str(), g926.distance_m, g926.walk_minutes), ("V17", 190, 3));

        // Demo gates H22 and 7 kept per user preference
        let gh22 = cat.lookup_gate("GATE H22", None).unwrap();
        assert_eq!(
            (gh22.lounge_id.as_str(), gh22.target.as_str(), gh22.distance_m, gh22.walk_minutes),
            ("V17", "H22", 180, 3)
        );
        assert_eq!(
            cat.format_for_speech(&gh22),
            "从V17休息室前往H22登机口距离180米，步行约3分钟。"
        );

        for raw in ["7", "07", "7号", "GATE 7"] {
            let g7 = cat.lookup_gate(raw, None).unwrap();
            assert_eq!(
                (g7.lounge_id.as_str(), g7.target.as_str(), g7.distance_m, g7.walk_minutes),
                ("V17", "7", 240, 4)
            );
            assert_eq!(
                cat.format_for_speech(&g7),
                "从V17休息室前往7登机口距离240米，步行约4分钟。"
            );
        }

        // Removed V23 & unknown gates must return None
        assert!(cat.lookup_gate("463", None).is_none());
        assert!(cat.lookup_gate("479", None).is_none());
        assert!(cat.lookup_gate("Z99", None).is_none());

        // Landmarks
        let wc = cat.lookup_landmark("洗手间", None).unwrap();
        assert_eq!((wc.lounge_id.as_str(), wc.distance_m), ("V17", 280));
        assert!(cat.lookup_landmark("边防", None).is_none());
    }

    #[test]
    fn test_extract_gate_from_text() {
        assert_eq!(extract_gate_from_text("请前往登机口7登机"), "7");
        assert_eq!(extract_gate_from_text("您的航班在414号登机口"), "414");
        assert_eq!(extract_gate_from_text("Boarding at Gate H22"), "H22");
    }
}
