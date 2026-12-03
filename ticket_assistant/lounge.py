"""Deterministic airport lounge-to-gate walking distance lookup (JSON & stdlib XLSX)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

logger = logging.getLogger(__name__)

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "lounge_distances.json"
_XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_XLSX_PAIRS = (("C", "D"), ("F", "G"), ("I", "J"), ("L", "M"))


@dataclass(slots=True)
class GateDistanceInfo:
    """Resolved walking distance from an airport lounge to a boarding gate or landmark."""

    lounge_id: str
    lounge_name: str
    spoken_lounge_name: str
    zone: str
    target: str
    distance_m: int
    walk_minutes: int
    is_landmark: bool = False
    cross_zone: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_speech_clause(self, *, fixed_lounge_id: str = "") -> str:
        """Render a concise Chinese spoken sentence with exact distance and walking time."""
        target_label = self.target if self.is_landmark else f"{self.target}登机口"
        if self.cross_zone:
            zone_hint = f"位于{self.zone}区，" if self.zone else ""
            return (
                f"提示：{target_label}{zone_hint}距离{self.spoken_lounge_name}"
                f"{self.distance_m}米，步行约{self.walk_minutes}分钟。"
            )
        return f"从{self.spoken_lounge_name}前往{target_label}距离{self.distance_m}米，步行约{self.walk_minutes}分钟。"


def estimate_walk_minutes(distance_m: int, speed_m_per_min: float = 75.0) -> int:
    """Estimate airport walking time (rounded up cleanly, at least 1 minute)."""
    speed = max(30.0, float(speed_m_per_min))
    return max(1, int(math.ceil(distance_m / speed)))


def normalize_gate_candidates(raw_gate: str) -> list[str]:
    """Generate ordered candidate gate keys from noisy OCR/boarding-pass gate text.

    Examples:
      "414"       -> ["414"]
      "414号"     -> ["414"]
      "GATE 415A" -> ["415A", "415"]
      "B416"      -> ["B416", "416"]
      "H22"       -> ["H22"]  (never falsely matches 3-digit gates like 422)
    """
    text = (raw_gate or "").strip().upper()
    if not text:
        return []
    text = re.sub(r"(?:BOARDING\s*)?GATE|登机口|号口|号|口", " ", text)
    text = re.sub(r"[^A-Z0-9]+", " ", text).strip()
    if not text:
        return []

    candidates: list[str] = []
    compact = text.replace(" ", "")
    if compact:
        candidates.append(compact)
    for token in text.split():
        if token not in candidates:
            candidates.append(token)
        # Strip leading zeros on pure numeric gates (e.g. "07" -> "7")
        if token.isdigit():
            stripped = token.lstrip("0") or "0"
            if stripped not in candidates:
                candidates.append(stripped)
        # Strip optional single-letter prefix/suffix around a 3+ digit gate number (e.g. G414 / 414A -> 414)
        m = re.fullmatch(r"[A-Z]?(\d{3,4})[A-Z]?", token)
        if m and m.group(1) not in candidates:
            candidates.append(m.group(1))
    return candidates


def extract_gate_from_text(text: str) -> str:
    """Fallback extractor for plain-text agent replies mentioning a boarding gate."""
    if not text:
        return ""
    patterns = (
        r"登机口\s*(?:为|是|:|：)?\s*([A-Z]?\d{1,4}[A-Z]?)",
        r"([A-Z]?\d{1,4}[A-Z]?)\s*(?:号)?登机口",
        r"\bGATE\s*[:#]?\s*([A-Z]?\d{1,4}[A-Z]?)\b",
    )
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return ""


def _parse_meters(raw: str) -> int | None:
    m = re.search(r"(\d+(?:\.\d+)?)", raw or "")
    if not m:
        return None
    return int(round(float(m.group(1))))


def parse_lounge_xlsx(xlsx_path: str | Path) -> list[dict[str, Any]]:
    """Parse `休息室测离.xlsx` format directly using Python stdlib only."""
    path = Path(xlsx_path)
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", _XLSX_NS):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", _XLSX_NS)))

        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        grid: dict[int, dict[str, str]] = {}
        for row_el in sheet_root.findall(".//m:sheetData/m:row", _XLSX_NS):
            rnum = int(row_el.attrib["r"])
            row_map: dict[str, str] = {}
            for cell in row_el.findall("m:c", _XLSX_NS):
                m_col = re.match(r"([A-Z]+)", cell.attrib.get("r", ""))
                if not m_col:
                    continue
                col = m_col.group(1)
                ctype = cell.attrib.get("t", "")
                val_el = cell.find("m:v", _XLSX_NS)
                if ctype == "s" and val_el is not None and val_el.text is not None:
                    val = shared[int(val_el.text)]
                elif ctype == "inlineStr":
                    val = "".join(t.text or "" for t in cell.findall(".//m:t", _XLSX_NS))
                elif val_el is not None and val_el.text is not None:
                    val = val_el.text
                else:
                    val = ""
                row_map[col] = val.strip()
            grid[rnum] = row_map

    lounges: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for rnum in sorted(grid):
        row = grid[rnum]
        origin = "".join(row.get("B", "").splitlines()).strip()
        if origin == "起点位置":
            continue
        if origin:
            m_id = re.match(r"([A-Za-z]+\d+)", origin)
            lid = m_id.group(1).upper() if m_id else origin
            zone = "国内" if "国内" in origin else ("国际" if "国际" in origin else "")
            cur = {
                "id": lid,
                "name": origin,
                "spoken_name": f"{lid}{zone}休息室" if zone else origin,
                "zone": zone,
                "gates": {},
                "landmarks": {},
            }
            lounges.append(cur)
        if cur is None:
            continue
        for target_col, dist_col in _XLSX_PAIRS:
            target = "".join(row.get(target_col, "").splitlines()).strip()
            dist = _parse_meters(row.get(dist_col, ""))
            if not target or dist is None:
                continue
            if re.fullmatch(r"[A-Za-z]?\d+[A-Za-z]?", target):
                cur["gates"][target.upper()] = dist
            else:
                cur["landmarks"][target] = dist
    return lounges


class LoungeDistanceCatalog:
    """In-memory catalog mapping airport lounges to boarding gates & landmarks."""

    def __init__(
        self,
        lounges: list[dict[str, Any]],
        *,
        current_lounge: str = "auto",
        walk_speed_m_per_min: float = 75.0,
    ) -> None:
        self._lounges = list(lounges)
        self.current_lounge = (current_lounge or "auto").strip().upper()
        if self.current_lounge in ("", "AUTO"):
            self.current_lounge = "auto"
        self.walk_speed_m_per_min = max(30.0, float(walk_speed_m_per_min))

        # Index gates & landmarks per lounge
        self._by_id: dict[str, dict[str, Any]] = {}
        self._gate_index: dict[str, list[tuple[dict[str, Any], int]]] = {}
        for item in self._lounges:
            lid = str(item.get("id", "")).strip().upper()
            if not lid:
                continue
            self._by_id[lid] = item
            for gate, dist in (item.get("gates") or {}).items():
                key = str(gate).strip().upper()
                self._gate_index.setdefault(key, []).append((item, int(dist)))

    @classmethod
    def from_file(
        cls,
        path: str | Path | None = None,
        *,
        current_lounge: str = "auto",
        walk_speed_m_per_min: float = 75.0,
    ) -> LoungeDistanceCatalog:
        target = Path(path) if path else DEFAULT_DATA_PATH
        if not target.is_file():
            logger.warning("未找到休息室测距数据文件: %s", target)
            return cls([], current_lounge=current_lounge, walk_speed_m_per_min=walk_speed_m_per_min)
        if target.suffix.lower() == ".xlsx":
            lounges = parse_lounge_xlsx(target)
        else:
            raw = json.loads(target.read_text(encoding="utf-8"))
            lounges = raw.get("lounges") if isinstance(raw, dict) else raw
            if not isinstance(lounges, list):
                lounges = []
        return cls(
            lounges,
            current_lounge=current_lounge,
            walk_speed_m_per_min=walk_speed_m_per_min,
        )

    @property
    def gate_count(self) -> int:
        return sum(len(item.get("gates") or {}) for item in self._lounges)

    @property
    def lounge_ids(self) -> list[str]:
        return list(self._by_id.keys())

    def lookup_gate(self, raw_gate: str, *, lounge_id: str | None = None) -> GateDistanceInfo | None:
        """Look up exact distance from lounge to a boarding gate."""
        candidates = normalize_gate_candidates(raw_gate)
        if not candidates:
            return None

        preferred = (lounge_id if lounge_id is not None else self.current_lounge).strip().upper()
        if preferred in ("", "AUTO"):
            preferred = "auto"

        for key in candidates:
            hits = self._gate_index.get(key)
            if not hits:
                continue
            # Prefer configured lounge if gate belongs to it
            if preferred != "auto":
                for lounge, dist in hits:
                    if str(lounge.get("id", "")).upper() == preferred:
                        return self._build_info(lounge, key, dist, is_landmark=False, cross_zone=False)
                # Gate belongs to a different lounge (e.g. domestic lounge scanning an international gate)
                lounge, dist = hits[0]
                return self._build_info(lounge, key, dist, is_landmark=False, cross_zone=True)

            lounge, dist = hits[0]
            return self._build_info(lounge, key, dist, is_landmark=False, cross_zone=False)
        return None

    def lookup_landmark(self, query: str, *, lounge_id: str | None = None) -> GateDistanceInfo | None:
        """Look up distance to a named landmark (e.g. 洗手间 / 中转柜台 / 奎元馆 / 边防)."""
        q = (query or "").strip()
        if not q:
            return None
        preferred = (lounge_id if lounge_id is not None else self.current_lounge).strip().upper()
        ordered = self._lounges
        if preferred not in ("", "AUTO") and preferred in self._by_id:
            ordered = [self._by_id[preferred]] + [x for x in self._lounges if str(x.get("id", "")).upper() != preferred]
        for lounge in ordered:
            lid = str(lounge.get("id", "")).upper()
            for name, dist in (lounge.get("landmarks") or {}).items():
                if q in name or name in q:
                    cross = preferred not in ("", "AUTO") and lid != preferred
                    return self._build_info(lounge, str(name), int(dist), is_landmark=True, cross_zone=cross)
        return None

    def format_for_speech(self, info: GateDistanceInfo) -> str:
        fixed = "" if self.current_lounge == "auto" else self.current_lounge
        return info.to_speech_clause(fixed_lounge_id=fixed)

    def _build_info(
        self,
        lounge: dict[str, Any],
        target: str,
        distance_m: int,
        *,
        is_landmark: bool,
        cross_zone: bool,
    ) -> GateDistanceInfo:
        lid = str(lounge.get("id", "")).upper()
        name = str(lounge.get("name") or lid)
        spoken_name = str(lounge.get("spoken_name") or name)
        zone = str(lounge.get("zone") or "")
        return GateDistanceInfo(
            lounge_id=lid,
            lounge_name=name,
            spoken_lounge_name=spoken_name,
            zone=zone,
            target=target,
            distance_m=distance_m,
            walk_minutes=estimate_walk_minutes(distance_m, self.walk_speed_m_per_min),
            is_landmark=is_landmark,
            cross_zone=cross_zone,
        )
