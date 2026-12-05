from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import tempfile
import threading
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import (
    DAILY_ACTIVITY_PATH,
    DATA_DIR,
    NOTES_CACHE_PATH,
    NOTES_EXCLUDE_FOLDERS,
    NOTES_INCLUDE_FOLDERS,
    NOTES_READ_MODE,
)

_sync_lock = threading.Lock()
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9_]+")

# Apple CoreData timestamp epoch offset (2001-01-01 00:00:00 UTC)
_APPLE_EPOCH_OFFSET = 978307200
_NOTESTORE_DB = Path.home() / "Library/Group Containers/group.com.apple.notes/NoteStore.sqlite"

# iOS 18 / macOS 15+ Apple Notes native highlighter (AttributeRun field 14: emphasis_style)
EMPHASIS_COLORS: dict[int, str] = {
    1: "紫色",
    2: "粉色",
    3: "橙色",
    4: "薄荷绿",
    5: "蓝色",
}


def count_words(text: str) -> int:
    """Count CJK characters plus Latin/numeric words (matches Chinese note word-count intuition)."""
    if not text:
        return 0
    return len(_CJK_RE.findall(text)) + len(_LATIN_WORD_RE.findall(text))


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


@dataclass
class Note:
    id: str
    title: str
    folder: str
    created_at: str  # ISO-8601 UTC string
    modified_at: str  # ISO-8601 UTC string
    body: str  # Clean plaintext
    highlights: list[dict[str, str]] = field(default_factory=list)  # [{"color": "粉色", "text": "..."}]
    bolds: list[str] = field(default_factory=list)  # ["重点加粗句", ...]

    @property
    def created_date(self) -> str:
        return _iso_to_local_date(self.created_at)

    @property
    def modified_date(self) -> str:
        return _iso_to_local_date(self.modified_at)

    @property
    def has_highlights(self) -> bool:
        return bool(self.highlights)

    @property
    def has_bolds(self) -> bool:
        return bool(self.bolds)

    @property
    def has_emphasis(self) -> bool:
        return bool(self.highlights or self.bolds)

    @property
    def word_count(self) -> int:
        return count_words(self.body)

    def modified_dt(self) -> datetime:
        return _parse_iso(self.modified_at)

    def created_dt(self) -> datetime:
        return _parse_iso(self.created_at)


def _parse_iso(val: str) -> datetime:
    if not val:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    cleaned = val.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.fromtimestamp(0, tz=timezone.utc)


def _iso_to_local_date(val: str) -> str:
    dt = _parse_iso(val)
    if dt.year <= 1970:
        return "未知日期"
    return dt.astimezone().strftime("%Y-%m-%d")


def _apple_ts_to_iso(ts: float | int | None) -> str:
    if ts is None:
        return ""
    try:
        unix_ts = float(ts) + _APPLE_EPOCH_OFFSET
        return datetime.fromtimestamp(unix_ts, tz=timezone.utc).isoformat()
    except (ValueError, OSError, OverflowError):
        return ""


def _folder_allowed(folder_name: str) -> bool:
    lower_name = folder_name.strip().lower()
    exclude_set = {f.lower() for f in NOTES_EXCLUDE_FOLDERS}
    if lower_name in exclude_set:
        return False
    if NOTES_INCLUDE_FOLDERS:
        include_set = {f.lower() for f in NOTES_INCLUDE_FOLDERS}
        return lower_name in include_set
    return True


# ---------------------------------------------------------------------------
# Pure-Python Zero-Dependency Protobuf Wire Decoder for Apple Notes ZDATA
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 64:
            break
    return result, pos


def _parse_proto_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """Return list of (field_number, wire_type, value) from raw protobuf bytes."""
    fields: list[tuple[int, int, Any]] = []
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            break
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:  # 64-bit
            if pos + 8 > n:
                break
            fields.append((field_num, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            if pos + length > n:
                break
            fields.append((field_num, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:  # 32-bit
            if pos + 4 > n:
                break
            fields.append((field_num, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            break
    return fields


def _classify_rgb_color(color_bytes: bytes) -> str | None:
    """Classify legacy macOS AttributeRun.color (field 10) into a readable Chinese color name."""
    r = g = b = 0.0
    for fnum, wtype, val in _parse_proto_fields(color_bytes):
        if wtype == 5 and len(val) == 4:
            flt = struct.unpack("<f", val)[0]
            if fnum == 1:
                r = flt
            elif fnum == 2:
                g = flt
            elif fnum == 3:
                b = flt
    # Ignore near-black / near-white default body text colors
    max_c, min_c = max(r, g, b), min(r, g, b)
    if max_c - min_c < 0.15:
        return None
    if r > 0.7 and g < 0.4 and b < 0.4:
        return "红色"
    if r > 0.75 and g > 0.4 and b < 0.35:
        return "橙黄色"
    if g > 0.55 and r < 0.45:
        return "绿色"
    if b > 0.6 and r < 0.45:
        return "蓝色"
    if r > 0.5 and b > 0.5 and g < 0.45:
        return "紫粉色"
    return "彩色标记"


def _parse_paragraph_style_type(para_bytes: bytes) -> int:
    """Return Apple Notes ParagraphStyle.style_type (0=Title, 1=Heading, 2=Subheading, -1=Normal)."""
    for fnum, wtype, val in _parse_proto_fields(para_bytes):
        if fnum == 1 and wtype == 0:
            return int(val)
    return -1


def decode_notestore_zdata(zdata: bytes) -> tuple[str, list[dict[str, str]], list[str]]:
    """
    Decode gzipped NoteStoreProto ZDATA into (plaintext, highlights, bolds).
    Accurately slices AttributeRun.length using UTF-16 code units (matches Apple NSString/Emoji),
    extracts iOS 18+/macOS 15+ highlights (field 14 / field 10) and bold text (field 5 fontHints & 1),
    and merges only truly contiguous runs.
    """
    if not zdata:
        return "", [], []
    raw = gzip.decompress(zdata) if zdata[:2] == b"\x1f\x8b" else zdata

    # NoteStoreProto.document (field 2) -> Document.note (field 3)
    doc_bytes = None
    for fnum, wtype, val in _parse_proto_fields(raw):
        if fnum == 2 and wtype == 2:
            doc_bytes = val
            break
    if not doc_bytes:
        return "", [], []

    note_bytes = None
    for fnum, wtype, val in _parse_proto_fields(doc_bytes):
        if fnum == 3 and wtype == 2:
            note_bytes = val
            break
    if not note_bytes:
        return "", [], []

    note_text = ""
    runs_raw: list[bytes] = []
    for fnum, wtype, val in _parse_proto_fields(note_bytes):
        if fnum == 2 and wtype == 2:
            note_text = val.decode("utf-8", errors="replace")
        elif fnum == 5 and wtype == 2:
            runs_raw.append(val)

    if not note_text:
        return "", [], []

    first_line = note_text.replace("\ufffc", "").splitlines()[0].strip() if note_text.strip() else ""

    # Apple AttributeRun.length counts UTF-16 code units (2 bytes each in utf-16-le)
    utf16_bytes = note_text.encode("utf-16-le")
    total_units = len(utf16_bytes) // 2
    cursor = 0
    raw_highlights: list[tuple[int, int, str, str]] = []  # (start, end, color, segment)
    raw_bolds: list[tuple[int, int, str]] = []  # (start, end, segment)

    for run_b in runs_raw:
        run_len = 0
        emphasis_style = 0
        font_hints = 0
        para_style_type = -1
        custom_color: str | None = None
        for fnum, wtype, val in _parse_proto_fields(run_b):
            if fnum == 1 and wtype == 0:
                run_len = int(val)
            elif fnum == 2 and wtype == 2:
                para_style_type = _parse_paragraph_style_type(val)
            elif fnum == 5 and wtype == 0:
                font_hints = int(val)
            elif fnum == 14 and wtype == 0:
                emphasis_style = int(val)
            elif fnum == 10 and wtype == 2:
                custom_color = _classify_rgb_color(val)

        end = min(cursor + run_len, total_units)
        if run_len > 0 and end > cursor:
            color_label = EMPHASIS_COLORS.get(emphasis_style) if emphasis_style else None
            if not color_label and emphasis_style > 0:
                color_label = f"高亮({emphasis_style})"
            if not color_label and custom_color:
                color_label = custom_color

            is_bold = bool(font_hints & 1) and para_style_type != 0

            if color_label or is_bold:
                segment = utf16_bytes[cursor * 2 : end * 2].decode("utf-16-le", errors="replace")
                # Remove Apple attachment object replacement char U+FFFC
                segment = segment.replace("\ufffc", "")
                if segment.strip():
                    if color_label:
                        raw_highlights.append((cursor, end, color_label, segment))
                    if is_bold:
                        raw_bolds.append((cursor, end, segment))
        cursor = end

    # Merge only truly contiguous highlight runs (exact offset adjacency + same color)
    merged_hl: list[dict[str, Any]] = []
    for start, end, color, seg in raw_highlights:
        if (
            merged_hl
            and merged_hl[-1]["color"] == color
            and merged_hl[-1]["_end"] == start
            and not seg.startswith("\n")
        ):
            merged_hl[-1]["text"] += seg
            merged_hl[-1]["_end"] = end
        else:
            merged_hl.append({"color": color, "text": seg, "_end": end})

    highlights: list[dict[str, str]] = []
    for item in merged_hl:
        cleaned = item["text"].strip()
        if cleaned:
            highlights.append({"color": item["color"], "text": cleaned})

    # Merge truly contiguous bold runs; drop note title echoes & trivial 1-char punctuation
    merged_bold: list[dict[str, Any]] = []
    for start, end, seg in raw_bolds:
        if merged_bold and merged_bold[-1]["_end"] == start and not seg.startswith("\n"):
            merged_bold[-1]["text"] += seg
            merged_bold[-1]["_end"] = end
        else:
            merged_bold.append({"text": seg, "_end": end})

    bolds: list[str] = []
    seen_bold: set[str] = set()
    for item in merged_bold:
        cleaned = item["text"].strip()
        if len(cleaned) < 2 or cleaned == first_line:
            continue
        if cleaned not in seen_bold:
            seen_bold.add(cleaned)
            bolds.append(cleaned)

    clean_body = note_text.replace("\ufffc", "").strip()
    return clean_body, highlights, bolds


# ---------------------------------------------------------------------------
# Mode 1: Local Read-Only SQLite Snapshot (Fast + Highlight Color Support)
# ---------------------------------------------------------------------------

def sqlite_accessible() -> bool:
    return _NOTESTORE_DB.exists() and os.access(_NOTESTORE_DB, os.R_OK)


def _read_via_sqlite_snapshot() -> list[Note]:
    if not sqlite_accessible():
        raise PermissionError(
            "无法读取 Apple Notes 本地数据库 NoteStore.sqlite。"
            "如需启用「高亮颜色识别」，请在 macOS「系统设置 → 隐私与安全性 → 完全磁盘访问权限」中勾选终端/Python；"
            "如果不需要识别高亮，可在 .env 中将 NOTES_READ_MODE 设为 applescript。"
        )

    # Copy DB + WAL + SHM into an auto-deleted temp directory so we NEVER lock or touch the live Apple Notes DB
    with tempfile.TemporaryDirectory(prefix="apple_notes_ro_") as tmpdir:
        tmp_db = Path(tmpdir) / "NoteStore.sqlite"
        shutil.copy2(_NOTESTORE_DB, tmp_db)
        for suffix in ("-wal", "-shm"):
            src_extra = Path(f"{_NOTESTORE_DB}{suffix}")
            if src_extra.exists():
                shutil.copy2(src_extra, Path(f"{tmp_db}{suffix}"))

        con = sqlite3.connect(f"file:{tmp_db}?mode=ro", uri=True)
        try:
            cur = con.cursor()
            # Inspect available columns for cross-macOS compatibility
            cur.execute("PRAGMA table_info(ZICCLOUDSYNCINGOBJECT)")
            cols = {row[1] for row in cur.fetchall()}

            c_col = "ZCREATIONDATE3" if "ZCREATIONDATE3" in cols else "ZCREATIONDATE"
            m_col = "ZMODIFICATIONDATE1" if "ZMODIFICATIONDATE1" in cols else "ZMODIFICATIONDATE"
            lock_cond = "COALESCE(n.ZISPASSWORDPROTECTED, 0) = 0" if "ZISPASSWORDPROTECTED" in cols else "1=1"
            del_cond = "COALESCE(n.ZMARKEDFORDELETION, 0) = 0" if "ZMARKEDFORDELETION" in cols else "1=1"
            ftype_cond = "COALESCE(f.ZFOLDERTYPE, 0) != 1" if "ZFOLDERTYPE" in cols else "1=1"

            sql = f"""
                SELECT
                    COALESCE(n.ZIDENTIFIER, CAST(n.Z_PK AS TEXT)) AS nid,
                    COALESCE(n.ZTITLE1, '无标题') AS title,
                    COALESCE(f.ZTITLE2, 'Notes') AS folder,
                    n.{c_col} AS created_ts,
                    n.{m_col} AS modified_ts,
                    d.ZDATA AS zdata
                FROM ZICCLOUDSYNCINGOBJECT n
                JOIN ZICNOTEDATA d ON n.ZNOTEDATA = d.Z_PK
                LEFT JOIN ZICCLOUDSYNCINGOBJECT f ON n.ZFOLDER = f.Z_PK
                WHERE n.ZNOTEDATA IS NOT NULL
                  AND {lock_cond}
                  AND {del_cond}
                  AND {ftype_cond}
                  AND d.ZDATA IS NOT NULL
            """
            cur.execute(sql)
            rows = cur.fetchall()
        finally:
            con.close()

    notes: list[Note] = []
    for nid, title, folder, created_ts, modified_ts, zdata in rows:
        folder_str = str(folder or "Notes").strip()
        if not _folder_allowed(folder_str):
            continue
        body_text, highlights, bolds = decode_notestore_zdata(zdata)
        title_str = str(title or "").strip()
        if not title_str and body_text:
            title_str = body_text.splitlines()[0][:60].strip()
        notes.append(
            Note(
                id=str(nid),
                title=title_str or "无标题",
                folder=folder_str,
                created_at=_apple_ts_to_iso(created_ts),
                modified_at=_apple_ts_to_iso(modified_ts),
                body=body_text,
                highlights=highlights,
                bolds=bolds,
            )
        )

    notes.sort(key=lambda n: n.modified_at, reverse=True)
    return notes


# ---------------------------------------------------------------------------
# Mode 2: AppleScript / JXA Read-Only (Zero Full-Disk-Access Required)
# ---------------------------------------------------------------------------

_JXA_META_SCRIPT = r"""
function run() {
  const Notes = Application("Notes");
  const folders = Notes.folders();
  const out = [];
  for (let i = 0; i < folders.length; i++) {
    const f = folders[i];
    const fname = f.name();
    let ids = [], names = [], cDates = [], mDates = [], locked = [];
    try {
      ids = f.notes.id();
      names = f.notes.name();
      cDates = f.notes.creationDate();
      mDates = f.notes.modificationDate();
      locked = f.notes.passwordProtected();
    } catch (e) {
      continue;
    }
    for (let j = 0; j < ids.length; j++) {
      if (locked[j]) continue;
      out.push({
        id: String(ids[j] || ""),
        title: String(names[j] || "无标题"),
        folder: String(fname || ""),
        created_at: cDates[j] ? new Date(cDates[j]).toISOString() : "",
        modified_at: mDates[j] ? new Date(mDates[j]).toISOString() : ""
      });
    }
  }
  return JSON.stringify(out);
}
"""

_JXA_BODY_BY_IDS_SCRIPT = r"""
function run(argv) {
  const targetSet = new Set(JSON.parse(argv[0]));
  const Notes = Application("Notes");
  const folders = Notes.folders();
  const bodies = {};
  for (let i = 0; i < folders.length; i++) {
    const f = folders[i];
    let ids = [];
    try {
      ids = f.notes.id();
    } catch (e) {
      continue;
    }
    for (let j = 0; j < ids.length; j++) {
      const nid = String(ids[j] || "");
      if (!targetSet.has(nid)) continue;
      try {
        const noteObj = f.notes[j];
        if (noteObj.passwordProtected()) continue;
        let text = "";
        try {
          text = String(noteObj.plaintext() || "");
        } catch (e1) {
          text = String(noteObj.body() || "");
        }
        bodies[nid] = text;
      } catch (e2) {
        bodies[nid] = "";
      }
    }
  }
  return JSON.stringify(bodies);
}
"""


def _run_jxa(script: str, args: list[str] | None = None, timeout: int = 120) -> Any:
    cmd = ["osascript", "-l", "JavaScript", "-e", script]
    if args:
        cmd.extend(args)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"AppleScript 读取备忘录失败（请在「系统设置 → 隐私与安全性 → 自动化」中允许终端访问备忘录）：{err}"
        )
    raw = proc.stdout.strip()
    return json.loads(raw) if raw else []


def _read_via_applescript(cached_map: dict[str, Note]) -> tuple[list[Note], int, int]:
    meta_rows: list[dict[str, str]] = _run_jxa(_JXA_META_SCRIPT)
    filtered_meta = [r for r in meta_rows if _folder_allowed(r.get("folder", ""))]

    need_body_ids: list[str] = []
    for row in filtered_meta:
        nid = row["id"]
        old = cached_map.get(nid)
        if old is None or old.modified_at != row["modified_at"] or old.folder != row["folder"]:
            need_body_ids.append(nid)

    fetched_bodies: dict[str, str] = {}
    if need_body_ids:
        for idx in range(0, len(need_body_ids), 80):
            chunk = need_body_ids[idx : idx + 80]
            part = _run_jxa(_JXA_BODY_BY_IDS_SCRIPT, [json.dumps(chunk, ensure_ascii=False)])
            fetched_bodies.update(part)

    new_notes: list[Note] = []
    added = 0
    updated = 0
    for row in filtered_meta:
        nid = row["id"]
        old = cached_map.get(nid)
        if nid in fetched_bodies:
            body_text = fetched_bodies[nid].strip()
            if old is None:
                added += 1
            else:
                updated += 1
        elif old is not None:
            body_text = old.body
        else:
            body_text = ""

        new_notes.append(
            Note(
                id=nid,
                title=(row.get("title") or "无标题").strip(),
                folder=(row.get("folder") or "").strip(),
                created_at=row.get("created_at", ""),
                modified_at=row.get("modified_at", ""),
                body=body_text,
                highlights=[],
                bolds=[],
            )
        )

    new_notes.sort(key=lambda n: n.modified_at, reverse=True)
    return new_notes, added, updated


# ---------------------------------------------------------------------------
# Daily Incremental Activity Ledger (tracks exact daily added words even when
# repeatedly appending to the same note across different days)
# ---------------------------------------------------------------------------

def _line_fingerprint(body: str) -> dict[str, list[int]]:
    """Map sha1(stripped_line)[:12] -> [occurrence_count, word_count] for line-level diff."""
    counts: Counter[str] = Counter()
    words_map: dict[str, int] = {}
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        h = hashlib.sha1(line.encode("utf-8")).hexdigest()[:12]
        counts[h] += 1
        if h not in words_map:
            words_map[h] = count_words(line)
    return {h: [cnt, words_map[h]] for h, cnt in counts.items()}


def _emphasis_signature(note: Note) -> str:
    raw = json.dumps({"h": note.highlights, "b": note.bolds}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _diff_added_words(prev_lines: dict[str, list[int]], curr_lines: dict[str, list[int]]) -> int:
    """Sum word counts of newly added or modified lines (accurate even when deleting + adding on same day)."""
    added = 0
    for h, (cnt, wcount) in curr_lines.items():
        prev_cnt = prev_lines.get(h, [0, 0])[0]
        if cnt > prev_cnt:
            added += (cnt - prev_cnt) * wcount
    return added


def load_daily_activity(path: Path = DAILY_ACTIVITY_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"ledger_start_date": "", "days": {}, "note_snapshots": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("days", {})
            data.setdefault("note_snapshots", {})
            return data
    except Exception:
        pass
    return {"ledger_start_date": "", "days": {}, "note_snapshots": {}}


def update_daily_activity(
    notes: list[Note],
    today_str: str | None = None,
    path: Path = DAILY_ACTIVITY_PATH,
) -> dict[str, Any]:
    """
    Update daily added-word ledger in data/daily_activity.json.
    - Cold start: backfills historical dates using modified_date (marked exact=False) so day-1 charts work.
    - Ongoing syncs: computes exact line-level newly added words per note and attributes them to today_str
      (or note's modified_date if recent), so repeated appends to the same note across days are all preserved.
    """
    today = today_str or datetime.now().strftime("%Y-%m-%d")
    ledger = load_daily_activity(path)
    days_map: dict[str, dict[str, Any]] = ledger.get("days", {})
    snapshots: dict[str, dict[str, Any]] = ledger.get("note_snapshots", {})

    is_cold_start = not ledger.get("ledger_start_date") and not snapshots

    if is_cold_start:
        ledger["ledger_start_date"] = today
        ledger["initialized_at"] = datetime.now(timezone.utc).isoformat()
        for n in notes:
            day_key = n.modified_date if n.modified_date != "未知日期" else n.created_date
            wcount = n.word_count
            if day_key and day_key != "未知日期":
                entry = days_map.setdefault(
                    day_key,
                    {"added_words": 0, "edited_notes": 0, "note_ids": [], "exact": day_key == today},
                )
                entry["added_words"] = int(entry.get("added_words", 0)) + wcount
                if n.id not in entry["note_ids"]:
                    entry["note_ids"].append(n.id)
                    entry["edited_notes"] = len(entry["note_ids"])
            snapshots[n.id] = {
                "title": n.title,
                "folder": n.folder,
                "word_count": wcount,
                "modified_at": n.modified_at,
                "emphasis_sig": _emphasis_signature(n),
                "lines": _line_fingerprint(n.body),
            }
    else:
        for n in notes:
            curr_lines = _line_fingerprint(n.body)
            curr_sig = _emphasis_signature(n)
            curr_wc = n.word_count
            prev = snapshots.get(n.id)

            if prev is None:
                # Brand-new note created after ledger started
                day_key = (
                    n.modified_date
                    if n.modified_date != "未知日期" and n.modified_date <= today
                    else today
                )
                delta_words = curr_wc
                changed = True
            else:
                prev_lines = prev.get("lines", {})
                delta_words = _diff_added_words(prev_lines, curr_lines)
                changed = (
                    delta_words > 0
                    or prev.get("modified_at") != n.modified_at
                    or prev.get("emphasis_sig") != curr_sig
                    or prev.get("word_count") != curr_wc
                )
                day_key = today

            if changed:
                entry = days_map.setdefault(
                    day_key,
                    {"added_words": 0, "edited_notes": 0, "note_ids": [], "exact": True},
                )
                entry["added_words"] = int(entry.get("added_words", 0)) + max(0, delta_words)
                entry["exact"] = True
                if n.id not in entry["note_ids"]:
                    entry["note_ids"].append(n.id)
                entry["edited_notes"] = len(entry["note_ids"])

            snapshots[n.id] = {
                "title": n.title,
                "folder": n.folder,
                "word_count": curr_wc,
                "modified_at": n.modified_at,
                "emphasis_sig": curr_sig,
                "lines": curr_lines,
            }

    ledger["days"] = days_map
    ledger["note_snapshots"] = snapshots
    ledger["updated_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(path, ledger)
    return ledger


# ---------------------------------------------------------------------------
# Unified Sync Entry Point (Respects User's NOTES_READ_MODE Choice)
# ---------------------------------------------------------------------------

def _load_cache_payload(cache_path: Path = NOTES_CACHE_PATH) -> dict[str, Any]:
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _note_from_dict(item: dict[str, Any]) -> Note:
    return Note(
        id=str(item.get("id", "")),
        title=str(item.get("title", "无标题")),
        folder=str(item.get("folder", "Notes")),
        created_at=str(item.get("created_at", "")),
        modified_at=str(item.get("modified_at", "")),
        body=str(item.get("body", "")),
        highlights=list(item.get("highlights") or []),
        bolds=list(item.get("bolds") or []),
    )


def load_cached_notes(cache_path: Path = NOTES_CACHE_PATH) -> list[Note]:
    data = _load_cache_payload(cache_path)
    if not data:
        return []
    try:
        notes = [_note_from_dict(item) for item in data.get("notes", [])]
        notes.sort(key=lambda n: n.modified_at, reverse=True)
        return notes
    except Exception:
        return []


def sync_notes(
    force: bool = False,
    mode: str | None = None,
    cache_path: Path = NOTES_CACHE_PATH,
    max_age_seconds: int = 0,
    activity_path: Path = DAILY_ACTIVITY_PATH,
) -> tuple[list[Note], dict[str, Any]]:
    """
    Read-only sync from Apple Notes into local cache + daily incremental word ledger.
    mode:
      - 'sqlite': temp snapshot of NoteStore.sqlite (fast + extracts highlight colors & bolds)
      - 'applescript': JXA read-only (no Full Disk Access needed, plain text only)
      - 'auto': sqlite if accessible, else applescript
    """
    with _sync_lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        # Optional short TTL fast-path for rapid multi-turn chat
        if not force and max_age_seconds > 0 and cache_path.exists():
            cached_payload = _load_cache_payload(cache_path)
            synced_at_str = cached_payload.get("synced_at", "")
            if synced_at_str:
                age = (datetime.now(timezone.utc) - _parse_iso(synced_at_str)).total_seconds()
                if 0 <= age <= max_age_seconds:
                    notes = [_note_from_dict(item) for item in cached_payload.get("notes", [])]
                    notes.sort(key=lambda n: n.modified_at, reverse=True)
                    stats = {
                        "read_mode": cached_payload.get("read_mode", "auto"),
                        "total": len(notes),
                        "added": 0,
                        "updated": 0,
                        "highlighted_notes": cached_payload.get("highlighted_notes", 0),
                        "total_highlights": cached_payload.get("total_highlights", 0),
                        "bold_notes": cached_payload.get("bold_notes", 0),
                        "total_bolds": cached_payload.get("total_bolds", 0),
                        "folders": cached_payload.get("folders", {}),
                        "synced_at": _parse_iso(synced_at_str).astimezone().strftime("%Y-%m-%d %H:%M"),
                        "from_cache": True,
                    }
                    return notes, stats

        requested_mode = (mode or NOTES_READ_MODE or "auto").strip().lower()
        cached_list = [] if force else load_cached_notes(cache_path)
        cached_map: dict[str, Note] = {n.id: n for n in cached_list}

        if requested_mode == "sqlite":
            actual_mode = "sqlite"
        elif requested_mode == "applescript":
            actual_mode = "applescript"
        else:
            actual_mode = "sqlite" if sqlite_accessible() else "applescript"

        if actual_mode == "sqlite":
            new_notes = _read_via_sqlite_snapshot()
            old_ids = set(cached_map.keys())
            added = sum(1 for n in new_notes if n.id not in old_ids)
            updated = sum(
                1
                for n in new_notes
                if n.id in cached_map and cached_map[n.id].modified_at != n.modified_at
            )
        else:
            new_notes, added, updated = _read_via_applescript(cached_map)

        folder_counts: dict[str, int] = {}
        highlighted_notes = 0
        total_highlights = 0
        bold_notes = 0
        total_bolds = 0
        for n in new_notes:
            folder_counts[n.folder] = folder_counts.get(n.folder, 0) + 1
            if n.highlights:
                highlighted_notes += 1
                total_highlights += len(n.highlights)
            if n.bolds:
                bold_notes += 1
                total_bolds += len(n.bolds)

        payload = {
            "synced_at": datetime.now(timezone.utc).isoformat(),
            "read_mode": actual_mode,
            "total": len(new_notes),
            "highlighted_notes": highlighted_notes,
            "total_highlights": total_highlights,
            "bold_notes": bold_notes,
            "total_bolds": total_bolds,
            "folders": folder_counts,
            "notes": [asdict(n) for n in new_notes],
        }
        _atomic_write_json(cache_path, payload)
        update_daily_activity(new_notes, path=activity_path)

        stats = {
            "read_mode": actual_mode,
            "total": len(new_notes),
            "added": added,
            "updated": updated,
            "highlighted_notes": highlighted_notes,
            "total_highlights": total_highlights,
            "bold_notes": bold_notes,
            "total_bolds": total_bolds,
            "folders": folder_counts,
            "synced_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "from_cache": False,
        }
        return new_notes, stats
