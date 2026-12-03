from __future__ import annotations

import gzip
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import (
    DATA_DIR,
    NOTES_CACHE_PATH,
    NOTES_EXCLUDE_FOLDERS,
    NOTES_INCLUDE_FOLDERS,
    NOTES_READ_MODE,
)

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


@dataclass
class Note:
    id: str
    title: str
    folder: str
    created_at: str  # ISO-8601 UTC string
    modified_at: str  # ISO-8601 UTC string
    body: str  # Clean plaintext
    highlights: list[dict[str, str]] = field(default_factory=list)  # [{"color": "粉色", "text": "..."}]

    @property
    def created_date(self) -> str:
        return _iso_to_local_date(self.created_at)

    @property
    def modified_date(self) -> str:
        return _iso_to_local_date(self.modified_at)

    @property
    def has_highlights(self) -> bool:
        return bool(self.highlights)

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


def decode_notestore_zdata(zdata: bytes) -> tuple[str, list[dict[str, str]]]:
    """
    Decode gzipped NoteStoreProto ZDATA into (plaintext, highlights).
    Accurately slices AttributeRun.length using UTF-16 code units (matches Apple NSString/Emoji).
    """
    if not zdata:
        return "", []
    raw = gzip.decompress(zdata) if zdata[:2] == b"\x1f\x8b" else zdata

    # NoteStoreProto.document (field 2) -> Document.note (field 3)
    doc_bytes = None
    for fnum, wtype, val in _parse_proto_fields(raw):
        if fnum == 2 and wtype == 2:
            doc_bytes = val
            break
    if not doc_bytes:
        return "", []

    note_bytes = None
    for fnum, wtype, val in _parse_proto_fields(doc_bytes):
        if fnum == 3 and wtype == 2:
            note_bytes = val
            break
    if not note_bytes:
        return "", []

    note_text = ""
    runs_raw: list[bytes] = []
    for fnum, wtype, val in _parse_proto_fields(note_bytes):
        if fnum == 2 and wtype == 2:
            note_text = val.decode("utf-8", errors="replace")
        elif fnum == 5 and wtype == 2:
            runs_raw.append(val)

    if not note_text:
        return "", []

    # Apple AttributeRun.length counts UTF-16 code units (2 bytes each in utf-16-le)
    utf16_bytes = note_text.encode("utf-16-le")
    total_units = len(utf16_bytes) // 2
    cursor = 0
    raw_highlights: list[tuple[str, str]] = []

    for run_b in runs_raw:
        run_len = 0
        emphasis_style = 0
        custom_color: str | None = None
        for fnum, wtype, val in _parse_proto_fields(run_b):
            if fnum == 1 and wtype == 0:
                run_len = int(val)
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

            if color_label:
                segment = utf16_bytes[cursor * 2 : end * 2].decode("utf-16-le", errors="replace")
                # Remove Apple attachment object replacement char U+FFFC
                segment = segment.replace("\ufffc", "")
                if segment.strip():
                    raw_highlights.append((color_label, segment))
        cursor = end

    # Merge contiguous highlight runs of the same color so sentences stay intact
    merged: list[dict[str, str]] = []
    for color, seg in raw_highlights:
        cleaned = seg.strip()
        if not cleaned:
            continue
        if merged and merged[-1]["color"] == color and not seg.startswith("\n"):
            merged[-1]["text"] += seg
        else:
            merged.append({"color": color, "text": cleaned})

    for item in merged:
        item["text"] = item["text"].strip()

    clean_body = note_text.replace("\ufffc", "").strip()
    return clean_body, [m for m in merged if m["text"]]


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
        body_text, highlights = decode_notestore_zdata(zdata)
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
            )
        )

    new_notes.sort(key=lambda n: n.modified_at, reverse=True)
    return new_notes, added, updated


# ---------------------------------------------------------------------------
# Unified Sync Entry Point (Respects User's NOTES_READ_MODE Choice)
# ---------------------------------------------------------------------------

def load_cached_notes(cache_path: Path = NOTES_CACHE_PATH) -> list[Note]:
    if not cache_path.exists():
        return []
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        notes = [Note(**item) for item in data.get("notes", [])]
        notes.sort(key=lambda n: n.modified_at, reverse=True)
        return notes
    except Exception:
        return []


def sync_notes(
    force: bool = False,
    mode: str | None = None,
    cache_path: Path = NOTES_CACHE_PATH,
) -> tuple[list[Note], dict[str, Any]]:
    """
    Read-only sync from Apple Notes into local cache.
    mode:
      - 'sqlite': temp snapshot of NoteStore.sqlite (fast + extracts highlight colors)
      - 'applescript': JXA read-only (no Full Disk Access needed, plain text only)
      - 'auto': sqlite if accessible, else applescript
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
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
    for n in new_notes:
        folder_counts[n.folder] = folder_counts.get(n.folder, 0) + 1
        if n.highlights:
            highlighted_notes += 1
            total_highlights += len(n.highlights)

    payload = {
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "read_mode": actual_mode,
        "total": len(new_notes),
        "highlighted_notes": highlighted_notes,
        "total_highlights": total_highlights,
        "folders": folder_counts,
        "notes": [asdict(n) for n in new_notes],
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    stats = {
        "read_mode": actual_mode,
        "total": len(new_notes),
        "added": added,
        "updated": updated,
        "highlighted_notes": highlighted_notes,
        "total_highlights": total_highlights,
        "folders": folder_counts,
        "synced_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    return new_notes, stats
