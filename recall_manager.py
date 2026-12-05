from __future__ import annotations

import json
import math
import random
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config import (
    DATA_DIR,
    RECALL_CONFIG_PATH,
    RECALL_COOLDOWN_DAYS,
    RECALL_COUNT,
    RECALL_HISTORY_PATH,
    RECALL_MIN_AGE_DAYS,
)
from notes_reader import Note
from semantic_index import NoteChunk, chunk_note

_recall_lock = threading.Lock()


@dataclass
class RecallConfig:
    folders: list[str] = field(default_factory=list)  # empty = all folders
    count: int = RECALL_COUNT
    min_age_days: int = RECALL_MIN_AGE_DAYS
    cooldown_days: int = RECALL_COOLDOWN_DAYS
    emphasis_only: bool = False  # True = only highlights or bolds
    expires_at: str | None = None  # YYYY-MM-DD local date; auto-reverts after expiry
    summary: str = ""

    def is_expired(self, today: date | None = None) -> bool:
        if not self.expires_at:
            return False
        ref = today or date.today()
        try:
            exp = date.fromisoformat(self.expires_at)
            return ref > exp
        except ValueError:
            return False


@dataclass
class RecallPick:
    note: Note
    chunk: NoteChunk
    age_days: int
    interval_label: str  # e.g. "约1周前" / "约1个月前" / "约半年前"
    emphasis_label: str  # e.g. "⭐高亮重点" / "🔖加粗重点" / "📝历史碎片"
    score: float


def _default_recall_config() -> RecallConfig:
    return RecallConfig(
        folders=[],
        count=max(1, min(RECALL_COUNT, 10)),
        min_age_days=max(0, RECALL_MIN_AGE_DAYS),
        cooldown_days=max(0, RECALL_COOLDOWN_DAYS),
        emphasis_only=False,
        expires_at=None,
        summary="",
    )


def _atomic_write_json(path: Path, data: Any) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Dynamic Recall Config Persistence (data/recall_config.json)
# ---------------------------------------------------------------------------

def load_recall_config(
    path: Path = RECALL_CONFIG_PATH,
    today: date | None = None,
) -> RecallConfig:
    with _recall_lock:
        if not path.exists():
            return _default_recall_config()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            cfg = RecallConfig(
                folders=[str(f).strip() for f in (raw.get("folders") or []) if str(f).strip()],
                count=max(1, min(int(raw.get("count", RECALL_COUNT)), 10)),
                min_age_days=max(0, int(raw.get("min_age_days", RECALL_MIN_AGE_DAYS))),
                cooldown_days=max(0, int(raw.get("cooldown_days", RECALL_COOLDOWN_DAYS))),
                emphasis_only=bool(raw.get("emphasis_only", False)),
                expires_at=raw.get("expires_at") or None,
                summary=str(raw.get("summary") or ""),
            )
            if cfg.is_expired(today=today):
                default_cfg = _default_recall_config()
                _atomic_write_json(path, asdict(default_cfg))
                return default_cfg
            return cfg
        except Exception:
            return _default_recall_config()


def save_recall_config(cfg: RecallConfig, path: Path = RECALL_CONFIG_PATH) -> RecallConfig:
    cfg.count = max(1, min(int(cfg.count), 10))
    cfg.min_age_days = max(0, int(cfg.min_age_days))
    cfg.cooldown_days = max(0, int(cfg.cooldown_days))
    with _recall_lock:
        _atomic_write_json(path, asdict(cfg))
    return cfg


def reset_recall_config(path: Path = RECALL_CONFIG_PATH) -> RecallConfig:
    return save_recall_config(_default_recall_config(), path=path)


def format_recall_config(cfg: RecallConfig) -> str:
    folder_str = "、".join(f"「{f}」" for f in cfg.folders) if cfg.folders else "全部文件夹"
    emphasis_str = "仅限高亮/加粗重点" if cfg.emphasis_only else "高亮/加粗优先，兼顾普通笔记"
    exp_str = f"（有效期至 {cfg.expires_at}，到期自动恢复默认）" if cfg.expires_at else "（长期生效）"
    lines = [
        f"- **回顾范围**：{folder_str}",
        f"- **每次抽取**：{cfg.count} 条",
        f"- **防重冷却期**：{cfg.cooldown_days} 天内不重复抽同一条",
        f"- **最低沉淀天数**：记下满 {cfg.min_age_days} 天进入回忆池",
        f"- **重点策略**：{emphasis_str}",
        f"- **生效周期**：{exp_str}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Natural-Language Recall Config Intent Detection & Rule Application
# ---------------------------------------------------------------------------

_RECALL_WORDS_RE = re.compile(r"(回忆|回顾)")
_CONFIG_ACTION_RE = re.compile(
    r"(只看|只抽|改为|改成|设为|设置|调整|每次|几条|条/天|恢复默认|重置|冷却|生效|仅看|换成)"
)


def looks_like_recall_config_request(text: str) -> bool:
    """Fast local gate so normal chat questions do not trigger config-update parsing."""
    t = text.strip()
    if len(t) > 120:
        return False
    return bool(_RECALL_WORDS_RE.search(t) and _CONFIG_ACTION_RE.search(t))


def apply_recall_config_patch(
    patch: dict[str, Any],
    available_folders: list[str],
    path: Path = RECALL_CONFIG_PATH,
    today: date | None = None,
) -> RecallConfig:
    """Apply a structured config patch (from LLM parser or CLI) safely onto recall_config.json."""
    if patch.get("reset"):
        return reset_recall_config(path=path)

    cfg = load_recall_config(path=path, today=today)

    if "folders" in patch and patch["folders"] is not None:
        raw_folders = patch["folders"]
        if isinstance(raw_folders, str):
            raw_folders = [raw_folders]
        if isinstance(raw_folders, list):
            if len(raw_folders) == 0:
                cfg.folders = []
            else:
                matched: list[str] = []
                for hint in raw_folders:
                    h = str(hint).strip()
                    if not h:
                        continue
                    if h in ("全部", "所有", "all", "*"):
                        matched = []
                        break
                    # Fuzzy match against real Apple Notes folders
                    found = next((f for f in available_folders if f.lower() == h.lower()), None)
                    if not found:
                        found = next((f for f in available_folders if h.lower() in f.lower()), None)
                    matched.append(found or h)
                cfg.folders = list(dict.fromkeys(matched))

    if isinstance(patch.get("count"), int) and patch["count"] > 0:
        cfg.count = max(1, min(patch["count"], 10))

    if isinstance(patch.get("cooldown_days"), int) and patch["cooldown_days"] >= 0:
        cfg.cooldown_days = min(patch["cooldown_days"], 180)

    if isinstance(patch.get("min_age_days"), int) and patch["min_age_days"] >= 0:
        cfg.min_age_days = min(patch["min_age_days"], 365)

    if isinstance(patch.get("emphasis_only"), bool):
        cfg.emphasis_only = patch["emphasis_only"]

    if "duration_days" in patch and isinstance(patch["duration_days"], int) and patch["duration_days"] > 0:
        ref = today or date.today()
        cfg.expires_at = (ref + timedelta(days=patch["duration_days"])).isoformat()
    elif "expires_at" in patch:
        cfg.expires_at = patch["expires_at"] or None

    if patch.get("summary"):
        cfg.summary = str(patch["summary"]).strip()

    return save_recall_config(cfg, path=path)


# ---------------------------------------------------------------------------
# Recall History & Spaced-Repetition Weighted Picker
# ---------------------------------------------------------------------------

def load_recall_history(path: Path = RECALL_HISTORY_PATH) -> dict[str, str]:
    with _recall_lock:
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def save_recall_history(history: dict[str, str], path: Path = RECALL_HISTORY_PATH) -> None:
    with _recall_lock:
        _atomic_write_json(path, history)


def _parse_iso_utc(val: str) -> datetime | None:
    if not val:
        return None
    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _spaced_interval_score(age_days: int) -> tuple[float, str]:
    """
    Give bonus score when a note lands near classic spaced-repetition windows:
    7d / 30d / 90d / 180d / 365d.
    """
    windows = [
        (335, 395, 5.0, "约 1 年前"),
        (150, 210, 4.5, "约半年前"),
        (75, 105, 4.0, "约 3 个月前"),
        (23, 38, 3.5, "约 1 个月前"),
        (5, 9, 3.0, "约 1 周前"),
    ]
    for lo, hi, bonus, label in windows:
        if lo <= age_days <= hi:
            return bonus, label

    if age_days <= 1:
        return 0.2, "近期记录"
    if age_days < 30:
        return min(age_days / 15.0, 1.8), f"{age_days} 天前"
    months = max(1, round(age_days / 30))
    return min(1.5 + age_days / 120.0, 2.8), f"约 {months} 个月前"


def _folder_matches(note_folder: str, target_folders: list[str]) -> bool:
    if not target_folders:
        return True
    nf = note_folder.strip().lower()
    return any(tf.strip().lower() in nf or nf in tf.strip().lower() for tf in target_folders)


def pick_recall_candidates(
    notes: list[Note],
    count: int | None = None,
    folder_override: str | None = None,
    exclude_note_ids: set[str] | None = None,
    config_path: Path = RECALL_CONFIG_PATH,
    history_path: Path = RECALL_HISTORY_PATH,
    now_utc: datetime | None = None,
    record_history: bool = True,
) -> tuple[list[RecallPick], RecallConfig]:
    """
    Smart recall selector:
      1. Applies dynamic recall_config.json (folders, count, min_age_days, cooldown_days, emphasis_only).
      2. Slices notes into semantic chunks (so long living notes surface one crisp fragment at a time).
      3. Enforces cooldown to avoid repeating recent recalls.
      4. Prioritizes highlights > bolds > normal, boosted by spaced-repetition intervals (7d/30d/90d/180d/1y).
      5. Samples with weighted randomness while guaranteeing distinct notes in one batch.
    """
    now = now_utc or datetime.now(timezone.utc)
    cfg = load_recall_config(path=config_path, today=now.astimezone().date())
    target_count = max(1, min(count if count is not None else cfg.count, 10))
    target_folders = [folder_override] if folder_override else cfg.folders
    excluded = set(exclude_note_ids or set())

    pool = [
        n
        for n in notes
        if len(n.body.strip()) >= 15 and _folder_matches(n.folder, target_folders)
    ]
    if excluded:
        non_excluded = [n for n in pool if n.id not in excluded]
        if non_excluded:
            pool = non_excluded

    if cfg.emphasis_only:
        emph_pool = [n for n in pool if n.has_emphasis]
        if emph_pool:
            pool = emph_pool

    if not pool:
        return [], cfg

    # Respect min_age_days when enough older notes exist
    if cfg.min_age_days > 0:
        age_cutoff = now - timedelta(days=cfg.min_age_days)
        older = [n for n in pool if n.created_dt() <= age_cutoff or n.modified_dt() <= age_cutoff]
        if len(older) >= target_count:
            pool = older

    history = load_recall_history(path=history_path)
    cooldown_cutoff = now - timedelta(days=cfg.cooldown_days)

    def _is_in_cooldown(key_ids: list[str]) -> bool:
        if cfg.cooldown_days <= 0:
            return False
        for k in key_ids:
            last_str = history.get(k)
            if last_str:
                last_dt = _parse_iso_utc(last_str)
                if last_dt and last_dt >= cooldown_cutoff:
                    return True
        return False

    # Build chunk candidates with spaced-repetition + emphasis scoring
    candidates: list[RecallPick] = []
    cooldown_fallback: list[RecallPick] = []

    for n in pool:
        chunks = chunk_note(n)
        if not chunks:
            continue

        # Evaluate age from created_dt & modified_dt; prefer whichever hits a golden interval
        c_age = max(0, (now - n.created_dt()).days) if n.created_dt().year > 1970 else 0
        m_age = max(0, (now - n.modified_dt()).days) if n.modified_dt().year > 1970 else c_age
        c_bonus, c_label = _spaced_interval_score(c_age)
        m_bonus, m_label = _spaced_interval_score(m_age)
        if c_bonus >= m_bonus:
            age_days, interval_bonus, interval_label = c_age, c_bonus, c_label
        else:
            age_days, interval_bonus, interval_label = m_age, m_bonus, m_label

        # Pick the best chunk(s) inside this note
        best_chunk_pick: RecallPick | None = None
        for ch in chunks:
            if len(ch.text.strip()) < 12:
                continue
            score = 1.0 + interval_bonus
            if ch.has_highlight:
                score += 5.5
                emph_label = "⭐高亮重点"
            elif ch.has_bold:
                score += 3.5
                emph_label = "🔖加粗重点"
            elif n.has_highlights:
                score += 1.2
                emph_label = "⭐含高亮笔记"
            elif n.has_bolds:
                score += 0.8
                emph_label = "🔖含加粗笔记"
            else:
                emph_label = "📝历史碎片"

            # Never-recalled items get a freshness boost
            if ch.chunk_id not in history and n.id not in history:
                score += 1.5

            pick = RecallPick(
                note=n,
                chunk=ch,
                age_days=age_days,
                interval_label=interval_label,
                emphasis_label=emph_label,
                score=round(score, 3),
            )
            if best_chunk_pick is None or pick.score > best_chunk_pick.score:
                best_chunk_pick = pick

        if best_chunk_pick is None:
            continue

        if _is_in_cooldown([best_chunk_pick.chunk.chunk_id, n.id]):
            cooldown_fallback.append(best_chunk_pick)
        else:
            candidates.append(best_chunk_pick)

    # Relax cooldown only if fresh pool doesn't have enough distinct notes
    if len(candidates) < target_count and cooldown_fallback:
        cooldown_fallback.sort(
            key=lambda p: (history.get(p.note.id, ""), -p.score)
        )
        candidates.extend(cooldown_fallback)

    if not candidates:
        return [], cfg

    # Weighted random sample without replacement from top-scoring window
    candidates.sort(key=lambda p: p.score, reverse=True)
    window = candidates[: max(target_count * 5, 12)]
    picked: list[RecallPick] = []
    remaining = list(window)

    while remaining and len(picked) < target_count:
        weights = [math.exp(min(p.score, 15.0) / 3.2) for p in remaining]
        chosen = random.choices(remaining, weights=weights, k=1)[0]
        picked.append(chosen)
        remaining = [p for p in remaining if p.note.id != chosen.note.id]

    if record_history and picked:
        now_iso = now.isoformat()
        for p in picked:
            history[p.note.id] = now_iso
            history[p.chunk.chunk_id] = now_iso
        save_recall_history(history, path=history_path)

    return picked, cfg
