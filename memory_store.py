from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

from config import BOT_STATE_PATH, CHAT_HISTORY_PATH, DATA_DIR, MAX_CHAT_TURNS, USER_MEMORY_PATH

_memory_lock = threading.Lock()

_DEFAULT_USER_MEMORY = """# 我的个人认知与交互记忆（本地存储，随时可手动编辑）

## 交互偏好
- 回答根据我的真实提问自由展开，不要硬套固定模板。
- 结论先行、说人话、有独立判断，禁用 AI 公文套话。
- 高亮文字是我当时标出的重要锚点，但非高亮内容里同样有价值，请结合全局帮我发现趋势和被忽略的盲区。

## 长期关注主线与沉淀认知
- （在飞书里对我说「记住：xxx」即可随时把重要想法或偏好沉淀到这里）
"""


# ---------------------------------------------------------------------------
# Layer 1: Short-term multi-turn conversation memory (data/chat_history.json)
# ---------------------------------------------------------------------------

def _load_all_chats(path: Path = CHAT_HISTORY_PATH) -> dict[str, list[dict[str, str]]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_all_chats(data: dict[str, list[dict[str, str]]], path: Path = CHAT_HISTORY_PATH) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_recent_messages(
    chat_id: str,
    max_turns: int = MAX_CHAT_TURNS,
    path: Path = CHAT_HISTORY_PATH,
) -> list[dict[str, str]]:
    """Return recent [{'role': 'user'|'assistant', 'content': '...'}] messages for a chat."""
    with _memory_lock:
        all_chats = _load_all_chats(path)
        msgs = all_chats.get(chat_id, [])
        return msgs[-(max_turns * 2) :]


def append_chat_turn(
    chat_id: str,
    user_text: str,
    assistant_text: str,
    max_turns: int = MAX_CHAT_TURNS,
    path: Path = CHAT_HISTORY_PATH,
) -> None:
    with _memory_lock:
        all_chats = _load_all_chats(path)
        msgs = all_chats.get(chat_id, [])
        msgs.append({"role": "user", "content": user_text[:2000]})
        msgs.append({"role": "assistant", "content": assistant_text[:3000]})
        all_chats[chat_id] = msgs[-(max_turns * 2) :]
        _save_all_chats(all_chats, path)


def clear_chat_history(chat_id: str, path: Path = CHAT_HISTORY_PATH) -> None:
    with _memory_lock:
        all_chats = _load_all_chats(path)
        if chat_id in all_chats:
            del all_chats[chat_id]
            _save_all_chats(all_chats, path)


# ---------------------------------------------------------------------------
# Layer 2: Long-term user preference & cognitive memory (data/user_memory.md)
# ---------------------------------------------------------------------------

def ensure_user_memory(path: Path = USER_MEMORY_PATH) -> Path:
    with _memory_lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(_DEFAULT_USER_MEMORY, encoding="utf-8")
    return path


def load_user_memory(path: Path = USER_MEMORY_PATH) -> str:
    ensure_user_memory(path)
    with _memory_lock:
        try:
            return path.read_text(encoding="utf-8").strip()
        except Exception:
            return _DEFAULT_USER_MEMORY.strip()


def append_user_memory(item: str, path: Path = USER_MEMORY_PATH) -> str:
    """Append a dated bullet to local long-term user_memory.md."""
    cleaned = item.strip()
    if not cleaned:
        return ""
    ensure_user_memory(path)
    stamp = datetime.now().strftime("%Y-%m-%d")
    entry = f"- [{stamp}] {cleaned}"
    with _memory_lock:
        content = path.read_text(encoding="utf-8").rstrip()
        updated = f"{content}\n{entry}\n"
        path.write_text(updated, encoding="utf-8")
    return entry


# ---------------------------------------------------------------------------
# Lightweight Runtime State (bridges scheduled pushes & interactive card actions)
# ---------------------------------------------------------------------------

def load_bot_state(path: Path = BOT_STATE_PATH) -> dict[str, object]:
    with _memory_lock:
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def update_bot_state(updates: dict[str, object], path: Path = BOT_STATE_PATH) -> dict[str, object]:
    with _memory_lock:
        state: dict[str, object] = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state = loaded
            except Exception:
                state = {}
        state.update(updates)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        return state
