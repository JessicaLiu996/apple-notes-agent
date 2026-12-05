from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
NOTES_CACHE_PATH = DATA_DIR / "notes_cache.json"
RECALL_HISTORY_PATH = DATA_DIR / "recall_history.json"
CHAT_HISTORY_PATH = DATA_DIR / "chat_history.json"
USER_MEMORY_PATH = DATA_DIR / "user_memory.md"

# LLM config (DeepSeek official API by default; compatible with any OpenAI-format API)
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip()

# Feishu Bot config (Long-connection WebSocket, no public IP required)
FEISHU_APP_ID = os.getenv("FEISHU_APP_ID", "").strip()
FEISHU_APP_SECRET = os.getenv("FEISHU_APP_SECRET", "").strip()
FEISHU_USER_OPEN_ID = os.getenv("FEISHU_USER_OPEN_ID", "").strip()


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


# Reading mode (user choice):
#   "sqlite"      -> Read-only temp snapshot of NoteStore.sqlite (0.2s, extracts iOS 18+/macOS 15+ highlight colors; needs Full Disk Access)
#   "applescript" -> macOS AppleScript/JXA (plain text only, no Full Disk Access needed)
#   "auto"        -> Use "sqlite" if Full Disk Access is granted, otherwise fall back to "applescript"
NOTES_READ_MODE = os.getenv("NOTES_READ_MODE", "auto").strip().lower()

# Apple Notes folder scope (leave INCLUDE empty to read all unlocked folders except excluded ones)
NOTES_INCLUDE_FOLDERS = _parse_csv(os.getenv("NOTES_INCLUDE_FOLDERS", ""))
NOTES_EXCLUDE_FOLDERS = _parse_csv(
    os.getenv("NOTES_EXCLUDE_FOLDERS", "Recently Deleted,最近删除")
)

# Proactive recall, summary & local memory defaults
RECALL_COUNT = int(os.getenv("RECALL_COUNT", "1"))
RECALL_MIN_AGE_DAYS = int(os.getenv("RECALL_MIN_AGE_DAYS", "3"))
WEEKLY_SUMMARY_DAYS = int(os.getenv("WEEKLY_SUMMARY_DAYS", "7"))
MAX_CHAT_TURNS = int(os.getenv("MAX_CHAT_TURNS", "10"))
