# apple-notes-agent

**Local AI Agent · Apple Notes Companion**

A strictly read-only macOS agent that connects your iCloud-synced Apple Notes to a private Feishu (Lark) bot for semantic related-note discovery, spaced-repetition recall cards, daily word-count heatmaps, and multi-turn Q&A—with zero cloud database and no public server required.

---

## Sample Output

Generated directly by `stats_visualizer.py` from a synthetic 365-day activity ledger fixture (illustrative example; no personal notes included):

![Sample annual activity heatmap and monthly word-count trend](assets/sample-heatmap.png)

Reproduce locally or verify all core components with the bundled offline unit test suite:

```bash
.venv/bin/python tests/test_core.py
```

Expected output:

```text
test_daily_activity_ledger_tracks_repeated_edits_to_same_note ... ok
test_feishu_interactive_card_json_and_callback_response ... ok
test_heatmap_charts_render_clean_pngs ... ok
test_protobuf_decodes_highlights_and_bolds_without_false_merging ... ok
test_recall_manager_spaced_repetition_cooldown_and_dynamic_config ... ok
test_semantic_index_chunking_and_bm25_related_notes ... ok

Ran 6 tests in 0.4s — OK
```

---

## What It Does

Keep capturing thoughts directly in Apple Notes without migrating to a separate app. Running on an always-on Mac (such as a Mac mini), `apple-notes-agent` stays **strictly read-only** against Apple Notes and adds four workflows inside a 1-on-1 Feishu DM:

1. **Cross-Time Related Notes (`semantic_index.py`)**
   - Splits long living notes into paragraph-level chunks and builds an incremental local vector index (`data/vector_index.json`).
   - Supports any OpenAI-compatible embedding endpoint (e.g., SiliconFlow `BAAI/bge-m3`) and automatically falls back to local BM25 similarity when `EMBEDDING_API_KEY` is unset.
2. **Spaced-Repetition Recall & Interactive Feishu Cards (`recall_manager.py`, `feishu_bot.py`)**
   - Combines a cooldown filter (default 14 days), spaced-repetition windows (7d / 30d / 90d / 180d / 365d), and emphasis weighting (**highlights > bolds > plain text**).
   - Supports conversational rule overrides saved to `data/recall_config.json` (for example, narrowing recall to one folder and 5 items for the week, with automatic expiry).
   - Sends Feishu Interactive Cards with WebSocket action buttons (`✨ 看相关笔记`, `🎲 换一批`, `📌 记住这条`) using instant toast replies plus background async workers to avoid Feishu's 3-second callback timeout.
3. **Minimalist Activity Heatmaps & Daily Word-Count Ledger (`notes_reader.py`, `stats_visualizer.py`)**
   - Maintains a line-diff incremental ledger (`data/daily_activity.json`) so repeatedly appending to the same long note across multiple days still records accurate daily added words.
   - Renders clean PNG heatmaps (monthly calendar, quarterly 90-day grid, or annual 365-day grid + monthly trend bars) on demand and attaches a heatmap to the weekly summary.
4. **Free-Form Multi-Turn Chat & Two-Layer Local Memory (`agent.py`, `memory_store.py`)**
   - Short-term conversation turns live in `data/chat_history.json`; explicit long-term preferences and insights are appended to `data/user_memory.md`.

### Read-Only Apple Notes Modes

Configure `NOTES_READ_MODE` in `.env`:

| Mode | Full Disk Access | Capabilities |
| :--- | :---: | :--- |
| `sqlite` | Required once | Copies `NoteStore.sqlite` (+ `-wal`/`-shm`) to a temporary directory, decodes plaintext + iOS 18/macOS 15 highlight colors + bold runs via pure-Python protobuf parsing, then deletes the temp copy immediately. Never locks or modifies the live DB. |
| `applescript` | Not required | Reads unlocked notes via macOS JXA/AppleScript (`osascript`), plaintext only. |
| `auto` (default) | Optional | Uses `sqlite` if accessible, otherwise falls back to `applescript`. |

---

## Quick Start

### Prerequisites

- macOS with Apple Notes signed into iCloud (stays synced in the background)
- Python 3.9+
- An OpenAI-compatible LLM API key (defaults to DeepSeek `deepseek-chat`)
- A Feishu / Lark custom app with Bot capability enabled

### 1. Install and Configure

```bash
git clone https://github.com/JessicaLiu996/apple-notes-agent.git
cd apple-notes-agent
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with your `LLM_API_KEY`, `FEISHU_APP_ID`, `FEISHU_APP_SECRET`, and `FEISHU_USER_OPEN_ID` (optional: add `EMBEDDING_API_KEY` for vector embeddings).

### 2. Configure the Feishu Bot (No Public Server Needed)

In the [Feishu Open Platform](https://open.feishu.cn/app):

1. Create a custom app and enable the **Bot** capability.
2. Under **Permissions**, grant:
   - `im:message`
   - `im:message:send_as_bot`
   - `im:message.p2p_msg:readonly`
   - `im:resource` (required to upload and embed PNG heatmaps in cards)
3. Start the bot locally once (`.venv/bin/python feishu_bot.py`) so Feishu detects the active WebSocket connection, then under **Events & Callbacks**:
   - **Event Subscription**: choose **Long Connection (WebSocket)** and add `im.message.receive_v1`.
   - **Callback Subscription**: choose **Long Connection (WebSocket)** and add `card.action.trigger`.
4. Publish an app version, then DM the bot directly in Feishu.

### 3. Verify Locally and Install Background Services

```bash
# Run offline unit tests
.venv/bin/python tests/test_core.py

# Run a read-only sync and preview locally in the terminal
.venv/bin/python cli.py sync --force
.venv/bin/python cli.py stats --period year
.venv/bin/python cli.py chat

# Install 4 macOS launchd agents (24/7 bot, 21:00 recall, Sun 21:30 summary, 23:50 ledger snapshot)
chmod +x install_launchd.sh && ./install_launchd.sh
```

---

## Daily Feishu Commands

> Note: System prompts and built-in chat triggers are currently written for Chinese note-taking workflows (the codebase, CLI, and documentation are in English).

- **Natural questions**: Ask anything about your notes, folders, trends, or unmarked blindspots with multi-turn follow-up.
- **`回忆`**: Trigger a spaced-repetition recall card with interactive buttons (`✨ 看相关笔记` / `🎲 换一批` / `📌 记住这条`).
- **Dynamic recall rules**: e.g. `这周回忆只看【读书】文件夹，每次 5 条`, `看回忆设置`, `回忆恢复默认`.
- **`看热力图` / `看本月统计` / `看季度热力图`**: Render and send an activity heatmap + monthly trend chart.
- **`相关笔记：<topic>`**: Surface semantically related notes across time.
- **`周报`**: Generate a 7-day periodic review with an embedded heatmap.
- **`记住：<note>` / `看记忆` / `新对话` / `同步` / `文件夹` / `帮助`**

---

## Requirements and Limitations

- **macOS only**: Apple provides no public iCloud Notes REST API, so the agent reads locally synced notes on your Mac. Notes that exist only on iPhone and have not synced to the Mac are not visible.
- **Locked notes**: Password-protected Apple Notes are intentionally skipped and cannot be read.
- **Historical heatmap dates**: Daily incremental word counts are exact starting from the day `data/daily_activity.json` is initialized. Older notes prior to initialization are backfilled once using their `modified_at` date.
- **Local vs. remote processing**: All note caches, vector indexes, activity ledgers, and memory files stay in your local `data/` directory. Relevant note excerpts are sent to your configured LLM (and optional Embedding) API only when generating answers, summaries, or vectors.

---

## License

[MIT](LICENSE)
