#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
mkdir -p "${LAUNCH_AGENTS_DIR}" "${PROJECT_DIR}/logs"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Error: virtualenv not found at ${PYTHON_BIN}."
  echo "Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

# 1. Always-on Feishu WebSocket bot (chat + interactive card callbacks)
cat > "${LAUNCH_AGENTS_DIR}/com.apple-notes-agent.bot.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.apple-notes-agent.bot</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PYTHON_BIN}</string>
    <string>${PROJECT_DIR}/feishu_bot.py</string>
  </array>
  <key>WorkingDirectory</key>
  <string>${PROJECT_DIR}</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>${PROJECT_DIR}/logs/bot.stdout.log</string>
  <key>StandardErrorPath</key>
  <string>${PROJECT_DIR}/logs/bot.stderr.log</string>
</dict>
</plist>
EOF

# 2. Nightly 21:00 spaced-repetition recall card push
cat > "${LAUNCH_AGENTS_DIR}/com.apple-notes-agent.recall.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.apple-notes-agent.recall</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PYTHON_BIN}</string>
    <string>${PROJECT_DIR}/scheduled_push.py</string>
    <string>--mode</string>
    <string>recall</string>
  </array>
  <key>WorkingDirectory</key>
  <string>${PROJECT_DIR}</string>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>21</integer>
    <key>Minute</key>
    <integer>0</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>${PROJECT_DIR}/logs/recall.stdout.log</string>
  <key>StandardErrorPath</key>
  <string>${PROJECT_DIR}/logs/recall.stderr.log</string>
</dict>
</plist>
EOF

# 3. Sunday 21:30 periodic summary + heatmap push
cat > "${LAUNCH_AGENTS_DIR}/com.apple-notes-agent.weekly.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.apple-notes-agent.weekly</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PYTHON_BIN}</string>
    <string>${PROJECT_DIR}/scheduled_push.py</string>
    <string>--mode</string>
    <string>summary</string>
    <string>--days</string>
    <string>7</string>
  </array>
  <key>WorkingDirectory</key>
  <string>${PROJECT_DIR}</string>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Weekday</key>
    <integer>0</integer>
    <key>Hour</key>
    <integer>21</integer>
    <key>Minute</key>
    <integer>30</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>${PROJECT_DIR}/logs/weekly.stdout.log</string>
  <key>StandardErrorPath</key>
  <string>${PROJECT_DIR}/logs/weekly.stderr.log</string>
</dict>
</plist>
EOF

# 4. Nightly 23:50 silent read-only snapshot for the daily word-count ledger (no LLM calls)
cat > "${LAUNCH_AGENTS_DIR}/com.apple-notes-agent.ledger.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.apple-notes-agent.ledger</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PYTHON_BIN}</string>
    <string>${PROJECT_DIR}/scheduled_push.py</string>
    <string>--mode</string>
    <string>ledger</string>
  </array>
  <key>WorkingDirectory</key>
  <string>${PROJECT_DIR}</string>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>23</integer>
    <key>Minute</key>
    <integer>50</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>${PROJECT_DIR}/logs/ledger.stdout.log</string>
  <key>StandardErrorPath</key>
  <string>${PROJECT_DIR}/logs/ledger.stderr.log</string>
</dict>
</plist>
EOF

for plist in \
  "${LAUNCH_AGENTS_DIR}/com.apple-notes-agent.bot.plist" \
  "${LAUNCH_AGENTS_DIR}/com.apple-notes-agent.recall.plist" \
  "${LAUNCH_AGENTS_DIR}/com.apple-notes-agent.weekly.plist" \
  "${LAUNCH_AGENTS_DIR}/com.apple-notes-agent.ledger.plist"; do
  launchctl unload "${plist}" 2>/dev/null || true
  launchctl load "${plist}"
done

echo "Loaded 4 macOS launchd agents:"
echo "  1) com.apple-notes-agent.bot    - 24/7 Feishu WebSocket bot & card callbacks"
echo "  2) com.apple-notes-agent.recall - Daily 21:00 spaced-repetition recall push"
echo "  3) com.apple-notes-agent.weekly - Sunday 21:30 weekly summary + heatmap push"
echo "  4) com.apple-notes-agent.ledger - Daily 23:50 silent word-count ledger snapshot"
