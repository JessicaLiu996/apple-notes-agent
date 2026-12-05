#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
mkdir -p "${LAUNCH_AGENTS_DIR}" "${PROJECT_DIR}/logs"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "❌ 未找到虚拟环境 ${PYTHON_BIN}，请先执行：python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

# 1. 常驻飞书长连接机器人（7x24 随时对话查备忘录）
cat > "${LAUNCH_AGENTS_DIR}/com.avery.apple-notes-agent.bot.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.avery.apple-notes-agent.bot</string>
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

# 2. 每天 21:00 主动推送回忆卡片（按 recall_config.json 动态策略 + 高亮/加粗优先 + 间隔回顾）
cat > "${LAUNCH_AGENTS_DIR}/com.avery.apple-notes-agent.recall.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.avery.apple-notes-agent.recall</string>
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

# 3. 每周日 21:30 主动推送「本周碎片总结」
cat > "${LAUNCH_AGENTS_DIR}/com.avery.apple-notes-agent.weekly.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.avery.apple-notes-agent.weekly</string>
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

# 4. 每晚 23:50 静默刷新每日新增字数账本（纯本地只读 0.2s，不调大模型，保证热力图每天精准）
cat > "${LAUNCH_AGENTS_DIR}/com.avery.apple-notes-agent.ledger.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.avery.apple-notes-agent.ledger</string>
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
  "${LAUNCH_AGENTS_DIR}/com.avery.apple-notes-agent.bot.plist" \
  "${LAUNCH_AGENTS_DIR}/com.avery.apple-notes-agent.recall.plist" \
  "${LAUNCH_AGENTS_DIR}/com.avery.apple-notes-agent.weekly.plist" \
  "${LAUNCH_AGENTS_DIR}/com.avery.apple-notes-agent.ledger.plist"; do
  launchctl unload "${plist}" 2>/dev/null || true
  launchctl load "${plist}"
done

echo "✅ 已挂起 4 个 macOS 后台任务："
echo "   1) 飞书长连接机器人（7x24 随时对话 + 卡片按钮回调）"
echo "   2) 每天 21:00 主动推送回忆卡片（高亮/加粗优先 + 间隔回顾）"
echo "   3) 每周日 21:30 本周碎片总结 + 热力图推送"
echo "   4) 每天 23:50 静默记录每日新增字数账本（保障热力图精准）"
