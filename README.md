# apple-notes-agent

**照旧用苹果备忘录随手记，把「周期性总结 + 主动回忆 + 按需查找」交给 AI Agent。**

不用迁移笔记、不用多下新 App、不用给云端笔记交年费——数据 100% 留在你自己的苹果备忘录里，挂在 Mac mini（或 Mac）上接入飞书专属机器人，随时随地在手机上对话使用（免费平替 flomo 每日回顾）。

---

## 核心能力

1. **主动回忆（每晚 21:00 推 1 条 · 优先捞高亮重点）**：
   - 自动从历史碎片里捞出你快遗忘的记录，**优先推送你用荧光高亮笔标过的重点句子**，附上原话与 AI 启发点评；随时在飞书发 `回忆` 再抽一条。
2. **周期性总结（每周日 21:30 自动推 + 随时按描述触发）**：
   - 手机飞书直接发「帮我回忆这一周」「总结最近 30 天」「总结工作留痕」，按你的自然语言范围自动归类复盘。
3. **按需精准查找（有据可查不瞎编）**：
   - 随时问大白话（如「我之前记过什么关于起号的想法？」），精准定位原备忘录，**必附原笔记标题、文件夹、日期与原文片段**。
4. **两种只读模式，选择权完全交给你**：

| 读取模式（`.env` 配置 `NOTES_READ_MODE`） | 适合人群 | 是否需要「完全磁盘访问权限」 | 特点 |
| :--- | :--- | :---: | :--- |
| **`sqlite`（高亮增强版 · 推荐）** | 习惯在苹果备忘录里用**不同颜色荧光笔标重点**的人 | 需要（一次性勾选） | 后台自动只读临时快照（用完即删、绝不碰原库），**0.2 秒极速读取 + 原样识别紫/粉/橙/薄荷绿/蓝 5 种高亮颜色**，让 AI 重点回忆 |
| **`applescript`（免权限极简版）** | 只需要读取纯文字、不想开磁盘权限的人 | 不需要 | 纯调用 macOS 官方 AppleScript 只读接口，开箱即用 |
| **`auto`（默认 · 智能切换）** | 通用 | 按需 | 检测到已开权限自动启用高亮识别，没开权限自动切 AppleScript |

> 🔒 **安全铁律**：无论哪种模式，全程 **100% 纯只读**，绝不修改或删除你的原备忘录，自动跳过「最近删除」和加密笔记。

---

## Mac mini / Mac 3 步快速部署（无需云服务器 / 公网 IP）

### 第 1 步：拉取仓库 & 安装轻量依赖（仅 3 个包）
```bash
git clone https://github.com/JessicaLiu996/apple-notes-agent.git
cd apple-notes-agent
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

### 第 2 步：填写 `.env` 并配好飞书专属机器人
编辑 `.env`，填入：
- `LLM_API_KEY`：你的 **DeepSeek API Key**（默认走 `https://api.deepseek.com` + `deepseek-chat`，也支持任意 OpenAI 兼容模型）
- `FEISHU_APP_ID` / `FEISHU_APP_SECRET` / `FEISHU_USER_OPEN_ID`
- `NOTES_READ_MODE`：按需选 `sqlite`（认高亮）、`applescript`（免权限）或 `auto`

飞书开发者后台一次性 3 步：
1. 新建企业自建应用 → 添加能力 **「机器人」**；
2. 权限管理开通：`im:message`、`im:message:send_as_bot`、`im:message.p2p_msg:readonly`；
3. 事件与回调 → 订阅方式选 **「使用长连接接收事件（WebSocket）」** → 添加事件 **`接收消息 im.message.receive_v1`** → 发布版本生效。

*(如果选择 `sqlite` 高亮增强版，额外在 Mac mini 的「系统设置 → 隐私与安全性 → 完全磁盘访问权限」中勾选终端或 Python 即可。)*

### 第 3 步：本地验证 & 一键挂起 7×24 常驻
```bash
# 1) 验证苹果备忘录纯只读同步
.venv/bin/python cli.py sync

# 2) 本地预览效果（无需等晚上 21:00）
.venv/bin/python cli.py recall
.venv/bin/python cli.py summary --days 7
.venv/bin/python cli.py ask "帮我回忆这一周记了什么"

# 3) 前台启动飞书机器人测试手机对话
.venv/bin/python feishu_bot.py

# 4) 验证无误后一键挂起开机常驻 + 每晚 21:00 回忆 + 每周日 21:30 总结
chmod +x install_launchd.sh && ./install_launchd.sh
```

---

## 日常飞书指令速查
- **`回忆`** → 立刻抽 1 条旧碎片（优先捞你标过亮色的重点）
- **`帮我回忆这一周` / `总结最近 30 天`** → 按你说的范围自动做周期总结
- **直接发问题**（如 `我之前记过什么好书？`）→ 精准检索备忘录并附原文出处
- **`文件夹` / `同步` / `帮助`** → 查看目录、强制刷新或看使用说明

---

## License

MIT
