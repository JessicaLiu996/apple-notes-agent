# apple-notes-agent

**照旧用苹果备忘录随手记，把「自由认知对话 + 主动回忆 + 周期复盘 + 本地记忆沉淀」交给跑在你 Mac 上的 AI Agent。**

不用迁移笔记、不用多下新 App、不用给云端笔记交年费——数据与记忆 **100% 留在你自己的 Mac 本地**，接入飞书专属机器人即可在手机上随时 1 对 1 私聊（免费平替 flomo 每日回顾，且支持连续多轮追问）。

---

## 核心能力（v2 自由认知搭子版）

1. **真正自由的多轮认知对话（不套死模板）**：
   - 随你怎么问：统计高亮条数（`我有几条高亮笔记？`）、指定文件夹做趋势分析（`总结 2026 年文件夹最近一周重大事项并分析趋势`）、挖出被忽略的宝藏（`帮我从未高亮笔记里找找我忽略的好想法`），并支持像真人搭子一样**连续追问**。
2. **本地两层记忆（100% 存在你自己的 Mac / Mac mini）**：
   - **短期对话记忆**（`data/chat_history.json`）：自动记住最近 10 轮上下文，发 `新对话` 随时清空；
   - **长期认知与偏好记忆**（`data/user_memory.md`）：纯文本 Markdown，随时在飞书发 `记住：xxx` 沉淀你的长期主线与交互偏好，发 `看记忆` 随时查阅。
3. **主动回忆 & 周期总结（定时推送卡片）**：
   - **每晚 21:00**：自动推送 1 条历史碎片（**优先捞你亲手高亮标记过的重点**），收到卡片后可直接回复接着聊；
   - **每周日 21:30**：自动推送本周碎片复盘与趋势提醒。
4. **两种纯只读模式，选择权完全交给你**：

| 读取模式（`.env` 配置 `NOTES_READ_MODE`） | 适合人群 | 是否需要「完全磁盘访问权限」 | 特点 |
| :--- | :--- | :---: | :--- |
| **`sqlite`（高亮增强版 · 推荐）** | 习惯在苹果备忘录里用**不同颜色荧光笔标重点**的人 | 需要（一次性勾选） | 后台自动只读临时快照（用完即删、绝不碰原库），**0.2 秒极速读取 + 原样识别紫/粉/橙/薄荷绿/蓝 5 种高亮颜色** |
| **`applescript`（免权限极简版）** | 只需要读取纯文字、不想开磁盘权限的人 | 不需要 | 纯调用 macOS 官方 AppleScript 只读接口，开箱即用 |
| **`auto`（默认 · 智能切换）** | 通用 | 按需 | 开了磁盘权限自动启用高亮识别，没开自动回退 AppleScript |

> 🔒 **物理级隐私方案（双 Apple ID 推荐）**：如果 Mac mini 用小号、iPhone 用主号，只需在 iPhone 备忘录里把碎片文件夹设为 **「共享文件夹（仅查看）」** 分享给 Mac mini，既自动同步又物理防止改写，其他私人笔记完全隔离。

---

## Mac mini / Mac 3 步快速部署（无需云服务器 / 公网 IP）

### 第 1 步：拉取仓库 & 安装轻量依赖（仅 3 个包）
```bash
git -c http.version=HTTP/1.1 clone https://github.com/JessicaLiu996/apple-notes-agent.git
cd apple-notes-agent
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

### 第 2 步：填写 `.env` 并配好飞书专属机器人
编辑 `.env`，填入 **DeepSeek API Key**、`FEISHU_APP_ID` / `FEISHU_APP_SECRET` / `FEISHU_USER_OPEN_ID`，并选择 `NOTES_READ_MODE`（`sqlite` / `applescript` / `auto`）。

飞书开放平台（https://open.feishu.cn/app）一次性 4 步：
1. 创建企业自建应用 → 添加能力 **「机器人」**；
2. 权限管理开通：`im:message`、`im:message:send_as_bot`、`im:message.p2p_msg:readonly`；
3. 先在终端启动 `.venv/bin/python feishu_bot.py`，再到「事件与回调 → 事件配置」选 **「使用长连接接收事件」** 并添加 **`接收消息 im.message.receive_v1`**；
4. 版本管理与发布 → 创建版本并确认发布（手机飞书直接搜索机器人名字即可 1 对 1 私聊并置顶，无需建群）。

### 第 3 步：测试 & 一键挂起 7×24 常驻
```bash
# 本地验证同步与多轮对话
.venv/bin/python cli.py sync
.venv/bin/python cli.py chat

# 前台测试飞书机器人
.venv/bin/python feishu_bot.py

# 一键挂起 7x24 常驻 + 每晚 21:00 回忆 + 每周日 21:30 总结
chmod +x install_launchd.sh && ./install_launchd.sh
```

---

## 飞书日常指令速查
- **直接发任何自然问题** → 自由对话、统计高亮、指定文件夹趋势分析、挖未高亮盲区（支持连续追问）
- **`回忆`** → 立刻抽 1 条旧碎片卡片（优先高亮重点，可接着回复聊）
- **`周报`** → 生成最近 7 天周期总结卡片
- **`记住：xxx`** / **`看记忆`** → 沉淀或查看 Mac mini 本地长期记忆
- **`新对话`** → 清空短期聊天上下文，开启新话题
- **`同步`** / **`文件夹`** / **`帮助`** → 强制刷新、看全局高亮统计或说明

---

## License

MIT
