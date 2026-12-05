from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from openai import OpenAI

from config import (
    DATA_DIR,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    RECALL_COUNT,
    RECALL_HISTORY_PATH,
    RECALL_MIN_AGE_DAYS,
    WEEKLY_SUMMARY_DAYS,
)
from memory_store import (
    append_chat_turn,
    append_user_memory,
    clear_chat_history,
    get_recent_messages,
    load_user_memory,
)
from notes_reader import Note, sync_notes

_llm_client: OpenAI | None = None


@dataclass
class AgentReply:
    mode: str  # "chat" (natural Feishu text) or "card" (Feishu interactive card)
    title: str
    body: str
    color: str = "blue"


def _get_llm() -> OpenAI:
    global _llm_client
    if not LLM_API_KEY:
        raise RuntimeError("请先在 .env 中填写 LLM_API_KEY（如 DeepSeek API Key）。")
    if _llm_client is None:
        _llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    return _llm_client


def _chat_messages(messages: list[dict[str, str]], temperature: float = 0.4) -> str:
    resp = _get_llm().chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()


def _chat(system_prompt: str, user_prompt: str, temperature: float = 0.4) -> str:
    return _chat_messages(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# Recall History (prevents repeating the same note every night)
# ---------------------------------------------------------------------------

def _load_recall_history() -> dict[str, str]:
    if not RECALL_HISTORY_PATH.exists():
        return {}
    try:
        return json.loads(RECALL_HISTORY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_recall_history(history: dict[str, str]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RECALL_HISTORY_PATH.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Ground-Truth Global Stats & Smart Local Retrieval
# ---------------------------------------------------------------------------

def build_global_stats(notes: list[Note], read_mode: str = "auto") -> str:
    """Accurate ground-truth inventory so the LLM never guesses counts or folder metadata."""
    total = len(notes)
    hl_notes = [n for n in notes if n.has_highlights]
    total_hl_segments = sum(len(n.highlights) for n in hl_notes)

    color_counts: dict[str, int] = {}
    folder_stats: dict[str, dict[str, Any]] = {}
    now_utc = datetime.now(timezone.utc)
    recent_7d = 0
    recent_30d = 0

    for n in notes:
        mod_dt = n.modified_dt()
        if mod_dt >= now_utc - timedelta(days=7):
            recent_7d += 1
        if mod_dt >= now_utc - timedelta(days=30):
            recent_30d += 1

        finfo = folder_stats.setdefault(
            n.folder, {"total": 0, "hl_notes": 0, "hl_segments": 0, "latest": ""}
        )
        finfo["total"] += 1
        if n.has_highlights:
            finfo["hl_notes"] += 1
            finfo["hl_segments"] += len(n.highlights)
            for h in n.highlights:
                c = h.get("color", "高亮")
                color_counts[c] = color_counts.get(c, 0) + 1
        if n.modified_date > finfo["latest"] and n.modified_date != "未知日期":
            finfo["latest"] = n.modified_date

    lines = [
        f"- 当前本地备忘录总计：{total} 条（读取模式：{read_mode}）",
        f"- 含高亮标记的笔记数：{len(hl_notes)} 条（共 {total_hl_segments} 处高亮片段）",
        f"- 近 7 天更新：{recent_7d} 条｜近 30 天更新：{recent_30d} 条",
    ]
    if color_counts:
        color_str = "、".join(f"{c} {cnt}处" for c, cnt in sorted(color_counts.items(), key=lambda x: -x[1]))
        lines.append(f"- 各高亮颜色分布：{color_str}")

    lines.append("- 各文件夹明细（名称｜总数｜含高亮笔记数｜最新更新）：")
    for fname, info in sorted(folder_stats.items(), key=lambda x: -x[1]["total"]):
        lines.append(
            f"  * {fname}：{info['total']} 条（高亮笔记 {info['hl_notes']} 条 / {info['hl_segments']} 处，最新 {info['latest'] or '未知'}）"
        )
    return "\n".join(lines)


def _tokenize(text: str) -> set[str]:
    text = text.lower()
    tokens: set[str] = set()
    for w in re.findall(r"[a-z0-9_+#.-]{2,}", text):
        tokens.add(w)
    for chunk in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(chunk) == 1:
            tokens.add(chunk)
        else:
            for i in range(len(chunk) - 1):
                tokens.add(chunk[i : i + 2])
            if len(chunk) <= 6:
                tokens.add(chunk)
    return tokens


def _filter_notes(
    notes: list[Note],
    days: int | None = None,
    folder_hint: str | None = None,
    focus: str = "all",
) -> list[Note]:
    result = notes
    if folder_hint:
        hint_lower = folder_hint.lower().strip()
        matched = [n for n in result if hint_lower in n.folder.lower()]
        if matched:
            result = matched
    if days is not None and days > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        result = [
            n for n in result if n.modified_dt() >= cutoff or n.created_dt() >= cutoff
        ]
    if focus == "highlighted_only":
        hl = [n for n in result if n.has_highlights]
        if hl:
            result = hl
    elif focus == "unhighlighted_blindspots":
        unhl = [n for n in result if not n.has_highlights and len(n.body.strip()) >= 20]
        if unhl:
            result = unhl
    return result


def select_notes_for_query(
    notes: list[Note],
    query: str,
    folder_hint: str | None = None,
    days: int | None = None,
    focus: str = "all",
    keywords: list[str] | None = None,
    max_notes: int = 16,
) -> list[Note]:
    """
    Flexible retrieval supporting:
      - Holistic folder / timeframe trend analysis (keywords empty -> takes latest notes in scope)
      - Keyword / semantic search (scores title, highlights, folder, body)
      - Highlighted-only or unhighlighted-blindspot exploration
    """
    pool = _filter_notes(notes, days=days, folder_hint=folder_hint, focus=focus)
    if not pool:
        return []

    kw_list = [k.strip().lower() for k in (keywords or []) if k.strip()]

    # Holistic overview / folder summary / trend analysis: take full pool (sorted by recency)
    if not kw_list or len(pool) <= max_notes:
        return pool[:max_notes]

    q_tokens = _tokenize(query)
    for kw in kw_list:
        q_tokens |= _tokenize(kw)

    scored: list[tuple[float, Note]] = []
    for n in pool:
        title_l = n.title.lower()
        body_l = n.body.lower()
        folder_l = n.folder.lower()
        hl_text = " ".join(h.get("text", "") for h in n.highlights).lower()
        score = 0.0

        for kw in kw_list:
            if kw in title_l:
                score += 12.0
            if kw in hl_text:
                score += 9.0
            if kw in folder_l:
                score += 6.0
            hits = body_l.count(kw)
            if hits:
                score += min(hits, 5) * 4.0

        note_tokens = _tokenize(f"{n.title} {n.body[:2500]}")
        score += len(q_tokens & note_tokens) * 1.2

        if score > 0:
            if n.has_highlights and focus != "unhighlighted_blindspots":
                score += 1.0
            scored.append((score, n))

    scored.sort(key=lambda x: (x[0], x[1].modified_at), reverse=True)
    top = [n for _, n in scored[:max_notes]]
    # If keyword search missed but user constrained a folder or timeframe, fall back to recent notes in that scope
    if not top and (folder_hint or days):
        return pool[:max_notes]
    return top


def _format_notes_context(
    notes: list[Note],
    max_chars_per_note: int = 1500,
    max_total_chars: int = 24000,
) -> str:
    blocks: list[str] = []
    used = 0
    for idx, n in enumerate(notes, 1):
        body_snippet = n.body.strip()
        if len(body_snippet) > max_chars_per_note:
            body_snippet = body_snippet[:max_chars_per_note] + "……（后文省略）"

        hl_section = ""
        if n.highlights:
            hl_lines = [f"  - [高亮·{h['color']}] {h['text']}" for h in n.highlights[:12]]
            hl_section = "- ⭐ 用户高亮标记：\n" + "\n".join(hl_lines) + "\n"

        block = (
            f"### [{idx}] 《{n.title}》\n"
            f"- 文件夹：{n.folder} | 创建：{n.created_date} | 更新：{n.modified_date}\n"
            f"{hl_section}"
            f"- 完整原文：\n{body_snippet}\n"
        )
        if used + len(block) > max_total_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n".join(blocks)


def _plan_retrieval(
    user_text: str,
    folders: list[str],
    recent_messages: list[dict[str, str]],
) -> dict[str, Any]:
    """Use DeepSeek to decide which notes/folders/timeframe to load for a free-form user question."""
    recent_ctx = ""
    if recent_messages:
        pairs = [f"{m['role']}: {m['content'][:220]}" for m in recent_messages[-4:]]
        recent_ctx = "最近对话上下文：\n" + "\n".join(pairs) + "\n\n"

    sys_prompt = (
        "你是个人苹果备忘录 Agent 的检索规划器。根据用户最新提问和已有文件夹列表，返回严格 JSON（不要输出其他文字）：\n"
        "{\n"
        "  \"need_notes\": true 或 false（纯统计如「我有几条高亮笔记」或纯延续上轮闲聊可为 false；只要需要读具体笔记内容就为 true）,\n"
        "  \"folder_hint\": 字符串或 null（如果用户提到某个文件夹如「2026年」「碎碎念」「工作留痕」，必须匹配下方最贴近的真实文件夹名；否则 null）,\n"
        "  \"days\": 整数或 null（如「今天」=1、「最近三天」=3、「这一周/最近一周」=7、「半个月」=15、「这个月/最近30天」=30；没提时间范围则为 null）,\n"
        "  \"focus\": \"all\" | \"highlighted_only\" | \"unhighlighted_blindspots\"（默认 \"all\"；只有明确只要看高亮才选 highlighted_only；只有明确要挖没标高亮的遗漏内容才选 unhighlighted_blindspots）,\n"
        "  \"keywords\": [] 或 [\"关键词1\", ...]（如果用户要对某个文件夹或时间段做全局总结/趋势分析/盘点重大事项，必须留空 [] 以便拉取该范围全部笔记；只有查具体主题/某件事时才填 2–6 个关键词）\n"
        "}"
    )
    user_prompt = (
        f"{recent_ctx}"
        f"已有备忘录文件夹：{json.dumps(folders, ensure_ascii=False)}\n"
        f"用户最新消息：{user_text}"
    )
    try:
        raw = _chat(sys_prompt, user_prompt, temperature=0.0)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
    except Exception:
        pass
    return {
        "need_notes": True,
        "folder_hint": None,
        "days": None,
        "focus": "all",
        "keywords": [user_text],
    }


# ---------------------------------------------------------------------------
# Free-Form Cognitive Dialogue (v2 Core — No Rigid Templates!)
# ---------------------------------------------------------------------------

def chat_with_notes(
    user_text: str,
    chat_id: str = "cli",
    notes: list[Note] | None = None,
    read_mode: str = "auto",
) -> str:
    """
    Free-form, multi-turn cognitive partner backed by:
      1. Ground-truth local Apple Notes stats + retrieved notes (highlighted + unhighlighted)
      2. Layer 2 long-term user memory (data/user_memory.md)
      3. Layer 1 short-term multi-turn history (data/chat_history.json)
    """
    if notes is None:
        notes, stats = sync_notes()
        read_mode = stats["read_mode"]

    folders = sorted({n.folder for n in notes})
    recent_msgs = get_recent_messages(chat_id)
    user_memory = load_user_memory()
    global_stats = build_global_stats(notes, read_mode=read_mode)

    plan = _plan_retrieval(user_text, folders, recent_msgs)
    need_notes = bool(plan.get("need_notes", True))
    folder_hint = plan.get("folder_hint")
    days = plan.get("days")
    focus = str(plan.get("focus") or "all")
    keywords = plan.get("keywords") or []

    retrieved_notes: list[Note] = []
    if need_notes:
        retrieved_notes = select_notes_for_query(
            notes=notes,
            query=user_text,
            folder_hint=folder_hint,
            days=int(days) if isinstance(days, int) and days > 0 else None,
            focus=focus,
            keywords=keywords if isinstance(keywords, list) else [],
            max_notes=18,
        )

    notes_context = (
        _format_notes_context(retrieved_notes, max_chars_per_note=1500, max_total_chars=24000)
        if retrieved_notes
        else "（本次提问未限定具体正文或该范围内暂无匹配笔记，请基于下方全局统计与对话上下文直接如实回答。）"
    )

    sys_prompt = (
        "你是用户的专属「苹果备忘录认知搭子 Agent」，运行在用户自己的 Mac mini 上，服务于用户的个人思考与认知沉淀。\n\n"
        "【核心交互准则】\n"
        "1. **完全顺着用户的真实提问自由作答，严禁硬套固定模板！**\n"
        "   - 问统计（如「我有几条高亮笔记」）：直接给精确数字和分布，不啰嗦；\n"
        "   - 问某文件夹/某时期的重大事项与趋势分析：给出有态度的独立判断、指出哪些想法最突出、哪些在反复出现、最近认知重心怎么漂移；\n"
        "   - 问被忽略的价值：主动兼顾「高亮句」和「未高亮但被遗漏的原文碎片」，不要机械复读高亮；\n"
        "   - 连续追问：紧密承接前几轮聊过的内容继续深挖。\n"
        "2. **零幻觉铁律**：所有事实、数字和引用必须严格来自下方提供的「全局统计」和「真实备忘录」；提到具体想法时顺手用 `《标题》(日期)` 标明出处。如果备忘录里确实没写过，坦诚直说没记过。\n"
        "3. **像聪明清醒的真人搭子在飞书聊天**：短句清晰、结论先行、有逻辑有观点、手机端好扫读；少用生硬的 `###` 和 `**` 堆砌，禁用「总而言之」「值得注意的是」「希望对你有帮助」等 AI 套话。\n\n"
        f"【用户的长期认知与交互记忆（本地 user_memory.md）】\n{user_memory}\n\n"
        f"【用户当前苹果备忘录全局实况（精确统计）】\n{global_stats}\n\n"
        f"【本次为你检索到的相关真实备忘录（共 {len(retrieved_notes)} 条）】\n{notes_context}"
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    messages.extend(recent_msgs)
    messages.append({"role": "user", "content": user_text})

    answer = _chat_messages(messages, temperature=0.45)
    append_chat_turn(chat_id, user_text, answer)
    return answer


# ---------------------------------------------------------------------------
# Scheduled Proactive Capabilities: Daily 21:00 Recall & Weekly Summary Cards
# ---------------------------------------------------------------------------

def run_periodic_summary(
    days: int = WEEKLY_SUMMARY_DAYS,
    folder_hint: str | None = None,
    notes: list[Note] | None = None,
) -> tuple[str, str]:
    """Structured periodic summary card (used by Sunday 21:30 push & explicit /summary)."""
    if notes is None:
        notes, _ = sync_notes()

    target_notes = _filter_notes(notes, days=days, folder_hint=folder_hint)
    scope_desc = f"最近 {days} 天" + (f" · 文件夹「{folder_hint}」" if folder_hint else "")
    card_title = f"📝 备忘录周期总结（{scope_desc}）"

    if not target_notes:
        return (
            card_title,
            f"{scope_desc}内没有新增或修改过的苹果备忘录。\n\n💡 随时可以直接在飞书里问我任何关于你历史备忘录的问题。",
        )

    user_memory = load_user_memory()
    hl_count = sum(len(n.highlights) for n in target_notes)
    context = _format_notes_context(target_notes, max_chars_per_note=1300, max_total_chars=22000)
    sys_prompt = (
        "你是用户的个人苹果备忘录认知搭子。请基于用户这段时间记下的真实备忘录（同时看高亮重点和未高亮全文），写一份**短平快、有独立判断、说人话**的周期复盘。\n"
        "要求：\n"
        "1. 零幻觉，每条关键点用 `[《标题》· 日期]` 标明出处；\n"
        "2. 重点提炼：这段时间你大脑最关注的主线与趋势变化、最突出的 2–3 个高价值想法（不只复读高亮，也帮揪出没标高亮但容易被忽略的金子）、以及 1–2 个值得推进的思考问题；\n"
        "3. 禁用 AI 套话，适合手机飞书一屏阅读。\n\n"
        f"【用户的长期认知记忆】\n{user_memory}"
    )
    user_prompt = f"统计范围：{scope_desc}（共 {len(target_notes)} 条相关备忘录，含 {hl_count} 处高亮）\n\n{context}"
    md = _chat(sys_prompt, user_prompt, temperature=0.45)
    hl_tip = f" · 含高亮 **{hl_count}** 处" if hl_count else ""
    footer = f"\n\n---\n📊 范围：{scope_desc} · 共 **{len(target_notes)}** 条备忘录{hl_tip}（纯只读）"
    return card_title, md + footer


def run_proactive_recall(
    count: int = RECALL_COUNT,
    folder_hint: str | None = None,
    notes: list[Note] | None = None,
) -> tuple[str, str]:
    """Nightly 21:00 proactive recall card: 1 note per push, prioritizing highlighted notes."""
    if notes is None:
        notes, _ = sync_notes()

    pool = _filter_notes(notes, folder_hint=folder_hint)
    pool = [n for n in pool if len(n.body.strip()) >= 15]
    card_title = "✨ 今晚备忘录回忆"

    if not pool:
        return card_title, "目前没有足够长度的历史备忘录可供回忆，先去苹果备忘录随手记几条吧～"

    cutoff = datetime.now(timezone.utc) - timedelta(days=RECALL_MIN_AGE_DAYS)
    older_pool = [n for n in pool if n.created_dt() <= cutoff]
    if len(older_pool) >= count:
        pool = older_pool

    history = _load_recall_history()
    highlighted_pool = [n for n in pool if n.has_highlights]
    normal_pool = [n for n in pool if not n.has_highlights]

    highlighted_pool.sort(key=lambda n: history.get(n.id, ""))
    normal_pool.sort(key=lambda n: history.get(n.id, ""))

    picked: list[Note] = []
    if highlighted_pool:
        hl_window = highlighted_pool[: max(count * 3, 5)]
        picked.extend(random.sample(hl_window, min(count, len(hl_window))))

    if len(picked) < count and normal_pool:
        remaining = count - len(picked)
        norm_window = normal_pool[: max(remaining * 4, 8)]
        picked.extend(random.sample(norm_window, min(remaining, len(norm_window))))

    now_iso = datetime.now(timezone.utc).isoformat()
    for n in picked:
        history[n.id] = now_iso
    _save_recall_history(history)

    user_memory = load_user_memory()
    context = _format_notes_context(picked, max_chars_per_note=1600)
    if any(n.has_highlights for n in picked):
        card_title = "✨ 今晚备忘录回忆（⭐ 高亮重点优先）"

    sys_prompt = (
        "你是用户的个人苹果备忘录回忆搭子（平替 flomo 每日回顾）。\n"
        "请把今晚捞出来的这条历史碎片，做成一份**简短走心、有启发**的晚间回忆卡片。\n"
        "要求：\n"
        "1. 开头标清出处：`《标题》· 文件夹 · 创建日期`；\n"
        "2. 结合整篇原文与你的高亮重点，把最打动人的原话摘出来（不要机械堆砌所有高亮，挑最核心的）；\n"
        "3. 最后用 1–2 句大白话结合用户的长期关注方向，抛一个有启发的小追问或视角（方便用户直接在飞书里接着跟你聊下去）；\n"
        "4. 零幻觉、不说教、禁用 AI 套话，半屏看完。\n\n"
        f"【用户的长期认知记忆】\n{user_memory}"
    )
    user_prompt = f"今晚捞出的历史备忘录：\n\n{context}"
    md = _chat(sys_prompt, user_prompt, temperature=0.5)
    footer = "\n\n---\n💬 想到什么可以直接在下面回复接着聊；回复 **`回忆`** 再抽一条。"
    return card_title, md + footer


# ---------------------------------------------------------------------------
# Unified Entry Point (Feishu IM & CLI)
# ---------------------------------------------------------------------------

_REMEMBER_RE = re.compile(r"^(?:记住|记进记忆|记进长期记忆|写入记忆)[：:\s]+(.+)$", re.DOTALL)


def handle_user_message(user_text: str, chat_id: str = "cli") -> AgentReply:
    """Route lightweight commands to cards and ALL natural questions to free-form multi-turn chat."""
    text = user_text.strip()
    if not text:
        return AgentReply("card", "🧠 苹果备忘录认知搭子", _help_markdown(), "blue")

    low = text.lower()
    if low in ("help", "/help", "帮助", "怎么用", "菜单"):
        return AgentReply("card", "🧠 苹果备忘录认知搭子 · 使用说明", _help_markdown(), "blue")

    if low in ("新对话", "清空对话", "/reset", "reset"):
        clear_chat_history(chat_id)
        return AgentReply("chat", "", "✅ 短期对话上下文已清空，我们开启新话题吧！（你的长期认知记忆 `user_memory.md` 依然完整保留。）")

    if low in ("看记忆", "长期记忆", "我的记忆", "/memory", "memory"):
        mem = load_user_memory()
        return AgentReply(
            "card",
            "🧩 本地长期记忆（Mac mini · data/user_memory.md）",
            mem + "\n\n---\n💡 随时对我说 `记住：你的偏好或重要认知` 即可追加沉淀。",
            "purple",
        )

    rem_match = _REMEMBER_RE.match(text)
    if rem_match:
        note_to_save = rem_match.group(1).strip()
        entry = append_user_memory(note_to_save)
        return AgentReply(
            "chat",
            "",
            f"✅ 已沉淀进 Mac mini 本地长期记忆（data/user_memory.md）：\n{entry}\n\n以后聊天、总结和回忆都会带着这条认知一起看你的备忘录。",
        )

    if low in ("同步", "刷新", "/sync", "sync"):
        notes, stats = sync_notes(force=True)
        mode_desc = (
            "本地直读模式（支持高亮颜色识别 ⭐）"
            if stats["read_mode"] == "sqlite"
            else "AppleScript 极简模式（免磁盘权限 · 纯文字）"
        )
        lines = [
            f"✅ 已完成纯只读同步（{stats['synced_at']}）",
            f"- 读取通道：{mode_desc}",
            f"- 总计：**{stats['total']}** 条未加密备忘录（含高亮笔记 **{stats['highlighted_notes']}** 条 / 共 **{stats['total_highlights']}** 处高亮）",
            "",
            "**各文件夹数量：**",
        ]
        for fname, cnt in sorted(stats["folders"].items(), key=lambda x: -x[1]):
            lines.append(f"- `{fname}`：{cnt} 条")
        return AgentReply("card", "🔄 备忘录同步完成", "\n".join(lines), "green")

    if low in ("文件夹", "目录", "/folders"):
        notes, stats = sync_notes()
        return AgentReply(
            "card",
            "📂 备忘录全局概览",
            build_global_stats(notes, read_mode=stats["read_mode"]),
            "blue",
        )

    notes, stats = sync_notes()

    # Explicit one-word triggers for flomo-style card & weekly report card
    if text in ("回忆", "回顾", "每日回顾", "随机回忆", "/recall"):
        title, body = run_proactive_recall(notes=notes)
        # Also record into short-term chat history so user can immediately reply to discuss this recall!
        append_chat_turn(chat_id, text, f"[{title}]\n{body}")
        return AgentReply("card", title, body, "orange")

    if text in ("周报", "本周总结", "/summary"):
        title, body = run_periodic_summary(days=WEEKLY_SUMMARY_DAYS, notes=notes)
        append_chat_turn(chat_id, text, f"[{title}]\n{body}")
        return AgentReply("card", title, body, "wathet")

    # Everything else -> TRUE free-form multi-turn cognitive partner!
    answer = chat_with_notes(text, chat_id=chat_id, notes=notes, read_mode=stats["read_mode"])
    return AgentReply("chat", "", answer, "blue")


def _help_markdown() -> str:
    return (
        "你照旧在 **苹果备忘录** 里随手记，整理、回忆和深度对话全交给我 👇\n\n"
        "💬 **自由对话（推荐 · 不套模板 · 支持连续追问）**\n"
        "- `我有几条高亮笔记？分布在哪几个文件夹？`\n"
        "- `总结 2026 年文件夹里最近一周的重大事项，分析一下趋势`\n"
        "- `帮我从没标高亮的笔记里，挖一挖我忽略的好想法`\n"
        "- 聊完直接追问：`把第 2 点展开聊聊` / `记住：我今年核心押注一人公司`\n\n"
        "⚡ **快捷指令**\n"
        "- `回忆` → 抽 1 条旧碎片（优先高亮重点，聊完可直接接着追问）\n"
        "- `周报` → 生成最近 7 天周期总结卡片\n"
        "- `记住：xxx` / `看记忆` → 沉淀或查看 Mac mini 本地长期记忆\n"
        "- `新对话` → 清空短期聊天上下文\n"
        "- `同步` / `文件夹` → 刷新并查看各文件夹与高亮统计\n\n"
        "🔒 *全部备忘录纯只读，记忆 100% 存在你自己的 Mac mini 本地 `data/` 目录。*"
    )
