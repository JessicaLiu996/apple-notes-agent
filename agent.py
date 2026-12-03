from __future__ import annotations

import json
import random
import re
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
from notes_reader import Note, sync_notes

_llm_client: OpenAI | None = None


def _get_llm() -> OpenAI:
    global _llm_client
    if not LLM_API_KEY:
        raise RuntimeError("请先在 .env 中填写 LLM_API_KEY（如 DeepSeek API Key）。")
    if _llm_client is None:
        _llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    return _llm_client


def _chat(system_prompt: str, user_prompt: str, temperature: float = 0.4) -> str:
    resp = _get_llm().chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()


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
# Local Fast Retrieval (Zero external vector DB, instant on hundreds of notes)
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> set[str]:
    text = text.lower()
    tokens: set[str] = set()
    for w in re.findall(r"[a-z0-9_+#.-]{2,}", text):
        tokens.add(w)
    cjk_chunks = re.findall(r"[\u4e00-\u9fff]+", text)
    for chunk in cjk_chunks:
        if len(chunk) == 1:
            tokens.add(chunk)
        else:
            for i in range(len(chunk) - 1):
                tokens.add(chunk[i : i + 2])
            if len(chunk) <= 6:
                tokens.add(chunk)
    return tokens


def _expand_keywords_via_llm(query: str, folders: list[str]) -> dict[str, Any]:
    """
    Lightweight intent + timeframe + folder + keyword extraction via DeepSeek.
    Supports personalized natural phrasing like:
      - '帮我回忆这一周' -> summary, days=7
      - '回忆' / '翻翻以前的重点' -> recall
      - '找一下我之前记过的关于起号的想法' -> search + expanded keywords
    """
    sys_prompt = (
        "你是用户的苹果备忘录 Agent 路由助手。请把用户消息解析成严格 JSON，不要输出任何额外文字。\n"
        "intent 只能是以下 3 种之一：\n"
        "1. \"summary\"：用户想按时间范围总结/复盘/回忆某一段时间内记的所有内容（如「帮我回忆这一周」「总结最近7天」「这个月记了啥」「周报」「最近工作留痕总结」）。\n"
        "2. \"recall\"：用户想随机捞以前记过的旧碎片或高亮重点做灵感回顾（如「每日回顾」「随机回忆」「flomo一下」「帮我翻翻旧备忘录」），且没有指定总结某个近期时间段。\n"
        "3. \"search\"：用户想按关键词、主题或具体问题查找备忘录里的内容（如「我之前记过什么书」「找一下关于AI变现的想法」）。\n\n"
        "JSON 字段格式：\n"
        "{\n"
        "  \"intent\": \"summary\" | \"recall\" | \"search\",\n"
        "  \"days\": 整数或 null（如「今天」=1、「最近三天」=3、「这一周/本周/上周」=7、「半个月」=15、「这个月/最近一个月」=30，没提时间则为 null）,\n"
        "  \"folder_hint\": 字符串或 null（如果用户提到了某个备忘录文件夹名或关键词，匹配下方已有文件夹全名）,\n"
        "  \"keywords\": [\"关键词1\", \"同义词2\", ...]（仅 search 时提供 3-8 个简短精准中文/英文搜索词）\n"
        "}"
    )
    user_prompt = f"已有备忘录文件夹：{json.dumps(folders, ensure_ascii=False)}\n用户消息：{query}"
    try:
        raw = _chat(sys_prompt, user_prompt, temperature=0.0)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))
    except Exception:
        pass
    return {"intent": "search", "days": None, "folder_hint": None, "keywords": [query]}


def _filter_notes(
    notes: list[Note],
    days: int | None = None,
    folder_hint: str | None = None,
) -> list[Note]:
    result = notes
    if folder_hint:
        hint_lower = folder_hint.lower()
        matched = [n for n in result if hint_lower in n.folder.lower()]
        if matched:
            result = matched
    if days is not None and days > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        result = [
            n
            for n in result
            if n.modified_dt() >= cutoff or n.created_dt() >= cutoff
        ]
    return result


def _rank_notes_for_search(
    notes: list[Note],
    query: str,
    expanded_keywords: list[str],
    top_k: int = 10,
) -> list[Note]:
    q_tokens = _tokenize(query)
    kw_list = [k.strip().lower() for k in expanded_keywords if k.strip()]
    for kw in kw_list:
        q_tokens |= _tokenize(kw)

    scored: list[tuple[float, Note]] = []
    for n in notes:
        title_l = n.title.lower()
        body_l = n.body.lower()
        folder_l = n.folder.lower()
        hl_text = " ".join(h.get("text", "") for h in n.highlights).lower()
        score = 0.0

        for kw in kw_list:
            if kw in title_l:
                score += 12.0
            if kw in hl_text:
                score += 10.0  # Boost notes where user explicitly highlighted the keyword
            if kw in folder_l:
                score += 6.0
            hits = body_l.count(kw)
            if hits:
                score += min(hits, 5) * 4.0

        note_tokens = _tokenize(f"{n.title} {n.body[:2500]}")
        overlap = len(q_tokens & note_tokens)
        score += overlap * 1.2

        if score > 0:
            if n.has_highlights:
                score += 1.5
            scored.append((score, n))

    scored.sort(key=lambda x: (x[0], x[1].modified_at), reverse=True)
    return [n for _, n in scored[:top_k]]


def _format_notes_context(
    notes: list[Note],
    max_chars_per_note: int = 1400,
    max_total_chars: int = 18000,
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
            hl_section = "- ⭐ 用户亲手高亮标记的重点：\n" + "\n".join(hl_lines) + "\n"

        block = (
            f"### [{idx}] 《{n.title}》\n"
            f"- 文件夹：{n.folder} | 创建：{n.created_date} | 更新：{n.modified_date}\n"
            f"{hl_section}"
            f"- 原文内容：\n{body_snippet}\n"
        )
        if used + len(block) > max_total_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# 3 Core Capabilities: Periodic Summary / Highlight-First Recall / Search
# ---------------------------------------------------------------------------

def run_periodic_summary(
    days: int = WEEKLY_SUMMARY_DAYS,
    folder_hint: str | None = None,
    notes: list[Note] | None = None,
) -> tuple[str, str]:
    """Generate a structured summary of notes created/updated within the last N days."""
    if notes is None:
        notes, _ = sync_notes()

    target_notes = _filter_notes(notes, days=days, folder_hint=folder_hint)
    scope_desc = f"最近 {days} 天" + (f" · 文件夹「{folder_hint}」" if folder_hint else "")
    card_title = f"📝 备忘录周期总结（{scope_desc}）"

    if not target_notes:
        return (
            card_title,
            f"{scope_desc}内没有新增或修改过的苹果备忘录。\n\n💡 你可以试试发：`总结最近30天` 或 `回忆`。",
        )

    hl_count = sum(len(n.highlights) for n in target_notes)
    context = _format_notes_context(target_notes, max_chars_per_note=1200, max_total_chars=20000)
    sys_prompt = (
        "你是用户的个人苹果备忘录 Agent（类似 flomo 的智能复盘官）。\n"
        "请基于用户这段时间随手记下的备忘录碎片，输出一份**清晰、短平快、说人话、有洞察**的周期总结。\n"
        "严格要求：\n"
        "1. **零幻觉**：只基于提供的真实备忘录内容总结，绝不脑补没写过的事；\n"
        "2. **高亮重点优先**：凡是标有「用户亲手高亮标记的重点」的句子，代表用户认为最重要的部分（不同颜色可能承载不同语义侧重，请结合上下文理解其重点含义），务必在总结里优先提炼并突出；\n"
        "3. **结构清晰**（适合手机飞书一屏阅读）：\n"
        "   - **一句话总览**：这段时间你的大脑主要在琢磨哪 2–3 件事？\n"
        "   - **高亮重点 & 主题归类**：按主题把零散记录串起来（每条关键点用 `[《笔记标题》· 日期]` 标明出处）；\n"
        "   - **值得立刻推进 / 别忘掉的 1–3 个行动点或灵感火花**。\n"
        "4. 禁用公文腔/AI 套话，直接像聪明贴心的私人助理说话。"
    )
    user_prompt = f"统计范围：{scope_desc}（共 {len(target_notes)} 条相关备忘录，含 {hl_count} 处高亮重点）\n\n{context}"
    md = _chat(sys_prompt, user_prompt, temperature=0.4)
    hl_tip = f" · 识别高亮 **{hl_count}** 处" if hl_count else ""
    footer = f"\n\n---\n📊 范围：{scope_desc} · 共 **{len(target_notes)}** 条备忘录{hl_tip}（纯只读，原笔记零改动）"
    return card_title, md + footer


def run_proactive_recall(
    count: int = RECALL_COUNT,
    folder_hint: str | None = None,
    notes: list[Note] | None = None,
) -> tuple[str, str]:
    """
    Flomo-style proactive recall: defaults to 1 note per evening push.
    Strongly prioritizes notes containing user-highlighted text.
    """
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

    # Priority 1: Notes with user-highlighted content (least recently recalled first)
    highlighted_pool = [n for n in pool if n.has_highlights]
    normal_pool = [n for n in pool if not n.has_highlights]

    highlighted_pool.sort(key=lambda n: history.get(n.id, ""))
    normal_pool.sort(key=lambda n: history.get(n.id, ""))

    picked: list[Note] = []
    if highlighted_pool:
        # Sample from the least-recently-recalled highlighted notes for both priority & freshness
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

    context = _format_notes_context(picked, max_chars_per_note=1600)
    has_hl = any(n.has_highlights for n in picked)
    if has_hl:
        card_title = "✨ 今晚备忘录回忆（⭐ 高亮重点优先）"

    sys_prompt = (
        "你是用户的个人苹果备忘录回忆 Agent（平替 flomo 每日回顾）。\n"
        "请把今晚捞出来的这条历史碎片，做成一份**简短走心、一眼抓重点**的晚间回忆卡片。\n"
        "严格要求：\n"
        "1. 开头标清出处：`《标题》· 文件夹 · 创建日期`；\n"
        "2. 如果包含「用户亲手高亮标记的重点」，**优先把高亮原话完整摘出来（保留颜色标记）**，并结合上下文语义点出为什么这句话当时打动了你；没有高亮则摘出原笔记最核心的一两句原话；\n"
        "3. 最后只用 **1–2 句大白话**给一句温柔清醒的当下提醒或启发（比如“放到今天看，这件事你还要继续推进吗？”）；\n"
        "4. 精炼克制、零幻觉、不说教、禁用 AI 套话，手机飞书半屏就能看完。"
    )
    user_prompt = f"今晚捞出的历史备忘录：\n\n{context}"
    md = _chat(sys_prompt, user_prompt, temperature=0.5)
    footer = "\n\n---\n💡 想再翻一条旧碎片？直接回复 **`回忆`**；想总结这周回复 **`帮我回忆这一周`**。"
    return card_title, md + footer


def run_on_demand_search(
    query: str,
    expanded_keywords: list[str] | None = None,
    days: int | None = None,
    folder_hint: str | None = None,
    notes: list[Note] | None = None,
) -> tuple[str, str]:
    """Search local Apple Notes and return a strictly grounded answer with citations."""
    if notes is None:
        notes, _ = sync_notes()

    pool = _filter_notes(notes, days=days, folder_hint=folder_hint)
    card_title = "🔍 备忘录按需查找结果"

    if not pool:
        return card_title, "在你指定的范围内没有找到任何苹果备忘录。"

    kws = expanded_keywords or [query]
    top_notes = _rank_notes_for_search(pool, query, kws, top_k=10)

    if not top_notes:
        if len(pool) <= 15:
            top_notes = pool
        else:
            return (
                card_title,
                f"我在你的 **{len(pool)}** 条苹果备忘录里翻了一遍，暂时没搜到跟「{query}」直接相关的记录。\n\n💡 你可以换个关键词再问，或者发 **`文件夹`** 看看目前都有哪些备忘录目录。",
            )

    context = _format_notes_context(top_notes, max_chars_per_note=1600, max_total_chars=20000)
    sys_prompt = (
        "你是用户的个人苹果备忘录检索 Agent。核心铁律：**有据可查，绝不胡说八道**。\n"
        "请根据下方从用户真实苹果备忘录里检索到的候选笔记，回答用户的问题：\n"
        "1. 结论先行，先用 1–2 句话直接回答用户问的事；\n"
        "2. 列出命中的原备忘录依据，每条必须标清 **`《标题》· 文件夹 · 日期`**，并**直接引用关键原文片段**（若命中用户高亮标记的重点，用 ⭐ 标出）；\n"
        "3. 如果候选笔记里根本没有提到用户要找的内容，请坦诚直接说「你的备忘录里暂时没记过这个」，**严禁瞎编**；\n"
        "4. 短句清晰，禁用 AI 套话。"
    )
    user_prompt = f"用户提问：{query}\n\n从本地苹果备忘录检索到的候选笔记（共 {len(top_notes)} 条）：\n\n{context}"
    md = _chat(sys_prompt, user_prompt, temperature=0.2)
    footer = f"\n\n---\n📚 本次检索共覆盖 **{len(pool)}** 条本地备忘录（纯只读，原笔记零改动）"
    return card_title, md + footer


# ---------------------------------------------------------------------------
# Unified Natural-Language Entry Point (for Feishu IM & CLI)
# ---------------------------------------------------------------------------

def handle_user_message(user_text: str) -> tuple[str, str, str]:
    """Returns (card_title, markdown_body, card_color)."""
    text = user_text.strip()
    if not text:
        return ("💡 使用说明", _help_markdown(), "blue")

    low = text.lower()
    if low in ("help", "/help", "帮助", "怎么用", "菜单"):
        return ("🧠 苹果备忘录 Agent 使用指南", _help_markdown(), "blue")

    if low in ("同步", "刷新", "/sync", "sync"):
        _, stats = sync_notes(force=True)
        mode_desc = (
            "本地直读模式（支持高亮颜色识别 ⭐）"
            if stats["read_mode"] == "sqlite"
            else "AppleScript 极简模式（免磁盘权限 · 纯文字）"
        )
        lines = [
            f"✅ 已完成只读同步（{stats['synced_at']}）",
            f"- 读取通道：{mode_desc}",
            f"- 总计：**{stats['total']}** 条未加密备忘录（含高亮笔记 **{stats['highlighted_notes']}** 条 / 共 **{stats['total_highlights']}** 处高亮）",
            "",
            "**各文件夹数量：**",
        ]
        for fname, cnt in sorted(stats["folders"].items(), key=lambda x: -x[1]):
            lines.append(f"- `{fname}`：{cnt} 条")
        return ("🔄 备忘录同步完成", "\n".join(lines), "green")

    if low in ("文件夹", "目录", "/folders"):
        _, stats = sync_notes()
        lines = [
            f"📂 当前共接入 **{stats['total']}** 条备忘录（模式：`{stats['read_mode']}`，已自动跳过最近删除与加密笔记）：",
            "",
        ]
        for fname, cnt in sorted(stats["folders"].items(), key=lambda x: -x[1]):
            lines.append(f"- `{fname}`：{cnt} 条")
        return ("📂 备忘录目录概览", "\n".join(lines), "blue")

    notes, stats = sync_notes()
    folders = list(stats["folders"].keys())

    if text in ("回忆", "回顾", "每日回顾", "随机回忆", "/recall"):
        title, body = run_proactive_recall(notes=notes)
        return (title, body, "orange")

    if text in ("周报", "本周总结", "总结本周", "总结这一周", "/summary"):
        title, body = run_periodic_summary(days=WEEKLY_SUMMARY_DAYS, notes=notes)
        return (title, body, "wathet")

    route = _expand_keywords_via_llm(text, folders)
    intent = route.get("intent", "search")
    days = route.get("days")
    folder_hint = route.get("folder_hint")
    keywords = route.get("keywords") or [text]

    if intent == "summary":
        summary_days = int(days) if isinstance(days, int) and days > 0 else WEEKLY_SUMMARY_DAYS
        title, body = run_periodic_summary(days=summary_days, folder_hint=folder_hint, notes=notes)
        return (title, body, "wathet")

    if intent == "recall":
        title, body = run_proactive_recall(folder_hint=folder_hint, notes=notes)
        return (title, body, "orange")

    title, body = run_on_demand_search(
        query=text,
        expanded_keywords=keywords,
        days=days if isinstance(days, int) and days > 0 else None,
        folder_hint=folder_hint,
        notes=notes,
    )
    return (title, body, "blue")


def _help_markdown() -> str:
    return (
        "你照旧在 **苹果备忘录** 里随手记，整理、回忆和查找全交给我 👇\n\n"
        "1️⃣ **周期性总结**：发 `帮我回忆这一周` / `总结最近30天` / `总结工作留痕`（每周日晚 21:30 也会自动推送）\n"
        "2️⃣ **主动回忆（平替 flomo）**：每晚 21:00 自动推送 1 条（优先捞你高亮标记过的重点）；随时发 `回忆` 再抽一条\n"
        "3️⃣ **按需精准查找**：直接问大白话，如 `我之前记过什么关于起号的想法？`\n"
        "4️⃣ **查看目录 / 强制刷新**：发 `文件夹` 或 `同步`\n\n"
        "🔒 *安全承诺：全程纯只读，绝不改动或删除你的原备忘录，自动跳过加密笔记。*"
    )
