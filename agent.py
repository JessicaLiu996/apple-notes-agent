from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from openai import OpenAI

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    SYNC_CACHE_TTL_SECONDS,
    WEEKLY_SUMMARY_DAYS,
)
from memory_store import (
    append_chat_turn,
    append_user_memory,
    clear_chat_history,
    get_recent_messages,
    load_bot_state,
    load_user_memory,
    update_bot_state,
)
from notes_reader import Note, sync_notes
from recall_manager import (
    RecallPick,
    apply_recall_config_patch,
    format_recall_config,
    load_recall_config,
    looks_like_recall_config_request,
    pick_recall_candidates,
    reset_recall_config,
)
from semantic_index import (
    RelatedMatch,
    embedding_enabled,
    find_related_for_note,
    search_semantic_chunks,
    sync_semantic_index,
)
from stats_visualizer import detect_stats_period, generate_stats_chart

logger = logging.getLogger("apple-notes-agent.agent")
_llm_client: OpenAI | None = None


@dataclass
class AgentReply:
    mode: str  # "chat" (natural Feishu text) or "card" (Feishu interactive card)
    title: str
    body: str
    color: str = "blue"
    actions: list[dict[str, Any]] = field(default_factory=list)
    image_path: str | None = None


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
# Ground-Truth Global Stats & Smart Local Retrieval
# ---------------------------------------------------------------------------

def build_global_stats(notes: list[Note], read_mode: str = "auto") -> str:
    """Accurate ground-truth inventory so the LLM never guesses counts or folder metadata."""
    total = len(notes)
    hl_notes = [n for n in notes if n.has_highlights]
    bold_notes = [n for n in notes if n.has_bolds]
    total_hl_segments = sum(len(n.highlights) for n in hl_notes)
    total_bold_segments = sum(len(n.bolds) for n in bold_notes)
    total_words = sum(n.word_count for n in notes)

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
            n.folder, {"total": 0, "hl_notes": 0, "hl_segments": 0, "bold_notes": 0, "latest": ""}
        )
        finfo["total"] += 1
        if n.has_highlights:
            finfo["hl_notes"] += 1
            finfo["hl_segments"] += len(n.highlights)
            for h in n.highlights:
                c = h.get("color", "高亮")
                color_counts[c] = color_counts.get(c, 0) + 1
        if n.has_bolds:
            finfo["bold_notes"] += 1
        if n.modified_date > finfo["latest"] and n.modified_date != "未知日期":
            finfo["latest"] = n.modified_date

    lines = [
        f"- 当前本地备忘录总计：{total} 条（约 {total_words:,} 字 · 读取模式：{read_mode}）",
        f"- 重点标记统计：含高亮 **{len(hl_notes)}** 条（{total_hl_segments} 处）｜含加粗 **{len(bold_notes)}** 条（{total_bold_segments} 处）",
        f"- 近 7 天更新：{recent_7d} 条｜近 30 天更新：{recent_30d} 条",
    ]
    if color_counts:
        color_str = "、".join(
            f"{c} {cnt}处" for c, cnt in sorted(color_counts.items(), key=lambda x: -x[1])
        )
        lines.append(f"- 各高亮颜色分布：{color_str}")

    lines.append("- 各文件夹明细（名称｜总数｜高亮/加粗｜最新更新）：")
    for fname, info in sorted(folder_stats.items(), key=lambda x: -x[1]["total"]):
        lines.append(
            f"  * {fname}：{info['total']} 条（高亮 {info['hl_notes']} / 加粗 {info['bold_notes']}，最新 {info['latest'] or '未知'}）"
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
        hl = [n for n in result if n.has_emphasis]
        if hl:
            result = hl
    elif focus == "unhighlighted_blindspots":
        unhl = [n for n in result if not n.has_emphasis and len(n.body.strip()) >= 20]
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
    Hybrid retrieval combining:
      - Holistic folder / timeframe trend analysis (keywords empty -> takes latest notes in scope)
      - Lexical + highlight/bold scoring
      - Semantic chunk similarity boost (Embedding API or local BM25 fallback)
    """
    pool = _filter_notes(notes, days=days, folder_hint=folder_hint, focus=focus)
    if not pool:
        return []

    kw_list = [k.strip().lower() for k in (keywords or []) if k.strip()]

    # Holistic overview / folder summary / trend analysis: take full pool (sorted by recency)
    if not kw_list or len(pool) <= max_notes:
        return pool[:max_notes]

    # Semantic chunk boost across pool
    sem_boost: dict[str, float] = {}
    try:
        sem_matches, _ = search_semantic_chunks(
            query=" ".join(kw_list) + " " + query,
            notes=pool,
            top_k=min(max_notes, 12),
        )
        for rank, m in enumerate(sem_matches):
            sem_boost[m.note.id] = max(0.0, 14.0 - rank * 0.9) * max(m.score, 0.3)
    except Exception:
        pass

    q_tokens = _tokenize(query)
    for kw in kw_list:
        q_tokens |= _tokenize(kw)

    scored: list[tuple[float, Note]] = []
    for n in pool:
        title_l = n.title.lower()
        body_l = n.body.lower()
        folder_l = n.folder.lower()
        hl_text = " ".join(h.get("text", "") for h in n.highlights).lower()
        bold_text = " ".join(n.bolds).lower()
        score = sem_boost.get(n.id, 0.0)

        for kw in kw_list:
            if kw in title_l:
                score += 12.0
            if kw in hl_text:
                score += 9.0
            if kw in bold_text:
                score += 7.0
            if kw in folder_l:
                score += 6.0
            hits = body_l.count(kw)
            if hits:
                score += min(hits, 5) * 4.0

        note_tokens = _tokenize(f"{n.title} {n.body[:2500]}")
        score += len(q_tokens & note_tokens) * 1.2

        if score > 0:
            if n.has_emphasis and focus != "unhighlighted_blindspots":
                score += 1.0
            scored.append((score, n))

    scored.sort(key=lambda x: (x[0], x[1].modified_at), reverse=True)
    top = [n for _, n in scored[:max_notes]]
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

        bold_section = ""
        if n.bolds:
            b_lines = [f"  - [加粗] {b}" for b in n.bolds[:10]]
            bold_section = "- 🔖 用户加粗重点：\n" + "\n".join(b_lines) + "\n"

        block = (
            f"### [{idx}] 《{n.title}》\n"
            f"- 文件夹：{n.folder} | 创建：{n.created_date} | 更新：{n.modified_date} | 约 {n.word_count} 字\n"
            f"{hl_section}"
            f"{bold_section}"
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
        "  \"folder_hint\": 字符串或 null（如果用户提到某个文件夹，必须匹配下方最贴近的真实文件夹名；否则 null）,\n"
        "  \"days\": 整数或 null（如「今天」=1、「最近三天」=3、「这一周/最近一周」=7、「半个月」=15、「这个月/最近30天」=30；没提时间范围则为 null）,\n"
        "  \"focus\": \"all\" | \"highlighted_only\" | \"unhighlighted_blindspots\"（默认 \"all\"；只有明确只要看高亮/加粗才选 highlighted_only；只有明确要挖没标重点的遗漏内容才选 unhighlighted_blindspots）,\n"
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
# Free-Form Cognitive Dialogue (No Rigid Templates)
# ---------------------------------------------------------------------------

def chat_with_notes(
    user_text: str,
    chat_id: str = "cli",
    notes: list[Note] | None = None,
    read_mode: str = "auto",
) -> str:
    if notes is None:
        notes, stats = sync_notes(max_age_seconds=SYNC_CACHE_TTL_SECONDS)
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
        "   - 问被忽略的价值：主动兼顾「高亮/加粗重点」和「未标记但被遗漏的原文碎片」，不要机械复读；\n"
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
# Natural-Language Recall Config Parser
# ---------------------------------------------------------------------------

def _fallback_parse_recall_patch(user_text: str, folders: list[str]) -> dict[str, Any]:
    patch: dict[str, Any] = {}
    if any(k in user_text for k in ("恢复默认", "重置", "全部恢复", "取消限制")):
        return {"reset": True}

    m_cnt = re.search(r"(\d+)\s*条", user_text)
    if m_cnt:
        patch["count"] = int(m_cnt.group(1))

    m_cd = re.search(r"冷却[期天]*\D*(\d+)\s*天", user_text)
    if m_cd:
        patch["cooldown_days"] = int(m_cd.group(1))

    if any(k in user_text for k in ("这周", "本周", "这一周", "7天")):
        patch["duration_days"] = 7
    elif any(k in user_text for k in ("这个月", "本月", "30天")):
        patch["duration_days"] = 30
    elif any(k in user_text for k in ("明天", "今天")):
        patch["duration_days"] = 2

    if any(k in user_text for k in ("全部文件夹", "所有文件夹", "看全部", "不限文件夹")):
        patch["folders"] = []
    else:
        matched_folders = [f for f in folders if f and f.lower() in user_text.lower()]
        if not matched_folders:
            bracket_hits = re.findall(r"[【\[「《]([^】\]」》]+)[】\]」》]", user_text)
            matched_folders = [b.strip() for b in bracket_hits if b.strip()]
        if matched_folders:
            patch["folders"] = matched_folders

    if any(k in user_text for k in ("只看高亮", "只抽高亮", "仅高亮", "只看重点", "只看加粗")):
        patch["emphasis_only"] = True
    elif any(k in user_text for k in ("不只看高亮", "也看普通", "全部内容")):
        patch["emphasis_only"] = False

    return patch


def handle_recall_config_message(user_text: str, folders: list[str]) -> AgentReply:
    """Parse natural-language recall config updates and persist to data/recall_config.json."""
    sys_prompt = (
        "你是备忘录回忆规则配置解析器。根据用户的一句话，提取要修改的规则并返回严格 JSON（不要输出其他文字）：\n"
        "{\n"
        "  \"reset\": true 或 false（用户说「恢复默认/重置回忆设置」时为 true）,\n"
        "  \"folders\": null 或 []（表示全部文件夹）或 [\"文件夹名1\", ...]（优先从已有文件夹列表匹配）,\n"
        "  \"count\": 整数(1-10) 或 null（如「每次5条」=5）,\n"
        "  \"cooldown_days\": 整数 或 null（防重复冷却天数）,\n"
        "  \"min_age_days\": 整数 或 null（至少记下满几天才回忆）,\n"
        "  \"emphasis_only\": true/false/null（是否仅抽高亮或加粗）,\n"
        "  \"duration_days\": 整数 或 null（如「这周/本周」=7、「这个月」=30、「永久/以后都」=null）\n"
        "}\n"
        "没提到的字段一律填 null。"
    )
    user_prompt = (
        f"已有备忘录文件夹：{json.dumps(folders, ensure_ascii=False)}\n"
        f"用户要求：{user_text}"
    )

    patch: dict[str, Any] = {}
    try:
        raw = _chat(sys_prompt, user_prompt, temperature=0.0)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                patch = parsed
    except Exception:
        patch = _fallback_parse_recall_patch(user_text, folders)

    if not any(v is not None and v is not False for v in patch.values()):
        patch = _fallback_parse_recall_patch(user_text, folders)

    cfg = apply_recall_config_patch(patch, available_folders=folders)
    header = "♻️ 已恢复默认回忆策略" if patch.get("reset") else "⚙️ 已更新个性化回忆策略"
    body = (
        f"{format_recall_config(cfg)}\n\n"
        "---\n💡 以后每晚 21:00 定时推送和手动发「回忆」都会按这条规则生效。随时说 `回忆恢复默认` 即可还原。"
    )
    actions = [
        {"text": "🎲 立刻按新规则抽一批", "type": "primary", "value": {"action": "refresh_recall", "exclude_ids": ""}},
        {"text": "♻️ 恢复默认", "type": "default", "value": {"action": "reset_recall_config"}},
    ]
    return AgentReply("card", header, body, "green", actions=actions)


# ---------------------------------------------------------------------------
# Related Notes (✨ 跨时间语义串联)
# ---------------------------------------------------------------------------

def _format_related_prompt_context(
    source_title: str,
    source_snippet: str,
    matches: list[RelatedMatch],
) -> str:
    lines = [
        f"【当前基准笔记】《{source_title}》\n{source_snippet[:800]}\n",
        "【语义检出的历史相关笔记】",
    ]
    for idx, m in enumerate(matches, 1):
        marks = []
        if m.chunk.highlight_texts:
            marks.append("高亮：" + " / ".join(m.chunk.highlight_texts[:3]))
        if m.chunk.bold_texts:
            marks.append("加粗：" + " / ".join(m.chunk.bold_texts[:3]))
        mark_line = f"\n  重点标记：{'；'.join(marks)}" if marks else ""
        lines.append(
            f"[{idx}] 《{m.note.title}》 · 文件夹：{m.note.folder} · 创建：{m.note.created_date} · 更新：{m.note.modified_date}（相似度 {m.score:.2f}）"
            f"{mark_line}\n"
            f"  相关片段：{m.chunk.text[:450]}\n"
        )
    return "\n".join(lines)


def run_related_notes_card(
    notes: list[Note] | None = None,
    note_id: str | None = None,
    snippet: str = "",
    query_text: str = "",
    top_k: int = 3,
) -> AgentReply:
    if notes is None:
        notes, _ = sync_notes(max_age_seconds=SYNC_CACHE_TTL_SECONDS)

    note_map = {n.id: n for n in notes}
    target_note = note_map.get(note_id) if note_id else None

    if target_note is None and not query_text.strip():
        state = load_bot_state()
        last_id = str(state.get("last_recall_note_id") or "")
        target_note = note_map.get(last_id)
        if not snippet:
            snippet = str(state.get("last_recall_snippet") or "")

    if target_note is not None:
        matches, engine = find_related_for_note(
            target_note=target_note,
            notes=notes,
            focus_text=snippet,
            top_k=top_k,
        )
        source_title = target_note.title
        source_snippet = snippet or target_note.body[:500]
        card_title = f"✨ 相关笔记 · 《{source_title[:24]}》"
    elif query_text.strip():
        matches, engine = search_semantic_chunks(query=query_text, notes=notes, top_k=top_k)
        source_title = query_text.strip()[:30]
        source_snippet = query_text.strip()
        card_title = f"✨ 相关笔记 · {source_title}"
    else:
        return AgentReply(
            "card",
            "✨ 相关笔记",
            "还没选中基准笔记。先发 **`回忆`** 抽一条，点击底部「✨ 看相关笔记」按钮，或直接发 `相关笔记：你想查的话题`。",
            "purple",
        )

    if not matches:
        return AgentReply(
            "card",
            card_title,
            "在你的其他历史备忘录里，暂时没翻到语义高度相关的旧记录（说明这是一条比较独特的新想法）。",
            "purple",
        )

    ctx = _format_related_prompt_context(source_title, source_snippet, matches)
    user_memory = load_user_memory()
    sys_prompt = (
        "你是用户的苹果备忘录认知搭子。系统刚刚用语义检索从历史备忘录里捞出了 1–3 条与当前笔记相关的旧片段。\n"
        "请用简洁、有洞察、说人话的方式呈现「跨时间连接」：\n"
        "1. 逐条列出最相关的旧笔记：`《标题》· 文件夹 · 日期` + 1 句核心原话摘录；\n"
        "2. 用 2–3 句点破它们和当前笔记的深层联系——是**观点延续、互相印证，还是前后思路发生了变化/矛盾**；\n"
        "3. 严禁编造原文没有的内容，禁用 AI 套话，手机飞书半屏看完。\n\n"
        f"【用户的长期认知记忆】\n{user_memory}"
    )
    md = _chat(sys_prompt, ctx, temperature=0.4)
    engine_label = "语义向量索引" if engine == "embedding" else "本地语义 BM25（配置 EMBEDDING_API_KEY 可升级高精度向量）"
    footer = f"\n\n---\n🔗 检索引擎：{engine_label} · 命中 **{len(matches)}** 条跨时间关联"

    remember_seed = f"关联洞见（《{source_title}》× {','.join('《' + m.note.title + '》' for m in matches[:2])}）"
    actions = [
        {"text": "📌 记住这条洞见", "type": "default", "value": {"action": "remember", "title": source_title[:50], "summary": remember_seed[:180]}},
        {"text": "🎲 再抽一条回忆", "type": "primary", "value": {"action": "refresh_recall", "exclude_ids": target_note.id if target_note else ""}},
    ]
    return AgentReply("card", card_title, md + footer, "purple", actions=actions)


# ---------------------------------------------------------------------------
# Proactive Recall Card (Spaced Repetition + Emphasis Priority + Card Buttons)
# ---------------------------------------------------------------------------

def _format_recall_picks_context(picks: list[RecallPick]) -> str:
    blocks: list[str] = []
    for idx, p in enumerate(picks, 1):
        hl_lines = [f"  - [高亮] {t}" for t in p.chunk.highlight_texts[:6]]
        if not hl_lines and p.note.highlights:
            hl_lines = [f"  - [高亮·{h['color']}] {h['text']}" for h in p.note.highlights[:4]]
        bold_lines = [f"  - [加粗] {t}" for t in p.chunk.bold_texts[:6]]
        if not bold_lines and p.note.bolds:
            bold_lines = [f"  - [加粗] {b}" for b in p.note.bolds[:4]]

        marks_block = ""
        if hl_lines or bold_lines:
            marks_block = "- 重点标记：\n" + "\n".join(hl_lines + bold_lines) + "\n"

        blocks.append(
            f"### 片段 [{idx}] 《{p.note.title}》\n"
            f"- 文件夹：{p.note.folder} | 创建：{p.note.created_date} | 更新：{p.note.modified_date} | 时间间隔：{p.interval_label} | 标签：{p.emphasis_label}\n"
            f"{marks_block}"
            f"- 抽中核心片段：\n{p.chunk.text[:1100]}\n"
        )
    return "\n".join(blocks)


def run_proactive_recall_card(
    count: int | None = None,
    folder_hint: str | None = None,
    notes: list[Note] | None = None,
    exclude_note_ids: set[str] | None = None,
) -> AgentReply:
    """Flomo-style interactive recall card with spaced repetition, highlight/bold priority & action buttons."""
    if notes is None:
        notes, _ = sync_notes(max_age_seconds=SYNC_CACHE_TTL_SECONDS)

    picks, cfg = pick_recall_candidates(
        notes=notes,
        count=count,
        folder_override=folder_hint,
        exclude_note_ids=exclude_note_ids,
    )

    if not picks:
        scope_tip = f"（当前限定文件夹：{'、'.join(cfg.folders)}）" if cfg.folders else ""
        return AgentReply(
            "card",
            "✨ 备忘录回忆",
            f"当前范围内暂时没有足够长度的历史备忘录可供回忆{scope_tip}。可以先去苹果备忘录随手记几条，或发 `回忆恢复默认` 放开范围。",
            "orange",
        )

    primary = picks[0]
    has_hl = any(p.chunk.has_highlight or p.note.has_highlights for p in picks)
    has_bold = any(p.chunk.has_bold or p.note.has_bolds for p in picks)
    if has_hl:
        card_title = f"✨ 备忘录回忆 · ⭐高亮重点（{primary.interval_label}）"
    elif has_bold:
        card_title = f"✨ 备忘录回忆 · 🔖加粗重点（{primary.interval_label}）"
    else:
        card_title = f"✨ 备忘录回忆（{primary.interval_label}）"

    if len(picks) > 1:
        card_title = f"✨ 备忘录回忆（本次 {len(picks)} 条 · 重点优先）"

    user_memory = load_user_memory()
    ctx = _format_recall_picks_context(picks)

    if len(picks) == 1:
        sys_prompt = (
            "你是用户的个人苹果备忘录回忆搭子（平替 flomo 每日回顾）。\n"
            "请把抽出来的这条历史片段，做成一份**简短走心、有启发**的回忆卡片。\n"
            "要求：\n"
            "1. 开头一行标清出处与时间感：`《标题》· 文件夹 · 创建日期（间隔标签）`；\n"
            "2. 结合片段原文与用户的高亮/加粗标记，把最打动人的核心原话摘出来（不要机械堆砌）；\n"
            "3. 最后用 1–2 句大白话结合用户的长期关注方向，抛一个有启发的小追问或新视角；\n"
            "4. 零幻觉、不说教、禁用 AI 套话，手机半屏看完。\n\n"
            f"【用户的长期认知记忆】\n{user_memory}"
        )
    else:
        sys_prompt = (
            "你是用户的个人苹果备忘录回忆搭子（平替 flomo 每日回顾）。\n"
            f"本次按用户配置共抽出了 {len(picks)} 条历史片段，请整理成一张清晰好扫读的飞书卡片：\n"
            "1. 按编号逐条呈现：`1. 《标题》· 文件夹 · 日期（间隔标签）` + 1–2 句最核心的高亮/加粗/原文摘录；\n"
            "2. 末尾用 2 句话把这几条串联起来给出一个整体启发或小追问；\n"
            "3. 零幻觉、短句清晰、禁用 AI 套话。\n\n"
            f"【用户的长期认知记忆】\n{user_memory}"
        )

    md = _chat(sys_prompt, f"本次抽出的历史碎片：\n\n{ctx}", temperature=0.5)

    # Save last recall state so "看相关笔记" and follow-up chat work seamlessly even after scheduled push
    primary_snippet = primary.chunk.text[:400]
    update_bot_state(
        {
            "last_recall_note_id": primary.note.id,
            "last_recall_title": primary.note.title,
            "last_recall_snippet": primary_snippet,
            "last_recall_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    scope_desc = "、".join(cfg.folders) if cfg.folders else "全部文件夹"
    footer = f"\n\n---\n🎯 范围：{scope_desc} · 冷却 {cfg.cooldown_days} 天 · 直接回复即可接着聊"

    remember_seed = (
        primary.chunk.highlight_texts[0]
        if primary.chunk.highlight_texts
        else (primary.chunk.bold_texts[0] if primary.chunk.bold_texts else primary.chunk.text.splitlines()[0])
    )
    exclude_csv = ",".join(p.note.id for p in picks)

    actions = [
        {
            "text": "✨ 看相关笔记",
            "type": "primary",
            "value": {
                "action": "related",
                "note_id": primary.note.id,
                "title": primary.note.title[:50],
                "snippet": primary_snippet[:220],
            },
        },
        {
            "text": "🎲 换一批",
            "type": "default",
            "value": {
                "action": "refresh_recall",
                "exclude_ids": exclude_csv[:380],
            },
        },
        {
            "text": "📌 记住这条",
            "type": "default",
            "value": {
                "action": "remember",
                "note_id": primary.note.id,
                "title": primary.note.title[:50],
                "summary": f"《{primary.note.title}》：{remember_seed[:130]}",
            },
        },
    ]
    return AgentReply("card", card_title, md + footer, "orange", actions=actions)


def run_proactive_recall(
    count: int | None = None,
    folder_hint: str | None = None,
    notes: list[Note] | None = None,
) -> tuple[str, str]:
    """Backward-compatible wrapper returning (title, body)."""
    reply = run_proactive_recall_card(count=count, folder_hint=folder_hint, notes=notes)
    return reply.title, reply.body


# ---------------------------------------------------------------------------
# Periodic Summary Card & Minimalist Heatmap Visualization Card
# ---------------------------------------------------------------------------

def run_stats_card(
    period: str = "year",
    notes: list[Note] | None = None,
) -> AgentReply:
    if notes is None:
        notes, _ = sync_notes(max_age_seconds=SYNC_CACHE_TTL_SECONDS)

    report = generate_stats_chart(period=period, notes=notes)
    actions = [
        {
            "text": "📅 本月统计",
            "type": "primary" if report.period == "month" else "default",
            "value": {"action": "stats", "period": "month"},
        },
        {
            "text": "📊 近一季度",
            "type": "primary" if report.period == "quarter" else "default",
            "value": {"action": "stats", "period": "quarter"},
        },
        {
            "text": "🗓 年度热力图",
            "type": "primary" if report.period == "year" else "default",
            "value": {"action": "stats", "period": "year"},
        },
    ]
    return AgentReply(
        mode="card",
        title=f"📊 {report.title}",
        body=report.summary_markdown,
        color="green",
        actions=actions,
        image_path=str(report.image_path),
    )


def run_periodic_summary_card(
    days: int = WEEKLY_SUMMARY_DAYS,
    folder_hint: str | None = None,
    notes: list[Note] | None = None,
    attach_heatmap: bool = True,
) -> AgentReply:
    """Structured periodic summary card with optional minimalist heatmap visual."""
    if notes is None:
        notes, _ = sync_notes(max_age_seconds=SYNC_CACHE_TTL_SECONDS)

    target_notes = _filter_notes(notes, days=days, folder_hint=folder_hint)
    scope_desc = f"最近 {days} 天" + (f" · 文件夹「{folder_hint}」" if folder_hint else "")
    card_title = f"📝 备忘录周期总结（{scope_desc}）"

    img_path: str | None = None
    if attach_heatmap:
        try:
            chart_period = "month" if days <= 31 else "quarter"
            report = generate_stats_chart(period=chart_period, notes=notes)
            img_path = str(report.image_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to render heatmap for periodic summary: %s", exc)

    actions = [
        {"text": "📊 季度热力图", "type": "default", "value": {"action": "stats", "period": "quarter"}},
        {"text": "🗓 年度热力图", "type": "default", "value": {"action": "stats", "period": "year"}},
        {"text": "🎲 抽一条回忆", "type": "primary", "value": {"action": "refresh_recall", "exclude_ids": ""}},
    ]

    if not target_notes:
        return AgentReply(
            "card",
            card_title,
            f"{scope_desc}内没有新增或修改过的苹果备忘录。\n\n💡 随时可以直接在飞书里问我任何关于你历史备忘录的问题。",
            "wathet",
            actions=actions,
            image_path=img_path,
        )

    user_memory = load_user_memory()
    hl_count = sum(len(n.highlights) for n in target_notes)
    bold_count = sum(len(n.bolds) for n in target_notes)
    context = _format_notes_context(target_notes, max_chars_per_note=1300, max_total_chars=22000)
    sys_prompt = (
        "你是用户的个人苹果备忘录认知搭子。请基于用户这段时间记下的真实备忘录（同时看高亮/加粗重点和未标记全文），写一份**短平快、有独立判断、说人话**的周期复盘。\n"
        "要求：\n"
        "1. 零幻觉，每条关键点用 `[《标题》· 日期]` 标明出处；\n"
        "2. 重点提炼：这段时间你大脑最关注的主线与趋势变化、最突出的 2–3 个高价值想法（不只复读高亮/加粗，也帮揪出没标重点但容易被忽略的金子）、以及 1–2 个值得推进的思考问题；\n"
        "3. 禁用 AI 套话，适合手机飞书一屏阅读。\n\n"
        f"【用户的长期认知记忆】\n{user_memory}"
    )
    user_prompt = (
        f"统计范围：{scope_desc}（共 {len(target_notes)} 条相关备忘录，含高亮 {hl_count} 处 / 加粗 {bold_count} 处）\n\n"
        f"{context}"
    )
    md = _chat(sys_prompt, user_prompt, temperature=0.45)
    marks_parts = []
    if hl_count:
        marks_parts.append(f"高亮 **{hl_count}** 处")
    if bold_count:
        marks_parts.append(f"加粗 **{bold_count}** 处")
    marks_tip = f" · 含 {' / '.join(marks_parts)}" if marks_parts else ""
    footer = f"\n\n---\n📊 范围：{scope_desc} · 共 **{len(target_notes)}** 条备忘录{marks_tip}（纯只读）"
    return AgentReply("card", card_title, md + footer, "wathet", actions=actions, image_path=img_path)


def run_periodic_summary(
    days: int = WEEKLY_SUMMARY_DAYS,
    folder_hint: str | None = None,
    notes: list[Note] | None = None,
) -> tuple[str, str]:
    """Backward-compatible wrapper returning (title, body)."""
    reply = run_periodic_summary_card(days=days, folder_hint=folder_hint, notes=notes, attach_heatmap=False)
    return reply.title, reply.body


# ---------------------------------------------------------------------------
# Feishu Card Button Action Dispatcher
# ---------------------------------------------------------------------------

def handle_card_action(action_value: dict[str, Any], chat_id: str = "default") -> AgentReply:
    """Execute interactive Feishu card button callbacks asynchronously."""
    act = str(action_value.get("action") or "").strip().lower()

    if act == "remember":
        summary = str(action_value.get("summary") or action_value.get("title") or "").strip()
        if not summary:
            return AgentReply("chat", "", "⚠️ 这条卡片内容为空，未能写入长期记忆。")
        entry = append_user_memory(summary)
        return AgentReply(
            "chat",
            "",
            f"✅ 已沉淀进 Mac mini 本地长期记忆（`data/user_memory.md`）：\n{entry}",
        )

    if act == "reset_recall_config":
        cfg = reset_recall_config()
        return AgentReply(
            "card",
            "♻️ 已恢复默认回忆策略",
            format_recall_config(cfg),
            "green",
        )

    notes, _ = sync_notes(max_age_seconds=SYNC_CACHE_TTL_SECONDS)

    if act == "related":
        note_id = str(action_value.get("note_id") or "").strip() or None
        snippet = str(action_value.get("snippet") or "").strip()
        reply = run_related_notes_card(notes=notes, note_id=note_id, snippet=snippet, top_k=3)
        append_chat_turn(chat_id, "✨ 看相关笔记", f"[{reply.title}]\n{reply.body}")
        return reply

    if act == "refresh_recall":
        raw_excl = str(action_value.get("exclude_ids") or "")
        excl_ids = {x.strip() for x in raw_excl.split(",") if x.strip()}
        reply = run_proactive_recall_card(notes=notes, exclude_note_ids=excl_ids)
        append_chat_turn(chat_id, "🎲 换一批回忆", f"[{reply.title}]\n{reply.body}")
        return reply

    if act == "stats":
        period = str(action_value.get("period") or "year").strip().lower()
        return run_stats_card(period=period, notes=notes)

    return AgentReply("chat", "", f"⚠️ 暂不支持的卡片动作：{act}")


# ---------------------------------------------------------------------------
# Unified Entry Point (Feishu IM & CLI)
# ---------------------------------------------------------------------------

_REMEMBER_RE = re.compile(r"^(?:记住|记进记忆|记进长期记忆|写入记忆)[：:\s]+(.+)$", re.DOTALL)
_RELATED_CMD_RE = re.compile(r"^(?:相关笔记|看相关笔记|找相关笔记|关联笔记)(?:[：:\s]+(.+))?$")


def handle_user_message(user_text: str, chat_id: str = "cli") -> AgentReply:
    """Route lightweight commands, stats, recall config & buttons to cards, and ALL natural questions to free-form chat."""
    text = user_text.strip()
    if not text:
        return AgentReply("card", "🧠 苹果备忘录认知搭子", _help_markdown(), "blue")

    low = text.lower()
    if low in ("help", "/help", "帮助", "怎么用", "菜单"):
        return AgentReply("card", "🧠 苹果备忘录认知搭子 · 使用说明", _help_markdown(), "blue")

    if low in ("新对话", "清空对话", "/reset", "reset"):
        clear_chat_history(chat_id)
        return AgentReply(
            "chat",
            "",
            "✅ 短期对话上下文已清空，我们开启新话题吧！（你的长期认知记忆 `user_memory.md` 和回忆设置依然保留。）",
        )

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

    if low in ("看回忆设置", "回忆设置", "回顾设置", "/recall-config"):
        cfg = load_recall_config()
        actions = [
            {"text": "🎲 抽一批回忆", "type": "primary", "value": {"action": "refresh_recall", "exclude_ids": ""}},
            {"text": "♻️ 恢复默认", "type": "default", "value": {"action": "reset_recall_config"}},
        ]
        return AgentReply(
            "card",
            "⚙️ 当前个性化回忆策略",
            format_recall_config(cfg) + "\n\n---\n💡 直接对我说例如：`这周回忆只看【读书】文件夹，每次 5 条` 即可动态修改。",
            "green",
            actions=actions,
        )

    if low in ("重置回忆设置", "回忆恢复默认", "回顾恢复默认"):
        cfg = reset_recall_config()
        return AgentReply("card", "♻️ 已恢复默认回忆策略", format_recall_config(cfg), "green")

    if low in ("同步", "刷新", "/sync", "sync"):
        notes, stats = sync_notes(force=True)
        sem_stats = sync_semantic_index(notes) if embedding_enabled() else None
        mode_desc = (
            "本地直读模式（支持高亮颜色 + 加粗识别 ⭐）"
            if stats["read_mode"] == "sqlite"
            else "AppleScript 极简模式（免磁盘权限 · 纯文字）"
        )
        lines = [
            f"✅ 已完成纯只读同步并更新每日字数账本（{stats['synced_at']}）",
            f"- 读取通道：{mode_desc}",
            f"- 总计：**{stats['total']}** 条未加密备忘录（高亮 **{stats['highlighted_notes']}** 条 / **{stats['total_highlights']}** 处｜加粗 **{stats['bold_notes']}** 条 / **{stats['total_bolds']}** 处）",
        ]
        if sem_stats:
            lines.append(
                f"- 语义向量索引：{sem_stats.get('engine')}（总片段 {sem_stats.get('total_chunks')}，本次新增向量 {sem_stats.get('embedded_new')}）"
            )
        lines.extend(["", "**各文件夹数量：**"])
        for fname, cnt in sorted(stats["folders"].items(), key=lambda x: -x[1]):
            lines.append(f"- `{fname}`：{cnt} 条")
        return AgentReply("card", "🔄 备忘录同步完成", "\n".join(lines), "green")

    if low in ("文件夹", "目录", "/folders"):
        notes, stats = sync_notes(max_age_seconds=SYNC_CACHE_TTL_SECONDS)
        return AgentReply(
            "card",
            "📂 备忘录全局概览",
            build_global_stats(notes, read_mode=stats["read_mode"]),
            "blue",
        )

    notes, stats = sync_notes(max_age_seconds=SYNC_CACHE_TTL_SECONDS)

    # Heatmap & minimalist recording statistics
    stats_period = detect_stats_period(text)
    if stats_period:
        return run_stats_card(period=stats_period, notes=notes)

    # Natural-language recall configuration ("这周回忆只看【读书】文件夹，每次 5 条")
    if looks_like_recall_config_request(text):
        folders = sorted({n.folder for n in notes})
        return handle_recall_config_message(text, folders=folders)

    # Explicit related notes query ("看相关笔记" or "相关笔记：xxx")
    rel_match = _RELATED_CMD_RE.match(text)
    if rel_match:
        q = (rel_match.group(1) or "").strip()
        reply = run_related_notes_card(notes=notes, query_text=q, top_k=3)
        append_chat_turn(chat_id, text, f"[{reply.title}]\n{reply.body}")
        return reply

    # Explicit one-word triggers for flomo-style interactive recall & weekly summary cards
    if text in ("回忆", "回顾", "每日回顾", "随机回忆", "/recall"):
        reply = run_proactive_recall_card(notes=notes)
        append_chat_turn(chat_id, text, f"[{reply.title}]\n{reply.body}")
        return reply

    if text in ("周报", "本周总结", "/summary"):
        reply = run_periodic_summary_card(days=WEEKLY_SUMMARY_DAYS, notes=notes, attach_heatmap=True)
        append_chat_turn(chat_id, text, f"[{reply.title}]\n{reply.body}")
        return reply

    # Everything else -> TRUE free-form multi-turn cognitive partner!
    answer = chat_with_notes(text, chat_id=chat_id, notes=notes, read_mode=stats["read_mode"])
    return AgentReply("chat", "", answer, "blue")


def _help_markdown() -> str:
    return (
        "你照旧在 **苹果备忘录** 里随手记，整理、回忆、关联洞见与可视化全交给我 👇\n\n"
        "💬 **自由对话（不套模板 · 支持连续追问）**\n"
        "- `我有几条高亮/加粗笔记？分布在哪几个文件夹？`\n"
        "- `总结 2026 年文件夹最近一周的重大事项，分析一下趋势`\n"
        "- `帮我从没标重点的笔记里，挖一挖我忽略的好想法`\n"
        "- 随时动态调回忆规则：`这周回忆只看【读书】文件夹，每次 5 条`\n\n"
        "⚡ **快捷卡片与可视化**\n"
        "- `回忆` → 间隔回顾 + 高亮/加粗优先卡片（底部带 `✨看相关笔记` / `🎲换一批` / `📌记住这条`）\n"
        "- `看热力图` / `看本月统计` / `看季度热力图` → 极简高清热力图 + 月度活跃趋势\n"
        "- `相关笔记：主题词` → 跨时间语义串联历史碎片\n"
        "- `周报` → 近 7 天周期复盘 + 本月热力图\n"
        "- `看回忆设置` / `记住：xxx` / `看记忆` / `新对话` / `同步`\n\n"
        "🔒 *全部备忘录纯只读，数据、索引与记忆 100% 留在你的 Mac mini 本地 `data/` 目录。*"
    )
