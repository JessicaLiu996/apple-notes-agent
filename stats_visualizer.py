from __future__ import annotations

import calendar
import os
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from config import CHARTS_DIR, DAILY_ACTIVITY_PATH, DATA_DIR

_MPL_DIR = DATA_DIR / ".mplconfig"
_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))

import matplotlib

matplotlib.use("Agg")  # Headless rendering for Mac mini launchd daemon

import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from notes_reader import Note, load_daily_activity, update_daily_activity

# Flomo-inspired minimalist green scale
_PALETTE = [
    "#EFEFEF",  # Level 0: inactive
    "#C8EEDB",  # Level 1: light activity / edit-only
    "#7CD8A9",  # Level 2: moderate words
    "#33B675",  # Level 3: high words
    "#137E49",  # Level 4: peak words
]

_BG_COLOR = "#FFFFFF"
_TEXT_PRIMARY = "#1A1D1F"
_TEXT_SECONDARY = "#6F767E"
_ACCENT_GREEN = "#26A96C"
_GRID_COLOR = "#F0F2F5"

_FONT_CONFIGURED = False


def _configure_cjk_font() -> None:
    global _FONT_CONFIGURED
    if _FONT_CONFIGURED:
        return
    preferred = [
        "PingFang SC",
        "Hiragino Sans GB",
        "STHeiti",
        "Heiti SC",
        "Songti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = [name for name in preferred if name in available]
    if not chosen:
        chosen = ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    _FONT_CONFIGURED = True


@dataclass
class StatsReport:
    period: str  # "year" | "quarter" | "month"
    title: str
    image_path: Path
    active_days: int
    total_words: int
    max_day_words: int
    max_day_date: str
    current_streak: int
    ledger_start_date: str
    summary_markdown: str


def detect_stats_period(text: str) -> str | None:
    """Detect whether a user message asks for a heatmap / recording stats chart."""
    t = text.strip().lower()
    if len(t) > 60:
        return None
    if not re.search(r"(热力图|记录统计|写作统计|活跃趋势|本月统计|月度统计|季度统计|年度统计|今年统计|看统计|数据统计)", t):
        return None
    if any(k in t for k in ("本月", "这个月", "月度", "近30天", "30天", "一月")):
        return "month"
    if any(k in t for k in ("季度", "本季", "近90天", "90天", "三个月", "3个月")):
        return "quarter"
    return "year"


def _compute_thresholds(nonzero_words: list[int]) -> tuple[float, float, float]:
    """Adaptive thresholds so the 4 green intensities stay visually balanced for any writing volume."""
    if not nonzero_words:
        return (50.0, 200.0, 600.0)
    arr = np.asarray(nonzero_words, dtype=float)
    q1 = float(np.percentile(arr, 30))
    q2 = float(np.percentile(arr, 65))
    q3 = float(np.percentile(arr, 88))
    # Ensure strictly increasing thresholds even with uniform small data
    t1 = max(20.0, q1)
    t2 = max(t1 + 40.0, q2)
    t3 = max(t2 + 80.0, q3)
    return (t1, t2, t3)


def _color_level(words: int, edited: int, thresholds: tuple[float, float, float]) -> int:
    if words <= 0 and edited <= 0:
        return 0
    if words <= 0 and edited > 0:
        return 1
    t1, t2, t3 = thresholds
    if words <= t1:
        return 1
    if words <= t2:
        return 2
    if words <= t3:
        return 3
    return 4


def _compute_streak(days_map: dict[str, dict[str, Any]], today: date) -> int:
    streak = 0
    cursor = today
    # Allow streak to continue if user hasn't written yet today but wrote yesterday
    today_entry = days_map.get(today.isoformat(), {})
    if int(today_entry.get("added_words", 0)) <= 0 and int(today_entry.get("edited_notes", 0)) <= 0:
        cursor = today - timedelta(days=1)

    while True:
        entry = days_map.get(cursor.isoformat(), {})
        if int(entry.get("added_words", 0)) > 0 or int(entry.get("edited_notes", 0)) > 0:
            streak += 1
            cursor -= timedelta(days=1)
        else:
            break
    return streak


def _draw_kpi_header(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    kpis: list[tuple[str, str]],
) -> None:
    fig.text(0.05, 0.935, title, fontsize=17, fontweight=600, color=_TEXT_PRIMARY)
    fig.text(0.05, 0.898, subtitle, fontsize=9.5, color=_TEXT_SECONDARY)

    n = len(kpis)
    left = 0.05
    span = 0.90
    step = span / max(n, 1)
    for idx, (val, label) in enumerate(kpis):
        x = left + idx * step
        fig.text(x, 0.822, val, fontsize=19, fontweight=600, color=_TEXT_PRIMARY)
        fig.text(x, 0.785, label, fontsize=9.5, color=_TEXT_SECONDARY)


def _draw_legend(ax: plt.Axes, x_right: float, y_pos: float, box_w: float, box_h: float) -> None:
    ax.text(x_right - 7.4 * box_w, y_pos + box_h * 0.45, "少", fontsize=8.5, color=_TEXT_SECONDARY, va="center", ha="right")
    for i, col in enumerate(_PALETTE):
        rect = patches.FancyBboxPatch(
            (x_right - (6.8 - i * 1.25) * box_w, y_pos),
            box_w * 0.95,
            box_h * 0.95,
            boxstyle="round,pad=0.02,rounding_size=0.18",
            facecolor=col,
            edgecolor="none",
        )
        ax.add_patch(rect)
    ax.text(x_right - 0.3 * box_w, y_pos + box_h * 0.45, "多", fontsize=8.5, color=_TEXT_SECONDARY, va="center", ha="left")


def _render_grid_heatmap_and_trend(
    days_map: dict[str, dict[str, Any]],
    start_day: date,
    end_day: date,
    period: str,
    title: str,
    subtitle: str,
    out_path: Path,
    kpis: list[tuple[str, str]],
    months_to_show: int,
) -> None:
    _configure_cjk_font()

    # Align grid start to Monday so rows are Mon(0)..Sun(6)
    grid_start = start_day - timedelta(days=start_day.weekday())
    total_grid_days = (end_day - grid_start).days + 1
    num_weeks = (total_grid_days + 6) // 7

    # Compute adaptive word thresholds inside [start_day, end_day]
    nonzero_words: list[int] = []
    cur = start_day
    while cur <= end_day:
        w = int(days_map.get(cur.isoformat(), {}).get("added_words", 0))
        if w > 0:
            nonzero_words.append(w)
        cur += timedelta(days=1)
    thresholds = _compute_thresholds(nonzero_words)

    fig_w = 12.2 if period == "year" else 9.6
    fig_h = 6.9
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=180, facecolor=_BG_COLOR)

    _draw_kpi_header(fig, title, subtitle, kpis)

    # --- Panel 1: Minimalist Heatmap Grid ---
    ax_hm = fig.add_axes([0.07, 0.45, 0.88, 0.29])
    ax_hm.set_facecolor(_BG_COLOR)

    seen_months: set[tuple[int, int]] = set()
    month_labels: list[tuple[int, str]] = []

    for col_idx in range(num_weeks):
        for row_idx in range(7):
            day = grid_start + timedelta(days=col_idx * 7 + row_idx)
            if day < start_day or day > end_day:
                continue
            ym = (day.year, day.month)
            if ym not in seen_months and day.day <= 7:
                seen_months.add(ym)
                month_labels.append((col_idx, f"{day.month}月"))

            entry = days_map.get(day.isoformat(), {})
            words = int(entry.get("added_words", 0))
            edited = int(entry.get("edited_notes", 0))
            lvl = _color_level(words, edited, thresholds)

            y = 6 - row_idx  # Monday on top, Sunday at bottom
            rect = patches.FancyBboxPatch(
                (col_idx + 0.12, y + 0.12),
                0.76,
                0.76,
                boxstyle="round,pad=0.02,rounding_size=0.18",
                facecolor=_PALETTE[lvl],
                edgecolor="none",
            )
            ax_hm.add_patch(rect)

    # Weekday labels (Mon, Wed, Fri, Sun)
    for row_idx, label in [(0, "一"), (2, "三"), (4, "五"), (6, "日")]:
        ax_hm.text(-0.6, 6 - row_idx + 0.5, label, fontsize=8.5, color=_TEXT_SECONDARY, ha="right", va="center")

    # Month labels above grid
    for col_idx, m_label in month_labels:
        ax_hm.text(col_idx + 0.1, 7.35, m_label, fontsize=8.8, color=_TEXT_SECONDARY, ha="left", va="bottom")

    _draw_legend(ax_hm, x_right=float(num_weeks), y_pos=-1.15, box_w=0.95 if period == "year" else 0.55, box_h=0.75)

    ax_hm.set_xlim(-1.2, num_weeks + 0.6)
    ax_hm.set_ylim(-1.6, 8.2)
    ax_hm.axis("off")

    # --- Panel 2: Monthly Active Trend Bar Chart ---
    ax_bar = fig.add_axes([0.07, 0.10, 0.88, 0.28])
    ax_bar.set_facecolor(_BG_COLOR)

    month_keys: list[tuple[int, int]] = []
    y_cur, m_cur = end_day.year, end_day.month
    for _ in range(months_to_show):
        month_keys.append((y_cur, m_cur))
        m_cur -= 1
        if m_cur == 0:
            m_cur = 12
            y_cur -= 1
    month_keys.reverse()

    bar_labels: list[str] = []
    bar_words: list[int] = []
    bar_days: list[int] = []
    for yr, mo in month_keys:
        prefix = f"{yr:04d}-{mo:02d}-"
        m_words = 0
        m_active = 0
        for d_key, entry in days_map.items():
            if d_key.startswith(prefix):
                w = int(entry.get("added_words", 0))
                e = int(entry.get("edited_notes", 0))
                m_words += w
                if w > 0 or e > 0:
                    m_active += 1
        bar_labels.append(f"{mo}月" if yr == end_day.year else f"{str(yr)[2:]}/{mo}月")
        bar_words.append(m_words)
        bar_days.append(m_active)

    x_pos = np.arange(len(bar_labels))
    bar_colors = [_ACCENT_GREEN if i == len(bar_labels) - 1 else "#8ADDB2" for i in range(len(bar_labels))]
    bars = ax_bar.bar(x_pos, bar_words, width=0.52, color=bar_colors, edgecolor="none", zorder=3)

    max_bw = max(bar_words) if bar_words else 1
    ax_bar.set_ylim(0, max(max_bw * 1.28, 100))
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(bar_labels, fontsize=9.2, color=_TEXT_SECONDARY)
    ax_bar.yaxis.grid(True, color=_GRID_COLOR, linewidth=0.9, zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_visible(False)
    ax_bar.spines["bottom"].set_color("#E4E7EC")
    ax_bar.tick_params(axis="y", labelsize=8.5, colors=_TEXT_SECONDARY, length=0)
    ax_bar.tick_params(axis="x", length=0, pad=6)
    ax_bar.set_title("月度新增字数趋势", loc="left", fontsize=11, fontweight=600, color=_TEXT_PRIMARY, pad=10)

    for rect_bar, w_val, d_cnt in zip(bars, bar_words, bar_days):
        if w_val > 0 or d_cnt > 0:
            label_txt = f"{w_val:,}字\n({d_cnt}天)" if months_to_show <= 6 else f"{w_val:,}"
            ax_bar.text(
                rect_bar.get_x() + rect_bar.get_width() / 2,
                rect_bar.get_height() + max(max_bw * 0.03, 5),
                label_txt,
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=_TEXT_SECONDARY,
            )

    fig.text(
        0.95,
        0.02,
        "颜色深浅 = 当日新增字数 · 苹果备忘录纯只读统计",
        fontsize=8,
        color="#9AA1A9",
        ha="right",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=_BG_COLOR)
    plt.close(fig)


def _render_month_chart(
    days_map: dict[str, dict[str, Any]],
    year: int,
    month: int,
    today: date,
    title: str,
    subtitle: str,
    out_path: Path,
    kpis: list[tuple[str, str]],
) -> None:
    _configure_cjk_font()

    _, num_days = calendar.monthrange(year, month)
    daily_words: list[int] = []
    daily_edits: list[int] = []
    for d in range(1, num_days + 1):
        key = f"{year:04d}-{month:02d}-{d:02d}"
        entry = days_map.get(key, {})
        daily_words.append(int(entry.get("added_words", 0)))
        daily_edits.append(int(entry.get("edited_notes", 0)))

    thresholds = _compute_thresholds([w for w in daily_words if w > 0])

    fig = plt.figure(figsize=(10.2, 6.8), dpi=180, facecolor=_BG_COLOR)
    _draw_kpi_header(fig, title, subtitle, kpis)

    # --- Left/Top Panel: Monthly Calendar Heatmap ---
    ax_cal = fig.add_axes([0.05, 0.14, 0.38, 0.56])
    ax_cal.set_facecolor(_BG_COLOR)
    ax_cal.set_title("本月记录日历", loc="left", fontsize=11, fontweight=600, color=_TEXT_PRIMARY, pad=10)

    weekdays = ["一", "二", "三", "四", "五", "六", "日"]
    for idx, wd in enumerate(weekdays):
        ax_cal.text(idx + 0.5, 6.35, wd, ha="center", va="center", fontsize=9, color=_TEXT_SECONDARY)

    first_wd = date(year, month, 1).weekday()  # Mon=0..Sun=6
    for d in range(1, num_days + 1):
        slot = first_wd + (d - 1)
        row = slot // 7
        col = slot % 7
        y = 5 - row
        w = daily_words[d - 1]
        e = daily_edits[d - 1]
        lvl = _color_level(w, e, thresholds)
        is_future = date(year, month, d) > today
        fc = "#F7F8FA" if is_future else _PALETTE[lvl]
        txt_color = "#FFFFFF" if lvl >= 3 else (_TEXT_PRIMARY if not is_future else "#C4C9D0")

        rect = patches.FancyBboxPatch(
            (col + 0.08, y + 0.08),
            0.84,
            0.84,
            boxstyle="round,pad=0.02,rounding_size=0.18",
            facecolor=fc,
            edgecolor="none",
        )
        ax_cal.add_patch(rect)
        ax_cal.text(col + 0.5, y + 0.5, str(d), ha="center", va="center", fontsize=9.2, color=txt_color, fontweight="medium")

    ax_cal.set_xlim(0, 7)
    ax_cal.set_ylim(-0.2, 6.8)
    ax_cal.axis("off")

    # --- Right Panel: Daily Added Words Bar Chart ---
    ax_bar = fig.add_axes([0.48, 0.16, 0.47, 0.52])
    ax_bar.set_facecolor(_BG_COLOR)
    ax_bar.set_title("每日新增字数分布", loc="left", fontsize=11, fontweight=600, color=_TEXT_PRIMARY, pad=10)

    x_days = np.arange(1, num_days + 1)
    bar_colors = [_ACCENT_GREEN if w > 0 else "#EFEFEF" for w in daily_words]
    ax_bar.bar(x_days, daily_words, width=0.62, color=bar_colors, zorder=3)

    max_w = max(daily_words) if daily_words else 1
    ax_bar.set_ylim(0, max(max_w * 1.22, 100))
    tick_days = [1, 5, 10, 15, 20, 25, num_days]
    ax_bar.set_xticks(tick_days)
    ax_bar.set_xticklabels([f"{d}日" for d in tick_days], fontsize=8.8, color=_TEXT_SECONDARY)
    ax_bar.yaxis.grid(True, color=_GRID_COLOR, linewidth=0.9, zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_visible(False)
    ax_bar.spines["bottom"].set_color("#E4E7EC")
    ax_bar.tick_params(axis="y", labelsize=8.5, colors=_TEXT_SECONDARY, length=0)
    ax_bar.tick_params(axis="x", length=0, pad=6)

    fig.text(
        0.95,
        0.03,
        "颜色深浅 = 当日新增字数 · 苹果备忘录纯只读统计",
        fontsize=8,
        color="#9AA1A9",
        ha="right",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=_BG_COLOR)
    plt.close(fig)


def generate_stats_chart(
    period: str = "year",
    notes: list[Note] | None = None,
    activity_path: Path = DAILY_ACTIVITY_PATH,
    charts_dir: Path = CHARTS_DIR,
    today: date | None = None,
) -> StatsReport:
    """
    Generate a clean minimalist PNG chart for 'year', 'quarter', or 'month'
    from data/daily_activity.json.
    """
    ref_today = today or date.today()
    ledger = load_daily_activity(activity_path)
    if not ledger.get("days") and notes:
        ledger = update_daily_activity(notes, today_str=ref_today.isoformat(), path=activity_path)

    days_map: dict[str, dict[str, Any]] = ledger.get("days", {})
    ledger_start = str(ledger.get("ledger_start_date") or ref_today.isoformat())

    norm_period = period if period in ("year", "quarter", "month") else "year"
    if norm_period == "month":
        start_day = ref_today.replace(day=1)
        end_day = ref_today
        title = f"{ref_today.year}年{ref_today.month}月 · 备忘录记录统计"
        subtitle = f"统计区间：{start_day.isoformat()} 至 {end_day.isoformat()}（按每日新增字数着色）"
    elif norm_period == "quarter":
        start_day = ref_today - timedelta(days=89)
        end_day = ref_today
        title = "近一季度（90天）· 备忘录热力图与趋势"
        subtitle = f"统计区间：{start_day.isoformat()} 至 {end_day.isoformat()}（按每日新增字数着色）"
    else:
        start_day = ref_today - timedelta(days=364)
        end_day = ref_today
        title = "近一年 · 备忘录记录热力图与月度趋势"
        subtitle = f"统计区间：{start_day.isoformat()} 至 {end_day.isoformat()}（按每日新增字数着色）"

    active_days = 0
    total_words = 0
    max_day_words = 0
    max_day_date = "—"
    cur = start_day
    while cur <= end_day:
        d_str = cur.isoformat()
        entry = days_map.get(d_str, {})
        w = int(entry.get("added_words", 0))
        e = int(entry.get("edited_notes", 0))
        if w > 0 or e > 0:
            active_days += 1
        total_words += w
        if w > max_day_words:
            max_day_words = w
            max_day_date = d_str
        cur += timedelta(days=1)

    streak = _compute_streak(days_map, ref_today)
    kpis = [
        (f"{active_days}", "记录天数"),
        (f"{total_words:,}", "新增字数"),
        (f"{max_day_words:,}", f"单日最高 ({max_day_date[5:] if len(max_day_date) == 10 else max_day_date})"),
        (f"{streak} 天", "当前连续"),
    ]

    out_path = charts_dir / f"heatmap_{norm_period}_{ref_today.isoformat()}.png"
    if norm_period == "month":
        _render_month_chart(
            days_map=days_map,
            year=ref_today.year,
            month=ref_today.month,
            today=ref_today,
            title=title,
            subtitle=subtitle,
            out_path=out_path,
            kpis=kpis,
        )
    elif norm_period == "quarter":
        _render_grid_heatmap_and_trend(
            days_map=days_map,
            start_day=start_day,
            end_day=end_day,
            period="quarter",
            title=title,
            subtitle=subtitle,
            out_path=out_path,
            kpis=kpis,
            months_to_show=3,
        )
    else:
        _render_grid_heatmap_and_trend(
            days_map=days_map,
            start_day=start_day,
            end_day=end_day,
            period="year",
            title=title,
            subtitle=subtitle,
            out_path=out_path,
            kpis=kpis,
            months_to_show=12,
        )

    summary_md = (
        f"**{title}**\n"
        f"- 记录天数：**{active_days}** 天（当前连续 **{streak}** 天）\n"
        f"- 新增字数：**{total_words:,}** 字（单日最高 **{max_day_words:,}** 字 · {max_day_date}）\n"
        f"- 💡 自 `{ledger_start}` 起启用每日增量账本，重复追加同一篇笔记也能按天精准计字。"
    )

    return StatsReport(
        period=norm_period,
        title=title,
        image_path=out_path,
        active_days=active_days,
        total_words=total_words,
        max_day_words=max_day_words,
        max_day_date=max_day_date,
        current_streak=streak,
        ledger_start_date=ledger_start,
        summary_markdown=summary_md,
    )
