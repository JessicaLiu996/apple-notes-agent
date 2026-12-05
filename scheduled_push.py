from __future__ import annotations

import argparse
import sys

from agent import run_periodic_summary_card, run_proactive_recall_card, run_stats_card
from config import FEISHU_USER_OPEN_ID, WEEKLY_SUMMARY_DAYS
from feishu_bot import send_message_reply
from memory_store import append_chat_turn, load_bot_state
from notes_reader import sync_notes
from semantic_index import embedding_enabled, sync_semantic_index


def main() -> int:
    parser = argparse.ArgumentParser(description="Apple Notes Agent proactive Feishu push & daily ledger sync")
    parser.add_argument(
        "--mode",
        choices=["recall", "summary", "ledger", "stats"],
        required=True,
        help="recall = daily recall card; summary = weekly summary + heatmap; ledger = silent daily word snapshot; stats = push heatmap",
    )
    parser.add_argument("--days", type=int, default=WEEKLY_SUMMARY_DAYS, help="Days for summary mode")
    parser.add_argument("--count", type=int, default=None, help="Override note count for recall mode (defaults to recall_config.json)")
    parser.add_argument("--folder", type=str, default=None, help="Optional folder name filter")
    parser.add_argument("--period", choices=["month", "quarter", "year"], default="month", help="Heatmap period for stats mode")
    parser.add_argument("--dry-run", action="store_true", help="Print to terminal without pushing to Feishu")
    args = parser.parse_args()

    # Silent nightly snapshot mode: strictly updates daily word ledger (+ incremental vectors) without calling LLM
    if args.mode == "ledger":
        notes, stats = sync_notes(force=True)
        sem_info = sync_semantic_index(notes) if embedding_enabled() else None
        extra = f", vectors={sem_info.get('cached')}" if sem_info else ""
        print(
            f"✅ 每日静默快照完成（mode={stats['read_mode']}, total={stats['total']}, "
            f"added={stats['added']}, updated={stats['updated']}{extra}）"
        )
        return 0

    notes, _ = sync_notes(force=True)

    if args.mode == "recall":
        reply = run_proactive_recall_card(count=args.count, folder_hint=args.folder, notes=notes)
    elif args.mode == "stats":
        reply = run_stats_card(period=args.period, notes=notes)
    else:
        reply = run_periodic_summary_card(
            days=args.days,
            folder_hint=args.folder,
            notes=notes,
            attach_heatmap=True,
        )

    if args.dry_run:
        print(f"=== {reply.title} ===\n")
        print(reply.body)
        if reply.image_path:
            print(f"\n[Image] {reply.image_path}")
        if reply.actions:
            print("[Buttons] " + " | ".join(a["text"] for a in reply.actions))
        return 0

    if not FEISHU_USER_OPEN_ID:
        print("错误：请先在 .env 中填写 FEISHU_USER_OPEN_ID（或加 --dry-run 本地预览）。", file=sys.stderr)
        return 1

    ok = send_message_reply(FEISHU_USER_OPEN_ID, reply, receive_id_type="open_id")
    if ok:
        # Bridge scheduled push into the user's recent Feishu chat_id so immediate follow-up replies stay in context
        state = load_bot_state()
        last_chat_id = str(state.get("last_chat_id") or "")
        if last_chat_id:
            append_chat_turn(last_chat_id, f"[定时推送·{args.mode}]", f"[{reply.title}]\n{reply.body}")
        print(f"已推送到飞书：{reply.title}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
