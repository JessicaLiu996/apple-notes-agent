from __future__ import annotations

import argparse

from agent import handle_user_message, run_periodic_summary, run_proactive_recall
from config import RECALL_COUNT, WEEKLY_SUMMARY_DAYS
from notes_reader import sync_notes


def main() -> int:
    parser = argparse.ArgumentParser(description="Apple Notes Agent local CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="Read-only sync from Apple Notes into local cache")
    p_sync.add_argument("--force", action="store_true", help="Force re-read all notes")
    p_sync.add_argument(
        "--mode",
        choices=["auto", "sqlite", "applescript"],
        default=None,
        help="Override NOTES_READ_MODE for this run",
    )

    p_recall = sub.add_parser("recall", help="Preview flomo-style proactive recall")
    p_recall.add_argument("--count", type=int, default=RECALL_COUNT)
    p_recall.add_argument("--folder", type=str, default=None)

    p_sum = sub.add_parser("summary", help="Preview periodic summary")
    p_sum.add_argument("--days", type=int, default=WEEKLY_SUMMARY_DAYS)
    p_sum.add_argument("--folder", type=str, default=None)

    p_ask = sub.add_parser("ask", help="Test natural-language IM query locally")
    p_ask.add_argument("query", nargs="+", help="Your question in natural language")

    args = parser.parse_args()

    if args.cmd == "sync":
        _, stats = sync_notes(force=args.force, mode=args.mode)
        print(
            f"✅ 同步完成（模式: {stats['read_mode']} · 纯只读）：共 {stats['total']} 条"
            f"（新增 {stats['added']} / 更新 {stats['updated']}，"
            f"含高亮笔记 {stats['highlighted_notes']} 条 / 高亮 {stats['total_highlights']} 处）"
        )
        for fname, cnt in sorted(stats["folders"].items(), key=lambda x: -x[1]):
            print(f"  - {fname}: {cnt} 条")
        return 0

    if args.cmd == "recall":
        title, body = run_proactive_recall(count=args.count, folder_hint=args.folder)
        print(f"\n=== {title} ===\n\n{body}\n")
        return 0

    if args.cmd == "summary":
        title, body = run_periodic_summary(days=args.days, folder_hint=args.folder)
        print(f"\n=== {title} ===\n\n{body}\n")
        return 0

    if args.cmd == "ask":
        query_text = " ".join(args.query)
        title, body, _ = handle_user_message(query_text)
        print(f"\n=== {title} ===\n\n{body}\n")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
