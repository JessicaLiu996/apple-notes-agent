from __future__ import annotations

import argparse

from agent import handle_user_message, run_periodic_summary, run_proactive_recall
from config import RECALL_COUNT, WEEKLY_SUMMARY_DAYS
from memory_store import load_user_memory
from notes_reader import sync_notes


def main() -> int:
    parser = argparse.ArgumentParser(description="Apple Notes Cognitive Agent CLI (v2)")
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

    p_ask = sub.add_parser("ask", help="Ask any free-form question locally (uses local chat memory)")
    p_ask.add_argument("query", nargs="+", help="Your question in natural language")

    sub.add_parser("chat", help="Interactive multi-turn chat in terminal")
    sub.add_parser("memory", help="Show local long-term user_memory.md")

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

    if args.cmd == "memory":
        print("\n" + load_user_memory() + "\n")
        return 0

    if args.cmd == "ask":
        query_text = " ".join(args.query)
        reply = handle_user_message(query_text, chat_id="cli")
        if reply.title:
            print(f"\n=== {reply.title} ===\n")
        print(reply.body + "\n")
        return 0

    if args.cmd == "chat":
        print("🧠 苹果备忘录认知搭子（终端多轮对话，输入 exit 退出，输入 新对话 清空上下文）\n")
        while True:
            try:
                user_in = input("你 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in:
                continue
            if user_in.lower() in ("exit", "quit", "q"):
                break
            reply = handle_user_message(user_in, chat_id="cli")
            header = f"\n[{reply.title}]\n" if reply.title else "\n"
            print(f"{header}{reply.body}\n")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
