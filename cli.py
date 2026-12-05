from __future__ import annotations

import argparse

from agent import (
    handle_user_message,
    run_periodic_summary_card,
    run_proactive_recall_card,
    run_related_notes_card,
    run_stats_card,
)
from config import WEEKLY_SUMMARY_DAYS
from memory_store import load_user_memory
from notes_reader import sync_notes
from recall_manager import format_recall_config, load_recall_config
from semantic_index import embedding_enabled, sync_semantic_index


def main() -> int:
    parser = argparse.ArgumentParser(description="Apple Notes Cognitive Agent CLI (v3)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="Read-only sync from Apple Notes + update daily word ledger & vector index")
    p_sync.add_argument("--force", action="store_true", help="Force re-read all notes")
    p_sync.add_argument(
        "--mode",
        choices=["auto", "sqlite", "applescript"],
        default=None,
        help="Override NOTES_READ_MODE for this run",
    )

    p_recall = sub.add_parser("recall", help="Preview flomo-style spaced proactive recall card")
    p_recall.add_argument("--count", type=int, default=None)
    p_recall.add_argument("--folder", type=str, default=None)

    p_rel = sub.add_parser("related", help="Find cross-time related notes for a topic or last recalled note")
    p_rel.add_argument("query", nargs="*", help="Optional topic query (leave empty to use last recalled note)")

    p_stats = sub.add_parser("stats", help="Generate minimalist heatmap + monthly active trend PNG")
    p_stats.add_argument("--period", choices=["month", "quarter", "year"], default="year")

    p_sum = sub.add_parser("summary", help="Preview periodic summary")
    p_sum.add_argument("--days", type=int, default=WEEKLY_SUMMARY_DAYS)
    p_sum.add_argument("--folder", type=str, default=None)

    p_ask = sub.add_parser("ask", help="Ask any free-form question locally (uses local chat memory)")
    p_ask.add_argument("query", nargs="+", help="Your question in natural language")

    sub.add_parser("chat", help="Interactive multi-turn chat in terminal")
    sub.add_parser("memory", help="Show local long-term user_memory.md")
    sub.add_parser("recall-config", help="Show current dynamic recall strategy")

    args = parser.parse_args()

    if args.cmd == "sync":
        notes, stats = sync_notes(force=args.force, mode=args.mode)
        print(
            f"✅ 同步完成（模式: {stats['read_mode']} · 纯只读）：共 {stats['total']} 条"
            f"（新增 {stats['added']} / 更新 {stats['updated']}，"
            f"高亮 {stats['highlighted_notes']} 条/{stats['total_highlights']} 处，"
            f"加粗 {stats['bold_notes']} 条/{stats['total_bolds']} 处）"
        )
        if embedding_enabled():
            sem = sync_semantic_index(notes)
            print(
                f"🔗 语义向量索引：{sem.get('engine')}（片段 {sem.get('total_chunks')}，"
                f"新增向量 {sem.get('embedded_new')}，已缓存 {sem.get('cached')}）"
            )
        for fname, cnt in sorted(stats["folders"].items(), key=lambda x: -x[1]):
            print(f"  - {fname}: {cnt} 条")
        return 0

    if args.cmd == "recall":
        reply = run_proactive_recall_card(count=args.count, folder_hint=args.folder)
        print(f"\n=== {reply.title} ===\n\n{reply.body}\n")
        if reply.actions:
            print("[按钮] " + " | ".join(a["text"] for a in reply.actions) + "\n")
        return 0

    if args.cmd == "related":
        q = " ".join(args.query).strip()
        reply = run_related_notes_card(query_text=q)
        print(f"\n=== {reply.title} ===\n\n{reply.body}\n")
        return 0

    if args.cmd == "stats":
        reply = run_stats_card(period=args.period)
        print(f"\n=== {reply.title} ===\n\n{reply.body}\n")
        if reply.image_path:
            print(f"🖼️ 图片已生成：{reply.image_path}\n")
        return 0

    if args.cmd == "summary":
        reply = run_periodic_summary_card(days=args.days, folder_hint=args.folder, attach_heatmap=True)
        print(f"\n=== {reply.title} ===\n\n{reply.body}\n")
        if reply.image_path:
            print(f"🖼️ 附带热力图：{reply.image_path}\n")
        return 0

    if args.cmd == "memory":
        print("\n" + load_user_memory() + "\n")
        return 0

    if args.cmd == "recall-config":
        print("\n" + format_recall_config(load_recall_config()) + "\n")
        return 0

    if args.cmd == "ask":
        query_text = " ".join(args.query)
        reply = handle_user_message(query_text, chat_id="cli")
        if reply.title:
            print(f"\n=== {reply.title} ===\n")
        print(reply.body + "\n")
        if reply.image_path:
            print(f"🖼️ 图片：{reply.image_path}\n")
        return 0

    if args.cmd == "chat":
        print("🧠 苹果备忘录认知搭子 v3（终端多轮对话，输入 exit 退出，输入 新对话 清空上下文）\n")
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
            if reply.image_path:
                print(f"🖼️ 图片：{reply.image_path}\n")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
