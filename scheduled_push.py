from __future__ import annotations

import argparse
import sys

from agent import run_periodic_summary, run_proactive_recall
from config import FEISHU_USER_OPEN_ID, RECALL_COUNT, WEEKLY_SUMMARY_DAYS
from feishu_bot import send_dm_card


def main() -> int:
    parser = argparse.ArgumentParser(description="Apple Notes Agent proactive Feishu push")
    parser.add_argument(
        "--mode",
        choices=["recall", "summary"],
        required=True,
        help="recall = daily random memory recall; summary = periodic summary",
    )
    parser.add_argument("--days", type=int, default=WEEKLY_SUMMARY_DAYS, help="Days for summary mode")
    parser.add_argument("--count", type=int, default=RECALL_COUNT, help="Number of notes for recall mode")
    parser.add_argument("--folder", type=str, default=None, help="Optional folder name filter")
    parser.add_argument("--dry-run", action="store_true", help="Print to terminal without pushing to Feishu")
    args = parser.parse_args()

    if args.mode == "recall":
        title, body = run_proactive_recall(count=args.count, folder_hint=args.folder)
        color = "orange"
    else:
        title, body = run_periodic_summary(days=args.days, folder_hint=args.folder)
        color = "wathet"

    if args.dry_run:
        print(f"=== {title} ===\n")
        print(body)
        return 0

    if not FEISHU_USER_OPEN_ID:
        print("错误：请先在 .env 中填写 FEISHU_USER_OPEN_ID（或加 --dry-run 本地预览）。", file=sys.stderr)
        return 1

    ok = send_dm_card(FEISHU_USER_OPEN_ID, title, body, color=color)
    if ok:
        print(f"已推送到飞书：{title}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
