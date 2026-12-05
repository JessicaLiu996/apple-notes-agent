from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent
import feishu_bot
from notes_reader import Note, count_words, decode_notestore_zdata, update_daily_activity
from recall_manager import (
    apply_recall_config_patch,
    load_recall_config,
    looks_like_recall_config_request,
    pick_recall_candidates,
)
from semantic_index import chunk_note, find_related_for_note, search_semantic_chunks
from stats_visualizer import detect_stats_period, generate_stats_chart


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _proto_varint(field_num: int, val: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _proto_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _build_synthetic_zdata(text: str, runs: list[dict[str, int]]) -> bytes:
    """Build a valid gzipped NoteStoreProto payload with length, para_style, fontHints, and emphasisStyle."""
    note_fields = _proto_bytes(2, text.encode("utf-8"))
    for r in runs:
        run_b = _proto_varint(1, r["len"])
        if "para_style" in r:
            run_b += _proto_bytes(2, _proto_varint(1, r["para_style"]))
        if "font_hints" in r:
            run_b += _proto_varint(5, r["font_hints"])
        if "emphasis" in r:
            run_b += _proto_varint(14, r["emphasis"])
        note_fields += _proto_bytes(5, run_b)
    doc = _proto_bytes(3, note_fields)
    root = _proto_bytes(2, doc)
    return gzip.compress(root)


class TestAppleNotesAgentV3(unittest.TestCase):
    def test_protobuf_decodes_highlights_and_bolds_without_false_merging(self) -> None:
        # Layout: Title (para_style=0, bold) + "\n" + hl1 + " 普通文字 " + hl2 (same color!) + "\n" + bold_body
        title = "读书标题"
        hl1 = "第一句粉色高亮"
        mid = "中间普通字"
        hl2 = "第二句粉色高亮"
        bold_seg = "核心加粗洞察"
        text = f"{title}\n{hl1}{mid}{hl2}\n{bold_seg}"

        def u16len(s: str) -> int:
            return len(s.encode("utf-16-le")) // 2

        zdata = _build_synthetic_zdata(
            text,
            [
                {"len": u16len(title), "para_style": 0, "font_hints": 1},  # title bold -> should be skipped
                {"len": u16len("\n")},
                {"len": u16len(hl1), "emphasis": 2},
                {"len": u16len(mid)},
                {"len": u16len(hl2), "emphasis": 2},
                {"len": u16len("\n")},
                {"len": u16len(bold_seg), "font_hints": 1},
            ],
        )

        body, highlights, bolds = decode_notestore_zdata(zdata)
        self.assertEqual(body, text)
        # Non-contiguous same-color highlights MUST stay separate (fixes v2 merge bug)
        self.assertEqual(
            highlights,
            [
                {"color": "粉色", "text": hl1},
                {"color": "粉色", "text": hl2},
            ],
        )
        # Body bold extracted, title bold excluded
        self.assertEqual(bolds, [bold_seg])

    def test_daily_activity_ledger_tracks_repeated_edits_to_same_note(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "daily_activity.json"
            n1 = Note(
                id="note-living-1",
                title="读书笔记",
                folder="读书",
                created_at="2026-11-20T08:00:00+00:00",
                modified_at="2026-12-01T08:00:00+00:00",
                body="第一段初始想法记录",
            )
            # Day 1 cold start
            update_daily_activity([n1], today_str="2026-12-01", path=ledger_path)

            # Day 2: append new line to the SAME note
            n1_day2 = Note(
                id="note-living-1",
                title="读书笔记",
                folder="读书",
                created_at="2026-11-20T08:00:00+00:00",
                modified_at="2026-12-02T09:00:00+00:00",
                body="第一段初始想法记录\n第二天又新增了一段很有价值的思考",
            )
            update_daily_activity([n1_day2], today_str="2026-12-02", path=ledger_path)

            # Day 4: delete first line AND add a brand new line on the SAME note
            n1_day4 = Note(
                id="note-living-1",
                title="读书笔记",
                folder="读书",
                created_at="2026-11-20T08:00:00+00:00",
                modified_at="2026-12-04T10:00:00+00:00",
                body="第二天又新增了一段很有价值的思考\n第四天删掉旧草稿并补充了全新复盘内容",
            )
            ledger = update_daily_activity([n1_day4], today_str="2026-12-04", path=ledger_path)

            days = ledger["days"]
            self.assertEqual(days["2026-12-01"]["added_words"], count_words("第一段初始想法记录"))
            self.assertEqual(days["2026-12-02"]["added_words"], count_words("第二天又新增了一段很有价值的思考"))
            self.assertEqual(days["2026-12-04"]["added_words"], count_words("第四天删掉旧草稿并补充了全新复盘内容"))
            self.assertTrue(days["2026-12-02"]["exact"])
            self.assertTrue(days["2026-12-04"]["exact"])

    def test_semantic_index_chunking_and_bm25_related_notes(self) -> None:
        now_iso = "2026-12-01T08:00:00+00:00"
        notes = [
            Note(
                id="n1",
                title="产品增长思考",
                folder="工作",
                created_at="2026-06-01T08:00:00+00:00",
                modified_at=now_iso,
                body="留存率比拉新更重要，核心是让用户第一周就形成复访习惯。\n\n低摩擦记录是留存关键。",
                highlights=[{"color": "粉色", "text": "留存率比拉新更重要"}],
            ),
            Note(
                id="n2",
                title="Flomo 启发",
                folder="读书",
                created_at="2026-09-01T08:00:00+00:00",
                modified_at="2026-09-02T08:00:00+00:00",
                body="工具产品想要高留存，必须降低记录摩擦，并靠每日回顾建立复访习惯。",
            ),
            Note(
                id="n3",
                title="周末菜谱",
                folder="生活",
                created_at="2026-10-01T08:00:00+00:00",
                modified_at="2026-10-01T08:00:00+00:00",
                body="番茄炒蛋要放一点白糖提鲜，葱花最后下锅。",
            ),
        ]

        chunks = chunk_note(notes[0])
        self.assertGreaterEqual(len(chunks), 1)
        self.assertTrue(any(c.has_highlight for c in chunks))

        with patch("semantic_index.EMBEDDING_API_KEY", ""):
            matches, engine = find_related_for_note(notes[0], notes, top_k=2)
            self.assertEqual(engine, "bm25_fallback")
            self.assertTrue(matches)
            self.assertEqual(matches[0].note.id, "n2")

            q_matches, _ = search_semantic_chunks("番茄炒蛋怎么做", notes, top_k=1)
            self.assertEqual(q_matches[0].note.id, "n3")

    def test_recall_manager_spaced_repetition_cooldown_and_dynamic_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "recall_config.json"
            hist_path = Path(tmp) / "recall_history.json"
            now = datetime(2026, 12, 5, 13, 0, tzinfo=timezone.utc)

            # Natural language intent gate
            self.assertTrue(looks_like_recall_config_request("这周回忆只看【读书】文件夹，每次 5 条"))
            self.assertFalse(looks_like_recall_config_request("总结一下我最近读书的感想"))

            # Apply patch with 7-day expiry
            cfg = apply_recall_config_patch(
                {"folders": ["读书"], "count": 2, "duration_days": 7},
                available_folders=["读书", "工作", "生活"],
                path=cfg_path,
                today=date(2026, 12, 5),
            )
            self.assertEqual(cfg.folders, ["读书"])
            self.assertEqual(cfg.count, 2)
            self.assertEqual(cfg.expires_at, "2026-12-12")

            # After expiry date -> auto-reverts to defaults
            expired_cfg = load_recall_config(path=cfg_path, today=date(2026, 12, 20))
            self.assertEqual(expired_cfg.folders, [])

            # Re-apply active config and test spaced repetition + cooldown
            apply_recall_config_patch(
                {"folders": ["读书"], "count": 1, "cooldown_days": 14},
                available_folders=["读书", "工作"],
                path=cfg_path,
                today=date(2026, 12, 5),
            )
            notes = [
                Note(
                    id="read-180d-hl",
                    title="金钱心理学摘录",
                    folder="读书",
                    created_at=(now - timedelta(days=180)).isoformat(),
                    modified_at=(now - timedelta(days=180)).isoformat(),
                    body="最难的理财技能是适可而止，复利需要足够长的时间窗口。",
                    highlights=[{"color": "橙色", "text": "最难的理财技能是适可而止"}],
                ),
                Note(
                    id="read-30d-bold",
                    title="纳瓦尔宝典",
                    folder="读书",
                    created_at=(now - timedelta(days=30)).isoformat(),
                    modified_at=(now - timedelta(days=30)).isoformat(),
                    body="追求财富而不是金钱或地位，杠杆来自代码和媒体。",
                    bolds=["杠杆来自代码和媒体"],
                ),
                Note(
                    id="work-note",
                    title="周会纪要",
                    folder="工作",
                    created_at=(now - timedelta(days=30)).isoformat(),
                    modified_at=(now - timedelta(days=30)).isoformat(),
                    body="本周推进核心接口联调和性能压测。",
                ),
            ]

            picks1, _ = pick_recall_candidates(
                notes, config_path=cfg_path, history_path=hist_path, now_utc=now
            )
            self.assertEqual(len(picks1), 1)
            self.assertEqual(picks1[0].note.folder, "读书")
            first_id = picks1[0].note.id

            # Second draw immediately after -> cooldown forces the OTHER 读书 note!
            picks2, _ = pick_recall_candidates(
                notes, config_path=cfg_path, history_path=hist_path, now_utc=now + timedelta(hours=1)
            )
            self.assertEqual(len(picks2), 1)
            self.assertEqual(picks2[0].note.folder, "读书")
            self.assertNotEqual(picks2[0].note.id, first_id)

    def test_heatmap_charts_render_clean_pngs(self) -> None:
        self.assertEqual(detect_stats_period("看热力图"), "year")
        self.assertEqual(detect_stats_period("看本月统计"), "month")
        self.assertEqual(detect_stats_period("看看季度热力图"), "quarter")
        self.assertIsNone(detect_stats_period("帮我总结一下工作文件夹"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "daily_activity.json"
            charts_dir = tmp_path / "charts"
            ref_today = date(2026, 12, 5)

            days = {}
            for offset in range(0, 120, 2):
                d = (ref_today - timedelta(days=offset)).isoformat()
                days[d] = {"added_words": 150 + (offset % 5) * 280, "edited_notes": 1, "note_ids": ["n1"], "exact": True}
            ledger_path.write_text(
                json.dumps({"ledger_start_date": "2026-08-01", "days": days, "note_snapshots": {}}),
                encoding="utf-8",
            )

            for period in ("month", "quarter", "year"):
                report = generate_stats_chart(
                    period=period,
                    activity_path=ledger_path,
                    charts_dir=charts_dir,
                    today=ref_today,
                )
                self.assertTrue(report.image_path.exists())
                self.assertGreater(report.image_path.stat().st_size, 10_000)
                self.assertGreater(report.active_days, 0)
                self.assertGreater(report.total_words, 0)

    def test_feishu_interactive_card_json_and_callback_response(self) -> None:
        card_str = feishu_bot.build_card_content(
            title="✨ 备忘录回忆",
            markdown_body="测试内容",
            color="orange",
            actions=[
                {"text": "✨ 看相关笔记", "type": "primary", "value": {"action": "related", "note_id": "n1"}},
                {"text": "🎲 换一批", "type": "default", "value": {"action": "refresh_recall", "exclude_ids": "n1"}},
                {"text": "📌 记住这条", "type": "default", "value": {"action": "remember", "summary": "核心认知"}},
            ],
            image_key="img_v3_mock_key",
        )
        card = json.loads(card_str)
        tags = [el["tag"] for el in card["elements"]]
        self.assertEqual(tags, ["img", "markdown", "action"])
        self.assertEqual(len(card["elements"][2]["actions"]), 3)
        self.assertEqual(card["elements"][2]["actions"][0]["value"]["action"], "related")

        # Verify P2CardActionTriggerResponse construction with lark_oapi
        resp = feishu_bot.P2CardActionTriggerResponse({"toast": {"type": "info", "content": "ok"}})
        self.assertIsNotNone(resp)

        # Verify agent.handle_card_action remember path writes local memory cleanly
        with tempfile.TemporaryDirectory() as tmp:
            mem_file = Path(tmp) / "user_memory.md"
            with patch("agent.append_user_memory", wraps=lambda s: f"- [2026-12-05] {s}"):
                reply = agent.handle_card_action({"action": "remember", "summary": "保持低摩擦记录"})
                self.assertIn("保持低摩擦记录", reply.body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
