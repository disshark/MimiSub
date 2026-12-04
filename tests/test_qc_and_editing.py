"""Tests for subtitle QC inspection, pro timeline editing, single-line retranslation, and APIs."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mimisub.cli.main import app as cli_app
from mimisub.models import GlossaryEntry, SubtitleSegment, SubtitleStyleConfig
from mimisub.qc import inspect_subtitles
from mimisub.server.app import create_app
from mimisub.subtitle import (
    auto_fix_overlaps,
    delete_segment,
    insert_segment_after,
    merge_with_next,
    shift_segments,
    split_segment,
    write_ass_file,
)
from mimisub.translator import MockTranslator, retranslate_single_segment
from mimisub.tui.app import MimiSubTUI

runner = CliRunner()


def test_qc_inspector_catches_all_issue_types() -> None:
    segments = [
        SubtitleSegment(
            index=1,
            start_ms=0,
            end_ms=2000,
            text_ja="フリーレン、行こう！",
            text_zh="芙里连，出发吧！",  # glossary mismatch
        ),
        SubtitleSegment(
            index=2,
            start_ms=1800,  # overlaps prev by 200ms
            end_ms=2050,  # too short (250ms)
            text_ja="うん。",
            text_zh="",  # missing translation
        ),
        SubtitleSegment(
            index=3,
            start_ms=3000,
            end_ms=13000,  # too long (10s)
            text_ja="とても長い台詞です。",
            text_zh="这是一句超级无敌长而且带有ひらがな假名残留并且远超二十八字限制的动漫字幕台词测试",
        ),
    ]
    glossary = [GlossaryEntry(src="フリーレン", dst="芙莉莲")]
    report = inspect_subtitles(segments, glossary=glossary)
    codes = {i.code for i in report.issues}

    assert report.error_count >= 2  # overlap + missing_translation
    assert "glossary_mismatch" in codes
    assert "overlap" in codes
    assert "too_short" in codes
    assert "missing_translation" in codes
    assert "too_long" in codes
    assert "untranslated_kana" in codes
    assert "line_too_long" in codes


def test_pro_timeline_editing_operations() -> None:
    base = [
        SubtitleSegment(
            index=1,
            start_ms=1000,
            end_ms=3000,
            text_ja="おはよう、今日もいい天気だね。",
            text_zh="早上好，今天天气真好啊。",
        ),
        SubtitleSegment(
            index=2,
            start_ms=2800,  # intentional overlap
            end_ms=4500,
            text_ja="早く行こう！",
            text_zh="快走吧！",
        ),
    ]

    # Auto-fix overlaps
    fixed = auto_fix_overlaps(base, min_gap_ms=40)
    assert fixed[0].end_ms <= fixed[1].start_ms
    assert inspect_subtitles(fixed).error_count == 0

    # Shift all by +500ms and -1200ms (clamped >= 0)
    shifted_fwd = shift_segments(fixed, 500)
    assert shifted_fwd[0].start_ms == 1500
    shifted_back = shift_segments(fixed, -1200)
    assert shifted_back[0].start_ms == 0

    # Insert after #1
    inserted = insert_segment_after(fixed, after_index=1)
    assert len(inserted) == 3
    assert [s.index for s in inserted] == [1, 2, 3]
    assert inserted[1].text_zh == ""

    # Delete #2
    deleted = delete_segment(inserted, 2)
    assert len(deleted) == 2
    assert deleted[1].text_zh == "快走吧！"

    # Split #1 at natural punctuation
    split_res = split_segment(deleted, 1)
    assert len(split_res) == 3
    assert split_res[0].text_zh == "早上好，"
    assert split_res[1].text_zh == "今天天气真好啊。"
    assert split_res[0].end_ms <= split_res[1].start_ms

    # Merge #1 and #2 back
    merged = merge_with_next(split_res, 1)
    assert len(merged) == 2
    assert "早上好" in merged[0].text_zh and "今天天气真好啊" in merged[0].text_zh


def test_single_line_retranslation_only_changes_target_line() -> None:
    segs = [
        SubtitleSegment(
            index=1, start_ms=0, end_ms=1000, text_ja="おはよう", text_zh="原始第一句"
        ),
        SubtitleSegment(
            index=2, start_ms=1100, end_ms=2200, text_ja="フリーレン", text_zh="旧译文"
        ),
        SubtitleSegment(
            index=3, start_ms=2300, end_ms=3400, text_ja="ありがとう", text_zh="原始第三句"
        ),
    ]
    updated = retranslate_single_segment(
        segs,
        target_index=2,
        translator=MockTranslator(prefix="【新】"),
        glossary=[GlossaryEntry(src="フリーレン", dst="芙莉莲")],
    )
    assert updated[0].text_zh == "原始第一句"
    assert updated[1].text_zh == "【新】芙莉莲"
    assert updated[2].text_zh == "原始第三句"


def test_cli_qc_and_shift_and_server_import_qc_retranslate_line(tmp_path: Path) -> None:
    sub_file = tmp_path / "ep01.bilingual.ass"
    write_ass_file(
        [
            SubtitleSegment(
                index=1, start_ms=1000, end_ms=2500, text_ja="おはよう", text_zh="早安"
            ),
            SubtitleSegment(index=2, start_ms=2200, end_ms=3500, text_ja="行こう", text_zh="走吧"),
        ],
        sub_file,
        style_cfg=SubtitleStyleConfig(),
        bilingual=True,
    )

    # CLI qc + --fix-overlaps
    qc_res = runner.invoke(
        cli_app, ["qc", str(sub_file), "--fix-overlaps", "-o", str(tmp_path / "fixed")]
    )
    assert qc_res.exit_code == 0, qc_res.output
    assert "overlap" in qc_res.output
    assert (tmp_path / "fixed" / f"{sub_file.stem}.fixed.bilingual.ass").exists()

    # CLI shift
    sh_res = runner.invoke(
        cli_app, ["shift", str(sub_file), "300", "-o", str(tmp_path / "shifted")]
    )
    assert sh_res.exit_code == 0, sh_res.output
    assert (tmp_path / "shifted" / f"{sub_file.stem}.shifted.bilingual.ass").exists()

    # FastAPI external subtitle upload -> import -> QC -> single-line retranslate
    app = create_app(config_path=tmp_path / "cfg.yaml", workspace_dir=tmp_path / "ws")
    client = TestClient(app)

    with sub_file.open("rb") as f:
        up = client.post("/api/uploads/subtitle", files={"file": (sub_file.name, f, "text/plain")})
    assert up.status_code == 200

    imp = client.post("/api/jobs/import-subtitle", json={"subtitle_path": up.json()["path"]})
    assert imp.status_code == 200
    job_id = imp.json()["id"]
    assert len(imp.json()["segments"]) == 2

    qc_api = client.post(f"/api/jobs/{job_id}/qc", json={})
    assert qc_api.status_code == 200
    assert qc_api.json()["error_count"] == 1

    re1 = client.post(
        f"/api/jobs/{job_id}/retranslate-line",
        json={"segment_index": 2, "use_mock": True},
    )
    assert re1.status_code == 200
    assert re1.json()["segments"][0]["text_zh"] == "早安"
    assert re1.json()["segments"][1]["text_zh"] == "【译】行こう"


def test_tui_qc_and_pro_editing_actions(tmp_path: Path) -> None:
    async def _run() -> None:
        app = MimiSubTUI(config_path=tmp_path / "tui_cfg.yaml", start_dir=tmp_path)
        async with app.run_test(size=(130, 42)) as pilot:
            app.segments = [
                SubtitleSegment(
                    index=1,
                    start_ms=1000,
                    end_ms=2600,
                    text_ja="おはよう、行こう！",
                    text_zh="早安，出发吧！",
                ),
                SubtitleSegment(
                    index=2,
                    start_ms=2300,  # overlap
                    end_ms=3600,
                    text_ja="うん。",
                    text_zh="嗯。",
                ),
            ]
            app._populate_table()
            await pilot.pause(0.1)
            assert app.qc_report is not None
            assert app.qc_report.error_count == 1

            # Fix overlaps
            app._fix_overlaps()
            assert app.qc_report.error_count == 0

            # Split row 0 -> 3 lines
            app.selected_row_idx = 0
            app._split_row()
            assert len(app.segments) == 3

            # Merge back -> 2 lines
            app.selected_row_idx = 0
            app._merge_row()
            assert len(app.segments) == 2

            # Shift +200ms
            orig_start = app.segments[0].start_ms
            app._shift_all(200)
            assert app.segments[0].start_ms == orig_start + 200

    asyncio.run(_run())
