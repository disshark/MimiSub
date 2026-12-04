"""Tests for Textual TUI Studio, FFmpeg truecolor terminal frame preview, and inline editing."""

from __future__ import annotations

import asyncio
from pathlib import Path

from textual.widgets import Checkbox, DataTable, Input, Static, TabbedContent

from mimisub.models import ExecutionMode
from mimisub.tui.app import MimiSubTUI
from mimisub.tui.preview import render_frame_to_rich


def test_render_frame_to_rich_extracts_truecolor_blocks(sample_video: Path) -> None:
    canvas = render_frame_to_rich(sample_video, timestamp_ms=500, width=32, height=16)
    plain = canvas.plain
    assert "▀" in plain
    lines = plain.splitlines()
    assert len(lines) == 8  # 16 vertical pixels / 2 pixels per row
    assert len(lines[0]) == 32


def test_tui_pilot_end_to_end_pipeline_preview_and_edit(
    sample_video: Path, tmp_path: Path
) -> None:
    async def _run() -> None:
        out_dir = tmp_path / "tui_out"
        app = MimiSubTUI(
            config_path=tmp_path / "tui_cfg.yaml",
            start_dir=sample_video.parent,
        )
        async with app.run_test(size=(130, 42)) as pilot:
            # 1. Switch profiles
            app.apply_profile("api")
            assert app.config.asr.mode == ExecutionMode.API
            assert app.config.translator.mode == ExecutionMode.API

            app.apply_profile("hybrid")
            assert app.config.asr.mode == ExecutionMode.LOCAL
            assert app.config.translator.mode == ExecutionMode.API

            # 2. Fill video path + output dir + mock mode and start pipeline
            app.query_one("#input-video-path", Input).value = str(sample_video)
            app.query_one("#input-out-dir", Input).value = str(out_dir)
            app.query_one("#chk-mock", Checkbox).value = True
            app._start_pipeline()

            # Wait for background thread worker to complete
            for _ in range(80):
                await pilot.pause(0.05)
                if not app._job_running and len(app.segments) == 2:
                    break

            assert not app._job_running
            assert len(app.segments) == 2

            # 3. Switch to Preview & Editor tab and wait for FFmpeg terminal frame render
            app.action_switch_tab("tab-editor")
            await pilot.pause(0.3)
            assert app.query_one("#main-tabs", TabbedContent).active == "tab-editor"

            table = app.query_one("#sub-table", DataTable)
            assert table.row_count == 2

            # Verify truecolor preview rendered into #frame-box
            for _ in range(40):
                frame_widget = app.query_one("#frame-box", Static)
                rendered = str(frame_widget.render())
                if "▀" in rendered:
                    break
                await pilot.pause(0.05)
            assert "▀" in str(app.query_one("#frame-box", Static).render())

            # 4. Inline edit row 0 Chinese subtitle & save
            app.query_one("#edit-zh", Input).value = "早安呀，今天天气真不错！"
            app._apply_inline_edit()
            assert app.segments[0].text_zh == "早安呀，今天天气真不错！"

            app.action_save_current_subs()
            ass_file = out_dir / f"{sample_video.stem}.bilingual.ass"
            assert ass_file.exists()
            assert "早安呀，今天天气真不错！" in ass_file.read_text(encoding="utf-8")

    asyncio.run(_run())
