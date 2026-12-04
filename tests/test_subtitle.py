"""Tests for subtitle cleanup, bilingual ASS/SRT export, and round-trip loading."""

from __future__ import annotations

from pathlib import Path

from mimisub.models import SubtitleFormat, SubtitleSegment, SubtitleStyleConfig
from mimisub.subtitle import (
    clean_asr_segments,
    export_subtitles,
    format_timestamp_ms,
    load_subtitle_segments,
    parse_timestamp_ms,
)


def test_timestamp_formatting_and_parsing() -> None:
    ms = 3_723_456  # 01:02:03,456
    formatted = format_timestamp_ms(ms)
    assert formatted == "01:02:03,456"
    assert parse_timestamp_ms(formatted) == ms
    assert parse_timestamp_ms("00:00:05.5") == 5500


def test_clean_asr_segments_filters_hallucinations_and_repeats() -> None:
    raw = [
        SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="ご視聴ありがとうございました。"),
        SubtitleSegment(index=2, start_ms=1000, end_ms=2000, text_ja="おはよう！"),
        SubtitleSegment(index=3, start_ms=2000, end_ms=3000, text_ja="   "),
        SubtitleSegment(index=4, start_ms=3000, end_ms=4000, text_ja="うん"),
        SubtitleSegment(index=5, start_ms=4000, end_ms=5000, text_ja="うん"),
        SubtitleSegment(index=6, start_ms=5000, end_ms=6000, text_ja="うん"),  # repeated >= 2x
    ]
    cleaned = clean_asr_segments(raw, filter_hallucinations=True, max_consecutive_repeats=2)
    assert [s.text_ja for s in cleaned] == ["おはよう！", "うん", "うん"]
    assert [s.index for s in cleaned] == [1, 2, 3]


def test_bilingual_ass_and_srt_export_and_reload(tmp_path: Path) -> None:
    segments = [
        SubtitleSegment(
            index=1,
            start_ms=500,
            end_ms=2500,
            text_ja="行こう、フリーレン。",
            text_zh="走吧，芙莉莲。",
        ),
        SubtitleSegment(
            index=2,
            start_ms=3000,
            end_ms=5200,
            text_ja="うん、分かった。",
            text_zh="嗯，我知道了。",
        ),
    ]
    style = SubtitleStyleConfig(format=SubtitleFormat.BOTH)
    files = export_subtitles(segments, tmp_path, stem="ep01", style_cfg=style)

    assert "bilingual_ass" in files
    assert "zh_srt" in files
    assert files["bilingual_ass"].exists()
    assert files["zh_srt"].exists()

    reloaded_ass = load_subtitle_segments(files["bilingual_ass"])
    assert len(reloaded_ass) == 2
    assert reloaded_ass[0].text_ja == "行こう、フリーレン。"
    assert reloaded_ass[0].text_zh == "走吧，芙莉莲。"
    assert reloaded_ass[1].start_ms == 3000
    assert reloaded_ass[1].end_ms == 5200
