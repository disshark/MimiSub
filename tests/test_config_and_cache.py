"""Tests for YAML config loading/saving, glossary parsing, and resumable stage caching."""

from __future__ import annotations

from pathlib import Path

from mimisub.cache import StageCache, stable_hash
from mimisub.config import load_config, load_glossary, save_config
from mimisub.models import (
    AppConfig,
    EmbedMode,
    PipelineStage,
    PromptPreset,
    SubtitleSegment,
)


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.demucs.enabled = True
    cfg.translator.prompt_preset = PromptPreset.SAKURA
    cfg.translator.model = "sakura-14b-qwen3-v1.5"
    cfg.video.embed_mode = EmbedMode.HARD

    cfg_file = save_config(cfg, tmp_path / "custom.yaml")
    loaded = load_config(cfg_file)

    assert loaded.demucs.enabled is True
    assert loaded.translator.prompt_preset == PromptPreset.SAKURA
    assert loaded.translator.model == "sakura-14b-qwen3-v1.5"
    assert loaded.video.embed_mode == EmbedMode.HARD


def test_glossary_parsers(tmp_path: Path) -> None:
    yaml_file = tmp_path / "glossary.yaml"
    yaml_file.write_text(
        "entries:\n  - src: フリーレン\n    dst: 芙莉莲\n    note: 精灵\n",
        encoding="utf-8",
    )
    entries = load_glossary(yaml_file)
    assert len(entries) == 1
    assert entries[0].src == "フリーレン"
    assert entries[0].dst == "芙莉莲"
    assert entries[0].note == "精灵"

    txt_file = tmp_path / "glossary.txt"
    txt_file.write_text(
        "# comment\nヒンメル->辛美尔 # 勇者\nフェルン=菲伦\n",
        encoding="utf-8",
    )
    txt_entries = load_glossary(txt_file)
    assert [(e.src, e.dst, e.note) for e in txt_entries] == [
        ("ヒンメル", "辛美尔", "勇者"),
        ("フェルン", "菲伦", ""),
    ]

    csv_file = tmp_path / "glossary.csv"
    csv_file.write_text("src,dst,note\n五条悟,五条悟,最强咒术师\n", encoding="utf-8")
    csv_entries = load_glossary(csv_file)
    assert len(csv_entries) == 1
    assert csv_entries[0].dst == "五条悟"


def test_stage_cache_validity_and_translation_checkpoint(tmp_path: Path) -> None:
    cache = StageCache(tmp_path / "cache", enabled=True)
    seg_file = cache.save_segments(
        "asr_segments.json",
        [SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="テスト")],
    )
    fp1 = stable_hash({"model": "anime-whisper"})
    fp2 = stable_hash({"model": "large-v3"})

    assert not cache.is_valid(PipelineStage.ASR, fp1, [seg_file])
    cache.mark_complete(PipelineStage.ASR, fp1, [seg_file])
    assert cache.is_valid(PipelineStage.ASR, fp1, [seg_file])
    assert not cache.is_valid(PipelineStage.ASR, fp2, [seg_file])

    # Incremental translation checkpoint
    t_fp = stable_hash({"llm": "qwen3:14b"})
    cache.save_translation_checkpoint(t_fp, {1: "测试"})
    assert cache.load_translation_checkpoint(t_fp) == {1: "测试"}
    assert cache.load_translation_checkpoint("other-fp") == {}
    cache.clear_translation_checkpoint()
    assert cache.load_translation_checkpoint(t_fp) == {}
