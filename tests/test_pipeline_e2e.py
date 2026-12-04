"""End-to-end pipeline integration tests using real FFmpeg and mock AI backends."""

from __future__ import annotations

from pathlib import Path

from mimisub.asr import MockASR
from mimisub.models import AppConfig, EmbedMode, GlossaryEntry, PipelineStage
from mimisub.pipeline import MimiSubPipeline
from mimisub.translator import MockTranslator


def test_full_pipeline_soft_mux_and_cache_resume(sample_video: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    cfg = AppConfig()
    cfg.video.embed_mode = EmbedMode.SOFT
    cfg.use_cache = True

    asr = MockASR()
    translator = MockTranslator()
    pipeline = MimiSubPipeline(cfg, asr_backend=asr, translator_backend=translator)

    # First run: executes all stages
    result1 = pipeline.run(
        sample_video,
        output_dir=out_dir,
        glossary_entries=[GlossaryEntry(src="天気", dst="天气")],
    )
    assert asr.calls == 1
    assert translator.calls == 1
    assert result1.reused_stages == []
    assert result1.output_video is not None and result1.output_video.exists()
    assert result1.output_video.suffix == ".mkv"
    assert result1.subtitle_files["bilingual_ass"].exists()
    assert result1.subtitle_files["zh_srt"].exists()
    assert "天气" in result1.segments[0].text_zh

    # Second run with identical config: reuses audio, asr, translate!
    result2 = pipeline.run(
        sample_video,
        output_dir=out_dir,
        glossary_entries=[GlossaryEntry(src="天気", dst="天气")],
    )
    assert asr.calls == 1  # Not called again!
    assert translator.calls == 1
    assert PipelineStage.AUDIO in result2.reused_stages
    assert PipelineStage.ASR in result2.reused_stages
    assert PipelineStage.TRANSLATE in result2.reused_stages

    # Third run with updated glossary: reuses audio & asr, ONLY re-runs translation!
    result3 = pipeline.run(
        sample_video,
        output_dir=out_dir,
        glossary_entries=[GlossaryEntry(src="天気", dst="好晴天")],
    )
    assert asr.calls == 1  # ASR still cached!
    assert translator.calls == 2  # Translation re-ran!
    assert PipelineStage.ASR in result3.reused_stages
    assert PipelineStage.TRANSLATE not in result3.reused_stages
    assert "好晴天" in result3.segments[0].text_zh


def test_full_pipeline_hard_burn_with_spaces_and_brackets(
    sample_video: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "out with spaces [test]"
    cfg = AppConfig()
    cfg.video.embed_mode = EmbedMode.HARD
    cfg.video.preset = "ultrafast"

    pipeline = MimiSubPipeline(cfg, asr_backend=MockASR(), translator_backend=MockTranslator())
    result = pipeline.run(sample_video, output_dir=out_dir)

    assert result.output_video is not None
    assert result.output_video.exists()
    assert result.output_video.suffix == ".mp4"
    assert result.output_video.stat().st_size > 1000
