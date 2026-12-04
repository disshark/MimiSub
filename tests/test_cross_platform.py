"""Cross-platform compatibility tests covering Windows, macOS, and Linux behaviors."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from mimisub.asr import MLXWhisperASR, create_asr_backend
from mimisub.models import ASRConfig, EmbedMode, ExecutionMode, SubtitleSegment, VideoOutputConfig
from mimisub.platform_utils import (
    default_cjk_fonts,
    get_user_config_dir,
    platform_summary,
    resolve_ffmpeg_binary,
    run_subprocess,
)
from mimisub.providers import apply_asr_preset
from mimisub.subtitle import write_ass_file
from mimisub.video import burn_hard_subtitles


def test_platform_default_cjk_fonts_and_config_dirs(monkeypatch: pytest.MonkeyPatch) -> None:
    assert default_cjk_fonts("win32") == ("Microsoft YaHei", "Yu Gothic UI")
    assert default_cjk_fonts("darwin") == ("PingFang SC", "Hiragino Sans")
    assert default_cjk_fonts("linux") == ("Noto Sans CJK SC", "Noto Sans CJK JP")

    monkeypatch.setenv("APPDATA", "/fake/roaming")
    win_dir = get_user_config_dir("mimisub", platform_name="win32")
    assert win_dir.name == "mimisub"
    assert "roaming" in str(win_dir).lower()

    mac_dir = get_user_config_dir("mimisub", platform_name="darwin")
    assert mac_dir.parts[-2:] == ("Application Support", "mimisub")

    monkeypatch.setenv("XDG_CONFIG_HOME", "/fake/xdg")
    lin_dir = get_user_config_dir("mimisub", platform_name="linux")
    assert lin_dir == Path("/fake/xdg/mimisub")

    assert "/" in platform_summary()


def test_resolve_ffmpeg_and_utf8_subprocess() -> None:
    resolved = resolve_ffmpeg_binary("ffmpeg")
    assert resolved
    proc = run_subprocess([resolved, "-version"])
    assert proc.returncode == 0
    assert "ffmpeg" in proc.stdout.lower()


def test_mlx_whisper_preset_and_backend_routing() -> None:
    cfg = apply_asr_preset(ASRConfig(), "local_mlx_whisper")
    assert cfg.mode == ExecutionMode.LOCAL
    assert cfg.model == "mlx-community/whisper-large-v3-turbo"
    backend = create_asr_backend(cfg)
    assert isinstance(backend, MLXWhisperASR)


def test_hardsub_burn_with_tricky_cross_platform_filename_characters(
    sample_video: Path, tmp_path: Path
) -> None:
    """Verify staged temp-dir hardsub burning handles quotes, brackets, colons & CJK paths."""
    tricky_dir = tmp_path / "葬送的芙莉莲 [01] 'test'"
    tricky_dir.mkdir(parents=True)
    # Windows NTFS forbids `:` inside filenames (drive letter already exercises colons on Windows)
    sub_name = "ep01 [raw] 'ja_zh'.ass" if sys.platform == "win32" else "ep01 [raw] 'ja:zh'.ass"
    sub_path = tricky_dir / sub_name
    out_mp4 = tricky_dir / "成品 [硬字幕].mp4"

    from mimisub.models import SubtitleStyleConfig

    write_ass_file(
        [
            SubtitleSegment(
                index=1,
                start_ms=100,
                end_ms=1500,
                text_ja="ヒンメルならそうした。",
                text_zh="如果是辛美尔的话，他一定会这么做。",
            )
        ],
        sub_path,
        style_cfg=SubtitleStyleConfig(),
        bilingual=True,
    )

    cfg = VideoOutputConfig(embed_mode=EmbedMode.HARD, preset="ultrafast")
    result = burn_hard_subtitles(sample_video, sub_path, out_mp4, cfg)
    assert result.exists()
    assert result.stat().st_size > 1000
