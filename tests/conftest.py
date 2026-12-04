"""Shared pytest fixtures, including real FFmpeg tiny test video generation."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    """Create a real 2-second 320x180 MP4 video with a sine-wave audio track using FFmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is required for media integration tests")

    video_path = tmp_path / "anime ep 01 [raw].mp4"
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=320x180:d=2:r=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2:sample_rate=44100",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert proc.returncode == 0, f"Failed to synthesize test video: {proc.stderr}"
    assert video_path.exists() and video_path.stat().st_size > 0
    return video_path
