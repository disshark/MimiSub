"""Terminal video frame preview (FFmpeg -> truecolor half-block) & external player launcher."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from rich.style import Style
from rich.text import Text

from mimisub.platform_utils import is_macos, is_windows, resolve_ffmpeg_binary


@lru_cache(maxsize=48)
def _render_frame_cached(
    resolved_video: str,
    mtime_ns: int,
    bucket_ms: int,
    px_w: int,
    px_h: int,
    ffmpeg_bin: str,
) -> Text:
    del mtime_ns  # Used only as cache invalidation key
    sec = max(0.0, bucket_ms / 1000.0)
    cmd = [
        ffmpeg_bin,
        "-loglevel",
        "error",
        "-ss",
        f"{sec:.3f}",
        "-i",
        resolved_video,
        "-frames:v",
        "1",
        "-vf",
        f"scale={px_w}:{px_h}:flags=bilinear",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    kwargs: dict[str, object] = {"capture_output": True, "timeout": 10}
    if is_windows():
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

    try:
        proc = subprocess.run(cmd, **kwargs)  # type: ignore[arg-type]
    except Exception as exc:
        return Text(f"画面提取失败: {exc}", style="dim red")

    raw = proc.stdout
    expected = px_w * px_h * 3
    if proc.returncode != 0 or len(raw) < expected:
        return Text("该时间点暂无可解码视频帧", style="dim yellow")

    canvas = Text()
    row_stride = px_w * 3
    for y in range(0, px_h, 2):
        top_offset = y * row_stride
        bot_offset = (y + 1) * row_stride
        for x in range(px_w):
            ti = top_offset + x * 3
            bi = bot_offset + x * 3
            r1, g1, b1 = raw[ti], raw[ti + 1], raw[ti + 2]
            r2, g2, b2 = raw[bi], raw[bi + 1], raw[bi + 2]
            canvas.append(
                "▀",
                style=Style(
                    color=f"#{r1:02x}{g1:02x}{b1:02x}",
                    bgcolor=f"#{r2:02x}{g2:02x}{b2:02x}",
                ),
            )
        if y + 2 < px_h:
            canvas.append("\n")
    return canvas


def clear_frame_preview_cache() -> None:
    """Clear the LRU frame preview cache."""
    _render_frame_cached.cache_clear()


def render_frame_to_rich(
    video_path: Path,
    timestamp_ms: int = 0,
    width: int = 56,
    height: int = 28,
    ffmpeg_path: str = "ffmpeg",
) -> Text:
    """Extract a single video frame via FFmpeg and render it as truecolor ANSI half-blocks.

    Uses an LRU cache quantized to 200ms buckets so navigating up/down in the TUI editor
    feels instant without respawning FFmpeg on repeated rows.
    """
    if not video_path.exists():
        return Text("未找到视频文件，无法预览画面", style="dim red")

    px_w = max(16, int(width))
    px_h = max(8, int(height) if int(height) % 2 == 0 else int(height) + 1)
    bucket_ms = (max(0, int(timestamp_ms)) // 200) * 200
    ffmpeg_bin = resolve_ffmpeg_binary(ffmpeg_path)
    resolved = video_path.resolve()
    try:
        mtime_ns = resolved.stat().st_mtime_ns
    except OSError:
        mtime_ns = 0

    return _render_frame_cached(
        str(resolved),
        mtime_ns,
        bucket_ms,
        px_w,
        px_h,
        ffmpeg_bin,
    ).copy()


def launch_external_player(
    video_path: Path,
    subtitle_path: Path | None = None,
    start_ms: int = 0,
) -> tuple[bool, str]:
    """Launch MPV (preferred), VLC, or OS default player at the selected subtitle timestamp."""
    if not video_path.exists():
        return False, f"视频不存在: {video_path}"

    start_sec = max(0.0, start_ms / 1000.0)
    mpv_bin = shutil.which("mpv")
    if mpv_bin:
        cmd = [mpv_bin, f"--start={start_sec:.2f}"]
        if subtitle_path and subtitle_path.exists():
            cmd.append(f"--sub-file={subtitle_path.resolve()}")
        cmd.append(str(video_path.resolve()))
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True, f"已使用 mpv 打开预览（定位到 {start_sec:.1f}s）"

    vlc_bin = shutil.which("vlc")
    if vlc_bin:
        cmd = [vlc_bin, f"--start-time={int(start_sec)}"]
        if subtitle_path and subtitle_path.exists():
            cmd.append(f"--sub-file={subtitle_path.resolve()}")
        cmd.append(str(video_path.resolve()))
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True, f"已使用 VLC 打开预览（定位到 {int(start_sec)}s）"

    # Fallback: open with system default player
    target = str(video_path.resolve())
    try:
        if is_windows():
            os.startfile(target)  # type: ignore[attr-defined]
            return True, "已调用 Windows 默认播放器（建议安装 mpv 支持外挂字幕定位）"
        if is_macos():
            subprocess.Popen(["open", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True, "已调用 macOS 默认播放器（建议 `brew install mpv` 支持时间点预览）"
        opener = shutil.which("xdg-open")
        if opener:
            subprocess.Popen([opener, target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True, "已调用系统默认播放器（建议安装 mpv 支持外挂字幕定位）"
    except Exception as exc:
        return False, f"启动外部播放器失败: {exc}"

    return (
        False,
        "当前环境未检测到 mpv / vlc / 桌面播放器"
        "（SSH 无桌面环境可直接使用左侧终端画面预览或 Web 端）",
    )
