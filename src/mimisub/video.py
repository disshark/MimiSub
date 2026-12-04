"""Cross-platform FFmpeg video subtitle muxing (soft), burning (hard), and browser preview."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mimisub.audio import probe_media_info
from mimisub.models import CancelCheck, EmbedMode, VideoOutputConfig
from mimisub.platform_utils import resolve_ffmpeg_binary, run_subprocess

_MP4_SAFE_AUDIO_CODECS = {"aac", "mp3", "alac", "ac3", "eac3"}
_BROWSER_NATIVE_CONTAINERS = {".mp4", ".m4v", ".webm"}
_BROWSER_SAFE_VIDEO_CODECS = {"h264", "vp8", "vp9", "av1"}
_BROWSER_SAFE_AUDIO_CODECS = {"aac", "mp3", "opus", "vorbis"}
_BROWSER_SAFE_PIX_FMTS = {"yuv420p", "yuvj420p", ""}


class VideoMuxError(RuntimeError):
    """Raised when FFmpeg subtitle embedding fails."""


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a file path for FFmpeg's libass/subtitles filter across Win/Mac/Linux."""
    text = path.resolve().as_posix()
    text = text.replace("\\", "\\\\")
    text = text.replace(":", "\\:")
    text = text.replace("'", "\\'")
    text = text.replace("[", "\\[").replace("]", "\\]")
    text = text.replace(",", "\\,")
    text = text.replace(";", "\\;")
    return text


def _select_mp4_audio_args(input_video: Path, ffprobe_path: str) -> list[str]:
    """Copy audio when MP4-compatible; otherwise transcode FLAC/Opus/DTS to AAC cleanly."""
    info = probe_media_info(input_video, ffprobe_path=ffprobe_path)
    if not info.audio_tracks:
        return ["-c:a", "copy"]
    primary_codec = info.audio_tracks[0].codec.lower()
    if primary_codec in _MP4_SAFE_AUDIO_CODECS or not primary_codec:
        return ["-c:a", "copy"]
    return ["-c:a", "aac", "-b:a", "192k"]


def check_browser_video_compatibility(
    video_path: Path,
    ffprobe_path: str = "ffprobe",
) -> dict[str, Any]:
    """Report whether HTML5 `<video>` can natively decode this anime file or needs a proxy."""
    info = probe_media_info(video_path, ffprobe_path=ffprobe_path)
    ext = video_path.suffix.lower()
    reasons: list[str] = []

    if ext not in _BROWSER_NATIVE_CONTAINERS:
        reasons.append(f"容器格式 {ext or '未知'} 浏览器原生支持有限")
    if info.video_codec and info.video_codec not in _BROWSER_SAFE_VIDEO_CODECS:
        reasons.append(f"视频编码 {info.video_codec} 可能无法在浏览器直接解码")
    if info.pix_fmt and info.pix_fmt not in _BROWSER_SAFE_PIX_FMTS:
        reasons.append(f"像素格式 {info.pix_fmt}（如 10-bit）在浏览器可能黑屏")
    if info.audio_tracks:
        audio_codec = info.audio_tracks[0].codec
        if audio_codec and audio_codec not in _BROWSER_SAFE_AUDIO_CODECS:
            reasons.append(f"音轨编码 {audio_codec} 在浏览器可能无声")

    return {
        "compatible": len(reasons) == 0,
        "reasons": reasons,
        "duration_sec": info.duration_sec,
        "video_codec": info.video_codec,
        "pix_fmt": info.pix_fmt,
        "width": info.width,
        "height": info.height,
        "audio_tracks": [
            {
                "audio_index": t.audio_index,
                "stream_index": t.stream_index,
                "codec": t.codec,
                "language": t.language,
                "title": t.title,
                "channels": t.channels,
            }
            for t in info.audio_tracks
        ],
    }


def build_browser_preview_mp4(
    input_video: Path,
    output_mp4: Path,
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
    cancel_check: CancelCheck | None = None,
) -> Path:
    """Create a browser-compatible H.264 8-bit + AAC MP4 preview proxy (remuxing when possible)."""
    if not input_video.exists():
        raise FileNotFoundError(f"输入视频不存在: {input_video}")

    info = probe_media_info(input_video, ffprobe_path=ffprobe_path)
    ffmpeg_bin = resolve_ffmpeg_binary(ffmpeg_path)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    can_copy_video = (
        info.video_codec == "h264"
        and info.pix_fmt in _BROWSER_SAFE_PIX_FMTS
    )
    audio_args = _select_mp4_audio_args(input_video, ffprobe_path=ffprobe_path)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_video.resolve()),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
    ]
    if can_copy_video:
        cmd.extend(["-c:v", "copy"])
    else:
        cmd.extend(
            [
                "-vf",
                "scale='min(1280,iw)':-2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
                "-crf",
                "24",
            ]
        )
    cmd.extend(audio_args)
    cmd.extend(["-movflags", "+faststart", str(output_mp4.resolve())])

    proc = run_subprocess(cmd, cancel_check=cancel_check)
    if proc.returncode != 0 or not output_mp4.exists():
        raise VideoMuxError(
            f"生成浏览器兼容预览视频失败 (code={proc.returncode}): {proc.stderr.strip()[-600:]}"
        )
    return output_mp4


def mux_soft_subtitles(
    input_video: Path,
    subtitle_file: Path,
    output_video: Path,
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
    subtitle_lang: str = "chi",
    subtitle_title: str = "Chinese / Bilingual (AI)",
    cancel_check: CancelCheck | None = None,
) -> Path:
    """Mux subtitles as a lossless soft track into an MKV/MP4 container (preserving chapters)."""
    if not input_video.exists():
        raise FileNotFoundError(f"输入视频不存在: {input_video}")
    if not subtitle_file.exists():
        raise FileNotFoundError(f"字幕文件不存在: {subtitle_file}")

    ffmpeg_bin = resolve_ffmpeg_binary(ffmpeg_path)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    is_mp4 = output_video.suffix.lower() == ".mp4"
    if is_mp4:
        sub_codec = "mov_text"
        audio_args = _select_mp4_audio_args(input_video, ffprobe_path=ffprobe_path)
    else:
        sub_codec = "ass" if subtitle_file.suffix.lower() == ".ass" else "srt"
        audio_args = ["-c:a", "copy"]

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_video.resolve()),
        "-i",
        str(subtitle_file.resolve()),
        "-map",
        "0:v",
        "-map",
        "0:a?",
        "-map",
        "1:0",
        "-map_chapters",
        "0",
        "-c:v",
        "copy",
        *audio_args,
        "-c:s",
        sub_codec,
        "-metadata:s:s:0",
        f"language={subtitle_lang}",
        "-metadata:s:s:0",
        f"title={subtitle_title}",
        "-disposition:s:0",
        "default",
    ]
    if is_mp4:
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(str(output_video.resolve()))

    proc = run_subprocess(cmd, cancel_check=cancel_check)
    if proc.returncode != 0 or not output_video.exists():
        raise VideoMuxError(
            f"FFmpeg 封装软字幕失败 (code={proc.returncode}): {proc.stderr.strip()[-800:]}"
        )
    return output_video


def burn_hard_subtitles(
    input_video: Path,
    subtitle_file: Path,
    output_video: Path,
    config: VideoOutputConfig,
    on_progress: Callable[[float, str], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> Path:
    """Burn ASS or SRT subtitles permanently into video frames using FFmpeg.

    - Copies subtitle to a clean temporary ASCII filename (`sub.ass`/`sub.srt`) and runs FFmpeg
      with `cwd=temp_dir` so Windows drive letters, brackets, quotes, and CJK paths never fail.
    - Forces `-pix_fmt yuv420p` and `-movflags +faststart` so 10-bit anime BDRips play on all
      devices (QuickTime, iOS, Safari, Windows, mobile).
    - Auto-transcodes non-MP4 audio codecs (e.g. FLAC/Opus/DTS) to AAC when targeting `.mp4`.
    - Streams real encoding progress via `-progress pipe:1`.
    """
    if not input_video.exists():
        raise FileNotFoundError(f"输入视频不存在: {input_video}")
    if not subtitle_file.exists():
        raise FileNotFoundError(f"字幕文件不存在: {subtitle_file}")

    ffmpeg_bin = resolve_ffmpeg_binary(config.ffmpeg_path)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    sub_ext = ".ass" if subtitle_file.suffix.lower() == ".ass" else ".srt"
    filter_name = "ass" if sub_ext == ".ass" else "subtitles"

    info = probe_media_info(input_video, ffprobe_path=config.ffprobe_path)
    total_us = info.duration_sec * 1_000_000.0 if info.duration_sec > 0 else 0.0
    is_mp4 = output_video.suffix.lower() == ".mp4"
    audio_args = (
        _select_mp4_audio_args(input_video, ffprobe_path=config.ffprobe_path)
        if is_mp4
        else ["-c:a", "copy"]
    )

    temp_dir = Path(tempfile.mkdtemp(prefix="mimisub_burn_"))
    try:
        staged_sub = temp_dir / f"sub{sub_ext}"
        shutil.copy2(subtitle_file, staged_sub)
        vf = f"{filter_name}=filename=sub{sub_ext}"

        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(input_video.resolve()),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(config.crf),
            "-preset",
            config.preset,
            *audio_args,
        ]
        if is_mp4:
            cmd.extend(["-movflags", "+faststart"])
        if on_progress is not None:
            cmd.extend(["-progress", "pipe:1", "-nostats"])
        cmd.append(str(output_video.resolve()))

        last_reported_pct = -1

        def _handle_progress_line(line: str) -> None:
            nonlocal last_reported_pct
            if on_progress is None or total_us <= 0:
                return
            if line.startswith("out_time_us="):
                raw_val = line.split("=", 1)[1].strip()
                if raw_val.isdigit():
                    ratio = min(0.99, max(0.0, int(raw_val) / total_us))
                    pct = int(ratio * 100)
                    if pct > last_reported_pct:
                        last_reported_pct = pct
                        on_progress(ratio, f"正在压制硬字幕 MP4 ({pct}%)...")

        proc = run_subprocess(
            cmd,
            cwd=temp_dir,
            cancel_check=cancel_check,
            on_stdout_line=_handle_progress_line if on_progress is not None else None,
        )
        if proc.returncode != 0 or not output_video.exists():
            stderr_tail = proc.stderr.strip()[-800:]
            if (
                "No such filter" in stderr_tail
                or "No option name near" in stderr_tail
                or f"Error parsing filterchain '{vf}'" in stderr_tail
            ):
                raise VideoMuxError(
                    "当前 FFmpeg 未编译 libass 滤镜，无法烧录硬字幕。"
                    "macOS 请安装 `brew install ffmpeg-full`（或使用无损软字幕 `--embed soft`）。\n"
                    f"FFmpeg 详情: {stderr_tail}"
                )
            raise VideoMuxError(
                f"FFmpeg 烧录硬字幕失败 (code={proc.returncode}): {stderr_tail}"
            )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return output_video


def embed_subtitles(
    input_video: Path,
    subtitle_file: Path,
    output_dir: Path,
    config: VideoOutputConfig,
    output_path: Path | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> Path | None:
    """Embed subtitles into video according to `config.embed_mode`."""
    if config.embed_mode == EmbedMode.NONE:
        return None

    if config.embed_mode == EmbedMode.SOFT:
        target = output_path or (output_dir / f"{input_video.stem}.subbed.mkv")
        return mux_soft_subtitles(
            input_video=input_video,
            subtitle_file=subtitle_file,
            output_video=target,
            ffmpeg_path=config.ffmpeg_path,
            ffprobe_path=config.ffprobe_path,
            cancel_check=cancel_check,
        )

    target = output_path or (output_dir / f"{input_video.stem}.hardsub.mp4")
    return burn_hard_subtitles(
        input_video=input_video,
        subtitle_file=subtitle_file,
        output_video=target,
        config=config,
        on_progress=on_progress,
        cancel_check=cancel_check,
    )
