"""Audio extraction (FFmpeg), media probing (FFprobe), and optional vocal separation (Demucs)."""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import re
import shutil
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path

from mimisub.models import CancelCheck, DemucsConfig, DeviceType
from mimisub.platform_utils import resolve_ffmpeg_binary, run_subprocess
from mimisub.plugins import build_plugin_subprocess_env, get_plugin_python

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


class AudioProcessingError(RuntimeError):
    """Raised when FFmpeg audio extraction or Demucs vocal separation fails."""


@dataclass(frozen=True)
class AudioTrackInfo:
    """Metadata for a single audio track inside a media container."""

    audio_index: int  # 0-based index among audio streams (`0:a:{audio_index}`)
    stream_index: int  # Global FFprobe stream index
    codec: str = ""
    language: str = ""
    title: str = ""
    channels: int = 0


@dataclass(frozen=True)
class MediaInfo:
    """Structured FFprobe summary of a video/audio file."""

    duration_sec: float = 0.0
    format_name: str = ""
    video_codec: str = ""
    pix_fmt: str = ""
    width: int = 0
    height: int = 0
    audio_tracks: list[AudioTrackInfo] = field(default_factory=list)


def probe_media_info(media_path: Path, ffprobe_path: str = "ffprobe") -> MediaInfo:
    """Inspect container, video codec/pix_fmt, duration, and audio tracks via FFprobe."""
    if not media_path.exists():
        return MediaInfo()

    ffprobe_bin = resolve_ffmpeg_binary(ffprobe_path)
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path.resolve()),
    ]
    try:
        proc = run_subprocess(cmd, timeout=15.0)
    except Exception:
        return MediaInfo()

    if proc.returncode != 0 or not proc.stdout.strip():
        return MediaInfo()

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return MediaInfo()

    fmt = data.get("format") or {}
    try:
        duration_sec = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration_sec = 0.0
    format_name = str(fmt.get("format_name") or "")

    video_codec = ""
    pix_fmt = ""
    width = 0
    height = 0
    audio_tracks: list[AudioTrackInfo] = []

    for st in data.get("streams") or []:
        if not isinstance(st, dict):
            continue
        ctype = st.get("codec_type")
        if ctype == "video" and not video_codec:
            video_codec = str(st.get("codec_name") or "").lower()
            pix_fmt = str(st.get("pix_fmt") or "").lower()
            width = int(st.get("width") or 0)
            height = int(st.get("height") or 0)
        elif ctype == "audio":
            tags = st.get("tags") or {}
            lang = str(tags.get("language") or tags.get("LANGUAGE") or "").strip().lower()
            title = str(tags.get("title") or tags.get("TITLE") or "").strip()
            audio_tracks.append(
                AudioTrackInfo(
                    audio_index=len(audio_tracks),
                    stream_index=int(st.get("index") or len(audio_tracks)),
                    codec=str(st.get("codec_name") or "").lower(),
                    language=lang,
                    title=title,
                    channels=int(st.get("channels") or 0),
                )
            )

    return MediaInfo(
        duration_sec=max(0.0, duration_sec),
        format_name=format_name,
        video_codec=video_codec,
        pix_fmt=pix_fmt,
        width=width,
        height=height,
        audio_tracks=audio_tracks,
    )


def select_audio_stream(
    media_path: Path,
    preferred_lang: str = "ja",
    stream_index: int | None = None,
    ffprobe_path: str = "ffprobe",
) -> int | None:
    """Pick the best 0-based audio track index (`0:a:{idx}`), preferring Japanese in dual-audio."""
    if stream_index is not None:
        return max(0, int(stream_index))

    info = probe_media_info(media_path, ffprobe_path=ffprobe_path)
    if len(info.audio_tracks) <= 1:
        return None

    lang_key = (preferred_lang or "ja").strip().lower()
    if lang_key in {"", "auto"}:
        return 0

    alias_map: dict[str, set[str]] = {
        "ja": {"ja", "jpn", "jap", "japanese"},
        "en": {"en", "eng", "english"},
        "zh": {"zh", "zho", "chi", "cmn", "chinese"},
        "ko": {"ko", "kor", "korean"},
        "fr": {"fr", "fra", "fre", "french"},
        "es": {"es", "spa", "spanish"},
        "de": {"de", "deu", "ger", "german"},
        "ru": {"ru", "rus", "russian"},
        "pt": {"pt", "por", "portuguese"},
        "it": {"it", "ita", "italian"},
    }
    base_code = lang_key.split("-", 1)[0]
    lang_aliases = alias_map.get(base_code, {lang_key, base_code})

    for track in info.audio_tracks:
        if track.language in lang_aliases:
            return track.audio_index

    if base_code == "ja":
        for track in info.audio_tracks:
            title_low = track.title.lower()
            if any(tok in title_low for tok in ("jpn", "jap", "japanese", "日语", "日文", "原声")):
                return track.audio_index

    return 0


def extract_audio(
    input_video: Path,
    output_wav: Path,
    sample_rate: int = 16000,
    channels: int = 1,
    ffmpeg_path: str = "ffmpeg",
    audio_stream_index: int | None = None,
    preferred_lang: str = "ja",
    ffprobe_path: str = "ffprobe",
    cancel_check: CancelCheck | None = None,
) -> Path:
    """Extract PCM WAV audio track from a video file using FFmpeg."""
    if not input_video.exists():
        raise FileNotFoundError(f"输入视频不存在: {input_video}")

    ffmpeg_bin = resolve_ffmpeg_binary(ffmpeg_path)
    selected_track = select_audio_stream(
        input_video,
        preferred_lang=preferred_lang,
        stream_index=audio_stream_index,
        ffprobe_path=ffprobe_path,
    )
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_video),
        "-vn",
    ]
    if selected_track is not None:
        cmd.extend(["-map", f"0:a:{selected_track}"])
    cmd.extend(
        [
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(output_wav),
        ]
    )
    proc = run_subprocess(cmd, cancel_check=cancel_check)
    if proc.returncode != 0 or not output_wav.exists():
        raise AudioProcessingError(
            f"FFmpeg 提取音频失败 (code={proc.returncode}): {proc.stderr.strip()[-600:]}"
        )
    return output_wav


def resolve_torch_device(device: DeviceType) -> str:
    """Resolve `auto`/`cuda`/`mps`/`cpu` for PyTorch-backed tools like Demucs."""
    if device == DeviceType.CPU:
        return "cpu"
    try:
        import torch

        has_cuda = torch.cuda.is_available()
        has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

        if device == DeviceType.CUDA:
            if not has_cuda:
                raise AudioProcessingError("已指定 CUDA，但当前环境未检测到可用 NVIDIA GPU")
            return "cuda"
        if device == DeviceType.MPS:
            if not has_mps:
                raise AudioProcessingError("已指定 MPS，但当前环境不支持 Apple Silicon Metal 加速")
            return "mps"
        if has_cuda:
            return "cuda"
        if has_mps:
            return "mps"
        return "cpu"
    except ImportError:
        return "cpu"


def _resolve_plugin_torch_device(plugin_py: Path, device: DeviceType, env: dict[str, str]) -> str:
    if device == DeviceType.CPU:
        return "cpu"
    probe = (
        "import torch; "
        "c = torch.cuda.is_available(); "
        "m = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(); "
        "print('cuda' if c else ('mps' if m else 'cpu'))"
    )
    proc = run_subprocess([str(plugin_py), "-c", probe], timeout=30.0, env=env)
    detected = (proc.stdout or "").strip().splitlines()[-1] if proc.stdout.strip() else "cpu"
    if device == DeviceType.CUDA:
        if detected != "cuda":
            raise AudioProcessingError("已指定 CUDA，但 Demucs 插件环境未检测到可用 NVIDIA GPU")
        return "cuda"
    if device == DeviceType.MPS:
        if detected != "mps":
            raise AudioProcessingError("已指定 MPS，但当前环境不支持 Apple Silicon Metal 加速")
        return "mps"
    return detected if detected in {"cuda", "mps", "cpu"} else "cpu"


def separate_vocals_demucs(
    input_wav: Path,
    output_vocals_wav: Path,
    config: DemucsConfig,
    work_dir: Path,
    ffmpeg_path: str = "ffmpeg",
    cancel_check: CancelCheck | None = None,
) -> Path:
    """Run Demucs two-stems vocal separation and resample vocals to 16kHz mono WAV for ASR."""
    sub_env: dict[str, str] | None = None
    if importlib.util.find_spec("demucs") is not None:
        python_exe = sys.executable
        device_str = resolve_torch_device(config.device)
    else:
        plugin_py = get_plugin_python("demucs")
        if plugin_py is None:
            raise AudioProcessingError(
                "未安装 Demucs 人声分离插件。请在「设置 → 扩展插件」中一键下载安装，"
                "或在工作台取消勾选 Demucs。"
            )
        python_exe = str(plugin_py)
        sub_env = build_plugin_subprocess_env("demucs")
        device_str = _resolve_plugin_torch_device(plugin_py, config.device, sub_env)

    demucs_out = work_dir / "demucs_out"
    demucs_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        python_exe,
        "-m",
        "demucs.separate",
        "--two-stems",
        "vocals",
        "-n",
        config.model,
        "-d",
        device_str,
        "--shifts",
        str(config.shifts),
        "-o",
        str(demucs_out),
        str(input_wav),
    ]
    proc = run_subprocess(cmd, cancel_check=cancel_check, env=sub_env)
    if proc.returncode != 0:
        raise AudioProcessingError(
            f"Demucs 人声分离失败 (code={proc.returncode}): {proc.stderr.strip()[-800:]}"
        )

    raw_vocals = demucs_out / config.model / input_wav.stem / "vocals.wav"
    if not raw_vocals.exists():
        matches = list(demucs_out.rglob("vocals.wav"))
        if not matches:
            raise AudioProcessingError(f"Demucs 执行完成但未找到 vocals.wav（目录: {demucs_out}）")
        raw_vocals = matches[0]

    extract_audio(
        input_video=raw_vocals,
        output_wav=output_vocals_wav,
        sample_rate=16000,
        channels=1,
        ffmpeg_path=ffmpeg_path,
        cancel_check=cancel_check,
    )

    shutil.rmtree(demucs_out, ignore_errors=True)
    release_gpu_memory()
    return output_vocals_wav


def get_wav_duration_sec(wav_path: Path) -> float:
    """Return WAV audio duration in seconds using Python's stdlib wave module."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate > 0 else 0.0


def _detect_silence_midpoints(
    input_wav: Path,
    ffmpeg_bin: str,
    noise_db: float = -35.0,
    min_silence_sec: float = 0.35,
    cancel_check: CancelCheck | None = None,
) -> list[float]:
    """Detect silence interval midpoints (seconds) using FFmpeg `silencedetect`."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-i",
        str(input_wav),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_silence_sec}",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = run_subprocess(cmd, timeout=60.0, cancel_check=cancel_check)
    except InterruptedError:
        raise
    except Exception:
        return []

    midpoints: list[float] = []
    current_start: float | None = None
    for line in proc.stderr.splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            current_start = float(m_start.group(1))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end and current_start is not None:
            end_val = float(m_end.group(1))
            if end_val >= current_start:
                midpoints.append((current_start + end_val) / 2.0)
            current_start = None
    return midpoints


def _compute_silence_aligned_boundaries(
    duration: float,
    chunk_sec: int,
    silence_midpoints: list[float],
    search_window_sec: float = 30.0,
) -> list[tuple[float, float]]:
    """Compute `(start_sec, dur_sec)` spans snapped to nearest silence within ±search_window_sec."""
    if duration <= chunk_sec or duration <= 0:
        return [(0.0, duration)]

    boundaries: list[float] = [0.0]
    cursor = 0.0
    min_step = max(30.0, chunk_sec * 0.5)
    while cursor + chunk_sec < duration - 1.0:
        target = cursor + chunk_sec
        best = target
        best_dist = search_window_sec + 1.0
        for mid in silence_midpoints:
            if mid <= cursor + min_step or mid >= duration - 1.0:
                continue
            dist = abs(mid - target)
            if dist <= search_window_sec and dist < best_dist:
                best_dist = dist
                best = mid
        boundaries.append(best)
        cursor = best
    boundaries.append(duration)

    spans: list[tuple[float, float]] = []
    for i in range(len(boundaries) - 1):
        seg_start = boundaries[i]
        seg_dur = boundaries[i + 1] - seg_start
        if seg_dur > 0.1:
            spans.append((seg_start, seg_dur))
    return spans or [(0.0, duration)]


def prepare_audio_chunks_for_api(
    input_wav: Path,
    work_dir: Path,
    chunk_sec: int = 900,
    bitrate: str = "64k",
    ffmpeg_path: str = "ffmpeg",
    cancel_check: CancelCheck | None = None,
) -> list[tuple[Path, int]]:
    """Compress WAV into mono MP3 chunk(s) under cloud ASR upload limits (e.g. 25MB).

    For long audio that requires splitting, detects natural silences near each chunk boundary
    so anime dialogue is not sliced mid-sentence. Returns `(chunk_mp3_path, offset_ms)` tuples.
    """
    if not input_wav.exists():
        raise FileNotFoundError(f"音频文件不存在: {input_wav}")

    ffmpeg_bin = resolve_ffmpeg_binary(ffmpeg_path)
    work_dir.mkdir(parents=True, exist_ok=True)
    duration = get_wav_duration_sec(input_wav)
    chunk_sec = max(60, int(chunk_sec))
    needs_split = duration > chunk_sec and math.ceil(duration / chunk_sec) > 1

    if needs_split:
        silences = _detect_silence_midpoints(input_wav, ffmpeg_bin, cancel_check=cancel_check)
        spans = _compute_silence_aligned_boundaries(duration, chunk_sec, silences)
    else:
        spans = [(0.0, duration)]

    chunks: list[tuple[Path, int]] = []
    for idx, (start_sec, span_dur) in enumerate(spans):
        if cancel_check and cancel_check():
            raise InterruptedError("任务已被用户取消")
        out_mp3 = work_dir / f"asr_chunk_{idx:03d}.mp3"
        cmd = [ffmpeg_bin, "-y"]
        if len(spans) > 1:
            cmd.extend(["-ss", f"{start_sec:.3f}", "-t", f"{span_dur:.3f}"])
        cmd.extend(
            [
                "-i",
                str(input_wav),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                bitrate,
                str(out_mp3),
            ]
        )
        proc = run_subprocess(cmd, cancel_check=cancel_check)
        if proc.returncode != 0 or not out_mp3.exists():
            raise AudioProcessingError(
                f"FFmpeg 压缩/切分云端 ASR 音频失败 (code={proc.returncode}): "
                f"{proc.stderr.strip()[-500:]}"
            )
        chunks.append((out_mp3, int(round(start_sec * 1000))))
    return chunks


def release_gpu_memory() -> None:
    """Release cached GPU memory (NVIDIA CUDA or macOS Metal MPS) between heavy AI stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            mps_mod = getattr(torch, "mps", None)
            if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
                mps_mod.empty_cache()
    except ImportError:
        pass
