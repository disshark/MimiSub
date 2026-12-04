"""Automatic Speech Recognition (ASR) backends: Local faster-whisper, MLX & Cloud Whisper API."""

from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import httpx
import pysubs2

from mimisub.audio import prepare_audio_chunks_for_api, release_gpu_memory
from mimisub.models import (
    ASRConfig,
    CancelCheck,
    DeviceType,
    ExecutionMode,
    SubtitleSegment,
)
from mimisub.platform_utils import run_subprocess
from mimisub.plugins import build_plugin_subprocess_env, get_plugin_python
from mimisub.providers import resolve_api_key
from mimisub.subtitle import clean_asr_segments, split_segment_by_words


class ASRError(RuntimeError):
    """Raised when speech recognition fails."""


class ASRBackend(Protocol):
    """Protocol implemented by all ASR engines."""

    def transcribe(
        self,
        audio_path: Path,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[SubtitleSegment]: ...


def _sleep_cancelable(seconds: float, cancel_check: CancelCheck | None = None) -> None:
    """Sleep while remaining responsive to cancellation and compatible with `time.sleep` mocks."""
    if cancel_check is None:
        time.sleep(max(0.0, seconds))
        return
    remaining = max(0.0, seconds)
    while remaining > 0:
        if cancel_check():
            raise InterruptedError("用户取消了云端语音识别")
        chunk = min(0.1, remaining)
        time.sleep(chunk)
        remaining -= chunk


def _is_low_confidence_hallucination(
    no_speech_prob: float | None = None,
    avg_logprob: float | None = None,
    compression_ratio: float | None = None,
) -> bool:
    """Use Whisper quality telemetry to filter silent/music OP/ED phantom outputs."""
    if compression_ratio is not None and compression_ratio > 2.4:
        return True
    if (
        no_speech_prob is not None
        and avg_logprob is not None
        and no_speech_prob > 0.85
        and avg_logprob < -1.2
    ):
        return True
    return False


def detect_asr_device(config: ASRConfig) -> tuple[str, str]:
    """Determine `(device, compute_type)` for CTranslate2 / faster-whisper."""
    cuda_available = False
    try:
        import ctranslate2

        cuda_available = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        cuda_available = False

    if config.device == DeviceType.CUDA:
        if not cuda_available:
            raise ASRError("已指定 CUDA，但 CTranslate2 未检测到可用 NVIDIA GPU")
        device = "cuda"
    elif config.device == DeviceType.CPU:
        device = "cpu"
    else:
        device = "cuda" if cuda_available else "cpu"

    if config.compute_type != "auto":
        compute_type = config.compute_type
    else:
        compute_type = "float16" if device == "cuda" else "int8"

    return device, compute_type


def _effective_asr_language(lang: str | None) -> str | None:
    """Normalize ASR language code (`auto` / empty -> None for Whisper auto-detection)."""
    cleaned = (lang or "").strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    return cleaned


_FASTER_WHISPER_WORKER_SCRIPT = r"""
import json, sys

def emit(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()

try:
    req = json.loads(sys.stdin.read())
    import ctranslate2
    from faster_whisper import WhisperModel

    cuda_ok = False
    try:
        cuda_ok = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        cuda_ok = False

    req_dev = req.get("device", "auto")
    if req_dev == "cuda":
        if not cuda_ok:
            raise RuntimeError("已指定 CUDA，但当前本地语音插件未检测到可用 NVIDIA GPU")
        device = "cuda"
    elif req_dev == "cpu":
        device = "cpu"
    else:
        device = "cuda" if cuda_ok else "cpu"

    compute_type = req.get("compute_type", "auto")
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    model_name = req["model"]
    emit({
        "event": "progress",
        "ratio": 0.03,
        "message": f"正在加载本地 ASR 模型 {model_name} ({device}/{compute_type})...",
    })
    model = WhisperModel(model_name, device=device, compute_type=compute_type)

    kwargs = {
        "language": req.get("language"),
        "beam_size": int(req.get("beam_size", 5)),
        "vad_filter": bool(req.get("vad_filter", True)),
        "condition_on_previous_text": bool(req.get("condition_on_previous_text", False)),
        "word_timestamps": bool(req.get("word_timestamps", True)),
    }
    if kwargs["vad_filter"]:
        ms = int(req.get("vad_min_silence_ms", 500))
        kwargs["vad_parameters"] = {"min_silence_duration_ms": ms}
    if req.get("initial_prompt"):
        kwargs["initial_prompt"] = req["initial_prompt"]

    segments_iter, info = model.transcribe(req["audio_path"], **kwargs)
    duration = max(float(getattr(info, "duration", 0.0) or 0.0), 1.0)
    out = []
    for seg in segments_iter:
        text = (seg.text or "").strip()
        if not text:
            continue
        words = []
        for w in (getattr(seg, "words", None) or []):
            if getattr(w, "word", None):
                words.append([
                    max(0, int(round(float(w.start) * 1000))),
                    max(0, int(round(float(w.end) * 1000))),
                    str(w.word),
                ])
        out.append({
            "start_ms": max(0, int(round(float(seg.start) * 1000))),
            "end_ms": max(0, int(round(float(seg.end) * 1000))),
            "text": text,
            "words": words,
            "no_speech_prob": getattr(seg, "no_speech_prob", None),
            "avg_logprob": getattr(seg, "avg_logprob", None),
            "compression_ratio": getattr(seg, "compression_ratio", None),
        })
        ratio = min(0.98, max(0.05, float(seg.end) / duration))
        msg = f"已识别 {len(out)} 句 ({seg.end:.1f}s / {duration:.1f}s)"
        emit({"event": "progress", "ratio": ratio, "message": msg})
    emit({"event": "result", "segments": out})
except Exception as exc:
    emit({"event": "error", "message": str(exc)})
    sys.exit(1)
"""


_MLX_WHISPER_WORKER_SCRIPT = r"""
import json, sys

def emit(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()

try:
    req = json.loads(sys.stdin.read())
    import mlx_whisper

    emit({
        "event": "progress",
        "ratio": 0.1,
        "message": f"正在使用 Apple Silicon MLX ({req['model']}) 识别音频...",
    })
    result = mlx_whisper.transcribe(
        req["audio_path"],
        path_or_hf_repo=req["model"],
        language=req.get("language"),
        condition_on_previous_text=bool(req.get("condition_on_previous_text", False)),
        word_timestamps=bool(req.get("word_timestamps", True)),
    )
    out = []
    for item in result.get("segments", []):
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        out.append({
            "start_ms": max(0, int(round(float(item.get("start", 0.0)) * 1000))),
            "end_ms": max(0, int(round(float(item.get("end", 0.0)) * 1000))),
            "text": text,
            "words": [],
            "no_speech_prob": item.get("no_speech_prob"),
            "avg_logprob": item.get("avg_logprob"),
            "compression_ratio": item.get("compression_ratio"),
        })
    emit({"event": "result", "segments": out})
except Exception as exc:
    emit({"event": "error", "message": str(exc)})
    sys.exit(1)
"""


def _run_asr_plugin_worker(
    plugin_id: str,
    worker_script: str,
    payload: dict[str, Any],
    config: ASRConfig,
    on_progress: Callable[[float, str], None] | None,
    cancel_check: CancelCheck | None,
    done_label: str,
) -> list[SubtitleSegment]:
    plugin_py = get_plugin_python(plugin_id)
    if plugin_py is None:
        raise ASRError(
            f"未安装插件 {plugin_id}。请在「设置 → 扩展插件」中一键下载安装，或切换到云端 API。"
        )

    result_items: list[dict[str, Any]] | None = None
    worker_err: str | None = None

    def _handle_line(line: str) -> None:
        nonlocal result_items, worker_err
        text = line.strip()
        if not text.startswith("{"):
            return
        try:
            evt = json.loads(text)
        except json.JSONDecodeError:
            return
        kind = evt.get("event")
        if kind == "progress" and on_progress is not None:
            on_progress(float(evt.get("ratio", 0.0)), str(evt.get("message", "")))
        elif kind == "result":
            result_items = list(evt.get("segments") or [])
        elif kind == "error":
            worker_err = str(evt.get("message") or "插件执行失败")

    proc = run_subprocess(
        [str(plugin_py), "-c", worker_script],
        input_text=json.dumps(payload, ensure_ascii=False),
        cancel_check=cancel_check,
        on_stdout_line=_handle_line,
        env=build_plugin_subprocess_env(plugin_id),
    )

    if worker_err:
        raise ASRError(worker_err)
    if proc.returncode != 0 or result_items is None:
        detail = (proc.stderr or proc.stdout).strip()[-600:]
        raise ASRError(f"本地语音插件 ({plugin_id}) 执行失败 (code={proc.returncode}): {detail}")

    raw_segments: list[SubtitleSegment] = []
    for item in result_items:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        if config.filter_hallucinations and _is_low_confidence_hallucination(
            no_speech_prob=item.get("no_speech_prob"),
            avg_logprob=item.get("avg_logprob"),
            compression_ratio=item.get("compression_ratio"),
        ):
            continue
        words_raw = item.get("words") or []
        if config.word_timestamps and words_raw and len(text) > config.max_segment_chars:
            word_tuples = [(int(w[0]), int(w[1]), str(w[2])) for w in words_raw if len(w) >= 3]
            sub_segs = split_segment_by_words(word_tuples, max_chars=config.max_segment_chars)
            for sub in sub_segs:
                raw_segments.append(sub.model_copy(update={"index": len(raw_segments) + 1}))
        else:
            raw_segments.append(
                SubtitleSegment(
                    index=len(raw_segments) + 1,
                    start_ms=max(0, int(item.get("start_ms", 0))),
                    end_ms=max(0, int(item.get("end_ms", 0))),
                    text_ja=text,
                )
            )

    cleaned = clean_asr_segments(
        raw_segments,
        filter_hallucinations=config.filter_hallucinations,
        max_segment_chars=config.max_segment_chars,
    )
    if on_progress:
        on_progress(1.0, f"{done_label}，共生成 {len(cleaned)} 条时间轴")
    return cleaned


class FasterWhisperASR:
    """Local faster-whisper ASR supporting anime-whisper, kotoba-whisper, and large-v3."""

    def __init__(self, config: ASRConfig, keep_model_loaded: bool = False) -> None:
        self.config = config
        self.keep_model_loaded = keep_model_loaded
        self._model: Any = None
        self._model_key: tuple[str, str, str] | None = None

    def unload(self) -> None:
        """Explicitly release cached WhisperModel weights and GPU VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
            self._model_key = None
            release_gpu_memory()

    def _get_or_load_model(
        self,
        device: str,
        compute_type: str,
        on_progress: Callable[[float, str], None] | None,
    ) -> Any:
        key = (self.config.model, device, compute_type)
        if self._model is not None and self._model_key == key:
            if on_progress:
                on_progress(0.05, f"复用已加载本地 ASR 模型 {self.config.model} ({device})...")
            return self._model

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ASRError(
                "未安装 faster-whisper。请运行 `uv sync --extra asr` 或 "
                "`pip install 'mimisub[asr]'` 后重试；若无显卡也可切换到「云端 API 模式」。"
            ) from exc

        if on_progress:
            on_progress(
                0.02,
                f"正在加载本地 ASR 模型 {self.config.model} ({device}/{compute_type})...",
            )
        model = WhisperModel(self.config.model, device=device, compute_type=compute_type)
        if self.keep_model_loaded:
            self._model = model
            self._model_key = key
        return model

    def transcribe(
        self,
        audio_path: Path,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[SubtitleSegment]:
        if not audio_path.exists():
            raise FileNotFoundError(f"待识别音频不存在: {audio_path}")

        if importlib.util.find_spec("faster_whisper") is None:
            if get_plugin_python("local-asr") is not None:
                initial_prompt = self.config.initial_prompt
                if "anime-whisper" in self.config.model.lower() and initial_prompt:
                    initial_prompt = None
                return _run_asr_plugin_worker(
                    plugin_id="local-asr",
                    worker_script=_FASTER_WHISPER_WORKER_SCRIPT,
                    payload={
                        "audio_path": str(audio_path),
                        "model": self.config.model,
                        "device": self.config.device.value,
                        "compute_type": self.config.compute_type,
                        "language": _effective_asr_language(self.config.language),
                        "beam_size": self.config.beam_size,
                        "vad_filter": self.config.vad_filter,
                        "vad_min_silence_ms": self.config.vad_min_silence_ms,
                        "condition_on_previous_text": self.config.condition_on_previous_text,
                        "word_timestamps": self.config.word_timestamps,
                        "initial_prompt": initial_prompt,
                    },
                    config=self.config,
                    on_progress=on_progress,
                    cancel_check=cancel_check,
                    done_label="本地语音识别完成",
                )
            raise ASRError(
                "未安装本地语音识别插件 (faster-whisper)。"
                "请在「设置 → 扩展插件」中一键下载安装，或切换到「云端 API」。"
            )

        device, compute_type = detect_asr_device(self.config)
        model = self._get_or_load_model(device, compute_type, on_progress)
        raw_segments: list[SubtitleSegment] = []

        try:
            # anime-whisper fine-tune explicitly warns against passing initial_prompt.
            initial_prompt = self.config.initial_prompt
            if "anime-whisper" in self.config.model.lower() and initial_prompt:
                if on_progress:
                    on_progress(
                        0.05,
                        "检测到 anime-whisper 模型，已自动忽略 initial_prompt 以防幻觉。",
                    )
                initial_prompt = None

            transcribe_kwargs: dict[str, object] = {
                "language": _effective_asr_language(self.config.language),
                "beam_size": self.config.beam_size,
                "vad_filter": self.config.vad_filter,
                "condition_on_previous_text": self.config.condition_on_previous_text,
                "word_timestamps": self.config.word_timestamps,
            }
            if self.config.vad_filter:
                transcribe_kwargs["vad_parameters"] = {
                    "min_silence_duration_ms": self.config.vad_min_silence_ms
                }
            if initial_prompt:
                transcribe_kwargs["initial_prompt"] = initial_prompt

            segments_iter, info = model.transcribe(str(audio_path), **transcribe_kwargs)
            duration = max(float(getattr(info, "duration", 0.0) or 0.0), 1.0)

            for seg in segments_iter:
                if cancel_check and cancel_check():
                    raise InterruptedError("用户取消了语音识别任务")
                text = (seg.text or "").strip()
                if not text:
                    continue

                if self.config.filter_hallucinations and _is_low_confidence_hallucination(
                    no_speech_prob=getattr(seg, "no_speech_prob", None),
                    avg_logprob=getattr(seg, "avg_logprob", None),
                    compression_ratio=getattr(seg, "compression_ratio", None),
                ):
                    continue

                words_attr = getattr(seg, "words", None)
                if (
                    self.config.word_timestamps
                    and words_attr
                    and len(text) > self.config.max_segment_chars
                ):
                    word_tuples = [
                        (
                            max(0, int(round(float(w.start) * 1000))),
                            max(0, int(round(float(w.end) * 1000))),
                            str(w.word or ""),
                        )
                        for w in words_attr
                        if getattr(w, "word", None)
                    ]
                    sub_segs = split_segment_by_words(
                        word_tuples,
                        max_chars=self.config.max_segment_chars,
                    )
                    for sub in sub_segs:
                        raw_segments.append(
                            sub.model_copy(update={"index": len(raw_segments) + 1})
                        )
                else:
                    raw_segments.append(
                        SubtitleSegment(
                            index=len(raw_segments) + 1,
                            start_ms=max(0, int(round(seg.start * 1000))),
                            end_ms=max(0, int(round(seg.end * 1000))),
                            text_ja=text,
                        )
                    )

                if on_progress:
                    ratio = min(0.98, max(0.05, seg.end / duration))
                    msg = f"已识别 {len(raw_segments)} 句 ({seg.end:.1f}s / {duration:.1f}s)"
                    on_progress(ratio, msg)
        finally:
            if not self.keep_model_loaded:
                del model
                release_gpu_memory()

        cleaned = clean_asr_segments(
            raw_segments,
            filter_hallucinations=self.config.filter_hallucinations,
            max_segment_chars=self.config.max_segment_chars,
        )
        if on_progress:
            on_progress(1.0, f"本地语音识别完成，共生成 {len(cleaned)} 条日文时间轴")
        return cleaned


class OpenAIWhisperAPIASR:
    """Cloud / remote OpenAI-compatible `/audio/transcriptions` ASR backend.

    Works with OpenAI (`whisper-1`), Groq (`whisper-large-v3`), SiliconFlow,
    or self-hosted faster-whisper-server / Speaches. Automatically compresses and silence-splits
    long anime audio into MP3 chunks so uploads stay comfortably under 25MB API limits.
    """

    def __init__(
        self,
        config: ASRConfig,
        ffmpeg_path: str = "ffmpeg",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.ffmpeg_path = ffmpeg_path
        self._external_client = http_client

    def _resolved_api_key(self) -> str:
        return resolve_api_key(
            self.config.api_key,
            env_var=self.config.api_key_env,
            fallback_env="MIMISUB_ASR_API_KEY",
        )

    def _get_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        api_key = self._resolved_api_key()
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return httpx.Client(
            base_url=self.config.api_base_url.rstrip("/"),
            headers=headers,
            timeout=self.config.api_timeout_sec,
        )

    def test_connection(self) -> tuple[bool, str, list[str]]:
        """Check connectivity and authentication against the configured ASR API endpoint."""
        api_key = self._resolved_api_key()
        if not api_key and not self._is_local_url(self.config.api_base_url):
            env_hint = self.config.api_key_env or "MIMISUB_ASR_API_KEY"
            return False, f"未填写 ASR API Key（也可设置环境变量 {env_hint}）", []

        client = self._get_client()
        close_after = self._external_client is None
        try:
            resp = client.get("/models")
            if resp.status_code == 200:
                data = resp.json()
                models = [
                    str(m.get("id"))
                    for m in data.get("data", [])
                    if isinstance(m, dict) and m.get("id")
                ]
                return True, f"ASR API 连接成功（可用模型 {len(models)} 个）", models
            if resp.status_code in {401, 403}:
                return False, f"ASR API 鉴权失败 (HTTP {resp.status_code})，请检查 API Key", []
            return False, f"ASR API 返回 HTTP {resp.status_code}: {resp.text[:200]}", []
        except Exception as exc:
            return False, f"无法连接 ASR API ({self.config.api_base_url}): {exc}", []
        finally:
            if close_after:
                client.close()

    @staticmethod
    def _is_local_url(url: str) -> bool:
        lower = url.lower()
        return any(host in lower for host in ("127.0.0.1", "localhost", "0.0.0.0"))

    def _upload_chunk(
        self,
        client: httpx.Client,
        chunk_path: Path,
        offset_ms: int,
        cancel_check: CancelCheck | None,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> list[SubtitleSegment]:
        fmt = self.config.api_response_format or "verbose_json"
        form_data: dict[str, str] = {
            "model": self.config.api_model,
            "response_format": fmt,
        }
        eff_lang = _effective_asr_language(self.config.language)
        if eff_lang:
            form_data["language"] = eff_lang
        if self.config.initial_prompt:
            form_data["prompt"] = self.config.initial_prompt

        last_err = ""
        for attempt in range(self.config.api_max_retries + 1):
            if cancel_check and cancel_check():
                raise InterruptedError("用户取消了云端语音识别")
            try:
                with chunk_path.open("rb") as f:
                    files = {"file": (chunk_path.name, f, "audio/mpeg")}
                    resp = client.post("/audio/transcriptions", data=form_data, files=files)

                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    if attempt < self.config.api_max_retries:
                        retry_after = resp.headers.get("Retry-After")
                        delay = (
                            float(retry_after)
                            if retry_after and retry_after.isdigit()
                            else float(2**attempt)
                        )
                        _sleep_cancelable(min(delay, 30.0), cancel_check)
                        continue
                    raise ASRError(f"云端 ASR 接口限流或服务异常: {last_err}")

                if resp.status_code >= 400:
                    raise ASRError(
                        f"云端 ASR 请求失败 (HTTP {resp.status_code}): {resp.text[:400]}"
                    )

                segs, lacked_timestamps = _parse_api_transcription(
                    resp,
                    offset_ms=offset_ms,
                    response_format=fmt,
                    filter_hallucinations=self.config.filter_hallucinations,
                )
                if lacked_timestamps and on_progress:
                    on_progress(
                        0.85,
                        f"警告：{self.config.api_model} 未返回分段时间戳，已按标点粗分；"
                        "建议改用支持 verbose_json 时间轴的 Groq/OpenAI Whisper",
                    )
                return segs
            except httpx.HTTPError as exc:
                last_err = str(exc)
                if attempt < self.config.api_max_retries:
                    _sleep_cancelable(min(2**attempt, 15.0), cancel_check)
                    continue
                raise ASRError(f"云端 ASR 网络请求失败: {last_err}") from exc

        raise ASRError(f"云端 ASR 识别失败: {last_err}")

    def transcribe(
        self,
        audio_path: Path,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[SubtitleSegment]:
        if not audio_path.exists():
            raise FileNotFoundError(f"待识别音频不存在: {audio_path}")

        api_key = self._resolved_api_key()
        needs_key = (
            not api_key
            and not self._is_local_url(self.config.api_base_url)
            and self._external_client is None
        )
        if needs_key:
            env_hint = self.config.api_key_env or "MIMISUB_ASR_API_KEY"
            raise ASRError(
                f"当前已选择云端 ASR API ({self.config.provider})，但未配置 API Key。"
                f"请在配置/界面填写或设置环境变量 {env_hint}。"
            )

        if on_progress:
            on_progress(0.05, f"正在压缩音频以适配云端 ASR ({self.config.api_model})...")

        temp_dir = Path(tempfile.mkdtemp(prefix="mimisub_api_asr_"))
        raw_segments: list[SubtitleSegment] = []
        client = self._get_client()
        close_after = self._external_client is None

        try:
            chunks = prepare_audio_chunks_for_api(
                input_wav=audio_path,
                work_dir=temp_dir,
                chunk_sec=self.config.api_max_chunk_sec,
                ffmpeg_path=self.ffmpeg_path,
                cancel_check=cancel_check,
            )
            total_chunks = len(chunks)
            for idx, (chunk_mp3, offset_ms) in enumerate(chunks, start=1):
                if cancel_check and cancel_check():
                    raise InterruptedError("用户取消了云端语音识别")
                if on_progress:
                    ratio = 0.1 + 0.85 * ((idx - 1) / total_chunks)
                    on_progress(
                        ratio,
                        f"正在上传并识别音频分片 {idx}/{total_chunks} ({self.config.api_model})...",
                    )
                chunk_segs = self._upload_chunk(
                    client=client,
                    chunk_path=chunk_mp3,
                    offset_ms=offset_ms,
                    cancel_check=cancel_check,
                    on_progress=on_progress,
                )
                raw_segments.extend(chunk_segs)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
            if close_after:
                client.close()

        cleaned = clean_asr_segments(
            raw_segments,
            filter_hallucinations=self.config.filter_hallucinations,
            max_segment_chars=self.config.max_segment_chars,
        )
        if on_progress:
            on_progress(1.0, f"云端 ASR 识别完成，共生成 {len(cleaned)} 条日文时间轴")
        return cleaned


def _parse_api_transcription(
    resp: httpx.Response,
    offset_ms: int,
    response_format: str,
    filter_hallucinations: bool = True,
) -> tuple[list[SubtitleSegment], bool]:
    """Parse `verbose_json` or `srt` responses returned by OpenAI-compatible ASR endpoints.

    Returns `(segments, lacked_timestamps)`.
    """
    content_type = resp.headers.get("content-type", "").lower()

    if response_format == "srt" or ("json" not in content_type and "-->" in resp.text):
        subs = pysubs2.SSAFile.from_string(resp.text, format_="srt")
        return (
            [
                SubtitleSegment(
                    index=idx,
                    start_ms=max(0, ev.start + offset_ms),
                    end_ms=max(ev.start + offset_ms + 200, ev.end + offset_ms),
                    text_ja=ev.plaintext.strip(),
                )
                for idx, ev in enumerate(subs.events, start=1)
                if ev.plaintext.strip()
            ],
            False,
        )

    data = resp.json()
    segments_raw = data.get("segments")
    if isinstance(segments_raw, list) and segments_raw:
        result: list[SubtitleSegment] = []
        for item in segments_raw:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            if filter_hallucinations and _is_low_confidence_hallucination(
                no_speech_prob=item.get("no_speech_prob"),
                avg_logprob=item.get("avg_logprob"),
                compression_ratio=item.get("compression_ratio"),
            ):
                continue
            start_ms = max(0, int(round(float(item.get("start", 0.0)) * 1000)) + offset_ms)
            end_ms = max(
                start_ms + 200,
                int(round(float(item.get("end", 0.0)) * 1000)) + offset_ms,
            )
            result.append(
                SubtitleSegment(
                    index=len(result) + 1,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text_ja=text,
                )
            )
        return result, False

    # Some lightweight ASR APIs (e.g. SenseVoiceSmall) return plain `{"text": "..."}`
    plain_text = str(data.get("text", "")).strip()
    if plain_text:
        duration_ms = int(round(float(data.get("duration", 5.0)) * 1000))
        return (
            [
                SubtitleSegment(
                    index=1,
                    start_ms=offset_ms,
                    end_ms=offset_ms + max(1000, duration_ms),
                    text_ja=plain_text,
                )
            ],
            True,
        )
    return [], False


class MLXWhisperASR:
    """macOS Apple Silicon native Metal GPU ASR backend via `mlx-whisper`."""

    def __init__(self, config: ASRConfig) -> None:
        self.config = config

    def transcribe(
        self,
        audio_path: Path,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[SubtitleSegment]:
        if not audio_path.exists():
            raise FileNotFoundError(f"待识别音频不存在: {audio_path}")
        if cancel_check and cancel_check():
            raise InterruptedError("用户取消了语音识别任务")
        if importlib.util.find_spec("mlx_whisper") is None:
            if get_plugin_python("mlx-asr") is not None:
                return _run_asr_plugin_worker(
                    plugin_id="mlx-asr",
                    worker_script=_MLX_WHISPER_WORKER_SCRIPT,
                    payload={
                        "audio_path": str(audio_path),
                        "model": self.config.model,
                        "language": _effective_asr_language(self.config.language),
                        "condition_on_previous_text": self.config.condition_on_previous_text,
                        "word_timestamps": self.config.word_timestamps,
                    },
                    config=self.config,
                    on_progress=on_progress,
                    cancel_check=cancel_check,
                    done_label="MLX 识别完成",
                )
            raise ASRError(
                "未安装 mlx-whisper 插件（仅 macOS Apple Silicon 可用）。"
                "请在「设置 → 扩展插件」中一键安装，或改用 faster-whisper / 云端 API。"
            )
        try:
            import mlx_whisper
        except ImportError as exc:
            raise ASRError(
                "未安装 mlx-whisper 插件（仅 macOS Apple Silicon 可用）。"
                "请在「设置 → 扩展插件」中一键安装，或改用 faster-whisper / 云端 API。"
            ) from exc

        if on_progress:
            on_progress(0.1, f"正在使用 Apple Silicon MLX ({self.config.model}) 识别音频...")

        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=self.config.model,
            language=_effective_asr_language(self.config.language),
            condition_on_previous_text=self.config.condition_on_previous_text,
            word_timestamps=self.config.word_timestamps,
        )
        raw_segments: list[SubtitleSegment] = []
        for item in result.get("segments", []):
            if cancel_check and cancel_check():
                raise InterruptedError("用户取消了语音识别任务")
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            if self.config.filter_hallucinations and _is_low_confidence_hallucination(
                no_speech_prob=item.get("no_speech_prob"),
                avg_logprob=item.get("avg_logprob"),
                compression_ratio=item.get("compression_ratio"),
            ):
                continue
            raw_segments.append(
                SubtitleSegment(
                    index=len(raw_segments) + 1,
                    start_ms=max(0, int(round(float(item.get("start", 0.0)) * 1000))),
                    end_ms=max(0, int(round(float(item.get("end", 0.0)) * 1000))),
                    text_ja=text,
                )
            )
        cleaned = clean_asr_segments(
            raw_segments,
            filter_hallucinations=self.config.filter_hallucinations,
            max_segment_chars=self.config.max_segment_chars,
        )
        if on_progress:
            on_progress(1.0, f"MLX 识别完成，共生成 {len(cleaned)} 条日文时间轴")
        return cleaned


def create_asr_backend(
    config: ASRConfig,
    ffmpeg_path: str = "ffmpeg",
    keep_model_loaded: bool = False,
) -> ASRBackend:
    """Factory creating Local FasterWhisper, macOS MLXWhisper, or Cloud Whisper API backend."""
    if config.mode == ExecutionMode.API:
        return OpenAIWhisperAPIASR(config=config, ffmpeg_path=ffmpeg_path)
    if config.provider == "local_mlx_whisper" or config.model.startswith("mlx-community/"):
        return MLXWhisperASR(config=config)
    return FasterWhisperASR(config=config, keep_model_loaded=keep_model_loaded)


class MockASR:
    """Deterministic lightweight ASR backend for local development without a GPU and tests."""

    def __init__(self, sample_segments: list[SubtitleSegment] | None = None) -> None:
        self.sample_segments = sample_segments
        self.calls: int = 0

    def transcribe(
        self,
        audio_path: Path,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[SubtitleSegment]:
        self.calls += 1
        if cancel_check and cancel_check():
            raise InterruptedError("任务已取消")
        if on_progress:
            on_progress(0.5, f"[MockASR] 模拟识别 {audio_path.name}...")
        if self.sample_segments is not None:
            result = [seg.model_copy(deep=True) for seg in self.sample_segments]
        else:
            result = [
                SubtitleSegment(
                    index=1,
                    start_ms=200,
                    end_ms=1400,
                    text_ja="おはよう、今日もいい天気だね。",
                ),
                SubtitleSegment(
                    index=2,
                    start_ms=1500,
                    end_ms=2800,
                    text_ja="早く行こう、遅刻しちゃうよ！",
                ),
            ]
        if on_progress:
            on_progress(1.0, f"[MockASR] 完成，共 {len(result)} 条字幕")
        return result
