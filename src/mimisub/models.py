"""Core data models and configuration schemas for mimisub."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from mimisub.platform_utils import default_cjk_fonts


class ExecutionMode(str, Enum):
    LOCAL = "local"
    API = "api"
    CLI = "cli"  # Local official AI CLI (`gemini` / `codex` / `claude`)


class DeviceType(str, Enum):
    AUTO = "auto"
    CUDA = "cuda"
    MPS = "mps"  # macOS Apple Silicon Metal GPU (Demucs / PyTorch)
    CPU = "cpu"


class PromptPreset(str, Enum):
    GENERAL = "general"
    SAKURA = "sakura"


class SubtitleFormat(str, Enum):
    BILINGUAL_ASS = "bilingual_ass"
    ZH_ASS = "zh_ass"
    ZH_SRT = "zh_srt"
    BILINGUAL_SRT = "bilingual_srt"
    BOTH = "both"  # Bilingual ASS + ZH SRT


class EmbedMode(str, Enum):
    NONE = "none"
    SOFT = "soft"  # Mux into MKV without re-encoding
    HARD = "hard"  # Burn subtitles into video frames


class PipelineStage(str, Enum):
    AUDIO = "audio"
    VOCALS = "vocals"
    ASR = "asr"
    TRANSLATE = "translate"
    SUBTITLE = "subtitle"
    VIDEO = "video"


class SubtitleSegment(BaseModel):
    """A single timed subtitle line."""

    index: int = Field(ge=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text_ja: str = ""
    text_zh: str = ""

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


class GlossaryEntry(BaseModel):
    """A proper noun / terminology translation rule."""

    src: str
    dst: str
    note: str = ""


class DemucsConfig(BaseModel):
    enabled: bool = False
    model: str = "htdemucs"
    device: DeviceType = DeviceType.AUTO
    shifts: int = Field(default=1, ge=1, le=5)


class ASRConfig(BaseModel):
    """Speech recognition config supporting both local faster-whisper and Cloud Whisper API."""

    mode: ExecutionMode = ExecutionMode.LOCAL
    provider: str = "local_anime_whisper"

    # Local faster-whisper settings
    model: str = "litagin/anime-whisper-ct2"
    language: str = "ja"
    audio_stream_index: int | None = None  # None = auto-prefer Japanese track via ffprobe
    device: DeviceType = DeviceType.AUTO
    compute_type: str = "auto"  # auto / float16 / int8 / int8_float16
    beam_size: int = Field(default=5, ge=1, le=10)
    vad_filter: bool = True
    vad_min_silence_ms: int = Field(default=500, ge=100, le=5000)
    word_timestamps: bool = True
    # Note: anime-whisper specifically warns NOT to pass initial_prompt.
    initial_prompt: str | None = None
    condition_on_previous_text: bool = False

    # Cloud / remote OpenAI-compatible ASR API settings (/audio/transcriptions)
    api_base_url: str = "https://api.groq.com/openai/v1"
    api_key: str = ""
    api_key_env: str | None = "GROQ_API_KEY"
    api_model: str = "whisper-large-v3"
    api_response_format: str = "verbose_json"  # verbose_json / srt
    api_timeout_sec: float = Field(default=300.0, ge=10.0, le=1800.0)
    api_max_chunk_sec: int = Field(default=900, ge=60, le=3600)
    api_max_retries: int = Field(default=3, ge=0, le=10)

    # Shared post-processing
    filter_hallucinations: bool = True
    max_segment_chars: int = Field(default=42, ge=10, le=200)

    @property
    def active_model_name(self) -> str:
        return self.api_model if self.mode == ExecutionMode.API else self.model


class TranslatorConfig(BaseModel):
    """LLM subtitle translation config supporting Local, Cloud API, and Official AI CLIs."""

    mode: ExecutionMode = ExecutionMode.LOCAL
    provider: str = "ollama"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = "ollama"
    api_key_env: str | None = None
    cli_command: str = ""  # Used when mode == ExecutionMode.CLI (e.g. `agy`, `codex`, `claude`)
    model: str = "qwen3:14b"
    source_language: str = "auto"  # "auto" inherits ASR language or lets LLM auto-detect
    target_language: str = "zh-CN"  # Any target language code/name (zh-CN, zh-TW, en, ja, ko, ...)
    prompt_preset: PromptPreset = PromptPreset.GENERAL
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    batch_size: int = Field(default=20, ge=1, le=100)
    context_lines: int = Field(default=6, ge=0, le=30)
    lookahead_lines: int = Field(default=3, ge=0, le=10)
    timeout_sec: float = Field(default=120.0, ge=5.0, le=1200.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    max_concurrency: int = Field(default=1, ge=1, le=8)
    json_mode: bool = False
    glossary_path: str | None = None
    custom_system_prompt: str | None = None
    disable_thinking: bool = True  # Useful for Qwen3 models in Ollama/vLLM


class SubtitleStyleConfig(BaseModel):
    format: SubtitleFormat = SubtitleFormat.BOTH
    zh_font: str = Field(default_factory=lambda: default_cjk_fonts()[0])
    zh_font_size: int = Field(default=56, ge=12, le=140)
    jp_font: str = Field(default_factory=lambda: default_cjk_fonts()[1])
    jp_font_size: int = Field(default=34, ge=10, le=100)
    play_res_x: int = Field(default=1920, ge=320)
    play_res_y: int = Field(default=1080, ge=240)
    margin_v_zh: int = Field(default=42, ge=0, le=300)
    margin_v_jp: int = Field(default=105, ge=0, le=400)


class VideoOutputConfig(BaseModel):
    embed_mode: EmbedMode = EmbedMode.SOFT
    crf: int = Field(default=18, ge=0, le=51)
    preset: str = "medium"
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"


class QCConfig(BaseModel):
    """Configurable thresholds for automated anime subtitle quality inspection."""

    min_duration_ms: int = Field(default=450, ge=100, le=5000)
    max_duration_ms: int = Field(default=8000, ge=1000, le=30000)
    max_zh_chars: int = Field(default=28, ge=8, le=120)
    max_cps: float = Field(default=10.0, ge=3.0, le=40.0)


class AppConfig(BaseModel):
    """Top-level configuration shared across CLI, GUI, and pipeline."""

    demucs: DemucsConfig = Field(default_factory=DemucsConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    translator: TranslatorConfig = Field(default_factory=TranslatorConfig)
    subtitle: SubtitleStyleConfig = Field(default_factory=SubtitleStyleConfig)
    video: VideoOutputConfig = Field(default_factory=VideoOutputConfig)
    qc: QCConfig = Field(default_factory=QCConfig)
    use_cache: bool = True
    cache_dir_name: str = ".mimisub_cache"


class ProgressEvent(BaseModel):
    """Structured progress update emitted by the pipeline."""

    stage: PipelineStage
    progress: float = Field(ge=0.0, le=1.0)  # Overall progress 0.0..1.0
    stage_progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str


class PipelineResult(BaseModel):
    """Outputs produced by a full or partial pipeline run."""

    input_video: Path
    output_dir: Path
    cache_dir: Path
    segments: list[SubtitleSegment]
    subtitle_files: dict[str, Path] = Field(default_factory=dict)
    output_video: Path | None = None
    reused_stages: list[PipelineStage] = Field(default_factory=list)


ProgressCallback = Callable[[ProgressEvent], None]
CancelCheck = Callable[[], bool]
