"""FastAPI REST, SSE, security middleware, and video streaming server for MimiSub."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import secrets
import shutil
import sys
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mimisub import __version__
from mimisub.asr import OpenAIWhisperAPIASR
from mimisub.audio import probe_media_info
from mimisub.config import load_config, load_glossary, save_config
from mimisub.model_discovery import discover_asr_models, discover_llm_models
from mimisub.models import (
    AppConfig,
    EmbedMode,
    ExecutionMode,
    GlossaryEntry,
    SubtitleSegment,
)
from mimisub.platform_utils import (
    default_cjk_fonts,
    get_user_config_dir,
    is_apple_silicon,
    is_portable_mode,
    platform_summary,
    resolve_ffmpeg_binary,
)
from mimisub.plugins import (
    PYPI_MIRRORS,
    PluginManager,
    detect_available_cuda_count,
    is_plugin_available,
)
from mimisub.providers import (
    ASR_PRESETS,
    LLM_PRESETS,
    apply_asr_preset,
    apply_llm_preset,
)
from mimisub.qc import inspect_subtitles
from mimisub.server.jobs import JobManager
from mimisub.translator import create_translator_backend
from mimisub.video import check_browser_video_compatibility

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm", ".m4v", ".ts"}
SUBTITLE_EXTENSIONS = {".srt", ".ass", ".ssa"}
_MAX_SUBTITLE_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB cap for subtitle/glossary uploads
_PLACEHOLDER_KEYS = {"", "ollama", "local", "lm-studio"}
_MASK_PREFIX = "••••"


def _mask_secret(value: str) -> str:
    val = (value or "").strip()
    if val in _PLACEHOLDER_KEYS:
        return val
    if len(val) <= 4:
        return _MASK_PREFIX
    return f"{_MASK_PREFIX}{val[-4:]}"


def _is_masked_secret(value: str) -> bool:
    return (value or "").startswith(_MASK_PREFIX)


def _resolve_web_dist_dir() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cand = Path(meipass) / "mimisub" / "web_dist"
            if cand.exists():
                return cand
    return Path(__file__).resolve().parent.parent / "web_dist"


WEB_DIST_DIR = _resolve_web_dist_dir()


class CreateJobRequest(BaseModel):
    video_path: str
    output_dir: str | None = None
    config: AppConfig | None = None
    force: bool = False
    use_mock: bool = False
    glossary_entries: list[GlossaryEntry] | None = None


class BatchJobsRequest(BaseModel):
    paths: list[str]
    output_dir: str | None = None
    config: AppConfig | None = None
    force: bool = False
    use_mock: bool = False
    glossary_entries: list[GlossaryEntry] | None = None


class UpdateSegmentsRequest(BaseModel):
    segments: list[SubtitleSegment]
    config: AppConfig | None = None


class EditActionRequest(BaseModel):
    action: str  # insert | delete | split | merge | shift | fix_overlaps
    segment_index: int | None = None
    offset_ms: int | None = None
    segments: list[SubtitleSegment] | None = None
    config: AppConfig | None = None


class RetranslateRequest(BaseModel):
    config: AppConfig | None = None
    glossary_entries: list[GlossaryEntry] | None = None
    use_mock: bool = False
    async_mode: bool = False


class RetranslateLineRequest(BaseModel):
    segment_index: int = Field(ge=1)
    config: AppConfig | None = None
    glossary_entries: list[GlossaryEntry] | None = None
    use_mock: bool = False


class ExtractGlossaryRequest(BaseModel):
    config: AppConfig | None = None
    use_mock: bool = False


class QCRequest(BaseModel):
    segments: list[SubtitleSegment] | None = None
    glossary_entries: list[GlossaryEntry] | None = None


class ImportSubtitleRequest(BaseModel):
    subtitle_path: str
    video_path: str | None = None
    output_dir: str | None = None
    config: AppConfig | None = None


class AttachVideoRequest(BaseModel):
    video_path: str


class ProbeMediaRequest(BaseModel):
    path: str


class EmbedRequest(BaseModel):
    embed_mode: EmbedMode = EmbedMode.SOFT
    config: AppConfig | None = None
    async_mode: bool = False


class GlossaryPayload(BaseModel):
    entries: list[GlossaryEntry] = Field(default_factory=list)


class ModelDiscoverRequest(BaseModel):
    kind: Literal["asr", "llm"]
    config: AppConfig | None = None
    force: bool = False


class InstallPluginRequest(BaseModel):
    mirror: str = "tsinghua"
    gpu: bool = False


def _parse_env_media_roots() -> list[Path] | None:
    raw = os.environ.get("MIMISUB_MEDIA_ROOTS", "").strip()
    if not raw:
        return None
    roots = [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]
    return roots or None


def create_app(
    config_path: Path | None = None,
    workspace_dir: Path | None = None,
    api_token: str | None = None,
    media_roots: list[Path] | None = None,
    allow_custom_ffmpeg: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg_dir = get_user_config_dir()
    cfg_file = config_path or (cfg_dir / "config.yaml")
    glossary_file = cfg_dir / "glossary.json"
    work_root = (workspace_dir or (cfg_dir / "workspace")).resolve()
    uploads_dir = work_root / "uploads"
    outputs_dir = work_root / "outputs"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    effective_token = (
        api_token if api_token is not None else os.environ.get("MIMISUB_API_TOKEN", "").strip()
    ) or None
    effective_roots = (
        [p.expanduser().resolve() for p in media_roots]
        if media_roots is not None
        else _parse_env_media_roots()
    )

    state: dict[str, Any] = {
        "config": load_config(cfg_file) if cfg_file.exists() else AppConfig(),
        "config_path": cfg_file,
        "glossary_path": glossary_file,
    }
    job_manager = JobManager(state_file=work_root / "jobs.json")
    plugin_manager = PluginManager(config_dir=cfg_dir)

    app = FastAPI(
        title="MimiSub API",
        version=__version__,
        description="Local & Cloud AI Japanese Anime Subtitle Studio Backend",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Optional Bearer / ?token= auth middleware (recommended for LAN deployments)
    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        if effective_token and request.url.path.startswith("/api/"):
            if request.url.path != "/api/health":
                auth_header = request.headers.get("authorization", "")
                bearer = (
                    auth_header[7:].strip()
                    if auth_header.lower().startswith("bearer ")
                    else ""
                )
                query_tok = request.query_params.get("token", "").strip()
                provided = bearer or query_tok
                if not provided or not secrets.compare_digest(provided, effective_token):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "未授权访问：请提供有效的 API Token"},
                    )
        return await call_next(request)

    # Expose internals for testing
    app.state.job_manager = job_manager
    app.state.plugin_manager = plugin_manager
    app.state.uploads_dir = uploads_dir
    app.state.outputs_dir = outputs_dir

    def _allowed_roots() -> list[Path] | None:
        if effective_roots is None:
            return None
        return [uploads_dir.resolve(), outputs_dir.resolve(), *effective_roots]

    def _validate_path_allowed(raw_path: str | Path, must_exist: bool = True) -> Path:
        resolved = Path(raw_path).expanduser().resolve()
        roots = _allowed_roots()
        if roots is not None:
            if not any(resolved == r or resolved.is_relative_to(r) for r in roots):
                raise HTTPException(
                    status_code=403,
                    detail=f"路径不在允许的媒体目录范围内: {raw_path}",
                )
        if must_exist and not resolved.exists():
            raise HTTPException(status_code=404, detail=f"找不到路径: {raw_path}")
        return resolved

    def _validate_video_file(raw_path: str) -> Path:
        resolved = _validate_path_allowed(raw_path, must_exist=True)
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail=f"找不到视频文件: {raw_path}")
        if resolved.suffix.lower() not in VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的视频文件格式 ({resolved.suffix}): {resolved.name}",
            )
        return resolved

    def _validate_subtitle_file(raw_path: str) -> Path:
        resolved = _validate_path_allowed(raw_path, must_exist=True)
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail=f"找不到字幕文件: {raw_path}")
        if resolved.suffix.lower() not in SUBTITLE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的字幕文件格式 ({resolved.suffix}): {resolved.name}",
            )
        return resolved

    def _unmask_incoming_config(incoming: AppConfig | None) -> AppConfig:
        stored: AppConfig = state["config"]
        if incoming is None:
            return stored.model_copy(deep=True)
        cfg = incoming.model_copy(deep=True)
        if _is_masked_secret(cfg.asr.api_key):
            cfg.asr.api_key = stored.asr.api_key
        if _is_masked_secret(cfg.translator.api_key):
            cfg.translator.api_key = stored.translator.api_key
        if not allow_custom_ffmpeg:
            cfg.video.ffmpeg_path = stored.video.ffmpeg_path
            cfg.video.ffprobe_path = stored.video.ffprobe_path
            # Prevent remote RCE via arbitrary CLI executable paths on non-loopback hosts
            if cfg.translator.cli_command not in {"", "agy", "codex", "claude"}:
                cfg.translator.cli_command = stored.translator.cli_command
        return cfg

    def _serialize_public_config(cfg: AppConfig) -> dict[str, Any]:
        data = json.loads(cfg.model_dump_json())
        data["asr"]["api_key"] = _mask_secret(cfg.asr.api_key)
        data["translator"]["api_key"] = _mask_secret(cfg.translator.api_key)
        return data

    def _current_glossary() -> list[GlossaryEntry]:
        if glossary_file.exists():
            try:
                return load_glossary(glossary_file)
            except Exception:
                return []
        cfg: AppConfig = state["config"]
        if cfg.translator.glossary_path and Path(cfg.translator.glossary_path).exists():
            return load_glossary(cfg.translator.glossary_path)
        return []

    # ------------------------------------------------------------------
    # System & Provider Discovery
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        cfg: AppConfig = state["config"]
        ffmpeg_bin = resolve_ffmpeg_binary(cfg.video.ffmpeg_path)
        ffmpeg_ok = Path(ffmpeg_bin).is_file() or shutil.which(ffmpeg_bin) is not None
        has_asr = is_plugin_available("local-asr", cfg_dir)
        has_demucs = is_plugin_available("demucs", cfg_dir)
        has_mlx = is_plugin_available("mlx-asr", cfg_dir)
        cuda_count = detect_available_cuda_count(cfg_dir)

        zh_font, jp_font = default_cjk_fonts()
        return {
            "version": __version__,
            "platform": platform_summary(),
            "apple_silicon": is_apple_silicon(),
            "portable_mode": is_portable_mode(),
            "auth_required": effective_token is not None,
            "media_roots_restricted": effective_roots is not None,
            "ffmpeg_ok": ffmpeg_ok,
            "ffmpeg_path": ffmpeg_bin,
            "local_asr_installed": has_asr,
            "mlx_installed": has_mlx,
            "demucs_installed": has_demucs,
            "cuda_gpu_count": cuda_count,
            "default_fonts": {"zh": zh_font, "jp": jp_font},
            "config_path": str(cfg_file),
            "workspace_dir": str(work_root),
        }

    @app.get("/api/providers")
    def list_providers() -> dict[str, Any]:
        return {
            "asr": [asdict(p) for p in ASR_PRESETS.values()],
            "llm": [asdict(p) for p in LLM_PRESETS.values()],
        }

    # ------------------------------------------------------------------
    # Optional Downloadable Plugins
    # ------------------------------------------------------------------
    @app.get("/api/plugins")
    def list_plugins() -> dict[str, Any]:
        return {
            "plugins": plugin_manager.list_plugins(),
            "mirrors": list(PYPI_MIRRORS.values()),
            "plugins_dir": str(plugin_manager.plugins_root),
        }

    @app.post("/api/plugins/{plugin_id}/install")
    def install_plugin(plugin_id: str, req: InstallPluginRequest | None = None) -> dict[str, Any]:
        payload = req or InstallPluginRequest()
        try:
            return plugin_manager.start_install(
                plugin_id=plugin_id,
                mirror=payload.mirror,
                gpu=payload.gpu,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/plugins/{plugin_id}/cancel")
    def cancel_plugin_install(plugin_id: str) -> dict[str, Any]:
        try:
            ok = plugin_manager.cancel_install(plugin_id)
            return {"ok": ok}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/plugins/{plugin_id}")
    def uninstall_plugin(plugin_id: str) -> dict[str, Any]:
        try:
            return plugin_manager.uninstall_plugin(plugin_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Config & Glossary Management
    # ------------------------------------------------------------------
    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return _serialize_public_config(state["config"])

    @app.put("/api/config")
    def put_config(new_cfg: AppConfig) -> dict[str, Any]:
        merged = _unmask_incoming_config(new_cfg)
        state["config"] = merged
        save_config(merged, cfg_file)
        return _serialize_public_config(merged)

    @app.post("/api/config/profile/{profile}")
    def switch_profile(profile: str) -> dict[str, Any]:
        cfg: AppConfig = state["config"].model_copy(deep=True)
        key = profile.lower()
        if key == "local":
            cfg.asr = apply_asr_preset(cfg.asr, "local_anime_whisper")
            cfg.translator = apply_llm_preset(cfg.translator, "ollama")
        elif key == "api":
            cfg.demucs.enabled = False
            cfg.asr = apply_asr_preset(cfg.asr, "groq")
            cfg.translator = apply_llm_preset(cfg.translator, "deepseek")
        elif key == "cli":
            cfg.demucs.enabled = False
            cfg.asr = apply_asr_preset(cfg.asr, "groq")
            cfg.translator = apply_llm_preset(cfg.translator, "antigravity_cli")
        elif key == "hybrid":
            cfg.asr = apply_asr_preset(cfg.asr, "local_anime_whisper")
            cfg.translator = apply_llm_preset(cfg.translator, "deepseek")
        else:
            raise HTTPException(status_code=400, detail=f"未知方案: {profile}")
        state["config"] = cfg
        save_config(cfg, cfg_file)
        return _serialize_public_config(cfg)

    @app.get("/api/glossary")
    def get_glossary() -> dict[str, Any]:
        entries = _current_glossary()
        return {"entries": [e.model_dump() for e in entries]}

    @app.put("/api/glossary")
    def put_glossary(payload: GlossaryPayload) -> dict[str, Any]:
        glossary_file.parent.mkdir(parents=True, exist_ok=True)
        glossary_file.write_text(
            json.dumps(
                {"entries": [e.model_dump() for e in payload.entries]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"entries": [e.model_dump() for e in payload.entries]}

    @app.post("/api/glossary/import")
    async def import_glossary_file(file: UploadFile = File(...)) -> dict[str, Any]:
        orig_name = Path(file.filename or "glossary.yaml").name
        suffix = Path(orig_name).suffix.lower() or ".txt"
        tmp_path = uploads_dir / f"glossary_{uuid.uuid4().hex[:8]}{suffix}"
        total = 0
        with tmp_path.open("wb") as out:
            while True:
                chunk = await file.read(256 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_SUBTITLE_UPLOAD_BYTES:
                    out.close()
                    tmp_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="术语表文件过大（上限 20MB）")
                out.write(chunk)
        try:
            imported = load_glossary(tmp_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"解析术语表失败: {exc}") from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        # Merge with existing glossary (new entries override same `src`)
        merged_map: dict[str, GlossaryEntry] = {e.src: e for e in _current_glossary()}
        for e in imported:
            merged_map[e.src] = e
        merged_list = list(merged_map.values())
        glossary_file.parent.mkdir(parents=True, exist_ok=True)
        glossary_file.write_text(
            json.dumps(
                {"entries": [e.model_dump() for e in merged_list]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"imported_count": len(imported), "entries": [e.model_dump() for e in merged_list]}

    @app.get("/api/glossary/export")
    def export_glossary_yaml() -> Response:
        entries = _current_glossary()
        body = yaml.safe_dump(
            {"entries": [e.model_dump() for e in entries]},
            allow_unicode=True,
            sort_keys=False,
        )
        return Response(
            content=body,
            media_type="application/x-yaml; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="glossary.yaml"'},
        )

    # ------------------------------------------------------------------
    # Connection Tests & Media Probe
    # ------------------------------------------------------------------
    @app.post("/api/test/asr")
    def test_asr_connection(cfg: AppConfig | None = None) -> dict[str, Any]:
        target = _unmask_incoming_config(cfg)
        if target.asr.mode == ExecutionMode.LOCAL:
            has_asr = is_plugin_available("local-asr", cfg_dir)
            has_mlx = is_plugin_available("mlx-asr", cfg_dir)
            if target.asr.provider == "local_mlx_whisper":
                mlx_msg = (
                    "MLX Whisper 已就绪"
                    if has_mlx
                    else "未安装 MLX Whisper 插件（可在「设置 → 扩展插件」一键安装）"
                )
                return {
                    "ok": has_mlx,
                    "message": mlx_msg,
                    "models": [target.asr.model] if has_mlx else [],
                }
            return {
                "ok": has_asr,
                "message": (
                    f"本地 faster-whisper 已就绪，将加载 {target.asr.model}"
                    if has_asr
                    else "未安装本地语音识别插件，请在「设置 → 扩展插件」一键安装，或切换到云端 API"
                ),
                "models": [target.asr.model] if has_asr else [],
            }
        backend = OpenAIWhisperAPIASR(target.asr, ffmpeg_path=target.video.ffmpeg_path)
        ok, msg, models = backend.test_connection()
        return {"ok": ok, "message": msg, "models": models}

    @app.post("/api/test/llm")
    def test_llm_connection(cfg: AppConfig | None = None) -> dict[str, Any]:
        target = _unmask_incoming_config(cfg)
        translator = create_translator_backend(target.translator)
        ok, msg, models = translator.test_connection()
        return {"ok": ok, "message": msg, "models": models}

    @app.post("/api/models/discover")
    def discover_models_endpoint(req: ModelDiscoverRequest) -> dict[str, Any]:
        target = _unmask_incoming_config(req.config)
        cache_dir = work_root / "cache"
        if req.kind == "asr":
            result = discover_asr_models(
                target.asr,
                cache_dir=cache_dir,
                force_refresh=req.force,
            )
        else:
            result = discover_llm_models(
                target.translator,
                cache_dir=cache_dir,
                force_refresh=req.force,
            )
        return {
            "models": result.models,
            "source": result.source,
            "source_label": result.source_label,
            "fetched_at": result.fetched_at,
            "warning": result.warning,
        }

    @app.post("/api/media/probe")
    def probe_local_media(req: ProbeMediaRequest) -> dict[str, Any]:
        vid_path = _validate_video_file(req.path)
        cfg: AppConfig = state["config"]
        info = probe_media_info(vid_path, ffprobe_path=cfg.video.ffprobe_path)
        return {
            "path": str(vid_path),
            "name": vid_path.name,
            "duration_sec": info.duration_sec,
            "video_codec": info.video_codec,
            "pix_fmt": info.pix_fmt,
            "width": info.width,
            "height": info.height,
            "audio_tracks": [asdict(t) for t in info.audio_tracks],
        }

    # ------------------------------------------------------------------
    # Video & Subtitle Upload
    # ------------------------------------------------------------------
    @app.post("/api/uploads/video")
    async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
        orig_name = Path(file.filename or "anime.mp4").name
        safe_name = f"{uuid.uuid4().hex[:8]}_{orig_name}"
        dest = uploads_dir / safe_name
        total_bytes = 0
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                total_bytes += len(chunk)
        return {
            "filename": orig_name,
            "path": str(dest.resolve()),
            "size_bytes": total_bytes,
        }

    @app.post("/api/uploads/subtitle")
    async def upload_subtitle(file: UploadFile = File(...)) -> dict[str, Any]:
        orig_name = Path(file.filename or "subtitles.ass").name
        safe_name = f"{uuid.uuid4().hex[:8]}_{orig_name}"
        dest = uploads_dir / safe_name
        total_bytes = 0
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(256 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > _MAX_SUBTITLE_UPLOAD_BYTES:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="字幕文件过大（上限 20MB）")
                out.write(chunk)
        return {
            "filename": orig_name,
            "path": str(dest.resolve()),
            "size_bytes": total_bytes,
        }

    @app.post("/api/jobs/import-subtitle")
    def import_subtitle(req: ImportSubtitleRequest) -> dict[str, Any]:
        sub_path = _validate_subtitle_file(req.subtitle_path)
        vid_path: Path | None = None
        if req.video_path:
            vid_path = _validate_video_file(req.video_path)
        cfg = _unmask_incoming_config(req.config)
        out_dir = (
            _validate_path_allowed(req.output_dir, must_exist=False)
            if req.output_dir
            else (outputs_dir / (vid_path.stem if vid_path else sub_path.stem))
        )
        job = job_manager.create_imported_subtitle_job(
            subtitle_path=sub_path,
            output_dir=out_dir,
            config=cfg,
            video_path=vid_path,
        )
        return job.to_detail()

    # ------------------------------------------------------------------
    # Jobs CRUD, Batch Queue, Live SSE Events, Editor Save, QC, Retranslate & Embed
    # ------------------------------------------------------------------
    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": job_manager.list_jobs()}

    @app.post("/api/jobs")
    def create_job(req: CreateJobRequest) -> dict[str, Any]:
        video_path = _validate_video_file(req.video_path)
        cfg = _unmask_incoming_config(req.config)
        out_dir = (
            _validate_path_allowed(req.output_dir, must_exist=False)
            if req.output_dir
            else (outputs_dir / video_path.stem)
        )
        glossary = (
            req.glossary_entries if req.glossary_entries is not None else _current_glossary()
        )
        job = job_manager.create_and_start_job(
            video_path=video_path,
            output_dir=out_dir,
            config=cfg,
            force=req.force,
            use_mock=req.use_mock,
            glossary_entries=glossary,
        )
        return job.to_summary()

    @app.post("/api/jobs/batch")
    def create_batch_jobs(req: BatchJobsRequest) -> dict[str, Any]:
        """Enqueue multiple video files or all videos inside provided directories."""
        videos: list[Path] = []
        for raw_p in req.paths:
            if not raw_p.strip():
                continue
            resolved = _validate_path_allowed(raw_p, must_exist=True)
            if resolved.is_file() and resolved.suffix.lower() in VIDEO_EXTENSIONS:
                videos.append(resolved)
            elif resolved.is_dir():
                for child in sorted(resolved.iterdir()):
                    if child.is_file() and child.suffix.lower() in VIDEO_EXTENSIONS:
                        videos.append(child.resolve())

        # Deduplicate while preserving order
        unique_videos = list(dict.fromkeys(videos))
        if not unique_videos:
            raise HTTPException(status_code=400, detail="未在指定路径中找到支持的动漫视频文件")

        cfg = _unmask_incoming_config(req.config)
        glossary = (
            req.glossary_entries if req.glossary_entries is not None else _current_glossary()
        )
        base_out = (
            _validate_path_allowed(req.output_dir, must_exist=False) if req.output_dir else None
        )
        created = []
        for vp in unique_videos:
            out_dir = base_out if base_out is not None else (outputs_dir / vp.stem)
            job = job_manager.create_and_start_job(
                video_path=vp,
                output_dir=out_dir,
                config=cfg,
                force=req.force,
                use_mock=req.use_mock,
                glossary_entries=glossary,
            )
            created.append(job.to_summary())
        return {"count": len(created), "jobs": created}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="任务不存在")
        return job.to_detail()

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        if not job_manager.delete_job(job_id):
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str) -> StreamingResponse:
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="任务不存在")

        sub_queue = job_manager.subscribe(job_id)

        async def _stream():
            try:
                snapshot = {"type": "snapshot", "data": job.to_detail()}
                yield f"data: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
                if job.status in {"completed", "failed", "cancelled"}:
                    return

                while True:
                    try:
                        event = await asyncio.to_thread(sub_queue.get, True, 1.0)
                        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                        if event.get("type") in {"completed", "failed", "cancelled"}:
                            break
                    except queue.Empty:
                        yield ": keep-alive\n\n"
                        cur = job_manager.get_job(job_id)
                        if not cur or cur.status in {"completed", "failed", "cancelled"}:
                            break
            finally:
                job_manager.unsubscribe(job_id, sub_queue)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        if not job_manager.cancel_job(job_id):
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"ok": True}

    @app.put("/api/jobs/{job_id}/segments")
    def update_segments(job_id: str, req: UpdateSegmentsRequest) -> dict[str, Any]:
        try:
            job = job_manager.update_segments(
                job_id, req.segments, config=_unmask_incoming_config(req.config)
            )
            return job.to_detail()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/edit")
    def edit_job_timeline(job_id: str, req: EditActionRequest) -> dict[str, Any]:
        try:
            job = job_manager.apply_edit_action(
                job_id=job_id,
                action=req.action,
                segment_index=req.segment_index,
                offset_ms=req.offset_ms,
                segments_override=req.segments,
                config=_unmask_incoming_config(req.config),
            )
            return job.to_detail()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/attach-video")
    def attach_job_video(job_id: str, req: AttachVideoRequest) -> dict[str, Any]:
        vid_path = _validate_video_file(req.video_path)
        try:
            job = job_manager.attach_video(job_id, vid_path)
            return job.to_detail()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/retranslate")
    def retranslate_job(job_id: str, req: RetranslateRequest) -> dict[str, Any]:
        cfg = _unmask_incoming_config(req.config)
        glossary = req.glossary_entries if req.glossary_entries is not None else _current_glossary()
        try:
            if req.async_mode:
                job = job_manager.start_retranslate_async(
                    job_id=job_id,
                    config=cfg,
                    glossary_entries=glossary,
                    use_mock=req.use_mock,
                )
                return job.to_detail()
            job = job_manager.retranslate_job_segments(
                job_id=job_id,
                config=cfg,
                glossary_entries=glossary,
                use_mock=req.use_mock,
            )
            return job.to_detail()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/qc")
    def run_job_qc(job_id: str, req: QCRequest | None = None) -> dict[str, Any]:
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="任务不存在")
        segs = req.segments if req and req.segments is not None else job.segments
        glossary = (
            req.glossary_entries
            if req and req.glossary_entries is not None
            else _current_glossary()
        )
        cfg: AppConfig = state["config"]
        report = inspect_subtitles(
            segs,
            glossary=glossary,
            qc_config=cfg.qc,
            target_language=cfg.translator.target_language,
        )
        return report.model_dump()

    @app.post("/api/jobs/{job_id}/retranslate-line")
    def retranslate_line(job_id: str, req: RetranslateLineRequest) -> dict[str, Any]:
        cfg = _unmask_incoming_config(req.config)
        glossary = (
            req.glossary_entries if req.glossary_entries is not None else _current_glossary()
        )
        try:
            job = job_manager.retranslate_single_line(
                job_id=job_id,
                segment_index=req.segment_index,
                config=cfg,
                glossary_entries=glossary,
                use_mock=req.use_mock,
            )
            return job.to_detail()
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/extract-glossary")
    def extract_glossary_for_job(
        job_id: str, req: ExtractGlossaryRequest | None = None
    ) -> dict[str, Any]:
        cfg = _unmask_incoming_config(req.config if req else None)
        try:
            entries = job_manager.extract_job_glossary(
                job_id=job_id,
                config=cfg,
                existing_glossary=_current_glossary(),
                use_mock=bool(req.use_mock) if req else False,
            )
            return {"entries": [e.model_dump() for e in entries]}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/embed")
    def embed_job(job_id: str, req: EmbedRequest) -> dict[str, Any]:
        cfg = _unmask_incoming_config(req.config)
        try:
            if req.async_mode:
                job = job_manager.start_embed_async(
                    job_id=job_id,
                    embed_mode=req.embed_mode,
                    config=cfg,
                )
                return job.to_detail()
            job = job_manager.embed_job_video(
                job_id=job_id,
                embed_mode=req.embed_mode,
                config=cfg,
            )
            return job.to_detail()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/video-info")
    def get_job_video_info(job_id: str) -> dict[str, Any]:
        job = job_manager.get_job(job_id)
        if not job or not job.video_path.exists():
            raise HTTPException(status_code=404, detail="视频文件不存在")
        if job.video_path.suffix.lower() not in VIDEO_EXTENSIONS:
            return {"has_video": False, "compatible": False, "reasons": ["未关联视频文件"]}
        cfg: AppConfig = state["config"]
        compat = check_browser_video_compatibility(
            job.video_path, ffprobe_path=cfg.video.ffprobe_path
        )
        compat["has_video"] = True
        compat["preview_ready"] = bool(job.preview_video and job.preview_video.exists())
        return compat

    @app.post("/api/jobs/{job_id}/prepare-preview")
    def prepare_job_preview(job_id: str) -> dict[str, Any]:
        job = job_manager.get_job(job_id)
        if not job or not job.video_path.exists():
            raise HTTPException(status_code=404, detail="视频文件不存在")
        if job.video_path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise HTTPException(status_code=400, detail="当前任务未关联视频文件")
        try:
            proxy = job_manager.get_or_create_preview_video(job_id, state["config"])
            return {"ok": True, "preview_video": str(proxy)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/video")
    def stream_job_video(job_id: str, compat: bool = False) -> FileResponse:
        job = job_manager.get_job(job_id)
        if not job or not job.video_path.exists():
            raise HTTPException(status_code=404, detail="视频文件不存在")
        if job.video_path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise HTTPException(status_code=403, detail="该任务路径不是允许流式传输的视频文件")
        if compat and job.preview_video and job.preview_video.exists():
            return FileResponse(path=str(job.preview_video), filename=job.preview_video.name)
        return FileResponse(path=str(job.video_path), filename=job.video_name)

    @app.get("/api/jobs/{job_id}/download/{kind}")
    def download_artifact(job_id: str, kind: str) -> FileResponse:
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="任务不存在")
        if kind == "video":
            if not job.output_video or not job.output_video.exists():
                raise HTTPException(status_code=404, detail="合成视频尚未生成")
            return FileResponse(path=str(job.output_video), filename=job.output_video.name)
        sub_path = job.subtitle_files.get(kind)
        if not sub_path or not sub_path.exists():
            raise HTTPException(status_code=404, detail=f"未找到字幕产物: {kind}")
        return FileResponse(path=str(sub_path), filename=sub_path.name)

    # ------------------------------------------------------------------
    # Workspace Cleanup (Orphaned Uploads & Stage Caches)
    # ------------------------------------------------------------------
    @app.post("/api/workspace/cleanup")
    def cleanup_workspace() -> dict[str, Any]:
        active_refs = job_manager.referenced_paths()
        reclaimed_bytes = 0
        removed_files = 0
        removed_caches = 0

        # 1. Remove orphaned uploaded files no longer referenced by any saved job
        for item in uploads_dir.iterdir():
            if item.resolve() in active_refs:
                continue
            try:
                if item.is_file():
                    reclaimed_bytes += item.stat().st_size
                    item.unlink()
                    removed_files += 1
            except OSError:
                continue

        # 2. Clean `.mimisub_cache` directories inside workspace outputs
        cfg: AppConfig = state["config"]
        for cache_dir in outputs_dir.rglob(cfg.cache_dir_name):
            if not cache_dir.is_dir():
                continue
            try:
                size = sum(f.stat().st_size for f in cache_dir.rglob("*") if f.is_file())
                shutil.rmtree(cache_dir, ignore_errors=True)
                reclaimed_bytes += size
                removed_caches += 1
            except OSError:
                continue

        return {
            "ok": True,
            "removed_uploads": removed_files,
            "removed_caches": removed_caches,
            "reclaimed_bytes": reclaimed_bytes,
        }

    # ------------------------------------------------------------------
    # Built React Frontend Static Hosting
    # ------------------------------------------------------------------
    if WEB_DIST_DIR.exists() and (WEB_DIST_DIR / "index.html").exists():
        web_root_resolved = WEB_DIST_DIR.resolve()
        assets_dir = WEB_DIST_DIR / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            if full_path:
                candidate = (WEB_DIST_DIR / full_path).resolve()
                if not candidate.is_relative_to(web_root_resolved):
                    raise HTTPException(status_code=403, detail="非法路径访问")
                if candidate.is_file():
                    return FileResponse(str(candidate))
            return FileResponse(str(WEB_DIST_DIR / "index.html"))

    return app


def launch_web_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: Path | None = None,
    open_browser: bool = True,
    api_token: str | None = None,
    media_roots: list[Path] | None = None,
) -> None:
    """Start Uvicorn serving the FastAPI backend + compiled React Studio UI."""
    import threading
    import webbrowser

    import uvicorn

    is_loopback = host in {"127.0.0.1", "localhost", "::1"}
    app = create_app(
        config_path=config_path,
        api_token=api_token,
        media_roots=media_roots,
        allow_custom_ffmpeg=is_loopback,
    )
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"

    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn_kwargs: dict[str, Any] = {"host": host, "port": port, "log_level": "info"}
    if sys.stdout is None or not getattr(sys.stdout, "isatty", lambda: False)():
        uvicorn_kwargs["log_config"] = None
    uvicorn.run(app, **uvicorn_kwargs)
