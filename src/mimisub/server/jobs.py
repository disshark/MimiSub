"""Thread-safe persistent background job manager with bounded concurrency & SSE streaming."""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mimisub.asr import MockASR
from mimisub.models import (
    AppConfig,
    EmbedMode,
    ExecutionMode,
    GlossaryEntry,
    PipelineStage,
    ProgressEvent,
    SubtitleSegment,
)
from mimisub.pipeline import MimiSubPipeline
from mimisub.subtitle import (
    auto_fix_overlaps,
    delete_segment,
    export_subtitles,
    insert_segment_after,
    load_subtitle_segments,
    merge_with_next,
    pick_primary_subtitle,
    shift_segments,
    split_segment,
)
from mimisub.translator import (
    MockTranslator,
    create_translator_backend,
    extract_glossary_terms,
    retranslate_single_segment,
)
from mimisub.video import build_browser_preview_mp4, embed_subtitles


@dataclass
class JobState:
    id: str
    video_path: Path
    video_name: str
    output_dir: Path
    config: AppConfig
    force: bool = False
    use_mock: bool = False
    glossary_entries: list[GlossaryEntry] | None = None
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stage: str = "init"
    progress: float = 0.0
    message: str = "等待开始..."
    logs: list[str] = field(default_factory=list)
    reused_stages: list[str] = field(default_factory=list)
    segments: list[SubtitleSegment] = field(default_factory=list)
    subtitle_files: dict[str, Path] = field(default_factory=dict)
    output_video: Path | None = None
    preview_video: Path | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "video_name": self.video_name,
            "video_path": str(self.video_path),
            "output_dir": str(self.output_dir),
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 4),
            "message": self.message,
            "segment_count": len(self.segments),
            "reused_stages": list(self.reused_stages),
            "subtitle_files": {k: str(v) for k, v in self.subtitle_files.items()},
            "output_video": str(self.output_video) if self.output_video else None,
            "preview_video": str(self.preview_video)
            if self.preview_video and self.preview_video.exists()
            else None,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "asr_mode": self.config.asr.mode.value,
            "asr_model": "MockASR" if self.use_mock else self.config.asr.active_model_name,
            "llm_mode": self.config.translator.mode.value,
            "llm_model": "MockTranslator" if self.use_mock else self.config.translator.model,
            "demucs_enabled": self.config.demucs.enabled,
            "embed_mode": self.config.video.embed_mode.value,
            "use_mock": self.use_mock,
        }

    def to_detail(self) -> dict[str, Any]:
        data = self.to_summary()
        data["logs"] = list(self.logs[-300:])
        data["segments"] = [seg.model_dump() for seg in self.segments]
        return data

    def to_persisted(self) -> dict[str, Any]:
        # Strip secrets before persisting job history to disk
        safe_cfg = self.config.model_copy(deep=True)
        safe_cfg.asr.api_key = ""
        if safe_cfg.translator.mode == ExecutionMode.API:
            safe_cfg.translator.api_key = ""
        return {
            "id": self.id,
            "video_path": str(self.video_path),
            "video_name": self.video_name,
            "output_dir": str(self.output_dir),
            "config": json.loads(safe_cfg.model_dump_json()),
            "force": self.force,
            "use_mock": self.use_mock,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "logs": list(self.logs[-300:]),
            "reused_stages": list(self.reused_stages),
            "segments": [seg.model_dump() for seg in self.segments],
            "subtitle_files": {k: str(v) for k, v in self.subtitle_files.items()},
            "output_video": str(self.output_video) if self.output_video else None,
            "preview_video": str(self.preview_video) if self.preview_video else None,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_persisted(cls, raw: dict[str, Any]) -> JobState:
        status = str(raw.get("status", "cancelled"))
        message = str(raw.get("message", ""))
        if status in {"queued", "running"}:
            status = "cancelled"
            message = "服务重启，上次未完成的任务已自动停止"
        return cls(
            id=str(raw["id"]),
            video_path=Path(raw["video_path"]),
            video_name=str(raw.get("video_name") or Path(raw["video_path"]).name),
            output_dir=Path(raw["output_dir"]),
            config=AppConfig.model_validate(raw.get("config") or {}),
            force=bool(raw.get("force", False)),
            use_mock=bool(raw.get("use_mock", False)),
            status=status,
            stage=str(raw.get("stage", "init")),
            progress=float(raw.get("progress", 0.0)),
            message=message,
            logs=[str(line) for line in (raw.get("logs") or [])][-300:],
            reused_stages=[str(s) for s in (raw.get("reused_stages") or [])],
            segments=[SubtitleSegment.model_validate(s) for s in (raw.get("segments") or [])],
            subtitle_files={k: Path(v) for k, v in (raw.get("subtitle_files") or {}).items()},
            output_video=Path(raw["output_video"]) if raw.get("output_video") else None,
            preview_video=Path(raw["preview_video"]) if raw.get("preview_video") else None,
            error=raw.get("error"),
            created_at=float(raw.get("created_at", time.time())),
            updated_at=float(raw.get("updated_at", time.time())),
        )


class JobManager:
    """Manages pipeline execution jobs, bounded GPU queue, persistence, edits, and SSE streams."""

    def __init__(
        self,
        state_file: Path | None = None,
        max_local_workers: int = 1,
        max_api_workers: int = 2,
    ) -> None:
        self._lock = threading.RLock()
        self._persist_lock = threading.Lock()
        self._state_file = state_file
        self._local_sem = threading.Semaphore(max(1, max_local_workers))
        self._api_sem = threading.Semaphore(max(1, max_api_workers))
        self._jobs: dict[str, JobState] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._subscribers: dict[str, list[queue.Queue[dict[str, Any]]]] = {}
        self._load_state()

    def _load_state(self) -> None:
        if not self._state_file or not self._state_file.exists():
            return
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
            items = raw.get("jobs", []) if isinstance(raw, dict) else []
            for entry in items:
                try:
                    job = JobState.from_persisted(entry)
                    self._jobs[job.id] = job
                    self._cancel_events[job.id] = threading.Event()
                except Exception:
                    continue
        except (OSError, json.JSONDecodeError):
            pass

    def _persist_state(self) -> None:
        if not self._state_file:
            return
        with self._persist_lock:
            with self._lock:
                ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[
                    :100
                ]
                payload = {"jobs": [j.to_persisted() for j in ordered]}
            try:
                self._state_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._state_file.with_name(f"{self._state_file.name}.{uuid.uuid4().hex}.tmp")
                tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(self._state_file)
            except OSError:
                pass

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_summary() for j in ordered]

    def get_job(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def referenced_paths(self) -> set[Path]:
        """Return resolved video/output paths referenced by existing jobs."""
        with self._lock:
            paths: set[Path] = set()
            for j in self._jobs.values():
                paths.add(j.video_path.resolve())
                paths.add(j.output_dir.resolve())
            return paths

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            self._jobs.pop(job_id, None)
            self._cancel_events.pop(job_id, None)
            self._subscribers.pop(job_id, None)
        self._persist_state()
        return True

    def subscribe(self, job_id: str) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        with self._lock:
            self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id)
            if subs and q in subs:
                subs.remove(q)

    def _broadcast(self, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        packet = {"type": event_type, "data": payload}
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for q in subs:
            try:
                q.put_nowait(packet)
            except queue.Full:
                pass

    @staticmethod
    def _uses_local_compute(job: JobState) -> bool:
        if job.use_mock:
            return False
        return (
            job.config.asr.mode == ExecutionMode.LOCAL
            or job.config.demucs.enabled
            or job.config.translator.mode == ExecutionMode.LOCAL
        )

    def _acquire_slot(self, sem: threading.Semaphore, cancel_ev: threading.Event) -> None:
        while not sem.acquire(timeout=0.2):
            if cancel_ev.is_set():
                raise InterruptedError("排队中的任务已被用户取消")

    def create_and_start_job(
        self,
        video_path: Path,
        output_dir: Path,
        config: AppConfig,
        force: bool = False,
        use_mock: bool = False,
        glossary_entries: list[GlossaryEntry] | None = None,
    ) -> JobState:
        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            id=job_id,
            video_path=video_path.resolve(),
            video_name=video_path.name,
            output_dir=output_dir.resolve(),
            config=config.model_copy(deep=True),
            force=force,
            use_mock=use_mock,
            glossary_entries=glossary_entries,
            message="已加入队列，等待执行...",
        )
        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_ev
        self._persist_state()

        thread = threading.Thread(
            target=self._run_job_thread,
            args=(job_id,),
            name=f"mimisub-job-{job_id}",
            daemon=True,
        )
        thread.start()
        return job

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            job = self._jobs.get(job_id)
            if not ev or not job:
                return False
            ev.set()
            if job.status in {"queued", "running"}:
                job.logs.append("[INFO] 正在请求取消任务...")
                job.updated_at = time.time()
        self._broadcast(job_id, "log", {"line": "[INFO] 正在请求取消任务..."})
        return True

    def cancel_all(self) -> int:
        """Cancel all queued/running background jobs cleanly (used when closing desktop window)."""
        with self._lock:
            active_ids = [
                jid for jid, job in self._jobs.items() if job.status in {"queued", "running"}
            ]
        for jid in active_ids:
            self.cancel_job(jid)
        return len(active_ids)

    def _run_job_thread(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            cancel_ev = self._cancel_events.get(job_id)
        if job is None or cancel_ev is None:
            return

        sem = self._local_sem if self._uses_local_compute(job) else self._api_sem
        acquired = False
        try:
            self._acquire_slot(sem, cancel_ev)
            acquired = True

            with self._lock:
                job.status = "running"
                job.message = "开始执行流水线..."
                job.updated_at = time.time()
            self._broadcast(job_id, "status", job.to_summary())

            pipeline = MimiSubPipeline(
                config=job.config,
                asr_backend=MockASR() if job.use_mock else None,
                translator_backend=MockTranslator() if job.use_mock else None,
            )

            def _on_progress(ev: ProgressEvent) -> None:
                log_line = f"[{ev.stage.value.upper()}] {ev.message}"
                with self._lock:
                    job.stage = ev.stage.value
                    job.progress = ev.progress
                    job.message = ev.message
                    job.logs.append(log_line)
                    job.updated_at = time.time()
                self._broadcast(
                    job_id,
                    "progress",
                    {
                        "stage": ev.stage.value,
                        "progress": round(ev.progress, 4),
                        "stage_progress": round(ev.stage_progress, 4),
                        "message": ev.message,
                        "log": log_line,
                    },
                )

            result = pipeline.run(
                input_video=job.video_path,
                output_dir=job.output_dir,
                glossary_entries=job.glossary_entries,
                force=job.force,
                on_progress=_on_progress,
                cancel_check=cancel_ev.is_set,
            )
            with self._lock:
                job.status = "completed"
                job.stage = PipelineStage.VIDEO.value
                job.progress = 1.0
                job.message = f"完成！共生成 {len(result.segments)} 条双语字幕"
                job.segments = result.segments
                job.subtitle_files = result.subtitle_files
                job.output_video = result.output_video
                job.reused_stages = [s.value for s in result.reused_stages]
                job.logs.append(f"[DONE] {job.message}")
                job.updated_at = time.time()
            self._persist_state()
            self._broadcast(job_id, "completed", job.to_detail())
        except InterruptedError as exc:
            with self._lock:
                job.status = "cancelled"
                job.message = str(exc) or "任务已取消"
                job.logs.append(f"[CANCELLED] {job.message}")
                job.updated_at = time.time()
            self._persist_state()
            self._broadcast(job_id, "cancelled", job.to_summary())
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                job.message = f"任务失败: {exc}"
                job.logs.append(f"[ERROR] {exc}")
                job.updated_at = time.time()
            self._persist_state()
            self._broadcast(job_id, "failed", job.to_summary())
        finally:
            if acquired:
                sem.release()

    def update_segments(
        self,
        job_id: str,
        segments: list[SubtitleSegment],
        config: AppConfig | None = None,
    ) -> JobState:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            style_cfg = (config or job.config).subtitle
            files = export_subtitles(
                segments=segments,
                output_dir=job.output_dir,
                stem=job.video_path.stem,
                style_cfg=style_cfg,
            )
            job.segments = segments
            job.subtitle_files = files
            job.logs.append(f"[EDIT] 已保存 {len(segments)} 条编辑后的字幕")
            job.updated_at = time.time()
        self._persist_state()
        return job

    def apply_edit_action(
        self,
        job_id: str,
        action: str,
        segment_index: int | None = None,
        offset_ms: int | None = None,
        segments_override: list[SubtitleSegment] | None = None,
        config: AppConfig | None = None,
    ) -> JobState:
        """Apply a canonical timeline edit operation using Python `subtitle.py` as single truth."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            current = (
                [s.model_copy(deep=True) for s in segments_override]
                if segments_override is not None
                else [s.model_copy(deep=True) for s in job.segments]
            )

        if action == "insert":
            updated = insert_segment_after(current, after_index=segment_index)
        elif action == "delete":
            if segment_index is None:
                raise ValueError("delete 操作需要 segment_index")
            if len(current) <= 1:
                raise ValueError("至少保留 1 条字幕行")
            updated = delete_segment(current, segment_index)
        elif action == "split":
            if segment_index is None:
                raise ValueError("split 操作需要 segment_index")
            updated = split_segment(current, segment_index)
        elif action == "merge":
            if segment_index is None:
                raise ValueError("merge 操作需要 segment_index")
            updated = merge_with_next(current, segment_index)
        elif action == "shift":
            updated = shift_segments(current, offset_ms=int(offset_ms or 0))
        elif action == "fix_overlaps":
            updated = auto_fix_overlaps(current)
        else:
            raise ValueError(f"未知的编辑操作: {action}")

        return self.update_segments(job_id, updated, config=config)

    def retranslate_job_segments(
        self,
        job_id: str,
        config: AppConfig,
        glossary_entries: list[GlossaryEntry] | None = None,
        use_mock: bool = False,
    ) -> JobState:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            source_segments = [
                seg.model_copy(update={"text_ja": seg.text_ja or seg.text_zh, "text_zh": ""})
                for seg in job.segments
            ]

        translator = (
            MockTranslator() if use_mock else create_translator_backend(config.translator)
        )
        translated = translator.translate_segments(
            source_segments,
            glossary=glossary_entries,
        )
        return self.update_segments(job_id, translated, config=config)

    def start_retranslate_async(
        self,
        job_id: str,
        config: AppConfig,
        glossary_entries: list[GlossaryEntry] | None = None,
        use_mock: bool = False,
    ) -> JobState:
        """Run full-episode retranslation in a background thread with live SSE progress & cancel."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            if job.status in {"queued", "running"}:
                raise RuntimeError("当前任务正在运行中，请稍候或先取消")
            cancel_ev = threading.Event()
            self._cancel_events[job_id] = cancel_ev
            job.status = "running"
            job.stage = PipelineStage.TRANSLATE.value
            job.progress = 0.0
            job.error = None
            job.message = "正在准备重新翻译全部字幕..."
            job.logs.append("[TRANSLATE] 开始后台 AI 重译全部字幕...")
            job.updated_at = time.time()
            source_segments = [
                seg.model_copy(update={"text_ja": seg.text_ja or seg.text_zh, "text_zh": ""})
                for seg in job.segments
            ]

        cfg_copy = config.model_copy(deep=True)
        self._broadcast(job_id, "status", job.to_summary())

        def _worker() -> None:
            def _on_prog(ratio: float, msg: str) -> None:
                log_line = f"[TRANSLATE] {msg}"
                with self._lock:
                    job.stage = PipelineStage.TRANSLATE.value
                    job.progress = min(0.98, max(0.0, ratio))
                    job.message = msg
                    job.logs.append(log_line)
                    job.updated_at = time.time()
                self._broadcast(
                    job_id,
                    "progress",
                    {
                        "stage": PipelineStage.TRANSLATE.value,
                        "progress": round(job.progress, 4),
                        "stage_progress": round(ratio, 4),
                        "message": msg,
                        "log": log_line,
                    },
                )

            try:
                translator = (
                    MockTranslator()
                    if use_mock
                    else create_translator_backend(cfg_copy.translator)
                )
                translated = translator.translate_segments(
                    source_segments,
                    glossary=glossary_entries,
                    on_progress=_on_prog,
                    cancel_check=cancel_ev.is_set,
                )
                self.update_segments(job_id, translated, config=cfg_copy)
                with self._lock:
                    job.status = "completed"
                    job.stage = PipelineStage.SUBTITLE.value
                    job.progress = 1.0
                    job.message = f"重译完成！共更新 {len(translated)} 条双语字幕"
                    job.logs.append(f"[DONE] {job.message}")
                    job.updated_at = time.time()
                self._persist_state()
                self._broadcast(job_id, "completed", job.to_detail())
            except InterruptedError as exc:
                with self._lock:
                    job.status = "completed"
                    job.message = str(exc) or "已取消重译（保留原译文）"
                    job.logs.append(f"[CANCELLED] {job.message}")
                    job.updated_at = time.time()
                self._persist_state()
                self._broadcast(job_id, "cancelled", job.to_summary())
            except Exception as exc:
                with self._lock:
                    job.status = "completed"
                    job.error = str(exc)
                    job.message = f"重译失败: {exc}"
                    job.logs.append(f"[ERROR] {exc}")
                    job.updated_at = time.time()
                self._persist_state()
                self._broadcast(job_id, "failed", job.to_summary())

        threading.Thread(
            target=_worker, name=f"mimisub-retrans-{job_id}", daemon=True
        ).start()
        return job

    def create_imported_subtitle_job(
        self,
        subtitle_path: Path,
        output_dir: Path,
        config: AppConfig,
        video_path: Path | None = None,
    ) -> JobState:
        """Create an editable studio job directly from an existing `.srt`/`.ass` subtitle file."""
        segments = load_subtitle_segments(subtitle_path)
        job_id = uuid.uuid4().hex[:12]
        resolved_video = video_path.resolve() if video_path else subtitle_path.resolve()
        stem = video_path.stem if video_path else subtitle_path.stem
        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        files = export_subtitles(segments, out_dir, stem=stem, style_cfg=config.subtitle)
        job = JobState(
            id=job_id,
            video_path=resolved_video,
            video_name=video_path.name if video_path else subtitle_path.name,
            output_dir=out_dir,
            config=config.model_copy(deep=True),
            status="completed",
            stage=PipelineStage.SUBTITLE.value,
            progress=1.0,
            message=f"已导入外部字幕 {subtitle_path.name}（共 {len(segments)} 句）",
            logs=[f"[IMPORT] 已载入外部字幕：{subtitle_path.name}（{len(segments)} 句）"],
            segments=segments,
            subtitle_files=files,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = threading.Event()
        self._persist_state()
        return job

    def attach_video(self, job_id: str, video_path: Path) -> JobState:
        """Associate a local video file with an existing (e.g. imported subtitle) job."""
        resolved = video_path.resolve()
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            job.video_path = resolved
            job.video_name = resolved.name
            job.preview_video = None
            job.logs.append(f"[VIDEO] 已关联本地视频：{resolved.name}")
            job.updated_at = time.time()
        self._persist_state()
        return job

    def retranslate_single_line(
        self,
        job_id: str,
        segment_index: int,
        config: AppConfig,
        glossary_entries: list[GlossaryEntry] | None = None,
        use_mock: bool = False,
    ) -> JobState:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            current_segments = [s.model_copy(deep=True) for s in job.segments]

        translator = (
            MockTranslator() if use_mock else create_translator_backend(config.translator)
        )
        updated = retranslate_single_segment(
            segments=current_segments,
            target_index=segment_index,
            translator=translator,
            glossary=glossary_entries,
        )
        return self.update_segments(job_id, updated, config=config)

    def extract_job_glossary(
        self,
        job_id: str,
        config: AppConfig,
        existing_glossary: list[GlossaryEntry] | None = None,
        use_mock: bool = False,
    ) -> list[GlossaryEntry]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            segs = [s.model_copy(deep=True) for s in job.segments]
        return extract_glossary_terms(
            segments=segs,
            config=config.translator,
            existing_glossary=existing_glossary,
            use_mock=use_mock,
        )

    def embed_job_video(
        self,
        job_id: str,
        embed_mode: EmbedMode,
        config: AppConfig | None = None,
    ) -> JobState:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            if not job.subtitle_files:
                raise ValueError("当前任务还没有已导出的字幕文件")
            video_cfg = (config or job.config).video.model_copy(deep=True)
            video_cfg.embed_mode = embed_mode
            primary_sub = pick_primary_subtitle(job.subtitle_files)
            input_video = job.video_path
            out_dir = job.output_dir

        out_video = embed_subtitles(
            input_video=input_video,
            subtitle_file=primary_sub,
            output_dir=out_dir,
            config=video_cfg,
        )
        with self._lock:
            job.output_video = out_video
            job.config.video.embed_mode = embed_mode
            job.logs.append(f"[VIDEO] 已合成视频: {out_video.name if out_video else ''}")
            job.updated_at = time.time()
        self._persist_state()
        return job

    def start_embed_async(
        self,
        job_id: str,
        embed_mode: EmbedMode,
        config: AppConfig | None = None,
    ) -> JobState:
        """Run soft-mux or hard-burn video synthesis asynchronously with live FFmpeg progress."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            if not job.subtitle_files:
                raise ValueError("当前任务还没有已导出的字幕文件")
            if job.status in {"queued", "running"}:
                raise RuntimeError("当前任务正在运行中，请稍候或先取消")
            cancel_ev = threading.Event()
            self._cancel_events[job_id] = cancel_ev
            video_cfg = (config or job.config).video.model_copy(deep=True)
            video_cfg.embed_mode = embed_mode
            primary_sub = pick_primary_subtitle(job.subtitle_files)
            input_video = job.video_path
            out_dir = job.output_dir

            mode_label = "封装软字幕 MKV" if embed_mode == EmbedMode.SOFT else "压制硬字幕 MP4"
            job.status = "running"
            job.stage = PipelineStage.VIDEO.value
            job.progress = 0.05
            job.error = None
            job.message = f"正在后台{mode_label}..."
            job.logs.append(f"[VIDEO] 开始{mode_label}...")
            job.updated_at = time.time()

        self._broadcast(job_id, "status", job.to_summary())

        def _worker() -> None:
            def _on_prog(ratio: float, msg: str) -> None:
                log_line = f"[VIDEO] {msg}"
                with self._lock:
                    job.stage = PipelineStage.VIDEO.value
                    job.progress = min(0.99, max(0.05, ratio))
                    job.message = msg
                    job.logs.append(log_line)
                    job.updated_at = time.time()
                self._broadcast(
                    job_id,
                    "progress",
                    {
                        "stage": PipelineStage.VIDEO.value,
                        "progress": round(job.progress, 4),
                        "stage_progress": round(ratio, 4),
                        "message": msg,
                        "log": log_line,
                    },
                )

            try:
                out_video = embed_subtitles(
                    input_video=input_video,
                    subtitle_file=primary_sub,
                    output_dir=out_dir,
                    config=video_cfg,
                    on_progress=_on_prog,
                    cancel_check=cancel_ev.is_set,
                )
                with self._lock:
                    job.output_video = out_video
                    job.config.video.embed_mode = embed_mode
                    job.status = "completed"
                    job.stage = PipelineStage.VIDEO.value
                    job.progress = 1.0
                    job.message = f"视频合成完成: {out_video.name if out_video else ''}"
                    job.logs.append(f"[DONE] {job.message}")
                    job.updated_at = time.time()
                self._persist_state()
                self._broadcast(job_id, "completed", job.to_detail())
            except InterruptedError as exc:
                with self._lock:
                    job.status = "completed"
                    job.message = str(exc) or "已取消视频合成"
                    job.logs.append(f"[CANCELLED] {job.message}")
                    job.updated_at = time.time()
                self._persist_state()
                self._broadcast(job_id, "cancelled", job.to_summary())
            except Exception as exc:
                with self._lock:
                    job.status = "completed"
                    job.error = str(exc)
                    job.message = f"视频合成失败: {exc}"
                    job.logs.append(f"[ERROR] {exc}")
                    job.updated_at = time.time()
                self._persist_state()
                self._broadcast(job_id, "failed", job.to_summary())

        threading.Thread(
            target=_worker, name=f"mimisub-embed-{job_id}", daemon=True
        ).start()
        return job

    def get_or_create_preview_video(self, job_id: str, config: AppConfig) -> Path:
        """Build (or reuse cached) browser-compatible MP4 proxy for MKV/HEVC/10-bit anime."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"任务不存在: {job_id}")
            if job.preview_video and job.preview_video.exists():
                return job.preview_video
            input_video = job.video_path
            proxy_path = (
                job.output_dir / config.cache_dir_name / f"{input_video.stem}_preview.mp4"
            )

        if not proxy_path.exists() or proxy_path.stat().st_size == 0:
            build_browser_preview_mp4(
                input_video=input_video,
                output_mp4=proxy_path,
                ffmpeg_path=config.video.ffmpeg_path,
                ffprobe_path=config.video.ffprobe_path,
            )

        with self._lock:
            job.preview_video = proxy_path
            job.updated_at = time.time()
        self._persist_state()
        return proxy_path
