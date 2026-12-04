"""End-to-end orchestrator combining audio, Demucs, ASR, LLM translation, subtitles, and FFmpeg."""

from __future__ import annotations

from pathlib import Path

from mimisub.asr import ASRBackend, create_asr_backend
from mimisub.audio import extract_audio, select_audio_stream, separate_vocals_demucs
from mimisub.cache import StageCache, file_fingerprint, stable_hash
from mimisub.config import load_glossary
from mimisub.models import (
    AppConfig,
    CancelCheck,
    EmbedMode,
    ExecutionMode,
    GlossaryEntry,
    PipelineResult,
    PipelineStage,
    ProgressCallback,
    ProgressEvent,
    SubtitleSegment,
)
from mimisub.subtitle import (
    export_subtitles,
    load_subtitle_segments,
    pick_primary_subtitle,
)
from mimisub.translator import TranslatorBackend, create_translator_backend
from mimisub.video import embed_subtitles


class MimiSubPipeline:
    """Orchestrates the full local or cloud anime subtitle translation workflow."""

    def __init__(
        self,
        config: AppConfig,
        asr_backend: ASRBackend | None = None,
        translator_backend: TranslatorBackend | None = None,
        keep_asr_loaded: bool = False,
    ) -> None:
        self.config = config
        self.asr_backend: ASRBackend = asr_backend or create_asr_backend(
            config.asr,
            ffmpeg_path=config.video.ffmpeg_path,
            keep_model_loaded=keep_asr_loaded and not config.demucs.enabled,
        )
        self.translator_backend: TranslatorBackend = (
            translator_backend or create_translator_backend(config.translator)
        )

    def close(self) -> None:
        """Release any cached local AI models (e.g. after batch-processing a season)."""
        unload = getattr(self.asr_backend, "unload", None)
        if callable(unload):
            unload()

    def __enter__(self) -> MimiSubPipeline:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _emit(
        self,
        callback: ProgressCallback | None,
        stage: PipelineStage,
        overall: float,
        stage_progress: float,
        message: str,
    ) -> None:
        if callback:
            callback(
                ProgressEvent(
                    stage=stage,
                    progress=max(0.0, min(1.0, overall)),
                    stage_progress=max(0.0, min(1.0, stage_progress)),
                    message=message,
                )
            )

    def _check_cancel(self, cancel_check: CancelCheck | None) -> None:
        if cancel_check and cancel_check():
            raise InterruptedError("任务已被用户取消")

    def _asr_cache_payload(self, upstream_audio_fp: str) -> dict[str, object]:
        asr = self.config.asr
        base: dict[str, object] = {
            "audio": upstream_audio_fp,
            "mode": asr.mode.value,
            "language": asr.language,
            "filter_hallucinations": asr.filter_hallucinations,
            "max_segment_chars": asr.max_segment_chars,
            "initial_prompt": asr.initial_prompt,
        }
        if asr.mode == ExecutionMode.API:
            base.update(
                {
                    "provider": asr.provider,
                    "api_model": asr.api_model,
                    "api_response_format": asr.api_response_format,
                    "api_max_chunk_sec": asr.api_max_chunk_sec,
                }
            )
        else:
            base.update(
                {
                    "provider": asr.provider,
                    "model": asr.model,
                    "beam_size": asr.beam_size,
                    "vad_filter": asr.vad_filter,
                    "vad_min_silence_ms": asr.vad_min_silence_ms,
                    "word_timestamps": asr.word_timestamps,
                    "condition_on_previous_text": asr.condition_on_previous_text,
                }
            )
        return base

    def _translate_cache_payload(
        self, asr_fp: str, glossary: list[GlossaryEntry]
    ) -> dict[str, object]:
        tr = self.config.translator
        return {
            "asr_fp": asr_fp,
            "mode": tr.mode.value,
            "provider": tr.provider,
            "cli_command": tr.cli_command if tr.mode == ExecutionMode.CLI else "",
            "model": tr.model,
            "source_language": tr.source_language,
            "target_language": tr.target_language,
            "prompt_preset": tr.prompt_preset.value,
            "temperature": tr.temperature,
            "context_lines": tr.context_lines,
            "lookahead_lines": tr.lookahead_lines,
            "custom_system_prompt": tr.custom_system_prompt,
            "disable_thinking": tr.disable_thinking,
            "glossary": [g.model_dump() for g in glossary],
        }

    def run(
        self,
        input_video: str | Path,
        output_dir: str | Path | None = None,
        glossary_entries: list[GlossaryEntry] | None = None,
        force: bool = False,
        on_progress: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> PipelineResult:
        """Run the full pipeline for a single video file."""
        video_path = Path(input_video).resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"输入视频不存在: {video_path}")

        out_dir = Path(output_dir).resolve() if output_dir else video_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        glossary = (
            glossary_entries
            if glossary_entries is not None
            else load_glossary(self.config.translator.glossary_path)
        )

        cache = StageCache.for_video(
            input_video=video_path,
            output_dir=out_dir,
            cache_dir_name=self.config.cache_dir_name,
            enabled=self.config.use_cache and not force,
        )
        reused: list[PipelineStage] = []
        video_fp = file_fingerprint(video_path)

        # Stage progress spans (smooth 0.0 -> 1.0 regardless of Demucs toggle)
        if self.config.demucs.enabled:
            spans = {
                PipelineStage.AUDIO: (0.00, 0.08),
                PipelineStage.VOCALS: (0.08, 0.28),
                PipelineStage.ASR: (0.28, 0.62),
                PipelineStage.TRANSLATE: (0.62, 0.90),
                PipelineStage.SUBTITLE: (0.90, 0.94),
                PipelineStage.VIDEO: (0.94, 1.00),
            }
        else:
            spans = {
                PipelineStage.AUDIO: (0.00, 0.08),
                PipelineStage.VOCALS: (0.08, 0.08),
                PipelineStage.ASR: (0.08, 0.54),
                PipelineStage.TRANSLATE: (0.54, 0.88),
                PipelineStage.SUBTITLE: (0.88, 0.93),
                PipelineStage.VIDEO: (0.93, 1.00),
            }

        # ------------------------------------------------------------------
        # Stage 1: Extract audio with FFmpeg (auto-prefers Japanese track)
        # ------------------------------------------------------------------
        self._check_cancel(cancel_check)
        s0, s1 = spans[PipelineStage.AUDIO]
        sample_rate = 44100 if self.config.demucs.enabled else 16000
        channels = 2 if self.config.demucs.enabled else 1
        selected_stream = select_audio_stream(
            video_path,
            preferred_lang=self.config.asr.language,
            stream_index=self.config.asr.audio_stream_index,
            ffprobe_path=self.config.video.ffprobe_path,
        )
        audio_fp = stable_hash(
            {
                "video_fp": video_fp,
                "sr": sample_rate,
                "ch": channels,
                "audio_stream": selected_stream,
            }
        )
        stream_suffix = f"_a{selected_stream}" if selected_stream is not None else ""
        extracted_wav = cache.path(f"audio_{sample_rate}hz_{channels}ch{stream_suffix}.wav")

        if cache.is_valid(PipelineStage.AUDIO, audio_fp, [extracted_wav]):
            reused.append(PipelineStage.AUDIO)
            self._emit(on_progress, PipelineStage.AUDIO, s1, 1.0, "复用缓存：已提取的音频文件")
        else:
            track_note = f"（音轨 #{selected_stream}）" if selected_stream is not None else ""
            self._emit(
                on_progress,
                PipelineStage.AUDIO,
                s0,
                0.1,
                f"正在从 {video_path.name} 提取音轨{track_note}...",
            )
            extract_audio(
                input_video=video_path,
                output_wav=extracted_wav,
                sample_rate=sample_rate,
                channels=channels,
                ffmpeg_path=self.config.video.ffmpeg_path,
                audio_stream_index=selected_stream,
                preferred_lang=self.config.asr.language,
                ffprobe_path=self.config.video.ffprobe_path,
                cancel_check=cancel_check,
            )
            cache.mark_complete(PipelineStage.AUDIO, audio_fp, [extracted_wav])
            self._emit(on_progress, PipelineStage.AUDIO, s1, 1.0, "音轨提取完成")

        # ------------------------------------------------------------------
        # Stage 2: Optional Demucs vocal separation
        # ------------------------------------------------------------------
        asr_input_wav = extracted_wav
        if self.config.demucs.enabled:
            self._check_cancel(cancel_check)
            s0, s1 = spans[PipelineStage.VOCALS]
            vocals_fp = stable_hash(
                {
                    "audio_fp": audio_fp,
                    "demucs_model": self.config.demucs.model,
                    "shifts": self.config.demucs.shifts,
                }
            )
            vocals_wav = cache.path("vocals_16k_mono.wav")
            if cache.is_valid(PipelineStage.VOCALS, vocals_fp, [vocals_wav]):
                reused.append(PipelineStage.VOCALS)
                self._emit(
                    on_progress,
                    PipelineStage.VOCALS,
                    s1,
                    1.0,
                    "复用缓存：Demucs 人声分离结果",
                )
            else:
                self._emit(
                    on_progress,
                    PipelineStage.VOCALS,
                    s0,
                    0.1,
                    f"正在使用 Demucs ({self.config.demucs.model}) 分离人声与背景音乐...",
                )
                separate_vocals_demucs(
                    input_wav=extracted_wav,
                    output_vocals_wav=vocals_wav,
                    config=self.config.demucs,
                    work_dir=cache.cache_dir,
                    ffmpeg_path=self.config.video.ffmpeg_path,
                    cancel_check=cancel_check,
                )
                cache.mark_complete(PipelineStage.VOCALS, vocals_fp, [vocals_wav])
                self._emit(on_progress, PipelineStage.VOCALS, s1, 1.0, "人声分离完成")
            asr_input_wav = vocals_wav
            upstream_audio_fp = vocals_fp
        else:
            upstream_audio_fp = audio_fp

        # ------------------------------------------------------------------
        # Stage 3: Japanese ASR + Timestamping
        # ------------------------------------------------------------------
        self._check_cancel(cancel_check)
        s0, s1 = spans[PipelineStage.ASR]
        asr_fp = stable_hash(self._asr_cache_payload(upstream_audio_fp))
        asr_json = cache.path("asr_segments.json")

        if cache.is_valid(PipelineStage.ASR, asr_fp, [asr_json]):
            reused.append(PipelineStage.ASR)
            ja_segments = cache.load_segments("asr_segments.json")
            self._emit(
                on_progress,
                PipelineStage.ASR,
                s1,
                1.0,
                f"复用缓存：日语语音识别结果（共 {len(ja_segments)} 句）",
            )
        else:
            def _asr_progress(ratio: float, msg: str) -> None:
                self._emit(on_progress, PipelineStage.ASR, s0 + (s1 - s0) * ratio, ratio, msg)

            ja_segments = self.asr_backend.transcribe(
                asr_input_wav,
                on_progress=_asr_progress,
                cancel_check=cancel_check,
            )
            cache.save_segments("asr_segments.json", ja_segments)
            cache.mark_complete(PipelineStage.ASR, asr_fp, [asr_json])
            self._emit(
                on_progress,
                PipelineStage.ASR,
                s1,
                1.0,
                f"语音识别完成，共 {len(ja_segments)} 条日文字幕",
            )

        # ------------------------------------------------------------------
        # Stage 4: Context-aware LLM Translation (with incremental checkpoint)
        # ------------------------------------------------------------------
        self._check_cancel(cancel_check)
        s0, s1 = spans[PipelineStage.TRANSLATE]
        translate_fp = stable_hash(self._translate_cache_payload(asr_fp, glossary))
        translated_json = cache.path("translated_segments.json")

        if cache.is_valid(PipelineStage.TRANSLATE, translate_fp, [translated_json]):
            reused.append(PipelineStage.TRANSLATE)
            translated_segments = cache.load_segments("translated_segments.json")
            self._emit(
                on_progress,
                PipelineStage.TRANSLATE,
                s1,
                1.0,
                f"复用缓存：LLM 翻译结果（共 {len(translated_segments)} 句）",
            )
        else:
            existing_ckpt = cache.load_translation_checkpoint(translate_fp)
            if existing_ckpt:
                self._emit(
                    on_progress,
                    PipelineStage.TRANSLATE,
                    s0,
                    len(existing_ckpt) / max(1, len(ja_segments)),
                    f"检测到断点缓存，已跳过 {len(existing_ckpt)} 句并继续翻译...",
                )

            def _trans_progress(ratio: float, msg: str) -> None:
                self._emit(on_progress, PipelineStage.TRANSLATE, s0 + (s1 - s0) * ratio, ratio, msg)

            def _on_batch_done(partial: dict[int, str]) -> None:
                cache.save_translation_checkpoint(translate_fp, partial)

            translated_segments = self.translator_backend.translate_segments(
                ja_segments,
                glossary=glossary,
                existing_translations=existing_ckpt,
                on_batch_done=_on_batch_done,
                on_progress=_trans_progress,
                cancel_check=cancel_check,
            )
            cache.save_segments("translated_segments.json", translated_segments)
            cache.mark_complete(PipelineStage.TRANSLATE, translate_fp, [translated_json])
            cache.clear_translation_checkpoint()
            self._emit(on_progress, PipelineStage.TRANSLATE, s1, 1.0, "字幕翻译全部完成")

        # ------------------------------------------------------------------
        # Stage 5: Export SRT / Bilingual ASS files
        # ------------------------------------------------------------------
        self._check_cancel(cancel_check)
        s0, s1 = spans[PipelineStage.SUBTITLE]
        self._emit(on_progress, PipelineStage.SUBTITLE, s0, 0.2, "正在生成字幕文件...")
        subtitle_files = export_subtitles(
            segments=translated_segments,
            output_dir=out_dir,
            stem=video_path.stem,
            style_cfg=self.config.subtitle,
        )
        self._emit(
            on_progress,
            PipelineStage.SUBTITLE,
            s1,
            1.0,
            f"已导出字幕: {', '.join(p.name for p in subtitle_files.values())}",
        )

        # ------------------------------------------------------------------
        # Stage 6: Optional Video Mux / Hardsub Burn
        # ------------------------------------------------------------------
        self._check_cancel(cancel_check)
        s0, s1 = spans[PipelineStage.VIDEO]
        output_video: Path | None = None
        if self.config.video.embed_mode != EmbedMode.NONE and subtitle_files:
            primary_sub = pick_primary_subtitle(subtitle_files)
            mode_label = (
                "封装软字幕 (MKV)"
                if self.config.video.embed_mode == EmbedMode.SOFT
                else "烧录硬字幕 (MP4)"
            )
            self._emit(on_progress, PipelineStage.VIDEO, s0, 0.1, f"正在{mode_label}...")

            def _video_progress(ratio: float, msg: str) -> None:
                self._emit(on_progress, PipelineStage.VIDEO, s0 + (s1 - s0) * ratio, ratio, msg)

            output_video = embed_subtitles(
                input_video=video_path,
                subtitle_file=primary_sub,
                output_dir=out_dir,
                config=self.config.video,
                on_progress=_video_progress,
                cancel_check=cancel_check,
            )
            self._emit(
                on_progress,
                PipelineStage.VIDEO,
                s1,
                1.0,
                f"视频合成完成: {output_video.name if output_video else ''}",
            )
        else:
            self._emit(on_progress, PipelineStage.VIDEO, 1.0, 1.0, "处理完成（未启用视频合成）")

        return PipelineResult(
            input_video=video_path,
            output_dir=out_dir,
            cache_dir=cache.cache_dir,
            segments=translated_segments,
            subtitle_files=subtitle_files,
            output_video=output_video,
            reused_stages=reused,
        )

    def retranslate_subtitle(
        self,
        input_subtitle: str | Path,
        output_dir: str | Path | None = None,
        glossary_entries: list[GlossaryEntry] | None = None,
        on_progress: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> tuple[list[SubtitleSegment], dict[str, Path]]:
        """Translate or re-translate an existing `.srt` or `.ass` file without running ASR."""
        sub_path = Path(input_subtitle).resolve()
        out_dir = Path(output_dir).resolve() if output_dir else sub_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        glossary = (
            glossary_entries
            if glossary_entries is not None
            else load_glossary(self.config.translator.glossary_path)
        )
        segments = load_subtitle_segments(sub_path)
        clean_inputs = [
            seg.model_copy(update={"text_ja": seg.text_ja or seg.text_zh, "text_zh": ""})
            for seg in segments
        ]

        def _trans_progress(ratio: float, msg: str) -> None:
            self._emit(on_progress, PipelineStage.TRANSLATE, ratio * 0.9, ratio, msg)

        translated = self.translator_backend.translate_segments(
            clean_inputs,
            glossary=glossary,
            on_progress=_trans_progress,
            cancel_check=cancel_check,
        )

        stem = sub_path.stem
        for suffix in (".bilingual", ".zh", ".ja"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break

        files = export_subtitles(
            segments=translated,
            output_dir=out_dir,
            stem=stem,
            style_cfg=self.config.subtitle,
        )
        self._emit(on_progress, PipelineStage.SUBTITLE, 1.0, 1.0, "字幕重译并导出完成")
        return translated, files
