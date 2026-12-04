"""Typer + Rich command-line interface for mimisub (Local AI & Cloud API)."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from mimisub import __version__
from mimisub.asr import MockASR, OpenAIWhisperAPIASR
from mimisub.config import load_config, save_config
from mimisub.models import (
    AppConfig,
    EmbedMode,
    ExecutionMode,
    ProgressEvent,
    PromptPreset,
    SubtitleFormat,
)
from mimisub.pipeline import MimiSubPipeline
from mimisub.platform_utils import (
    configure_utf8_stdio,
    default_cjk_fonts,
    is_apple_silicon,
    platform_summary,
    resolve_ffmpeg_binary,
    run_subprocess,
)
from mimisub.providers import (
    ASR_PRESETS,
    LLM_PRESETS,
    apply_asr_preset,
    apply_llm_preset,
)
from mimisub.translator import MockTranslator, create_translator_backend
from mimisub.video import embed_subtitles

configure_utf8_stdio()

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm", ".m4v", ".ts"}

app = typer.Typer(
    name="mimisub",
    help="支持「本地 AI / 云端 API / 混搭模式」的日本动漫语音识别、翻译与字幕合成工具。",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


def _collect_videos(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        videos = sorted(
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        return videos
    return []


def _apply_overrides(
    cfg: AppConfig,
    demucs: bool | None = None,
    asr_mode: ExecutionMode | None = None,
    asr_provider: str | None = None,
    asr_model: str | None = None,
    asr_url: str | None = None,
    asr_api_key: str | None = None,
    llm_mode: ExecutionMode | None = None,
    llm_provider: str | None = None,
    llm_url: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
    preset: PromptPreset | None = None,
    source_lang: str | None = None,
    target_lang: str | None = None,
    glossary: Path | None = None,
    sub_format: SubtitleFormat | None = None,
    embed: EmbedMode | None = None,
) -> AppConfig:
    if demucs is not None:
        cfg.demucs.enabled = demucs

    if asr_provider is not None:
        cfg.asr = apply_asr_preset(cfg.asr, asr_provider)
    if asr_mode is not None:
        cfg.asr.mode = asr_mode
    if asr_url is not None:
        cfg.asr.api_base_url = asr_url
        if asr_mode is None and asr_provider is None:
            cfg.asr.mode = ExecutionMode.API
    if asr_api_key is not None:
        cfg.asr.api_key = asr_api_key
    if asr_model is not None:
        if cfg.asr.mode == ExecutionMode.API:
            cfg.asr.api_model = asr_model
        else:
            cfg.asr.model = asr_model

    if llm_provider is not None:
        cfg.translator = apply_llm_preset(cfg.translator, llm_provider)
    if llm_mode is not None:
        cfg.translator.mode = llm_mode
    if llm_url is not None:
        cfg.translator.base_url = llm_url
    if llm_api_key is not None:
        cfg.translator.api_key = llm_api_key
    if llm_model is not None:
        cfg.translator.model = llm_model
    if preset is not None:
        cfg.translator.prompt_preset = preset
    if source_lang is not None:
        cfg.asr.language = source_lang
        cfg.translator.source_language = source_lang
    if target_lang is not None:
        cfg.translator.target_language = target_lang
    if glossary is not None:
        cfg.translator.glossary_path = str(glossary)

    if sub_format is not None:
        cfg.subtitle.format = sub_format
    if embed is not None:
        cfg.video.embed_mode = embed
    return cfg


@app.command("run")
def run_pipeline(
    input_path: Annotated[
        Path,
        typer.Argument(exists=True, help="输入视频文件，或包含多个动漫视频的文件夹路径。"),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option("-o", "--output-dir", help="输出目录（默认输出到源视频所在目录）。"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="YAML 配置文件路径。"),
    ] = None,
    demucs: Annotated[
        bool | None,
        typer.Option("--demucs/--no-demucs", help="是否启用 Demucs 人声分离。"),
    ] = None,
    asr_mode: Annotated[
        ExecutionMode | None,
        typer.Option("--asr-mode", help="ASR 模式：local（本地）或 api（云端 API）。"),
    ] = None,
    asr_provider: Annotated[
        str | None,
        typer.Option(
            "--asr-provider",
            help="ASR 预设（见 `mimisub providers`，如 local_anime_whisper / groq / openai）。",
        ),
    ] = None,
    asr_model: Annotated[
        str | None,
        typer.Option("--asr-model", help="ASR 模型名（本地或云端模型）。"),
    ] = None,
    asr_url: Annotated[
        str | None,
        typer.Option("--asr-url", help="云端/远程 ASR API Base URL。"),
    ] = None,
    asr_api_key: Annotated[
        str | None,
        typer.Option("--asr-api-key", help="云端 ASR API Key（也可使用环境变量）。"),
    ] = None,
    llm_mode: Annotated[
        ExecutionMode | None,
        typer.Option("--llm-mode", help="翻译模式：local（本地）/ api（云端）/ cli（本机 CLI）。"),
    ] = None,
    llm_provider: Annotated[
        str | None,
        typer.Option(
            "--llm-provider",
            help="LLM 预设（见 `mimisub providers`，如 ollama / sakura_local / deepseek）。",
        ),
    ] = None,
    llm_url: Annotated[
        str | None,
        typer.Option("--llm-url", help="LLM OpenAI 兼容接口地址。"),
    ] = None,
    llm_api_key: Annotated[
        str | None,
        typer.Option("--llm-api-key", help="云端 LLM API Key（也可使用环境变量）。"),
    ] = None,
    llm_model: Annotated[
        str | None,
        typer.Option("--llm-model", help="翻译模型名称（如 qwen3:14b / deepseek-chat）。"),
    ] = None,
    preset: Annotated[
        PromptPreset | None,
        typer.Option("--preset", help="翻译 Prompt 风格预设：general 或 sakura。"),
    ] = None,
    source_lang: Annotated[
        str | None,
        typer.Option("--source-lang", help="原声语言代码（如 ja / auto / en / ko / zh）。"),
    ] = None,
    target_lang: Annotated[
        str | None,
        typer.Option(
            "--target-lang",
            help="目标翻译语言（如 zh-CN / zh-TW / en / ja / ko / es）。",
        ),
    ] = None,
    glossary: Annotated[
        Path | None,
        typer.Option("--glossary", help="专有名词术语表文件（YAML/JSON/CSV/TXT）。"),
    ] = None,
    sub_format: Annotated[
        SubtitleFormat | None,
        typer.Option("--format", help="导出字幕格式。"),
    ] = None,
    embed: Annotated[
        EmbedMode | None,
        typer.Option("--embed", help="视频字幕合成方式：none / soft / hard。"),
    ] = None,
    audio_track: Annotated[
        int | None,
        typer.Option("--audio-track", help="指定音轨索引（0 开始；留空自动优先识别日语轨）。"),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="忽略断点缓存，强制重新执行全部步骤。"),
    ] = False,
    mock: Annotated[
        bool,
        typer.Option("--mock", help="使用模拟 ASR 与翻译后端（用于离线调试流程）。"),
    ] = False,
) -> None:
    """对单个视频或整个目录执行完整字幕提取、翻译与合成流水线。"""
    cfg = load_config(config)
    try:
        cfg = _apply_overrides(
            cfg,
            demucs=demucs,
            asr_mode=asr_mode,
            asr_provider=asr_provider,
            asr_model=asr_model,
            asr_url=asr_url,
            asr_api_key=asr_api_key,
            llm_mode=llm_mode,
            llm_provider=llm_provider,
            llm_url=llm_url,
            llm_api_key=llm_api_key,
            llm_model=llm_model,
            preset=preset,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            sub_format=sub_format,
            embed=embed,
        )
    except ValueError as exc:
        console.print(f"[red]参数错误:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if audio_track is not None:
        cfg.asr.audio_stream_index = audio_track

    videos = _collect_videos(input_path)
    if not videos:
        console.print(f"[red]未在路径中找到支持的视频文件:[/red] {input_path}")
        raise typer.Exit(code=1)

    asr_tag = "MockASR" if mock else f"{cfg.asr.mode.value}:{cfg.asr.active_model_name}"
    llm_tag = "MockTranslator" if mock else f"{cfg.translator.mode.value}:{cfg.translator.model}"
    console.print(
        Panel.fit(
            f"[bold cyan]MimiSub v{__version__}[/bold cyan]\n"
            f"待处理视频: [bold]{len(videos)}[/bold] 个 | "
            f"ASR: [green]{asr_tag}[/green] | "
            f"LLM: [green]{llm_tag}[/green] | "
            f"人声分离: [yellow]{'开启' if cfg.demucs.enabled else '关闭'}[/yellow]",
            border_style="cyan",
        )
    )

    failures = 0
    with MimiSubPipeline(
        config=cfg,
        asr_backend=MockASR() if mock else None,
        translator_backend=MockTranslator() if mock else None,
        keep_asr_loaded=len(videos) > 1,
    ) as pipeline:
        for idx, video in enumerate(videos, start=1):
            console.rule(f"[bold]({idx}/{len(videos)}) {video.name}[/bold]")
            with Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]{task.fields[stage]}[/bold blue]"),
                BarColumn(),
                TextColumn("{task.percentage:>5.1f}%"),
                TextColumn("· {task.description}"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task_id = progress.add_task("准备开始...", total=100.0, stage="INIT")

                def _on_progress(ev: ProgressEvent, tid=task_id, prog=progress) -> None:
                    prog.update(
                        tid,
                        completed=ev.progress * 100.0,
                        stage=ev.stage.value.upper(),
                        description=ev.message,
                    )

                try:
                    result = pipeline.run(
                        input_video=video,
                        output_dir=output_dir,
                        force=force,
                        on_progress=_on_progress,
                    )
                except Exception as exc:
                    failures += 1
                    console.print(f"[bold red]处理失败:[/bold red] {exc}")
                    continue

            table = Table(show_header=True, header_style="bold green", box=None)
            table.add_column("产物类型", style="cyan")
            table.add_column("文件路径")
            for fmt_key, path in result.subtitle_files.items():
                table.add_row(f"字幕 ({fmt_key})", str(path))
            if result.output_video:
                table.add_row("合成视频", str(result.output_video))
            if result.reused_stages:
                reused_str = ", ".join(s.value for s in result.reused_stages)
                table.add_row("命中缓存阶段", reused_str)
            console.print(table)

    if failures:
        raise typer.Exit(code=1)


@app.command("translate-sub")
def translate_sub_cmd(
    subtitle_file: Annotated[
        Path,
        typer.Argument(exists=True, help="已有日文字幕或双语字幕文件路径（.srt / .ass）。"),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option("-o", "--output-dir", help="输出目录（默认输出到字幕同目录）。"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="YAML 配置文件路径。"),
    ] = None,
    llm_mode: Annotated[ExecutionMode | None, typer.Option("--llm-mode")] = None,
    llm_provider: Annotated[str | None, typer.Option("--llm-provider")] = None,
    llm_url: Annotated[str | None, typer.Option("--llm-url")] = None,
    llm_api_key: Annotated[str | None, typer.Option("--llm-api-key")] = None,
    llm_model: Annotated[str | None, typer.Option("--llm-model")] = None,
    preset: Annotated[PromptPreset | None, typer.Option("--preset")] = None,
    source_lang: Annotated[str | None, typer.Option("--source-lang")] = None,
    target_lang: Annotated[str | None, typer.Option("--target-lang")] = None,
    glossary: Annotated[Path | None, typer.Option("--glossary")] = None,
    sub_format: Annotated[SubtitleFormat | None, typer.Option("--format")] = None,
    mock: Annotated[bool, typer.Option("--mock", help="使用模拟翻译后端。")] = False,
) -> None:
    """直接对已有 .srt/.ass 字幕进行翻译或重译（跳过语音识别）。"""
    cfg = load_config(config)
    try:
        cfg = _apply_overrides(
            cfg,
            llm_mode=llm_mode,
            llm_provider=llm_provider,
            llm_url=llm_url,
            llm_api_key=llm_api_key,
            llm_model=llm_model,
            preset=preset,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            sub_format=sub_format,
        )
    except ValueError as exc:
        console.print(f"[red]参数错误:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    pipeline = MimiSubPipeline(
        config=cfg,
        asr_backend=MockASR(),
        translator_backend=MockTranslator() if mock else None,
    )

    with Progress(
        SpinnerColumn(),
        BarColumn(),
        TextColumn("{task.percentage:>5.1f}%"),
        TextColumn("· {task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("开始翻译字幕...", total=100.0)

        def _on_progress(ev: ProgressEvent) -> None:
            progress.update(task_id, completed=ev.progress * 100.0, description=ev.message)

        segments, files = pipeline.retranslate_subtitle(
            input_subtitle=subtitle_file,
            output_dir=output_dir,
            on_progress=_on_progress,
        )

    console.print(f"[green]翻译完成！共处理 {len(segments)} 条字幕：[/green]")
    for key, path in files.items():
        console.print(f"  • [{key}] {path}")


@app.command("qc")
def qc_cmd(
    subtitle_file: Annotated[
        Path,
        typer.Argument(exists=True, help="待体检的字幕文件路径（.srt / .ass）。"),
    ],
    glossary: Annotated[
        Path | None,
        typer.Option("--glossary", help="可选术语表文件，检查专有名词翻译一致性。"),
    ] = None,
    fix_overlaps: Annotated[
        bool,
        typer.Option("--fix-overlaps", help="自动修复重叠的时间轴并输出新字幕。"),
    ] = False,
    output_dir: Annotated[
        Path | None,
        typer.Option("-o", "--output-dir", help="修复后字幕的输出目录（默认源字幕同目录）。"),
    ] = None,
) -> None:
    """对 .srt/.ass 字幕执行自动质量体检（重叠/闪现/过长/漏翻/残留假名/术语一致性）。"""
    from mimisub.config import load_glossary
    from mimisub.qc import inspect_subtitles
    from mimisub.subtitle import auto_fix_overlaps, export_subtitles, load_subtitle_segments

    segments = load_subtitle_segments(subtitle_file)
    entries = load_glossary(glossary) if glossary else []
    report = inspect_subtitles(segments, glossary=entries)

    console.print(
        Panel.fit(
            f"字幕体检：[bold]{subtitle_file.name}[/bold]（共 {report.total_segments} 句）\n"
            f"错误: [bold red]{report.error_count}[/bold red] | "
            f"警告: [bold yellow]{report.warning_count}[/bold yellow]",
            border_style="green" if report.error_count == 0 else "yellow",
        )
    )
    if report.issues:
        table = Table(show_header=True)
        table.add_column("#", style="cyan", no_wrap=True)
        table.add_column("级别", no_wrap=True)
        table.add_column("类型", no_wrap=True)
        table.add_column("说明")
        for issue in report.issues[:60]:
            sev = "[red]ERROR[/red]" if issue.severity == "error" else "[yellow]WARN[/yellow]"
            table.add_row(str(issue.segment_index), sev, issue.code, issue.message)
        console.print(table)
    else:
        console.print("[bold green]✓ 未发现任何时间轴或翻译格式问题！[/bold green]")

    if fix_overlaps:
        fixed = auto_fix_overlaps(segments)
        out_dir = output_dir or subtitle_file.parent
        files = export_subtitles(
            fixed,
            out_dir,
            stem=f"{subtitle_file.stem}.fixed",
            style_cfg=AppConfig().subtitle,
        )
        console.print(
            "[green]已自动修复时间轴重叠并导出：[/green]"
            + ", ".join(str(p) for p in files.values())
        )


@app.command("shift")
def shift_cmd(
    subtitle_file: Annotated[
        Path,
        typer.Argument(exists=True, help="待平移时间轴的字幕文件路径（.srt / .ass）。"),
    ],
    offset_ms: Annotated[
        int,
        typer.Argument(help="平移毫秒数（正数延后、负数提前，例如 300 或 -500）。"),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option("-o", "--output-dir", help="输出目录（默认输出到同目录）。"),
    ] = None,
) -> None:
    """整体提前或延后字幕文件的时间轴（单位：毫秒）。"""
    from mimisub.subtitle import export_subtitles, load_subtitle_segments, shift_segments

    segments = load_subtitle_segments(subtitle_file)
    shifted = shift_segments(segments, offset_ms=offset_ms)
    out_dir = output_dir or subtitle_file.parent
    files = export_subtitles(
        shifted,
        out_dir,
        stem=f"{subtitle_file.stem}.shifted",
        style_cfg=AppConfig().subtitle,
    )
    console.print(
        f"[green]已将 {len(shifted)} 条字幕整体平移 {offset_ms:+d}ms：[/green]"
        + ", ".join(str(p) for p in files.values())
    )


@app.command("embed")
def embed_cmd(
    video_file: Annotated[Path, typer.Argument(exists=True, help="原始视频文件路径。")],
    subtitle_file: Annotated[
        Path, typer.Argument(exists=True, help="字幕文件路径（.ass / .srt）。")
    ],
    mode: Annotated[
        EmbedMode,
        typer.Option(
            "--mode",
            help="合成模式：soft（无损软字幕 MKV）或 hard（烧录硬字幕 MP4）。",
        ),
    ] = EmbedMode.SOFT,
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="自定义输出视频文件路径。"),
    ] = None,
    config: Annotated[Path | None, typer.Option("-c", "--config")] = None,
) -> None:
    """将编辑好的字幕文件封装或烧录到视频中。"""
    if mode == EmbedMode.NONE:
        console.print("[yellow]--mode 不能为 none，请选择 soft 或 hard。[/yellow]")
        raise typer.Exit(code=1)

    cfg = load_config(config)
    cfg.video.embed_mode = mode
    out_dir = output.parent if output else video_file.parent
    result = embed_subtitles(
        input_video=video_file,
        subtitle_file=subtitle_file,
        output_dir=out_dir,
        config=cfg.video,
        output_path=output,
    )
    console.print(f"[bold green]视频合成完成:[/bold green] {result}")


@app.command("providers")
def providers_cmd() -> None:
    """列出全部内置的「本地 AI」与「云端 API」ASR / LLM 预设。"""
    asr_table = Table(title="内置语音识别（ASR）预设", show_header=True)
    asr_table.add_column("预设 Key", style="cyan", no_wrap=True)
    asr_table.add_column("模式", style="bold", no_wrap=True)
    asr_table.add_column("默认模型")
    asr_table.add_column("环境变量", no_wrap=True)
    asr_table.add_column("说明")
    for p in ASR_PRESETS.values():
        badge = (
            "[green]LOCAL[/green]" if p.mode == ExecutionMode.LOCAL else "[magenta]API[/magenta]"
        )
        asr_table.add_row(p.key, badge, p.model, p.env_var or "-", p.description)
    console.print(asr_table)

    llm_table = Table(title="内置字幕翻译（LLM）预设", show_header=True)
    llm_table.add_column("预设 Key", style="cyan", no_wrap=True)
    llm_table.add_column("模式", style="bold", no_wrap=True)
    llm_table.add_column("默认模型")
    llm_table.add_column("环境变量", no_wrap=True)
    llm_table.add_column("说明")
    for p in LLM_PRESETS.values():
        if p.mode == ExecutionMode.LOCAL:
            badge = "[green]LOCAL[/green]"
        elif p.mode == ExecutionMode.CLI:
            badge = "[yellow]CLI[/yellow]"
        else:
            badge = "[magenta]API[/magenta]"
        llm_table.add_row(p.key, badge, p.model, p.env_var or p.cli_command or "-", p.description)
    console.print(llm_table)


@app.command("init-config")
def init_config_cmd(
    target: Annotated[
        Path,
        typer.Argument(help="要生成的 YAML 配置文件路径。"),
    ] = Path("mimisub.yaml"),
    profile: Annotated[
        str,
        typer.Option(
            "--profile",
            help="初始方案模板：local（全本地）/ api（全云端免显卡）/ hybrid（混搭）。",
        ),
    ] = "local",
    force: Annotated[bool, typer.Option("--force", help="覆盖已存在文件。")] = False,
) -> None:
    """生成默认 YAML 配置文件，可选 local / api / hybrid 三种开箱方案。"""
    if target.exists() and not force:
        console.print(f"[yellow]文件已存在: {target}（加 --force 可覆盖）[/yellow]")
        raise typer.Exit(code=1)

    cfg = AppConfig()
    profile_lower = profile.lower()
    if profile_lower == "local":
        cfg.asr = apply_asr_preset(cfg.asr, "local_anime_whisper")
        cfg.translator = apply_llm_preset(cfg.translator, "ollama")
    elif profile_lower == "api":
        cfg.demucs.enabled = False
        cfg.asr = apply_asr_preset(cfg.asr, "groq")
        cfg.translator = apply_llm_preset(cfg.translator, "deepseek")
    elif profile_lower == "hybrid":
        cfg.asr = apply_asr_preset(cfg.asr, "local_anime_whisper")
        cfg.translator = apply_llm_preset(cfg.translator, "deepseek")
    else:
        console.print(f"[red]未知 profile: {profile}，可选值：local / api / hybrid[/red]")
        raise typer.Exit(code=1)

    saved = save_config(cfg, target)
    console.print(f"[green]已生成 ({profile_lower}) 配置文件:[/green] {saved}")


@app.command("doctor")
def doctor_cmd(
    config: Annotated[Path | None, typer.Option("-c", "--config")] = None,
    skip_network: Annotated[
        bool,
        typer.Option("--skip-network", "--skip-llm", help="跳过本地/云端接口连通性测试。"),
    ] = False,
) -> None:
    """检查 FFmpeg、CUDA GPU、本地/云端 ASR、Demucs、Web Studio 及 LLM 服务状态。"""
    cfg = load_config(config)
    table = Table(title=f"MimiSub v{__version__} 环境诊断", show_header=True)
    table.add_column("检查项", style="cyan")
    table.add_column("状态", style="bold")
    table.add_column("详情")

    table.add_row("操作系统 / 架构", "[green]OK[/green]", platform_summary())

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_note = (
        "推荐 3.11/3.12（本地 AI 依赖兼容性最佳）"
        if sys.version_info >= (3, 13)
        else "版本兼容"
    )
    table.add_row("Python", "[green]OK[/green]", f"{py_ver} — {py_note}")

    zh_font, jp_font = default_cjk_fonts()
    table.add_row("默认字幕字体", "[green]OK[/green]", f"中文: {zh_font} | 日文: {jp_font}")

    resolved_ffmpeg = resolve_ffmpeg_binary(cfg.video.ffmpeg_path)
    ffmpeg_exists = Path(resolved_ffmpeg).is_file() or shutil.which(resolved_ffmpeg) is not None
    if ffmpeg_exists:
        ver_proc = run_subprocess([resolved_ffmpeg, "-version"])
        first_line = ver_proc.stdout.splitlines()[0] if ver_proc.stdout else resolved_ffmpeg
        table.add_row("FFmpeg", "[green]OK[/green]", first_line)
    else:
        table.add_row(
            "FFmpeg",
            "[red]缺失[/red]",
            f"未找到 `{cfg.video.ffmpeg_path}`（Win: winget install Gyan.FFmpeg / "
            "macOS: brew install ffmpeg / Linux: apt install ffmpeg）",
        )

    from mimisub.plugins import detect_available_cuda_count, is_plugin_available

    if is_apple_silicon():
        has_mlx = is_plugin_available("mlx-asr")
        table.add_row(
            "MLX Whisper (Apple GPU)",
            "[green]OK[/green]" if has_mlx else "[yellow]未安装[/yellow]",
            "可用" if has_mlx else "Apple Silicon 可在应用内「扩展插件」一键安装",
        )

    # Desktop window (pywebview) check
    has_webview = importlib.util.find_spec("webview") is not None
    table.add_row(
        "绿色独立桌面窗口 (pywebview)",
        "[green]OK[/green]" if has_webview else "[yellow]未安装[/yellow]",
        (
            "可用，运行 `mimisub app` 启动（支持最小化、关闭窗口即退出）"
            if has_webview
            else "运行 `uv sync --extra desktop` 安装（或直接用 `mimisub web`）"
        ),
    )

    # TUI Studio check
    has_textual = importlib.util.find_spec("textual") is not None
    mpv_ok = shutil.which("mpv") is not None
    mpv_note = "已安装" if mpv_ok else "未安装，仍可使用终端帧预览"
    tui_detail = (
        f"可用，运行 `mimisub tui`（mpv 外部预览：{mpv_note}）"
        if has_textual
        else "未安装 textual"
    )
    table.add_row(
        "TUI Studio (Textual)",
        "[green]OK[/green]" if has_textual else "[yellow]未安装[/yellow]",
        tui_detail,
    )

    # Web Studio check
    from mimisub.server.app import WEB_DIST_DIR

    has_web_dist = (WEB_DIST_DIR / "index.html").exists()
    table.add_row(
        "Web Studio (React + FastAPI)",
        "[green]OK[/green]" if has_web_dist else "[yellow]待构建前端[/yellow]",
        (
            "前端已构建，运行 `mimisub web` 即可打开"
            if has_web_dist
            else "后端已就绪，请先在 frontend/ 运行 `bun run build`"
        ),
    )

    # ASR check (local or API)
    if cfg.asr.mode == ExecutionMode.LOCAL:
        has_asr = is_plugin_available("local-asr")
        if has_asr:
            cuda_count = detect_available_cuda_count()
            gpu_info = (
                f"本地模式 · 检测到 {cuda_count} 块 CUDA GPU"
                if cuda_count > 0
                else "本地模式 · CPU 推理（可在设置切换云端 API 或安装 GPU 插件）"
            )
            table.add_row("ASR (本地 faster-whisper)", "[green]OK[/green]", gpu_info)
        else:
            table.add_row(
                "ASR (本地 faster-whisper)",
                "[yellow]未安装[/yellow]",
                "可在应用内「设置 → 扩展插件」一键安装，或切换云端 API 模式",
            )
    else:
        if skip_network:
            table.add_row(
                f"ASR (云端 API · {cfg.asr.provider})",
                "[cyan]已配置[/cyan]",
                f"{cfg.asr.api_base_url} · {cfg.asr.api_model}（已跳过网络检测）",
            )
        else:
            api_asr = OpenAIWhisperAPIASR(cfg.asr, ffmpeg_path=cfg.video.ffmpeg_path)
            ok, msg, _ = api_asr.test_connection()
            table.add_row(
                f"ASR (云端 API · {cfg.asr.provider})",
                "[green]OK[/green]" if ok else "[yellow]不可达/未鉴权[/yellow]",
                msg,
            )

    # Demucs
    has_demucs = is_plugin_available("demucs")
    demucs_hint = (
        "可用"
        if has_demucs
        else "可选插件（云端 API 模式无需安装），可在应用内「设置 → 扩展插件」一键安装"
    )
    table.add_row(
        "Demucs (人声分离)",
        "[green]OK[/green]" if has_demucs else "[yellow]未安装[/yellow]",
        demucs_hint,
    )

    # LLM endpoint check (local or API)
    llm_title = f"LLM ({cfg.translator.mode.value.upper()} · {cfg.translator.provider})"
    if skip_network:
        table.add_row(
            llm_title,
            "[cyan]已配置[/cyan]",
            f"{cfg.translator.base_url} · {cfg.translator.model}（已跳过网络检测）",
        )
    else:
        translator = create_translator_backend(cfg.translator)
        ok, msg, models = translator.test_connection()
        detail = msg
        if ok and models:
            preview = ", ".join(models[:5]) + (" ..." if len(models) > 5 else "")
            detail = f"{msg} ({preview})"
        status = "[green]OK[/green]" if ok else "[yellow]不可达/未鉴权[/yellow]"
        table.add_row(llm_title, status, detail)

    console.print(table)


@app.command("app")
def app_cmd(
    config: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="启动时加载的 YAML 配置文件。"),
    ] = None,
    width: Annotated[int, typer.Option("--width", help="窗口初始宽度。")] = 1360,
    height: Annotated[int, typer.Option("--height", help="窗口初始高度。")] = 860,
    fallback_browser: Annotated[
        bool,
        typer.Option(
            "--fallback-browser/--no-fallback-browser",
            help="当系统缺少原生 WebView 时自动回退到浏览器打开。",
        ),
    ] = True,
) -> None:
    """启动绿色独立桌面窗口（支持最小化、关闭窗口即自动停止服务并退出）。"""
    from mimisub.desktop import launch_desktop_app

    try:
        launch_desktop_app(
            config_path=config,
            width=width,
            height=height,
            fallback_browser=fallback_browser,
        )
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command("tui")
def tui_cmd(
    path: Annotated[
        Path | None,
        typer.Argument(help="可选：打开 TUI 时的初始浏览目录（默认当前目录）。"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="启动时加载的 YAML 配置文件。"),
    ] = None,
) -> None:
    """启动现代 Textual 终端工作台（支持终端内实时画面预览与 MPV 定位播放）。"""
    from mimisub.tui.app import launch_tui

    start_dir = path if (path and path.is_dir()) else (path.parent if path else Path.cwd())
    launch_tui(config_path=config, start_dir=start_dir)


@app.command("web")
def web_cmd(
    host: Annotated[
        str,
        typer.Option("--host", help="监听地址（填 0.0.0.0 可供局域网其他设备远程访问）。"),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("-p", "--port", help="监听端口。"),
    ] = 8765,
    config: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="启动时加载的 YAML 配置文件。"),
    ] = None,
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="启动后是否自动打开浏览器。"),
    ] = True,
    token: Annotated[
        str | None,
        typer.Option(
            "--token",
            envvar="MIMISUB_API_TOKEN",
            help="可选访问令牌（监听局域网 0.0.0.0 时强烈建议设置）。",
        ),
    ] = None,
    media_root: Annotated[
        list[Path] | None,
        typer.Option(
            "--media-root",
            help="限制 Web 接口只允许访问指定媒体目录（可多次指定）。",
        ),
    ] = None,
) -> None:
    """启动现代 React + FastAPI Web 字幕工作台。"""
    from mimisub.server.app import WEB_DIST_DIR, launch_web_server

    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    is_public = host not in {"127.0.0.1", "localhost", "::1"}
    security_note = ""
    if is_public and not token:
        security_note = (
            "\n[bold yellow]安全提示：[/bold yellow]当前监听非回环地址且未设置 --token，"
            "建议加上 `--token <密钥>` 与 `--media-root <番剧目录>` 保护局域网访问。"
        )
    elif token:
        security_note = "\n[green]已启用 API Token 鉴权保护[/green]"

    console.print(
        Panel.fit(
            f"[bold cyan]MimiSub Web v{__version__}[/bold cyan]\n"
            f"访问地址: [bold green]http://{display_host}:{port}[/bold green]\n"
            + (
                "[dim]前端静态资源已就绪（按 Ctrl+C 停止服务）[/dim]"
                if (WEB_DIST_DIR / "index.html").exists()
                else "[yellow]提示：未检测到内置前端构建产物，仅提供 API；"
                "可在 frontend/ 运行 `bun run dev` 或 `bun run build`[/yellow]"
            )
            + security_note,
            border_style="cyan",
        )
    )
    launch_web_server(
        host=host,
        port=port,
        config_path=config,
        open_browser=open_browser,
        api_token=token,
        media_roots=media_root,
    )


if __name__ == "__main__":
    app()
