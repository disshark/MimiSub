"""Modern Textual TUI Studio for MimiSub with live terminal frame preview & subtitle editor."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    DirectoryTree,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from mimisub import __version__
from mimisub.asr import MockASR, OpenAIWhisperAPIASR
from mimisub.config import load_config, load_glossary, save_config
from mimisub.models import (
    AppConfig,
    DeviceType,
    EmbedMode,
    ExecutionMode,
    PipelineResult,
    ProgressEvent,
    PromptPreset,
    SubtitleSegment,
)
from mimisub.pipeline import MimiSubPipeline
from mimisub.platform_utils import get_user_config_dir, platform_summary
from mimisub.providers import (
    ASR_PRESETS,
    LLM_PRESETS,
    apply_asr_preset,
    apply_llm_preset,
)
from mimisub.qc import QCReport, inspect_subtitles
from mimisub.subtitle import (
    auto_fix_overlaps,
    delete_segment,
    export_subtitles,
    format_timestamp_ms,
    insert_segment_after,
    load_subtitle_segments,
    merge_with_next,
    parse_timestamp_ms,
    pick_primary_subtitle,
    shift_segments,
    split_segment,
)
from mimisub.translator import (
    MockTranslator,
    create_translator_backend,
    retranslate_single_segment,
)
from mimisub.tui.preview import launch_external_player, render_frame_to_rich
from mimisub.video import embed_subtitles

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm", ".m4v", ".ts"}
SUB_EXTS = {".srt", ".ass", ".ssa"}


class MediaDirectoryTree(DirectoryTree):
    """DirectoryTree filtered to folders, videos, and subtitle files."""

    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        for path in paths:
            if path.name.startswith("."):
                continue
            if path.is_dir() or path.suffix.lower() in VIDEO_EXTS | SUB_EXTS:
                yield path


class MimiSubTUI(App[None]):
    """Modern keyboard + mouse terminal workbench for MimiSub."""

    TITLE = f"MimiSub TUI v{__version__}"
    SUB_TITLE = "本地 AI / 云端 API · 动漫语音打轴、翻译与终端实时预览"

    BINDINGS = [
        Binding("1", "switch_tab('tab-studio')", "工作台", show=True),
        Binding("2", "switch_tab('tab-editor')", "预览精修", show=True),
        Binding("3", "switch_tab('tab-settings')", "引擎设置", show=True),
        Binding("p", "preview_external", "播放器预览", show=True),
        Binding("s", "save_current_subs", "保存字幕", show=True),
        Binding("q", "safe_quit", "退出", show=True),
    ]

    CSS = """
    Screen {
        background: #0b0d14;
        color: #e6eaf2;
    }
    Header {
        background: #141826;
        color: #a5b4fc;
    }
    Footer {
        background: #141826;
    }
    TabbedContent {
        height: 1fr;
    }
    TabPane {
        padding: 1 2;
    }
    .profile-bar {
        height: auto;
        margin-bottom: 1;
        align: left middle;
    }
    .profile-bar Button {
        margin-right: 1;
    }
    #engine-banner {
        padding: 0 2;
        height: 3;
        content-align: left middle;
        background: #151a2b;
        border: round #313b5c;
        color: #86efac;
        margin-bottom: 1;
    }
    #studio-split {
        height: 1fr;
    }
    #left-col {
        width: 46%;
        margin-right: 1;
        border: round #27304a;
        background: #111420;
        padding: 1;
    }
    #right-col {
        width: 54%;
        border: round #27304a;
        background: #111420;
        padding: 1;
    }
    #file-tree {
        height: 1fr;
        min-height: 8;
        background: #0d1019;
        border: solid #242b42;
        margin-bottom: 1;
    }
    .section-title {
        color: #a5b4fc;
        text-style: bold;
        margin-bottom: 1;
    }
    .row {
        height: auto;
        margin-bottom: 1;
        align: left middle;
    }
    .row Button {
        margin-right: 1;
    }
    .row Checkbox {
        margin-right: 2;
    }
    #stage-strip {
        height: 3;
        content-align: center middle;
        background: #161b2e;
        border: solid #2c3554;
        color: #cbd5e1;
        margin-bottom: 1;
    }
    #job-log {
        height: 1fr;
        background: #0a0d14;
        border: solid #242b42;
        margin-top: 1;
    }
    /* Editor Tab */
    #editor-split {
        height: 1fr;
    }
    #preview-pane {
        width: 44%;
        margin-right: 1;
        border: round #27304a;
        background: #111420;
        padding: 1;
    }
    #frame-box {
        height: auto;
        min-height: 15;
        content-align: center middle;
        background: #050608;
        border: solid #313b5c;
        padding: 0 1;
        margin-bottom: 1;
    }
    #subtitle-overlay-box {
        height: auto;
        min-height: 5;
        content-align: center middle;
        background: #0d101c;
        border: round #4f46e5;
        padding: 1;
        margin-bottom: 1;
        text-align: center;
    }
    #table-pane {
        width: 56%;
        border: round #27304a;
        background: #111420;
        padding: 1;
    }
    #sub-table {
        height: 1fr;
        margin-bottom: 1;
    }
    #inline-editor {
        height: auto;
        border: solid #2a3350;
        background: #0d1019;
        padding: 1;
    }
    .field-label {
        width: 14;
        color: #94a3b8;
        content-align: left middle;
    }
    .settings-card {
        height: auto;
        border: round #27304a;
        background: #111420;
        padding: 1 2;
        margin-bottom: 1;
    }
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        config_path: Path | None = None,
        start_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.config_path = config_path or (get_user_config_dir() / "config.yaml")
        if config is not None:
            self.config = config
        elif self.config_path.exists():
            self.config = load_config(self.config_path)
        else:
            self.config = AppConfig()
        self.start_dir = (start_dir or Path.cwd()).resolve()

        self.current_video: Path | None = None
        self.current_output_dir: Path | None = None
        self.current_subtitle_files: dict[str, Path] = {}
        self.segments: list[SubtitleSegment] = []
        self.qc_report: QCReport | None = None
        self.selected_row_idx: int = -1
        self._cancel_event = threading.Event()
        self._job_running = False
        self._dirty = False
        self._confirm_quit_pending = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with TabbedContent(initial="tab-studio", id="main-tabs"):
            # ==================== TAB 1: STUDIO ====================
            with TabPane("1. 工作台 (Studio)", id="tab-studio"):
                with Horizontal(classes="profile-bar"):
                    yield Button("全本地 AI (GPU)", id="btn-prof-local", variant="primary")
                    yield Button("全云端 API (免显卡)", id="btn-prof-api", variant="success")
                    yield Button("混搭 (本地ASR+云端LLM)", id="btn-prof-hybrid", variant="default")
                    yield Label(f"  {platform_summary()}", classes="dim")

                yield Static("", id="engine-banner")

                with Horizontal(id="studio-split"):
                    with Vertical(id="left-col"):
                        yield Label(
                            "选择视频文件（点击目录树或直接粘贴路径）",
                            classes="section-title",
                        )
                        yield MediaDirectoryTree(str(self.start_dir), id="file-tree")
                        yield Input(
                            placeholder="视频路径 (.mp4/.mkv)...",
                            id="input-video-path",
                        )
                        yield Input(
                            placeholder="输出目录（留空输出到视频同目录）",
                            id="input-out-dir",
                        )
                        with Horizontal(classes="row"):
                            yield Select(
                                [
                                    ("封装软字幕 (MKV)", EmbedMode.SOFT.value),
                                    ("烧录硬字幕 (MP4)", EmbedMode.HARD.value),
                                    ("仅生成字幕", EmbedMode.NONE.value),
                                ],
                                value=self.config.video.embed_mode.value,
                                id="select-embed",
                                allow_blank=False,
                            )
                        with Horizontal(classes="row"):
                            yield Checkbox(
                                "Demucs 人声分离",
                                value=self.config.demucs.enabled,
                                id="chk-demucs",
                            )
                            yield Checkbox("忽略缓存", value=False, id="chk-force")
                            yield Checkbox("Mock 演示模式", value=False, id="chk-mock")
                        with Horizontal(classes="row"):
                            yield Button("开始生成双语字幕", id="btn-start", variant="primary")
                            yield Button("停止任务", id="btn-stop", variant="error", disabled=True)

                    with Vertical(id="right-col"):
                        yield Label("实时流水线进度与日志", classes="section-title")
                        yield Static("待机 · 准备就绪", id="stage-strip")
                        yield ProgressBar(total=100, show_eta=False, id="job-progress")
                        yield RichLog(id="job-log", highlight=True, markup=True)
                        with Horizontal(classes="row"):
                            yield Button(
                                "进入预览精修台 →",
                                id="btn-goto-editor",
                                variant="success",
                                disabled=True,
                            )

            # ==================== TAB 2: PREVIEW & EDITOR ====================
            with TabPane("2. 画面预览与字幕精修", id="tab-editor"):
                with Horizontal(id="editor-split"):
                    with Vertical(id="preview-pane"):
                        yield Label(
                            "终端实时帧预览（上下键切换句自动刷新画面）",
                            classes="section-title",
                        )
                        yield Static("选择字幕行后将在此渲染对应时间点画面", id="frame-box")
                        yield Static("日文原文\n中文译文预览", id="subtitle-overlay-box")
                        with Horizontal(classes="row"):
                            yield Button("播放器预览 (p)", id="btn-play-ext", variant="primary")
                            yield Button("保存字幕 (s)", id="btn-save-subs", variant="success")
                        with Horizontal(classes="row"):
                            yield Button("字幕体检", id="btn-run-qc")
                            yield Button("修复重叠", id="btn-fix-overlaps")
                            yield Button("单句重译", id="btn-retrans-one")
                        with Horizontal(classes="row"):
                            yield Button("AI 重译全部", id="btn-retranslate")
                            yield Button("封装 MKV", id="btn-embed-soft")
                            yield Button("压制硬字幕 MP4", id="btn-embed-hard")

                    with Vertical(id="table-pane"):
                        yield Static(
                            "体检状态：待载入字幕",
                            id="qc-banner",
                            classes="section-title",
                        )
                        yield DataTable(id="sub-table", cursor_type="row")
                        with Container(id="inline-editor"):
                            with Horizontal(classes="row"):
                                yield Label("时间轴:", classes="field-label")
                                yield Input(placeholder="00:00:00,000", id="edit-start")
                                yield Input(placeholder="00:00:01,000", id="edit-end")
                            with Horizontal(classes="row"):
                                yield Label("日文原文:", classes="field-label")
                                yield Input(placeholder="日文台词...", id="edit-ja")
                            with Horizontal(classes="row"):
                                yield Label("中文译文:", classes="field-label")
                                yield Input(placeholder="中文译文...", id="edit-zh")
                            with Horizontal(classes="row"):
                                yield Button(
                                    "应用修改",
                                    id="btn-apply-row",
                                    variant="primary",
                                )
                                yield Button("+插入", id="btn-insert-row")
                                yield Button("拆分", id="btn-split-row")
                                yield Button("合并下句", id="btn-merge-row")
                                yield Button("删除", id="btn-del-row", variant="error")
                                yield Button("-200ms", id="btn-shift-minus")
                                yield Button("+200ms", id="btn-shift-plus")

            # ==================== TAB 3: SETTINGS ====================
            with TabPane("3. 本地 AI / 云端 API 设置", id="tab-settings"):
                asr_provider_val = (
                    self.config.asr.provider
                    if self.config.asr.provider in ASR_PRESETS
                    else "local_anime_whisper"
                )
                llm_provider_val = (
                    self.config.translator.provider
                    if self.config.translator.provider in LLM_PRESETS
                    else "ollama"
                )
                with VerticalScroll():
                    with Container(classes="settings-card"):
                        yield Label("语音识别（ASR）设置", classes="section-title")
                        with Horizontal(classes="row"):
                            yield Label("ASR 预设:", classes="field-label")
                            yield Select(
                                [(p.label, p.key) for p in ASR_PRESETS.values()],
                                value=asr_provider_val,
                                id="set-asr-provider",
                                allow_blank=False,
                            )
                        with Horizontal(classes="row"):
                            yield Label("本地模型:", classes="field-label")
                            yield Input(value=self.config.asr.model, id="set-asr-local-model")
                        with Horizontal(classes="row"):
                            yield Label("API 地址:", classes="field-label")
                            yield Input(value=self.config.asr.api_base_url, id="set-asr-api-url")
                        with Horizontal(classes="row"):
                            yield Label("API 模型:", classes="field-label")
                            yield Input(value=self.config.asr.api_model, id="set-asr-api-model")
                        with Horizontal(classes="row"):
                            yield Label("ASR Key:", classes="field-label")
                            yield Input(
                                value=self.config.asr.api_key,
                                password=True,
                                placeholder="留空自动读取对应环境变量",
                                id="set-asr-api-key",
                            )
                        with Horizontal(classes="row"):
                            yield Label("推理设备:", classes="field-label")
                            yield Select(
                                [(d.value, d.value) for d in DeviceType],
                                value=self.config.asr.device.value,
                                id="set-asr-device",
                                allow_blank=False,
                            )
                            yield Button("测试 ASR 连接", id="btn-test-asr")

                    with Container(classes="settings-card"):
                        yield Label("字幕翻译（LLM）设置", classes="section-title")
                        with Horizontal(classes="row"):
                            yield Label("LLM 预设:", classes="field-label")
                            yield Select(
                                [(p.label, p.key) for p in LLM_PRESETS.values()],
                                value=llm_provider_val,
                                id="set-llm-provider",
                                allow_blank=False,
                            )
                        with Horizontal(classes="row"):
                            yield Label("API 地址:", classes="field-label")
                            yield Input(value=self.config.translator.base_url, id="set-llm-url")
                        with Horizontal(classes="row"):
                            yield Label("模型名称:", classes="field-label")
                            yield Input(value=self.config.translator.model, id="set-llm-model")
                        with Horizontal(classes="row"):
                            yield Label("LLM Key:", classes="field-label")
                            yield Input(
                                value=self.config.translator.api_key,
                                password=True,
                                placeholder="云端模式可留空读取环境变量",
                                id="set-llm-key",
                            )
                        with Horizontal(classes="row"):
                            yield Label("Prompt:", classes="field-label")
                            yield Select(
                                [
                                    ("通用动漫 (Qwen/DeepSeek/Gemini)", PromptPreset.GENERAL.value),
                                    ("SakuraLLM 二次元专精", PromptPreset.SAKURA.value),
                                ],
                                value=self.config.translator.prompt_preset.value,
                                id="set-llm-preset",
                                allow_blank=False,
                            )
                        with Horizontal(classes="row"):
                            yield Label("术语表路径:", classes="field-label")
                            yield Input(
                                value=self.config.translator.glossary_path or "",
                                placeholder="可选：如 configs/glossary.example.yaml",
                                id="set-glossary-path",
                            )
                        with Horizontal(classes="row"):
                            yield Button("测试 LLM 连接", id="btn-test-llm")
                            yield Button("保存全局配置", id="btn-save-config", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#sub-table", DataTable)
        table.add_columns("#", "开始", "结束", "日文原文", "中文译文")
        self._refresh_banner()
        self._log("欢迎使用 MimiSub TUI！左侧选择视频或勾选 Mock 演示模式即可开始。")

    # ------------------------------------------------------------------
    # Actions & Keybindings
    # ------------------------------------------------------------------
    def action_switch_tab(self, tab_id: str) -> None:
        self.query_one("#main-tabs", TabbedContent).active = tab_id

    def action_preview_external(self) -> None:
        if not self.current_video:
            self.notify("请先完成或加载一个视频任务", severity="warning")
            return
        start_ms = 0
        if 0 <= self.selected_row_idx < len(self.segments):
            start_ms = self.segments[self.selected_row_idx].start_ms
        sub_file = (
            pick_primary_subtitle(self.current_subtitle_files)
            if self.current_subtitle_files
            else None
        )
        ok, msg = launch_external_player(self.current_video, sub_file, start_ms=start_ms)
        self.notify(msg, severity="information" if ok else "warning")

    def action_safe_quit(self) -> None:
        if self._dirty and not self._confirm_quit_pending:
            self._confirm_quit_pending = True
            self.notify(
                "存在未保存的字幕修改！按 s 保存字幕，或再次按 q 确认退出。",
                severity="warning",
            )
            return
        self.exit()

    def action_save_current_subs(self) -> None:
        if not self.segments:
            self.notify("当前没有可保存的字幕", severity="warning")
            return
        out_dir = self.current_output_dir or (
            self.current_video.parent if self.current_video else Path.cwd()
        )
        stem = self.current_video.stem if self.current_video else "edited"
        files = export_subtitles(self.segments, out_dir, stem=stem, style_cfg=self.config.subtitle)
        self.current_subtitle_files = files
        self._dirty = False
        self._confirm_quit_pending = False
        names = ", ".join(p.name for p in files.values())
        self.notify(f"已保存字幕: {names}", severity="information")
        self._log(f"[bold green]已导出编辑后的字幕：[/bold green]{names}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        self.query_one("#job-log", RichLog).write(msg)

    def _refresh_banner(self) -> None:
        asr_tag = "云端 API" if self.config.asr.mode == ExecutionMode.API else "本地 AI"
        llm_mode = self.config.translator.mode
        llm_tag = (
            "本机 CLI"
            if llm_mode == ExecutionMode.CLI
            else ("云端 API" if llm_mode == ExecutionMode.API else "本地 AI")
        )
        self.query_one("#engine-banner", Static).update(
            f"当前方案：ASR [{asr_tag} · {self.config.asr.active_model_name}]   |   "
            f"翻译 [{llm_tag} · {self.config.translator.model}]"
        )

    def _sync_config_to_settings_widgets(self) -> None:
        if self.config.asr.provider in ASR_PRESETS:
            self.query_one("#set-asr-provider", Select).value = self.config.asr.provider
        self.query_one("#set-asr-local-model", Input).value = self.config.asr.model
        self.query_one("#set-asr-api-url", Input).value = self.config.asr.api_base_url
        self.query_one("#set-asr-api-model", Input).value = self.config.asr.api_model
        self.query_one("#set-asr-api-key", Input).value = self.config.asr.api_key
        self.query_one("#set-asr-device", Select).value = self.config.asr.device.value

        if self.config.translator.provider in LLM_PRESETS:
            self.query_one("#set-llm-provider", Select).value = self.config.translator.provider
        self.query_one("#set-llm-url", Input).value = self.config.translator.base_url
        self.query_one("#set-llm-model", Input).value = self.config.translator.model
        self.query_one("#set-llm-key", Input).value = self.config.translator.api_key
        self.query_one("#set-llm-preset", Select).value = self.config.translator.prompt_preset.value
        self.query_one("#set-glossary-path", Input).value = (
            self.config.translator.glossary_path or ""
        )
        self.query_one("#chk-demucs", Checkbox).value = self.config.demucs.enabled
        self._refresh_banner()

    def _collect_config_from_widgets(self) -> AppConfig:
        cfg = self.config.model_copy(deep=True)
        cfg.demucs.enabled = self.query_one("#chk-demucs", Checkbox).value
        embed_val = self.query_one("#select-embed", Select).value
        if isinstance(embed_val, str):
            cfg.video.embed_mode = EmbedMode(embed_val)

        cfg.asr.model = self.query_one("#set-asr-local-model", Input).value.strip() or cfg.asr.model
        cfg.asr.api_base_url = self.query_one("#set-asr-api-url", Input).value.strip()
        cfg.asr.api_model = self.query_one("#set-asr-api-model", Input).value.strip()
        cfg.asr.api_key = self.query_one("#set-asr-api-key", Input).value.strip()
        dev_val = self.query_one("#set-asr-device", Select).value
        if isinstance(dev_val, str):
            cfg.asr.device = DeviceType(dev_val)

        cfg.translator.base_url = self.query_one("#set-llm-url", Input).value.strip()
        cfg.translator.model = self.query_one("#set-llm-model", Input).value.strip()
        cfg.translator.api_key = self.query_one("#set-llm-key", Input).value.strip()
        preset_val = self.query_one("#set-llm-preset", Select).value
        if isinstance(preset_val, str):
            cfg.translator.prompt_preset = PromptPreset(preset_val)
        glossary_val = self.query_one("#set-glossary-path", Input).value.strip()
        cfg.translator.glossary_path = glossary_val or None
        return cfg

    def apply_profile(self, profile: str) -> None:
        cfg = self._collect_config_from_widgets()
        if profile == "local":
            cfg.asr = apply_asr_preset(cfg.asr, "local_anime_whisper")
            cfg.translator = apply_llm_preset(cfg.translator, "ollama")
            label = "全本地 AI"
        elif profile == "api":
            cfg.demucs.enabled = False
            cfg.asr = apply_asr_preset(cfg.asr, "groq")
            cfg.translator = apply_llm_preset(cfg.translator, "deepseek")
            label = "全云端 API（免显卡）"
        else:
            cfg.asr = apply_asr_preset(cfg.asr, "local_anime_whisper")
            cfg.translator = apply_llm_preset(cfg.translator, "deepseek")
            label = "混搭模式（本地 ASR + 云端 LLM）"
        self.config = cfg
        self._sync_config_to_settings_widgets()
        self.notify(f"已切换至：{label}")
        self._log(f"[cyan]切换运行方案 -> {label}[/cyan]")

    # ------------------------------------------------------------------
    # Event Handlers
    # ------------------------------------------------------------------
    @on(DirectoryTree.FileSelected, "#file-tree")
    def _on_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        path = Path(event.path)
        if path.suffix.lower() in VIDEO_EXTS:
            self.query_one("#input-video-path", Input).value = str(path)
            self.current_video = path
            self._log(f"已选择视频：{path.name}")
        elif path.suffix.lower() in SUB_EXTS:
            try:
                segs = load_subtitle_segments(path)
                self.segments = segs
                self._populate_table()
                self.action_switch_tab("tab-editor")
                self.notify(f"已加载字幕文件 {path.name}（{len(segs)} 句）")
            except Exception as exc:
                self.notify(f"加载字幕失败: {exc}", severity="error")

    @on(Select.Changed, "#set-asr-provider")
    def _on_asr_preset_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, str) and event.value in ASR_PRESETS:
            self.config.asr = apply_asr_preset(self.config.asr, event.value)
            self.query_one("#set-asr-local-model", Input).value = self.config.asr.model
            self.query_one("#set-asr-api-url", Input).value = self.config.asr.api_base_url
            self.query_one("#set-asr-api-model", Input).value = self.config.asr.api_model
            self._refresh_banner()

    @on(Select.Changed, "#set-llm-provider")
    def _on_llm_preset_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, str) and event.value in LLM_PRESETS:
            self.config.translator = apply_llm_preset(self.config.translator, event.value)
            self.query_one("#set-llm-url", Input).value = self.config.translator.base_url
            self.query_one("#set-llm-model", Input).value = self.config.translator.model
            self.query_one("#set-llm-key", Input).value = self.config.translator.api_key
            self.query_one("#set-llm-preset", Select).value = (
                self.config.translator.prompt_preset.value
            )
            self._refresh_banner()

    @on(Button.Pressed)
    def _on_button(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-prof-local":
            self.apply_profile("local")
        elif bid == "btn-prof-api":
            self.apply_profile("api")
        elif bid == "btn-prof-hybrid":
            self.apply_profile("hybrid")
        elif bid == "btn-start":
            self._start_pipeline()
        elif bid == "btn-stop":
            self._cancel_event.set()
            self._log("[yellow]正在请求取消任务...[/yellow]")
        elif bid == "btn-goto-editor":
            self.action_switch_tab("tab-editor")
        elif bid == "btn-play-ext":
            self.action_preview_external()
        elif bid == "btn-save-subs":
            self.action_save_current_subs()
        elif bid == "btn-apply-row":
            self._apply_inline_edit()
        elif bid == "btn-run-qc":
            self._refresh_qc(notify=True)
        elif bid == "btn-fix-overlaps":
            self._fix_overlaps()
        elif bid == "btn-insert-row":
            self._insert_row()
        elif bid == "btn-split-row":
            self._split_row()
        elif bid == "btn-merge-row":
            self._merge_row()
        elif bid == "btn-del-row":
            self._delete_row()
        elif bid == "btn-shift-minus":
            self._shift_all(-200)
        elif bid == "btn-shift-plus":
            self._shift_all(200)
        elif bid == "btn-retrans-one":
            self._dispatch_retranslate_single()
        elif bid == "btn-retranslate":
            self._dispatch_retranslate_all()
        elif bid == "btn-embed-soft":
            self._dispatch_embed(EmbedMode.SOFT)
        elif bid == "btn-embed-hard":
            self._dispatch_embed(EmbedMode.HARD)
        elif bid == "btn-test-asr":
            self._dispatch_test_asr()
        elif bid == "btn-test-llm":
            self._dispatch_test_llm()
        elif bid == "btn-save-config":
            self.config = self._collect_config_from_widgets()
            save_config(self.config, self.config_path)
            self._refresh_banner()
            self.notify(f"配置已保存到 {self.config_path}")

    # ------------------------------------------------------------------
    # Background Workers
    # ------------------------------------------------------------------
    def _start_pipeline(self) -> None:
        if self._job_running:
            return
        raw_path = self.query_one("#input-video-path", Input).value.strip()
        if not raw_path:
            self.notify("请先选择或输入视频路径", severity="warning")
            return
        video_path = Path(raw_path).expanduser()
        if not video_path.exists():
            self.notify(f"视频文件不存在: {video_path}", severity="error")
            return

        out_text = self.query_one("#input-out-dir", Input).value.strip()
        out_dir = Path(out_text).expanduser() if out_text else video_path.parent

        self.config = self._collect_config_from_widgets()
        self.current_video = video_path
        self.current_output_dir = out_dir
        self._cancel_event.clear()
        self._job_running = True
        self.query_one("#btn-start", Button).disabled = True
        self.query_one("#btn-stop", Button).disabled = False
        self.query_one("#job-progress", ProgressBar).update(progress=0)

        force = self.query_one("#chk-force", Checkbox).value
        use_mock = self.query_one("#chk-mock", Checkbox).value
        self._pipeline_worker(video_path, out_dir, self.config, force, use_mock)

    @work(thread=True)
    def _pipeline_worker(
        self,
        video_path: Path,
        out_dir: Path,
        cfg: AppConfig,
        force: bool,
        use_mock: bool,
    ) -> None:
        pipeline = MimiSubPipeline(
            config=cfg,
            asr_backend=MockASR() if use_mock else None,
            translator_backend=MockTranslator() if use_mock else None,
        )

        def _on_progress(ev: ProgressEvent) -> None:
            self.call_from_thread(self._update_progress_ui, ev)

        try:
            result = pipeline.run(
                input_video=video_path,
                output_dir=out_dir,
                force=force,
                on_progress=_on_progress,
                cancel_check=self._cancel_event.is_set,
            )
            self.call_from_thread(self._on_pipeline_finished, result)
        except InterruptedError as exc:
            self.call_from_thread(self._on_pipeline_error, str(exc), True)
        except Exception as exc:
            self.call_from_thread(self._on_pipeline_error, str(exc), False)

    def _update_progress_ui(self, ev: ProgressEvent) -> None:
        pct = round(ev.progress * 100.0, 1)
        self.query_one("#job-progress", ProgressBar).update(progress=pct)
        self.query_one("#stage-strip", Static).update(
            f"[{ev.stage.value.upper()}] {pct:.0f}% · {ev.message}"
        )
        self._log(f"[blue][{ev.stage.value.upper()}][/blue] {ev.message}")

    def _on_pipeline_finished(self, result: PipelineResult) -> None:
        self._job_running = False
        self.query_one("#btn-start", Button).disabled = False
        self.query_one("#btn-stop", Button).disabled = True
        self.query_one("#btn-goto-editor", Button).disabled = False
        self.query_one("#job-progress", ProgressBar).update(progress=100)
        self.query_one("#stage-strip", Static).update(
            f"完成！共生成 {len(result.segments)} 条双语字幕（按 2 键进入终端实时预览）"
        )
        self.segments = result.segments
        self.current_subtitle_files = result.subtitle_files
        self._dirty = False
        self._confirm_quit_pending = False
        self._populate_table()
        self._log(
            f"[bold green]完成！[/bold green] 字幕已导出："
            f"{', '.join(p.name for p in result.subtitle_files.values())}"
        )
        self.notify("字幕制作完成！已载入预览精修台", severity="information")

    def _on_pipeline_error(self, message: str, cancelled: bool) -> None:
        self._job_running = False
        self.query_one("#btn-start", Button).disabled = False
        self.query_one("#btn-stop", Button).disabled = True
        tag = "已取消" if cancelled else "失败"
        self.query_one("#stage-strip", Static).update(f"{tag}：{message}")
        self._log(f"[bold red]{tag}：[/bold red]{message}")
        self.notify(f"{tag}: {message}", severity="warning" if cancelled else "error")

    # ------------------------------------------------------------------
    # Subtitle Table, Live Frame Preview & Inline Editing
    # ------------------------------------------------------------------
    def _populate_table(self) -> None:
        self._refresh_qc(notify=False)
        table = self.query_one("#sub-table", DataTable)
        table.clear()
        issue_indices = {i.segment_index for i in (self.qc_report.issues if self.qc_report else [])}
        for seg in self.segments:
            marker = f"!{seg.index}" if seg.index in issue_indices else str(seg.index)
            table.add_row(
                marker,
                format_timestamp_ms(seg.start_ms),
                format_timestamp_ms(seg.end_ms),
                seg.text_ja,
                seg.text_zh,
            )
        if self.segments:
            self._select_segment_index(0)

    def _refresh_qc(self, notify: bool = False) -> None:
        if not self.segments:
            self.qc_report = None
            self.query_one("#qc-banner", Static).update("体检状态：待载入字幕")
            return
        glossary = []
        if self.config.translator.glossary_path:
            try:
                glossary = load_glossary(self.config.translator.glossary_path)
            except Exception:
                glossary = []
        report = inspect_subtitles(self.segments, glossary=glossary, qc_config=self.config.qc)
        self.qc_report = report
        if report.error_count == 0 and report.warning_count == 0:
            banner = f"✓ 字幕体检通过（共 {report.total_segments} 句，无重叠/漏翻/过长）"
        else:
            banner = (
                f"⚠ 字幕体检：{report.error_count} 错误 / {report.warning_count} 警告"
                "（带 ! 的行有问题）"
            )
        self.query_one("#qc-banner", Static).update(banner)
        if notify:
            self.notify(banner)

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._confirm_quit_pending = False

    def _insert_row(self) -> None:
        after_idx = self.selected_row_idx + 1 if self.selected_row_idx >= 0 else None
        self.segments = insert_segment_after(self.segments, after_index=after_idx)
        self._mark_dirty()
        target = min(len(self.segments) - 1, (self.selected_row_idx + 1) if after_idx else 0)
        self._populate_table()
        if self.segments:
            self.query_one("#sub-table", DataTable).move_cursor(row=target)
            self._select_segment_index(target)
        self.notify("已插入新字幕行")

    def _delete_row(self) -> None:
        if not (0 <= self.selected_row_idx < len(self.segments)) or len(self.segments) <= 1:
            return
        idx = self.selected_row_idx
        self.segments = delete_segment(self.segments, idx + 1)
        self._mark_dirty()
        new_pos = min(idx, len(self.segments) - 1)
        self._populate_table()
        self.query_one("#sub-table", DataTable).move_cursor(row=new_pos)
        self._select_segment_index(new_pos)
        self.notify("已删除当前行")

    def _split_row(self) -> None:
        if not (0 <= self.selected_row_idx < len(self.segments)):
            return
        idx = self.selected_row_idx
        self.segments = split_segment(self.segments, idx + 1)
        self._mark_dirty()
        self._populate_table()
        self.query_one("#sub-table", DataTable).move_cursor(row=idx)
        self._select_segment_index(idx)
        self.notify(f"已将第 #{idx + 1} 句拆分为两句")

    def _merge_row(self) -> None:
        if not (0 <= self.selected_row_idx < len(self.segments) - 1):
            return
        idx = self.selected_row_idx
        self.segments = merge_with_next(self.segments, idx + 1)
        self._mark_dirty()
        self._populate_table()
        self.query_one("#sub-table", DataTable).move_cursor(row=idx)
        self._select_segment_index(idx)
        self.notify(f"已将第 #{idx + 1} 句与下一句合并")

    def _shift_all(self, offset_ms: int) -> None:
        if not self.segments:
            return
        idx = max(0, self.selected_row_idx)
        self.segments = shift_segments(self.segments, offset_ms=offset_ms)
        self._mark_dirty()
        self._populate_table()
        self.query_one("#sub-table", DataTable).move_cursor(row=min(idx, len(self.segments) - 1))
        self.notify(f"已将全部时间轴平移 {offset_ms:+d}ms")

    def _fix_overlaps(self) -> None:
        if not self.segments:
            return
        self.segments = auto_fix_overlaps(self.segments)
        self._mark_dirty()
        self._populate_table()
        self.notify("已自动修复重叠时间轴（按 s 保存）")

    def _dispatch_retranslate_single(self) -> None:
        if not (0 <= self.selected_row_idx < len(self.segments)):
            return
        target_index = self.selected_row_idx + 1
        cfg = self._collect_config_from_widgets()
        use_mock = self.query_one("#chk-mock", Checkbox).value
        segments_snap = [s.model_copy(deep=True) for s in self.segments]
        self._run_retranslate_single_worker(segments_snap, target_index, cfg, use_mock)

    @work(thread=True)
    def _run_retranslate_single_worker(
        self,
        segments_snap: list[SubtitleSegment],
        target_index: int,
        cfg: AppConfig,
        use_mock: bool,
    ) -> None:
        try:
            glossary = load_glossary(cfg.translator.glossary_path)
            translator = (
                MockTranslator() if use_mock else create_translator_backend(cfg.translator)
            )
            updated = retranslate_single_segment(
                segments_snap,
                target_index=target_index,
                translator=translator,
                glossary=glossary,
            )
            self.call_from_thread(self._on_single_retranslated, updated, target_index)
        except Exception as exc:
            self.call_from_thread(self.notify, f"单句重译失败: {exc}", severity="error")

    def _on_single_retranslated(
        self, segments: list[SubtitleSegment], target_index: int
    ) -> None:
        self.segments = segments
        self._mark_dirty()
        self._populate_table()
        pos = max(0, target_index - 1)
        self.query_one("#sub-table", DataTable).move_cursor(row=pos)
        self._select_segment_index(pos)
        self.notify(f"已完成第 #{target_index} 句重译（按 s 保存）")

    @on(DataTable.RowHighlighted, "#sub-table")
    def _on_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.cursor_row is not None and 0 <= event.cursor_row < len(self.segments):
            self._select_segment_index(event.cursor_row)

    def _select_segment_index(self, idx: int) -> None:
        if not self.is_running or not (0 <= idx < len(self.segments)):
            return
        self.selected_row_idx = idx
        seg = self.segments[idx]
        try:
            self.query_one("#edit-start", Input).value = format_timestamp_ms(seg.start_ms)
            self.query_one("#edit-end", Input).value = format_timestamp_ms(seg.end_ms)
            self.query_one("#edit-ja", Input).value = seg.text_ja
            self.query_one("#edit-zh", Input).value = seg.text_zh
        except Exception:
            return

        overlay = Text()
        ts_header = (
            f"#{seg.index}  {format_timestamp_ms(seg.start_ms)} "
            f"→ {format_timestamp_ms(seg.end_ms)}\n"
        )
        overlay.append(ts_header, style="dim cyan")
        overlay.append(f"{seg.text_ja}\n", style="rgb(200,210,230)")
        overlay.append(seg.text_zh or "（无译文）", style="bold white")
        if self.qc_report:
            row_issues = [i for i in self.qc_report.issues if i.segment_index == seg.index]
            for iss in row_issues:
                style = "bold red" if iss.severity == "error" else "yellow"
                overlay.append(f"\n⚠ {iss.message}", style=style)
        self.query_one("#subtitle-overlay-box", Static).update(overlay)

        if self.current_video and self.current_video.exists():
            self._render_frame_worker(
                self.current_video,
                seg.start_ms,
                self.config.video.ffmpeg_path,
            )

    def _update_frame_box(self, frame_text: Text) -> None:
        if not self.is_running:
            return
        try:
            self.query_one("#frame-box", Static).update(frame_text)
        except Exception:
            pass

    @work(thread=True, exclusive=True)
    def _render_frame_worker(
        self, video_path: Path, timestamp_ms: int, ffmpeg_path: str
    ) -> None:
        frame_text = render_frame_to_rich(
            video_path=video_path,
            timestamp_ms=timestamp_ms,
            width=52,
            height=26,
            ffmpeg_path=ffmpeg_path,
        )
        if not self.is_running:
            return
        try:
            self.call_from_thread(self._update_frame_box, frame_text)
        except RuntimeError:
            pass

    def _apply_inline_edit(self) -> None:
        if not (0 <= self.selected_row_idx < len(self.segments)):
            return
        try:
            start_ms = parse_timestamp_ms(self.query_one("#edit-start", Input).value)
            end_raw = parse_timestamp_ms(self.query_one("#edit-end", Input).value)
            end_ms = max(start_ms + 100, end_raw)
        except ValueError as exc:
            self.notify(str(exc), severity="error")
            return

        ja = self.query_one("#edit-ja", Input).value.strip()
        zh = self.query_one("#edit-zh", Input).value.strip()
        idx = self.selected_row_idx
        self.segments[idx] = SubtitleSegment(
            index=idx + 1,
            start_ms=start_ms,
            end_ms=end_ms,
            text_ja=ja,
            text_zh=zh,
        )
        self._mark_dirty()
        self._populate_table()
        self.query_one("#sub-table", DataTable).move_cursor(row=idx)
        self._select_segment_index(idx)
        self.notify(f"已更新第 #{idx + 1} 句（按 s 保存导出）")

    def _dispatch_retranslate_all(self) -> None:
        if not self.segments:
            return
        cfg = self._collect_config_from_widgets()
        use_mock = self.query_one("#chk-mock", Checkbox).value
        segments_snap = [s.model_copy(deep=True) for s in self.segments]
        self._run_retranslate_worker(segments_snap, cfg, use_mock)

    @work(thread=True)
    def _run_retranslate_worker(
        self,
        segments_snap: list[SubtitleSegment],
        cfg: AppConfig,
        use_mock: bool,
    ) -> None:
        try:
            glossary = load_glossary(cfg.translator.glossary_path)
            translator = (
                MockTranslator() if use_mock else create_translator_backend(cfg.translator)
            )
            inputs = [
                s.model_copy(update={"text_ja": s.text_ja or s.text_zh, "text_zh": ""})
                for s in segments_snap
            ]
            translated = translator.translate_segments(inputs, glossary=glossary)
            self.call_from_thread(self._on_retranslated, translated)
        except Exception as exc:
            self.call_from_thread(self.notify, f"重译失败: {exc}", severity="error")

    def _on_retranslated(self, segments: list[SubtitleSegment]) -> None:
        self.segments = segments
        self._mark_dirty()
        self._populate_table()
        self.notify("全部字幕重译完成！（按 s 保存文件）")

    def _dispatch_embed(self, mode: EmbedMode) -> None:
        if not self.current_video or not self.segments:
            self.notify("缺少源视频或字幕数据", severity="warning")
            return
        cfg = self._collect_config_from_widgets()
        cfg.video.embed_mode = mode
        out_dir = self.current_output_dir or self.current_video.parent
        segments_snap = [s.model_copy(deep=True) for s in self.segments]
        self._run_embed_worker(self.current_video, out_dir, segments_snap, cfg)

    @work(thread=True)
    def _run_embed_worker(
        self,
        video_path: Path,
        out_dir: Path,
        segments_snap: list[SubtitleSegment],
        cfg: AppConfig,
    ) -> None:
        files = export_subtitles(
            segments_snap, out_dir, stem=video_path.stem, style_cfg=cfg.subtitle
        )
        primary = pick_primary_subtitle(files)
        try:
            out_video = embed_subtitles(
                input_video=video_path,
                subtitle_file=primary,
                output_dir=out_dir,
                config=cfg.video,
            )
            self.call_from_thread(self.notify, f"视频合成完成：{out_video}")
        except Exception as exc:
            self.call_from_thread(self.notify, f"合成失败: {exc}", severity="error")

    def _dispatch_test_asr(self) -> None:
        cfg = self._collect_config_from_widgets()
        if cfg.asr.mode == ExecutionMode.LOCAL:
            self.notify(f"当前为本地 ASR：{cfg.asr.model}")
            return
        self._run_test_asr(cfg)

    @work(thread=True)
    def _run_test_asr(self, cfg: AppConfig) -> None:
        api_asr = OpenAIWhisperAPIASR(cfg.asr, ffmpeg_path=cfg.video.ffmpeg_path)
        ok, msg, _ = api_asr.test_connection()
        self.call_from_thread(self.notify, msg, severity="information" if ok else "error")

    def _dispatch_test_llm(self) -> None:
        cfg = self._collect_config_from_widgets()
        self._run_test_llm(cfg)

    @work(thread=True)
    def _run_test_llm(self, cfg: AppConfig) -> None:
        ok, msg, _ = create_translator_backend(cfg.translator).test_connection()
        self.call_from_thread(self.notify, msg, severity="information" if ok else "error")


def launch_tui(
    config_path: Path | None = None,
    start_dir: Path | None = None,
) -> None:
    """Launch the Textual TUI Studio."""
    cfg = load_config(config_path) if config_path else None
    app = MimiSubTUI(config=cfg, config_path=config_path, start_dir=start_dir)
    app.run()
