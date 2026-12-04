<p align="center">
  <img src="./assets/icon.svg" width="96" height="96" alt="MimiSub" />
</p>

<h1 align="center">MimiSub</h1>

<p align="center">
  <a href="./README.md">English</a> | <strong>简体中文</strong>
</p>

跨平台（**Windows / macOS / Linux**）动漫与视频 AI 字幕工坊 —— 一站式完成语音打轴、多语种翻译、字幕精修、质检与视频封装/压制。

---

## 核心功能

- **语音识别打轴（ASR）**：支持本地 `faster-whisper`（`anime-whisper`、`kotoba-whisper`、`large-v3-turbo`）、Apple Silicon `mlx-whisper` 以及云端 Whisper API（Groq、OpenAI、硅基流动），内置多音轨自动匹配、静音分片与可选 **Demucs** 人声分离。
- **上下文多语种翻译（LLM）**：前后文滑动窗口翻译，支持任意语言互译、专有名词术语表管理、AI 自动提取术语，以及实时官方模型拉取。
- **可视化字幕精修与质检（QC）**：内嵌视频播放器与双语叠层预览，支持行内编辑、拆分/合并/时间平移、单句上下文 AI 重译、时间轴重叠/CPS/术语一致性体检及分阶段断点缓存。
- **字幕导出与视频合成**：支持导出双语/单语 `.ass` 与 `.srt`，一键无损封装 **MKV 软字幕** 或压制全设备兼容的 8-bit `yuv420p` **MP4 硬字幕**。
- **四端合一**：绿色免安装桌面便携包（`MimiSub.exe`，内置 FFmpeg）、Web 工作台、Textual 终端 TUI（适合 SSH 显卡机）以及支持整季目录批处理的 CLI。

---

## 运行模式

| 模式 | 语音识别 (ASR) | 字幕翻译 (LLM) | 适用场景 |
| :--- | :--- | :--- | :--- |
| **本机 CLI** | Groq API 或本地 Whisper | 本机官方 `agy` / `codex` / `claude` CLI | 复用已有订阅或免费额度，无需另买 LLM API Key |
| **云端 API** | Groq / OpenAI / 硅基流动 | Gemini / OpenAI / DeepSeek / 通义千问 / OpenRouter | 无独立显卡的轻薄本，极速出片 |
| **全本地 AI** | `anime-whisper` / `kotoba-whisper` / `mlx-whisper` | `Ollama` / `SakuraLLM` / `LM Studio` | 8GB+ 显卡或 Apple Silicon Mac，全离线零费用 |
| **混搭模式** | 本地 `anime-whisper` | 云端 API 或本机 CLI | 兼顾动漫听写精度与顶级译文质量 |

---

## 快速开始

### 1. 绿色便携包（免安装）

前往 **[Releases](../../releases)** 下载（已内置 FFmpeg，无需安装 Python / Node.js）：
- **Windows**：解压 `MimiSub-portable-windows-*.zip`，双击 `MimiSub.exe`。
- **macOS / Linux**：解压后运行 `./start-desktop.sh` 或 `./start-web.sh`。

### 2. 源码运行

需要 **Python 3.11+** 与 **FFmpeg**（`winget install Gyan.FFmpeg` / `brew install ffmpeg-full` / `sudo apt install ffmpeg`）：

```bash
# 基础安装（CLI + TUI + Web + 云端 API / 本机 CLI）
uv sync --python 3.11

# 可选扩展
uv sync --python 3.11 --extra desktop   # 独立桌面窗口 (pywebview)
uv sync --python 3.11 --extra all       # 桌面窗口 + 本地 faster-whisper + Demucs
uv sync --python 3.11 --extra mlx       # Apple Silicon MLX Whisper

# 启动
uv run mimisub app     # 桌面窗口
uv run mimisub web     # Web 工作台 (http://127.0.0.1:8765)
uv run mimisub tui     # 终端 TUI
```

### 3. 命令行批处理（CLI）

```bash
# 单集或整季目录处理
uv run mimisub run ./ep01.mkv --asr-provider groq --llm-provider antigravity_cli --source-lang ja --target-lang zh-CN --embed soft
uv run mimisub run ./season1/ --asr-provider local_anime_whisper --llm-provider deepseek --demucs

# 翻译已有字幕 / 字幕体检 / 时间轴平移
uv run mimisub translate-sub ./ep01.srt --llm-provider antigravity_cli --target-lang en
uv run mimisub qc ./ep01.bilingual.ass --fix-overlaps
uv run mimisub shift ./ep01.bilingual.ass -300
```

---

## 协议与免责声明

- 本项目源码采用 **[MIT](./LICENSE)** 协议开源；预编译便携包内附带的独立 `ffmpeg`/`ffprobe` 二进制遵循 **GPLv3**，详见 [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md)。
- MimiSub 为中立的开源字幕处理工具，不托管也不分发任何影视资源；请仅用于拥有合法授权的内容，并遵守第三方 AI 服务商的使用条款。
