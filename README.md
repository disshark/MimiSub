<p align="center">
  <img src="./assets/icon.svg" width="96" height="96" alt="MimiSub" />
</p>

<h1 align="center">MimiSub</h1>

<p align="center">
  <strong>English</strong> | <a href="./README.zh-CN.md">简体中文</a>
</p>

Cross-platform (**Windows / macOS / Linux**) AI subtitle studio for anime and video — end-to-end speech transcription, multilingual translation, timeline editing, QC, and video muxing.

---

## Core Features

- **Speech-to-Text Timing (ASR)**: Local `faster-whisper` (`anime-whisper`, `kotoba-whisper`, `large-v3-turbo`), Apple Silicon `mlx-whisper`, or Cloud Whisper APIs (Groq, OpenAI, SiliconFlow) with multi-audio track auto-selection, silence-aware chunking, and optional **Demucs** vocal separation.
- **Context-Aware Multilingual Translation**: Sliding-window context & lookahead translation between any languages supported by your LLM, with proper-noun glossary management, AI glossary extraction, and live official model discovery.
- **Subtitle Editor & Automated QC**: Built-in video player with real-time bilingual overlay, inline editing, split/merge/shift, single-line AI retranslation, overlap/CPS/glossary quality checks, and resumable per-stage caching.
- **Export & Video Muxing**: Export `.ass` / `.srt` (bilingual or single-language), lossless **MKV soft-sub muxing**, or universally compatible 8-bit `yuv420p` **MP4 hard-sub burn-in**.
- **Desktop, Web, TUI & CLI**: Zero-install portable desktop app (`MimiSub.exe` with bundled FFmpeg), browser Web UI, Textual terminal TUI (for SSH GPU servers), and batch CLI for full-season folders.

---

## Supported AI Modes

| Mode | ASR | LLM Translation | Best For |
| :--- | :--- | :--- | :--- |
| **Local AI CLI** | Groq API or Local Whisper | Official `agy` / `codex` / `claude` CLI | Reusing existing subscriptions / free tiers without separate LLM API keys |
| **Cloud API** | Groq / OpenAI / SiliconFlow | Gemini / OpenAI / DeepSeek / Qwen / OpenRouter | Laptops without GPUs, fast turnaround |
| **Fully Local** | `anime-whisper` / `kotoba-whisper` / `mlx-whisper` | `Ollama` / `SakuraLLM` / `LM Studio` | Offline & zero cost (8GB+ NVIDIA GPU or Apple Silicon) |
| **Hybrid** | Local `anime-whisper` | Cloud API or Local CLI | High timing accuracy + top-tier translation |

---

## Quick Start

### 1. Portable Release (Zero-Install)

Download from **[Releases](../../releases)** (FFmpeg bundled — no Python or Node.js required):
- **Windows**: Extract `MimiSub-portable-windows-*.zip` and run `MimiSub.exe`.
- **macOS / Linux**: Extract and run `./start-desktop.sh` or `./start-web.sh`.

### 2. Run from Source

Requires **Python 3.11+** and **FFmpeg** (`winget install Gyan.FFmpeg` / `brew install ffmpeg-full` / `sudo apt install ffmpeg`):

```bash
# Core install (CLI + TUI + Web + Cloud API / Local CLI)
uv sync --python 3.11

# Optional extras
uv sync --python 3.11 --extra desktop   # Native desktop window (pywebview)
uv sync --python 3.11 --extra all       # Desktop + local faster-whisper + Demucs
uv sync --python 3.11 --extra mlx       # Apple Silicon MLX Whisper

# Launch
uv run mimisub app     # Desktop window
uv run mimisub web     # Web UI (http://127.0.0.1:8765)
uv run mimisub tui     # Terminal TUI
```

### 3. Batch CLI

```bash
# Transcribe & translate a video or season folder
uv run mimisub run ./ep01.mkv --asr-provider groq --llm-provider antigravity_cli --source-lang ja --target-lang en --embed soft
uv run mimisub run ./season1/ --asr-provider local_anime_whisper --llm-provider deepseek --demucs

# Translate existing subtitles / run QC / shift timing
uv run mimisub translate-sub ./ep01.srt --llm-provider antigravity_cli --target-lang zh-CN
uv run mimisub qc ./ep01.bilingual.ass --fix-overlaps
uv run mimisub shift ./ep01.bilingual.ass -300
```

---

## License & Disclaimer

- Source code is licensed under **[MIT](./LICENSE)**. Prebuilt portable packages bundle standalone `ffmpeg`/`ffprobe` binaries under **GPLv3** — see [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md).
- MimiSub is a neutral subtitle tool and does not host or distribute any media. Use only with content you are authorized to process and comply with third-party AI provider Terms of Service.
