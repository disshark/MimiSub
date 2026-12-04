# Third-Party Licenses & Notices

MimiSub's own source code is licensed under the **MIT License** (see `LICENSE`).
The prebuilt portable packages and runtime environment interact with or bundle
the following third-party open-source components:

## Bundled External Binaries (Portable Releases Only)

### FFmpeg / FFprobe (GPLv3)
- **Website & Source Code**: https://ffmpeg.org/
- **License**: GNU General Public License v3.0 (GPLv3) — https://www.gnu.org/licenses/gpl-3.0.html
- **Notice**: Prebuilt portable packages include standalone `ffmpeg` and `ffprobe`
  executables in `bin/` (sourced from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds)
  for Windows/Linux and [ffmpeg.martin-riedl.de](https://ffmpeg.martin-riedl.de/) for macOS),
  compiled with GPL components such as `libx264` and `libass` for hard-subtitle rendering.
- MimiSub invokes `ffmpeg` / `ffprobe` strictly as separate external command-line
  subprocesses and does not link against FFmpeg libraries. Corresponding build
  scripts and source code for the bundled FFmpeg binaries are available at the
  upstream repositories linked above.

## Core Open-Source Dependencies

- **FastAPI** / **Uvicorn** / **Pydantic** / **HTTPX** — MIT / BSD Licenses
- **React** / **Tailwind CSS** / **Lucide Icons** / **Vite** — MIT / ISC Licenses
- **Textual** / **Rich** / **Typer** — MIT Licenses
- **pywebview** — BSD-3-Clause License
- **pysubs2** — MIT License
- **faster-whisper** / **CTranslate2** (optional local ASR) — MIT License
- **Demucs** (optional vocal separation) — MIT License
- **models.dev** (live open-source AI model catalog, https://models.dev/) — MIT License
