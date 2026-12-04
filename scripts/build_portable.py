"""Build a 100% green, zero-install standalone desktop package (Windows / macOS / Linux).

Features of the resulting green package:
- Windowed native desktop app (`pywebview`) — NO black console window on Windows/macOS!
- Minimizes normally to taskbar/Dock; closing the window cleanly shuts down the backend & exits.
- Self-contained `./data/` directory (`portable.flag`) — writes ZERO files to AppData/Registry.
- Bundles pre-built React Studio UI (`web_dist/`), sample configs, and static `ffmpeg`/`ffprobe`.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_DIST = ROOT / "src" / "mimisub" / "web_dist"
LAUNCHER = ROOT / "src" / "mimisub" / "launcher.py"


def _add_data_arg(src: Path, dst: str) -> str:
    sep = ";" if sys.platform == "win32" else ":"
    return f"{src}{sep}{dst}"


def _warn_if_dynamic_ffmpeg(binary: Path) -> None:
    """Warn if bundled ffmpeg/ffprobe links non-system shared libs that break portability."""
    try:
        if sys.platform.startswith("linux") and shutil.which("ldd"):
            proc = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
            if "libavcodec" in proc.stdout or "libavformat" in proc.stdout:
                print(
                    f"[WARNING] {binary.name} is dynamically linked against system libav*! "
                    "Use `--ffmpeg-dir` with a static build (e.g. BtbN static) for true "
                    "zero-install portability across Linux machines."
                )
        elif sys.platform == "darwin" and shutil.which("otool"):
            proc = subprocess.run(
                ["otool", "-L", str(binary)], capture_output=True, text=True, check=False
            )
            if "/opt/homebrew/" in proc.stdout or "/usr/local/opt/" in proc.stdout:
                print(
                    f"[WARNING] {binary.name} depends on Homebrew .dylibs! "
                    "Use `--ffmpeg-dir` with a static macOS build for true portability."
                )
    except OSError:
        pass


def _copy_ffmpeg_into_bundle(bundle_dir: Path, ffmpeg_dir: Path | None = None) -> list[str]:
    bin_dir = bundle_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    suffix = ".exe" if sys.platform == "win32" else ""
    for tool in ("ffmpeg", "ffprobe"):
        src: Path | None = None
        if ffmpeg_dir is not None:
            candidate = ffmpeg_dir / f"{tool}{suffix}"
            if candidate.is_file():
                src = candidate.resolve()
        if src is None:
            found = shutil.which(tool)
            if found:
                src = Path(found).resolve()
        if src is None:
            continue
        _warn_if_dynamic_ffmpeg(src)
        dst = bin_dir / f"{tool}{suffix}"
        shutil.copy2(src, dst)
        if sys.platform != "win32":
            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        copied.append(dst.name)
    return copied


def _write_portable_markers_and_scripts(bundle_dir: Path) -> None:
    # Presence of `portable.flag` keeps config, glossary, uploads, and outputs inside `./data/`
    (bundle_dir / "portable.flag").write_text(
        "Portable mode enabled: all config and workspace data is stored in ./data/\n",
        encoding="utf-8",
    )
    (bundle_dir / "data").mkdir(parents=True, exist_ok=True)

    if sys.platform == "win32":
        (bundle_dir / "start-web.bat").write_text(
            '@echo off\r\nchcp 65001 >nul\r\n"%~dp0MimiSub.exe" web\r\n',
            encoding="utf-8",
        )
    elif sys.platform == "darwin":
        app_bin = '"$DIR/MimiSub.app/Contents/MacOS/MimiSub"'
        for script_name, subcmd in (
            ("start-web.sh", "web"),
            ("start-tui.sh", "tui"),
        ):
            script = bundle_dir / script_name
            script.write_text(
                f'#!/usr/bin/env bash\nDIR="$(cd "$(dirname "$0")" && pwd)"\n'
                f'exec {app_bin} {subcmd} "$@"\n',
                encoding="utf-8",
            )
            script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    else:
        for script_name, subcmd in (
            ("start-desktop.sh", ""),
            ("start-web.sh", "web"),
            ("start-tui.sh", "tui"),
        ):
            script = bundle_dir / script_name
            cmd_line = (
                'exec "$DIR/MimiSub" "$@"\n'
                if not subcmd
                else f'exec "$DIR/MimiSub" {subcmd} "$@"\n'
            )
            script.write_text(
                f'#!/usr/bin/env bash\nDIR="$(cd "$(dirname "$0")" && pwd)"\n{cmd_line}',
                encoding="utf-8",
            )
            script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 100% green portable desktop MimiSub bundle."
    )
    parser.add_argument(
        "--console",
        action="store_true",
        help="Keep console window attached (useful for CLI/TUI debugging on Windows).",
    )
    parser.add_argument(
        "--ffmpeg-dir",
        type=Path,
        default=None,
        help="Directory containing static ffmpeg/ffprobe binaries to bundle into bin/.",
    )
    parser.add_argument(
        "--skip-ffmpeg",
        action="store_true",
        help="Do not copy ffmpeg/ffprobe into bundle bin/.",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip creating final .zip / .tar.gz archive.",
    )
    args = parser.parse_args()

    if not (WEB_DIST / "index.html").exists():
        raise SystemExit(
            f"未找到前端构建产物: {WEB_DIST / 'index.html'}\n"
            "请先执行 `cd frontend && bun install && bun run build`。"
        )

    icon_file = (
        ROOT / "assets" / "icon.ico"
        if sys.platform == "win32"
        else ROOT / "assets" / "icon.icns"
        if sys.platform == "darwin"
        else None
    )

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--console" if args.console else "--windowed",
        "--name",
        "MimiSub",
        *(["--icon", str(icon_file)] if icon_file and icon_file.is_file() else []),
        "--paths",
        str(ROOT / "src"),
        "--add-data",
        _add_data_arg(WEB_DIST, "mimisub/web_dist"),
        "--add-data",
        _add_data_arg(ROOT / "configs", "configs"),
        "--collect-submodules",
        "mimisub",
        "--collect-submodules",
        "uvicorn",
        "--collect-submodules",
        "textual",
        "--collect-data",
        "textual",
        "--collect-submodules",
        "webview",
        "--collect-data",
        "webview",
        "--collect-binaries",
        "webview",
        *(
            ["--hidden-import", "clr", "--collect-all", "clr_loader", "--collect-all", "pythonnet"]
            if sys.platform == "win32"
            else [
                "--hidden-import",
                "objc",
                "--hidden-import",
                "Foundation",
                "--hidden-import",
                "AppKit",
                "--hidden-import",
                "Cocoa",
                "--hidden-import",
                "WebKit",
                "--hidden-import",
                "Quartz",
                "--hidden-import",
                "Security",
                "--hidden-import",
                "UniformTypeIdentifiers",
                "--hidden-import",
                "PyObjCTools",
                "--hidden-import",
                "PyObjCTools.AppHelper",
                "--collect-submodules",
                "objc",
                "--collect-submodules",
                "WebKit",
            ]
            if sys.platform == "darwin"
            else []
        ),
        str(LAUNCHER),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))

    # On macOS `--windowed`, PyInstaller emits a proper `dist/MimiSub.app` bundle.
    # Package `MimiSub.app` inside a clean portable `dist/MimiSub/` folder with static FFmpeg
    # embedded directly inside `MimiSub.app/Contents/MacOS/bin/` so it also works standalone
    # even if dragged into `/Applications`.
    if sys.platform == "darwin" and not args.console and (ROOT / "dist" / "MimiSub.app").is_dir():
        raw_dir = ROOT / "dist" / "MimiSub"
        app_bundle = ROOT / "dist" / "MimiSub.app"
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        target_app = raw_dir / "MimiSub.app"
        shutil.move(str(app_bundle), str(target_app))
        bundle_dir = raw_dir
        if not args.skip_ffmpeg:
            copied = _copy_ffmpeg_into_bundle(
                target_app / "Contents" / "MacOS", ffmpeg_dir=args.ffmpeg_dir
            )
            print("Bundled FFmpeg tools into MimiSub.app:", copied or "None found")
    else:
        bundle_dir = ROOT / "dist" / "MimiSub"
        if not args.skip_ffmpeg:
            copied = _copy_ffmpeg_into_bundle(bundle_dir, ffmpeg_dir=args.ffmpeg_dir)
            print("Bundled FFmpeg tools:", copied or "None found")

    _write_portable_markers_and_scripts(bundle_dir)
    for doc_name in ("README.md", "README.zh-CN.md", "LICENSE", "THIRD_PARTY_LICENSES.md"):
        doc_src = ROOT / doc_name
        if doc_src.exists():
            shutil.copy2(doc_src, bundle_dir / doc_name)

    if not args.no_archive:
        os_tag = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
        arch_tag = platform.machine().lower()
        archive_base = ROOT / "dist" / f"MimiSub-portable-{os_tag}-{arch_tag}"
        if sys.platform == "darwin" and shutil.which("ditto"):
            # Preserve macOS `.app` symlinks, execute bits, and bundle metadata
            archive_path = f"{archive_base}.zip"
            subprocess.run(
                [
                    "ditto",
                    "-c",
                    "-k",
                    "--sequesterRsrc",
                    "--keepParent",
                    str(bundle_dir),
                    archive_path,
                ],
                check=True,
            )
        else:
            fmt = "gztar" if os_tag == "linux" else "zip"
            archive_path = shutil.make_archive(
                str(archive_base),
                fmt,
                root_dir=str(ROOT / "dist"),
                base_dir="MimiSub",
            )
        print(f"\nGreen portable package ready: {archive_path}")
    else:
        print(f"\nGreen portable directory ready: {bundle_dir}")


if __name__ == "__main__":
    main()
