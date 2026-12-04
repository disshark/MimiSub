"""Cross-platform compatibility utilities for Windows, Linux, and macOS."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def is_windows() -> bool:
    return sys.platform == "win32"


def is_macos() -> bool:
    return sys.platform == "darwin"


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def is_apple_silicon() -> bool:
    return is_macos() and platform.machine().lower() in {"arm64", "aarch64"}


def platform_summary() -> str:
    """Return a concise human-readable OS + architecture description."""
    sys_name = platform.system()
    release = platform.release()
    arch = platform.machine()
    extra = " (Apple Silicon)" if is_apple_silicon() else ""
    return f"{sys_name} {release} / {arch}{extra}"


def configure_utf8_stdio() -> None:
    """Ensure UTF-8 stdout/stderr on Windows terminals & safe streams in --windowed GUI builds."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def configure_windows_dpi_awareness() -> None:
    """Enable Per-Monitor V2 DPI awareness on Windows BEFORE initializing WinForms / WebView2.

    Without early DPI awareness, Windows DWM bitmap-stretches the window on 125%-200%
    high-DPI displays, causing blurry UI text inside Edge WebView2.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        user32 = ctypes.windll.user32
        set_ctx = getattr(user32, "SetProcessDpiAwarenessContext", None)
        if set_ctx is not None:
            set_ctx.argtypes = [ctypes.c_void_p]
            set_ctx.restype = ctypes.c_bool
            if set_ctx(ctypes.c_void_p(-4)):
                return
    except Exception:
        pass
    try:
        import ctypes

        # PROCESS_PER_MONITOR_DPI_AWARE = 2 (Windows 8.1+)
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def default_cjk_fonts(platform_name: str | None = None) -> tuple[str, str]:
    """Return `(zh_font, jp_font)` defaults that exist out of the box on each OS."""
    plat = platform_name or sys.platform
    if plat == "win32":
        return ("Microsoft YaHei", "Yu Gothic UI")
    if plat == "darwin":
        return ("PingFang SC", "Hiragino Sans")
    return ("Noto Sans CJK SC", "Noto Sans CJK JP")


def _frozen_bundle_roots() -> list[Path]:
    """Return candidate portable bundle roots for frozen builds (incl. macOS `.app` bundles)."""
    if not getattr(sys, "frozen", False):
        return []
    exe_dir = Path(sys.executable).resolve().parent
    roots: list[Path] = []
    # Inside macOS `MimiSub.app/Contents/MacOS/MimiSub`, prefer the outer directory beside `.app`
    if (
        exe_dir.name == "MacOS"
        and exe_dir.parent.name == "Contents"
        and exe_dir.parent.parent.suffix == ".app"
    ):
        app_bundle = exe_dir.parent.parent
        roots.append(app_bundle.parent)
        roots.append(exe_dir)
        roots.append(exe_dir.parent / "Resources")
    else:
        roots.append(exe_dir)
    return roots


def _is_dir_writable(target_dir: Path) -> bool:
    """Verify write access so read-only dirs (Program Files / AppTranslocation) don't crash."""
    try:
        probe_dir = target_dir if target_dir.exists() else target_dir.parent
        if not probe_dir.exists():
            return False
        if not os.access(probe_dir, os.W_OK):
            return False
        probe_file = probe_dir / f".mimisub_write_probe_{os.getpid()}"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def is_portable_mode() -> bool:
    """Return True when running as a self-contained writable green portable package."""
    return get_portable_data_dir() is not None


def get_portable_data_dir() -> Path | None:
    """Return local `./data` directory when portable mode is active & writable, otherwise None."""
    env_dir = os.environ.get("MIMISUB_PORTABLE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    if getattr(sys, "frozen", False):
        for root in _frozen_bundle_roots():
            # Never store user data inside read-only macOS AppTranslocation or Program Files
            if "AppTranslocation" in str(root):
                continue
            if (root / "portable.flag").exists() or _is_dir_writable(root):
                if _is_dir_writable(root):
                    return root / "data"
        return None

    cwd = Path.cwd()
    if (cwd / "portable.flag").exists() and _is_dir_writable(cwd):
        return cwd / "data"
    return None


def get_user_config_dir(app_name: str = "mimisub", platform_name: str | None = None) -> Path:
    """Return the configuration directory (local `./data` in portable mode, else OS standard)."""
    if platform_name is None:
        portable_dir = get_portable_data_dir()
        if portable_dir is not None:
            return portable_dir

    plat = platform_name or sys.platform
    if plat == "win32":
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / app_name
        return Path.home() / "AppData" / "Roaming" / app_name
    if plat == "darwin":
        return Path.home() / "Library" / "Application Support" / app_name
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / app_name
    return Path.home() / ".config" / app_name


def resolve_ffmpeg_binary(configured: str = "ffmpeg") -> str:
    """Locate FFmpeg/FFprobe across bundled portable dirs, PATH, and common OS install locations.

    In frozen portable builds, prefers the bundled static `bin/ffmpeg` first so users always get
    full `libass` / `libx264` support even if an older FFmpeg exists on PATH.
    """
    exe_name = Path(configured).name if configured else "ffmpeg"
    if is_windows() and not exe_name.lower().endswith(".exe"):
        exe_name = f"{exe_name}.exe"

    # 0. Explicit existing file path always wins
    if configured:
        direct = Path(configured)
        if direct.is_file():
            return str(direct)

    # 1. In frozen portable builds, prefer our bundled static FFmpeg/FFprobe first
    if getattr(sys, "frozen", False) and configured in {"", "ffmpeg", "ffprobe", exe_name}:
        for root in _frozen_bundle_roots():
            for cand in (root / "bin" / exe_name, root / exe_name):
                if cand.is_file():
                    return str(cand)

    # 2. System PATH (with Homebrew ffmpeg-full preference on macOS)
    if configured:
        if is_macos() and configured in {"ffmpeg", "ffprobe"}:
            for full_cand in (
                Path("/opt/homebrew/opt/ffmpeg-full/bin") / configured,
                Path("/usr/local/opt/ffmpeg-full/bin") / configured,
            ):
                if full_cand.is_file():
                    return str(full_cand)
        found = shutil.which(configured)
        if found:
            return found

    candidates: list[Path] = [Path.cwd() / "bin" / exe_name]
    for root in _frozen_bundle_roots():
        candidates.extend([root / "bin" / exe_name, root / exe_name])

    # 3. Common platform install paths
    if is_macos():
        candidates.extend(
            [
                Path("/opt/homebrew/bin") / exe_name,
                Path("/usr/local/bin") / exe_name,
                Path("/opt/local/bin") / exe_name,
            ]
        )
    elif is_windows():
        local_app = os.environ.get("LOCALAPPDATA", "")
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        candidates.extend(
            [
                Path(r"C:\ffmpeg\bin") / exe_name,
                Path(prog_files) / "ffmpeg" / "bin" / exe_name,
                Path.home() / "scoop" / "shims" / exe_name,
            ]
        )
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe_name)
    else:
        candidates.extend([Path("/usr/bin") / exe_name, Path("/usr/local/bin") / exe_name])

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    return configured


def interruptible_sleep(
    seconds: float,
    cancel_check: Callable[[], bool] | None = None,
    step: float = 0.1,
) -> None:
    """Sleep up to `seconds` while waking up promptly if `cancel_check()` becomes True."""
    if cancel_check is None:
        time.sleep(max(0.0, seconds))
        return
    remaining = max(0.0, seconds)
    while remaining > 0:
        if cancel_check():
            raise InterruptedError("任务已被用户取消")
        chunk = min(step, remaining)
        time.sleep(chunk)
        remaining -= chunk


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except OSError:
            pass


def resolve_cli_binary(configured: str) -> str:
    """Locate an external CLI (`agy`/`codex`/`claude`) across PATH & common dirs."""
    raw = (configured or "").strip()
    if not raw:
        return ""
    direct = Path(raw).expanduser()
    if direct.is_file():
        return str(direct)
    found = shutil.which(raw)
    if found:
        return found

    exe_name = Path(raw).name
    names = [exe_name]
    if is_windows() and not exe_name.lower().endswith((".exe", ".cmd", ".bat")):
        names = [f"{exe_name}.exe", f"{exe_name}.cmd", f"{exe_name}.bat", exe_name]

    search_dirs: list[Path] = [
        Path.home() / ".local" / "bin",
        Path.home() / ".antigravity" / "bin",
        Path.home() / ".bun" / "bin",
        Path.home() / ".npm-global" / "bin",
        Path.home() / ".volta" / "bin",
    ]
    if is_macos():
        search_dirs.extend([Path("/opt/homebrew/bin"), Path("/usr/local/bin")])
    elif is_windows():
        appdata = os.environ.get("APPDATA", "")
        local_app = os.environ.get("LOCALAPPDATA", "")
        if appdata:
            search_dirs.append(Path(appdata) / "npm")
        if local_app:
            search_dirs.append(Path(local_app) / "Antigravity" / "bin")
            search_dirs.append(Path(local_app) / "Programs" / "Antigravity")
            search_dirs.append(Path(local_app) / "Programs" / "antigravity")
            search_dirs.append(Path(local_app) / "pnpm")
            search_dirs.append(Path(local_app) / "Programs")
    else:
        search_dirs.extend([Path("/usr/local/bin"), Path("/usr/bin")])

    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return str(cand)
    return raw


def run_subprocess(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_stdout_line: Callable[[str], None] | None = None,
    on_stderr_line: Callable[[str], None] | None = None,
    input_text: str | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess safely across Windows, Linux, and macOS.

    - Always decodes stdout/stderr as UTF-8 (`errors="replace"`) to prevent CP936/GBK crashes
      on Windows when FFmpeg/Demucs/CLIs log Japanese or Chinese text.
    - Suppresses console window popups on Windows GUI builds (`CREATE_NO_WINDOW`).
    - When `cancel_check` or `on_stdout_line` is provided, streams output via `Popen` so
      long-running processes can be terminated immediately on user cancel.
    - Optional `input_text` is written to stdin and closed cleanly.
    """
    common_kwargs: dict[str, Any] = {
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if cwd is not None:
        common_kwargs["cwd"] = str(cwd)
    if env is not None:
        common_kwargs["env"] = env
    if is_windows():
        common_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

    if cancel_check is None and on_stdout_line is None and on_stderr_line is None:
        kwargs = {**common_kwargs, "capture_output": True}
        if timeout is not None:
            kwargs["timeout"] = timeout
        if input_text is not None:
            kwargs["input"] = input_text
        return subprocess.run(cmd, **kwargs)

    if cancel_check and cancel_check():
        raise InterruptedError("任务已被用户取消")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **common_kwargs,
    )

    if input_text is not None and proc.stdin is not None:

        def _write_stdin() -> None:
            assert proc.stdin is not None
            try:
                proc.stdin.write(input_text)
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        threading.Thread(target=_write_stdin, daemon=True).start()

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    def _read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            stdout_chunks.append(line)
            if on_stdout_line is not None:
                try:
                    on_stdout_line(line.rstrip("\r\n"))
                except Exception:
                    pass
        proc.stdout.close()

    def _read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_chunks.append(line)
            if on_stderr_line is not None:
                try:
                    on_stderr_line(line.rstrip("\r\n"))
                except Exception:
                    pass
        proc.stderr.close()

    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err = threading.Thread(target=_read_stderr, daemon=True)
    t_out.start()
    t_err.start()

    deadline = (time.monotonic() + timeout) if timeout is not None else None
    try:
        while proc.poll() is None:
            if cancel_check and cancel_check():
                _terminate_process(proc)
                raise InterruptedError("任务已被用户取消")
            if deadline is not None and time.monotonic() > deadline:
                _terminate_process(proc)
                raise subprocess.TimeoutExpired(
                    cmd=cmd,
                    timeout=timeout or 0.0,
                    output="".join(stdout_chunks),
                    stderr="".join(stderr_chunks),
                )
            time.sleep(0.08)
    finally:
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    return subprocess.CompletedProcess(
        args=cmd,
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout="".join(stdout_chunks),
        stderr="".join(stderr_chunks),
    )
