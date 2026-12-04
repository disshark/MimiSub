"""Lightweight native desktop window host (pywebview) wrapping MimiSub.

Provides a 100% green/portable desktop experience across Windows, macOS, and Linux:
- Reuses OS native WebView (Edge WebView2 / WKWebView / WebKitGTK) — no bloated Electron runtime.
- Normal OS window controls: minimize, maximize, resize.
- Closing the window cleanly cancels active jobs, shuts down the local FastAPI server, and exits.
- Exposes native OS file & folder picker dialogs to the React UI via `window.pywebview.api`.
"""

from __future__ import annotations

import inspect
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from mimisub import __version__
from mimisub.platform_utils import configure_windows_dpi_awareness, get_user_config_dir
from mimisub.server.app import WEB_DIST_DIR, create_app


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral localhost port and return its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def pick_available_port(preferred: int = 8765, host: str = "127.0.0.1") -> int:
    """Return `preferred` port if free, otherwise allocate an available ephemeral port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, preferred))
            return preferred
        except OSError:
            return find_free_port(host)


class EmbeddedStudioServer:
    """Runs the FastAPI + React Studio backend in a daemon thread with graceful shutdown."""

    def __init__(
        self,
        config_path: Path | None = None,
        workspace_dir: Path | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
    ) -> None:
        self.host = host
        self.port = port or find_free_port(host)
        self.app = create_app(config_path=config_path, workspace_dir=workspace_dir)
        self._uv_config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
            # Critical for PyInstaller --windowed on Windows where sys.stdout/stderr may be None
            log_config=None,
        )
        self._server = uvicorn.Server(self._uv_config)
        # Never install POSIX/Win signal handlers from a background thread
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread: threading.Thread | None = None
        self._startup_error: BaseException | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, startup_timeout: float = 10.0) -> str:
        """Start the local server thread and wait until `/api/health` responds."""
        self._startup_error = None

        def _run_server() -> None:
            try:
                self._server.run()
            except BaseException as exc:
                self._startup_error = exc

        self._thread = threading.Thread(
            target=_run_server,
            name="mimisub-desktop-server",
            daemon=True,
        )
        self._thread.start()

        deadline = time.monotonic() + startup_timeout
        health_url = f"{self.url}/api/health"
        while time.monotonic() < deadline:
            if not self._thread.is_alive():
                if self._startup_error is not None:
                    raise RuntimeError(
                        f"本地后端服务启动失败: {self._startup_error}"
                    ) from self._startup_error
                raise RuntimeError("本地后端服务启动失败，线程提前退出")
            try:
                resp = httpx.get(health_url, timeout=0.4)
                if resp.status_code == 200:
                    return self.url
            except Exception:
                time.sleep(0.05)

        self.stop()
        raise TimeoutError(f"等待本地服务启动超时 ({health_url})")

    def stop(self, timeout: float = 3.0) -> None:
        """Cancel active jobs and shut down the embedded Uvicorn server cleanly."""
        job_manager = getattr(self.app.state, "job_manager", None)
        if job_manager is not None:
            job_manager.cancel_all()

        self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)


class DesktopBridge:
    """JS-to-Python bridge exposed on `window.pywebview.api` inside the desktop window."""

    def __init__(self) -> None:
        self._window: Any = None

    def bind_window(self, window: Any) -> None:
        self._window = window

    def is_desktop(self) -> bool:
        return True

    def _open_dialog_mode(self) -> Any:
        import webview

        fd = getattr(webview, "FileDialog", None)
        return fd.OPEN if fd is not None else webview.OPEN_DIALOG

    def _folder_dialog_mode(self) -> Any:
        import webview

        fd = getattr(webview, "FileDialog", None)
        return fd.FOLDER if fd is not None else webview.FOLDER_DIALOG

    def pick_video(self) -> str | None:
        """Open native OS file picker for anime videos and return the local absolute path."""
        if self._window is None:
            return None
        file_types = (
            "视频文件 (*.mp4;*.mkv;*.mov;*.avi;*.webm;*.flv;*.m4v;*.ts)",
            "所有文件 (*.*)",
        )
        selected = self._window.create_file_dialog(
            self._open_dialog_mode(),
            allow_multiple=False,
            file_types=file_types,
        )
        return str(selected[0]) if selected else None

    def pick_subtitle(self) -> str | None:
        """Open native OS file picker for `.ass` / `.srt` subtitle files."""
        if self._window is None:
            return None
        file_types = ("字幕文件 (*.ass;*.srt;*.ssa)", "所有文件 (*.*)")
        selected = self._window.create_file_dialog(
            self._open_dialog_mode(),
            allow_multiple=False,
            file_types=file_types,
        )
        return str(selected[0]) if selected else None

    def pick_directory(self) -> str | None:
        """Open native OS folder dialog for selecting an output directory."""
        if self._window is None:
            return None
        selected = self._window.create_file_dialog(self._folder_dialog_mode())
        return str(selected[0]) if selected else None

    def minimize(self) -> None:
        if self._window is not None:
            self._window.minimize()

    def close(self) -> None:
        if self._window is not None:
            self._window.destroy()


def _resolve_desktop_icon_path(
    platform_name: str | None = None,
    frozen: bool | None = None,
) -> str | None:
    """Locate a platform-compatible app icon for `pywebview.start(icon=...)`.

    - Windows WinForms `System.Drawing.Icon` ONLY accepts `.ico` (passing `.png` crashes!).
      When frozen as `MimiSub.exe`, pywebview automatically extracts the embedded `.ico`
      via `shell32.ExtractIconW(sys.executable, 0)`, so returning `None` is safest.
    - macOS Cocoa reads `.icns` from the `.app` bundle natively.
    - Linux GTK/Qt accepts `.png`.
    """
    plat = platform_name or sys.platform
    is_frozen = getattr(sys, "frozen", False) if frozen is None else frozen

    if plat == "darwin":
        return None

    here = Path(__file__).resolve()
    repo_root = here.parents[2] if len(here.parents) > 2 else None

    if plat == "win32":
        if is_frozen:
            return None
        if repo_root is not None:
            ico = repo_root / "assets" / "icon.ico"
            if ico.is_file():
                return str(ico)
        return None

    # Linux / other POSIX (GTK / Qt supports PNG)
    candidates = [WEB_DIST_DIR / "icon.png"]
    if repo_root is not None:
        candidates.append(repo_root / "assets" / "icon.png")
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _write_desktop_error_log(exc: BaseException) -> Path | None:
    import traceback

    try:
        log_dir = get_user_config_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "desktop_error.log"
        log_file.write_text(traceback.format_exc(), encoding="utf-8")
        return log_file
    except Exception:
        return None


def launch_desktop_app(
    config_path: Path | None = None,
    width: int = 1360,
    height: int = 860,
    fallback_browser: bool = False,
) -> None:
    """Launch MimiSub in a standalone native window that exits cleanly when closed."""
    configure_windows_dpi_awareness()
    try:
        import webview
    except ImportError as exc:
        if fallback_browser:
            from mimisub.server.app import launch_web_server

            launch_web_server(
                host="127.0.0.1",
                port=pick_available_port(8765),
                config_path=config_path,
                open_browser=True,
            )
            return
        raise RuntimeError(
            "未安装 pywebview 桌面窗口组件。请运行 `uv sync --extra desktop` 后重试，"
            "或使用 `mimisub web` 在浏览器打开。"
        ) from exc

    server = EmbeddedStudioServer(config_path=config_path)
    bridge = DesktopBridge()
    url = server.start()

    try:
        # Allow saving exported subtitles, videos, and glossaries inside the desktop window
        wv_settings = getattr(webview, "settings", None)
        if isinstance(wv_settings, dict) or (
            wv_settings is not None and "ALLOW_DOWNLOADS" in wv_settings
        ):
            wv_settings["ALLOW_DOWNLOADS"] = True

        window = webview.create_window(
            title=f"MimiSub v{__version__}",
            url=url,
            js_api=bridge,
            width=width,
            height=height,
            min_size=(960, 640),
            resizable=True,
            minimized=False,
            background_color="#131022",
            confirm_close=False,
            text_select=True,
        )
        bridge.bind_window(window)

        def _on_closed() -> None:
            server.stop()

        window.events.closed += _on_closed
        start_params = inspect.signature(webview.start).parameters
        start_kwargs: dict[str, Any] = {"debug": False}

        icon_path = _resolve_desktop_icon_path()
        if icon_path and "icon" in start_params:
            start_kwargs["icon"] = icon_path

        # Keep WebView2 / WKWebView storage inside portable `./data/webview_data`
        # so UI language & theme choices persist across restarts without polluting AppData.
        if "private_mode" in start_params and "storage_path" in start_params:
            try:
                storage_dir = get_user_config_dir() / "webview_data"
                storage_dir.mkdir(parents=True, exist_ok=True)
                start_kwargs["private_mode"] = False
                start_kwargs["storage_path"] = str(storage_dir)
            except OSError:
                pass

        webview.start(**start_kwargs)
    except Exception as exc:
        # On Linux portable builds without system PyGObject/Qt WebView bindings,
        # browser fallback is expected — avoid writing scary crash logs in that case.
        is_expected_linux_fallback = (
            sys.platform.startswith("linux")
            and fallback_browser
            and "QT or GTK" in str(exc)
        )
        if not is_expected_linux_fallback:
            _write_desktop_error_log(exc)
        server.stop()
        if fallback_browser:
            from mimisub.server.app import launch_web_server

            launch_web_server(
                host="127.0.0.1",
                port=pick_available_port(8765),
                config_path=config_path,
                open_browser=True,
            )
            return
        raise
    finally:
        # Guarantee zero lingering server threads when the window closes
        server.stop()
