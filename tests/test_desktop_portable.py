"""Tests for green portable data isolation, embedded desktop server lifecycle, and JS bridge."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from mimisub.desktop import (
    DesktopBridge,
    EmbeddedStudioServer,
    _resolve_desktop_icon_path,
    find_free_port,
    pick_available_port,
)
from mimisub.platform_utils import (
    configure_utf8_stdio,
    get_portable_data_dir,
    get_user_config_dir,
    is_portable_mode,
    resolve_ffmpeg_binary,
)


def test_portable_mode_keeps_all_data_in_local_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Explicit env override
    portable_dir = tmp_path / "usb_data"
    monkeypatch.setenv("MIMISUB_PORTABLE_DIR", str(portable_dir))
    assert is_portable_mode() is True
    assert get_user_config_dir() == portable_dir.resolve()

    # 2. portable.flag in current working directory
    monkeypatch.delenv("MIMISUB_PORTABLE_DIR")
    monkeypatch.chdir(tmp_path)
    assert is_portable_mode() is False
    (tmp_path / "portable.flag").write_text("portable", encoding="utf-8")
    assert is_portable_mode() is True
    assert get_user_config_dir().resolve() == (tmp_path / "data").resolve()


def test_embedded_desktop_server_starts_serves_ui_and_exits_cleanly(tmp_path: Path) -> None:
    port = find_free_port()
    server = EmbeddedStudioServer(
        config_path=tmp_path / "data" / "config.yaml",
        workspace_dir=tmp_path / "data" / "workspace",
        port=port,
    )
    url = server.start(startup_timeout=8.0)
    try:
        health = httpx.get(f"{url}/api/health", timeout=2.0)
        assert health.status_code == 200
        assert health.json()["ffmpeg_ok"] is True

        # Built React Studio UI should be served right at `/`
        root = httpx.get(url, timeout=2.0)
        assert root.status_code == 200
        assert "MimiSub" in root.text
    finally:
        # Simulate closing desktop window -> server must exit cleanly without hanging
        server.stop(timeout=3.0)

    assert server._thread is not None
    assert not server._thread.is_alive()


def test_desktop_bridge_delegates_window_controls_and_dialogs() -> None:
    class FakeWindow:
        def __init__(self) -> None:
            self.minimized = False
            self.destroyed = False

        def minimize(self) -> None:
            self.minimized = True

        def destroy(self) -> None:
            self.destroyed = True

    bridge = DesktopBridge()
    win = FakeWindow()
    bridge.bind_window(win)

    assert bridge.is_desktop() is True
    bridge.minimize()
    assert win.minimized is True
    bridge.close()
    assert win.destroyed is True


def test_windowed_mode_null_stdio_and_platform_icon_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression guard for Windows PyInstaller --windowed builds.

    1. In --windowed mode on Windows, sys.stdout/sys.stderr are None; configure_utf8_stdio()
       and EmbeddedStudioServer (uvicorn) must start cleanly without AttributeError('isatty').
    2. On Windows, pywebview WinForms Icon() crashes if passed a .png; frozen Windows builds
       must return None (letting pywebview extract the embedded .ico from MimiSub.exe).
    """
    import sys

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    configure_utf8_stdio()
    assert sys.stdout is not None
    assert sys.stderr is not None

    # Even if stdout/stderr are reset to None directly before EmbeddedStudioServer
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    server = EmbeddedStudioServer(
        config_path=tmp_path / "data" / "config.yaml",
        workspace_dir=tmp_path / "data" / "workspace",
        port=find_free_port(),
    )
    url = server.start(startup_timeout=8.0)
    try:
        assert httpx.get(f"{url}/api/health", timeout=2.0).status_code == 200
        assert httpx.get(f"{url}/favicon.svg", timeout=2.0).status_code == 200
        assert httpx.get(f"{url}/icon.png", timeout=2.0).status_code == 200
    finally:
        server.stop(timeout=3.0)

    # Icon resolution must NEVER return a .png on Windows or macOS
    assert _resolve_desktop_icon_path("win32", frozen=True) is None
    win_src_icon = _resolve_desktop_icon_path("win32", frozen=False)
    assert win_src_icon is None or win_src_icon.endswith(".ico")
    assert _resolve_desktop_icon_path("darwin", frozen=True) is None
    linux_icon = _resolve_desktop_icon_path("linux", frozen=True)
    assert linux_icon is not None and linux_icon.endswith(".png")


def test_macos_launchservices_psn_args_stripped_and_app_bundle_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify macOS `-psn_*` args launch GUI instead of failing Typer, and `.app` paths work."""
    import sys

    from mimisub import launcher

    launched: list[bool] = []
    monkeypatch.setattr(
        "mimisub.desktop.launch_desktop_app",
        lambda fallback_browser=False: launched.append(fallback_browser),
    )
    launcher.main(argv=["-psn_0_987654"])
    assert launched == [True]

    # Simulate frozen macOS `.app` layout: <tmp>/MimiSub/MimiSub.app/Contents/MacOS/MimiSub
    outer = tmp_path / "MimiSub"
    macos_dir = outer / "MimiSub.app" / "Contents" / "MacOS"
    macos_dir.mkdir(parents=True)
    fake_exe = macos_dir / "MimiSub"
    fake_exe.write_text("", encoding="utf-8")
    (outer / "portable.flag").write_text("portable", encoding="utf-8")
    ff_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    bundled_ff = macos_dir / "bin" / ff_name
    bundled_ff.parent.mkdir(parents=True)
    bundled_ff.write_text("", encoding="utf-8")

    monkeypatch.delenv("MIMISUB_PORTABLE_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    portable_dir = get_portable_data_dir()
    assert portable_dir is not None
    assert portable_dir.resolve() == (outer / "data").resolve()
    assert Path(resolve_ffmpeg_binary("ffmpeg")).resolve() == bundled_ff.resolve()


def test_readonly_portable_dir_falls_back_cleanly_and_port_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read-only install dir (Program Files / AppTranslocation) must NOT crash portable mode."""
    import socket
    import sys

    monkeypatch.delenv("MIMISUB_PORTABLE_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "MimiSub"))
    (tmp_path / "portable.flag").write_text("portable", encoding="utf-8")
    monkeypatch.setattr("mimisub.platform_utils._is_dir_writable", lambda _p: False)

    assert get_portable_data_dir() is None
    assert is_portable_mode() is False

    # If preferred web fallback port is occupied, pick_available_port allocates another free port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy_port = int(busy.getsockname()[1])
        busy.listen(1)
        alt_port = pick_available_port(preferred=busy_port)
        assert alt_port != busy_port
        assert alt_port > 0
