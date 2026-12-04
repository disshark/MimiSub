"""Standalone entry point for zero-install green portable builds (Windows / macOS / Linux).

- Double-clicking the app with no CLI arguments opens a native desktop window (`pywebview`):
  supports minimize/maximize, and closing the window cleanly shuts down the backend & exits!
- Passing any CLI subcommand (`tui`, `web`, `run`, `qc`, `shift`, `doctor`, ...) runs the CLI.
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

from mimisub.platform_utils import (
    configure_utf8_stdio,
    configure_windows_dpi_awareness,
    get_user_config_dir,
)


def _report_fatal_gui_error(exc: BaseException) -> None:
    """Persist crash traceback to disk and show a native Windows alert in --windowed mode."""
    tb = traceback.format_exc()
    log_path: Path | None = None
    for cand_dir in (get_user_config_dir(), Path(tempfile.gettempdir())):
        try:
            cand_dir.mkdir(parents=True, exist_ok=True)
            target = cand_dir / "mimisub_crash.log"
            target.write_text(tb, encoding="utf-8")
            log_path = target
            break
        except Exception:
            continue

    if getattr(sys, "frozen", False):
        msg = f"MimiSub failed to start:\n\n{exc}"
        if log_path is not None:
            msg += f"\n\nDetails saved to:\n{log_path}"
        if sys.platform == "win32":
            try:
                import ctypes

                ctypes.windll.user32.MessageBoxW(0, msg, "MimiSub Startup Error", 0x10)
            except Exception:
                pass
        elif sys.platform == "darwin":
            try:
                import subprocess

                safe_msg = msg.replace("\\", "\\\\").replace('"', '\\"')
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        f'display alert "MimiSub Startup Error" message "{safe_msg}" as critical',
                    ],
                    check=False,
                    timeout=30,
                )
            except Exception:
                pass


def main(argv: list[str] | None = None) -> None:
    configure_utf8_stdio()
    configure_windows_dpi_awareness()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # macOS LaunchServices injects `-psn_0_...` when opening `.app` from Finder
    args = [a for a in raw_args if not a.startswith("-psn_")]

    try:
        if not args:
            from mimisub.desktop import launch_desktop_app

            launch_desktop_app(fallback_browser=True)
            return

        from mimisub.cli.main import app

        app(args=args)
    except SystemExit:
        raise
    except Exception as exc:
        if not args and getattr(sys, "frozen", False):
            _report_fatal_gui_error(exc)
        raise


if __name__ == "__main__":
    main()
