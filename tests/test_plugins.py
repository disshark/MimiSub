"""Unit and integration tests for MimiSub optional downloadable plugins."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from mimisub.asr import _run_asr_plugin_worker
from mimisub.models import ASRConfig
from mimisub.plugins import (
    PluginManager,
    _select_uv_wheel_url,
    detect_available_cuda_count,
    get_plugin_python,
    get_plugin_source,
    is_plugin_available,
)
from mimisub.server.app import create_app


def test_select_uv_wheel_url_picks_highest_semver(monkeypatch) -> None:
    monkeypatch.setattr("mimisub.plugins._preferred_uv_wheel_tags", lambda: ["win_amd64.whl"])
    html = """
    <a href="../../packages/aa/uv-0.8.12-py3-none-win_amd64.whl#sha256=1">uv-0.8.12</a>
    <a href="../../packages/bb/uv-0.13.13-py3-none-win_amd64.whl#sha256=2">uv-0.13.13</a>
    <a href="../../packages/cc/uv-0.9.9-py3-none-win_amd64.whl#sha256=3">uv-0.9.9</a>
    <a href="../../packages/dd/uv-0.14.0-py3-none-manylinux_2_17_x86_64.whl">linux</a>
    """
    name, url = _select_uv_wheel_url(html, "https://pypi.tuna.tsinghua.edu.cn/simple/uv/")
    assert name == "uv-0.13.13-py3-none-win_amd64.whl"
    assert url.endswith("/packages/bb/uv-0.13.13-py3-none-win_amd64.whl")


def _create_fake_plugin_venv(config_dir: Path, plugin_id: str, cuda_count: int = 0) -> Path:
    pdir = config_dir / "plugins" / plugin_id
    py_path = (
        pdir / ".venv" / "Scripts" / "python.exe"
        if sys.platform == "win32"
        else pdir / ".venv" / "bin" / "python"
    )
    py_path.parent.mkdir(parents=True, exist_ok=True)
    py_path.write_text("#!/bin/sh\n", encoding="utf-8")
    (pdir / "plugin.json").write_text(
        json.dumps(
            {
                "id": plugin_id,
                "installed_at": 1700000000.0,
                "mirror": "tsinghua",
                "gpu": cuda_count > 0,
                "cuda_gpu_count": cuda_count,
                "packages": ["faster-whisper>=1.1.0"],
            }
        ),
        encoding="utf-8",
    )
    return py_path


def test_plugin_detection_and_uninstall_lifecycle(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("mimisub.plugins.is_builtin_available", lambda _pid: False)
    assert get_plugin_source("local-asr", tmp_path) == "none"
    assert not is_plugin_available("local-asr", tmp_path)

    py_path = _create_fake_plugin_venv(tmp_path, "local-asr", cuda_count=1)
    assert get_plugin_python("local-asr", tmp_path) == py_path
    assert get_plugin_source("local-asr", tmp_path) == "plugin"
    assert is_plugin_available("local-asr", tmp_path)
    assert detect_available_cuda_count(tmp_path) == 1

    mgr = PluginManager(config_dir=tmp_path)
    listed = {p["id"]: p for p in mgr.list_plugins()}
    assert listed["local-asr"]["installed"] is True
    assert listed["local-asr"]["can_uninstall"] is True
    assert listed["local-asr"]["gpu_enabled"] is True

    after = mgr.uninstall_plugin("local-asr")
    assert after["installed"] is False
    assert get_plugin_python("local-asr", tmp_path) is None


def test_plugin_rest_api_and_health_sync(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MIMISUB_PORTABLE_DIR", str(tmp_path))
    monkeypatch.setattr("mimisub.plugins.is_builtin_available", lambda _pid: False)

    app = create_app(workspace_dir=tmp_path / "workspace")
    client = TestClient(app)

    h0 = client.get("/api/health").json()
    assert h0["local_asr_installed"] is False
    assert h0["demucs_installed"] is False

    p_list = client.get("/api/plugins")
    assert p_list.status_code == 200
    ids = {p["id"] for p in p_list.json()["plugins"]}
    assert "local-asr" in ids
    assert "demucs" in ids

    # Simulate completed plugin install inside ./data/plugins/local-asr
    _create_fake_plugin_venv(tmp_path, "local-asr", cuda_count=2)

    h1 = client.get("/api/health").json()
    assert h1["local_asr_installed"] is True
    assert h1["cuda_gpu_count"] == 2

    t_asr = client.post("/api/test/asr").json()
    assert t_asr["ok"] is True

    # Uninstall via DELETE /api/plugins/local-asr
    del_resp = client.delete("/api/plugins/local-asr")
    assert del_resp.status_code == 200
    assert del_resp.json()["installed"] is False
    assert client.get("/api/health").json()["local_asr_installed"] is False


def test_asr_plugin_worker_subprocess_protocol(tmp_path: Path, monkeypatch) -> None:
    """Verify isolated plugin subprocess streams progress & parses JSON segments accurately."""
    monkeypatch.setattr("mimisub.asr.get_plugin_python", lambda _pid: Path(sys.executable))

    fake_worker = r"""
import json, sys
req = json.loads(sys.stdin.read())
p_evt = {"event": "progress", "ratio": 0.4, "message": "working"}
sys.stdout.write(json.dumps(p_evt, ensure_ascii=False) + "\n")
sys.stdout.flush()
segs = [
    {
        "start_ms": 100, "end_ms": 1200, "text": "おはよう！",
        "words": [], "no_speech_prob": 0.05, "avg_logprob": -0.2,
        "compression_ratio": 1.1,
    },
    {
        "start_ms": 1500, "end_ms": 2500, "text": "幻觉噪音",
        "words": [], "no_speech_prob": 0.95, "avg_logprob": -1.8,
        "compression_ratio": 1.1,
    },
]
sys.stdout.write(json.dumps({"event": "result", "segments": segs}, ensure_ascii=False) + "\n")
sys.stdout.flush()
"""
    progress_events: list[tuple[float, str]] = []
    segs = _run_asr_plugin_worker(
        plugin_id="local-asr",
        worker_script=fake_worker,
        payload={"audio_path": str(tmp_path / "a.wav"), "model": "litagin/anime-whisper-ct2"},
        config=ASRConfig(filter_hallucinations=True),
        on_progress=lambda r, m: progress_events.append((r, m)),
        cancel_check=None,
        done_label="本地语音识别完成",
    )
    assert len(segs) == 1
    assert segs[0].text_ja == "おはよう！"
    assert segs[0].start_ms == 100
    assert any(msg == "working" for _, msg in progress_events)
    assert progress_events[-1][0] == 1.0
