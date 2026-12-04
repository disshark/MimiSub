"""Integration tests for the FastAPI web server, job manager, and video/subtitle endpoints."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from mimisub.server.app import WEB_DIST_DIR, create_app


def test_server_health_providers_config_and_glossary(tmp_path: Path) -> None:
    app = create_app(
        config_path=tmp_path / "cfg.yaml",
        workspace_dir=tmp_path / "ws",
    )
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["ffmpeg_ok"] is True

    p = client.get("/api/providers")
    assert p.status_code == 200
    assert any(x["key"] == "groq" for x in p.json()["asr"])
    assert any(x["key"] == "deepseek" for x in p.json()["llm"])
    assert all(len(x.get("suggested_models", [])) >= 1 for x in p.json()["asr"])
    assert all(len(x.get("suggested_models", [])) >= 1 for x in p.json()["llm"])

    # Profile switch (API + CLI)
    sw = client.post("/api/config/profile/api")
    assert sw.status_code == 200
    assert sw.json()["asr"]["mode"] == "api"
    assert sw.json()["translator"]["mode"] == "api"
    assert (tmp_path / "cfg.yaml").exists()

    sw_cli = client.post("/api/config/profile/cli")
    assert sw_cli.status_code == 200
    assert sw_cli.json()["asr"]["provider"] == "groq"
    assert sw_cli.json()["translator"]["mode"] == "cli"
    assert sw_cli.json()["translator"]["provider"] == "antigravity_cli"
    assert sw_cli.json()["translator"]["cli_command"] == "agy"

    # Glossary CRUD
    g_put = client.put(
        "/api/glossary",
        json={"entries": [{"src": "フリーレン", "dst": "芙莉莲", "note": "女主"}]},
    )
    assert g_put.status_code == 200
    g_get = client.get("/api/glossary")
    assert g_get.json()["entries"][0]["dst"] == "芙莉莲"


def test_server_upload_job_edit_embed_and_downloads(sample_video: Path, tmp_path: Path) -> None:
    app = create_app(
        config_path=tmp_path / "cfg.yaml",
        workspace_dir=tmp_path / "ws",
    )
    client = TestClient(app)

    # 1. Upload real FFmpeg video
    with sample_video.open("rb") as f:
        up = client.post(
            "/api/uploads/video",
            files={"file": (sample_video.name, f, "video/mp4")},
        )
    assert up.status_code == 200
    uploaded_path = up.json()["path"]
    assert Path(uploaded_path).exists()

    # 2. Start job in mock mode
    created = client.post(
        "/api/jobs",
        json={"video_path": uploaded_path, "use_mock": True},
    )
    assert created.status_code == 200
    job_id = created.json()["id"]

    # 3. Wait for background thread to complete
    detail = None
    for _ in range(80):
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        detail = resp.json()
        if detail["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.1)

    assert detail is not None
    assert detail["status"] == "completed", detail
    assert len(detail["segments"]) == 2

    # 4. Inline edit segments
    edited_segs = detail["segments"]
    edited_segs[0]["text_zh"] = "早安，今天天气真好呀！"
    saved = client.put(f"/api/jobs/{job_id}/segments", json={"segments": edited_segs})
    assert saved.status_code == 200
    assert saved.json()["segments"][0]["text_zh"] == "早安，今天天气真好呀！"

    # 5. Re-embed soft MKV video
    emb = client.post(f"/api/jobs/{job_id}/embed", json={"embed_mode": "soft"})
    assert emb.status_code == 200
    assert emb.json()["output_video"] is not None

    # 6. Stream video & download generated ASS + MKV
    vid_resp = client.get(f"/api/jobs/{job_id}/video")
    assert vid_resp.status_code == 200
    assert len(vid_resp.content) > 500

    ass_resp = client.get(f"/api/jobs/{job_id}/download/bilingual_ass")
    assert ass_resp.status_code == 200
    assert "早安，今天天气真好呀！" in ass_resp.text

    mkv_resp = client.get(f"/api/jobs/{job_id}/download/video")
    assert mkv_resp.status_code == 200
    assert len(mkv_resp.content) > 500

    # 7. If React bundle is built, verify root SPA serves HTML
    if (WEB_DIST_DIR / "index.html").exists():
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "MimiSub" in root_resp.text
