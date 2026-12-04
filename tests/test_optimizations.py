"""Comprehensive tests verifying P0-P3 bug fixes, security, media quality, and features."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from mimisub.audio import (
    _compute_silence_aligned_boundaries,
    probe_media_info,
    select_audio_stream,
)
from mimisub.config import save_config
from mimisub.models import (
    AppConfig,
    EmbedMode,
    ExecutionMode,
    PromptPreset,
    SubtitleSegment,
    SubtitleStyleConfig,
    TranslatorConfig,
    VideoOutputConfig,
)
from mimisub.platform_utils import resolve_ffmpeg_binary, run_subprocess
from mimisub.qc import inspect_subtitles
from mimisub.server.app import create_app
from mimisub.subtitle import (
    auto_fix_overlaps,
    clean_asr_segments,
    load_subtitle_segments,
    split_segment,
    split_segment_by_words,
    write_ass_file,
)
from mimisub.translator import (
    FatalTranslationError,
    OpenAICompatibleTranslator,
    TranslationError,
    build_messages,
    extract_glossary_terms,
    retranslate_single_segment,
)
from mimisub.tui.preview import clear_frame_preview_cache, render_frame_to_rich
from mimisub.video import (
    build_browser_preview_mp4,
    burn_hard_subtitles,
    check_browser_video_compatibility,
)


# ----------------------------------------------------------------------
# 1. Translator Bug Fixes & Quality Features
# ----------------------------------------------------------------------
def test_translator_fatal_401_does_not_retry_or_bisect() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, text="invalid api key")

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://mock/v1")
    cfg = TranslatorConfig(
        mode=ExecutionMode.API,
        base_url="http://mock/v1",
        api_key="bad-key",
        batch_size=10,
        max_retries=3,
    )
    translator = OpenAICompatibleTranslator(cfg, http_client=client)
    segs = [
        SubtitleSegment(index=i, start_ms=i * 1000, end_ms=i * 1000 + 800, text_ja=f"台詞{i}")
        for i in range(1, 9)
    ]

    with pytest.raises(FatalTranslationError):
        translator.translate_segments(segs)

    # Must fail immediately on the first 401 without retrying or bisecting!
    assert calls == 1


def test_translator_null_content_does_not_save_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://mock/v1")
    cfg = TranslatorConfig(base_url="http://mock/v1", max_retries=0)
    translator = OpenAICompatibleTranslator(cfg, http_client=client)

    with pytest.raises(TranslationError):
        translator.translate_segments(
            [SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="おはよう")]
        )


def test_retranslate_single_segment_ignores_other_empty_lines() -> None:
    """Single-line retranslation must ONLY call LLM for target_index even with other blank lines."""
    seen_payloads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        seen_payloads.append(user_msg)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"translations": [{"id": 2, "zh": "重写后的第二句"}]}'
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://mock/v1")
    translator = OpenAICompatibleTranslator(
        TranslatorConfig(base_url="http://mock/v1", lookahead_lines=2),
        http_client=client,
    )
    segs = [
        SubtitleSegment(index=1, start_ms=0, end_ms=900, text_ja="第一句原文", text_zh=""),
        SubtitleSegment(
            index=2, start_ms=1000, end_ms=1900, text_ja="第二句原文", text_zh="旧译文"
        ),
        SubtitleSegment(index=3, start_ms=2000, end_ms=2900, text_ja="第三句原文", text_zh=""),
    ]

    updated = retranslate_single_segment(segs, target_index=2, translator=translator)
    assert len(seen_payloads) == 1
    assert "后文参考" in seen_payloads[0]
    assert "第三句原文" in seen_payloads[0]
    assert updated[0].text_zh == ""
    assert updated[1].text_zh == "重写后的第二句"
    assert updated[2].text_zh == ""


def test_translator_lookahead_json_mode_fallback_and_concurrency() -> None:
    saw_response_format_400 = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal saw_response_format_400
        body = json.loads(request.content.decode("utf-8"))
        if "response_format" in body:
            saw_response_format_400 = True
            return httpx.Response(400, text="response_format json_object not supported")

        user_msg = body["messages"][1]["content"]
        # Extract numeric requested ids from payload
        ids = [int(m) for m in re.findall(r'"id":\s*(\d+)', user_msg)]
        translations = [{"id": i, "zh": f"译文{i}"} for i in ids]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"translations": translations}, ensure_ascii=False
                            )
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://mock/v1")
    cfg = TranslatorConfig(
        base_url="http://mock/v1",
        batch_size=2,
        lookahead_lines=2,
        max_concurrency=2,
        json_mode=True,
    )
    segs = [
        SubtitleSegment(index=i, start_ms=i * 1000, end_ms=i * 1000 + 800, text_ja=f"台詞{i}")
        for i in range(1, 7)
    ]

    # Check build_messages includes lookahead
    msgs = build_messages(segs[:2], [], [], cfg, lookahead=segs[2:4])
    assert "后文参考" in msgs[1]["content"]
    assert "台詞3" in msgs[1]["content"]

    translator = OpenAICompatibleTranslator(cfg, http_client=client)
    out = translator.translate_segments(segs)
    assert saw_response_format_400 is True
    assert [s.text_zh for s in out] == [f"译文{i}" for i in range(1, 7)]


def test_extract_glossary_terms_mock_and_llm() -> None:
    segs = [
        SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="フリーレン、ゾルトラークだ！"),
        SubtitleSegment(index=2, start_ms=1000, end_ms=2000, text_ja="フリーレンは強い。"),
    ]
    mock_entries = extract_glossary_terms(segs, TranslatorConfig(), use_mock=True)
    assert any(e.src == "フリーレン" for e in mock_entries)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "entries": [
                                        {
                                            "src": "ゾルトラーク",
                                            "dst": "一般攻击魔法",
                                            "note": "魔法名",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://mock/v1")
    llm_entries = extract_glossary_terms(
        segs,
        TranslatorConfig(base_url="http://mock/v1", prompt_preset=PromptPreset.GENERAL),
        http_client=client,
        use_mock=False,
    )
    assert len(llm_entries) == 1
    assert llm_entries[0].dst == "一般攻击魔法"


# ----------------------------------------------------------------------
# 2. Subtitle Escaping, Dual-Speaker Roundtrip, Splitting & QC Enhancements
# ----------------------------------------------------------------------
def test_ass_brace_escaping_and_simultaneous_dual_speaker_roundtrip(tmp_path: Path) -> None:
    segs = [
        SubtitleSegment(
            index=1,
            start_ms=1000,
            end_ms=3000,
            text_ja="「{魔法}」を使うぞ！",
            text_zh="要使出「{魔法}」了！",
        ),
        # Second speaker speaking at the EXACT same start/end timestamp
        SubtitleSegment(
            index=2,
            start_ms=1000,
            end_ms=3000,
            text_ja="待って！",
            text_zh="等等！",
        ),
    ]
    ass_path = tmp_path / "dual.bilingual.ass"
    write_ass_file(segs, ass_path, SubtitleStyleConfig(), bilingual=True)
    reloaded = load_subtitle_segments(ass_path)

    assert len(reloaded) == 2
    assert "｛魔法｝" in reloaded[0].text_zh
    assert "｛魔法｝" in reloaded[0].text_ja
    assert reloaded[1].text_zh == "等等！"
    assert reloaded[1].text_ja == "待って！"


def test_clean_asr_segments_splits_overlong_and_filters_loops() -> None:
    raw = [
        SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="ああああああああああ"),
        SubtitleSegment(
            index=2,
            start_ms=1000,
            end_ms=7000,
            text_ja="今日はとても天気がいいから、みんなで一緒に街まで出かけようよ！",
        ),
    ]
    cleaned = clean_asr_segments(raw, filter_hallucinations=True, max_segment_chars=18)
    # Loop removed, long sentence split cleanly
    assert all("ああああ" not in s.text_ja for s in cleaned)
    assert len(cleaned) >= 2
    assert all(len(s.text_ja) <= 22 for s in cleaned)

    # Word-level split respects pause boundaries
    words = [
        (0, 400, "おはよう、"),
        (400, 800, "元気？"),
        (1600, 2100, "早く"),
        (2100, 2600, "行こう！"),
    ]
    word_segs = split_segment_by_words(words, max_chars=20, pause_split_ms=450)
    assert len(word_segs) == 2
    assert word_segs[0].text_ja == "おはよう、元気？"
    assert word_segs[1].text_ja == "早く行こう！"


def test_qc_cps_out_of_order_identical_and_split_empty_zh() -> None:
    segs = [
        SubtitleSegment(
            index=1,
            start_ms=2000,
            end_ms=2600,  # 0.6s with 12 chars = 20 CPS -> high_cps!
            text_ja="とても速い台詞ですね！",
            text_zh="这是一句语速非常快的台词",
        ),
        SubtitleSegment(
            index=2,
            start_ms=1000,  # Out of order!
            end_ms=1800,
            text_ja="そのままの台詞",
            text_zh="そのままの台詞",  # identical_to_source!
        ),
    ]
    report = inspect_subtitles(segs)
    codes = {i.code for i in report.issues}
    assert "high_cps" in codes
    assert "out_of_order" in codes
    assert "identical_to_source" in codes

    # auto_fix_overlaps sorts chronologically and fixes overlap
    fixed = auto_fix_overlaps(segs)
    assert fixed[0].start_ms <= fixed[1].start_ms
    assert fixed[0].end_ms <= fixed[1].start_ms

    # split_segment with empty zh splits proportionally by ja
    ja_only = [
        SubtitleSegment(
            index=1, start_ms=0, end_ms=4000, text_ja="おはよう、今日もいい天気だね！", text_zh=""
        )
    ]
    split_res = split_segment(ja_only, 1)
    assert len(split_res) == 2
    assert split_res[0].end_ms <= split_res[1].start_ms


# ----------------------------------------------------------------------
# 3. Media Probing, Dual-Audio, 10-bit/FLAC Hardsub, Silence Split & Cancel
# ----------------------------------------------------------------------
def test_dual_audio_selection_and_hardsub_10bit_flac_and_preview(tmp_path: Path) -> None:
    ffmpeg = resolve_ffmpeg_binary("ffmpeg")
    mkv_path = tmp_path / "dual_10bit.mkv"

    # Build a real 2-second 10-bit H.264 MKV with Track 0 = English FLAC and Track 1 = Japanese FLAC
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=navy:s=320x180:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=44100:duration=2",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p10le",
        "-preset",
        "ultrafast",
        "-c:a",
        "flac",
        "-metadata:s:a:0",
        "language=eng",
        "-metadata:s:a:1",
        "language=jpn",
        str(mkv_path),
    ]
    proc = run_subprocess(cmd)
    assert proc.returncode == 0, proc.stderr

    # 1. Probe detects 2 tracks & prefers Japanese track (#1)
    info = probe_media_info(mkv_path)
    assert len(info.audio_tracks) == 2
    assert info.audio_tracks[0].codec == "flac"
    assert select_audio_stream(mkv_path, preferred_lang="ja") == 1
    assert select_audio_stream(mkv_path, stream_index=0) == 0

    # 2. Browser compatibility detects MKV + 10-bit + FLAC as incompatible
    compat = check_browser_video_compatibility(mkv_path)
    assert compat["compatible"] is False
    assert len(compat["reasons"]) >= 2

    # 3. Hardsub burn converts 10-bit + FLAC cleanly to yuv420p + aac MP4!
    sub_file = tmp_path / "test.ass"
    write_ass_file(
        [SubtitleSegment(index=1, start_ms=100, end_ms=1500, text_ja="テスト", text_zh="测试")],
        sub_file,
        SubtitleStyleConfig(),
    )
    out_mp4 = tmp_path / "hardsub.mp4"
    progress_calls: list[float] = []
    burn_hard_subtitles(
        mkv_path,
        sub_file,
        out_mp4,
        VideoOutputConfig(embed_mode=EmbedMode.HARD, preset="ultrafast"),
        on_progress=lambda r, _: progress_calls.append(r),
    )
    assert out_mp4.exists()
    out_info = probe_media_info(out_mp4)
    assert out_info.pix_fmt == "yuv420p"
    assert out_info.audio_tracks[0].codec == "aac"

    # 4. Browser preview proxy is browser-compatible MP4
    proxy = build_browser_preview_mp4(mkv_path, tmp_path / "preview.mp4")
    proxy_compat = check_browser_video_compatibility(proxy)
    assert proxy_compat["compatible"] is True


def test_silence_aligned_chunk_boundaries() -> None:
    # 2000s audio with 900s chunk size and silences at 892.5s and 1796.0s
    spans = _compute_silence_aligned_boundaries(
        duration=2000.0,
        chunk_sec=900,
        silence_midpoints=[400.0, 892.5, 1796.0],
        search_window_sec=30.0,
    )
    assert len(spans) == 3
    assert spans[0] == (0.0, 892.5)
    assert spans[1][0] == 892.5
    assert abs((spans[1][0] + spans[1][1]) - 1796.0) < 0.01


def test_cancelable_subprocess_terminates_promptly() -> None:
    cancel_ev = threading.Event()
    timer = threading.Timer(0.2, cancel_ev.set)
    timer.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(InterruptedError):
            run_subprocess(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                cancel_check=cancel_ev.is_set,
            )
    finally:
        timer.cancel()
    assert (time.monotonic() - t0) < 3.0


# ----------------------------------------------------------------------
# 4. Server Security, API Key Masking, Persistence, Batch, Async & TUI Cache
# ----------------------------------------------------------------------
def test_server_security_auth_roots_masking_and_permissions(
    sample_video: Path, tmp_path: Path
) -> None:
    cfg_file = tmp_path / "secure_cfg.yaml"
    cfg = AppConfig()
    cfg.asr.mode = ExecutionMode.API
    cfg.asr.api_key = "gsk_secret_123456789"
    cfg.translator.mode = ExecutionMode.API
    cfg.translator.api_key = "sk-deepseek-abcdef9876"
    save_config(cfg, cfg_file)
    if os.name == "posix":
        assert (cfg_file.stat().st_mode & 0o777) == 0o600

    allowed_dir = tmp_path / "allowed_anime"
    allowed_dir.mkdir()
    app = create_app(
        config_path=cfg_file,
        workspace_dir=tmp_path / "ws",
        api_token="super-secret-token",
        media_roots=[allowed_dir],
        allow_custom_ffmpeg=False,
    )
    client = TestClient(app)

    # 1. Health is accessible without token and reports auth_required
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["auth_required"] is True

    # 2. Protected routes reject missing/wrong token
    assert client.get("/api/config").status_code == 401
    assert client.get("/api/config", headers={"Authorization": "Bearer wrong"}).status_code == 401

    headers = {"Authorization": "Bearer super-secret-token"}

    # 3. API keys are masked in GET /api/config and preserved on PUT if unchanged
    got = client.get("/api/config", headers=headers)
    assert got.status_code == 200
    cfg_json = got.json()
    assert cfg_json["asr"]["api_key"] == "••••6789"
    assert cfg_json["translator"]["api_key"] == "••••9876"

    # Attempt to tamper ffmpeg_path while allow_custom_ffmpeg=False -> silently ignored!
    cfg_json["video"]["ffmpeg_path"] = "/bin/sh"
    saved = client.put("/api/config", json=cfg_json, headers=headers)
    assert saved.status_code == 200
    assert saved.json()["video"]["ffmpeg_path"] == "ffmpeg"
    # Real API keys must still be intact on disk!
    assert "gsk_secret_123456789" in cfg_file.read_text(encoding="utf-8")

    # 4. Path outside media_roots is rejected with 403
    outside = client.post(
        "/api/jobs",
        json={"video_path": str(sample_video), "use_mock": True},
        headers=headers,
    )
    assert outside.status_code == 403

    # 5. Non-video file cannot be streamed via /video
    sub_file = allowed_dir / "test.ass"
    write_ass_file(
        [SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="a", text_zh="甲")],
        sub_file,
        SubtitleStyleConfig(),
    )
    imp = client.post(
        "/api/jobs/import-subtitle",
        json={"subtitle_path": str(sub_file)},
        headers=headers,
    )
    assert imp.status_code == 200
    jid = imp.json()["id"]
    assert client.get(f"/api/jobs/{jid}/video", headers=headers).status_code == 403


def test_server_persistence_batch_async_ops_glossary_and_cleanup(
    sample_video: Path, tmp_path: Path
) -> None:
    ws = tmp_path / "ws"
    cfg_file = tmp_path / "cfg.yaml"
    app = create_app(config_path=cfg_file, workspace_dir=ws)
    client = TestClient(app)

    # 1. Batch submit directory
    batch_res = client.post(
        "/api/jobs/batch",
        json={"paths": [str(sample_video.parent)], "use_mock": True},
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["count"] >= 1
    job_id = batch_res.json()["jobs"][0]["id"]

    # Wait for completion
    for _ in range(80):
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert st["status"] == "completed"

    # 2. Extract glossary (Pass 0) + import/export glossary
    ext = client.post(f"/api/jobs/{job_id}/extract-glossary", json={"use_mock": True})
    assert ext.status_code == 200
    assert len(ext.json()["entries"]) >= 1

    yaml_bytes = "entries:\n  - src: フリーレン\n    dst: 芙莉莲\n".encode()
    imp_g = client.post(
        "/api/glossary/import",
        files={"file": ("g.yaml", yaml_bytes, "application/x-yaml")},
    )
    assert imp_g.status_code == 200
    assert imp_g.json()["imported_count"] == 1

    exp_g = client.get("/api/glossary/export")
    assert exp_g.status_code == 200
    assert "芙莉莲" in exp_g.text

    # 3. Async retranslate & async embed complete cleanly
    rt = client.post(
        f"/api/jobs/{job_id}/retranslate",
        json={"use_mock": True, "async_mode": True},
    )
    assert rt.status_code == 200
    for _ in range(80):
        cur = client.get(f"/api/jobs/{job_id}").json()
        if cur["status"] == "completed":
            break
        time.sleep(0.05)
    assert cur["status"] == "completed"

    emb = client.post(
        f"/api/jobs/{job_id}/embed",
        json={"embed_mode": "soft", "async_mode": True},
    )
    assert emb.status_code == 200
    for _ in range(80):
        cur = client.get(f"/api/jobs/{job_id}").json()
        if cur["status"] == "completed":
            break
        time.sleep(0.05)
    assert cur["output_video"] is not None

    # 4. Restart server -> persisted jobs survive!
    app2 = create_app(config_path=cfg_file, workspace_dir=ws)
    client2 = TestClient(app2)
    jobs_after_restart = client2.get("/api/jobs").json()["jobs"]
    assert any(j["id"] == job_id for j in jobs_after_restart)

    # 5. Delete job + workspace cleanup reclaims orphan upload
    orphan = ws / "uploads" / "orphan_test.mp4"
    orphan.write_bytes(b"0" * 4096)
    assert client2.delete(f"/api/jobs/{job_id}").status_code == 200
    cleaned = client2.post("/api/workspace/cleanup").json()
    assert cleaned["ok"] is True
    assert cleaned["removed_uploads"] >= 1
    assert not orphan.exists()


def test_tui_frame_preview_lru_cache(sample_video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_frame_preview_cache()
    first = render_frame_to_rich(sample_video, timestamp_ms=420, width=24, height=12)
    assert "▀" in first.plain

    # Second call in same 200ms bucket must hit LRU cache even if subprocess.run fails!
    def _boom(*args, **kwargs):
        raise AssertionError("subprocess should not be called on cache hit")

    monkeypatch.setattr("mimisub.tui.preview.subprocess.run", _boom)
    second = render_frame_to_rich(sample_video, timestamp_ms=490, width=24, height=12)
    assert second.plain == first.plain
