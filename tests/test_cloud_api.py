"""Tests for Local/Cloud API provider presets, Cloud Whisper ASR chunking, and retries."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from mimisub.asr import OpenAIWhisperAPIASR, create_asr_backend
from mimisub.audio import extract_audio, prepare_audio_chunks_for_api
from mimisub.models import (
    AppConfig,
    ASRConfig,
    EmbedMode,
    ExecutionMode,
    PromptPreset,
    SubtitleSegment,
    TranslatorConfig,
)
from mimisub.pipeline import MimiSubPipeline
from mimisub.providers import (
    apply_asr_preset,
    apply_llm_preset,
    resolve_api_key,
)
from mimisub.translator import OpenAICompatibleTranslator


def test_presets_and_api_key_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = apply_asr_preset(ASRConfig(), "groq")
    assert asr.mode == ExecutionMode.API
    assert asr.api_base_url == "https://api.groq.com/openai/v1"
    assert asr.api_model == "whisper-large-v3"
    assert asr.api_key_env == "GROQ_API_KEY"

    asr_local = apply_asr_preset(asr, "local_anime_whisper")
    assert asr_local.mode == ExecutionMode.LOCAL
    assert asr_local.model == "litagin/anime-whisper-ct2"

    llm_ds = apply_llm_preset(TranslatorConfig(), "deepseek")
    assert llm_ds.mode == ExecutionMode.API
    assert llm_ds.base_url == "https://api.deepseek.com/v1"
    assert llm_ds.model == "deepseek-chat"
    assert llm_ds.api_key == ""  # Cleared placeholder "ollama"
    assert llm_ds.api_key_env == "DEEPSEEK_API_KEY"

    llm_sakura = apply_llm_preset(llm_ds, "sakura_local")
    assert llm_sakura.mode == ExecutionMode.LOCAL
    assert llm_sakura.prompt_preset == PromptPreset.SAKURA

    # Key precedence: explicit > provider env > fallback env
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-ds-key")
    monkeypatch.setenv("MIMISUB_LLM_API_KEY", "fallback-key")
    assert (
        resolve_api_key("explicit-key", "DEEPSEEK_API_KEY", "MIMISUB_LLM_API_KEY")
        == "explicit-key"
    )
    assert resolve_api_key("", "DEEPSEEK_API_KEY", "MIMISUB_LLM_API_KEY") == "env-ds-key"
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert resolve_api_key("", "DEEPSEEK_API_KEY", "MIMISUB_LLM_API_KEY") == "fallback-key"


def test_prepare_audio_chunks_and_cloud_asr_verbose_json_and_retry(
    sample_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = extract_audio(sample_video, tmp_path / "audio.wav")
    chunks = prepare_audio_chunks_for_api(wav, tmp_path / "chunks", chunk_sec=60)
    assert len(chunks) == 1
    chunk_path, offset_ms = chunks[0]
    assert chunk_path.exists() and chunk_path.suffix == ".mp3"
    assert offset_ms == 0

    # Mock Cloud Whisper API: first request returns 429 rate-limit, second returns verbose_json
    monkeypatch.setattr("mimisub.asr.time.sleep", lambda _: None)
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "whisper-large-v3"}]})
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1"}, text="rate limited")
        return httpx.Response(
            200,
            json={
                "segments": [
                    {"start": 0.2, "end": 1.1, "text": "フリーレン、起きなさい。"},
                    {"start": 1.2, "end": 1.9, "text": "あと五分だけ…"},
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://mock-asr/v1")
    asr_cfg = apply_asr_preset(ASRConfig(), "groq")
    asr_cfg.api_key = "test-groq-key"
    backend = OpenAIWhisperAPIASR(asr_cfg, http_client=client)

    ok, msg, models = backend.test_connection()
    assert ok is True
    assert "whisper-large-v3" in models

    segs = backend.transcribe(wav)
    assert attempts == 2
    assert len(segs) == 2
    assert segs[0].text_ja == "フリーレン、起きなさい。"
    assert segs[0].start_ms == 200
    assert segs[1].end_ms == 1900


def test_cloud_asr_srt_response_and_full_api_pipeline(
    sample_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full pipeline running end-to-end in pure Cloud API mode (zero local AI models)."""
    monkeypatch.setattr("mimisub.translator.time.sleep", lambda _: None)

    srt_body = (
        "1\n00:00:00,200 --> 00:00:01,200\nすごい魔法だね！\n\n"
        "2\n00:00:01,300 --> 00:00:01,900\nありがとう。\n"
    )

    def asr_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/plain"}, text=srt_body)

    llm_calls = 0

    def llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_calls
        llm_calls += 1
        if llm_calls == 1:
            return httpx.Response(429, text="too many requests")
        content = json.dumps(
            {
                "translations": [
                    {"id": 1, "zh": "好厉害的魔法啊！"},
                    {"id": 2, "zh": "谢谢你。"},
                ]
            },
            ensure_ascii=False,
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    cfg = AppConfig()
    cfg.asr = apply_asr_preset(cfg.asr, "openai")
    cfg.asr.api_response_format = "srt"
    cfg.asr.api_key = "sk-test"
    cfg.translator = apply_llm_preset(cfg.translator, "deepseek")
    cfg.translator.api_key = "sk-ds-test"
    cfg.video.embed_mode = EmbedMode.SOFT

    assert isinstance(create_asr_backend(cfg.asr), OpenAIWhisperAPIASR)

    asr_backend = OpenAIWhisperAPIASR(
        cfg.asr,
        http_client=httpx.Client(
            transport=httpx.MockTransport(asr_handler), base_url="https://mock-asr/v1"
        ),
    )
    llm_backend = OpenAICompatibleTranslator(
        cfg.translator,
        http_client=httpx.Client(
            transport=httpx.MockTransport(llm_handler), base_url="https://mock-llm/v1"
        ),
    )

    pipeline = MimiSubPipeline(cfg, asr_backend=asr_backend, translator_backend=llm_backend)
    res = pipeline.run(sample_video, output_dir=tmp_path / "out")

    assert llm_calls == 2  # Retried 429 cleanly
    assert [s.text_zh for s in res.segments] == ["好厉害的魔法啊！", "谢谢你。"]
    assert res.output_video is not None and res.output_video.exists()
    assert res.subtitle_files["bilingual_ass"].exists()


def test_translator_env_key_missing_fails_gracefully_on_connection_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MIMISUB_LLM_API_KEY", raising=False)
    cfg = apply_llm_preset(TranslatorConfig(), "deepseek")
    translator = OpenAICompatibleTranslator(cfg)
    ok, msg, _ = translator.test_connection()
    assert ok is False
    assert "DEEPSEEK_API_KEY" in msg

    # Ensure SubtitleSegment model stays valid with cloud defaults
    seg = SubtitleSegment(index=1, start_ms=0, end_ms=500, text_ja="やあ")
    assert seg.duration_ms == 500
