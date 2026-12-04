"""Unit and integration tests for live official model discovery."""

from __future__ import annotations

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from mimisub.model_discovery import (
    clear_discovery_cache,
    discover_asr_models,
    discover_llm_models,
)
from mimisub.models import ASRConfig, TranslatorConfig
from mimisub.providers import apply_asr_preset, apply_llm_preset
from mimisub.server.app import create_app


def _mock_catalog_payload() -> dict:
    return {
        "google": {
            "models": {
                "gemini-4-neon": {
                    "id": "gemini-4-neon",
                    "release_date": "2026-11-18",
                    "status": None,
                    "modalities": {"input": ["text", "image"], "output": ["text"]},
                },
                "gemini-4-argon": {
                    "id": "gemini-4-argon",
                    "release_date": "2026-10-13",
                    "status": "deprecated",
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
                "gemini-3-pro-image": {
                    "id": "gemini-3-pro-image",
                    "release_date": "2026-11-20",
                    "status": None,
                    "modalities": {"input": ["text"], "output": ["text", "image"]},
                },
                "gemini-3.8-flash": {
                    "id": "gemini-3.8-flash",
                    "release_date": "2026-09-02",
                    "status": None,
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
            }
        },
        "groq": {
            "models": {
                "whisper-large-v3-turbo": {
                    "id": "whisper-large-v3-turbo",
                    "release_date": "2024-10-01",
                    "status": None,
                    "modalities": {"input": ["audio"], "output": ["text"]},
                },
                "canopylabs/orpheus-v1-english": {
                    "id": "canopylabs/orpheus-v1-english",
                    "release_date": "2025-12-19",
                    "status": None,
                    "modalities": {"input": ["text"], "output": ["audio"]},
                },
            }
        },
    }


def test_discover_llm_from_provider_api_normalizes_and_filters() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).endswith("/models")
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "models/gemini-3.8-flash", "created": 100},
                    {"id": "models/gemini-4-neon", "created": 300},
                    {"id": "models/gemini-embedding-2", "created": 400},
                    {"id": "models/imagen-4", "created": 500},
                ]
            },
        )

    cfg = apply_llm_preset(TranslatorConfig(), "gemini")
    cfg.api_key = "test-key-123"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = discover_llm_models(cfg, http_client=client)

    assert res.source == "provider_api"
    assert res.models == ["gemini-4-neon", "gemini-3.8-flash"]


def test_discover_cli_models_from_official_catalog_filters_deprecated_and_non_text() -> None:
    clear_discovery_cache()

    def handler(request: httpx.Request) -> httpx.Response:
        assert "models.dev/api.json" in str(request.url)
        return httpx.Response(200, json=_mock_catalog_payload())

    cfg = apply_llm_preset(TranslatorConfig(), "antigravity_cli").model_copy(
        update={"cli_command": "nonexistent_agy_for_catalog_test"}
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = discover_llm_models(cfg, http_client=client)

    assert res.source == "official_catalog"
    # Prepends `auto`, newest active text model first, excludes deprecated & image-output models
    assert res.models == ["auto", "gemini-4-neon", "gemini-3.8-flash"]


def test_discover_ollama_falls_back_to_api_tags() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/v1/models"):
            return httpx.Response(404)
        if str(request.url).endswith("/api/tags"):
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3:14b"}, {"name": "gemma4:27b"}]},
            )
        return httpx.Response(500)

    cfg = apply_llm_preset(TranslatorConfig(), "ollama")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = discover_llm_models(cfg, http_client=client)

    assert res.source == "local_server"
    assert res.models == ["qwen3:14b", "gemma4:27b"]


def test_discover_asr_filters_audio_transcription_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "models.dev/api.json" in str(request.url):
            return httpx.Response(200, json=_mock_catalog_payload())
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "llama-4-70b"},
                    {"id": "whisper-large-v3-turbo"},
                    {"id": "canopylabs/orpheus-v1-english"},
                    {"id": "whisper-large-v3"},
                ]
            },
        )

    cfg_keyed = apply_asr_preset(ASRConfig(), "groq")
    cfg_keyed.api_key = "gsk_test"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = discover_asr_models(cfg_keyed, http_client=client)
    assert res.source == "provider_api"
    assert res.models == ["whisper-large-v3-turbo", "whisper-large-v3"]

    # Without API key, falls back to official catalog and excludes TTS (orpheus)
    cfg_keyless = apply_asr_preset(ASRConfig(), "groq")
    cfg_keyless.api_key = ""
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res_cat = discover_asr_models(cfg_keyless, http_client=client)
    assert res_cat.source == "official_catalog"
    assert "whisper-large-v3-turbo" in res_cat.models
    assert "canopylabs/orpheus-v1-english" not in res_cat.models


def test_discover_offline_falls_back_gracefully_and_server_endpoint(
    tmp_path: Path, monkeypatch
) -> None:
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    cfg = apply_llm_preset(TranslatorConfig(), "deepseek")
    with httpx.Client(transport=httpx.MockTransport(offline_handler)) as client:
        res = discover_llm_models(cfg, http_client=client)

    assert res.source == "builtin_fallback"
    assert "deepseek-flash" in res.models
    assert res.warning is not None

    # Test FastAPI endpoint with monkeypatched discover_llm_models (no network required in CI)
    from mimisub.model_discovery import ModelDiscoveryResult

    monkeypatch.setattr(
        "mimisub.server.app.discover_llm_models",
        lambda *_args, **_kwargs: ModelDiscoveryResult(
            models=["auto", "gemini-4-neon"],
            source="official_catalog",
            source_label="官方目录实时同步",
            fetched_at=1796000000.0,
        ),
    )
    app = create_app(config_path=tmp_path / "cfg.yaml", workspace_dir=tmp_path / "ws")
    client = TestClient(app)
    resp = client.post("/api/models/discover", json={"kind": "llm", "force": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["models"] == ["auto", "gemini-4-neon"]
    assert body["source"] == "official_catalog"
