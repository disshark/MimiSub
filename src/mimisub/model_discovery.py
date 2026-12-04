"""Live official model discovery for ASR & LLM providers.

Discovery priority:
1. Direct provider `/models` API (or local Ollama/LM Studio/Sakura server, or OpenRouter public
   `/models` endpoint) when an API key is configured or the endpoint requires no auth.
2. Live official model catalog (`https://models.dev/api.json`), cached in memory & disk (6h TTL)
   and filtered to active, non-deprecated models sorted newest-first — works with zero API keys
   (critical for Antigravity CLI / Codex CLI / Claude CLI and before users enter API keys).
3. Built-in preset fallback (`providers.py`) when completely offline.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from mimisub.models import ASRConfig, ExecutionMode, TranslatorConfig
from mimisub.providers import ASR_PRESETS, LLM_PRESETS, resolve_api_key

MODELS_DEV_URL = "https://models.dev/api.json"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
CATALOG_TTL_SEC = 6 * 3600

# Only retain providers we actually map so the disk cache stays tiny (~50KB instead of ~6.7MB).
_CATALOG_TRACKED_PROVIDERS = (
    "google",
    "openai",
    "anthropic",
    "deepseek",
    "groq",
    "alibaba-cn",
    "alibaba",
    "siliconflow-cn",
    "siliconflow",
    "openrouter",
)

_LLM_CATALOG_MAP: dict[str, tuple[str, ...]] = {
    "gemini": ("google",),
    "antigravity_cli": ("google",),
    "openai": ("openai",),
    "codex_cli": ("openai",),
    "claude_cli": ("anthropic",),
    "deepseek": ("deepseek",),
    "dashscope": ("alibaba-cn", "alibaba"),
    "siliconflow": ("siliconflow-cn", "siliconflow"),
    "openrouter": ("openrouter",),
}

_ASR_CATALOG_MAP: dict[str, tuple[str, ...]] = {
    "groq": ("groq",),
    "openai": ("openai",),
    "siliconflow": ("siliconflow-cn", "siliconflow"),
}

_LLM_EXCLUDE_SUBSTRINGS = (
    "embedding",
    "embed-",
    "-embed",
    "whisper",
    "-tts",
    "tts-",
    "dall-e",
    "gpt-image",
    "-image",
    "imagen",
    "veo",
    "lyria",
    "sora",
    "moderation",
    "prompt-guard",
    "safeguard",
    "rerank",
    "transcribe",
    "speech",
    "live-",
    "-live",
    "realtime",
    "deep-research",
    "aqa",
    "decision",
    "healthcare",
    "customtools",
    "babbage",
    "davinci",
    "flux",
    "sdxl",
    "stable-diffusion",
    "orpheus",
    "audio-preview",
)

_ASR_INCLUDE_SUBSTRINGS = (
    "whisper",
    "transcribe",
    "sensevoice",
    "telespeech",
    "paraformer",
    "funasr",
    "asr",
)

_ASR_EXCLUDE_SUBSTRINGS = (
    "tts",
    "orpheus",
    "speech-synthesis",
    "realtime",
    "live-",
    "embedding",
    "image",
)

_catalog_lock = threading.Lock()
_catalog_mem_cache: tuple[float, dict[str, Any]] | None = None


@dataclass
class ModelDiscoveryResult:
    models: list[str]
    source: str  # "provider_api" | "local_server" | "official_catalog" | "builtin_fallback"
    source_label: str
    fetched_at: float | None = None
    warning: str | None = None


def clear_discovery_cache() -> None:
    """Clear in-memory catalog cache (mainly for tests)."""
    global _catalog_mem_cache
    with _catalog_lock:
        _catalog_mem_cache = None


def _is_local_url(url: str) -> bool:
    if not url:
        return False
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def _dedupe(items: list[str], limit: int = 80) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        item = raw.strip()
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
        if len(out) >= limit:
            break
    return out


def _normalize_model_id(raw_id: str) -> str:
    val = raw_id.strip()
    if val.startswith("models/"):
        val = val[len("models/") :]
    return val


def _is_suitable_llm_id(model_id: str) -> bool:
    low = model_id.lower()
    if not low or low.startswith("~"):
        return False
    return not any(bad in low for bad in _LLM_EXCLUDE_SUBSTRINGS)


def _is_suitable_asr_id(model_id: str) -> bool:
    low = model_id.lower()
    if not low or any(bad in low for bad in _ASR_EXCLUDE_SUBSTRINGS):
        return False
    return any(good in low for good in _ASR_INCLUDE_SUBSTRINGS)


def _compact_catalog(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only tracked providers and minimal fields needed for filtering/sorting."""
    compact: dict[str, Any] = {}
    for key in _CATALOG_TRACKED_PROVIDERS:
        prov = raw.get(key)
        if not isinstance(prov, dict):
            continue
        raw_models = prov.get("models")
        if not isinstance(raw_models, dict):
            continue
        trimmed_models: dict[str, Any] = {}
        for mid, entry in raw_models.items():
            if not isinstance(entry, dict):
                continue
            trimmed_models[mid] = {
                "id": entry.get("id", mid),
                "release_date": entry.get("release_date"),
                "last_updated": entry.get("last_updated"),
                "status": entry.get("status"),
                "modalities": entry.get("modalities"),
            }
        compact[key] = {"models": trimmed_models}
    return compact


def _load_models_dev_catalog(
    *,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
    http_client: httpx.Client | None = None,
) -> tuple[dict[str, Any] | None, float | None, str | None]:
    """Return `(catalog_dict, fetched_at, warning)` from memory/disk cache or live fetch."""
    global _catalog_mem_cache
    now = time.time()

    if not force_refresh and http_client is None:
        with _catalog_lock:
            if _catalog_mem_cache is not None:
                ts, data = _catalog_mem_cache
                if now - ts < CATALOG_TTL_SEC:
                    return data, ts, None

        if cache_dir is not None:
            cache_file = cache_dir / "models_dev_catalog.json"
            if cache_file.exists():
                try:
                    payload = json.loads(cache_file.read_text(encoding="utf-8"))
                    ts = float(payload.get("fetched_at", 0))
                    data = payload.get("providers")
                    if isinstance(data, dict) and now - ts < CATALOG_TTL_SEC:
                        with _catalog_lock:
                            _catalog_mem_cache = (ts, data)
                        return data, ts, None
                except Exception:
                    pass

    close_after = http_client is None
    client = http_client or httpx.Client(timeout=10.0, follow_redirects=True)
    try:
        resp = client.get(MODELS_DEV_URL)
        if resp.status_code != 200:
            return None, None, f"官方模型目录拉取失败 (HTTP {resp.status_code})"
        raw = resp.json()
        if not isinstance(raw, dict):
            return None, None, "官方模型目录返回格式异常"
        compact = _compact_catalog(raw)
        fetched_at = time.time()
        if http_client is None:
            with _catalog_lock:
                _catalog_mem_cache = (fetched_at, compact)
            if cache_dir is not None:
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    cache_file = cache_dir / "models_dev_catalog.json"
                    cache_file.write_text(
                        json.dumps(
                            {"fetched_at": fetched_at, "providers": compact},
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
        return compact, fetched_at, None
    except Exception as exc:
        # Stale disk cache fallback when offline
        if cache_dir is not None and http_client is None:
            cache_file = cache_dir / "models_dev_catalog.json"
            if cache_file.exists():
                try:
                    payload = json.loads(cache_file.read_text(encoding="utf-8"))
                    data = payload.get("providers")
                    ts = float(payload.get("fetched_at", 0))
                    if isinstance(data, dict):
                        return data, ts, f"网络不可用，已使用本地缓存目录 ({exc})"
                except Exception:
                    pass
        return None, None, f"拉取官方模型目录失败: {exc}"
    finally:
        if close_after:
            client.close()


def _extract_catalog_models(
    catalog: dict[str, Any],
    provider_keys: tuple[str, ...],
    *,
    kind: str,
) -> list[str]:
    entries: list[dict[str, Any]] = []
    for pkey in provider_keys:
        prov = catalog.get(pkey)
        if not isinstance(prov, dict):
            continue
        models_map = prov.get("models")
        if isinstance(models_map, dict) and models_map:
            entries = [e for e in models_map.values() if isinstance(e, dict)]
            break

    if not entries:
        return []

    entries.sort(
        key=lambda e: (str(e.get("release_date") or ""), str(e.get("last_updated") or "")),
        reverse=True,
    )

    out: list[str] = []
    for entry in entries:
        if str(entry.get("status") or "").lower() == "deprecated":
            continue
        mid = _normalize_model_id(str(entry.get("id") or ""))
        if not mid:
            continue
        mods = entry.get("modalities") if isinstance(entry.get("modalities"), dict) else {}
        in_mods = [str(x).lower() for x in (mods.get("input") or [])]
        out_mods = [str(x).lower() for x in (mods.get("output") or [])]

        if kind == "llm":
            if not _is_suitable_llm_id(mid):
                continue
            if out_mods and out_mods != ["text"]:
                continue
            if in_mods and "text" not in in_mods:
                continue
            out.append(mid)
        else:
            audio_to_text = "audio" in in_mods and "text" in out_mods and "audio" not in out_mods
            if _is_suitable_asr_id(mid) or (audio_to_text and "text" not in in_mods):
                out.append(mid)

    return _dedupe(out, limit=50)


def _fetch_openai_compatible_models(
    base_url: str,
    api_key: str,
    *,
    kind: str,
    provider_key: str = "",
    http_client: httpx.Client | None = None,
) -> tuple[list[str], str | None]:
    """Fetch models from an OpenAI-compatible `/models` endpoint (plus Ollama `/api/tags`)."""
    url = base_url.rstrip("/")
    if not url:
        return [], None

    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    close_after = http_client is None
    client = http_client or httpx.Client(timeout=6.0, follow_redirects=True)
    try:
        resp = client.get(f"{url}/models", headers=headers)
        if resp.status_code == 200:
            payload = resp.json()
            raw_items = payload.get("data", []) if isinstance(payload, dict) else []
            if isinstance(raw_items, list):
                # Sort newest-first when `created` timestamps are provided
                sorted_items = sorted(
                    [x for x in raw_items if isinstance(x, dict) and x.get("id")],
                    key=lambda x: int(x.get("created") or 0)
                    if str(x.get("created") or "").isdigit()
                    else 0,
                    reverse=True,
                )
                raw_ids = [_normalize_model_id(str(x["id"])) for x in sorted_items]
                if kind == "asr":
                    filtered = [m for m in raw_ids if _is_suitable_asr_id(m)]
                    models = _dedupe(filtered if filtered else raw_ids, limit=40)
                else:
                    filtered = []
                    for item in sorted_items:
                        mid = _normalize_model_id(str(item["id"]))
                        if not _is_suitable_llm_id(mid):
                            continue
                        arch = item.get("architecture")
                        if isinstance(arch, dict):
                            out_mods = arch.get("output_modalities")
                            if isinstance(out_mods, list) and out_mods and out_mods != ["text"]:
                                continue
                        filtered.append(mid)
                    models = _dedupe(filtered if filtered else raw_ids, limit=80)
                if models:
                    return models, None

        # Ollama fallback: `/api/tags` when `/v1/models` is unavailable
        if provider_key == "ollama":
            parsed = urlparse(url)
            origin = f"{parsed.scheme}://{parsed.netloc}"
            tags_resp = client.get(f"{origin}/api/tags")
            if tags_resp.status_code == 200:
                tags_data = tags_resp.json()
                tag_models = [
                    str(m.get("name"))
                    for m in tags_data.get("models", [])
                    if isinstance(m, dict) and m.get("name")
                ]
                if tag_models:
                    return _dedupe(tag_models, limit=50), None

        if resp.status_code in {401, 403}:
            return [], f"官方接口鉴权失败 (HTTP {resp.status_code})，已回退到公开目录"
        return [], f"官方接口返回 HTTP {resp.status_code}"
    except Exception as exc:
        return [], f"直连服务失败: {exc}"
    finally:
        if close_after:
            client.close()


def _fetch_agy_cli_models(cli_command: str = "agy") -> tuple[list[str], str | None]:
    """Query live available models from local Google Antigravity CLI (`agy models`)."""
    import shutil

    from mimisub.platform_utils import resolve_cli_binary, run_subprocess

    binary = resolve_cli_binary(cli_command or "agy")
    if not binary or (not Path(binary).is_file() and shutil.which(binary) is None):
        return [], "未检测到本机 agy 命令，已使用内置推荐列表"
    try:
        proc = run_subprocess([binary, "models"], timeout=15.0)
        if proc.returncode != 0:
            return [], f"agy models 返回异常 (code={proc.returncode})"
        raw = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", proc.stdout or "")
        slugs: list[str] = []
        for line in raw.splitlines():
            # Strip carriage-return spinner frames before the real table row
            clean = line.rsplit("\r", 1)[-1].strip()
            if not clean or clean.startswith(("Fetching", "Available", "Model", "-")):
                continue
            token = clean.split()[0]
            if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{2,}", token):
                slugs.append(token)
        if slugs:
            return _dedupe(["auto", *slugs], limit=60), None
        return [], "agy models 未返回可用模型"
    except Exception as exc:
        return [], f"调用 agy models 失败: {exc}"


def _prepend_provider_aliases(provider_key: str, models: list[str]) -> list[str]:
    if provider_key in {"antigravity_cli", "codex_cli"}:
        return _dedupe(["auto", *models], limit=60)
    if provider_key == "claude_cli":
        return _dedupe(["auto", "sonnet", "opus", "haiku", *models], limit=60)
    if provider_key == "deepseek":
        return _dedupe([*models, "deepseek-chat", "deepseek-reasoner"], limit=40)
    return _dedupe(models, limit=80)


def discover_llm_models(
    config: TranslatorConfig,
    *,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
    http_client: httpx.Client | None = None,
) -> ModelDiscoveryResult:
    """Discover the freshest available LLM models for the configured provider."""
    provider = config.provider
    preset = LLM_PRESETS.get(provider)
    warning: str | None = None

    # 0. Local Antigravity CLI (`agy models`) live model query
    if provider == "antigravity_cli" and config.mode == ExecutionMode.CLI:
        agy_models, agy_warn = _fetch_agy_cli_models(config.cli_command or "agy")
        if agy_models:
            return ModelDiscoveryResult(
                models=agy_models,
                source="local_server",
                source_label="Antigravity CLI 实时拉取",
                fetched_at=time.time(),
            )
        warning = agy_warn

    # 1. Local LLM server (Ollama / LM Studio / SakuraLLM)
    if config.mode == ExecutionMode.LOCAL:
        models, warn = _fetch_openai_compatible_models(
            config.base_url,
            config.api_key,
            kind="llm",
            provider_key=provider,
            http_client=http_client,
        )
        if models:
            return ModelDiscoveryResult(
                models=models,
                source="local_server",
                source_label="本机服务实时拉取",
                fetched_at=time.time(),
            )
        warning = warn

    # 2. Direct provider `/models` API (OpenRouter is public; others when API key or localhost)
    elif config.mode == ExecutionMode.API:
        api_key = resolve_api_key(
            config.api_key,
            env_var=config.api_key_env,
            fallback_env="MIMISUB_LLM_API_KEY",
        )
        can_query_direct = bool(
            api_key
            or provider == "openrouter"
            or _is_local_url(config.base_url)
        )
        if can_query_direct and config.base_url:
            models, warn = _fetch_openai_compatible_models(
                config.base_url,
                api_key,
                kind="llm",
                provider_key=provider,
                http_client=http_client,
            )
            if models:
                models = _prepend_provider_aliases(provider, models)
                return ModelDiscoveryResult(
                    models=models,
                    source="provider_api",
                    source_label="官方 API 实时拉取",
                    fetched_at=time.time(),
                )
            warning = warn

    # 3. Live official catalog (`models.dev/api.json`) — works for CLIs & keyless API browsing
    catalog_keys = _LLM_CATALOG_MAP.get(provider)
    if catalog_keys:
        catalog, fetched_at, cat_warn = _load_models_dev_catalog(
            cache_dir=cache_dir,
            force_refresh=force_refresh,
            http_client=http_client,
        )
        if catalog:
            cat_models = _extract_catalog_models(catalog, catalog_keys, kind="llm")
            if cat_models:
                cat_models = _prepend_provider_aliases(provider, cat_models)
                return ModelDiscoveryResult(
                    models=cat_models,
                    source="official_catalog",
                    source_label="官方目录实时同步",
                    fetched_at=fetched_at,
                    warning=warning or cat_warn,
                )
        if cat_warn and not warning:
            warning = cat_warn

    # 4. Built-in offline fallback
    fallback = list(preset.suggested_models) if preset else []
    if preset and preset.model and preset.model not in fallback:
        fallback.insert(0, preset.model)
    return ModelDiscoveryResult(
        models=_dedupe(fallback, limit=40),
        source="builtin_fallback",
        source_label="离线内置列表",
        warning=warning,
    )


def discover_asr_models(
    config: ASRConfig,
    *,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
    http_client: httpx.Client | None = None,
) -> ModelDiscoveryResult:
    """Discover the freshest available ASR models for the configured provider."""
    provider = config.provider
    preset = ASR_PRESETS.get(provider)
    warning: str | None = None

    # Local Whisper uses curated HuggingFace model repos (no HTTP /models endpoint)
    if config.mode == ExecutionMode.LOCAL:
        fallback = list(preset.suggested_models) if preset else []
        if preset and preset.model and preset.model not in fallback:
            fallback.insert(0, preset.model)
        return ModelDiscoveryResult(
            models=_dedupe(fallback, limit=20),
            source="builtin_fallback",
            source_label="本地推荐模型",
        )

    # 1. Direct ASR API `/models` when API key is configured or localhost
    api_key = resolve_api_key(
        config.api_key,
        env_var=config.api_key_env,
        fallback_env="MIMISUB_ASR_API_KEY",
    )
    if (api_key or _is_local_url(config.api_base_url)) and config.api_base_url:
        models, warn = _fetch_openai_compatible_models(
            config.api_base_url,
            api_key,
            kind="asr",
            provider_key=provider,
            http_client=http_client,
        )
        if models:
            return ModelDiscoveryResult(
                models=models,
                source="provider_api",
                source_label="官方 API 实时拉取",
                fetched_at=time.time(),
            )
        warning = warn

    # 2. Live official catalog (`models.dev/api.json`)
    catalog_keys = _ASR_CATALOG_MAP.get(provider)
    if catalog_keys:
        catalog, fetched_at, cat_warn = _load_models_dev_catalog(
            cache_dir=cache_dir,
            force_refresh=force_refresh,
            http_client=http_client,
        )
        if catalog:
            cat_models = _extract_catalog_models(catalog, catalog_keys, kind="asr")
            if cat_models:
                # Preserve curated ASR endpoints (e.g. whisper-1 / SenseVoiceSmall) if omitted
                merged = _dedupe(
                    [*cat_models, *(list(preset.suggested_models) if preset else [])],
                    limit=30,
                )
                return ModelDiscoveryResult(
                    models=merged,
                    source="official_catalog",
                    source_label="官方目录实时同步",
                    fetched_at=fetched_at,
                    warning=warning or cat_warn,
                )
        if cat_warn and not warning:
            warning = cat_warn

    # 3. Built-in offline fallback
    fallback = list(preset.suggested_models) if preset else []
    if preset and preset.model and preset.model not in fallback:
        fallback.insert(0, preset.model)
    return ModelDiscoveryResult(
        models=_dedupe(fallback, limit=20),
        source="builtin_fallback",
        source_label="离线内置列表",
        warning=warning,
    )
