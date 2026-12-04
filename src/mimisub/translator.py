"""Context-aware LLM subtitle translator (Ollama / llama.cpp / Cloud OpenAI-compatible APIs)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol

import httpx

from mimisub.models import (
    CancelCheck,
    ExecutionMode,
    GlossaryEntry,
    PromptPreset,
    SubtitleSegment,
    TranslatorConfig,
)
from mimisub.platform_utils import resolve_cli_binary, run_subprocess
from mimisub.providers import LLM_PRESETS, resolve_api_key


class TranslationError(RuntimeError):
    """Raised when LLM subtitle translation fails."""


class FatalTranslationError(TranslationError):
    """Raised on non-retryable client/auth/model errors (400/401/403/404/422)."""


class TranslatorBackend(Protocol):
    """Protocol implemented by subtitle translators."""

    def translate_segments(
        self,
        segments: list[SubtitleSegment],
        glossary: list[GlossaryEntry] | None = None,
        existing_translations: dict[int, str] | None = None,
        on_batch_done: Callable[[dict[int, str]], None] | None = None,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[SubtitleSegment]: ...


DEFAULT_GENERAL_SYSTEM_PROMPT = (
    "你是一位资深的日本动漫字幕组翻译，擅长将日语动漫台词翻译成自然、地道、贴合角色语气的简体中文。\n"
    "翻译要求：\n"
    "1. 结合前后文准确判断主语、人称代词和角色关系，保持口吻连贯。\n"
    "2. 严格遵守给出的专有名词术语表。\n"
    "3. 译文简洁易读，符合中文字幕习惯，不要添加额外解释或注释。\n"
    '4. 必须严格输出 JSON 对象，格式为 {"translations": [{"id": 编号, "zh": "中文译文"}, ...]}，'
    "数量和 id 必须与输入完全一致。"
)

DEFAULT_SAKURA_SYSTEM_PROMPT = (
    "你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，不擅自添加原文中没有的代词。"
)

GLOSSARY_EXTRACTION_SYSTEM_PROMPT = (
    "你是日本动漫字幕校对专家。请从提供的日文动漫台词中提取反复出现或关键的专有名词"
    "（角色人名、昵称、组织、地名、魔法/技能招式、世界观设定词），"
    "给出推荐简体中文译名和简短备注。\n"
    '请严格返回 JSON：{"entries": [{"src": "日文原词", "dst": "简体中文译名", '
    '"note": "角色/性别/设定备注"}]}。'
    "不要包含普通日常词汇，最多返回 30 条最关键的专有名词。"
)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_NUMBERED_LINE_RE = re.compile(r"^\s*(?:\[(\d+)\]|(\d+)[.、:：])\s*(.+?)\s*$")
_KATAKANA_TERM_RE = re.compile(r"[\u30a1-\u30fa\u30fc]{3,}")
_FATAL_HTTP_CODES = {400, 401, 403, 404, 422}


def _sleep_cancelable(seconds: float, cancel_check: CancelCheck | None = None) -> None:
    if cancel_check is None:
        time.sleep(max(0.0, seconds))
        return
    remaining = max(0.0, seconds)
    while remaining > 0:
        if cancel_check():
            raise InterruptedError("用户取消了翻译任务")
        chunk = min(0.1, remaining)
        time.sleep(chunk)
        remaining -= chunk


def strip_thinking_tags(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks emitted by thinking-enabled models."""
    cleaned = _THINK_TAG_RE.sub("", text)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def filter_relevant_glossary(
    glossary: list[GlossaryEntry],
    batch: list[SubtitleSegment],
    context: list[SubtitleSegment],
    lookahead: list[SubtitleSegment] | None = None,
    max_unfiltered: int = 25,
) -> list[GlossaryEntry]:
    """Select glossary entries relevant to the current batch (or all if glossary is compact)."""
    if not glossary:
        return []
    if len(glossary) <= max_unfiltered:
        return glossary
    combined_text = "\n".join(seg.text_ja for seg in (*context, *batch, *(lookahead or ())))
    return [entry for entry in glossary if entry.src in combined_text]


LANGUAGE_DISPLAY_NAMES: dict[str, str] = {
    "auto": "the source language",
    "ja": "Japanese",
    "zh": "Simplified Chinese",
    "zh-cn": "Simplified Chinese (简体中文)",
    "zh-tw": "Traditional Chinese (繁體中文)",
    "en": "English",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "ru": "Russian",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
    "it": "Italian",
    "ar": "Arabic",
}


def _is_default_ja_to_zh_cn(config: TranslatorConfig) -> bool:
    src = (config.source_language or "auto").strip().lower()
    dst = (config.target_language or "zh-CN").strip().lower()
    return src in {"", "auto", "ja", "jp", "jpn"} and dst in {"", "zh", "zh-cn", "zh_cn", "zh-hans"}


def _language_label(code: str) -> str:
    cleaned = (code or "").strip()
    if not cleaned:
        return "Simplified Chinese (简体中文)"
    return LANGUAGE_DISPLAY_NAMES.get(cleaned.lower(), cleaned)


def build_general_system_prompt(config: TranslatorConfig) -> str:
    """Return the system prompt tailored to the configured source/target languages."""
    if config.custom_system_prompt:
        return config.custom_system_prompt
    if _is_default_ja_to_zh_cn(config):
        return DEFAULT_GENERAL_SYSTEM_PROMPT

    src_code = (config.source_language or "auto").strip().lower()
    src_phrase = (
        "the original spoken dialogue"
        if src_code in {"", "auto"}
        else f"{_language_label(src_code)} dialogue"
    )
    dst_label = _language_label(config.target_language)
    return (
        f"You are an expert anime & media subtitle translator specializing in translating "
        f"{src_phrase} into natural, idiomatic {dst_label} subtitles.\n"
        "Requirements:\n"
        "1. Use surrounding context to infer speakers, pronouns, tone, and honorifics accurately.\n"
        "2. Strictly follow any provided proper-noun glossary entries.\n"
        f"3. Keep each line concise, expressive, and natural for {dst_label} viewers; "
        "do not add extra notes or explanations.\n"
        '4. Return STRICT JSON only: '
        '{"translations": [{"id": <integer>, "text": "<translation>"}, ...]}, '
        "preserving the exact item count and id values from the input."
    )


def build_messages(
    batch: list[SubtitleSegment],
    context: list[SubtitleSegment],
    glossary: list[GlossaryEntry],
    config: TranslatorConfig,
    lookahead: list[SubtitleSegment] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages tailored to `general` or `sakura` with preceding & lookahead context."""
    next_lines = lookahead or []
    relevant_glossary = filter_relevant_glossary(glossary, batch, context, next_lines)

    if config.prompt_preset == PromptPreset.SAKURA:
        system_prompt = config.custom_system_prompt or DEFAULT_SAKURA_SYSTEM_PROMPT
        parts: list[str] = []
        if relevant_glossary:
            dict_lines = [
                f"{e.src}->{e.dst}" + (f" #{e.note}" if e.note else "")
                for e in relevant_glossary
            ]
            parts.append("根据以下术语表（可以补充）：\n" + "\n".join(dict_lines))
        if context:
            ctx_lines = [
                f"{s.text_ja} => {s.text_zh}" if s.text_zh else s.text_ja
                for s in context
                if s.text_ja or s.text_zh
            ]
            if ctx_lines:
                parts.append("前文参考（无需重新翻译）：\n" + "\n".join(ctx_lines))
        ja_block = "\n".join(seg.text_ja for seg in batch)
        parts.append(
            f"将下面的日文逐行翻译成中文，保持严格一一对应的 {len(batch)} 行输出，"
            f"不要合并或拆分行：\n{ja_block}"
        )
        if next_lines:
            la_lines = [s.text_ja for s in next_lines if s.text_ja]
            if la_lines:
                parts.append("后文参考（仅用于理解语义，不要输出）：\n" + "\n".join(la_lines))
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    # General LLM preset (Qwen3 / Qwen2.5 / Gemma / DeepSeek / Gemini / OpenAI-compatible)
    default_zh_mode = _is_default_ja_to_zh_cn(config)
    system_prompt = build_general_system_prompt(config)
    if config.disable_thinking and "qwen3" in config.model.lower():
        if "/no_think" not in system_prompt:
            system_prompt = system_prompt + "\n/no_think"

    parts = []
    if relevant_glossary:
        g_lines = [
            f"- {e.src} -> {e.dst}" + (f" ({e.note})" if e.note else "")
            for e in relevant_glossary
        ]
        header = "【术语表】" if default_zh_mode else "[Glossary]"
        parts.append(f"{header}\n" + "\n".join(g_lines))

    if context:
        if default_zh_mode:
            ctx_lines = [
                (
                    f"[{s.index}] 原文: {s.text_ja} | 译文: {s.text_zh}"
                    if s.text_zh
                    else f"[{s.index}] 原文: {s.text_ja}"
                )
                for s in context
                if s.text_ja or s.text_zh
            ]
            if ctx_lines:
                parts.append("【前文上下文（仅作参考，不要输出）】\n" + "\n".join(ctx_lines))
        else:
            ctx_lines = [
                (
                    f"[{s.index}] Source: {s.text_ja} | Translation: {s.text_zh}"
                    if s.text_zh
                    else f"[{s.index}] Source: {s.text_ja}"
                )
                for s in context
                if s.text_ja or s.text_zh
            ]
            if ctx_lines:
                parts.append(
                    "[Preceding Context (reference only, do NOT output)]\n" + "\n".join(ctx_lines)
                )

    if default_zh_mode:
        payload_items = [{"id": seg.index, "ja": seg.text_ja} for seg in batch]
        parts.append(
            "【待翻译台词】\n"
            + json.dumps(payload_items, ensure_ascii=False, indent=2)
            + '\n\n请严格返回 JSON：{"translations": [{"id": 编号, "zh": "译文"}, ...]}'
        )
    else:
        dst_label = _language_label(config.target_language)
        payload_items = [{"id": seg.index, "src": seg.text_ja} for seg in batch]
        parts.append(
            f"[Lines to translate into {dst_label}]\n"
            + json.dumps(payload_items, ensure_ascii=False, indent=2)
            + "\n\nReturn STRICT JSON only: "
            + '{"translations": [{"id": <id>, "text": "<translation>"}, ...]}'
        )

    if next_lines:
        if default_zh_mode:
            la_lines = [f"[{s.index}] 原文: {s.text_ja}" for s in next_lines if s.text_ja]
            if la_lines:
                parts.append("【后文参考（仅用于衔接断句，不要输出）】\n" + "\n".join(la_lines))
        else:
            la_lines = [f"[{s.index}] Source: {s.text_ja}" for s in next_lines if s.text_ja]
            if la_lines:
                parts.append(
                    "[Following Context (reference only, do NOT output)]\n" + "\n".join(la_lines)
                )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_translation_response(
    raw_content: str,
    batch: list[SubtitleSegment],
    preset: PromptPreset,
) -> dict[int, str] | None:
    """Parse LLM response into `{segment_index: zh_text}` or return None if misaligned."""
    cleaned = strip_thinking_tags(raw_content)
    if not cleaned:
        return None

    expected_ids = [seg.index for seg in batch]
    expected_set = set(expected_ids)

    # 1. Try JSON extraction first
    json_candidate = cleaned
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        json_candidate = fence_match.group(1).strip()

    parsed_json = _try_parse_json(json_candidate)
    if parsed_json is not None:
        mapped = _extract_id_map_from_json(parsed_json, expected_ids)
        if mapped and set(mapped.keys()) == expected_set:
            return mapped

    # 2. Try numbered lines: `[1] 译文` or `1. 译文`
    numbered: dict[int, str] = {}
    for line in cleaned.splitlines():
        m = _NUMBERED_LINE_RE.match(line)
        if m:
            idx = int(m.group(1) or m.group(2))
            if idx in expected_set:
                numbered[idx] = m.group(3).strip()
    if len(numbered) == len(expected_ids):
        return numbered

    # 3. Line-by-line mapping (primary format for SakuraLLM, fallback for single-line batches)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if len(lines) == len(expected_ids):
        return {seg.index: line for seg, line in zip(batch, lines, strict=True)}

    if preset == PromptPreset.SAKURA and len(batch) == 1 and lines:
        return {batch[0].index: " ".join(lines)}

    if len(batch) == 1 and lines:
        candidate = lines[-1]
        if candidate.lower() not in {"none", "null", "undefined"}:
            return {batch[0].index: candidate}

    return None


def _try_parse_json(text: str) -> object | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def _extract_id_map_from_json(data: object, expected_ids: list[int]) -> dict[int, str] | None:
    items = None
    if isinstance(data, dict):
        if isinstance(data.get("translations"), list):
            items = data["translations"]
        elif all(str(k).isdigit() for k in data):
            return {int(k): str(v).strip() for k, v in data.items() if str(v).strip()}
    elif isinstance(data, list):
        items = data

    if not isinstance(items, list):
        return None

    result: dict[int, str] = {}
    for pos, item in enumerate(items):
        if isinstance(item, dict):
            raw_id = item.get("id", item.get("index"))
            raw_zh = item.get("zh", item.get("text", item.get("translation")))
            if raw_zh is None:
                continue
            if raw_id is not None and str(raw_id).isdigit():
                result[int(raw_id)] = str(raw_zh).strip()
            elif pos < len(expected_ids):
                result[expected_ids[pos]] = str(raw_zh).strip()
        elif isinstance(item, str) and pos < len(expected_ids):
            result[expected_ids[pos]] = item.strip()
    return result


class OpenAICompatibleTranslator:
    """Translates subtitle batches via OpenAI-compatible APIs (Ollama / llama.cpp / Cloud)."""

    def __init__(
        self,
        config: TranslatorConfig,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._external_client = http_client
        self._json_mode_supported = bool(
            config.json_mode and config.prompt_preset == PromptPreset.GENERAL
        )

    def _resolved_api_key(self) -> str:
        return resolve_api_key(
            self.config.api_key,
            env_var=self.config.api_key_env,
            fallback_env="MIMISUB_LLM_API_KEY",
        )

    def _get_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        headers = {"Content-Type": "application/json"}
        api_key = self._resolved_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return httpx.Client(
            base_url=self.config.base_url.rstrip("/"),
            headers=headers,
            timeout=self.config.timeout_sec,
        )

    def test_connection(self) -> tuple[bool, str, list[str]]:
        """Check connectivity to the configured LLM server and list available models."""
        api_key = self._resolved_api_key()
        if (
            self.config.mode == ExecutionMode.API
            and not api_key
            and self._external_client is None
        ):
            env_hint = self.config.api_key_env or "MIMISUB_LLM_API_KEY"
            return False, f"未填写云端 LLM API Key（也可设置环境变量 {env_hint}）", []

        client = self._get_client()
        close_after = self._external_client is None
        try:
            resp = client.get("/models")
            if resp.status_code == 200:
                data = resp.json()
                models = [
                    str(m.get("id")).removeprefix("models/")
                    for m in data.get("data", [])
                    if isinstance(m, dict) and m.get("id")
                ]
                return True, f"连接成功，检测到 {len(models)} 个可用模型", models
            if resp.status_code in {401, 403}:
                return False, f"鉴权失败 (HTTP {resp.status_code})，请检查 API Key", []
            return False, f"服务返回状态码 {resp.status_code}: {resp.text[:200]}", []
        except Exception as exc:
            return False, f"无法连接到 {self.config.base_url}: {exc}", []
        finally:
            if close_after:
                client.close()

    def _request_completion(
        self,
        client: httpx.Client,
        messages: list[dict[str, str]],
        cancel_check: CancelCheck | None = None,
        allow_json_mode: bool = True,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": False,
        }
        if allow_json_mode and self._json_mode_supported:
            payload["response_format"] = {"type": "json_object"}

        for net_attempt in range(3):
            if cancel_check and cancel_check():
                raise InterruptedError("用户取消了翻译任务")

            resp = client.post("/chat/completions", json=payload)

            # Auto-fallback if provider rejects `response_format: json_object`
            if (
                resp.status_code == 400
                and "response_format" in payload
                and "response_format" in resp.text.lower()
            ):
                self._json_mode_supported = False
                payload.pop("response_format", None)
                continue

            if resp.status_code == 429 or resp.status_code in {500, 502, 503, 504}:
                if net_attempt < 2:
                    retry_after = resp.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else float(2 ** (net_attempt + 1))
                    )
                    _sleep_cancelable(min(delay, 30.0), cancel_check)
                    continue
                raise TranslationError(
                    f"LLM 服务限流或暂时不可用 (HTTP {resp.status_code}): {resp.text[:400]}"
                )

            if resp.status_code in _FATAL_HTTP_CODES:
                raise FatalTranslationError(
                    f"LLM 接口请求被拒绝 (HTTP {resp.status_code})，请检查 API Key / 模型名 / "
                    f"地址：{resp.text[:400]}"
                )

            if resp.status_code >= 400:
                raise TranslationError(
                    f"LLM 接口请求失败 (HTTP {resp.status_code}): {resp.text[:400]}"
                )

            data = resp.json()
            try:
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise TranslationError(f"LLM 响应格式异常: {data}") from exc

            if content is None or not str(content).strip():
                raise TranslationError("LLM 返回了空响应内容（可能触发了内容过滤或思考截断）")
            return str(content)

        raise TranslationError("LLM 接口多次限流或无响应")

    def _translate_batch_recursive(
        self,
        client: httpx.Client,
        batch: list[SubtitleSegment],
        context: list[SubtitleSegment],
        glossary: list[GlossaryEntry],
        cancel_check: CancelCheck | None,
        lookahead: list[SubtitleSegment] | None = None,
    ) -> dict[int, str]:
        if cancel_check and cancel_check():
            raise InterruptedError("用户取消了翻译任务")

        messages = build_messages(batch, context, glossary, self.config, lookahead=lookahead)
        last_error: str = ""

        for attempt in range(self.config.max_retries + 1):
            if cancel_check and cancel_check():
                raise InterruptedError("用户取消了翻译任务")
            try:
                raw = self._request_completion(client, messages, cancel_check=cancel_check)
                parsed = parse_translation_response(raw, batch, self.config.prompt_preset)
                if parsed is not None:
                    return parsed
                last_error = f"输出行数或编号不匹配（期望 {len(batch)} 条）"
            except FatalTranslationError:
                # Never retry or bisect fatal auth/model errors (400/401/403/404)
                raise
            except TranslationError as exc:
                last_error = str(exc)
            except httpx.HTTPError as exc:
                last_error = f"网络/连接错误: {exc}"

            if attempt < self.config.max_retries:
                continue

        # Fallback: split batch in half to isolate problematic lines
        if len(batch) > 1:
            mid = len(batch) // 2
            left = batch[:mid]
            right = batch[mid:]
            la_limit = self.config.lookahead_lines
            left_lookahead = (right + (lookahead or []))[:la_limit] if la_limit else []
            left_map = self._translate_batch_recursive(
                client, left, context, glossary, cancel_check, lookahead=left_lookahead
            )
            updated_left = [
                seg.model_copy(update={"text_zh": left_map.get(seg.index, "")}) for seg in left
            ]
            ctx_limit = self.config.context_lines
            new_context = (context + updated_left)[-ctx_limit:] if ctx_limit else []
            right_map = self._translate_batch_recursive(
                client, right, new_context, glossary, cancel_check, lookahead=lookahead
            )
            return {**left_map, **right_map}

        raise TranslationError(f"字幕 #{batch[0].index} 翻译失败: {last_error}")

    def translate_single(
        self,
        target: SubtitleSegment,
        context: list[SubtitleSegment],
        lookahead: list[SubtitleSegment],
        glossary: list[GlossaryEntry] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> str:
        """Translate a single target segment with preceding & following context."""
        client = self._get_client()
        close_after = self._external_client is None
        try:
            mapped = self._translate_batch_recursive(
                client=client,
                batch=[target],
                context=context,
                glossary=glossary or [],
                cancel_check=cancel_check,
                lookahead=lookahead,
            )
            return mapped.get(target.index, "").strip()
        finally:
            if close_after:
                client.close()

    def translate_segments(
        self,
        segments: list[SubtitleSegment],
        glossary: list[GlossaryEntry] | None = None,
        existing_translations: dict[int, str] | None = None,
        on_batch_done: Callable[[dict[int, str]], None] | None = None,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[SubtitleSegment]:
        if not segments:
            return []

        glossary_list = glossary or []
        translated_map: dict[int, str] = dict(existing_translations or {})
        total = len(segments)
        batch_size = self.config.batch_size
        la_lines = self.config.lookahead_lines

        results: list[SubtitleSegment] = [
            seg.model_copy(update={"text_zh": translated_map.get(seg.index, seg.text_zh)})
            for seg in segments
        ]

        # Build list of untranslated batches
        batch_groups: list[list[int]] = []
        pos = 0
        while pos < total:
            while pos < total and translated_map.get(results[pos].index):
                pos += 1
            if pos >= total:
                break
            indices: list[int] = []
            cursor = pos
            while cursor < total and len(indices) < batch_size:
                if not translated_map.get(results[cursor].index):
                    indices.append(cursor)
                cursor += 1
            batch_groups.append(indices)
            pos = cursor

        if not batch_groups:
            return results

        client = self._get_client()
        close_after = self._external_client is None
        concurrency = max(1, min(int(self.config.max_concurrency), len(batch_groups)))

        try:
            if concurrency == 1:
                for batch_indices in batch_groups:
                    if cancel_check and cancel_check():
                        raise InterruptedError("用户取消了翻译任务")

                    batch = [results[i] for i in batch_indices]
                    ctx_start = max(0, batch_indices[0] - self.config.context_lines)
                    context = (
                        results[ctx_start : batch_indices[0]]
                        if self.config.context_lines > 0
                        else []
                    )
                    last_idx = batch_indices[-1]
                    lookahead = (
                        results[last_idx + 1 : last_idx + 1 + la_lines] if la_lines > 0 else []
                    )

                    if on_progress:
                        done_count = sum(1 for s in results if translated_map.get(s.index))
                        msg = (
                            f"正在翻译第 {batch[0].index}~{batch[-1].index} / {total} 句 "
                            f"({self.config.model})..."
                        )
                        on_progress(done_count / total, msg)

                    batch_map = self._translate_batch_recursive(
                        client=client,
                        batch=batch,
                        context=context,
                        glossary=glossary_list,
                        cancel_check=cancel_check,
                        lookahead=lookahead,
                    )

                    for i in batch_indices:
                        seg = results[i]
                        zh = batch_map.get(seg.index, "").strip()
                        results[i] = seg.model_copy(update={"text_zh": zh})
                        translated_map[seg.index] = zh

                    if on_batch_done:
                        on_batch_done(translated_map)

                    done_count = sum(1 for s in results if translated_map.get(s.index))
                    if on_progress:
                        on_progress(
                            min(1.0, done_count / total),
                            f"已翻译 {done_count} / {total} 句",
                        )
            else:
                # Concurrent cloud batch execution (each worker gets raw JA preceding + lookahead)
                lock = threading.Lock()
                if on_progress:
                    done_count = sum(1 for s in results if translated_map.get(s.index))
                    on_progress(
                        done_count / total,
                        f"正在并发翻译（{concurrency} 路 · {self.config.model}）...",
                    )

                def _worker(batch_indices: list[int]) -> tuple[list[int], dict[int, str]]:
                    batch = [results[i] for i in batch_indices]
                    ctx_start = max(0, batch_indices[0] - self.config.context_lines)
                    with lock:
                        context = (
                            list(results[ctx_start : batch_indices[0]])
                            if self.config.context_lines > 0
                            else []
                        )
                    last_idx = batch_indices[-1]
                    lookahead = (
                        results[last_idx + 1 : last_idx + 1 + la_lines] if la_lines > 0 else []
                    )
                    mapped = self._translate_batch_recursive(
                        client=client,
                        batch=batch,
                        context=context,
                        glossary=glossary_list,
                        cancel_check=cancel_check,
                        lookahead=lookahead,
                    )
                    return batch_indices, mapped

                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(_worker, grp) for grp in batch_groups]
                    for fut in as_completed(futures):
                        batch_indices, batch_map = fut.result()
                        with lock:
                            for i in batch_indices:
                                seg = results[i]
                                zh = batch_map.get(seg.index, "").strip()
                                results[i] = seg.model_copy(update={"text_zh": zh})
                                translated_map[seg.index] = zh
                            snapshot = dict(translated_map)
                            done_count = sum(1 for s in results if translated_map.get(s.index))
                        if on_batch_done:
                            on_batch_done(snapshot)
                        if on_progress:
                            on_progress(
                                min(1.0, done_count / total),
                                f"已并发翻译 {done_count} / {total} 句",
                            )
        finally:
            if close_after:
                client.close()

        return results


class CLIAgentTranslator:
    """Translates subtitle batches via local official AI CLIs (`agy`, `codex`, `claude`).

    Reuses the user's existing official CLI login/subscription cleanly without API keys or
    reverse-engineering tokens. Runs every call inside an isolated empty temp directory so
    coding-agent CLIs never inspect or modify project files.
    """

    _CLI_INSTALL_HINTS: dict[str, str] = {
        "agy": "安装 Google Antigravity CLI (https://antigravity.google) 并运行 `agy` 完成登录",
        "codex": "npm i -g @openai/codex && codex login（使用 ChatGPT 订阅账号登录）",
        "claude": "npm i -g @anthropic-ai/claude-code && claude（完成 Claude 订阅登录）",
    }

    _SHORT_INSTRUCTION = (
        "请严格按照标准输入中的要求完成动漫字幕翻译，只输出要求的 JSON 或译文结果，"
        "不要调用任何工具、不要读写本地文件、不要输出额外说明。"
    )

    def __init__(self, config: TranslatorConfig) -> None:
        self.config = config

    def _cli_kind(self) -> str:
        prov = (self.config.provider or "").lower()
        if "codex" in prov:
            return "codex"
        if "claude" in prov:
            return "claude"
        if "antigravity" in prov or prov == "agy":
            return "agy"
        cmd_name = Path(self.config.cli_command or "agy").stem.lower()
        if "codex" in cmd_name:
            return "codex"
        if "claude" in cmd_name:
            return "claude"
        return "agy"

    def _binary_name(self) -> str:
        kind = self._cli_kind()
        return (self.config.cli_command or kind).strip() or kind

    def _resolve_binary(self) -> tuple[str, bool]:
        configured = self._binary_name()
        resolved = resolve_cli_binary(configured)
        exists = bool(resolved) and (
            Path(resolved).is_file() or shutil.which(resolved) is not None
        )
        return resolved, exists

    def _effective_model(self) -> str | None:
        model = (self.config.model or "").strip()
        if not model or model.lower() in {"auto", "default"}:
            return None
        return model

    def _suggested_models(self) -> list[str]:
        preset = LLM_PRESETS.get(self.config.provider)
        if preset and preset.suggested_models:
            return list(preset.suggested_models)
        return []

    def test_connection(self) -> tuple[bool, str, list[str]]:
        """Check whether the configured official AI CLI is installed and runnable."""
        kind = self._cli_kind()
        binary, exists = self._resolve_binary()
        if not exists:
            hint = self._CLI_INSTALL_HINTS.get(kind, f"请确保 `{binary}` 已安装并加入 PATH")
            return False, f"未检测到本机 `{binary}` 命令。安装方式：{hint}", []

        try:
            proc = run_subprocess([binary, "--version"], timeout=10.0)
            ver = (proc.stdout or proc.stderr or "").strip().splitlines()
            ver_line = ver[0][:80] if ver else binary
            if proc.returncode == 0:
                model_note = self._effective_model() or "CLI 默认自动路由"
                return (
                    True,
                    f"已检测到 {kind} CLI ({ver_line})，将复用本机登录态（模型：{model_note}）",
                    self._suggested_models(),
                )
            return False, f"`{binary} --version` 返回异常 (code={proc.returncode}): {ver_line}", []
        except Exception as exc:
            return False, f"无法执行 `{binary}`: {exc}", []

    @staticmethod
    def _format_cli_stdin(messages: list[dict[str, str]]) -> str:
        blocks: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            if role == "system":
                blocks.append(f"【系统指令】\n{content}")
            else:
                blocks.append(content)
        return "\n\n".join(blocks)

    def _build_command(
        self, binary: str, kind: str, model: str | None, out_file: Path
    ) -> list[str]:
        if kind == "agy":
            cmd = [
                binary,
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
                "--disable-slash-commands",
            ]
            if model:
                cmd.extend(["--model", model])
            return cmd

        if kind == "codex":
            cmd = [
                binary,
                "exec",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-o",
                str(out_file),
            ]
            if model:
                cmd.extend(["--model", model])
            cmd.append("-")
            return cmd

        if kind == "claude":
            cmd = [binary, "-p", self._SHORT_INSTRUCTION, "--output-format", "text"]
            if model:
                cmd.extend(["--model", model])
            return cmd

        # Default: Google Antigravity CLI (`agy`)
        cmd = [
            binary,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
        ]
        if model:
            cmd.extend(["--model", model])
        return cmd

    def complete_messages(
        self,
        messages: list[dict[str, str]],
        cancel_check: CancelCheck | None = None,
    ) -> str:
        """Execute one non-interactive CLI turn inside an isolated empty temp directory."""
        kind = self._cli_kind()
        binary, exists = self._resolve_binary()
        if not exists:
            hint = self._CLI_INSTALL_HINTS.get(kind, f"请安装 `{binary}`")
            raise FatalTranslationError(f"未找到本机 `{binary}` CLI。请先安装并登录：{hint}")

        prompt_stdin = self._format_cli_stdin(messages)
        if kind == "agy":
            full_prompt = f"{self._SHORT_INSTRUCTION}\n\n{prompt_stdin}"
            cli_input = (
                json.dumps(
                    {"event": "user", "message": {"content": full_prompt}},
                    ensure_ascii=False,
                )
                + "\n"
            )
        else:
            cli_input = prompt_stdin

        model = self._effective_model()
        temp_dir = Path(tempfile.mkdtemp(prefix=f"mimisub_{kind}_"))
        out_file = temp_dir / "last_message.txt"

        try:
            cmd = self._build_command(binary, kind, model, out_file)
            try:
                proc = run_subprocess(
                    cmd,
                    cwd=temp_dir,
                    timeout=self.config.timeout_sec,
                    cancel_check=cancel_check,
                    input_text=cli_input,
                )
            except subprocess.TimeoutExpired as exc:
                raise TranslationError(
                    f"{kind} CLI 调用超时（>{self.config.timeout_sec:.0f}s）"
                ) from exc

            if proc.returncode != 0:
                err_text = (proc.stderr or proc.stdout or "").strip()[-500:]
                lower_err = err_text.lower()
                if any(
                    tok in lower_err
                    for tok in (
                        "not logged in",
                        "authentication required",
                        "login",
                        "unauthorized",
                        "unauthenticated",
                        "invalid api key",
                        "invalid model",
                        "unknown model",
                        "model not found",
                        "does not exist",
                    )
                ):
                    raise FatalTranslationError(
                        f"{kind} CLI 登录状态失效或模型不可用 (code={proc.returncode}): {err_text}"
                    )
                raise TranslationError(
                    f"{kind} CLI 执行失败 (code={proc.returncode}): {err_text}"
                )

            if kind == "agy":
                return self._parse_agy_stream_output(proc.stdout or "")

            if kind == "codex" and out_file.exists():
                content = out_file.read_text(encoding="utf-8", errors="replace").strip()
                if content:
                    return content

            output = (proc.stdout or "").strip()
            if not output:
                raise TranslationError(f"{kind} CLI 返回了空输出")
            return output
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    @staticmethod
    def _parse_agy_stream_output(stdout_text: str) -> str:
        """Extract final response (or surface structured error) from `agy` stream-json NDJSON."""
        result_payload: dict[str, Any] | None = None
        deltas: list[str] = []
        for raw_line in stdout_text.splitlines():
            line = raw_line.strip()
            if not line.startswith("{"):
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(evt, dict):
                continue
            ev_type = evt.get("event")
            if ev_type == "result" and isinstance(evt.get("result"), dict):
                result_payload = evt["result"]
            elif ev_type == "step_update" and isinstance(evt.get("step_update"), dict):
                su = evt["step_update"]
                if su.get("step_type") == "agent_response" and su.get("text_delta"):
                    deltas.append(str(su["text_delta"]))

        if result_payload is not None:
            status = str(result_payload.get("status") or "").upper()
            if status and status != "SUCCESS":
                err = str(result_payload.get("error") or status).strip()
                low = err.lower()
                if any(
                    tok in low
                    for tok in (
                        "authentication",
                        "login",
                        "unauthorized",
                        "invalid model",
                        "not recognized",
                    )
                ):
                    raise FatalTranslationError(f"agy CLI 错误 ({status}): {err}")
                raise TranslationError(f"agy CLI 执行失败 ({status}): {err}")
            resp = str(result_payload.get("response") or "").strip()
            if resp:
                return resp

        joined = "".join(deltas).strip()
        if joined:
            return joined
        raise TranslationError("agy CLI 返回了空输出")

    def _translate_batch_recursive(
        self,
        batch: list[SubtitleSegment],
        context: list[SubtitleSegment],
        glossary: list[GlossaryEntry],
        cancel_check: CancelCheck | None,
        lookahead: list[SubtitleSegment] | None = None,
    ) -> dict[int, str]:
        if cancel_check and cancel_check():
            raise InterruptedError("用户取消了翻译任务")

        messages = build_messages(batch, context, glossary, self.config, lookahead=lookahead)
        last_error = ""

        for attempt in range(self.config.max_retries + 1):
            if cancel_check and cancel_check():
                raise InterruptedError("用户取消了翻译任务")
            try:
                raw = self.complete_messages(messages, cancel_check=cancel_check)
                parsed = parse_translation_response(raw, batch, self.config.prompt_preset)
                if parsed is not None:
                    return parsed
                last_error = f"CLI 输出格式或行数不匹配（期望 {len(batch)} 条）"
            except FatalTranslationError:
                raise
            except TranslationError as exc:
                last_error = str(exc)

            if attempt < self.config.max_retries:
                _sleep_cancelable(1.5, cancel_check)

        if len(batch) > 1:
            mid = len(batch) // 2
            left = batch[:mid]
            right = batch[mid:]
            la_limit = self.config.lookahead_lines
            left_la = (right + (lookahead or []))[:la_limit] if la_limit else []
            left_map = self._translate_batch_recursive(
                left, context, glossary, cancel_check, lookahead=left_la
            )
            updated_left = [
                seg.model_copy(update={"text_zh": left_map.get(seg.index, "")}) for seg in left
            ]
            ctx_limit = self.config.context_lines
            new_ctx = (context + updated_left)[-ctx_limit:] if ctx_limit else []
            right_map = self._translate_batch_recursive(
                right, new_ctx, glossary, cancel_check, lookahead=lookahead
            )
            return {**left_map, **right_map}

        raise TranslationError(f"字幕 #{batch[0].index} CLI 翻译失败: {last_error}")

    def translate_single(
        self,
        target: SubtitleSegment,
        context: list[SubtitleSegment],
        lookahead: list[SubtitleSegment],
        glossary: list[GlossaryEntry] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> str:
        mapped = self._translate_batch_recursive(
            batch=[target],
            context=context,
            glossary=glossary or [],
            cancel_check=cancel_check,
            lookahead=lookahead,
        )
        return mapped.get(target.index, "").strip()

    def translate_segments(
        self,
        segments: list[SubtitleSegment],
        glossary: list[GlossaryEntry] | None = None,
        existing_translations: dict[int, str] | None = None,
        on_batch_done: Callable[[dict[int, str]], None] | None = None,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[SubtitleSegment]:
        if not segments:
            return []

        glossary_list = glossary or []
        translated_map: dict[int, str] = dict(existing_translations or {})
        total = len(segments)
        batch_size = self.config.batch_size
        la_lines = self.config.lookahead_lines
        cli_tag = f"{self._cli_kind()}-cli:{self._effective_model() or 'auto'}"

        results: list[SubtitleSegment] = [
            seg.model_copy(update={"text_zh": translated_map.get(seg.index, seg.text_zh)})
            for seg in segments
        ]

        batch_groups: list[list[int]] = []
        pos = 0
        while pos < total:
            while pos < total and translated_map.get(results[pos].index):
                pos += 1
            if pos >= total:
                break
            indices: list[int] = []
            cursor = pos
            while cursor < total and len(indices) < batch_size:
                if not translated_map.get(results[cursor].index):
                    indices.append(cursor)
                cursor += 1
            batch_groups.append(indices)
            pos = cursor

        for batch_indices in batch_groups:
            if cancel_check and cancel_check():
                raise InterruptedError("用户取消了翻译任务")

            batch = [results[i] for i in batch_indices]
            ctx_start = max(0, batch_indices[0] - self.config.context_lines)
            context = (
                results[ctx_start : batch_indices[0]] if self.config.context_lines > 0 else []
            )
            last_idx = batch_indices[-1]
            lookahead = results[last_idx + 1 : last_idx + 1 + la_lines] if la_lines > 0 else []

            if on_progress:
                done_count = sum(1 for s in results if translated_map.get(s.index))
                on_progress(
                    done_count / total,
                    f"正在通过 {cli_tag} 翻译第 {batch[0].index}~{batch[-1].index} / {total} 句...",
                )

            batch_map = self._translate_batch_recursive(
                batch=batch,
                context=context,
                glossary=glossary_list,
                cancel_check=cancel_check,
                lookahead=lookahead,
            )

            for i in batch_indices:
                seg = results[i]
                zh = batch_map.get(seg.index, "").strip()
                results[i] = seg.model_copy(update={"text_zh": zh})
                translated_map[seg.index] = zh

            if on_batch_done:
                on_batch_done(translated_map)

            done_count = sum(1 for s in results if translated_map.get(s.index))
            if on_progress:
                on_progress(
                    min(1.0, done_count / total),
                    f"已翻译 {done_count} / {total} 句 ({cli_tag})",
                )

        return results


def create_translator_backend(
    config: TranslatorConfig,
    http_client: httpx.Client | None = None,
) -> OpenAICompatibleTranslator | CLIAgentTranslator:
    """Factory creating either OpenAI-compatible HTTP translator or Official CLI Agent backend."""
    if config.mode == ExecutionMode.CLI or config.provider in {
        "antigravity_cli",
        "codex_cli",
        "claude_cli",
    }:
        return CLIAgentTranslator(config)
    return OpenAICompatibleTranslator(config, http_client=http_client)


class MockTranslator:
    """Deterministic offline translator for dev/tests without running an LLM."""

    def __init__(self, prefix: str = "【译】") -> None:
        self.prefix = prefix
        self.calls: int = 0

    def translate_segments(
        self,
        segments: list[SubtitleSegment],
        glossary: list[GlossaryEntry] | None = None,
        existing_translations: dict[int, str] | None = None,
        on_batch_done: Callable[[dict[int, str]], None] | None = None,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[SubtitleSegment]:
        self.calls += 1
        glossary_list = glossary or []
        translated_map = dict(existing_translations or {})
        output: list[SubtitleSegment] = []

        for idx, seg in enumerate(segments, start=1):
            if cancel_check and cancel_check():
                raise InterruptedError("任务已取消")
            if seg.index in translated_map and translated_map[seg.index]:
                zh = translated_map[seg.index]
            else:
                text = seg.text_ja
                for entry in glossary_list:
                    text = text.replace(entry.src, entry.dst)
                zh = f"{self.prefix}{text}"
                translated_map[seg.index] = zh
            output.append(seg.model_copy(update={"text_zh": zh}))
            if on_progress:
                ratio = idx / max(1, len(segments))
                on_progress(ratio, f"[MockTranslator] 已翻译 {idx}/{len(segments)}")

        if on_batch_done:
            on_batch_done(translated_map)
        return output


def retranslate_single_segment(
    segments: list[SubtitleSegment],
    target_index: int,
    translator: TranslatorBackend,
    glossary: list[GlossaryEntry] | None = None,
    context_window: int = 6,
    lookahead_window: int = 3,
) -> list[SubtitleSegment]:
    """Re-translate ONLY `target_index` (1-based) using surrounding context without touching others.

    Never wastes API calls on unrelated empty lines elsewhere in the subtitle track.
    """
    if not segments:
        return []
    pos = next((i for i, s in enumerate(segments) if s.index == target_index), None)
    if pos is None:
        raise ValueError(f"找不到编号为 #{target_index} 的字幕行")

    target_orig = segments[pos]
    target_prepared = target_orig.model_copy(
        update={"text_ja": target_orig.text_ja or target_orig.text_zh, "text_zh": ""}
    )

    if isinstance(translator, (OpenAICompatibleTranslator, CLIAgentTranslator)):
        ctx_n = translator.config.context_lines or context_window
        la_n = translator.config.lookahead_lines or lookahead_window
        ctx_slice = [s.model_copy(deep=True) for s in segments[max(0, pos - ctx_n) : pos]]
        la_slice = [s.model_copy(deep=True) for s in segments[pos + 1 : pos + 1 + la_n]]
        new_zh = translator.translate_single(
            target=target_prepared,
            context=ctx_slice,
            lookahead=la_slice,
            glossary=glossary,
        )
    else:
        # Generic TranslatorBackend (e.g. MockTranslator): only pass the target line itself
        updated_one = translator.translate_segments(
            [target_prepared],
            glossary=glossary,
        )
        new_zh = updated_one[0].text_zh if updated_one else ""

    return [
        s.model_copy(update={"text_zh": new_zh}) if i == pos else s.model_copy(deep=True)
        for i, s in enumerate(segments)
    ]


def extract_glossary_terms(
    segments: list[SubtitleSegment],
    config: TranslatorConfig,
    existing_glossary: list[GlossaryEntry] | None = None,
    http_client: httpx.Client | None = None,
    use_mock: bool = False,
) -> list[GlossaryEntry]:
    """Pass-0 glossary discovery: extract recurring proper nouns from Japanese anime lines."""
    existing_srcs = {e.src.strip() for e in (existing_glossary or []) if e.src.strip()}
    ja_lines = [s.text_ja.strip() for s in segments if s.text_ja and s.text_ja.strip()]
    if not ja_lines:
        return []

    if use_mock:
        counts = Counter(
            term for line in ja_lines for term in _KATAKANA_TERM_RE.findall(line)
        )
        entries: list[GlossaryEntry] = []
        for term, freq in counts.most_common(15):
            if term in existing_srcs:
                continue
            entries.append(
                GlossaryEntry(
                    src=term,
                    dst=f"【译】{term}",
                    note=f"Mock 自动提取（出现 {freq} 次）",
                )
            )
        if not entries and ja_lines:
            sample = ja_lines[0][:8]
            if sample not in existing_srcs:
                entries.append(GlossaryEntry(src=sample, dst=f"【译】{sample}", note="Mock 示例"))
        return entries

    # Prioritize lines containing katakana proper nouns + uniform episode sampling (max 120 lines)
    katakana_lines = [line for line in ja_lines if _KATAKANA_TERM_RE.search(line)]
    sampled: list[str] = list(dict.fromkeys(katakana_lines[:80]))
    if len(sampled) < 120:
        step = max(1, len(ja_lines) // (120 - len(sampled)))
        for line in ja_lines[::step]:
            if line not in sampled:
                sampled.append(line)
            if len(sampled) >= 120:
                break

    if _is_default_ja_to_zh_cn(config):
        system_prompt = GLOSSARY_EXTRACTION_SYSTEM_PROMPT
        user_header = "以下是本集动漫的日文台词抽样，请提取关键专有名词术语表 JSON：\n"
    else:
        dst_label = _language_label(config.target_language)
        system_prompt = (
            "You are an expert subtitle localization editor. Extract recurring or important proper "
            "nouns (character names, nicknames, organizations, locations, skills/abilities, lore "
            f"terms) from the dialogue and provide recommended {dst_label} translations and brief "
            "notes.\n"
            'Return STRICT JSON only: {"entries": [{"src": "original term", "dst": '
            f'"{dst_label} translation", "note": "character/role note"}}]}}.\n'
            "Skip common everyday words; return at most 30 key entries."
        )
        user_header = (
            f"Extract a key proper-noun glossary translated into {dst_label} (JSON only) "
            "from these dialogue lines:\n"
        )
    if config.disable_thinking and "qwen3" in config.model.lower():
        system_prompt += "\n/no_think"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_header + "\n".join(sampled)},
    ]
    backend = create_translator_backend(config, http_client=http_client)
    if isinstance(backend, CLIAgentTranslator):
        raw = backend.complete_messages(messages)
    else:
        client = backend._get_client()
        close_after = http_client is None
        try:
            raw = backend._request_completion(client, messages)
        finally:
            if close_after:
                client.close()

    cleaned = strip_thinking_tags(raw)
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = _try_parse_json(cleaned)
    items: list[Any] = []
    if isinstance(parsed, dict) and isinstance(parsed.get("entries"), list):
        items = parsed["entries"]
    elif isinstance(parsed, list):
        items = parsed

    discovered: list[GlossaryEntry] = []
    seen = set(existing_srcs)
    for item in items:
        if not isinstance(item, dict):
            continue
        src = str(item.get("src") or item.get("ja") or "").strip()
        dst = str(item.get("dst") or item.get("zh") or "").strip()
        note = str(item.get("note") or "").strip()
        if src and dst and src not in seen:
            seen.add(src)
            discovered.append(GlossaryEntry(src=src, dst=dst, note=note))
    return discovered
