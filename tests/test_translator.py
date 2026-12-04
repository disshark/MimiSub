"""Tests for LLM prompt formatting, <think> cleanup, parsing, and split-batch fallback."""

from __future__ import annotations

import json

import httpx

from mimisub.models import GlossaryEntry, PromptPreset, SubtitleSegment, TranslatorConfig
from mimisub.translator import (
    OpenAICompatibleTranslator,
    build_messages,
    parse_translation_response,
    strip_thinking_tags,
)


def test_strip_thinking_tags() -> None:
    raw = '<think>Analyzing character tone...</think>\n{"translations": [{"id": 1, "zh": "你好"}]}'
    cleaned = strip_thinking_tags(raw)
    assert cleaned.startswith("{")
    assert "Analyzing" not in cleaned


def test_build_messages_sakura_and_general() -> None:
    batch = [SubtitleSegment(index=2, start_ms=1000, end_ms=2000, text_ja="フリーレン、起きて！")]
    ctx = [
        SubtitleSegment(
            index=1, start_ms=0, end_ms=900, text_ja="もう朝だよ。", text_zh="已经早上了哦。"
        )
    ]
    glossary = [GlossaryEntry(src="フリーレン", dst="芙莉莲", note="女主")]

    gen_cfg = TranslatorConfig(model="qwen3:14b", prompt_preset=PromptPreset.GENERAL)
    gen_msgs = build_messages(batch, ctx, glossary, gen_cfg)
    assert "/no_think" in gen_msgs[0]["content"]
    assert "芙莉莲" in gen_msgs[1]["content"]
    assert "已经早上了哦" in gen_msgs[1]["content"]

    sakura_cfg = TranslatorConfig(model="sakura-14b", prompt_preset=PromptPreset.SAKURA)
    sakura_msgs = build_messages(batch, ctx, glossary, sakura_cfg)
    assert "轻小说翻译模型" in sakura_msgs[0]["content"]
    assert "フリーレン->芙莉莲 #女主" in sakura_msgs[1]["content"]


def test_parse_translation_response_formats() -> None:
    batch = [
        SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="A"),
        SubtitleSegment(index=2, start_ms=1000, end_ms=2000, text_ja="B"),
    ]

    # JSON fenced with think block
    raw_json = (
        "<think>ok</think>\n```json\n"
        '{"translations": [{"id": 1, "zh": "甲"}, {"id": 2, "zh": "乙"}]}\n```'
    )
    assert parse_translation_response(raw_json, batch, PromptPreset.GENERAL) == {1: "甲", 2: "乙"}

    # Numbered fallback
    raw_num = "[1] 第一句\n[2] 第二句"
    assert parse_translation_response(raw_num, batch, PromptPreset.GENERAL) == {
        1: "第一句",
        2: "第二句",
    }

    # Sakura plain line-by-line
    raw_lines = "第一行\n第二行"
    assert parse_translation_response(raw_lines, batch, PromptPreset.SAKURA) == {
        1: "第一行",
        2: "第二行",
    }


def test_translator_recursive_split_fallback_and_checkpoint() -> None:
    """When batch size 2 returns malformed output, translator splits into 1+1 and succeeds."""
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]

        # Simulate malformed response whenever both id=1 and id=2 are in the same batch
        if '"id": 1' in user_msg and '"id": 2' in user_msg:
            content = "oops invalid output that cannot be aligned"
        elif '"id": 1' in user_msg:
            content = '{"translations": [{"id": 1, "zh": "早上好"}]}'
        else:
            content = '<think>hmm</think>{"translations": [{"id": 2, "zh": "快走吧"}]}'

        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, base_url="http://mock-llm/v1")

    cfg = TranslatorConfig(
        base_url="http://mock-llm/v1",
        model="qwen3:14b",
        batch_size=2,
        max_retries=1,
    )
    translator = OpenAICompatibleTranslator(cfg, http_client=client)
    segments = [
        SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="おはよう"),
        SubtitleSegment(index=2, start_ms=1000, end_ms=2000, text_ja="行こう"),
    ]

    saved_checkpoints: list[dict[int, str]] = []
    out = translator.translate_segments(
        segments,
        on_batch_done=lambda m: saved_checkpoints.append(dict(m)),
    )

    assert [s.text_zh for s in out] == ["早上好", "快走吧"]
    assert saved_checkpoints[-1] == {1: "早上好", 2: "快走吧"}
    assert call_count == 4  # 2 failed attempts on batch-of-2 + 2 single-line fallbacks


def test_multilingual_prompt_and_translation_any_language() -> None:
    from mimisub.asr import _effective_asr_language
    from mimisub.qc import inspect_subtitles

    assert _effective_asr_language("auto") is None
    assert _effective_asr_language("") is None
    assert _effective_asr_language("ja") == "ja"
    assert _effective_asr_language("ko") == "ko"

    # Japanese -> English prompt & JSON response using `text` field
    cfg_en = TranslatorConfig(
        model="gemini-4-neon",
        source_language="ja",
        target_language="en",
    )
    batch = [SubtitleSegment(index=1, start_ms=0, end_ms=1500, text_ja="ヒンメルならそうした。")]
    msgs_en = build_messages(batch, [], [], cfg_en)
    assert "English" in msgs_en[0]["content"]
    assert "Japanese dialogue" in msgs_en[0]["content"]
    parsed_en = parse_translation_response(
        '{"translations": [{"id": 1, "text": "That is what Himmel the Hero would have done."}]}',
        batch,
        PromptPreset.GENERAL,
    )
    assert parsed_en == {1: "That is what Himmel the Hero would have done."}

    # Arbitrary custom target language (e.g. Polish)
    cfg_pl = TranslatorConfig(model="gpt-6.1-sol", source_language="auto", target_language="Polish")
    msgs_pl = build_messages(batch, [], [], cfg_pl)
    assert "Polish" in msgs_pl[0]["content"]

    # QC should NOT emit untranslated_kana warning when target_language is Japanese
    ja_target_segs = [
        SubtitleSegment(
            index=1,
            start_ms=0,
            end_ms=2000,
            text_ja="Good morning, everyone.",
            text_zh="おはようございます。",
        )
    ]
    report = inspect_subtitles(ja_target_segs, target_language="ja")
    assert all(iss.code != "untranslated_kana" for iss in report.issues)
