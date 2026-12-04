"""Tests for Official AI CLI translator backends (Antigravity CLI, Codex CLI, Claude CLI)."""

from __future__ import annotations

import stat
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mimisub.models import ExecutionMode, GlossaryEntry, SubtitleSegment, TranslatorConfig
from mimisub.providers import LLM_PRESETS, apply_llm_preset
from mimisub.server.app import create_app
from mimisub.translator import (
    CLIAgentTranslator,
    FatalTranslationError,
    create_translator_backend,
    extract_glossary_terms,
    retranslate_single_segment,
)


def _write_fake_cli(script_path: Path, body: str) -> Path:
    """Create a cross-platform executable fake CLI script (works on Linux/macOS/Windows)."""
    utf8_prelude = (
        "import sys\n"
        "for _s in (sys.stdin, sys.stdout, sys.stderr):\n"
        "    if hasattr(_s, 'reconfigure'):\n"
        "        _s.reconfigure(encoding='utf-8', errors='replace')\n"
    )
    full_body = utf8_prelude + body
    if sys.platform == "win32":
        py_file = script_path.with_suffix(".py")
        py_file.write_text(full_body, encoding="utf-8")
        cmd_file = script_path.with_suffix(".cmd")
        cmd_file.write_text(
            "@echo off\r\n"
            "chcp 65001 >nul\r\n"
            "set PYTHONUTF8=1\r\n"
            f'"{sys.executable}" "{py_file}" %*\r\n',
            encoding="utf-8",
        )
        return cmd_file
    script_path.write_text(f"#!{sys.executable}\n{full_body}", encoding="utf-8")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script_path


def test_cli_presets_command_building_and_model_routing(tmp_path: Path) -> None:
    for key, expected_cmd in (
        ("antigravity_cli", "agy"),
        ("codex_cli", "codex"),
        ("claude_cli", "claude"),
    ):
        assert key in LLM_PRESETS
        cfg = apply_llm_preset(TranslatorConfig(), key)
        assert cfg.mode == ExecutionMode.CLI
        assert cfg.cli_command == expected_cmd
        assert cfg.api_key == ""
        backend = create_translator_backend(cfg)
        assert isinstance(backend, CLIAgentTranslator)

    out_file = tmp_path / "out.txt"
    # Verify Antigravity CLI (`agy`) uses stream-json headless mode + --disable-slash-commands
    agy_tr = CLIAgentTranslator(
        apply_llm_preset(TranslatorConfig(), "antigravity_cli").model_copy(
            update={"model": "gemini-4-hydrogen-low"}
        )
    )
    cmd_agy = agy_tr._build_command("agy", "agy", agy_tr._effective_model(), out_file)
    assert "--input-format" in cmd_agy and "stream-json" in cmd_agy
    assert "--output-format" in cmd_agy
    assert "--disable-slash-commands" in cmd_agy
    assert "--model" in cmd_agy and "gemini-4-hydrogen-low" in cmd_agy

    agy_auto = CLIAgentTranslator(
        apply_llm_preset(TranslatorConfig(), "antigravity_cli").model_copy(
            update={"model": "auto"}
        )
    )
    cmd_auto = agy_auto._build_command("agy", "agy", agy_auto._effective_model(), out_file)
    assert "--model" not in cmd_auto

    # Verify Codex CLI uses `exec --skip-git-repo-check --sandbox read-only -o <file> -`
    codex_tr = CLIAgentTranslator(
        apply_llm_preset(TranslatorConfig(), "codex_cli").model_copy(update={"model": "gpt-5.4"})
    )
    cmd_codex = codex_tr._build_command("codex", "codex", codex_tr._effective_model(), out_file)
    assert cmd_codex[1] == "exec"
    assert "--skip-git-repo-check" in cmd_codex
    assert "--sandbox" in cmd_codex and "read-only" in cmd_codex
    assert "-o" in cmd_codex and str(out_file) in cmd_codex
    assert "--model" in cmd_codex and "gpt-5.4" in cmd_codex
    assert cmd_codex[-1] == "-"


def test_antigravity_cli_full_pipeline_retranslate_and_glossary(tmp_path: Path) -> None:
    fake_agy = _write_fake_cli(
        tmp_path / "fake_agy_full",
        """
import json, re, sys

args = sys.argv[1:]
if "--version" in args:
    print("1.5.24")
    sys.exit(0)

evt = json.loads(sys.stdin.read().strip())
content = evt["message"]["content"]
if "提取关键专有名词术语表" in content:
    g_obj = {"entries": [{"src": "フリーレン", "dst": "芙莉莲", "note": "女主"}]}
    resp = json.dumps(g_obj, ensure_ascii=False)
else:
    model = args[args.index("--model") + 1] if "--model" in args else "auto"
    ids = [int(m) for m in re.findall(r'"id":\\s*(\\d+)', content)]
    items = [{"id": i, "zh": f"[{model}]译文{i}"} for i in ids]
    resp = json.dumps({"translations": items}, ensure_ascii=False)

out_evt = {"event": "result", "result": {"status": "SUCCESS", "response": resp}}
print(json.dumps(out_evt, ensure_ascii=False))
""",
    )

    cfg = apply_llm_preset(TranslatorConfig(), "antigravity_cli")
    cfg.cli_command = str(fake_agy)
    cfg.model = "gemini-4-hydrogen-low"
    translator = CLIAgentTranslator(cfg)

    ok, msg, suggested = translator.test_connection()
    assert ok is True
    assert "1.5.24" in msg
    assert "gemini-4-hydrogen-low" in suggested

    segs = [
        SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="おはよう、フリーレン。"),
        SubtitleSegment(index=2, start_ms=1100, end_ms=2200, text_ja="行こう。"),
    ]
    translated = translator.translate_segments(
        segs, glossary=[GlossaryEntry(src="フリーレン", dst="芙莉莲")]
    )
    assert [s.text_zh for s in translated] == [
        "[gemini-4-hydrogen-low]译文1",
        "[gemini-4-hydrogen-low]译文2",
    ]

    cfg_neon = cfg.model_copy(update={"model": "gemini-4-neon-medium"})
    updated = retranslate_single_segment(
        translated, target_index=2, translator=CLIAgentTranslator(cfg_neon)
    )
    assert updated[0].text_zh == "[gemini-4-hydrogen-low]译文1"
    assert updated[1].text_zh == "[gemini-4-neon-medium]译文2"

    terms = extract_glossary_terms(segs, cfg)
    assert len(terms) == 1
    assert terms[0].dst == "芙莉莲"


def test_codex_cli_output_file_and_fatal_auth_error(tmp_path: Path) -> None:
    fake_codex = _write_fake_cli(
        tmp_path / "fake_codex",
        """
import json, pathlib, re, sys

args = sys.argv[1:]
if "--version" in args:
    print("codex-cli 0.40.0-test")
    sys.exit(0)

if "--model" in args and args[args.index("--model") + 1] == "not-logged-in-trigger":
    sys.stderr.write("Error: Not logged in. Please run codex login.\\n")
    sys.exit(1)

out_path = pathlib.Path(args[args.index("-o") + 1])
stdin_text = sys.stdin.read()
ids = [int(m) for m in re.findall(r'"id":\\s*(\\d+)', stdin_text)]
payload = {"translations": [{"id": i, "zh": f"Codex译文{i}"} for i in ids]}
out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
print("noisy stderr-like stdout log that should be ignored in favor of -o file")
""",
    )

    cfg = apply_llm_preset(TranslatorConfig(), "codex_cli")
    cfg.cli_command = str(fake_codex)
    translator = CLIAgentTranslator(cfg)

    ok, msg, _ = translator.test_connection()
    assert ok is True
    assert "0.40.0-test" in msg

    segs = [SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="ありがとう")]
    out = translator.translate_segments(segs)
    assert out[0].text_zh == "Codex译文1"

    # Fatal login error must immediately raise FatalTranslationError
    bad_cfg = cfg.model_copy(update={"model": "not-logged-in-trigger", "max_retries": 3})
    with pytest.raises(FatalTranslationError):
        CLIAgentTranslator(bad_cfg).translate_segments(segs)


def test_missing_cli_binary_and_server_blocks_custom_cli_command(tmp_path: Path) -> None:
    cfg = apply_llm_preset(TranslatorConfig(), "antigravity_cli")
    cfg.cli_command = "definitely_nonexistent_cli_binary_xyz"
    ok, msg, _ = CLIAgentTranslator(cfg).test_connection()
    assert ok is False
    assert "Antigravity CLI" in msg

    # Server on non-loopback (allow_custom_ffmpeg=False) must block arbitrary cli_command
    app = create_app(
        config_path=tmp_path / "cfg.yaml",
        workspace_dir=tmp_path / "ws",
        allow_custom_ffmpeg=False,
    )
    client = TestClient(app)
    cur = client.get("/api/config").json()
    cur["translator"]["mode"] = "cli"
    cur["translator"]["provider"] = "antigravity_cli"
    cur["translator"]["cli_command"] = "/bin/sh"
    saved = client.put("/api/config", json=cur).json()
    assert saved["translator"]["cli_command"] != "/bin/sh"

    # Allowed known CLI names ("agy" / "codex" / "claude") are accepted
    cur["translator"]["cli_command"] = "agy"
    saved_agy = client.put("/api/config", json=cur).json()
    assert saved_agy["translator"]["cli_command"] == "agy"

    cur["translator"]["cli_command"] = "codex"
    saved_ok = client.put("/api/config", json=cur).json()
    assert saved_ok["translator"]["cli_command"] == "codex"


def test_antigravity_cli_stream_json_end_to_end(tmp_path: Path) -> None:
    """Verify `agy --input-format stream-json --output-format stream-json` translation flow."""
    fake_agy = _write_fake_cli(
        tmp_path / "fake_agy",
        """
import json, sys

args = sys.argv[1:]
if "--version" in args:
    print("1.5.22")
    sys.exit(0)

if "models" in args:
    print("gemini-4-hydrogen-low          Gemini 4 Hydrogen (Low)")
    print("gemini-4-neon-medium           Gemini 4 Neon (Medium)")
    sys.exit(0)

raw = sys.stdin.read().strip()
evt = json.loads(raw)
assert evt["event"] == "user"
content = evt["message"]["content"]
assert "おはよう" in content

print(json.dumps({"event": "init", "init": {"cwd": "."}}))
print(json.dumps({
    "event": "result",
    "result": {
        "status": "SUCCESS",
        "response": json.dumps({"1": "早安！"}, ensure_ascii=False),
    },
}, ensure_ascii=False))
""",
    )
    cfg = apply_llm_preset(TranslatorConfig(), "antigravity_cli")
    cfg.cli_command = str(fake_agy)
    tr = CLIAgentTranslator(cfg)

    ok, msg, _ = tr.test_connection()
    assert ok is True
    assert "agy" in msg.lower()

    segs = [SubtitleSegment(index=1, start_ms=0, end_ms=1000, text_ja="おはよう")]
    out = tr.translate_segments(segs)
    assert out[0].text_zh == "早安！"

    # Verify live model discovery via `agy models`
    from mimisub.model_discovery import discover_llm_models

    disc = discover_llm_models(cfg)
    assert disc.source == "local_server"
    assert "auto" in disc.models
    assert "gemini-4-hydrogen-low" in disc.models
    assert "gemini-4-neon-medium" in disc.models
