"""CLI command tests using Typer's CliRunner."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from mimisub.cli.main import app

runner = CliRunner()


def test_cli_init_config_providers_and_doctor(tmp_path: Path) -> None:
    prov = runner.invoke(app, ["providers"])
    assert prov.exit_code == 0, prov.output
    assert "groq" in prov.output
    assert "deepseek" in prov.output
    assert "local_anime_whisper" in prov.output

    cfg_local = tmp_path / "local.yaml"
    res = runner.invoke(app, ["init-config", str(cfg_local), "--profile", "local"])
    assert res.exit_code == 0, res.output
    assert cfg_local.exists()

    cfg_api = tmp_path / "api.yaml"
    res_api = runner.invoke(app, ["init-config", str(cfg_api), "--profile", "api"])
    assert res_api.exit_code == 0, res_api.output
    assert "mode: api" in cfg_api.read_text(encoding="utf-8")

    doc = runner.invoke(app, ["doctor", "--config", str(cfg_api), "--skip-network"])
    assert doc.exit_code == 0, doc.output
    assert "FFmpeg" in doc.output
    assert "groq" in doc.output


def test_cli_run_translate_sub_and_embed(sample_video: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    res = runner.invoke(
        app,
        [
            "run",
            str(sample_video),
            "-o",
            str(out_dir),
            "--mock",
            "--embed",
            "soft",
        ],
    )
    assert res.exit_code == 0, res.output
    ass_file = out_dir / f"{sample_video.stem}.bilingual.ass"
    mkv_file = out_dir / f"{sample_video.stem}.subbed.mkv"
    assert ass_file.exists()
    assert mkv_file.exists()

    # Re-translate generated subtitle
    retrans_dir = tmp_path / "retrans"
    res2 = runner.invoke(
        app,
        ["translate-sub", str(ass_file), "-o", str(retrans_dir), "--mock"],
    )
    assert res2.exit_code == 0, res2.output
    assert (retrans_dir / f"{sample_video.stem}.bilingual.ass").exists()

    # Embed subtitle manually into video
    embedded = tmp_path / "manual.mkv"
    res3 = runner.invoke(
        app,
        ["embed", str(sample_video), str(ass_file), "--mode", "soft", "-o", str(embedded)],
    )
    assert res3.exit_code == 0, res3.output
    assert embedded.exists()
