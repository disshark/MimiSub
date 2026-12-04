"""Configuration and glossary loading/saving helpers."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import yaml

from mimisub.models import AppConfig, GlossaryEntry


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load AppConfig from a YAML or JSON file, or return defaults if path is None."""
    if path is None:
        return AppConfig()
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    raw_text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        data = json.loads(raw_text) or {}
    else:
        data = yaml.safe_load(raw_text) or {}

    if not isinstance(data, dict):
        raise ValueError(f"配置文件格式无效（需要映射对象）: {cfg_path}")
    return AppConfig.model_validate(data)


def save_config(config: AppConfig, path: str | Path) -> Path:
    """Persist AppConfig to YAML with owner-only permissions on POSIX (protects stored API keys)."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(config.model_dump_json())
    cfg_path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    if os.name == "posix":
        try:
            os.chmod(cfg_path, 0o600)
        except OSError:
            pass
    return cfg_path


def load_glossary(path: str | Path | None) -> list[GlossaryEntry]:
    """Load glossary entries from YAML, JSON, CSV, or simple `src=dst` / `src->dst` text files."""
    if not path:
        return []
    gpath = Path(path)
    if not gpath.exists():
        raise FileNotFoundError(f"术语表文件不存在: {gpath}")

    suffix = gpath.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(gpath.read_text(encoding="utf-8"))
        return _parse_structured_glossary(data)
    if suffix == ".json":
        data = json.loads(gpath.read_text(encoding="utf-8"))
        return _parse_structured_glossary(data)
    if suffix == ".csv":
        entries: list[GlossaryEntry] = []
        with gpath.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and "src" in reader.fieldnames and "dst" in reader.fieldnames:
                for row in reader:
                    src = (row.get("src") or "").strip()
                    dst = (row.get("dst") or "").strip()
                    note = (row.get("note") or "").strip()
                    if src and dst:
                        entries.append(GlossaryEntry(src=src, dst=dst, note=note))
            else:
                f.seek(0)
                for row_list in csv.reader(f):
                    if len(row_list) >= 2 and row_list[0].strip() and row_list[1].strip():
                        note = row_list[2].strip() if len(row_list) >= 3 else ""
                        entries.append(
                            GlossaryEntry(
                                src=row_list[0].strip(),
                                dst=row_list[1].strip(),
                                note=note,
                            )
                        )
        return entries

    # Plain text format: `src->dst # note` or `src=dst`
    entries = []
    for raw_line in gpath.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        note = ""
        if "#" in line:
            line, note = line.split("#", 1)
            line = line.strip()
            note = note.strip()
        sep = "->" if "->" in line else ("=" if "=" in line else "\t")
        if sep in line:
            src, dst = line.split(sep, 1)
            src, dst = src.strip(), dst.strip()
            if src and dst:
                entries.append(GlossaryEntry(src=src, dst=dst, note=note))
    return entries


def _parse_structured_glossary(data: Any) -> list[GlossaryEntry]:
    if not data:
        return []
    if isinstance(data, dict):
        if "entries" in data and isinstance(data["entries"], list):
            return _parse_structured_glossary(data["entries"])
        entries: list[GlossaryEntry] = []
        for k, v in data.items():
            if isinstance(v, dict):
                dst = str(v.get("dst") or v.get("target") or "").strip()
                note = str(v.get("note") or "").strip()
            else:
                dst = str(v).strip()
                note = ""
            if str(k).strip() and dst:
                entries.append(GlossaryEntry(src=str(k).strip(), dst=dst, note=note))
        return entries

    if isinstance(data, list):
        entries = []
        for item in data:
            if isinstance(item, dict):
                src = str(item.get("src") or item.get("ja") or item.get("source") or "").strip()
                dst = str(item.get("dst") or item.get("zh") or item.get("target") or "").strip()
                note = str(item.get("note") or item.get("info") or "").strip()
                if src and dst:
                    entries.append(GlossaryEntry(src=src, dst=dst, note=note))
        return entries
    return []
