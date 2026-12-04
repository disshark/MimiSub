"""Resumable stage cache manager for mimisub pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from mimisub.models import PipelineStage, SubtitleSegment


def stable_hash(payload: Any) -> str:
    """Compute a deterministic short SHA-256 fingerprint for JSON-serializable payloads."""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def file_fingerprint(path: Path) -> str:
    """Fingerprint an input media file cheaply via size + mtime + head/tail bytes."""
    stat = path.stat()
    hasher = hashlib.sha256()
    hasher.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    with path.open("rb") as f:
        hasher.update(f.read(65536))
        if stat.st_size > 65536:
            f.seek(max(0, stat.st_size - 65536))
            hasher.update(f.read(65536))
    return hasher.hexdigest()[:16]


class StageCache:
    """Persists intermediate stage artifacts and fingerprints so runs can resume cleanly."""

    def __init__(self, cache_dir: Path, enabled: bool = True) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled
        self.manifest_path = cache_dir / "manifest.json"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._manifest: dict[str, Any] = self._load_manifest()

    @classmethod
    def for_video(
        cls,
        input_video: Path,
        output_dir: Path,
        cache_dir_name: str = ".mimisub_cache",
        enabled: bool = True,
    ) -> StageCache:
        fp = file_fingerprint(input_video)
        safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in input_video.stem)[:48]
        cache_dir = output_dir / cache_dir_name / f"{safe_stem}_{fp[:8]}"
        return cls(cache_dir=cache_dir, enabled=enabled)

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"stages": {}}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("stages"), dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {"stages": {}}

    def _save_manifest(self) -> None:
        self.manifest_path.write_text(
            json.dumps(self._manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def is_valid(
        self,
        stage: PipelineStage,
        fingerprint: str,
        required_files: list[Path],
    ) -> bool:
        if not self.enabled:
            return False
        record = self._manifest.get("stages", {}).get(stage.value)
        if not record or record.get("fingerprint") != fingerprint:
            return False
        return all(p.exists() and p.stat().st_size > 0 for p in required_files)

    def mark_complete(
        self,
        stage: PipelineStage,
        fingerprint: str,
        files: list[Path],
    ) -> None:
        self._manifest.setdefault("stages", {})[stage.value] = {
            "fingerprint": fingerprint,
            "files": [str(p.name) for p in files],
        }
        self._save_manifest()

    def path(self, filename: str) -> Path:
        return self.cache_dir / filename

    # Helpers for saving/loading segment lists and incremental translation checkpoints
    def save_segments(self, filename: str, segments: list[SubtitleSegment]) -> Path:
        target = self.path(filename)
        payload = [seg.model_dump() for seg in segments]
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def load_segments(self, filename: str) -> list[SubtitleSegment]:
        target = self.path(filename)
        raw = json.loads(target.read_text(encoding="utf-8"))
        return [SubtitleSegment.model_validate(item) for item in raw]

    def load_translation_checkpoint(self, fingerprint: str) -> dict[int, str]:
        """Return `{segment_index: translated_zh}` if checkpoint matches current fingerprint."""
        if not self.enabled:
            return {}
        ckpt = self.path("translate_checkpoint.json")
        if not ckpt.exists():
            return {}
        try:
            data = json.loads(ckpt.read_text(encoding="utf-8"))
            if data.get("fingerprint") != fingerprint:
                return {}
            items = data.get("translations", {})
            return {int(k): str(v) for k, v in items.items()}
        except (OSError, json.JSONDecodeError, ValueError):
            return {}

    def save_translation_checkpoint(
        self,
        fingerprint: str,
        translations: dict[int, str],
    ) -> None:
        ckpt = self.path("translate_checkpoint.json")
        payload = {
            "fingerprint": fingerprint,
            "translations": {str(k): v for k, v in sorted(translations.items())},
        }
        ckpt.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def clear_translation_checkpoint(self) -> None:
        ckpt = self.path("translate_checkpoint.json")
        if ckpt.exists():
            ckpt.unlink()
