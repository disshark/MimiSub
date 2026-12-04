"""Automated subtitle quality-control (QC) inspector for anime subtitles."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from mimisub.models import GlossaryEntry, QCConfig, SubtitleSegment


class QCIssue(BaseModel):
    """A single detected timing, formatting, or translation quality issue."""

    segment_index: int = Field(ge=1)
    code: str
    severity: Literal["error", "warning"]
    message: str


class QCReport(BaseModel):
    """Summary of all quality checks across a subtitle track."""

    total_segments: int
    error_count: int
    warning_count: int
    issues: list[QCIssue] = Field(default_factory=list)


def _kana_count(text: str) -> int:
    return sum(1 for ch in text if "\u3040" <= ch <= "\u30ff")


def inspect_subtitles(
    segments: list[SubtitleSegment],
    glossary: list[GlossaryEntry] | None = None,
    min_duration_ms: int | None = None,
    max_duration_ms: int | None = None,
    max_zh_chars: int | None = None,
    max_cps: float | None = None,
    qc_config: QCConfig | None = None,
    target_language: str = "zh-CN",
) -> QCReport:
    """Run comprehensive timing & translation quality checks across subtitle segments."""
    cfg = qc_config or QCConfig()
    min_dur = cfg.min_duration_ms if min_duration_ms is None else min_duration_ms
    max_dur = cfg.max_duration_ms if max_duration_ms is None else max_duration_ms
    max_chars = cfg.max_zh_chars if max_zh_chars is None else max_zh_chars
    cps_limit = cfg.max_cps if max_cps is None else max_cps

    issues: list[QCIssue] = []
    glossary_list = glossary or []

    prev_start: int | None = None
    prev_end: int | None = None
    for seg in segments:
        idx = seg.index
        ja = (seg.text_ja or "").strip()
        zh = (seg.text_zh or "").strip()

        # 1. Invalid timing & duration bounds
        if seg.end_ms <= seg.start_ms:
            issues.append(
                QCIssue(
                    segment_index=idx,
                    code="invalid_timing",
                    severity="error",
                    message="结束时间必须晚于开始时间",
                )
            )
        else:
            dur = seg.duration_ms
            if dur < min_dur:
                issues.append(
                    QCIssue(
                        segment_index=idx,
                        code="too_short",
                        severity="warning",
                        message=f"显示时长过短 ({dur}ms < {min_dur}ms)，容易闪现",
                    )
                )
            elif dur > max_dur:
                issues.append(
                    QCIssue(
                        segment_index=idx,
                        code="too_long",
                        severity="warning",
                        message=f"显示时长过长 ({dur / 1000:.1f}s > {max_dur / 1000:.1f}s)",
                    )
                )

            # Reading speed (CPS = chars per second) check
            if zh and dur >= min_dur and len(zh) >= 4:
                cps = len(zh) / (dur / 1000.0)
                if cps > cps_limit:
                    issues.append(
                        QCIssue(
                            segment_index=idx,
                            code="high_cps",
                            severity="warning",
                            message=(
                                f"阅读语速偏快 ({cps:.1f} 字/秒 > 建议 {cps_limit:.1f} 字/秒)，"
                                "建议精简译文或拉长时间轴"
                            ),
                        )
                    )

        # 2. Out-of-order or overlap with previous line
        if prev_start is not None and seg.start_ms < prev_start:
            issues.append(
                QCIssue(
                    segment_index=idx,
                    code="out_of_order",
                    severity="error",
                    message="开始时间早于上一句（时间轴倒序）",
                )
            )
        elif prev_end is not None and seg.start_ms < prev_end:
            overlap_ms = prev_end - seg.start_ms
            issues.append(
                QCIssue(
                    segment_index=idx,
                    code="overlap",
                    severity="error",
                    message=f"与上一句时间轴重叠 {overlap_ms}ms",
                )
            )
        prev_start = seg.start_ms
        prev_end = seg.end_ms

        # 3. Missing translation
        if ja and not zh:
            issues.append(
                QCIssue(
                    segment_index=idx,
                    code="missing_translation",
                    severity="error",
                    message="中文译文为空（疑似漏翻）",
                )
            )

        # 4. Identical untranslated source or lingering Japanese kana (skip when target is Japanese)
        target_is_ja = (target_language or "").strip().lower().startswith("ja")
        if ja and zh and ja == zh and not target_is_ja and (_kana_count(zh) > 0 or len(zh) >= 6):
            issues.append(
                QCIssue(
                    segment_index=idx,
                    code="identical_to_source",
                    severity="warning",
                    message="译文与原文完全一致（疑似未翻译）",
                )
            )
        elif zh and not target_is_ja and _kana_count(zh) >= 3:
            issues.append(
                QCIssue(
                    segment_index=idx,
                    code="untranslated_kana",
                    severity="warning",
                    message="译文中残留较多日文假名，建议复核",
                )
            )

        # 5. Overly long Chinese line
        if zh and len(zh) > max_chars:
            issues.append(
                QCIssue(
                    segment_index=idx,
                    code="line_too_long",
                    severity="warning",
                    message=f"中文过长 ({len(zh)} 字 > 建议 {max_chars} 字)，可考虑拆分行",
                )
            )

        # 6. Glossary consistency check
        if ja and zh and glossary_list:
            for entry in glossary_list:
                if entry.src and entry.dst and entry.src in ja and entry.dst not in zh:
                    issues.append(
                        QCIssue(
                            segment_index=idx,
                            code="glossary_mismatch",
                            severity="warning",
                            message=f"原文含「{entry.src}」，但译文未使用术语「{entry.dst}」",
                        )
                    )

    errors = sum(1 for i in issues if i.severity == "error")
    warnings = sum(1 for i in issues if i.severity == "warning")
    return QCReport(
        total_segments=len(segments),
        error_count=errors,
        warning_count=warnings,
        issues=issues,
    )
