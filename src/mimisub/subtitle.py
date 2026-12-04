"""Subtitle cleanup, bilingual ASS/SRT export, and round-trip loading."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pysubs2

from mimisub.models import SubtitleFormat, SubtitleSegment, SubtitleStyleConfig

# Conservative list of classic Whisper phantom phrases emitted during silence/music in Japanese.
KNOWN_JA_HALLUCINATIONS = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございました。",
    "ご視聴ありがとうございます",
    "ご視聴ありがとうございます。",
    "ご視聴いただきありがとうございました",
    "ご視聴いただきありがとうございました。",
    "チャンネル登録よろしくお願いします",
    "チャンネル登録よろしくお願いします。",
    "高評価とチャンネル登録よろしくお願いします",
    "高評価とチャンネル登録よろしくお願いします。",
    "字幕制作",
    "字幕:",
    "字幕は",
    "最後までご視聴いただきありがとうございました",
    "最後までご視聴いただきありがとうございました。",
    "おやすみなさい",
    "おやすみなさい。",
    "お疲れ様でした",
    "お疲れ様でした。",
    "おわり",
    "おわり。",
}

_TS_RE = re.compile(r"^\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*$")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{7,}")
_REPEAT_TOKEN_RE = re.compile(r"(.{1,4}?)\1{4,}")


def _is_repetitive_hallucination(text: str) -> bool:
    """Detect degenerate Whisper loops like `ああああああああ` or `うんうんうんうんうん`."""
    compact = re.sub(r"[\s、。,.!?！？…・ー]+", "", text)
    if len(compact) < 8:
        return False
    if _REPEAT_CHAR_RE.search(compact):
        return True
    m = _REPEAT_TOKEN_RE.search(compact)
    if m and (m.end() - m.start()) >= int(len(compact) * 0.8):
        return True
    return False


def _escape_ass_text(text: str) -> str:
    """Sanitize dialogue text for ASS so literal `{...}` is never swallowed as an override tag."""
    return text.replace("{", "｛").replace("}", "｝").replace("\n", "\\N")


def format_timestamp_ms(ms: int) -> str:
    """Format milliseconds into `HH:MM:SS,mmm`."""
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def parse_timestamp_ms(value: str) -> int:
    """Parse `HH:MM:SS,mmm` or `HH:MM:SS.mmm` into milliseconds."""
    match = _TS_RE.match(value)
    if not match:
        raise ValueError(f"时间轴格式无效: {value!r}（需要 HH:MM:SS,mmm）")
    h, m, s, ms_str = match.groups()
    ms_padded = int(ms_str.ljust(3, "0")[:3])
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + ms_padded


def split_overlong_segment(
    seg: SubtitleSegment,
    max_chars: int,
) -> list[SubtitleSegment]:
    """Recursively split an overly long ASR segment into readable chunks using punctuation."""
    text = seg.text_ja.strip()
    if max_chars <= 0 or len(text) <= max_chars or seg.duration_ms < 600:
        return [seg]

    left_text, right_text = _split_text_intelligently(text)
    if not left_text or not right_text or left_text == text:
        return [seg]

    ratio = len(left_text) / max(1, len(left_text) + len(right_text))
    ratio = min(0.8, max(0.2, ratio))
    split_ms = seg.start_ms + int(round(seg.duration_ms * ratio))
    first = SubtitleSegment(
        index=seg.index,
        start_ms=seg.start_ms,
        end_ms=max(seg.start_ms + 200, split_ms - 20),
        text_ja=left_text,
        text_zh="",
    )
    second = SubtitleSegment(
        index=seg.index + 1,
        start_ms=max(first.end_ms + 20, split_ms),
        end_ms=max(split_ms + 200, seg.end_ms),
        text_ja=right_text,
        text_zh="",
    )
    return split_overlong_segment(first, max_chars) + split_overlong_segment(second, max_chars)


def split_segment_by_words(
    words: list[tuple[int, int, str]],
    max_chars: int,
    pause_split_ms: int = 450,
) -> list[SubtitleSegment]:
    """Group word-level `(start_ms, end_ms, text)` tokens into well-timed subtitle segments."""
    if not words:
        return []

    hard_punct = set("。！？!?")
    soft_punct = set("、，,")
    result: list[SubtitleSegment] = []
    buf: list[tuple[int, int, str]] = []
    buf_len = 0

    def _flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        text = "".join(w[2] for w in buf).strip()
        text = re.sub(r"\s+", " ", text)
        if text:
            start_ms = max(0, buf[0][0])
            end_ms = max(start_ms + 200, buf[-1][1])
            result.append(
                SubtitleSegment(
                    index=len(result) + 1,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text_ja=text,
                )
            )
        buf = []
        buf_len = 0

    for w_start, w_end, w_text in words:
        piece = w_text or ""
        if not piece.strip():
            continue
        if buf:
            gap_ms = w_start - buf[-1][1]
            prev_last_char = buf[-1][2].strip()[-1:] if buf[-1][2].strip() else ""
            if gap_ms >= pause_split_ms and buf_len >= 4:
                _flush()
            elif buf_len + len(piece.strip()) > max_chars and buf_len >= 4:
                _flush()
            elif prev_last_char in hard_punct and buf_len >= max(6, max_chars // 3):
                _flush()
            elif prev_last_char in soft_punct and buf_len >= int(max_chars * 0.7):
                _flush()
        buf.append((w_start, w_end, piece))
        buf_len += len(piece.strip())

    _flush()
    return result


def clean_asr_segments(
    segments: list[SubtitleSegment],
    filter_hallucinations: bool = True,
    max_consecutive_repeats: int = 2,
    max_segment_chars: int | None = None,
) -> list[SubtitleSegment]:
    """Normalize ASR segments, remove hallucinations/loops, and optionally split overlong lines."""
    cleaned: list[SubtitleSegment] = []
    last_text = ""
    repeat_count = 0

    for seg in segments:
        text_ja = re.sub(r"\s+", " ", seg.text_ja).strip()
        if not text_ja:
            continue

        if filter_hallucinations:
            normalized = text_ja.strip(" 　♪♫★☆")
            if (
                not normalized
                or normalized in KNOWN_JA_HALLUCINATIONS
                or _is_repetitive_hallucination(normalized)
            ):
                continue
            if normalized == last_text:
                repeat_count += 1
                if repeat_count >= max_consecutive_repeats:
                    continue
            else:
                last_text = normalized
                repeat_count = 0

        start_ms = max(0, seg.start_ms)
        end_ms = max(start_ms + 200, seg.end_ms)
        base_seg = SubtitleSegment(
            index=len(cleaned) + 1,
            start_ms=start_ms,
            end_ms=end_ms,
            text_ja=text_ja,
            text_zh=seg.text_zh.strip(),
        )
        if max_segment_chars and len(text_ja) > max_segment_chars and not base_seg.text_zh:
            pieces = split_overlong_segment(base_seg, max_segment_chars)
            for piece in pieces:
                cleaned.append(piece.model_copy(update={"index": len(cleaned) + 1}))
        else:
            cleaned.append(base_seg)
    return cleaned


def _build_ass(
    segments: list[SubtitleSegment],
    style_cfg: SubtitleStyleConfig,
    bilingual: bool,
) -> pysubs2.SSAFile:
    subs = pysubs2.SSAFile()
    subs.info["Title"] = "Generated by mimisub"
    subs.info["PlayResX"] = str(style_cfg.play_res_x)
    subs.info["PlayResY"] = str(style_cfg.play_res_y)
    subs.info["ScaledBorderAndShadow"] = "yes"
    subs.info["WrapStyle"] = "0"

    zh_style = pysubs2.SSAStyle(
        fontname=style_cfg.zh_font,
        fontsize=style_cfg.zh_font_size,
        primarycolor=pysubs2.Color(255, 255, 255, 0),
        secondarycolor=pysubs2.Color(255, 255, 0, 0),
        outlinecolor=pysubs2.Color(15, 18, 28, 0),
        backcolor=pysubs2.Color(0, 0, 0, 128),
        bold=True,
        outline=2.6,
        shadow=1.2,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=40,
        marginr=40,
        marginv=style_cfg.margin_v_zh,
    )
    jp_style = pysubs2.SSAStyle(
        fontname=style_cfg.jp_font,
        fontsize=style_cfg.jp_font_size,
        primarycolor=pysubs2.Color(225, 232, 245, 0),
        secondarycolor=pysubs2.Color(255, 255, 0, 0),
        outlinecolor=pysubs2.Color(15, 18, 28, 0),
        backcolor=pysubs2.Color(0, 0, 0, 128),
        bold=False,
        outline=1.8,
        shadow=0.8,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=40,
        marginr=40,
        marginv=style_cfg.margin_v_jp,
    )

    subs.styles["ZH"] = zh_style
    if bilingual:
        subs.styles["JP"] = jp_style

    for seg in segments:
        zh_text = (seg.text_zh or "").strip()
        ja_text = (seg.text_ja or "").strip()
        if zh_text:
            subs.events.append(
                pysubs2.SSAEvent(
                    start=seg.start_ms,
                    end=seg.end_ms,
                    text=_escape_ass_text(zh_text),
                    style="ZH",
                )
            )
        if bilingual and ja_text:
            subs.events.append(
                pysubs2.SSAEvent(
                    start=seg.start_ms,
                    end=seg.end_ms,
                    text=_escape_ass_text(ja_text),
                    style="JP",
                )
            )
        elif not zh_text and ja_text:
            subs.events.append(
                pysubs2.SSAEvent(
                    start=seg.start_ms,
                    end=seg.end_ms,
                    text=_escape_ass_text(ja_text),
                    style="ZH",
                )
            )
    return subs


def _build_srt(segments: list[SubtitleSegment], bilingual: bool) -> pysubs2.SSAFile:
    subs = pysubs2.SSAFile()
    for seg in segments:
        zh_text = (seg.text_zh or "").strip()
        ja_text = (seg.text_ja or "").strip()
        if bilingual:
            lines = [line for line in (zh_text, ja_text) if line]
            text = "\\N".join(lines)
        else:
            text = zh_text or ja_text
        if not text:
            continue
        subs.events.append(
            pysubs2.SSAEvent(
                start=seg.start_ms,
                end=seg.end_ms,
                text=text.replace("\n", "\\N"),
            )
        )
    return subs


def write_ass_file(
    segments: list[SubtitleSegment],
    output_path: Path,
    style_cfg: SubtitleStyleConfig,
    bilingual: bool = True,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subs = _build_ass(segments, style_cfg=style_cfg, bilingual=bilingual)
    subs.save(str(output_path), format_="ass", encoding="utf-8")
    return output_path


def write_srt_file(
    segments: list[SubtitleSegment],
    output_path: Path,
    bilingual: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subs = _build_srt(segments, bilingual=bilingual)
    subs.save(str(output_path), format_="srt", encoding="utf-8")
    return output_path


def export_subtitles(
    segments: list[SubtitleSegment],
    output_dir: Path,
    stem: str,
    style_cfg: SubtitleStyleConfig,
) -> dict[str, Path]:
    """Export subtitles according to `style_cfg.format`, returning `{format_key: path}`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    fmt = style_cfg.format

    if fmt in {SubtitleFormat.BILINGUAL_ASS, SubtitleFormat.BOTH}:
        outputs["bilingual_ass"] = write_ass_file(
            segments,
            output_dir / f"{stem}.bilingual.ass",
            style_cfg=style_cfg,
            bilingual=True,
        )
    if fmt == SubtitleFormat.ZH_ASS:
        outputs["zh_ass"] = write_ass_file(
            segments,
            output_dir / f"{stem}.zh.ass",
            style_cfg=style_cfg,
            bilingual=False,
        )
    if fmt in {SubtitleFormat.ZH_SRT, SubtitleFormat.BOTH}:
        outputs["zh_srt"] = write_srt_file(
            segments,
            output_dir / f"{stem}.zh.srt",
            bilingual=False,
        )
    if fmt == SubtitleFormat.BILINGUAL_SRT:
        outputs["bilingual_srt"] = write_srt_file(
            segments,
            output_dir / f"{stem}.bilingual.srt",
            bilingual=True,
        )
    return outputs


def pick_primary_subtitle(subtitle_files: dict[str, Path]) -> Path:
    """Choose the best subtitle file to embed into the video (prefers styled ASS)."""
    for key in ("bilingual_ass", "zh_ass", "bilingual_srt", "zh_srt"):
        if key in subtitle_files:
            return subtitle_files[key]
    return next(iter(subtitle_files.values()))


def load_subtitle_segments(path: str | Path) -> list[SubtitleSegment]:
    """Load an existing `.srt` or `.ass` file into SubtitleSegment objects.

    Supports both single-language subtitles (loaded into `text_ja` for translation) and
    bilingual `.ass` (`ZH` + `JP` styles) / two-line `.srt` subtitles created by mimisub.
    """
    sub_path = Path(path)
    if not sub_path.exists():
        raise FileNotFoundError(f"字幕文件不存在: {sub_path}")

    subs = pysubs2.load(str(sub_path), encoding="utf-8")
    styles_present = {ev.style for ev in subs.events}

    # Case 1: Bilingual ASS generated by mimisub (paired ZH + JP styles)
    # Preserve simultaneous lines sharing identical `(start, end)` via per-timestamp slot lists.
    if "ZH" in styles_present and "JP" in styles_present:
        slots_by_ts: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
        ordered_slots: list[tuple[int, int, dict[str, str]]] = []
        for ev in subs.events:
            if ev.is_comment:
                continue
            key = (ev.start, ev.end)
            plain = ev.plaintext.strip()
            field_name = "ja" if ev.style == "JP" else ("zh" if ev.style == "ZH" else "")
            if not field_name:
                continue
            target_slot: dict[str, str] | None = None
            for slot in slots_by_ts[key]:
                if field_name not in slot:
                    target_slot = slot
                    break
            if target_slot is None:
                target_slot = {}
                slots_by_ts[key].append(target_slot)
                ordered_slots.append((ev.start, ev.end, target_slot))
            target_slot[field_name] = plain
        return [
            SubtitleSegment(
                index=idx,
                start_ms=start,
                end_ms=end,
                text_ja=slot.get("ja", ""),
                text_zh=slot.get("zh", ""),
            )
            for idx, (start, end, slot) in enumerate(ordered_slots, start=1)
        ]

    # Case 2: Generic SRT or single-style ASS
    segments: list[SubtitleSegment] = []
    for ev in subs.events:
        if ev.is_comment:
            continue
        lines = [line.strip() for line in ev.plaintext.splitlines() if line.strip()]
        if not lines:
            continue
        if len(lines) == 2 and _contains_kana(lines[1]) and not _contains_kana(lines[0]):
            text_zh, text_ja = lines[0], lines[1]
        elif len(lines) == 2 and _contains_kana(lines[0]) and not _contains_kana(lines[1]):
            text_ja, text_zh = lines[0], lines[1]
        else:
            joined = " ".join(lines)
            if ev.style == "ZH":
                text_ja, text_zh = "", joined
            else:
                text_ja, text_zh = joined, ""
        segments.append(
            SubtitleSegment(
                index=len(segments) + 1,
                start_ms=max(0, ev.start),
                end_ms=max(ev.start + 100, ev.end),
                text_ja=text_ja,
                text_zh=text_zh,
            )
        )
    return segments


def _contains_kana(text: str) -> bool:
    return any("\u3040" <= ch <= "\u30ff" for ch in text)


# ----------------------------------------------------------------------
# Pro Timeline Editing Helpers (shift / insert / delete / merge / split)
# ----------------------------------------------------------------------


def reindex_segments(segments: list[SubtitleSegment]) -> list[SubtitleSegment]:
    """Return a clean copy with sequential 1-based indices."""
    return [seg.model_copy(update={"index": i}) for i, seg in enumerate(segments, start=1)]


def shift_segments(
    segments: list[SubtitleSegment],
    offset_ms: int,
    indices: set[int] | None = None,
) -> list[SubtitleSegment]:
    """Shift timestamps of all (or selected) segments by `offset_ms`, clamping at 0."""
    shifted: list[SubtitleSegment] = []
    for seg in segments:
        if indices is None or seg.index in indices:
            new_start = max(0, seg.start_ms + offset_ms)
            new_end = max(new_start + 100, seg.end_ms + offset_ms)
            shifted.append(seg.model_copy(update={"start_ms": new_start, "end_ms": new_end}))
        else:
            shifted.append(seg.model_copy(deep=True))
    return reindex_segments(shifted)


def insert_segment_after(
    segments: list[SubtitleSegment],
    after_index: int | None = None,
    default_duration_ms: int = 1500,
) -> list[SubtitleSegment]:
    """Insert a new empty subtitle line after `after_index` (1-based) or at the end."""
    items = [s.model_copy(deep=True) for s in segments]
    if not items:
        return [
            SubtitleSegment(index=1, start_ms=0, end_ms=default_duration_ms, text_ja="", text_zh="")
        ]

    if after_index is None or after_index < 1 or after_index > len(items):
        pos = len(items)
    else:
        pos = after_index

    prev_seg = items[pos - 1]
    next_seg = items[pos] if pos < len(items) else None
    start_ms = prev_seg.end_ms + 50
    if next_seg is not None and next_seg.start_ms > start_ms + 250:
        end_ms = min(start_ms + default_duration_ms, next_seg.start_ms - 50)
    else:
        end_ms = start_ms + default_duration_ms

    new_seg = SubtitleSegment(
        index=pos + 1,
        start_ms=start_ms,
        end_ms=max(start_ms + 200, end_ms),
        text_ja="",
        text_zh="",
    )
    items.insert(pos, new_seg)
    return reindex_segments(items)


def delete_segment(segments: list[SubtitleSegment], index: int) -> list[SubtitleSegment]:
    """Remove the 1-based segment `index` and reindex."""
    remaining = [s.model_copy(deep=True) for s in segments if s.index != index]
    return reindex_segments(remaining)


def merge_with_next(segments: list[SubtitleSegment], index: int) -> list[SubtitleSegment]:
    """Merge 1-based segment `index` with the immediately following segment."""
    items = [s.model_copy(deep=True) for s in segments]
    pos = index - 1
    if pos < 0 or pos + 1 >= len(items):
        return reindex_segments(items)

    first = items[pos]
    second = items[pos + 1]
    merged_ja = " ".join(p for p in (first.text_ja.strip(), second.text_ja.strip()) if p)
    merged_zh = " ".join(p for p in (first.text_zh.strip(), second.text_zh.strip()) if p)
    merged = SubtitleSegment(
        index=first.index,
        start_ms=min(first.start_ms, second.start_ms),
        end_ms=max(first.end_ms, second.end_ms),
        text_ja=merged_ja,
        text_zh=merged_zh,
    )
    items[pos : pos + 2] = [merged]
    return reindex_segments(items)


def _split_text_intelligently(text: str) -> tuple[str, str]:
    text = text.strip()
    if len(text) < 2:
        return text, ""
    mid = len(text) // 2
    # Prefer splitting near natural punctuation closest to midpoint
    punct = set("。！？!?、，, 　")
    best_pos: int | None = None
    best_dist = len(text)
    for i in range(1, len(text) - 1):
        if text[i] in punct:
            dist = abs(i - mid)
            if dist < best_dist:
                best_dist = dist
                best_pos = i + 1
    if best_pos is not None and best_dist <= max(4, len(text) // 3):
        left = text[:best_pos].strip()
        right = text[best_pos:].strip()
        if left and right:
            return left, right
    return text[:mid].strip(), text[mid:].strip()


def split_segment(segments: list[SubtitleSegment], index: int) -> list[SubtitleSegment]:
    """Split a long subtitle line into two consecutive lines with proportional timestamps."""
    items = [s.model_copy(deep=True) for s in segments]
    pos = index - 1
    if pos < 0 or pos >= len(items):
        return reindex_segments(items)

    seg = items[pos]
    ja_l, ja_r = _split_text_intelligently(seg.text_ja)
    zh_l, zh_r = _split_text_intelligently(seg.text_zh)
    total_dur = max(400, seg.duration_ms)
    if zh_l or zh_r:
        ratio = len(zh_l) / max(1, len(zh_l) + len(zh_r))
    elif ja_l or ja_r:
        ratio = len(ja_l) / max(1, len(ja_l) + len(ja_r))
    else:
        ratio = 0.5
    ratio = min(0.75, max(0.25, ratio))
    split_ms = seg.start_ms + int(round(total_dur * ratio))

    first = SubtitleSegment(
        index=seg.index,
        start_ms=seg.start_ms,
        end_ms=max(seg.start_ms + 200, split_ms - 20),
        text_ja=ja_l,
        text_zh=zh_l,
    )
    second = SubtitleSegment(
        index=seg.index + 1,
        start_ms=max(first.end_ms + 20, split_ms),
        end_ms=max(split_ms + 200, seg.end_ms),
        text_ja=ja_r,
        text_zh=zh_r,
    )
    items[pos : pos + 1] = [first, second]
    return reindex_segments(items)


def auto_fix_overlaps(
    segments: list[SubtitleSegment],
    min_gap_ms: int = 40,
) -> list[SubtitleSegment]:
    """Sort chronologically and resolve overlapping timestamps cleanly."""
    items = sorted(
        (s.model_copy(deep=True) for s in segments),
        key=lambda s: (s.start_ms, s.end_ms, s.index),
    )
    for i in range(1, len(items)):
        prev = items[i - 1]
        cur = items[i]
        if prev.end_ms > cur.start_ms:
            trimmed_end = max(prev.start_ms + 200, cur.start_ms - min_gap_ms)
            items[i - 1] = prev.model_copy(update={"end_ms": trimmed_end})
            if cur.start_ms < trimmed_end:
                new_start = trimmed_end + min_gap_ms
                items[i] = cur.model_copy(
                    update={"start_ms": new_start, "end_ms": max(new_start + 200, cur.end_ms)}
                )
    return reindex_segments(items)
