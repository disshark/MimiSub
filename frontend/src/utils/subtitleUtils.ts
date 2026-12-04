import type { GlossaryEntry, QCConfig, QCIssue, QCReport, SubtitleSegment } from "../types";

export const DEFAULT_QC_CONFIG: QCConfig = {
  min_duration_ms: 450,
  max_duration_ms: 8000,
  max_zh_chars: 28,
  max_cps: 10.0,
};

export function reindexSegments(items: SubtitleSegment[]): SubtitleSegment[] {
  return items.map((s, idx) => ({ ...s, index: idx + 1 }));
}

export function splitTextSmart(text: string): [string, string] {
  const clean = text.trim();
  if (clean.length < 2) return [clean, ""];
  const mid = Math.floor(clean.length / 2);
  const punct = new Set(["。", "！", "？", "!", "?", "、", "，", ",", " ", "　"]);
  let bestPos = -1;
  let bestDist = clean.length;
  for (let i = 1; i < clean.length - 1; i++) {
    if (punct.has(clean[i])) {
      const dist = Math.abs(i - mid);
      if (dist < bestDist) {
        bestDist = dist;
        bestPos = i + 1;
      }
    }
  }
  if (bestPos > 0 && bestDist <= Math.max(4, Math.floor(clean.length / 3))) {
    const l = clean.slice(0, bestPos).trim();
    const r = clean.slice(bestPos).trim();
    if (l && r) return [l, r];
  }
  return [clean.slice(0, mid).trim(), clean.slice(mid).trim()];
}

export function splitSegmentAt(segments: SubtitleSegment[], index: number): SubtitleSegment[] {
  const pos = segments.findIndex((s) => s.index === index);
  if (pos === -1) return reindexSegments(segments);
  const seg = segments[pos];
  const [jaL, jaR] = splitTextSmart(seg.text_ja);
  const [zhL, zhR] = splitTextSmart(seg.text_zh);
  const dur = Math.max(400, seg.end_ms - seg.start_ms);

  // Match Python `subtitle.py`: compute proportional split from zh if present, else ja, else 0.5
  let rawRatio = 0.5;
  if (zhL || zhR) {
    rawRatio = zhL.length / Math.max(1, zhL.length + zhR.length);
  } else if (jaL || jaR) {
    rawRatio = jaL.length / Math.max(1, jaL.length + jaR.length);
  }
  const ratio = Math.min(0.75, Math.max(0.25, rawRatio));
  const mid = seg.start_ms + Math.round(dur * ratio);

  const first: SubtitleSegment = {
    index: seg.index,
    start_ms: seg.start_ms,
    end_ms: Math.max(seg.start_ms + 200, mid - 20),
    text_ja: jaL,
    text_zh: zhL,
  };
  const second: SubtitleSegment = {
    index: seg.index + 1,
    start_ms: Math.max(first.end_ms + 20, mid),
    end_ms: Math.max(mid + 200, seg.end_ms),
    text_ja: jaR,
    text_zh: zhR,
  };
  const copy = [...segments];
  copy.splice(pos, 1, first, second);
  return reindexSegments(copy);
}

export function insertSegmentAfter(segments: SubtitleSegment[], index: number): SubtitleSegment[] {
  const pos = segments.findIndex((s) => s.index === index);
  if (pos === -1) return reindexSegments(segments);
  const prev = segments[pos];
  const nextSeg = segments[pos + 1];
  const start_ms = prev.end_ms + 50;
  const end_ms =
    nextSeg && nextSeg.start_ms > start_ms + 250
      ? Math.min(start_ms + 1500, nextSeg.start_ms - 50)
      : start_ms + 1500;
  const inserted: SubtitleSegment = {
    index: index + 1,
    start_ms,
    end_ms: Math.max(start_ms + 200, end_ms),
    text_ja: "",
    text_zh: "",
  };
  const copy = [...segments];
  copy.splice(pos + 1, 0, inserted);
  return reindexSegments(copy);
}

export function mergeSegmentWithNext(
  segments: SubtitleSegment[],
  index: number
): SubtitleSegment[] {
  const pos = segments.findIndex((s) => s.index === index);
  if (pos === -1 || pos + 1 >= segments.length) return reindexSegments(segments);
  const a = segments[pos];
  const b = segments[pos + 1];
  const merged: SubtitleSegment = {
    index: a.index,
    start_ms: Math.min(a.start_ms, b.start_ms),
    end_ms: Math.max(a.end_ms, b.end_ms),
    text_ja: [a.text_ja.trim(), b.text_ja.trim()].filter(Boolean).join(" "),
    text_zh: [a.text_zh.trim(), b.text_zh.trim()].filter(Boolean).join(" "),
  };
  const copy = [...segments];
  copy.splice(pos, 2, merged);
  return reindexSegments(copy);
}

export function shiftAllSegments(segments: SubtitleSegment[], deltaMs: number): SubtitleSegment[] {
  return reindexSegments(
    segments.map((s) => {
      const start_ms = Math.max(0, s.start_ms + deltaMs);
      const end_ms = Math.max(start_ms + 100, s.end_ms + deltaMs);
      return { ...s, start_ms, end_ms };
    })
  );
}

export function autoFixOverlaps(
  segments: SubtitleSegment[],
  minGapMs = 40
): { segments: SubtitleSegment[]; fixedCount: number } {
  const copy = [...segments]
    .map((s) => ({ ...s }))
    .sort((a, b) => a.start_ms - b.start_ms || a.end_ms - b.end_ms || a.index - b.index);
  let fixedCount = 0;
  for (let i = 1; i < copy.length; i++) {
    const prev = copy[i - 1];
    const cur = copy[i];
    if (prev.end_ms > cur.start_ms) {
      const trimmed = Math.max(prev.start_ms + 200, cur.start_ms - minGapMs);
      prev.end_ms = trimmed;
      if (cur.start_ms < trimmed) {
        cur.start_ms = trimmed + minGapMs;
        cur.end_ms = Math.max(cur.start_ms + 200, cur.end_ms);
      }
      fixedCount++;
    }
  }
  // Check if chronological reordering itself fixed out-of-order rows
  const reordered = copy.some((s, idx) => s.index !== segments[idx]?.index);
  return {
    segments: reindexSegments(copy),
    fixedCount: fixedCount + (reordered && fixedCount === 0 ? 1 : 0),
  };
}

function countKana(text: string): number {
  let count = 0;
  for (const ch of text) {
    if (ch >= "\u3040" && ch <= "\u30ff") count++;
  }
  return count;
}

export function computeCps(seg: SubtitleSegment): number {
  const durSec = Math.max(0, seg.end_ms - seg.start_ms) / 1000;
  const zhLen = seg.text_zh.trim().length;
  if (durSec <= 0 || zhLen === 0) return 0;
  return zhLen / durSec;
}

export function inspectSubtitlesLocal(
  segments: SubtitleSegment[],
  glossary: GlossaryEntry[] = [],
  qcConfig: QCConfig = DEFAULT_QC_CONFIG
): QCReport {
  const issues: QCIssue[] = [];
  let prevStart: number | null = null;
  let prevEnd: number | null = null;

  for (const seg of segments) {
    const idx = seg.index;
    const ja = seg.text_ja.trim();
    const zh = seg.text_zh.trim();
    const dur = Math.max(0, seg.end_ms - seg.start_ms);

    if (seg.end_ms <= seg.start_ms) {
      issues.push({
        segment_index: idx,
        code: "invalid_timing",
        severity: "error",
        message: "结束时间必须晚于开始时间",
      });
    } else {
      if (dur < qcConfig.min_duration_ms) {
        issues.push({
          segment_index: idx,
          code: "too_short",
          severity: "warning",
          message: `显示时长过短 (${dur}ms < ${qcConfig.min_duration_ms}ms)，容易闪现`,
        });
      } else if (dur > qcConfig.max_duration_ms) {
        issues.push({
          segment_index: idx,
          code: "too_long",
          severity: "warning",
          message: `显示时长过长 (${(dur / 1000).toFixed(1)}s > ${(qcConfig.max_duration_ms / 1000).toFixed(1)}s)`,
        });
      }
      if (zh && dur >= qcConfig.min_duration_ms && zh.length >= 4) {
        const cps = zh.length / (dur / 1000);
        if (cps > qcConfig.max_cps) {
          issues.push({
            segment_index: idx,
            code: "high_cps",
            severity: "warning",
            message: `阅读语速偏快 (${cps.toFixed(1)} 字/秒 > 建议 ${qcConfig.max_cps.toFixed(1)} 字/秒)`,
          });
        }
      }
    }

    if (prevStart !== null && seg.start_ms < prevStart) {
      issues.push({
        segment_index: idx,
        code: "out_of_order",
        severity: "error",
        message: "开始时间早于上一句（时间轴倒序）",
      });
    } else if (prevEnd !== null && seg.start_ms < prevEnd) {
      issues.push({
        segment_index: idx,
        code: "overlap",
        severity: "error",
        message: `与上一句时间轴重叠 ${prevEnd - seg.start_ms}ms`,
      });
    }
    prevStart = seg.start_ms;
    prevEnd = seg.end_ms;

    if (ja && !zh) {
      issues.push({
        segment_index: idx,
        code: "missing_translation",
        severity: "error",
        message: "中文译文为空（疑似漏翻）",
      });
    }

    if (ja && zh && ja === zh && countKana(zh) > 0) {
      issues.push({
        segment_index: idx,
        code: "identical_to_source",
        severity: "warning",
        message: "中文译文与日文原文完全一致（疑似未翻译）",
      });
    } else if (zh && countKana(zh) >= 3) {
      issues.push({
        segment_index: idx,
        code: "untranslated_kana",
        severity: "warning",
        message: "中文译文中残留较多日文假名，建议复核",
      });
    }

    if (zh && zh.length > qcConfig.max_zh_chars) {
      issues.push({
        segment_index: idx,
        code: "line_too_long",
        severity: "warning",
        message: `中文过长 (${zh.length} 字 > 建议 ${qcConfig.max_zh_chars} 字)，可考虑拆分行`,
      });
    }

    if (ja && zh && glossary.length > 0) {
      for (const entry of glossary) {
        if (entry.src && entry.dst && ja.includes(entry.src) && !zh.includes(entry.dst)) {
          issues.push({
            segment_index: idx,
            code: "glossary_mismatch",
            severity: "warning",
            message: `原文含「${entry.src}」，但译文未使用术语「${entry.dst}」`,
          });
        }
      }
    }
  }

  const error_count = issues.filter((i) => i.severity === "error").length;
  const warning_count = issues.filter((i) => i.severity === "warning").length;
  return {
    total_segments: segments.length,
    error_count,
    warning_count,
    issues,
  };
}
