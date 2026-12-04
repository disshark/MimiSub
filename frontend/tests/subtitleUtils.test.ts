import { describe, expect, test } from "bun:test";
import {
  autoFixOverlaps,
  computeCps,
  DEFAULT_QC_CONFIG,
  insertSegmentAfter,
  inspectSubtitlesLocal,
  mergeSegmentWithNext,
  shiftAllSegments,
  splitSegmentAt,
} from "../src/utils/subtitleUtils";
import type { SubtitleSegment } from "../src/types";

describe("subtitleUtils", () => {
  test("splitSegmentAt splits proportionally even when text_zh is empty", () => {
    const raw: SubtitleSegment[] = [
      {
        index: 1,
        start_ms: 0,
        end_ms: 4000,
        text_ja: "おはよう、今日もとてもいい天気だね！",
        text_zh: "",
      },
    ];
    const res = splitSegmentAt(raw, 1);
    expect(res).toHaveLength(2);
    expect(res[0].text_ja).toBe("おはよう、");
    expect(res[1].text_ja).toBe("今日もとてもいい天気だね！");
    expect(res[0].end_ms).toBeLessThanOrEqual(res[1].start_ms);
    // Midpoint should be proportional (~25-35% from start), not broken
    expect(res[0].end_ms).toBeGreaterThanOrEqual(900);
  });

  test("autoFixOverlaps sorts out-of-order segments and eliminates overlaps", () => {
    const raw: SubtitleSegment[] = [
      { index: 1, start_ms: 3000, end_ms: 4500, text_ja: "B", text_zh: "乙" },
      { index: 2, start_ms: 1000, end_ms: 3200, text_ja: "A", text_zh: "甲" },
    ];
    const { segments, fixedCount } = autoFixOverlaps(raw, 40);
    expect(fixedCount).toBeGreaterThan(0);
    expect(segments[0].text_zh).toBe("甲");
    expect(segments[1].text_zh).toBe("乙");
    expect(segments[0].end_ms).toBeLessThanOrEqual(segments[1].start_ms);
  });

  test("insert, merge, and shift preserve sequential 1-based indexing and clamp at 0", () => {
    const base: SubtitleSegment[] = [
      { index: 1, start_ms: 500, end_ms: 1500, text_ja: "おはよう", text_zh: "早安" },
      { index: 2, start_ms: 2000, end_ms: 3000, text_ja: "行こう", text_zh: "走吧" },
    ];
    const inserted = insertSegmentAfter(base, 1);
    expect(inserted).toHaveLength(3);
    expect(inserted.map((s) => s.index)).toEqual([1, 2, 3]);

    const merged = mergeSegmentWithNext(base, 1);
    expect(merged).toHaveLength(1);
    expect(merged[0].text_zh).toBe("早安 走吧");

    const shifted = shiftAllSegments(base, -800);
    expect(shifted[0].start_ms).toBe(0);
    expect(shifted[0].end_ms).toBeGreaterThan(0);
  });

  test("inspectSubtitlesLocal detects high_cps, out_of_order, identical_to_source, and glossary", () => {
    const segs: SubtitleSegment[] = [
      {
        index: 1,
        start_ms: 2000,
        end_ms: 2600,
        text_ja: "フリーレン、急いで！",
        text_zh: "芙里连快一点跑起来吧大家都在等",
      },
      {
        index: 2,
        start_ms: 1000,
        end_ms: 1800,
        text_ja: "そのままの台詞",
        text_zh: "そのままの台詞",
      },
    ];
    expect(computeCps(segs[0])).toBeGreaterThan(10);
    const report = inspectSubtitlesLocal(
      segs,
      [{ src: "フリーレン", dst: "芙莉莲", note: "" }],
      DEFAULT_QC_CONFIG
    );
    const codes = new Set(report.issues.map((i) => i.code));
    expect(codes.has("high_cps")).toBe(true);
    expect(codes.has("out_of_order")).toBe(true);
    expect(codes.has("identical_to_source")).toBe(true);
    expect(codes.has("glossary_mismatch")).toBe(true);
    expect(report.error_count).toBeGreaterThanOrEqual(1);
  });
});
