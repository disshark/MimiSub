import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Clock,
  Download,
  FileUp,
  Film,
  Keyboard,
  Languages,
  Link2,
  Loader2,
  Merge,
  Play,
  Plus,
  Redo2,
  RefreshCw,
  Save,
  Scissors,
  Search,
  ShieldCheck,
  Sparkles,
  Square,
  Subtitles,
  Trash2,
  Undo2,
  Wand2,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { api, formatMs, parseMs, subscribeJobEvents, uploadSubtitle, withAuthToken } from "../api";
import type {
  AppConfig,
  EmbedMode,
  GlossaryEntry,
  JobDetail,
  JobSummary,
  QCIssue,
  SubtitleSegment,
  VideoCompatInfo,
} from "../types";
import {
  autoFixOverlaps,
  computeCps,
  DEFAULT_QC_CONFIG,
  insertSegmentAfter,
  inspectSubtitlesLocal,
  mergeSegmentWithNext,
  reindexSegments,
  shiftAllSegments,
  splitSegmentAt,
} from "../utils/subtitleUtils";

interface EditorViewProps {
  config: AppConfig;
  glossary: GlossaryEntry[];
  jobs: JobSummary[];
  activeJob: JobDetail | null;
  onSelectJob: (jobId: string) => Promise<void>;
  onJobUpdated: (job: JobDetail) => void;
  onSaveGlossary: (entries: GlossaryEntry[]) => Promise<void>;
  onDirtyChange: (dirty: boolean) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

type OverlayMode = "bilingual" | "zh" | "ja" | "off";

const MAX_UNDO_HISTORY = 50;

interface TimestampInputProps {
  valueMs: number;
  onCommit: (nextMs: number) => void;
}

const TimestampInput = memo(function TimestampInput({ valueMs, onCommit }: TimestampInputProps) {
  const [draft, setDraft] = useState(() => formatMs(valueMs));
  const [focused, setFocused] = useState(false);
  const [invalid, setInvalid] = useState(false);

  // Sync controlled display whenever prop updates externally (e.g., overlap fix, shift, split, undo)
  useEffect(() => {
    if (!focused) {
      setDraft(formatMs(valueMs));
      setInvalid(false);
    }
  }, [valueMs, focused]);

  const commit = () => {
    const parsed = parseMs(draft);
    if (parsed === null) {
      setInvalid(true);
      setDraft(formatMs(valueMs));
      return;
    }
    setInvalid(false);
    if (parsed !== valueMs) {
      onCommit(parsed);
    }
  };

  return (
    <input
      type="text"
      value={draft}
      onFocus={() => setFocused(true)}
      onChange={(e) => {
        setDraft(e.target.value);
        setInvalid(false);
      }}
      onBlur={() => {
        setFocused(false);
        commit();
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          e.currentTarget.blur();
        }
      }}
      className={`w-24 rounded border bg-zinc-900 px-1.5 py-0.5 text-center text-zinc-300 focus:outline-none ${
        invalid
          ? "border-rose-500 text-rose-300"
          : "border-white/10 focus:border-indigo-500"
      }`}
    />
  );
});

interface SubtitleRowProps {
  seg: SubtitleSegment;
  isPlaying: boolean;
  isSelected: boolean;
  hasVideoTrack: boolean;
  rowIssues: QCIssue[];
  isRetranslating: boolean;
  onSelect: (index: number, startMs: number) => void;
  onPlayRow: (index: number, startMs: number) => void;
  onUpdate: (index: number, patch: Partial<SubtitleSegment>) => void;
  onRetranslateSingle: (index: number) => void;
  onInsertAfter: (index: number) => void;
  onSplit: (index: number) => void;
  onMergeNext: (index: number) => void;
  onDelete: (index: number) => void;
}

const SubtitleRow = memo(function SubtitleRow({
  seg,
  isPlaying,
  isSelected,
  hasVideoTrack,
  rowIssues,
  isRetranslating,
  onSelect,
  onPlayRow,
  onUpdate,
  onRetranslateSingle,
  onInsertAfter,
  onSplit,
  onMergeNext,
  onDelete,
}: SubtitleRowProps) {
  const hasErr = rowIssues.some((i) => i.severity === "error");
  const cps = computeCps(seg);

  return (
    <div
      data-seg-index={seg.index}
      onClick={() => onSelect(seg.index, seg.start_ms)}
      className={`rounded-xl border p-3 transition ${
        isPlaying
          ? "border-indigo-500/70 bg-indigo-500/10 ring-1 ring-indigo-500/40"
          : isSelected
            ? "border-indigo-400/50 bg-zinc-900/90"
            : hasErr
              ? "border-rose-500/40 bg-rose-950/20"
              : rowIssues.length > 0
                ? "border-amber-500/30 bg-amber-950/10"
                : "border-white/5 bg-zinc-950/70 hover:border-white/15"
      }`}
    >
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <span className="inline-flex h-5 min-w-6 items-center justify-center rounded bg-zinc-800 px-1.5 font-mono text-[11px] font-semibold text-zinc-300">
            #{seg.index}
          </span>
          {cps > 0 && (
            <span
              className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                cps > 10
                  ? "bg-amber-500/20 text-amber-300"
                  : "bg-zinc-900 text-zinc-500"
              }`}
            >
              {cps.toFixed(1)} 字/秒
            </span>
          )}
          {hasVideoTrack && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onPlayRow(seg.index, seg.start_ms);
              }}
              title="跳到该句并播放"
              className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-indigo-300"
            >
              <Play className="h-3.5 w-3.5" />
            </button>
          )}

          {/* Pro Line Actions */}
          <div className="ml-1 flex items-center gap-0.5" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              title="单句上下文 AI 重译"
              disabled={isRetranslating}
              onClick={() => onRetranslateSingle(seg.index)}
              className="rounded p-1 text-zinc-400 hover:bg-indigo-500/20 hover:text-indigo-300"
            >
              {isRetranslating ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
            </button>
            <button
              type="button"
              title="在下方插入新行"
              onClick={() => onInsertAfter(seg.index)}
              className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-emerald-300"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              title="拆分为两句"
              onClick={() => onSplit(seg.index)}
              className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-sky-300"
            >
              <Scissors className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              title="与下一句合并"
              onClick={() => onMergeNext(seg.index)}
              className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-violet-300"
            >
              <Merge className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              title="删除该句"
              onClick={() => onDelete(seg.index)}
              className="rounded p-1 text-zinc-500 hover:bg-rose-500/20 hover:text-rose-400"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div
          className="flex items-center gap-1.5 font-mono text-[11px]"
          onClick={(e) => e.stopPropagation()}
        >
          <TimestampInput
            valueMs={seg.start_ms}
            onCommit={(nextStart) =>
              onUpdate(seg.index, {
                start_ms: nextStart,
                end_ms: Math.max(nextStart + 100, seg.end_ms),
              })
            }
          />
          <span className="text-zinc-600">→</span>
          <TimestampInput
            valueMs={seg.end_ms}
            onCommit={(nextEnd) =>
              onUpdate(seg.index, {
                end_ms: Math.max(seg.start_ms + 100, nextEnd),
              })
            }
          />
        </div>
      </div>

      {/* QC Issue Badges */}
      {rowIssues.length > 0 && (
        <div className="mb-2 flex flex-wrap gap-1.5">
          {rowIssues.map((iss, i) => (
            <span
              key={i}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] ${
                iss.severity === "error"
                  ? "bg-rose-500/20 text-rose-300"
                  : "bg-amber-500/15 text-amber-300"
              }`}
            >
              <AlertTriangle className="h-3 w-3" />
              {iss.message}
            </span>
          ))}
        </div>
      )}

      <div className="space-y-1.5" onClick={(e) => e.stopPropagation()}>
        <input
          type="text"
          value={seg.text_ja}
          onChange={(e) => onUpdate(seg.index, { text_ja: e.target.value })}
          placeholder="Source / 原文..."
          className="w-full rounded-lg border border-white/5 bg-zinc-900/70 px-2.5 py-1.5 text-xs text-zinc-400 focus:border-indigo-500/60 focus:text-zinc-100 focus:outline-none"
        />
        <input
          type="text"
          value={seg.text_zh}
          onChange={(e) => onUpdate(seg.index, { text_zh: e.target.value })}
          placeholder="Translation / 译文..."
          className="w-full rounded-lg border border-white/10 bg-zinc-900 px-2.5 py-1.5 text-sm font-medium text-white focus:border-indigo-500 focus:outline-none"
        />
      </div>
    </div>
  );
});

export function EditorView({
  config,
  glossary,
  jobs,
  activeJob,
  onSelectJob,
  onJobUpdated,
  onSaveGlossary,
  onDirtyChange,
  onNotify,
}: EditorViewProps) {
  const { t } = useTranslation();
  const [segments, setSegments] = useState<SubtitleSegment[]>([]);
  const [undoStack, setUndoStack] = useState<SubtitleSegment[][]>([]);
  const [redoStack, setRedoStack] = useState<SubtitleSegment[][]>([]);
  const [dirty, setDirty] = useState<boolean>(false);
  const [selectedIndex, setSelectedIndex] = useState<number>(1);
  const [search, setSearch] = useState<string>("");
  const [onlyIssues, setOnlyIssues] = useState<boolean>(false);
  const [autoScroll, setAutoScroll] = useState<boolean>(true);
  const [shiftMsInput, setShiftMsInput] = useState<string>("200");
  const [currentTimeMs, setCurrentTimeMs] = useState<number>(0);
  const [overlayMode, setOverlayMode] = useState<OverlayMode>("bilingual");
  const [saving, setSaving] = useState<boolean>(false);
  const [bgTask, setBgTask] = useState<{ label: string; progress: number } | null>(null);
  const [retranslatingLine, setRetranslatingLine] = useState<number | null>(null);
  const [extractingGlossary, setExtractingGlossary] = useState<boolean>(false);
  const [extractedTerms, setExtractedTerms] = useState<GlossaryEntry[]>([]);
  const [videoCompat, setVideoCompat] = useState<VideoCompatInfo | null>(null);
  const [useCompatVideo, setUseCompatVideo] = useState<boolean>(false);
  const [preparingPreview, setPreparingPreview] = useState<boolean>(false);
  const [attachPathInput, setAttachPathInput] = useState<string>("");
  const [videoError, setVideoError] = useState<boolean>(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const listContainerRef = useRef<HTMLDivElement>(null);
  const subUploadRef = useRef<HTMLInputElement>(null);
  const segmentsRef = useRef<SubtitleSegment[]>(segments);
  segmentsRef.current = segments;

  const setDirtySynced = useCallback(
    (next: boolean) => {
      setDirty(next);
      onDirtyChange(next);
    },
    [onDirtyChange]
  );

  // Sync segments when opening a new job or after server save/retranslate completes
  useEffect(() => {
    setSegments(activeJob?.segments ?? []);
    setUndoStack([]);
    setRedoStack([]);
    setDirtySynced(false);
    setSelectedIndex(activeJob?.segments[0]?.index ?? 1);
    setCurrentTimeMs(0);
    setExtractedTerms([]);
    setVideoError(false);
    setUseCompatVideo(Boolean(activeJob?.preview_video));
  }, [activeJob?.id, activeJob?.updated_at, setDirtySynced]);

  const hasVideoTrack =
    activeJob != null &&
    /\.(mp4|mkv|mov|avi|webm|flv|m4v|ts)$/i.test(activeJob.video_name);

  // Check browser video compatibility (MKV / HEVC / 10-bit / FLAC detection)
  useEffect(() => {
    if (!activeJob || !hasVideoTrack) {
      setVideoCompat(null);
      return;
    }
    let cancelled = false;
    (async () => {
      try {
        const info = await api.getVideoInfo(activeJob.id);
        if (!cancelled) {
          setVideoCompat(info);
          if (info.preview_ready && !info.compatible) {
            setUseCompatVideo(true);
          }
        }
      } catch {
        if (!cancelled) setVideoCompat(null);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeJob?.id, activeJob?.video_path, hasVideoTrack]);

  // Zero-latency local QC matching backend `qc.py` (including CPS + glossary + overlaps)
  const qcReport = useMemo(
    () => inspectSubtitlesLocal(segments, glossary, config.qc ?? DEFAULT_QC_CONFIG),
    [segments, glossary, config.qc]
  );

  const completedJobs = useMemo(
    () => jobs.filter((j) => j.status === "completed" || j.segment_count > 0),
    [jobs]
  );

  const issuesByIndex = useMemo(() => {
    const map = new Map<number, QCIssue[]>();
    for (const issue of qcReport.issues) {
      const list = map.get(issue.segment_index) ?? [];
      list.push(issue);
      map.set(issue.segment_index, list);
    }
    return map;
  }, [qcReport]);

  const playingSegment = useMemo(
    () => segments.find((s) => currentTimeMs >= s.start_ms && currentTimeMs <= s.end_ms) ?? null,
    [segments, currentTimeMs]
  );

  // Auto-scroll timeline list to follow video playback
  useEffect(() => {
    if (!autoScroll || !playingSegment || !listContainerRef.current) return;
    const el = listContainerRef.current.querySelector(
      `[data-seg-index="${playingSegment.index}"]`
    );
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [playingSegment?.index, autoScroll]);

  const filteredSegments = useMemo(() => {
    const q = search.trim().toLowerCase();
    return segments.filter((s) => {
      if (onlyIssues && !issuesByIndex.has(s.index)) return false;
      if (!q) return true;
      return (
        s.text_ja.toLowerCase().includes(q) ||
        s.text_zh.toLowerCase().includes(q) ||
        String(s.index) === q
      );
    });
  }, [segments, search, onlyIssues, issuesByIndex]);

  const seekTo = useCallback((ms: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = Math.max(0, ms / 1000);
    }
    setCurrentTimeMs(ms);
  }, []);

  const commitSegments = useCallback(
    (next: SubtitleSegment[]) => {
      setUndoStack((prev) => [...prev.slice(-(MAX_UNDO_HISTORY - 1)), segmentsRef.current]);
      setRedoStack([]);
      setSegments(reindexSegments(next));
      setDirtySynced(true);
    },
    [setDirtySynced]
  );

  const handleUndo = useCallback(() => {
    setUndoStack((prev) => {
      if (prev.length === 0) return prev;
      const previous = prev[prev.length - 1];
      setRedoStack((r) => [...r.slice(-(MAX_UNDO_HISTORY - 1)), segmentsRef.current]);
      setSegments(previous);
      setDirtySynced(true);
      return prev.slice(0, -1);
    });
  }, [setDirtySynced]);

  const handleRedo = useCallback(() => {
    setRedoStack((prev) => {
      if (prev.length === 0) return prev;
      const next = prev[prev.length - 1];
      setUndoStack((u) => [...u.slice(-(MAX_UNDO_HISTORY - 1)), segmentsRef.current]);
      setSegments(next);
      setDirtySynced(true);
      return prev.slice(0, -1);
    });
  }, [setDirtySynced]);

  const handleUpdateSegment = useCallback(
    (index: number, patch: Partial<SubtitleSegment>) => {
      setUndoStack((prev) => [...prev.slice(-(MAX_UNDO_HISTORY - 1)), segmentsRef.current]);
      setRedoStack([]);
      setSegments((prev) => prev.map((s) => (s.index === index ? { ...s, ...patch } : s)));
      setDirtySynced(true);
    },
    [setDirtySynced]
  );

  const handleSelectRow = useCallback(
    (index: number, startMs: number) => {
      setSelectedIndex(index);
      if (hasVideoTrack) seekTo(startMs);
    },
    [hasVideoTrack, seekTo]
  );

  const handlePlayRow = useCallback(
    (index: number, startMs: number) => {
      setSelectedIndex(index);
      seekTo(startMs);
      void videoRef.current?.play();
    },
    [seekTo]
  );

  const handleInsertAfter = useCallback(
    (index: number) => {
      commitSegments(insertSegmentAfter(segmentsRef.current, index));
    },
    [commitSegments]
  );

  const handleDelete = useCallback(
    (index: number) => {
      if (segmentsRef.current.length <= 1) {
        onNotify("至少保留 1 条字幕行", "info");
        return;
      }
      commitSegments(segmentsRef.current.filter((s) => s.index !== index));
    },
    [commitSegments, onNotify]
  );

  const handleMergeNext = useCallback(
    (index: number) => {
      commitSegments(mergeSegmentWithNext(segmentsRef.current, index));
    },
    [commitSegments]
  );

  const handleSplit = useCallback(
    (index: number) => {
      commitSegments(splitSegmentAt(segmentsRef.current, index));
    },
    [commitSegments]
  );

  const handleShiftAll = () => {
    const delta = Number.parseInt(shiftMsInput, 10);
    if (Number.isNaN(delta) || delta === 0) {
      onNotify("请输入非零毫秒数（如 300 或 -500）", "info");
      return;
    }
    const shifted = shiftAllSegments(segments, delta);
    commitSegments(shifted);
    onNotify(`已将全部 ${shifted.length} 句时间轴平移 ${delta > 0 ? "+" : ""}${delta}ms`, "success");
  };

  const handleAutoFixOverlaps = () => {
    const { segments: fixed, fixedCount } = autoFixOverlaps(segments);
    if (fixedCount === 0) {
      onNotify("当前没有时间轴重叠或倒序问题", "info");
      return;
    }
    commitSegments(fixed);
    onNotify(`已自动修复 ${fixedCount} 处时间轴重叠/倒序（请记得保存字幕）`, "success");
  };

  const handleSave = useCallback(async () => {
    if (!activeJob) return;
    setSaving(true);
    try {
      const updated = await api.saveSegments(activeJob.id, segmentsRef.current, config);
      onJobUpdated(updated);
      setDirtySynced(false);
      onNotify("字幕修改已保存并重新导出 .ass / .srt", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "保存失败", "error");
    } finally {
      setSaving(false);
    }
  }, [activeJob, config, onJobUpdated, onNotify, setDirtySynced]);

  // Pro keyboard shortcuts: Ctrl+S, Ctrl+Z, Ctrl+Y, Space, Alt+ArrowUp/Down, [ / ]
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!activeJob) return;
      const target = e.target as HTMLElement | null;
      const inInput =
        target != null &&
        (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable);

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        void handleSave();
        return;
      }
      if (!inInput && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if (!inInput && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        handleRedo();
        return;
      }
      if (e.altKey && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
        e.preventDefault();
        const curList = segmentsRef.current;
        const pos = curList.findIndex((s) => s.index === selectedIndex);
        const nextPos =
          e.key === "ArrowUp"
            ? Math.max(0, (pos === -1 ? 0 : pos) - 1)
            : Math.min(curList.length - 1, (pos === -1 ? 0 : pos) + 1);
        const seg = curList[nextPos];
        if (seg) {
          setSelectedIndex(seg.index);
          if (hasVideoTrack) seekTo(seg.start_ms);
        }
        return;
      }
      if (!inInput && e.code === "Space" && hasVideoTrack && videoRef.current) {
        e.preventDefault();
        if (videoRef.current.paused) void videoRef.current.play();
        else videoRef.current.pause();
        return;
      }
      if (!inInput && (e.key === "[" || e.key === "]") && hasVideoTrack) {
        e.preventDefault();
        const seg = segmentsRef.current.find((s) => s.index === selectedIndex);
        if (!seg) return;
        const nowMs = Math.round((videoRef.current?.currentTime ?? 0) * 1000);
        if (e.key === "[") {
          handleUpdateSegment(seg.index, {
            start_ms: nowMs,
            end_ms: Math.max(nowMs + 200, seg.end_ms),
          });
          onNotify(`已将 #${seg.index} 开始时间设为 ${formatMs(nowMs)}`, "info");
        } else {
          handleUpdateSegment(seg.index, {
            end_ms: Math.max(seg.start_ms + 200, nowMs),
          });
          onNotify(`已将 #${seg.index} 结束时间设为 ${formatMs(nowMs)}`, "info");
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    activeJob,
    handleRedo,
    handleSave,
    handleUndo,
    handleUpdateSegment,
    hasVideoTrack,
    onNotify,
    seekTo,
    selectedIndex,
  ]);

  const watchAsyncJob = useCallback(
    (jobId: string, doneMessage: string) => {
      const unsub = subscribeJobEvents(
        jobId,
        (ev) => {
          if (ev.type === "progress") {
            const p = ev.data as { progress: number; message: string };
            setBgTask({ label: p.message, progress: p.progress });
          } else if (ev.type === "completed") {
            const detail = ev.data as JobDetail;
            setBgTask(null);
            onJobUpdated(detail);
            setDirtySynced(false);
            onNotify(doneMessage, "success");
          } else if (ev.type === "failed" || ev.type === "cancelled") {
            const summary = ev.data as JobSummary;
            setBgTask(null);
            onNotify(summary.error || summary.message || "操作已停止", ev.type === "failed" ? "error" : "info");
            void api.getJob(jobId).then(onJobUpdated);
          }
        },
        () => setBgTask(null)
      );
      return unsub;
    },
    [onJobUpdated, onNotify, setDirtySynced]
  );

  const handleRetranslate = async () => {
    if (!activeJob) return;
    try {
      if (dirty) {
        await api.saveSegments(activeJob.id, segments, config);
        setDirtySynced(false);
      }
      setBgTask({ label: "正在后台重新翻译全部字幕...", progress: 0.05 });
      await api.retranslateJob(activeJob.id, {
        config,
        glossary_entries: glossary,
        use_mock: activeJob.use_mock,
        async_mode: true,
      });
      watchAsyncJob(activeJob.id, "已使用当前 LLM 配置重新翻译全部字幕！");
    } catch (err) {
      setBgTask(null);
      onNotify(err instanceof Error ? err.message : "重译失败", "error");
    }
  };

  const handleRetranslateSingle = useCallback(
    async (segmentIndex: number) => {
      if (!activeJob) return;
      setRetranslatingLine(segmentIndex);
      try {
        if (dirty) {
          await api.saveSegments(activeJob.id, segmentsRef.current, config);
          setDirtySynced(false);
        }
        const updated = await api.retranslateLine(activeJob.id, {
          segment_index: segmentIndex,
          config,
          glossary_entries: glossary,
          use_mock: activeJob.use_mock,
        });
        onJobUpdated(updated);
        onNotify(`已完成第 #${segmentIndex} 句上下文 AI 重译`, "success");
      } catch (err) {
        onNotify(err instanceof Error ? err.message : "单句重译失败", "error");
      } finally {
        setRetranslatingLine(null);
      }
    },
    [activeJob, config, dirty, glossary, onJobUpdated, onNotify, setDirtySynced]
  );

  const handleEmbed = async (mode: EmbedMode) => {
    if (!activeJob) return;
    try {
      if (dirty) {
        await api.saveSegments(activeJob.id, segments, config);
        setDirtySynced(false);
      }
      const modeName = mode === "soft" ? "无损软字幕 MKV 封装" : "硬字幕 MP4 压制";
      setBgTask({ label: `正在后台执行${modeName}...`, progress: 0.05 });
      await api.embedJob(activeJob.id, mode, config, true);
      watchAsyncJob(activeJob.id, `${modeName}完成！`);
    } catch (err) {
      setBgTask(null);
      onNotify(err instanceof Error ? err.message : "视频合成失败", "error");
    }
  };

  const handleExtractGlossary = async () => {
    if (!activeJob) return;
    setExtractingGlossary(true);
    try {
      const res = await api.extractGlossary(activeJob.id, {
        config,
        use_mock: activeJob.use_mock,
      });
      setExtractedTerms(res.entries);
      if (res.entries.length === 0) {
        onNotify("未发现新的专有名词词条", "info");
      } else {
        onNotify(`AI 提取到 ${res.entries.length} 条新专有名词，可一键并入术语表`, "success");
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "提取术语失败", "error");
    } finally {
      setExtractingGlossary(false);
    }
  };

  const handleMergeExtractedGlossary = async () => {
    if (extractedTerms.length === 0) return;
    const map = new Map<string, GlossaryEntry>();
    for (const e of glossary) map.set(e.src, e);
    for (const e of extractedTerms) map.set(e.src, e);
    try {
      await onSaveGlossary(Array.from(map.values()));
      setExtractedTerms([]);
      onNotify("已将 AI 提取的术语并入全局术语表！", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "保存术语表失败", "error");
    }
  };

  const handlePreparePreview = async () => {
    if (!activeJob) return;
    setPreparingPreview(true);
    try {
      await api.preparePreview(activeJob.id);
      setUseCompatVideo(true);
      setVideoError(false);
      onNotify("已生成浏览器兼容预览视频流 (H.264 + AAC)", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "生成预览流失败", "error");
    } finally {
      setPreparingPreview(false);
    }
  };

  const handleAttachVideo = async (customPath?: string) => {
    if (!activeJob) return;
    const targetPath = (customPath ?? attachPathInput).trim();
    if (!targetPath) {
      onNotify("请输入本机视频文件路径", "info");
      return;
    }
    try {
      const updated = await api.attachVideo(activeJob.id, targetPath);
      onJobUpdated(updated);
      setAttachPathInput("");
      onNotify(`已关联视频：${updated.video_name}`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "关联视频失败", "error");
    }
  };

  const handleImportClick = async () => {
    const picker = window.pywebview?.api?.pick_subtitle;
    if (picker) {
      try {
        const picked = await picker();
        if (!picked) return;
        const imported = await api.importSubtitle({ subtitle_path: picked, config });
        onJobUpdated(imported);
        onNotify(`已导入本机字幕（共 ${imported.segments.length} 句）`, "success");
      } catch (err) {
        onNotify(err instanceof Error ? err.message : "导入字幕失败", "error");
      }
      return;
    }
    subUploadRef.current?.click();
  };

  const handleImportExternalSubtitle = async (file: File) => {
    try {
      const up = await uploadSubtitle(file);
      const imported = await api.importSubtitle({
        subtitle_path: up.path,
        config,
      });
      onJobUpdated(imported);
      onNotify(`已导入外部字幕 ${file.name}（共 ${imported.segments.length} 句）`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "导入字幕失败", "error");
    }
  };

  if (!activeJob) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center rounded-2xl border border-dashed border-white/15 bg-zinc-900/40 py-24 text-center">
        <input
          ref={subUploadRef}
          type="file"
          accept=".srt,.ass,.ssa"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleImportExternalSubtitle(f);
          }}
        />
        <Subtitles className="mb-3 h-10 w-10 text-zinc-600" />
        <h3 className="text-base font-semibold text-zinc-200">{t("editor.emptyTitle")}</h3>
        <p className="mt-1 text-xs text-zinc-400">{t("editor.emptyDesc")}</p>
        <div className="mt-5 flex flex-wrap justify-center gap-2.5">
          <button
            type="button"
            onClick={() => void handleImportClick()}
            className="anime-cta inline-flex items-center gap-1.5 rounded-2xl px-4 py-2 text-xs font-bold text-white"
          >
            <FileUp className="h-4 w-4" />
            {t("editor.importSubBtn")}
          </button>
          {completedJobs.map((j) => (
            <button
              key={j.id}
              type="button"
              onClick={() => void onSelectJob(j.id)}
              className="rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3.5 py-2 text-xs text-indigo-200 hover:bg-indigo-500/25"
            >
              {t("editor.openPrefix")}
              {j.video_name}
            </button>
          ))}
        </div>
      </div>
    );
  }

  const videoSrc = withAuthToken(
    `/api/jobs/${activeJob.id}/video${useCompatVideo ? "?compat=1" : ""}`
  );

  return (
    <div className="flex flex-1 flex-col gap-4">
      <input
        ref={subUploadRef}
        type="file"
        accept=".srt,.ass,.ssa"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleImportExternalSubtitle(f);
        }}
      />

      {/* Top Studio Toolbar */}
      <div className="anime-card flex flex-wrap items-center justify-between gap-3 rounded-3xl px-4 py-3 backdrop-blur-md">
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={activeJob.id}
            onChange={(e) => void onSelectJob(e.target.value)}
            className="max-w-xs rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-white focus:border-indigo-500 focus:outline-none"
          >
            {jobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.video_name} ({t("editor.segmentsUnit", { count: j.segment_count })})
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => void handleImportClick()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-pink-200/15 bg-zinc-800 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
          >
            <FileUp className="h-3.5 w-3.5 text-indigo-400" />
            {t("editor.importExternalBtn")}
          </button>

          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={undoStack.length === 0}
              onClick={handleUndo}
              title={t("editor.undoTitle")}
              className="rounded-xl border border-pink-200/15 bg-zinc-800 p-1.5 text-zinc-200 hover:bg-zinc-700 disabled:opacity-35"
            >
              <Undo2 className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              disabled={redoStack.length === 0}
              onClick={handleRedo}
              title={t("editor.redoTitle")}
              className="rounded-xl border border-pink-200/15 bg-zinc-800 p-1.5 text-zinc-200 hover:bg-zinc-700 disabled:opacity-35"
            >
              <Redo2 className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex items-center gap-1.5 rounded-xl border border-pink-200/15 bg-zinc-950 px-2.5 py-1.5">
            <Search className="h-3.5 w-3.5 text-zinc-500" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={t("editor.searchPh")}
              className="w-40 bg-transparent text-xs text-white placeholder-zinc-500 focus:outline-none"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={saving}
            onClick={() => void handleSave()}
            title={t("editor.saveTitle")}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
              dirty
                ? "anime-cta text-white"
                : "border border-pink-200/15 bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
            }`}
          >
            {saving ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Save className="h-3.5 w-3.5" />
            )}
            {dirty ? t("editor.saveDirtyBtn") : t("editor.saveBtn")}
          </button>

          <button
            type="button"
            disabled={extractingGlossary}
            onClick={() => void handleExtractGlossary()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-pink-200/15 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
          >
            {extractingGlossary ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <BookOpen className="h-3.5 w-3.5 text-amber-400" />
            )}
            {t("editor.extractGlossaryBtn")}
          </button>

          <button
            type="button"
            disabled={bgTask !== null}
            onClick={() => void handleRetranslate()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-pink-200/15 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5 text-indigo-400" />
            {t("editor.retranslateAllBtn")}
          </button>

          {hasVideoTrack && (
            <>
              <button
                type="button"
                disabled={bgTask !== null}
                onClick={() => void handleEmbed("soft")}
                className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/30 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50"
              >
                <Film className="h-3.5 w-3.5" />
                {t("editor.embedSoftBtn")}
              </button>

              <button
                type="button"
                disabled={bgTask !== null}
                onClick={() => void handleEmbed("hard")}
                className="inline-flex items-center gap-1.5 rounded-xl border border-violet-500/30 bg-violet-500/15 px-3 py-1.5 text-xs font-medium text-violet-300 hover:bg-violet-500/25 disabled:opacity-50"
              >
                {t("editor.embedHardBtn")}
              </button>
            </>
          )}
        </div>
      </div>

      {/* Background Async Retranslate / Hardsub Progress Banner */}
      {bgTask && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-indigo-500/40 bg-indigo-500/10 px-4 py-3 text-xs">
          <div className="flex flex-1 items-center gap-3">
            <Loader2 className="h-4 w-4 shrink-0 animate-spin text-indigo-400" />
            <div className="flex-1">
              <div className="mb-1 flex justify-between text-indigo-200">
                <span>{bgTask.label}</span>
                <span className="font-mono">{Math.round(bgTask.progress * 100)}%</span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-zinc-950">
                <div
                  className="h-full rounded-full bg-indigo-500 transition-all"
                  style={{ width: `${Math.round(bgTask.progress * 100)}%` }}
                />
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => void api.cancelJob(activeJob.id)}
            className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/15 px-2.5 py-1 text-rose-300 hover:bg-rose-500/25"
          >
            <Square className="h-3 w-3" />
            {t("editor.cancelBtn")}
          </button>
        </div>
      )}

      {/* AI Extracted Glossary Preview Banner */}
      {extractedTerms.length > 0 && (
        <div className="rounded-2xl border border-amber-500/30 bg-amber-950/20 p-4 text-xs">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-amber-200">
              {t("editor.discoveredTerms", { count: extractedTerms.length })}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void handleMergeExtractedGlossary()}
                className="rounded-lg bg-amber-500 px-3 py-1 font-semibold text-zinc-950 hover:bg-amber-400"
              >
                {t("editor.mergeAllTermsBtn")}
              </button>
              <button
                type="button"
                onClick={() => setExtractedTerms([])}
                className="rounded-lg border border-white/10 px-2.5 py-1 text-zinc-400 hover:text-white"
              >
                {t("editor.ignoreBtn")}
              </button>
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {extractedTerms.map((term, i) => (
              <span
                key={i}
                className="rounded-md border border-amber-500/25 bg-zinc-950/80 px-2 py-1 text-[11px] text-zinc-200"
              >
                {term.src} → <strong className="text-amber-300">{term.dst}</strong>
                {term.note ? <span className="text-zinc-500"> ({term.note})</span> : null}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Pro QC & Global Timing Bar */}
      <div className="anime-card flex flex-wrap items-center justify-between gap-3 rounded-2xl px-4 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-2.5">
          <span className="inline-flex items-center gap-1.5 font-medium text-zinc-300">
            <ShieldCheck className="h-4 w-4 text-indigo-400" />
            {t("editor.qcLabel")}
          </span>
          {qcReport.error_count === 0 && qcReport.warning_count === 0 ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              {t("editor.qcAllPassed", { count: qcReport.total_segments })}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-amber-200">
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
              {t("editor.qcCounts", {
                errors: qcReport.error_count,
                warnings: qcReport.warning_count,
              })}
            </span>
          )}

          <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-zinc-300">
            <input
              type="checkbox"
              checked={onlyIssues}
              onChange={(e) => setOnlyIssues(e.target.checked)}
              className="h-3.5 w-3.5 rounded accent-amber-500"
            />
            {t("editor.onlyIssues")}
          </label>

          <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-zinc-300">
            <input
              type="checkbox"
              checked={autoScroll}
              onChange={(e) => setAutoScroll(e.target.checked)}
              className="h-3.5 w-3.5 rounded accent-indigo-500"
            />
            {t("editor.autoScroll")}
          </label>

          <button
            type="button"
            onClick={handleAutoFixOverlaps}
            className="inline-flex items-center gap-1 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] text-amber-200 hover:bg-amber-500/20"
          >
            <Wand2 className="h-3 w-3" />
            {t("editor.fixOverlapsBtn")}
          </button>
        </div>

        {/* Global Time Shift */}
        <div className="flex items-center gap-1.5">
          <Clock className="h-3.5 w-3.5 text-zinc-400" />
          <span className="text-zinc-400">{t("editor.globalShiftLabel")}</span>
          <input
            type="text"
            value={shiftMsInput}
            onChange={(e) => setShiftMsInput(e.target.value)}
            className="w-16 rounded-lg border border-pink-200/15 bg-zinc-950 px-2 py-1 text-center font-mono text-[11px] text-white focus:border-indigo-500 focus:outline-none"
          />
          <span className="text-zinc-500">ms</span>
          <button
            type="button"
            onClick={handleShiftAll}
            className="rounded-lg border border-pink-200/15 bg-zinc-800 px-2.5 py-1 text-[11px] text-zinc-200 hover:bg-indigo-500 hover:text-white"
          >
            {t("editor.applyShiftBtn")}
          </button>
        </div>
      </div>

      {/* Main Split Editor: Left Video Player + Live Overlay | Right Timeline Table */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Player + Compatibility + Artifacts */}
        <div className="space-y-4 lg:col-span-5">
          {hasVideoTrack ? (
            <div className="overflow-hidden rounded-2xl border border-white/10 bg-black shadow-2xl">
              <div className="relative aspect-video w-full bg-black">
                <video
                  key={videoSrc}
                  ref={videoRef}
                  src={videoSrc}
                  controls
                  onError={() => setVideoError(true)}
                  onTimeUpdate={(e) =>
                    setCurrentTimeMs(Math.round(e.currentTarget.currentTime * 1000))
                  }
                  className="h-full w-full object-contain"
                />
                {overlayMode !== "off" && playingSegment && (
                  <div className="video-overlay-sub pointer-events-none absolute inset-x-4 bottom-12 flex flex-col items-center gap-0.5 text-center">
                    {(overlayMode === "bilingual" || overlayMode === "ja") &&
                      playingSegment.text_ja && (
                        <div className="sub-outline rounded px-2 text-xs font-medium text-zinc-200/95">
                          {playingSegment.text_ja}
                        </div>
                      )}
                    {(overlayMode === "bilingual" || overlayMode === "zh") &&
                      playingSegment.text_zh && (
                        <div className="sub-outline rounded px-2 text-base font-bold text-white sm:text-lg">
                          {playingSegment.text_zh}
                        </div>
                      )}
                  </div>
                )}
              </div>

              {/* MKV / HEVC / 10-bit Browser Compatibility Warning */}
              {(videoError || (videoCompat && !videoCompat.compatible && !useCompatVideo)) && (
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-amber-500/30 bg-amber-950/30 px-3.5 py-2 text-[11px] text-amber-200">
                  <span>
                    {videoCompat?.reasons?.join("; ") || t("editor.browserDecodeWarn")}
                  </span>
                  <button
                    type="button"
                    disabled={preparingPreview}
                    onClick={() => void handlePreparePreview()}
                    className="inline-flex shrink-0 items-center gap-1 rounded-md bg-amber-500 px-2.5 py-1 font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-50"
                  >
                    {preparingPreview ? (
                      <Loader2 className="h-3 w-3 animate-spin" />
                    ) : (
                      <RefreshCw className="h-3 w-3" />
                    )}
                    {t("editor.preparePreviewBtn")}
                  </button>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 bg-zinc-900/90 px-4 py-2.5 text-xs">
                <span className="font-mono text-zinc-300">
                  {t("editor.currentTime", { time: formatMs(currentTimeMs) })}
                </span>
                <div className="flex items-center gap-1">
                  <Languages className="mr-1 h-3.5 w-3.5 text-zinc-500" />
                  {(
                    [
                      ["bilingual", t("editor.overlayBilingual")],
                      ["zh", t("editor.overlayTranslated")],
                      ["ja", t("editor.overlaySource")],
                      ["off", t("editor.overlayOff")],
                    ] as const
                  ).map(([m, label]) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setOverlayMode(m)}
                      className={`rounded-lg px-2 py-0.5 text-[11px] transition ${
                        overlayMode === m
                          ? "bg-indigo-500 text-white"
                          : "bg-zinc-800 text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="anime-card space-y-3 rounded-3xl p-5 text-xs text-zinc-300">
              <p>{t("editor.noVideoNotice")}</p>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={attachPathInput}
                  onChange={(e) => setAttachPathInput(e.target.value)}
                  placeholder={t("editor.attachVideoPh")}
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
                {window.pywebview?.api?.pick_video && (
                  <button
                    type="button"
                    onClick={async () => {
                      const picked = await window.pywebview?.api?.pick_video?.();
                      if (picked) await handleAttachVideo(picked);
                    }}
                    className="shrink-0 rounded-xl border border-pink-200/15 bg-zinc-800 px-2.5 py-1.5 text-zinc-200 hover:bg-zinc-700"
                  >
                    {t("editor.browseBtn")}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => void handleAttachVideo()}
                  className="inline-flex shrink-0 items-center gap-1 rounded-xl bg-indigo-500 px-3 py-1.5 font-medium text-white hover:bg-indigo-400"
                >
                  <Link2 className="h-3.5 w-3.5" />
                  {t("editor.attachVideoBtn")}
                </button>
              </div>
            </div>
          )}

          {/* Download Artifacts Card */}
          <div className="anime-card rounded-3xl p-4">
            <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-zinc-400">
              {t("editor.downloadsTitle")}
            </h3>
            <div className="flex flex-wrap gap-2">
              {Object.keys(activeJob.subtitle_files).map((kind) => (
                <a
                  key={kind}
                  href={withAuthToken(`/api/jobs/${activeJob.id}/download/${kind}`)}
                  download
                  className="inline-flex items-center gap-1.5 rounded-xl border border-pink-200/15 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:border-indigo-500/50 hover:bg-indigo-500/20"
                >
                  <Download className="h-3.5 w-3.5 text-indigo-400" />
                  {t("editor.downloadKind", { kind })}
                </a>
              ))}
              {activeJob.output_video && (
                <a
                  href={withAuthToken(`/api/jobs/${activeJob.id}/download/video`)}
                  download
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500/20 px-3 py-1.5 text-xs font-medium text-emerald-300 ring-1 ring-emerald-500/40 hover:bg-emerald-500/30"
                >
                  <Download className="h-3.5 w-3.5" />
                  {t("editor.downloadVideo")}
                </a>
              )}
            </div>
          </div>

          {/* Shortcut Cheatsheet */}
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-2xl border border-white/5 bg-zinc-900/40 px-4 py-2.5 text-[11px] text-zinc-400">
            <span className="inline-flex items-center gap-1 text-zinc-300">
              <Keyboard className="h-3.5 w-3.5" />
              {t("editor.shortcutsLabel")}
            </span>
            <span>{t("editor.shortcutSave")}</span>
            <span>{t("editor.shortcutUndo")}</span>
            <span>{t("editor.shortcutPlay")}</span>
            <span>{t("editor.shortcutNav")}</span>
            <span>{t("editor.shortcutBounds")}</span>
          </div>
        </div>

        {/* Right: Editable Timeline Subtitle Rows */}
        <div className="anime-card flex h-[calc(100vh-195px)] min-h-[540px] flex-col overflow-hidden rounded-3xl lg:col-span-7">
          <div className="flex items-center justify-between border-b border-white/10 px-4 py-2.5 text-xs text-zinc-400">
            <span>
              {t("editor.showingLines", {
                shown: filteredSegments.length,
                total: segments.length,
                selected: selectedIndex,
              })}
            </span>
            {playingSegment && (
              <span className="font-mono text-indigo-300">
                {t("editor.playingLine", { idx: playingSegment.index })}
              </span>
            )}
          </div>

          <div ref={listContainerRef} className="flex-1 space-y-2 overflow-y-auto p-3">
            {filteredSegments.map((seg) => (
              <SubtitleRow
                key={seg.index}
                seg={seg}
                isPlaying={playingSegment?.index === seg.index}
                isSelected={selectedIndex === seg.index}
                hasVideoTrack={hasVideoTrack}
                rowIssues={issuesByIndex.get(seg.index) ?? []}
                isRetranslating={retranslatingLine === seg.index}
                onSelect={handleSelectRow}
                onPlayRow={handlePlayRow}
                onUpdate={handleUpdateSegment}
                onRetranslateSingle={handleRetranslateSingle}
                onInsertAfter={handleInsertAfter}
                onSplit={handleSplit}
                onMergeNext={handleMergeNext}
                onDelete={handleDelete}
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
