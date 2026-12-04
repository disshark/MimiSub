import { type Dispatch, type SetStateAction, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileVideo,
  FolderOpen,
  KeyRound,
  Languages,
  Loader2,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  Upload,
  Volume2,
  XCircle,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { api, subscribeJobEvents, uploadVideo } from "../api";
import { useLiveModels } from "../hooks/useLiveModels";
import { SOURCE_LANGUAGES, TARGET_LANGUAGES } from "../languages";
import {
  applyAsrPresetToConfig,
  applyLlmPresetToConfig,
  collectModelOptions,
  formatProviderLabel,
} from "../presetUtils";
import type {
  AppConfig,
  AudioTrackInfo,
  EmbedMode,
  GlossaryEntry,
  HealthInfo,
  JobDetail,
  JobSummary,
  ProvidersPayload,
  SubtitleFormat,
} from "../types";
import { SakuraCatMascot } from "./AnimeDecor";
import { ModelSelect } from "./ModelSelect";

interface StudioViewProps {
  config: AppConfig;
  health: HealthInfo | null;
  providers: ProvidersPayload;
  glossary: GlossaryEntry[];
  jobs: JobSummary[];
  activeJob: JobDetail | null;
  onConfigChange: (cfg: AppConfig) => void;
  onSaveConfig: (cfg: AppConfig) => Promise<void>;
  onSwitchProfile: (profile: "local" | "api" | "hybrid" | "cli") => Promise<void>;
  onJobStarted: (job: JobSummary) => void;
  onActiveJobUpdate: Dispatch<SetStateAction<JobDetail | null>>;
  onRefreshJobs: () => Promise<void>;
  onOpenEditor: (jobId: string) => void;
  onOpenSettings: () => void;
  onOpenPlugins: () => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

const STAGE_KEYS = ["audio", "vocals", "asr", "translate", "subtitle", "video"] as const;

export function StudioView({
  config,
  health,
  providers,
  glossary,
  jobs,
  activeJob,
  onConfigChange,
  onSaveConfig,
  onSwitchProfile,
  onJobStarted,
  onActiveJobUpdate,
  onRefreshJobs,
  onOpenEditor,
  onOpenSettings,
  onOpenPlugins,
  onNotify,
}: StudioViewProps) {
  const { t, i18n } = useTranslation();
  const isZh = i18n.language.startsWith("zh");

  const [isDesktop, setIsDesktop] = useState<boolean>(() => Boolean(window.pywebview?.api));
  const [inputMode, setInputMode] = useState<"upload" | "path">(() =>
    window.pywebview?.api ? "path" : "upload"
  );
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [uploadedPaths, setUploadedPaths] = useState<string[]>([]);
  const [localPath, setLocalPath] = useState<string>("");
  const [outputDir, setOutputDir] = useState<string>("");
  const [uploadPct, setUploadPct] = useState<number>(0);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [forceRerun, setForceRerun] = useState<boolean>(false);
  const [starting, setStarting] = useState<boolean>(false);
  const [cleaning, setCleaning] = useState<boolean>(false);
  const [showLogs, setShowLogs] = useState<boolean>(true);
  const [audioTracks, setAudioTracks] = useState<AudioTrackInfo[]>([]);
  const [probingTracks, setProbingTracks] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const logsEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onReady = () => {
      if (window.pywebview?.api) {
        setIsDesktop(true);
        setInputMode("path");
      }
    };
    window.addEventListener("pywebviewready", onReady);
    return () => window.removeEventListener("pywebviewready", onReady);
  }, []);

  const persistConfig = (next: AppConfig) => {
    onConfigChange(next);
    void onSaveConfig(next).catch((err) => {
      onNotify(err instanceof Error ? err.message : t("studio.autoSaveFailed"), "error");
    });
  };

  const isWindows = Boolean(health?.platform?.toLowerCase().includes("windows"));
  const localAsrMissing = Boolean(health && !health.local_asr_installed);
  const mlxAsrMissing = Boolean(health && !health.mlx_installed);
  const demucsMissing = Boolean(health && !health.demucs_installed);
  const activeLocalMissing =
    config.asr.provider === "local_mlx_whisper" ? mlxAsrMissing : localAsrMissing;

  const asrApiPresets = useMemo(
    () => providers.asr.filter((p) => p.mode === "api"),
    [providers.asr]
  );
  const asrLocalPresets = useMemo(
    () =>
      providers.asr.filter(
        (p) =>
          p.mode === "local" &&
          (p.key !== "local_mlx_whisper" || Boolean(health?.apple_silicon))
      ),
    [providers.asr, health?.apple_silicon]
  );
  const llmCliPresets = useMemo(
    () => providers.llm.filter((p) => p.mode === "cli"),
    [providers.llm]
  );
  const llmApiPresets = useMemo(
    () => providers.llm.filter((p) => p.mode === "api"),
    [providers.llm]
  );
  const llmLocalPresets = useMemo(
    () => providers.llm.filter((p) => p.mode === "local"),
    [providers.llm]
  );

  const activeAsrPreset = useMemo(
    () => providers.asr.find((p) => p.key === config.asr.provider),
    [providers.asr, config.asr.provider]
  );
  const activeLlmPreset = useMemo(
    () => providers.llm.find((p) => p.key === config.translator.provider),
    [providers.llm, config.translator.provider]
  );

  const liveAsr = useLiveModels("asr", config);
  const liveLlm = useLiveModels("llm", config);

  const asrModels = useMemo(
    () => collectModelOptions(activeAsrPreset, liveAsr.models),
    [activeAsrPreset, liveAsr.models]
  );
  const llmModels = useMemo(
    () => collectModelOptions(activeLlmPreset, liveLlm.models),
    [activeLlmPreset, liveLlm.models]
  );

  const currentAsrModel = config.asr.mode === "api" ? config.asr.api_model : config.asr.model;
  const currentTargetLang = config.translator.target_language || "zh-CN";
  const hasKnownTarget = TARGET_LANGUAGES.some((l) => l.code === currentTargetLang);
  const currentSourceLang = config.asr.language || "ja";
  const hasKnownSource = SOURCE_LANGUAGES.some((l) => l.code === currentSourceLang);

  const missingApiKey =
    (config.asr.mode === "api" && !config.asr.api_key.trim()) ||
    (config.translator.mode === "api" && !config.translator.api_key.trim());

  const activeProfile: "cli" | "api" | "local" | "custom" =
    config.translator.mode === "cli"
      ? "cli"
      : config.asr.mode === "api" && config.translator.mode === "api"
        ? "api"
        : config.asr.mode === "local" && config.translator.mode === "local"
          ? "local"
          : "custom";

  const sourceBadgeText = (source: string | null) =>
    source ? t(`sources.${source}`, { defaultValue: "" }) : "";

  const probeTracksForPath = async (targetPath: string) => {
    const firstLine = targetPath
      .split(/\r?\n/)
      .map((s) => s.trim())
      .find(Boolean);
    if (!firstLine) {
      setAudioTracks([]);
      return;
    }
    setProbingTracks(true);
    try {
      const info = await api.probeMedia(firstLine);
      setAudioTracks(info.audio_tracks ?? []);
    } catch {
      setAudioTracks([]);
    } finally {
      setProbingTracks(false);
    }
  };

  const handleNativePickVideo = async () => {
    const picked = await window.pywebview?.api?.pick_video?.();
    if (picked) {
      setLocalPath(picked);
      setInputMode("path");
      void probeTracksForPath(picked);
    }
  };

  const handleNativePickFolder = async () => {
    const picked = await window.pywebview?.api?.pick_directory?.();
    if (picked) {
      setLocalPath(picked);
      setInputMode("path");
      setAudioTracks([]);
    }
  };

  const handleNativePickOutputDir = async () => {
    const picked = await window.pywebview?.api?.pick_directory?.();
    if (picked) setOutputDir(picked);
  };

  // Subscribe to SSE updates when active job is queued or running
  useEffect(() => {
    if (!activeJob || !["queued", "running"].includes(activeJob.status)) return;
    const jobId = activeJob.id;
    const unsub = subscribeJobEvents(jobId, (ev) => {
      if (ev.type === "snapshot" || ev.type === "completed") {
        const detail = ev.data as JobDetail;
        onActiveJobUpdate(detail);
        if (ev.type === "completed") {
          void onRefreshJobs();
          onNotify(t("studio.jobDoneNotify", { name: detail.video_name }), "success");
        }
      } else if (ev.type === "status") {
        const summary = ev.data as JobSummary;
        onActiveJobUpdate((prev) => (prev && prev.id === jobId ? { ...prev, ...summary } : prev));
        void onRefreshJobs();
      } else if (ev.type === "log") {
        const { line } = ev.data as { line: string };
        onActiveJobUpdate((prev) =>
          prev && prev.id === jobId ? { ...prev, logs: [...prev.logs.slice(-299), line] } : prev
        );
      } else if (ev.type === "progress") {
        const p = ev.data as {
          stage: string;
          progress: number;
          message: string;
          log: string;
        };
        onActiveJobUpdate((prev) =>
          prev && prev.id === jobId
            ? {
                ...prev,
                status: "running",
                stage: p.stage,
                progress: p.progress,
                message: p.message,
                logs: [...prev.logs.slice(-299), p.log],
              }
            : prev
        );
      } else if (ev.type === "failed" || ev.type === "cancelled") {
        const summary = ev.data as JobSummary;
        onActiveJobUpdate((prev) =>
          prev && prev.id === jobId
            ? {
                ...prev,
                ...summary,
                logs: [...prev.logs.slice(-299), `[${ev.type.toUpperCase()}] ${summary.message}`],
              }
            : prev
        );
        void onRefreshJobs();
        if (ev.type === "failed") {
          onNotify(summary.error || t("studio.jobFailedNotify"), "error");
        }
      }
    });
    return unsub;
  }, [activeJob?.id, activeJob?.status, onActiveJobUpdate, onNotify, onRefreshJobs, t]);

  useEffect(() => {
    logsEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeJob?.logs.length]);

  const handleFilesPick = async (files: FileList | File[]) => {
    const list = Array.from(files);
    if (list.length === 0) return;
    setSelectedFiles(list);
    setUploadedPaths([]);
    setIsUploading(true);
    setUploadPct(0);
    const paths: string[] = [];
    try {
      for (let i = 0; i < list.length; i++) {
        const file = list[i];
        const res = await uploadVideo(file, (pct) => {
          const overall = Math.round(((i + pct / 100) / list.length) * 100);
          setUploadPct(overall);
        });
        paths.push(res.path);
      }
      setUploadedPaths(paths);
      onNotify(
        list.length === 1
          ? t("studio.uploadedOne", { name: list[0].name })
          : t("studio.uploadedMany", { count: list.length }),
        "success"
      );
      if (paths.length === 1) {
        void probeTracksForPath(paths[0]);
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("studio.uploadFailed"), "error");
    } finally {
      setIsUploading(false);
    }
  };

  const handleStart = async () => {
    const rawPaths =
      inputMode === "upload"
        ? uploadedPaths
        : localPath
            .split(/\r?\n/)
            .map((line) => line.trim())
            .filter(Boolean);

    if (rawPaths.length === 0) {
      onNotify(
        inputMode === "upload" ? t("studio.needUploadErr") : t("studio.needPathErr"),
        "error"
      );
      return;
    }

    setStarting(true);
    try {
      const maybeBatch =
        rawPaths.length > 1 ||
        !/\.(mp4|mkv|mov|avi|webm|flv|m4v|ts)$/i.test(rawPaths[0]);

      if (maybeBatch) {
        const res = await api.createBatchJobs({
          paths: rawPaths,
          output_dir: outputDir.trim() || null,
          config,
          force: forceRerun,
          use_mock: false,
          glossary_entries: glossary,
        });
        if (res.jobs.length > 0) {
          onJobStarted(res.jobs[0]);
          const detail = await api.getJob(res.jobs[0].id);
          onActiveJobUpdate(detail);
        }
        await onRefreshJobs();
        onNotify(t("studio.batchQueued", { count: res.count }), "success");
      } else {
        const created = await api.createJob({
          video_path: rawPaths[0],
          output_dir: outputDir.trim() || null,
          config,
          force: forceRerun,
          use_mock: false,
          glossary_entries: glossary,
        });
        onJobStarted(created);
        const detail = await api.getJob(created.id);
        onActiveJobUpdate(detail);
        await onRefreshJobs();
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("studio.startFailed"), "error");
    } finally {
      setStarting(false);
    }
  };

  const handleCancel = async () => {
    if (!activeJob) return;
    try {
      await api.cancelJob(activeJob.id);
      onNotify(t("studio.cancelSent"), "info");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("studio.cancelFailed"), "error");
    }
  };

  const handleDeleteJob = async (jobId: string) => {
    try {
      await api.deleteJob(jobId);
      if (activeJob?.id === jobId) {
        onActiveJobUpdate(null);
      }
      await onRefreshJobs();
      onNotify(t("studio.jobRemoved"), "info");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("studio.deleteJobFailed"), "error");
    }
  };

  const handleCleanupWorkspace = async () => {
    setCleaning(true);
    try {
      const res = await api.cleanupWorkspace();
      const mb = (res.reclaimed_bytes / 1024 / 1024).toFixed(1);
      onNotify(
        t("studio.cleanupDone", {
          uploads: res.removed_uploads,
          caches: res.removed_caches,
          mb,
        }),
        "success"
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("studio.cleanupFailed"), "error");
    } finally {
      setCleaning(false);
    }
  };

  const activeStageIndex = activeJob
    ? STAGE_KEYS.findIndex((s) => s === activeJob.stage)
    : -1;

  return (
    <div className="flex flex-1 flex-col gap-5">
      {/* Step 1: Compact Direct Engine & Model Dropdown Bar (Auto-Saved) */}
      <section className="anime-card rounded-3xl p-5 backdrop-blur-md">
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-full bg-pink-400/20 px-2.5 py-0.5 text-[11px] font-bold text-pink-200 ring-1 ring-pink-300/30">
              STEP 01
            </span>
            <h2 className="text-sm font-bold text-white">{t("studio.step1Title")}</h2>
            {config.translator.mode === "cli" && (
              <span className="rounded-full bg-emerald-400/15 px-2.5 py-0.5 text-[11px] text-emerald-200 ring-1 ring-emerald-300/25">
                {t("studio.cliNoKey")}
              </span>
            )}
            {missingApiKey && (
              <button
                type="button"
                onClick={onOpenSettings}
                className="inline-flex items-center gap-1 rounded-full border border-amber-400/40 bg-amber-400/15 px-2.5 py-0.5 text-[11px] font-medium text-amber-200 hover:bg-amber-400/25"
              >
                <KeyRound className="h-3 w-3" />
                {t("studio.missingApiKey")}
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="hidden text-[11px] text-zinc-400 sm:inline">
              {t("studio.quickPresets")}
            </span>
            {(
              [
                { key: "cli", label: t("studio.presetCli") },
                { key: "api", label: t("studio.presetApi") },
                { key: "local", label: t("studio.presetLocal") },
              ] as const
            ).map((preset) => (
              <button
                key={preset.key}
                type="button"
                onClick={() => void onSwitchProfile(preset.key)}
                className={`rounded-full px-3 py-1 text-[11px] font-medium transition ${
                  activeProfile === preset.key
                    ? "bg-pink-400/25 text-pink-100 ring-1 ring-pink-300/50"
                    : "border border-pink-200/15 bg-zinc-950/60 text-zinc-300 hover:border-pink-300/35 hover:text-pink-100"
                }`}
              >
                {preset.label}
              </button>
            ))}
            <button
              type="button"
              onClick={onOpenSettings}
              className="inline-flex items-center gap-1 rounded-full border border-pink-200/15 bg-zinc-800/80 px-3 py-1 text-[11px] text-zinc-200 hover:bg-zinc-700 hover:text-white"
            >
              <Sliders className="h-3 w-3" />
              {t("studio.keysAndGlossary")}
            </button>
          </div>
        </div>

        {/* Helpful 1-line tip when optional local ASR plugin is not installed yet */}
        {config.asr.mode === "local" && activeLocalMissing && (
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            <span className="inline-flex items-center gap-1.5">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-300" />
              {t("studio.portableAsrHint")}
            </span>
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={onOpenPlugins}
                className="rounded-lg bg-indigo-500/25 px-2.5 py-1 text-[11px] font-medium text-indigo-200 ring-1 ring-indigo-400/40 hover:bg-indigo-500/35"
              >
                {t("studio.installPluginBtn")}
              </button>
              <button
                type="button"
                onClick={() => void onSwitchProfile("cli")}
                className="rounded-lg bg-amber-500/20 px-2.5 py-1 text-[11px] font-medium text-amber-100 ring-1 ring-amber-400/40 hover:bg-amber-500/30"
              >
                {t("studio.switchToGroqCli")}
              </button>
            </div>
          </div>
        )}

        {/* Two Clean Dropdown Columns: ASR (left) + LLM (right) */}
        <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
          {/* ASR Selector */}
          <div className="rounded-2xl border border-pink-200/15 bg-zinc-950/55 p-3.5">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-semibold text-pink-200">{t("studio.asrTitle")}</span>
              <span className="rounded-full bg-pink-400/10 px-2 py-0.5 text-[10px] text-pink-200/80">
                {config.asr.mode === "api" ? t("studio.modeApi") : t("studio.modeLocal")}
              </span>
            </div>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">
                  {t("studio.provider")}
                </label>
                <select
                  value={config.asr.provider}
                  onChange={(e) => {
                    const preset = providers.asr.find((p) => p.key === e.target.value);
                    if (preset) persistConfig(applyAsrPresetToConfig(config, preset));
                  }}
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                >
                  <optgroup label={t("studio.groupCloudApiRecommended")}>
                    {asrApiPresets.map((p) => (
                      <option key={p.key} value={p.key}>
                        {formatProviderLabel("asr", p, i18n.language)}
                      </option>
                    ))}
                  </optgroup>
                  <optgroup label={t("studio.groupLocalModels")}>
                    {asrLocalPresets.map((p) => {
                      const missing =
                        p.key === "local_mlx_whisper" ? mlxAsrMissing : localAsrMissing;
                      return (
                        <option key={p.key} value={p.key}>
                          {formatProviderLabel("asr", p, i18n.language)}
                          {missing ? t("studio.localDepMissing") : ""}
                        </option>
                      );
                    })}
                  </optgroup>
                </select>
              </div>
              <div>
                <div className="mb-1 flex items-center justify-between gap-1 text-[11px]">
                  <span className="truncate text-zinc-400">
                    {t("studio.modelList")}
                    {liveAsr.source && liveAsr.source !== "builtin_fallback" && (
                      <span
                        className="ml-1 text-indigo-400/90"
                        title={sourceBadgeText(liveAsr.source)}
                      >
                        · {sourceBadgeText(liveAsr.source)}
                      </span>
                    )}
                  </span>
                  {config.asr.mode !== "local" && (
                    <button
                      type="button"
                      disabled={liveAsr.loading}
                      onClick={async () => {
                        const res = await liveAsr.refresh();
                        if (res) {
                          onNotify(
                            t("studio.syncedAsr", {
                              count: res.models.length,
                              source: sourceBadgeText(res.source) || res.source_label,
                            }),
                            "success"
                          );
                        }
                      }}
                      title={t("studio.refreshAsrTooltip")}
                      className="inline-flex shrink-0 items-center gap-0.5 text-zinc-400 hover:text-indigo-300 disabled:opacity-50"
                    >
                      <RefreshCw className={`h-3 w-3 ${liveAsr.loading ? "animate-spin" : ""}`} />
                      {t("studio.refresh")}
                    </button>
                  )}
                </div>
                <ModelSelect
                  value={currentAsrModel}
                  models={asrModels}
                  accent="indigo"
                  placeholder={t("modelSelect.asrPlaceholder")}
                  onChange={(model) =>
                    onConfigChange({
                      ...config,
                      asr:
                        config.asr.mode === "api"
                          ? { ...config.asr, api_model: model }
                          : { ...config.asr, model },
                    })
                  }
                  onCommit={(model) =>
                    persistConfig({
                      ...config,
                      asr:
                        config.asr.mode === "api"
                          ? { ...config.asr, api_model: model }
                          : { ...config.asr, model },
                    })
                  }
                />
              </div>
            </div>
          </div>

          {/* LLM Selector */}
          <div className="rounded-2xl border border-emerald-200/15 bg-zinc-950/55 p-3.5">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-semibold text-emerald-200">{t("studio.llmTitle")}</span>
              <span className="rounded-full bg-emerald-400/10 px-2 py-0.5 text-[10px] text-emerald-200/80">
                {config.translator.mode === "cli"
                  ? t("studio.modeCli")
                  : config.translator.mode === "api"
                    ? t("studio.modeApi")
                    : t("studio.modeLocalModel")}
              </span>
            </div>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">
                  {t("studio.provider")}
                </label>
                <select
                  value={config.translator.provider}
                  onChange={(e) => {
                    const preset = providers.llm.find((p) => p.key === e.target.value);
                    if (preset) persistConfig(applyLlmPresetToConfig(config, preset));
                  }}
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-2 text-xs text-zinc-100 focus:border-emerald-500 focus:outline-none"
                >
                  <optgroup label={t("studio.groupCli")}>
                    {llmCliPresets.map((p) => (
                      <option key={p.key} value={p.key}>
                        {formatProviderLabel("llm", p, i18n.language)}
                      </option>
                    ))}
                  </optgroup>
                  <optgroup label={t("studio.groupCloudApi")}>
                    {llmApiPresets.map((p) => (
                      <option key={p.key} value={p.key}>
                        {formatProviderLabel("llm", p, i18n.language)}
                      </option>
                    ))}
                  </optgroup>
                  <optgroup label={t("studio.groupLocalLlm")}>
                    {llmLocalPresets.map((p) => (
                      <option key={p.key} value={p.key}>
                        {formatProviderLabel("llm", p, i18n.language)}
                      </option>
                    ))}
                  </optgroup>
                </select>
              </div>
              <div>
                <div className="mb-1 flex items-center justify-between gap-1 text-[11px]">
                  <span className="truncate text-zinc-400">
                    {t("studio.modelList")}
                    {liveLlm.source && liveLlm.source !== "builtin_fallback" && (
                      <span
                        className="ml-1 text-emerald-400/90"
                        title={sourceBadgeText(liveLlm.source)}
                      >
                        · {sourceBadgeText(liveLlm.source)}
                      </span>
                    )}
                  </span>
                  <button
                    type="button"
                    disabled={liveLlm.loading}
                    onClick={async () => {
                      const res = await liveLlm.refresh();
                      if (res) {
                        onNotify(
                          t("studio.syncedLlm", {
                            count: res.models.length,
                            source: sourceBadgeText(res.source) || res.source_label,
                          }),
                          "success"
                        );
                      }
                    }}
                    title={t("studio.refreshLlmTooltip")}
                    className="inline-flex shrink-0 items-center gap-0.5 text-zinc-400 hover:text-emerald-300 disabled:opacity-50"
                  >
                    <RefreshCw className={`h-3 w-3 ${liveLlm.loading ? "animate-spin" : ""}`} />
                    {t("studio.refresh")}
                  </button>
                </div>
                <ModelSelect
                  value={config.translator.model}
                  models={llmModels}
                  accent="emerald"
                  placeholder={t("modelSelect.llmPlaceholder")}
                  onChange={(model) =>
                    onConfigChange({
                      ...config,
                      translator: { ...config.translator, model },
                    })
                  }
                  onCommit={(model) =>
                    persistConfig({
                      ...config,
                      translator: { ...config.translator, model },
                    })
                  }
                />
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Step 2: Left Launcher & Progress | Right History */}
      <div className="grid flex-1 grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="flex flex-col gap-5 lg:col-span-8">
          <div className="anime-card flex flex-1 flex-col rounded-3xl p-5 backdrop-blur-md">
            <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="rounded-full bg-violet-400/20 px-2.5 py-0.5 text-[11px] font-bold text-violet-200 ring-1 ring-violet-300/30">
                  STEP 02
                </span>
                <h2 className="text-sm font-bold text-white">{t("studio.step2Title")}</h2>
              </div>
              <div className="inline-flex rounded-xl border border-pink-200/15 bg-zinc-950/80 p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setInputMode("path")}
                  className={`rounded-lg px-3 py-1 transition ${
                    inputMode === "path"
                      ? "bg-zinc-800 text-white"
                      : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {t("studio.modePath")}
                </button>
                <button
                  type="button"
                  onClick={() => setInputMode("upload")}
                  className={`rounded-lg px-3 py-1 transition ${
                    inputMode === "upload"
                      ? "bg-zinc-800 text-white"
                      : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {t("studio.modeUpload")}
                </button>
              </div>
            </div>

            {inputMode === "upload" ? (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  if (e.dataTransfer.files?.length) void handleFilesPick(e.dataTransfer.files);
                }}
                onClick={() => fileInputRef.current?.click()}
                className={`studio-grid-bg flex min-h-[150px] flex-1 cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-7 text-center transition ${
                  isDragging
                    ? "border-indigo-400 bg-indigo-500/10"
                    : "border-pink-200/20 bg-zinc-950/60 hover:border-indigo-400/60 hover:bg-zinc-950/80"
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept=".mp4,.mkv,.mov,.avi,.webm,.flv,.m4v,.ts"
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files?.length) void handleFilesPick(e.target.files);
                  }}
                />
                <div className="mb-2.5 rounded-full bg-indigo-500/15 p-2.5 text-indigo-400">
                  {isUploading ? (
                    <Loader2 className="h-5 w-5 animate-spin" />
                  ) : (
                    <Upload className="h-5 w-5" />
                  )}
                </div>
                {selectedFiles.length > 0 ? (
                  <>
                    <p className="text-sm font-medium text-white">
                      {selectedFiles.length === 1
                        ? selectedFiles[0].name
                        : t("studio.selectedMulti", {
                            count: selectedFiles.length,
                            first: selectedFiles[0].name,
                          })}
                    </p>
                    <p className="mt-1 text-xs text-zinc-400">
                      {isUploading
                        ? t("studio.uploadingPct", { pct: uploadPct })
                        : uploadedPaths.length > 0
                          ? t("studio.readyToRun", {
                              mb: (
                                selectedFiles.reduce((acc, f) => acc + f.size, 0) /
                                1024 /
                                1024
                              ).toFixed(1),
                            })
                          : t("studio.waitingUpload")}
                    </p>
                    {isUploading && (
                      <div className="mt-3 h-1.5 w-60 overflow-hidden rounded-full bg-zinc-800">
                        <div
                          className="h-full bg-indigo-500 transition-all"
                          style={{ width: `${uploadPct}%` }}
                        />
                      </div>
                    )}
                  </>
                ) : (
                  <>
                    <p className="text-sm font-medium text-zinc-200">{t("studio.dropTitle")}</p>
                    <p className="mt-1 text-xs text-zinc-400">{t("studio.dropSubtitle")}</p>
                  </>
                )}
              </div>
            ) : (
              <div className="flex flex-1 flex-col space-y-2.5">
                {isDesktop && (
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void handleNativePickVideo()}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-500/20 px-3.5 py-2 text-xs font-medium text-indigo-200 ring-1 ring-indigo-500/40 hover:bg-indigo-500/30"
                    >
                      <FileVideo className="h-3.5 w-3.5" />
                      {t("studio.pickVideoBtn")}
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleNativePickFolder()}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-pink-200/15 bg-zinc-800/80 px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
                    >
                      <FolderOpen className="h-3.5 w-3.5" />
                      {t("studio.pickFolderBtn")}
                    </button>
                  </div>
                )}
                <div className="flex flex-1 items-start gap-2 rounded-2xl border border-pink-200/15 bg-zinc-950/70 px-3.5 py-2.5">
                  <FolderOpen className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400" />
                  <textarea
                    rows={3}
                    value={localPath}
                    onChange={(e) => setLocalPath(e.target.value)}
                    onBlur={() => void probeTracksForPath(localPath)}
                    placeholder={
                      isWindows ? t("studio.pathPlaceholderWin") : t("studio.pathPlaceholderUnix")
                    }
                    className="h-full min-h-[76px] w-full resize-none bg-transparent text-xs text-white placeholder-zinc-500 focus:outline-none"
                  />
                </div>
              </div>
            )}

            {/* Multi-Audio Track Selector */}
            {(audioTracks.length > 1 || probingTracks) && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-500/30 bg-indigo-500/10 px-3.5 py-2 text-xs">
                <span className="inline-flex items-center gap-1.5 text-indigo-200">
                  <Volume2 className="h-3.5 w-3.5" />
                  {probingTracks
                    ? t("studio.probingTracks")
                    : t("studio.tracksDetected", { count: audioTracks.length })}
                </span>
                {audioTracks.length > 1 && (
                  <select
                    value={config.asr.audio_stream_index ?? ""}
                    onChange={(e) =>
                      persistConfig({
                        ...config,
                        asr: {
                          ...config.asr,
                          audio_stream_index:
                            e.target.value === "" ? null : Number(e.target.value),
                        },
                      })
                    }
                    className="rounded-lg border border-pink-200/15 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-100"
                  >
                    <option value="">{t("studio.autoTrack")}</option>
                    {audioTracks.map((tr) => (
                      <option key={tr.audio_index} value={tr.audio_index}>
                        {t("studio.trackOption", {
                          idx: tr.audio_index,
                          lang: tr.language || t("studio.unknownLang"),
                          codec: tr.codec,
                        })}
                        {tr.title ? ` (${tr.title})` : ""}
                      </option>
                    ))}
                  </select>
                )}
              </div>
            )}

            {/* Source / Target Languages + Output Options + Primary CTA */}
            <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              <div>
                <label className="mb-1 flex items-center gap-1 text-[11px] text-zinc-400">
                  <Languages className="h-3 w-3 text-pink-300" />
                  {t("studio.sourceLang")}
                </label>
                <select
                  value={currentSourceLang}
                  onChange={(e) =>
                    persistConfig({
                      ...config,
                      asr: { ...config.asr, language: e.target.value },
                      translator: { ...config.translator, source_language: e.target.value },
                    })
                  }
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-2.5 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                >
                  {!hasKnownSource && (
                    <option value={currentSourceLang}>{currentSourceLang}</option>
                  )}
                  {SOURCE_LANGUAGES.map((l) => (
                    <option key={l.code} value={l.code}>
                      {isZh ? l.labelZh : l.labelEn}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">
                  {t("studio.targetLang")}
                </label>
                <select
                  value={currentTargetLang}
                  onChange={(e) =>
                    persistConfig({
                      ...config,
                      translator: { ...config.translator, target_language: e.target.value },
                    })
                  }
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-2.5 py-2 text-xs text-zinc-100 focus:border-emerald-500 focus:outline-none"
                >
                  {!hasKnownTarget && (
                    <option value={currentTargetLang}>{currentTargetLang}</option>
                  )}
                  {TARGET_LANGUAGES.map((l) => (
                    <option key={l.code} value={l.code}>
                      {isZh ? l.labelZh : l.labelEn}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">
                  {t("studio.subFormat")}
                </label>
                <select
                  value={config.subtitle.format}
                  onChange={(e) =>
                    persistConfig({
                      ...config,
                      subtitle: { ...config.subtitle, format: e.target.value as SubtitleFormat },
                    })
                  }
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-2.5 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                >
                  <option value="both">{t("studio.formats.both")}</option>
                  <option value="bilingual_ass">{t("studio.formats.bilingual_ass")}</option>
                  <option value="zh_ass">{t("studio.formats.zh_ass")}</option>
                  <option value="zh_srt">{t("studio.formats.zh_srt")}</option>
                  <option value="bilingual_srt">{t("studio.formats.bilingual_srt")}</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">
                  {t("studio.embedMode")}
                </label>
                <select
                  value={config.video.embed_mode}
                  onChange={(e) =>
                    persistConfig({
                      ...config,
                      video: { ...config.video, embed_mode: e.target.value as EmbedMode },
                    })
                  }
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-2.5 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                >
                  <option value="soft">{t("studio.embeds.soft")}</option>
                  <option value="hard">{t("studio.embeds.hard")}</option>
                  <option value="none">{t("studio.embeds.none")}</option>
                </select>
              </div>
            </div>

            {/* Output Directory */}
            <div className="mt-3.5">
              <label className="mb-1 block text-[11px] text-zinc-400">
                {t("studio.outputDirLabel")}
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={outputDir}
                  onChange={(e) => setOutputDir(e.target.value)}
                  placeholder={t("studio.outputDirPlaceholder")}
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-2 text-xs text-white placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
                />
                {isDesktop && (
                  <button
                    type="button"
                    onClick={() => void handleNativePickOutputDir()}
                    className="shrink-0 rounded-xl border border-pink-200/15 bg-zinc-800 px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-700"
                  >
                    {t("studio.pickDirBtn")}
                  </button>
                )}
              </div>
            </div>

            {/* Processing Toggles + Primary Launch CTA Row */}
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-pink-200/10 pt-3.5">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-zinc-300">
                <label className="inline-flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={config.demucs.enabled}
                    onChange={(e) => {
                      if (e.target.checked && demucsMissing) {
                        onOpenPlugins();
                        return;
                      }
                      persistConfig({
                        ...config,
                        demucs: { ...config.demucs, enabled: e.target.checked },
                      });
                    }}
                    className="h-4 w-4 rounded border-zinc-700 bg-zinc-900 accent-indigo-500"
                  />
                  <span>{t("studio.demucsLabel")}</span>
                  {demucsMissing && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.preventDefault();
                        onOpenPlugins();
                      }}
                      className="rounded-full bg-indigo-500/20 px-2 py-0.5 text-[10px] font-medium text-indigo-300 hover:bg-indigo-500/30"
                    >
                      {t("studio.installDemucsLink")}
                    </button>
                  )}
                </label>
                <label className="inline-flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={forceRerun}
                    onChange={(e) => setForceRerun(e.target.checked)}
                    className="h-4 w-4 rounded border-zinc-700 bg-zinc-900 accent-indigo-500"
                  />
                  {t("studio.forceRerunLabel")}
                </label>
              </div>

              <button
                type="button"
                disabled={starting || isUploading}
                onClick={() => void handleStart()}
                className="anime-cta inline-flex shrink-0 items-center justify-center gap-2 rounded-2xl px-6 py-2.5 text-sm font-bold text-white disabled:cursor-not-allowed disabled:opacity-50"
              >
                {starting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Sparkles className="h-4 w-4" />
                )}
                {t("studio.startBtn")}
              </button>
            </div>
          </div>

          {/* Live Pipeline Progress Card */}
          {activeJob && (
            <div className="anime-card rounded-3xl p-5 backdrop-blur-md">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  {activeJob.status === "running" || activeJob.status === "queued" ? (
                    <Loader2 className="h-5 w-5 animate-spin text-indigo-400" />
                  ) : activeJob.status === "completed" ? (
                    <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                  ) : (
                    <XCircle className="h-5 w-5 text-rose-400" />
                  )}
                  <div>
                    <h3 className="text-sm font-semibold text-white">{activeJob.video_name}</h3>
                    <p className="text-xs text-zinc-400">{activeJob.message}</p>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  {(activeJob.status === "running" || activeJob.status === "queued") && (
                    <button
                      type="button"
                      onClick={() => void handleCancel()}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/25"
                    >
                      <Square className="h-3.5 w-3.5" />
                      {t("studio.stopBtn")}
                    </button>
                  )}
                  {activeJob.status === "completed" && (
                    <button
                      type="button"
                      onClick={() => onOpenEditor(activeJob.id)}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-emerald-400"
                    >
                      <Play className="h-3.5 w-3.5" />
                      {t("studio.openEditorBtn")}
                    </button>
                  )}
                </div>
              </div>

              {/* 6-Stage Stepper */}
              <div className="mt-4 grid grid-cols-3 gap-2 sm:grid-cols-6">
                {STAGE_KEYS.map((stKey, idx) => {
                  const skipped = stKey === "vocals" && !activeJob.demucs_enabled;
                  const reused = activeJob.reused_stages.includes(stKey);
                  const done =
                    activeJob.status === "completed" || (activeStageIndex > idx && !skipped);
                  const current = activeJob.status === "running" && activeJob.stage === stKey;
                  return (
                    <div
                      key={stKey}
                      className={`rounded-xl border px-2.5 py-2 text-center text-xs transition ${
                        skipped
                          ? "border-white/5 bg-zinc-950/40 text-zinc-600 line-through"
                          : current
                            ? "border-indigo-400/70 bg-indigo-500/20 font-medium text-indigo-200"
                            : done
                              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                              : "border-white/5 bg-zinc-950/70 text-zinc-500"
                      }`}
                    >
                      <div>{t(`studio.stages.${stKey}`)}</div>
                      {reused && (
                        <div className="mt-0.5 text-[10px] text-emerald-400">
                          {t("studio.cacheHit")}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              {/* Progress Bar */}
              <div className="mt-4">
                <div className="mb-1 flex justify-between text-xs text-zinc-400">
                  <span>{t("studio.overallProgress")}</span>
                  <span className="font-mono text-zinc-200">
                    {Math.round(activeJob.progress * 100)}%
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-zinc-950">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      activeJob.status === "failed"
                        ? "bg-rose-500"
                        : activeJob.status === "completed"
                          ? "bg-emerald-500"
                          : "bg-gradient-to-r from-pink-400 via-fuchsia-400 to-sky-300"
                    }`}
                    style={{ width: `${Math.round(activeJob.progress * 100)}%` }}
                  />
                </div>
              </div>

              {/* Terminal Logs */}
              <div className="mt-4">
                <button
                  type="button"
                  onClick={() => setShowLogs((v) => !v)}
                  className="mb-2 inline-flex items-center gap-1.5 text-xs text-zinc-400 hover:text-zinc-200"
                >
                  <Terminal className="h-3.5 w-3.5" />
                  {t("studio.liveLogs", { count: activeJob.logs.length })}
                </button>
                {showLogs && (
                  <div className="max-h-48 overflow-y-auto rounded-xl border border-white/10 bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-zinc-300">
                    {activeJob.logs.map((line, i) => (
                      <div
                        key={i}
                        className={
                          line.includes("[ERROR]")
                            ? "text-rose-400"
                            : line.includes("[DONE]")
                              ? "text-emerald-400"
                              : "text-zinc-300"
                        }
                      >
                        {line}
                      </div>
                    ))}
                    <div ref={logsEndRef} />
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Recent Jobs History */}
        <div className="anime-card flex flex-col rounded-3xl p-5 backdrop-blur-md lg:col-span-4">
          <div className="mb-3 flex items-center justify-between gap-2">
            <h2 className="text-sm font-bold text-white">
              {t("studio.historyTitle", { count: jobs.length })}
            </h2>
            <button
              type="button"
              disabled={cleaning}
              onClick={() => void handleCleanupWorkspace()}
              title={t("studio.cleanupTooltip")}
              className="inline-flex items-center gap-1 rounded-full border border-pink-200/15 bg-zinc-800/80 px-2.5 py-1 text-[11px] text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
            >
              {cleaning ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Trash2 className="h-3 w-3 text-pink-300/80" />
              )}
              {t("studio.cleanupBtn")}
            </button>
          </div>
          {jobs.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center rounded-2xl border border-dashed border-pink-200/20 bg-zinc-950/35 px-4 py-12 text-center">
              <SakuraCatMascot className="mascot-bob mb-3 h-14 w-14 drop-shadow-[0_6px_16px_rgba(244,114,182,0.3)]" />
              <p className="rounded-full border border-pink-200/20 bg-pink-400/10 px-3 py-1 text-xs font-medium text-pink-100">
                {t("studio.emptyBubble")}
              </p>
              <p className="mt-2 text-[11px] text-zinc-400">{t("studio.emptyHint")}</p>
            </div>
          ) : (
            <div className="flex-1 space-y-2.5 overflow-y-auto pr-0.5">
              {jobs.map((job) => {
                const isSelected = activeJob?.id === job.id;
                return (
                  <div
                    key={job.id}
                    onClick={async () => {
                      const detail = await api.getJob(job.id);
                      onActiveJobUpdate(detail);
                    }}
                    className={`cursor-pointer rounded-2xl border p-3 transition ${
                      isSelected
                        ? "border-indigo-500/60 bg-indigo-500/10"
                        : "border-white/5 bg-zinc-950/60 hover:border-pink-200/20"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <p className="truncate text-xs font-medium text-zinc-100">
                        {job.video_name}
                      </p>
                      <div className="flex shrink-0 items-center gap-1.5">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                            job.status === "completed"
                              ? "bg-emerald-500/20 text-emerald-300"
                              : job.status === "failed"
                                ? "bg-rose-500/20 text-rose-300"
                                : job.status === "running"
                                  ? "bg-indigo-500/20 text-indigo-300"
                                  : job.status === "queued"
                                    ? "bg-amber-500/20 text-amber-200"
                                    : "bg-zinc-800 text-zinc-400"
                          }`}
                        >
                          {job.status === "running"
                            ? `${Math.round(job.progress * 100)}%`
                            : t(`studio.status.${job.status}`)}
                        </span>
                        <button
                          type="button"
                          title={t("studio.deleteJobTooltip")}
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleDeleteJob(job.id);
                          }}
                          className="rounded p-0.5 text-zinc-500 hover:bg-rose-500/20 hover:text-rose-400"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                    <div className="mt-1.5 flex items-center justify-between text-[11px] text-zinc-400">
                      <span className="truncate">
                        {job.asr_model} → {job.llm_model}
                      </span>
                      <span className="shrink-0">
                        {t("studio.segmentsCount", { count: job.segment_count })}
                      </span>
                    </div>
                    {job.status === "completed" && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenEditor(job.id);
                        }}
                        className="mt-2.5 w-full rounded-xl bg-zinc-800 py-1.5 text-center text-xs font-medium text-zinc-200 hover:bg-indigo-500 hover:text-white"
                      >
                        {t("studio.openEditorCardBtn")}
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
