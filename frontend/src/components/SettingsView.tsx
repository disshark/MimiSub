import { useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  Eye,
  EyeOff,
  FileUp,
  Loader2,
  Plus,
  RefreshCw,
  Save,
  SlidersHorizontal,
  Trash2,
  Wifi,
  XCircle,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { api, importGlossaryFile, withAuthToken } from "../api";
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
  ConnectionTestResult,
  DeviceType,
  GlossaryEntry,
  HealthInfo,
  PromptPreset,
  ProvidersPayload,
} from "../types";
import { ModelSelect } from "./ModelSelect";
import { PluginsPanel } from "./PluginsPanel";

interface SettingsViewProps {
  config: AppConfig;
  health: HealthInfo | null;
  providers: ProvidersPayload;
  glossary: GlossaryEntry[];
  onConfigChange: (cfg: AppConfig) => void;
  onSaveConfig: (cfg: AppConfig) => Promise<void>;
  onSaveGlossary: (entries: GlossaryEntry[]) => Promise<void>;
  onRefreshHealth: () => Promise<void>;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export function SettingsView({
  config,
  health,
  providers,
  glossary,
  onConfigChange,
  onSaveConfig,
  onSaveGlossary,
  onRefreshHealth,
  onNotify,
}: SettingsViewProps) {
  const { t, i18n } = useTranslation();
  const isZh = i18n.language.startsWith("zh");

  const [showAsrKey, setShowAsrKey] = useState(false);
  const [showLlmKey, setShowLlmKey] = useState(false);
  const [testingAsr, setTestingAsr] = useState(false);
  const [testingLlm, setTestingLlm] = useState(false);
  const [asrResult, setAsrResult] = useState<ConnectionTestResult | null>(null);
  const [llmResult, setLlmResult] = useState<ConnectionTestResult | null>(null);
  const [saving, setSaving] = useState(false);
  const [importingGlossary, setImportingGlossary] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [localGlossary, setLocalGlossary] = useState<GlossaryEntry[]>(glossary);
  const glossaryFileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setLocalGlossary(glossary);
  }, [glossary]);

  const localAsrMissing = Boolean(health && !health.local_asr_installed);
  const mlxAsrMissing = Boolean(health && !health.mlx_installed);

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
    () =>
      collectModelOptions(
        activeAsrPreset,
        asrResult?.ok && asrResult.models.length > 0 ? asrResult.models : liveAsr.models
      ),
    [activeAsrPreset, asrResult, liveAsr.models]
  );
  const llmModels = useMemo(
    () =>
      collectModelOptions(
        activeLlmPreset,
        llmResult?.ok && llmResult.models.length > 0 ? llmResult.models : liveLlm.models
      ),
    [activeLlmPreset, llmResult, liveLlm.models]
  );

  const sourceBadgeText = (source: string | null) =>
    source ? t(`sources.${source}`, { defaultValue: "" }) : "";

  const handleSelectAsrPreset = (key: string) => {
    const preset = providers.asr.find((p) => p.key === key);
    if (!preset) return;
    onConfigChange(applyAsrPresetToConfig(config, preset));
    setAsrResult(null);
  };

  const handleSelectLlmPreset = (key: string) => {
    const preset = providers.llm.find((p) => p.key === key);
    if (!preset) return;
    onConfigChange(applyLlmPresetToConfig(config, preset));
    setLlmResult(null);
  };

  const handleTestAsr = async () => {
    setTestingAsr(true);
    try {
      const res = await api.testAsr(config);
      setAsrResult(res);
      if (res.ok) {
        void liveAsr.refresh();
      }
    } catch (err) {
      setAsrResult({
        ok: false,
        message: err instanceof Error ? err.message : t("settings.testFailed"),
        models: [],
      });
    } finally {
      setTestingAsr(false);
    }
  };

  const handleTestLlm = async () => {
    setTestingLlm(true);
    try {
      const res = await api.testLlm(config);
      setLlmResult(res);
      if (res.ok) {
        void liveLlm.refresh();
      }
    } catch (err) {
      setLlmResult({
        ok: false,
        message: err instanceof Error ? err.message : t("settings.testFailed"),
        models: [],
      });
    } finally {
      setTestingLlm(false);
    }
  };

  const handleImportGlossary = async (file: File) => {
    setImportingGlossary(true);
    try {
      const res = await importGlossaryFile(file);
      setLocalGlossary(res.entries);
      await onSaveGlossary(res.entries);
      onNotify(
        t("settings.glossaryImported", {
          imported: res.imported_count,
          total: res.entries.length,
        }),
        "success"
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("settings.glossaryImportFailed"), "error");
    } finally {
      setImportingGlossary(false);
    }
  };

  const handleSaveAll = async () => {
    setSaving(true);
    try {
      await onSaveConfig(config);
      const validEntries = localGlossary.filter((e) => e.src.trim() && e.dst.trim());
      setLocalGlossary(validEntries);
      await onSaveGlossary(validEntries);
      onNotify(t("settings.savedNotify"), "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("settings.saveFailed"), "error");
    } finally {
      setSaving(false);
    }
  };

  const qc = config.qc ?? {
    min_duration_ms: 450,
    max_duration_ms: 8000,
    max_zh_chars: 28,
    max_cps: 10.0,
  };

  const currentAsrModel = config.asr.mode === "api" ? config.asr.api_model : config.asr.model;
  const currentTargetLang = config.translator.target_language || "zh-CN";

  return (
    <div className="space-y-5 pb-8">
      {/* Top Save Bar */}
      <div className="anime-card flex flex-wrap items-center justify-between gap-3 rounded-3xl px-5 py-4 backdrop-blur-md">
        <div>
          <h2 className="text-sm font-bold text-white">{t("settings.headerTitle")}</h2>
          <p className="text-xs text-zinc-400">{t("settings.headerDesc")}</p>
        </div>
        <button
          type="button"
          disabled={saving}
          onClick={() => void handleSaveAll()}
          className="anime-cta inline-flex items-center gap-2 rounded-2xl px-5 py-2 text-xs font-bold text-white disabled:opacity-50"
        >
          {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
          {t("settings.saveAllBtn")}
        </button>
      </div>

      {/* 1. Essential Engine & Key Setup (Side-by-Side Cards) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* ASR Card */}
        <section className="anime-card flex flex-col justify-between rounded-3xl p-5 backdrop-blur-md">
          <div className="space-y-3.5">
            <div>
              <h3 className="text-sm font-bold text-pink-200">{t("settings.asrHeading")}</h3>
              <p className="mt-0.5 text-xs text-zinc-400">
                {isZh && activeAsrPreset?.description
                  ? activeAsrPreset.description
                  : t("settings.asrDescFallback")}
              </p>
            </div>

            <div>
              <label className="mb-1 block text-xs text-zinc-400">{t("settings.provider")}</label>
              <select
                value={config.asr.provider}
                onChange={(e) => handleSelectAsrPreset(e.target.value)}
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
              <div className="mb-1 flex items-center justify-between text-xs text-zinc-400">
                <span>
                  {t("settings.model")}
                  {liveAsr.source && liveAsr.source !== "builtin_fallback" && (
                    <span className="ml-1.5 text-[11px] text-indigo-400">
                      · {sourceBadgeText(liveAsr.source)} ({asrModels.length})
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
                    className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-indigo-300 disabled:opacity-50"
                  >
                    <RefreshCw className={`h-3 w-3 ${liveAsr.loading ? "animate-spin" : ""}`} />
                    {t("settings.refreshOfficial")}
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
              />
            </div>

            {config.asr.mode === "api" ? (
              <div>
                <label className="mb-1 block text-xs text-zinc-400">
                  {t("settings.apiKeyLabel", {
                    env: config.asr.api_key_env || "MIMISUB_ASR_API_KEY",
                  })}
                </label>
                <div className="flex items-center gap-2 rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-1.5">
                  <input
                    type={showAsrKey ? "text" : "password"}
                    value={config.asr.api_key}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        asr: { ...config.asr, api_key: e.target.value },
                      })
                    }
                    placeholder={t("settings.apiKeyPlaceholder", {
                      env: config.asr.api_key_env || t("settings.envFallback"),
                    })}
                    className="w-full bg-transparent text-xs text-white placeholder-zinc-500 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowAsrKey((v) => !v)}
                    className="text-zinc-500 hover:text-zinc-200"
                  >
                    {showAsrKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>
            ) : (
              <div>
                <label className="mb-1 block text-xs text-zinc-400">
                  {t("settings.deviceLabel")}
                </label>
                <select
                  value={config.asr.device}
                  onChange={(e) =>
                    onConfigChange({
                      ...config,
                      asr: { ...config.asr, device: e.target.value as DeviceType },
                    })
                  }
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                >
                  <option value="auto">{t("settings.deviceAuto")}</option>
                  <option value="cuda">{t("settings.deviceCuda")}</option>
                  <option value="mps">{t("settings.deviceMps")}</option>
                  <option value="cpu">cpu</option>
                </select>
              </div>
            )}
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-3">
            <button
              type="button"
              disabled={testingAsr}
              onClick={() => void handleTestAsr()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-pink-200/15 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
            >
              {testingAsr ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Wifi className="h-3.5 w-3.5" />
              )}
              {t("settings.testConnection")}
            </button>
            {asrResult && (
              <span
                className={`inline-flex items-center gap-1.5 text-xs ${
                  asrResult.ok ? "text-emerald-400" : "text-rose-400"
                }`}
              >
                {asrResult.ok ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                ) : (
                  <XCircle className="h-4 w-4 shrink-0" />
                )}
                <span className="line-clamp-2">{asrResult.message}</span>
              </span>
            )}
          </div>
        </section>

        {/* LLM Card */}
        <section className="anime-card flex flex-col justify-between rounded-3xl p-5 backdrop-blur-md">
          <div className="space-y-3.5">
            <div>
              <h3 className="text-sm font-bold text-emerald-200">{t("settings.llmHeading")}</h3>
              <p className="mt-0.5 text-xs text-zinc-400">
                {isZh && activeLlmPreset?.description
                  ? activeLlmPreset.description
                  : t("settings.llmDescFallback")}
              </p>
            </div>

            <div>
              <label className="mb-1 block text-xs text-zinc-400">{t("settings.provider")}</label>
              <select
                value={config.translator.provider}
                onChange={(e) => handleSelectLlmPreset(e.target.value)}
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
              <div className="mb-1 flex items-center justify-between text-xs text-zinc-400">
                <span>
                  {t("settings.model")}
                  {liveLlm.source && liveLlm.source !== "builtin_fallback" && (
                    <span className="ml-1.5 text-[11px] text-emerald-400">
                      · {sourceBadgeText(liveLlm.source)} ({llmModels.length})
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
                  className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-emerald-300 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3 w-3 ${liveLlm.loading ? "animate-spin" : ""}`} />
                  {t("settings.refreshOfficial")}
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
              />
            </div>

            {config.translator.mode === "cli" ? (
              <div>
                <label className="mb-1 block text-xs text-zinc-400">
                  {t("settings.cliCmdLabel")}
                </label>
                <input
                  type="text"
                  value={config.translator.cli_command ?? ""}
                  onChange={(e) =>
                    onConfigChange({
                      ...config,
                      translator: { ...config.translator, cli_command: e.target.value },
                    })
                  }
                  placeholder="agy / codex / claude"
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-2 font-mono text-xs text-white placeholder-zinc-500 focus:border-emerald-500 focus:outline-none"
                />
              </div>
            ) : config.translator.mode === "api" ? (
              <div>
                <label className="mb-1 block text-xs text-zinc-400">
                  {t("settings.apiKeyLabel", {
                    env: config.translator.api_key_env || "MIMISUB_LLM_API_KEY",
                  })}
                </label>
                <div className="flex items-center gap-2 rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-1.5">
                  <input
                    type={showLlmKey ? "text" : "password"}
                    value={config.translator.api_key}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: { ...config.translator, api_key: e.target.value },
                      })
                    }
                    placeholder={t("settings.apiKeyPlaceholder", {
                      env: config.translator.api_key_env || t("settings.envFallback"),
                    })}
                    className="w-full bg-transparent text-xs text-white placeholder-zinc-500 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowLlmKey((v) => !v)}
                    className="text-zinc-500 hover:text-zinc-200"
                  >
                    {showLlmKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>
            ) : (
              <div>
                <label className="mb-1 block text-xs text-zinc-400">
                  {t("settings.localBaseUrlLabel")}
                </label>
                <input
                  type="text"
                  value={config.translator.base_url}
                  onChange={(e) =>
                    onConfigChange({
                      ...config,
                      translator: { ...config.translator, base_url: e.target.value },
                    })
                  }
                  className="w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-2 font-mono text-xs text-white focus:border-emerald-500 focus:outline-none"
                />
              </div>
            )}
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-3">
            <button
              type="button"
              disabled={testingLlm}
              onClick={() => void handleTestLlm()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-pink-200/15 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
            >
              {testingLlm ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Wifi className="h-3.5 w-3.5" />
              )}
              {t("settings.testAndFetch")}
            </button>
            {llmResult && (
              <span
                className={`inline-flex items-center gap-1.5 text-xs ${
                  llmResult.ok ? "text-emerald-400" : "text-rose-400"
                }`}
              >
                {llmResult.ok ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                ) : (
                  <XCircle className="h-4 w-4 shrink-0" />
                )}
                <span className="line-clamp-2">{llmResult.message}</span>
              </span>
            )}
          </div>
        </section>
      </div>

      {/* 2. Glossary Editor */}
      <section className="anime-card rounded-3xl p-5 backdrop-blur-md">
        <input
          ref={glossaryFileRef}
          type="file"
          accept=".yaml,.yml,.json,.csv,.txt"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleImportGlossary(f);
            e.target.value = "";
          }}
        />
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-indigo-400" />
            <div>
              <h3 className="text-sm font-semibold text-white">{t("settings.glossaryTitle")}</h3>
              <p className="text-xs text-zinc-400">{t("settings.glossaryDesc")}</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={importingGlossary}
              onClick={() => glossaryFileRef.current?.click()}
              className="inline-flex items-center gap-1 rounded-xl border border-pink-200/15 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
            >
              {importingGlossary ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <FileUp className="h-3.5 w-3.5 text-indigo-400" />
              )}
              {t("settings.importBtn")}
            </button>
            <a
              href={withAuthToken("/api/glossary/export")}
              download="glossary.yaml"
              className="inline-flex items-center gap-1 rounded-xl border border-pink-200/15 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
            >
              <Download className="h-3.5 w-3.5 text-emerald-400" />
              {t("settings.exportBtn")}
            </a>
            <button
              type="button"
              onClick={() => setLocalGlossary((prev) => [...prev, { src: "", dst: "", note: "" }])}
              className="inline-flex items-center gap-1 rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-500/25"
            >
              <Plus className="h-3.5 w-3.5" />
              {t("settings.addEntryBtn")}
            </button>
          </div>
        </div>

        {localGlossary.length === 0 ? (
          <p className="rounded-2xl border border-dashed border-pink-200/15 py-5 text-center text-xs text-zinc-400">
            {t("settings.glossaryEmpty")}
          </p>
        ) : (
          <div className="space-y-2">
            {localGlossary.map((item, idx) => (
              <div key={idx} className="grid grid-cols-12 items-center gap-2">
                <input
                  type="text"
                  value={item.src}
                  onChange={(e) =>
                    setLocalGlossary((prev) =>
                      prev.map((row, i) => (i === idx ? { ...row, src: e.target.value } : row))
                    )
                  }
                  placeholder={t("settings.glossarySrcPh")}
                  className="col-span-4 rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
                <input
                  type="text"
                  value={item.dst}
                  onChange={(e) =>
                    setLocalGlossary((prev) =>
                      prev.map((row, i) => (i === idx ? { ...row, dst: e.target.value } : row))
                    )
                  }
                  placeholder={t("settings.glossaryDstPh")}
                  className="col-span-3 rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
                <input
                  type="text"
                  value={item.note}
                  onChange={(e) =>
                    setLocalGlossary((prev) =>
                      prev.map((row, i) => (i === idx ? { ...row, note: e.target.value } : row))
                    )
                  }
                  placeholder={t("settings.glossaryNotePh")}
                  className="col-span-4 rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-300 focus:border-indigo-500 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setLocalGlossary((prev) => prev.filter((_, i) => i !== idx))}
                  className="col-span-1 flex justify-center rounded-xl p-1.5 text-zinc-500 hover:bg-rose-500/15 hover:text-rose-400"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 2.5 Optional Downloadable Plugins */}
      <PluginsPanel onPluginsChanged={onRefreshHealth} onNotify={onNotify} />

      {/* 3. Collapsible Advanced Settings */}
      <section className="anime-card overflow-hidden rounded-3xl backdrop-blur-md">
        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          className="flex w-full items-center justify-between gap-3 px-5 py-4 text-left hover:bg-white/[0.02]"
        >
          <div className="flex items-center gap-2.5">
            <SlidersHorizontal className="h-4 w-4 text-zinc-400" />
            <div>
              <h3 className="text-sm font-semibold text-zinc-200">{t("settings.advancedTitle")}</h3>
              <p className="text-xs text-zinc-400">{t("settings.advancedDesc")}</p>
            </div>
          </div>
          {showAdvanced ? (
            <ChevronDown className="h-4 w-4 shrink-0 text-zinc-400" />
          ) : (
            <ChevronRight className="h-4 w-4 shrink-0 text-zinc-400" />
          )}
        </button>

        {showAdvanced && (
          <div className="space-y-6 border-t border-white/10 p-5">
            {/* Multi-Language Custom Target */}
            <div className="space-y-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                {t("settings.advLangSection")}
              </h4>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advSourceLang")}
                  </label>
                  <select
                    value={config.asr.language || "ja"}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        asr: { ...config.asr, language: e.target.value },
                        translator: { ...config.translator, source_language: e.target.value },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  >
                    {SOURCE_LANGUAGES.map((l) => (
                      <option key={l.code} value={l.code}>
                        {isZh ? l.labelZh : l.labelEn}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advTargetLang")}
                  </label>
                  <select
                    value={
                      TARGET_LANGUAGES.some((l) => l.code === currentTargetLang)
                        ? currentTargetLang
                        : "__custom__"
                    }
                    onChange={(e) => {
                      if (e.target.value !== "__custom__") {
                        onConfigChange({
                          ...config,
                          translator: { ...config.translator, target_language: e.target.value },
                        });
                      }
                    }}
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-emerald-500 focus:outline-none"
                  >
                    {TARGET_LANGUAGES.map((l) => (
                      <option key={l.code} value={l.code}>
                        {isZh ? l.labelZh : l.labelEn}
                      </option>
                    ))}
                    <option value="__custom__">{currentTargetLang}</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advTargetLang")} (Custom)
                  </label>
                  <input
                    type="text"
                    value={currentTargetLang}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: { ...config.translator, target_language: e.target.value },
                      })
                    }
                    placeholder={t("settings.advCustomTargetPh")}
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white placeholder-zinc-500 focus:border-emerald-500 focus:outline-none"
                  />
                </div>
              </div>
            </div>

            {/* A. ASR Advanced */}
            <div className="space-y-3 border-t border-white/10 pt-5">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                {t("settings.advAsrSection")}
              </h4>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 md:grid-cols-4">
                {config.asr.mode === "api" && (
                  <div className="sm:col-span-2">
                    <label className="mb-1 block text-xs text-zinc-400">
                      {t("settings.advAsrBaseUrl")}
                    </label>
                    <input
                      type="text"
                      value={config.asr.api_base_url}
                      onChange={(e) =>
                        onConfigChange({
                          ...config,
                          asr: { ...config.asr, api_base_url: e.target.value },
                        })
                      }
                      className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 font-mono text-xs text-white focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                )}
                {config.asr.mode === "api" && (
                  <>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-400">
                        {t("settings.advRespFormat")}
                      </label>
                      <select
                        value={config.asr.api_response_format}
                        onChange={(e) =>
                          onConfigChange({
                            ...config,
                            asr: { ...config.asr, api_response_format: e.target.value },
                          })
                        }
                        className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-2.5 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                      >
                        <option value="verbose_json">verbose_json</option>
                        <option value="srt">srt</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-400">
                        {t("settings.advChunkSec")}
                      </label>
                      <input
                        type="number"
                        min={60}
                        max={3600}
                        value={config.asr.api_max_chunk_sec}
                        onChange={(e) =>
                          onConfigChange({
                            ...config,
                            asr: {
                              ...config.asr,
                              api_max_chunk_sec: Number(e.target.value) || 900,
                            },
                          })
                        }
                        className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-2.5 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                  </>
                )}
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advMaxSegChars")}
                  </label>
                  <input
                    type="number"
                    min={10}
                    max={200}
                    value={config.asr.max_segment_chars}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        asr: { ...config.asr, max_segment_chars: Number(e.target.value) || 42 },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advDemucsModel")}
                  </label>
                  <input
                    type="text"
                    value={config.demucs.model}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        demucs: { ...config.demucs, model: e.target.value },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              </div>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-zinc-400">
                <input
                  type="checkbox"
                  checked={config.asr.word_timestamps ?? true}
                  onChange={(e) =>
                    onConfigChange({
                      ...config,
                      asr: { ...config.asr, word_timestamps: e.target.checked },
                    })
                  }
                  className="h-3.5 w-3.5 rounded accent-indigo-500"
                />
                {t("settings.advWordTimestamps")}
              </label>
            </div>

            {/* B. LLM Advanced */}
            <div className="space-y-3 border-t border-white/10 pt-5">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                {t("settings.advLlmSection")}
              </h4>
              <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
                {config.translator.mode !== "cli" && (
                  <div className="col-span-2 md:col-span-3">
                    <label className="mb-1 block text-xs text-zinc-400">
                      {t("settings.advLlmBaseUrl")}
                    </label>
                    <input
                      type="text"
                      value={config.translator.base_url}
                      onChange={(e) =>
                        onConfigChange({
                          ...config,
                          translator: { ...config.translator, base_url: e.target.value },
                        })
                      }
                      className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 font-mono text-xs text-white focus:border-emerald-500 focus:outline-none"
                    />
                  </div>
                )}
                <div className="col-span-2 md:col-span-1">
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advPromptStyle")}
                  </label>
                  <select
                    value={config.translator.prompt_preset}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: {
                          ...config.translator,
                          prompt_preset: e.target.value as PromptPreset,
                        },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-2 py-2 text-xs text-white focus:border-emerald-500 focus:outline-none"
                  >
                    <option value="general">{t("settings.promptGeneral")}</option>
                    <option value="sakura">{t("settings.promptSakura")}</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advBatchSize")}
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={100}
                    value={config.translator.batch_size}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: {
                          ...config.translator,
                          batch_size: Number(e.target.value) || 20,
                        },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-2.5 py-2 text-xs text-white focus:border-emerald-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advContextLines")}
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={30}
                    value={config.translator.context_lines}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: {
                          ...config.translator,
                          context_lines: Math.max(0, Number(e.target.value) || 0),
                        },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-2.5 py-2 text-xs text-white focus:border-emerald-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advLookahead")}
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    value={config.translator.lookahead_lines ?? 3}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: {
                          ...config.translator,
                          lookahead_lines: Math.max(0, Number(e.target.value) || 0),
                        },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-2.5 py-2 text-xs text-white focus:border-emerald-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advConcurrency")}
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={8}
                    value={config.translator.max_concurrency ?? 1}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: {
                          ...config.translator,
                          max_concurrency: Math.min(8, Math.max(1, Number(e.target.value) || 1)),
                        },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-2.5 py-2 text-xs text-white focus:border-emerald-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advTimeout")}
                  </label>
                  <input
                    type="number"
                    min={15}
                    max={1200}
                    value={config.translator.timeout_sec}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: {
                          ...config.translator,
                          timeout_sec: Number(e.target.value) || 120,
                        },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-2.5 py-2 text-xs text-white focus:border-emerald-500 focus:outline-none"
                  />
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-4">
                <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-zinc-400">
                  <input
                    type="checkbox"
                    checked={config.translator.disable_thinking}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: { ...config.translator, disable_thinking: e.target.checked },
                      })
                    }
                    className="h-3.5 w-3.5 rounded accent-emerald-500"
                  />
                  {t("settings.advDisableThink")}
                </label>
                <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-zinc-400">
                  <input
                    type="checkbox"
                    checked={config.translator.json_mode ?? false}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        translator: { ...config.translator, json_mode: e.target.checked },
                      })
                    }
                    className="h-3.5 w-3.5 rounded accent-emerald-500"
                  />
                  {t("settings.advJsonMode")}
                </label>
              </div>
            </div>

            {/* C. Subtitle Style & FFmpeg */}
            <div className="space-y-3 border-t border-white/10 pt-5">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                {t("settings.advStyleSection")}
              </h4>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 md:grid-cols-5">
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advPrimaryFont")}
                  </label>
                  <input
                    type="text"
                    value={config.subtitle.zh_font}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        subtitle: { ...config.subtitle, zh_font: e.target.value },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advPrimaryFontSize")}
                  </label>
                  <input
                    type="number"
                    value={config.subtitle.zh_font_size}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        subtitle: {
                          ...config.subtitle,
                          zh_font_size: Number(e.target.value) || 56,
                        },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advSecondaryFont")}
                  </label>
                  <input
                    type="text"
                    value={config.subtitle.jp_font}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        subtitle: { ...config.subtitle, jp_font: e.target.value },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advCrf")}
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={51}
                    value={config.video.crf}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        video: { ...config.video, crf: Number(e.target.value) || 18 },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advFfmpegPath")}
                  </label>
                  <input
                    type="text"
                    value={config.video.ffmpeg_path}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        video: { ...config.video, ffmpeg_path: e.target.value },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              </div>
            </div>

            {/* D. QC Thresholds */}
            <div className="space-y-3 border-t border-white/10 pt-5">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                {t("settings.advQcSection")}
              </h4>
              <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advMinDur")}
                  </label>
                  <input
                    type="number"
                    min={100}
                    max={5000}
                    value={qc.min_duration_ms}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        qc: { ...qc, min_duration_ms: Number(e.target.value) || 450 },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advMaxDur")}
                  </label>
                  <input
                    type="number"
                    min={1000}
                    max={30000}
                    value={qc.max_duration_ms}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        qc: { ...qc, max_duration_ms: Number(e.target.value) || 8000 },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advMaxChars")}
                  </label>
                  <input
                    type="number"
                    min={8}
                    max={120}
                    value={qc.max_zh_chars}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        qc: { ...qc, max_zh_chars: Number(e.target.value) || 28 },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">
                    {t("settings.advMaxCps")}
                  </label>
                  <input
                    type="number"
                    step={0.5}
                    min={3}
                    max={40}
                    value={qc.max_cps}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        qc: { ...qc, max_cps: Number(e.target.value) || 10.0 },
                      })
                    }
                    className="w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
