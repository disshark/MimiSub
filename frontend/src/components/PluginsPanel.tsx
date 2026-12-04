import { useCallback, useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  Loader2,
  Puzzle,
  Square,
  Terminal,
  Trash2,
  XCircle,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { api } from "../api";
import type { PluginInfo } from "../types";

interface PluginsPanelProps {
  onPluginsChanged: () => Promise<void>;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 MB";
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${Math.max(1, Math.round(mb))} MB`;
}

export function PluginsPanel({ onPluginsChanged, onNotify }: PluginsPanelProps) {
  const { t, i18n } = useTranslation();
  const [plugins, setPlugins] = useState<PluginInfo[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [mirror, setMirror] = useState<string>(() =>
    i18n.language.startsWith("zh") ? "tsinghua" : "pypi"
  );
  const [gpuChoice, setGpuChoice] = useState<Record<string, boolean>>({});
  const [expandedLogs, setExpandedLogs] = useState<Record<string, boolean>>({});
  const prevStatusesRef = useRef<Record<string, string>>({});

  const fetchPlugins = useCallback(async () => {
    try {
      const res = await api.getPlugins();
      setPlugins(res.plugins);

      let shouldRefreshHealth = false;
      for (const p of res.plugins) {
        const prev = prevStatusesRef.current[p.id];
        if (prev === "installing" && p.status === "installed") {
          shouldRefreshHealth = true;
          onNotify(t("settings.pluginsInstalledNotify"), "success");
        } else if (prev === "installing" && p.status === "error" && p.error) {
          onNotify(p.error, "error");
        }
        prevStatusesRef.current[p.id] = p.status;
      }
      if (shouldRefreshHealth) {
        await onPluginsChanged();
      }
    } catch {
      // Ignore transient poll errors
    } finally {
      setLoading(false);
    }
  }, [onNotify, onPluginsChanged, t]);

  useEffect(() => {
    void fetchPlugins();
  }, [fetchPlugins]);

  const anyInstalling = plugins.some((p) => p.status === "installing");

  useEffect(() => {
    if (!anyInstalling) return;
    const timer = window.setInterval(() => {
      void fetchPlugins();
    }, 1200);
    return () => window.clearInterval(timer);
  }, [anyInstalling, fetchPlugins]);

  const handleInstall = async (plugin: PluginInfo) => {
    try {
      const updated = await api.installPlugin(plugin.id, {
        mirror,
        gpu: Boolean(gpuChoice[plugin.id]),
      });
      prevStatusesRef.current[plugin.id] = updated.status;
      setPlugins((prev) => prev.map((p) => (p.id === plugin.id ? updated : p)));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("settings.saveFailed"), "error");
    }
  };

  const handleCancel = async (pluginId: string) => {
    try {
      await api.cancelPluginInstall(pluginId);
      await fetchPlugins();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("settings.saveFailed"), "error");
    }
  };

  const handleUninstall = async (plugin: PluginInfo) => {
    if (!window.confirm(t("settings.pluginsConfirmUninstall"))) return;
    try {
      const updated = await api.uninstallPlugin(plugin.id);
      prevStatusesRef.current[plugin.id] = updated.status;
      setPlugins((prev) => prev.map((p) => (p.id === plugin.id ? updated : p)));
      await onPluginsChanged();
      onNotify(t("settings.pluginsUninstalledNotify"), "info");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : t("settings.saveFailed"), "error");
    }
  };

  return (
    <section id="plugins-section" className="anime-card rounded-3xl p-5 backdrop-blur-md">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <Puzzle className="mt-0.5 h-4 w-4 shrink-0 text-pink-300" />
          <div>
            <h3 className="text-sm font-bold text-white">{t("settings.pluginsTitle")}</h3>
            <p className="mt-0.5 text-xs text-zinc-400">{t("settings.pluginsDesc")}</p>
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <label className="text-zinc-400">{t("settings.pluginsMirrorLabel")}</label>
          <select
            value={mirror}
            onChange={(e) => setMirror(e.target.value)}
            className="rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
          >
            <option value="tsinghua">{t("settings.pluginsMirrors.tsinghua")}</option>
            <option value="aliyun">{t("settings.pluginsMirrors.aliyun")}</option>
            <option value="pypi">{t("settings.pluginsMirrors.pypi")}</option>
          </select>
        </div>
      </div>

      {loading ? (
        <div className="flex items-center justify-center py-6 text-xs text-zinc-400">
          <Loader2 className="mr-2 h-4 w-4 animate-spin text-pink-300" />
          ...
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3.5 lg:grid-cols-2">
          {plugins.map((plugin) => {
            const installing = plugin.status === "installing";
            const useGpu = Boolean(gpuChoice[plugin.id]);
            const showLogs = Boolean(expandedLogs[plugin.id]);
            const pct = Math.round(plugin.progress * 100);

            return (
              <div
                key={plugin.id}
                className="flex flex-col justify-between rounded-2xl border border-pink-200/15 bg-zinc-950/55 p-4"
              >
                <div>
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h4 className="text-xs font-bold text-zinc-100">
                          {t(`settings.pluginsItems.${plugin.id}.title`)}
                        </h4>
                        {plugin.installed && plugin.gpu_enabled && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-indigo-500/20 px-2 py-0.5 text-[10px] font-medium text-indigo-300">
                            <Cpu className="h-2.5 w-2.5" />
                            {t("settings.pluginsGpuTag")}
                          </span>
                        )}
                      </div>
                      <p className="mt-1 text-[11px] leading-relaxed text-zinc-400">
                        {t(`settings.pluginsItems.${plugin.id}.desc`)}
                      </p>
                    </div>

                    <span
                      className={`shrink-0 rounded-full px-2.5 py-0.5 text-[10px] font-medium ${
                        installing
                          ? "bg-indigo-500/20 text-indigo-300"
                          : plugin.installed
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-zinc-800 text-zinc-400"
                      }`}
                    >
                      {installing
                        ? t("settings.pluginsStatusInstalling", { pct })
                        : plugin.source === "builtin"
                          ? t("settings.pluginsStatusBuiltin")
                          : plugin.installed
                            ? t("settings.pluginsStatusInstalled", {
                                size: formatBytes(plugin.size_bytes),
                              })
                            : t("settings.pluginsStatusNotInstalled", {
                                mb: useGpu ? plugin.approx_gpu_size_mb : plugin.approx_size_mb,
                              })}
                    </span>
                  </div>

                  {!plugin.installed && !installing && plugin.supports_gpu_option && (
                    <label className="mt-3 inline-flex cursor-pointer items-center gap-2 text-[11px] text-zinc-300">
                      <input
                        type="checkbox"
                        checked={useGpu}
                        onChange={(e) =>
                          setGpuChoice((prev) => ({ ...prev, [plugin.id]: e.target.checked }))
                        }
                        className="h-3.5 w-3.5 rounded border-zinc-700 bg-zinc-900 accent-indigo-500"
                      />
                      {t("settings.pluginsGpuOption", { mb: plugin.approx_gpu_size_mb })}
                    </label>
                  )}

                  {installing && (
                    <div className="mt-3 space-y-1.5">
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                        <div
                          className="h-full bg-indigo-500 transition-all duration-300"
                          style={{ width: `${Math.max(4, pct)}%` }}
                        />
                      </div>
                      <p className="truncate text-[11px] text-indigo-300">{plugin.message}</p>
                    </div>
                  )}

                  {plugin.status === "error" && plugin.error && (
                    <div className="mt-2.5 flex items-start gap-1.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-2.5 py-2 text-[11px] text-rose-300">
                      <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                      <span className="break-all">{plugin.error}</span>
                    </div>
                  )}

                  {plugin.logs.length > 0 && (installing || plugin.status === "error") && (
                    <div className="mt-2">
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedLogs((prev) => ({ ...prev, [plugin.id]: !prev[plugin.id] }))
                        }
                        className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-zinc-200"
                      >
                        <Terminal className="h-3 w-3" />
                        {showLogs ? t("settings.pluginsHideLogs") : t("settings.pluginsShowLogs")}
                      </button>
                      {showLogs && (
                        <div className="mt-1.5 max-h-32 overflow-y-auto rounded-xl border border-white/10 bg-zinc-950 p-2 font-mono text-[10px] leading-relaxed text-zinc-300">
                          {plugin.logs.map((line, i) => (
                            <div key={i} className="break-all">
                              {line}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                <div className="mt-3.5 flex flex-wrap items-center justify-end gap-2 border-t border-white/5 pt-3">
                  {installing ? (
                    <button
                      type="button"
                      onClick={() => void handleCancel(plugin.id)}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/25"
                    >
                      <Square className="h-3 w-3" />
                      {t("settings.pluginsCancelBtn")}
                    </button>
                  ) : plugin.installed ? (
                    <>
                      <span className="mr-auto inline-flex items-center gap-1 text-[11px] text-emerald-300">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        {plugin.source === "builtin"
                          ? t("settings.pluginsStatusBuiltin")
                          : formatBytes(plugin.size_bytes)}
                      </span>
                      {plugin.can_uninstall && (
                        <button
                          type="button"
                          onClick={() => void handleUninstall(plugin)}
                          className="inline-flex items-center gap-1 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20"
                        >
                          <Trash2 className="h-3 w-3" />
                          {t("settings.pluginsUninstallBtn")}
                        </button>
                      )}
                    </>
                  ) : (
                    <button
                      type="button"
                      onClick={() => void handleInstall(plugin)}
                      className="anime-cta inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-semibold text-white"
                    >
                      <Download className="h-3.5 w-3.5" />
                      {plugin.status === "error"
                        ? t("settings.pluginsReinstallBtn")
                        : t("settings.pluginsInstallBtn")}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
