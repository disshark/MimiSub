import { useCallback, useEffect, useRef, useState } from "react";
import { Clapperboard, Globe, KeyRound, Moon, Settings2, Subtitles, Sun } from "lucide-react";
import { useTranslation } from "react-i18next";
import { api, getApiToken, setApiToken } from "./api";
import { SakuraBackdrop, SakuraCatMascot } from "./components/AnimeDecor";
import { EditorView } from "./components/EditorView";
import { SettingsView } from "./components/SettingsView";
import { StudioView } from "./components/StudioView";
import { setUiLanguage, type UiLang } from "./i18n";
import { applyUiTheme, detectInitialTheme, type UiTheme } from "./theme";
import type {
  AppConfig,
  GlossaryEntry,
  HealthInfo,
  JobDetail,
  JobSummary,
  ProvidersPayload,
} from "./types";

type TabKey = "studio" | "editor" | "settings";

export default function App() {
  const { t, i18n } = useTranslation();
  const uiLang: UiLang = i18n.language.startsWith("zh") ? "zh" : "en";
  const [theme, setTheme] = useState<UiTheme>(() => detectInitialTheme());

  const handleToggleTheme = () => {
    const next: UiTheme = theme === "dark" ? "light" : "dark";
    setTheme(next);
    applyUiTheme(next);
  };

  const [tab, setTab] = useState<TabKey>("studio");
  const [loading, setLoading] = useState(true);
  const [authNeeded, setAuthNeeded] = useState(false);
  const [tokenInput, setTokenInput] = useState(() => getApiToken());
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [providers, setProviders] = useState<ProvidersPayload>({ asr: [], llm: [] });
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [glossary, setGlossary] = useState<GlossaryEntry[]>([]);
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [activeJob, setActiveJob] = useState<JobDetail | null>(null);
  const [editorDirty, setEditorDirty] = useState(false);
  const [toast, setToast] = useState<{ text: string; tone: "info" | "success" | "error" } | null>(
    null
  );
  const saveSeqRef = useRef(0);

  const notify = useCallback((text: string, tone: "info" | "success" | "error" = "info") => {
    setToast({ text, tone });
    window.setTimeout(() => {
      setToast((cur) => (cur?.text === text ? null : cur));
    }, 3600);
  }, []);

  const refreshJobs = useCallback(async () => {
    const res = await api.listJobs();
    setJobs(res.jobs);
  }, []);

  const bootstrap = useCallback(async () => {
    setLoading(true);
    try {
      const h = await api.getHealth();
      setHealth(h);
      const [p, c, g, j] = await Promise.all([
        api.getProviders(),
        api.getConfig(),
        api.getGlossary(),
        api.listJobs(),
      ]);
      setProviders(p);
      setConfig(c);
      setGlossary(g.entries);
      setJobs(j.jobs);
      setAuthNeeded(false);
    } catch (err) {
      const msg = err instanceof Error ? err.message : t("app.cannotConnect");
      if (msg.includes("未授权") || msg.includes("401")) {
        setAuthNeeded(true);
      } else {
        notify(t("app.backendError", { msg }), "error");
      }
    } finally {
      setLoading(false);
    }
  }, [notify, t]);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  // Protect unsaved subtitle edits when closing/refreshing browser window
  useEffect(() => {
    if (!editorDirty) return;
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, [editorDirty]);

  const handleSwitchTab = (nextTab: TabKey) => {
    if (nextTab === tab) return;
    if (tab === "editor" && editorDirty) {
      const ok = window.confirm(t("app.confirmLeaveEditor"));
      if (!ok) return;
      setEditorDirty(false);
    }
    setTab(nextTab);
  };

  const handleOpenPlugins = () => {
    handleSwitchTab("settings");
    window.setTimeout(() => {
      document.getElementById("plugins-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 80);
  };

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.getHealth();
      setHealth(h);
    } catch {
      // Ignore transient refresh errors
    }
  }, []);

  const handleSaveConfig = useCallback(async (cfg: AppConfig) => {
    const seq = ++saveSeqRef.current;
    const saved = await api.saveConfig(cfg);
    if (seq === saveSeqRef.current) {
      setConfig(saved);
    }
  }, []);

  const handleSwitchProfile = async (profile: "local" | "api" | "hybrid" | "cli") => {
    try {
      const seq = ++saveSeqRef.current;
      const next = await api.switchProfile(profile);
      if (seq === saveSeqRef.current) {
        setConfig(next);
      }
      notify(t("app.profileSwitched", { name: t(`app.profiles.${profile}`) }), "success");
    } catch (err) {
      notify(err instanceof Error ? err.message : t("app.profileSwitchFailed"), "error");
    }
  };

  const handleOpenEditor = async (jobId: string) => {
    try {
      const detail = await api.getJob(jobId);
      setActiveJob(detail);
      setEditorDirty(false);
      setTab("editor");
    } catch (err) {
      notify(err instanceof Error ? err.message : t("app.loadJobFailed"), "error");
    }
  };

  const handleSubmitToken = async () => {
    setApiToken(tokenInput);
    await bootstrap();
  };

  if (authNeeded) {
    return (
      <div className="relative flex min-h-screen items-center justify-center p-6 text-zinc-100">
        <SakuraBackdrop />
        <div className="anime-card relative z-10 w-full max-w-sm rounded-3xl p-6 shadow-2xl">
          <div className="mb-4 flex items-center gap-2.5">
            <div className="rounded-xl bg-pink-400/20 p-2.5 text-pink-300">
              <KeyRound className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-sm font-bold text-white">{t("app.auth.title")}</h1>
              <p className="text-xs text-zinc-400">{t("app.auth.subtitle")}</p>
            </div>
          </div>
          <input
            type="password"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void handleSubmitToken();
            }}
            placeholder={t("app.auth.placeholder")}
            className="mb-3 w-full rounded-xl border border-pink-200/15 bg-zinc-950 px-3.5 py-2.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => void handleSubmitToken()}
            className="anime-cta w-full rounded-xl py-2.5 text-xs font-bold text-white"
          >
            {t("app.auth.submit")}
          </button>
        </div>
      </div>
    );
  }

  if (loading || !config) {
    return (
      <div className="relative flex min-h-screen items-center justify-center text-zinc-200">
        <SakuraBackdrop />
        <div className="relative z-10 flex flex-col items-center gap-3">
          <SakuraCatMascot className="mascot-bob h-14 w-14 drop-shadow-[0_8px_20px_rgba(244,114,182,0.4)]" />
          <span className="text-sm font-medium text-pink-200">{t("app.connecting")}</span>
        </div>
      </div>
    );
  }

  return (
    <div className="relative flex min-h-screen flex-col text-zinc-100">
      <SakuraBackdrop />

      {/* Top Sleek Anime Navbar */}
      <header className="sticky top-0 z-30 border-b border-pink-200/15 bg-zinc-950/75 backdrop-blur-xl">
        <div className="flex w-full flex-wrap items-center justify-between gap-3 px-5 py-3 lg:px-7">
          <div className="flex items-center gap-3">
            <SakuraCatMascot className="h-10 w-10 shrink-0 drop-shadow-[0_6px_14px_rgba(244,114,182,0.35)]" />
            <div>
              <div className="flex items-center gap-2">
                <span className="brand-title text-[15px] font-bold tracking-tight">MimiSub</span>
                <span className="rounded-full border border-pink-300/25 bg-pink-400/15 px-2 py-0.5 font-mono text-[10px] text-pink-200">
                  v{health?.version ?? "0.1.0"} ✦
                </span>
              </div>
              <p className="text-[11px] text-zinc-400">{t("app.subtitle")}</p>
            </div>
          </div>

          {/* Center Bubbly Pill Tabs */}
          <nav className="inline-flex rounded-2xl border border-pink-200/15 bg-zinc-900/80 p-1 shadow-inner">
            {(
              [
                { key: "studio", label: t("app.tabs.studio"), icon: Clapperboard },
                {
                  key: "editor",
                  label: editorDirty ? t("app.tabs.editorDirty") : t("app.tabs.editor"),
                  icon: Subtitles,
                },
                { key: "settings", label: t("app.tabs.settings"), icon: Settings2 },
              ] as const
            ).map((item) => {
              const Icon = item.icon;
              const active = tab === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => handleSwitchTab(item.key)}
                  className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-1.5 text-xs font-semibold transition ${
                    active
                      ? "anime-cta text-white"
                      : "text-zinc-400 hover:bg-white/5 hover:text-pink-100"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Right Theme + Language Switchers */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleToggleTheme}
              title={theme === "dark" ? t("app.switchToLight") : t("app.switchToDark")}
              aria-label={theme === "dark" ? t("app.switchToLight") : t("app.switchToDark")}
              className="inline-flex h-7 w-7 items-center justify-center rounded-full border border-pink-200/15 bg-zinc-900/85 text-zinc-200 transition hover:border-pink-300/40 hover:bg-zinc-800"
            >
              {theme === "dark" ? (
                <Sun className="h-3.5 w-3.5 text-amber-300" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-pink-300" />
              )}
            </button>

            <div
              className="inline-flex items-center rounded-full border border-pink-200/15 bg-zinc-900/85 p-0.5 text-[11px]"
              title="Switch UI Language / 切换界面语言"
            >
              <Globe className="ml-2 mr-1 h-3 w-3 text-pink-300" />
              <button
                type="button"
                onClick={() => setUiLanguage("zh")}
                className={`rounded-full px-2 py-0.5 font-medium transition ${
                  uiLang === "zh"
                    ? "bg-pink-400/25 text-pink-100"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                中
              </button>
              <button
                type="button"
                onClick={() => setUiLanguage("en")}
                className={`rounded-full px-2 py-0.5 font-medium transition ${
                  uiLang === "en"
                    ? "bg-pink-400/25 text-pink-100"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                EN
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="relative z-10 flex w-full flex-1 flex-col px-5 py-5 lg:px-7">
        {tab === "studio" && (
          <StudioView
            config={config}
            health={health}
            providers={providers}
            glossary={glossary}
            jobs={jobs}
            activeJob={activeJob}
            onConfigChange={setConfig}
            onSaveConfig={handleSaveConfig}
            onSwitchProfile={handleSwitchProfile}
            onJobStarted={() => {
              void refreshJobs();
            }}
            onActiveJobUpdate={setActiveJob}
            onRefreshJobs={refreshJobs}
            onOpenEditor={(id) => void handleOpenEditor(id)}
            onOpenSettings={() => handleSwitchTab("settings")}
            onOpenPlugins={handleOpenPlugins}
            onNotify={notify}
          />
        )}

        {tab === "editor" && (
          <EditorView
            config={config}
            glossary={glossary}
            jobs={jobs}
            activeJob={activeJob}
            onSelectJob={async (id) => {
              if (editorDirty) {
                const ok = window.confirm(t("app.confirmSwitchJob"));
                if (!ok) return;
              }
              const detail = await api.getJob(id);
              setActiveJob(detail);
              setEditorDirty(false);
            }}
            onJobUpdated={(updated) => {
              setActiveJob(updated);
              void refreshJobs();
            }}
            onSaveGlossary={async (entries) => {
              const res = await api.saveGlossary(entries);
              setGlossary(res.entries);
            }}
            onDirtyChange={setEditorDirty}
            onNotify={notify}
          />
        )}

        {tab === "settings" && (
          <SettingsView
            config={config}
            health={health}
            providers={providers}
            glossary={glossary}
            onConfigChange={setConfig}
            onSaveConfig={handleSaveConfig}
            onSaveGlossary={async (entries) => {
              const res = await api.saveGlossary(entries);
              setGlossary(res.entries);
            }}
            onRefreshHealth={refreshHealth}
            onNotify={notify}
          />
        )}
      </main>

      {/* Floating Cute Toast */}
      {toast && (
        <div
          className={`fixed bottom-5 right-5 z-50 rounded-2xl border px-4 py-2.5 text-xs font-medium shadow-2xl backdrop-blur-md ${
            toast.tone === "success"
              ? "border-emerald-400/40 bg-emerald-950/90 text-emerald-200"
              : toast.tone === "error"
                ? "border-rose-400/40 bg-rose-950/90 text-rose-200"
                : "border-pink-300/35 bg-zinc-900/95 text-pink-100"
          }`}
        >
          ✦ {toast.text}
        </div>
      )}
    </div>
  );
}
