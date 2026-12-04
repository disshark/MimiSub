import type {
  AppConfig,
  CleanupResult,
  ConnectionTestResult,
  EmbedMode,
  GlossaryEntry,
  HealthInfo,
  JobDetail,
  JobSummary,
  MediaProbeInfo,
  ModelDiscoveryPayload,
  PluginInfo,
  PluginsPayload,
  ProvidersPayload,
  QCReport,
  SubtitleSegment,
  VideoCompatInfo,
} from "./types";

const TOKEN_STORAGE_KEY = "mimisub_api_token";

export function getApiToken(): string {
  try {
    const params = new URLSearchParams(window.location.search);
    const urlToken = params.get("token")?.trim();
    if (urlToken) {
      window.localStorage.setItem(TOKEN_STORAGE_KEY, urlToken);
      return urlToken;
    }
    return window.localStorage.getItem(TOKEN_STORAGE_KEY)?.trim() ?? "";
  } catch {
    return "";
  }
}

export function setApiToken(token: string): void {
  try {
    const trimmed = token.trim();
    if (trimmed) {
      window.localStorage.setItem(TOKEN_STORAGE_KEY, trimmed);
    } else {
      window.localStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage failures
  }
}

export function withAuthToken(url: string): string {
  const token = getApiToken();
  if (!token) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(token)}`;
}

function authHeaders(): Record<string, string> {
  const token = getApiToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...authHeaders(),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      detail = (await res.text()) || detail;
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthInfo>("/api/health"),
  getProviders: () => requestJson<ProvidersPayload>("/api/providers"),
  getConfig: () => requestJson<AppConfig>("/api/config"),
  saveConfig: (cfg: AppConfig) =>
    requestJson<AppConfig>("/api/config", { method: "PUT", body: JSON.stringify(cfg) }),
  switchProfile: (profile: "local" | "api" | "hybrid" | "cli") =>
    requestJson<AppConfig>(`/api/config/profile/${profile}`, { method: "POST" }),

  getGlossary: () => requestJson<{ entries: GlossaryEntry[] }>("/api/glossary"),
  saveGlossary: (entries: GlossaryEntry[]) =>
    requestJson<{ entries: GlossaryEntry[] }>("/api/glossary", {
      method: "PUT",
      body: JSON.stringify({ entries }),
    }),

  testAsr: (cfg: AppConfig) =>
    requestJson<ConnectionTestResult>("/api/test/asr", {
      method: "POST",
      body: JSON.stringify(cfg),
    }),
  testLlm: (cfg: AppConfig) =>
    requestJson<ConnectionTestResult>("/api/test/llm", {
      method: "POST",
      body: JSON.stringify(cfg),
    }),
  discoverModels: (kind: "asr" | "llm", cfg: AppConfig, force = false) =>
    requestJson<ModelDiscoveryPayload>("/api/models/discover", {
      method: "POST",
      body: JSON.stringify({ kind, config: cfg, force }),
    }),
  probeMedia: (path: string) =>
    requestJson<MediaProbeInfo>("/api/media/probe", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),

  listJobs: () => requestJson<{ jobs: JobSummary[] }>("/api/jobs"),
  getJob: (jobId: string) => requestJson<JobDetail>(`/api/jobs/${jobId}`),
  deleteJob: (jobId: string) =>
    requestJson<{ ok: boolean }>(`/api/jobs/${jobId}`, { method: "DELETE" }),
  createJob: (payload: {
    video_path: string;
    output_dir?: string | null;
    config?: AppConfig;
    force?: boolean;
    use_mock?: boolean;
    glossary_entries?: GlossaryEntry[];
  }) =>
    requestJson<JobSummary>("/api/jobs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  createBatchJobs: (payload: {
    paths: string[];
    output_dir?: string | null;
    config?: AppConfig;
    force?: boolean;
    use_mock?: boolean;
    glossary_entries?: GlossaryEntry[];
  }) =>
    requestJson<{ count: number; jobs: JobSummary[] }>("/api/jobs/batch", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cancelJob: (jobId: string) =>
    requestJson<{ ok: boolean }>(`/api/jobs/${jobId}/cancel`, { method: "POST" }),

  saveSegments: (jobId: string, segments: SubtitleSegment[], config?: AppConfig) =>
    requestJson<JobDetail>(`/api/jobs/${jobId}/segments`, {
      method: "PUT",
      body: JSON.stringify({ segments, config }),
    }),
  attachVideo: (jobId: string, videoPath: string) =>
    requestJson<JobDetail>(`/api/jobs/${jobId}/attach-video`, {
      method: "POST",
      body: JSON.stringify({ video_path: videoPath }),
    }),
  retranslateJob: (
    jobId: string,
    payload: {
      config?: AppConfig;
      glossary_entries?: GlossaryEntry[];
      use_mock?: boolean;
      async_mode?: boolean;
    }
  ) =>
    requestJson<JobDetail>(`/api/jobs/${jobId}/retranslate`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  retranslateLine: (
    jobId: string,
    payload: {
      segment_index: number;
      config?: AppConfig;
      glossary_entries?: GlossaryEntry[];
      use_mock?: boolean;
    }
  ) =>
    requestJson<JobDetail>(`/api/jobs/${jobId}/retranslate-line`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  extractGlossary: (jobId: string, payload: { config?: AppConfig; use_mock?: boolean }) =>
    requestJson<{ entries: GlossaryEntry[] }>(`/api/jobs/${jobId}/extract-glossary`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runQc: (
    jobId: string,
    payload: { segments?: SubtitleSegment[]; glossary_entries?: GlossaryEntry[] }
  ) =>
    requestJson<QCReport>(`/api/jobs/${jobId}/qc`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  importSubtitle: (payload: {
    subtitle_path: string;
    video_path?: string | null;
    config?: AppConfig;
  }) =>
    requestJson<JobDetail>("/api/jobs/import-subtitle", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  embedJob: (
    jobId: string,
    embedMode: EmbedMode,
    config?: AppConfig,
    asyncMode = false
  ) =>
    requestJson<JobDetail>(`/api/jobs/${jobId}/embed`, {
      method: "POST",
      body: JSON.stringify({ embed_mode: embedMode, config, async_mode: asyncMode }),
    }),
  getVideoInfo: (jobId: string) =>
    requestJson<VideoCompatInfo>(`/api/jobs/${jobId}/video-info`),
  preparePreview: (jobId: string) =>
    requestJson<{ ok: boolean; preview_video: string }>(`/api/jobs/${jobId}/prepare-preview`, {
      method: "POST",
    }),
  cleanupWorkspace: () =>
    requestJson<CleanupResult>("/api/workspace/cleanup", { method: "POST" }),

  getPlugins: () => requestJson<PluginsPayload>("/api/plugins"),
  installPlugin: (pluginId: string, payload: { mirror: string; gpu: boolean }) =>
    requestJson<PluginInfo>(`/api/plugins/${pluginId}/install`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cancelPluginInstall: (pluginId: string) =>
    requestJson<{ ok: boolean }>(`/api/plugins/${pluginId}/cancel`, {
      method: "POST",
    }),
  uninstallPlugin: (pluginId: string) =>
    requestJson<PluginInfo>(`/api/plugins/${pluginId}`, {
      method: "DELETE",
    }),
};

export async function importGlossaryFile(
  file: File
): Promise<{ imported_count: number; entries: GlossaryEntry[] }> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/glossary/import", {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  if (!res.ok) {
    let detail = `导入术语表失败 (HTTP ${res.status})`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return (await res.json()) as { imported_count: number; entries: GlossaryEntry[] };
}

export async function uploadSubtitle(
  file: File
): Promise<{ filename: string; path: string; size_bytes: number }> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/uploads/subtitle", {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  if (!res.ok) {
    throw new Error(`上传字幕失败 (HTTP ${res.status})`);
  }
  return (await res.json()) as { filename: string; path: string; size_bytes: number };
}

export function uploadVideo(
  file: File,
  onProgress?: (pct: number) => void
): Promise<{ filename: string; path: string; size_bytes: number }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/uploads/video");
    const token = getApiToken();
    if (token) {
      xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    }
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText));
        } catch (err) {
          reject(err);
        }
      } else {
        reject(new Error(`上传失败 (HTTP ${xhr.status}): ${xhr.responseText}`));
      }
    };
    xhr.onerror = () => reject(new Error("上传网络错误"));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

export function subscribeJobEvents(
  jobId: string,
  onEvent: (event: { type: string; data: unknown }) => void,
  onError?: () => void
): () => void {
  const es = new EventSource(withAuthToken(`/api/jobs/${jobId}/events`));
  es.onmessage = (msg) => {
    try {
      const parsed = JSON.parse(msg.data);
      onEvent(parsed);
      if (["completed", "failed", "cancelled"].includes(parsed.type)) {
        es.close();
      }
    } catch {
      // ignore malformed keep-alive
    }
  };
  es.onerror = () => {
    es.close();
    if (onError) onError();
  };
  return () => es.close();
}

export function formatMs(ms: number): string {
  const clamped = Math.max(0, Math.round(ms));
  const h = Math.floor(clamped / 3_600_000);
  const m = Math.floor((clamped % 3_600_000) / 60_000);
  const s = Math.floor((clamped % 60_000) / 1000);
  const rem = clamped % 1000;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(rem).padStart(3, "0")}`;
}

export function parseMs(text: string): number | null {
  const match = text.trim().match(/^(\d+):(\d{1,2}):(\d{1,2})[.,](\d{1,3})$/);
  if (!match) return null;
  const [, h, m, s, msStr] = match;
  const ms = Number(msStr.padEnd(3, "0").slice(0, 3));
  return ((Number(h) * 60 + Number(m)) * 60 + Number(s)) * 1000 + ms;
}
