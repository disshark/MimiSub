export type ExecutionMode = "local" | "api" | "cli";
export type DeviceType = "auto" | "cuda" | "mps" | "cpu";
export type PromptPreset = "general" | "sakura";
export type SubtitleFormat = "bilingual_ass" | "zh_ass" | "zh_srt" | "bilingual_srt" | "both";
export type EmbedMode = "none" | "soft" | "hard";

export interface SubtitleSegment {
  index: number;
  start_ms: number;
  end_ms: number;
  text_ja: string;
  text_zh: string;
}

export interface GlossaryEntry {
  src: string;
  dst: string;
  note: string;
}

export interface QCConfig {
  min_duration_ms: number;
  max_duration_ms: number;
  max_zh_chars: number;
  max_cps: number;
}

export interface AppConfig {
  demucs: {
    enabled: boolean;
    model: string;
    device: DeviceType;
    shifts: number;
  };
  asr: {
    mode: ExecutionMode;
    provider: string;
    model: string;
    language: string;
    audio_stream_index: number | null;
    device: DeviceType;
    compute_type: string;
    beam_size: number;
    vad_filter: boolean;
    vad_min_silence_ms: number;
    word_timestamps: boolean;
    initial_prompt: string | null;
    condition_on_previous_text: boolean;
    api_base_url: string;
    api_key: string;
    api_key_env: string | null;
    api_model: string;
    api_response_format: string;
    api_timeout_sec: number;
    api_max_chunk_sec: number;
    api_max_retries: number;
    filter_hallucinations: boolean;
    max_segment_chars: number;
  };
  translator: {
    mode: ExecutionMode;
    provider: string;
    base_url: string;
    api_key: string;
    api_key_env: string | null;
    cli_command: string;
    model: string;
    source_language?: string;
    target_language?: string;
    prompt_preset: PromptPreset;
    temperature: number;
    batch_size: number;
    context_lines: number;
    lookahead_lines: number;
    timeout_sec: number;
    max_retries: number;
    max_concurrency: number;
    json_mode: boolean;
    glossary_path: string | null;
    custom_system_prompt: string | null;
    disable_thinking: boolean;
  };
  subtitle: {
    format: SubtitleFormat;
    zh_font: string;
    zh_font_size: number;
    jp_font: string;
    jp_font_size: number;
    play_res_x: number;
    play_res_y: number;
    margin_v_zh: number;
    margin_v_jp: number;
  };
  video: {
    embed_mode: EmbedMode;
    crf: number;
    preset: string;
    ffmpeg_path: string;
    ffprobe_path: string;
  };
  qc: QCConfig;
  use_cache: boolean;
  cache_dir_name: string;
}

export interface ASRProviderPreset {
  key: string;
  label: string;
  mode: ExecutionMode;
  model: string;
  base_url: string;
  env_var: string | null;
  response_format: string;
  suggested_models?: string[];
  description: string;
}

export interface LLMProviderPreset {
  key: string;
  label: string;
  mode: ExecutionMode;
  base_url: string;
  model: string;
  prompt_preset: PromptPreset;
  default_api_key: string;
  env_var: string | null;
  cli_command?: string;
  suggested_models?: string[];
  description: string;
}

export interface ProvidersPayload {
  asr: ASRProviderPreset[];
  llm: LLMProviderPreset[];
}

export interface HealthInfo {
  version: string;
  platform: string;
  apple_silicon: boolean;
  portable_mode?: boolean;
  auth_required?: boolean;
  media_roots_restricted?: boolean;
  ffmpeg_ok: boolean;
  ffmpeg_path: string;
  local_asr_installed: boolean;
  mlx_installed: boolean;
  demucs_installed: boolean;
  cuda_gpu_count: number;
  default_fonts: { zh: string; jp: string };
  config_path: string;
  workspace_dir: string;
}

export interface AudioTrackInfo {
  audio_index: number;
  stream_index: number;
  codec: string;
  language: string;
  title: string;
  channels: number;
}

export interface MediaProbeInfo {
  path: string;
  name: string;
  duration_sec: number;
  video_codec: string;
  pix_fmt: string;
  width: number;
  height: number;
  audio_tracks: AudioTrackInfo[];
}

export interface VideoCompatInfo {
  has_video: boolean;
  compatible: boolean;
  preview_ready?: boolean;
  reasons: string[];
  duration_sec?: number;
  video_codec?: string;
  pix_fmt?: string;
  audio_tracks?: AudioTrackInfo[];
}

export interface CleanupResult {
  ok: boolean;
  removed_uploads: number;
  removed_caches: number;
  reclaimed_bytes: number;
}

export interface JobSummary {
  id: string;
  video_name: string;
  video_path: string;
  output_dir: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  stage: string;
  progress: number;
  message: string;
  segment_count: number;
  reused_stages: string[];
  subtitle_files: Record<string, string>;
  output_video: string | null;
  preview_video?: string | null;
  error: string | null;
  created_at: number;
  updated_at: number;
  asr_mode: ExecutionMode;
  asr_model: string;
  llm_mode: ExecutionMode;
  llm_model: string;
  demucs_enabled: boolean;
  embed_mode: EmbedMode;
  use_mock: boolean;
}

export interface JobDetail extends JobSummary {
  logs: string[];
  segments: SubtitleSegment[];
}

export interface ConnectionTestResult {
  ok: boolean;
  message: string;
  models: string[];
}

export interface ModelDiscoveryPayload {
  models: string[];
  source: "provider_api" | "local_server" | "official_catalog" | "builtin_fallback";
  source_label: string;
  fetched_at?: number | null;
  warning?: string | null;
}

export interface QCIssue {
  segment_index: number;
  code: string;
  severity: "error" | "warning";
  message: string;
}

export interface QCReport {
  total_segments: number;
  error_count: number;
  warning_count: number;
  issues: QCIssue[];
}

export interface PluginInfo {
  id: "local-asr" | "mlx-asr" | "demucs";
  supported: boolean;
  installed: boolean;
  source: "builtin" | "plugin" | "none";
  can_uninstall: boolean;
  supports_gpu_option: boolean;
  gpu_enabled: boolean;
  approx_size_mb: number;
  approx_gpu_size_mb: number;
  size_bytes: number;
  status: "idle" | "installing" | "installed" | "error" | "cancelled";
  progress: number;
  message: string;
  error: string;
  logs: string[];
}

export interface PluginMirror {
  id: string;
  index_url: string;
  python_mirror: string;
}

export interface PluginsPayload {
  plugins: PluginInfo[];
  mirrors: PluginMirror[];
  plugins_dir: string;
}

export interface PyWebViewApi {
  is_desktop?: () => Promise<boolean>;
  pick_video?: () => Promise<string | null>;
  pick_subtitle?: () => Promise<string | null>;
  pick_directory?: () => Promise<string | null>;
  minimize?: () => Promise<void>;
  close?: () => Promise<void>;
}

declare global {
  interface Window {
    pywebview?: {
      api?: PyWebViewApi;
    };
  }
}
