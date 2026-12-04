import type { AppConfig, ASRProviderPreset, LLMProviderPreset } from "./types";

export function applyAsrPresetToConfig(
  config: AppConfig,
  preset: ASRProviderPreset
): AppConfig {
  return {
    ...config,
    asr: {
      ...config.asr,
      provider: preset.key,
      mode: preset.mode,
      model: preset.mode === "local" ? preset.model : config.asr.model,
      api_base_url: preset.mode === "api" ? preset.base_url : config.asr.api_base_url,
      api_model: preset.mode === "api" ? preset.model : config.asr.api_model,
      api_key_env: preset.mode === "api" ? preset.env_var : config.asr.api_key_env,
      api_response_format:
        preset.mode === "api" ? preset.response_format : config.asr.api_response_format,
    },
  };
}

export function applyLlmPresetToConfig(
  config: AppConfig,
  preset: LLMProviderPreset
): AppConfig {
  const clearPlaceholder =
    preset.mode !== "local" && ["ollama", "local", "lm-studio"].includes(config.translator.api_key);

  return {
    ...config,
    translator: {
      ...config.translator,
      provider: preset.key,
      mode: preset.mode,
      base_url: preset.base_url,
      model: preset.model,
      prompt_preset: preset.prompt_preset,
      api_key_env: preset.env_var,
      cli_command: preset.cli_command ?? "",
      api_key:
        preset.mode === "local"
          ? preset.default_api_key
          : preset.mode === "cli"
            ? ""
            : clearPlaceholder
              ? ""
              : config.translator.api_key,
    },
  };
}

export function collectModelOptions(
  preset: { model: string; suggested_models?: string[] } | undefined,
  discoveredModels?: string[]
): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  const push = (m: string | undefined) => {
    const trimmed = m?.trim();
    if (!trimmed || seen.has(trimmed)) return;
    seen.add(trimmed);
    result.push(trimmed);
  };

  // Prefer live-fetched official models so stale hardcoded lists never overshadow them
  if (discoveredModels && discoveredModels.length > 0) {
    for (const m of discoveredModels) push(m);
    if (result.length > 0) return result;
  }

  for (const m of preset?.suggested_models ?? []) push(m);
  if (preset?.model) push(preset.model);

  return result;
}

const EN_ASR_LABELS: Record<string, string> = {
  local_anime_whisper: "anime-whisper (Anime Best)",
  local_kotoba: "kotoba-whisper v2.0 (Japanese Fast)",
  local_large_v3_turbo: "whisper-large-v3-turbo (Multilingual)",
  local_mlx_whisper: "MLX Whisper (Apple Silicon)",
  groq: "Groq Whisper (Fast / High Free Tier)",
  openai: "OpenAI Whisper",
  siliconflow: "SiliconFlow ASR",
  custom_api: "Custom OpenAI-Compatible ASR",
};

const EN_LLM_LABELS: Record<string, string> = {
  antigravity_cli: "Antigravity CLI (agy · Google Account)",
  codex_cli: "Codex CLI (ChatGPT Subscription)",
  claude_cli: "Claude Code CLI (Claude Subscription)",
  deepseek: "DeepSeek",
  gemini: "Google Gemini",
  openai: "OpenAI (GPT)",
  dashscope: "Alibaba Qwen (DashScope)",
  siliconflow: "SiliconFlow",
  openrouter: "OpenRouter (Multi-Model)",
  custom_api: "Custom OpenAI-Compatible API",
  ollama: "Ollama (Local)",
  sakura_local: "SakuraLLM (Local Anime)",
  lmstudio: "LM Studio (Local)",
};

export function formatProviderLabel(
  kind: "asr" | "llm",
  preset: { key: string; label: string },
  lang: string
): string {
  if (!lang.startsWith("zh")) {
    const map = kind === "asr" ? EN_ASR_LABELS : EN_LLM_LABELS;
    if (map[preset.key]) return map[preset.key];
  }
  return preset.label.replace(/^(云端\/远程 API|云端 API|本机 CLI|本地) · /, "");
}
