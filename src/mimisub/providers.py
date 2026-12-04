"""Registry of built-in Local AI and Cloud API presets for ASR and LLM translation."""

from __future__ import annotations

import os
from dataclasses import dataclass

from mimisub.models import ASRConfig, ExecutionMode, PromptPreset, TranslatorConfig


@dataclass(frozen=True)
class ASRProviderPreset:
    key: str
    label: str
    mode: ExecutionMode
    model: str
    base_url: str = ""
    env_var: str | None = None
    response_format: str = "verbose_json"
    suggested_models: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class LLMProviderPreset:
    key: str
    label: str
    mode: ExecutionMode
    base_url: str
    model: str
    prompt_preset: PromptPreset = PromptPreset.GENERAL
    default_api_key: str = ""
    env_var: str | None = None
    cli_command: str = ""
    suggested_models: tuple[str, ...] = ()
    description: str = ""


ASR_PRESETS: dict[str, ASRProviderPreset] = {
    "local_anime_whisper": ASRProviderPreset(
        key="local_anime_whisper",
        label="本地 · anime-whisper (动漫首选)",
        mode=ExecutionMode.LOCAL,
        model="litagin/anime-whisper-ct2",
        suggested_models=(
            "litagin/anime-whisper-ct2",
            "kotoba-tech/kotoba-whisper-v2.0-faster",
            "large-v3-turbo",
        ),
        description="基于动漫/Galgame语音微调，需本地 GPU 或 CPU",
    ),
    "local_kotoba": ASRProviderPreset(
        key="local_kotoba",
        label="本地 · kotoba-whisper v2.0 (日语高速)",
        mode=ExecutionMode.LOCAL,
        model="kotoba-tech/kotoba-whisper-v2.0-faster",
        suggested_models=(
            "kotoba-tech/kotoba-whisper-v2.0-faster",
            "litagin/anime-whisper-ct2",
        ),
        description="日语蒸馏模型，速度快、准确率高",
    ),
    "local_large_v3_turbo": ASRProviderPreset(
        key="local_large_v3_turbo",
        label="本地 · whisper-large-v3-turbo (通用)",
        mode=ExecutionMode.LOCAL,
        model="large-v3-turbo",
        suggested_models=("large-v3-turbo", "large-v3", "medium"),
        description="OpenAI 官方多语种高速版本",
    ),
    "local_mlx_whisper": ASRProviderPreset(
        key="local_mlx_whisper",
        label="本地 · MLX Whisper (macOS Apple Silicon)",
        mode=ExecutionMode.LOCAL,
        model="mlx-community/whisper-large-v3-turbo",
        suggested_models=(
            "mlx-community/whisper-large-v3-turbo",
            "mlx-community/whisper-large-v3-mlx",
        ),
        description="调用 Mac M1/M2/M3/M4 原生 Metal GPU 加速（需安装 extra: mlx）",
    ),
    "groq": ASRProviderPreset(
        key="groq",
        label="云端 API · Groq Whisper (极速/免费额度高)",
        mode=ExecutionMode.API,
        base_url="https://api.groq.com/openai/v1",
        model="whisper-large-v3",
        env_var="GROQ_API_KEY",
        response_format="verbose_json",
        suggested_models=("whisper-large-v3", "whisper-large-v3-turbo"),
        description="速度极快，支持 verbose_json 时间轴，无需本地显卡",
    ),
    "openai": ASRProviderPreset(
        key="openai",
        label="云端 API · OpenAI Whisper",
        mode=ExecutionMode.API,
        base_url="https://api.openai.com/v1",
        model="whisper-1",
        env_var="OPENAI_API_KEY",
        response_format="verbose_json",
        suggested_models=("whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe"),
        description="OpenAI 官方语音转写接口，支持精细时间轴",
    ),
    "siliconflow": ASRProviderPreset(
        key="siliconflow",
        label="云端 API · SiliconFlow 硅基流动",
        mode=ExecutionMode.API,
        base_url="https://api.siliconflow.cn/v1",
        model="FunAudioLLM/SenseVoiceSmall",
        env_var="SILICONFLOW_API_KEY",
        response_format="verbose_json",
        suggested_models=("FunAudioLLM/SenseVoiceSmall", "TeleAI/TeleSpeechASR"),
        description="国内直连友好，按量计费",
    ),
    "custom_api": ASRProviderPreset(
        key="custom_api",
        label="云端/远程 API · 自定义 OpenAI 兼容 ASR",
        mode=ExecutionMode.API,
        base_url="http://127.0.0.1:8000/v1",
        model="whisper-1",
        env_var="MIMISUB_ASR_API_KEY",
        response_format="verbose_json",
        suggested_models=("whisper-1", "large-v3-turbo"),
        description="支持自建 faster-whisper-server / Speaches 或第三方兼容接口",
    ),
}

LLM_PRESETS: dict[str, LLMProviderPreset] = {
    "ollama": LLMProviderPreset(
        key="ollama",
        label="本地 · Ollama (Qwen3 / Qwen2.5)",
        mode=ExecutionMode.LOCAL,
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3:14b",
        prompt_preset=PromptPreset.GENERAL,
        default_api_key="ollama",
        suggested_models=("qwen3:14b", "qwen3:8b", "qwen2.5:14b", "qwen2.5:7b", "gemma3:12b"),
        description="本机或局域网运行 Ollama，零 API 费用",
    ),
    "sakura_local": LLMProviderPreset(
        key="sakura_local",
        label="本地 · SakuraLLM (二次元专精)",
        mode=ExecutionMode.LOCAL,
        base_url="http://127.0.0.1:8080/v1",
        model="sakura-14b-qwen3-v1.5",
        prompt_preset=PromptPreset.SAKURA,
        default_api_key="local",
        suggested_models=("sakura-14b-qwen3-v1.5", "sakura-7b-qwen2.5-v1.0"),
        description="轻小说/动漫日译中专用模型，语气最贴合二次元",
    ),
    "lmstudio": LLMProviderPreset(
        key="lmstudio",
        label="本地 · LM Studio",
        mode=ExecutionMode.LOCAL,
        base_url="http://127.0.0.1:1234/v1",
        model="qwen2.5-14b-instruct",
        prompt_preset=PromptPreset.GENERAL,
        default_api_key="lm-studio",
        suggested_models=("qwen2.5-14b-instruct", "qwen3-14b"),
        description="通过 LM Studio 本地服务调用",
    ),
    "deepseek": LLMProviderPreset(
        key="deepseek",
        label="云端 API · DeepSeek (中文语感强)",
        mode=ExecutionMode.API,
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        prompt_preset=PromptPreset.GENERAL,
        env_var="DEEPSEEK_API_KEY",
        suggested_models=(
            "deepseek-flash",
            "deepseek-v4-pro",
            "deepseek-chat",
            "deepseek-reasoner",
        ),
        description="中文语感极佳、价格实惠、无需显卡",
    ),
    "gemini": LLMProviderPreset(
        key="gemini",
        label="云端 API · Google Gemini",
        mode=ExecutionMode.API,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-3.8-flash",
        prompt_preset=PromptPreset.GENERAL,
        env_var="GEMINI_API_KEY",
        suggested_models=(
            "gemini-4-neon",
            "gemini-4-hydrogen",
            "gemini-4-carbon",
            "gemini-3.8-flash",
            "gemini-flash-latest",
            "gemini-3.6-flash",
        ),
        description="长上下文理解能力强、日译中自然流畅，支持实时拉取最新官方模型",
    ),
    "openai": LLMProviderPreset(
        key="openai",
        label="云端 API · OpenAI (GPT)",
        mode=ExecutionMode.API,
        base_url="https://api.openai.com/v1",
        model="gpt-6.1-sol",
        prompt_preset=PromptPreset.GENERAL,
        env_var="OPENAI_API_KEY",
        suggested_models=(
            "gpt-6.2-astra",
            "gpt-6.2-sol",
            "gpt-6.1-terra",
            "gpt-6.1-sol",
            "gpt-6-sol",
            "gpt-5.6",
        ),
        description="稳定可靠、JSON 格式遵循度极高",
    ),
    "dashscope": LLMProviderPreset(
        key="dashscope",
        label="云端 API · 阿里通义千问 (DashScope)",
        mode=ExecutionMode.API,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen3.8-flash",
        prompt_preset=PromptPreset.GENERAL,
        env_var="DASHSCOPE_API_KEY",
        suggested_models=(
            "qwen4-max",
            "qwen3.8-max",
            "qwen3.8-flash",
            "qwen3.8-omni-flash",
            "qwen-plus",
        ),
        description="国内直连稳定，支持 Qwen 全系列云端模型",
    ),
    "siliconflow": LLMProviderPreset(
        key="siliconflow",
        label="云端 API · SiliconFlow 硅基流动",
        mode=ExecutionMode.API,
        base_url="https://api.siliconflow.cn/v1",
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        prompt_preset=PromptPreset.GENERAL,
        env_var="SILICONFLOW_API_KEY",
        suggested_models=(
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "Qwen/Qwen3.8-27B",
            "zai-org/GLM-5.3-Flash",
            "deepseek-ai/DeepSeek-V4-Pro",
        ),
        description="国内聚合推理平台，可选 Qwen / DeepSeek / GLM 等开源模型",
    ),
    "openrouter": LLMProviderPreset(
        key="openrouter",
        label="云端 API · OpenRouter (多模型聚合)",
        mode=ExecutionMode.API,
        base_url="https://openrouter.ai/api/v1",
        model="google/gemini-3.8-flash",
        prompt_preset=PromptPreset.GENERAL,
        env_var="OPENROUTER_API_KEY",
        suggested_models=(
            "google/gemini-4-neon",
            "google/gemini-3.8-flash",
            "anthropic/claude-sonnet-5.5",
            "openai/gpt-6.1-sol",
            "deepseek/deepseek-v4.1-flash",
        ),
        description="一个 Key 切换多家大模型，支持公开实时拉取全量模型",
    ),
    "custom_api": LLMProviderPreset(
        key="custom_api",
        label="云端 API · 自定义 OpenAI 兼容服务",
        mode=ExecutionMode.API,
        base_url="https://api.openai.com/v1",
        model="gpt-6.1-sol",
        prompt_preset=PromptPreset.GENERAL,
        env_var="MIMISUB_LLM_API_KEY",
        suggested_models=("gpt-6.1-sol", "deepseek-flash", "gemini-3.8-flash"),
        description="支持任何兼容 /v1/chat/completions 的第三方中转或云平台",
    ),
    "antigravity_cli": LLMProviderPreset(
        key="antigravity_cli",
        label="本机 CLI · Antigravity CLI (agy · Google 账号)",
        mode=ExecutionMode.CLI,
        base_url="",
        model="auto",
        prompt_preset=PromptPreset.GENERAL,
        cli_command="agy",
        suggested_models=(
            "auto",
            "gemini-4-hydrogen-low",
            "gemini-4-hydrogen-medium",
            "gemini-4-neon-low",
            "gemini-4-neon-medium",
            "gemini-4-carbon-medium",
            "claude-sonnet-5-5-medium",
        ),
        description=(
            "调用本机 Google Antigravity CLI (`agy`)，复用 Google 账号登录态，支持实时拉取可用模型"
        ),
    ),
    "codex_cli": LLMProviderPreset(
        key="codex_cli",
        label="本机 CLI · Codex CLI (ChatGPT 订阅)",
        mode=ExecutionMode.CLI,
        base_url="",
        model="auto",
        prompt_preset=PromptPreset.GENERAL,
        cli_command="codex",
        suggested_models=(
            "auto",
            "gpt-6.2-astra",
            "gpt-6.2-sol",
            "gpt-6.1-terra",
            "gpt-6.1-sol",
        ),
        description="调用本机官方 codex exec（复用 ChatGPT Plus/Pro 订阅登录态，免单独 API Key）",
    ),
    "claude_cli": LLMProviderPreset(
        key="claude_cli",
        label="本机 CLI · Claude Code CLI (Claude 订阅)",
        mode=ExecutionMode.CLI,
        base_url="",
        model="auto",
        prompt_preset=PromptPreset.GENERAL,
        cli_command="claude",
        suggested_models=(
            "auto",
            "sonnet",
            "opus",
            "haiku",
            "claude-fable-5-2",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
            "claude-haiku-5-5",
        ),
        description=(
            "调用本机官方 claude -p（复用 Claude Pro/Max 订阅登录态，支持官方别名与最新模型）"
        ),
    ),
}


def resolve_api_key(
    explicit_key: str | None,
    env_var: str | None = None,
    fallback_env: str | None = None,
) -> str:
    """Resolve API key from explicit value first, then provider env var, then fallback env var."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if env_var:
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    if fallback_env:
        val = os.environ.get(fallback_env, "").strip()
        if val:
            return val
    return ""


def apply_asr_preset(config: ASRConfig, preset_key: str) -> ASRConfig:
    """Apply a named ASR preset onto an ASRConfig copy."""
    if preset_key not in ASR_PRESETS:
        valid = ", ".join(ASR_PRESETS.keys())
        raise ValueError(f"未知的 ASR 预设 '{preset_key}'，可选值：{valid}")
    preset = ASR_PRESETS[preset_key]
    updated = config.model_copy(deep=True)
    updated.provider = preset.key
    updated.mode = preset.mode
    if preset.mode == ExecutionMode.LOCAL:
        updated.model = preset.model
    else:
        updated.api_base_url = preset.base_url
        updated.api_model = preset.model
        updated.api_key_env = preset.env_var
        updated.api_response_format = preset.response_format
    return updated


def apply_llm_preset(config: TranslatorConfig, preset_key: str) -> TranslatorConfig:
    """Apply a named LLM preset onto a TranslatorConfig copy."""
    if preset_key not in LLM_PRESETS:
        valid = ", ".join(LLM_PRESETS.keys())
        raise ValueError(f"未知的 LLM 预设 '{preset_key}'，可选值：{valid}")
    preset = LLM_PRESETS[preset_key]
    updated = config.model_copy(deep=True)
    updated.provider = preset.key
    updated.mode = preset.mode
    updated.base_url = preset.base_url
    updated.model = preset.model
    updated.prompt_preset = preset.prompt_preset
    updated.api_key_env = preset.env_var
    updated.cli_command = preset.cli_command
    if preset.mode == ExecutionMode.LOCAL:
        updated.api_key = preset.default_api_key
    elif preset.mode == ExecutionMode.CLI:
        updated.api_key = ""
    elif updated.api_key in {"ollama", "local", "lm-studio"}:
        updated.api_key = ""
    return updated
