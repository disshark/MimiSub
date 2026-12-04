import { describe, expect, test } from "bun:test";
import { en } from "../src/locales/en";
import { zh } from "../src/locales/zh";
import { collectModelOptions, formatProviderLabel } from "../src/presetUtils";

function flattenKeys(obj: Record<string, unknown>, prefix = ""): string[] {
  const keys: string[] = [];
  for (const [k, v] of Object.entries(obj)) {
    const full = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v)) {
      keys.push(...flattenKeys(v as Record<string, unknown>, full));
    } else {
      keys.push(full);
    }
  }
  return keys.sort();
}

describe("presetUtils & i18n", () => {
  test("collectModelOptions prefers live discovered models over hardcoded fallback", () => {
    const models = collectModelOptions(
      {
        model: "gemini-3.8-flash",
        suggested_models: ["gemini-old-1", "gemini-old-2"],
      },
      ["auto", "gemini-4-neon", "gemini-4-hydrogen", "  ", "gemini-4-neon"]
    );
    expect(models).toEqual(["auto", "gemini-4-neon", "gemini-4-hydrogen"]);
  });

  test("collectModelOptions falls back to preset suggested_models when live list is empty", () => {
    const models = collectModelOptions(
      {
        model: "gemini-3.8-flash",
        suggested_models: ["gemini-4-neon", "gemini-3.8-flash"],
      },
      []
    );
    expect(models).toEqual(["gemini-4-neon", "gemini-3.8-flash"]);
    expect(collectModelOptions(undefined, ["qwen4-max"])).toEqual(["qwen4-max"]);
    expect(collectModelOptions(undefined)).toEqual([]);
  });

  test("formatProviderLabel localizes provider labels for zh and en", () => {
    const preset = {
      key: "antigravity_cli",
      label: "本机 CLI · Antigravity CLI (agy · Google 账号)",
    };
    expect(formatProviderLabel("llm", preset, "zh")).toBe(
      "Antigravity CLI (agy · Google 账号)"
    );
    expect(formatProviderLabel("llm", preset, "en")).toBe(
      "Antigravity CLI (agy · Google Account)"
    );
  });

  test("zh and en i18n dictionaries have 100% matching key sets", () => {
    expect(flattenKeys(en)).toEqual(flattenKeys(zh));
  });
});
