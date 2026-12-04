import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

const CUSTOM_SENTINEL = "__custom__";

interface ModelSelectProps {
  value: string;
  models: string[];
  onChange: (model: string) => void;
  onCommit?: (model: string) => void;
  placeholder?: string;
  accent?: "indigo" | "emerald";
  className?: string;
}

export function ModelSelect({
  value,
  models,
  onChange,
  onCommit,
  placeholder,
  accent = "indigo",
  className = "",
}: ModelSelectProps) {
  const { t } = useTranslation();

  const uniqueModels = useMemo(() => {
    const seen = new Set<string>();
    const out: string[] = [];
    for (const m of models) {
      const trimmed = m.trim();
      if (!trimmed || seen.has(trimmed)) continue;
      seen.add(trimmed);
      out.push(trimmed);
    }
    return out;
  }, [models]);

  const modelsKey = uniqueModels.join("|");
  const [customMode, setCustomMode] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  // Reset manual custom mode when switching providers (model list changes)
  useEffect(() => {
    setCustomMode(false);
  }, [modelsKey]);

  const effectiveValue =
    value.trim() === "" && uniqueModels.includes("auto") ? "auto" : value;
  const isKnown = uniqueModels.includes(effectiveValue);
  const showCustomInput = customMode || (effectiveValue.trim() !== "" && !isKnown);
  const selectValue = showCustomInput
    ? CUSTOM_SENTINEL
    : effectiveValue || uniqueModels[0] || CUSTOM_SENTINEL;

  const focusRing =
    accent === "emerald"
      ? "focus:border-emerald-500"
      : "focus:border-indigo-500";

  return (
    <div className={`space-y-1.5 ${className}`}>
      <select
        value={selectValue}
        onChange={(e) => {
          const picked = e.target.value;
          if (picked === CUSTOM_SENTINEL) {
            setCustomMode(true);
            window.setTimeout(() => inputRef.current?.focus(), 0);
            return;
          }
          setCustomMode(false);
          onChange(picked);
          onCommit?.(picked);
        }}
        className={`w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-2 text-xs text-zinc-100 transition focus:outline-none ${focusRing}`}
      >
        {uniqueModels.map((m) => (
          <option key={m} value={m}>
            {m === "auto" ? t("modelSelect.autoRouting") : m}
          </option>
        ))}
        <option value={CUSTOM_SENTINEL}>{t("modelSelect.customOption")}</option>
      </select>

      {showCustomInput && (
        <input
          ref={inputRef}
          type="text"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onBlur={() => onCommit?.(value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.currentTarget.blur();
            }
          }}
          placeholder={placeholder ?? t("modelSelect.customPlaceholder")}
          className={`w-full rounded-xl border border-pink-200/15 bg-zinc-950/90 px-3 py-1.5 font-mono text-xs text-white placeholder-zinc-500 transition focus:outline-none ${focusRing}`}
        />
      )}
    </div>
  );
}
