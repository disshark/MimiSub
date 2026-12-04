import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { AppConfig, ModelDiscoveryPayload } from "../types";

const discoveryCache = new Map<string, ModelDiscoveryPayload>();

function makeCacheKey(kind: "asr" | "llm", config: AppConfig): string {
  if (kind === "asr") {
    const hasKey = config.asr.api_key.trim() ? "1" : "0";
    return `asr|${config.asr.provider}|${config.asr.mode}|${config.asr.api_base_url.trim()}|${hasKey}`;
  }
  const hasKey = config.translator.api_key.trim() ? "1" : "0";
  return `llm|${config.translator.provider}|${config.translator.mode}|${config.translator.base_url.trim()}|${hasKey}`;
}

export function useLiveModels(kind: "asr" | "llm", config: AppConfig) {
  const cacheKey = makeCacheKey(kind, config);
  const cached = discoveryCache.get(cacheKey) ?? null;

  const [data, setData] = useState<ModelDiscoveryPayload | null>(cached);
  const [loading, setLoading] = useState(false);

  const configRef = useRef(config);
  configRef.current = config;
  const reqSeqRef = useRef(0);

  const fetchNow = useCallback(
    async (force: boolean): Promise<ModelDiscoveryPayload | null> => {
      const seq = ++reqSeqRef.current;
      const key = makeCacheKey(kind, configRef.current);
      if (!force) {
        const hit = discoveryCache.get(key);
        if (hit) {
          setData(hit);
          return hit;
        }
      }
      setLoading(true);
      try {
        const res = await api.discoverModels(kind, configRef.current, force);
        discoveryCache.set(key, res);
        if (seq === reqSeqRef.current) {
          setData(res);
        }
        return res;
      } catch {
        return null;
      } finally {
        if (seq === reqSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [kind]
  );

  useEffect(() => {
    const hit = discoveryCache.get(cacheKey);
    if (hit) {
      setData(hit);
      return;
    }
    // Slight debounce avoids redundant requests while typing a custom Base URL or API key
    const timer = window.setTimeout(() => {
      void fetchNow(false);
    }, 220);
    return () => window.clearTimeout(timer);
  }, [cacheKey, fetchNow]);

  const refresh = useCallback(() => fetchNow(true), [fetchNow]);

  return {
    models: data?.models ?? [],
    source: data?.source ?? null,
    sourceLabel: data?.source_label ?? "",
    warning: data?.warning ?? null,
    loading,
    refresh,
  };
}
