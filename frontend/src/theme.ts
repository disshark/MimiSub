const THEME_STORAGE_KEY = "mimisub_theme";

export type UiTheme = "dark" | "light";

export function detectInitialTheme(): UiTheme {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    // ignore storage errors
  }
  return "dark";
}

export function applyUiTheme(theme: UiTheme): void {
  if (typeof document !== "undefined") {
    const root = document.documentElement;
    root.classList.toggle("light", theme === "light");
    root.classList.toggle("dark", theme === "dark");
  }
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    // ignore storage errors
  }
}

// Apply immediately at module import time to avoid any flash of wrong theme
applyUiTheme(detectInitialTheme());
