export interface LanguageOption {
  code: string;
  labelZh: string;
  labelEn: string;
}

export const SOURCE_LANGUAGES: LanguageOption[] = [
  { code: "ja", labelZh: "日语 (Japanese)", labelEn: "Japanese (日本語)" },
  { code: "auto", labelZh: "自动识别 (Auto)", labelEn: "Auto-detect" },
  { code: "en", labelZh: "英语 (English)", labelEn: "English" },
  { code: "zh", labelZh: "中文 (Chinese)", labelEn: "Chinese (中文)" },
  { code: "ko", labelZh: "韩语 (Korean)", labelEn: "Korean (한국어)" },
  { code: "fr", labelZh: "法语 (French)", labelEn: "French (Français)" },
  { code: "es", labelZh: "西班牙语 (Spanish)", labelEn: "Spanish (Español)" },
  { code: "de", labelZh: "德语 (German)", labelEn: "German (Deutsch)" },
  { code: "ru", labelZh: "俄语 (Russian)", labelEn: "Russian (Русский)" },
  { code: "pt", labelZh: "葡萄牙语 (Portuguese)", labelEn: "Portuguese (Português)" },
  { code: "it", labelZh: "意大利语 (Italian)", labelEn: "Italian (Italiano)" },
  { code: "vi", labelZh: "越南语 (Vietnamese)", labelEn: "Vietnamese (Tiếng Việt)" },
  { code: "th", labelZh: "泰语 (Thai)", labelEn: "Thai (ไทย)" },
];

export const TARGET_LANGUAGES: LanguageOption[] = [
  { code: "zh-CN", labelZh: "简体中文", labelEn: "Simplified Chinese (简体中文)" },
  { code: "zh-TW", labelZh: "繁體中文", labelEn: "Traditional Chinese (繁體中文)" },
  { code: "en", labelZh: "英语 (English)", labelEn: "English" },
  { code: "ja", labelZh: "日语 (日本語)", labelEn: "Japanese (日本語)" },
  { code: "ko", labelZh: "韩语 (한국어)", labelEn: "Korean (한국어)" },
  { code: "es", labelZh: "西班牙语 (Español)", labelEn: "Spanish (Español)" },
  { code: "fr", labelZh: "法语 (Français)", labelEn: "French (Français)" },
  { code: "de", labelZh: "德语 (Deutsch)", labelEn: "German (Deutsch)" },
  { code: "pt", labelZh: "葡萄牙语 (Português)", labelEn: "Portuguese (Português)" },
  { code: "ru", labelZh: "俄语 (Русский)", labelEn: "Russian (Русский)" },
  { code: "vi", labelZh: "越南语 (Tiếng Việt)", labelEn: "Vietnamese (Tiếng Việt)" },
  { code: "th", labelZh: "泰语 (ไทย)", labelEn: "Thai (ไทย)" },
  { code: "id", labelZh: "印尼语 (Indonesian)", labelEn: "Indonesian (Bahasa Indonesia)" },
  { code: "it", labelZh: "意大利语 (Italiano)", labelEn: "Italian (Italiano)" },
  { code: "ar", labelZh: "阿拉伯语 (العربية)", labelEn: "Arabic (العربية)" },
];
