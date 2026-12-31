// TinyASR 语言包目录（来源：https://huggingface.co/TelegramMessenger/TinyASR/tree/main/models）。
// 每个包是 INT4 量化的 Zipformer 识别模型（*.tzf.gz），下载后由插件解压为 <id>.tzf 供 native CLI 使用。
export const PACKS = [
  // 中日韩 + 常用英语包优先展示
  { id: "zh", file: "zh.tzf.gz", sizeMiB: 35.5, langs: ["zh-Hans", "zh-Hant"], defaultLang: "zh-Hans", zh: "中文（简体 / 繁体）", en: "Chinese (Simplified / Traditional)" },
  { id: "yue", file: "yue.tzf.gz", sizeMiB: 37.9, langs: ["yue"], defaultLang: "yue", zh: "粤语", en: "Cantonese" },
  { id: "ja", file: "ja.tzf.gz", sizeMiB: 37.0, langs: ["ja"], defaultLang: "ja", zh: "日语", en: "Japanese" },
  { id: "ko", file: "ko.tzf.gz", sizeMiB: 36.0, langs: ["ko"], defaultLang: "ko", zh: "韩语", en: "Korean" },
  { id: "en-es-it-pt", file: "en-es-it-pt.tzf.gz", sizeMiB: 30.7, langs: ["en", "es", "it", "pt"], defaultLang: "en", zh: "英语 / 西班牙语 / 意大利语 / 葡萄牙语", en: "English / Spanish / Italian / Portuguese" },
  { id: "en-fa", file: "en-fa.tzf.gz", sizeMiB: 28.7, langs: ["en", "fa"], defaultLang: "en", zh: "英语 / 波斯语", en: "English / Persian" },
  { id: "en-km", file: "en-km.tzf.gz", sizeMiB: 28.7, langs: ["en", "km"], defaultLang: "en", zh: "英语 / 高棉语", en: "English / Khmer" },
  { id: "en-ru-uk", file: "en-ru-uk.tzf.gz", sizeMiB: 31.9, langs: ["en", "ru", "uk"], defaultLang: "en", zh: "英语 / 俄语 / 乌克兰语", en: "English / Russian / Ukrainian" },
  // 其余语言包
  { id: "ar", file: "ar.tzf.gz", sizeMiB: 29.8, langs: ["ar"], defaultLang: "ar", zh: "阿拉伯语", en: "Arabic" },
  { id: "am", file: "am.tzf.gz", sizeMiB: 35.0, langs: ["am"], defaultLang: "am", zh: "阿姆哈拉语", en: "Amharic" },
  { id: "be", file: "be.tzf.gz", sizeMiB: 35.1, langs: ["be"], defaultLang: "be", zh: "白俄罗斯语", en: "Belarusian" },
  { id: "bg-sr-hr-bs-sl-mk", file: "bg-sr-hr-bs-sl-mk.tzf.gz", sizeMiB: 35.1, langs: ["bg", "sr", "hr", "bs", "sl", "mk"], defaultLang: "bg", zh: "保加利亚语 / 塞尔维亚语 / 克罗地亚语 / 波斯尼亚语 / 斯洛文尼亚语 / 马其顿语", en: "Bulgarian / Serbian / Croatian / Bosnian / Slovenian / Macedonian" },
  { id: "bn", file: "bn.tzf.gz", sizeMiB: 34.2, langs: ["bn"], defaultLang: "bn", zh: "孟加拉语", en: "Bengali" },
  { id: "el", file: "el.tzf.gz", sizeMiB: 34.2, langs: ["el"], defaultLang: "el", zh: "希腊语", en: "Greek" },
  { id: "fa", file: "fa.tzf.gz", sizeMiB: 34.2, langs: ["fa"], defaultLang: "fa", zh: "波斯语", en: "Persian" },
  { id: "fr-de", file: "fr-de.tzf.gz", sizeMiB: 30.8, langs: ["fr", "de"], defaultLang: "fr", zh: "法语 / 德语", en: "French / German" },
  { id: "gu-bn-pa-si-or-as", file: "gu-bn-pa-si-or-as.tzf.gz", sizeMiB: 36.5, langs: ["gu", "bn", "pa", "si", "or", "as"], defaultLang: "gu", zh: "古吉拉特语 / 孟加拉语 / 旁遮普语 / 僧伽罗语 / 奥里亚语 / 阿萨姆语", en: "Gujarati / Bengali / Punjabi / Sinhala / Odia / Assamese" },
  { id: "he", file: "he.tzf.gz", sizeMiB: 36.0, langs: ["he"], defaultLang: "he", zh: "希伯来语", en: "Hebrew" },
  { id: "hi-mr-ur", file: "hi-mr-ur.tzf.gz", sizeMiB: 30.4, langs: ["hi", "mr", "ur"], defaultLang: "hi", zh: "印地语 / 马拉地语 / 乌尔都语", en: "Hindi / Marathi / Urdu" },
  { id: "hu-fi-et", file: "hu-fi-et.tzf.gz", sizeMiB: 36.0, langs: ["hu", "fi", "et"], defaultLang: "hu", zh: "匈牙利语 / 芬兰语 / 爱沙尼亚语", en: "Hungarian / Finnish / Estonian" },
  { id: "id-ms", file: "id-ms.tzf.gz", sizeMiB: 29.9, langs: ["id", "ms"], defaultLang: "id", zh: "印尼语 / 马来语", en: "Indonesian / Malay" },
  { id: "ka-hy", file: "ka-hy.tzf.gz", sizeMiB: 35.1, langs: ["ka", "hy"], defaultLang: "ka", zh: "格鲁吉亚语 / 亚美尼亚语", en: "Georgian / Armenian" },
  { id: "kk-ky", file: "kk-ky.tzf.gz", sizeMiB: 36.0, langs: ["kk", "ky"], defaultLang: "kk", zh: "哈萨克语 / 吉尔吉斯语", en: "Kazakh / Kyrgyz" },
  { id: "ku", file: "ku.tzf.gz", sizeMiB: 35.1, langs: ["ku"], defaultLang: "ku", zh: "库尔德语", en: "Kurdish" },
  { id: "lt-lv", file: "lt-lv.tzf.gz", sizeMiB: 35.1, langs: ["lt", "lv"], defaultLang: "lt", zh: "立陶宛语 / 拉脱维亚语", en: "Lithuanian / Latvian" },
  { id: "mn", file: "mn.tzf.gz", sizeMiB: 35.0, langs: ["mn"], defaultLang: "mn", zh: "蒙古语", en: "Mongolian" },
  { id: "my", file: "my.tzf.gz", sizeMiB: 34.2, langs: ["my"], defaultLang: "my", zh: "缅甸语", en: "Burmese" },
  { id: "nl-sv-no-da-is-af", file: "nl-sv-no-da-is-af.tzf.gz", sizeMiB: 36.5, langs: ["nl", "sv", "no", "da", "is", "af"], defaultLang: "nl", zh: "荷兰语 / 瑞典语 / 挪威语 / 丹麦语 / 冰岛语 / 南非荷兰语", en: "Dutch / Swedish / Norwegian / Danish / Icelandic / Afrikaans" },
  { id: "pl-cs-sk", file: "pl-cs-sk.tzf.gz", sizeMiB: 30.3, langs: ["pl", "cs", "sk"], defaultLang: "pl", zh: "波兰语 / 捷克语 / 斯洛伐克语", en: "Polish / Czech / Slovak" },
  { id: "ro-sq", file: "ro-sq.tzf.gz", sizeMiB: 35.1, langs: ["ro", "sq"], defaultLang: "ro", zh: "罗马尼亚语 / 阿尔巴尼亚语", en: "Romanian / Albanian" },
  { id: "ta-te-kn-ml", file: "ta-te-kn-ml.tzf.gz", sizeMiB: 37.0, langs: ["ta", "te", "kn", "ml"], defaultLang: "ta", zh: "泰米尔语 / 泰卢固语 / 卡纳达语 / 马拉雅拉姆语", en: "Tamil / Telugu / Kannada / Malayalam" },
  { id: "tg", file: "tg.tzf.gz", sizeMiB: 35.0, langs: ["tg"], defaultLang: "tg", zh: "塔吉克语", en: "Tajik" },
  { id: "th-lo", file: "th-lo.tzf.gz", sizeMiB: 35.1, langs: ["th", "lo"], defaultLang: "th", zh: "泰语 / 老挝语", en: "Thai / Lao" },
  { id: "tk", file: "tk.tzf.gz", sizeMiB: 35.1, langs: ["tk"], defaultLang: "tk", zh: "土库曼语", en: "Turkmen" },
  { id: "tr-az", file: "tr-az.tzf.gz", sizeMiB: 29.9, langs: ["tr", "az"], defaultLang: "tr", zh: "土耳其语 / 阿塞拜疆语", en: "Turkish / Azerbaijani" },
  { id: "tt-ba", file: "tt-ba.tzf.gz", sizeMiB: 36.0, langs: ["tt", "ba"], defaultLang: "tt", zh: "鞑靼语 / 巴什基尔语", en: "Tatar / Bashkir" },
  { id: "uz", file: "uz.tzf.gz", sizeMiB: 32.6, langs: ["uz"], defaultLang: "uz", zh: "乌兹别克语", en: "Uzbek" },
  { id: "vi", file: "vi.tzf.gz", sizeMiB: 35.1, langs: ["vi"], defaultLang: "vi", zh: "越南语", en: "Vietnamese" },
];
export const SHARED = { vad: { file: "silero_vad.onnx.gz", out: "silero_vad.onnx", sizeMiB: 1.8 } };
export const PACK_BY_ID = new Map(PACKS.map((p) => [p.id, p]));

// ── 引擎目录（可扩展：新增引擎时在 ENGINES 里加一项，在 core.js 的 transcribe/stateView 里接上）──
export const ENGINES = {
  tinyasr: { id: "tinyasr", title: "TinyASR（多语言 · INT4 Zipformer）", desc: "38 个语言包（中文 / 粤语 / 日语 / 英语…），每包约 29–38MB，CPU 运行，自带 Rust 引擎。" },
  hkomi: { id: "hkomi", title: "hKomi Transcribe（日语专用 · transcribe.cpp）", desc: "Nano / Pico GGUF 模型（217–503MB），日语识别更强；可走 Vulkan GPU 或 CPU。" },
};
export const HKOMI_BACKENDS = ["auto", "vulkan", "cpu"];
export const HKOMI_MODELS = [
  { id: "nano-q8_0", name: "Nano Q8_0（推荐）", file: "hkomi-transcribe-nano-ja-Q8_0.gguf", repo: "hKomi/hkomi-transcribe-nano-ja-GGUF", sizeMB: 503, desc: "日语识别最稳，Vulkan 约 87× 实时（BC-160 实测）" },
  { id: "nano-q6_k", name: "Nano Q6_K", file: "hkomi-transcribe-nano-ja-Q6_K.gguf", repo: "hKomi/hkomi-transcribe-nano-ja-GGUF", sizeMB: 401, desc: "质量接近 Q8，体积更小" },
  { id: "nano-q4_k_m", name: "Nano Q4_K_M", file: "hkomi-transcribe-nano-ja-Q4_K_M.gguf", repo: "hKomi/hkomi-transcribe-nano-ja-GGUF", sizeMB: 319, desc: "Nano 里最省空间" },
  { id: "pico-q8_0", name: "Pico Q8_0", file: "hkomi-transcribe-pico-ja-Q8_0.gguf", repo: "hKomi/hkomi-transcribe-pico-ja-GGUF", sizeMB: 325, desc: "更小更快；噪声段稳定性略逊于 Nano" },
  { id: "pico-q6_k", name: "Pico Q6_K（最轻量）", file: "hkomi-transcribe-pico-ja-Q6_K.gguf", repo: "hKomi/hkomi-transcribe-pico-ja-GGUF", sizeMB: 264, desc: "最小体积，适合低配机器" },
];
export const HKOMI_BY_ID = new Map(HKOMI_MODELS.map((m) => [m.id, m]));

// ASMR 防复读补写模型（hKomi 复读/截断缺口的 ONNX 补写，CPU 推理；GPL-3.0 非商用，仅权重按需下载不进仓库）。
export const ASMR_REPAIR = {
  id: "asmr-repair", name: "ASMR 防复读补写（ONNX W8）", repo: "lycs-selling-doors/cohere-transcribe-2.0-nano-ja-galgame-asmr", sizeMB: 623,
  desc: "hKomi 复读/截断区间的 ASMR 补写模型（no_repeat_ngram_size=5）",
  files: [
    ["onnx/w8/encoder.onnx", "encoder.onnx", 507.6],
    ["onnx/w8/decoder.onnx", "decoder.onnx", 145.2],
    ["onnx/w8/manifest.json", "manifest.json", 0.01],
    ["onnx/w8/processor/processor_config.json", "processor/processor_config.json", 0.01],
    ["onnx/w8/processor/tokenizer.json", "processor/tokenizer.json", 1.82],
    ["onnx/w8/processor/tokenizer_config.json", "processor/tokenizer_config.json", 0.01],
  ],
};
