// dsh-two-ears — Host 半 (v0.5)：多引擎 ASR（TinyASR 多语言 / hKomi 日语）。
// - dshasr_transcribe 常驻注册给所有会话（工具列表稳定 → 长会话里 /dshasr 开关不会改变请求前缀，不丢提示缓存）。
// - /dshasr 只切换“本会话是否允许调用”（armed 状态按 session id 存 armed.json，重载后恢复）；未启用时调用会被拒绝。
// - 插件加载时不跑任何模型进程；只有模型真正调用工具时才 spawn ffmpeg + 对应引擎 CLI/脚本。
// - 设置页 API：/dshasr/api（模型下载/删除/启用、引擎切换、hKomi backend 选择）。
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { defineTool } from "@deepseek-ai/dsh-tools";
import { AgentToolRegistry } from "@deepseek-ai/dsh-tools/pipeline";
import { createUserMessage } from "@deepseek-ai/dsh-llm";
import { createTinyAsr } from "./core.js";

const TOOL_NAME = "dshasr_transcribe";
const API_PATH = "/dshasr/api";
const MAX_BODY = 64 * 1024;
const ENGINE_IDS = ["tinyasr", "hkomi"];

export const name = "dsh-two-ears";
export const inject = ["tools"];

function readJsonBody(req) {
  return new Promise((res, rej) => {
    let size = 0; const chunks = [];
    req.on("data", (c) => {
      size += c.length;
      if (size > MAX_BODY) { rej(new Error("请求体过大")); try { req.destroy(); } catch { /* ignore */ } return; }
      chunks.push(c);
    });
    req.on("end", () => { try { res(chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {}); } catch { rej(new Error("JSON 无法解析")); } });
    req.on("error", rej);
  });
}
function sendJson(res, code, obj) {
  try {
    res.writeHead(code, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" });
    res.end(JSON.stringify(obj));
  } catch { /* response already gone */ }
}

export function apply(ctx) {
  const ta = createTinyAsr();
  const registry = new AgentToolRegistry();

  // —— 会话启用状态：AgentToolRegistry 只认 Agent 对象，按 session id 记住并在 agent/created 重建 ——
  const armedFile = join(ta.dataDir, "armed.json");
  let armedIds = new Set();
  try {
    const j = JSON.parse(readFileSync(armedFile, "utf8"));
    if (Array.isArray(j.sessions)) armedIds = new Set(j.sessions.filter((x) => typeof x === "string"));
  } catch { /* first run */ }
  const saveArmed = () => {
    try { mkdirSync(ta.dataDir, { recursive: true }); writeFileSync(armedFile, JSON.stringify({ sessions: [...armedIds] }), "utf8"); } catch { /* ignore */ }
  };
  const sidOf = (agent) => String(agent?.session?.id ?? agent?.id ?? "");
  const grantTool = (agent) => { try { registry.set(agent, [TOOL_NAME]); } catch { /* registry not ready */ } };
  const armAgent = (agent) => {
    const id = sidOf(agent);
    if (!id) throw new Error("无法确定当前会话 id");
    armedIds.add(id); saveArmed();
  };
  const disarmAgent = (agent) => {
    const id = sidOf(agent);
    if (id) { armedIds.delete(id); saveArmed(); }
  };

  const transcribeTool = defineTool({
    name: TOOL_NAME,
    host: "independent",
    description:
      "Transcribe a local audio/video file offline (TinyASR multi-language or hKomi Japanese). " +
      "IMPORTANT: when the user asks to transcribe, subtitle, or recognize a local audio/video file and this session was enabled with /dshasr, call THIS tool immediately as your first action. Do NOT explore first: no directory listing, no code/file search, no ffprobe/ffmpeg/fl_bash/glob/read probing, and do not look for whisper or local ASR scripts — this tool handles probing, audio extraction, silence-aware splitting, transcription and SRT/TXT output by itself. Only call after the user enabled this session with /dshasr; otherwise the call is rejected. " +
      "The plugin extracts 16 kHz mono audio automatically. Clips <=300s return text inline with word timestamps. " +
      "Clips >300s are split at silence, transcribed per chunk, re-timed and written to <stem>.srt/.txt next to the input (or <output>.srt/.txt) with only a concise summary returned — read those files when the user wants the content. " +
      "Transcription only: no translation, diarization, confidence scores, subtitle burn-in, or cloud fallback. hKomi is Japanese-only; TinyASR needs an enabled language pack. Cancelled runs keep no partial output.",
    parameters: {
      path: { type: "string", required: true, description: "Local audio/video path (absolute preferred)." },
      language: { type: "string", description: "Optional TinyASR language/pack code (e.g. 'ja', 'zh', 'en'); required when several TinyASR packs are enabled. hKomi is Japanese-only." },
      engine: { type: "string", description: "Optional override: 'tinyasr' or 'hkomi'; default uses the engine selected in settings." },
      output: { type: "string", description: "Optional base path for long transcripts (writes <output>.srt and <output>.txt); default: next to the input." },
    },
    output: {
      schema: { type: "string" },
      render: (_args, value) => [{ type: "text", text: value }],
    },
    async execute(args, exec) {
      const sid = sidOf(exec?.agent);
      if (!sid) throw new Error("无法确定当前会话：dshasr_transcribe 只能由已启用 /dshasr 的会话调用。");
      if (!armedIds.has(sid)) throw new Error("dshasr 尚未在本会话启用：请让用户先发送 /dshasr 启用后再调用（当前调用被拒绝；重新启用前不要重试）。");
      return await ta.transcribe(args, exec);
    },
  });

  ctx.effect(() => registry.register(transcribeTool), "dsh-two-ears: transcribe tool definition");
  ctx.effect(() => ctx.tools.include(registry), "dsh-two-ears: per-agent tool registry");

  // 常驻：每个会话（含新建、已存在、子会话）都拿到 dshasr_transcribe；是否可调用由 /dshasr 的 armed 状态门控
  ctx.on("agent/created", ({ agent }) => grantTool(agent));
  ctx.inject(["agents"], (scoped) => {
    try { for (const agent of scoped.agents?.list?.() ?? []) grantTool(agent); } catch { /* optional service */ }
  });

  function checkReadiness(view) {
    const err = (text) => ({ ok: false, text });
    if (!view.ffmpegAvailable) return err("未找到 ffmpeg：请安装 ffmpeg（PATH 或 WinGet 安装）或设置环境变量 TINYASR_FFMPEG，然后重新发 /dshasr。");
    const eng = view.engines.find((e) => e.id === view.engine);
    if (!eng) return err("未知的 ASR 引擎设置，请到 设置 → DSH ASR 语音识别 重新选择引擎。");
    if (view.engine === "tinyasr") {
      if (!eng.cliAvailable) return err("TinyASR 引擎可执行文件缺失（bin/tinyasr-cli.exe），请重装插件。");
      const enabledPacks = eng.packs.filter((p) => p.enabled);
      if (enabledPacks.length === 0) return err("还没有启用任何 TinyASR 语言包：请先到 设置 → DSH ASR 语音识别 → TinyASR 下载并勾选至少一个语言包，然后再发 /dshasr。");
      return {
        ok: true,
        text: enabledPacks.length > 1
          ? "当前引擎 TinyASR；已启用多个语言包（" + enabledPacks.map((p) => p.id).join(", ") + "）：请在消息里说明用哪种语言（例如“用日语转写…”）。"
          : "当前引擎 TinyASR · 语言包 " + enabledPacks[0].zh + "（" + enabledPacks[0].id + "）。",
      };
    }
    const rt = eng.runtime;
    if (!rt.cliAvailable || !rt.dllAvailable) return err("hKomi 运行时文件缺失（bin/hkomi/transcribe.dll 或 hkomi_cli.py），请重装插件。");
    if (!rt.pythonAvailable) return err("未找到 Python 解释器（hKomi 运行时需要 DSH 自带 Python 或 PATH 里的 python）。");
    const activeModel = eng.models.find((m) => m.active);
    if (!activeModel) return err("hKomi 还没有启用模型：请先到 设置 → DSH ASR 语音识别 → hKomi 下载并勾选启用一个模型（推荐 Nano Q8_0），然后再发 /dshasr。");
    return { ok: true, text: "当前引擎 hKomi · 模型 " + activeModel.name + "（" + activeModel.id + "，backend " + eng.backend + "）。" };
  }

  // —— /dshasr 指令：只切换本会话的放行状态（工具定义常驻不变 → 不改请求前缀，不破坏提示缓存）——
  ctx.inject(["commands"], (scoped) => {
    scoped.commands.register({
      name: "dshasr",
      description: "启用/关闭当前会话的本地语音转写（TinyASR / hKomi，用设置里选中的引擎；工具常驻显示，启用后才放行；/dshasr off 关闭）",
      input: { hint: "[off|消息]" },
      handler: ({ agent, rawInput }) => {
        if (!agent) return { kind: "error", text: "这个指令需要在会话中使用。" };
        const message = String(rawInput ?? "").trim();
        if (message.toLowerCase() === "off") {
          try { disarmAgent(agent); } catch { /* agent gone */ }
          return { kind: "success", text: "本地语音转写已关闭：本会话再调用 dshasr_transcribe 会被拒绝（工具定义仍留在工具列表里，不改变请求前缀；需要时再发 /dshasr 即可启用）。" };
        }
        const ready = checkReadiness(ta.stateView());
        if (!ready.ok) return { kind: "error", text: ready.text };
        const readiness = ready.text;
        try { armAgent(agent); } catch (err) {
          return { kind: "error", text: "启用失败：" + String(err?.message || err) };
        }
        if (message !== "") {
          const guided = "【/dshasr 已启用：请立即直接调用 dshasr_transcribe 工具处理下面这条请求（path 用其中的文件路径），不要先探查 ffmpeg/ffprobe/whisper/脚本，也不要搜索代码或列目录。】\n" + message;
          agent.steer(createUserMessage({ content: [{ type: "text", text: guided }], source: { kind: "user" } }));
          return { kind: "success", text: "已为当前会话启用本地语音转写，并把你的消息交给模型（已提示模型直接调用 dshasr_transcribe）。" + readiness };
        }
        return { kind: "success", text: "已为当前会话启用本地语音转写（重启后仍保持）。用法：直接告诉模型要转写的本地音频/视频路径，模型会调用 dshasr_transcribe；≤300s 的短音频内联返回文本，超过 300s 会自动静音切块 + 逐块转写，并把 <文件名>.srt/.txt 写到输入同目录后只返回摘要（需要全文/翻译时让模型读取 SRT）。" + readiness + "可在 设置 → DSH ASR 语音识别 切换引擎/下载模型；发 /dshasr off 关闭。" };
      },
    });
  });

  // —— 设置页 API ——
  ctx.inject(["webServer"], (scoped) => {
    const webServer = scoped.webServer ?? scoped.get?.("webServer");
    if (!webServer) return;
    scoped.effect(() => webServer.register({
      kind: "prefix",
      path: API_PATH,
      auth: "required",
      handler: async (req, res, peer) => {
        if (peer?.principal?.kind !== "owner") { sendJson(res, 403, { ok: false, error: "owner only" }); return; }
        if (req.method !== "POST") { sendJson(res, 405, { ok: false, error: "method not allowed" }); return; }
        let body;
        try { body = await readJsonBody(req); } catch (err) { sendJson(res, 400, { ok: false, error: String(err?.message || err) }); return; }
        const action = String(body?.action || "");
        const engine = String(body?.engine || ta.stateView().engine);
        try {
          if (action === "state") { sendJson(res, 200, { ok: true, ...ta.stateView() }); return; }
          if (action === "setEngine") { ta.setEngine(String(body.engine || "")); sendJson(res, 200, { ok: true, ...ta.stateView() }); return; }
          if (action === "setBackend") { ta.setBackend(String(body.backend || "")); sendJson(res, 200, { ok: true, ...ta.stateView() }); return; }
          if (action === "download") { ta.startDownload(engine, String(body.pack || "")); sendJson(res, 200, { ok: true, ...ta.stateView() }); return; }
          if (action === "cancel") { await ta.cancelDownload(engine, String(body.pack || "")); sendJson(res, 200, { ok: true, ...ta.stateView() }); return; }
          if (action === "delete") { await ta.deletePack(engine, String(body.pack || "")); sendJson(res, 200, { ok: true, ...ta.stateView() }); return; }
          if (action === "enable") { ta.setEnabled(engine, String(body.pack || ""), body.enabled === true); sendJson(res, 200, { ok: true, ...ta.stateView() }); return; }
          sendJson(res, 400, { ok: false, error: "unknown action: " + action });
        } catch (err) {
          sendJson(res, 400, { ok: false, error: String(err?.message || err).slice(0, 500) });
        }
      },
    }), "dsh-two-ears: model management api");
  });
}
