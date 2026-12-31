// dsh-two-ears core (v0.2): 多引擎 ASR = tinyasr（多语言语言包）+ hkomi（日语专用 GGUF / transcribe.cpp）。
// 纯 Node 逻辑，不依赖 @deepseek-ai 包；不启动模型进程直到真正调用 transcribe。
import { spawn, spawnSync } from "node:child_process";
import { createWriteStream, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { promises as fsp } from "node:fs";
import { dirname, join, resolve, isAbsolute, basename } from "node:path";
import { fileURLToPath } from "node:url";
import { homedir, availableParallelism, tmpdir } from "node:os";
import { gunzipSync } from "node:zlib";
import { Readable, Transform } from "node:stream";
import { pipeline } from "node:stream/promises";
import { PACKS, PACK_BY_ID, SHARED, HKOMI_MODELS, HKOMI_BY_ID, ENGINES, HKOMI_BACKENDS, ASMR_REPAIR } from "./catalog.js";

export const ENGINE_IDS = ["tinyasr", "hkomi"];
const HF_BASES = ["https://hf-mirror.com", "https://huggingface.co"];
const TINYASR_REPO_PATH = "/TelegramMessenger/TinyASR/resolve/main/models/";
const CLI_NAME = process.platform === "win32" ? "tinyasr-cli.exe" : "tinyasr-cli";

function defaultState() {
  return { engine: "tinyasr", tinyasr: { enabled: [] }, hkomi: { active: null, backend: "auto" }, asmr: { enabled: false } };
}

export function createTinyAsr(opts = {}) {
  const pkgDir = opts.pkgDir ?? dirname(fileURLToPath(import.meta.url));
  const cliPath = opts.cliPath ?? join(pkgDir, "bin", CLI_NAME);
  const hkomiDir = join(pkgDir, "bin", "hkomi");
  const hkomiCli = join(hkomiDir, "hkomi_cli.py");
  const asrAutoScript = join(hkomiDir, "asr_auto.py");
  const maxChunkSec = opts.maxChunkSec ?? 540;
  const inlineMaxSec = opts.inlineMaxSec ?? 300;
  const hkomiDll = join(hkomiDir, "transcribe.dll");
  const dshHome = process.env.DSH_HOME || join(homedir(), ".dsh");
  const legacyDataDir = join(dshHome, "tinyasr");
  const dataDir = opts.dataDir ?? join(dshHome, "dshasr");
  if (!opts.dataDir && !existsSync(dataDir) && existsSync(legacyDataDir)) {
    try { renameSync(legacyDataDir, dataDir); } catch { /* 迁移失败则继续使用新目录 */ }
  }
  const modelsDir = join(dataDir, "models");
  const hkomiModelsDir = join(dataDir, "hkomi");
  const asmrDir = join(dataDir, "asmr");
  const asmrPylib = join(pkgDir, "bin", "asmr", "pylib");
  const asmrReady = () => existsSync(join(asmrDir, "encoder.onnx")) && existsSync(join(asmrDir, "decoder.onnx")) && existsSync(join(asmrDir, "processor", "tokenizer.json"));
  const stateFile = join(dataDir, "state.json");

  /** @type {Map<string, {ratio:number, error:string|null, phase:string}>} */
  const downloads = new Map();
  /** @type {Map<string, AbortController>} */
  const controllers = new Map();
  let vadPromise = null;
  let ffmpegCache = null;
  let pythonCache = null;

  const tModelFile = (id) => join(modelsDir, id + ".tzf");
  const hModelFile = (id) => join(hkomiModelsDir, id + ".gguf");
  const vadPath = () => join(modelsDir, SHARED.vad.out);
  const dkey = (engine, id) => engine + ":" + id;

  function normalizeState(raw) {
    const s = defaultState();
    if (!raw || typeof raw !== "object") return s;
    if (Array.isArray(raw.enabled)) s.tinyasr.enabled = raw.enabled.filter((x) => typeof x === "string"); // v0.1 迁移
    if (raw.tinyasr && Array.isArray(raw.tinyasr.enabled)) s.tinyasr.enabled = raw.tinyasr.enabled.filter((x) => typeof x === "string");
    if (raw.hkomi && typeof raw.hkomi === "object") {
      if (typeof raw.hkomi.active === "string" && HKOMI_BY_ID.has(raw.hkomi.active)) s.hkomi.active = raw.hkomi.active;
      if (HKOMI_BACKENDS.includes(raw.hkomi.backend)) s.hkomi.backend = raw.hkomi.backend;
    }
    if (raw.asmr && typeof raw.asmr === "object") s.asmr.enabled = raw.asmr.enabled === true;
    if (ENGINE_IDS.includes(raw.engine)) s.engine = raw.engine;
    return s;
  }
  function loadState() {
    try { return normalizeState(JSON.parse(readFileSync(stateFile, "utf8"))); } catch { return defaultState(); }
  }
  function saveState(s) {
    mkdirSync(dataDir, { recursive: true });
    const tmp = stateFile + ".tmp";
    writeFileSync(tmp, JSON.stringify(s, null, 2), "utf8");
    renameSync(tmp, stateFile);
  }

  async function downloadToFile(urls, destPath, onProgress, signal) {
    let lastErr;
    for (const url of urls) {
      try {
        const res = await fetch(url, { signal, redirect: "follow", headers: { "user-agent": "dsh-two-ears/0.5" } });
        if (!res.ok || !res.body) { lastErr = new Error("HTTP " + res.status); continue; }
        const total = Number(res.headers.get("content-length") || 0);
        let got = 0;
        const tmp = destPath + ".part";
        const progress = new Transform({
          transform(chunk, _enc, cb) {
            got += chunk.length;
            if (total > 0) onProgress(Math.min(1, got / total));
            cb(null, chunk);
          },
        });
        await pipeline(Readable.fromWeb(res.body), progress, createWriteStream(tmp));
        renameSync(tmp, destPath);
        return;
      } catch (err) {
        if (signal?.aborted) throw err;
        lastErr = err;
      }
    }
    throw lastErr || new Error("download failed");
  }

  function decompressGz(gzPath, outPath) {
    const raw = gunzipSync(readFileSync(gzPath));
    const tmp = outPath + ".tmp";
    writeFileSync(tmp, raw);
    rmSync(gzPath, { force: true });
    renameSync(tmp, outPath);
  }

  function ensureVad() {
    if (existsSync(vadPath())) return Promise.resolve();
    if (vadPromise) return vadPromise;
    vadPromise = (async () => {
      try {
        mkdirSync(modelsDir, { recursive: true });
        const gzPath = join(modelsDir, SHARED.vad.file);
        const urls = HF_BASES.map((b) => b + TINYASR_REPO_PATH + encodeURIComponent(SHARED.vad.file));
        await downloadToFile(urls, gzPath, () => {}, undefined);
        decompressGz(gzPath, vadPath());
        await fsp.rm(gzPath, { force: true });
      } finally { vadPromise = null; }
    })();
    return vadPromise;
  }

  // ── TinyASR 语言包下载/删除/启用 ──
  function startTinyasrDownload(id) {
    const pack = PACK_BY_ID.get(id);
    if (!pack) throw new Error("未知 TinyASR 语言包: " + id);
    if (existsSync(tModelFile(id))) return;
    const key = dkey("tinyasr", id);
    const cur = downloads.get(key);
    if (cur && !cur.error) return;
    const ac = new AbortController();
    controllers.set(key, ac);
    const st = { ratio: 0, error: null, phase: "download" };
    downloads.set(key, st);
    (async () => {
      try {
        mkdirSync(modelsDir, { recursive: true });
        const gzPath = join(modelsDir, pack.file);
        const urls = HF_BASES.map((b) => b + TINYASR_REPO_PATH + encodeURIComponent(pack.file));
        await downloadToFile(urls, gzPath, (p) => { st.ratio = p; }, ac.signal);
        st.phase = "unzip";
        decompressGz(gzPath, tModelFile(id));
        await fsp.rm(gzPath, { force: true });
        downloads.delete(key); controllers.delete(key);
        ensureVad().catch(() => {});
      } catch (err) {
        if (ac.signal.aborted) { downloads.delete(key); controllers.delete(key); }
        else { st.error = String(err?.message || err).slice(0, 300); }
      }
    })();
  }
  async function deleteTinyasr(id) {
    const pack = PACK_BY_ID.get(id);
    if (!pack) throw new Error("未知 TinyASR 语言包: " + id);
    const key = dkey("tinyasr", id);
    const ac = controllers.get(key);
    if (ac) { ac.abort(); controllers.delete(key); downloads.delete(key); }
    for (const f of [tModelFile(id), join(modelsDir, pack.file), join(modelsDir, pack.file + ".part"), tModelFile(id) + ".tmp"]) {
      await fsp.rm(f, { force: true });
    }
    const state = loadState();
    if (state.tinyasr.enabled.includes(id)) {
      state.tinyasr.enabled = state.tinyasr.enabled.filter((x) => x !== id);
      saveState(state);
    }
  }
  async function cancelTinyasr(id) {
    const pack = PACK_BY_ID.get(id);
    if (!pack) throw new Error("未知 TinyASR 语言包: " + id);
    const key = dkey("tinyasr", id);
    const ac = controllers.get(key);
    if (ac) { ac.abort(); controllers.delete(key); downloads.delete(key); }
    for (const f of [join(modelsDir, pack.file + ".part"), join(modelsDir, pack.file), tModelFile(id) + ".tmp"]) {
      await fsp.rm(f, { force: true }).catch(() => {});
    }
  }
  function setTinyasrEnabled(id, on) {
    const pack = PACK_BY_ID.get(id);
    if (!pack) throw new Error("未知 TinyASR 语言包: " + id);
    const state = loadState();
    const set = new Set(state.tinyasr.enabled);
    if (on) {
      if (!existsSync(tModelFile(id))) throw new Error("请先下载该语言包再勾选启用");
      set.add(id);
    } else set.delete(id);
    state.tinyasr.enabled = [...set];
    saveState(state);
  }

  // ── hKomi 模型下载/删除/启用（单模型启用：active）──
  function startHkomiDownload(id) {
    const m = HKOMI_BY_ID.get(id);
    if (!m) throw new Error("未知 hKomi 模型: " + id);
    if (existsSync(hModelFile(id))) return;
    const key = dkey("hkomi", id);
    const cur = downloads.get(key);
    if (cur && !cur.error) return;
    const ac = new AbortController();
    controllers.set(key, ac);
    const st = { ratio: 0, error: null, phase: "download" };
    downloads.set(key, st);
    (async () => {
      try {
        mkdirSync(hkomiModelsDir, { recursive: true });
        const urls = HF_BASES.map((b) => b + "/" + m.repo + "/resolve/main/" + encodeURIComponent(m.file));
        await downloadToFile(urls, hModelFile(id), (p) => { st.ratio = p; }, ac.signal);
        downloads.delete(key); controllers.delete(key);
      } catch (err) {
        if (ac.signal.aborted) { downloads.delete(key); controllers.delete(key); }
        else { st.error = String(err?.message || err).slice(0, 300); }
      }
    })();
  }
  async function deleteHkomi(id) {
    const m = HKOMI_BY_ID.get(id);
    if (!m) throw new Error("未知 hKomi 模型: " + id);
    const key = dkey("hkomi", id);
    const ac = controllers.get(key);
    if (ac) { ac.abort(); controllers.delete(key); downloads.delete(key); }
    for (const f of [hModelFile(id), hModelFile(id) + ".part"]) await fsp.rm(f, { force: true });
    const state = loadState();
    if (state.hkomi.active === id) { state.hkomi.active = null; saveState(state); }
  }
  async function cancelHkomi(id) {
    const m = HKOMI_BY_ID.get(id);
    if (!m) throw new Error("未知 hKomi 模型: " + id);
    const key = dkey("hkomi", id);
    const ac = controllers.get(key);
    if (ac) { ac.abort(); controllers.delete(key); downloads.delete(key); }
    await fsp.rm(hModelFile(id) + ".part", { force: true }).catch(() => {});
  }
  function setHkomiActive(id, on) {
    const m = HKOMI_BY_ID.get(id);
    if (!m) throw new Error("未知 hKomi 模型: " + id);
    const state = loadState();
    if (on) {
      if (!existsSync(hModelFile(id))) throw new Error("请先下载该模型再勾选启用");
      state.hkomi.active = id;
    } else if (state.hkomi.active === id) {
      state.hkomi.active = null;
    }
    saveState(state);
  }
  // ── ASMR 防复读补写模型（hKomi 引擎页的可选补写包）──
  function startAsmrDownload() {
    if (asmrReady()) return;
    const key = dkey("asmr", "repair");
    const cur = downloads.get(key);
    if (cur && !cur.error) return;
    const ac = new AbortController();
    controllers.set(key, ac);
    const st = { ratio: 0, error: null, phase: "download" };
    downloads.set(key, st);
    (async () => {
      try {
        const total = ASMR_REPAIR.files.reduce((a, f) => a + f[2], 0);
        let acc = 0;
        for (const [src, dst, size] of ASMR_REPAIR.files) {
          const dest = join(asmrDir, dst);
          mkdirSync(dirname(dest), { recursive: true });
          if (existsSync(dest) && (dst.endsWith(".onnx") === false || size < 10)) { acc += size; continue; }
          const urls = HF_BASES.map((b) => b + "/" + ASMR_REPAIR.repo + "/resolve/main/" + src.split("/").map(encodeURIComponent).join("/"));
          await downloadToFile(urls, dest, (p) => { st.ratio = (acc + p * size) / total; }, ac.signal);
          acc += size;
        }
        downloads.delete(key); controllers.delete(key);
      } catch (err) {
        if (ac.signal.aborted) { downloads.delete(key); controllers.delete(key); }
        else { st.error = String(err?.message || err).slice(0, 300); }
      }
    })();
  }
  async function cancelAsmr() {
    const key = dkey("asmr", "repair");
    const ac = controllers.get(key);
    if (ac) { ac.abort(); controllers.delete(key); downloads.delete(key); }
    for (const [, dst] of ASMR_REPAIR.files) await fsp.rm(join(asmrDir, dst) + ".part", { force: true }).catch(() => {});
  }
  async function deleteAsmr() {
    await cancelAsmr();
    rmSync(asmrDir, { recursive: true, force: true });
    const state = loadState();
    if (state.asmr.enabled) { state.asmr.enabled = false; saveState(state); }
  }
  function setAsmrEnabled(on) {
    const state = loadState();
    if (on && !asmrReady()) throw new Error("请先下载 ASMR 补写模型再开启");
    state.asmr.enabled = on;
    saveState(state);
  }
  function setEngine(engine) {
    if (!ENGINE_IDS.includes(engine)) throw new Error("未知引擎: " + engine);
    const state = loadState();
    state.engine = engine;
    saveState(state);
  }
  function setBackend(backend) {
    if (!HKOMI_BACKENDS.includes(backend)) throw new Error("无效的 hKomi backend: " + backend);
    const state = loadState();
    state.hkomi.backend = backend;
    saveState(state);
  }

  function stateView() {
    const state = loadState();
    const enabled = new Set(state.tinyasr.enabled);
    const packs = PACKS.map((p) => {
      const installed = existsSync(tModelFile(p.id));
      const dl = downloads.get(dkey("tinyasr", p.id));
      const downloading = !!dl && !dl.error;
      return {
        id: p.id, zh: p.zh, en: p.en, langs: p.langs, sizeMiB: p.sizeMiB,
        installed, enabled: installed && enabled.has(p.id),
        downloading, progress: downloading ? Math.round((dl.ratio || 0) * 100) : 0,
        phase: downloading ? dl.phase : null,
        error: dl && dl.error ? dl.error : null,
      };
    });
    const models = HKOMI_MODELS.map((m) => {
      const installed = existsSync(hModelFile(m.id));
      const dl = downloads.get(dkey("hkomi", m.id));
      const downloading = !!dl && !dl.error;
      return {
        id: m.id, name: m.name, desc: m.desc, sizeMB: m.sizeMB, file: m.file,
        installed, active: installed && state.hkomi.active === m.id,
        downloading, progress: downloading ? Math.round((dl.ratio || 0) * 100) : 0,
        error: dl && dl.error ? dl.error : null,
      };
    });
    const ff = resolveFfmpeg();
    const py = resolvePython();
    return {
      engine: state.engine,
      engines: [
        { id: "tinyasr", title: ENGINES.tinyasr.title, desc: ENGINES.tinyasr.desc, cliAvailable: existsSync(cliPath), vadInstalled: existsSync(vadPath()), packs },
        { id: "hkomi", title: ENGINES.hkomi.title, desc: ENGINES.hkomi.desc, models, backend: state.hkomi.backend, asmr: (() => { const dl = downloads.get(dkey("asmr", "repair")); const ins = asmrReady(); return { id: ASMR_REPAIR.id, name: ASMR_REPAIR.name, desc: ASMR_REPAIR.desc, sizeMB: ASMR_REPAIR.sizeMB, installed: ins, enabled: ins && state.asmr.enabled, downloading: !!dl && !dl.error, progress: dl && !dl.error ? Math.round((dl.ratio || 0) * 100) : 0, error: dl && dl.error ? dl.error : null, runtimeAvailable: existsSync(join(asmrPylib, "onnxruntime")) }; })(), runtime: { pythonAvailable: py.available, pythonPath: py.path, dllAvailable: existsSync(hkomiDll), cliAvailable: existsSync(hkomiCli) } },
      ],
      ffmpegAvailable: ff.available, ffmpegPath: ff.path, dataDir, modelsDir, hkomiModelsDir,
    };
  }

  function pickLanguagePack(language) {
    const state = loadState();
    const enabledPacks = PACKS.filter((p) => state.tinyasr.enabled.includes(p.id) && existsSync(tModelFile(p.id)));
    if (enabledPacks.length === 0) {
      throw new Error("当前没有已启用的 TinyASR 语言包：请让用户打开 设置 → DSH ASR 语音识别 → TinyASR，下载并勾选至少一个语言包。");
    }
    const norm = (s) => s.toLowerCase().replace(/_/g, "-");
    const raw = typeof language === "string" ? language.trim() : "";
    if (raw !== "") {
      const l = norm(raw);
      let hit = enabledPacks.find((p) => norm(p.id) === l || p.langs.some((x) => norm(x) === l));
      let lang = null;
      if (hit) lang = hit.langs.find((x) => norm(x) === l) || hit.defaultLang;
      else {
        hit = enabledPacks.find((p) => p.langs.some((x) => norm(x).split("-")[0] === l.split("-")[0]));
        if (hit) lang = hit.langs.find((x) => norm(x).split("-")[0] === l.split("-")[0]) || hit.defaultLang;
      }
      if (!hit) {
        const other = PACKS.filter((p) => !enabledPacks.includes(p) && (norm(p.id) === l || p.langs.some((x) => norm(x) === l))).map((p) => p.id);
        if (other.length) throw new Error("语言包 " + other.join(", ") + " 未安装或未启用；当前已启用的语言包: " + enabledPacks.map((p) => p.id).join(", "));
        throw new Error("已启用的语言包里没有语言 \"" + raw + "\"。当前可用: " + enabledPacks.map((p) => p.langs.join("/")).join(", "));
      }
      return { pack: hit, lang };
    }
    if (enabledPacks.length === 1) return { pack: enabledPacks[0], lang: enabledPacks[0].defaultLang };
    throw new Error("已启用多个语言包（" + enabledPacks.map((p) => p.id).join(", ") + "），请用 language 参数指定要识别的语言，例如 \"" + enabledPacks[0].langs[0] + "\" 或 \"" + (enabledPacks[1]?.langs[0] ?? enabledPacks[0].defaultLang) + "\"。");
  }

  function resolveFfmpeg() {
    if (ffmpegCache) return ffmpegCache;
    if (process.env.TINYASR_FFMPEG && existsSync(process.env.TINYASR_FFMPEG)) {
      return (ffmpegCache = { path: process.env.TINYASR_FFMPEG, available: true });
    }
    if (process.platform === "win32") {
      const local = process.env.LOCALAPPDATA || "";
      const p = local && join(local, "Microsoft", "WinGet", "Links", "ffmpeg.exe");
      if (p && existsSync(p)) return (ffmpegCache = { path: p, available: true });
    }
    const probe = spawnSync("ffmpeg", ["-version"], { windowsHide: true, timeout: 4000, stdio: "ignore" });
    const ok = !!(probe && probe.status === 0);
    return (ffmpegCache = { path: "ffmpeg", available: ok });
  }
  function findFfmpeg() { return resolveFfmpeg().path; }

  function resolvePython() {
    if (pythonCache) return pythonCache;
    const cands = [];
    if (process.env.TINYASR_PYTHON) cands.push(process.env.TINYASR_PYTHON);
    if (process.env.DSH_PYTHON) cands.push(process.env.DSH_PYTHON);
    const dsh = process.env.DSH_HOME || join(homedir(), ".dsh");
    try {
      const rt = join(dsh, "dsh-runtimes");
      for (const name of readdirSync(rt)) {
        for (const rel of [["dependencies", "python", "python.exe"], ["dependencies", "python", "Scripts", "python.exe"]]) {
          const p = join(rt, name, ...rel);
          if (existsSync(p)) cands.push(p);
        }
      }
    } catch { /* ignore */ }
    cands.push(join(dsh, "dsh-runtimes", "dsh-primary-runtime", "dependencies", "python", "python.exe"));
    // 兜底：即使 DSH_HOME 被改到别处，也找用户目录下的 DSH runtime
    const homeDsh = join(homedir(), ".dsh");
    if (homeDsh !== dsh) {
      try {
        const rt = join(homeDsh, "dsh-runtimes");
        for (const name of readdirSync(rt)) {
          const p = join(rt, name, "dependencies", "python", "python.exe");
          if (existsSync(p)) cands.push(p);
        }
      } catch { /* ignore */ }
    }
    for (const c of cands) { try { if (c && existsSync(c)) return (pythonCache = { path: c, available: true }); } catch { /* ignore */ } }
    const probe = spawnSync("python", ["--version"], { windowsHide: true, timeout: 4000, stdio: "ignore" });
    if (probe && probe.status === 0) return (pythonCache = { path: "python", available: true });
    return (pythonCache = { path: "python", available: false });
  }

  function runProcess(cmd, args, signal, extraEnv) {
    return new Promise((res, rej) => {
      let child;
      try {
        child = spawn(cmd, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], env: extraEnv ? { ...process.env, ...extraEnv } : undefined });
      } catch (err) { rej(err); return; }
      let stdout = "", stderr = "", done = false;
      const onAbort = () => { try { child.kill(); } catch { /* ignore */ } };
      if (signal) { if (signal.aborted) onAbort(); else signal.addEventListener("abort", onAbort, { once: true }); }
      child.stdout.on("data", (c) => { if (stdout.length < 8_000_000) stdout += c; });
      child.stderr.on("data", (c) => { if (stderr.length < 32000) stderr += c; });
      child.on("error", (err) => { if (done) return; done = true; signal?.removeEventListener?.("abort", onAbort); rej(err); });
      child.on("close", (code) => { if (done) return; done = true; signal?.removeEventListener?.("abort", onAbort); res({ code, stdout, stderr }); });
    });
  }

  function resolveInputPath(rawPath, exec) {
    let inputPath = rawPath;
    if (/^file:\/\//i.test(inputPath)) { try { inputPath = fileURLToPath(inputPath); } catch { /* keep */ } }
    if (!isAbsolute(inputPath)) {
      const candidates = [];
      if (typeof exec?.agent?.cwd === "string" && exec.agent.cwd) candidates.push(resolve(exec.agent.cwd, inputPath));
      candidates.push(resolve(process.cwd(), inputPath));
      inputPath = candidates.find((c) => existsSync(c)) || candidates[0];
    }
    return inputPath;
  }

  async function decodeAudio(inputPath, outputArgs, pcmPath, signal) {
    let ff;
    try {
      ff = await runProcess(findFfmpeg(), ["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", inputPath, "-vn", "-sn", "-dn", "-map", "0:a:0", "-ac", "1", "-ar", "16000", ...outputArgs, pcmPath], signal);
    } catch (err) {
      if (err && err.code === "ENOENT") throw new Error("未找到 ffmpeg：请安装 ffmpeg（PATH 或 WinGet）或设置环境变量 TINYASR_FFMPEG。");
      throw err;
    }
    if (ff.code !== 0) {
      const detail = (ff.stderr || "").trim().slice(-600);
      throw new Error("音频抽取/转码失败（ffmpeg 退出码 " + ff.code + "）：" + (detail || "该文件可能没有音轨或格式不受支持"));
    }
  }

  function findFfprobe() {
    const ff = findFfmpeg();
    if (ff && ff !== "ffmpeg") {
      const cand = join(dirname(ff), process.platform === "win32" ? "ffprobe.exe" : "ffprobe");
      if (existsSync(cand)) return cand;
    }
    return "ffprobe";
  }

  function fmtClock(sec) {
    const t = Math.max(0, Math.round(Number(sec) || 0));
    const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
    return (h > 0 ? h + ":" + String(m).padStart(2, "0") : String(m)) + ":" + String(s).padStart(2, "0");
  }
  function tsWord(ms) {
    const s = ms / 1000; const m = Math.floor(s / 60); const sec = s - m * 60;
    return String(m).padStart(2, "0") + ":" + sec.toFixed(2).padStart(5, "0");
  }

  function formatInlineResult(parsed, engine, info) {
    const words = Array.isArray(parsed.wordList) ? parsed.wordList : [];
    const dur = Number(parsed.duration || 0);
    const lines = [];
    if (engine === "hkomi") {
      lines.push("【hKomi 本地转写】模型 " + info.modelLabel + " · 语言 " + info.lang + " · 后端 " + info.backendLabel + " · 音频时长 " + dur.toFixed(2) + " 秒 · " + words.length + " 词");
    } else {
      lines.push("【TinyASR 本地转写】语言 " + info.lang + " · 语言包 " + info.pack.id + " · 音频时长 " + dur.toFixed(2) + " 秒 · " + words.length + " 词");
    }
    if (parsed.text && String(parsed.text).trim() !== "") lines.push(String(parsed.text));
    else lines.push("（没有识别到语音内容）");
    const limit = engine === "hkomi" ? 400 : 300;
    if (words.length > 0 && words.length <= limit) {
      lines.push("");
      lines.push("词级时间戳：");
      lines.push(words.map((w) => "[" + tsWord(w.t0_ms) + "-" + tsWord(w.t1_ms) + "] " + w.text).join(" "));
    } else if (words.length > limit) {
      lines.push("");
      lines.push("（共 " + words.length + " 词，词级时间戳已省略）");
    }
    return lines.join("\n");
  }

  function formatLongSummary(parsed, engine, info) {
    const lines = [];
    if (engine === "hkomi") lines.push("【自动转写完成 · hKomi】模型 " + info.modelLabel + " · 语言 " + info.lang + " · 后端 " + info.backendLabel);
    else lines.push("【自动转写完成 · TinyASR】语言 " + info.lang + " · 语言包 " + info.pack.id);
    const statuses = Array.isArray(parsed.cutStatus) ? parsed.cutStatus : [];
    const silentCuts = statuses.filter((s) => s === "silence").length;
    const shortened = statuses.filter((s) => s === "silence_shortened").length;
    const hard = statuses.filter((s) => s === "fallback_hard").length;
    const chunkText = parsed.mode === "chunked"
      ? "自动分块 " + parsed.chunks + " 段（" + (parsed.cuts || []).length + " 个切点：静音中点 " + silentCuts + "，回退静音缩短 " + shortened + "，硬切 " + hard + "）"
      : "单段直转（时长在模型可承受范围内，未切分）";
    lines.push("音频时长 " + fmtClock(parsed.duration) + "（" + Number(parsed.duration).toFixed(1) + " 秒） · " + chunkText + " · " + parsed.cues + " 条字幕 / " + parsed.chars + " 字");
    if (parsed.partialChunks || parsed.droppedSegments) {
      lines.push("异常处理：截断块 " + parsed.partialChunks + " 个，丢弃异常段 " + parsed.droppedSegments + " 个（无词对齐或字符密度 >12 字/秒）");
    }
    if (parsed.retriedHoles) {
      lines.push("缺口补转：截断缺口按静音切点再切小段重转 " + parsed.retriedHoles + " 处，找回 " + (parsed.recoveredWords || 0) + " 词（按绝对偏移回填，不改动原有字幕时间轴）");
    }
    if (parsed.asmrFull) {
      lines.push("ASMR 全文转写 + hKomi 时间轴：共 " + (parsed.asmrFull.cues || 0) + " 句，其中 " + (parsed.asmrFull.anchored || 0) + " 句锚定到 hKomi 词级时间，其余按相邻锚点/粗时间插值");
    }
    lines.push("已写入文件：");
    lines.push("  SRT: " + parsed.srt);
    lines.push("  TXT: " + parsed.txt);
    lines.push("（长音频全文未内联返回；需要翻译、校对或重新分段时可直接读取该 SRT/TXT。总耗时 " + (parsed.elapsedMs / 1000).toFixed(1) + " 秒）");
    return lines.join("\n");
  }

  // 自动转写：探时长 -> (需要时) 静音切块 -> 逐块识别 -> 时间轴对齐合并 -> 整齐 SRT/TXT / 短音频内联文本。
  async function transcribe(args, exec) {
    const rawPath = typeof args?.path === "string" ? args.path.trim() : "";
    if (rawPath === "") throw new Error("缺少参数 path（本地音频或视频文件的路径）。");
    const inputPath = resolveInputPath(rawPath, exec);
    if (!existsSync(inputPath)) throw new Error("找不到音频/视频文件：" + rawPath + "（解析为 " + inputPath + "）");
    const state = loadState();
    const reqEngine = typeof args?.engine === "string" ? args.engine.trim().toLowerCase() : "";
    let engine = state.engine;
    if (reqEngine !== "") {
      if (!ENGINE_IDS.includes(reqEngine)) throw new Error("未知引擎 \"" + reqEngine + "\"，可选 tinyasr / hkomi。");
      engine = reqEngine;
    }
    if (!existsSync(asrAutoScript)) throw new Error("插件缺少自动转写流水线脚本：" + asrAutoScript);
    const py = resolvePython();
    if (!py.available) throw new Error("未找到 Python 解释器（自动转写流水线需要 DSH 自带 Python 或 PATH 里的 python）。");
    const ffmpeg = findFfmpeg();
    const ffprobe = findFfprobe();
    const threads = Math.max(1, Math.min(8, availableParallelism?.() || 4));
    const signal = exec?.signal;

    let lang = "ja";
    let engineArgs;
    let info;
    if (engine === "hkomi") {
      if (!existsSync(hkomiDll)) throw new Error("插件自带的 hKomi 运行时缺失（bin/hkomi/transcribe.dll）。");
      const activeId = state.hkomi.active;
      if (!activeId || !HKOMI_BY_ID.has(activeId) || !existsSync(hModelFile(activeId))) {
        throw new Error("hKomi 还没有启用的模型：请让用户打开 设置 → DSH ASR 语音识别 → hKomi，下载并勾选启用一个模型（推荐 Nano Q8_0）。");
      }
      const model = HKOMI_BY_ID.get(activeId);
      if (typeof args?.language === "string" && args.language.trim() !== "") lang = args.language.trim();
      engineArgs = ["--engine", "hkomi", "--model", hModelFile(activeId), "--backend", state.hkomi.backend];
      if (state.asmr && state.asmr.enabled && asmrReady()) { engineArgs.push("--asmr-repair", "--asmr-dir", asmrDir, "--asmr-pylib", asmrPylib); }
      info = { modelLabel: model.name + "（" + activeId + "）", backendLabel: state.hkomi.backend, lang, asmr: !!(state.asmr && state.asmr.enabled && asmrReady()) };
    } else {
      if (!existsSync(cliPath)) throw new Error("插件自带的 tinyasr-cli 可执行文件缺失：" + cliPath);
      const picked = pickLanguagePack(args?.language);
      lang = picked.lang;
      await ensureVad();
      engineArgs = ["--engine", "tinyasr", "--model", tModelFile(picked.pack.id), "--vad", vadPath(), "--cli", cliPath];
      info = { pack: picked.pack, lang };
    }

    // 先探时长：≤ inlineMaxSec 内联返回；更长则自动落盘 SRT/TXT（是否切块、切点在哪由流水线决定）
    let duration = NaN;
    try {
      const pr = await runProcess(ffprobe, ["-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", inputPath], signal);
      const v = parseFloat((pr.stdout || "").trim().split(/\r?\n/).filter(Boolean).pop() || "");
      if (Number.isFinite(v) && v > 0) duration = v;
    } catch { /* 交由流水线报错 */ }
    const longMode = !(Number.isFinite(duration) && duration <= inlineMaxSec);

    let srtPath = "", txtPath = "";
    if (longMode) {
      const baseArg = typeof args?.output === "string" && args.output.trim() !== "" ? resolveInputPath(args.output.trim(), exec) : "";
      if (baseArg) {
        const base = baseArg.replace(/\.(srt|txt)$/i, "");
        srtPath = base + ".srt"; txtPath = base + ".txt";
      } else {
        const d = dirname(inputPath); const bn = basename(inputPath); const dot = bn.lastIndexOf(".");
        const stem = dot > 0 ? bn.slice(0, dot) : bn;
        srtPath = join(d, stem + ".srt"); txtPath = join(d, stem + ".txt");
      }
      if (resolve(srtPath) === resolve(inputPath) || resolve(txtPath) === resolve(inputPath)) throw new Error("输出路径不能与输入文件相同。");
    }

    const autoArgs = [asrAutoScript, "--input", inputPath, "--lang", lang, "--threads", String(threads), "--max-chunk", String(maxChunkSec), "--ffmpeg", ffmpeg, "--ffprobe", ffprobe, ...engineArgs];
    if (longMode) autoArgs.push("--srt", srtPath, "--txt", txtPath);
    const r = await runProcess(py.path, autoArgs, signal);
    const lines = (r.stdout || "").trim().split(/\r?\n/).filter(Boolean);
    let parsed = null;
    try { parsed = JSON.parse(lines[lines.length - 1] || ""); } catch { /* fallthrough */ }
    if (!parsed) throw new Error("自动转写流水线输出无法解析（退出码 " + r.code + "）：" + (((r.stderr || "") + (r.stdout || "")).trim().slice(-700) || "无输出"));
    if (!parsed.ok) throw new Error("自动转写失败：" + (parsed.error || "未知错误"));
    if (!longMode) return formatInlineResult(parsed, engine, info);
    return formatLongSummary(parsed, engine, info);
  }

  // ── 统一 API（engine 参数：tinyasr | hkomi）──
  function startDownload(engine, id) {
    if (engine === "tinyasr") return startTinyasrDownload(id);
    if (engine === "hkomi") return startHkomiDownload(id);
    if (engine === "asmr") return startAsmrDownload();
    throw new Error("未知引擎: " + engine);
  }
  async function cancelDownload(engine, id) {
    if (engine === "tinyasr") return await cancelTinyasr(id);
    if (engine === "hkomi") return await cancelHkomi(id);
    if (engine === "asmr") return await cancelAsmr();
    throw new Error("未知引擎: " + engine);
  }
  async function deletePack(engine, id) {
    if (engine === "tinyasr") return await deleteTinyasr(id);
    if (engine === "hkomi") return await deleteHkomi(id);
    if (engine === "asmr") return await deleteAsmr();
    throw new Error("未知引擎: " + engine);
  }
  function setEnabled(engine, id, on) {
    if (engine === "tinyasr") return setTinyasrEnabled(id, on);
    if (engine === "hkomi") return setHkomiActive(id, on);
    if (engine === "asmr") return setAsmrEnabled(on);
    throw new Error("未知引擎: " + engine);
  }

  return { stateView, startDownload, cancelDownload, deletePack, setEnabled, setEngine, setBackend, transcribe, ensureVad, pickLanguagePack, resolvePython, cliPath, dataDir, modelsDir, hkomiModelsDir, asmrDir, asmrReady };
}
