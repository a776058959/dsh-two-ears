// 核心逻辑实测（多引擎 dsh-two-ears，隔离数据目录，不碰真实状态）。缺少本地模型/音频夹具时会 skip。
import { existsSync, mkdirSync, copyFileSync, writeFileSync, readFileSync, rmSync, statSync, linkSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { homedir } from "node:os";
import { createTinyAsr } from "../core.js";

// 夹具路径可用环境变量覆盖；缺失时本测试整体 skip（仅做冒烟/回归用，不是安装必需）。
const JOB = process.env.DSHASR_TEST_JOB ?? join(homedir(), ".dshasr-test");
const HK = process.env.DSHASR_TEST_HKOMI ?? join(homedir(), ".hkomi");
const REAL = process.env.DSHASR_TEST_DATA ?? join(homedir(), ".dsh", "tinyasr"); // 含 models/ja.tzf + silero_vad.onnx 的目录
const DATA = join(JOB, "plugin-test-data");
const FF = process.env.TINYASR_FFMPEG ?? "ffmpeg";
const WAV = join(HK, "winB.wav");
const PCM = process.env.DSHASR_TEST_PCM ?? join(JOB, "vad_exp", "win_4830_180s.pcm");
const need = [join(REAL, "models", "ja.tzf"), join(REAL, "models", "silero_vad.onnx"), join(HK, "models", "hkomi-transcribe-nano-ja-Q8_0.gguf"), PCM];
if (need.some((p) => !existsSync(p))) { console.log("fixtures missing; skip（设置 DSHASR_TEST_DATA / DSHASR_TEST_HKOMI / DSHASR_TEST_PCM / DSHASR_TEST_JOB 后可跑）"); process.exit(0); }
if (!existsSync(WAV)) {
  const r = spawnSync(FF, ["-hide_banner","-loglevel","error","-y","-f","s16le","-ar","16000","-ac","1","-i",PCM,"-c:a","pcm_s16le",WAV], { encoding: "utf8", windowsHide: true });
  if (r.status !== 0) { console.log("wav gen failed: " + r.stderr.slice(0,200)); process.exit(1); }
}
rmSync(DATA, { recursive: true, force: true });
mkdirSync(join(DATA, "models"), { recursive: true });
mkdirSync(join(DATA, "hkomi"), { recursive: true });
copyFileSync(join(REAL, "models", "ja.tzf"), join(DATA, "models", "ja.tzf"));
copyFileSync(join(REAL, "models", "silero_vad.onnx"), join(DATA, "models", "silero_vad.onnx"));
try { linkSync(join(HK, "models", "hkomi-transcribe-nano-ja-Q8_0.gguf"), join(DATA, "hkomi", "nano-q8_0.gguf")); }
catch { copyFileSync(join(HK, "models", "hkomi-transcribe-nano-ja-Q8_0.gguf"), join(DATA, "hkomi", "nano-q8_0.gguf")); }
writeFileSync(join(DATA, "state.json"), JSON.stringify({ engine: "hkomi", tinyasr: { enabled: ["ja"] }, hkomi: { active: "nano-q8_0", backend: "vulkan" } }));

const ta = createTinyAsr({ dataDir: DATA });
let failed = 0;
const ok = (cond, name, extra) => { if (cond) console.log("PASS", name); else { failed++; console.log("FAIL", name, extra === undefined ? "" : String(extra).slice(0, 160)); } };

let st = ta.stateView();
ok(st.engine === "hkomi", "state engine hkomi");
ok(Array.isArray(st.engines) && st.engines.length === 2, "state lists 2 engines");
const tiny = st.engines.find((e) => e.id === "tinyasr");
const hk = st.engines.find((e) => e.id === "hkomi");
ok(tiny && tiny.packs.length === 38, "tinyasr has 38 packs");
const ja = tiny.packs.find((p) => p.id === "ja");
ok(ja && ja.installed && ja.enabled, "ja pack installed+enabled");
ok(tiny.cliAvailable === true, "tinyasr cli available");
ok(hk && hk.models.length === 5, "hkomi has 5 models");
const nano = hk.models.find((m) => m.id === "nano-q8_0");
ok(nano && nano.installed && nano.active, "nano-q8_0 installed+active");
ok(hk.runtime.pythonAvailable && hk.runtime.dllAvailable && hk.runtime.cliAvailable, "hkomi runtime ready", JSON.stringify(hk.runtime));
ok(st.ffmpegAvailable === true, "ffmpeg available");

// engine / backend validation
try { ta.setEngine("nope"); ok(false, "bad engine rejected"); } catch (e) { ok(true, "bad engine rejected"); }
ta.setBackend("cpu"); ok(ta.stateView().engines.find((e) => e.id === "hkomi").backend === "cpu", "setBackend cpu");
ta.setBackend("vulkan"); ok(ta.stateView().engines.find((e) => e.id === "hkomi").backend === "vulkan", "setBackend vulkan");
try { ta.setBackend("bogus"); ok(false, "bad backend rejected"); } catch (e) { ok(true, "bad backend rejected"); }

// enable checks
try { ta.setEnabled("hkomi", "pico-q8_0", true); ok(false, "enable uninstalled hkomi rejected"); } catch (e) { ok(String(e.message).includes("先下载"), "enable uninstalled hkomi rejected"); }
try { ta.setEnabled("tinyasr", "zh", true); ok(false, "enable uninstalled tinyasr rejected"); } catch (e) { ok(String(e.message).includes("先下载"), "enable uninstalled tinyasr rejected"); }
ta.setEnabled("hkomi", "nano-q8_0", false);
ok(ta.stateView().engines.find((e) => e.id === "hkomi").models.find((m) => m.id === "nano-q8_0").active === false, "disable hkomi active");
ta.setEnabled("hkomi", "nano-q8_0", true);
ok(ta.stateView().engines.find((e) => e.id === "hkomi").models.find((m) => m.id === "nano-q8_0").active === true, "re-enable hkomi active");
ok(ta.pickLanguagePack(undefined).pack.id === "ja" && ta.pickLanguagePack("ja").lang === "ja", "pickLanguagePack ja");

// transcribe default engine = hkomi on 180s wav
let t0 = Date.now();
let out = await ta.transcribe({ path: WAV }, {});
ok(out.includes("【hKomi 本地转写】") && out.includes("nano-q8_0") && out.includes("Nano Q8_0") && out.includes("词级时间戳"), "hkomi transcribe output", out.slice(0, 80));
ok(out.length > 300, "hkomi transcribe non-trivial length", out.length);
console.log("  hkomi transcribe ms:", Date.now() - t0);

// transcribe tinyasr override on same wav
t0 = Date.now();
out = await ta.transcribe({ path: WAV, engine: "tinyasr" }, {});
ok(out.includes("【TinyASR 本地转写】") && out.includes("语言包 ja") && out.includes("词级时间戳"), "tinyasr transcribe output (engine override)", out.slice(0, 80));
console.log("  tinyasr transcribe ms:", Date.now() - t0);

// switching active engine makes default transcribe follow it
ta.setEngine("tinyasr");
out = await ta.transcribe({ path: WAV }, {});
ok(out.startsWith("【TinyASR 本地转写】"), "default engine follows setEngine(tinyasr)");
ta.setEngine("hkomi");
// disabled hkomi model -> clear error
ta.setEnabled("hkomi", "nano-q8_0", false);
try { await ta.transcribe({ path: WAV }, {}); ok(false, "no active hkomi model should fail"); } catch (e) { ok(String(e.message).includes("还没有启用的模型") || String(e.message).includes("还没有启用"), "no active hkomi model rejected", e.message); }
ta.setEnabled("hkomi", "nano-q8_0", true);

// missing file / bad engine
try { await ta.transcribe({ path: "D:/nope/none.mp4" }, {}); ok(false, "missing file rejected"); } catch (e) { ok(String(e.message).includes("找不到"), "missing file rejected"); }
try { await ta.transcribe({ path: WAV, engine: "whisper" }, {}); ok(false, "bad transcribe engine rejected"); } catch (e) { ok(String(e.message).includes("未知引擎"), "bad transcribe engine rejected"); }

// hkomi download start/cancel quickly (small wait), then verify no .part left
ta.startDownload("hkomi", "nano-q6_k");
await new Promise((r) => setTimeout(r, 900));
const dlState = ta.stateView().engines.find((e) => e.id === "hkomi").models.find((m) => m.id === "nano-q6_k");
ok(dlState.downloading || dlState.error || dlState.installed, "download started or finished/failed", JSON.stringify({ downloading: dlState.downloading, error: dlState.error }));
await ta.cancelDownload("hkomi", "nano-q6_k");
await new Promise((r) => setTimeout(r, 300));
ok(!existsSync(join(DATA, "hkomi", "nano-q6_k.gguf.part")), "cancel removes .part");
// delete uninstalled pack (no-op path) + unknown id error
try { await ta.deletePack("hkomi", "nope"); ok(false, "unknown hkomi delete rejected"); } catch (e) { ok(true, "unknown hkomi delete rejected"); }

// 自动长音频流水线：降低阈值触发静音切块 + 落盘 SRT/TXT
const OUTBASE = join(JOB, "plugin-test-out", "winB_chunked");
const ta2 = createTinyAsr({ dataDir: DATA, maxChunkSec: 45, inlineMaxSec: 20 });
const sum = await ta2.transcribe({ path: WAV, output: OUTBASE }, {});
ok(sum.includes("【自动转写完成 · hKomi】") && sum.includes("自动分块") && /静音中点 [1-9]/.test(sum), "chunked summary (hkomi)", sum.slice(0, 160));
ok(existsSync(OUTBASE + ".srt") && existsSync(OUTBASE + ".txt"), "chunked srt/txt written");
let scues = 0, sbad = 0, sprev = -1, smaxDur = 0, smaxW = 0;
try {
  const srt = readFileSync(OUTBASE + ".srt", "utf8").replace(/^\uFEFF+/u, "");
  const blocks = srt.split(/\r?\n\r?\n/).filter((b) => b.trim() !== "");
  scues = blocks.length;
  for (const b of blocks) {
    const ls = b.split(/\r?\n/); const m = /^(\d\d):(\d\d):(\d\d),(\d\d\d) --> (\d\d):(\d\d):(\d\d),(\d\d\d)$/.exec(ls[1] || "");
    if (!m) { sbad++; continue; }
    const T2 = (h, mi, s2, ms) => (+h) * 3600 + (+mi) * 60 + (+s2) + (+ms) / 1000;
    const a = T2(m[1], m[2], m[3], m[4]), e = T2(m[5], m[6], m[7], m[8]);
    if (!(e > a) || a < sprev - 0.005) sbad++;
    sprev = e; smaxDur = Math.max(smaxDur, e - a);
    for (const line of ls.slice(2)) { let w = 0; for (const ch of line) w += ch.codePointAt(0) >= 0x2E80 ? 2 : 1; smaxW = Math.max(smaxW, w); }
  }
} catch (e) { sbad++; }
ok(scues > 20 && sbad === 0 && smaxDur <= 6.3 && smaxW <= 64, "chunked srt valid (cues=" + scues + ", bad=" + sbad + ", maxDur=" + smaxDur.toFixed(2) + ", maxW=" + smaxW + ")");
console.log(failed === 0 ? "ALL PASS" : ("FAILED " + failed));
process.exit(failed === 0 ? 0 : 1);
