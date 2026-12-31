# hKomi Transcribe JSON CLI: raw 16 kHz mono float32 PCM file -> JSON on stdout.
# Uses the official pure-Python transcribe_cpp bindings + prebuilt transcribe.dll (CPU/Vulkan).
import sys, os, json, ctypes, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pylib"))
if not os.environ.get("TRANSCRIBE_LIBRARY"):
    os.environ["TRANSCRIBE_LIBRARY"] = os.path.join(HERE, "transcribe.dll")

def fail(msg, code=1):
    sys.stdout.buffer.write((json.dumps({"ok": False, "error": str(msg)[:600]}, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()
    sys.exit(code)

def main():
    args = sys.argv[1:]
    def opt(name, default=None):
        if name in args:
            try:
                return args[args.index(name) + 1]
            except IndexError:
                return default
        return default
    model = opt("--model"); pcm_path = opt("--pcm")
    backend = opt("--backend", "auto") or "auto"
    language = opt("--language", "ja") or "ja"
    try:
        threads = int(opt("--threads", "8") or 8)
    except ValueError:
        threads = 8
    if not model or not pcm_path:
        fail("missing --model or --pcm")
    if not os.path.isfile(model):
        fail("model file not found: " + model)
    if not os.path.isfile(pcm_path):
        fail("pcm file not found: " + pcm_path)
    try:
        import transcribe_cpp
    except Exception as e:
        fail("transcribe_cpp import failed: %s: %s" % (type(e).__name__, e))
    try:
        with open(pcm_path, "rb") as f:
            raw = f.read()
        n4 = len(raw) - (len(raw) % 4)
        pcm = (ctypes.c_float * (n4 // 4)).from_buffer_copy(raw[:n4])
    except Exception as e:
        fail("read pcm: %s: %s" % (type(e).__name__, e))
    dur = len(pcm) / 16000.0
    t0 = time.time()
    try:
        with transcribe_cpp.Model(model, backend=backend) as m:
            with m.session(n_threads=threads) as s:
                partial = False
                try:
                    res = s.run(pcm, language=language, timestamps="word")
                except transcribe_cpp.OutputTruncated as te:
                    res = te.partial_result
                    if res is None:
                        raise
                    partial = True
    except Exception as e:
        fail("%s: %s" % (type(e).__name__, e))
    words_all = [{"text": w.text, "t0_ms": int(w.t0_ms), "t1_ms": int(w.t1_ms), "seg": int(w.seg_index)} for w in res.words]
    segments = list(res.segments)
    dropped = 0
    if partial:
        # 截断（通常是在噪声段复读到 512-token 上限）：只保留有词对齐且字符密度正常的段
        by_seg = {}
        for w in words_all:
            by_seg.setdefault(w["seg"], []).append(w)
        kept_segs = []; words_out = []
        for si, sg in enumerate(segments):
            sw = by_seg.get(si, [])
            dur_s = max(0.001, (sg.t1_ms - sg.t0_ms) / 1000.0)
            chars = len("".join(ch for ch in sg.text if not ch.isspace()))
            if not sw or (chars / dur_s) > 12.0:
                dropped += 1; continue
            kept_segs.append({"t0_ms": int(sg.t0_ms), "t1_ms": int(sg.t1_ms), "text": sg.text})
            words_out.extend({"text": w["text"], "t0_ms": w["t0_ms"], "t1_ms": w["t1_ms"]} for w in sw)
        text = "".join(s["text"] for s in kept_segs).strip()
    else:
        kept_segs = [{"t0_ms": int(sg.t0_ms), "t1_ms": int(sg.t1_ms), "text": sg.text} for sg in segments]
        words_out = [{"text": w["text"], "t0_ms": w["t0_ms"], "t1_ms": w["t1_ms"]} for w in words_all]
        text = (res.text or "").strip()
    out = {"ok": True, "backend": backend, "language": language, "duration": round(dur, 3),
           "partial": partial, "dropped_segments": dropped, "elapsed_ms": int((time.time() - t0) * 1000),
           "text": text, "words": words_out, "segments": kept_segs}
    sys.stdout.buffer.write((json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8")); sys.stdout.buffer.flush()

if __name__ == "__main__":
    main()
