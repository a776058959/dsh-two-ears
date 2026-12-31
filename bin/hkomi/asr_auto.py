#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Auto ASR pipeline (engine: hkomi | tinyasr): silence-aware chunking -> per-chunk ASR -> time-aligned SRT/TXT.
# 固定流程：ffprobe 时长 -> 若超过 max-chunk 则分析能量找静音切点 -> 逐块转写 -> 时间轴加偏移 -> 句子切分/宽度/时长约束 -> SRT/TXT。
import sys, os, json, time, math, argparse, ctypes, subprocess, tempfile, difflib, re, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pylib"))
if "TRANSCRIBE_LIBRARY" not in os.environ:
    os.environ["TRANSCRIBE_LIBRARY"] = os.path.join(HERE, "transcribe.dll")

import numpy as np

SR = 16000
FRAME = 1600  # 100 ms
SIL_MIN = 0.30  # minimal silence gap duration (s)
CUE_MAX_W = 64
LINE_MAX_W = 32
CUE_MAX_DUR = 6.0
CUE_MIN_DUR = 0.7

def is_full(ch):
    c = ord(ch)
    return c >= 0x2E80 or (0xFF00 <= c <= 0xFF60) or (0xFFE0 <= c <= 0xFFE6)

def w_of(s):
    return sum(2 if is_full(c) else 1 for c in s)

def trim_text(s):
    return re.sub(r"\s+", " ", s).strip()

def normalize(t):
    t = re.sub(r"\s+", " ", str(t)).strip()
    t = t.replace("。.", "。").replace("！.", "！").replace("？.", "？")
    t = t.replace("。 .", "。").replace("！ .", "！").replace("？ .", "？")
    t = re.sub(r"([ぁ-んァ-ヶ一-龯])\.(?=\s|$)", r"\1。", t)
    return t.strip()

def char_map(text, words):
    W = "".join(w["text"] for w in words)
    sm = difflib.SequenceMatcher(None, text, W, autojunk=False)
    m = [-1] * len(text)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            m[a + k] = b + k
    idx_of = []
    for wi, w in enumerate(words):
        idx_of += [wi] * len(w["text"])
    return [idx_of[j] if 0 <= j < len(idx_of) else -1 for j in m]

def span_time(a, b, cmap, words):
    i = a
    while i < b and cmap[i] < 0:
        i += 1
    if i >= b:
        return None
    t0 = words[cmap[i]]["t0_ms"]
    j = b - 1
    while j >= a and cmap[j] < 0:
        j -= 1
    t1 = words[cmap[j]]["t1_ms"] if j >= a else t0 + 50
    if t1 <= t0:
        t1 = t0 + 60
    return t0, t1

def split_span(text, a, b, n):
    s = text[a:b]
    L = len(s)
    if n <= 1 or L <= 1:
        return [(a, b)]
    n = min(n, L)
    out = []
    cur = 0
    for k in range(1, n):
        if cur >= L - 1:
            break
        target = w_of(s[cur:]) / max(1, n - k + 1)
        w = 0
        cut = cur + 1
        for i in range(cur, L):
            w += 2 if is_full(s[i]) else 1
            if w >= target and i > cur:
                cut = i + 1
                break
        cut = min(max(cut, cur + 1), L - 1)
        best = cut
        for d in range(0, 4):
            for j in (cut - d, cut + d):
                if cur < j < L and s[j - 1] in "、，,。．.・ 」）":
                    best = j
                    break
            if best != cut:
                break
        best = min(max(best, cur + 1), L - 1)
        out.append((a + cur, a + best))
        cur = best
    if cur < L:
        out.append((a + cur, b))
    return out

def build_cues_hkomi_text(text, words):
    # text: segment text (punctuated); words: [{'text','t0_ms','t1_ms'}]
    text = "".join(ch for ch in text if not ch.isspace())
    if not text or not words:
        return []
    cmap = char_map(text, words)
    spans = []
    start = 0
    for i, ch in enumerate(text):
        if ch in "。！？!?":
            spans.append((start, i + 1))
            start = i + 1
    if start < len(text):
        spans.append((start, len(text)))
    parts = []
    for a, b in spans:
        if text[a:b].strip() == "":
            continue
        t = span_time(a, b, cmap, words)
        if t is None:
            continue
        dur = (t[1] - t[0]) / 1000.0
        w = w_of(text[a:b])
        n = max(1, math.ceil(w / CUE_MAX_W), math.ceil(dur / CUE_MAX_DUR))
        if n == 1:
            parts.append([a, b, t[0], t[1]])
        else:
            for k, (pa, pb) in enumerate(split_span(text, a, b, n)):
                st = span_time(pa, pb, cmap, words)
                if st is None:
                    st = (t[0] + (t[1] - t[0]) * k / n, t[0] + (t[1] - t[0]) * (k + 1) / n)
                parts.append([pa, pb, st[0], st[1]])
    cues = []
    cur = None
    for a, b, t0, t1 in parts:
        if cur is not None and w_of(text[cur[0]:cur[1]] + text[a:b]) <= CUE_MAX_W and (t1 - cur[2]) <= CUE_MAX_DUR * 1000 and (t0 - cur[3]) <= 600:
            cur[1] = b
            cur[3] = max(cur[3], t1)
        else:
            if cur is not None:
                cues.append(cur)
            cur = [a, b, t0, t1]
    if cur is not None:
        cues.append(cur)
    return [{"t0_ms": float(c[2]), "t1_ms": float(c[3]), "text": text[c[0]:c[1]]} for c in cues]

def build_cues_tinyasr(raw_words):
    # raw_words: [{'text','start','end'}] seconds (absolute)
    parts = []
    for w in raw_words:
        text = normalize(w.get("text", ""))
        if text == "":
            continue
        dur = max(0.05, float(w["end"]) - float(w["start"]))
        sents = [trim_text(s) for s in re.split(r"(?<=[。！？!?])", text) if trim_text(s)]
        if not sents:
            continue
        ws = [max(1, w_of(s)) for s in sents]
        tot = sum(ws)
        acc = 0.0
        for s, sw in zip(sents, ws):
            s0 = w["start"] + dur * acc / tot
            acc += sw
            s1 = w["start"] + dur * acc / tot
            sdur = max(0.05, s1 - s0)
            n = max(1, math.ceil(w_of(s) / CUE_MAX_W), math.ceil(sdur / CUE_MAX_DUR))
            if n == 1:
                parts.append((s0 * 1000.0, s1 * 1000.0, s))
            else:
                subs = split_span(s, 0, len(s), n)
                sws = [max(1, w_of(s[a:b])) for a, b in subs]
                stot = sum(sws)
                a2 = 0.0
                for (a, b), wgt in zip(subs, sws):
                    p0 = s0 + (s1 - s0) * a2 / stot
                    a2 += wgt
                    p1 = s0 + (s1 - s0) * a2 / stot
                    if s[a:b].strip():
                        parts.append((p0 * 1000.0, p1 * 1000.0, s[a:b].strip()))
    # greedy merge into cues (short parts, small gap, same limits)
    cues = []
    cur = None
    for t0, t1, t in parts:
        if cur is not None and w_of(cur["text"] + t) <= CUE_MAX_W and (t1 - cur["t0_ms"]) <= CUE_MAX_DUR * 1000 and (t0 - cur["t1_ms"]) <= 600:
            cur["text"] += t
            cur["t1_ms"] = max(cur["t1_ms"], t1)
        else:
            if cur is not None:
                cues.append(cur)
            cur = {"t0_ms": float(t0), "t1_ms": float(t1), "text": t}
    if cur is not None:
        cues.append(cur)
    return cues

def wrap_cue(text):
    text = text.strip()
    if w_of(text) <= LINE_MAX_W:
        return [text]
    chars = list(text)
    pref = [0]
    for ch in chars:
        pref.append(pref[-1] + (2 if is_full(ch) else 1))
    total = pref[-1]
    cand = [c for c in range(1, len(chars)) if pref[c] <= LINE_MAX_W and total - pref[c] <= LINE_MAX_W]
    if not cand:
        c = 1
        for i in range(1, len(chars)):
            if pref[i] <= LINE_MAX_W:
                c = i
            else:
                break
        return [chars_first(chars, 0, c), chars_first(chars, c, len(chars))]
    best = -1
    for c in cand:
        if chars[c - 1] in "、，,。．.！？!?）」』":
            best = c
            break
    if best < 0:
        best = min(cand, key=lambda c: abs(pref[c] - total / 2.0))
    return [chars_first(chars, 0, best), chars_first(chars, best, len(chars))]

def chars_first(chars, a, b):
    return "".join(chars[a:b]).strip()

def ts_srt(ms):
    ms = max(0, int(round(ms)))
    h = ms // 3600000
    m = ms % 3600000 // 60000
    s = ms % 60000 // 1000
    mm = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{mm:03d}"

def finalize_cues(cues):
    cues = [c for c in cues if c["text"].strip() != ""]
    cues.sort(key=lambda c: c["t0_ms"])
    fixed = []
    for c in cues:
        dur = (c["t1_ms"] - c["t0_ms"]) / 1000.0
        n = max(1, math.ceil(w_of(c["text"]) / CUE_MAX_W), math.ceil(dur / CUE_MAX_DUR))
        if n <= 1:
            fixed.append(c)
            continue
        subs = split_span(c["text"], 0, len(c["text"]), n)
        sw = [max(1, w_of(c["text"][a:b])) for a, b in subs]
        tot = sum(sw)
        acc = 0.0
        D = c["t1_ms"] - c["t0_ms"]
        for (a, b), wgt in zip(subs, sw):
            t0 = c["t0_ms"] + D * acc / tot
            acc += wgt
            t1 = c["t0_ms"] + D * acc / tot
            fixed.append({"t0_ms": t0, "t1_ms": t1, "text": c["text"][a:b]})
    for c in fixed:
        if (c["t1_ms"] - c["t0_ms"]) / 1000.0 > CUE_MAX_DUR and len(c["text"]) <= 8:
            c["t1_ms"] = c["t0_ms"] + max(1.0, min(3.0, len(c["text"]) * 0.5)) * 1000.0
    prev = -1.0
    for c in fixed:
        if c["t0_ms"] < prev + 5:
            c["t0_ms"] = prev + 5
        if c["t1_ms"] <= c["t0_ms"]:
            c["t1_ms"] = c["t0_ms"] + 100
        prev = c["t1_ms"]
    return fixed

def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)

def ffprobe_duration(ffprobe, input_path):
    r = run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", input_path])
    try:
        return float(r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
    except Exception:
        raise RuntimeError("ffprobe failed: " + r.stderr.decode("utf-8", "replace")[-300:])

def decode_chunk(ffmpeg, input_path, a, dur, fmt, out_path):
    r = run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", f"{a:.3f}", "-t", f"{dur:.3f}", "-i", input_path, "-vn", "-sn", "-dn", "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", fmt, out_path])
    if r.returncode != 0:
        raise RuntimeError("ffmpeg decode failed: " + r.stderr.decode("utf-8", "replace")[-300:])

def analyze_energy(ffmpeg, input_path):
    p = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", input_path, "-vn", "-sn", "-dn", "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    dbs = []
    leftover = np.empty(0, dtype=np.float32)
    while True:
        raw = p.stdout.read(SR * 2 * 5)
        if not raw:
            break
        if len(raw) % 2:
            raw = raw[:-1]
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if leftover.size:
            a = np.concatenate([leftover, a])
        nfull = (a.size // FRAME) * FRAME
        if nfull:
            fr = a[:nfull].reshape(-1, FRAME)
            dbs.append(10.0 * np.log10((fr * fr).mean(axis=1) + 1e-12))
        leftover = a[nfull:]
    p.wait()
    if not dbs:
        return np.array([], dtype=np.float32), -50.0
    db = np.concatenate(dbs)
    noise = float(np.percentile(db, 15))
    speechp = float(np.percentile(db, 85))
    thr = max(-50.0, min(-30.0, noise + 0.30 * (speechp - noise)))
    return db, thr

def silences_from_db(db, thr):
    silent = db < thr
    gaps = []
    i = 0
    n = len(silent)
    while i < n:
        if silent[i]:
            j = i
            while j < n and silent[j]:
                j += 1
            if (j - i) * 0.1 >= SIL_MIN:
                gaps.append((i * 0.1, j * 0.1))
            i = j
        else:
            i += 1
    return gaps

def plan_chunks(duration, gaps, max_chunk):
    cuts = []
    statuses = []
    pos = 0.0
    while duration - pos > max_chunk + 0.5:
        hi = pos + max_chunk
        lo = pos + max_chunk * 0.5
        best = None
        for a, b in gaps:
            c0 = max(a, lo)
            c1 = min(b, hi)
            if c1 - c0 >= 0.2:
                mid = (c0 + c1) / 2.0
                if best is None or mid > best:
                    best = mid
        status = "silence"
        if best is None:
            lo2 = pos + max(20.0, max_chunk * 0.25)
            cands = []
            for a, b in gaps:
                c0 = max(a, lo2)
                c1 = min(b, hi)
                if c1 - c0 >= 0.15:
                    cands.append((c1 - c0, (c0 + c1) / 2.0))
            if cands:
                best = max(cands)[1]
                status = "silence_shortened"
            else:
                best = hi
                status = "fallback_hard"
        cuts.append(round(best, 3))
        statuses.append(status)
        pos = best
    chunks = []
    prev = 0.0
    for c in cuts:
        chunks.append((prev, c))
        prev = c
    if duration - prev > 0.05:
        chunks.append((prev, duration))
    return chunks, cuts, statuses


# ───── ASMR 全文 + hKomi 时间骨架对齐 (v0.6.1) ─────
_ASMR_INTERJ = set("はぁふーんっちゅるぷくぱぴぺぽあいうえおー…、。,.!?！？ 　\n「」ぅゅょ")

def asmr_pieces(text):
    t = text.strip().strip(".… 　")
    for sep in ("...", "…"):
        t = t.replace(sep, "\n")
    out = []
    for line in t.split("\n"):
        line = line.strip().strip("、 ")
        if not line:
            continue
        cur = ""
        for ch in line:
            cur += ch
            if ch in "。？！?!":
                out.append(cur.strip()); cur = ""
        if cur.strip():
            out.append(cur.strip())
    return [p for p in out if any(ch not in _ASMR_INTERJ for ch in p)]

def _align_norm(s):
    import unicodedata, re as _re
    t = unicodedata.normalize("NFKC", s)
    t = "".join(ch for ch in t if not (ch.isspace() or unicodedata.category(ch)[0] in "PS"))
    return "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in t)

def _align_grams(t):
    m = {}
    if len(t) == 1:
        return {t: 1}
    for i in range(len(t) - 1):
        k = t[i:i + 2]; m[k] = m.get(k, 0) + 1
    return m

def _align_dice(a, b):
    if not a or not b:
        return 0.0
    inter = sum(min(v, b[k]) for k, v in a.items() if k in b)
    return 2.0 * inter / (sum(a.values()) + sum(b.values()))

def align_asmr_to_hk(hk_cues, asmr_sents, log):
    """hk_cues: [{t0_ms,t1_ms,text}] (词级时间); asmr_sents: [{text,a,e}] (ASMR 粗时间, 秒).
    返回 (aligned_cues, anchored_count, total_count)."""
    hk = []; asent = []
    for c in hk_cues:
        ns = _align_norm(c["text"])
        hk.append({"a": c["t0_ms"] / 1000.0, "e": c["t1_ms"] / 1000.0, "text": c["text"], "ns": ns, "ng": _align_grams(ns)})
    for c in asmr_sents:
        ns = _align_norm(c["text"])
        if not ns:
            continue
        asent.append({"a": c["a"], "e": c["e"], "text": c["text"], "ns": ns, "ng": _align_grams(ns)})
    n = len(hk); m = len(asent)
    if n == 0 or m == 0:
        return ([{"t0_ms": c["a"] * 1000.0, "t1_ms": c["e"] * 1000.0, "text": c["text"]} for c in asent], 0, len(asent))
    NEG = -1e18
    dp = [[NEG] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = -0.5 * i
    for j in range(m + 1): dp[0][j] = -0.5 * j
    for i in range(1, n + 1):
        hi = hk[i - 1]
        for j in range(1, m + 1):
            aj = asent[j - 1]
            best = dp[i - 1][j] - 0.5; b = 1
            if dp[i][j - 1] - 0.5 > best:
                best = dp[i][j - 1] - 0.5; b = 2
            dt = abs(hi["a"] - aj["a"])
            if dt <= 50:
                d = _align_dice(hi["ng"], aj["ng"])
                sc = 20.0 * d - 0.035 * dt + 1.0 if d >= 0.30 else None
                if sc is not None and dp[i - 1][j - 1] + sc > best:
                    best = dp[i - 1][j - 1] + sc; b = 3
            dp[i][j] = best; bt[i][j] = b
    i = n; j = m; pairs = []
    while i > 0 and j > 0:
        b = bt[i][j]
        if b == 3:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif b == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    mpair = {aj: hi for hi, aj in pairs}
    starts = [0.0] * m; ends = [0.0] * m; assigned = [False] * m
    clen = lambda q: max(1, len(asent[q]["text"]))
    for hi, aj in pairs:
        if assigned[aj]:
            continue
        best_end = aj
        maxk = aj
        while maxk + 1 < m and (maxk + 1) not in mpair:
            maxk += 1
        cand = asent[aj]["ns"]; hn = hk[hi]["ns"]
        for k in range(aj + 1, min(maxk, aj + 5) + 1):
            cand += asent[k]["ns"]
            if len(cand) > len(hn) * 1.08:
                break
            d = _align_dice(_align_grams(cand), hk[hi]["ng"])
            ratio = min(len(cand), len(hn)) / float(max(len(cand), len(hn)))
            if d >= 0.66 and ratio >= 0.70:
                best_end = k
        group = list(range(aj, best_end + 1))
        tot = sum(clen(k) for k in group)
        acc = hk[hi]["a"]; span = hk[hi]["e"] - hk[hi]["a"]
        for k in group:
            w = span * clen(k) / float(tot)
            starts[k] = acc; acc += w; ends[k] = acc; assigned[k] = True
    for q in range(m):
        if not assigned[q]:
            starts[q] = asent[q]["a"]; ends[q] = asent[q]["e"]
    prev_end = 0.0; min_dur = 0.25
    for q in range(m):
        st = starts[q]
        if st < prev_end + 0.001:
            st = prev_end + 0.001
        en = max(ends[q], st + min_dur)
        starts[q] = st; ends[q] = en; prev_end = en
    anchored = sum(1 for x in assigned if x)
    cues = [{"t0_ms": starts[q] * 1000.0, "t1_ms": ends[q] * 1000.0, "text": asent[q]["text"]} for q in range(m)]
    log(f"ASMR align: sentences={m} hkCues={n} dpPairs={len(pairs)} anchored={anchored}/{m}")
    return cues, anchored, m

def asmr_full_transcribe(args, workdir, asmr_engine, hk_cues, log):
    dur = ffprobe_duration(args.ffprobe, args.input)
    pcmf = os.path.join(workdir, "asmr_full.f32")
    decode_chunk(args.ffmpeg, args.input, 0.0, dur, "f32le", pcmf)
    pcm = np.fromfile(pcmf, dtype="<f4").astype(np.float32)
    try:
        os.remove(pcmf)
    except OSError:
        pass
    log(f"ASMR full transcription: {len(pcm) / float(SR):.1f}s audio")
    chunks = asmr_engine.transcribe_with_times(pcm, no_repeat=5, max_new=512)
    sents = []
    for (c0, c1, text) in chunks:
        ps = asmr_pieces(text)
        if not ps:
            continue
        tot = sum(max(1, len(p)) for p in ps); cur = c0; span = c1 - c0
        for p in ps:
            w = span * max(1, len(p)) / float(tot)
            sents.append({"text": p, "a": cur, "e": cur + w}); cur += w
    log(f"ASMR full: chunks={len(chunks)} sentences={len(sents)}")
    return align_asmr_to_hk(hk_cues, sents, log)

def transcribe_hkomi(args, chunks, workdir, log):
    import transcribe_cpp
    segs = []
    words_list = []
    words_total = 0
    partial_chunks = 0
    dropped = 0
    retried_holes = 0
    recovered_words = 0
    RETRY_MAX = 45.0   # target max length of a re-transcribed gap piece
    RETRY_MIN = 8.0    # only gaps at least this long are worth retrying
    MAX_DEPTH = 4
    asmr_repairs = 0
    asmr_words = 0
    asmr_engine = None
    if getattr(args, "asmr_repair", False) and getattr(args, "asmr_dir", ""):
        try:
            if getattr(args, "asmr_pylib", ""):
                sys.path.insert(0, args.asmr_pylib)
            from asmr_hybrid import AsmrRepair
            asmr_engine = AsmrRepair(args.asmr_dir, threads=args.threads)
            log("ASMR repair engine ready: " + args.asmr_dir)
        except Exception as e:
            asmr_engine = None
            log("ASMR repair unavailable, fallback to hKomi gap retry: " + str(e)[:200])

    def run_pcm(model, pcm):
        buf = np.ascontiguousarray(pcm, dtype=np.float32)
        arr = (ctypes.c_float * int(buf.size)).from_buffer_copy(buf.tobytes())
        with model.session(n_threads=args.threads) as s:
            try:
                return s.run(arr, language=args.lang, timestamps="word"), False
            except transcribe_cpp.OutputTruncated as te:
                if te.partial_result is None:
                    raise
                return te.partial_result, True

    def collect(res, off_ms):
        nonlocal dropped
        words = [{"text": w.text, "t0_ms": w.t0_ms + off_ms, "t1_ms": w.t1_ms + off_ms, "seg": int(w.seg_index)} for w in res.words]
        byseg = {}
        for w in words:
            byseg.setdefault(w["seg"], []).append(w)
        out = []
        for si, sg in enumerate(res.segments):
            stext = "".join(ch for ch in sg.text if not ch.isspace())
            dur_s = max(0.001, (sg.t1_ms - sg.t0_ms) / 1000.0)
            sw = byseg.get(si, [])
            if not sw or (len(stext) / dur_s) > 12.0:
                dropped += 1
                continue
            out.append({"text": sg.text, "t0_ms": float(sg.t0_ms + off_ms), "t1_ms": float(sg.t1_ms + off_ms), "words": [{"text": w["text"], "t0_ms": float(w["t0_ms"]), "t1_ms": float(w["t1_ms"])} for w in sw]})
        return words, out

    def pcm_from_file(span_a, span_b, tag):
        pcmf = os.path.join(workdir, f"hk_{tag}.f32")
        decode_chunk(args.ffmpeg, args.input, span_a, span_b - span_a, "f32le", pcmf)
        raw = open(pcmf, "rb").read()
        os.remove(pcmf)
        n = min(len(raw) // 4, int(round((span_b - span_a) * SR)))
        return np.frombuffer(raw[:n * 4], dtype="<f4").copy()

    def holes_of(seglist, lo_ms, hi_ms):
        cov = []
        for sg in sorted(seglist, key=lambda x: x["t0_ms"]):
            a0 = max(lo_ms, sg["t0_ms"]); b0 = min(hi_ms, sg["t1_ms"])
            if b0 > a0:
                cov.append((a0, b0))
        holes = []; cur = lo_ms
        for a0, b0 in cov:
            if a0 - cur >= RETRY_MIN * 1000.0:
                holes.append((cur / 1000.0, a0 / 1000.0))
            cur = max(cur, b0)
        if hi_ms - cur >= RETRY_MIN * 1000.0:
            holes.append((cur / 1000.0, hi_ms / 1000.0))
        return holes

    def retry_hole(model, h0, h1, depth, tag):
        nonlocal retried_holes, recovered_words
        if depth > MAX_DEPTH or (h1 - h0) < RETRY_MIN:
            return [], []
        retried_holes += 1
        pcm = pcm_from_file(h0, h1, tag)
        dur = h1 - h0
        gaps = []
        nfull = (pcm.size // FRAME) * FRAME
        if nfull >= FRAME * 10:
            fr = pcm[:nfull].reshape(-1, FRAME).astype(np.float64)
            db = 10.0 * np.log10((fr * fr).mean(axis=1) + 1e-12)
            noise = float(np.percentile(db, 15)); speechp = float(np.percentile(db, 85))
            thr_h = max(-50.0, min(-30.0, noise + 0.30 * (speechp - noise)))
            gaps = silences_from_db(db, thr_h)
        subs, subcuts, substatus = plan_chunks(dur, gaps, RETRY_MAX)
        log(f"retry span {h0:.1f}-{h1:.1f}s depth={depth} cuts={subcuts} status={substatus}")
        all_words = []; all_segs = []
        for k, (sa, sb) in enumerate(subs):
            i0 = int(round(sa * SR)); i1 = int(round(sb * SR))
            sub = pcm[i0:i1]
            if sub.size < 160:
                continue
            res, partial = run_pcm(model, sub)
            w, sg_ok = collect(res, (h0 + sa) * 1000.0)
            if partial:
                for j, (x0, x1) in enumerate(holes_of(sg_ok, (h0 + sa) * 1000.0, (h0 + sb) * 1000.0)):
                    w2, s2 = retry_hole(model, x0, x1, depth + 1, f"{tag}_{k}_{j}")
                    all_words.extend(w2); all_segs.extend(s2)
            all_words.extend(w); all_segs.extend(sg_ok)
        recovered_words += len(all_words)
        return all_words, all_segs

    def choose_cut_offset(pcm):
        """Pick the midpoint of the silence gap closest to the middle of this PCM."""
        dur = pcm.size / float(SR)
        nfull = (pcm.size // FRAME) * FRAME
        if nfull < FRAME * 5:
            return None
        fr = pcm[:nfull].reshape(-1, FRAME).astype(np.float64)
        db = 10.0 * np.log10((fr * fr).mean(axis=1) + 1e-12)
        noise = float(np.percentile(db, 15)); speechp = float(np.percentile(db, 85))
        thr_h = max(-50.0, min(-30.0, noise + 0.30 * (speechp - noise)))
        gaps = silences_from_db(db, thr_h)
        mid_target = dur / 2.0
        # prefer a real pause: >=2s first, then >=1s, then >=0.5s; hard midpoint only if none exists
        for min_gap in (2.0, 1.0, 0.5):
            best = None
            for ga, gb in gaps:
                if gb - ga < min_gap:
                    continue
                m = (ga + gb) / 2.0
                d = abs(m - mid_target)
                if best is None or d < best[0]:
                    best = (d, m)
            if best is not None:
                return best[1]
        return None

    INTERJ = set("はぁふーんっちゅるぷくぱぴぺぽあいうえおー…、。,.!?！？ 　\n「」ぅゅょ")
    def _asmr_pieces(text):
        t = text.strip().strip(".… 　")
        for sep in ("...", "…"):
            t = t.replace(sep, "\n")
        out = []
        for line in t.split("\n"):
            line = line.strip().strip("、 ")
            if not line:
                continue
            cur = ""
            for ch in line:
                cur += ch
                if ch in "。？！?!":
                    out.append(cur.strip()); cur = ""
            if cur.strip():
                out.append(cur.strip())
        return [p for p in out if any(ch not in INTERJ for ch in p)]

    def asmr_repair_hole(h0, h1, tag):
        nonlocal asmr_repairs, asmr_words, recovered_words
        if asmr_engine is None:
            return [], []
        asmr_repairs += 1
        pcm = pcm_from_file(h0, h1, tag)
        dur = h1 - h0
        gaps = []
        nfull = (pcm.size // FRAME) * FRAME
        if nfull >= FRAME * 5:
            fr = pcm[:nfull].reshape(-1, FRAME).astype(np.float64)
            db = 10.0 * np.log10((fr * fr).mean(axis=1) + 1e-12)
            noise = float(np.percentile(db, 15)); speechp = float(np.percentile(db, 85))
            thr_h = max(-50.0, min(-30.0, noise + 0.30 * (speechp - noise)))
            gaps = silences_from_db(db, thr_h)
        subs, subcuts, substatus = plan_chunks(dur, gaps, 12.0)
        log(f"asmr repair span {h0:.1f}-{h1:.1f}s cuts={subcuts} status={substatus}")
        all_words = []; all_segs = []
        for k, (sa, sb) in enumerate(subs):
            i0 = int(round(sa * SR)); i1 = int(round(sb * SR))
            sub = pcm[i0:i1]
            if sub.size < int(SR * 0.3):
                continue
            try:
                text = asmr_engine.transcribe_pcm(sub, no_repeat=5, max_new=512)
            except Exception as e:
                log("asmr piece failed: " + str(e)[:160])
                continue
            pieces = _asmr_pieces(text)
            if not pieces:
                continue
            totw = sum(max(1, len(p)) for p in pieces)
            span = sb - sa
            cur = h0 + sa
            ws = []
            for pc in pieces:
                wlen = span * max(1, len(pc)) / totw
                ws.append({"text": pc, "t0_ms": cur * 1000.0, "t1_ms": (cur + wlen) * 1000.0})
                cur += wlen
            all_segs.append({"text": "".join(p["text"] for p in ws), "t0_ms": ws[0]["t0_ms"], "t1_ms": ws[-1]["t1_ms"], "words": ws})
            all_words.extend(ws)
        asmr_words += len(all_words)
        recovered_words += len(all_words)
        return all_words, all_segs

    def bisect_run(model, span_a, span_b, depth, tag):
        """Transcribe the span whole first; only if it truncates, split near the middle at a silent spot and recurse."""
        nonlocal retried_holes, recovered_words
        pcm = pcm_from_file(span_a, span_b, tag)
        res, partial = run_pcm(model, pcm)
        w, g = collect(res, span_a * 1000.0)
        if not partial:
            return w, g
        dur = span_b - span_a
        if dur >= 20.0 and depth < 5:
            cut_rel = choose_cut_offset(pcm)
            how = "silence"
            if cut_rel is None or cut_rel < 5.0 or cut_rel > dur - 5.0:
                cut_rel = dur / 2.0
                how = "fallback_hard"
            cut = span_a + cut_rel
            log(f"bisect {tag}: span {span_a:.1f}-{span_b:.1f}s partial -> split at {cut:.1f}s ({how}, depth={depth})")
            i0 = int(round((cut - span_a) * SR))
            w1, g1 = bisect_run(model, span_a, cut, depth + 1, tag + "a")
            w2, g2 = bisect_run(model, cut, span_b, depth + 1, tag + "b")
            recovered_words += len(w1) + len(w2)
            return w1 + w2, g1 + g2
        # too short to split further: try filling its holes once, else keep partial result
        for j, (h0, h1) in enumerate(holes_of(g, span_a * 1000.0, span_b * 1000.0)):
            w2, s2 = retry_hole(model, h0, h1, 1, f"{tag}_h{j}")
            w.extend(w2); g.extend(s2)
        return w, g

    rechunk_retries = 0
    records = [None] * len(chunks)
    with transcribe_cpp.Model(args.model, backend=args.backend) as model:
        for ci in range(len(chunks)):
            a, b = chunks[ci]
            pcm = pcm_from_file(a, b, str(ci))
            res, partial = run_pcm(model, pcm)
            off = a * 1000.0
            words, good = collect(res, off)
            if partial:
                partial_chunks += 1
                holes = holes_of(good, a * 1000.0, b * 1000.0)
                rechunk_retries += 0
                log(f"chunk {ci + 1}/{len(chunks)} partial -> hKomi gap retry {len(holes)} hole(s) [{a:.1f}-{b:.1f}s]")
                for j, (h0, h1) in enumerate(holes):
                    w2, s2 = retry_hole(model, h0, h1, 1, f"h{ci}_{j}")
                    words.extend(w2); good.extend(s2)
            records[ci] = {"words": words, "segs": good}
            log(f"chunk {ci + 1}/{len(chunks)} [{a:.1f}-{b:.1f}s] partial={partial} words={len(words)} segs={len(res.segments)}")
    for rec in records:
        if not rec:
            continue
        segs.extend(rec["segs"])
        for w in rec["words"]:
            words_list.append({"text": w["text"], "t0_ms": w["t0_ms"], "t1_ms": w["t1_ms"]})
        words_total += len(rec["words"])
    cues = []
    for sg in segs:
        cues.extend(build_cues_hkomi_text(sg["text"], sg["words"]))
    asmr_full = None
    if asmr_engine is not None:
        try:
            acues, a_anch, a_tot = asmr_full_transcribe(args, workdir, asmr_engine, cues, log)
            cues = acues
            asmr_full = {"cues": a_tot, "anchored": a_anch}
        except Exception as e:
            log("ASMR full failed, keep hKomi cues: " + str(e)[:200])
    log(f"retry summary: rechunkRetries={rechunk_retries} retriedHoles={retried_holes} recoveredWords={recovered_words} asmrFull={asmr_full}")
    return cues, {"partialChunks": partial_chunks, "droppedSegments": dropped, "words": words_total, "segments": len(segs), "wordList": words_list, "retriedHoles": retried_holes, "recoveredWords": recovered_words, "rechunkRetries": rechunk_retries, "asmrRepairs": asmr_repairs, "asmrWords": asmr_words, "asmrFull": asmr_full}

def transcribe_tinyasr(args, chunks, workdir, log):
    words_all = []
    for ci, (a, b) in enumerate(chunks):
        pcmf = os.path.join(workdir, f"ta_{ci}.pcm")
        decode_chunk(args.ffmpeg, args.input, a, b - a, "s16le", pcmf)
        r = run([args.cli, "transcribe", "--model", args.model, "--vad", args.vad, "--lang", args.lang, "--threads", str(args.threads), "--pcm", pcmf])
        try:
            os.remove(pcmf)
        except OSError:
            pass
        out = r.stdout.decode("utf-8", "replace").strip().splitlines()
        parsed = None
        if out:
            try:
                parsed = json.loads(out[-1])
            except Exception:
                parsed = None
        if r.returncode != 0 or not parsed or not parsed.get("ok"):
            err = (parsed or {}).get("error") or r.stderr.decode("utf-8", "replace")[-300:]
            raise RuntimeError("tinyasr-cli failed (exit %s): %s" % (r.returncode, err))
        ws = parsed.get("words", [])
        for w in ws:
            words_all.append({"text": w["text"], "start": float(w["start"]) + a, "end": float(w["end"]) + a})
        log(f"chunk {ci + 1}/{len(chunks)} [{a:.1f}-{b:.1f}s] words={len(ws)}")
    cues = build_cues_tinyasr(words_all)
    return cues, {"partialChunks": 0, "droppedSegments": 0, "words": len(words_all), "segments": 0, "wordList": [{"text": w["text"], "t0_ms": w["start"] * 1000.0, "t1_ms": w["end"] * 1000.0} for w in words_all]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["hkomi", "tinyasr"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--lang", default="ja")
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--vad", default="")
    ap.add_argument("--cli", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-chunk", type=float, default=540.0)
    ap.add_argument("--srt", default="")
    ap.add_argument("--txt", default="")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("--asmr-repair", action="store_true")
    ap.add_argument("--asmr-dir", default="")
    ap.add_argument("--asmr-pylib", default="")
    args = ap.parse_args()
    t_start = time.time()
    def log(msg):
        print("[auto] " + msg, file=sys.stderr, flush=True)

    def emit(obj):
        sys.stdout.buffer.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()

    try:
        if not os.path.isfile(args.input):
            raise RuntimeError("input not found: " + args.input)
        duration = ffprobe_duration(args.ffprobe, args.input)
        if duration <= 0:
            raise RuntimeError("invalid duration from ffprobe")
        max_chunk = max(10.0, float(args.max_chunk))
        if duration <= max_chunk + 0.5:
            chunks = [(0.0, duration)]
            cuts = []
            statuses = []
            gaps_count = 0
            thr = 0.0
            db_n = 0
        else:
            db, thr = analyze_energy(args.ffmpeg, args.input)
            db_n = int(len(db))
            gaps = silences_from_db(db, thr)
            gaps_count = len(gaps)
            chunks, cuts, statuses = plan_chunks(duration, gaps, max_chunk)
        log(f"duration={duration:.1f}s chunks={len(chunks)} cuts={cuts} statuses={statuses} silenceGaps={gaps_count} thr={thr:.1f}")
        workdir = tempfile.mkdtemp(prefix="dsh-two-ears-")
        try:
            if args.engine == "hkomi":
                cues, stats = transcribe_hkomi(args, chunks, workdir, log)
            else:
                cues, stats = transcribe_tinyasr(args, chunks, workdir, log)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        cues = finalize_cues(cues)
        mode = "chunked" if len(chunks) > 1 else "direct"
        srt_out = args.srt
        txt_out = args.txt
        if srt_out:
            out_lines = []
            for k, c in enumerate(cues, 1):
                out_lines.append(str(k))
                out_lines.append(ts_srt(c["t0_ms"]) + " --> " + ts_srt(c["t1_ms"]))
                for ln in wrap_cue(c["text"]):
                    if ln:
                        out_lines.append(ln)
                out_lines.append("")
            d = os.path.dirname(os.path.abspath(srt_out))
            os.makedirs(d, exist_ok=True)
            with open(srt_out, "w", encoding="utf-8-sig", newline="") as f:
                f.write("\r\n".join(out_lines))
        if txt_out:
            d = os.path.dirname(os.path.abspath(txt_out))
            os.makedirs(d, exist_ok=True)
            with open(txt_out, "w", encoding="utf-8-sig", newline="") as f:
                f.write("\r\n".join(c["text"] for c in cues))
        out = {
            "ok": True, "engine": args.engine, "mode": mode, "duration": round(duration, 3),
            "chunks": len(chunks), "cuts": cuts, "cutStatus": statuses, "silenceThresholdDb": round(thr, 1), "silenceGaps": gaps_count,
            "partialChunks": stats["partialChunks"], "droppedSegments": stats["droppedSegments"], "retriedHoles": stats.get("retriedHoles", 0), "recoveredWords": stats.get("recoveredWords", 0), "rechunkRetries": stats.get("rechunkRetries", 0), "asmrRepairs": stats.get("asmrRepairs", 0), "asmrWords": stats.get("asmrWords", 0), "asmrFull": stats.get("asmrFull"), "words": stats["words"],
            "cues": len(cues), "chars": sum(len(c["text"]) for c in cues), "text": "".join(c["text"] for c in cues),
            "srt": srt_out or "", "txt": txt_out or "",
            "elapsedMs": int((time.time() - t_start) * 1000),
        }
        if len(chunks) == 1 and stats.get("wordList"):
            out["wordList"] = [{"text": w["text"], "t0_ms": round(w["t0_ms"], 1), "t1_ms": round(w["t1_ms"], 1)} for w in stats["wordList"]]
        emit(out)
    except Exception as e:
        emit({"ok": False, "error": (type(e).__name__ + ": " + str(e))[:600]})
        sys.exit(1)

if __name__ == "__main__":
    main()
