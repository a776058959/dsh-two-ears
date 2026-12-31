import os, sys, json, warnings
import numpy as np

def hertz_to_mel(freq: float | np.ndarray, mel_scale: str = "htk") -> float | np.ndarray:
    """
    Convert frequency from hertz to mels.

    Args:
        freq (`float` or `np.ndarray`):
            The frequency, or multiple frequencies, in hertz (Hz).
        mel_scale (`str`, *optional*, defaults to `"htk"`):
            The mel frequency scale to use, `"htk"`, `"kaldi"` or `"slaney"`.

    Returns:
        `float` or `np.ndarray`: The frequencies on the mel scale.
    """

    if mel_scale not in ["slaney", "htk", "kaldi"]:
        raise ValueError('mel_scale should be one of "htk", "slaney" or "kaldi".')

    if mel_scale == "htk":
        return 2595.0 * np.log10(1.0 + (freq / 700.0))
    elif mel_scale == "kaldi":
        return 1127.0 * np.log(1.0 + (freq / 700.0))

    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0

    if isinstance(freq, np.ndarray):
        log_region = freq >= min_log_hertz
        mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    elif freq >= min_log_hertz:
        mels = min_log_mel + np.log(freq / min_log_hertz) * logstep

    return mels


def mel_to_hertz(mels: float | np.ndarray, mel_scale: str = "htk") -> float | np.ndarray:
    """
    Convert frequency from mels to hertz.

    Args:
        mels (`float` or `np.ndarray`):
            The frequency, or multiple frequencies, in mels.
        mel_scale (`str`, *optional*, `"htk"`):
            The mel frequency scale to use, `"htk"`, `"kaldi"` or `"slaney"`.

    Returns:
        `float` or `np.ndarray`: The frequencies in hertz.
    """

    if mel_scale not in ["slaney", "htk", "kaldi"]:
        raise ValueError('mel_scale should be one of "htk", "slaney" or "kaldi".')

    if mel_scale == "htk":
        return 700.0 * (np.power(10, mels / 2595.0) - 1.0)
    elif mel_scale == "kaldi":
        return 700.0 * (np.exp(mels / 1127.0) - 1.0)

    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0

    if isinstance(mels, np.ndarray):
        log_region = mels >= min_log_mel
        freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    elif mels >= min_log_mel:
        freq = min_log_hertz * np.exp(logstep * (mels - min_log_mel))

    return freq


def _create_triangular_filter_bank(fft_freqs: np.ndarray, filter_freqs: np.ndarray) -> np.ndarray:
    """
    Creates a triangular filter bank.

    Adapted from *torchaudio* and *librosa*.

    Args:
        fft_freqs (`np.ndarray` of shape `(num_frequency_bins,)`):
            Discrete frequencies of the FFT bins in Hz.
        filter_freqs (`np.ndarray` of shape `(num_mel_filters,)`):
            Center frequencies of the triangular filters to create, in Hz.

    Returns:
        `np.ndarray` of shape `(num_frequency_bins, num_mel_filters)`
    """
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    return np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes))


def mel_filter_bank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
    norm: str | None = None,
    mel_scale: str = "htk",
    triangularize_in_mel_space: bool = False,
    dtype: str | np.dtype = np.float64,
) -> np.ndarray:
    """
    Creates a frequency bin conversion matrix used to obtain a mel spectrogram. This is called a *mel filter bank*, and
    various implementation exist, which differ in the number of filters, the shape of the filters, the way the filters
    are spaced, the bandwidth of the filters, and the manner in which the spectrum is warped. The goal of these
    features is to approximate the non-linear human perception of the variation in pitch with respect to the frequency.

    Different banks of mel filters were introduced in the literature. The following variations are supported:

    - MFCC FB-20: introduced in 1980 by Davis and Mermelstein, it assumes a sampling frequency of 10 kHz and a speech
      bandwidth of `[0, 4600]` Hz.
    - MFCC FB-24 HTK: from the Cambridge HMM Toolkit (HTK) (1995) uses a filter bank of 24 filters for a speech
      bandwidth of `[0, 8000]` Hz. This assumes sampling rate ≥ 16 kHz.
    - MFCC FB-40: from the Auditory Toolbox for MATLAB written by Slaney in 1998, assumes a sampling rate of 16 kHz and
      speech bandwidth of `[133, 6854]` Hz. This version also includes area normalization.
    - HFCC-E FB-29 (Human Factor Cepstral Coefficients) of Skowronski and Harris (2004), assumes a sampling rate of
      12.5 kHz and speech bandwidth of `[0, 6250]` Hz.

    This code is adapted from *torchaudio* and *librosa*. Note that the default parameters of torchaudio's
    `melscale_fbanks` implement the `"htk"` filters while librosa uses the `"slaney"` implementation.

    Args:
        num_frequency_bins (`int`):
            Number of frequency bins (should be the same as `n_fft // 2 + 1` where `n_fft` is the size of the Fourier Transform used to compute the spectrogram).
        num_mel_filters (`int`):
            Number of mel filters to generate.
        min_frequency (`float`):
            Lowest frequency of interest in Hz.
        max_frequency (`float`):
            Highest frequency of interest in Hz. This should not exceed `sampling_rate / 2`.
        sampling_rate (`int`):
            Sample rate of the audio waveform.
        norm (`str`, *optional*):
            If `"slaney"`, divide the triangular mel weights by the width of the mel band (area normalization).
        mel_scale (`str`, *optional*, defaults to `"htk"`):
            The mel frequency scale to use, `"htk"`, `"kaldi"` or `"slaney"`.
        triangularize_in_mel_space (`bool`, *optional*, defaults to `False`):
            If this option is enabled, the triangular filter is applied in mel space rather than frequency space. This
            should be set to `true` in order to get the same results as `torchaudio` when computing mel filters.
        dtype (`str` or `np.dtype`, *optional*, defaults to `np.float64`):
            Data type of the returned filters. The triangular filters are computed in float64 and cast to `dtype`
            before the `"slaney"` normalization. With `norm="slaney"`, `mel_scale="slaney"` and `dtype=np.float32`,
            the result is bit-exact with `librosa.filters.mel(..., norm="slaney")` (transposed).

    Returns:
        `np.ndarray` of shape (`num_frequency_bins`, `num_mel_filters`): Triangular filter bank matrix. This is a
        projection matrix to go from a spectrogram to a mel spectrogram.
    """
    if norm is not None and norm != "slaney":
        raise ValueError('norm must be one of None or "slaney"')

    if num_frequency_bins < 2:
        raise ValueError(f"Require num_frequency_bins: {num_frequency_bins} >= 2")

    if min_frequency > max_frequency:
        raise ValueError(f"Require min_frequency: {min_frequency} <= max_frequency: {max_frequency}")

    # center points of the triangular mel filters
    mel_min = hertz_to_mel(min_frequency, mel_scale=mel_scale)
    mel_max = hertz_to_mel(max_frequency, mel_scale=mel_scale)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = mel_to_hertz(mel_freqs, mel_scale=mel_scale)

    if triangularize_in_mel_space:
        # frequencies of FFT bins in Hz, but filters triangularized in mel space
        fft_bin_width = sampling_rate / ((num_frequency_bins - 1) * 2)
        fft_freqs = hertz_to_mel(fft_bin_width * np.arange(num_frequency_bins), mel_scale=mel_scale)
        filter_freqs = mel_freqs
    else:
        # frequencies of FFT bins in Hz
        fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)

    mel_filters = _create_triangular_filter_bank(fft_freqs, filter_freqs).astype(dtype, copy=False)

    if norm is not None and norm == "slaney":
        # Slaney-style mel is scaled to be approx constant energy per channel
        enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
        mel_filters *= np.expand_dims(enorm, 0)

    if (mel_filters.max(axis=0) == 0.0).any():
        warnings.warn(
            "At least one mel filter has all zero values. "
            f"The value for `num_mel_filters` ({num_mel_filters}) may be set too high. "
            f"Or, the value for `num_frequency_bins` ({num_frequency_bins}) may be set too low."
        )

    return mel_filters



import os, json, warnings
import numpy as np

SR = 16000; HOP = 160; NFFT = 512
WIN = np.hanning(400).astype(np.float32)
WINPAD = np.zeros(NFFT, dtype=np.float32); WINPAD[56:456] = WIN
MEL = mel_filter_bank(257, 128, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney", dtype=np.float32)

def _split_chunks(wf):
    chunk_size = 560000; ctx = 80000; n = len(wf)
    if n <= chunk_size: return [wf]
    out = []; idx = 0
    while idx < n:
        if idx + chunk_size >= n: out.append(wf[idx:n]); break
        s = max(idx, idx + chunk_size - ctx); e = min(idx + chunk_size, n)
        seg = wf[s:e]
        if len(seg) <= 1600: sp = (s + e) // 2
        else:
            best = float("inf"); bi = 0
            for i in range(0, len(seg) - 1600, 1600):
                en = float(np.sqrt(np.mean(seg[i:i+1600].astype(np.float64) ** 2)))
                if en < best: best = en; bi = i
            sp = s + bi
        sp = max(idx + 1, min(sp, n)); out.append(wf[idx:sp]); idx = sp
    return out

def _extract(pcm):
    x = pcm.astype(np.float32).copy(); L = len(x)
    if L < 160: return None, None
    rng = np.random.default_rng(L); x += (1e-5 * rng.standard_normal(L)).astype(np.float32)
    x[1:] = x[1:] - 0.97 * x[:-1]
    pad = np.pad(x, (NFFT // 2, NFFT // 2), mode="constant")
    nfr = 1 + (len(pad) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + (np.arange(nfr) * HOP)[:, None]
    frames = pad[idx] * WINPAD[None, :]
    spec = np.fft.rfft(frames, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = np.log((power @ MEL) + np.float32(2 ** -24))
    flen = L // HOP
    mask = (np.arange(nfr) < flen)
    mm = mask[:, None].astype(np.float32)
    if flen > 1:
        mean = (mel * mm).sum(0) / flen
        var = (((mel - mean) * mm) ** 2).sum(0) / (flen - 1)
        std = np.sqrt(var)
    else:
        mean = np.zeros(128, np.float32); std = np.ones(128, np.float32)
    feats = (mel - mean) / (std + 1e-5) * mm
    feats[~mask] = 0.0
    return feats.astype(np.float32)[None, :, :], mask.astype(np.int64)[None, :]

class AsmrRepair:
    def __init__(self, model_dir, threads=4):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = max(1, int(threads)); so.inter_op_num_threads = 1
        self.enc = ort.InferenceSession(os.path.join(model_dir, "encoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(os.path.join(model_dir, "decoder.onnx"), so, providers=["CPUExecutionProvider"])
        tj = json.load(open(os.path.join(model_dir, "processor", "tokenizer.json"), encoding="utf-8"))
        self.id2tok = {int(v): k for k, v in tj["model"]["vocab"].items()}
        self.special = set()
        for a in tj.get("added_tokens", []):
            self.id2tok[int(a["id"])] = a["content"]
            if a.get("special"): self.special.add(int(a["id"]))
        toks = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>", "<|ja|>", "<|ja|>", "<|pnc|>", "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>"]
        v = tj["model"]["vocab"]
        self.prompt = [int(v[t]) for t in toks]
        self.EOS = int(v["<|endoftext|>"])

    def _decode(self, ids):
        out = []; pending = bytearray()
        def flush():
            if pending:
                out.append(bytes(pending).decode("utf-8", "replace")); pending.clear()
        for i in ids:
            if i in self.special: continue
            tok = self.id2tok.get(int(i))
            if tok is None: continue
            if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                try:
                    pending.append(int(tok[3:5], 16)); continue
                except Exception:
                    pass
            flush(); out.append(tok.replace("▁", " "))
        flush(); s = "".join(out)
        if s.startswith(" "): s = s[1:]
        return s

    def _gen(self, pcm, no_repeat=5, max_new=512):
        feats, amask = _extract(pcm)
        if feats is None: return ""
        out = self.enc.run(None, {"input_features": feats, "attention_mask": amask})
        enc_mask, ck, cv = out[0], out[1], out[2]
        pk = np.zeros((4, 1, 4, 0, 128), np.float32); pv = pk.copy()
        seq = list(self.prompt); cur = np.array([seq], dtype=np.int64)
        gen = []
        for step in range(max_new):
            logits, pk, pv = self.dec.run(None, {"input_ids": cur, "encoder_mask": enc_mask, "cross_keys": ck, "cross_values": cv, "past_keys": pk, "past_values": pv})
            lg = logits[0].astype(np.float32).copy()
            if no_repeat and no_repeat > 1 and len(seq) >= no_repeat - 1:
                n = no_repeat; prefix = tuple(seq[-(n - 1):])
                for i in range(len(seq) - n + 1):
                    if tuple(seq[i:i + n - 1]) == prefix:
                        tg = seq[i + n - 1]
                        if 0 <= tg < len(lg): lg[tg] = -np.inf
            nxt = int(np.argmax(lg))
            if nxt == self.EOS: break
            gen.append(nxt); seq.append(nxt); cur = np.array([[nxt]], dtype=np.int64)
        return self._decode(gen)

    def transcribe_with_times(self, pcm, no_repeat=5, max_new=512):
        pcm = np.asarray(pcm, dtype=np.float32)
        out = []; pos = 0
        for ch in _split_chunks(pcm):
            n = len(ch)
            t = self._gen(ch, no_repeat=no_repeat, max_new=max_new)
            out.append((pos / float(SR), (pos + n) / float(SR), t))
            pos += n
        return out

    def transcribe_pcm(self, pcm, no_repeat=5, max_new=512):
        parts = []
        for ch in _split_chunks(np.asarray(pcm, dtype=np.float32)):
            t = self._gen(ch, no_repeat=no_repeat, max_new=max_new)
            if t: parts.append(t)
        return "".join(parts)
