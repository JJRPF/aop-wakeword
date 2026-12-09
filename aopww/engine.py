#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline model of the AOP voice-trigger first pass (clean-room, from docs/model-format.md).

Reads a CBLOB v1 model (the format aop-voicetrigger configure accepts) and runs the same steps
the AOP runs: MFCC front end, 19-frame context, small quantized DNN, keyword HMM against a
background state, and the length-normalized score that is compared with the trigger threshold.

  python -m aopww.engine MODEL.bin AUDIO.(wav|npy) [...]    print the best score and whether it would fire
"""
import struct
import sys

import numpy as np

SR = 16000


# ---------------------------------------------------------------- model file
class Blob:
    def __init__(self, data: bytes):
        self.data = data
        w = struct.unpack_from("<14I", data, 0)
        if w[0] != 0x4F4C4243 or w[1] != 0x0A317642 or w[2] != 2:
            raise ValueError("not a CBLOB v1 model")
        self.hdr = w
        dec = struct.unpack_from("<12I", data, w[3])
        decf = struct.unpack_from("<12f", data, w[3])
        self.sample_rate = dec[0]
        self.keyword_model = dec[1]           # index of the keyword HMM
        self.filler_model = dec[2]            # index of the one-state filler model (gives unit 0)
        self.bg_seconds = dec[3]              # background self-loop time constant
        self.step_skip = dec[5]               # frames skipped between DNN/HMM steps
        self.early_state = dec[6]             # intermediate state with its own (non-firing) score
        self.threshold = decf[7]
        self.early_threshold = decf[8]
        self.refractory_s = decf[9]
        self.normalize = data[w[3] + 0x29] == 0
        fe = data[w[4]:w[4] + 0x44]
        fw = struct.unpack("<17I", fe)
        ff = struct.unpack("<17f", fe)
        self.hop = int(ff[0] * self.sample_rate / 1e7)        # 100 ns units
        self.win = int(ff[1] * self.sample_rate / 1e7)
        self.preemph = ff[2]
        flags = fe[12:16]
        self.remove_dc, self.hamming, self.no_dct, self.power = (b != 0 for b in flags)
        self.n_mel = fw[4]
        self.f_lo, self.f_hi, self.warp, self.min_bw = ff[5], ff[6], ff[7], ff[8]
        self.n_cep = fw[9] + (1 if fw[11] & 0xFF else 0)       # cepstra + c0
        self.lifter = fw[10]
        self.floor = ff[12] * ff[13]
        self.dnn = DNN(data, w[6], w[7])
        self.hmms = parse_hmms(data, w[8])

    def frames_per_second(self):
        return self.sample_rate / self.hop


def parse_hmms(data, off):
    (n_models,) = struct.unpack_from("<I", data, off)
    p = off + 4
    models = []
    for _ in range(n_models):
        (n,) = struct.unpack_from("<I", data, p)
        p += 4
        states = []
        for _ in range(n):
            unit, dur = struct.unpack_from("<If", data, p)
            p += 8
            states.append((unit, dur))
        models.append(states)
    return models


# ---------------------------------------------------------------- network
class DNN:
    def __init__(self, data, off, size):
        hdr = data[off:off + size]
        if b"DNNLb v1" not in hdr[:16]:
            raise ValueError("no DNNLb network")
        self.n_in, self.n_out, n_layers = struct.unpack_from("<3I", hdr, 0x1C)
        (name_len,) = struct.unpack_from("<I", hdr, 0x30)
        table = 0x34 + ((name_len + 3) & ~3)
        body = table + 16 * n_layers
        self.layers = []
        dim = self.n_in
        for i in range(n_layers):
            kind, out, loff, lsize = struct.unpack_from("<4I", hdr, table + 16 * i)
            raw = hdr[body + loff: body + loff + lsize]
            self.layers.append(make_layer(kind, dim, out, raw))
            dim = out

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        for layer in self.layers:
            x = layer(x)
        return x


def make_layer(kind, n_in, n_out, raw):
    if kind == 3:                                    # per-unit (x + a) * b
        ab = np.frombuffer(raw, np.float32).reshape(-1, 2)
        return lambda x: ((x + ab[:, 0]) * ab[:, 1]).astype(np.float32)
    if kind == 0xB:                                  # clamp to [0, 1]
        return lambda x: np.clip(x, 0.0, 1.0)
    if kind == 0xD:                                  # logistic
        return lambda x: (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
    if kind in (0xC, 8, 9):                          # u8 x int8 affine, int32 bias, one scale
        stride = (n_in + 15) & ~15
        w = np.frombuffer(raw, np.int8, n_out * stride).reshape(n_out, stride)[:, :n_in].astype(np.int32)
        bias = np.frombuffer(raw, np.int32, n_out, n_out * stride)
        scale = np.float32(np.frombuffer(raw[-4:], np.float32)[0] / 255.0)

        def affine(x):
            q = np.rint(np.asarray(x, np.float32) * np.float32(255.0)).astype(np.int32)
            return (scale * (w @ q + bias).astype(np.float32)).astype(np.float32)

        if kind == 0xC:
            return affine
        if kind == 8:
            return lambda x: (1.0 / (1.0 + np.exp(-affine(x)))).astype(np.float32)
        def log_softmax(x):
            y = affine(x)
            m = y.max()
            return (y - (m + np.log(np.exp(y - m).sum()))).astype(np.float32)
        return log_softmax
    raise ValueError(f"layer type {kind:#x} not modelled")


# ---------------------------------------------------------------- front end
def mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_bank(b: Blob, n_fft):
    n_bins = n_fft // 2 + 1
    nyq = b.sample_rate / 2
    lo = mel(b.f_lo) if b.f_lo >= 0 else 0.0
    hi = mel(min(b.f_hi, nyq) if b.f_hi >= 0 else nyq)
    pts = []
    for i in range(b.n_mel + 2):
        m = lo + i * (hi - lo) / (b.n_mel + 1)
        f = b.warp * (10.0 ** (m / 2595.0) - 1.0) * 700.0
        pts.append(np.float32(f / nyq * n_bins))
    bank = np.zeros((b.n_mel, n_bins), np.float32)
    for j in range(b.n_mel):
        left, centre, right = pts[j], pts[j + 1], pts[j + 2]
        for k in range(max(int(np.rint(left)), 0), min(int(np.rint(right)) + 1, n_bins)):
            if k <= centre:
                v = (k - left) / (centre - left)
            else:
                v = (right - k) / (right - centre)
            bank[j, k] = max(v, 0.0)
    return bank


class FrontEnd:
    """Per-frame MFCC as the AOP computes it, all frames at once."""

    def __init__(self, b: Blob):
        self.b = b
        n_fft = 1
        while n_fft < b.win:
            n_fft <<= 1
        self.n_fft = n_fft
        self.window = (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(b.win) / (b.win - 1))).astype(np.float32) \
            if b.hamming else np.ones(b.win, np.float32)
        self.bank = mel_bank(b, n_fft)
        n, j = b.n_cep, np.arange(b.n_mel)
        self.dct = np.array([np.sqrt(2.0 / b.n_mel) * np.cos(np.pi / b.n_mel * i * (j + 0.5)) for i in range(n)],
                            np.float32)
        self.lift = np.ones(n, np.float32)
        self.lift[0] = 1.4144271226587684 / np.sqrt(2.0)
        if b.lifter:
            self.lift[1:] = 1.0 + b.lifter / 2.0 * np.sin(np.pi * np.arange(1, n) / b.lifter)

    def __call__(self, pcm):
        """int16 samples -> (frames, n_cep) features, c0 last. A frame needs win + 1 samples."""
        b = self.b
        x = np.asarray(pcm, np.float32)
        n_frames = max(0, (len(x) - b.win - 1) // b.hop + 1)
        if n_frames == 0:
            return np.zeros((0, b.n_cep), np.float32)
        idx = np.arange(n_frames)[:, None] * b.hop + np.arange(b.win + 1)[None, :]
        s = x[idx]
        f = s[:, 1:] - np.float32(b.preemph) * s[:, :-1]
        if b.remove_dc:
            f = f - f.mean(1, keepdims=True)
        f = f * self.window
        spec = (np.abs(np.fft.rfft(f, self.n_fft, axis=1)) ** 2).astype(np.float32) + np.float32(1.0)
        if not b.power:
            spec = np.sqrt(spec)
        e = np.log(spec @ self.bank.T + np.float32(b.floor))
        c = (e @ self.dct.T) * self.lift
        return np.concatenate([c[:, 1:], c[:, :1]], 1).astype(np.float32)


def mfcc(b: Blob, pcm):
    return FrontEnd(b)(pcm)


def contexts(feats, frames_in):
    """Centred windows of frames_in frames, first frame repeated at the start."""
    half = (frames_in - 1) // 2
    pad = np.concatenate([np.repeat(feats[:1], half, 0), feats])
    for t in range(len(feats) - half):
        yield t, pad[t:t + frames_in].reshape(-1)


# ---------------------------------------------------------------- decoder
class Detector:
    def __init__(self, b: Blob):
        self.b = b
        fps = b.frames_per_second()
        keyword = b.hmms[b.keyword_model]
        filler_unit = b.hmms[b.filler_model][0][0]
        p_bg = np.float32(1.0 - 1.0 / (fps * b.bg_seconds))
        self.units = np.array([filler_unit] + [u for u, _ in keyword], np.int32)
        d = np.array([1.0] + [dur for _, dur in keyword], np.float32)
        p = (1.0 - 1.0 / d).astype(np.float32)
        p[0] = p_bg
        self.loop = np.log(p).astype(np.float32)
        self.exit = np.log((1.0 - p).astype(np.float32)).astype(np.float32)
        n = len(self.units)
        self.score = np.full(n + 1, -3.4028235e38, np.float32)
        self.score[0] = 0.0
        self.start = np.zeros(n + 1, np.int64)
        self.frame = 0

    def step(self, ll):
        """One DNN output (log scores per unit) -> keyword score at this step (or None)."""
        s, st, n = self.score, self.start, len(self.units)
        for i in range(n - 1, 0, -1):
            stay = s[i] + self.loop[i]
            move = s[i - 1] + self.exit[i - 1]
            if stay <= move:
                s[i], st[i] = move, st[i - 1]
            else:
                s[i] = stay
        s[1:n] += ll[self.units[1:]]
        if self.frame:
            self.frame += self.b.step_skip
        st[0] = self.frame + 1
        s[0] = s[0] + self.loop[0] + ll[self.units[0]]
        s[n], st[n] = s[n - 1] + self.exit[n - 1], st[n - 1]
        s -= s[0] + self.exit[0]
        self.frame += 1
        dur = self.frame - st[n]
        if dur <= 0 or s[n] < -1e30:
            return None
        v = float(s[n]) * (self.b.step_skip + 1)
        return float(v / dur) if self.b.normalize else float(v)


def run(b: Blob, pcm, trace=False, since=0):
    """The best score (and its frame) on 16 kHz int16 `pcm`, and the hits. Frames before `since` are run, for the
    detector's state, but their scores are not counted."""
    feats = mfcc(b, pcm)
    det = Detector(b)
    best, best_t, hits = -1e30, None, []
    frames_in = b.dnn.n_in // feats.shape[1]
    last_hit = -10**9
    for t, x in contexts(feats, frames_in):
        if t % (b.step_skip + 1):
            continue
        sc = det.step(b.dnn(x))
        if sc is None:
            continue
        if trace:
            print(f"{t/100:7.2f}s {sc:8.3f}")
        if sc > best and t >= since:
            best, best_t = sc, t
        if sc > b.threshold and t - last_hit > b.refractory_s * b.frames_per_second():
            hits.append((t, sc))
            last_hit = t
    return best, best_t, hits


def load_audio(path):
    if path.endswith(".npy"):
        return np.load(path)
    import soundfile as sf
    x, sr = sf.read(path, dtype="int16")
    if x.ndim > 1:
        x = x[:, 0]
    if sr != SR:
        from scipy.signal import resample_poly
        x = np.clip(resample_poly(x.astype(np.float32), SR, sr), -32768, 32767).astype(np.int16)
    return x


if __name__ == "__main__":
    model = Blob(open(sys.argv[1], "rb").read())
    for p in sys.argv[2:]:
        best, t, hits = run(model, load_audio(p))
        print(f"{p}: best {best:.3f} at {t and t/100:.2f}s, fires {len(hits)}")
