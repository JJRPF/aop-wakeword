# SPDX-License-Identifier: MIT
"""Training audio: room noise beds, augmentation, and frame labels for one utterance."""
import glob
import os

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from .common import HOME

FRAMES, COEFFS, N_UNITS, PARTS = 19, 13, 8, 6     # 19 x 13 MFCC context; units: other, silence, 6 phrase parts
HOP, WIN = 160, 400
SR = 16000
MAX_ROOM_STD = 25.0


def load_noise(extra_dirs=()):
    """Noise beds: the AOP's own low-power mic in a quiet room ($AOPWW_HOME/noise/lpai-*.wav, 3-channel 16 kHz
    captures of the lpai PCM), plus room noise recorded at the start of each voice session (room.npy) when quiet
    enough to match the AOP floor. Coloured noise is always mixed in as well."""
    beds = []
    for f in sorted(glob.glob(os.path.join(HOME, "noise", "lpai-*.wav"))):
        x = sf.read(f, dtype="int16")[0].reshape(-1, 3).astype(np.float32)
        for ch in (0, 2):
            y = x[:, ch] - x[:, ch].mean()
            if y.std() > 0.3:
                beds.append(y)
    for d in extra_dirs:
        p = os.path.join(d, "room.npy")
        if os.path.exists(p):
            y = np.load(p).astype(np.float32)
            y = y - y.mean()
            if len(y) > SR and 0.3 < y.std() <= MAX_ROOM_STD:
                beds.append(y)
    if not beds:                                   # no captures: a quiet synthetic floor
        beds.append(np.random.default_rng(0).standard_normal(SR * 10).astype(np.float32) * 3)
    return beds


def coloured(n, rng):
    kind = rng.integers(3)
    w = rng.standard_normal(n).astype(np.float32)
    if kind == 0:
        return w
    spec = np.fft.rfft(w)
    f = np.arange(len(spec), dtype=np.float32)
    f[0] = 1
    spec /= f ** (0.5 if kind == 1 else 1.0)
    y = np.fft.irfft(spec, n).astype(np.float32)
    return y / (y.std() + 1e-9)


def reverb(x, rng):
    rt60 = rng.uniform(0.15, 0.6)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    ir = (rng.standard_normal(n) * np.exp(-6.9 * t / rt60)).astype(np.float32)
    ir[0] = 1.0 / rng.uniform(0.2, 1.0)            # direct path vs room
    y = fftconvolve(x, ir)[: len(x) + n // 2]
    return y * (np.abs(x).max() / (np.abs(y).max() + 1e-9))


def frame_energy(x):
    n = max(1, (len(x) - WIN) // HOP + 1)
    return np.array([10 * np.log10(np.mean(x[i * HOP:i * HOP + WIN].astype(np.float64) ** 2) + 1) for i in range(n)])


def speech_span(x):
    """First and last sample of the utterance in a clip: frames at least 12 dB over the clip's noise floor and within
    30 dB of its loudest frame; the stretch around the loudest frame, bridging pauses of up to 0.5 s."""
    e = frame_energy(x)
    n = len(e)
    thr = max(e.max() - 30, np.percentile(e, 20) + 12)
    on = e > thr
    peak = int(np.argmax(e))
    lo = hi = peak
    for rng_, setter in ((range(peak - 1, -1, -1), "lo"), (range(peak + 1, n), "hi")):
        gap = 0
        for i in rng_:
            gap = 0 if on[i] else gap + 1
            if gap > 50:
                break
            if on[i]:
                if setter == "lo":
                    lo = i
                else:
                    hi = i
    return lo * HOP, hi * HOP + WIN


def mix(clip, kind, beds, rng, speed=False):
    """One noisy utterance and its per-frame labels: 0 other speech, 1 silence, 2..7 the phrase's six parts."""
    x = clip.astype(np.float32)
    if speed and len(x) > 1 and rng.random() < 0.5:
        factor = rng.uniform(0.75, 1.15)
        n_scaled = max(1, int(round(len(x) * factor)))
        x = np.interp(np.linspace(0, len(x) - 1, n_scaled), np.arange(len(x)), x).astype(np.float32)
    s0, s1 = speech_span(x)
    pre = int(rng.uniform(0.75, 1.6) * SR) if kind == "pos" else int(rng.uniform(0.1, 1.2) * SR)
    post = int(rng.uniform(0.2, 0.8) * SR)
    peak = np.exp(rng.uniform(np.log(100), np.log(25000)))
    x = x * (peak / (np.abs(x).max() + 1e-9))
    if rng.random() < 0.5:
        x = reverb(x, rng)
    n = pre + len(x) + post
    bed = beds[rng.integers(len(beds))]
    reps = int(np.ceil((n + 1) / len(bed))) + 1
    o = rng.integers(len(bed))
    y = np.tile(bed, reps)[o:o + n] * np.exp(rng.uniform(np.log(0.7), np.log(25)))
    if rng.random() < 0.6:
        y += coloured(n, rng) * np.exp(rng.uniform(np.log(0.5), np.log(peak / 3)))
    y[pre:pre + len(x)] += x
    pcm = np.clip(y, -32768, 32767).astype(np.int16)
    n_frames = max(0, (len(pcm) - WIN - 1) // HOP + 1)
    centre = np.arange(n_frames) * HOP + WIN // 2
    lab = np.ones(n_frames, np.int64)
    a, b = pre + s0, pre + s1
    inside = (centre >= a) & (centre < b)
    if kind == "pos":
        lab[inside] = 2 + np.minimum(((centre[inside] - a) * PARTS) // max(b - a, 1), PARTS - 1)
    else:
        lab[inside] = 0
    return pcm, lab, (a, b)


def lead_in(x):
    """A take with its own quiet start repeated in front: the decoder needs a pause before the phrase."""
    return np.concatenate([np.tile(x[:6400], 3), x])
