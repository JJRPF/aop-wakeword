# SPDX-License-Identifier: MIT
"""The second check: the AOP's detection scored again on the CPU, on the low-power microphone's own audio.

The AOP runs the model on its low-power input and reports a detection. The listener keeps the last seconds of that
microphone (the lpai capture PCM) while the Mac is awake, and when a detection comes it runs the same model here, in
full precision, on each channel of the audio around it. The detection stands when at least two channels (the only
one, on a mono microphone) reach the model's threshold plus a margin.

The window runs from seconds before the detection, so that the detector has its lead-in, but only scores from its
last `recent` seconds count: a phrase earlier in the window (a wake word just before, then a false detection on what
followed it) does not let a later detection pass.

The engine decides on every (step_skip + 1)th frame, so where a window starts changes which frames it scores: each
channel is scored at every frame phase and keeps its best.

Needs numpy (aopww.engine).
"""
import numpy as np

from . import engine as V

RECENT = 3.0


def channel_score(blob, x, recent=None):
    """The best score of the model on one channel (int16 samples, 16 kHz), over every frame phase; with `recent`,
    only scores from the last `recent` seconds count."""
    x = np.ascontiguousarray(x, np.int16)
    best = -1e30
    for k in range(blob.step_skip + 1):
        part = x[k * blob.hop:]
        if len(part) < blob.win + blob.hop:
            break
        since = 0
        if recent is not None:
            since = max(0, int((len(part) / blob.sample_rate - recent) * blob.frames_per_second()))
        best = max(best, V.run(blob, part, since=since)[0])
    return float(best)


def second_pass(blob, frames, margin=0.0, recent=RECENT):
    """Scores (one per channel) of int16 frames shaped (samples, channels), and whether the detection stands. Only
    scores from the last `recent` seconds of the frames count."""
    frames = np.asarray(frames, np.int16)
    if frames.ndim == 1:
        frames = frames[:, None]
    scores = [channel_score(blob, frames[:, c], recent) for c in range(frames.shape[1])]
    need = min(2, len(scores))
    passed = sum(s >= blob.threshold + margin for s in scores) >= need
    return scores, passed
