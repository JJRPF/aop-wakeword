# SPDX-License-Identifier: MIT
"""Live audio for the TUI: a microphone reader and a streaming copy of the AOP's decoder.

The scorer is the offline engine fed frame by frame: the same front end, 19-frame context, network and HMM as the AOP,
so the score it shows is what the AOP would compute on this audio (on the AOP's own mic the input differs a little:
it hears the low-power path, before PipeWire's processing).
"""
import collections
import os
import subprocess
import threading

import numpy as np

from . import engine as V

SR = 16000


def lpai_device(asound="/proc/asound"):
    """The ALSA device of the AOP's low-power microphone: the capture PCM whose id is "lpai" (hw:CARD,DEV)."""
    import glob
    for info in sorted(glob.glob(os.path.join(asound, "card*", "pcm*c", "info"))):
        try:
            fields = dict(l.split(": ", 1) for l in open(info).read().splitlines() if ": " in l)
        except OSError:
            continue
        if fields.get("id") == "lpai":
            return f"hw:{fields.get('card', '0')},{fields.get('device', '1')}"
    return "hw:0,1"


class Mic:
    """Reads 16 kHz mono int16 from PipeWire (the default microphone) or from the AOP's low-power PCM (lpai)."""

    def __init__(self, source="pipewire", seconds=12):
        self.source = source
        self.buf = collections.deque(maxlen=seconds * SR // 800)       # blocks of 800 samples (50 ms)
        self.total = 0
        self.lock = threading.Lock()
        self.proc = None
        self.error = None
        self.stop_flag = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _cmd(self):
        if self.source == "lpai":
            # 3 channels is the only format lpai offers; channel 0 is kept. Very quiet (about -75 dBFS in a quiet
            # room), so the TUI shows it with gain.
            return ["arecord", "-q", "-D", lpai_device(), "-f", "S16_LE", "-r", "16000", "-c", "3",
                    "-t", "raw", "-"], 3
        return ["pw-record", "--raw", "--rate", "16000", "--channels", "1", "--format", "s16", "-"], 1

    def _run(self):
        cmd, ch = self._cmd()
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            self.error = str(e)
            return
        block = 800 * 2 * ch
        while not self.stop_flag:
            data = self.proc.stdout.read(block)
            if not data:
                self.error = (self.proc.stderr.read() or b"").decode(errors="replace").strip()[:200] or "mic closed"
                break
            x = np.frombuffer(data[: len(data) // (2 * ch) * 2 * ch], "<i2")
            if ch > 1:
                x = x.reshape(-1, ch)[:, 0]
            with self.lock:
                self.buf.append(x.copy())
                self.total += len(x)

    def latest(self, n):
        with self.lock:
            blocks = list(self.buf)
        if not blocks:
            return np.zeros(0, np.int16)
        x = np.concatenate(blocks)
        return x[-n:]

    def since(self, total_seen):
        """New samples since a total count; returns (samples, new total)."""
        with self.lock:
            total = self.total
            blocks = list(self.buf)
        n = total - total_seen
        if n <= 0 or not blocks:
            return np.zeros(0, np.int16), total
        x = np.concatenate(blocks)
        return x[-min(n, len(x)):], total

    def close(self):
        self.stop_flag = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class StreamScorer:
    """The AOP's first pass, one decoder step every step_skip + 1 frames, on audio pushed in pieces."""

    def __init__(self, blob_bytes):
        self.b = V.Blob(blob_bytes)
        self.fe = V.FrontEnd(self.b)
        self.det = V.Detector(self.b)
        self.frames_in = self.b.dnn.n_in // self.b.n_cep
        self.half = (self.frames_in - 1) // 2
        self.pcm = np.zeros(0, np.float32)
        self.base = 0              # absolute sample index of pcm[0]
        self.next_frame = 0        # absolute index of the next feature frame to compute
        self.feats = collections.deque(maxlen=self.frames_in + 4)
        self.first = None
        self.scores = collections.deque(maxlen=4000)        # (frame, score)
        self.threshold = float(self.b.threshold)

    def push(self, x):
        b = self.b
        self.pcm = np.concatenate([self.pcm, np.asarray(x, np.float32)])
        start = self.next_frame * b.hop - self.base
        avail = (len(self.pcm) - start - b.win - 1) // b.hop + 1
        if avail <= 0:
            return []
        f = self.fe(self.pcm[start:start + (avail - 1) * b.hop + b.win + 1])
        out = []
        for row in f:
            j = self.next_frame
            self.next_frame += 1
            if self.first is None:
                self.first = row
                for _ in range(self.half):
                    self.feats.append(row)
            self.feats.append(row)
            t = j - self.half                                # centre frame of the window now complete
            if t < 0 or t % (b.step_skip + 1):
                continue
            ctx = np.concatenate(list(self.feats)[-self.frames_in:])
            sc = self.det.step(b.dnn(ctx))
            if sc is not None:
                self.scores.append((t, sc))
                out.append((t, sc))
        keep = self.next_frame * b.hop - self.base
        self.pcm = self.pcm[keep:]
        self.base += keep
        return out


def spectrogram(x, cols, rows, n_fft=512, hop=160):
    """(rows, cols) log power, rows mel-spaced from 8 kHz (top) to 0, cols in time."""
    x = np.asarray(x, np.float32)
    if len(x) < n_fft:
        return np.full((rows, cols), -1.0)
    n = (len(x) - n_fft) // hop + 1
    idx = np.arange(n)[:, None] * hop + np.arange(n_fft)[None, :]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(60), mel(8000), rows + 1) / 2595) - 1)
    k = np.clip((edges / 8000 * (n_fft // 2)).astype(int), 1, n_fft // 2)
    bands = np.stack([S[:, k[i]:max(k[i + 1], k[i] + 1)].mean(1) for i in range(rows)], 1)   # (n, rows)
    tcols = np.linspace(0, n, cols + 1).astype(int)
    img = np.stack([bands[tcols[c]:max(tcols[c + 1], tcols[c] + 1)].max(0) for c in range(cols)], 1)  # (rows, cols)
    return 10 * np.log10(img + 1e-3)[::-1]


def level_db(x):
    if len(x) == 0:
        return -120.0, -120.0
    xf = x.astype(np.float64)
    rms = np.sqrt(np.mean(xf ** 2))
    return 20 * np.log10(rms / 32768 + 1e-9), 20 * np.log10(np.abs(xf).max() / 32768 + 1e-9)


def follow_detections(callback, stop):
    """Calls callback({time, score, start}) for each new detection the AOP makes (see device.follow)."""
    from . import device
    device.follow(callback, stop)
