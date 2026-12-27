# SPDX-License-Identifier: MIT
"""Train a wake word's first-pass model in the shape the AOP runs, test it with the AOP's own decoder, pack it.

Units: 0 = other speech (the reference), 1 = silence, 2..7 = six parts of the phrase (equal-time at first, then
realigned by the network). Network: 19 x 13 MFCC context -> 5 sigmoid layers of 32 -> 8 log posteriors, int8.
"""
import json
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import blob as cblob
from . import common
from . import engine as V
from .audio import COEFFS, FRAMES, HOP, N_UNITS, PARTS, lead_in, load_noise, mix, speech_span

HALF = FRAMES // 2
HMM_PART_DUR = 2.5


# ---------------------------------------------------------------- data set
class Utterances:
    def __init__(self):
        self.feats, self.labels, self.kinds = [], [], []

    def add(self, f, lab, kind):
        self.feats.append(f)
        self.labels.append(lab)
        self.kinds.append(kind)

    def build(self):
        self.offsets = np.cumsum([0] + [len(f) for f in self.feats])
        self.F = np.concatenate(self.feats).astype(np.float32)
        self.Y = np.concatenate(self.labels)
        lens = [len(f) for f in self.feats]
        starts = np.repeat(self.offsets[:-1], lens)
        ends = np.repeat(self.offsets[1:] - 1, lens)
        # the AOP repeats the first frame at the start of a stream; the end of a clip is post-speech noise
        self.win_idx = np.clip(np.arange(len(self.F))[:, None] + np.arange(-HALF, HALF + 1)[None, :],
                               starts[:, None], ends[:, None]).astype(np.int32)

    def windows(self, idx):
        return self.F[self.win_idx[idx]].reshape(len(idx), -1)


def add_clips(u, rows, beds, fe, rng, copies, speed=False):
    for r, path in rows:
        clip = np.load(path)
        if r["kind"] == "pos":
            a, b = speech_span(clip)
            if b - a < 0.3 * 16000:                      # broken synthesis or a missed take: no phrase in it
                continue
        for _ in range(copies[r["kind"]]):
            pcm, lab, _ = mix(clip, r["kind"], beds, rng, speed=speed)
            f = fe(pcm)
            n = min(len(f), len(lab))
            u.add(f[:n], lab[:n], r["kind"])


# ---------------------------------------------------------------- network
def fq_act(x):
    return x + (torch.round(x * 255) / 255 - x).detach()


def fq_w(w, per_row):
    s = (w.abs().amax(1, keepdim=True) if per_row else w.abs().max()).clamp_min(1e-8) / 127
    return w + (torch.round(w / s).clamp(-127, 127) * s - w).detach()


class Net(nn.Module):
    def __init__(self, lo, hi):
        super().__init__()
        self.register_buffer("lo", torch.tensor(np.tile(lo, FRAMES), dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(np.tile(hi, FRAMES), dtype=torch.float32))
        self.lin = nn.ModuleList([nn.Linear(FRAMES * COEFFS, 32)] + [nn.Linear(32, 32) for _ in range(4)]
                                 + [nn.Linear(32, N_UNITS)])
        self.quant = False

    def forward(self, x):
        h = ((x - self.lo) / (self.hi - self.lo)).clamp(0, 1)
        for i, l in enumerate(self.lin):
            h = F.linear(fq_act(h), fq_w(l.weight, per_row=(i == 0)), l.bias) if self.quant else l(h)
            if i < len(self.lin) - 1:
                h = torch.sigmoid(h)
        return F.log_softmax(h, -1)


def fit(net, u, steps, rng, lr, kw_frac, quant=False, log=print, progress=None, batch=1024):
    net.quant = quant
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    kw = np.nonzero(u.Y >= 2)[0]
    rest = np.nonzero(u.Y < 2)[0]
    n_kw = int(round(batch * kw_frac))
    for step in range(steps):
        idx = np.concatenate([rng.choice(kw, n_kw), rng.choice(rest, batch - n_kw)])
        loss = F.nll_loss(net(torch.from_numpy(u.windows(idx))), torch.from_numpy(u.Y[idx]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            log(f"step {step} loss {loss.item():.3f}")
            if progress:
                progress(step, loss.item())
    # class frequencies in the training draws: kw_frac phrase frames spread over the parts, the rest by count
    counts = np.bincount(u.Y[rest], minlength=2)[:2].astype(np.float64)
    prior = np.full(N_UNITS, kw_frac / PARTS)
    prior[:2] = (1 - kw_frac) * counts / counts.sum()
    return np.log(prior)


@torch.no_grad()
def realign(net, u):
    """Re-split each positive's phrase frames into the six parts by the best monotonic path; each part keeps at
    least a third of an even share (without that floor, parts collapse to one frame)."""
    net.quant = False
    changed = 0
    for k, kind in enumerate(u.kinds):
        if kind != "pos":
            continue
        a, b = u.offsets[k], u.offsets[k + 1]
        lab = u.Y[a:b]
        fr = np.nonzero(lab >= 2)[0]
        if len(fr) < PARTS:
            continue
        lp = net(torch.from_numpy(u.windows(np.arange(a, b)[fr]))).numpy()[:, 2:2 + PARTS]
        T = len(fr)
        m = max(1, T // (PARTS * 3))
        S = PARTS * m
        lps = np.repeat(lp, m, axis=1)
        D = np.full((T, S), -np.inf)
        B = np.zeros((T, S), np.int64)
        D[0, 0] = lps[0, 0]
        loops = (np.arange(S) % m) == m - 1
        for t in range(1, T):
            stay = np.where(loops, D[t - 1], -np.inf)
            move = np.concatenate([[-np.inf], D[t - 1, :-1]])
            B[t] = (move > stay).astype(np.int64)
            D[t] = np.maximum(stay, move) + lps[t]
        q = S - 1
        if not np.isfinite(D[T - 1, q]):
            continue
        new = np.zeros(T, np.int64)
        for t in range(T - 1, -1, -1):
            new[t] = q // m + 2
            q -= B[t, q]
        changed += int((new != lab[fr]).sum())
        lab[fr] = new
    return changed


# ---------------------------------------------------------------- evaluation with the AOP's own decoder
def stream_step_scores(blob, pcm):
    b = V.Blob(blob)
    feats = V.FrontEnd(b)(pcm)
    det = V.Detector(b)
    out = []
    for t, x in V.contexts(feats, b.dnn.n_in // feats.shape[1]):
        if t % (b.step_skip + 1):
            continue
        sc = det.step(b.dnn(x))
        if sc is not None:
            out.append((t, sc))
    return out


def evaluate(steps, spans, thr, refractory_frames=50):
    """A fire from a phrase's start to 1 s after its end is a hit; any other fire is a false alarm."""
    hit, fa, last = set(), 0, -10**9
    frames = [(a // HOP, (b + 16000) // HOP) for a, b in spans]
    for t, sc in steps:
        if sc > thr and t - last > refractory_frames:
            last = t
            k = next((i for i, (a, b) in enumerate(frames) if a <= t <= b), None)
            if k is None:
                fa += 1
            else:
                hit.add(k)
    return len(hit), fa


def set_threshold(blob, thr):
    """The decoder block keeps the threshold and the early threshold at 0x4c and 0x50."""
    import struct
    d = bytearray(blob)
    struct.pack_into("<2f", d, 0x30 + 28, thr, thr + 0.12)
    return bytes(d)


# ---------------------------------------------------------------- the whole run
def read_rows(dirs, drop_keys=()):
    rows = []
    for d in dirs:
        for line in open(os.path.join(d, "index.jsonl")):
            r = json.loads(line)
            p = os.path.join(d, r["file"])
            if r.get("kind") not in ("pos", "neg") or not os.path.exists(p):
                continue
            if r["kind"] == "neg" and any(k in r["text"].lower() for k in drop_keys):
                continue          # holds the phrase's own word: its frames would be labelled against the phrase
            rows.append((r, p))
    return rows


def run(project, steps=40000, seed=7, owner_copies=30, kw_frac=0.1, max_fa_per_hour=30.0, threads=None,
        log=print, state=None):
    state = state or (lambda **k: None)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads or max(1, (os.cpu_count() or 2) - 1))
    keys = [k.lower() for k in project.cfg["keys"]]
    tts_dirs, voice_dirs = project.data_dirs("tts"), project.data_dirs("voice")
    rows = read_rows(tts_dirs, keys)
    rng.shuffle(rows)
    pos = [x for x in rows if x[0]["kind"] == "pos"]
    neg = [x for x in rows if x[0]["kind"] == "neg"]
    if len(pos) < 200 or len(neg) < 300:
        raise SystemExit(f"too little speech ({len(pos)} positives, {len(neg)} negatives): run `aurora-aopww synth` first")
    n_tp, n_tn = max(60, len(pos) // 10), max(150, len(neg) // 10)
    test_pos, train_pos, test_neg, train_neg = pos[:n_tp], pos[n_tp:], neg[:n_tn], neg[n_tn:]
    owner = read_rows(voice_dirs, keys)
    owner_train = [x for i, x in enumerate(owner) if i % 4 != 3]
    owner_test = [x for i, x in enumerate(owner) if i % 4 == 3]
    log(f"clips: train {len(train_pos)} pos {len(train_neg)} neg, test {len(test_pos)} pos {len(test_neg)} neg; "
        f"owner takes: train {len(owner_train)}, held out {len(owner_test)}")

    n = 1 + max([int(r) for r in project.runs()] or [0])
    out = project.path("runs", str(n))
    os.makedirs(out)
    state(step="train", run=n, phase="building features", progress=None, loss=None, loss_history=[],
          seconds_left=None, train_started=common.now())
    beds = load_noise(voice_dirs)
    fe = V.FrontEnd(cblob.frontend_params())
    t0 = time.time()
    u = Utterances()
    add_clips(u, train_pos + train_neg, beds, fe, rng, {"pos": 3, "neg": 1}, speed=True)
    add_clips(u, owner_train, beds, fe, rng, {"pos": owner_copies, "neg": max(1, owner_copies // 3)}, speed=False)
    u.build()
    log(f"train frames {len(u.F)} (built in {time.time() - t0:.0f}s), by unit {np.bincount(u.Y).tolist()}")
    lo = np.floor(np.percentile(u.F, 0.5, 0))
    hi = np.ceil(np.percentile(u.F, 99.5, 0))

    net = Net(lo, hi)
    total = steps + steps // 2 + steps // 4
    phases = [("pass 1", steps, 2e-3, max(kw_frac, 0.2), False, 0),
              ("pass 2", steps // 2, 1e-3, kw_frac, False, steps),
              ("quantised", steps // 4, 3e-4, kw_frac, True, steps + steps // 2)]
    log_prior = None
    t_fit = time.time()
    hist = []
    for name, n_steps, lr, kf, quant, base in phases:
        def prog(s, loss, base=base, name=name):
            done = base + s
            hist.append(round(loss, 3))
            left = (time.time() - t_fit) / done * (total - done) if done else None
            state(phase=f"training ({name})", progress=round(done / total, 3), loss=round(loss, 3),
                  loss_history=hist[-80:], step_now=done, steps_total=total,
                  seconds_left=round(left + 60) if left is not None else None)   # + about a minute of testing
        log_prior = fit(net, u, n_steps, rng, lr, kf, quant=quant, log=log, progress=prog)
        if not quant:
            log("realigned frames", realign(net, u))

    pos_k = [k for k in range(len(u.kinds)) if u.kinds[k] == "pos"]
    part_frames = [float(np.mean([np.sum(u.Y[u.offsets[k]:u.offsets[k + 1]] == p + 2) for k in pos_k]))
                   for p in range(PARTS)]
    log("mean frames per part", np.round(part_frames, 1).tolist())
    layers = [(l.weight.detach().numpy().astype(np.float64), l.bias.detach().numpy().astype(np.float64))
              for l in net.lin]
    net_bytes = cblob.network(lo, hi, layers, log_prior)
    hmm_bytes = cblob.hmm([(1, 1.001)] * 8 + [(p + 2, HMM_PART_DUR) for p in range(PARTS)])
    probe = cblob.pack(net_bytes, hmm_bytes, threshold=0.0)

    # test: held-out positives among held-out negatives in one continuous recording, decoded as the AOP decodes it
    state(phase="testing", progress=1.0, seconds_left=60)
    trng = np.random.default_rng(seed + 1000)
    pieces = [("pos", p, r["text"]) for r, p in test_pos] + [("neg", p, "") for _, p in test_neg]
    phrases = project.phrases
    pkeys = [[k for k in common.key_words(ph)] for ph in phrases]
    stream, spans, span_phrase, at = [], [], [], 0
    for i in trng.permutation(len(pieces)):
        kind, p, text = pieces[i]
        pcm, _, (s0, s1) = mix(np.load(p), kind, beds, trng)
        if kind == "pos":
            spans.append((at + s0, at + s1))
            t = text.lower()
            span_phrase.append(next((ph for ph, ks in zip(phrases, pkeys) if any(k in t for k in ks)), phrases[0]))
        stream.append(pcm)
        at += len(pcm)
    stream = np.concatenate(stream)
    hours = len(stream) / 16000 / 3600
    scores = stream_step_scores(probe, stream)
    sweep = []
    for thr in np.arange(0.4, 4.0, 0.05):
        hit, fa = evaluate(scores, spans, thr)
        sweep.append([round(float(thr), 2), round(hit / len(spans), 3), fa, round(fa / hours, 1)])
    ok = [s for s in sweep if s[3] <= max_fa_per_hour]
    thr = ok[0][0] if ok else sweep[-1][0]
    zero = next((s for s in sweep if s[2] == 0), sweep[-1])
    chosen = next(s for s in sweep if s[0] == thr)
    by_phrase = {}
    if len(phrases) > 1:                                  # a combined wake word: each phrase's own recall
        for ph in phrases:
            sp = [sp for sp, x in zip(spans, span_phrase) if x == ph]
            if sp:
                by_phrase[ph] = {"test_clips": len(sp), "recall": round(evaluate(scores, sp, thr)[0] / len(sp), 3)}
                log(f"{ph}: recall {by_phrase[ph]['recall']:.3f} on {len(sp)} held-out clips")
    log(f"threshold {thr:.2f}: recall {chosen[1]:.3f}, {chosen[3]:.1f} false alarms per hour of near misses and "
        f"speech; no false alarms from {zero[0]:.2f} (recall {zero[1]:.3f})")

    owner_scores = []
    bb = V.Blob(probe)
    for r, p in owner_test:
        sc = float(V.run(bb, lead_in(np.load(p)))[0])
        owner_scores.append({"kind": r["kind"], "text": r["text"], "style": r.get("style", ""), "score": round(sc, 3)})
        log(f"owner held-out {r['kind']} {r['text']!r} ({r.get('style', '')}): {sc:.2f}")
    op = [s["score"] for s in owner_scores if s["kind"] == "pos"]
    on = [s["score"] for s in owner_scores if s["kind"] == "neg"]

    model = cblob.pack(net_bytes, hmm_bytes, threshold=thr)
    open(os.path.join(out, "model.bin"), "wb").write(model)
    open(os.path.join(out, "probe.bin"), "wb").write(probe)
    torch.save({"state": net.state_dict(), "lo": lo, "hi": hi, "log_prior": log_prior}, os.path.join(out, "net.pt"))
    report = {
        "phrase": project.phrase, "run": n, "steps": steps, "seed": seed, "seconds": round(time.time() - t0),
        "clips": {"train_pos": len(train_pos), "train_neg": len(train_neg), "test_pos": len(test_pos),
                  "test_neg": len(test_neg), "owner_train": len(owner_train), "owner_test": len(owner_test)},
        "frames_per_part": [round(x, 1) for x in part_frames],
        "test_hours": round(hours, 3), "threshold": thr, "recall": chosen[1], "false_alarms_per_hour": chosen[3],
        "zero_fa": {"threshold": zero[0], "recall": zero[1]},
        "phrases": phrases, "recall_by_phrase": by_phrase,
        "owner_held_out": owner_scores,
        "owner_recall": round(float(np.mean([s > thr for s in op])), 3) if op else None,
        "owner_neg_fires": int(np.sum([s > thr for s in on])) if on else None,
        "sweep": sweep, "sweep_columns": ["threshold", "recall", "false_alarms", "false_alarms_per_hour"],
    }
    rec = chosen[1]
    report["verdict"] = ("good" if rec >= 0.75 else "usable" if rec >= 0.5 else
                         "weak: more clips (synth), the owner's voice (record) or more steps")
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    return out, report


def choose(project, run_dir, threshold=None):
    """Make a run the project's model (project/model.bin + model.json), optionally at another threshold."""
    report = json.load(open(os.path.join(run_dir, "report.json")))
    blob = open(os.path.join(run_dir, "model.bin"), "rb").read()
    if threshold is not None:
        blob = set_threshold(blob, threshold)
        row = min(report["sweep"], key=lambda s: abs(s[0] - threshold))
        report = dict(report, threshold=threshold, recall=row[1], false_alarms_per_hour=row[3])
    open(project.path("model.bin.tmp"), "wb").write(blob)
    os.replace(project.path("model.bin.tmp"), project.path("model.bin"))
    meta = {"phrase": project.phrase, "phrases": project.phrases, "slug": project.slug, "run": report["run"], "threshold": report["threshold"],
            "recall": report["recall"], "false_alarms_per_hour": report["false_alarms_per_hour"]}
    json.dump(meta, open(project.path("model.json"), "w"), indent=1)
    return meta


def import_model(project, path, threshold=None, note=""):
    """Bring in a model trained elsewhere (e.g. the research runs) as the project's model."""
    blob = open(path, "rb").read()
    b = V.Blob(blob)                                   # parses, or fails here rather than on the AOP
    if threshold is not None:
        blob = set_threshold(blob, threshold)
    open(project.path("model.bin"), "wb").write(blob)
    meta = {"phrase": project.phrase, "slug": project.slug, "run": None, "imported": os.path.abspath(path),
            "threshold": threshold if threshold is not None else round(float(b.threshold), 3), "note": note}
    json.dump(meta, open(project.path("model.json"), "w"), indent=1)
    if os.path.isdir(os.path.dirname(path)):
        for f in ("report.json",):
            src = os.path.join(os.path.dirname(path), f)
            if os.path.exists(src):
                shutil.copy(src, project.path("imported-" + f))
    return meta
