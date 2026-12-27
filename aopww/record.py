# SPDX-License-Identifier: MIT
"""The owner's voice: a short prompted session in a terminal, checked take by take.

Each session is project/voice/<time>/: room.npy (a few seconds of the room, used as a noise bed), take-NN.npy and
index.jsonl (the same format as the synthetic clips), session.json (the checks, and what the AOP did on each take
if this wake word's model was armed). Recordings stay on this machine: never commit them.
"""
import glob
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

from .audio import SR, frame_energy, speech_span
from .common import TOOL, now
from .synth import OTHER_WAKE, SENTENCES

STYLES = ["normal voice", "normal voice", "normal voice", "quietly", "a bit louder", "quickly", "slowly",
          "turned away from the screen", "from about 2 m away", "casually, as if mid-task"]
TAKE_S = 3.6


def prompts(project, n, rnd):
    n_pos = round(n * 2 / 3)
    pos = [("pos", project.phrase, STYLES[i % len(STYLES)]) for i in range(n_pos)]
    conf = (project.cfg.get("confusables") or [])[:8]
    pool = conf + [x for x in OTHER_WAKE[:4]] + rnd.sample(SENTENCES, 4)
    rnd.shuffle(pool)
    neg = [("neg", t, "normal voice") for t in (pool * 3)[:n - n_pos]]
    out = pos + neg
    rnd.shuffle(out)
    return out


def check(x, kind):
    """Problems with one take, for a redo: silence, clipping, cut off, or not one short phrase."""
    peak = int(np.abs(x).max()) if len(x) else 0
    if peak < 300:
        return "too quiet or nothing said"
    if peak >= 32700:
        return "clipped (too loud)"
    e = frame_energy(x)
    if e.max() - np.percentile(e, 20) < 15:
        return "speech not clearly above the room noise"
    a, b = speech_span(x)
    if a < 0.08 * SR:
        return "started too early (before SPEAK NOW)"
    if b > len(x) - 0.08 * SR:
        return "cut off at the end"
    if kind == "pos" and not (0.3 * SR <= b - a <= 2.2 * SR):
        return f"phrase {((b - a) / SR):.1f} s long: expected one phrase"
    return None


def _record(path, seconds, source):
    cmd = ["timeout", f"{seconds}", "pw-record", "--rate", str(SR), "--channels", "1", "--format", "s16"]
    if source:
        cmd += ["--target", source]
    subprocess.run(cmd + [path], stderr=subprocess.DEVNULL)
    x, sr = sf.read(path, dtype="int16")
    return x if x.ndim == 1 else x[:, 0]


def _aop_reports(since, until):
    """Scores of the new detections the AOP made between two times (unix seconds)."""
    from . import device
    return [d["score"] for d in device.detections(since=f"@{since:.3f}", until=f"@{until:.3f}")]


def session_here(project, n, source=None, seed=None, out=None):
    """The interactive part, run in a terminal the owner sees."""
    rnd = random.Random(seed)
    out = out or project.path("voice", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    takes = prompts(project, n, rnd)
    live = _armed_is(project)
    tmp = tempfile.mkdtemp(prefix="aopww-")
    w = sys.stdout.write
    os.system("clear")
    w(f"""
  Recording your voice for the wake word "{project.phrase}": {len(takes)} takes, about {len(takes) * 7 // 60 + 1} min.

  First, 6 seconds of quiet so the model learns your room.
  Then for each take the words and how to say them appear, then  >>> SPEAK NOW <<<  for 3 seconds.
  Say exactly what is shown, once. Some takes are NOT the wake word: say those as shown too.
  Takes that come out wrong (too quiet, cut off...) are asked again at the end.  Ctrl-C stops.

  Saving to {out}
""")
    try:
        input("  Press Enter to start... ")
    except EOFError:
        pass
    from . import device
    hold = device.hold_action()
    hold.__enter__()
    results = []
    try:
        w("\n  Quiet please...\n")
        sys.stdout.flush()
        room = _record(os.path.join(tmp, "room.wav"), 6, source)
        np.save(os.path.join(out, "room.npy"), room[SR // 2:])
        queue = list(enumerate(takes, 1))
        redo = []
        for attempt in (0, 1):
            for i, (kind, text, style) in (queue if attempt == 0 else redo):
                os.system("clear")
                tag = "" if attempt == 0 else "   (again)"
                w(f"\n  Take {i} of {len(takes)}{tag}\n\n  Say:   \033[1m{text}\033[0m\n  How:   {style}\n\n")
                sys.stdout.flush()
                time.sleep(1.6)
                w("  \033[1;32m>>> SPEAK NOW <<<\033[0m\n")
                sys.stdout.flush()
                t0 = time.time()
                x = _record(os.path.join(tmp, f"take-{i:02d}.wav"), TAKE_S, source)
                problem = check(x, kind)
                fired = _aop_reports(t0 - 0.5, time.time() + 1.5) if live else None
                np.save(os.path.join(out, f"take-{i:02d}.npy"), x)
                rec = {"take": i, "kind": kind, "text": text, "style": style, "problem": problem,
                       "peak": int(np.abs(x).max()), "aop_fired": fired, "attempt": attempt + 1}
                results = [r for r in results if r["take"] != i] + [rec]
                w(f"  {'ok' if not problem else 'hmm: ' + problem}\n")
                sys.stdout.flush()
                if problem and attempt == 0:
                    redo.append((i, (kind, text, style)))
                time.sleep(0.6)
            if not redo:
                break
            if attempt == 0:
                os.system("clear")
                w(f"\n  {len(redo)} take(s) to say again.\n")
                time.sleep(2)
    except KeyboardInterrupt:
        w("\n  Stopped.\n")
    finally:
        hold.__exit__(None, None, None)
        shutil.rmtree(tmp, ignore_errors=True)     # the takes are kept in `out` only
    results.sort(key=lambda r: r["take"])
    with open(os.path.join(out, "index.jsonl"), "w") as f:
        for r in results:
            if not r["problem"]:
                f.write(json.dumps({"file": f"take-{r['take']:02d}.npy", "kind": r["kind"], "text": r["text"],
                                    "style": r["style"], "voice": "owner"}) + "\n")
    summary = summarize(project, out, results, live)
    json.dump(summary, open(os.path.join(out, "session.json"), "w"), indent=1)
    os.system("clear")
    w(f"\n  Done: {summary['usable']} of {summary['takes']} takes usable. Thank you! You can close this window.\n")
    sys.stdout.flush()
    time.sleep(3)
    return summary


def summarize(project, out, results, live):
    pos = [r for r in results if r["kind"] == "pos" and not r["problem"]]
    neg = [r for r in results if r["kind"] == "neg" and not r["problem"]]
    s = {"session": out, "finished": now(), "takes": len(results),
         "usable": sum(1 for r in results if not r["problem"]),
         "problems": [{"take": r["take"], "text": r["text"], "problem": r["problem"]} for r in results if r["problem"]],
         "armed_model_was_this_word": live}
    if live:
        s["aop_live"] = {"wake_word_fired": f"{sum(1 for r in pos if r['aop_fired'])}/{len(pos)}",
                         "others_fired": f"{sum(1 for r in neg if r['aop_fired'])}/{len(neg)}",
                         "missed": [r["style"] for r in pos if not r["aop_fired"]],
                         "false": [r["text"] for r in neg if r["aop_fired"]]}
    s["takes_detail"] = results
    return s


def _armed_is(project):
    from . import device
    return (device.active() or {}).get("slug") == project.slug


def _hypr_exec(cmd):
    """Run a command on the user's Hyprland desktop (Lua or classic config)."""
    run_dir = f"/run/user/{os.getuid()}/hypr"
    sigs = sorted(glob.glob(os.path.join(run_dir, "*")), key=os.path.getmtime, reverse=True)
    for sig in sigs:
        env = dict(os.environ, HYPRLAND_INSTANCE_SIGNATURE=os.path.basename(sig))
        for args in (["hyprctl", "eval", f"hl.exec_cmd({json.dumps(cmd)})"], ["hyprctl", "dispatch", "exec", cmd]):
            r = subprocess.run(args, env=env, capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip() == "ok":
                return True
    return False


def session(project, n, source=None, here=False, wait=True, timeout=1800):
    """Run a session. From an agent (no terminal), open one on the owner's desktop and wait for it."""
    if here or sys.stdin.isatty():
        return session_here(project, n, source)
    out = project.path("voice", time.strftime("%Y%m%d-%H%M%S"))
    cmd = f"{shlex.quote(os.path.join(TOOL, 'bin', 'aurora-aopww'))} record {shlex.quote(project.slug)} --here --takes {n} " \
          f"--out {shlex.quote(out)}" + (f" --source {shlex.quote(source)}" if source else "")
    term = "xdg-terminal-exec" if subprocess.run(["which", "xdg-terminal-exec"], capture_output=True).returncode == 0 \
        else "foot"
    if not _hypr_exec(f"{term} {cmd}"):
        return {"opened": False, "error": "could not open a terminal on the desktop",
                "ask_the_owner_to_run": cmd}
    res = {"opened": True, "session": out, "command": cmd}
    if not wait:
        return res
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = os.path.join(out, "session.json")
        if os.path.exists(p):
            s = json.load(open(p))
            s.pop("takes_detail", None)
            return dict(res, **s)
        time.sleep(2)
    return dict(res, error=f"no finished session after {timeout} s (the owner may not have started it)")
