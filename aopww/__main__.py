# SPDX-License-Identifier: MIT
"""aurora-aopww (alias: aopww): make a wake word for a Mac's AOP ("Always-on" Processor) under Aurora Linux, and run it. Tested on J414s.

Every command prints its result on stdout (--json for JSON; progress goes to stderr) and exits non-zero on failure,
so an agent can drive the whole thing. The usual path:

  aurora-aopww build "Hey Aurora" --install     new + synth + train + install, in one go (about 35 min; --background)
  aurora-aopww record hey-aurora                the owner says it 30 times (opens a terminal on the desktop)
  aurora-aopww build hey-aurora --install       train again with the owner's takes included
  aurora-aopww status                           what the AOP is running; recent detections
  aurora-aopww stop                             stop the AOP listening now (and clear the default)
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

from . import common
from .common import Log, Project, create_project, emit, list_projects


def cmd_new(a):
    from . import synth
    p, made = create_project(a.phrase)
    if made or a.refresh_confusables:
        conf = synth.confusables(a.phrase)
        p.cfg["confusables"] = list(dict.fromkeys((a.confusable or []) + conf))
        p.save()
    elif a.confusable:
        p.cfg["confusables"] = list(dict.fromkeys(a.confusable + p.cfg["confusables"]))
        p.save()
    return {"name": p.slug, "phrase": p.phrase, "created": made, "dir": p.dir, "keys": p.cfg["keys"],
            "confusables": p.cfg["confusables"]}


def _not_combined(p, what):
    if p.members:
        raise SystemExit(f"{p.slug} is a combined wake word ({', '.join(p.members)}): {what} one of its members")


def cmd_combine(a):
    """One AOP model that fires on several wake words (the AOP runs one model at a time)."""
    p, made = common.create_combined(a.names, a.name)
    have = _count(p)
    return {"name": p.slug, "phrase": p.phrase, "members": p.members, "created": made, "clips": have,
            "next": f"aurora-aopww build {p.slug} --install --background",
            "note": "the AOP reports a detection without saying which phrase it was"}


def cmd_synth(a):
    from . import synth
    p = Project(a.name)
    _not_combined(p, "synthesise for")
    log = Log(p.path("synth.log"))
    p.set_state(step="synth", phase="generating", error=None)
    r = synth.generate(p, a.pos, a.neg, workers=a.workers, seed=a.seed, log=log)
    p.set_state(phase="done")
    return dict(r, name=p.slug, clips_total=_count(p))


def _count(p):
    c = {"pos": 0, "neg": 0}
    for d in p.data_dirs("tts"):
        for line in open(os.path.join(d, "index.jsonl")):
            k = json.loads(line).get("kind")
            if k in c:
                c[k] += 1
    return c


def cmd_link(a):
    p = Project(a.name)
    for d in a.dirs:
        d = os.path.abspath(os.path.expanduser(d))
        if not os.path.exists(os.path.join(d, "index.jsonl")):
            raise SystemExit(f"{d} has no index.jsonl")
        if d not in p.cfg["linked"][a.kind]:
            p.cfg["linked"][a.kind].append(d)
    p.save()
    return {"name": p.slug, "linked": p.cfg["linked"]}


def cmd_record(a):
    from . import record
    p = Project(a.name)
    _not_combined(p, "record")
    try:
        plan = record.Plan(takes=a.takes, minutes=a.minutes)
    except ValueError as e:
        raise SystemExit(f"aurora-aopww record: {e}")
    if a.here:
        return record.session_here(p, plan, a.source, out=a.out, style=a.style)
    return record.session(p, plan, a.source, wait=not a.no_wait, timeout=a.timeout, style=a.style)


def cmd_train(a):
    from . import train
    p = Project(a.name)
    log = Log(p.path("train.log"))
    p.set_state(step="train", phase="starting", error=None, progress=0)
    try:
        out, report = train.run(p, steps=a.steps, seed=a.seed, owner_copies=a.owner_copies,
                                max_fa_per_hour=a.max_fa_per_hour, threads=a.threads, log=log, state=p.set_state)
    except BaseException as e:
        p.set_state(phase="failed", error=repr(e))
        raise
    meta = train.choose(p, out)
    p.set_state(phase="done", progress=1, model=meta)
    report = {k: v for k, v in report.items() if k not in ("sweep", "sweep_columns")}
    return dict(report, run_dir=out, model=p.path("model.bin"))


def cmd_use(a):
    from . import train
    p = Project(a.name)
    run = a.run or (p.runs() or [None])[-1]
    if a.model:
        return train.import_model(p, a.model, a.threshold, note=a.note or "")
    if not run:
        raise SystemExit("no runs: train first")
    return train.choose(p, p.path("runs", str(run)), a.threshold)


def cmd_install(a):
    from . import device
    if not a.name:
        raise SystemExit("which wake word? (aurora-aopww list)")
    if a.name.endswith(".bin") and os.path.isfile(a.name):
        return device.install_file(a.name, getattr(a, "phrase", None), boot=not a.live_only)
    s = common.slug(a.name)
    if s not in list_projects() and s in common.bundled():
        return device.install_bundled(s, boot=not a.live_only)
    return device.install(Project(a.name), boot=not a.live_only)


def cmd_stop(a):
    from . import device
    return device.stop(boot=not a.live_only)


def cmd_status(a):
    from . import device
    if a.name:
        p = Project(a.name)
        out = {"name": p.slug, "phrase": p.phrase, "state": p.state(), "clips": _count(p),
               "voice_sessions": [os.path.basename(d) for d in p.data_dirs("voice")], "runs": p.runs()}
        if os.path.exists(p.path("model.json")):
            out["model"] = json.load(open(p.path("model.json")))
        out["armed_now"] = (device.active() or {}).get("slug") == p.slug
        units = subprocess.run(["systemctl", "--user", "list-units", "--plain", "--no-legend", "--state=active",
                                f"aopww-build-{p.slug}-*"], capture_output=True, text=True).stdout.split()
        out["background_build"] = units[0] if units else None
        if out["state"].get("step") == "synth":
            out["synth"] = common.synth_progress(p)
        ph = out["state"].get("phase")
        if not units and ph not in (None, "done", "failed") and out["state"].get("step") in ("build", "synth", "train"):
            out["state"]["phase"] = f"stopped while {ph} (see {common.HOME}/build-{p.slug}.log)"
        return out
    return dict(device.status(), wake_words=list_projects())


def cmd_report(a):
    p = Project(a.name)
    run = a.run or (p.runs() or [None])[-1]
    if not run:
        raise SystemExit("no runs yet")
    r = json.load(open(p.path("runs", str(run), "report.json")))
    if not a.full:
        keep = [s for s in r["sweep"] if s[0] in {round(r["threshold"] + d, 2) for d in (-0.2, -0.1, 0, 0.1, 0.2)}]
        r = dict(r, sweep=keep)
    return r


def cmd_sleep_wake(a):
    from . import device
    if not device.kernel_interface():
        raise SystemExit("sleep-wake needs the kernel's /dev/aop-voicetrigger (aop_voicetrigger driver)")
    r = device.sleep_wake(None if a.state is None else a.state == "on")
    return r if isinstance(r, dict) else {"wakes_from_sleep": r}


def cmd_listen(a):
    from . import device
    return device.listen(a.seconds)


def cmd_selftest(a):
    from . import device
    p = Project(a.name) if a.name else None
    if p is None:
        act = device.active()
        if not act:
            raise SystemExit("no aurora-aopww wake word is armed")
        p = Project(act["slug"])
    return device.selftest(p, n=a.n, seed=a.seed, volume=a.volume, sink_volume=a.sink_volume, log=Log())


def cmd_build(a):
    """new (if needed) -> synth (if short of clips) -> train -> install (if asked)."""
    if a.background:
        args = [x for x in sys.argv[1:] if x != "--background"]
        slug = common.slug(a.phrase)
        running = subprocess.run(["systemctl", "--user", "list-units", "--plain", "--no-legend", "--state=active",
                                  f"aopww-build-{slug}-*"], capture_output=True, text=True).stdout.split()
        if running:
            return {"started": False, "name": slug, "error": f"a build of {slug} is already running: {running[0]}",
                    "poll": f"aurora-aopww status {slug} --json"}
        os.makedirs(common.HOME, exist_ok=True)
        logf = os.path.join(common.HOME, f"build-{slug}.log")
        cmd = ["systemd-run", "--user", "--unit", f"aopww-build-{slug}-{int(time.time())}", "--collect",
               "-p", f"MemoryMax={a.memory}", "-p", "MemorySwapMax=0", "-p", "Nice=10", "--setenv", f"AOPWW_HOME={common.HOME}",
               "bash", "-c", f"exec {shlex.quote(os.path.join(common.TOOL, 'bin', 'aurora-aopww'))} "
                             f"{' '.join(shlex.quote(x) for x in args)} --json > {shlex.quote(logf)} 2>&1"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return {"started": r.returncode == 0, "name": slug, "log": logf, "unit": cmd[3],
                "poll": f"aurora-aopww status {slug} --json", "error": r.stderr.strip() if r.returncode else None}
    from . import synth as S
    from . import train as T  # noqa: F401  (fails before the long synth if torch is missing)
    phrase = a.phrase
    if phrase in list_projects():
        p = Project(phrase)
    else:
        info = cmd_new(argparse.Namespace(phrase=phrase, confusable=a.confusable, refresh_confusables=False))
        p = Project(info["name"])
    log = Log(p.path("build.log"))
    p.set_state(step="build", phase="started", error=None)
    have = _count(p)
    if p.members and (have["pos"] < a.pos or have["neg"] < a.neg):
        short = [m for m in p.members if min(_count(Project(m)).values()) < 1000]
        if short:
            p.set_state(step="build", phase="failed", error=f"members without clips: {', '.join(short)}")
            raise SystemExit(f"build these first: {', '.join(short)}")
    elif have["pos"] < a.pos or have["neg"] < a.neg:
        p.set_state(step="synth", phase="generating")
        S.generate(p, max(0, a.pos - have["pos"]), max(0, a.neg - have["neg"]), workers=a.workers, log=log)
    res = cmd_train(argparse.Namespace(name=p.slug, steps=a.steps, seed=a.seed, owner_copies=30,
                                       max_fa_per_hour=a.max_fa_per_hour, threads=a.threads))
    out = {"name": p.slug, "phrase": p.phrase, "train": res}
    if a.install:
        from . import device
        out["install"] = device.install(p, boot=True)
    p.set_state(step="build", phase="done")
    return out


def cmd_list(a):
    projects = list_projects()
    out = []
    for s in projects:
        p = Project(s)
        m = json.load(open(p.path("model.json"))) if os.path.exists(p.path("model.json")) else None
        out.append({"name": s, "phrase": p.phrase, "model": m, "state": p.state().get("phase")})
    ready = [{"name": s, "phrase": m.get("phrase"), "model": m, "ready_made": True}
             for s, m in common.bundled().items() if s not in projects]
    return {"home": common.HOME, "wake_words": out + ready}


def cmd_tui(a):
    from . import tui
    tui.main(a.source)
    return {}


def cmd_setup(a):
    """Python environment, Piper voices, and (with --system) the scripts and services on this machine."""
    msgs = []
    venv = os.path.join(common.HOME, "venv")
    if a.voices_from:
        os.makedirs(common.VOICES, exist_ok=True)
        for f in os.listdir(a.voices_from):
            if f.endswith((".onnx", ".onnx.json")) and not os.path.exists(os.path.join(common.VOICES, f)):
                os.symlink(os.path.join(os.path.abspath(a.voices_from), f), os.path.join(common.VOICES, f))
        msgs.append(f"voices linked from {a.voices_from}")
    sh = os.path.join(common.TOOL, "setup.sh")
    r = subprocess.run(["bash", sh] + (["--system"] if a.system else []),
                       env=dict(os.environ, AOPWW_HOME=common.HOME, AOPWW_VOICES=common.VOICES))
    if r.returncode:
        raise SystemExit("setup failed")
    sudo = subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0
    return {"home": common.HOME, "venv": venv, "voices": sorted(f for f in os.listdir(common.VOICES)
                                                                if f.endswith(".onnx")),
            "system": a.system, "sudo_without_password": sudo, "notes": msgs}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aurora-aopww", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help):
        s = sub.add_parser(name, help=help, description=help)
        s.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
        s.set_defaults(fn=fn)
        return s

    s = add("setup", cmd_setup, "create the Python environment and download the Piper voices")
    s.add_argument("--system", action="store_true", help="also install the AOP scripts and services (sudo)")
    s.add_argument("--voices-from", help="link Piper voices from this directory instead of downloading")

    s = add("new", cmd_new, "start a wake word: its phrase and the near misses it must ignore (found automatically)")
    s.add_argument("phrase")
    s.add_argument("--confusable", action="append", help="another phrase it must not fire on (repeatable)")
    s.add_argument("--refresh-confusables", action="store_true")

    s = add("synth", cmd_synth, "generate synthetic speech: the phrase, its near misses, other speech")
    s.add_argument("name")
    s.add_argument("--pos", type=int, default=6000)
    s.add_argument("--neg", type=int, default=6000)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--seed", type=int)

    s = add("combine", cmd_combine, "one model for several wake words: the AOP then fires on any of them")
    s.add_argument("names", nargs="+", help="two or more wake words (phrases or names) that have clips")
    s.add_argument("--name", help="its name (default: the members' names joined)")

    s = add("link", cmd_link, "use clips made elsewhere (directories with index.jsonl + .npy)")
    s.add_argument("name")
    s.add_argument("kind", choices=["tts", "voice"])
    s.add_argument("dirs", nargs="+")

    s = add("record", cmd_record, "record the owner saying the wake word (and some near misses), checked take by take")
    s.add_argument("name")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--takes", type=int, help="how many takes (default 30, about 4 min)")
    g.add_argument("--minutes", type=float, help="record for this long instead: as many takes as fit")
    s.add_argument("--source", help="PipeWire source (default: the default microphone)")
    s.add_argument("--style", help="how to say every wake-word take, e.g. 'quickly, no pause after Hey' (default: a mix)")
    s.add_argument("--here", action="store_true", help="run in this terminal (default when there is one)")
    s.add_argument("--out", help=argparse.SUPPRESS)
    s.add_argument("--no-wait", action="store_true", help="open the session and return at once")
    s.add_argument("--timeout", type=int, default=1800)

    s = add("train", cmd_train, "train a model on all clips and the owner's takes; pick its threshold")
    s.add_argument("name")
    s.add_argument("--steps", type=int, default=40000, help="first-pass steps (total is 1.75x); 40000 takes about 11 min on the M2 Pro")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--owner-copies", type=int, default=30)
    s.add_argument("--max-fa-per-hour", type=float, default=30.0,
                   help="false alarms per hour allowed on the test stream (mostly near misses: real use is far "
                        "lower); sets the threshold")
    s.add_argument("--threads", type=int)

    s = add("use", cmd_use, "make a run (or a model file) the wake word's model, optionally at another threshold")
    s.add_argument("name")
    s.add_argument("--run")
    s.add_argument("--threshold", type=float)
    s.add_argument("--model", help="import this CBLOB model file instead")
    s.add_argument("--note")

    s = add("install", cmd_install, "put a wake word (yours, a ready-made one from aurora-aopww list, or a FILE.bin) "
                                    "on the AOP now and make it the default")
    s.add_argument("name", nargs="?", help="a wake word, or a model file (FILE.bin) from elsewhere")
    s.add_argument("--phrase", help="with a model file: the phrase it listens for, when no FILE.json says")
    s.add_argument("--live-only", action="store_true", help="arm it now, until logout or reboot; keep the default")

    s = add("stop", cmd_stop, "stop the AOP listening now and clear the default")
    s.add_argument("--live-only", action="store_true", help="stop until logout or reboot; keep the default")

    s = add("status", cmd_status, "what the AOP is running, or where a wake word's build stands")
    s.add_argument("name", nargs="?")

    s = add("sleep-wake", cmd_sleep_wake, "whether the wake word wakes the Mac from sleep (default on)")
    s.add_argument("state", nargs="?", choices=["on", "off"])

    s = add("report", cmd_report, "a run's test results")
    s.add_argument("name")
    s.add_argument("--run")
    s.add_argument("--full", action="store_true")

    s = add("listen", cmd_listen, "wait and list the AOP's detections")
    s.add_argument("--seconds", type=float, default=20)

    s = add("selftest", cmd_selftest, "play synthetic takes through the speakers and count detections (audible)")
    s.add_argument("name", nargs="?")
    s.add_argument("-n", type=int, default=8)
    s.add_argument("--seed", type=int)
    s.add_argument("--volume", type=float, help="stream volume for pw-play")
    s.add_argument("--sink-volume", type=float, default=0.6,
                   help="speaker volume during the test (restored after); 0 leaves it as it is")

    s = add("build", cmd_build, "everything from a phrase: new, synth, train (and --install)")
    s.add_argument("phrase", help="the phrase, or the name of an existing wake word")
    s.add_argument("--install", action="store_true")
    s.add_argument("--background", action="store_true", help="run detached (systemd-run); poll with status")
    s.add_argument("--pos", type=int, default=6000)
    s.add_argument("--neg", type=int, default=6000)
    s.add_argument("--steps", type=int, default=40000)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--threads", type=int)
    s.add_argument("--max-fa-per-hour", type=float, default=30.0)
    s.add_argument("--confusable", action="append")
    s.add_argument("--memory", default="16G", help="memory cap for --background")

    s = add("list", cmd_list, "the wake words made so far, and any ready-made ones")

    s = add("tui", cmd_tui, "live view (level, waveform, spectrogram, decoder score, detections) and builds")
    s.add_argument("--source", choices=["pipewire", "lpai"], default="pipewire",
                   help="microphone shown: PipeWire's default, or the AOP's low-power PCM")

    a = ap.parse_args(argv)
    try:
        res = a.fn(a)
    except SystemExit as e:
        if isinstance(e.code, str):
            emit({"error": e.code}, a.json)
            sys.exit(1)
        raise
    if a.cmd == "tui":
        return
    emit(res, a.json)
    if isinstance(res, dict) and (res.get("installed") is False or res.get("started") is False
                                  or res.get("stopped") is False):
        sys.exit(2)


if __name__ == "__main__":
    main()
