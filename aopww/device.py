# SPDX-License-Identifier: MIT
"""The machine side: install a model on the AOP (live and at boot), watch detections, test through the speakers.

The kernel's aop_voicetrigger driver offers /dev/aop-voicetrigger. The session service aop-wakeword
(system/aop-wakeword-listen) holds it open with the model in ~/.local/share/aopww/active.bin, or for a live-only
install $XDG_RUNTIME_DIR/aopww/active.bin, and logs one "detection score=..." line per detection. No root, except to
change whether a detection wakes the Mac (sudo -n is tried; when it would ask for a password the command to run is
returned instead).
"""
import glob
import json
import os
import random
import shutil
import struct
import subprocess
import tempfile
import time

from . import common
from .common import TOOL, now

DEV = "/dev/aop-voicetrigger"
USER_DIR = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "aopww")
RUN_DIR = os.path.join(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}", "aopww")
UNIT = "aop-wakeword"


def kernel_interface():
    """True when the kernel offers /dev/aop-voicetrigger."""
    return os.path.exists(DEV)


def listener_unit():
    return UNIT


def _sudo(args, input=None):
    return subprocess.run(["sudo", "-n"] + args, input=input, capture_output=True, text=True)


def can_sudo():
    return _sudo(["true"]).returncode == 0


def _model_dir():
    """Where the model the AOP runs lives: the live-only one first, then the installed one."""
    return RUN_DIR if os.path.exists(os.path.join(RUN_DIR, "active.bin")) else USER_DIR


def active_model():
    """Path of the model file the AOP runs, or None."""
    path = os.path.join(_model_dir(), "active.bin")
    return path if os.path.exists(path) else None


def active():
    try:
        return json.load(open(os.path.join(_model_dir(), "active.json")))
    except (OSError, ValueError):
        return None


def quiet(on):
    """While on, detections still show but the listener runs no action ("Heard", the hook)."""
    f = os.path.join(RUN_DIR, "quiet")
    if on:
        os.makedirs(RUN_DIR, exist_ok=True)
        open(f, "w").close()
    elif os.path.exists(f):
        os.unlink(f)


def is_quiet():
    return os.path.exists(os.path.join(RUN_DIR, "quiet"))


def hold_action():
    """Context for selftest and record: the wake word keeps listening, but fires no action meanwhile."""
    class _Hold:
        def __enter__(self):
            quiet(True)

        def __exit__(self, *exc):
            quiet(False)
    return _Hold()


def _journal_cmd():
    return ["journalctl", "--user", "-u", UNIT, "-o", "short-unix"]


def parse_detection(line):
    """One journal line (short-unix) -> {time, score, start} for a new detection, else None."""
    try:
        t = float(line.split()[0])
    except (IndexError, ValueError):
        return None
    if " detection score=" not in line:
        return None
    f = dict(kv.split("=", 1) for kv in line.split(" detection ", 1)[1].split() if "=" in kv)
    try:
        return {"time": t, "score": round(float(f["score"]), 3), "start": int(f["start"])}
    except (KeyError, ValueError):
        return None


def follow(callback, stop):
    """Calls callback({time, score, start}) for each new detection, as it happens, until stop is set."""
    p = subprocess.Popen(_journal_cmd() + ["-f", "-n", "0"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True)
    try:
        for line in p.stdout:
            if stop.is_set():
                break
            d = parse_detection(line)
            if d:
                callback(d)
    finally:
        p.terminate()


def detections(since="-10min", until=None):
    """New detections between two journal times: [{time, score, start}]."""
    cmd = _journal_cmd() + ["--since", since] + (["--until", until] if until else [])
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [d for d in map(parse_detection, out.splitlines()) if d]


def _listener_says(since, words, timeout=6.0):
    """Waits for the aop-wakeword service to log one of words after since; returns that line or None."""
    end = time.time() + timeout
    while time.time() < end:
        out = subprocess.run(["journalctl", "--user", "-u", "aop-wakeword", "-o", "cat", "--since", f"@{since:.3f}"],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            if any(w in line for w in words):
                return line
        time.sleep(0.3)
    return None


def _swap_user(model, meta, boot):
    """Put the model where the listener reads it and have it load it."""
    d = USER_DIR if boot else RUN_DIR
    os.makedirs(d, exist_ok=True)
    if boot:
        for f in ("active.bin", "active.json"):          # an installed model replaces a live-only one
            if os.path.exists(os.path.join(RUN_DIR, f)):
                os.unlink(os.path.join(RUN_DIR, f))
    shutil.copyfile(model, os.path.join(d, "active.bin.new"))
    os.replace(os.path.join(d, "active.bin.new"), os.path.join(d, "active.bin"))
    with open(os.path.join(d, "active.json"), "w") as f:
        json.dump(meta, f, indent=1)
    t0 = time.time()
    running = subprocess.run(["systemctl", "--user", "is-active", "-q", "aop-wakeword"]).returncode == 0
    subprocess.run(["systemctl", "--user", "reload" if running else "start", "aop-wakeword"],
                   stderr=subprocess.DEVNULL)
    line = _listener_says(t0, ("listening for", "waiting for capture privacy", "not taken", "no model"))
    return {"ok": bool(line and "listening for" in line), "log": [line or "aop-wakeword said nothing"]}


def install(project, boot=True):
    """Give the listener the project's model: at once, and from the next login on unless boot is False."""
    model = project.path("model.bin")
    if not os.path.exists(model):
        raise SystemExit(f"{project.slug} has no model yet: run `aurora-aopww train {project.slug}`")
    with open(project.path("model.json")) as f:
        meta = json.load(f)
    return _install(model, meta, boot)


def install_bundled(slug, boot=True):
    """Give the listener a ready-made wake word shipped with the tool (models/<slug>.bin)."""
    model = os.path.join(common.BUNDLED, slug + ".bin")
    with open(os.path.join(common.BUNDLED, slug + ".json")) as f:
        meta = json.load(f)
    return _install(model, meta, boot)


def read_file(path, phrase=None):
    """A model file from elsewhere (the model library, a friend): checks it is a CBLOB v1 model the AOP takes, and
    returns its details. The phrase comes from --phrase, else from FILE.json or model.json beside it. Standard library
    only, so a downloaded model installs without aurora-aopww's Python environment."""
    with open(path, "rb") as f:
        data = f.read(0xA000 + 1)
    if len(data) != 0xA000 or not data.startswith(b"CBLOBv1\n"):
        raise SystemExit(f"{path}: not a wake word model (a 40 KiB CBLOB v1 file)")
    words = struct.unpack_from("<10I", data, 8)
    if words[0] != 2 or words[1] != 0x30 or not 0 < words[1] < 0xA000:
        raise SystemExit(f"{path}: an unknown CBLOB layout")
    threshold = struct.unpack_from("<f", data, words[1] + 28)[0]
    meta = {}
    base = os.path.splitext(path)[0]
    for side in (base + ".json", os.path.join(os.path.dirname(path) or ".", "model.json")):
        if os.path.exists(side):
            try:
                with open(side) as f:
                    meta = json.load(f)
            except ValueError:
                raise SystemExit(f"{side}: not JSON")
            break
    phrase = phrase or meta.get("phrase")
    if not isinstance(phrase, str) or not phrase.strip():
        raise SystemExit(f"which phrase does {path} listen for? Add --phrase \"...\"")
    keep = {k: meta[k] for k in ("license", "author", "source", "sha256") if isinstance(meta.get(k), str)}
    return dict(keep, phrase=phrase.strip()[:60], threshold=round(threshold, 4), imported=os.path.abspath(path))


def install_file(path, phrase=None, boot=True):
    """Give the listener a model file from elsewhere (read_file)."""
    return _install(path, read_file(path, phrase), boot)


def _install(model, meta, boot):
    if not kernel_interface():
        raise SystemExit(f"{DEV} is missing: this kernel has no aop_voicetrigger driver")
    meta = dict(meta, installed=now())
    r = _swap_user(model, meta, boot)
    return {"installed": r["ok"], "phrase": meta.get("phrase"), "threshold": meta.get("threshold"),
            "boot_default": boot, "arm_log": r["log"]}


def stop(boot=True):
    """Stop the AOP listening now by stopping the listener service; clear the default unless boot is False."""
    previous = active()
    res = subprocess.run(["systemctl", "--user", "stop", UNIT], capture_output=True, text=True)
    removed = []
    targets = [(RUN_DIR, ("active.bin", "active.json", "quiet"))]
    if boot:
        targets.append((USER_DIR, ("active.bin", "active.json")))
    for d, names in targets:
        for name in names:
            path = os.path.join(d, name)
            if os.path.exists(path):
                os.unlink(path)
                removed.append(path)
    listener = subprocess.run(["systemctl", "--user", "is-active", UNIT],
                              capture_output=True, text=True).stdout.strip() or "inactive"
    stopped = listener != "active"
    out = {
        "stopped": stopped,
        "listener": listener,
        "aop_state": aop_state(),
        "cleared_boot_default": boot,
        "removed": removed,
        "previous": previous,
    }
    if not stopped and res.stderr.strip():
        out["error"] = res.stderr.strip()
    return out


def _restart_listener():
    subprocess.run(["systemctl", "--user", "restart", listener_unit()], stderr=subprocess.DEVNULL)


def _read_sysfs(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def capture_privacy(sysfs_mod="/sys/module/capture_privacy/parameters", sysfs_vt=None, sysfs_drm="/sys/class/drm"):
    """Capture privacy policy and live indicator state for the voice trigger and panel."""
    info = {}
    if os.path.isdir(sysfs_mod):
        for k in ("mode", "panel_off", "style", "camera", "uncovered"):
            v = _read_sysfs(os.path.join(sysfs_mod, k))
            if v is not None:
                info[k] = int(v) if k in ("mode", "uncovered") and v.isdigit() else v
    vt_dirs = [sysfs_vt] if sysfs_vt else sorted(glob.glob("/sys/bus/platform/devices/aop_voicetrigger*"))
    for d in vt_dirs:
        if not d:
            continue
        ind = _read_sysfs(os.path.join(d, "capture_privacy_indicator"))
        act = _read_sysfs(os.path.join(d, "capture_active"))
        if ind is not None:
            info["voicetrigger_indicator"] = ind
        if act is not None:
            info["voicetrigger_active"] = act == "1"
        if ind is not None or act is not None:
            break
    for p in sorted(glob.glob(os.path.join(sysfs_drm, "card*-eDP-*", "capture_indicator"))):
        v = _read_sysfs(p)
        if v is not None:
            info["panel_indicator"] = v
            break
    return info or None


def aop_state():
    """Whether the listener has a model loaded: listening, waiting, no model, or off."""
    if not kernel_interface():
        return None
    if subprocess.run(["systemctl", "--user", "is-active", "-q", UNIT]).returncode != 0:
        return "off"
    out = subprocess.run(["journalctl", "--user", "-u", UNIT, "-o", "cat", "-n", "50"],
                         capture_output=True, text=True).stdout.splitlines()
    prefixes = ("listening for", "waiting for capture privacy", "the AOP stopped listening", "no model", "model ")
    last = [l for l in out if l.startswith(prefixes)]
    if not last:
        return "no model"
    if last[-1].startswith("listening for"):
        return "listening"
    if last[-1].startswith(("waiting for capture privacy", "the AOP stopped listening")):
        return "waiting"
    return "no model"


def status():
    def unit(args):
        return subprocess.run(["systemctl"] + args, capture_output=True, text=True).stdout.strip()
    return {
        "interface": DEV if kernel_interface() else f"{DEV} missing (no aop_voicetrigger driver)",
        "active_wake_word": active() or {"phrase": None, "slug": None},
        "aop_state": aop_state(),
        "capture_privacy": capture_privacy(),
        "listener": unit(["--user", "is-active", UNIT]),
        "recent_detections": detections(since="-1h")[-5:],
        "wakes_from_sleep": sleep_wake(),
    }


def _wakeup_file():
    f = glob.glob("/sys/bus/platform/devices/aop_voicetrigger*/power/wakeup")
    return f[0] if f else None


def sleep_wake(on=None):
    """Whether a detection wakes the system from sleep (the device's power/wakeup); with on, sets it (root)."""
    f = _wakeup_file()
    if f is None:
        return None
    if on is not None:
        val = "enabled" if on else "disabled"
        try:
            with open(f, "w") as fh:
                fh.write(val)
        except PermissionError:
            r = _sudo(["tee", f], input=val)
            if r.returncode != 0:
                return {"done": False, "ask_the_owner_to_run": f"echo {val} | sudo tee {f}"}
    with open(f) as fh:
        return fh.read().strip() == "enabled"


def listen(seconds):
    """Wait and return the detections the AOP makes in that time."""
    t0 = time.time()
    time.sleep(seconds)
    return {"seconds": seconds, "detections": detections(since=f"@{t0:.3f}")}


def _sink_volume(v=None):
    if v is None:
        out = subprocess.run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], capture_output=True, text=True).stdout
        try:
            return float(out.split()[1])
        except (IndexError, ValueError):
            return None
    subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{v:.2f}"], stderr=subprocess.DEVNULL)


def selftest(project, n=8, gap=4.0, seed=None, volume=None, sink_volume=0.6, log=print):
    """Plays unseen synthetic takes of the phrase, and as many near misses, through the speakers, and counts what the
    AOP detects. Audible in the room. The wake-word hook is paused meanwhile."""
    from . import synth
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf
    rnd = random.Random(seed if seed is not None else int(time.time()))
    conf = project.cfg.get("confusables") or synth.OTHER_WAKE
    items = [("pos", rnd.choice(synth.variants(project.phrase))) for _ in range(n)] + \
            [("neg", rnd.choice(conf[:10] + synth.OTHER_WAKE[:3])) for _ in range(n)]
    rnd.shuffle(items)
    synth._init()
    tmp = tempfile.mkdtemp(prefix="aopww-selftest-")
    results = []
    old_volume = _sink_volume()
    hold = hold_action()
    hold.__enter__()
    try:
        if sink_volume and old_volume is not None:
            _sink_volume(sink_volume)          # the laptop's mic must hear its own speakers: raised for the test only
        time.sleep(1.5)
        for i, (kind, text) in enumerate(items):
            name, spk, ls, y = synth._synth(rnd, text)
            y = np.concatenate([np.zeros(8000, np.int16), y, np.zeros(8000, np.int16)])
            y48 = resample_poly(y.astype(np.float32), 3, 1)
            y48 = np.clip(y48 * (0.6 * 32767 / (np.abs(y48).max() + 1)), -32768, 32767).astype(np.int16)
            f = os.path.join(tmp, f"{i}.wav")
            sf.write(f, y48, 48000)
            t0 = time.time()
            cmd = ["pw-play"] + (["--volume", str(volume)] if volume else []) + [f]
            subprocess.run(cmd, stderr=subprocess.DEVNULL)
            time.sleep(gap)
            hits = [d["score"] for d in detections(since=f"@{t0 - 0.2:.3f}")]
            results.append({"kind": kind, "text": text, "voice": name, "fired": hits})
            log(f"{kind} {text!r} ({name}): {'FIRED ' + str(hits) if hits else '-'}")
    finally:
        if sink_volume and old_volume is not None:
            _sink_volume(old_volume)
        hold.__exit__(None, None, None)
        shutil.rmtree(tmp, ignore_errors=True)
    pos = [r for r in results if r["kind"] == "pos"]
    neg = [r for r in results if r["kind"] == "neg"]
    return {"tested": project.slug, "boot_default": (active() or {}).get("slug"),
            "wake_word_fired": f"{sum(1 for r in pos if r['fired'])}/{len(pos)}",
            "near_misses_fired": f"{sum(1 for r in neg if r['fired'])}/{len(neg)}",
            "note": "synthetic voices through the laptop speakers into its own mic: a rough check, harder than a "
                    "person in the room", "results": results}


def system_files():
    return os.path.join(TOOL, "system")
