# SPDX-License-Identifier: MIT
"""Paths, projects and progress shared by the aurora-aopww commands.

A project is one wake word: $AOPWW_HOME/projects/<slug>/ holding project.json (the phrase and its settings),
state.json (what the last step did, for agents to poll), tts/ (synthetic speech), voice/ (the owner's recordings,
local only), runs/<n>/ (trained models) and model.bin (the chosen model).
"""
import datetime
import json
import os
import re
import sys

HOME = os.environ.get("AOPWW_HOME", os.path.expanduser("~/.local/share/aopww"))
TOOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))         # this checkout (or its install)
VOICES = os.environ.get("AOPWW_VOICES", os.path.join(HOME, "voices"))
BUNDLED = os.environ.get("AOPWW_MODELS", os.path.join(TOOL, "models"))     # ready-made wake words, if bundled

# Words that open a wake phrase without carrying it ("Hey" in "Hey Aurora"): a negative may contain these freely.
OPENERS = {"hey", "hi", "hello", "ok", "okay", "yo", "oh", "o", "dear", "hiya", "heya"}


def slug(phrase):
    s = re.sub(r"[^a-z0-9]+", "-", phrase.lower()).strip("-")
    if not s:
        raise SystemExit(f"cannot make a name from {phrase!r}")
    return s


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def key_words(phrase):
    """The words that make the phrase its own: a negative containing one would be labelled against itself."""
    words = re.findall(r"[a-z']+", phrase.lower())
    keys = [w for w in words if w not in OPENERS]
    return keys or words


class Project:
    def __init__(self, name):
        self.slug = slug(name)
        self.dir = os.path.join(HOME, "projects", self.slug)
        if not os.path.exists(os.path.join(self.dir, "project.json")):
            raise SystemExit(f"no wake word {self.slug!r}: make it with `aurora-aopww new \"<phrase>\"` "
                             f"(have: {', '.join(list_projects()) or 'none'})")
        self.cfg = json.load(open(os.path.join(self.dir, "project.json")))

    @property
    def phrase(self):
        return self.cfg["phrase"]

    def path(self, *p):
        return os.path.join(self.dir, *p)

    def save(self):
        tmp = self.path("project.json.tmp")
        json.dump(self.cfg, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path("project.json"))

    def state(self):
        try:
            return json.load(open(self.path("state.json")))
        except (OSError, ValueError):
            return {}

    def set_state(self, **kw):
        s = self.state()
        s.update(kw, updated=now())
        tmp = self.path("state.json.tmp")
        json.dump(s, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path("state.json"))

    def data_dirs(self, kind):
        """Directories of clips: kind 'tts' (synthetic) or 'voice' (owner). Own subdirectories plus linked ones."""
        own = os.path.join(self.dir, kind)
        dirs = sorted(os.path.join(own, d) for d in os.listdir(own)) if os.path.isdir(own) else []
        dirs += self.cfg.get("linked", {}).get(kind, [])
        # A combined wake word trains on its members' clips, read live so new takes count.
        for m in self.members:
            dirs += [d for d in Project(m).data_dirs(kind) if d not in dirs]
        return [d for d in dirs if os.path.exists(os.path.join(d, "index.jsonl"))]

    @property
    def members(self):
        """For a combined wake word: the member wake words' names. Empty for an ordinary one."""
        return self.cfg.get("members", [])

    @property
    def phrases(self):
        return self.cfg.get("phrases") or [self.phrase]

    def runs(self):
        r = self.path("runs")
        return sorted((d for d in os.listdir(r) if d.isdigit()), key=int) if os.path.isdir(r) else []


def create_project(phrase, confusables=None):
    s = slug(phrase)
    d = os.path.join(HOME, "projects", s)
    if os.path.exists(os.path.join(d, "project.json")):
        return Project(phrase), False
    os.makedirs(d, exist_ok=True)
    cfg = {"phrase": phrase, "slug": s, "created": now(), "keys": key_words(phrase),
           "confusables": confusables or [], "linked": {"tts": [], "voice": []}}
    json.dump(cfg, open(os.path.join(d, "project.json"), "w"), indent=1)
    return Project(phrase), True


def create_combined(names, name=None):
    """One model for several phrases: their clips together, each phrase's six parts on the same six units, so the
    AOP's single keyword path fires on any of them. It does not say which one was said."""
    members = [Project(n) for n in dict.fromkeys(names)]
    if len(members) < 2:
        raise SystemExit("a combined wake word needs two or more wake words")
    for m in members:
        if m.members:
            raise SystemExit(f"{m.slug} is itself combined: name its members instead")
    phrases = [m.phrase for m in members]
    s = slug(name or " ".join(m.slug for m in members))
    d = os.path.join(HOME, "projects", s)
    os.makedirs(d, exist_ok=True)
    keys = list(dict.fromkeys(k for m in members for k in m.cfg["keys"]))
    conf = list(dict.fromkeys(c for m in members for c in m.cfg.get("confusables", [])))
    prev = json.load(open(os.path.join(d, "project.json"))) if os.path.exists(os.path.join(d, "project.json")) else {}
    cfg = {"phrase": " / ".join(phrases), "slug": s, "created": prev.get("created", now()), "keys": keys,
           "confusables": conf, "linked": {"tts": [], "voice": []}, "members": [m.slug for m in members],
           "phrases": phrases}
    json.dump(cfg, open(os.path.join(d, "project.json"), "w"), indent=1)
    return Project(s), not prev


GEN_RE = re.compile(r"^(\d\d:\d\d:\d\d) generating (\d+) positives and (\d+) negatives with (\d+) workers "
                    r"\(batch (\d+)\)")


def synth_progress(project):
    """The latest speech generation of a wake word, read from its log and its clip files (so it works for any
    running build): clips done of the total, rate, time left, and the clip written last. None if there is none."""
    best = None
    for f in ("build.log", "synth.log"):
        p = project.path(f)
        if not os.path.exists(p):
            continue
        with open(p, errors="replace") as fh:
            for line in fh:
                m = GEN_RE.match(line)
                if m:
                    t = datetime.datetime.fromtimestamp(os.path.getmtime(p))
                    hh, mm, ss = map(int, m.group(1).split(":"))
                    started = t.replace(hour=hh, minute=mm, second=ss, microsecond=0)
                    if started > t:                         # the log line is from the day before
                        started -= datetime.timedelta(days=1)
                    cand = (started, int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)))
                    if best is None or cand[0] > best[0]:
                        best = cand
    if not best:
        return None
    started, n_pos, n_neg, workers, batch = best
    done = {"pos": 0, "neg": 0}
    last, last_t = None, 0
    for w in range(workers):
        idx = project.path("tts", f"b{batch}-w{w}", "index.jsonl")
        if not os.path.exists(idx):
            continue
        with open(idx) as fh:
            lines = fh.read().splitlines()
        for l in lines:
            try:
                k = json.loads(l).get("kind")
            except ValueError:
                continue
            if k in done:
                done[k] += 1
        mt = os.path.getmtime(idx)
        if lines and mt > last_t:
            try:
                last, last_t = json.loads(lines[-1]), mt
            except ValueError:
                pass
    total = n_pos + n_neg
    n = done["pos"] + done["neg"]
    secs = max(1.0, (datetime.datetime.now() - started).total_seconds())
    rate = n / secs
    left = (total - n) / rate if rate > 0 and n < total else 0
    return {"started": started.isoformat(timespec="seconds"), "batch": batch, "workers": workers,
            "total": total, "done": n, "pos": [done["pos"], n_pos], "neg": [done["neg"], n_neg],
            "progress": round(n / total, 4) if total else 1.0, "clips_per_s": round(rate, 2),
            "seconds_left": round(left), "finished": n >= total,
            "last_clip": {k: last.get(k) for k in ("kind", "text", "voice", "speaker", "speed")} if last else None}


def bundled():
    """Ready-made wake words shipped with the tool: {slug: model.json}, each beside its <slug>.bin."""
    out = {}
    if os.path.isdir(BUNDLED):
        for f in sorted(os.listdir(BUNDLED)):
            s, ext = os.path.splitext(f)
            if ext == ".json" and os.path.exists(os.path.join(BUNDLED, s + ".bin")):
                try:
                    with open(os.path.join(BUNDLED, f)) as fh:
                        out[s] = json.load(fh)
                except ValueError:
                    continue
    return out


def list_projects():
    p = os.path.join(HOME, "projects")
    return sorted(d for d in os.listdir(p) if os.path.exists(os.path.join(p, d, "project.json"))) \
        if os.path.isdir(p) else []


class Log:
    """Prints progress to stderr (stdout carries the JSON result) and appends it to a file."""
    def __init__(self, path=None, quiet=False):
        self.f = open(path, "a") if path else None
        self.quiet = quiet

    def __call__(self, *m):
        s = " ".join(str(x) for x in m)
        if not self.quiet:
            print(s, file=sys.stderr, flush=True)
        if self.f:
            self.f.write(f"{datetime.datetime.now():%H:%M:%S} {s}\n")
            self.f.flush()


def emit(obj, as_json):
    """The command's result: JSON on stdout for agents, or a short readable form."""
    if as_json:
        print(json.dumps(obj, indent=1, default=str))
        return
    for k, v in obj.items():
        if isinstance(v, (dict, list)):
            v = json.dumps(v, default=str)
        print(f"{k}: {v}")
