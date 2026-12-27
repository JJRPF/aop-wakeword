# SPDX-License-Identifier: MIT
"""aurora-aopww tui: watch the wake word work, test it, and build new ones.

Tabs:
  Live        armed wake word, AOP state, mic level and waveform, spectrogram, the decoder's score against the
              threshold (the AOP's first pass run on the same audio), every detection the AOP reports, counts
  Wake words  every wake word with its model and test results; build, train, install, threshold, record, selftest
  Builds      background builds with progress, and the build log
  Log         what the TUI ran and what it said
"""
import collections
import datetime
import json
import os
import subprocess
import threading
import time

import numpy as np
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (DataTable, Footer, Header, Input, Label, ProgressBar, RichLog, Static, TabbedContent,
                             TabPane)

from . import common, device
from .common import Project, list_projects
from .stream import Mic, StreamScorer, follow_detections, level_db, spectrogram

AOPWW = os.path.join(common.TOOL, "bin", "aurora-aopww")
SPEC_COLORS = ["#0b0d17", "#1b1f4a", "#2c2f7a", "#47308f", "#6a2c8f", "#8f2b7d", "#b5355f", "#d64f3b", "#ec7a1c",
               "#f6ad1b", "#f9dc5c", "#fdfbd4"]


LOSS_AVG_N = 10      # loss readings in the TUI's running average


def run_cli(*args, timeout=None):
    r = subprocess.run([AOPWW, *args, "--json"], capture_output=True, text=True, timeout=timeout,
                       stdin=subprocess.DEVNULL)
    try:
        return json.loads(r.stdout), r.stderr
    except ValueError:
        return {"error": (r.stdout + r.stderr).strip()[-400:]}, r.stderr


# ---------------------------------------------------------------- drawing
def draw_wave(x, width, height, gain=1.0):
    """Peak waveform, mirrored around the middle row; full scale = 32768 / gain."""
    t = Text()
    if len(x) < width or width < 4:
        return Text("waiting for audio..." if len(x) == 0 else "")
    cols = np.array_split(np.abs(x.astype(np.float32)) * gain, width)
    peaks = np.array([c.max() / 32768 for c in cols]).clip(0, 1)
    half = height / 2
    blocks = " ▁▂▃▄▅▆▇█"
    for r in range(height):
        line = Text()
        for p in peaks:
            amp = np.sqrt(p) * half                        # sqrt: quiet speech still visible
            dist = abs((r + 0.5) - half)
            fill = amp - dist + 0.5
            ch = "█" if fill >= 1 else (blocks[int(fill * 8)] if fill > 0 else " ")
            colour = "#f9dc5c" if p > 0.9 else "#6cc1a5"
            line.append(ch, colour)
        t.append(line)
        if r < height - 1:
            t.append("\n")
    return t


def draw_spec(img):
    """Two image rows per text row with half blocks. Dark = the room's noise floor, bright = 45 dB above it."""
    if img is None or img.size == 0:
        return Text("")
    lo = float(np.median(img)) + 3
    hi = max(lo + 45, float(img.max()))
    v = ((img - lo) / max(hi - lo, 1e-6)).clip(0, 1)
    idx = (v * (len(SPEC_COLORS) - 1)).astype(int)
    t = Text()
    for r in range(0, idx.shape[0] - 1, 2):
        for c in range(idx.shape[1]):
            t.append("▀", f"{SPEC_COLORS[idx[r, c]]} on {SPEC_COLORS[idx[r + 1, c]]}")
        if r < idx.shape[0] - 2:
            t.append("\n")
    return t


def draw_score(scores, threshold, width, height, fires=(), lo=-3.0, hi=3.0):
    """Score per decoder step (newest right), threshold dashed, AOP detections marked on the bottom row."""
    t = Text()
    vals = [s for _, s in scores][-width:]
    vals = [None] * (width - len(vals)) + vals
    frames = [f for f, _ in scores][-width:]
    frames = [None] * (width - len(frames)) + frames
    fire_cols = set()
    for f in fires:
        for c, fr in enumerate(frames):
            if fr is not None and abs(fr - f) <= 7:
                fire_cols.add(c)
    span = hi - lo
    row_of = lambda v: int(round((hi - min(max(v, lo), hi)) / span * (height - 1)))
    thr_row = row_of(threshold)
    for r in range(height):
        for c, v in enumerate(vals):
            if v is not None and row_of(v) == r:
                t.append("●", "bold #f6ad1b" if v > threshold else "#8ab4f8")
            elif r == thr_row:
                t.append("╌", "#d64f3b")
            else:
                t.append(" ")
        label = f" {hi - r * span / (height - 1):+.1f}" if r in (0, height - 1, thr_row) else ""
        if r == thr_row:
            label = f" {threshold:.2f} threshold"
        t.append(label, "dim")
        t.append("\n")
    for c in range(width):
        t.append("▲" if c in fire_cols else " ", "bold #ec7a1c")
    t.append(" AOP fired", "dim")
    return t


def meter(db, width, lo=-80.0, hi=0.0):
    v = (db - lo) / (hi - lo)
    n = int(max(0.0, min(1.0, v)) * width)
    colour = "#6cc1a5" if db < -12 else ("#f6ad1b" if db < -3 else "#d64f3b")
    t = Text("█" * n, colour)
    t.append("░" * (width - n), "#333344")
    return t


def project_report(p):
    """The latest run's report, or the research report saved when a model was imported (normalised)."""
    runs = p.runs()
    try:
        if runs:
            return json.load(open(p.path("runs", runs[-1], "report.json")))
        r = json.load(open(p.path("imported-report.json")))
        m = json.load(open(p.path("model.json")))
        h = r["stream_hours"]
        sweep = [[round(t, 2), round(rec, 3), fa, round(fa / h, 1)] for t, rec, fa in r["sweep"]]
        thr = m.get("threshold", r["threshold"])
        row = min(sweep, key=lambda x: abs(x[0] - thr))
        return {"run": "imported", "threshold": thr, "recall": row[1], "false_alarms_per_hour": row[3],
                "verdict": "-", "seconds": "-", "test_hours": round(h, 2), "sweep": sweep}
    except (OSError, ValueError, KeyError):
        return None


# ---------------------------------------------------------------- modals
class Ask(ModalScreen):
    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]
    DEFAULT_CSS = """
    Ask { align: center middle; }
    Ask > Vertical { width: 70; height: auto; border: round $accent; padding: 1 2; background: $panel; }
    """

    def __init__(self, prompt, value=""):
        super().__init__()
        self.prompt, self.value = prompt, value

    def compose(self):
        with Vertical():
            yield Label(self.prompt)
            yield Input(value=self.value)

    @on(Input.Submitted)
    def done(self, e):
        self.dismiss(e.value.strip() or None)


def _count_all(p):
    """The clips the training will read: all there now, plus what the running generation has still to make."""
    n = 0
    for d in p.data_dirs("tts"):
        with open(os.path.join(d, "index.jsonl")) as fh:
            n += sum(1 for _ in fh)
    sp = common.synth_progress(p)
    return (n + (sp["total"] - sp["done"] if sp else 0),)


# ---------------------------------------------------------------- the app
class AopwwTui(App):
    TITLE = "aurora-aopww"
    CSS = """
    #live-top { height: 3; }
    .box { border: round #3a3f58; padding: 0 1; }
    #status { width: 1fr; }
    #counts { width: 46; }
    #levels { height: 5; }
    #wave { height: 9; }
    #spec { height: 12; }
    #score { height: 13; }
    #dets { height: 1fr; min-height: 6; }
    #ww-table { height: auto; max-height: 14; }
    #ww-detail { height: 1fr; }
    #builds { height: auto; max-height: 32; }
    #buildlog { height: 1fr; }
    """
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("space", "freeze", "Freeze"),
        Binding("s", "source", "Mic source"),
        Binding("m", "hook", "Hook on/off"),
        Binding("plus,equals_sign", "thr(0.05)", "Thr +"),
        Binding("minus", "thr(-0.05)", "Thr -"),
        Binding("a", "apply_thr", "Apply thr"),
        Binding("n", "new", "New wake word"),
        Binding("b", "build", "Build/train"),
        Binding("i", "install", "Install"),
        Binding("x", "stop_listening", "Stop listening"),
        Binding("r", "record", "Record voice"),
        Binding("t", "selftest", "Selftest (t again: stop)"),
        Binding("left_square_bracket", "vol(-0.05)", "Vol -", show=False),
        Binding("right_square_bracket", "vol(0.05)", "Vol +", show=False),
    ]

    def __init__(self, source="pipewire"):
        super().__init__()
        self.source = source
        self.mic = None
        self.scorer = None
        self.scorer_key = None
        self.seen = 0
        self.frozen = False
        self.started = time.time()
        self.detections = collections.deque(maxlen=200)
        self.det_frames = collections.deque(maxlen=50)
        self.stop = threading.Event()
        self.view_thr = None
        self.active = None
        self.aop_state = "?"
        self.listener = "?"
        self.today = 0
        self.best_recent = -99.0
        self.selected = None
        self._cpu_seen, self._prog_seen, self._loss_seen = {}, {}, {}
        self.selftest_proc = None

    # ---- layout
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with TabbedContent(initial="live"):
            with TabPane("Live", id="live"):
                with Horizontal(id="live-top"):
                    yield Static(id="status", classes="box")
                    yield Static(id="counts", classes="box")
                yield Static(id="levels", classes="box")
                yield Static(id="wave", classes="box")
                yield Static(id="spec", classes="box")
                yield Static(id="score", classes="box")
                yield DataTable(id="dets")
            with TabPane("Wake words", id="words"):
                yield DataTable(id="ww-table", cursor_type="row")
                yield Static(id="ww-detail", classes="box")
            with TabPane("Builds", id="builds-tab"):
                yield Static(id="builds", classes="box")
                yield ProgressBar(id="build-progress", total=100, show_eta=False)
                yield RichLog(id="buildlog", wrap=True, markup=False)
            with TabPane("Log", id="log-tab"):
                yield RichLog(id="log", wrap=True, markup=True)
        yield Footer()

    def on_mount(self):
        d = self.query_one("#dets", DataTable)
        d.add_columns("time", "AOP score", "decoder here", "wake word")
        d.border_title = "Detections"
        w = self.query_one("#ww-table", DataTable)
        w.add_columns("name", "phrase", "armed", "threshold", "recall", "FA/h", "owner takes", "clips", "state")
        for i, t in (("#levels", "Levels"), ("#wave", "Waveform"), ("#spec", "Spectrogram (mel, 0-8 kHz)"),
                     ("#score", "Decoder score (the AOP's first pass on this audio)"), ("#builds", "Builds"),
                     ("#ww-detail", "Details")):
            self.query_one(i).border_title = t
        self.start_mic()
        threading.Thread(target=follow_detections, args=(self.on_detection, self.stop), daemon=True).start()
        self.refresh_status()
        self.refresh_words()
        self.set_interval(0.1, self.tick)
        self.set_interval(5, self.refresh_status)
        self.set_interval(4, self.refresh_words)
        self.set_interval(2, self.refresh_builds)
        self.log_line("[b]aurora-aopww tui[/b] started. Keys: space freeze, s mic source, m hook on/off, +/- threshold "
                      "view, a apply threshold, n new, b build, i install, x stop listening, r record, t selftest, "
                      "[ ] speaker volume")

    def log_line(self, msg):
        self.query_one("#log", RichLog).write(f"[dim]{datetime.datetime.now():%H:%M:%S}[/dim] {msg}")

    # ---- audio
    def start_mic(self):
        if self.mic:
            self.mic.close()
        self.mic = Mic(self.source)
        self.seen = 0

    def ensure_scorer(self):
        path = device.active_model()
        if path is None:
            if self.scorer is not None or self.scorer_key is not None or self.view_thr is not None:
                self.scorer = None
                self.scorer_key = None
                self.view_thr = None
            return
        try:
            key = (path, os.path.getmtime(path))
        except OSError:
            return
        if key != self.scorer_key:
            try:
                self.scorer = StreamScorer(open(path, "rb").read())
                self.scorer_key = key
                self.view_thr = self.scorer.threshold
                self.seen = self.mic.total if self.mic else 0
                self.log_line(f"decoder loaded from {path} (threshold {self.scorer.threshold:.2f})")
            except Exception as e:                       # a model the engine cannot read: show no score
                self.scorer = None
                self.log_line(f"[red]decoder: {e}[/red]")

    def tick(self):
        if self.frozen or not self.mic:
            return
        self.ensure_scorer()
        x, self.seen = self.mic.since(self.seen)
        if self.scorer and len(x):
            for _, sc in self.scorer.push(x):
                self.best_recent = max(self.best_recent * 0.995, sc)
        gain = 30.0 if self.source == "lpai" else 1.0
        win = self.mic.latest(4 * 16000)
        shown = (win.astype(np.float32) * gain).clip(-32768, 32767) if self.source == "lpai" else win
        # levels
        rms, peak = level_db(win[-8000:]) if len(win) else (-120, -120)
        lv = self.query_one("#levels", Static)
        w = max(10, lv.size.width - 34)
        t = Text()
        t.append(f"mic  {rms:6.1f} dBFS rms ", "bold")
        t.append(meter(rms, w))
        t.append(f"\npeak {peak:6.1f} dBFS     ", "bold")
        t.append(meter(peak, w))
        vol = self.sink_volume
        t.append(f"\nsource: {'AOP low-power mic (lpai, ch 0, shown x30)' if self.source == 'lpai' else 'PipeWire default mic'}"
                 f"   speaker volume: {'?' if vol is None else f'{vol:.2f}'}   best score (decaying): "
                 f"{self.best_recent:.2f}", "dim")
        if self.mic.error:
            t.append(f"\nmic: {self.mic.error}", "red")
        lv.update(t)
        wv = self.query_one("#wave", Static)
        wv.update(draw_wave(shown[-3 * 16000:] if len(shown) else shown, max(10, wv.size.width - 2),
                            max(3, wv.size.height - 2)))
        sp = self.query_one("#spec", Static)
        if len(shown) > 1024:
            img = spectrogram(np.asarray(shown, np.float32), max(10, sp.size.width - 2), 2 * max(2, sp.size.height - 2))
            sp.update(draw_spec(img))
        sc = self.query_one("#score", Static)
        if self.scorer:
            thr = self.view_thr if self.view_thr is not None else self.scorer.threshold
            sc.update(draw_score(list(self.scorer.scores), thr, max(10, sc.size.width - 22),
                                 max(4, sc.size.height - 3), fires=self.det_frames))
        else:
            sc.update(Text("no model armed", "dim"))

    sink_volume = None

    def on_detection(self, d):
        self.call_from_thread(self._add_detection, d)

    def _add_detection(self, d):
        here = None
        if self.scorer and self.scorer.scores:
            recent = [s for f, s in list(self.scorer.scores)[-30:]]
            here = max(recent) if recent else None
            self.det_frames.append(self.scorer.scores[-1][0])
        phrase = (self.active or {}).get("phrase", "none")
        self.detections.append(d)
        self.today += 1
        self.query_one("#dets", DataTable).add_row(
            datetime.datetime.fromtimestamp(d["time"]).strftime("%H:%M:%S"), f"{d['score']:.3f}",
            "-" if here is None else f"{here:.2f}", phrase)
        self.query_one("#dets", DataTable).move_cursor(row=self.query_one("#dets", DataTable).row_count - 1)
        self.log_line(f"[b #ec7a1c]AOP detection[/] score {d['score']:.3f} ({phrase})")

    # ---- status
    @work(thread=True, exclusive=True, group="status")
    def refresh_status(self, force=False):
        act = device.active()
        lst = subprocess.run(["systemctl", "--user", "is-active", device.listener_unit()], capture_output=True,
                             text=True).stdout.strip() or "inactive"
        if lst == "active" and device.kernel_interface() and device.is_quiet():
            lst = "held"
        vol = device._sink_volume()
        if force or not hasattr(self, "_state_t") or time.time() - self._state_t > 60:
            self._state_t = time.time()
            self.aop_state = device.aop_state() or "?"      # one EPIC call: not more than once a minute
            today = device.detections(since="today")
            self.today = len(today)
        self.call_from_thread(self._show_status, act, lst, vol)

    def _show_status(self, act, lst, vol):
        self.active, self.listener, self.sink_volume = act, lst, vol
        t = Text()
        phrase = (act or {}).get("phrase", "none")
        t.append("armed: ", "dim")
        t.append(phrase, "bold #f9dc5c")
        if act and lst not in ("active", "held"):
            t.append(" (stopped)", "dim")
        thr = (act or {}).get("threshold")
        if thr is not None:
            t.append(f"  threshold {thr:.2f}", "dim")
        if self.view_thr is not None and thr is not None and abs(self.view_thr - thr) > 1e-6:
            t.append(f"  (viewing {self.view_thr:.2f}: a applies)", "#f6ad1b")
        t.append("\nAOP: ", "dim")
        t.append(self.aop_state, "bold green" if self.aop_state in ("runn", "listening") else "bold red")
        t.append("   hook listener: ", "dim")
        t.append(lst, "green" if lst == "active" else "#f6ad1b")
        self.query_one("#status", Static).update(t)
        c = Text()
        session = sum(1 for d in self.detections)
        c.append(f"detections  this session {session}   today {self.today}\n", "bold")
        up = int(time.time() - self.started)
        c.append(f"watching {up // 60} min {up % 60} s   frozen: {'yes' if self.frozen else 'no'}", "dim")
        self.query_one("#counts", Static).update(c)

    # ---- wake words
    @work(thread=True, exclusive=True, group="words")
    def refresh_words(self):
        rows = []
        act = (device.active() or {}).get("slug")
        for s in list_projects():
            try:
                p = Project(s)
            except SystemExit:
                continue
            m = json.load(open(p.path("model.json"))) if os.path.exists(p.path("model.json")) else {}
            rep = project_report(p)
            if rep and m.get("recall") is None:
                m = dict(m, recall=rep["recall"], false_alarms_per_hour=rep["false_alarms_per_hour"])
            st = p.state()
            nvoice = 0
            for d in p.data_dirs("voice"):
                nvoice += sum(1 for _ in open(os.path.join(d, "index.jsonl")))
            clips = 0
            for d in p.data_dirs("tts"):
                clips += sum(1 for _ in open(os.path.join(d, "index.jsonl")))
            phase = st.get("phase") or ""
            if st.get("progress") is not None and phase not in ("done",):
                phase += f" {100 * st['progress']:.0f}%"
            rows.append((s, p.phrase, "●" if s == act else "", f"{m.get('threshold', '-')}",
                         f"{m.get('recall', '-')}", f"{m.get('false_alarms_per_hour', '-')}", str(nvoice), str(clips),
                         phase))
        self.call_from_thread(self._show_words, rows)

    def _show_words(self, rows):
        t = self.query_one("#ww-table", DataTable)
        cur = t.cursor_row
        t.clear()
        for r in rows:
            t.add_row(*r, key=r[0])
        if rows:
            t.move_cursor(row=min(cur, len(rows) - 1))
            self.selected = rows[min(max(cur, 0), len(rows) - 1)][0]
            self.show_detail(self.selected)

    @on(DataTable.RowHighlighted, "#ww-table")
    def row_changed(self, e):
        if e.row_key and e.row_key.value:
            self.selected = e.row_key.value
            self.show_detail(self.selected)

    def show_detail(self, slug):
        try:
            p = Project(slug)
        except SystemExit:
            return
        t = Text()
        t.append(f"{p.phrase}", "bold #f9dc5c")
        t.append(f"   {p.dir}\n", "dim")
        conf = p.cfg.get("confusables", [])
        t.append("near misses: ", "dim")
        t.append(", ".join(conf[:16]) + (" ..." if len(conf) > 16 else "") + "\n")
        r = project_report(p)
        if r:
            try:
                t.append(f"run {r['run']}: threshold {r['threshold']}  recall {r['recall']}  "
                         f"FA/h {r['false_alarms_per_hour']}  verdict {r.get('verdict', '-')}  "
                         f"({r['seconds']} s, {r['test_hours']} h test)\n")
                t.append("threshold  recall  FA/h   ", "dim")
                t.append("recall vs false alarms per hour across thresholds\n", "dim")
                for thr, rec, fa, fah in r["sweep"]:
                    if abs(thr - r["threshold"]) < 0.31 and round(thr * 20) % 2 == 0:
                        bar = "█" * int(rec * 30)
                        mark = " ◀" if abs(thr - r["threshold"]) < 1e-6 else ""
                        t.append(f"  {thr:4.2f}    {rec:5.3f}  {fah:5.1f}  ")
                        t.append(bar, "#6cc1a5")
                        t.append(mark + "\n", "#f6ad1b")
                if r.get("owner_held_out"):
                    t.append("owner held-out: " + ", ".join(f"{o['kind']} {o['score']:.2f}" for o in r["owner_held_out"]))
            except (OSError, ValueError, KeyError):
                pass
        if os.path.exists(p.path("model.json")):
            m = json.load(open(p.path("model.json")))
            if m.get("note"):
                t.append(f"\nmodel: {m['note']}", "dim")
        self.query_one("#ww-detail", Static).update(t)

    # ---- builds
    def _unit_usage(self, unit):
        """Memory now and its cap, and CPU (cores busy) since the last look, of a build's systemd unit."""
        out = subprocess.run(["systemctl", "--user", "show", unit, "-p", "MemoryCurrent", "-p", "MemoryMax",
                              "-p", "CPUUsageNSec"], capture_output=True, text=True).stdout
        v = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
        num = lambda k: int(v[k]) if v.get(k, "").isdigit() else None
        mem, cap, cpu = num("MemoryCurrent"), num("MemoryMax"), num("CPUUsageNSec")
        cores = None
        prev = self._cpu_seen.get(unit)
        if cpu is not None:
            if prev:
                cores = (cpu - prev[1]) / 1e9 / max(0.1, time.time() - prev[0])
            self._cpu_seen[unit] = (time.time(), cpu)
        return mem, cap, cores

    @staticmethod
    def _dur(sec):
        sec = int(max(0, sec))
        return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"

    @staticmethod
    def _spark(vals, width=40):
        if not vals:
            return ""
        vals = vals[-width:]
        lo, hi = min(vals), max(vals)
        bars = "▁▂▃▄▅▆▇█"
        return "".join(bars[int((v - lo) / (hi - lo + 1e-9) * 7)] for v in vals)

    @staticmethod
    def _running_avg(vals, n=None):
        n = n or LOSS_AVG_N
        return [sum(vals[max(0, i - n + 1):i + 1]) / (i + 1 - max(0, i - n + 1)) for i in range(len(vals))]

    @staticmethod
    def _loss_chart(vals, avg, width=72, height=8):
        """The loss as dim bars (one per logged step, every 1000 steps), with its running average drawn over them as
        a bright line; y axis from the lowest to the highest value shown."""
        t = Text()
        vals, avg = vals[-width:], avg[-width:]
        if not vals:
            return t
        # the first readings (step 0: about 1.8) would squash the rest into one row: scale to the readings after
        # the warm-up and clip the early spike at the top (marked ▲)
        # (the average carries that spike for LOSS_AVG_N readings, so skip those too once there are enough)
        skip = LOSS_AVG_N if len(vals) > 2 * LOSS_AVG_N else 3 if len(vals) > 8 else 0
        body = vals[skip:] + avg[skip:]
        lo, hi = min(body), max(body)
        pad = (hi - lo) * 0.05 or 1e-3
        lo, hi = lo - pad, hi + pad
        span = hi - lo
        clipped = [v > hi for v in vals]
        eighths = " ▁▂▃▄▅▆▇█"
        line = "⎽⎼─⎻⎺"                                  # five heights within one cell, low to high
        bar_h = [max(0.0, (v - lo) / span * height) for v in vals]   # in cells, 0..height
        avg_h = [max(0.0, min((a - lo) / span * height, height - 1e-6)) for a in avg]
        for row in range(height - 1, -1, -1):
            label = f"{hi:6.3f} " if row == height - 1 else f"{lo:6.3f} " if row == 0 else " " * 7
            t.append("  " + label + "│", "dim")
            for b, a, c in zip(bar_h, avg_h, clipped):
                fill = max(0.0, min(1.0, b - row))
                ch = eighths[int(round(fill * 8))]
                if c and row == height - 1 and int(a) != row:
                    t.append("▲", "#a08840")
                elif int(a) == row:
                    glyph = line[min(4, int((a - row) * 5))]
                    t.append(glyph, "bold #ffb020 on #4a3c18" if fill >= 0.5 else "bold #ffb020")
                else:
                    t.append(ch, "#6b5a2e")
            t.append("\n")
        t.append("  " + " " * 7 + "└" + "─" * len(vals) + "\n", "dim")
        t.append("  " + " " * 8 + f"last {len(vals)} readings, one per 1000 steps (bars: batch loss; line: running "
                 f"average)\n", "dim")
        return t

    def refresh_builds(self):
        units = subprocess.run(["systemctl", "--user", "list-units", "--plain", "--no-legend", "--state=active",
                                "aopww-build-*"], capture_output=True, text=True).stdout.split("\n")
        units = [u.split()[0] for u in units if u.strip()]
        t = Text()
        prog = None
        logf = None
        if not units:
            t.append("No build running. Wake words tab: n new wake word, b build or retrain the selected one.", "dim")
        now = time.time()
        for u in units:
            slug = u[len("aopww-build-"):].rsplit("-", 1)[0]
            try:
                p = Project(slug)
                st = p.state()
            except SystemExit:
                p, st = None, {}
            step, phase = st.get("step", "?"), st.get("phase", "?")
            t.append(f"{slug}", "bold")
            t.append(f"  ({u})\n", "dim")
            mem, cap, cores = self._unit_usage(u)
            if mem is not None:
                t.append(f"  resources: memory {mem / 2**30:.1f} GB" + (f" of {cap / 2**30:.0f} GB cap" if cap else ""), "")
                t.append(f", CPU {cores:.1f} cores busy\n" if cores is not None else "\n", "")
            left = None
            if step == "synth" and p:
                sp = common.synth_progress(p)
                if sp:
                    prog = sp["progress"]
                    t.append("  1/2 generating speech: ", "bold")
                    t.append(f"{sp['done']}/{sp['total']} clips ({100 * prog:.1f}%)", "#6cc1a5")
                    t.append(f"  positives {sp['pos'][0]}/{sp['pos'][1]}, negatives {sp['neg'][0]}/{sp['neg'][1]}, "
                             f"{sp['clips_per_s']:.1f} clips/s, {sp['workers']} workers\n")
                    lc = sp.get("last_clip")
                    if lc:
                        t.append("  last clip: ", "dim")
                        t.append(f"{lc['kind']} \"{lc['text']}\"", "")
                        t.append(f"  voice {lc['voice']}" + (f" #{lc['speaker']}" if lc.get('speaker') is not None
                                 else "") + f", speed {lc['speed']}\n", "dim")
                    # training after it takes about 55 s per 1000 clips of the wake word in all (measured: 11 min
                    # for 12000); rough
                    train_est = 55 * sum(_count_all(p)) / 1000
                    left = sp["seconds_left"] + train_est
                    t.append(f"  generation left {self._dur(sp['seconds_left'])}, then training about "
                             f"{self._dur(train_est)} (estimate)\n", "")
            elif step == "train" or phase.startswith("training") or phase in ("building features", "testing"):
                pr = st.get("progress")
                t.append("  2/2 training: ", "bold")
                t.append(f"{phase}", "#6cc1a5")
                if pr is not None and (phase.startswith("training") or phase == "testing"):
                    prog = pr
                    sn, stt = st.get("step_now"), st.get("steps_total")
                    t.append(f"  {100 * pr:.1f}%" + (f", step {sn}/{stt}" if sn else ""), "")
                    left = st.get("seconds_left")
                    if left is None:                  # an older build: from what this TUI has seen of it
                        o = self._prog_seen.setdefault(u, (now, pr))
                        if pr > o[1] and now > o[0]:
                            left = (1 - pr) * (now - o[0]) / (pr - o[1]) + 60
                t.append("\n")
                hist = st.get("loss_history")
                if st.get("loss") is not None:
                    if not hist:
                        h = self._loss_seen.setdefault(u, [])
                        if not h or h[-1] != st["loss"]:
                            h.append(st["loss"])
                        hist = h
                    avg = self._running_avg(hist)
                    t.append(f"  loss {st['loss']:.3f}", "")
                    t.append(f"   running average (last {LOSS_AVG_N}) {avg[-1]:.3f}\n", "bold #ffb020")
                    t.append(self._loss_chart(hist, avg))
                if st.get("run"):
                    t.append(f"  run {st['run']}\n", "dim")
            else:
                t.append(f"  {step}: {phase}\n", "")
            if left is not None:
                end = datetime.datetime.now() + datetime.timedelta(seconds=left)
                t.append(f"  time left about {self._dur(left)}, done around {end:%H:%M}\n", "bold #f6ad1b")
            if p:
                logf = p.path("build.log") if os.path.exists(p.path("build.log")) else \
                    p.path("synth.log" if step == "synth" else "train.log")
        self.query_one("#builds", Static).update(t)
        self.query_one("#build-progress", ProgressBar).update(progress=100 * (prog or 0))
        if logf and os.path.exists(logf):
            lines = open(logf).read().splitlines()[-40:]
            bl = self.query_one("#buildlog", RichLog)
            if getattr(self, "_last_log", None) != (logf, len(lines), lines[-1:] if lines else None):
                self._last_log = (logf, len(lines), lines[-1:] if lines else None)
                bl.clear()
                for l in lines:
                    bl.write(l)

    # ---- actions
    def action_freeze(self):
        self.frozen = not self.frozen
        self.log_line("display frozen" if self.frozen else "display live")

    def action_source(self):
        self.source = "lpai" if self.source == "pipewire" else "pipewire"
        self.start_mic()
        self.log_line(f"mic source: {self.source}")

    def action_hook(self):
        on_now = self.listener == "active"
        # The listener holds the AOP's model: stopping it would stop the wake word, so the action is held.
        device.quiet(on_now)
        self.log_line("hook held: detections still show here, no 'Heard' and no hook" if on_now
                      else "hook on again")
        self.refresh_status()

    def action_thr(self, d):
        if self.view_thr is None:
            return
        self.view_thr = round(self.view_thr + d, 2)
        self.refresh_status()

    def action_vol(self, d):
        v = device._sink_volume()
        if v is not None:
            device._sink_volume(max(0.0, min(1.0, v + d)))
        self.refresh_status()

    def action_apply_thr(self):
        act = device.active()
        if not act or self.view_thr is None:
            self.log_line("[red]no aurora-aopww wake word armed[/red]")
            return
        self.apply_threshold(act["slug"], self.view_thr)

    @work(thread=True)
    def apply_threshold(self, slug, thr):
        from . import train
        p = Project(slug)
        blob = train.set_threshold(open(p.path("model.bin"), "rb").read(), thr)
        open(p.path("model.bin"), "wb").write(blob)
        meta = json.load(open(p.path("model.json")))
        meta["threshold"] = thr
        json.dump(meta, open(p.path("model.json"), "w"), indent=1)
        self.call_from_thread(self.log_line, f"installing {slug} at threshold {thr:.2f}...")
        res, _ = run_cli("install", slug)
        self.call_from_thread(self.log_line, f"install: {'ok' if res.get('installed') else res}")
        self.refresh_status(force=True)
        self.refresh_words()

    def _target(self):
        return self.selected or (device.active() or {}).get("slug")

    def action_new(self):
        def got(phrase):
            if phrase:
                self.start_build(phrase)
        self.push_screen(Ask(
            "New wake word: type the phrase and press Enter (Esc cancels).\n\n"
            "Building it takes a long time, about 35 to 40 minutes, and works the machine hard the whole time:\n"
            " - speech generation, then training, use every CPU core but one;\n"
            " - memory use grows to several GB (capped at 16 GB for the build);\n"
            " - expect the Mac to run warm, its fans on, and other work to be slower.\n"
            "Start one build at a time. Progress and time left: the Builds tab."), got)

    def action_build(self):
        s = self._target()
        if not s:
            return
        def got(answer):
            if answer and answer.lower().startswith("y"):
                self.start_build(s)
        self.push_screen(Ask(f"Build / retrain {s} in the background?\n\n"
                             "It takes about 35 to 40 minutes (less if its speech is already made) and uses every "
                             "CPU core but one and several GB of memory (capped at 16 GB): the Mac will be slower "
                             "meanwhile. Type y and Enter to start, Esc to cancel.", ""), got)

    @work(thread=True)
    def start_build(self, what):
        self.call_from_thread(self.log_line, f"build {what}...")
        res, _ = run_cli("build", what, "--background")
        msg = "started, see the Builds tab" if res.get("started") else res.get("error", res)
        self.call_from_thread(self.log_line, f"build {what}: {msg}")

    @work(thread=True)
    def action_install(self):
        s = self._target()
        if not s:
            return
        self.call_from_thread(self.log_line, f"installing {s} (live and at boot)...")
        res, _ = run_cli("install", s)
        self.call_from_thread(self.log_line, f"install: {'ok' if res.get('installed') else res}")
        self.refresh_status(force=True)
        self.refresh_words()

    @work(thread=True)
    def action_stop_listening(self):
        self.call_from_thread(self.log_line, "stopping wake-word listener...")
        res, _ = run_cli("stop")
        if res.get("stopped"):
            self.scorer = None
            self.scorer_key = None
            self.view_thr = None
            self.call_from_thread(self.log_line, "stopped listening (press i on Wake words to arm one again)")
        else:
            self.call_from_thread(self.log_line, f"[red]stop: {res}[/red]")
        self.refresh_status(force=True)
        self.refresh_words()

    @work(thread=True)
    def action_record(self):
        s = self._target()
        if not s:
            return
        self.call_from_thread(self.log_line, f"voice session for {s}: opening a terminal...")
        res, _ = run_cli("record", s, "--no-wait")
        self.call_from_thread(self.log_line, f"record: {res}")

    def action_selftest(self):
        """t starts a self-test; t again while one runs stops it (the speaker volume and the listener are put back)."""
        p = self.selftest_proc
        if p and p.poll() is None:
            import signal
            try:
                os.killpg(p.pid, signal.SIGINT)        # pw-play stops; aurora-aopww's finally restores volume and listener
            except ProcessLookupError:
                pass
            self.log_line("selftest: stopping...")
            return
        self.run_selftest()

    @work(thread=True)
    def run_selftest(self):
        s = (device.active() or {}).get("slug")
        if not s:
            self.call_from_thread(self.log_line, "[red]selftest needs an aurora-aopww wake word armed[/red]")
            return
        self.call_from_thread(self.log_line, f"selftest {s}: playing takes through the speakers...")
        p = subprocess.Popen([AOPWW, "selftest", s, "-n", "4", "--json"], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL, start_new_session=True)
        self.selftest_proc = p
        self.call_from_thread(self.log_line, "selftest running: press t again to stop it")
        tb = False
        for line in p.stderr:
            tb = tb or line.startswith("Traceback")     # the stop's KeyboardInterrupt: not worth showing
            if not tb:
                self.call_from_thread(self.log_line, line.rstrip())
        out = p.stdout.read()
        p.wait()
        if p.returncode and p.returncode < 0 or "KeyboardInterrupt" in out:
            self.call_from_thread(self.log_line, "selftest stopped")
            return
        try:
            r = json.loads(out)
            self.call_from_thread(self.log_line, f"selftest: wake word {r['wake_word_fired']}, near misses "
                                                 f"{r['near_misses_fired']}")
        except (ValueError, KeyError):
            self.call_from_thread(self.log_line, out[-300:])

    def on_unmount(self):
        self.stop.set()
        if self.selftest_proc and self.selftest_proc.poll() is None:
            import signal
            try:
                os.killpg(self.selftest_proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        if self.mic:
            self.mic.close()


def main(source="pipewire"):
    AopwwTui(source).run()
