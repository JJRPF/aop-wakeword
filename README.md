# aop-wakeword

A wake word on the Always-On Processor (AOP) of Apple silicon Macs under Aurora Linux, run the way macOS runs "Hey
Siri": the AOP listens on its low-power microphone while the main processor sleeps or works on other things, and a
detection shows **Heard** and runs the wake-word hook (`omarchy-hook wake-word`, where any assistant hooks in). The
AOP keeps listening through suspend-to-idle, and detections made then are read after the wake; whether a detection
wakes the Mac by itself has not been shown yet.

Two parts:

- **The runtime** (`aop-wakeword-listen` and its session service): gives the kernel's `/dev/aop-voicetrigger` the
  active model and acts on detections. It needs only Python's standard library; its optional second check (below)
  also needs numpy. The `aurora-aop-wakeword` package installs it.
- **`aurora-aopww`** (short alias: `aopww`), which makes wake words: you give it a phrase, and it
  1. finds the near misses the phrase must ignore, by sound;
  2. synthesizes thousands of takes in many voices;
  3. records your own voice if you like;
  4. trains a model in the format the AOP's engine takes ([docs/model-format.md](docs/model-format.md));
  5. tests that model with a clean-room copy of the AOP's decoder;
  6. installs it, live and as the default at login.

Needs a kernel with the `aop_voicetrigger` driver (`CONFIG_APPLE_AOP_VOICETRIGGER`). Tested on the 14" MacBook Pro M2
Pro (J414s).

## Quick start

```bash
./setup.sh --system                           # aurora-aopww's Python env + Piper voices (~500 MB); the runtime (sudo)
aurora-aopww build "Hey Aurora" --install     # about 35 min on an M2 Pro: synth 21 min, train 11 min
aurora-aopww record hey-aurora                # optional, recommended: you say it ~20 times (3-4 minutes)
aurora-aopww build hey-aurora --install       # train again with your takes, put the new model on the AOP
```

`aopww` is kept as a short alias for `aurora-aopww` and accepts all the same commands.

Then say the phrase after a short pause. Detection works best with a beat of quiet before it.

## Commands

Run these as `aurora-aopww <command>` (or with the short alias `aopww <command>`). Every command prints its result on
stdout and exits non-zero on failure. With `--json` the result is JSON; progress goes to stderr.

| Command | What it does |
|---|---|
| `setup [--system] [--voices-from DIR]` | Python environment (uv) and the eight Piper voices; `--system` installs the runtime and enables the session service `aop-wakeword` |
| `new "PHRASE" [--confusable "..."]` | Starts a wake word. The near misses are found automatically: every word of the system word list is turned into phonemes, and the closest ones stand in for the phrase's own words ("Hey Laura", "Hey Nora", "Hey Flora" for "Hey Aurora") |
| `synth NAME [--pos 6000 --neg 6000]` | Generates synthetic speech: the phrase in eight voices (hundreds of speakers) at several speeds. Negatives are 45% near misses, 15% other assistants' wake words, 20% random words and 20% ordinary sentences |
| `record NAME [--takes 30]` | A prompted session in a terminal. It records 6 s of your room, then about two thirds wake word (said normally, quietly, quickly, slowly, turned away, from 2 m, casually) and one third near misses. Each take is checked, and bad ones (silent, clipped, cut off) are asked again at the end. Run from an agent, it opens a terminal on the desktop and waits for the session to finish |
| `train NAME [--steps 40000]` | About 11 min. Trains on everything (your takes count 30x), tests on held-out audio, and picks the threshold |
| `build "PHRASE"\|NAME [--install] [--background]` | `new` + `synth` (to 6000/6000) + `train` (+ `install`). `--background` runs it detached under a memory cap; poll `status NAME` |
| `install NAME [--live-only]` | Puts the model on the AOP now and makes it the default. `--live-only` lasts until logout or reboot |
| `stop [--live-only]` | Stops the AOP listening now and clears the default. `--live-only` stops until logout or reboot and keeps the default |
| `sleep-wake [on\|off]` | Whether the AOP keeps listening through suspend-to-idle, as a wake source (default on; changing it needs root) |
| `use NAME [--run N] [--threshold T] [--model FILE]` | Chooses a run, changes the threshold without retraining, or imports a model file |
| `status [NAME]` | Without a name: the armed wake word, the AOP's state, the services, recent detections. With a name: where its build stands; while it generates speech, `synth` has the clips made, the rate, the time left and the last clip |
| `report NAME [--full]` | A run's test results: recall and false alarms around the chosen threshold, and your held-out takes |
| `listen [--seconds 20]` | Waits, then lists the AOP's detections |
| `selftest [NAME] [-n 8]` | Plays unseen synthetic takes and near misses through the speakers (out loud; the volume is raised only for the test) and counts detections. A rough check: the laptop's speakers into its own mic is harder than a person |
| `list` | The wake words made so far |
| `combine NAME NAME... [--name N]` | One model for several wake words (below). Then `build N --install` |

## Several wake words at once

The AOP runs one model at a time, and its decoder has one keyword path: a pause, then six parts in order. A
**combined** wake word trains one network on all its members' clips, each phrase's six parts on the same six units.
The path then fires on any of the phrases.

```bash
aurora-aopww combine "Hey Aurora" "Hey Neon"          # makes hey-aurora-hey-neon from the two wake words' clips
aurora-aopww build hey-aurora-hey-neon --install      # trains (about 15 min) and installs; no new speech needed
```

- **Clips come from the members, live.** A new voice session for a member (`aurora-aopww record hey-neon`) counts at the
  next `build` of the combined one. `synth` and `record` refuse a combined wake word: give them a member.
- **Balance matters:** each member should have about as many positives as the others (`aurora-aopww status NAME`).
- **The report gives each phrase's own recall** (`recall_by_phrase`).
- **Which phrase was said is not reported.** The AOP sends one detection with a score. The hook gets every member's
  phrase: `omarchy-hook wake-word <score> "Hey Aurora / Hey Neon"`.
- The network is the same size as a single wake word's (247-32-...-8), so expect a little less recall per phrase than
  each phrase alone.

## The TUI

`aurora-aopww tui` (or `aurora-aopww tui --source lpai`) is for watching and testing by hand. It has four tabs.

**Live:**
- the armed wake word, whether the listener has it loaded, and the hook;
- detection counts for this session and today;
- the mic level and peak, the speaker volume, a 3 s waveform and a 4 s mel spectrogram;
- the decoder's score, step by step, against the threshold. This is the AOP's first pass run on the same audio,
  bit for bit the offline engine, with the AOP's own detections marked;
- a table of every detection the AOP reports.

**Wake words:**
- each wake word with its threshold, recall, false alarms per hour, owner takes and clips, plus build state;
- the details pane: near misses, and recall against false alarms around the threshold.

**Builds:** each running background build, with its log:
- memory against its 16 GB cap, and CPU cores busy;
- speech generation: clips made of the total (positives, negatives), clips per second, and the clip written last
  (text, voice, speed);
- training: the pass, the step, the loss as an 8-row chart (each reading a bar, one per 1000 steps) with its
  running average over the last 10 readings drawn on top, then testing;
- time left and when it should be done. During generation that is generation plus an estimate of the training
  (about 55 s per 1000 clips).

**Log:** what the TUI ran, and the result.

| Key | Action |
|---|---|
| `space` | Freeze the display |
| `s` | Switch the mic between PipeWire's default and the AOP's low-power PCM (`lpai`, channel 0, shown x30) |
| `m` | Stop or start the hook listener: detections still show, but no "Heard" and no hook |
| `+` / `-`, `a` | Preview another threshold on the score plot; `a` installs the armed wake word at it |
| `[` / `]` | Speaker volume |
| `n` | New wake word: asks for the phrase, builds in the background |
| `b` | Build or retrain the selected (or armed) wake word in the background |
| `i` | Install the selected wake word: live and at boot |
| `x` | Stop the AOP listening now and clear the default |
| `r` | Voice session for the selected wake word: opens a terminal |
| `t` | Self-test of the armed wake word through the speakers (out loud); `t` again stops it, and puts the volume and the listener back |
| `q` | Quit |

The PipeWire mic is the main microphone after PipeWire's processing. The AOP hears the same sounds through its own
low-power path, so its scores differ a little from the ones shown.

## Reading the results

`train` tests on held-out takes placed among held-out near misses and speech, in one continuous recording. It decodes
that recording exactly as the AOP does, then picks the lowest threshold with at most `--max-fa-per-hour` (default 30)
false alarms.

That test is deliberately hard: most of its "other speech" is near misses. False alarms in ordinary use are far
rarer. For example, a "Hey Aurora" model trained with its owner's takes reached recall 0.81 on that stream at
threshold 0.90, with 28 false alarms per hour, all from near misses ("Hey Ora", "Hey Rory", "Hey Laurel").

`verdict` in the result sums it up:
- **good:** recall 0.75 or more;
- **usable:** 0.5 or more;
- **weak:** add clips, your voice, or steps.

Your own held-out takes (every 4th) are scored separately: `owner_recall`.

## For agents

- **Follow progress.** Drive it with `--json` and read stdout. `build --background` returns at once; poll
  `aurora-aopww status NAME --json` for `state.phase` and `state.progress` (0..1). A crashed build shows as
  `stopped while ...`.
- **Recording.** `record` needs the owner at the machine. From an agent it opens a terminal on their desktop
  (Hyprland) and blocks until they finish, up to `--timeout`. It then returns the usable takes, the problems, and how
  the armed model did on each take if it was this phrase's. If no desktop is reachable, it returns
  `ask_the_owner_to_run` with the command instead.
- **Root.** Nothing at run time needs root. `sleep-wake on|off` does: it uses `sudo -n`, and when that would ask for
  a password it returns `ask_the_owner_to_run`.
- **Two scratch areas.** Each wake word lives in `$AOPWW_HOME/projects/<name>/` (default `~/.local/share/aopww`).
  Set `AOPWW_HOME` to a scratch directory for experiments; the voices stay shared through `AOPWW_VOICES`.
- **Resources.** Training uses all cores but one, and about 3 GB of memory per 12k clips. Don't run it beside other
  heavy jobs; `build --background` caps memory at 16G and runs at lower priority.

## On the machine

The kernel's voice trigger (`aop_voicetrigger`, `/dev/aop-voicetrigger`; see the kernel's
`Documentation/ABI/testing/dev-aop-voicetrigger`). No root at run time:

| Path | What |
|---|---|
| `~/.local/share/aopww/active.bin`, `active.json` | Your wake word (`aurora-aopww install`) |
| `$XDG_RUNTIME_DIR/aopww/active.bin` | A live-only one (`install --live-only`), used first, gone at logout |
| `aop-wakeword-listen`, `aop-wakeword.service` (user) | Holds the device open with the model; logs `detection score=... start=...` per detection and runs `aop-wake-action` once per phrase. Stopping it stops the wake word. `reload` (SIGHUP) loads the model again |
| `aop-wake-action` | Shows "Heard", then runs `omarchy-hook wake-word <score> <phrase>` (hooks in `~/.config/omarchy/hooks/wake-word.d/`) |
| `70-aop-voicetrigger.rules` | The device belongs to the user at the seat (`uaccess`), like the microphones |
| `/sys/bus/platform/devices/aop_voicetrigger*/power/wakeup` | `enabled` (default): the AOP keeps listening through suspend-to-idle, and a detection is a wakeup event |

Install it with `make install` (or `make install-runtime` for the runtime alone; packages set `DESTDIR` and
`PREFIX=/usr`), or `./setup.sh --system`. `make check` runs the tests (standard library; the second check's with
numpy when it is there).

### The second check

The AOP's first pass is small and decides alone. With the second check, the listener also records the low-power
microphone (the `lpai` capture PCM) into 10 seconds of memory while the Mac is awake. At each detection it scores the
6 seconds around it again on the CPU, with the same model in full precision and on each of the microphone's channels.
The detection stands when at least two channels reach the model's threshold (plus `AOP_WAKEWORD_CHECK_MARGIN`,
default 0); otherwise the listener logs `second-check reject` and runs no action. The check takes about 0.3 s.

A detection that woke the Mac from sleep has no audio from before it: it stands unchecked
(`second-check skipped`).

Recording the microphone is a capture like any other, so it runs only where it is shown. `AOP_WAKEWORD_CHECK` (set it
with `systemctl --user edit aop-wakeword`) is one of:
- `auto` (default): records only when the kernel draws its low-power microphone indicator (orange) for that PCM, that
  is when `/sys/class/sound/pcmC<card>D<dev>c/capture_privacy_indicator` reads `kernel`;
- `on`: records anyway, for a desktop that shows its own indicator from that PCM's `capture_active`;
- `off`: never.

When the indicator goes away during a recording (the built-in display turned off, for example), or `arecord` fails,
recording pauses for a minute, then for longer each time, up to 15 minutes: closing the microphone sets its indicator
back, so trying again at once would open and close it over and over.

The audio stays in the listener's memory and is never written anywhere.

## Privacy

- **What is listened to:** Nothing listens by default until you install a wake-word model (packages ship off by
  default). Once a model is armed, the AOP listens on its low-power microphone—including through suspend-to-idle
  unless `aurora-aopww sleep-wake off` is set. While the Mac is awake, the optional second check captures the
  low-power microphone (`lpai` PCM) into a 10-second in-memory buffer only while a microphone privacy indicator is
  shown (`AOP_WAKEWORD_CHECK=auto`, using the kernel's orange indicator, or `on` when the desktop draws its own
  indicator from `capture_active`; never silently without an indicator).
- **What is stored:** Voice recordings are saved locally in `$AOPWW_HOME/projects/<name>/voice/` only if you run
  `aurora-aopww record`; synthetic training clips live under `$AOPWW_HOME/projects/<name>/`. Trained `.bin` models
  contain only network weights, never audio. The runtime writes no audio to disk and sends nothing over the network;
  detections go only to the local `omarchy-hook wake-word` hook.
- **How to turn it off:**
  - `aurora-aopww stop` (or `aopww stop`, or `x` in the TUI) stops the AOP listening immediately and clears the
    default (`--live-only` stops listening until logout or reboot while keeping the default).
  - `aurora-aopww sleep-wake off` stops the AOP from listening during suspend-to-idle.
  - `systemctl --user disable --now aop-wakeword.service` disables the session service completely.

## License

MIT (see `LICENSE`). The kernel driver it runs on is GPL-2.0, in the kernel tree.
