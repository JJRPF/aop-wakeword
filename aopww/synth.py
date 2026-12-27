# SPDX-License-Identifier: MIT
"""Synthetic speech for a wake word with Piper: the phrase in many voices, near misses, other speech.

Near misses are found by sound, not by hand: every word of a word list is turned into phonemes (espeak, through
Piper), and the words closest to each of the phrase's own words become stand-ins ("Hey Laura" for "Hey Aurora").
"""
import glob
import json
import multiprocessing as mp
import os
import random
import re
import time

import numpy as np

from . import common
from .common import HOME, VOICES, key_words

OTHER_WAKE = ["Hey Siri", "Hey Google", "Okay Google", "Alexa", "Hey Alexa", "Hey Jarvis", "Hey Cortana",
              "Hey there", "Hey you", "Hey", "Hi", "Hello", "Okay", "Hey, are you there?", "Hey, wait a second"]
SENTENCES = [
    "The weather is nice today.", "Can you turn the lights off?", "I'll be there in ten minutes.",
    "Please open the terminal.", "What time is the meeting tomorrow?", "Let's grab some coffee later.",
    "Remember to buy milk and bread.", "How are you doing today?", "This laptop runs Linux now.",
    "Set a timer for five minutes.", "She said hello and walked away.", "Our flight leaves early in the morning.",
    "Do you want to watch a movie?", "The project is almost finished.", "He played the guitar all evening.",
    "Turn up the volume a little bit.", "We need more time for testing.", "I think it's going to rain tonight.",
    "Could you send me that file again?", "The kids are playing in the garden.", "Dinner is ready in an hour.",
    "My phone battery is almost dead.", "Let me check my calendar first.", "That was the best pizza in town.",
    "We should leave before the traffic starts.", "Where did I put my keys?", "The train was twenty minutes late.",
    "I'm going to make some coffee.", "Okay, let's get started.", "What's the weather like today?",
    "Can you hear me now?", "Thanks, that's really helpful.", "Hold on, I'm on a call.", "Sorry, say that again?",
    "The meeting moved to Thursday afternoon.", "Did you finish reading that book?", "It's way too loud in here.",
    "Turn left at the next light.", "I'll call you back later tonight.", "The dog wants to go outside.",
    "Send the report to the whole team.", "Can we talk about this tomorrow?", "That sounds like a great idea.",
    "Open the window, it's hot in here.", "I forgot my password again.", "Let's start the presentation.",
]
WORDLISTS = ["/usr/share/dict/words", "/usr/share/dict/american-english", "/usr/share/cracklib/cracklib-small"]


def load_voices():
    files = sorted(glob.glob(os.path.join(VOICES, "*.onnx")))
    if not files:
        raise SystemExit(f"no Piper voices in {VOICES}: run `aurora-aopww setup`")
    return files


def _tokens(ipa):
    """IPA string -> phoneme tokens: stress marks dropped, length marks joined to their vowel."""
    s = re.sub("[ˈˌ‿ʲ ]", "", ipa)
    out = []
    for ch in s:
        if ch in "ːˑ" and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def _edit(a, b, cap):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def lexicon(voice_file):
    """{word: phoneme tokens} for a word list, cached under $AOPWW_HOME/cache."""
    cache = os.path.join(HOME, "cache", "lexicon.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    from piper_tts import PiperVoice
    v = PiperVoice.load(voice_file)
    src = next((w for w in WORDLISTS if os.path.exists(w)), None)
    words = sorted({w.strip().lower() for w in open(src, errors="ignore")} if src else set())
    words = [w for w in words if re.fullmatch(r"[a-z]{2,12}", w)]
    lex = {w: _tokens("".join(sum(v.phonemize(w), []))) for w in words}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(lex, open(cache, "w"))
    return lex


def confusables(phrase, n_per_word=14):
    """Phrases that sound like the wake word but are not it."""
    from piper_tts import PiperVoice
    vf = next((f for f in load_voices() if "lessac" in f), load_voices()[0])
    lex = lexicon(vf)
    v = PiperVoice.load(vf)
    words = re.findall(r"[A-Za-z']+", phrase)
    keys = key_words(phrase)
    out = []
    for k in keys:
        target = _tokens("".join(sum(v.phonemize(k), [])))
        cap = max(2, len(target) // 2)
        near = []
        for w, t in lex.items():
            if w == k or w.rstrip("s") == k or k.rstrip("s") == w:
                continue
            d = _edit(target, t, cap)
            if d <= cap:
                near.append((d, abs(len(t) - len(target)), w))
        near.sort()
        for _, _, w in near[:n_per_word]:
            out.append(" ".join(w.capitalize() if x.lower() == k else x for x in words))
        if len(words) > 1:
            out.append(k.capitalize())                                  # the key word alone
    if len(keys) < len(words):                                          # the opener alone ("Hey")
        out.append(" ".join(x for x in words if x.lower() not in keys))
    seen, uniq = set(), []
    for c in out:
        if c.lower() != phrase.lower() and c.lower() not in seen:
            seen.add(c.lower())
            uniq.append(c)
    return uniq


def variants(phrase):
    base = phrase.strip().rstrip(".!?")
    words = base.split()
    v = [base, base + ".", base + "!", base + "?", base.lower()]
    if len(words) > 1:
        v.append(words[0] + ", " + " ".join(words[1:]))
    return v


def word_salad(rng, lex_words, keys):
    n = rng.randint(3, 8)
    ws = [rng.choice(lex_words) for _ in range(n)]
    ws = [w for w in ws if w not in keys]
    return " ".join(ws).capitalize() + "."


# ---------------------------------------------------------------- generation (one process per worker)
_voices = None


def _init():
    global _voices
    from piper_tts import PiperVoice
    _voices = []
    for f in load_voices():
        v = PiperVoice.load(f)
        _voices.append((os.path.basename(f)[:-5], v, v.config.num_speakers))


def _synth(rnd, text):
    from piper_tts import SynthesisConfig
    from scipy.signal import resample_poly
    name, v, nspk = rnd.choice(_voices)
    cfg = SynthesisConfig(speaker_id=rnd.randrange(nspk) if nspk > 1 else None,
                          length_scale=rnd.uniform(0.75, 1.35), noise_scale=rnd.uniform(0.4, 0.9),
                          noise_w_scale=rnd.uniform(0.5, 1.0))
    audio = [ch.audio_int16_array.astype(np.float32) for ch in v.synthesize(text, syn_config=cfg)]
    x = np.concatenate(audio) if audio else np.zeros(1600, np.float32)
    sr = v.config.sample_rate
    y = resample_poly(x, 16000, sr) if sr != 16000 else x
    return name, cfg.speaker_id, cfg.length_scale, np.clip(y, -32768, 32767).astype(np.int16)


def _work(args):
    out, seed, jobs = args
    os.makedirs(out, exist_ok=True)
    rnd = random.Random(seed)
    idx = open(os.path.join(out, "index.jsonl"), "a")
    for i, (kind, text) in enumerate(jobs):
        name, spk, ls, y = _synth(rnd, text)
        fn = f"{kind}-{i:05d}.npy"
        np.save(os.path.join(out, fn), y)
        idx.write(json.dumps({"file": fn, "kind": kind, "text": text, "voice": name, "speaker": spk,
                              "speed": round(ls, 3)}) + "\n")
        idx.flush()
    return len(jobs)


def sayings(say):
    """The project's `say` as a list: one respelling, or several for a word people say more than one way
    ("Hey Oh-marchee", "Hey Oh-mah-chee", ...). Positives are spread evenly over them, so listing one twice
    gives it twice the share. Empty when there is none."""
    if isinstance(say, str):
        say = [say]
    return [s.strip() for s in (say or []) if isinstance(s, str) and s.strip()]


def spoken(phrase, say, texts):
    """The texts as the voices should read them: with `say` (a respelling such as "Hey Oh-marky" for a word
    espeak gets wrong), each of the phrase's words is swapped for the matching word of `say`. Without one, as they are.
    With several respellings the first is used: near misses need only one way of saying the shared words."""
    say = (sayings(say) or [None])[0]
    if not say:
        return list(texts)
    words, said = phrase.split(), say.split()
    if len(words) != len(said):
        return [say if t.strip().rstrip(".!?").lower() == phrase.lower() else t for t in texts]
    swap = {w.lower(): s for w, s in zip(words, said) if w.lower() != s.lower()}
    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in swap) + r")\b", re.I) if swap else None
    return [pat.sub(lambda m: swap[m.group(1).lower()], t) if pat else t for t in texts]


def generate(project, n_pos, n_neg, workers=4, seed=None, log=print):
    """Writes project/tts/b<batch>-w<k>/ (index.jsonl + .npy clips)."""
    phrase = project.phrase
    say = project.cfg.get("say")
    keys = project.cfg["keys"]
    conf = spoken(phrase, say, project.cfg.get("confusables") or [])
    rnd = random.Random(seed if seed is not None else int(time.time()))
    lex_words = [w for w in json.load(open(os.path.join(HOME, "cache", "lexicon.json"))) if len(w) > 2] \
        if os.path.exists(os.path.join(HOME, "cache", "lexicon.json")) else []
    forms = [variants(s) for s in (sayings(say) or [phrase])]
    jobs = [("pos", rnd.choice(forms[i % len(forms)])) for i in range(n_pos)]
    for _ in range(n_neg):
        r = rnd.random()
        if r < 0.45 and conf:
            jobs.append(("neg", rnd.choice(conf)))
        elif r < 0.6:
            jobs.append(("neg", rnd.choice(OTHER_WAKE)))
        elif r < 0.8 and lex_words:
            jobs.append(("neg", word_salad(rnd, lex_words, keys)))
        else:
            jobs.append(("neg", rnd.choice(SENTENCES)))
    rnd.shuffle(jobs)
    batch = 1 + max([int(m.group(1)) for d in glob.glob(project.path("tts", "b*-w*"))
                     if (m := re.search(r"/b(\d+)-w\d+$", d))] or [0])
    chunks = [(project.path("tts", f"b{batch}-w{k}"), rnd.randrange(1 << 30), jobs[k::workers]) for k in range(workers)]
    t0 = time.time()
    log(f"generating {n_pos} positives and {n_neg} negatives with {workers} workers (batch {batch})")
    with mp.get_context("spawn").Pool(workers, initializer=_init) as pool:
        res = pool.map_async(_work, chunks)
        while not res.ready():
            res.wait(10)
            sp = common.synth_progress(project)
            if sp:
                project.set_state(progress=sp["progress"], clips_done=sp["done"], clips_total=sp["total"],
                                  seconds_left=sp["seconds_left"])
        done = sum(res.get())
    log(f"generated {done} clips in {time.time() - t0:.0f} s")
    return {"batch": batch, "clips": done, "seconds": round(time.time() - t0)}
