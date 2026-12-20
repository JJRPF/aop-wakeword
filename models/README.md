# Ready-made wake words

Each wake word here is a model file (`<slug>.bin`, a 40 KiB CBLOB v1 model for the AOP) and its details
(`<slug>.json`: the phrase and the threshold). They ship with aop-wakeword but nothing listens until you pick one:

```bash
aopww install hey-aurora
```

The models hold network weights only, no audio. They are released under the repository's MIT license.

## hey-aurora: "Hey Aurora"

Trained with `aopww train` on speech that is free to use for this:

| Source | What | License |
|---|---|---|
| Piper voice `en_US-libritts_r-medium` | synthetic speech, many speakers (from LibriTTS-R) | CC BY 4.0 |
| Piper voice `en_GB-vctk-medium` | synthetic speech, many speakers (from VCTK) | CC BY 4.0 |
| Piper voice `en_GB-alba-medium` | synthetic speech, one speaker | CC BY 4.0 |
| Piper voice `en_US-joe-medium` | synthetic speech, one speaker | CC0 |
| Kokoro-82M (hexgrad) | synthetic speech, 28 English voices and blends of two | Apache-2.0 |
| The author's own takes | 30 recordings: 20 of the phrase, 10 near misses | contributed under MIT |

Piper voices with non-commercial or unclear terms (`ryan`, `hfc_female`, `lessac`, `amy`) were left out.

Credits: LibriTTS-R (Koizumi et al., 2023), the CSTR VCTK Corpus (Yamagishi et al., University of Edinburgh),
Piper (Rhasspy / Open Home Foundation), Kokoro-82M (hexgrad).
