# The voice-trigger model format

The AOP's voice trigger takes one model from the host when it is configured (`write()` on `/dev/aop-voicetrigger`,
see the kernel's `Documentation/ABI/testing/dev-aop-voicetrigger`). The kernel zero-pads it to 0xa000 bytes; the
engine uses the tail as its work area. This page describes the format as `aopww/blob.py` writes it and
`aopww/engine.py` runs it. Both were written from this description. It was worked out by observing the firmware's
behaviour with models of our own, not from Apple's code, and it was checked against the scores the AOP reports.

## Container

`CBLOBv1\n`, then little-endian u32 words: 2, then the offset of each section: the decoder block (0x30), the front-end
block (0x60), an optional cepstral-mean block (empty: its start equals the next start), the network's offset and
size, the HMM's offset and size, the work area's offset and size, then 0x3e80 and 0.

## Decoder block (12 words)

Sample rate (16000) · keyword model index · filler model index · background time constant in seconds · 0 ·
**step skip** (the network and one decoder step run on every (skip + 1)th frame) · early state · **threshold** ·
early threshold · refractory time in seconds · flags (0: the score is normalized by length).

## Front end (0x44 bytes)

Hop and window in 100 ns units (160 and 400 samples) · pre-emphasis (0.97) · flag bytes (remove the frame mean,
Hamming window, DCT, power spectrum) · mel filter count (13) · 0 to 8000 Hz · 1.0 · 0 · cepstra (12 plus c0) ·
lifter (22) · 0 · 0 · 1.0 · 0 · 2 · 2.

Per frame: y[i] = s[i+1] - 0.97 s[i] over 401 samples; subtract the mean; Hamming; 512-point FFT; |X|^2 + 1; 13
triangular mel filters (edges at f / 8000 x 257 bins, rounded to the nearest bin); natural log; orthonormal DCT-II
(c0 weighted 1.00015, the others liftered by 1 + 11 sin(pi i / 22)); c0 moved last. 13 values per frame, 100 frames
a second.

## Context

19 frames centred on the frame (9 on each side; the first frame repeated at the start), oldest first: 247 inputs.

## Network

`# DNNLb v1.00\n\n\n`, then: 1, data size, feature flags (0x3b08), inputs, outputs, layer count, 19, 13, the name's
length and the name, then 16 bytes per layer (type, output size, data offset, data size; offsets 16-aligned), then the
data. Layer types:

- 3: per unit (x + a) x b, from (a, b) float pairs.
- 0xb: clamp to [0, 1]. 0xd: logistic.
- 0xc: affine. The input is quantized to u8 = round-half-even(255 x); int8 weights, one row per output padded to a
  multiple of 16; int32 biases; one float s: y = (s / 255) x (sum q w + bias).
- 8: the same affine, then logistic. 9: the same affine, then log-softmax.

aopww trains a network of this shape: 3 (scale to [0, 1]) · 0xb · 0xc 247 -> 32 · 3 · 0xd · four 32 -> 32 layers ·
9 (32 -> 8) · 3 (log posterior minus log prior). Its 8 units: 0 is the reference (always 0), 1 silence, 2..7 six parts
of the phrase in order.

## HMM

A u32 count, then per model: u32 n, then n x (u32 unit, f32 mean duration d). The keyword model is a short pause (unit
1) followed by the phrase's units 2..7; the filler model is unit 0. Each state stays with probability 1 - 1/d. A
background state (the filler unit, staying with 1 - 1/(100 x time constant)) feeds the keyword's first state.

At each decoder step the scores are made relative to the background, so entering the keyword costs 0. The score of the
path that has left the last state, divided by its length in steps, is compared with the threshold. Above it, and
outside the refractory time after the last detection, the trigger fires. Its report carries the phrase's start, its
length and the score.
