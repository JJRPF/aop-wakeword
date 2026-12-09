# SPDX-License-Identifier: MIT
"""Write a CBLOB v1 voice-trigger model for the AOP from our own parameters (layout: docs/model-format.md).

Everything written here is ours: the front-end settings are the standard ones the format describes, and the
network and HMM come from our training. Nothing is copied from Apple's model file.
"""
import struct
from types import SimpleNamespace

import numpy as np

BLOB_SIZE = 0xA000          # the AOP takes the model in a buffer of this size (the rest is its work area)


def frontend_params():
    """Front-end settings (the attribute names vtengine.FrontEnd reads)."""
    return SimpleNamespace(sample_rate=16000, hop=160, win=400, preemph=0.97, remove_dc=True, hamming=True,
                           no_dct=False, power=True, n_mel=13, f_lo=0.0, f_hi=8000.0, warp=1.0, min_bw=0.0,
                           n_cep=13, lifter=22, floor=0.0)


def _frontend_block(fe):
    words = [
        struct.pack("<f", fe.hop * 1e7 / fe.sample_rate),
        struct.pack("<f", fe.win * 1e7 / fe.sample_rate),
        struct.pack("<f", fe.preemph),
        bytes([fe.remove_dc, fe.hamming, fe.no_dct, fe.power]),
        struct.pack("<I", fe.n_mel),
        struct.pack("<f", fe.f_lo), struct.pack("<f", fe.f_hi), struct.pack("<f", fe.warp), struct.pack("<f", fe.min_bw),
        struct.pack("<I", fe.n_cep - 1), struct.pack("<I", fe.lifter), struct.pack("<I", 1),   # + c0
        struct.pack("<f", 0.0), struct.pack("<f", 1.0),                                        # floor = 0 x 1
        struct.pack("<I", 0), struct.pack("<I", 2), struct.pack("<I", 2),
    ]
    out = b"".join(words)
    assert len(out) == 0x44
    return out


def _decoder_block(threshold, early_threshold, step_skip, early_state, refractory_s, bg_seconds=3600):
    out = struct.pack("<7I3f", 16000, 0, 1, bg_seconds, 0, step_skip, early_state,
                      threshold, early_threshold, refractory_s) + bytes(8)
    assert len(out) == 0x30
    return out


def _affine(w, bias, per_row):
    """Float W (out, in), bias (out) -> (int8 rows padded to 16, int32 bias, scale) and, if per_row,
    the per-output factors to put in a following per-unit layer."""
    n_out, n_in = w.shape
    stride = (n_in + 15) & ~15
    if per_row:
        rows = np.maximum(np.abs(w).max(1), 1e-8) / 127.0
        wq = np.rint(w / rows[:, None]).clip(-127, 127).astype(np.int8)
        scale = np.float32(1.0)
        bq = np.rint(bias / rows * 255.0).astype(np.int32)
    else:
        rows = None
        scale = np.float32(max(np.abs(w).max(), 1e-8) / 127.0)
        wq = np.rint(w / scale).clip(-127, 127).astype(np.int8)
        bq = np.rint(bias / scale * 255.0).astype(np.int32)
    padded = np.zeros((n_out, stride), np.int8)
    padded[:, :n_in] = wq
    data = padded.tobytes() + bq.astype("<i4").tobytes() + struct.pack("<f", scale)
    return data, rows


def _per_unit(a, b):
    return np.stack([np.asarray(a, np.float32), np.asarray(b, np.float32)], 1).astype("<f4").tobytes()


def network(norm_lo, norm_hi, layers, log_prior, frames=19, coeffs=13):
    """norm_lo/hi: (coeffs,) feature range mapped to [0, 1]. layers: [(W, b)] float, 247->32, 4 x 32->32, 32->n.
    log_prior: (n,) log class priors; unit 0 is the reference and is forced to 0."""
    n_in = frames * coeffs
    lo = np.tile(np.asarray(norm_lo, np.float32), frames)
    hi = np.tile(np.asarray(norm_hi, np.float32), frames)
    table = []                                         # (type, out, bytes)
    table.append((3, n_in, _per_unit(-lo, 1.0 / (hi - lo))))
    table.append((0xB, n_in, b""))
    w, b = layers[0]
    data, rows = _affine(w, b, per_row=True)
    table.append((0xC, w.shape[0], data))
    table.append((3, w.shape[0], _per_unit(np.zeros(w.shape[0]), rows)))
    table.append((0xD, w.shape[0], b""))
    for w, b in layers[1:-1]:
        table.append((8, w.shape[0], _affine(w, b, per_row=False)[0]))
    w, b = layers[-1]
    table.append((9, w.shape[0], _affine(w, b, per_row=False)[0]))
    n_out = w.shape[0]
    a = -np.asarray(log_prior, np.float32)
    a[0] = 0.0
    scale = np.ones(n_out, np.float32)
    scale[0] = 0.0
    table.append((3, n_out, _per_unit(a, scale)))

    name = bytes(12)
    head_len = 0x34 + len(name)
    body = b""
    entries = []
    for kind, out, data in table:
        off = len(body)
        entries.append(struct.pack("<4I", kind, out, off, len(data)))
        body += data + bytes((-len(data)) % 16)
    body += bytes((-len(body)) % 0x100)
    head = b"# DNNLb v1.00\n\n\n" + struct.pack("<9I", 1, len(body), 0x3B08, n_in, n_out, len(table),
                                                  frames, coeffs, len(name)) + name
    assert len(head) == head_len
    return head + b"".join(entries) + body


def hmm(keyword_states, filler_unit=0):
    """keyword_states: [(unit, mean duration in steps)]."""
    out = struct.pack("<I", 2) + struct.pack("<I", len(keyword_states))
    out += b"".join(struct.pack("<If", u, d) for u, d in keyword_states)
    out += struct.pack("<I", 1) + struct.pack("<If", filler_unit, 1.001)
    return out


def pack(net, hmm_bytes, threshold, early_threshold=None, step_skip=6, early_state=12, refractory_s=0.5,
         fe=None):
    fe = fe or frontend_params()
    if early_threshold is None:
        early_threshold = threshold + 0.12
    dec = _decoder_block(threshold, early_threshold, step_skip, early_state, refractory_s)
    front = _frontend_block(fe)
    o_dec, o_fe = 0x30, 0x60
    o_net = (o_fe + len(front) + 15) & ~15
    o_hmm = o_net + len(net)
    o_work = (o_hmm + len(hmm_bytes) + 15) & ~15
    work = BLOB_SIZE - o_work
    if work < 0x4000:
        raise ValueError(f"model too big: {o_work:#x} bytes leaves {work:#x} for the AOP's work area")
    hdr = b"CBLOBv1\n" + struct.pack("<10I", 2, o_dec, o_fe, o_net, o_net, len(net), o_hmm, len(hmm_bytes),
                                     o_work, work)
    assert len(hdr) == 0x30
    blob = bytearray(BLOB_SIZE)
    blob[0:0x30] = hdr
    blob[o_dec:o_dec + 0x30] = dec
    blob[o_fe:o_fe + len(front)] = front
    blob[o_net:o_net + len(net)] = net
    blob[o_hmm:o_hmm + len(hmm_bytes)] = hmm_bytes
    return bytes(blob)
