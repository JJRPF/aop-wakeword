import random

from aopww import record


class P:
    phrase = "Hey Omarchy"
    cfg = {}


def test_style_for_every_take():
    takes = record.prompts(P(), 9, random.Random(1), style="quickly, no pause after Hey")
    pos = [t for t in takes if t[0] == "pos"]
    assert len(pos) == 6 and all(t[2] == "quickly, no pause after Hey" for t in pos)


def test_default_mix():
    takes = record.prompts(P(), 30, random.Random(1))
    assert len({t[2] for t in takes if t[0] == "pos"}) > 3
