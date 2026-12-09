# SPDX-License-Identifier: MIT
"""The second check (aopww/check.py) on synthetic scores: the rule, not the model. Needs numpy (skipped without)."""
import unittest

try:
    import numpy as np
    from aopww import check
except ImportError:          # the runtime's tests run on Python's standard library alone
    np = None


class FakeBlob:
    threshold = 0.9
    step_skip = 2
    hop = 160
    win = 400
    sample_rate = 16000

    @classmethod
    def frames_per_second(cls):
        return cls.sample_rate / cls.hop


@unittest.skipIf(np is None, "numpy not installed")
class SecondPass(unittest.TestCase):
    def setUp(self):
        self.calls, self.since = [], []
        self.real = check.V.run

        def run(blob, x, since=0):  # a channel's "score" is its first sample / 1000, minus its phase in hops
            self.calls.append(len(x))
            self.since.append(since)
            return float(x[0]) / 1000 - 0.01 * ((self.n - len(x)) // blob.hop), None, []
        check.V.run = run

    def tearDown(self):
        check.V.run = self.real

    def frames(self, *firsts):
        self.n = 4000
        f = np.zeros((self.n, len(firsts)), np.int16)
        f[:] = np.array(firsts, np.int16)
        return f

    def test_each_channel_is_scored_at_every_frame_phase_and_keeps_its_best(self):
        scores, _ = check.second_pass(FakeBlob, self.frames(950))
        self.assertEqual(len(self.calls), FakeBlob.step_skip + 1)
        self.assertAlmostEqual(scores[0], 0.95)

    def test_two_channels_must_reach_the_threshold(self):
        self.assertTrue(check.second_pass(FakeBlob, self.frames(950, 800, 920))[1])
        self.assertFalse(check.second_pass(FakeBlob, self.frames(950, 800, 850))[1])

    def test_a_mono_microphone_needs_its_one_channel(self):
        self.assertTrue(check.second_pass(FakeBlob, self.frames(910))[1])
        self.assertFalse(check.second_pass(FakeBlob, self.frames(890))[1])

    def test_only_the_last_seconds_count(self):
        check.second_pass(FakeBlob, self.frames(950), recent=0.1)   # 4000 samples = 0.25 s: score from 0.15 s on
        self.assertEqual(self.since[0], 15)
        check.second_pass(FakeBlob, self.frames(950), recent=10)
        self.assertEqual(self.since[-1], 0)

    def test_the_margin_raises_the_bar(self):
        self.assertFalse(check.second_pass(FakeBlob, self.frames(950, 950), margin=0.1)[1])


if __name__ == "__main__":
    unittest.main()
