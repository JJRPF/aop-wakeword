# SPDX-License-Identifier: MIT
"""Room-noise bed filtering and speed perturbation in training audio. Needs numpy (skipped without)."""
import os
import tempfile
import unittest

try:
    import numpy as np
    from aopww import audio
except ImportError:          # the runtime's tests run on Python's standard library alone
    np = audio = None


@unittest.skipIf(audio is None, "needs numpy")
class TestAudioNoise(unittest.TestCase):
    def test_load_noise_filters_loud_room_beds(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            quiet_dir = os.path.join(tmp, "quiet")
            loud_dir = os.path.join(tmp, "loud")
            os.makedirs(quiet_dir)
            os.makedirs(loud_dir)

            quiet = (rng.standard_normal(audio.SR * 2) * 5.0).astype(np.float32)
            loud = (rng.standard_normal(audio.SR * 2) * 107.0).astype(np.float32)
            np.save(os.path.join(quiet_dir, "room.npy"), quiet)
            np.save(os.path.join(loud_dir, "room.npy"), loud)

            orig_home = audio.HOME
            try:
                audio.HOME = os.path.join(tmp, "empty_home")
                beds = audio.load_noise([quiet_dir, loud_dir])
            finally:
                audio.HOME = orig_home

            self.assertEqual(len(beds), 1)
            self.assertLessEqual(beds[0].std(), audio.MAX_ROOM_STD)

    def test_mix_speed_perturbation(self):
        rng = np.random.default_rng(0)
        t = np.arange(audio.SR) / audio.SR
        clip = (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int16)
        beds = [np.zeros(audio.SR * 2, dtype=np.float32)]
        for _ in range(10):
            pcm, lab, (a, b) = audio.mix(clip, "pos", beds, rng, speed=True)
            self.assertEqual(pcm.dtype, np.int16)
            self.assertEqual(lab.ndim, 1)
            self.assertGreater(len(pcm), 0)
            self.assertLess(a, b)


if __name__ == "__main__":
    unittest.main()
