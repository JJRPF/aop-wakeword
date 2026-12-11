# SPDX-License-Identifier: MIT
"""How long a voice session runs: a number of takes, or a time budget. Needs numpy (skipped without)."""
import unittest
from unittest import mock

try:
    from aopww import record
except ImportError:          # the runtime's tests run on Python's standard library alone
    record = None


@unittest.skipIf(record is None, "needs numpy")
class Plan(unittest.TestCase):
    def test_default_is_thirty_takes(self):
        p = record.Plan()
        self.assertEqual((p.n, p.budget_s, p.args()), (30, None, "--takes 30"))
        self.assertIn("30 takes", p.heading())
        self.assertTrue(p.room_for_one(0))

    def test_takes(self):
        p = record.Plan(takes=50)
        self.assertEqual((p.n, p.expected(), p.args()), (50, 50, "--takes 50"))

    def test_minutes_make_more_prompts_than_fit_and_stop_on_time(self):
        p = record.Plan(minutes=5)
        self.assertEqual(p.args(), "--minutes 5")
        self.assertEqual(p.expected(), 300 // record.PER_TAKE_S)
        self.assertGreater(p.n, p.expected())
        with mock.patch.object(record.time, "time", return_value=1000.0):
            self.assertTrue(p.room_for_one(1000.0))                                   # just started
            self.assertTrue(p.room_for_one(1000.0 - 300 + record.PER_TAKE_S))       # one more fits
            self.assertFalse(p.room_for_one(1000.0 - 300 + record.PER_TAKE_S - 1))  # it would run over
            self.assertAlmostEqual(p.time_left(1000.0 - 60), 240)

    def test_one_or_the_other_and_bounds(self):
        with self.assertRaises(ValueError):
            record.Plan(takes=10, minutes=2)
        for bad in ({"takes": 2}, {"takes": 501}, {"minutes": 0.5}, {"minutes": 61}):
            with self.assertRaises(ValueError):
                record.Plan(**bad)

    def test_prompts_keep_the_mix(self):
        import random
        proj = mock.Mock()
        proj.phrase, proj.cfg = "Hey Omarchy", {"confusables": ["Hey Anarchy", "Hey Marky"]}
        takes = record.prompts(proj, 90, random.Random(1))
        self.assertEqual(len(takes), 90)
        self.assertEqual(sum(1 for k, _, _ in takes if k == "pos"), 60)


if __name__ == "__main__":
    unittest.main()
