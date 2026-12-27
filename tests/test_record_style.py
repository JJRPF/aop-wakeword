# SPDX-License-Identifier: MIT
"""Recording style override and aurora-aopww launcher command. Needs numpy (skipped without)."""
import random
import unittest
from unittest import mock

try:
    from aopww import record
except ImportError:          # the runtime's tests run on Python's standard library alone
    record = None


class _Project:
    slug = "hey-omarchy"
    phrase = "Hey Omarchy"
    cfg = {}

    def path(self, *parts):
        return "/tmp/fake/" + "/".join(parts)


@unittest.skipIf(record is None, "needs numpy")
class RecordStyle(unittest.TestCase):
    def test_style_for_every_take(self):
        takes = record.prompts(_Project(), 9, random.Random(1), style="quickly, no pause after Hey")
        pos = [t for t in takes if t[0] == "pos"]
        self.assertEqual(len(pos), 6)
        self.assertTrue(all(t[2] == "quickly, no pause after Hey" for t in pos))

    def test_default_mix(self):
        takes = record.prompts(_Project(), 30, random.Random(1))
        self.assertGreater(len({t[2] for t in takes if t[0] == "pos"}), 3)

    def test_session_launches_aurora_aopww_with_plan_and_style(self):
        with mock.patch.object(record.sys.stdin, "isatty", return_value=False), \
             mock.patch.object(record, "_hypr_exec", return_value=False):
            res = record.session(_Project(), record.Plan(minutes=5), style="quietly")
        self.assertFalse(res["opened"])
        cmd = res["ask_the_owner_to_run"]
        self.assertIn("bin/aurora-aopww", cmd)
        self.assertIn("--minutes 5", cmd)
        self.assertIn("--style quietly", cmd)


if __name__ == "__main__":
    unittest.main()
