# SPDX-License-Identifier: MIT
"""CLI entrypoints (`aurora-aopww` and its `aopww` alias) and staged Makefile install/uninstall."""
import json
import os
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CliEntrypointsAndInstall(unittest.TestCase):
    def _env(self, home):
        env = dict(os.environ)
        env["AOPWW_HOME"] = home
        env.pop("PYTHONPATH", None)
        return env

    def test_checkout_entrypoints_and_help(self):
        primary = os.path.join(ROOT, "bin", "aurora-aopww")
        alias = os.path.join(ROOT, "bin", "aopww")

        self.assertTrue(os.path.isfile(primary) and not os.path.islink(primary))
        self.assertTrue(os.access(primary, os.X_OK))
        self.assertTrue(os.path.islink(alias))
        self.assertEqual(os.readlink(alias), "aurora-aopww")
        self.assertEqual(os.path.realpath(alias), os.path.realpath(primary))

        with tempfile.TemporaryDirectory() as home:
            env = self._env(home)
            p_help = subprocess.run([primary, "--help"], env=env, capture_output=True, text=True)
            a_help = subprocess.run([alias, "--help"], env=env, capture_output=True, text=True)
            self.assertEqual(p_help.returncode, 0, p_help.stderr)
            self.assertEqual(a_help.returncode, 0, a_help.stderr)
            self.assertIn("usage: aurora-aopww", p_help.stdout)
            self.assertEqual(p_help.stdout, a_help.stdout)

            p_stop = subprocess.run([primary, "stop", "--help"], env=env, capture_output=True, text=True)
            a_stop = subprocess.run([alias, "stop", "--help"], env=env, capture_output=True, text=True)
            self.assertEqual(p_stop.returncode, 0, p_stop.stderr)
            self.assertEqual(a_stop.returncode, 0, a_stop.stderr)
            self.assertIn("usage: aurora-aopww stop", p_stop.stdout)
            self.assertIn("--live-only", p_stop.stdout)
            self.assertEqual(p_stop.stdout, a_stop.stdout)

            for cmd in (primary, alias):
                listed = subprocess.run([cmd, "list", "--json"], env=env, capture_output=True, text=True)
                self.assertEqual(listed.returncode, 0, listed.stderr)
                parsed = json.loads(listed.stdout)
                self.assertEqual(parsed["home"], home)
                self.assertIsInstance(parsed["wake_words"], list)

            missing = subprocess.run([primary, "synth", "hey-aurora"], env=env, capture_output=True, text=True)
            self.assertEqual(missing.returncode, 1)
            self.assertIn("aurora-aopww: no environment yet", missing.stderr)

    def test_staged_make_install_and_uninstall(self):
        with tempfile.TemporaryDirectory() as stage, tempfile.TemporaryDirectory() as home:
            install = subprocess.run(
                ["make", "-s", "-C", ROOT, f"DESTDIR={stage}", "PREFIX=/usr", "install"],
                capture_output=True, text=True,
            )
            self.assertEqual(install.returncode, 0, install.stderr)

            share_root = os.path.join(stage, "usr", "share", "aop-wakeword")
            share_bin = os.path.join(share_root, "bin", "aurora-aopww")
            bin_primary = os.path.join(stage, "usr", "bin", "aurora-aopww")
            bin_alias = os.path.join(stage, "usr", "bin", "aopww")

            self.assertTrue(os.path.isfile(share_bin))
            self.assertTrue(os.access(share_bin, os.X_OK))

            for link in (bin_primary, bin_alias):
                self.assertTrue(os.path.islink(link), f"{link} should be a symlink")
                self.assertNotIn(stage, os.readlink(link), f"{link} must not embed DESTDIR")
                self.assertEqual(os.path.realpath(link), os.path.realpath(share_bin))
                self.assertTrue(os.access(link, os.X_OK), f"{link} should be executable")

            env = self._env(home)
            for cmd in (bin_primary, bin_alias):
                r = subprocess.run([cmd, "--help"], env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("usage: aurora-aopww", r.stdout)

                rs = subprocess.run([cmd, "stop", "--help"], env=env, capture_output=True, text=True)
                self.assertEqual(rs.returncode, 0, rs.stderr)
                self.assertIn("usage: aurora-aopww stop", rs.stdout)
                self.assertIn("--live-only", rs.stdout)

            # Confirm the staged script resolves T to the staged share root, not the checkout.
            probe = subprocess.run(
                ["bash", "-c", 'dirname "$(dirname "$(readlink -f "$1")")"', "_", bin_alias],
                capture_output=True, text=True,
            )
            self.assertEqual(probe.returncode, 0, probe.stderr)
            self.assertEqual(probe.stdout.strip(), os.path.realpath(share_root))

            uninstall = subprocess.run(
                ["make", "-s", "-C", ROOT, f"DESTDIR={stage}", "PREFIX=/usr", "uninstall"],
                capture_output=True, text=True,
            )
            self.assertEqual(uninstall.returncode, 0, uninstall.stderr)

            for gone in (
                bin_primary,
                bin_alias,
                os.path.join(stage, "usr", "bin", "aop-wakeword-listen"),
                os.path.join(stage, "usr", "bin", "aop-wake-action"),
                os.path.join(stage, "usr", "lib", "systemd", "user", "aop-wakeword.service"),
                os.path.join(stage, "usr", "lib", "udev", "rules.d", "70-aop-voicetrigger.rules"),
                share_root,
                os.path.join(stage, "usr", "lib", "aop-wakeword"),
            ):
                self.assertFalse(os.path.lexists(gone), f"{gone} should be removed by uninstall")


if __name__ == "__main__":
    unittest.main()
