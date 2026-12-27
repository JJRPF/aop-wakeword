# SPDX-License-Identifier: MIT
"""Stop listening (device.stop, CLI `aopww stop`, and TUI stop-listening option)."""
import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

try:
    from aopww import __main__ as cli
    from aopww import device
except ImportError:
    cli = device = None

try:
    from aopww import tui
except ImportError:
    tui = None


def _fake_systemctl(active_after="inactive", stop_rc=0, stop_err=""):
    def run(cmd, *args, **kwargs):
        if cmd[:3] == ["systemctl", "--user", "stop"]:
            return subprocess.CompletedProcess(cmd, stop_rc, stdout="", stderr=stop_err)
        if cmd[:3] == ["systemctl", "--user", "is-active"]:
            rc = 0 if active_after == "active" else 3
            return subprocess.CompletedProcess(cmd, rc, stdout=active_after + "\n", stderr="")
        raise AssertionError(f"unexpected subprocess.run: {cmd}")
    return run


@unittest.skipIf(device is None, "numpy not installed")
class StopDeviceAndCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.user_dir = os.path.join(self.tmp.name, "user")
        self.run_dir = os.path.join(self.tmp.name, "run")
        os.makedirs(os.path.join(self.user_dir, "projects", "hey-aurora"), exist_ok=True)
        os.makedirs(self.run_dir, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _seed(self, d, phrase):
        with open(os.path.join(d, "active.bin"), "wb") as f:
            f.write(b"CBLOB")
        with open(os.path.join(d, "active.json"), "w") as f:
            json.dump({"phrase": phrase, "slug": phrase.lower().replace(" ", "-")}, f)

    def test_stop_default_stops_service_and_clears_live_and_boot_files(self):
        self._seed(self.user_dir, "Hey Aurora")
        self._seed(self.run_dir, "Hey Neon")
        open(os.path.join(self.run_dir, "quiet"), "w").close()
        with mock.patch.object(device, "USER_DIR", self.user_dir), \
             mock.patch.object(device, "RUN_DIR", self.run_dir), \
             mock.patch.object(device, "kernel_interface", return_value=True), \
             mock.patch.object(device.subprocess, "run", side_effect=_fake_systemctl("inactive")):
            res = device.stop(boot=True)
        self.assertTrue(res["stopped"])
        self.assertEqual(res["listener"], "inactive")
        self.assertEqual(res["aop_state"], "off")
        self.assertTrue(res["cleared_boot_default"])
        self.assertEqual(res["previous"]["phrase"], "Hey Neon")
        self.assertEqual(len(res["removed"]), 5)
        self.assertFalse(os.path.exists(os.path.join(self.user_dir, "active.bin")))
        self.assertFalse(os.path.exists(os.path.join(self.user_dir, "active.json")))
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "active.bin")))
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "quiet")))
        self.assertTrue(os.path.isdir(os.path.join(self.user_dir, "projects", "hey-aurora")))

    def test_stop_live_only_keeps_boot_default(self):
        self._seed(self.user_dir, "Hey Aurora")
        self._seed(self.run_dir, "Hey Neon")
        with mock.patch.object(device, "USER_DIR", self.user_dir), \
             mock.patch.object(device, "RUN_DIR", self.run_dir), \
             mock.patch.object(device, "kernel_interface", return_value=True), \
             mock.patch.object(device.subprocess, "run", side_effect=_fake_systemctl("inactive")):
            res = device.stop(boot=False)
        self.assertTrue(res["stopped"])
        self.assertFalse(res["cleared_boot_default"])
        self.assertTrue(os.path.exists(os.path.join(self.user_dir, "active.bin")))
        self.assertTrue(os.path.exists(os.path.join(self.user_dir, "active.json")))
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "active.bin")))

    def test_stop_is_idempotent_when_already_stopped(self):
        with mock.patch.object(device, "USER_DIR", self.user_dir), \
             mock.patch.object(device, "RUN_DIR", self.run_dir), \
             mock.patch.object(device, "kernel_interface", return_value=True), \
             mock.patch.object(device.subprocess, "run", side_effect=_fake_systemctl("inactive", stop_rc=5)):
            res = device.stop(boot=True)
        self.assertTrue(res["stopped"])
        self.assertEqual(res["removed"], [])
        self.assertIsNone(res["previous"])

    def test_stop_reports_failure_if_service_stays_active(self):
        with mock.patch.object(device, "USER_DIR", self.user_dir), \
             mock.patch.object(device, "RUN_DIR", self.run_dir), \
             mock.patch.object(device, "kernel_interface", return_value=False), \
             mock.patch.object(device.subprocess, "run",
                               side_effect=_fake_systemctl("active", stop_rc=1, stop_err="bus unavailable")):
            res = device.stop(boot=True)
        self.assertFalse(res["stopped"])
        self.assertEqual(res["listener"], "active")
        self.assertEqual(res["error"], "bus unavailable")

    def test_cli_stop_and_live_only_and_failure_exit_code(self):
        buf = io.StringIO()
        with mock.patch.object(device, "stop", return_value={"stopped": True, "listener": "inactive"}) as m:
            with redirect_stdout(buf):
                cli.main(["stop", "--json"])
            m.assert_called_once_with(boot=True)
        self.assertTrue(json.loads(buf.getvalue())["stopped"])

        buf = io.StringIO()
        with mock.patch.object(device, "stop", return_value={"stopped": True, "listener": "inactive"}) as m:
            with redirect_stdout(buf):
                cli.main(["stop", "--live-only", "--json"])
            m.assert_called_once_with(boot=False)

        buf = io.StringIO()
        with mock.patch.object(device, "stop", return_value={"stopped": False, "listener": "active"}):
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                cli.main(["stop", "--json"])
        self.assertEqual(cm.exception.code, 2)


@unittest.skipIf(tui is None, "textual/numpy not installed")
class StopTui(unittest.TestCase):
    def test_tui_has_stop_listening_binding(self):
        keys = {b.key: b.action for b in tui.AopwwTui.BINDINGS}
        self.assertEqual(keys.get("x"), "stop_listening")

    def test_ensure_scorer_clears_when_no_active_model(self):
        app = tui.AopwwTui()
        app.scorer = object()
        app.scorer_key = ("/tmp/active.bin", 1.0)
        app.view_thr = 0.85
        with mock.patch.object(tui.device, "active_model", return_value=None):
            app.ensure_scorer()
        self.assertIsNone(app.scorer)
        self.assertIsNone(app.scorer_key)
        self.assertIsNone(app.view_thr)

    def test_action_stop_listening_runs_stop_and_refreshes(self):
        app = tui.AopwwTui()
        app.scorer = object()
        app.scorer_key = ("/tmp/active.bin", 1.0)
        app.view_thr = 0.85
        logs = []
        app.call_from_thread = lambda fn, *a, **kw: fn(*a, **kw)
        app.log_line = logs.append
        app.refresh_status = mock.MagicMock()
        app.refresh_words = mock.MagicMock()
        with mock.patch.object(tui, "run_cli", return_value=({"stopped": True}, "")) as m_cli:
            tui.AopwwTui.action_stop_listening.__wrapped__(app)
        m_cli.assert_called_once_with("stop")
        self.assertIsNone(app.scorer)
        self.assertIsNone(app.scorer_key)
        self.assertIsNone(app.view_thr)
        app.refresh_status.assert_called_once_with(force=True)
        app.refresh_words.assert_called_once_with()
        self.assertTrue(any("stopped listening" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
