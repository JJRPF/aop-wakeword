# SPDX-License-Identifier: MIT
"""Device status helpers (aopww/device.py): capture_privacy sysfs parsing."""
import os
import tempfile
import unittest

try:
    from aopww import device
except ImportError:          # the runtime's tests run on Python's standard library alone
    device = None


@unittest.skipIf(device is None, "numpy not installed")
class DeviceCapturePrivacy(unittest.TestCase):
    def test_capture_privacy_reads_sysfs_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = os.path.join(tmp, "mod")
            vt = os.path.join(tmp, "vt")
            drm = os.path.join(tmp, "drm")
            os.makedirs(mod)
            os.makedirs(vt)
            os.makedirs(os.path.join(drm, "card1-eDP-1"))
            for k, v in (("mode", "1"), ("panel_off", "revoke"), ("style", "auto"),
                         ("camera", "auto"), ("uncovered", "0")):
                with open(os.path.join(mod, k), "w") as f:
                    f.write(v + "\n")
            with open(os.path.join(vt, "capture_privacy_indicator"), "w") as f:
                f.write("kernel\n")
            with open(os.path.join(vt, "capture_active"), "w") as f:
                f.write("1\n")
            with open(os.path.join(drm, "card1-eDP-1", "capture_indicator"), "w") as f:
                f.write("mic 1444 25 14 14 dot\n")

            got = device.capture_privacy(sysfs_mod=mod, sysfs_vt=vt, sysfs_drm=drm)
            self.assertEqual(got, {
                "mode": 1,
                "panel_off": "revoke",
                "style": "auto",
                "camera": "auto",
                "uncovered": 0,
                "voicetrigger_indicator": "kernel",
                "voicetrigger_active": True,
                "panel_indicator": "mic 1444 25 14 14 dot",
            })

    def test_capture_privacy_returns_none_when_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(device.capture_privacy(
                sysfs_mod=os.path.join(tmp, "missing_mod"),
                sysfs_vt=os.path.join(tmp, "missing_vt"),
                sysfs_drm=os.path.join(tmp, "missing_drm"),
            ))


if __name__ == "__main__":
    unittest.main()
