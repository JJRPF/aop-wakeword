# SPDX-License-Identifier: MIT
"""The ready-made wake words in models/: complete, readable, and what `aopww install NAME` picks."""
import json
import os
import tempfile
import types
import unittest
from unittest import mock

from aopww import common

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


class Bundled(unittest.TestCase):
    def test_each_model_is_complete(self):
        found = common.bundled()
        self.assertIn("hey-aurora", found)
        for slug, meta in found.items():
            self.assertEqual(meta["slug"], slug)
            self.assertTrue(meta["phrase"])
            self.assertIsInstance(meta["threshold"], float)
            self.assertEqual(os.path.getsize(os.path.join(MODELS, slug + ".bin")), 0xA000)

    @unittest.skipUnless(HAVE_NUMPY, "numpy")
    def test_the_cpu_engine_reads_them(self):
        from aopww import engine
        for slug, meta in common.bundled().items():
            blob = engine.Blob(open(os.path.join(MODELS, slug + ".bin"), "rb").read())
            self.assertAlmostEqual(blob.threshold, meta["threshold"], places=4)

    def test_install_picks_a_ready_made_one_unless_the_user_made_their_own(self):
        from aopww import __main__ as cli
        from aopww import device
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(common, "HOME", home), mock.patch.object(cli, "list_projects", lambda: []), \
                mock.patch.object(device, "install_bundled", return_value={"bundled": True}) as b:
            r = cli.cmd_install(types.SimpleNamespace(name="Hey Aurora", live_only=False))
            self.assertEqual(r, {"bundled": True})
            b.assert_called_once_with("hey-aurora", boot=True)

    def test_a_missing_directory_is_no_models(self):
        with mock.patch.object(common, "BUNDLED", "/nonexistent"):
            self.assertEqual(common.bundled(), {})

    def test_listing_says_which_are_ready_made(self):
        from aopww import __main__ as cli
        with tempfile.TemporaryDirectory() as home, mock.patch.object(common, "HOME", home):
            out = cli.cmd_list(mock.Mock())
        names = {w["name"]: w for w in out["wake_words"]}
        self.assertTrue(names["hey-aurora"]["ready_made"])
        json.dumps(out)


if __name__ == "__main__":
    unittest.main()


class ModelFile(unittest.TestCase):
    """aopww install FILE.bin: a model from the library or a friend, read with the standard library."""

    def blob(self, threshold=0.9, magic=b"CBLOBv1\n", size=0xA000):
        import struct
        b = bytearray(size)
        b[:len(magic)] = magic
        struct.pack_into("<10I", b, 8, 2, 0x30, 0x60, 0, 0, 0, 0, 0, 0, 0)
        struct.pack_into("<f", b, 0x30 + 28, threshold)
        return bytes(b)

    def setUp(self):
        from aopww import device
        self.device = device
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, data):
        p = os.path.join(self.tmp.name, name)
        with open(p, "wb" if isinstance(data, bytes) else "w") as f:
            f.write(data)
        return p

    def test_a_downloaded_pair_is_read(self):
        p = self.write("hey-computer.bin", self.blob(0.85))
        self.write("model.json", json.dumps({"phrase": "Hey Computer", "license": "CC0-1.0", "author": "x",
                                             "threshold": "ignored, the file says"}))
        m = self.device.read_file(p)
        self.assertEqual((m["phrase"], m["threshold"], m["license"]), ("Hey Computer", 0.85, "CC0-1.0"))

    def test_the_phrase_can_be_given(self):
        p = self.write("x.bin", self.blob())
        self.assertEqual(self.device.read_file(p, "Hey Moss")["phrase"], "Hey Moss")
        with self.assertRaises(SystemExit):
            self.device.read_file(p)

    def test_anything_else_is_refused(self):
        for data in (self.blob(magic=b"NOTABLOB"), self.blob(size=0x9000), self.blob(size=0xA001)):
            with self.assertRaises(SystemExit):
                self.device.read_file(self.write("bad.bin", data), "Hey")

    def test_install_routes_a_file_path(self):
        from aopww import __main__ as cli
        p = self.write("y.bin", self.blob())
        with mock.patch.object(self.device, "install_file", return_value={"ok": 1}) as f:
            cli.cmd_install(types.SimpleNamespace(name=p, phrase="Hey", live_only=True))
            f.assert_called_once_with(p, "Hey", boot=False)
