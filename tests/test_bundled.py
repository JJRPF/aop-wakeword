# SPDX-License-Identifier: MIT
"""Ready-made models (common.bundled, device.install_bundled) and model files (aurora-aopww install FILE.bin)."""
import json
import os
import struct
import tempfile
import types
import unittest
from unittest import mock

from aopww import __main__ as cli
from aopww import common, device

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


def make_blob(threshold=0.9, magic=b"CBLOBv1\n", size=0xA000, n_sections=2):
    b = bytearray(size)
    b[:len(magic)] = magic
    struct.pack_into("<10I", b, 8, n_sections, 0x30, 0x60, 0, 0, 0, 0, 0, 0, 0)
    struct.pack_into("<f", b, 0x30 + 28, threshold)
    return bytes(b)


class Bundled(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.models_dir = os.path.join(self.tmp.name, "models")
        self.home_dir = os.path.join(self.tmp.name, "home")
        os.makedirs(self.models_dir)
        os.makedirs(self.home_dir)

    def _add_bundled(self, slug, phrase, threshold=0.9):
        with open(os.path.join(self.models_dir, slug + ".bin"), "wb") as f:
            f.write(make_blob(threshold=threshold))
        meta = {"slug": slug, "phrase": phrase, "threshold": threshold}
        with open(os.path.join(self.models_dir, slug + ".json"), "w") as f:
            json.dump(meta, f)
        return meta

    def test_bundled_discovers_pairs_and_ignores_incomplete_or_bad_json(self):
        self._add_bundled("hey-aurora", "Hey Aurora", 0.88)
        with open(os.path.join(self.models_dir, "orphan.json"), "w") as f:
            json.dump({"phrase": "Orphan"}, f)
        with open(os.path.join(self.models_dir, "broken.bin"), "wb") as f:
            f.write(make_blob())
        with open(os.path.join(self.models_dir, "broken.json"), "w") as f:
            f.write("{not json")

        with mock.patch.object(common, "BUNDLED", self.models_dir):
            found = common.bundled()
        self.assertEqual(list(found.keys()), ["hey-aurora"])
        self.assertEqual(found["hey-aurora"]["phrase"], "Hey Aurora")
        self.assertEqual(found["hey-aurora"]["threshold"], 0.88)

    def test_any_real_bundled_models_are_complete(self):
        found = common.bundled()
        for slug, meta in found.items():
            self.assertEqual(meta["slug"], slug)
            self.assertTrue(meta["phrase"])
            self.assertIsInstance(meta["threshold"], float)
            path = os.path.join(MODELS, slug + ".bin")
            self.assertEqual(os.path.getsize(path), 0xA000)
            if HAVE_NUMPY:
                from aopww import engine
                with open(path, "rb") as f:
                    blob = engine.Blob(f.read())
                self.assertAlmostEqual(blob.threshold, meta["threshold"], places=4)

    def test_a_missing_directory_is_no_models(self):
        with mock.patch.object(common, "BUNDLED", "/nonexistent"):
            self.assertEqual(common.bundled(), {})

    def test_install_picks_a_ready_made_one_unless_the_user_made_their_own(self):
        self._add_bundled("hey-aurora", "Hey Aurora")
        with mock.patch.object(common, "BUNDLED", self.models_dir), \
                mock.patch.object(common, "HOME", self.home_dir), \
                mock.patch.object(device, "install_bundled", return_value={"bundled": True}) as b:
            r = cli.cmd_install(types.SimpleNamespace(name="Hey Aurora", phrase=None, live_only=False))
            self.assertEqual(r, {"bundled": True})
            b.assert_called_once_with("hey-aurora", boot=True)

        # Once the user has their own project with the same slug, install uses their project instead.
        proj_dir = os.path.join(self.home_dir, "projects", "hey-aurora")
        os.makedirs(proj_dir)
        with open(os.path.join(proj_dir, "project.json"), "w") as f:
            json.dump({"phrase": "Hey Aurora", "slug": "hey-aurora"}, f)
        with mock.patch.object(common, "BUNDLED", self.models_dir), \
                mock.patch.object(common, "HOME", self.home_dir), \
                mock.patch.object(device, "install", return_value={"own": True}) as own, \
                mock.patch.object(device, "install_bundled") as b:
            r = cli.cmd_install(types.SimpleNamespace(name="Hey Aurora", phrase=None, live_only=True))
            self.assertEqual(r, {"own": True})
            own.assert_called_once()
            self.assertEqual(own.call_args.kwargs, {"boot": False})
            b.assert_not_called()

    def test_install_bundled_passes_model_and_metadata(self):
        meta = self._add_bundled("hey-aurora", "Hey Aurora", 0.91)
        with mock.patch.object(common, "BUNDLED", self.models_dir), \
                mock.patch.object(device, "_install", return_value={"installed": True}) as inst:
            r = device.install_bundled("hey-aurora", boot=False)
            self.assertEqual(r, {"installed": True})
            inst.assert_called_once_with(os.path.join(self.models_dir, "hey-aurora.bin"), meta, False)

    def test_listing_says_which_are_ready_made(self):
        self._add_bundled("hey-aurora", "Hey Aurora")
        self._add_bundled("hey-neon", "Hey Neon")
        proj_dir = os.path.join(self.home_dir, "projects", "hey-neon")
        os.makedirs(proj_dir)
        with open(os.path.join(proj_dir, "project.json"), "w") as f:
            json.dump({"phrase": "Hey Neon", "slug": "hey-neon"}, f)
        with mock.patch.object(common, "BUNDLED", self.models_dir), \
                mock.patch.object(common, "HOME", self.home_dir):
            out = cli.cmd_list(mock.Mock())
        names = {w["name"]: w for w in out["wake_words"]}
        self.assertTrue(names["hey-aurora"]["ready_made"])
        self.assertNotIn("ready_made", names["hey-neon"])
        json.dumps(out)


class ModelFile(unittest.TestCase):
    """aurora-aopww install FILE.bin: a model from the library or a friend, read with the standard library."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, data):
        p = os.path.join(self.tmp.name, name)
        with open(p, "wb" if isinstance(data, bytes) else "w") as f:
            f.write(data)
        return p

    def test_a_downloaded_pair_is_read(self):
        p = self.write("hey-computer.bin", make_blob(0.85))
        self.write("model.json", json.dumps({"phrase": "Hey Computer", "license": "CC0-1.0", "author": "x",
                                             "threshold": "ignored, the file says"}))
        m = device.read_file(p)
        self.assertEqual((m["phrase"], m["threshold"], m["license"]), ("Hey Computer", 0.85, "CC0-1.0"))

        # FILE.json takes precedence over model.json.
        self.write("hey-computer.json", json.dumps({"phrase": "Hey Specific", "license": "MIT"}))
        m2 = device.read_file(p)
        self.assertEqual((m2["phrase"], m2["license"]), ("Hey Specific", "MIT"))

    def test_the_phrase_can_be_given(self):
        p = self.write("x.bin", make_blob())
        self.assertEqual(device.read_file(p, "Hey Moss")["phrase"], "Hey Moss")
        with self.assertRaises(SystemExit):
            device.read_file(p)

    def test_anything_else_is_refused(self):
        for data in (make_blob(magic=b"NOTABLOB"), make_blob(size=0x9000), make_blob(size=0xA001),
                     make_blob(n_sections=1)):
            with self.assertRaises(SystemExit):
                device.read_file(self.write("bad.bin", data), "Hey")

        p = self.write("badjson.bin", make_blob())
        self.write("badjson.json", "{broken")
        with self.assertRaises(SystemExit):
            device.read_file(p, "Hey")

    def test_install_file_passes_parsed_metadata(self):
        p = self.write("y.bin", make_blob(0.82))
        with mock.patch.object(device, "_install", return_value={"installed": True}) as inst:
            r = device.install_file(p, "Hey Moss", boot=False)
            self.assertEqual(r, {"installed": True})
            inst.assert_called_once()
            path_arg, meta_arg, boot_arg = inst.call_args.args
            self.assertEqual(path_arg, p)
            self.assertEqual(meta_arg["phrase"], "Hey Moss")
            self.assertEqual(meta_arg["threshold"], 0.82)
            self.assertFalse(boot_arg)

    def test_install_routes_a_file_path(self):
        p = self.write("y.bin", make_blob())
        with mock.patch.object(device, "install_file", return_value={"ok": 1}) as f:
            cli.cmd_install(types.SimpleNamespace(name=p, phrase="Hey", live_only=True))
            f.assert_called_once_with(p, "Hey", boot=False)


if __name__ == "__main__":
    unittest.main()
