# SPDX-License-Identifier: MIT
"""The session listener (system/aop-wakeword-listen): event decoding and model choice. Standard library only."""
import importlib.machinery
import importlib.util
import json
import os
import struct
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def load_listener(env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        path = os.path.join(HERE, "..", "system", "aop-wakeword-listen")
        loader = importlib.machinery.SourceFileLoader("aop_wakeword_listen", path)
        spec = importlib.util.spec_from_loader(loader.name, loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Listener(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = os.path.join(self.tmp.name, "data")
        self.run_dir = os.path.join(self.tmp.name, "run")
        self.m = load_listener({"XDG_DATA_HOME": self.data, "XDG_RUNTIME_DIR": self.run_dir,
                                "AOP_WAKEWORD_MODEL": ""})

    def tearDown(self):
        self.tmp.cleanup()

    def test_an_event_is_32_bytes_as_the_abi_says(self):
        self.assertEqual(self.m.EVENT.size, 32)

    def test_whole_records_are_decoded_and_a_partial_one_ignored(self):
        rec = struct.pack("<QQQfI", 5_000_000_000, 123, 456, 0.75, 0)
        got = list(self.m.events(rec * 2 + rec[:10]))
        self.assertEqual(got, [(5.0, 123, 456, 0.75)] * 2)

    def _model(self, d, phrase):
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "active.bin"), "wb").write(b"CBLOB")
        json.dump({"phrase": phrase}, open(os.path.join(d, "active.json"), "w"))

    def test_the_desktop_sees_whether_it_listens_and_what_it_heard(self):
        self._model(os.path.join(self.data, "aopww"), "Hey Aurora")
        state = os.path.join(self.run_dir, "aopww", "listening.json")
        self.m.mark(b"model")
        self.assertEqual(json.load(open(state))["phrase"], "Hey Aurora")
        self.m.mark(b"model", heard={"time": 1.0, "phrase": "Hey Aurora", "score": 1.1})
        self.assertEqual(json.load(open(os.path.join(self.run_dir, "aopww", "heard.json")))["score"], 1.1)
        self.m.mark(None)
        self.assertFalse(os.path.exists(state))
        self.m.mark(None)                                   # already gone: no error
        self.assertEqual(sorted(os.listdir(os.path.join(self.run_dir, "aopww"))), ["heard.json"])

    def test_the_installed_model_is_used(self):
        self._model(os.path.join(self.data, "aopww"), "Hey Aurora")
        self.assertEqual(self.m.model_path(), os.path.join(self.data, "aopww", "active.bin"))
        self.assertEqual(self.m.phrase(), "Hey Aurora")

    def test_a_live_only_model_comes_first(self):
        self._model(os.path.join(self.data, "aopww"), "Hey Aurora")
        self._model(os.path.join(self.run_dir, "aopww"), "Hey Neon")
        self.assertEqual(self.m.model_path(), os.path.join(self.run_dir, "aopww", "active.bin"))
        self.assertEqual(self.m.phrase(), "Hey Neon")

    def test_the_model_goes_to_the_device_in_one_write(self):
        self._model(os.path.join(self.data, "aopww"), "Hey Aurora")
        r, w = os.pipe()
        try:
            self.assertTrue(self.m.load(w))
            self.assertEqual(os.read(r, 100), b"CBLOB")
        finally:
            os.close(r)
            os.close(w)

    def test_no_model_listens_to_nothing(self):
        r, w = os.pipe()
        try:
            self.assertFalse(self.m.load(w))
        finally:
            os.close(r)
            os.close(w)

    def _sound(self, root, cards):
        """A fake /proc/asound and /sys/class/sound: cards = {card: {pcm dir: (id, indicator or None)}}."""
        asound, sysfs = os.path.join(root, "asound"), os.path.join(root, "sound")
        for card, pcms in cards.items():
            for pcm, (pid, ind) in pcms.items():
                d = os.path.join(asound, f"card{card}", pcm)
                os.makedirs(d)
                open(os.path.join(d, "info"), "w").write(f"card: {card}\nid: {pid}\nname: x\n")
                if ind is not None:
                    s = os.path.join(sysfs, f"pcmC{card}D{pcm[3:-1]}c")
                    os.makedirs(s)
                    open(os.path.join(s, "capture_privacy_indicator"), "w").write(ind + "\n")
        return asound, sysfs

    def test_the_lpai_pcm_is_found_by_its_id_with_its_indicator(self):
        a, s = self._sound(self.tmp.name, {0: {"pcm0c": ("hpai", "none"), "pcm1c": ("lpai", "kernel"),
                                               "pcm0p": ("x", None)}, 1: {"pcm0c": ("other", None)}})
        self.assertEqual(self.m.lpai_pcm(a, s), (0, 1, "kernel"))

    def test_no_lpai_pcm_is_none_and_a_missing_attribute_is_absent(self):
        a, s = self._sound(self.tmp.name, {2: {"pcm0c": ("hpai", None)}})
        self.assertIsNone(self.m.lpai_pcm(a, s))
        a, s = self._sound(os.path.join(self.tmp.name, "b"), {0: {"pcm1c": ("lpai", None)}})
        self.assertEqual(self.m.lpai_pcm(a, s), (0, 1, "absent"))

    def test_the_ring_gives_a_window_only_when_its_run_reaches_back_that_far(self):
        r = self.m.Ring(frame_bytes=2, rate=10, keep=100)          # 10 frames a second, one byte pair a frame
        for i in range(1, 31):                                      # 30 blocks of 0.1 s: t = 0.1 .. 3.0
            r.add(bytes([i, 0]), i / 10)
        self.assertEqual(r.window(3.0, 1.0), b"".join(bytes([i, 0]) for i in range(21, 31)))
        self.assertIsNone(r.window(3.0, 3.5))                       # the run began at t = 0
        self.assertEqual(r.window(2.0, 0.5), b"".join(bytes([i, 0]) for i in range(16, 21)))
        r.reset()
        r.add(b"\x01\x00", 3.1)
        self.assertIsNone(r.window(3.1, 1.0))                       # a restart breaks the run

    def test_the_ring_forgets_what_is_older_than_it_keeps(self):
        r = self.m.Ring(frame_bytes=2, rate=10, keep=1.0)
        for i in range(1, 31):
            r.add(bytes([i, 0]), i / 10)
        self.assertLessEqual(len(r.blocks), 11)

    def test_a_gap_in_the_audio_starts_the_run_again(self):
        r = self.m.Ring(frame_bytes=2, rate=10, keep=100)
        for i in range(1, 31):
            r.add(bytes([i, 0]), i / 10)
        r.add(b"\x63\x00", 8.0)                                     # 5 s later: a sleep, or a stalled recorder
        self.assertIsNone(r.window(8.0, 1.0))                       # nothing from before the gap is joined on
        self.assertEqual(r.window(8.0, 0.1), b"\x63\x00")

    def test_the_ring_waits_for_audio_up_to_a_time(self):
        r = self.m.Ring(frame_bytes=2, rate=10, keep=100)
        r.add(b"\x01\x00", 1.0)
        self.assertTrue(r.wait_until(0.5, 0))
        self.assertFalse(r.wait_until(2.0, 0.01))

    def test_a_recording_that_stopped_short_of_the_detection_gives_no_window(self):
        r = self.m.Ring(frame_bytes=2, rate=10, keep=100)
        for i in range(1, 101):                                     # t = 0.1 .. 10.0
            r.add(bytes([i % 256, 0]), i / 10)
        self.assertIsNotNone(r.window(10.0, 6.0))
        self.assertIsNone(r.window(12.0, 6.0))                      # nothing after t = 10: stale audio only

    def test_a_detection_with_no_audio_up_to_it_is_not_checked(self):
        c = self.m.Checker("off")
        ring = self.m.Ring(frame_bytes=6, rate=16000, keep=10)
        ring.add(b"\0" * 6 * 1600, 1.0)
        c.preroll = type("P", (), {"ring": ring})()
        self.assertIsNone(c(5.0, b"CBLOB"))

    def test_a_closed_indicator_reads_absent(self):
        path = os.path.join(tempfile.mkdtemp(), "capture_privacy_indicator")
        with open(path, "w") as f:
            f.write("kernel\n")
        ind = self.m.Indicator(path)
        ind.close()
        ind.close()
        self.assertEqual(ind.value(), "absent")

    def test_the_recorder_backs_off_and_tries_the_next_format(self):
        p = self.m.PreRoll(0, 0)
        self.assertEqual(p.FORMATS[p.fmt][0], "S16_LE")
        waits = []
        p.stopping.wait = lambda t: waits.append(t)
        for _ in range(6):
            p._pause("test")
        self.assertEqual(waits, [60, 120, 240, 480, 900, 900])

    def test_only_a_refused_format_moves_to_the_next(self):
        for why, fmt in (("arecord ended (Sample format non available)", "S32_LE"),
                         ("arecord ended (Device or resource busy)", "S16_LE")):
            p = self.m.PreRoll(0, 0)
            runs = iter([(why, False), (None, False)])
            p._record = lambda: next(runs)
            p.stopping.wait = lambda t: None
            p.run()
            self.assertEqual(p.FORMATS[p.fmt][0], fmt)

    def test_the_indicator_is_read_again_each_time(self):
        path = os.path.join(tempfile.mkdtemp(), "capture_privacy_indicator")
        with open(path, "w") as f:
            f.write("kernel\n")
        ind = self.m.Indicator(path)
        self.assertTrue(ind.shown())
        with open(path, "w") as f:
            f.write("none\n")
        self.assertFalse(ind.shown())
        self.assertEqual(self.m.Indicator(os.path.join(os.path.dirname(path), "missing")).value(), "absent")

    def test_nothing_records_until_a_model_listens(self):
        c = self.m.Checker("off")
        c.pcm, c.follow_indicator = None, False
        c.follow(True)
        self.assertIsNone(c.preroll)

    def test_the_second_check_can_be_switched_off(self):
        c = self.m.Checker("off")
        self.assertIsNone(c.preroll)
        self.assertIsNone(c(1.0, b""))

    def test_load_status_distinguishes_success_missing_and_transient_errors(self):
        import errno
        r, w = os.pipe()
        try:
            _, err = self.m.load_status(w)
            self.assertEqual(err, errno.ENOENT)
            self._model(os.path.join(self.data, "aopww"), "Hey Aurora")
            model, err = self.m.load_status(w)
            self.assertEqual(model, b"CBLOB")
            self.assertEqual(err, 0)
            self.assertEqual(os.read(r, 100), b"CBLOB")
        finally:
            os.close(r)
            os.close(w)
        # Writing to a closed pipe fd returns EBADF (not in TRANSIENT_ERRNOS).
        model, err = self.m.load_status(w)
        self.assertIsNone(model)
        self.assertNotIn(err, self.m.TRANSIENT_ERRNOS)
        self.assertIn(errno.ENODEV, self.m.TRANSIENT_ERRNOS)
        self.assertIn(errno.EPIPE, self.m.TRANSIENT_ERRNOS)

    def test_panel_dpms_reads_edp_state_or_none(self):
        drm = os.path.join(self.tmp.name, "drm")
        self.assertIsNone(self.m.panel_dpms(drm))
        edp = os.path.join(drm, "card1-eDP-1")
        os.makedirs(edp)
        with open(os.path.join(edp, "dpms"), "w") as f:
            f.write("Off\n")
        self.assertEqual(self.m.panel_dpms(drm), "Off")
        with open(os.path.join(edp, "dpms"), "w") as f:
            f.write("On\n")
        self.assertEqual(self.m.panel_dpms(drm), "On")


if __name__ == "__main__":
    unittest.main()
