# SPDX-License-Identifier: MIT
"""The spoken form: a respelling (or several) the synthetic voices read in place of a word espeak gets wrong."""
import unittest

try:
    from aopww.synth import sayings, spoken, variants
except ImportError:          # the runtime's tests run on Python's standard library alone
    sayings = spoken = variants = None


@unittest.skipIf(spoken is None, "needs numpy")
class Spoken(unittest.TestCase):
    def test_no_say_leaves_texts(self):
        self.assertEqual(spoken("Hey Aurora", None, ["Aurora", "Hey Laura"]), ["Aurora", "Hey Laura"])

    def test_say_swaps_the_phrase_words_only(self):
        got = spoken("Hey Omarchy", "Hey Oh-marky", ["Omarchy", "Hey Marky", "hey omarchy?", "Omarchyx"])
        self.assertEqual(got, ["Oh-marky", "Hey Marky", "hey Oh-marky?", "Omarchyx"])

    def test_say_of_another_length_replaces_the_whole_phrase(self):
        self.assertEqual(spoken("Hey Omarchy", "Hey Oh mar key", ["Hey Omarchy!", "Omarchy"]),
                         ["Hey Oh mar key", "Omarchy"])

    def test_positives_come_from_the_spoken_form(self):
        self.assertIn("Hey, Oh-marky", variants("Hey Oh-marky"))

    def test_several_respellings(self):
        self.assertEqual(sayings("Hey Oh-marky"), ["Hey Oh-marky"])
        self.assertEqual(sayings(["Hey Oh-marchee", " ", "Hey Oh-mah-chee", 3]), ["Hey Oh-marchee", "Hey Oh-mah-chee"])
        self.assertEqual(sayings(None), [])
        # near misses take the first respelling
        self.assertEqual(spoken("Hey Omarchy", ["Hey Oh-marchee", "Hey Oh-marky"], ["Omarchy"]), ["Oh-marchee"])


if __name__ == "__main__":
    unittest.main()
