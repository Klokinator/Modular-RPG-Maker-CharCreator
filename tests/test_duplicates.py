import random
import unittest

import charmaker as cm


class DuplicateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = cm.Library()

    def test_every_duplicate_is_valid_and_unlisted(self):
        for slot, dupes in self.lib.dupes.items():
            for dup, target in dupes.items():
                self.assertIn(dup, self.lib.parts[slot], (slot, dup))
                self.assertIn(target, self.lib.parts[slot], (slot, dup, target))
                self.assertNotEqual(dup, target)
                self.assertNotIn(target, dupes, (slot, dup, target))
                self.assertEqual(self.lib.parts[slot][dup]["gender"],
                                 self.lib.parts[slot][target]["gender"], (slot, dup, target))
                self.assertNotIn(dup, self.lib.names(slot, self.lib.parts[slot][dup]["gender"]))

    def test_ember_handoff_examples(self):
        lib = self.lib
        # New exact/near recolours hidden in the Ember Handoff pass, with their kept representatives listed.
        for slot, dup_label, kept_label in [
                ("body", "GownPink001_{Sithjester}", "GownLavender001_{Sithjester}"),
                ("face", "RoundEyesCalm001_{Sithjester}", "BigEyesCalm003_{Sithjester}"),
                ("hair", "ShortMessy003_{Sithjester}", "ShortShaggy016_{Sithjester}"),
                ("hat", "Sunglasses002_{Sithjester}", "HairBow002_{Sithjester}"),
                ("hat", "HoodPink001_{Slim}", "HoodPurple001_{Slim}")]:
            dup = lib.key(slot, dup_label)
            kept = lib.key(slot, kept_label)
            self.assertEqual(lib.dupes[slot][dup], kept, (slot, dup_label))
            self.assertIn(kept, lib.names(slot, lib.parts[slot][kept]["gender"]))
        # Kept exceptions: a braid is not a ponytail, and a long veil is not a hood.
        for slot, label in [("hair", "LongBraid004_{Slim}"), ("hat", "LongVeilWhite003_{Slim}")]:
            key = lib.key(slot, label)
            self.assertNotIn(key, lib.dupes[slot])
            self.assertIn(key, lib.names(slot, lib.parts[slot][key]["gender"]))

    def test_hidden_duplicate_still_composes_when_named(self):
        lib = self.lib
        dup = lib.key("face", "RoundEyesCalm001_{Sithjester}")
        self.assertEqual(lib.resolve("face", dup), dup)
        spec = cm.random_spec(lib, "F", random.Random(12), hat_chance=0)
        spec["face"] = dup
        img = cm.compose(spec, lib)
        self.assertEqual(img.size, (128, 192))


if __name__ == "__main__":
    unittest.main()
