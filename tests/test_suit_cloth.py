import unittest

import numpy as np

import charmaker as cm


class SuitClothTests(unittest.TestCase):
    def test_existing_jacket_colours_survive_the_trouser_repair(self):
        meta = cm.Library().meta("body", "Villain-M-BrownHair-BlueSuit{Sithjester}")
        old_jacket = dict(zip(map(cm.hex_rgb, ("#4c5374", "#40445a", "#313443", "#23252f", "#1a1e29")),
                              (876, 489, 530, 686, 599)))
        trouser_shadow = cm.hex_rgb("#1a1e29")
        for dye in [*cm.PALETTES["cloth"], "#000000", "#ffffff"]:
            with self.subTest(dye=dye):
                target = cm.colour(dye, "cloth")
                previous = cm.cloth_recolour_map(list(old_jacket), old_jacket, target)
                previous.pop(trouser_shadow)
                self.assertEqual(cm.ramp_map(meta, "cloth1", target), previous)

    def test_a_trim_dyes_as_before_its_brown_went_to_the_hair(self):
        meta = cm.Library().meta("body", "Noble-F-BlueHeaddress-BlueGoldDress{Sithjester}")
        old_trim = dict(zip(map(cm.hex_rgb, ("#ffffff", "#c0c0c0", "#d2c12e", "#aaaaaa", "#989898", "#908522", "#717171",
                                             "#646464", "#665e18", "#4d4d4d", "#474747", "#291d11", "#000000")),
                            (139, 145, 199, 28, 100, 370, 14, 8, 247, 20, 2, 5, 1507)))
        brown = cm.hex_rgb("#291d11")
        for dye in [*cm.PALETTES["cloth"], "#000000", "#ffffff"]:
            with self.subTest(dye=dye):
                target = cm.colour(dye, "cloth")
                previous = cm.cloth_recolour_map(list(old_trim), old_trim, target)
                previous.pop(brown)
                self.assertEqual(cm.ramp_map(meta, "cloth1", target), previous)

    def test_blue_suit_trouser_shadows_follow_the_trouser_dye(self):
        name = "Villain-M-BrownHair-BlueSuit{Sithjester}"
        lib = cm.Library()
        meta = lib.meta("body", name)
        ramps = {r["role"]: r["colors"] for r in meta["ramps"]}
        self.assertEqual([r for r in ramps if r.startswith("cloth")], [f"cloth{i}" for i in range(1, 5)])
        raw = lib.image(meta["file"])
        shadow = (raw == (*cm.hex_rgb("#1a1e29"), 255)).all(-1)
        jacket = (raw == (*cm.hex_rgb("#4c5374"), 255)).all(-1)
        native = np.array(cm.compose({"body": name}, lib))
        coat_only = np.array(cm.compose({"body": name, "cloth": ["pink"]}, lib))
        np.testing.assert_array_equal(coat_only[shadow], native[shadow])
        self.assertTrue(np.any(coat_only[jacket] != native[jacket]))

        for dye in ("teal", "#000000", "#ffffff"):
            with self.subTest(dye=dye):
                mixed = np.array(cm.compose({"body": name, "cloth": ["pink", dye]}, lib))
                trousers_only = np.array(cm.compose({"body": name, "cloth": [None, dye]}, lib))
                np.testing.assert_array_equal(mixed[shadow], trousers_only[shadow])
                np.testing.assert_array_equal(mixed[jacket], coat_only[jacket])
                np.testing.assert_array_equal(mixed[..., 3], native[..., 3])
                self.assertTrue(np.any(mixed[shadow] != native[shadow]))
                # Both rear strides must retain multiple shades in the dark far leg.
                for step, start, end in ((1, 17, 23), (3, 10, 16)):
                    x = cm.FW * step
                    edge = mixed[cm.UP * cm.FH + 35:cm.UP * cm.FH + 41, x + start:x + end]
                    self.assertGreater(np.ptp(edge[edge[..., 3] > 0][:, 1]), 8)


if __name__ == "__main__":
    unittest.main()
