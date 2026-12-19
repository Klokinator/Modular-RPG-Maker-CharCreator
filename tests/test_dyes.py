import unittest

import charmaker as cm


def hue_gap(a, b):
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


class DyeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = cm.Library()

    def test_a_near_white_cloth_takes_no_more_colour_than_the_dye(self):
        for kind, name, shade, dye in (("hat", "Noble-F-BrownHair-RedWhiteDress-Bonnet{Sithjester}", "#ced7dd", "red"),
                                       ("body", "Villager-F-PurpleHood-WhiteDress{Slim}", "#c6ced7", "tan")):
            with self.subTest(part=name):
                meta = self.lib.meta(kind, name)
                role = next(r["role"] for r in meta["ramps"] if shade in r["colors"])
                target = cm.colour(dye, "cloth")
                dyed = cm.ramp_map(meta, role, target)
                sat = [cm.hls(v)[2] for v in dyed.values()]
                self.assertLessEqual(max(sat), cm.hls(target)[2] + 1e-6)
                # (among its near-white shades: a dark edge that dyes with them, the bonnet's lace, takes the dye's
                # depth)
                light = [cm.hls(v)[2] for k, v in dyed.items() if cm.hls(k)[1] >= 0.6]
                self.assertGreaterEqual(len(light), 2)
                self.assertGreaterEqual(min(light) / max(light), 0.6)

    def test_a_brown_hair_dyed_white_keeps_its_lit_steps_apart(self):
        meta = self.lib.meta("hair", "Villager-M-BrownHair-BlueCoat{Sithjester}")
        dyed = cm.hair_ramp_map(meta, cm.colour("white", "hair"))
        lit = [cm.hls(dyed[cm.hex_rgb(c)])[1] for c in ("#b0957a", "#967656", "#80654a", "#705438")]
        self.assertGreaterEqual(lit[0] - lit[-1], 0.08)
        for a, b in zip(lit, lit[1:]):
            self.assertGreaterEqual(a - b, 0.025)

    def test_an_evenly_dyed_hairs_dull_purple_takes_the_dyes_hue(self):
        meta = self.lib.meta("hair", "Base-F-GreenHair-PinkUndergarments{Unknown}")
        self.assertTrue(meta.get("dye_even"))
        for dye in ("blonde", "brown"):
            with self.subTest(dye=dye):
                target = cm.colour(dye, "hair")
                dyed = cm.hair_ramp_map(meta, target)[cm.hex_rgb("#5c4766")]
                self.assertLessEqual(hue_gap(cm.hls(dyed)[0], cm.hls(target)[0]), 0.02)


if __name__ == "__main__":
    unittest.main()
