import random
import unittest
from unittest.mock import patch

import numpy as np

import charmaker as cm
from charmaker_gui import App


STUDENT = "Student-F-BrownHair-PinkShirt-BlackSkirt{Sithjester}"
JESTER = "Jester-F-BlondeHair-PurpleCostume{Unknown}"


class PositionedClothTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = cm.Library()

    def test_tights_keep_native_colours_under_old_skin_and_cloth_choices(self):
        for name, slot in ((STUDENT, 3), (JESTER, 5)):
            meta = self.lib.meta("body", name)
            positioned = meta["ramps"][-1]
            self.assertEqual(positioned["role"], f"cloth{slot}")
            positions = [p for shade in positioned["positions"] for p in shade]
            native = np.array(cm.compose({"body": name}, self.lib))
            for tone in cm.PALETTES["skin"]:
                with self.subTest(body=name, skin=tone):
                    old_spec = {"body": name, "skin": tone, "cloth": ["cream", "teal"]}
                    render = np.array(cm.compose(old_spec, self.lib))
                    np.testing.assert_array_equal(render.reshape(-1, 4)[positions], native.reshape(-1, 4)[positions])
                    self.assertTrue(np.any(render != native))

    def test_tights_dye_stays_inside_the_positions_in_every_direction(self):
        meta = self.lib.meta("body", JESTER)
        positioned = meta["ramps"][-1]
        mask = np.zeros(cm.ROWS * cm.FH * cm.COLS * cm.FW, dtype=bool)
        for positions in positioned["positions"]:
            mask[positions] = True
        mask = mask.reshape(cm.ROWS * cm.FH, cm.COLS * cm.FW)
        legacy = {"body": JESTER, "skin": "dark", "cloth": {"cloth1": "cream", "cloth2": "teal"}}
        original = np.array(cm.compose(legacy, self.lib))
        for shade in ("#000000", "#ffffff"):
            with self.subTest(shade=shade):
                dyed_spec = {**legacy, "cloth": {**legacy["cloth"], "cloth5": shade}}
                dyed = np.array(cm.compose(dyed_spec, self.lib))
                np.testing.assert_array_equal(dyed[~mask], original[~mask])
                np.testing.assert_array_equal(dyed[..., 3], original[..., 3])
                for r in range(cm.ROWS):
                    for c in range(cm.COLS):
                        frame = np.s_[r * cm.FH:(r + 1) * cm.FH, c * cm.FW:(c + 1) * cm.FW]
                        self.assertGreater(len(np.unique(dyed[frame][mask[frame]], axis=0)), 1)
                        self.assertTrue(np.any((dyed[frame] != original[frame]).any(-1) & mask[frame]))

    def test_far_stocking_stem_keeps_its_own_colour(self):
        cases = (
            (STUDENT, "cloth3", 1, ((36, 9), (37, 8), (37, 9), (37, 10))),
            (JESTER, "cloth5", 3, ((35, 23),)),
        )
        for name, slot, step, pixels in cases:
            native = cm.compose({"body": name}, self.lib)
            cloth = {"cloth1": "cream", "cloth2": "teal"}
            spec = {"body": name, "skin": "dark", "cloth": cloth}
            legacy = cm.compose(spec, self.lib)
            dyed = cm.compose({**spec, "cloth": {**cloth, slot: "#e840b1"}}, self.lib)
            for row in (cm.LEFT, cm.RIGHT):
                for y, x in pixels:
                    px = x if row == cm.LEFT else cm.FW - 1 - x
                    point = (step * cm.FW + px, row * cm.FH + y)
                    with self.subTest(body=name, facing=row, step=step, pixel=(y, px)):
                        self.assertEqual(legacy.getpixel(point), native.getpixel(point))
                        self.assertNotEqual(dyed.getpixel(point), legacy.getpixel(point))

    def test_editor_and_randomizer_include_appended_slot(self):
        app = App.__new__(App)
        app.lib = self.lib
        app.spec = app.normal({"body": JESTER, "cloth": ["cream", "teal"]})
        self.assertEqual(app.spec["cloth"], ["ivory", "teal", None, None, None])
        self.assertEqual(app.swatch_colours("cloth5")[0], cm.hex_rgb("#e8a08d"))

        def names(slot, *args):
            return [JESTER] if slot == "body" else []

        with patch.object(self.lib, "names", side_effect=names), patch.object(cm, "uncovered", return_value=0):
            spec = cm.random_spec(self.lib, "F", random.Random(7), hat_chance=0, recolour=1)
        self.assertEqual(len(spec["cloth"]), 5)

    def test_shoes_drawn_in_the_dress_outlines_greys_dye_with_the_shoes_slot(self):
        name = "Villager-F-BrownHair-GreenDress{Unknown}"
        meta = self.lib.meta("body", name)
        positioned = meta["ramps"][-1]
        self.assertEqual(positioned["role"], "with_cloth1")
        slots = [r["role"] for r in meta["ramps"] if r["role"].startswith("cloth")]
        self.assertNotIn("cloth" + str(len(slots) + 1), [r["role"] for r in meta["ramps"]])
        mask = np.zeros(cm.ROWS * cm.FH * cm.COLS * cm.FW, dtype=bool)
        for positions in positioned["positions"]:
            mask[positions] = True
        mask = mask.reshape(cm.ROWS * cm.FH, cm.COLS * cm.FW)
        raw = self.lib.image(meta["file"])
        greys = np.isin(raw[..., :3] @ np.array([65536, 256, 1]),
                        [int(c[1:], 16) for c in positioned["colors"]]) & (raw[..., 3] > 0)
        native = np.array(cm.compose({"body": name}, self.lib))
        shoes = np.array(cm.compose({"body": name, "cloth": {"cloth1": "red"}}, self.lib))
        self.assertTrue(np.any((shoes != native).any(-1) & mask))
        np.testing.assert_array_equal(shoes[greys & ~mask], native[greys & ~mask])
        for slot in slots[1:]:
            with self.subTest(slot=slot):
                dyed = np.array(cm.compose({"body": name, "cloth": {slot: "red"}}, self.lib))
                np.testing.assert_array_equal(dyed[mask], native[mask])


if __name__ == "__main__":
    unittest.main()
