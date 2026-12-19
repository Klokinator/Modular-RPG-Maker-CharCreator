import unittest

import numpy as np

import charmaker as cm


SHINE = "#fffff3"


def roles(meta):
    # the slot each colour is drawn in, not a positioned run of it that dyes with another slot ("with")
    return {c: r["role"] for r in meta["ramps"] if "with" not in r for c in r["colors"]}


class ClothSlotTests(unittest.TestCase):
    def test_the_skins_shine_on_bare_skin_moves_with_the_skin_tone(self):
        lib = cm.Library()
        for name in ("Warrior-F-TealHair-TealWhiteUniform{Sithjester}",
                     "Warrior-F-GreenHair-BlackWhiteUniform{Sithjester}",
                     "Squire-F-BlondeHair-GreyBrownOutfit{Sithjester}"):
            with self.subTest(body=name):
                meta = lib.meta("body", name)
                self.assertFalse(roles(meta)[SHINE].startswith("cloth"))
                shine = (lib.image(meta["file"]) == (*cm.hex_rgb(SHINE), 255)).all(-1)
                self.assertGreater(shine.sum(), 0)
                cloths = sum(r["role"].startswith("cloth") for r in meta["ramps"])
                light = np.array(cm.compose({"body": name, "skin": "light"}, lib))
                dark = np.array(cm.compose({"body": name, "skin": "dark"}, lib))
                dyed = np.array(cm.compose({"body": name, "skin": "dark", "cloth": ["red"] * cloths}, lib))
                np.testing.assert_array_equal(dyed[shine], dark[shine])
                self.assertLess(dark[shine][:, :3].astype(int).sum(), light[shine][:, :3].astype(int).sum())

    def test_a_garments_own_shade_dyes_with_the_garment(self):
        lib = cm.Library()
        for name, shades, garment in (
                ("Soldier-F-WhiteHair-BrownUniform-FurHat{Sithjester}", ("#c6d0d8",), "#d6d6d6"),
                ("Villager-F-BrownHair-GreenDress{Unknown}", ("#456060", "#474747", "#393939", "#1e1e1e"), "#68905a"),
                ("Scholar-M-GreenHair-BlueRobe{Unknown}", ("#b2f2fa",), "#85cde5"),
                ("Mage-F-BlondeHair-PinkBlackDress-Crown{Sithjester}", ("#756c5f",), "#755c47"),
                ("Noble-M-OrangeHair-BlackSuit{Sithjester}", ("#456060",), "#5b5b5b"),
                ("Student-M-BrownHair-BlueJacket{Sithjester}", ("#0076fa",), "#0058c3"),
                ("Villager-F-SilverHair-WhitePinkDress{Sithjester}", ("#e3ebff",), "#c4daf7"),
                ("Warrior-F-PinkHair-BrownArmor{Unknown}", ("#e4ddc8",), "#cccccc"),
                ("Witch-F-PurpleHat-BluePurpleOutfit{Unknown}", ("#e77acc",), "#ff93ac"),
                ("Base-M-BlackHair-GreenLoincloth{Unknown}", ("#8c5a5d",), "#a2746e")):
            meta = lib.meta("body", name)
            role = roles(meta)[garment]
            raw = lib.image(meta["file"])
            native = np.array(cm.compose({"body": name}, lib))
            cloth = [None] * (int(role[5:]) - 1)
            for shade in shades:
                with self.subTest(body=name, shade=shade):
                    self.assertEqual(roles(meta)[shade], role)
                    at = (raw == (*cm.hex_rgb(shade), 255)).all(-1)
                    for dye in ("teal", "#ffffff"):
                        dyed = np.array(cm.compose({"body": name, "cloth": cloth + [dye]}, lib))
                        self.assertTrue(np.any(dyed[at] != native[at]))

    def test_a_purple_highlight_drawn_in_the_outlines_purples_keeps_its_colour(self):
        lib = cm.Library()
        for name in ("Warrior-F-OrangeHair-RedGoldOutfit{Unknown}", "Mage-F-BlueHair-RedGoldRobe{Unknown}",
                     "Officer-M-GreyHelmet-GreenUniform{Unknown}"):
            with self.subTest(body=name):
                meta = lib.meta("body", name)
                self.assertEqual(roles(meta)["#80648a"], "skin_extra")
                at = (lib.image(meta["file"]) == (*cm.hex_rgb("#80648a"), 255)).all(-1)
                self.assertGreater(at.sum(), 0)
                cloths = sum(r["role"].startswith("cloth") for r in meta["ramps"])
                native = np.array(cm.compose({"body": name}, lib))
                for dye in ("#ffffff", "teal"):
                    dyed = np.array(cm.compose({"body": name, "cloth": [dye] * cloths}, lib))
                    np.testing.assert_array_equal(dyed[at], native[at])

    def test_a_bikinis_black_bottoms_and_shoes_are_a_cloth_of_their_own(self):
        lib = cm.Library()
        name = "Dancer-F-BrownHair-GoldBikini{Sithjester}"
        meta = lib.meta("body", name)
        role = roles(meta)
        self.assertNotEqual(role["#000000"], role["#fbe52b"])
        self.assertEqual({role[c] for c in ("#000000", "#333333", "#4d4d4d", "#676767", "#adadad")}, {role["#000000"]})
        raw = lib.image(meta["file"])
        black = (raw == (0, 0, 0, 255)).all(-1)
        gold = (raw == (*cm.hex_rgb("#fbe52b"), 255)).all(-1)
        # the bee's wings (their pale fill in the front and side views, their rim, the back view's wings) are one cloth
        self.assertEqual(len({role[c] for c in ("#cedcc3", "#aec3ac", "#92a892")}), 1)
        self.assertNotEqual(role["#92a892"], role["#000000"])
        others = {r: v for r, v in zip(sorted({role[c] for c in ("#fbe52b", "#92a892")}), ("tan", "brown"))}
        native = np.array(cm.compose({"body": name}, lib))
        dyed = np.array(cm.compose({"body": name, "cloth": others}, lib))
        self.assertTrue(np.any(dyed[gold] != native[gold]))
        np.testing.assert_array_equal(dyed[black], native[black])

    def test_a_suits_slot_is_anchored_on_the_suit(self):
        lib = cm.Library()
        name = "Pirate-F-BlondeHair-BlackGoldSuit{Sithjester}"
        meta = lib.meta("body", name)
        self.assertEqual(roles(meta)["#1f1f1f"], "cloth1")
        suit = (lib.image(meta["file"]) == (*cm.hex_rgb("#1f1f1f"), 255)).all(-1)
        native = np.array(cm.compose({"body": name}, lib))
        dyed = np.array(cm.compose({"body": name, "cloth": ["red", "teal", "ivory"]}, lib))
        self.assertTrue((dyed[suit] != native[suit]).any(-1).all())

    def test_a_bonnets_lace_edge_dyes_with_the_hat(self):
        lib = cm.Library()
        name = "Noble-F-BrownHair-RedWhiteDress-Bonnet{Sithjester}"
        spec = {"gender": "F", "body": name, "head": name, "face": name, "hair": None, "hat": name, "skin": "light"}
        lace = cm.hex_rgb("#747b96")
        native, dyed = {}, {}
        cm.compose(spec, lib, trace=native)
        cm.compose(dict(spec, hat_color="red"), lib, trace=dyed)
        seen = 0
        for k in native:
            canvas, who = np.asarray(native[k][0]), np.asarray(native[k][1])
            edge = (canvas[..., :3] == lace).all(-1) & (canvas[..., 3] > 0) & (who == cm.LAYERS["hat"])
            seen += int(edge.sum())
            self.assertTrue((np.asarray(dyed[k][0])[edge] != canvas[edge]).any(-1).all(), k)
        self.assertGreater(seen, 0)

    def test_a_hairs_dark_outline_is_drawn_by_the_hair_not_the_hood_or_the_clothes(self):
        lib = cm.Library()
        for name, hat, col in (("Nun-F-BlueHood-BlueRobe{Slim}", True, "#304615"),
                               ("Warrior-F-TealHair-TealWhiteUniform{Sithjester}", False, "#173f2d")):
            spec = {"gender": "F", "body": name, "head": name, "face": name, "hair": name,
                    "hat": name if hat else None, "skin": "light"}
            rgb = cm.hex_rgb(col)
            for hair in (name, None):
                trace = {}
                cm.compose(dict(spec, hair=hair), lib, trace=trace)
                seen = 0
                for k, (canvas, who, ay, ax) in trace.items():
                    canvas, who = np.asarray(canvas), np.asarray(who)
                    m = (canvas[..., :3] == rgb).all(-1) & (canvas[..., 3] > 0)
                    seen += int(m.sum())
                    with self.subTest(sheet=name, hair=hair, frame=k):
                        if hair:
                            self.assertTrue((who[m] == cm.LAYERS["hair"]).all())
                        else:
                            self.assertFalse(np.isin(who[m], [cm.LAYERS["body"], cm.LAYERS["hat"]]).any())
                if hair:
                    self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
