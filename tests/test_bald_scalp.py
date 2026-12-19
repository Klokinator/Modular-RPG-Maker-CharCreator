import unittest
from unittest.mock import patch

import numpy as np

import charmaker as cm


class BaldScalpTests(unittest.TestCase):
    def test_bald_forehead_has_stepped_corners_and_a_shaded_nape(self):
        lib = cm.Library()
        trace = {}
        cm.compose({
            "body": "Rogue-F-BlueHair-GoldHood{Unknown}",
            "head": "Adventurer-F-BlondeHair-BrownLeather{Sithjester}",
            "face": "Bridesmaid-F-BlondeHair-RedGown{Sithjester}",
            "skin": "tan",
        }, lib, trace=trace)
        tones = [cm.hex_rgb(t) for t in cm.PALETTES["skin"]["tan"]]
        for step in range(cm.COLS):
            for facing, front in ((cm.LEFT, -1), (cm.RIGHT, 1)):
                _, who, ay, ax = trace[facing, step]
                self.assertEqual(who[ay-9, ax+front], 0)
                self.assertEqual(who[ay-8, ax+front*2], 0)
                self.assertEqual(who[ay-7, ax+front*2], cm.LAYERS["head"])
            tile, who, ay, ax = trace[cm.UP, step]
            np.testing.assert_array_equal(tile[ay+1, ax-4:ax+5, :3],
                                          [tones[t] for t in (3, 2, 2, 1, 1, 1, 2, 2, 3)])
            self.assertEqual(who[ay+1, ax], cm.LAYERS["head"])

    def test_blue_hood_reaches_the_bald_forehead_in_both_profiles(self):
        lib = cm.Library()
        trace = {}
        cm.compose({
            "body": "Rogue-F-BlueHair-GoldHood{Unknown}",
            "head": "Adventurer-F-BlondeHair-BrownLeather{Sithjester}",
            "face": "Bridesmaid-F-BlondeHair-RedGown{Sithjester}",
            "hat": "Alchemist-F-BlondeHair-BlueHood-BrownDress{Sithjester}",
            "skin": "tan", "hat_color": "navy",
        }, lib, trace=trace)
        for step in range(cm.COLS):
            for facing, front in ((cm.LEFT, -1), (cm.RIGHT, 1)):
                tile, who, ay, ax = trace[facing, step]
                for dy in (-8, -7, -6):
                    y = ay + dy
                    scalp = np.flatnonzero(who[y] == cm.LAYERS["head"])
                    x = (scalp[0] if front < 0 else scalp[-1]) + front
                    self.assertEqual(who[y, x], cm.LAYERS["hat"])
                    self.assertEqual(tile[y, x, 3], 255)

    def test_blue_cap_tie_stays_connected_on_the_bald_walk(self):
        lib = cm.Library()
        trace = {}
        base = "Base-F-GreenHair-PinkUndergarments{Unknown}"
        cm.compose(dict(body=base, head=base, face=base, skin="pale",
                        hat="Villager-M-BlueCap-BrownGoldOutfit{Sithjester}"), lib, trace=trace)
        for facing in (cm.LEFT, cm.RIGHT):
            for step in range(cm.COLS):
                tile, who, _, _ = trace[facing, step]
                pieces = sorted(cm._components(tile[..., 3] > 0, diag=True),
                                key=lambda piece: -len(piece[0]))
                for piece in pieces[1:]:
                    self.assertFalse((who[piece] == cm.LAYERS["hat"]).any(), (facing, step))

    def test_rear_neck_widens_only_at_the_collar_in_every_stride(self):
        lib = cm.Library()
        head = "Agent-M-BlackHair-BlueSuit{Sithjester}"
        body = "Gambler-M-SilverHair-PurpleLongcoat{Sithjester}"
        for hair in (None, "Mage-F-BlondeHair-PinkRobe{Sithjester}"):
            with self.subTest(hair=hair):
                spec = dict(gender="M", body=body, head=head, face=head, hair=hair, skin="dark")
                with patch.object(cm, "_flare_back_necks"):
                    original = np.asarray(cm.compose(spec, lib))
                result = np.asarray(cm.compose(spec, lib))
                np.testing.assert_array_equal(result[:3 * cm.FH], original[:3 * cm.FH])
                added = ((original[..., 3] == 0) & (result[..., 3] == 255))[3 * cm.FH:]
                for stride in np.hsplit(added, cm.COLS):
                    y, x = np.nonzero(stride)
                    self.assertEqual(len(x), 2)
                    self.assertEqual(y[0], y[1])
                    self.assertEqual(x[1] - x[0], 8)

    def test_reconstructed_back_of_head_uses_the_selected_skin_ramp(self):
        lib = cm.Library()
        spec = {
            "body": "Healer-F-BrownHair-PinkDress-RedJacket{Sithjester}",
            "head": "Bridesmaid-F-BlondeHair-RedGown{Sithjester}",
        }
        for skin in ("light", "pale", "tan", "brown", "dark"):
            with self.subTest(tone=skin):
                trace = {}
                cm.compose(dict(spec, skin=skin), lib, trace=trace)
                tones = [cm.hex_rgb(t) for t in cm.PALETTES["skin"][skin]]
                for step in range(cm.COLS):
                    tile, layers, y, x = trace[cm.UP, step]
                    self.assertEqual(tuple(tile[y - 8, x, :3]), tones[0])
                    self.assertEqual(tuple(tile[y - 5, x + 5, :3]), tones[2])
                    self.assertEqual(tuple(tile[y, x, :3]), tones[1])
                    self.assertEqual(layers[y, x], cm.LAYERS["head"])

    def test_pointed_ears_connect_to_the_bald_head_in_all_rear_frames(self):
        lib = cm.Library()
        spec = {
            "body": "Villager-F-BrownHair-BlueWhiteDress{Sithjester}",
            "head": "Warrior-F-OrangeHair-RedGoldOutfit{Unknown}",
        }
        trace = {}
        cm.compose(spec, lib, trace=trace)
        for step in range(cm.COLS):
            tile, layers, y, x = trace[cm.UP, step]
            for root in (x - 7, x + 7):
                self.assertEqual(layers[y - 3, root], cm.LAYERS["head"])
            self.assertEqual(tile[y - 3, x - 10, 3], 255)
            self.assertEqual(tile[y - 3, x + 10, 3], 255)
            self.assertEqual(len(cm._components(tile[..., 3] > 0, diag=True)), 1)
