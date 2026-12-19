import unittest

import numpy as np

import charmaker as cm


class RearWalkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = cm.Library()

    def test_cropped_hair_exposes_the_neck_on_a_long_haired_source(self):
        hair = "Mage-F-BlondeHair-PinkRobe{Sithjester}"
        spec = {
            "body": "Soldier-F-BrownHair-TealUniform{Sithjester}",
            "head": "Bridesmaid-F-BlondeHair-RedGown{Sithjester}",
            "hair_color": "teal",
        }
        part = self.lib.image(self.lib.meta("hair", hair)["file"])
        cy, cx = self.lib.canon[cm.UP]
        for tone in ("light", "brown", "dark"):
            bald, cropped = {}, {}
            cm.compose(dict(spec, skin=tone, hair=None), self.lib, trace=bald)
            cm.compose(dict(spec, skin=tone, hair=hair), self.lib, trace=cropped)
            for step in range(cm.COLS):
                with self.subTest(skin=tone, step=step):
                    frame, layers, ay, ax = cropped[cm.UP, step]
                    bare_frame = bald[cm.UP, step][0]
                    column = part[cm.UP * cm.PH:, step * cm.PW + cx, 3]
                    last_hair = ay + np.flatnonzero(column)[-1] - cy
                    collar = np.flatnonzero(np.isin(layers[last_hair + 1:, ax], [
                        cm.LAYERS["body"], cm.LAYERS["rebuilt"], cm.LAYERS["top"]
                    ]))[0] + last_hair + 1
                    neck = frame[last_hair + 1:collar, ax]
                    self.assertGreater(len(neck), 0)
                    self.assertTrue(np.all(neck[:, 3] == 255))
                    np.testing.assert_array_equal(neck, bare_frame[last_hair + 1:collar, ax])

    def test_black_hooded_nun_keeps_saved_gold_and_white_cloth_slots(self):
        body = self.lib.meta("body", "Nun-F-BlackHood-GreyRobe{Slim}")
        slots = {color: ramp["role"] for ramp in body["ramps"] for color in ramp["colors"]}
        self.assertEqual(slots["#ffe672"], "cloth2")
        self.assertEqual(slots["#ffffff"], "cloth3")

    def test_far_boot_keeps_its_shading_at_both_dye_endpoints(self):
        # The right-facing back step exposes the toe below the purple robe.
        # Its three swatches used to collapse into one when cloth 2 was black.
        spec = {"body": "Mage-F-BlueHair-PurpleRobe{Sithjester}"}
        for dye in (None, "#000000", "#ffffff"):
            with self.subTest(dye=dye):
                sheet = cm.compose(dict(spec, cloth=[None, dye]), self.lib)
                x = 3 * cm.FW + 9
                pixels = [sheet.getpixel((x, cm.RIGHT * cm.FH + y)) for y in (37, 38, 39)]
                self.assertTrue(all(pixel[3] == 255 for pixel in pixels))
                self.assertEqual(len(set(pixels)), 3)
                self.assertGreater(np.ptp([p[1] for p in pixels]), 8)

    def test_saved_knight_alias_keeps_its_far_ankle_in_standing_poses(self):
        body = "Knight-M-BlackHair-SilverArmor-RedCape{Slim}"
        sheet = cm.compose({"body": body}, self.lib)
        for row in (cm.LEFT, cm.RIGHT):
            for step in (0, 2):
                with self.subTest(row=row, step=step):
                    x = step * cm.FW + (13 if row == cm.LEFT else cm.FW - 1 - 13)
                    y = row * cm.FH
                    self.assertEqual(sheet.getpixel((x, y + 37)), (122, 125, 122, 255))
                    self.assertEqual(sheet.getpixel((x, y + 39)), (56, 56, 56, 255))

    def test_trailing_cape_keeps_its_own_colour_beside_the_back_boot(self):
        sheet = cm.compose({"body": "Warrior-F-BlondeHair-RedBlackOutfit{Unknown}"}, self.lib)
        for row in (cm.LEFT, cm.RIGHT):
            x = 3 * cm.FW + (26 if row == cm.LEFT else cm.FW - 1 - 26)
            self.assertEqual(sheet.getpixel((x, row * cm.FH + 35)), (16, 63, 88, 255))

    def test_noble_robe_keeps_the_saved_blue_fabric_slot_and_dye_shades(self):
        name = "Noble-F-BlueHeaddress-BlueGoldDress{Sithjester}"
        body = self.lib.meta("body", name)
        red = cm.ramp_map(body, "cloth2", cm.colour("red", "cloth"))
        self.assertEqual(red[cm.hex_rgb("#133a9b")], cm.hex_rgb("#a63334"))
        self.assertEqual(red[cm.hex_rgb("#386ae8")], cm.hex_rgb("#d77b7b"))
        native = {slot: name for slot in cm.SLOTS}
        sheet = cm.compose(dict(native, cloth=[None, "red"]), self.lib)
        self.assertEqual(sheet.getpixel((22, cm.FH + 30)), (*cm.hex_rgb("#4f1c1c"), 255))

    def test_light_dye_keeps_the_dark_contour(self):
        robe = cm.ramp_map(self.lib.meta("body", "Noble-M-BlackHair-PurpleGoldRobe{Sithjester}"), "cloth1",
                           cm.colour("red", "cloth"))
        self.assertLess(cm.hls(robe[cm.hex_rgb("#1d0518")])[1], 0.2)
        hat = cm.ramp_map(self.lib.meta("hat", "Witch-F-GreyHair-BlackHat-RedShawl{Sithjester}"), "hat",
                          cm.colour("tan", "cloth"))
        self.assertLess(cm.hls(hat[cm.hex_rgb("#1a1a1a")])[1], 0.3)
        self.assertGreater(cm.hls(hat[cm.hex_rgb("#525252")])[1], 0.7)

    def test_two_tone_hair_dyes_as_one_hue_and_saturation(self):
        meta = self.lib.meta("hair", "Rogue-F-PurpleHair-PinkGreenOutfit{Unknown}")
        self.assertTrue(meta.get("dye_even"))
        dyed = cm.ramp_map(meta, "hair", cm.colour("ginger", "hair"))
        mids = [cm.hls(c) for c in dyed.values() if 0.25 <= cm.hls(c)[1] <= 0.85]
        self.assertGreater(len(mids), 3)
        self.assertLess(max(s for _, _, s in mids) - min(s for _, _, s in mids), 0.1)

    def test_forehead_shine_follows_the_skin_in_the_own_look(self):
        pale = {(255, 255, 243), (255, 253, 254)}
        # (the blonde's own highlight is the same near-white in its hair ramp: those 160 pixels stay)
        for name, gender, left in (("Merchant-M-LongBlondeHair-BrownRobe{Unknown}", "M", 160),
                                   ("Adventurer-F-BrownHair-BrownJacket{Sithjester}", "F", 0)):
            found = {}
            for skin in ("light", "dark"):
                spec = {"gender": gender, "body": name, "head": name, "face": None, "hair": name, "hat": None,
                        "skin": skin, "hair_color": None, "eye_color": None, "hat_color": None, "cloth": [None] * 4}
                trace = {}
                cm.compose(spec, self.lib, trace=trace)
                found[skin] = sum(
                    int(sum(tuple(int(v) for v in canvas[y, x, :3]) in pale
                            for y, x in zip(*np.where(np.isin(who, [cm.LAYERS["head"], cm.LAYERS["hair"]])))))
                    for canvas, who, _, _ in trace.values())
            self.assertGreater(found["light"], left, name)
            self.assertEqual(found["dark"], left, name)

    def test_cross_hue_tinted_grey_dyes_like_its_greys(self):
        meta = self.lib.meta("body", "Student-F-BrownHair-PinkShirt-BlackSkirt{Sithjester}")
        role = next(r["role"] for r in meta["ramps"] if "#3d3d4f" in r["colors"])
        self.assertIn("#3c3c3c", next(r["colors"] for r in meta["ramps"] if r["role"] == role))
        dyed = cm.ramp_map(meta, role, cm.colour("rust", "cloth"))
        tint, grey = cm.hls(dyed[cm.hex_rgb("#3d3d4f")]), cm.hls(dyed[cm.hex_rgb("#3c3c3c")])
        self.assertLessEqual(tint[2], grey[2] + 0.05)

    def test_eyepatch_strap_hair_shades_a_forehead_like_its_twin(self):
        head = "Villager-M-BlackHair-BlueSuit{Sithjester}"
        for skin in ("light", "dark"):
            traces = []
            for hair in ("Gentleman-M-BrownHair-BrownSuit{Sithjester}", "Pirate-M-BrownHair-BlackCoat{Sithjester}"):
                spec = {"gender": "M", "body": head, "head": head, "face": None, "hair": hair, "hat": None,
                        "skin": skin, "hair_color": None, "eye_color": None, "hat_color": None, "cloth": [None] * 4}
                trace = {}
                cm.compose(spec, self.lib, trace=trace)
                traces.append(trace)
            for (r, c), (canvas, who, ay, ax) in traces[0].items():
                if r == cm.UP:
                    continue
                other, owho = traces[1][(r, c)][:2]
                differ = ((who == cm.LAYERS["head"]) & (owho == cm.LAYERS["head"])
                          & (canvas[..., :3] != other[..., :3]).any(-1))
                self.assertLessEqual(int(differ[:ay - 2].sum()), 1 if r in (cm.LEFT, cm.RIGHT) else 0, (skin, r, c))

    def test_side_wire_two_wide_on_three_rows_goes(self):
        name = "Noble-M-BrownHair-Glasses-BlueCoat{Sithjester}"
        spec = {"gender": "M", "body": name, "head": name, "face": None, "hair": name,
                "hat": "Seafarer-M-WhiteTurban-RedBlueOutfit{Unknown}", "skin": "light", "hair_color": None,
                "eye_color": None, "hat_color": None, "cloth": [None] * 4}
        trace = {}
        cm.compose(spec, self.lib, trace=trace)
        for (r, c), (canvas, who, ay, ax) in trace.items():
            if r == cm.RIGHT:
                ys, xs = np.where(who == cm.LAYERS["hair"])
                self.assertFalse(((xs >= ax + 3) & (ys >= 10) & (ys <= ay + 6)).any(), (r, c))

    def test_near_white_under_shine_sets_no_eye_line(self):
        hair = "Adventurer-F-BrownHair-BrownJacket{Sithjester}"
        head = "Noble-F-BrownHair-PinkGown-PinkHat{Sithjester}"
        shine = cm.Library()
        rel = shine.meta("hair", hair)["under"]
        under = shine.image(rel).copy()
        tick = (under[..., 3] == 255) & (under[..., :3] == (255, 253, 254)).all(-1)
        self.assertGreater(int(tick.sum()), 0)
        under[tick, :3] = (255, 255, 243)
        shine._img[(rel, "RGBA")] = under
        for skin in ("light", "dark"):
            spec = {"gender": "F", "body": head, "head": head, "face": None, "hair": hair, "hat": None,
                    "skin": skin, "hair_color": None, "eye_color": None, "hat_color": None, "cloth": [None] * 4}
            a = np.array(cm.compose(spec, self.lib).convert("RGBA"))
            b = np.array(cm.compose(spec, shine).convert("RGBA"))
            self.assertEqual(int((a != b).any(-1).sum()), 0, skin)

    def test_head_earring_gap_fill_takes_no_ornament_colour(self):
        head = "Princess-F-BlondeHair-PinkGown-Crown{Sithjester}"
        spec = {"gender": "F", "body": "Sorceress-F-OrangeHair-WhitePinkOutfit{Sithjester}", "head": head,
                "face": "Bride-F-BrownHair-WhiteGown{Sithjester}", "hair": "Princess-F-PurpleHair-WhiteGown{Sithjester}",
                "hat": None, "skin": "tan", "hair_color": None, "eye_color": None, "hat_color": None,
                "cloth": [None] * 4}
        earring = {cm.hex_rgb(col) for rp in self.lib.meta("head", head)["ramps"] if rp["role"] == "accent"
                   for col in rp["colors"]}
        self.assertIn((55, 115, 185), earring)
        trace = {}
        cm.compose(spec, self.lib, trace=trace)
        for (r, c), (canvas, who, ay, ax) in trace.items():
            if r == 0:
                ys, xs = np.where(who == cm.LAYERS["gap"])
                got = {tuple(int(v) for v in canvas[y, x, :3]) for y, x in zip(ys, xs)}
                self.assertFalse(got & earring, (r, c))

    def test_swung_tail_stays_under_cover_hat(self):
        spec = {"gender": "M", "body": "Villager-M-BrownHair-RedVest-WhiteShirt{Sithjester}",
                "head": "Wizard-M-PurpleHat-BlueRobe{Sithjester}",
                "face": "Adventurer-M-BlondeHair-RedLongcoat{Sithjester}",
                "hair": "Agent-M-RedHair-BlueSuit{Sithjester}", "hat": "Seafarer-M-WhiteTurban-RedBlueOutfit{Unknown}",
                "skin": "pale", "hair_color": None, "eye_color": "amber", "hat_color": "orange", "cloth": [None] * 4}
        trace = {}
        cm.compose(spec, self.lib, trace=trace)
        canvas, who, ay, ax = trace[(0, 3)]
        self.assertGreaterEqual(int((who[ay + 3:, :ax - 7] == cm.LAYERS["hair"]).sum()), 12)

    def test_swung_tail_stays_under_cowl(self):
        k = "Agent-M-RedHair-BlueSuit{Sithjester}"
        spec = {"gender": "M", "body": k, "head": None, "face": None, "hair": k,
                "hat": "Hero-M-BlueHelmet-BlueRedSuit-Shield{Sithjester}", "skin": None, "hair_color": None,
                "eye_color": None, "hat_color": None, "cloth": [None] * 4}
        trace = {}
        cm.compose(spec, self.lib, trace=trace)
        canvas, who, ay, ax = trace[(0, 3)]
        self.assertGreaterEqual(int((who[ay + 3:, :ax - 7] == cm.LAYERS["hair"]).sum()), 12)
        canvas, who, ay, ax = trace[(0, 1)]
        self.assertGreaterEqual(int((who[ay + 3:, ax + 7:] == cm.LAYERS["hair"]).sum()), 8)

    def test_nape_nook_closed(self):
        spec = {"gender": "M", "body": "Villager-M-BlackHair-RedShirt-BlueTrousers{Sithjester}",
                "head": "Gentleman-M-BlackHat-WhiteShirt-BlackTrousers{Sithjester}", "face": None,
                "hair": "Archer-M-BlondeHair-BlackSuit{Sithjester}", "hat": None, "skin": None, "hair_color": None,
                "eye_color": None, "hat_color": None, "cloth": [None] * 4}
        trace = {}
        cm.compose(spec, self.lib, trace=trace)
        for row in (cm.LEFT, cm.RIGHT):
            for step in range(cm.COLS):
                canvas, who, ay, ax = trace[(row, step)]
                for y in range(ay + 1, ay + 5):
                    xs = np.nonzero(canvas[y, :, 3])[0]
                    with self.subTest(row=row, step=step, y=y):
                        self.assertFalse((canvas[y, xs.min():xs.max() + 1, 3] == 0).any())

    def test_ponytail_tie_keeps_its_shine(self):
        k = "Villager-M-BrownHair-BlueCoat{Sithjester}"
        part = self.lib.image(self.lib.meta("hair", k)["file"])
        for step in range(cm.COLS):
            f = part[cm.UP * cm.PH:(cm.UP + 1) * cm.PH, step * cm.PW:(step + 1) * cm.PW]
            self.assertEqual(int(((f[..., 3] > 0) & (f[..., :3] == 255).all(-1)).sum()), 1, step)
        trace = {}
        cm.compose({"gender": "M", "body": k, "head": k, "face": k, "hair": k, "hat": None, "hair_color": "teal"},
                   self.lib, trace=trace)
        for step in range(cm.COLS):
            canvas = trace[(cm.UP, step)][0]
            self.assertEqual(int(((canvas[..., 3] > 0) & (canvas[..., :3] == 255).all(-1)).sum()), 1, step)

    def test_shed_crumb_takes_the_lock_edge(self):
        spec = {"gender": "F", "body": "ShrineMaiden-F-BlondeHair-WhiteRedRobe{Sithjester}",
                "head": "Secretary-F-BlondeHair-BlackDress{Sithjester}", "face": "Dancer-F-BrownHair-WhitePurpleDress{Sithjester}",
                "hat": "Villager-F-WhiteHeadscarf-RedDress{Sithjester}", "hair": "Soldier-F-BlondeHair-BrownUniform-FurHat{Sithjester}",
                "skin": "dark", "cloth": [None] * 4, "hat_color": "green"}
        trace = {}
        cm.compose(spec, self.lib, trace=trace)
        canvas, who, ay, ax = trace[(0, 1)]
        hair = who == cm.LAYERS["hair"]
        self.assertEqual(int(hair[ay + 4:, ax + 12:].sum()), 0)
        self.assertGreaterEqual(int(hair[ay + 7:ay + 10, ax + 10].sum()), 3)

    def test_own_sheet_under_pieces_only_in_own_look(self):
        k = "Warrior-M-RedHair-BrownArmor{Unknown}"
        rel = self.lib.meta("hair", k)["under"]
        plain = cm.Library()
        under = plain.image(rel).copy()
        held = under[..., 3] == 254
        self.assertGreater(int(held.sum()), 0)
        under[held] = 0
        plain._img[(rel, "RGBA")] = under

        def own(slot):
            parts = self.lib.parts[slot]
            return k if k in parts or any(k in m.get("also", []) for m in parts.values()) else None
        spec = {"gender": "M", "cloth": None, **{s: own(s) for s in ("body", "head", "face", "hair", "hat")}}
        trace = {}
        a = np.array(cm.compose(dict(spec), self.lib, trace=trace).convert("RGBA"))
        b = np.array(cm.compose(dict(spec), plain).convert("RGBA"))
        canvas, who, ay, ax = trace[(0, 0)]
        self.assertEqual(tuple(int(v) for v in canvas[14, 10]), (0x51, 0x20, 0x1e, 255))
        self.assertEqual(int(who[14, 10]), cm.LAYERS["gap"])
        self.assertGreater(int((a != b).any(-1).sum()), 0)
        for change in ({"hair_color": "#d8b048"}, {"head": "Villager-M-BrownHair-RedVest-WhiteShirt{Sithjester}"}):
            a = np.array(cm.compose({**spec, **change}, self.lib).convert("RGBA"))
            b = np.array(cm.compose({**spec, **change}, plain).convert("RGBA"))
            self.assertEqual(int((a != b).any(-1).sum()), 0, change)

    def test_swung_tail_kept_in_both_front_steps_on_a_higher_shoulder(self):
        k = "Agent-M-RedHair-BlueSuit{Sithjester}"
        for hat in (None, "Aviator-M-BlackCap-Goggles-WhiteCoat{Sithjester}", "Seafarer-M-WhiteTurban-RedBlueOutfit{Unknown}"):
            spec = {"gender": "M", "body": "Villain-M-BrownHair-BlueSuit{Sithjester}",
                    "head": "Elder-M-BlackHair-GreenRobe{Sithjester}",
                    "face": "Student-M-BrownHair-BlueJacket{Sithjester}", "hair": k, "hat": hat, "skin": "light",
                    "hair_color": None, "eye_color": None, "hat_color": None, "cloth": [None] * 4}
            trace = {}
            cm.compose(spec, self.lib, trace=trace)
            canvas, who, ay, ax = trace[(0, 1)]
            f1 = int((who[ay + 3:, ax + 7:] == cm.LAYERS["hair"]).sum())
            canvas, who, ay, ax = trace[(0, 3)]
            f3 = int((who[ay + 3:, :ax - 7] == cm.LAYERS["hair"]).sum())
            self.assertGreaterEqual(f1, 8, hat)
            self.assertGreaterEqual(f3, 8, hat)

    def test_swung_bandana_tail_cuts_no_slit_into_the_hair(self):
        spec = {"gender": "M", "body": "Pirate-M-OrangeHair-WhiteShirt{Sithjester}",
                "head": "Rogue-M-BlondeHair-GreenHeadband-BrownOutfit{Sithjester}",
                "face": "Gentleman-M-BlondeHair-BrownSuit-GreenTie{Sithjester}",
                "hat": "Rogue-M-GreyHair-BlueBrownOutfit{Sithjester}", "hair": "Warrior-M-BlondeHair-BrownArmor{Sithjester}",
                "skin": "light", "hair_color": "black", "eye_color": "amber", "hat_color": "lavender",
                "cloth": ["lavender", "white", "plum", None]}
        trace = {}
        cm.compose(spec, self.lib, trace=trace)
        for c, xs in ((3, range(8, 12)), (1, range(8, 9))):
            canvas, who = trace[(3, c)][:2]
            self.assertTrue(all(who[20, x] == cm.LAYERS["hair"] and canvas[20, x, 3] for x in xs), c)

    def test_pixels_lit_in_one_step_alone_stay_as_the_other_steps_draw_them(self):
        brim = ((18, 10), (19, 10), (18, 22), (19, 22))
        low = tuple((y + 1, x) for y, x in brim)
        cases = (
            ({"gender": "F", "body": "Soldier-F-BlondeHair-BrownUniform-FurHat{Sithjester}",
              "head": "Villager-F-BlondeHair-GreenDress{Sithjester}", "face": "Bride-F-BrownHair-WhiteGown{Sithjester}",
              "hat": "Villager-F-BlackHood-BlackDress{Slim}", "hair": "Bridesmaid-F-BlondeHair-PinkDress{Sithjester}",
              "skin": "light"}, 1, {3: ((15, 7), (16, 7), (16, 8), (17, 7))}, None),
            ({"gender": "M", "body": "Gentleman-M-BlackHair-BlackSuit-Variant02{Sithjester}",
              "head": "Villager-M-BlackHat-RedVest-WhiteShirt{Sithjester}",
              "face": "Pirate-M-BrownHair-BlueCoat-TricornHat{Sithjester}",
              "hat": "Adventurer-M-BrownHair-BlueOutfit{Sithjester}", "hair": "Agent-M-RedHair-BlueSuit{Sithjester}",
              "skin": "light"}, 1, {3: ((19, 18), (19, 19), (19, 20))}, (0x49, 0x0d, 0x0d, 255)),
            ({"gender": "F", "body": "Mystic-F-PaleFace-BlackHeaddress-Alternate{Sithjester}",
              "head": "Villager-F-GreenHair-OrangeDress{Unknown}",
              "face": "Noble-F-BlackHair-BlueYellowDress-RedBow{Sithjester}",
              "hat": "Noble-F-BlondeHair-LightPinkDress{Slim}",
              "hair": "Student-F-BrownHair-RedTop-GreySkirt{Sithjester}",
              "skin": "light"}, 0, {0: brim, 1: low, 2: brim, 3: low}, None),
            ({"gender": "M", "body": "Soldier-M-BlondeHair-GreyUniform{Sithjester}",
              "head": "Villager-M-BlackHair-RedJacket{Sithjester}", "face": "Mage-M-BlondeHair-PurpleCoat{Sithjester}",
              "hat": "Wizard-M-RedHat-RedGoldRobe{Sithjester}",
              "hair": "Squire-M-BrownHair-GreyBrownOutfit{Sithjester}",
              "skin": "dark"}, 3, {3: ((21, 8), (22, 8))}, None))
        for spec, row, cols, want in cases:
            img = cm.compose(spec, self.lib)
            for c, pts in cols.items():
                for y, x in pts:
                    got = img.getpixel((c * cm.FW + x, row * cm.FH + y))
                    with self.subTest(hat=spec["hat"], col=c, y=y, x=x):
                        if want is None:
                            self.assertEqual(got[3], 0)
                        else:
                            self.assertEqual(tuple(got), want)

    def test_swung_tail_hangs_from_the_hair_with_no_loop_of_slot_fill(self):
        # the tail swung past the narrower shoulder in each front step, joined to the hair (no lone dot of its join
        # under a hat that hides the side lock), with no bar of the slot fill down the shoulder's edge beside it
        k = "Agent-M-RedHair-BlueSuit{Sithjester}"
        hats = (None, "Aviator-M-BlackCap-Goggles-WhiteCoat{Sithjester}",
                "Seafarer-M-WhiteTurban-RedBlueOutfit{Unknown}")
        for hat in hats:
            spec = {"gender": "M", "body": "Villain-M-BrownHair-BlueSuit{Sithjester}",
                    "head": "Elder-M-BlackHair-GreenRobe{Sithjester}",
                    "face": "Student-M-BrownHair-BlueJacket{Sithjester}", "hair": k, "hat": hat, "skin": "light",
                    "hair_color": None, "eye_color": None, "hat_color": None, "cloth": [None] * 4}
            trace = {}
            cm.compose(spec, self.lib, trace=trace)
            for step in (1, 3):
                canvas, who, ay, ax = trace[(0, step)]
                part = np.asarray(who)[ay + 3:, ax + 7:] if step == 1 else np.asarray(who)[ay + 3:, :ax - 7]
                with self.subTest(hat=hat, step=step):
                    self.assertLessEqual(int((part == cm.LAYERS["gap"]).sum()), 1)
                    tail = np.isin(part, (cm.LAYERS["hair"], cm.LAYERS["gap"]))
                    self.assertEqual(len(cm._components(tail, diag=True)), 1)

    def test_a_hood_keeps_the_lock_hanging_below_its_flap_in_every_walk_frame(self):
        # the steps lift the flap's tip and show the lock below it; the standing frames show its top in the notch
        # above the tip, as the steps do, with no dent of the background between the hood and the lock
        lock = {(1, 0): ((24, 24), (25, 24)), (1, 1): ((24, 23),), (1, 2): ((24, 24), (25, 24)),
                (1, 3): ((24, 23), (27, 23), (28, 23), (29, 23)), (2, 0): ((24, 7), (25, 7)), (2, 1): ((24, 8),),
                (2, 2): ((24, 7), (25, 7)), (2, 3): ((24, 8), (27, 8), (28, 8), (29, 8))}
        for hat in ("Nun-F-BlackHood-GreyRobe{Slim}", "Nun-F-BlackHood-GreyRobe-Alternate{Slim}"):
            spec = {"gender": "F", "body": hat, "head": hat, "face": hat, "hat": hat,
                    "hair": "Noble-F-BlondeHair-PurpleBlueDress{Unknown}", "skin": "light"}
            trace = {}
            cm.compose(spec, self.lib, trace=trace)
            for (r, c), spots in lock.items():
                who = trace[(r, c)][1]
                with self.subTest(hat=hat, frame=(r, c)):
                    self.assertTrue(all(who[y, x] == cm.LAYERS["hair"] for y, x in spots))

    def test_a_step_slot_opened_under_a_locks_end_brings_no_hair_back_over_the_hand(self):
        hood = "Villager-F-BlackHood-BlackDress{Slim}"
        spec = {"gender": "F", "body": hood, "head": hood, "face": hood, "hat": hood,
                "hair": "Villager-F-PinkHair-WhiteBlueDress{Sithjester}", "skin": "light"}
        trace = {}
        cm.compose(spec, self.lib, trace=trace)
        who = trace[(cm.UP, 1)][1]
        for y, x in ((30, 22), (31, 21), (31, 22)):
            self.assertNotEqual(who[y, x], cm.LAYERS["hair"], (y, x))

    def test_eyepatch_strap_ends_leave_no_dots_beside_the_eyes_on_another_head(self):
        # the strap's ends sat in the hair's under image, and the gap layer drew them as dark specks by the eyes
        strap = (cm.hex_rgb("#292929"), cm.hex_rgb("#181818"))
        for head, skin in (("Villager-M-BlackHair-BlueSuit{Sithjester}", "light"),
                           ("Soldier-M-BlackHair-GreenUniform{Sithjester}", "tan"),
                           ("Knight-M-BlondeHair-WhiteTunic{Sithjester}", "dark")):
            for hair_color in (None, "blonde"):
                spec = {"gender": "M", "body": head, "head": head, "face": head,
                        "hair": "Gentleman-M-BrownHair-BrownSuit{Sithjester}", "hat": None, "skin": skin,
                        "hair_color": hair_color, "eye_color": None, "hat_color": None, "cloth": [None] * 4}
                trace = {}
                cm.compose(spec, self.lib, trace=trace)
                for (r, c), (canvas, who, ay, ax) in trace.items():
                    canvas, gap = np.asarray(canvas), np.asarray(who) == cm.LAYERS["gap"]
                    dots = sum(int((gap & (canvas[..., :3] == rgb).all(-1)).sum()) for rgb in strap)
                    self.assertEqual(dots, 0, (head, hair_color, r, c))

    def test_own_look_draws_the_skin_shades_under_its_fringe(self):
        # the shades its sheet draws on the forehead under the fringe, in the skin tone worn (cut flat with the head)
        name = "Villager-F-BrownHair-PinkBlueDress{Unknown}"
        drawn = [(7, 12, "#aa7162"), (7, 13, "#e8a08d"), (7, 14, "#e8a08d"), (7, 15, "#aa7162")]
        for skin, hair_color in (("light", None), ("dark", None), ("light", "black")):
            tone = cm.skin_map(skin)
            spec = {"gender": "F", "body": name, "head": name, "face": name, "hair": name, "hat": None, "skin": skin,
                    "hair_color": hair_color, "eye_color": None, "hat_color": None, "cloth": [None] * 4}
            trace = {}
            cm.compose(spec, self.lib, trace=trace)
            canvas, who = np.asarray(trace[(0, 0)][0]), np.asarray(trace[(0, 0)][1])
            for y, x, colour in drawn:
                with self.subTest(skin=skin, hair_color=hair_color, at=(y, x)):
                    self.assertEqual(int(who[y, x]), cm.LAYERS["head"])
                    want = tone.get(cm.hex_rgb(colour), cm.hex_rgb(colour))
                    self.assertEqual(tuple(int(v) for v in canvas[y, x, :3]), tuple(want))

    def test_a_hat_without_hair_keeps_the_brims_shadow_in_its_own_look(self):
        # extract levels the forehead's shades on every head (a bald scalp under another hat): the own look draws
        # them back, in the skin tone worn; on another sheet's body the head keeps the scalp it is given
        name = "Driver-F-BlondeHair-RedHat-RedCoat{Slim}"
        drawn = [(8, 14, "#aa7162"), (8, 15, "#e8a08d"), (8, 17, "#e8a08d"), (8, 18, "#aa7162")]
        for skin in ("light", "dark"):
            tone = cm.skin_map(skin)
            spec = {"gender": "F", "body": name, "head": name, "face": name, "hair": None, "hat": name,
                    "skin": skin, "hair_color": None, "eye_color": None, "hat_color": None, "cloth": [None] * 4}
            trace = {}
            cm.compose(spec, self.lib, trace=trace)
            canvas, who = np.asarray(trace[(0, 0)][0]), np.asarray(trace[(0, 0)][1])
            for y, x, colour in drawn:
                with self.subTest(skin=skin, at=(y, x)):
                    self.assertEqual(int(who[y, x]), cm.LAYERS["head"])
                    want = tone.get(cm.hex_rgb(colour), cm.hex_rgb(colour))
                    self.assertEqual(tuple(int(v) for v in canvas[y, x, :3]), tuple(want))
        held = self.lib.meta("head", name).get("own_shade", {})
        self.assertGreater(len(held.get(name, [])), 0)
        body = "Villager-F-BrownHair-PinkBlueDress{Unknown}"
        trace = {}
        cm.compose(dict(spec, body=body, skin="light"), self.lib, trace=trace)
        canvas = np.asarray(trace[(0, 0)][0])
        for y, x, colour in drawn:
            self.assertNotEqual(tuple(int(v) for v in canvas[y, x, :3]), cm.hex_rgb(colour), (y, x))

    def test_a_slot_that_opens_again_gives_the_end_back_its_outline(self):
        # the slot closing moves the chin's or the lock's outline down to the body and fills its row with the shade
        # above; where the slot opens again the end gets its outline back, as its sheet draws it
        pirate = "Pirate-M-BrownHair-BlackCoat{Sithjester}"
        noble = "Noble-M-BlackHair-WhiteGoldCoat-RedTrousers{Slim}"
        looks = ((dict(body=pirate, head=pirate, face="Adventurer-M-BlondeHair-RedLongcoat{Sithjester}", hair=pirate),
                  (cm.LEFT, 0), cm.LAYERS["head"], [(18, 10, "#7c513f")], [(19, 10)]),
                 (dict(body="Hero-M-BlueHelmet-BlueRedSuit{Sithjester}",
                       head="Adventurer-M-BlondeHair-Glasses-TanCoat{Sithjester}",
                       face="Villager-M-WhiteRobe-RedFez{Sithjester}", hair=noble),
                  (0, 0), cm.LAYERS["hair"], [(16, 10, "#0b0b0b"), (16, 22, "#0b0b0b")], [(17, 10), (17, 22)]))
        for parts, frame, layer, ends, open_ in looks:
            for skin in ("light", "dark"):
                tone = cm.skin_map(skin)
                spec = dict(parts, gender="M", hat=None, skin=skin, hair_color=None, eye_color=None, hat_color=None,
                            cloth=[None] * 4)
                trace = {}
                cm.compose(spec, self.lib, trace=trace, frames=[(frame[0], c) for c in range(4)])
                canvas, who = np.asarray(trace[frame][0]), np.asarray(trace[frame][1])
                for y, x, colour in ends:
                    with self.subTest(hair=parts["hair"], skin=skin, at=(y, x)):
                        self.assertEqual(int(who[y, x]), layer)
                        want = tone.get(cm.hex_rgb(colour), cm.hex_rgb(colour))
                        self.assertEqual(tuple(int(v) for v in canvas[y, x, :3]), tuple(want))
                for y, x in open_:
                    self.assertEqual(int(canvas[y, x, 3]), 0, (parts["hair"], skin, y, x))

    def test_own_look_draws_the_specks_of_skin_between_its_strands(self):
        # the cut drops them from every head (a freckle on another hairstyle) and lone_skin a lone one from the hair;
        # under the sheet's own hair they are what it draws: the shading beside the eyes under a fringe, the dark
        # line between two locks closed to a pixel in one step
        looks = (("Adventurer-M-BlueHair-GreenShirt{Unknown}", "M", (0, 0),
                  [(12, 11, "#e8a08d"), (12, 21, "#e8a08d"), (15, 12, "#aa7162"), (15, 20, "#aa7162")]),
                 ("Maid-F-BlondeHair-BrownDress-WhiteApron{Slim}", "F", (0, 3), [(13, 11, "#7c513f")]))
        for name, gender, frame, specks in looks:
            own = {s: next((n for n, m in self.lib.parts[s].items() if n == name or name in m.get("also", [])), None)
                   for s in ("body", "head", "face", "hair", "hat")}
            for skin in ("light", "dark"):
                tone = cm.skin_map(skin)
                spec = dict(own, gender=gender, skin=skin, hair_color=None, eye_color=None, hat_color=None,
                            cloth=[None] * 4)
                trace = {}
                cm.compose(spec, self.lib, trace=trace, frames=[(frame[0], c) for c in range(4)])
                canvas, who = np.asarray(trace[frame][0]), np.asarray(trace[frame][1])
                for y, x, colour in specks:
                    with self.subTest(sheet=name, skin=skin, at=(y, x)):
                        self.assertEqual(int(who[y, x]), cm.LAYERS["head"])
                        want = tone.get(cm.hex_rgb(colour), cm.hex_rgb(colour))
                        self.assertEqual(tuple(int(v) for v in canvas[y, x, :3]), tuple(want))
            # another hair leaves them out: plain skin, or that hair
            trace = {}
            cm.compose(dict(own, gender=gender, hair="Villager-M-BrownHair-BlueOveralls{Slim}", hat=None,
                            skin="light", hair_color=None, eye_color=None, hat_color=None, cloth=[None] * 4),
                       self.lib, trace=trace, frames=[(frame[0], c) for c in range(4)])
            canvas, who = np.asarray(trace[frame][0]), np.asarray(trace[frame][1])
            for y, x, colour in specks:
                self.assertFalse(int(who[y, x]) == cm.LAYERS["head"]
                                 and tuple(int(v) for v in canvas[y, x, :3]) == cm.hex_rgb(colour), (name, y, x))

    def test_own_look_draws_the_beard_tip_under_the_jaw(self):
        # apart from the rest of the beard, the cut drops it as a speck: on another head it stood loose under the jaw;
        # its own look showed the chin's end closed down over it instead
        name, other = "Elder-M-BlackHair-GreenRobe{Sithjester}", "Villager-M-BrownHair-BlueOveralls{Slim}"
        own = {s: next((n for n, m in self.lib.parts[s].items() if n == name or name in m.get("also", [])), None)
               for s in ("body", "head", "face", "hair", "hat")}
        body, head = (next(n for n, m in self.lib.parts[s].items() if n == other or other in m.get("also", []))
                      for s in ("body", "head"))
        base = dict(gender="M", skin="light", hair_color=None, eye_color=None, hat_color=None, cloth=[None] * 4)
        tips = {1: (17, 18), 2: (13, 14)}
        frames = [(r, c) for r in tips for c in range(4)]
        for look, drawn in ((dict(own, **base), True), (dict(own, body=body, head=head, face=None, **base), False)):
            trace = {}
            cm.compose(look, self.lib, trace=trace, frames=frames)
            for r, c in frames:
                canvas, who = np.asarray(trace[(r, c)][0]), np.asarray(trace[(r, c)][1])
                for x in tips[r]:
                    chin = int(np.nonzero(who[:, x] == cm.LAYERS["head"])[0].max())
                    tip = (int(who[chin + 1, x]) == cm.LAYERS["hair"]
                           and tuple(int(v) for v in canvas[chin + 1, x, :3]) == cm.hex_rgb("#615247"))
                    with self.subTest(own=drawn, frame=(r, c), x=x):
                        self.assertEqual(tip, drawn)

    def test_hat_open_notch_closes_only_where_another_part_shuts_it_in(self):
        # the Nun hood's hem notch in the left view's step 1 is open to the air in its own sheet and stays open there;
        # under a hair whose lock shuts it in, in a facing that draws the hat or the hair there in every other frame,
        # it is a pinhole and closes; the hood's step-3 hole and the crown's bow loops, which the hat alone shuts in,
        # stay open
        nun, pirate = "Nun-F-BlackHood-GreyRobe{Slim}", "Pirate-F-BlondeHair-BlackGoldSuit{Sithjester}"
        base = dict(gender="F", skin="light", hair_color=None, eye_color=None, hat_color=None, cloth=[None] * 4)
        own = dict(base, body=nun, head=nun, face=nun, hair=nun, hat=nun)
        cases = ((own, (cm.LEFT, 1), (41, 31), False), (own, (cm.LEFT, 3), (41, 31), False),
                 (dict(own, hair=pirate), (cm.LEFT, 1), (41, 31), True),
                 (dict(own, hair=pirate), (cm.RIGHT, 1), (41, 16), True))
        for spec, (r, c), (hy, hx), shut in cases:
            trace = {}
            cm.compose(spec, self.lib, trace=trace, frames=[(r, cc) for cc in range(cm.COLS)])
            canvas, who, ay, ax = trace[(r, c)]
            cy, cx = self.lib.canon[r]
            with self.subTest(hair=spec["hair"], frame=(r, c)):
                self.assertEqual(bool(np.asarray(canvas)[hy - cy + ay, hx - cx + ax, 3]), shut)
        crown = "Mage-F-BlondeHair-PinkBlackDress-Crown{Sithjester}"
        spec = dict(base, body=crown, head=crown, face=crown, hair=crown, hat=crown)
        trace = {}
        cm.compose(spec, self.lib, trace=trace, frames=[(0, cc) for cc in range(cm.COLS)])
        cy, cx = self.lib.canon[0]
        for c in range(cm.COLS):
            canvas, who, ay, ax = trace[(0, c)]
            for hy, hx in ((19, 19), (20, 20), (19, 28), (20, 29)):
                with self.subTest(crown_loop=(c, hy, hx)):
                    self.assertFalse(np.asarray(canvas)[hy - cy + ay, hx - cx + ax, 3])

    def test_own_look_draws_its_red_locks_down_the_cheeks(self):
        # the Agent's red sideburn locks lie on the cheek, cut into the head as skin: its own look draws them as the
        # sheet does; on another hair the cheek stays bare
        name = "Agent-M-RedHair-BlueSuit{Sithjester}"
        base = dict(gender="M", skin="light", hair_color=None, eye_color=None, hat_color=None, cloth=[None] * 4)
        own = dict(body=name, head=name, face=name, hair=name, hat=None)    # a spec that names the sheet outright
        cy, cx = self.lib.canon[0]
        for spec, want in ((dict(own, **base), True), (dict(own, hair=None, **base), False)):
            trace = {}
            cm.compose(spec, self.lib, trace=trace, frames=[(0, cc) for cc in range(cm.COLS)])
            for c in range(cm.COLS):
                canvas, who, ay, ax = trace[(0, c)]
                for hy, hx in ((32, 19), (33, 19), (32, 29), (33, 29)):
                    px = tuple(int(v) for v in np.asarray(canvas)[hy - cy + ay, hx - cx + ax, :3])
                    with self.subTest(own=want, frame=c, spot=(hy, hx)):
                        self.assertEqual(px == cm.hex_rgb("#7d1f1d"), want)
    def test_lock_end_left_open_beside_the_neck(self):
        # the Pirate's ringlet lock ends above the robe's shoulder in the side views' step 1 and beside the neck in the
        # hooded Villager's standing frames: the gap fill must not draw a stalk from the lock's end down to the body
        # that shuts in the air between neck and lock
        pirate = "Pirate-F-BlondeHair-BlackGoldSuit{Sithjester}"
        base = dict(gender="F", skin="light", hair_color=None, eye_color=None, hat_color=None, cloth=[None] * 4)
        nun, vil = "Nun-F-BlackHood-GreyRobe{Slim}", "Villager-F-BlackHood-BlackDress{Slim}"
        for body, frames, spots in ((nun, ((cm.LEFT, 1), (cm.RIGHT, 1)), ()),
                                    (vil, ((cm.LEFT, 0), (cm.LEFT, 2)), ((38, 28), (39, 28), (40, 28))),
                                    (vil, ((cm.RIGHT, 0), (cm.RIGHT, 2)), ((38, 19), (39, 19), (40, 19)))):
            spec = dict(base, body=body, head=body, face=body, hair=pirate, hat=None)
            trace = {}
            rows = {f[0] for f in frames}
            cm.compose(spec, self.lib, trace=trace, frames=[(r, cc) for r in rows for cc in range(cm.COLS)])
            for r, c in frames:
                canvas, who, ay, ax = trace[(r, c)]
                canvas, who = np.asarray(canvas), np.asarray(who)
                cy, cx = self.lib.canon[r]
                with self.subTest(body=body, frame=(r, c)):
                    if not spots:
                        shut = [len(ys) for ys, xs in cm._components(cm._enclosed(canvas[..., 3] > 0))]
                        self.assertFalse([n for n in shut if n > cm.PINHOLE_PX])
                    for hy, hx in spots:
                        self.assertNotEqual(who[hy - cy + ay, hx - cx + ax], cm.LAYERS["gap"])

    def test_head_tip_a_step_frames_veil_leaves_alone_goes(self):
        # the Bride veil is a pixel narrower in the front view's steps: the elf ear's tip it leaves showing there, where
        # every other walk frame draws the veil, goes rather than blinking in and out
        bride = "Bride-F-BlackHair-WhiteGown{Sithjester}"
        spec = {"gender": "F", "body": "Bride-F-SilverHair-WhiteGown{Sithjester}", "hair": bride, "hat": bride,
                "head": "Villager-F-GreenHair-OrangeDress{Unknown}",
                "face": "Ninja-F-BlackHair-YellowOutfit{Sithjester}",
                "skin": "light", "hair_color": "grey", "cloth": [None, None], "palette": None}
        trace = {}
        cm.compose(spec, self.lib, trace=trace, frames=[(0, cc) for cc in range(cm.COLS)])
        cy, cx = self.lib.canon[0]
        for c, (hy, hx) in ((1, (31, 34)), (3, (31, 14))):
            canvas, who, ay, ax = trace[(0, c)]
            with self.subTest(frame=c):
                self.assertNotIn(np.asarray(who)[hy - cy + ay, hx - cx + ax], (cm.LAYERS["head"], cm.LAYERS["face"]))

    def test_hair_left_in_a_head_frame_is_not_drawn_on_a_bald_head(self):
        # a pixel of the sheet's hair the cut left in one walk frame of its head would blink a dot on the face once per
        # walk cycle under any other hair or a dye: bald, that frame draws what the head's other frames draw there;
        # in the sheet's own look the hair is drawn there as the sheet draws it
        base = dict(gender="F", skin="light", hair_color=None, eye_color=None, hat_color=None, cloth=[None] * 4)
        student, vil = "Student-F-BlondeHair-BlueRedUniform{Sithjester}", "Villager-F-RedHood-YellowDress{Sithjester}"
        # (without that pixel the Student's head has another sheet's shape, shaded in other skin tones: it stays its own
        # part, so its own look keeps its shading)
        self.assertIn(student, self.lib.parts["head"])
        for name, (r, c), (hy, hx), own in ((student, (cm.RIGHT, 2), (32, 30), (0x9c, 0x8a, 0x12)),
                                            (vil, (cm.LEFT, 3), (28, 20), None), (vil, (cm.RIGHT, 1), (32, 23), None)):
            for hair in (None, name):
                spec = dict(base, body=name, head=name, face=name, hair=hair, hat=None if hair is None else name)
                if hair and own is None:
                    spec["hair_color"] = "platinum"
                trace = {}
                cm.compose(spec, self.lib, trace=trace, frames=[(r, cc) for cc in range(cm.COLS)])
                cy, cx = self.lib.canon[r]
                seen = []
                for cc in range(cm.COLS):
                    canvas, who, ay, ax = trace[(r, cc)]
                    y, x = hy - cy + ay, hx - cx + ax
                    seen.append((tuple(np.asarray(canvas)[y, x, :3]), np.asarray(who)[y, x],
                                 [int(np.asarray(canvas)[y - k, x, 3]) for k in (1, 2)]))
                with self.subTest(sheet=name, frame=(r, c), hair=hair):
                    if hair is None:
                        self.assertIn(seen[c][1], (cm.LAYERS["head"], cm.LAYERS["face"]))
                        self.assertIn(seen[c][0], [s[0] for i, s in enumerate(seen) if i != c])
                    elif own:
                        self.assertEqual(seen[c][0], own)
                        # (the cheek's outline above the tip stays: a pixel own_px draws hides no crown)
                        self.assertEqual(seen[c][2], [255, 255])
                    else:
                        self.assertEqual(seen[c][1], cm.LAYERS["hair"])

    def test_a_pixel_drawn_alike_in_every_walk_frame_comes_from_one_part(self):
        # each spot (anchor-relative) of a facing must look the same in the walk frames named, under another head, hair
        # or hat than the sheet's own; ("top", spots): the body draws none of them in any frame of the facing
        from modcommon import DOWN
        base = dict(skin="light", hair_color=None, eye_color=None, hat_color=None, cloth=[None] * 4)
        def combo(g, body, head, face, hat, hair, skin="light"):
            return dict(gender=g, body=body, head=head, face=face, hat=hat, hair=hair, skin=skin)
        maid = combo("F", "Maid-F-BrownHair-WhiteApron-BlueDress-Headscarf{Slim}",
                     "Elder-F-WhiteHair-BrownDress{Slim}",
                     "Maid-F-BlondeHair-BrownDress-WhiteApron-Alternate{Slim}",
                     "Dancer-F-PinkHair-BlueGoldDress{Unknown}",
                     "Student-F-BrownHair-RedTop-GreySkirt{Sithjester}")
        villager = combo("M", "Villager-M-BrownHair-GreenLederhosen{Sithjester}",
                         "Cleric-M-BrownHair-WhiteGoldRobe{Sithjester}",
                         "Pirate-M-BrownHair-BlueCoat-TricornHat{Sithjester}", None,
                         "Student-M-BrownHair-BlueJacket{Sithjester}", "tan")
        knight = combo("F", "Knight-F-BrownHair-GreyTunic{Sithjester}",
                       "Noble-F-BlondeHair-PinkDress-FlowerCrown{Avery}",
                       "Noble-F-BlondeHair-PinkFloralGown{Sithjester}", "Noble-F-BlondeHair-LightPinkDress{Slim}",
                       "Student-F-BlondeHair-BlueRedUniform{Sithjester}")
        archer = combo("M", "Knight-M-BlondeHair-BlueArmor{Unknown}", "Elder-M-BlackHair-GreenRobe{Sithjester}",
                       "Merchant-M-BrownBeard-GreenSuit-BlueCap{Unknown}",
                       "Paladin-M-BlueSilverArmor-RedCrest{Sithjester}", "Archer-M-BlondeHair-BlackSuit{Sithjester}",
                       "pale")
        swordsman = combo("M", "Swordsman-M-GreenHair-BlackRedArmor{Unknown}",
                          "Gentleman-M-BlondeHair-MaroonSuit{Sithjester}",
                          "Wizard-M-WhiteBeard-TealHat-BlueRobe{Sithjester}",
                          "Magician-M-BlueTopHat-BlueGoldRobe{Unknown}",
                          "Sailor-M-BlackHair-WhiteShirt-RedSash{Sithjester}")
        pink = combo("F", "Driver-F-BlondeHair-BlueHat-RedCoat{Unknown}",
                     "Villager-F-BlondeHair-RedVest-WhiteBlouse{Unknown}", "Princess-F-BlackHair-RedGown{Sithjester}",
                     "Queen-F-GoldCrown-PurpleRobe-WhiteCollar{Sithjester}", "Villager-F-PinkHair-BrownOutfit{Unknown}",
                     "brown")
        every = (0, 1, 2, 3)
        cases = ((maid, DOWN, "top", [(3, -5), (3, 5)]),
                 (villager, cm.RIGHT, every, [(3, -8), (3, -7)]),
                 (villager, cm.RIGHT, (0, 1, 2), [(4, -8)]),
                 (knight, DOWN, "top", [(3, -5), (3, 5)]),
                 (archer, cm.LEFT, every, [(3, 6), (3, 7), (4, 6), (4, 7)]),
                 (swordsman, cm.LEFT, every, [(4, 5), (4, 6), (4, 7)]),
                 (pink, DOWN, every, [(y, s * x) for s in (1, -1) for y, x in ((2, 6), (3, 6), (3, 7), (4, 6),
                                                                                 (4, 7), (4, 8))]))
        for parts, r, frames, spots in cases:
            spec = dict(base, **parts)
            trace = {}
            cm.compose(spec, self.lib, trace=trace, frames=[(r, c) for c in range(cm.COLS)])
            for dy, dx in spots:
                seen = []
                for c in range(cm.COLS):
                    canvas, who, ay, ax = trace[(r, c)]
                    px = np.asarray(canvas)[ay + dy, ax + dx]
                    seen.append((tuple(px[:3]) if px[3] else None, int(np.asarray(who)[ay + dy, ax + dx])))
                with self.subTest(body=parts["body"], facing=r, spot=(dy, dx)):
                    if frames == "top":
                        self.assertNotIn(cm.LAYERS["top"], [w for _, w in seen])
                        self.assertNotIn(cm.LAYERS["body"], [w for _, w in seen])
                    else:
                        self.assertEqual(len({seen[c] for c in frames}), 1, seen)


if __name__ == "__main__":
    unittest.main()
