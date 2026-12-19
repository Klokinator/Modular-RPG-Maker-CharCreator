import unittest

import charmaker as cm
from modcommon import DOWN

FEZ = "Villager-M-WhiteRobe-RedFez{Sithjester}"
BEARD_HAIRS = [
    "Adventurer-M-BlondeHair-RedLongcoat{Sithjester}", "Adventurer-M-BlueHair-GreenShirt{Unknown}",
    "Driver-F-BlondeHair-BlackHat-RedCoat{Slim}", "Elder-M-BlackHair-GreenRobe{Sithjester}",
    "Elder-M-GreenCap-BlueRobe{Unknown}", "Gentleman-M-BlackHair-BlackSuit{Sithjester}",
    "Knight-M-BrownHair-SilverArmor-RedCape{Slim}", "Merchant-M-BrownHat-GreenCoat{Sithjester}",
    "Noble-M-BrownHair-Crown-RedCape{Unknown}", "Samurai-M-BlackHair-PurpleArmor{Sithjester}",
    "Soldier-M-BlueCap-BlueUniform{Unknown}", "Villager-M-BrownHair-GreenLederhosen{Sithjester}", FEZ,
    "Warrior-M-BlondeHair-SilverArmor-RedCape{Sithjester}", "Warrior-M-BrownHair-GoldArmor{Unknown}",
    "Warrior-M-SilverHair-BlueRedArmor{Unknown}", "Wizard-M-RedHat-RedGoldRobe{Sithjester}",
]
MASK_BODIES = [
    "Magician-M-BlueTopHat-BlueGoldRobe{Unknown}", "Ninja-M-WhiteHair-BlueHeadband-GreenBlueOutfit{Sithjester}",
    "Soldier-M-BrownHair-BlackSuit-FaceMask{Sithjester}", "Warrior-M-BlondeHair-RedBlackArmor{Unknown}",
    "Wizard-M-WhiteBeard-TealHat-BlueRobe{Sithjester}",
]


def frame_mask(lib, mask, facing, step, ay, ax):
    """A head-space mask's pixels in one walk frame of the composite."""
    cy, cx = lib.canon[facing]
    part = mask[facing * cm.PH:(facing + 1) * cm.PH, step * cm.PW:(step + 1) * cm.PW]
    return cm._shift_mask(part, ay - cy, ax - cx)


class BeardTests(unittest.TestCase):
    def test_the_hairs_that_draw_a_beard(self):
        lib = cm.Library()
        self.assertEqual(sorted(n for n, m in lib.parts["hair"].items() if cm.hair_beard(lib, m)), BEARD_HAIRS)

    def test_a_beard_hair_leaves_out_the_beard_of_another_sheets_face(self):
        lib = cm.Library()
        face = "Wizard-M-RedBeard-BrownHat-RedRobe{Sithjester}"
        spec = dict(body="Guard-M-Bald-Moustache-SilverArmor{Sithjester}",
                    head="Gentleman-M-BrownHair-BrownSuit{Sithjester}", face=face, skin="pale")
        bare, fez = {}, {}
        cm.compose(spec, lib, trace=bare)
        cm.compose(dict(spec, hair=FEZ, hat=FEZ), lib, trace=fez)
        meta = lib.meta("face", face)
        beard = cm.face_beard(meta, lib.image(meta["file"]), lib.canon)
        for facing in (DOWN, cm.LEFT, cm.RIGHT):
            for step in range(cm.COLS):
                _, who, ay, ax = bare[facing, step]
                self.assertTrue((who[frame_mask(lib, beard, facing, step, ay, ax)] == cm.LAYERS["face"]).any())
                _, who, ay, ax = fez[facing, step]
                self.assertFalse((who[ay + 1:] == cm.LAYERS["face"]).any())

    def test_a_face_beard_hangs_over_another_bodys_chin_line(self):
        lib = cm.Library()
        body = "Noble-F-BlondeHair-PinkFloralGown{Sithjester}"
        face = "Gentleman-M-BlackHat-WhiteShirt-BlackTrousers{Sithjester}"
        trace = {}
        cm.compose(dict(body=body, head="Groom-M-BlondeHair-BlackSuit{Sithjester}", face=face, skin="pale"),
                   lib, trace=trace)
        meta = lib.meta("face", face)
        beard = cm.face_beard(meta, lib.image(meta["file"]), lib.canon)
        sheet = lib.image(lib.meta("body", body)["file"])
        crossed = 0
        for facing in (DOWN, cm.LEFT, cm.RIGHT):
            for step in range(cm.COLS):
                _, who, ay, ax = trace[facing, step]
                over = frame_mask(lib, beard, facing, step, ay, ax)
                top = sheet[facing * cm.FH:(facing + 1) * cm.FH, step * cm.FW:(step + 1) * cm.FW, 3] > 0
                top[ay + cm.CHIN + 1:] = False
                crossed += int((over & top).sum())
                self.assertFalse((who[over] == cm.LAYERS["top"]).any())
        self.assertGreater(crossed, 0)

    def test_the_bodies_that_draw_over_the_face(self):
        lib = cm.Library()
        self.assertEqual(sorted(n for n, m in lib.parts["body"].items() if cm.body_masks_face(lib, m)), MASK_BODIES)

    def test_a_face_beard_stays_under_a_bodys_mask(self):
        lib = cm.Library()
        face = "Villager-M-BlackHair-BlueSuit{Sithjester}"
        meta = lib.meta("face", face)
        beard = cm.face_beard(meta, lib.image(meta["file"]), lib.canon)
        for body in ("Ninja-M-WhiteHair-BlueHeadband-GreenBlueOutfit{Sithjester}",
                     "Soldier-M-BrownHair-BlackSuit-FaceMask{Sithjester}"):
            trace = {}
            cm.compose(dict(body=body, head="Gentleman-M-BrownHair-BrownSuit{Sithjester}", face=face, skin="pale"),
                       lib, trace=trace)
            sheet = lib.image(lib.meta("body", body)["file"])
            masked = 0
            for facing in (DOWN, cm.LEFT, cm.RIGHT):
                for step in range(cm.COLS):
                    _, who, ay, ax = trace[facing, step]
                    over = frame_mask(lib, beard, facing, step, ay, ax)
                    top = sheet[facing * cm.FH:(facing + 1) * cm.FH, step * cm.FW:(step + 1) * cm.FW, 3] > 0
                    top[ay + cm.CHIN + 1:] = False
                    masked += int((over & top).sum())
                    self.assertTrue((who[over & top] == cm.LAYERS["top"]).all(), (body, facing, step))
            self.assertGreater(masked, 0, body)

    def test_a_beard_hair_leaves_out_a_white_moustache(self):
        lib = cm.Library()
        face = "Magician-M-BlueTopHat-BlueGoldRobe{Unknown}"
        meta = lib.meta("face", face)
        beard = cm.face_beard(meta, lib.image(meta["file"]), lib.canon)
        spec = dict(body="Guard-M-Bald-Moustache-SilverArmor{Sithjester}",
                    head="Gentleman-M-BrownHair-BrownSuit{Sithjester}", face=face, skin="pale")
        bare, bearded = {}, {}
        cm.compose(spec, lib, trace=bare)
        cm.compose(dict(spec, hair="Warrior-M-BrownHair-GoldArmor{Unknown}", hair_color="ginger"), lib, trace=bearded)
        for facing in (DOWN, cm.LEFT, cm.RIGHT):
            for step in range(cm.COLS):
                _, who, ay, ax = bare[facing, step]
                self.assertTrue((who[frame_mask(lib, beard, facing, step, ay, ax)] == cm.LAYERS["face"]).any())
                _, who, ay, ax = bearded[facing, step]
                self.assertFalse((who[frame_mask(lib, beard, facing, step, ay, ax)] == cm.LAYERS["face"]).any())


if __name__ == "__main__":
    unittest.main()
