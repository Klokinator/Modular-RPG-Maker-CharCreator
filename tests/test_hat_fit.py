import unittest

import charmaker as cm
import numpy as np


class HatFitTests(unittest.TestCase):
    def test_walking_crowns_ornaments_and_ties_stay_on_the_head(self):
        female = "Base-F-GreenHair-PinkUndergarments{Unknown}"
        male = "Adventurer-M-RedHair-BrownVest{Unknown}"
        examples = [
            (female, "Queen-F-BlondeHair-BlueGoldGown-Crown{Unknown}", None),
            (female, "Queen-F-BlondeHair-BlueGoldGown-Crown{Unknown}", "Fighter-M-BrownHair-BlackCoat{Sithjester}"),
            (female, "Queen-F-GoldCrown-PurpleRobe-WhiteCollar{Sithjester}", None),
            (female, "Dancer-F-PinkHair-BlueGoldDress{Unknown}", None),
            (female, "Alchemist-F-BlondeHair-BlueHood-BrownDress{Sithjester}", "Healer-F-BlondeHair-PinkWhiteDress{Sithjester}"),
            (male, "Rogue-M-GreyHair-BlueBrownOutfit{Sithjester}", None),
        ]
        lib = cm.Library()
        for model, hat, hair in examples:
            with self.subTest(hat=hat, hair=hair):
                rendered = {}
                cm.compose({"body":model, "head":model, "face":model, "hat":hat, "hair":hair,
                            "hat_color":"navy"}, lib, trace=rendered)
                self.assertEqual(len(rendered), 16)
                for frame, (rgba, layers, _, _) in rendered.items():
                    pieces = sorted(cm._components(rgba[...,3] > 0, diag=True),
                                    key=lambda part: -len(part[0]))
                    for piece in pieces[1:]:
                        self.assertFalse(np.isin(layers[piece], (cm.LAYERS["hat"], cm.LAYERS["hair"])).any(),
                                         frame)


if __name__ == "__main__":
    unittest.main()
