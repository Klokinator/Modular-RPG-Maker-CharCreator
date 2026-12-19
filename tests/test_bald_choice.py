import random
from types import SimpleNamespace
import unittest

import charmaker as cm
import charmaker_gui as gui


class BaldChoiceTests(unittest.TestCase):
    def test_bald_choice_keeps_the_selected_head_and_face(self):
        lib = cm.Library()
        original = cm.random_spec(lib, "F", random.Random(30), hat_chance=0)
        app = SimpleNamespace(lib=lib, spec=original, gender_filter=lambda: "F")
        app.change = lambda spec: setattr(app, "spec", spec)
        app.spec_with = lambda key, option: gui.App.spec_with(app, key, option)
        choices = gui.App.options(app, "hair")

        self.assertIsNone(choices[0])
        self.assertEqual(gui.App.option_label(app, "hair", choices[0]), "(bald)")
        gui.App.set_option(app, "hair", choices[0])
        self.assertEqual(app.spec, {**original, "hair": None})
        trace = {}
        cm.compose(app.spec, lib, trace=trace)
        for _, who, _, _ in trace.values():
            self.assertTrue((who == cm.LAYERS["head"]).any())
            self.assertFalse((who == cm.LAYERS["hair"]).any())
