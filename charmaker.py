#!/usr/bin/env python3
"""CharSprites v4 Modular - build and randomise RPG Maker XP walk sheets from cut parts.

A character is five slots plus colours:

    gender   M or F (every part remembers the gender of the sheet it was cut from)
    body     clothes, arms, legs        recolour: cloth (one colour per cloth ramp), skin
    head     the skin of the head       recolour: skin
    face     eyes, brows, mouth marks   recolour: eyes
    hair     hair and what is in it     recolour: hair
    hat      headwear (optional)        recolour: hat

    python charmaker.py random --gender F --count 12 --sheet
    python charmaker.py random --gender any --count 50 --seed 7 --bg green
    python charmaker.py build --gender M --body "Villager-M-BlackHair-OrangeShirt{Unknown}" --hair-color red
    python charmaker.py list hair --gender F
    python charmaker.py sheet hair --gender F        # every hair on one model

Parts come from extract.py (run it first). Output goes to Output/.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

from modcommon import (BG, COLS, FH, FW, HEAD_SPACE, INDEX, LEFT, OUTLINE, PARTS, PH, PW, RIGHT, ROOT, ROWS, SHINE, SKIN,
                       SLOTS, UP,
                       from_hls, hex_rgb, hls, hue_dist, load_json, ramp_stats, recolour_map, rgb_hex)

CHIN = 4            # rows below the eye line (the body's anchor) that belong to the head
EYE_ROWS = (4, 1)   # rows above and below the eye line that the eye colour recolours
LAYERS = {"body": 1, "head": 2, "face": 3, "top": 4, "hair": 5, "hat": 6, "rebuilt": 7, "gap": 8}
OUTLINE2 = (92, 71, 102)  # the paler purple-grey second outline (extract.OUTLINE2)

PALETTES = load_json(os.path.join(ROOT, "palettes.json"))


class PartError(Exception):
    pass


# --------------------------------------------------------------------------
# the parts library
# --------------------------------------------------------------------------

class Library:
    def __init__(self):
        idx = load_json(INDEX)
        if not idx:
            raise PartError("no parts yet: run extract.py first")
        self.index = idx
        self.parts = idx["parts"]
        self.canon = {int(r): tuple(v) for r, v in idx["canon"].items()}
        self._img = {}
        # part_names.json: each part's display name ({slot: {part key or merged sheet's name: name}}), what the editor
        # lists; a spec keeps the key, and a display name is read as its key wherever a part is named
        named = load_json(os.path.join(ROOT, "part_names.json")) or {}
        self.labels = {s: dict(named.get(s, {})) for s in self.parts}
        self.by_label = {s: {v: k for k, v in d.items()} for s, d in self.labels.items()}
        # ("duplicates": {slot: {part: the part it repeats}}, a part drawn in the same shape as another in other
        # colours only; names() leaves it out, but a spec or the command line can still name it)
        self.dupes = {s: dict(named.get("duplicates", {}).get(s, {})) for s in self.parts}

    def label(self, slot, name):
        """A part's display name (part_names.json), or its key if it has none."""
        return self.labels.get(slot, {}).get(name, name) if name else name

    def key(self, slot, name):
        """The part key a display name stands for (a key, or any other name, as it is)."""
        return self.by_label.get(slot, {}).get(name, name) if name else name

    def names(self, slot, gender=None, hat=None, merged=False):
        # (a hair cut around its sheet's hat is listed only with that hat; a part that repeats another in other
        # colours only (duplicates) is not listed at all; merged: and after them the sheets merged into those
        # parts that keep colours of their own, see tint)
        dupes = self.dupes.get(slot, {})
        out = sorted(n for n, m in self.parts[slot].items() if n not in dupes
                     and gender in (None, "any", m["gender"])
                     and (not m.get("hat_only") or self.hat_fits(n, hat)))
        if merged:
            out = sorted(out + [k for n in out for k, t in self.parts[slot][n].get("tints", {}).items() if t])
        return out

    def hat_fits(self, hair, hat):
        """Whether a hair flagged "hat_only" (cut around its own sheet's hat) may be worn under this hat: the hat of
        its own sheet, or of a recolour merged into either part."""
        hair, hat = self.base("hair", hair) or hair, self.base("hat", hat)
        if not hat:
            return False
        mine = {hair} | set(self.parts["hair"][hair].get("also", []))
        return bool(mine & ({hat} | set(self.parts["hat"][hat].get("also", []))))

    def base(self, slot, name):
        """The part a name draws: the part of that name, or the part a sheet of that name was merged into (None:
        neither)."""
        name = self.key(slot, name)
        if not name or name in self.parts[slot]:
            return name or None
        held = [n for n, m in self.parts[slot].items() if name in m.get("also", [])]
        return held[0] if len(held) == 1 else None

    def tint(self, slot, name):
        """The colours a sheet merged into another part (a recolour of the same shape) draws that part in:
        {part's colour: the sheet's own} from the part's "tints" (extract.py). None for a part's own name, or a
        merged sheet extract found no single map for."""
        b = self.base(slot, name)
        if not b or b == name:
            return None
        t = self.parts[slot][b].get("tints", {}).get(name)
        return None if t is None else {hex_rgb(k): hex_rgb(v) for k, v in t.items()}

    def own_meta(self, slot, name):
        """A part's index entry as the sheet named draws it: a merged sheet's ramps in its own colours."""
        return tint_meta(self.meta(slot, name), self.tint(slot, name))

    def full(self, slot, name):
        """The name a spec keeps: a merged sheet's own name (it draws the part in its own colours), or the full name
        of the part a name or a piece of one picks (also for a merged sheet with no colour map, which draws the part
        as it is)."""
        name = self.key(slot, name)
        b = self.base(slot, name)
        if b and b != name and self.parts[slot][b].get("tints", {}).get(name) is None:
            return b
        return name if b else self.resolve(slot, name)

    def meta(self, slot, name):
        name = self.key(slot, name)
        if name not in self.parts[slot]:
            if self.base(slot, name):
                return self.parts[slot][self.base(slot, name)]
            near = [n for n in self.parts[slot] if name.lower() in n.lower()]
            if len(near) == 1:
                return self.parts[slot][near[0]]
            raise PartError(f"no {slot} named {name!r}" + (f" (did you mean: {', '.join(near[:5])})" if near else ""))
        return self.parts[slot][name]

    def resolve(self, slot, name):
        """A part's full name from a full name, a display name or an unambiguous piece of one."""
        name = self.key(slot, name)
        if name in self.parts[slot]:
            return name
        # a sheet whose part came out the same as another's is listed in that part's "also": a character saved
        # with it (before a re-cut merged it) still finds it
        held = [n for n, m in self.parts[slot].items() if name in m.get("also", [])]
        if len(held) == 1:
            return held[0]
        near = [n for n in self.parts[slot] if name.lower() in n.lower()]
        if len(near) == 1:
            return near[0]
        raise PartError(f"no single {slot} matches {name!r}" + (f": {', '.join(near[:6])}..." if near else ""))

    def image(self, rel, mode="RGBA"):
        key = (rel, mode)
        if key not in self._img:
            self._img[key] = np.array(Image.open(os.path.join(PARTS, rel)).convert(mode))
        return self._img[key]


# --------------------------------------------------------------------------
# colour
# --------------------------------------------------------------------------

def colour(value, table):
    """A named colour from a palette table, or a literal #rrggbb."""
    if value is None:
        return None
    if isinstance(value, str) and value.startswith("#"):
        return hex_rgb(value)
    t = PALETTES[table]
    value = colour_name(value, table)
    if value not in t:
        raise PartError(f"unknown {table} colour {value!r} (have: {', '.join(t)})")
    return hex_rgb(t[value])


def colour_name(value, table):
    """A colour name of an older build read as the name that replaced it (palettes.json "aliases")."""
    return PALETTES.get("aliases", {}).get(table, {}).get(value, value) if isinstance(value, str) else value


SCHEMES = PALETTES.get("schemes", {})


def scheme_cloth(lib, body, name):
    """The cloth colours a palette (palettes.json "schemes") gives a body: its colours for cloth1, cloth2, cloth3 in
    turn; a stocking slot (see positioned_cloth) and later cloths keep their own colours."""
    sc = SCHEMES[name]["cloth"]
    ramps = [r for r in lib.meta("body", body)["ramps"] if r["role"].startswith("cloth")]
    return [sc[i] if i < len(sc) and "positions" not in r else None for i, r in enumerate(ramps)]


def skin_map(tone):
    if tone in (None, "light"):
        return {}
    if tone not in PALETTES["skin"]:
        raise PartError(f"unknown skin tone {tone!r} (have: {', '.join(PALETTES['skin'])})")
    return {a: hex_rgb(b) for a, b in zip(SKIN, PALETTES["skin"][tone])}


def shine_map(sk):
    """The head's forehead shine for a skin map: its palest shade lifted toward white, less so on darker skin
    (only heads use it: the same near-white is an eye white or a cloth colour elsewhere). A pure white on the
    head (the lit cheek or nose of a sheet that draws the face pale) is lifted a little further."""
    if not sk:
        return {}
    c0 = np.array(sk[SKIN[0]], float)
    t = 0.55 * min(1.0, c0.mean() / 230)
    return {SHINE: tuple(int(round(v + t * (255 - v))) for v in c0),
            (255, 255, 255): tuple(int(round(v + min(1.0, 1.25 * t) * (255 - v))) for v in c0)}


def skin_like_map(cols, sk):
    """Pale tones just off the skin ramp that some sheets draw on the face (a lit forehead or nose, a pale line
    under the fringe): they move with the skin tone, by the step of the skin shade they lie nearest, so a dark skin
    shows no pale patches. A colour of another hue (gold, a ribbon), further off, or darker (a brown brow) keeps its
    own, but for a stock skin shade moved evenly in all three channels by at most 12 levels (a sheet that draws its
    whole skin a flat step off the stock ramp): that is the shade's own, and moves with it by the same step."""
    out = {}
    if not sk:
        return out
    for c in cols:
        if c in sk:
            continue
        s = min(SKIN, key=lambda s: sum((a - b) ** 2 for a, b in zip(c, s)))
        (h, l, sat), hs = hls(c), hls(s)[0]
        if max(abs(a - b) for a, b in zip(c, s)) <= 20 and l >= 0.7 and sat >= 0.25 and hue_dist(h, hs) <= 0.05:
            out[c] = tuple(min(255, max(0, t + a - b)) for t, a, b in zip(sk[s], c, s))
            continue
        flat = [s for s in SKIN if s in sk and len({a - b for a, b in zip(c, s)}) == 1 and abs(c[0] - s[0]) <= 12]
        if flat:
            s = min(flat, key=lambda s: abs(c[0] - s[0]))
            out[c] = tuple(min(255, max(0, t + a - b)) for t, a, b in zip(sk[s], c, s))
    return out


def off_ramp(meta):
    """The colours of a head, face or hair outside its skin, hair, eye and outline ramps."""
    return [hex_rgb(c) for r in meta["ramps"] if r["role"] in ("skin_extra", "accent") for c in r["colors"]]


def ramp_map(meta, role, target, skip=None, union=False):
    """Recolour map for every ramp of a part with this role. skip: colours left out of the ramp (they keep their
    colour, and do not weigh in on how the rest move). union: a cloth ramp's reference swatches ("dye_weights") are
    dyed too, for fabric that dyes with the ramp (a positioned cloth's "with")."""
    out = {}
    if target is None:
        return out
    for r in meta["ramps"]:
        if r["role"] == role:
            cols = [hex_rgb(c) for c in r["colors"]]
            counts = dict(zip(cols, r["counts"]))
            if role.startswith("cloth") and "positions" not in r:
                # Early r155 indexes kept weights on the body instead of the ramp.
                for shade, weight in meta.get("cloth_dye_weights", {}).items():
                    source = hex_rgb(shade)
                    if source in counts:
                        counts[source] = weight
            cols = [c for c in cols if not (skip and skip(c))]
            if cols:
                if role == "hair":
                    out.update(hair_recolour_map(cols, counts, target, meta.get("dye_even", False)))
                elif role.startswith("cloth") and r.get("dye_weights"):
                    # Retain the previous dye on fabric whose seam or shadow changed
                    # owners. Reference swatches influence the dye only on this ramp.
                    sample = {c: counts[c] for c in cols}
                    for shade, weight in r.get("dye_weights", {}).items():
                        c = hex_rgb(shade)
                        if not (skip and skip(c)):
                            sample[c] = weight
                    dyed = cloth_recolour_map(list(sample), sample, target)
                    out.update((c, dyed[c]) for c in (sample if union else cols))
                elif role.startswith("cloth"):
                    out.update(cloth_recolour_map(cols, counts, target))
                elif role == "hat":
                    out.update(rim_keep_map(recolour_map(cols, counts, target, cloth=True), cols, counts, target))
                else:
                    out.update(recolour_map(cols, counts, target))
    return out


def rim_keep_map(out, ramp, counts, target):
    """A cloth's or hat's recolour map (out), its dark shades held as dark against the dyed ramp as the sheet draws
    them against its own. Dyed lighter than the ramp, every shade moves up by the same step, so the shades darker than
    the mean are lifted by far more than their own lightness: a purple robe dyed red turned its near-black contour and
    fold lines a mid red, and a black witch's hat dyed tan kept only three close beige steps and no outline at all, a
    soft blob against the ground. Each shade darker than the mean keeps its lightness's ratio to the mean, as a hair's
    does (RIM_KEEP): it is dyed no lighter than the dye's lightness times that ratio. A near-black's lightness is noise:
    it is only kept no lighter than the dyed shade above it."""
    if not DYE_RIM_KEEP or target is None:
        return out
    H, L, S = ramp_stats(ramp, counts)
    tl = hls(target)[1]
    if not tl > L > 0:
        return out
    out = dict(out)
    above = None
    for c in sorted((c for c in ramp if c in out and hls(c)[1] < L), key=lambda c: -hls(c)[1]):
        l = hls(c)[1]
        nh, nl, ns = hls(out[c])
        cap = tl * l / L if l >= NEAR_BLACK else above
        if cap is not None and nl > cap:
            out[c] = from_hls(nh, cap, ns)
            nl = hls(out[c])[1]
        if l >= NEAR_BLACK:
            above = nl
    return out


DYE_RIM_KEEP = True     # dyed lighter, a cloth's or hat's dark shades keep their lightness's ratio to the ramp's mean


def cloth_recolour_map(ramp, counts, target):
    """Keep the sole and upper leg distinct even when the selected dye is pure black or white."""
    mapped = rim_keep_map(recolour_map(ramp, counts, target, cloth=True), ramp, counts, target)
    _, lightness, _ = hls(target)
    if len(ramp) < 2 or 0.10 <= lightness <= 0.94:
        return mapped

    # At black, the darkest fabric swatch carries the selected colour. At white
    # the highlight carries it. Keep part of the artist's original brightness
    # intervals for the other swatches and blend smoothly into ordinary dyes.
    dark = lightness < 0.10
    strength = (0.10 - lightness) / 0.10 if dark else (lightness - 0.94) / 0.06
    brightness = {c: (0.2126*c[0] + 0.7152*c[1] + 0.0722*c[2]) / 255 for c in ramp}
    anchor = min(brightness.values()) if dark else max(brightness.values())
    for source, colour in mapped.items():
        hue, level, saturation = hls(colour)
        distance = abs(brightness[source] - anchor)
        # The gentle roll-off preserves steps even in a ramp spanning black to white.
        shade = 0.72 * distance / (1 + 0.8 * distance)
        endpoint = shade if dark else 1 - shade
        mapped[source] = from_hls(hue, level + strength * (endpoint - level), saturation)
    return mapped


def hair_recolour_map(ramp, counts, target, even=False):
    """recolour_map for a hair ramp, its highlights held to the colour they had: a shade lighter than the ramp's mean
    keeps its saturation's ratio to the ramp's (no more than its chroma ratio), but measured at its old lightness. Dyed
    dark, the mean lands where a lightness holds little colour and a highlight near the middle, where the same
    saturation holds far more: a soft tan highlight in dull brown hair dyed dark brown turned vivid orange, a pale rose
    one dyed navy pure blue. So a lighter shade is dyed no more saturated than keeps its chroma ratio to the mean at its
    new lightness, and never less saturated than the dye. even: a hair drawn in shades of two saturations or hues
    that its own colour shows as one hair (a grey mauve streaked in violet, a sage green shaded in teal and lit in
    yellow-green; overrides.json "hair_dye_even", the part's "dye_even"): each shade is dyed as the shade of the
    ramp's mean hue and saturation at its own lightness, so a dye gives one hair shaded by lightness. Kept as they
    are, the dull shades took a small share of the dye's colour and the vivid ones all of it: dyed ginger, the
    mauve hair came out tan with neon orange strokes."""
    if even:
        H, L, S = ramp_stats(ramp, counts)
        if S >= 0.08:
            proxy = {c: from_hls(H, hls(c)[1], S) if NEAR_BLACK <= hls(c)[1] <= 0.94 else c for c in ramp}
            weight = {}
            for c in ramp:
                weight[proxy[c]] = weight.get(proxy[c], 0) + counts.get(c, 1)
            dyed = hair_recolour_map(list(weight), weight, target)
            return {c: dyed[proxy[c]] for c in ramp}
    out = recolour_map(ramp, counts, target, hair=True)     # (its lit steps kept under a near-white dye)
    H, L, S = ramp_stats(ramp, counts)
    th, tl, ts = hls(target)
    if RIM_KEEP and tl > L > 0:
        # Dyed lighter than the ramp, every shade moves up by the same step, so the shades darker than the mean are
        # lifted by far more than their own lightness: the dark rim the sheet draws round the locks and under the
        # fringe (a dark brown at a fifth of the hair's lightness) came out a mid red under a red dye, hardly darker
        # than the locks, and the hairline faded into the forehead. Each shade darker than the mean keeps its
        # lightness's ratio to the mean: it is dyed no lighter than the dye's lightness times that ratio, as dark
        # against the dyed hair as the source draws it against its own. A near-black's lightness is noise: it is only
        # kept no lighter than the dyed shade above it.
        above = None
        for c in sorted((c for c in ramp if c in out and hls(c)[1] < L), key=lambda c: -hls(c)[1]):
            l = hls(c)[1]
            nh, nl, ns = hls(out[c])
            cap = tl * l / L if l >= NEAR_BLACK else above
            if cap is not None and nl > cap:
                out[c] = from_hls(nh, cap, ns)
                nl = hls(out[c])[1]
            if l >= NEAR_BLACK:
                above = nl
    if S < 0.08:
        return out
    room = lambda v: 1 - abs(2 * v - 1)
    for c in ramp:
        h, l, s = hls(c)
        if l <= L or not 0.10 <= l <= 0.94 or c not in out:
            continue
        nh, nl, ns = hls(out[c])
        chroma = s * room(l) / max(S * room(L), 1e-3)
        # (only ever lower: where the new lightness holds less colour than the dye's, the old cap stands)
        cap = ts * max(1.0, chroma * min(1.0, room(tl) / max(room(nl), 1e-3)))
        if ns > cap + 0.02:
            out[c] = from_hls(nh, nl, cap)
    # ...and the dark end the same way the other side round: dyed light, a dark ramp's shadows are lifted toward the
    # middle, where a lightness holds much colour, and a near-black rim a hair less saturated than the ramp's mean
    # (or a grey one) took the dye's whole saturation (or the grey shades' share) while the shadows beside it kept
    # their small share: a bright orange bar along the nape of dark brown hair dyed strawberry. Walking down from the
    # mean, each dark shade is dyed no more colourful than the pixel-weighted mean of the dyed dark shades above it,
    # times its own chroma's ratio to theirs in the sheet where it is drawn more colourful than they are.
    chroma_of = lambda col: (max(col) - min(col)) / 255
    above = []
    for c in sorted((c for c in ramp if c in out and hls(c)[1] < L), key=lambda c: -hls(c)[1]):
        if above:
            w = sum(k for _, _, k in above) or 1
            dyed = sum(d * k for d, _, k in above) / w
            own = sum(o * k for _, o, k in above) / w
            cap = dyed * max(1.0, chroma_of(c) / max(own, 1e-3))
            nh, nl, ns = hls(out[c])
            if ns * room(nl) > cap + 0.02 and room(nl) > 1e-3:
                out[c] = from_hls(nh, nl, min(ns, cap / room(nl)))
        above.append((chroma_of(out[c]), chroma_of(c), counts.get(c, 1)))
    # a coloured ramp whose near-blacks are a large share of it (a dark brown hair drawn with a thick black rim and
    # black-brown shadow over half of it): its mean sits among them, so they keep little of a step down from it, and as
    # near-blacks they take at most their own small saturation's ratio to the ramp's. Dyed, they came out a dull pale
    # band all round the hair (brownish red under a bright red, khaki under blonde) beside the vivid locks: two tones
    # of hair. They take the saturation the darkest of the other shades was dyed to, and step down from its dyed
    # lightness DEEP_STEP times their old step below it, so the rim reads as the hair's own dark shadow and edge.
    deep = [c for c in ramp if hls(c)[1] < NEAR_BLACK and c in out]
    rest = [c for c in ramp if hls(c)[1] >= NEAR_BLACK and c in out]
    tot = sum(counts.get(c, 1) for c in ramp) or 1
    if deep and rest and sum(counts.get(c, 1) for c in deep) >= DEEP_SHARE * tot:
        dark = min(rest, key=lambda c: hls(c)[1])
        _, rl, rs = hls(out[dark])
        for c in deep:
            nh, nl, ns = hls(out[c])
            out[c] = from_hls(nh, min(nl, max(0.04, rl - DEEP_STEP * (hls(dark)[1] - hls(c)[1]))), max(ns, rs))
    return out


NEAR_BLACK = 0.06   # a hair shade this dark is a near-black: its hue and saturation are noise (see recolour_map)
RIM_KEEP = True     # dyed lighter, a hair's dark shades keep their lightness's ratio to the ramp's mean (see above)
DEEP_SHARE = 0.3    # near-blacks holding this share of a coloured hair ramp's pixels are its rim and shadow, dyed full
DEEP_STEP = 2.5     # how much steeper than their old steps those near-blacks step down from the darkest other shade


OFF_HUE = 0.035     # how far off its ramp's hue a few pixels of a hair ramp are another colour (see off_hue_map)
OFF_SAT = 0.3       # how much more saturated than its ramp a few dark pixels of a hair ramp are another colour


def off_hue_map(meta, target):
    """Recolour map for the few pixels of another hue a hair ramp holds (an accessory's dark gold beside a strand tip, a
    dark red or green shadow in a brown or black lock): under 3% of the ramp's pixels, at least as saturated as the ramp,
    OFF_HUE or more off its hue, in a coloured ramp and no paler than a highlight; or near the ramp's hue but OFF_SAT
    or more above its saturation and no lighter than a mid shade (a vivid orange dot in a dull brown fringe, a rust-red
    shadow at a lock's edge). Moved as they are, they keep their saturation above the ramp's and their hue's lean, so a
    dye turns a gold dot in brown hair bright orange or pure blue, or an orange dot bright cyan, a spot far off the dyed
    shades beside it; each is dyed as a shade of the ramp's own hue and saturation at its lightness instead."""
    out = {}
    for r in meta["ramps"]:
        if r["role"] != "hair":
            continue
        cols = [hex_rgb(c) for c in r["colors"]]
        counts = dict(zip(cols, r["counts"]))
        tot = sum(counts.values()) or 1
        H, L, S = ramp_stats(cols, counts)
        if S < 0.12:
            continue
        main = sorted((hls(c)[1], c) for c in cols if counts[c] >= 0.03 * tot)
        even = meta.get("dye_even", False)
        dyed_ramp = hair_recolour_map(cols, counts, target, even)
        for c in cols:
            h, l, s = hls(c)
            # (or a few dark pixels far duller than the ramp: a grey-olive shadow in ginger hair, which dyed as it is
            # kept its dullness lifted to the dyed shadows' lightness, a washed-out grey patch among them)
            if counts[c] < 0.03 * tot and 0.06 <= l <= 0.75 and (s >= S and hue_dist(h, H) >= OFF_HUE or
                                                               s >= S + OFF_SAT and l <= 0.45 or
                                                               s <= S - OFF_SAT and l <= 0.45):
                p = from_hls(H, l, S)
                if p in counts:
                    out[c] = dyed_ramp[p]
                else:
                    out[c] = hair_recolour_map(cols + [p], {**counts, p: 0}, target, even)[p]
                # A rare red shadow in brown hair can turn hot pink on a muted dye.
                # Limit its chroma to that of the common dyed shades at the same source lightness.
                if main:
                    levels = [level for level, _ in main]
                    chromas = [(max(dyed_ramp[v]) - min(dyed_ramp[v])) / 255 for _, v in main]
                    cap = float(np.interp(l, levels, chromas))
                    hue, light, sat = hls(out[c])
                    room = 1 - abs(2 * light - 1)
                    if room * sat > cap:
                        out[c] = from_hls(hue, light, cap / room)
    return out


def hair_ramp_map(meta, target):
    """Recolour map for a hair dyed to target: its hair ramps, and the second outline's purple-grey where the hair
    keeps it in its accents (the shadow a lock casts where it meets the cheek or the neck, the inside of a tail). That
    shade is drawn as the hair's darkest, so it moves with the hair ramp as its darkest member (weighing nothing in how
    the rest move); left purple, it reads as stripes of another colour down a brown or blonde lock. On hair darker than
    it (black, dark brown, dark green) it would keep a step up from the ramp's mean and come out paler than the dyed
    hair, as pale specks beside the cheeks: so it, and the dark edge lines, move as no lighter than the ramp's shadow
    side (the pixel-weighted mean lightness of its shades darker than its mean), in their own hue and saturation. A
    hair ramp holding a few of those dots itself (under 5% of its pixels) has them moved the same way. A hair dyed even
    (overrides.json "hair_dye_even") dyes them even too, as shades of its mean hue: in their own hue a purple beside
    a green hair kept its lean off the green, an acid yellow-green under blonde."""
    out = ramp_map(meta, "hair", target)
    if target is None or not out:
        return out
    # the few pixels of another hue among the locks, as the dyed shade of their lightness (see off_hue_map)
    out.update(off_hue_map(meta, target))
    # and the hair's own dark edge lines in colours of its own (meta "dye_lines", from extract), the same way
    extra = [hex_rgb(c) for c in meta.get("dye_lines", [])]
    if any(r["role"] == "accent" and rgb_hex(OUTLINE2) in r["colors"] for r in meta["ramps"]):
        extra.append(OUTLINE2)
    cols, counts = [], {}
    for r in meta["ramps"]:
        if r["role"] == "hair":
            k2 = dict(zip(r["colors"], r["counts"])).get(rgb_hex(OUTLINE2), 0)
            if k2 and k2 < 0.05 * sum(r["counts"]) and OUTLINE2 not in extra:
                # a few dots of it in the hair ramp itself are its cheek shadows too
                extra.append(OUTLINE2)
            for c, k in zip(r["colors"], r["counts"]):
                if hex_rgb(c) != OUTLINE2 or OUTLINE2 not in extra:
                    cols.append(hex_rgb(c))
                    counts[hex_rgb(c)] = k
    extra = [c for c in extra if c not in counts]
    if extra:
        # each extra shade stands in as a shade of its own hue and saturation no lighter than the shadow side
        mean = sum(hls(c)[1] * counts[c] for c in cols) / max(1, sum(counts.values()))
        dark = [(hls(c)[1], counts[c]) for c in cols if hls(c)[1] < mean]
        side = sum(v * k for v, k in dark) / max(1, sum(k for _, k in dark)) if dark else mean
        proxy = {}
        for c in extra:
            h, v, s = hls(c)
            p = c if v <= side else from_hls(h, side, s)
            proxy[c] = p if p not in counts else c
        stand = list(dict.fromkeys(proxy.values()))
        # dyed even, the stand-ins are too (a purple cheek shadow kept its hue's lean off a green hair)
        m = hair_recolour_map(cols + stand, {**counts, **{c: 0 for c in stand}}, target, meta.get("dye_even", False))
        out.update({c: m[proxy[c]] for c in extra})
    return out


BROW_TOL = 0.08    # how near in lightness a common shade of the dyed hair must be to win over a rare one (face_hair_map)


def face_hair_map(face, hair, target):
    """Recolour map for a face's beard, stubble and brows (its ramps drawn in its own sheet's hair colours): they
    move as that sheet's hair ramp would onto the hair colour, or onto the colour of the hair worn, so a black
    moustache does not stay black under blonde hair. Nothing when the hair is the face's own and keeps its colour.
    Under another sheet's hair dyed, each then takes the dyed colour of the worn hair nearest it in lightness (nearest
    in colour among equals): the dye takes each sheet's ramp its own way (a grey ramp dyed blonde comes out vivid
    gold, a black one soft tans), and moved onto the dye alone the brow was a bright dot beside the hair worn. A
    rare dyed colour (less than half an even share of the ramp's pixels) goes only where no common one lies within
    BROW_TOL in lightness: a highlight a few pixels wide that the dye takes its own way is not the hair's colour (a
    green ramp dyed chestnut turned its rare yellow-green crimson, and the brows took it beside brown locks), but a
    dark outline that is the hair's only shade as dark as a black brow is."""
    ref = face.get("hair_ref")
    fh = [hex_rgb(c) for r in face["ramps"] if r["role"] == "hair" for c in r["colors"]]
    if not ref or not fh:
        return {}
    dyed_by = None
    if target is not None and hair and hair["source"] != face["source"]:
        dyed_by = hair_ramp_map(hair, target)
    if target is None:
        hr = [(hex_rgb(c), n) for r in (hair or {}).get("ramps", []) if r["role"] == "hair"
              for c, n in zip(r["colors"], r["counts"])]
        if not hr or hair["source"] == face["source"]:
            return {}
        target = from_hls(*ramp_stats([c for c, _ in hr], dict(hr)))
    cols = [hex_rgb(c) for c in ref["colors"]]
    counts = dict(zip(cols, ref["counts"]))
    m = hair_recolour_map(cols + [c for c in fh if c not in counts], counts, target)
    # A beard colour lighter than every shade of the hair it is drawn after is not a highlight of that hair but a
    # stubble shadow, thin dark hair over the skin (a grey-tan jaw under black hair): it kept its step up from the
    # ramp's mean, far above the dyed hair's own shades, and came out a bright mint or near-white mask on the jaw.
    # It is dyed no lighter than the ramp's lightest shade, in its own dyed hue and saturation.
    top = max(cols, key=lambda c: hls(c)[1])
    for c in fh:
        if hls(c)[1] > hls(top)[1] and hls(m[c])[1] > hls(m[top])[1]:
            nh, _, ns = hls(m[c])
            m[c] = from_hls(nh, hls(m[top])[1], ns)
    if dyed_by is not None:
        share = {}
        for r in hair["ramps"]:
            if r["role"] == "hair":
                for c, n in zip(map(hex_rgb, r["colors"]), r["counts"]):
                    share[dyed_by.get(c, c)] = share.get(dyed_by.get(c, c), 0) + n
        drawn = sorted(share)
        if drawn:
            common = [d for d in drawn if 2 * len(share) * share[d] >= sum(share.values())]
            out = {}
            for c in fh:
                pool = [d for d in common if abs(hls(d)[1] - hls(m[c])[1]) <= BROW_TOL] or drawn
                out[c] = min(pool, key=lambda d: (round(abs(hls(d)[1] - hls(m[c])[1]), 3),
                                                  sum((a - b) ** 2 for a, b in zip(d, m[c]))))
            return out
    return {c: m[c] for c in fh}


def eye_white(c):
    """The whites of the eyes and their glint: pale and nearly grey, they often share the iris's ramp, and stay
    white whatever colour the eyes take."""
    h, l, s = hls(c)
    return l >= 0.78 and s < 0.3


def tint_meta(meta, tint):
    """A part's index entry with its ramps in the colours a sheet merged into it draws it in (tint: {the part's
    colour: the sheet's}); the entry itself without one."""
    if not meta or not tint:
        return meta
    ramps = []
    for r in meta["ramps"]:
        cols, counts = [], {}
        for c, n in zip(r["colors"], r["counts"]):
            t = rgb_hex(tint.get(hex_rgb(c), hex_rgb(c)))
            if t not in counts:
                cols.append(t)
                counts[t] = 0
            counts[t] += n
        ramps.append({**r, "colors": cols, "counts": [counts[c] for c in cols]})
    return {**meta, "ramps": ramps}


def apply_map(rgba, cmap):
    if not cmap:
        return rgba
    out = rgba.copy()
    flat = out.reshape(-1, 4)
    keys = flat[:, 0].astype(np.int64) << 16 | flat[:, 1].astype(np.int64) << 8 | flat[:, 2]
    for src, dst in cmap.items():
        k = src[0] << 16 | src[1] << 8 | src[2]
        m = (keys == k) & (flat[:, 3] > 0)
        flat[m, :3] = dst
    return out


# --------------------------------------------------------------------------
# composing
# --------------------------------------------------------------------------

def _paste(canvas, layer, oy, ox, allow=None):
    """Paint a padded part frame onto a 32x48 frame, its pixel (py, px) landing on (py + oy, px + ox).
    Returns the mask of frame pixels painted."""
    H, W = layer.shape[:2]
    ys, xs = np.nonzero(layer[..., 3] > 0)
    if allow is not None:
        keep = allow[ys, xs] > 0
        ys, xs = ys[keep], xs[keep]
    ty, tx = ys + oy, xs + ox
    ok = (ty >= 0) & (ty < FH) & (tx >= 0) & (tx < FW)
    canvas[ty[ok], tx[ok]] = layer[ys[ok], xs[ok]]
    painted = np.zeros((FH, FW), bool)
    painted[ty[ok], tx[ok]] = True
    return painted


def _shift_mask(mask, oy, ox, shape=(FH, FW)):
    out = np.zeros(shape, bool)
    ys, xs = np.nonzero(mask)
    ty, tx = ys + oy, xs + ox
    ok = (ty >= 0) & (ty < shape[0]) & (tx >= 0) & (tx < shape[1])
    out[ty[ok], tx[ok]] = True
    return out


def _open_mask(points, oy, ox):
    """The frame pixels of a hat's "open" head-space pixels (see compose) in one walk frame, the hat's (y, x) landing on
    (y + oy, x + ox)."""
    m = np.zeros((FH, FW), bool)
    for y, x in points:
        if 0 <= y + oy < FH and 0 <= x + ox < FW:
            m[y + oy, x + ox] = True
    return m


def _fill_from_row(canvas, holes):
    """Fill hole pixels with the nearest opaque body pixel on the same row (then the row above)."""
    ys, xs = np.nonzero(holes & (canvas[..., 3] == 0))
    for y, x in zip(ys, xs):
        for d in range(1, FW):
            got = None
            for nx in (x - d, x + d):
                if 0 <= nx < FW and canvas[y, nx, 3] and not holes[y, nx]:
                    got = canvas[y, nx]
                    break
            if got is not None:
                canvas[y, x] = got
                break


def _enclosed(op):
    """Transparent pixels the sprite encloses: not reachable from the frame's edge through transparent pixels."""
    free = ~op
    reach = np.zeros_like(free)
    reach[0], reach[-1], reach[:, 0], reach[:, -1] = free[0], free[-1], free[:, 0], free[:, -1]
    while True:
        g = reach.copy()
        g[1:] |= reach[:-1]
        g[:-1] |= reach[1:]
        g[:, 1:] |= reach[:, :-1]
        g[:, :-1] |= reach[:, 1:]
        g &= free
        if (g == reach).all():
            return free & ~reach
        reach = g


def _gap_candidates(canvas, ay, body_op):
    """Transparent pixels the sprite encloses around the head that the body alone does not enclose."""
    gaps = _enclosed(canvas[..., 3] > 0)
    gaps[ay + CHIN + 9:] = False
    gaps &= ~_enclosed(body_op)
    return gaps


def _sheet_nooks(canvas, who, under, ay, ax, r):
    """The nooks of background behind the worn head's neck, seen from the side, that the hair's own sheet covered:
    shut in by the sprite and by the pixels its own sheet showed the background at (the under image's alpha 128), not
    by the sprite alone. A head whose own sheet's hair hid the back of its neck has a narrower neck than the one
    another sheet's hair was cut round, and leaves a notch of the air between the nape and a lock hanging behind it,
    open only past the lock's end, where the hair's own sheet drew its neck. A nook of NOOK_PX pixels or fewer, from
    the head's anchor row down to the rows the under image knows and NOOK_BACK columns or more behind the anchor,
    touching the head (or the face) and the hair, at least half of it the skin the hair's own sheet showed there
    (alpha 255), is a gap to close like the gaps the sprite shuts in (see vote_gaps in compose): the walk frames vote
    on it with them, and it is filled from the under image. Not in front of the face: there the hair's own sheet's
    skin is its nose and cheek, and a fringe over another face's profile would grow it a nose. under: the hair's
    under image on this frame; r: the facing."""
    out = np.zeros(canvas.shape[:2], bool)
    if under is None or r not in (LEFT, RIGHT):
        return out
    op = canvas[..., 3] > 0
    nook = _enclosed(op | (under[..., 3] == 128)) & ~_enclosed(op)
    nook[ay + CHIN + 9:] = False
    nook[:ay] = False
    if r == LEFT:
        nook[:, :ax + NOOK_BACK] = False
    else:
        nook[:, max(0, ax - NOOK_BACK + 1):] = False
    if not nook.any():
        return out
    head = _grow4(np.isin(who, (LAYERS["head"], LAYERS["face"])))
    hair = _grow4(who == LAYERS["hair"])
    for ys, xs in _components(nook):
        if (len(ys) <= NOOK_PX and head[ys, xs].any() and hair[ys, xs].any()
                and 2 * int((under[ys, xs, 3] == 255).sum()) >= len(ys)):
            out[ys, xs] = True
    return out


def _steady_gaps(cands, opaque, shifts):
    """Make the gap fill the same in every walk frame of a facing, lined up on the head. A gap the walk opens and
    closes (the slot between the hair and the collar, enclosed only while the body stands tall; a lock of hair
    meeting the shoulder only when it rises) would otherwise be filled in some frames and see-through in others,
    and blink as the character walks. A pixel enclosed in at least as many frames as show background there is
    filled in every frame where it is empty; otherwise in none. cands: {c: mask of pixels to close};
    opaque: {c: mask of drawn pixels}; shifts: {c: (oy, ox)}."""
    if len(cands) < 2:
        return cands
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    n_gap = np.zeros(shape, int)
    n_open = np.zeros(shape, int)
    empty = {}
    for c, m in cands.items():
        oy, ox = shifts[c]
        inside = _shift_mask(np.ones_like(m), -oy + _PADY, -ox + _PADX, shape)
        gap = _shift_mask(m, -oy + _PADY, -ox + _PADX, shape)
        empty[c] = inside & ~_shift_mask(opaque[c], -oy + _PADY, -ox + _PADX, shape)
        n_gap += gap
        n_open += empty[c] & ~gap
    fill = (n_gap > 0) & (n_gap >= n_open)
    out = {}
    for c, m in cands.items():
        oy, ox = shifts[c]
        out[c] = _shift_mask(fill & empty[c], oy - _PADY, ox - _PADX)
        # ...but not where it would touch nothing drawn in this frame: a step's shoulder a pixel narrower than the
        # standing frame's leaves the gap the standing frames close out in the air, and filled it floats there
        near = _grow8(opaque[c])
        for ys, xs in _components(out[c], diag=True):
            if not near[ys, xs].any():
                out[c][ys, xs] = False
    return out


def _grow8(m):
    """A mask grown by one pixel all round (8 directions)."""
    p = np.pad(m, 1)
    g = np.zeros_like(m)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            g |= p[1 + dy:1 + dy + m.shape[0], 1 + dx:1 + dx + m.shape[1]]
    return g


def _grow4(m):
    """A mask grown by one pixel up, down, left and right (4 directions): what shares an edge with it."""
    p = np.pad(m, 1)
    return (m | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:])


STANDOFF_ROWS = 3       # the rows a seated ornament may run beside the scalp a pixel off it (_seat_floating_ornaments)


def _stands_off(ys, xs, solid, scalp, ax):
    """The rows in which a piece's inner side, toward the head's middle column ax, has one empty pixel and then the
    scalp beyond it: a slit of air between the piece and the scalp."""
    toward = 1 if xs.mean() < ax else -1
    rows = 0
    for y in np.unique(ys):
        x = xs[ys == y].max() if toward > 0 else xs[ys == y].min()
        if 0 <= x + 2 * toward < scalp.shape[1] and not solid[y, x + toward] and scalp[y, x + 2 * toward]:
            rows += 1
    return rows


_PADY, _PADX = FH, FW


def _steady_slots(staged, before, brim=False, side=False, front=False):
    """Make the slot closing (see _close_slots) the same in every walk frame of a facing, lined up on the head, the
    way _steady_gaps does the gap fill. Each frame closes a slot by its own measure, and a step frame's body a row
    lower or its locks swung aside leave the slot one row too tall there: closed while standing, open while stepping,
    the hair's ends would blink as the character walks. A pixel is wanted closed where more frames close it than
    leave it open, or as many and the first standing frame closes it; then each frame closes the slots (up to a row taller than _close_slots allows) that are at
    least half wanted, and the short ones it closed itself, and opens the rest again: a whole slot, never a part of
    one, which would float beside the collar of a frame whose body is not under the hair there. What else is wanted
    closed is closed where it touches such a slot, the hair or the head. staged: {c: (canvas, who, lay, ay, ax, oy,
    ox, under, ...)} as in compose; before: {c: (canvas, who before the slots were closed, closed mask)}; brim: a
    frame closed a slot under the hat's brim (see _close_hidden_slots), so the hat is one more thing what is wanted
    closed may join; side: a side view, where a stalk down the body's edge (see _stalk) opens again where no frame
    draws the hair there or keeps a slot closed by it. Seen from the front or behind, a step's stalk down the body's
    outer edge (the background on the side away from the head's centre column) opens again the same way, unless
    another frame keeps a slot closed lined up with the lock's end or the stalk, or a column beside them: a lock a step swings a column past a
    narrower body's shoulder would run its outline down the outside of the body in that step alone."""
    if len(before) < 2:
        return
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    gone = {c: np.zeros((FH, FW), bool) for c in before}
    if True:
        # a stalk a frame closed down the body's outer edge (see _stalk; from the front or behind, a step's only, on
        # the side away from the head's centre column) opens again, a whole slot at a time, where
        # no walk frame draws the hair or keeps a slot closed at the spot, lined up on the head, or in a column
        # beside it: open in every frame then, the hair ends on the body's edge. Where another draws the hair there
        # (a step's hair's end a row lower, a pixel's notch beside the shoulder) or keeps a slot closed by it, it
        # stays, or the hair's end would blink
        hair_at, stalks = np.zeros(shape, bool), {}
        for c, (cv0, who0, slot) in before.items():
            ay, ax, oy, ox, under = staged[c][3], staged[c][4], staged[c][5], staged[c][6], staged[c][7]
            op, body = cv0[..., 3] > 0, np.isin(who0, (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"]))
            st = np.zeros((FH, FW), bool)
            for x, y, y1 in _slot_runs(cv0, who0, ay, {LAYERS["hair"]: SLOT} if side or c not in (0, 2) else {}):
                out = None if side else (-1 if x < ax else 1)
                if slot[y + 1:y1, x].all() and _stalk(op, body, who0, under, x, y, y1, shut=slot, out=out):
                    st[y + 1:y1, x] = True
                    stalks.setdefault(c, []).append((x, y, y1))
            hair_at |= _shift_mask(who0 == LAYERS["hair"], -oy + _PADY, -ox + _PADX, shape)
        for c, runs in stalks.items():
            free = _shift_mask(~hair_at, staged[c][5] - _PADY, staged[c][6] - _PADX)
            for x, y, y1 in runs:
                if free[y + 1:y1, x].all():
                    gone[c][y + 1:y1, x] = True
        back = bool(stalks)
        while back:
            # (a stalk that stays closed in one frame keeps the one lined up with it, or a column beside it, in
            # the others closed too; a slot beside its top pixel only is the notch between the jaw and the shoulder
            # at the hair's end, and does not)
            kept, kept_by = np.zeros(shape, bool), {}
            for c, (cv0, who0, slot) in before.items():
                kept_by[c] = _shift_mask(slot & ~gone[c], -staged[c][5] + _PADY, -staged[c][6] + _PADX, shape)
                kept |= kept_by[c]
            near = np.zeros(shape, bool)
            near[:, 1:] |= kept[:, :-1]
            near[:, :-1] |= kept[:, 1:]
            back = False
            for c, runs in stalks.items():
                k = _shift_mask(kept, staged[c][5] - _PADY, staged[c][6] - _PADX)
                kn = _shift_mask(near, staged[c][5] - _PADY, staged[c][6] - _PADX)
                # (nor does a stalk open where it would be a hole, drawn or closed beside it on both sides)
                solid = (before[c][0][..., 3] > 0) | before[c][2] & ~gone[c]
                if not side:
                    # (from the front or behind, also where another frame keeps a slot closed lined up with the
                    # lock's end itself, or beside the lock's end or the stalk's top: its lock meets the shoulder
                    # there, and a step whose shoulder is a row lower, or whose lock is a column in, keeps its slot
                    # under the same lock's end closed too)
                    other = np.zeros(shape, bool)
                    for oc, m in kept_by.items():
                        if oc != c:
                            other |= m
                    beside = other.copy()
                    beside[:, 1:] |= other[:, :-1]
                    beside[:, :-1] |= other[:, 1:]
                    ko = _shift_mask(beside, staged[c][5] - _PADY, staged[c][6] - _PADX)
                for x, y, y1 in runs:
                    if gone[c][y + 1, x] and (k[y + 1:y1, x].any() or kn[y + 2:y1, x].any()
                                              or not side and ko[y:y + 2, x].any()
                                              or (solid[y + 1:y1, x - 1] & solid[y + 1:y1, x + 1]).all()):
                        gone[c][y + 1:y1, x] = False
                        back = True
    n_fill = np.zeros(shape, int)
    n_open = np.zeros(shape, int)
    colour = np.zeros(shape + (4,), np.uint8)
    have = np.zeros(shape, bool)
    for c, (cv0, who0, slot) in before.items():
        canvas, oy, ox = staged[c][0], staged[c][5], staged[c][6]
        dy, dx = -oy + _PADY, -ox + _PADX
        slot = slot & ~gone[c]
        s = _shift_mask(slot, dy, dx, shape)
        n_fill += s
        n_open += _shift_mask(cv0[..., 3] == 0, dy, dx, shape) & ~s
        ys, xs = np.nonzero(slot)
        new = ~have[ys + dy, xs + dx]
        colour[ys[new] + dy, xs[new] + dx] = canvas[ys[new], xs[new]]
        have[ys + dy, xs + dx] = True
    # a tie (two frames close it, two leave it open: the lower end of a slot a step's body a row lower makes taller)
    # goes the way the first standing frame has it, or the sideburn's end would grow down to the collar while
    # stepping and pull back up while standing
    c0 = min(before)
    s0 = _shift_mask(before[c0][2] & ~gone[c0], -staged[c0][5] + _PADY, -staged[c0][6] + _PADX, shape)
    want = (n_fill > 0) & ((n_fill > n_open) | (n_fill == n_open) & s0)
    reach = {LAYERS["hair"]: SLOT + 1, LAYERS["head"]: 2}
    jaw_ends = {}
    # (seen from the side, lined up on the head) the background every standing frame leaves open, not closing it: a
    # slot under the head a step alone closes there (its collar a row nearer the chin) is the background the standing
    # frames show below the chin, and closed, the chin would grow a pixel down in that step alone
    stand_bg = None
    stand = [c for c in before if c in (0, 2)]
    if (side or front) and stand and len(stand) < len(before):
        stand_bg = np.ones(shape, bool)
        for sc in stand:
            cv0s, who0s, slots = before[sc]
            stand_bg &= _shift_mask((cv0s[..., 3] == 0) & ~(slots & ~gone[sc]), -staged[sc][5] + _PADY,
                                    -staged[sc][6] + _PADX, shape)
    for c, (cv0, who0, slot) in before.items():
        canvas, who, ay, oy, ox, under = staged[c][0], staged[c][1], staged[c][3], staged[c][5], staged[c][6], staged[c][7]
        dy, dx = -oy + _PADY, -ox + _PADX
        w = _shift_mask(want, oy - _PADY, ox - _PADX)
        sb = _shift_mask(stand_bg, oy - _PADY, ox - _PADX) if stand_bg is not None and c not in stand else None
        solid = (cv0[..., 3] > 0) | slot & ~gone[c]
        cv = cv0.copy()
        filled = np.zeros((FH, FW), bool)
        for x, y, y1 in _slot_runs(cv0, who0, ay, reach):
            if gone[c][y + 1:y1, x].any():
                continue
            # a slot of a row or two this frame closed itself stays closed: a pinhole between the hair and the
            # collar is never meant, and its closing only moves the hair's end by a pixel. Not a step's slot under
            # the head where every standing frame shows the background (see stand_bg) and that is open to the side
            mine = y1 - y - 1 <= 2 and slot[y + 1:y1, x].all()
            if (mine and side and sb is not None and who0[y, x] == LAYERS["head"] and sb[y + 1:y1, x].all()
                    and 0 < x < FW - 1 and not (solid[y + 1:y1, x - 1] & solid[y + 1:y1, x + 1]).all()):
                mine = False
            # A short swinging strand can close a two-pixel slot beside the cheek in just one step.
            # Skin from the strand's source would extend the jaw into the background below that strand.
            # So can a step whose collar rises a row nearer the end of a lock both standing frames draw (the head a row
            # lower): closed, the lock would grow two pixels down the jaw in that step alone
            if (front and len(stand) == 2 and sb is not None and y1 - y == 3 and ay <= y < ay + CHIN
                    and who0[y, x] == LAYERS["hair"] and sb[y + 1:y1, x].all() and 0 < x < FW - 1
                    and np.any(who0[y + 1:y1, x - 1:x + 2] == LAYERS["head"])
                    and (not sb[y, x] or under is not None and np.any(under[y + 1:y1, x, 3] == 255))
                    and not (solid[y + 1:y1, x - 1] & solid[y + 1:y1, x + 1]).all()):
                continue
            if (w[y + 1:y1, x].mean() >= 0.5 or mine) and _close_run(cv, who0, under, x, y, y1):
                filled[y + 1:y1, x] = True
                if who0[y, x] == LAYERS["head"]:
                    jaw_ends.setdefault(c, []).append((y, y1 - 1, x))
        # the rest of what is wanted closed, with a closing frame's colour, where it joins a slot closed here, the
        # hair, the head or (brim) the hat (the corners of a band across the nape, a lock's end beside the shoulder
        # where a step's shorter locks leave no hair above it, a band under a brim that hid the hair); not a speck in
        # the air beside the collar, nor a single pixel that hangs from the hair's end with nothing drawn to its left, to
        # its right or under it (a pixel the standing frames close between a lock's end and the collar, lined up under
        # the lock's end in a step whose body, a row lower, leaves nothing beside it)
        add = w & (cv[..., 3] == 0) & ~gone[c]
        if add.any():
            drawn = cv[..., 3] > 0
            rests = np.zeros((FH, FW), bool)
            rests[:-1] |= drawn[1:]
            rests[:, 1:] |= drawn[:, :-1]
            rests[:, :-1] |= drawn[:, 1:]
            on = filled | np.isin(who0, (LAYERS["hair"], LAYERS["head"]) + ((LAYERS["hat"],) if brim else ()))
            near = on.copy()
            near[1:] |= on[:-1]
            near[:-1] |= on[1:]
            near[:, 1:] |= on[:, :-1]
            near[:, :-1] |= on[:, 1:]
            for ys, xs in _components(add):
                if near[ys, xs].any() and (len(ys) > 1 or rests[ys, xs].any()):
                    cv[ys, xs] = colour[ys + dy, xs + dx]
                    filled[ys, xs] = True
        canvas[...] = cv
        who[...] = who0
        who[filled] = LAYERS["gap"]
    # the head's lower edge each frame moved down from and to the same spots, lined up on the head, is drawn in one
    # colour, the first frame's to move it there (the standing frames first): a head sheet whose walk frames draw its
    # jaw's corner in the outline in one and a skin shade in another would flicker there as the character walks
    edge = {}
    for c in sorted(jaw_ends, key=lambda c: (c not in (0, 2), c)):
        canvas, oy, ox = staged[c][0], staged[c][5], staged[c][6]
        for y, yb, x in jaw_ends[c]:
            k = (y - oy, yb - oy, x - ox)
            if k in edge:
                canvas[yb, x] = edge[k]
            else:
                edge[k] = canvas[yb, x].copy()


SEE_MIN = 6        # the fewest pixels of a see-through gap left open (see _gap_targets)
POCKET_MIN = 10    # the fewest pixels of a pocket beside the back left open (see _gap_targets)...
POCKET_W = 3       # ...and how wide it must be on one of its rows
NOOK_PX = 8        # the most pixels of a nook between the head and the hair closed as a gap (see _sheet_nooks)
NOOK_BACK = 4      # ...which lies this many columns or more behind the head's anchor, seen from the side


def _gap_targets(gaps, under, hat_op, who):
    """Which of the candidate gaps to close: a gap the hair's own sheet showed background through (between a
    long tail and the back) stays open, unless the hat closes it. But a pocket of a few pixels (a slit between the
    side of the hair and a higher shoulder, seen from behind under a hat) is not meant to be seen through: there the
    hair's own sheet showed the open background beside it, which another body closed off. A loop of the hair itself
    (a curl, seen through in its own sheet) stays open whatever its size. So does a pocket of POCKET_MIN pixels or
    more, POCKET_W across on some row, that does not touch the head at all, boxed in only by the hair and the body (a
    long tail or a pigtail hanging beside a back narrower than its own sheet's), where the hair's own sheet drew
    nothing under the hair: it lies beside the back, not round the head, and filled it would be a slab of one colour
    guessed from its edge. A narrower slit there is closed: left open it would show as a seam of background down the
    back. who: the layer of each pixel."""
    gaps = gaps.copy()
    if not gaps.any():
        return gaps
    hat_near = hat_op.copy()
    hat_near[1:] |= hat_op[:-1]
    hat_near[:-1] |= hat_op[1:]
    hat_near[:, 1:] |= hat_op[:, :-1]
    hat_near[:, :-1] |= hat_op[:, 1:]
    head = np.isin(who, (LAYERS["head"], LAYERS["face"]))
    for ys, xs in _components(gaps):
        piece = np.zeros_like(gaps)
        piece[ys, xs] = True
        known = under is not None and (under[ys, xs, 3] == 255).mean() >= 0.5
        wide = np.bincount(ys - ys.min()).max() >= POCKET_W
        beside_head = head[_grow8(piece) & ~piece].any()
        if len(ys) >= POCKET_MIN and wide and not known and not hat_near[ys, xs].any() and not beside_head:
            gaps[ys, xs] = False
    if under is None or not gaps.any():
        return gaps
    see_through = under[..., 3] == 128
    loops = _enclosed(np.isin(who, (LAYERS["hair"], LAYERS["hat"])))
    for ys, xs in _components(gaps):
        if not hat_near[ys, xs].any() and see_through[ys, xs].mean() >= 0.5 \
                and (len(ys) >= SEE_MIN or loops[ys, xs].any()):
            gaps[ys, xs] = False
    return gaps


def _fill_gaps(canvas, under, gaps):
    """Close the gaps a combination leaves inside the sprite around the head (between the hair and a head or
    collar of another shape, or under a hat's brim): with the skin that lay there under the hair in the hair's
    own sheet, else with the nearest pixel on the row or column. gaps: the pixels to close (see _gap_candidates,
    _gap_targets and _steady_gaps). Returns the mask of filled pixels."""
    gaps = gaps.copy()
    filled = np.zeros_like(gaps)
    if not gaps.any():
        return filled
    if under is not None:
        known = gaps & (under[..., 3] == 255)
        canvas[known] = under[known]
        filled |= known
        gaps &= ~known
    ys, xs = np.nonzero(gaps)
    for y, x in zip(ys, xs):
        for d in range(1, max(FH, FW)):
            got = None
            for ny, nx in ((y, x - d), (y, x + d), (y - d, x), (y + d, x)):
                if 0 <= ny < FH and 0 <= nx < FW and canvas[ny, nx, 3] and not gaps[ny, nx]:
                    got = canvas[ny, nx]
                    break
            if got is not None:
                canvas[y, x] = got
                filled[y, x] = True
                break
    return filled


def _head_tips(staged):
    """A tip of the head or the face (an elf's ear) that the hat hides in every other walk frame of the facing, lined
    up on the head, and a walk frame's hat edge alone leaves showing (a veil a pixel narrower in a step, as its own
    sheet draws it there, with the background beside it) goes in that frame: a piece of PINHOLE_PX pixels or fewer of
    the head and face layers, touching no other pixel of them (the ear's root lies under the hat), beside the hat and
    the background, with no body under it. Left, a speck of skin would blink beside the hat's edge as the character
    walks, on one side in one step and on the other in the other. staged: {c: (canvas, who, lay, ay, ax, oy, ox,
    under, body_op, ...)} as in compose."""
    for c, st in staged.items():
        canvas, who, oy, ox, body_op = st[0], st[1], st[5], st[6], st[8]
        skin = np.isin(who, (LAYERS["head"], LAYERS["face"]))
        if len(staged) < 2 or not skin.any():
            continue
        air = canvas[..., 3] == 0
        for ys, xs in _components(skin, diag=True):
            if len(ys) > PINHOLE_PX or body_op[ys, xs].any():
                continue
            piece = np.zeros((FH, FW), bool)
            piece[ys, xs] = True
            ring = _grow8(piece) & ~piece
            if not (who[ring] == LAYERS["hat"]).any() or not (_grow4(piece) & air).any():
                continue
            hidden = True
            for k, o in staged.items():
                if k == c:
                    continue
                ty, tx = ys - oy + o[5], xs - ox + o[6]
                if ((ty < 0) | (ty >= FH) | (tx < 0) | (tx >= FW)).any() or (o[1][ty, tx] != LAYERS["hat"]).any():
                    hidden = False
                    break
            if hidden:
                canvas[ys, xs], who[ys, xs] = 0, 0


def _lone_locks(staged, pres, r=None, cx=None):
    """Clear a small piece of hair a step alone draws out in the air: a piece of the step's sprite (8 directions) of
    STEP_PX pixels or fewer, off the frame's edges, all of it the hair or the gap fill and some of it the hair, with no
    hair a standing frame draws within LOCK_NEAR pixels of it, lined up on the head (a lock a step swings onto its own
    sheet's shoulder, left beside a narrower body touching nothing). What the hair was drawn over shows again.
    The other step's hair that keeps such a piece's lock goes with it, so the two steps agree (the step-lock rule: a
    step does not lose a lock the other step keeps): seen from the front or behind the two steps are mirror images,
    the walk swinging a lock out to one side in one step and to the other in the other (a braid's tip on the
    shoulder in the step 3, in the air in the step 1; a headband's tail against a helmet in one step, cut off from it
    in the other). A piece of the other step's hair or gap fill, some of it the hair, with no hair a standing frame
    draws within LOCK_NEAR pixels of it, of LONE_PAIR_PX pixels or fewer, off the frame's edges, goes where its hair
    lies within a pixel of at least half of the cleared piece's spots, flipped about the head's centre column cx in
    front and behind, or as they are, lined up on the head. The lock is then drawn in neither step, as the standing
    frames draw it.
    staged: {c: (canvas, who, lay, ay, ax, oy, ox, ...)} as in compose; pres: {c: (canvas, who, cover) before the
    hair and the hat were drawn}; r: the facing."""
    stands = [c for c in staged if c in (0, 2)]
    if not stands:
        return
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    held = np.zeros(shape, bool)
    for c in stands:
        who, oy, ox = staged[c][1], staged[c][5], staged[c][6]
        held |= _shift_mask(who == LAYERS["hair"], -oy + _PADY, -ox + _PADX, shape)
    for _ in range(LOCK_NEAR):
        held = _grow8(held)
    gone = []   # (step, the hair spots of a piece cleared there, lined up on the head)
    for c, st in staged.items():
        if c in stands:
            continue
        canvas, who, oy, ox = st[0], st[1], st[5], st[6]
        for ys, xs in _components(canvas[..., 3] > 0, diag=True):
            if (len(ys) > STEP_PX or ys.min() == 0 or xs.min() == 0 or ys.max() == FH - 1 or xs.max() == FW - 1
                    or not np.isin(who[ys, xs], (LAYERS["hair"], LAYERS["gap"])).all()
                    or not (who[ys, xs] == LAYERS["hair"]).any()
                    or held[ys - oy + _PADY, xs - ox + _PADX].any()):
                continue
            hs = who[ys, xs] == LAYERS["hair"]
            gone.append((c, set(zip((ys[hs] - oy).tolist(), (xs[hs] - ox).tolist()))))
            canvas[ys, xs], who[ys, xs] = pres[c][0][ys, xs], pres[c][1][ys, xs]
    if r is None or not gone:
        return
    for c, st in staged.items():
        if c in stands:
            continue
        canvas, who, oy, ox = st[0], st[1], st[5], st[6]
        looks = []
        for c2, spots in gone:
            if c2 != c:
                looks.append((spots, len(spots)))
                if r not in (LEFT, RIGHT):
                    looks.append(({(y, 2 * cx - x) for y, x in spots}, len(spots)))
        if not looks:
            continue
        fy, fx = np.nonzero(np.isin(who, (LAYERS["hair"], LAYERS["gap"])))
        free = ~held[fy - oy + _PADY, fx - ox + _PADX]
        loose = np.zeros((FH, FW), bool)
        loose[fy[free], fx[free]] = True
        for ys, xs in _components(loose, diag=True):
            hs = who[ys, xs] == LAYERS["hair"]
            if (len(ys) > LONE_PAIR_PX or not hs.any() or ys.min() == 0 or xs.min() == 0 or ys.max() == FH - 1
                    or xs.max() == FW - 1):
                continue
            near = {(y + dy, x + dx) for y, x in zip((ys[hs] - oy).tolist(), (xs[hs] - ox).tolist())
                    for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
            if any(2 * len(spots & near) >= n for spots, n in looks):
                canvas[ys, xs], who[ys, xs] = pres[c][0][ys, xs], pres[c][1][ys, xs]


def _steady_fills(staged, done, near):
    """Give a gap filled from the nearest pixel (see _fill_gaps) one colour in every walk frame of a facing, lined up
    on the head, the way _steady_gaps gives it one mask. The nearest pixel changes from frame to frame (a step's lock
    swung aside, its shoulder a row lower), and the same gap pixel would be the hair's outline while standing and the
    skin or the cloth while stepping, and blink as the character walks; a gap one standing frame has where the other
    draws the pixel itself would show the two standing frames different. A standing frame's fill and a step's
    nearest-colour fill take the colour a standing frame draws there itself (a part or a slot closing; the first
    standing frame first), else a nearest-colour fill takes the colour the first frame that fills it gave it (the
    standing frames, then the steps). A step's fill from the hair's under image changes only where a standing frame
    draws the body or the top there itself, or where a standing frame fills the same spot and the hair round it is
    the same in both (the same hole of the hair drawn alike in the two frames). staged: {c: (canvas, who, lay, ay, ax,
    oy, ox, ...)} as in compose;
    done: {c: mask of the pixels the gap fill drew}; near: {c: those of them filled from the nearest pixel, not from
    the hair's under image}."""
    if len(done) < 2:
        return
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    order = sorted(done, key=lambda c: (c not in (0, 2), c))
    stands = [c for c in order if c in (0, 2)]
    body = (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"])
    col, real, worn, fill, hair, hat = {}, {}, {}, {}, {}, {}
    for c in order:
        canvas, who, oy, ox = staged[c][0], staged[c][1], staged[c][5], staged[c][6]
        dy, dx = -oy + _PADY, -ox + _PADX
        ys, xs = np.nonzero(canvas[..., 3] > 0)
        col[c] = np.zeros(shape + (4,), np.uint8)
        col[c][ys + dy, xs + dx] = canvas[ys, xs]
        real[c] = _shift_mask((canvas[..., 3] > 0) & ~done[c], dy, dx, shape)
        worn[c] = _shift_mask((canvas[..., 3] > 0) & ~done[c] & np.isin(who, body), dy, dx, shape)
        fill[c] = _shift_mask(done[c], dy, dx, shape)
        hair[c] = _shift_mask(who == LAYERS["hair"], dy, dx, shape)
        hat[c] = _shift_mask(who == LAYERS["hat"], dy, dx, shape)

    def alike(c, sc, py, px):
        # a hole in the hair alike in both frames: of the 8 pixels round the spot, most are the hair or the hat over
        # it, and each the hat covers in neither frame is the hair in both frames or in neither, and filled in both
        # or in neither (the hair's shade may differ: a lock's edge a step draws a tone lighter; a hood's side that
        # sways over the lock in one frame hides what lies under it)
        ring = (slice(py - 1, py + 2), slice(px - 1, px + 2))
        seen = ~(hat[c][ring] | hat[sc][ring])
        return ((hair[c][ring] | hat[c][ring]).sum() >= HOLE_HAIR
                and (hair[c][ring] == hair[sc][ring])[seen].all() and (fill[c][ring] == fill[sc][ring])[seen].all())
    for c in order:
        canvas, oy, ox = staged[c][0], staged[c][5], staged[c][6]
        dy, dx = -oy + _PADY, -ox + _PADX
        for y, x in zip(*np.nonzero(done[c])):
            py, px = y + dy, x + dx
            # a standing frame drawing the pixel itself: the other standing frame shows what it shows (the two
            # stand alike); a step shows it too where it filled the pixel from the nearest one, or where the
            # standing frames draw the body there (a step's collar a column in, which left the skin the hair's own
            # sheet had under it showing as a crumb on the cloth); a lock the standing frames draw there, swung
            # aside in the step, leaves what the hair's own sheet had under it
            ref = real if c in stands or near[c][y, x] else worn
            got = next((sc for sc in stands if sc != c and ref[sc][py, px]), None)
            if got is None and near[c][y, x]:
                got = next((sc for sc in order[:order.index(c)] if fill[sc][py, px]), None)
            if got is None and c not in stands:
                # (a step's fill from the under image of a hole a standing frame fills too, with the same hair round
                # it: the hole is the same, and filled differently it would blink in the step alone)
                got = next((sc for sc in stands if fill[sc][py, px] and alike(c, sc, py, px)), None)
            if got is not None:
                canvas[y, x] = col[got][py, px]
                col[c][py, px] = col[got][py, px]


HOLE_HAIR = 5       # the fewest of the 8 pixels round a gap that are the hair (or the hat over it) for it to be a
                    # hole in the hair (see _steady_fills)
ACCENT_OPEN = 6     # the fewest pixels of a gap filled in a colour of the hair's accent ramps that stays as it is (see
                    # _accent_fills)


def _cloth_gaps(staged, skin_under, tones, r):
    """Where the gap fill (a slot closing, a gap or a pinhole fill, see _fill_gaps) left skin from the hair's under
    image over another body's clothes: below the chin line, a piece of gap fill in the skin's colours that holds some
    of that skin and whose edges touch the body's clothes (the body, the top or the rebuilt layer, in no skin colour)
    and none of its skin, each run of it on a row with the clothes next past it toward the head's centre column (not
    the neck itself: the neck's own skin or outline next keeps the run, as does a run over that column). Such a piece
    is the bare shoulder of the hair's own sheet, a patch of skin on a coat its sheet hid under long hair; it takes
    what the body draws below it in its column, else beside it on its row. It is decided for the whole facing, lined
    up on the head, as _steady_gaps decides the gaps: a spot such a run covers in any walk frame takes one colour
    (the first standing frame's that found it, else the first step's) in every walk frame where it is gap fill in
    the skin's colours below the chin line, and none at all where a walk frame draws the skin there itself, or the
    spot would show the skin in some walk frames and the clothes in others, and blink as the character walks.
    staged: {c: (canvas, who, lay, ay, ax, oy, ox, ...)} as in compose; skin_under: the hair's under image (head
    space, the whole sheet), opaque where it holds the skin; tones: the skin's colours on this body, as 0xrrggbb; r:
    the facing."""
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    order = sorted(staged, key=lambda c: (c not in (0, 2), c))
    body_l = (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"])
    cand, drawn_skin, found = {}, np.zeros(shape, bool), np.zeros(shape, bool)
    colour = np.zeros(shape + (4,), np.uint8)
    for c in order:
        canvas, who, ay, ax, oy, ox = staged[c][0], staged[c][1], staged[c][3], staged[c][4], staged[c][5], staged[c][6]
        dy, dx = -oy + _PADY, -ox + _PADX
        rgb = canvas[..., :3].astype(np.int64)
        isk = np.isin((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2], tones) & (canvas[..., 3] > 0)
        gap = who == LAYERS["gap"]
        m = gap & isk
        m[:ay + CHIN] = False
        cand[c] = m
        drawn_skin |= _shift_mask(isk & ~m, dy, dx, shape)
        if not m.any():
            continue
        su = np.zeros((FH, FW, 4), np.uint8)
        _paste(su, skin_under[r * PH:(r + 1) * PH, 0:PW], oy, ox)
        su = su[..., 3] > 0
        if not (m & su).any():
            continue
        body = np.isin(who, body_l) & ~gap & (canvas[..., 3] > 0)
        cloth = body & ~isk
        for ys, xs in _components(m):
            if not su[ys, xs].any():
                continue
            piece = set(zip(ys.tolist(), xs.tolist()))
            edge = {(y + ey, x + ex) for y, x in piece for ey, ex in ((1, 0), (-1, 0), (0, 1), (0, -1))} - piece
            edge = [(y, x) for y, x in edge if 0 <= y < FH and 0 <= x < FW and body[y, x]]
            if not edge or any(isk[p] for p in edge):
                continue
            # each run of it on a row, looking past the run (and what else is gap fill or empty) toward the head's
            # centre column: the neck (its skin or outline) keeps the run, the clothes take it
            runs = {}
            for y, x in piece:
                runs.setdefault(y, []).append(x)
            for y, row in runs.items():
                row = sorted(row)
                for run in np.split(np.array(row), np.nonzero(np.diff(row) > 1)[0] + 1):
                    lo, hi = int(run[0]), int(run[-1])
                    if lo <= ax <= hi:
                        continue
                    step = 1 if ax > hi else -1
                    nx = hi + 1 if step == 1 else lo - 1
                    while 0 <= nx < FW and (gap[y, nx] or not canvas[y, nx, 3]):
                        nx += step
                    if not (0 <= nx < FW and cloth[y, nx]):
                        continue
                    for x in range(lo, hi + 1):
                        py, px = y + dy, x + dx
                        if found[py, px]:
                            continue
                        got = next((canvas[ny, x] for ny in range(y + 1, FH) if cloth[ny, x]), None)
                        if got is None:
                            got = next((canvas[y, nx] for d in range(1, FW) for nx in (x - d, x + d)
                                        if 0 <= nx < FW and cloth[y, nx]), None)
                        if got is not None:
                            colour[py, px] = got
                            found[py, px] = True
    want = found & ~drawn_skin
    if not want.any():
        return
    for c in order:
        canvas, oy, ox = staged[c][0], staged[c][5], staged[c][6]
        w = cand[c] & _shift_mask(want, oy - _PADY, ox - _PADX)
        ys, xs = np.nonzero(w)
        canvas[ys, xs] = colour[ys - oy + _PADY, xs - ox + _PADX]


def _foreign_gaps(staged, cloth_cols):
    """On another body than the hair's own sheet's, a gap the fill closed from the hair's under image with a piece of
    that sheet's clothes (a ballgown's blue collar under the back of an updo): a spot of a colour the outfit worn does
    not have, at the nape, which blinks where a step's head or collar a row lower leaves the gap out or fills it from
    the hair round it. Each such gap pixel, lined up on the head, takes one colour in every walk frame where it is gap
    fill in such a colour: what a walk frame (the standing frames first) fills the same spot with in another colour,
    else the nearest pixel on its row (toward the head's centre column first) or column in the first frame that has it
    that is not such a fill. Nothing but those gap pixels changes. staged: {c: (canvas, who, lay, ay, ax, oy, ox,
    ...)} as in compose; cloth_cols: the hair's own sheet's cloth colours that no head, face or hair part has and the
    body worn has not, as 0xrrggbb."""
    if not len(cloth_cols):
        return
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    order = sorted(staged, key=lambda c: (c not in (0, 2), c))
    bad, fine, col = {}, {}, {}
    drawn = set()
    for c in order:
        canvas, who = staged[c][0], staged[c][1]
        rgb = canvas[..., :3].astype(np.int64)
        key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        on = canvas[..., 3] > 0
        drawn |= set(np.unique(key[on & (who != LAYERS["gap"])]).tolist())
        bad[c] = on & (who == LAYERS["gap"]) & np.isin(key, cloth_cols)
    cols = np.array(sorted(set(int(v) for v in cloth_cols) - drawn), np.int64)
    if not len(cols):
        return
    for c in order:
        canvas, who, oy, ox = staged[c][0], staged[c][1], staged[c][5], staged[c][6]
        rgb = canvas[..., :3].astype(np.int64)
        bad[c] &= np.isin((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2], cols)
        fine[c] = _shift_mask((who == LAYERS["gap"]) & ~bad[c], -oy + _PADY, -ox + _PADX, shape)
        col[c] = np.zeros(shape + (4,), np.uint8)
        ys, xs = np.nonzero(canvas[..., 3] > 0)
        col[c][ys - oy + _PADY, xs - ox + _PADX] = canvas[ys, xs]
    if not any(b.any() for b in bad.values()):
        return
    got = {}
    for c in order:
        canvas, ax, oy, ox = staged[c][0], staged[c][4], staged[c][5], staged[c][6]
        for y, x in zip(*np.nonzero(bad[c])):
            py, px = y - oy + _PADY, x - ox + _PADX
            # (on the row the side toward the head's centre column first: the neck's outline, the same on both
            # sides of the neck, not a sleeve or a pauldron beside it)
            s = 1 if x <= ax else -1
            if (py, px) in got:
                continue
            sc = next((sc for sc in order if fine[sc][py, px]), None)
            if sc is not None:
                got[(py, px)] = col[sc][py, px].copy()
                continue
            for d in range(1, max(FH, FW)):
                hit = next(((ny, nx) for ny, nx in ((y, x + s * d), (y, x - s * d), (y - d, x), (y + d, x))
                            if 0 <= ny < FH and 0 <= nx < FW and canvas[ny, nx, 3] and not bad[c][ny, nx]), None)
                if hit is not None:
                    got[(py, px)] = canvas[hit].copy()
                    break
    for c in order:
        canvas, oy, ox = staged[c][0], staged[c][5], staged[c][6]
        for y, x in zip(*np.nonzero(bad[c])):
            v = got.get((y - oy + _PADY, x - ox + _PADX))
            if v is not None:
                canvas[y, x] = v


SPUR_PX = 3         # the shortest stub of hair the allow mask leaves at a hat's edge that goes (see _spurs)


def _spurs(canvas, who, hid):
    """The stubs of hair a hat's allow mask leaves sticking out sideways at the hat's edge: a run of hair one pixel
    tall, at least SPUR_PX long, with nothing under it, only the hat or the air over it, the air past its outer end,
    touching the hat and the hair the mask hid (the foot of a bun the mask cut off under a cap's back, left jutting
    out behind the head like a visor). The rest of the hair under it, a strand that hangs on below it, or the hair's
    end over the collar a slot apart (which _close_slots joins to it) is not such a stub. hid: the hair the allow
    mask hid. Returns a list of (y, x)."""
    op = canvas[..., 3] > 0
    hair = who == LAYERS["hair"]
    hat = who == LAYERS["hat"]
    near_hid = _grow8(hid)
    out = []
    for y in range(1, FH - 1):
        free = hair[y] & ~op[y + 1] & (hat[y - 1] | ~op[y - 1])
        x = 0
        while x < FW:
            if not free[x]:
                x += 1
                continue
            x0 = x
            while x < FW and free[x]:
                x += 1
            if x - x0 < SPUR_PX or (who[y + 1:y + 2 + SLOT, x0:x] == LAYERS["body"]).any():
                continue
            open_end = (x0 > 0 and not op[y, x0 - 1]) or (x < FW and not op[y, x])
            on_hat = hat[y - 1, x0:x].any() or (x0 > 0 and hat[y, x0 - 1]) or (x < FW and hat[y, x])
            if open_end and on_hat and near_hid[y, x0:x].any():
                out += [(y, xx) for xx in range(x0, x)]
    return out


WEDGE_PX = 40       # the largest wedge of a bun's foot past a hat's back that goes (see _wedges)
WEDGE_REACH = 4     # how far past the hat's back such a wedge reaches at its widest, at the least (see _wedges)
STUB_PX = 4         # the largest stub of a bun's foot, one or two rows tall, past a hat's back that goes (see _wedges)


def _wedges(canvas, who, hid, r, ax):
    """Seen from the side, the foot of a bun the hat's allow mask cut away, left jutting out past the hat's back: a
    wedge of hair past the hat's backmost column, touching the hat and the hair the mask hid, at least two rows reaching
    two pixels or more past that column (a one-pixel-tall stub is _spurs'), each with the air past its tip and no
    longer than the row above it, the widest reaching WEDGE_REACH pixels past the column or more (not the back of short
    hair bulging out a pixel or two below the hat), with hair the mask hid in the air just above it (the bun going on up past the hat's
    back) and the hair below it back within a pixel of the column (the nape, not part of it). Long hair or a bob
    hanging on below a cap's back, wide to its end, is not such a wedge, nor is a pigtail as wide at its foot as at its
    top, one whose strands would be left in the air below it, or one larger than the hair the mask hid above it: the
    wedge tapers, leaves nothing in the air and is no more than the foot of what was hidden. A smaller foot, a stub of
    STUB_PX pixels or fewer on one or two rows (two pixels past the column on its top row, touching the hat, one on the
    row under it), goes too on the same terms: each row starts at the column, is no longer than the row above it and
    has the air past its tip, and the nape goes on below it at the column or a pixel inside it.
    hid: the hair the allow mask hid. Returns (the wedge's pixels, {(y, x): colour} for the hair's new back edge on its
    rows: the colour of the wedge's own tip on that row, the hair's outline)."""
    hat = who == LAYERS["hat"]
    hair = who == LAYERS["hair"]
    if r not in (LEFT, RIGHT) or not hat.any() or not hair.any():
        return [], {}
    back = 1 if r == LEFT else -1
    hx = np.nonzero(hat.any(0))[0]
    hb = hx.max() if r == LEFT else hx.min()
    if not ((hb > ax) if r == LEFT else (hb < ax)):
        return [], {}
    past = hair.copy()
    if r == LEFT:
        past[:, :hb + 1] = False
    else:
        past[:, hb:] = False
    op = canvas[..., 3] > 0
    near_hid, near_hat = _grow8(hid), _grow8(hat)
    cut, edge = [], {}
    for ys, xs in _components(past, diag=True):
        if len(ys) > WEDGE_PX or not near_hid[ys, xs].any() or not near_hat[ys, xs].any():
            continue
        rows, wide, ok = [], 0, False
        for y in range(ys.min(), ys.max() + 1):
            x, run = hb + back, 0
            while 0 <= x < FW and past[y, x]:
                x += back
                run += 1
            if run >= 2:
                if not (0 <= x < FW) or op[y, x] or (wide and run > rows[-1][1]):
                    break
                rows.append((y, run))
                wide += 1
            elif wide:
                ok = True
                break
            else:
                rows.append((y, run))
        else:
            # the piece ends with its wide rows: the nape goes on below it, at the column or a pixel inside it
            yb = ys.max() + 1
            ok = wide > 0 and yb < FH and bool(hair[yb, hb] or hair[yb, hb - back])
        stub = None
        if len(ys) <= STUB_PX and ys.max() - ys.min() <= 1 and ys.max() + 1 < FH:
            # (a stub: see above)
            srows = []
            for y in range(ys.min(), ys.max() + 1):
                x, run = hb + back, 0
                while 0 <= x < FW and past[y, x]:
                    x += back
                    run += 1
                srows.append((y, run, not (0 <= x < FW) or not op[y, x]))
            yb = ys.max() + 1
            if (sum(run for y, run, air in srows) == len(ys) and srows[0][1] >= 2
                    and all(air for y, run, air in srows)
                    and all(1 <= b[1] <= a[1] for a, b in zip(srows, srows[1:]))
                    and near_hat[ys.min(), hb + back] and (hair[yb, hb] or hair[yb, hb - back])):
                stub = [(y, run) for y, run, air in srows]
        if stub is not None:
            rows = stub
        else:
            runs = [run for y, run in rows if run >= 2]
            if not ok or wide < 2 or max(runs) < WEDGE_REACH or not near_hat[rows[0][0], hb + back]:
                continue
            # it tapers: its last row two pixels or more narrower than its widest (a pigtail or a lock hanging on
            # about as wide as it starts is not a bun's foot), and nothing of the piece is left behind in the air:
            # what the wedge does not take holds on to the hair at or inside the hat's back column (the nape)
            if runs[-1] > max(runs) - 2:
                continue
        left = np.zeros_like(past)
        left[ys, xs] = True
        for y, run in rows:
            for k in range(run):
                left[y, hb + back * (k + 1)] = False
        held = hair & ~past
        while True:
            more = _grow8(held) & left & ~held
            if not more.any():
                break
            held |= more
        if (left & ~held).any():
            continue
        # the bun went on up past the hat's back, in the air: the mask hid hair there, just above the wedge
        y0 = rows[0][0]
        span = slice(hb + 1, FW) if r == LEFT else slice(0, hb)
        if not (hid[max(y0 - 2, 0):y0, span] & ~op[max(y0 - 2, 0):y0, span]).any():
            continue
        # and it is only the foot of what the mask hid: the hidden hair in the air above it, past the column, is at
        # least as much as the wedge (a pigtail hanging on from under the hat's brim is more than what was hidden)
        if (hid[:y0, span] & ~op[:y0, span]).sum() < sum(run for y, run in rows):
            continue
        for y, run in rows:
            xs_row = [hb + back * (k + 1) for k in range(run)]
            cut += [(y, x) for x in xs_row]
            if run and hair[y, hb]:
                edge[(y, hb)] = canvas[y, xs_row[-1]].copy()
    return cut, edge


def _steady_wedges(drawn, wedges, cs, r):
    """Make the bun wedge cut (see _wedges) the same in every walk frame of a facing, lined up on the head. A step
    frame's hat drawn a pixel short at its back-bottom corner (the hair holding the hat's back column there) leaves the
    wedge a pixel from the hat, and found in the standing frames alone it would blink at every step. It goes only when
    every standing frame finds it; a frame that finds a wedge of its own cuts that (it follows the hair's own motion),
    any other takes the standing frames' cut on the pixels that are hair there. If that would leave a sliver of the
    bun past the hat's back on one of its rows, or a piece of the figure apart, no frame cuts it, and the bun's foot
    stays in all of them. wedges: {c: _wedges' result}. Returns {c: (cut pixels, {(y, x): colour})}."""
    stands = [c for c in cs if c in (0, 2)] or cs
    if not all(wedges.get(c, ([], {}))[0] for c in stands):
        return {}
    want, tips = set(), {}
    for sc in stands:
        oy, ox = drawn[sc][7], drawn[sc][8]
        want |= {(y - oy, x - ox) for y, x in wedges[sc][0]}
        for (y, x), col in wedges[sc][1].items():
            tips.setdefault((y - oy, x - ox), col)
    plan = {}
    for c in cs:
        if wedges.get(c, ([], {}))[0]:
            plan[c] = wedges[c]
            continue
        canvas, who, oy, ox = drawn[c][0], drawn[c][1], drawn[c][7], drawn[c][8]
        hair, hat = who == LAYERS["hair"], who == LAYERS["hat"]
        cut = sorted((y + oy, x + ox) for y, x in want
                     if 0 <= y + oy < FH and 0 <= x + ox < FW and hair[y + oy, x + ox])
        if not cut or not hat.any():
            return {}
        back = 1 if r == LEFT else -1
        hx = np.nonzero(hat.any(0))[0]
        past = _beyond(hx.max() if r == LEFT else hx.min(), back)
        gone = np.zeros((FH, FW), bool)
        for y, x in cut:
            gone[y, x] = True
        if (gone & ~past).any():
            return {}
        # the cut takes each of its rows past the hat's back whole: no sliver of the bun is left beside it
        for y in {y for y, x in cut}:
            if (hair[y] & ~gone[y] & past[y]).any():
                return {}
        # and leaves no piece of the figure apart
        op = canvas[..., 3] > 0
        if len(_components(op & ~gone, diag=True)) > len(_components(op, diag=True)):
            return {}
        edge = {(y + oy, x + ox): col for (y, x), col in tips.items()
                if 0 <= y + oy < FH and 0 <= x + ox < FW and hair[y + oy, x + ox] and not gone[y + oy, x + ox]}
        plan[c] = (cut, edge)
    return plan


def _beyond(hb, back):
    """The columns past a hat's backmost column hb, seen from the side (back: 1 facing left, -1 facing right)."""
    m = np.zeros((FH, FW), bool)
    if back > 0:
        m[:, hb + 1:] = True
    else:
        m[:, :hb] = True
    return m


ANTENNA_PX = 13     # the largest piece of a bun's side left standing above a hat beside it that goes (see _antennas)


def _antennas(canvas, who, hid, r):
    """Seen from the front or behind, the side of a bun the hat's allow mask cut away above a cap or hat narrower than
    the hair, left standing in the air beside the hat as a spike: on one side of the hat, the hair above the row where
    that side's hair first meets the hat, in one piece, every row of it cut on the hat's side by the mask (hair the
    mask hid, in the air, right beside it) and its other end in the air, its top no more than two rows below the
    hat's top (a lock beside a helmet's cheek is not one), no larger than ANTENNA_PX. hid: the hair the allow mask
    hid. Returns (the piece's pixels, {(y, x): colour} for the hair's new top edge: in each of its columns, and on to
    the hat where the mask's cut lies over the hair, the hair's top pixel takes the colour of the piece's top pixel in
    that column, or in its nearest column, its outline)."""
    hat = who == LAYERS["hat"]
    hair = who == LAYERS["hair"]
    if r in (LEFT, RIGHT) or not hat.any() or not hair.any():
        return [], {}
    op = canvas[..., 3] > 0
    cut_air = hid & ~op
    near_hat = _grow8(hat)
    mid = int(round(np.nonzero(hat)[1].mean()))
    hat_top = np.nonzero(hat.any(1))[0].min()
    cut, edge = [], {}
    for d in (-1, 1):
        side = np.zeros((FH, FW), bool)
        if d > 0:
            side[:, mid + 1:] = True
        else:
            side[:, :mid] = True
        ys, xs = np.nonzero(hair & side & near_hat)
        if not len(ys):
            continue
        yt = ys.min()
        piece = hair & side
        piece[yt:] = False
        tys, txs = np.nonzero(piece)
        if not len(tys) or len(tys) > ANTENNA_PX or len(_components(piece, diag=True)) != 1:
            continue
        # it stands up beside the hat's top (a lock hanging beside a helmet's cheek is not a bun)
        if tys.min() > hat_top + 2:
            continue
        ok = True
        for y in np.unique(tys):
            row = txs[tys == y]
            inner, outer = (row.min() - 1, row.max() + 1) if d > 0 else (row.max() + 1, row.min() - 1)
            if not (0 <= inner < FW and cut_air[y, inner]) or (0 <= outer < FW and op[y, outer]):
                ok = False
                break
        if not ok:
            continue
        cut += list(zip(tys.tolist(), txs.tolist()))
        # the hair's new top edge: under the piece, and on towards the hat while the mask's cut lies over the hair
        tops = {int(x): canvas[tys[txs == x].min(), x].copy() for x in np.unique(txs)}
        x = int(txs.max()) if d < 0 else int(txs.min())
        col = tops[x]
        x = int(txs.min()) if d < 0 else int(txs.max())
        while 0 <= x < FW:
            yy = yt
            while yy < FH and not hair[yy, x] and not hat[yy, x]:
                yy += 1
            if yy >= FH or hat[yy, x] or not (piece[yy - 1, x] or cut_air[yy - 1, x]):
                if x not in tops:
                    break
            else:
                col = tops.get(x, col)
                edge[(yy, x)] = col
            x -= d
    return cut, edge


SPIKE_PX = 13       # the largest piece of hair left out beside a top or cover hat's crown that goes (see _hat_spikes)
CRUMB_PX = 2        # the largest crumb of hair apart from the rest of it at another sheet's hat's edge that goes
CRUMB_IN = 3        # the largest crumb of hair inside a cover hat's outline that goes when the hat covers it in
                    # another walk frame of the facing (see _hood_crumbs)
WING_PX = 40        # the largest piece of hair squeezed out beside a cover hat above its lower edge that goes
WING_W = 4          # the most pixels a row of such a piece seen from behind (wider, it is a lock or a puff and stays)
WING_LEAN = 3       # the fewest columns such a piece seen from behind leans out from its foot to its top
STALK_ROWS = 4      # the fewest rows of the thin top of a larger piece beside a hat's crown that goes (see _hat_spikes)
CREST_ROWS = 2      # the most rows of a crest of hair lying on top of a hat's crown that goes (see _hat_spikes)


def _hat_spikes(canvas, who, hid, r, under, shows=None, crumbs=None):
    """The hair a top or cover hat from another sheet leaves sticking out beside it as a spike: a strand drawn standing
    up from a bare head (an antenna curl, a spike of a spiky cut) is left in the air beside the hat's crown, above the
    lower edge of the hat's outermost column on that side, where no hair could come out from under the hat; seen
    from the front or behind, the cut-off foot of a wide hairstyle the allow mask sliced (the bottoms of side puffs
    under a hood) is left below the hat's hem reaching out past the hat's widest column like a horn or a wing.
    A piece above the hem is no larger than SPIKE_PX, touches the hat, touches neither the head nor the face (a fringe tuft
    beside the face under a brim stays), and is a thin strand standing in the air (at most two pixels a row, one pixel
    on three rows or more, less than half of it against the hat: not the outline of the hair hugging the hat's side)
    or, seen from the front or behind, reaches further out than any hair below it (hair filling out beside a cap over the
    hair below stays, and so does the back of the head seen from the side, wider than the nape); a piece below the hem is a whole piece of the hair, apart from the rest of it,
    reaching past the hat's widest column, of no more than twice SPIKE_PX pixels on five rows or fewer, with hair the
    mask hid beside it, more than half of it in the air (not drawn over the figure). Hair hanging below the hat's hem
    within its width or over the shoulders, and anything larger (a fuller hairstyle beside a narrow hat), stays.
    Under a hat drawn alike on both sides of its centre column, such a foot takes its mirror image on the other side
    with it: the piece of the hair out past the hat's outline there half or more of which lies on its mirror image,
    passing the same tests (a foot
    touching the hair framing the face at a corner is no piece apart, and stayed while its twin went).
    A larger piece above the hem loses its thin top when that top is a strand standing in the air on STALK_ROWS rows
    or more (an antenna curl rising from the hair beside a top hat's crown, seen from the side as from behind). Seen
    from the front or behind under a hat drawn alike on both sides, a spike or thin top that goes takes its mirror
    image with it: the top of the hair beside the hat on the other side, down to the spike's lowest row, when all of
    it lies on the spike's mirror image and is half its size or more (a short cut's dome beside a fez, a row taller
    on one side than on the other, went from that side alone). In
    every facing a crumb of the hair of CRUMB_PX pixels or fewer, apart from the rest of it, touching the hat and
    neither the head nor the face, goes; under a cover hat, so does a piece of no more than WING_PX pixels, with hair
    the mask hid beside it, more than half of it in the air, all of it out beside the hat on one side and ending above
    the hat's lowest row near it, that is the thin cut remnant of a wide hairstyle squeezed out where a hood narrows
    to its cape: seen from behind, at most WING_W pixels on every row, both its edges leaning out by WING_LEAN columns
    or more from its foot to its top (a horn, a hollow arc or a wedge rising beside the hood); seen from the side, at
    most two pixels on every row, or three on a piece no larger than SPIKE_PX (a hook). Never seen from the front,
    and not within a pixel of where the hat's own sheet shows its own hair. A solid lock, puff or curl, wider or
    hanging straight, stays.
    A crest of the hair lying on top of the hat goes too: a piece of the hair above the hat's top in the hat's
    columns, apart from the rest of the hair, of CREST_ROWS rows or fewer and no more than SPIKE_PX pixels, the hat
    right under every column of it and reaching a column or more past it on both sides, touching neither the head
    nor the face (the top row of a high crown showing over a bandana, whose rounded top is the head's outline). A
    taller piece (a bun, a spike) or hair as wide as the hat under it (a dome over a band) stays.
    shows: for a cover hat, where the hat's own sheet shows its own hair in this frame (None for any other hat).
    crumbs: a set the crumbs that go are added to (the gap fill may still close their spots).
    hid: the hair the allow mask hid; under: the layers the hair and hat are drawn over. Returns the pixels that go."""
    hat = who == LAYERS["hat"]
    hair = who == LAYERS["hair"]
    if not hat.any() or not hair.any():
        return []
    held = np.isin(who, (LAYERS["head"], LAYERS["face"]))
    near_hat, near_held = _grow8(hat), _grow8(held)
    edge_hat = np.zeros((FH, FW), bool)
    edge_hat[1:] |= hat[:-1]; edge_hat[:-1] |= hat[1:]; edge_hat[:, 1:] |= hat[:, :-1]; edge_hat[:, :-1] |= hat[:, 1:]
    near_hid = _grow8(hid) if hid is not None else np.zeros((FH, FW), bool)
    hx = np.nonzero(hat.any(0))[0]
    mid = int(round(np.nonzero(hat)[1].mean()))
    out = set()
    feet, hems = [], {}     # (the feet below the hem that go, by side, and each side's hem: see below)
    tops = []               # (the spikes and thin tops beside the crown that go, by side: see below)
    for d in (-1, 1):
        xh = int(hx.min() if d < 0 else hx.max())
        hem = int(np.nonzero(hat[:, xh])[0].max())
        beside = np.zeros((FH, FW), bool)
        for y in range(hem + 1):
            row = np.nonzero(hat[y])[0]
            e = (row.min() if d < 0 else row.max()) if len(row) else mid
            if d < 0:
                beside[y, :e] = True
            else:
                beside[y, e + 1:] = True
        for ys, xs in _components(hair & beside, diag=True):
            per_row = np.bincount(ys - ys.min())
            if len(ys) <= SPIKE_PX and near_hat[ys, xs].any() and not near_held[ys, xs].any():
                strand = (per_row.max() <= 2 and (per_row == 1).sum() >= 3
                          and 2 * edge_hat[ys, xs].sum() < len(ys))
                below = hair[ys.max() + 1:]
                bx = np.nonzero(below.any(0))[0]
                tip = xs.min() if d < 0 else xs.max()
                juts = r not in (LEFT, RIGHT) and (not len(bx) or (tip < bx.min() if d < 0 else tip > bx.max()))
                if strand or juts:
                    out |= set(zip(ys.tolist(), xs.tolist()))
                    tops.append((d, ys, xs))
                    continue
            # else the thin top of the piece: an antenna curl rising from the hair the hat leaves beside its crown, at
            # most two pixels a row on STALK_ROWS rows or more down from the piece's top, standing in the air on its
            # outer side, no larger than SPIKE_PX, touching the hat but less than half of it against the hat, and
            # touching neither the head nor the face. The hair under it stays
            k = 0
            while k < len(per_row) and 0 < per_row[k] <= 2:
                k += 1
            if k < STALK_ROWS:
                continue
            top = ys < ys.min() + k
            sy, sx = ys[top], xs[top]
            air = all(not (0 <= x < FW) or canvas[y, x, 3] == 0
                      for y, x in ((y, (sx[sy == y].min() - 1 if d < 0 else sx[sy == y].max() + 1)) for y in np.unique(sy).tolist()))
            if (len(sy) <= SPIKE_PX and near_hat[sy, sx].any() and not near_held[sy, sx].any()
                    and 2 * edge_hat[sy, sx].sum() < len(sy) and air):
                out |= set(zip(sy.tolist(), sx.tolist()))
                tops.append((d, sy, sx))
        if r in (LEFT, RIGHT):
            continue
        hems[d] = (xh, hem)
        past = np.zeros((FH, FW), bool)
        if d < 0:
            past[:, :xh] = True
        else:
            past[:, xh + 1:] = True
        for ys, xs in _components(hair, diag=True):
            if (len(ys) > 2 * SPIKE_PX or ys.max() - ys.min() > 4 or ys.min() <= hem - 2 or not past[ys, xs].any()
                    or not near_hat[ys, xs].any() or near_held[ys, xs].any() or not near_hid[ys, xs].any()
                    or 2 * (under[ys, xs] == 0).sum() <= len(ys)):
                continue
            out |= set(zip(ys.tolist(), xs.tolist()))
            feet.append((d, ys, xs))
    if tops and r not in (LEFT, RIGHT):
        # a spike or a thin top that goes beside the crown of a hat drawn alike on both sides of its centre column
        # (nine tenths of its pixels with a hat pixel at their mirror image) takes its twin with it: the top of the
        # hair beside the hat on the other side, down to the spike's lowest row, all of it on the spike's mirror
        # image and half its size or more, the hair joined to it below that row matched by hair at its mirror image,
        # touching the hat and neither the head nor the face. The hat's allow mask
        # a column narrower on one side leaves that side's piece a row shorter, not thin enough to go by itself,
        # and the head was lopsided in every walk frame
        m2 = int(hx.min() + hx.max())
        ty, tx = np.nonzero(hat)
        ok = (m2 - tx >= 0) & (m2 - tx < FW)
        if 10 * int(hat[ty[ok], m2 - tx[ok]].sum()) >= 9 * len(ty):
            for d, ys, xs in tops:
                twin = np.zeros((FH, FW), bool)
                ok = (m2 - xs >= 0) & (m2 - xs < FW)
                twin[ys[ok], m2 - xs[ok]] = True
                side = np.zeros((FH, FW), bool)
                for y in range(int(ys.max()) + 1):
                    row = np.nonzero(hat[y])[0]
                    e = (row.min() if d > 0 else row.max()) if len(row) else mid
                    if d > 0:
                        side[y, :e] = True
                    else:
                        side[y, e + 1:] = True
                for qy, qx in _components(hair & side, diag=True):
                    piece = np.zeros((FH, FW), bool)
                    piece[qy, qx] = True
                    ry, rx = np.nonzero(_grow8(piece) & hair & ~piece)
                    rx = m2 - rx
                    same = (rx >= 0) & (rx < FW)
                    # (the hair that runs on below it is hair on the spike's side too, there to stay: the two sides end alike,
                    # and no stub is left in the air)
                    if (twin[qy, qx].all() and 2 * len(qy) >= len(ys) and near_hat[qy, qx].any()
                            and not near_held[qy, qx].any() and same.all() and hair[ry, rx].all()
                            and not out & set(zip(ry.tolist(), rx.tolist()))):
                        out |= set(zip(qy.tolist(), qx.tolist()))
    if feet:
        # the two feet of a hairstyle drawn alike on both sides of the head are mirror images; under a hat drawn
        # alike on both sides of its centre column (nine tenths of its pixels with a hat pixel at their mirror image)
        # a foot that goes takes its twin with it: the pieces of the hair out past the hat's outline on the other
        # side (apart from the rest of the hair there) that meet its mirror image, half of which or more is hair,
        # that pass the same tests. A twin touching the hair framing the face at a corner stayed, and the head was
        # lopsided in every walk frame
        m2 = int(hx.min() + hx.max())
        ty, tx = np.nonzero(hat)
        ok = (m2 - tx >= 0) & (m2 - tx < FW)
        if 10 * int(hat[ty[ok], m2 - tx[ok]].sum()) >= 9 * len(ty):
            for d, ys, xs in feet:
                e = -d
                if e not in hems:
                    continue
                xe, hem = hems[e]
                twin, foot = np.zeros((FH, FW), bool), np.zeros((FH, FW), bool)
                foot[ys, xs] = True
                ok = (m2 - xs >= 0) & (m2 - xs < FW)
                twin[ys[ok], m2 - xs[ok]] = True
                if 2 * int((twin & hair).sum()) < len(ys):
                    continue
                side = np.zeros((FH, FW), bool)
                for y in range(FH):
                    row = np.nonzero(hat[y])[0]
                    lim = (row.max() if e > 0 else row.min()) if len(row) else xe
                    if e > 0:
                        side[y, lim + 1:] = True
                    else:
                        side[y, :lim] = True
                for qy, qx in _components(hair & side, diag=True):
                    # (and only its true twin: half of the piece or more lies on the foot's mirror image, so a
                    # larger piece a one-pixel foot happens to meet stays)
                    mir = (m2 - qx >= 0) & (m2 - qx < FW)
                    if (not twin[qy, qx].any() or 2 * int(foot[qy[mir], m2 - qx[mir]].sum()) < len(qy)
                            or len(qy) > 2 * SPIKE_PX or qy.max() - qy.min() > 4
                            or qy.min() <= hem - 2 or not near_hat[qy, qx].any() or near_held[qy, qx].any()
                            or not near_hid[qy, qx].any() or 2 * (under[qy, qx] == 0).sum() <= len(qy)):
                        continue
                    out |= set(zip(qy.tolist(), qx.tolist()))
    # a crest of the hair lying on top of the hat: the top row or two of a crown taller than the hat's, showing above
    # a hat whose allow mask is open there (a bandana, a soft cap). Above the hat's top in the hat's columns, apart
    # from the rest of the hair, the hat right under every column of it and a column or more wider on both sides
    hat_top = np.where(hat.any(0), np.argmax(hat, 0), 0)
    over = np.zeros((FH, FW), bool)
    for x in hx.tolist():
        over[:hat_top[x], x] = True
    for ys, xs in _components(hair & over, diag=True):
        if len(ys) > SPIKE_PX or ys.max() - ys.min() >= CREST_ROWS or near_held[ys, xs].any():
            continue
        if xs.min() == 0 or xs.max() == FW - 1 or ys.max() == FH - 1:
            continue
        piece = np.zeros((FH, FW), bool)
        piece[ys, xs] = True
        if (_grow8(piece) & hair & ~piece).any():
            continue
        if (all(hat[ys[xs == x].max() + 1, x] for x in np.unique(xs).tolist())
                and hat[ys.max() + 1, xs.min() - 1] and hat[ys.max() + 1, xs.max() + 1]):
            out |= set(zip(ys.tolist(), xs.tolist()))
    hat_bot = np.where(hat.any(0), FH - 1 - np.argmax(hat[::-1], 0), -1)
    spans = [(row.min(), row.max()) if len(row) else None for row in (np.nonzero(hat[y])[0] for y in range(FH))]
    near_shows = _grow8(shows) if shows is not None else None
    for ys, xs in _components(hair, diag=True):
        if not near_hat[ys, xs].any() or near_held[ys, xs].any():
            continue
        if len(ys) <= CRUMB_PX:
            # a crumb of the hair, one or two pixels apart from the rest of it, left at the hat's edge
            out |= set(zip(ys.tolist(), xs.tolist()))
            if crumbs is not None:
                crumbs |= set(zip(ys.tolist(), xs.tolist()))
            continue
        if (shows is None or r not in (LEFT, RIGHT, UP) or len(ys) > WING_PX or not near_hid[ys, xs].any()
                or 2 * (under[ys, xs] == 0).sum() <= len(ys) or near_shows[ys, xs].any()):
            continue
        # under a cover hat, a piece of the hair squeezed out beside the hat between its widest rows and its lower
        # edge (a wide hairstyle's sides showing where a hood narrows to its cape, or behind it seen from the side),
        # all of it out beside the hat on one side, ending above the hat's lowest row near it: it does not hang
        # below the hat. Not within a pixel of where the hat's own sheet shows its own hair (a bob hanging out
        # below a bandana's sides is that hat's look), and never seen from the front (the side locks beside a cap's
        # ear flaps are the face's frame)
        sides = {(-1 if x < sp[0] else 1 if x > sp[1] else 0) if sp else 9 for y, x in zip(ys.tolist(), xs.tolist())
                 for sp in (spans[y],)}
        if len(sides) != 1 or sides & {0, 9}:
            continue
        x0, x1 = max(int(xs.min()) - 2, 0), min(int(xs.max()) + 2, FW - 1)
        if ys.max() >= hat_bot[x0:x1 + 1].max():
            continue
        # and only its thin cut remnant: seen from the side a hook of at most two pixels a row (or three, no larger
        # than SPIKE_PX); seen from behind a band of at most WING_W pixels a row whose outer and inner edges both
        # lean out by WING_LEAN columns or more from its foot to its top (a horn, a hollow arc or a wedge rising
        # beside the hood's narrowing). A solid lock, puff or curl, wider or hanging straight down, stays
        per_row = np.bincount(ys - ys.min())
        if r in (LEFT, RIGHT) and not (per_row.max() <= 2 or per_row.max() <= 3 and len(ys) <= SPIKE_PX):
            continue
        if r == UP and per_row.max() > WING_W:
            continue
        if r == UP:
            d = sides.pop()
            top, foot = ys == ys.min(), ys == ys.max()
            if d < 0:
                lean = min(xs[foot].min() - xs[top].min(), xs[foot].max() - xs[top].max())
            else:
                lean = min(xs[top].max() - xs[foot].max(), xs[top].min() - xs[foot].min())
            if lean < WING_LEAN:
                continue
        out |= set(zip(ys.tolist(), xs.tolist()))
    return sorted(out)


def _steady_spikes(drawn, spikes, cs, crumbs=None, drew=None, step_bits=None, fills=None, gone_whole=None):
    """The spikes _hat_spikes finds, for every walk frame of a facing, so that none blinks. Each frame sheds its own;
    a step also sheds a piece of its hair apart from the rest, no larger than twice SPIKE_PX, touching the hat and
    neither the head nor the face, that lies on or within a pixel of a spot the standing frames shed (its hair swung a
    pixel further out, the same piece a row or two taller than a spike), and every frame sheds the hair on the spots
    the standing frames shed, lined up on the head, where it touches neither the head nor the face. A step also
    sheds the hair joined to what it sheds where every standing frame shows the background or sheds (the same piece
    swung further out), no more than twice SPIKE_PX of it, and every frame sheds a piece of its hair no larger than
    twice SPIKE_PX that is left apart from the rest once those spots go, touching them and neither the head nor the
    face (not the largest piece left, unless it is a step's with no standing frame showing hair on any spot of it),
    so that no piece is left floating. A frame never
    sheds a spot that a standing frame keeps hair on. If what is left still differs more between the walk frames on
    those spots than what was there (hair the steps keep that the standing frames shed), or if no standing frame
    sheds one, no frame sheds anything. A spot the standing frames shed only as a crumb (see _hat_spikes) is that
    crumb's alone: another walk frame sheds there only a crumb of its own hair, CRUMB_PX pixels or fewer on or within
    a pixel of it and touching neither the head nor the face, and a larger piece of its hair there (a lock or a strand
    a step swings out to the hat's edge, as the hair's own sheet draws it) stays whole, is not flooded from the spot,
    and the spot does not count as a blink. But a step's pixels of a larger piece there go, where a standing frame's
    hair part draws hair and no standing frame shows hair or a gap's fill (lined up on the head: hair the standing
    frames shed, seen only while stepping), when what they bare is what the standing frames show there (never where
    the standing frames show the hat) and what is left of the piece stays one lock against the figure with no
    outline: whole pieces or none where only a crumb would be left. Where no standing frame's hair part draws hair
    the step's hair is the source's own swing, and stays.
    spikes: {c: _hat_spikes' result}; crumbs: {c: the crumbs among them}; drew: {c: where the hair part draws hair
    in that walk frame, hidden or not}; step_bits: a set that gets (c, y, x) for those step pixels, lined up on the
    head. With fills (a dict; given seen from the side or behind), where every standing frame shows the hat there
    instead, such a pixel goes too, the step taking the hat's pixel the first standing frame shows (joined to the
    step's hat), and fills gets {(c, y, x): that pixel}; and when every pixel of the piece the standing frames do not show as hair or a gap's fill reads as they do once
    it goes, they go together, with the source's swing left beside them as a crumb or less: what stays of the piece
    is hair the standing frames show, or a swung lock hanging from the hat. Where neither cut takes any of a step's
    piece there, it goes whole when it is larger than STEP_PX and no larger than twice SPIKE_PX, touches the hat, and
    lies nowhere on or within a pixel of hair or a gap's fill a standing frame shows (a lock the step alone swings out
    beside the hat's edge, hidden under it while standing: at least half of it on or within a pixel of hair the hair
    part draws in another walk frame of the facing, a standing frame or the other step; else it is a flick the source
    draws in that step alone, and stays). In that full mode, what a pixel bares reads as the standing frames' when it
    is the step's own body or top where they show the same layer, whatever its shade.
    Such a flick stays whole whatever takes the spots beside it: a step's piece of its hair left once the spots the
    standing frames shed go, of more than STEP_PX and at most twice SPIKE_PX pixels, touching the figure (the hat or
    the clothes) and neither the head nor the face, lying mostly off the hair the hair part draws in the facing's other
    walk frames (a tail the hair's own sheet flicks out in that step alone from a lock the hat's edge sheds), is
    neither shed with the spot's piece, nor joined to what goes, nor taken as a piece left apart.
    gone_whole: a set that gets (c, y, x) for the pixels of such a piece that went whole (None: no piece goes
    so).
    When every step of the facing has one, a step's piece by a crumb's spot that the cut takes only part of goes
    whole, if it would go whole as a loose lock (no lock of 14-16 pixels is left below a shawl's edge).
    Returns {c: pixels}."""
    stands = [c for c in cs if c in (0, 2)] or cs
    shed = {(y - drawn[sc][7], x - drawn[sc][8]) for sc in stands for y, x in spikes.get(sc, ())}
    if not shed:
        # no standing frame sheds one: a step's spike alone stays, gone only while stepping it would blink
        return {c: [] for c in cs}
    crumbs = crumbs or {}
    crumb_spots = ({(y - drawn[sc][7], x - drawn[sc][8]) for sc in stands for y, x in crumbs.get(sc, ())}
                   - {(y - drawn[sc][7], x - drawn[sc][8]) for sc in stands for y, x in spikes.get(sc, ())
                      if (y, x) not in crumbs.get(sc, ())})
    crumb_near = {(y + dy, x + dx) for y, x in crumb_spots for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
    near = {(y + dy, x + dx) for y, x in shed - crumb_spots for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
    plan = {c: set(spikes.get(c, ())) for c in cs}
    late = {c: set() for c in cs}   # what a step sheds of a crumb's hair seen whole, added once no piece floats
    whole_go = {c: set() for c in cs}   # (the pieces of it that go whole by loose(), below)
    lift = {c: [] for c in cs}      # (a step's lock that goes whole only when every step has one)
    loose_at = set()                # (and the steps a loose lock goes from whole anyway)
    flicks = {c: set() for c in cs}   # (a step's tail its sheet flicks out in that step alone: stays whole)
    def held_by(c, pts):
        # (how many of a frame's pixels lie on or within a pixel of hair the hair part draws in another walk frame of
        # the facing, lined up on the head)
        oy, ox = drawn[c][7], drawn[c][8]
        def at(hy, hx):
            for sc in cs:
                y, x = hy + drawn[sc][7], hx + drawn[sc][8]
                if sc != c and sc in drew and 0 <= y < FH and 0 <= x < FW and drew[sc][y, x]:
                    return True
            return False
        return sum(any(at(y - oy + dy, x - ox + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)) for y, x in pts)
    for c in cs:
        if c not in spikes:
            continue
        who, oy, ox = drawn[c][1], drawn[c][7], drawn[c][8]
        hair = who == LAYERS["hair"]
        near_held = _grow8(np.isin(who, (LAYERS["head"], LAYERS["face"])))
        for y, x in shed - crumb_spots:
            y, x = y + oy, x + ox
            if 0 <= y < FH and 0 <= x < FW and hair[y, x] and not near_held[y, x]:
                plan[c].add((y, x))
        if c not in stands and drew:
            # (a step's piece left once the spots go, more than STEP_PX and at most twice SPIKE_PX pixels, touching
            # the figure (the hat, the clothes: not floating) and neither the head nor the face, mostly off the hair
            # the facing's other walk frames draw: a tail the hair's own sheet flicks out in this step alone, and it
            # stays whole)
            left = hair.copy()
            for y, x in plan[c]:
                left[y, x] = False
            by_fig = _grow8((who > 0) & ~hair)
            for ys, xs in _components(left, diag=True):
                pts = list(zip(ys.tolist(), xs.tolist()))
                if (STEP_PX < len(pts) <= 2 * SPIKE_PX and by_fig[ys, xs].any() and not near_held[ys, xs].any()
                        and 2 * held_by(c, pts) < len(pts)):
                    flicks[c] |= set(pts)
        if crumb_near:
            # on a crumb's spot only a crumb: a piece of this frame's hair of CRUMB_PX pixels or fewer on or within
            # a pixel of it, touching neither the head nor the face (the same crumb, a row lower in a step). A
            # larger piece there is a lock the step swings out to the hat's edge, and stays
            # (but a step's pixels of a larger piece there go, where a standing frame's hair part draws hair and no
            # standing frame shows hair or a gap's fill, lined up on the head, and what they bare is what the
            # standing frames show there: hair the standing frames shed, seen only while stepping. Where no standing frame's hair part draws hair, the step's
            # hair is the source's own swing and stays. Only where the rest of the piece stays whole and still
            # touches the figure: no end cut off it, and no swung lock left hanging off the hat alone, which the
            # clearing of a crumb's floating rest would then take)
            def stand_drew(hy, hx):
                for sc in stands:
                    y, x = hy + drawn[sc][7], hx + drawn[sc][8]
                    if sc in drew and 0 <= y < FH and 0 <= x < FW and drew[sc][y, x]:
                        return True
                return False
            def stand_shows(hy, hx):
                for sc in stands:
                    y, x = hy + drawn[sc][7], hx + drawn[sc][8]
                    if (0 <= y < FH and 0 <= x < FW and (hy, hx) not in shed
                            and drawn[sc][1][y, x] in (LAYERS["hair"], LAYERS["gap"])):
                        return True
                return False
            for ys, xs in _components(hair, diag=True):
                pts = list(zip(ys.tolist(), xs.tolist()))
                if near_held[ys, xs].any() or not any((y - oy, x - ox) in crumb_near for y, x in pts):
                    continue
                if len(ys) <= CRUMB_PX:
                    plan[c] |= set(pts)
                    continue
                if c in stands or not drew:
                    continue
                cut = {(y, x) for y, x in pts if stand_drew(y - oy, x - ox) and not stand_shows(y - oy, x - ox)}
                def loose():
                    # (a step's lock at the hat's edge larger than STEP_PX that no standing frame holds: none of
                    # it lies on or within a pixel of hair or a gap's fill a standing frame shows, lined up on the
                    # head; it goes whole, as a spike's piece does, no larger than twice SPIKE_PX and touching the
                    # hat. A smaller lock there is the source's swing beside the crumb, and stays. So is one that lies
                    # mostly off hair the hair part draws in the facing's other walk frames, a pixel's slack: a
                    # ponytail the hair's own sheet flicks out in one step alone, hanging from locks the hat's edge
                    # sheds; not hair both steps swing out from under a hood)
                    if (gone_whole is None or not STEP_PX < len(pts) <= 2 * SPIKE_PX
                            or not _grow8(who == LAYERS["hat"])[ys, xs].any()):
                        return False
                    def held_at(hy, hx):
                        for sc in cs:
                            y, x = hy + drawn[sc][7], hx + drawn[sc][8]
                            if sc != c and sc in drew and 0 <= y < FH and 0 <= x < FW and drew[sc][y, x]:
                                return True
                        return False
                    held = sum(any(held_at(y - oy + dy, x - ox + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
                               for y, x in pts)
                    if 2 * held < len(pts):
                        return False
                    return not any(stand_shows(y - oy + dy, x - ox + dx)
                                   for y, x in pts for dy in (-1, 0, 1) for dx in (-1, 0, 1))
                if not cut:
                    if loose():
                        late[c] |= set(pts)
                        whole_go[c] |= set(pts)
                        loose_at.add(c)
                    continue
                def bare(y, x):
                    # (what the cut bares is what each standing frame shows there: a head, a collar or the
                    # background where the standing frames show the hat or something else does not come up)
                    for sc in stands:
                        sy, sx = y - oy + drawn[sc][7], x - ox + drawn[sc][8]
                        if not (0 <= sy < FH and 0 <= sx < FW):
                            return False
                        # (where the standing frame sheds its hair, what it shows once shed)
                        lay = drawn[sc][3] if (y - oy, x - ox) in shed else drawn[sc]
                        if lay[1][sy, sx] != drawn[c][3][1][y, x]:
                            return False
                    return True
                # (where every standing frame shows the hat there, the step's hat a row short, the step takes the
                # hat's pixel the first standing frame shows, joined to the step's hat on its row or column)
                def hat_px(y, x):
                    for sc in stands:
                        sy, sx = y - oy + drawn[sc][7], x - ox + drawn[sc][8]
                        if not (0 <= sy < FH and 0 <= sx < FW) or drawn[sc][1][sy, sx] != LAYERS["hat"]:
                            return None
                    sc = stands[0]
                    return drawn[sc][0][y - oy + drawn[sc][7], x - ox + drawn[sc][8]].copy()
                hatp = {}
                for y, x in pts if fills is not None else ():
                    if not bare(y, x):
                        px_ = hat_px(y, x)
                        if px_ is not None:
                            hatp[(y, x)] = px_
                if hatp:
                    joined, grow = set(), True
                    while grow:
                        grow = False
                        for y, x in hatp:
                            if (y, x) not in joined and any(
                                    0 <= y + dy < FH and 0 <= x + dx < FW and (who[y + dy, x + dx] == LAYERS["hat"]
                                                                            or (y + dy, x + dx) in joined)
                                    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0))):
                                joined.add((y, x))
                                grow = True
                    hatp = {p: v for p, v in hatp.items() if p in joined}
                def reads(y, x):
                    return bare(y, x) or (y, x) in hatp
                def looks(y, x):
                    # (reads as the standing frames do, in their colour too: what it bares is the pixel each of them
                    # shows there, or the hat's pixel is drawn in)
                    if (y, x) in hatp:
                        return True
                    if not bare(y, x):
                        return False
                    if drawn[c][3][1][y, x] in (LAYERS["body"], LAYERS["top"]):
                        # (the step's own clothes, a row lower than standing: their shading may differ a pixel)
                        return True
                    for sc in stands:
                        sy, sx = y - oy + drawn[sc][7], x - ox + drawn[sc][8]
                        lay = drawn[sc][3] if (y - oy, x - ox) in shed else drawn[sc]
                        if not np.array_equal(lay[0][sy, sx], drawn[c][3][0][y, x]):
                            return False
                    return True
                def pocket(pp):
                    # (a pixel that would bare the background opens a pocket the walk frames close as a gap, shut in
                    # the standing frames: the gap would go from every frame, the standing ones too. Read as the
                    # standing frames together, or with the hat's pixels, none such goes)
                    return any(not drawn[c][3][0][y, x, 3] for y, x in pp if (y, x) not in hatp)
                off = {(y, x) for y, x in pts if not stand_shows(y - oy, x - ox)}
                shed_off = {p for p in off if p in cut}
                if fills is not None and shed_off and all(looks(*p) for p in shed_off):
                    # (the step-only hair of the piece goes together when all of it would read as the standing
                    # frames do: what stays is hair they show there, or the source's swung lock of more than a
                    # crumb still hanging from the hat; a swing left as a crumb or less beside it goes with it; only
                    # with fills, seen from the side or behind: in front a step keeps its cut as before)
                    left_m = np.zeros((FH, FW), bool)
                    left_m[ys, xs] = True
                    for y, x in shed_off:
                        left_m[y, x] = False
                    go, ok = set(shed_off), True
                    hat_m = who == LAYERS["hat"]
                    for ly, lx in _components(left_m, diag=True):
                        lp = list(zip(ly.tolist(), lx.tolist()))
                        if any(p not in off for p in lp):
                            continue
                        if len(lp) <= CRUMB_PX and all(looks(*p) for p in lp):
                            go |= set(lp)
                        elif len(lp) <= CRUMB_PX or not (_grow8(_mask_of(lp)) & hat_m).any():
                            ok = False
                    if ok and pocket(go):
                        ok = False
                    if ok and len(pts) <= STEP_PX:
                        # (a lock the clearing of a step's lock would take whole keeps what is left of it against
                        # the hat and the air, or none of it goes here)
                        whole_p = _mask_of(pts)
                        ring = _grow8(whole_p) & ~whole_p
                        air = drawn[c][0][..., 3] == 0
                        if (ring & hat_m).any() and (ring & air).any():
                            rest_p = _mask_of([p for p in pts if p not in go])
                            ring = _grow8(rest_p) & ~rest_p
                            bare_air = air.copy()
                            for y, x in go:
                                bare_air[y, x] = (y, x) not in hatp and not drawn[c][3][0][y, x, 3]
                            ok = rest_p.any() and (ring & hat_m).any() and (ring & bare_air).any() or not rest_p.any()
                    if ok:
                        late[c] |= go
                        if fills is not None:
                            fills.update({(c, y, x): hatp.get((y, x)) for y, x in go})
                        continue
                def cut_with(hp, cut):
                    # (the cut as p_crumbstep.py makes it, the hat's pixels hp counting as what the standing frames
                    # show: returns the pixels that go, or None)
                    def reads_hp(y, x):
                        return bare(y, x) or (y, x) in hp
                    cut = {p for p in cut if reads_hp(*p)}
                    if not cut:
                        return None
                    if len(pts) - len(cut) <= CRUMB_PX:
                        # (all of it, or all but a crumb: the whole piece goes, or none of it)
                        if all(reads_hp(y, x) for y, x in pts) and not (hp and pocket(pts)):
                            return set(pts)
                        return None
                    rest = np.zeros((FH, FW), bool)
                    rest[ys, xs] = True
                    for y, x in cut:
                        rest[y, x] = False
                    under = drawn[c][3][0][..., 3] > 0
                    for y, x in hp:
                        under[y, x] = True
                    def solid(y, x):
                        if not (0 <= y < FH and 0 <= x < FW):
                            return False
                        return bool(under[y, x] if (y, x) in cut else drawn[c][0][y, x, 3] > 0)
                    def seam(y, x):
                        # a spot that would show the background between what is left of the piece and the hat or the
                        # figure (a seam between a lock and a hood's edge), or with the piece on both sides of it
                        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                            a, b = (y + dy, x + dx), (y - dy, x - dx)
                            ra = 0 <= a[0] < FH and 0 <= a[1] < FW and rest[a]
                            rb = 0 <= b[0] < FH and 0 <= b[1] < FW and rest[b]
                            if (ra and solid(*b)) or (rb and solid(*a)):
                                return True
                        return False
                    if any((rest[y, :x].any() and rest[y, x + 1:].any()) or (rest[:y, x].any() and rest[y + 1:, x].any())
                           or (not under[y, x] and seam(y, x)) for y, x in cut):
                        return None
                    if len(pts) <= STEP_PX:
                        # (a lock the clearing of a step's lock would take whole, against the hat and the air, keeps
                        # what is left of it against both, or none of it goes here)
                        whole_p = np.zeros((FH, FW), bool)
                        whole_p[ys, xs] = True
                        hat_m = who == LAYERS["hat"]
                        ring = _grow8(whole_p) & ~whole_p
                        if (ring & hat_m).any() and (ring & (drawn[c][0][..., 3] == 0)).any():
                            ring = _grow8(rest) & ~rest
                            bare_air = drawn[c][0][..., 3] == 0
                            for y, x in cut:
                                bare_air[y, x] = not under[y, x]
                            if not ((ring & hat_m).any() and (ring & bare_air).any()):
                                return None
                    body = _grow8(~hair & (who > 0) & (who != LAYERS["hat"]))
                    return cut if len(_components(rest, diag=True)) <= 1 and (rest & body).any() else None
                # (with the hat's pixels first; if that cut does not hold, the cut without them, as before)
                for hp in ((hatp, {}) if hatp else ({},)):
                    got = cut_with(hp, cut)
                    if got:
                        late[c] |= got
                        if fills is not None and hp:
                            fills.update({(c, y, x): hp.get((y, x)) for y, x in got})
                        if got != set(pts) and loose():
                            # (the cut takes only part of a lock that would go whole: the rest of it goes too,
                            # only when every step has such a lock, below)
                            lift[c].append(set(pts))
                        break
                else:
                    if loose():
                        late[c] |= set(pts)
                        whole_go[c] |= set(pts)
                        loose_at.add(c)
        hat = who == LAYERS["hat"]
        if c in stands or not near or not hat.any():
            continue
        near_hat = _grow8(hat)
        for ys, xs in _components(hair, diag=True):
            if len(ys) > 2 * SPIKE_PX or not near_hat[ys, xs].any() or near_held[ys, xs].any():
                continue
            if any((y - oy, x - ox) in near for y, x in zip(ys.tolist(), xs.tolist())):
                plan[c] |= set(zip(ys.tolist(), xs.tolist())) - flicks[c]
        # the rest of the same piece swung out further while stepping: the step's hair joined to what it sheds, on
        # spots where every standing frame shows the background or sheds, no more than twice SPIKE_PX of it
        def open_(hy, hx):
            for sc in stands:
                y, x = hy + drawn[sc][7], hx + drawn[sc][8]
                if 0 <= y < FH and 0 <= x < FW and drawn[sc][0][y, x, 3] and (hy, hx) not in shed:
                    return False
            return True
        grown, edge = set(), list(plan[c])
        while edge and len(grown) <= 2 * SPIKE_PX:
            y, x = edge.pop()
            for y2, x2 in ((y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)):
                if (0 <= y2 < FH and 0 <= x2 < FW and hair[y2, x2] and not near_held[y2, x2]
                        and (y2, x2) not in plan[c] and (y2, x2) not in grown and (y2, x2) not in flicks[c]
                        and open_(y2 - oy, x2 - ox)):
                    grown.add((y2, x2))
                    edge.append((y2, x2))
        if len(grown) <= 2 * SPIKE_PX:
            plan[c] |= grown
    steps = [c for c in cs if c not in stands]
    if any(lift[c] for c in steps) and all(lift[c] or c in loose_at for c in steps):
        # (every step has a lock that goes whole: they go together, or the steps would disagree and one would blink)
        for c in steps:
            for px_ in lift[c]:
                late[c] |= px_
                whole_go[c] |= px_
    for c in cs:
        if c not in spikes or not plan[c]:
            continue
        # a piece of the hair left apart from the rest of it once the spots go, no larger than twice SPIKE_PX,
        # touching what goes and neither the head nor the face, goes with it: none is left floating. Not the
        # largest piece left, unless it is a step's and no standing frame has hair on any spot of it, lined up on
        # the head (gone from the standing frames, only a step would show it)
        who, oy, ox = drawn[c][1], drawn[c][7], drawn[c][8]
        rest = who == LAYERS["hair"]
        for y, x in plan[c]:
            rest[y, x] = False
        near_held = _grow8(np.isin(who, (LAYERS["head"], LAYERS["face"])))
        gone = np.zeros((FH, FW), bool)
        for y, x in plan[c]:
            gone[y, x] = True
        near_gone = _grow8(gone)
        pieces = _components(rest, diag=True)
        big = max((len(ys) for ys, xs in pieces), default=0)
        for ys, xs in pieces:
            if any((y, x) in flicks[c] for y, x in zip(ys.tolist(), xs.tolist())):
                continue
            if (len(ys) <= 2 * SPIKE_PX and near_gone[ys, xs].any() and not near_held[ys, xs].any()
                    and (len(ys) < big or c not in stands and not any(
                        0 <= y - oy + drawn[sc][7] < FH and 0 <= x - ox + drawn[sc][8] < FW
                        and drawn[sc][1][y - oy + drawn[sc][7], x - ox + drawn[sc][8]] == LAYERS["hair"]
                        for sc in stands for y, x in zip(ys.tolist(), xs.tolist())))):
                plan[c] |= set(zip(ys.tolist(), xs.tolist()))
    def settle(plan):
        def kept(c, hy, hx):
            y, x = hy + drawn[c][7], hx + drawn[c][8]
            return 0 <= y < FH and 0 <= x < FW and drawn[c][1][y, x] == LAYERS["hair"] and (y, x) not in plan[c]
        for c in cs:
            plan[c] = {(y, x) for y, x in plan[c]
                       if not any(sc != c and kept(sc, y - drawn[c][7], x - drawn[c][8]) for sc in stands)}
        spots = {(y - drawn[c][7], x - drawn[c][8]) for c in cs for y, x in plan[c]} - crumb_spots
        def unsteady(after):
            n = 0
            for hy, hx in spots:
                st = set()
                for c in cs:
                    y, x = hy + drawn[c][7], hx + drawn[c][8]
                    st.add(bool(0 <= y < FH and 0 <= x < FW and drawn[c][1][y, x] == LAYERS["hair"]
                                and not (after and (y, x) in plan[c])))
                n += len(st) > 1
            return n
        if unsteady(True) > unsteady(False):
            return None
        return {c: sorted(plan[c]) for c in cs}
    base = settle({c: set(plan[c]) for c in cs})
    if base is None:
        return {c: [] for c in cs}
    if any(late.values()):
        # (what a step sheds of a crumb's hair seen whole stays, when shedding it too leaves the walk frames less
        # steady than they were or changes what the standing frames shed: the rest is shed as without it)
        done = settle({c: plan[c] | late[c] for c in cs})
        if done is not None and all(done[sc] == base[sc] for sc in stands):
            if step_bits is not None:
                step_bits |= {(c, y - drawn[c][7], x - drawn[c][8]) for c in cs for y, x in late[c] - plan[c]}
            if gone_whole is not None:
                gone_whole |= {(c, y, x) for c in cs for y, x in whole_go[c] - plan[c]}
            return done
    return base


def _mask_of(pts):
    # a frame-sized mask of the given (y, x) pixels
    m = np.zeros((FH, FW), bool)
    for y, x in pts:
        m[y, x] = True
    return m


def _step_locks(drawn, cs):
    """A step's lock of hair the standing frames never show: a piece of its hair (8-connected) of no more than twice
    SPIKE_PX pixels that touches the hat (on its own row or column) and neither the head nor the face, every pixel
    of it lying where the step draws the body or the top under its hair and every standing frame shows the same
    pixel of the body or the top, lined up on the head (a side lock swung out from under the hat onto the coat or the collar while
    stepping). It shows in that step alone and would blink; gone, the step shows the coat the standing frames show.
    A piece with any pixel where a standing frame shows hair, a gap's fill, the hat or the background (a ponytail
    swaying a pixel aside, a lock hanging free past the figure) is the source's swing, and stays. Returns {c: pixels}."""
    stands = [c for c in cs if c in (0, 2)] or cs
    cloth = (LAYERS["body"], LAYERS["top"])
    out = {}
    for c in cs:
        if c in stands:
            continue
        who, pre, oy, ox = drawn[c][1], drawn[c][3], drawn[c][7], drawn[c][8]
        hat = who == LAYERS["hat"]
        held = _grow8(np.isin(who, (LAYERS["head"], LAYERS["face"])))
        for ys, xs in _components(who == LAYERS["hair"], diag=True):
            if len(ys) > 2 * SPIKE_PX or held[ys, xs].any():
                continue
            if not any(hat[y + dy, x + dx] for y, x in zip(ys, xs) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
                       if 0 <= y + dy < FH and 0 <= x + dx < FW):
                continue
            ok = all(pre[1][y, x] in cloth for y, x in zip(ys, xs))
            for sc in stands:
                if not ok:
                    break
                for y, x in zip(ys, xs):
                    sy, sx = y - oy + drawn[sc][7], x - ox + drawn[sc][8]
                    if not (0 <= sy < FH and 0 <= sx < FW and drawn[sc][1][sy, sx] in cloth
                            and np.array_equal(drawn[sc][0][sy, sx], pre[0][y, x])):
                        ok = False
                        break
            if ok:
                out.setdefault(c, []).extend(zip(ys.tolist(), xs.tolist()))
    return out


def _hat_sway(drawn, cs, own=None, r=0):
    """A step's hair bared past the outline of another sheet's hat that sways aside or draws its side in while
    stepping (a villager's hood seen from behind or the side, a veil): a pixel of the step's hair beside the hat
    on its row (left of the step's leftmost hat pixel or right of its rightmost, on a row where the step's hat also
    draws the row below and not right under a hat pixel, so not under its hem) where every standing frame shows the hat, lined up on the head. The
    standing frames hide the hair there, and shown only while stepping it would blink. Where the hat's own sheet draws its own hair there in that step
    (own: that hair part's opacity, head space, or None) the source shows hair there while stepping, and it stays;
    so does hair inside the hat's outline (a hood's window moving with the face). Returns {c: pixels}."""
    stands = [c for c in cs if c in (0, 2)] or cs
    out = {}
    for c in cs:
        if c in stands:
            continue
        who, oy, ox = drawn[c][1], drawn[c][7], drawn[c][8]
        hat = who == LAYERS["hat"]
        ys, xs = np.nonzero(who == LAYERS["hair"])
        for y, x in zip(ys.tolist(), xs.tolist()):
            row = np.nonzero(hat[y])[0]
            if not len(row) or row[0] < x < row[-1] or y + 1 >= FH or not hat[y + 1].any() or (y and hat[y - 1, x]):
                continue
            ok = True
            for sc in stands:
                sy, sx = y - oy + drawn[sc][7], x - ox + drawn[sc][8]
                if not (0 <= sy < FH and 0 <= sx < FW and drawn[sc][1][sy, sx] == LAYERS["hat"]):
                    ok = False
                    break
            if ok and own is not None:
                hy, hx = y - oy, x - ox
                if 0 <= hy < PH and 0 <= hx < PW and own[r * PH + hy, c * PW + hx]:
                    ok = False
            if ok:
                out.setdefault(c, []).append((y, x))
    return out


def _walled(who, under, ys, xs):
    """Whether a crumb of hair lies walled in on its row by the hat on one side and the head or face on the other
    (a sideburn's foot between a bandana's tail and the cheek): every pixel of it that would show the air once it
    goes (under: what the hair was drawn over) has, along its row, the hat as the first thing past the crumb on one
    side and the head or face on the other. Gone, it would leave a slit of background inside the figure."""
    piece = set(zip(ys.tolist(), xs.tolist()))
    hit = False
    for y, x in piece:
        if under[y, x, 3]:
            continue
        hit = True
        ends = []
        for d in (-1, 1):
            xx = x + d
            while 0 <= xx < FW and (y, xx) in piece:
                xx += d
            ends.append(who[y, xx] if 0 <= xx < FW else 0)
        face = (LAYERS["head"], LAYERS["face"])
        if not ((ends[0] == LAYERS["hat"] and ends[1] in face) or (ends[1] == LAYERS["hat"] and ends[0] in face)):
            return False
    return hit


SLOT = 4            # rows of background between the end of the hair and the body that are closed (see _close_slots)
BALD_SLOT = 6       # rows of background between a bare head's ear and the body that are closed (see _ear_slots)
EDGE_ROWS = 2       # the fewest rows of a slot closed down the body's outer edge, seen from the front or behind, that
                    # opens again (see _edge_bars)
SEAL_PX = 6         # the largest pocket a gap fill can shut that is closed with it (see compose)
HORN_FRONT = 2      # seen from the side, the skull's front at the forehead, in columns from the head's centre
HORN_REST = 2       # the largest piece of a fringe's front edge left alone in the air in front of the face under a
                    # cover hat, its lock shed or hidden above it, that goes with it (see compose)
HORN_LOCK = 6       # ...and the largest such piece no more than two pixels thick on any row (the end of a front lock)
RIM_PEAK = 2        # seen from the side, the rows under a cover hat's rim where a fringe's lower edge jutting out in
                    # front of the rim is shed (see compose)
HATSLIT_PX = 2      # the widest slit between a small hat and the hair a step closes as the standing frames draw it
PINHOLE_PX = 2      # the largest pinhole of background round the head closed after the gap fill (see _pinholes)


def _pinholes(canvas, who, ay, body_op, hat_op, own, oy, ox):
    """The pinholes of PINHOLE_PX pixels or fewer of background the sprite shuts in round the head, left after the
    gap fill: a pixel between the end of a lock and a hood's edge beside the chin that only this combination brings
    together (the hair and the hat enclose it, so _gap_targets took it for a loop of the hair). Not one that one part
    alone encloses (the body's own drawing, a gap between an arm and the waist; the holes of a crown; a curl), nor
    one the hair's own sheet showed the background enclosed at in this walk frame (a curl seen against its own
    cheek). own: the hair's under image (see extract) for this walk frame, head space, landing at (oy, ox), or None.
    Whether to close them is decided over all the walk frames (see _steady_pinholes). Returns the mask."""
    op = canvas[..., 3] > 0
    enc = _enclosed(op)
    pins = np.zeros_like(enc)
    if not enc.any():
        return pins
    cand = _gap_candidates(canvas, ay, body_op)
    alone = [_enclosed(hat_op), _enclosed(who == LAYERS["hair"])]
    if own is not None:
        u = np.zeros((FH, FW, 4), np.uint8)
        _paste(u, own, oy, ox)
        free = u[..., 3] == 128
        free[ay + CHIN + 9:] = True         # below the rows the under image knows: open, as far as it tells
        alone.append(_enclosed(~free))
    for ys, xs in _components(enc):
        if len(ys) <= PINHOLE_PX and cand[ys, xs].all() and not any(m[ys, xs].all() for m in alone):
            pins[ys, xs] = True
    return pins


def _steady_pinholes(pins, opaque, shifts):
    """Which pinholes to close (see _pinholes), lined up on the head: a pinhole is closed only where every walk
    frame of the facing draws that pixel or has a pinhole there too. Where another frame shows the background there
    (open to the air beside the chin, or a hole too big to be a pinhole) a pinhole closed in this frame alone would
    blink as the character walks: it stays open, as it is in that frame. pins, opaque: {c: mask}; shifts: {c: (oy,
    ox)}. With one frame only (a thumbnail) there is nothing to line up and none is closed."""
    if len(pins) < 2:
        return {c: np.zeros_like(m) for c, m in pins.items()}
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    ok = np.ones(shape, bool)
    for c, m in pins.items():
        oy, ox = shifts[c]
        ok &= _shift_mask(m | opaque[c], -oy + _PADY, -ox + _PADX, shape)
    out = {}
    for c, m in pins.items():
        oy, ox = shifts[c]
        w = _shift_mask(ok, oy - _PADY, ox - _PADX)
        out[c] = np.zeros_like(m)
        for ys, xs in _components(m):
            if w[ys, xs].all():
                out[c][ys, xs] = True
    return out


def _hat_pinholes(canvas, who, back, ay, held):
    """The pieces of back (the background the hair's own sheet showed in a step, about to be opened again: see
    seen_open) that would be pinholes a hat from another sheet shuts in: PINHOLE_PX pixels or fewer round the head,
    shut in once opened, bordering the hat, and held (drawn by both standing frames at the same spot on the head:
    see _held) in every pixel. Returns the mask."""
    keep = np.zeros_like(back)
    if not back.any():
        return keep
    enc = _enclosed((canvas[..., 3] > 0) & ~back)
    hat = np.pad(who == LAYERS["hat"], 1)
    for ys, xs in _components(back):
        if len(ys) > PINHOLE_PX or ys.max() >= ay + CHIN + 9 or not enc[ys, xs].all() or not held[ys, xs].all():
            continue
        if any(hat[ys + 1 + dy, xs + 1 + dx].any() for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))):
            keep[ys, xs] = True
    return keep


def _part_at(st, hy, hx):
    """The part a staged walk frame draws at a spot lined up on the head (0: none, or off the frame)."""
    y, x = hy + st[5], hx + st[6]
    if 0 <= y < FH and 0 <= x < FW and st[0][y, x, 3] > 0:
        return st[1][y, x]
    return 0


def _hat_slits(staged):
    """A small hat's piece beside the hair (a bow's tail) that a step draws a pixel or two off a hair narrower there
    than the hat's own sheet's, where the standing frames lay it on the hair: a run of HATSLIT_PX background pixels or
    fewer along a row of a step, the hat at one end and the hair at the other, takes the first standing frame's pixels
    there, so the piece does not float off the hair as the character walks. Only where, lined up on the head, both
    standing frames draw the hat or the hair at each spot of the run, and the hat and the hair at its two ends (a piece
    a step swings elsewhere, or a lock it moves, is the source's own motion). staged: as in compose. Returns nothing;
    the frames are changed in place."""
    stands = [c for c in (0, 2) if c in staged]
    if not stands:
        return
    held = (LAYERS["hair"], LAYERS["hat"])
    for c in staged:
        if c in stands:
            continue
        canvas, who, oy, ox = staged[c][0], staged[c][1], staged[c][5], staged[c][6]
        op = canvas[..., 3] > 0
        for y in range(FH):
            x = 1
            while x < FW - 1:
                if op[y, x] or not op[y, x - 1]:
                    x += 1
                    continue
                x0 = x
                while x < FW and not op[y, x]:
                    x += 1
                if x == FW or x - x0 > HATSLIT_PX or sorted((who[y, x0 - 1], who[y, x])) != sorted(held):
                    continue
                if not all(_part_at(staged[s], y - oy, e - ox) == who[y, e] for s in stands for e in (x0 - 1, x)):
                    continue
                take = []
                for rx in range(x0, x):
                    parts = [_part_at(staged[s], y - oy, rx - ox) for s in stands]
                    if not all(p in held for p in parts):
                        break
                    st = staged[stands[0]]
                    take.append((rx, st[0][y - oy + st[5], rx - ox + st[6]].copy(), parts[0]))
                else:
                    for rx, col, part in take:
                        canvas[y, rx], who[y, rx] = col, part


def _held(staged, c):
    """The pixels of walk frame c whose spot on the head both standing frames draw (staged as in compose: oy, ox
    place the head in each frame)."""
    oy, ox = staged[c][5], staged[c][6]
    ys, xs = np.mgrid[0:FH, 0:FW]
    held = np.ones((FH, FW), bool)
    for s in (0, 2):
        if s == c or s not in staged:
            continue
        y2, x2 = ys + staged[s][5] - oy, xs + staged[s][6] - ox
        ok = (y2 >= 0) & (y2 < FH) & (x2 >= 0) & (x2 < FW)
        ok[ok] = staged[s][0][y2[ok], x2[ok], 3] > 0
        held &= ok
    return held


def _cut_off_tops(staged, heads, own_drawn):
    """A tip of the body's top layer (a ruff's or a high collar's point beside the head) that the hair and the hat
    worn cut off from the rest of the body, left a pixel off them along a row where the body's own sheet drew its hair
    or its hat: on that sheet it was the edge of what its hair hid, and beside a narrower hair or hat it stands out in
    the air on its own, like a tusk. Such a piece touches nothing but the air, the hair and the hat, the head and the
    face draw nothing under it, and on some row a single pixel of the background round the figure (not a hole within
    the hair, where a collar seen through the locks stays) lies between it and the hair or the hat, where the body's
    own sheet drew its hair or hat. (A thin thing the body holds up past the hair, a bow's tip two pixels or more off
    it, is that body's own drawing and stays.) It goes only where, lined up on the body it is part of, every walk
    frame of the facing has such a piece go there too and keeps no other top layer about it, so nothing blinks as the
    character walks. heads, own_drawn: {c: mask} of the head and face drawn, and of the body's own sheet's hair and
    hat, in each walk frame. With one frame only (a thumbnail) none goes. Returns nothing; the frames are changed in
    place."""
    if len(staged) < 2:
        return
    edge = (LAYERS["hair"], LAYERS["hat"])
    pieces = {}
    for c, st in staged.items():
        canvas, who = st[0], st[1]
        op = canvas[..., 3] > 0
        # (the background round the figure: its runs that reach the frame's edge)
        out = np.zeros((FH, FW), bool)
        for ys, xs in _components(~op, diag=False):
            if ys.min() == 0 or xs.min() == 0 or ys.max() == FH - 1 or xs.max() == FW - 1:
                out[ys, xs] = True
        pieces[c] = []
        for ys, xs in _components(who == LAYERS["top"], diag=True):
            piece = np.zeros((FH, FW), bool)
            piece[ys, xs] = True
            p = np.pad(piece, 1)
            ring = (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & ~piece
            if (op[ring] & ~np.isin(who[ring], edge)).any() or op[ring].all() or heads[c][ys, xs].any():
                continue
            slit = False
            for y in set(ys.tolist()):
                row = xs[ys == y]
                for x, d in ((row.min() - 1, -1), (row.max() + 1, 1)):
                    if 0 <= x < FW and 0 <= x + d < FW and out[y, x] and who[y, x + d] in edge and own_drawn[c][y, x]:
                        slit = True
            if slit:
                pieces[c].append((ys, xs))
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    # (lined up on the body: drop a frame's piece another frame does not match, until none is dropped)
    while True:
        cut, kept = {}, {}
        for c, st in staged.items():
            gone = np.zeros((FH, FW), bool)
            for ys, xs in pieces[c]:
                gone[ys, xs] = True
            cut[c] = _shift_mask(gone, -st[3] + _PADY, -st[4] + _PADX, shape)
            kept[c] = _shift_mask((st[1] == LAYERS["top"]) & ~gone, -st[3] + _PADY, -st[4] + _PADX, shape)
        dropped = False
        for c, st in staged.items():
            keep = []
            for ys, xs in pieces[c]:
                piece = np.zeros((FH, FW), bool)
                piece[ys, xs] = True
                at = _shift_mask(piece, -st[3] + _PADY, -st[4] + _PADX, shape)
                spot = _grow8(at)
                if any((kept[c2] & spot).any() or not (cut[c2] & at).any() for c2 in staged if c2 != c):
                    dropped = True
                else:
                    keep.append((ys, xs))
            pieces[c] = keep
        if not dropped:
            break
    for c, st in staged.items():
        for ys, xs in pieces[c]:
            st[0][ys, xs], st[1][ys, xs] = 0, 0


def _hat_lobe_slits(staged, own_hair):
    """A small hat's piece hanging beside the hair (a bow's lower loop) that its own sheet laid on that sheet's hair,
    left a pixel or two off a narrower hair worn: a run of HATSLIT_PX background pixels or fewer along a row, the hat
    at one end and the hair at the other, each pixel of which the hat's own sheet drew its hair over, is closed with
    the hair carried out to the hat. The hair's edge pixel moves out to touch the hat, and the pixels it leaves take
    the colour next in from the edge where that is the hair's, else the edge's own (never the gap fill's skin, which
    would stand out past the face). Only where, lined up on the head, every walk frame of the facing closes that
    spot too or draws the hair or the hat there, so nothing blinks as the character walks. own_hair: {c: mask} of
    the hat's own sheet's hair in each walk frame. With one frame only (a thumbnail) none is closed. Returns
    nothing; the frames are changed in place."""
    if len(staged) < 2:
        return
    hair, pair = LAYERS["hair"], sorted((LAYERS["hair"], LAYERS["hat"]))
    runs = {}
    for c, st in staged.items():
        canvas, who = st[0], st[1]
        op = canvas[..., 3] > 0
        runs[c] = []
        for y in range(FH):
            x = 1
            while x < FW - 1:
                if op[y, x] or not op[y, x - 1]:
                    x += 1
                    continue
                x0 = x
                while x < FW and not op[y, x]:
                    x += 1
                if x < FW and x - x0 <= HATSLIT_PX and sorted((who[y, x0 - 1], who[y, x])) == pair and (
                        own_hair[c][y, x0:x].all()):
                    runs[c].append((y, x0, x))
    # (a run some walk frame cannot close leaves the spot open there, so the runs of the other frames at that spot
    # stay open too: until none is dropped)
    while True:
        spots = {c: {(y - st[5], rx - st[6]) for y, x0, x1 in runs[c] for rx in range(x0, x1)}
                 for c, st in staged.items()}
        kept = {c: [(y, x0, x1) for y, x0, x1 in runs[c]
                    if all(h in spots[c2] or _part_at(staged[c2], *h) in pair for c2 in staged if c2 != c
                           for h in ((y - st[5], rx - st[6]) for rx in range(x0, x1)))]
                for c, st in staged.items()}
        if kept == runs:
            break
        runs = kept
    for c, st in staged.items():
        canvas, who = st[0], st[1]
        for y, x0, x1 in runs[c]:
            # the hair's edge, and the way out from it to the hat
            e, d = (x1, -1) if who[y, x1] == hair else (x0 - 1, 1)
            col = canvas[y, e].copy()
            inner = canvas[y, e - d].copy() if 0 <= e - d < FW and who[y, e - d] == hair else col
            n = x1 - x0
            canvas[y, e] = inner
            for k in range(1, n + 1):
                canvas[y, e + d * k], who[y, e + d * k] = (col if k == n else inner), hair


def _fill_pinholes(canvas, who, under, pins):
    """Close the pinholes (see _pinholes, _steady_pinholes): with the skin that lay there under the hair in its own
    standing frame, else with the colour of the pixel above when the hair, the hat or the head draws it (the end of
    a lock or of a hood's side hanging down beside the pinhole: it is the same in every walk frame, where a step's
    collar a row lower is not), else with the colour most of the pixels round it have (the one above first, then
    below, left, right, on a tie). who: the layer of each pixel. Returns the mask of filled pixels."""
    filled = np.zeros_like(pins)
    head = (LAYERS["head"], LAYERS["face"], LAYERS["hair"], LAYERS["hat"])
    for ys, xs in _components(pins):
        if under is not None and (under[ys, xs, 3] == 255).all():
            canvas[ys, xs] = under[ys, xs]
            filled[ys, xs] = True
            continue
        # top down: the lower pixel of a pinhole two rows tall carries on the upper one's colour
        piece = set(zip(ys.tolist(), xs.tolist()))
        layer = {}
        for y, x in sorted(piece):
            round_ = [(ny, nx) for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1))
                      if 0 <= ny < FH and 0 <= nx < FW and canvas[ny, nx, 3] and ((ny, nx) not in piece or filled[ny, nx])]
            if not round_:
                continue
            if round_[0] == (y - 1, x) and layer.get((y - 1, x), who[y - 1, x]) in head:
                got, layer[(y, x)] = canvas[y - 1, x].copy(), layer.get((y - 1, x), who[y - 1, x])
            else:
                cols = [tuple(canvas[p]) for p in round_]
                got = np.array(max(cols, key=lambda k: (cols.count(k), -cols.index(k))), np.uint8)
                layer[(y, x)] = 0
            canvas[y, x] = got
            filled[y, x] = True
    return filled


def _close_slots(canvas, who, under, ay, cropped=False):
    """Close the slot a hairstyle leaves above the shoulders of another body: where the hair ends a few rows above
    the body in the same column (the body's own hair came down to its collar, a high collar hid this hair's ends in
    its own sheet), seen from behind as bands of background across the nape or under each side of the hair. The
    hair goes on down to the body, as it went on behind its own sheet's collar; where its own sheet showed the neck
    there, the neck shows. Where its own sheet showed background there (the space beside the neck under short
    hair), the slot is meant to be seen through, and stays. A single row of background between a head and the
    collar under it (a shorter neck on a body drawn with a longer one) is never meant: the neck goes on down to the
    collar. who: the layer of each pixel (LAYERS); under: the hair's under image on this frame. Returns the mask of
    filled pixels."""
    filled = np.zeros((FH, FW), bool)
    reach = {LAYERS["head"]: 1} if cropped else {LAYERS["hair"]: SLOT, LAYERS["head"]: 1}
    for x, y, y1 in _slot_runs(canvas, who, ay, reach):
        if _close_run(canvas, who, under, x, y, y1):
            filled[y + 1:y1, x] = True
    return filled


def _stalk(op, body, who, under, x, y, y1, shut=None, out=None):
    """Whether a slot (x, y, y1, see _slot_runs) seen from the side is a stalk down the body's outer edge, not a slot
    under the hair: one column wide, with the background beside it on one side on every row of the slot (on the
    hair's last row, row y, the hair may go on there, a hair end drawn as a stair step, but not the body), and the body
    beside it on the other on every row of the slot, under the hair (not the head) where the hair's own sheet did not
    show its skin. There the hair's own sheet drew a wider body (a full gown, or a high collar that hid the hair's ends)
    and the hair ends on this body's edge; closed, its outline runs down the back of the body to where it widens again
    (a skirt's flare, a shoulder). op, body: the frame's drawn pixels and its body, before the slots were closed (see
    _steady_slots); shut: the slots the frame closed, which count as the body beside it where the body is beside it
    on some row too (a step's shoulder a row lower, the notch above it closed), and never as the background (a row of
    slots under the hair's end is not a row of stalks); out: the side (-1 left, 1 right) the background must be on,
    else either."""
    if who[y, x] != LAYERS["hair"] or not 0 < x < FW - 1:
        return False
    ys = np.arange(y + 1, y1)
    if under is not None and (under[ys, x, 3] == 255).any():
        return False
    side, air = (body, op) if shut is None else (body | shut, op | shut)
    return any(not air[y + 1:y1, x + d].any() and not body[y, x + d] and side[ys, x - d].all() and body[ys, x - d].any()
               for d in ((-1, 1) if out is None else (out,)))


def _ear_slots(staged, before, opn, bald=None):
    """Draw the root of an ear and the jaw's outline under it where a hairstyle with no sideburn leaves them open.
    Most heads were cut without the jaw's outer column below the ear, which their own sheets hid under a sideburn;
    beside a hairstyle with none, that column is a slot of background between the ear and the cheek, under the head,
    that _close_slots leaves (it closes a single row under the head), while a slot under a lock of the hair beside it
    is closed from the hair's under image, so one side of the jaw had its outline and the other a notch. Such a slot,
    of two rows up to SLOT down to the body and wholly above the chin line, is drawn from the hair's under image
    where the hair's own sheet showed its head, face or skin on some row of it and background on none (the rows it
    does not know carry the row above down), but not in a pocket a hat shuts in (a hood's opening: the gap fill
    closes it, and the hair's own sheet's cheek is not the one worn). It is decided once for the facing, lined up on
    the head: a spot is drawn only where every walk frame leaves background (before and after the slots were closed,
    see _steady_slots) or draws the head, and then in every frame that leaves it background, so a spot a frame draws
    hair, a collar or the body on keeps what the slot closing gave it, and the ear root does not blink as the
    character walks. With no hair (bald: the bare head's tones, seen from the front) there is no under image: a slot
    is drawn where the ear stands beside it, the head again just outside the column on a row of the slot or on the
    two rows above it and the cheek drawn all along it just inside, as the naturally bald heads draw it: the ear's
    root in the base skin on the rows the ear lies beside, the jaw's outline below it on down to the body, up to
    BALD_SLOT rows. staged, before: as in _steady_slots; opn: {c: the hat's open pixels}, which stay open. Returns
    nothing; the drawn pixels are laid as the gap."""
    if len(before) < 2 or (bald is None and any(st[7] is None for st in staged.values())):
        return
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    clear = np.ones(shape, bool)
    root = np.zeros(shape, bool)
    for c, (cv0, who0, slot) in before.items():
        canvas, who, ay, oy, ox, under = staged[c][0], staged[c][1], staged[c][3], staged[c][5], staged[c][6], staged[c][7]
        dy, dx = -oy + _PADY, -ox + _PADX
        # background, before and after the slots were closed, or the head itself (a head whose jaw sways a pixel
        # between walk frames draws there in some of them)
        free = (cv0[..., 3] == 0) & (canvas[..., 3] == 0) | (who0 == LAYERS["head"]) & (who == LAYERS["head"])
        clear &= _shift_mask(free & ~opn[c], dy, dx, shape)
        m = np.zeros((FH, FW), bool)
        # a pocket a hat shuts in beside the cheek (a hood's opening) is left to the gap fill: the hair's own sheet's
        # face there is not the face worn, and drawn from it the cheek would bulge into the hood
        hooded = np.zeros((FH, FW), bool)
        for ys, xs in _components(_enclosed(canvas[..., 3] > 0)):
            piece = np.zeros((FH, FW), bool)
            piece[ys, xs] = True
            if (_grow8(piece) & (who == LAYERS["hat"])).any():
                hooded |= piece
        # a bare head's ear stands higher above the collar than a sideburn's end: its slot may be BALD_SLOT rows
        for x, y, y1 in _slot_runs(canvas, who, ay, {LAYERS["head"]: SLOT if bald is None else BALD_SLOT}):
            if bald is not None:
                # the ear just outside the column, beside the slot or on the two rows above it, and the cheek or
                # the neck drawn all along it just inside (a slit against the cheek, not the open space under an
                # ear that stands out wide)
                out, inn = (x - 1, x + 1) if x < staged[c][4] else (x + 1, x - 1)
                known = (0 <= out < FW and (who[y - 1:y1, out] == LAYERS["head"]).any()
                         and 0 <= inn < FW and (canvas[y + 1:y1, inn, 3] > 0).all())
            else:
                ua = under[y + 1:y1, x, 3]
                known = (ua == 255).any() and not (ua == 128).any()
            if y1 - y - 1 >= 2 and not hooded[y + 1:y1, x].any() and y1 - 1 < ay + CHIN and known:
                m[y + 1:y1, x] = True
        root |= _shift_mask(m, dy, dx, shape)
    root &= clear
    if not root.any():
        return
    for c in before:
        canvas, who, oy, ox, under = staged[c][0], staged[c][1], staged[c][5], staged[c][6], staged[c][7]
        m = _shift_mask(root, oy - _PADY, ox - _PADX) & (canvas[..., 3] == 0)
        ys, xs = np.nonzero(m)
        for y, x in sorted(zip(ys.tolist(), xs.tolist())):
            if bald is not None:
                out = x - 1 if x < staged[c][4] else x + 1
                ear = 0 <= out < FW and who[y, out] == LAYERS["head"]
                canvas[y, x] = (*bald[1 if ear else 3], 255)
            else:
                canvas[y, x] = under[y, x] if under[y, x, 3] == 255 else canvas[y - 1, x]
        who[m] = LAYERS["gap"]


def _back_necks(staged, opn, sk, uncovered=False):
    """Draw the back of the neck where the skull stops short of the collar, seen from behind. The shared skull's back
    view ends in a flat outline a few rows above the collar, where every sheet drew hair over the nape; under no hair
    (or a hair that leaves the nape bare) the rows between the skull and the collar showed the background, and the
    head floated over the shoulders (_close_slots closes a single row under a head). The neck is drawn in the columns
    inside the corners of the skull's flat bottom (at least three), from under the skull down to the collar: the
    skin's outline down each side, the skin's shade in the first row, the skull's own colour under it. Only where
    every such column of the frame runs from under the skull through background (two rows up to SLOT) onto the body,
    a collar, a closed slot or the root of the neck a head sheet drew at the collar (a column the neck or the hair
    already fills is left), and only where every walk frame
    of the facing does, so the neck does not blink as the character walks; not on the hat's open pixels. The root of
    the neck the body or a head sheet drew at the collar is capped with the skin's outline (the shadow the hair cast
    there): in the neck's inner columns, such a cap of one or two rows between the neck drawn and light skin under
    it is drawn as the neck, or it would cross the neck as a seam; decided once for the facing, lined up on the head
    (a spot some walk frame finds such a cap at and every walk frame shows the cap or light skin
    at). staged: as in _steady_slots; opn: {c: the hat's open pixels}; sk: the skin map. Returns whether the nape geometry fits in every frame. The drawn
    pixels are laid as the gap, so a pixel the hair's own sheet showed as background is opened again on its own look."""
    # Before hair and hats, a single-row gap or a frame already meeting the collar is valid.
    if not staged:
        return False
    shade = np.array(sk.get(SKIN[2], SKIN[2]) + (255,), np.uint8)
    skin = tuple(sk.get(SKIN[1], SKIN[1]))
    ends = (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"], LAYERS["gap"], LAYERS["head"])
    plans = {}
    for c, st in staged.items():
        canvas, who, ay, ax = st[0], st[1], st[3], st[4]
        head = who == LAYERS["head"]
        if not head[:, ax].any():
            return False
        # (the skull's bottom is the end of the topmost run of the head in each column: some head sheets drew the
        # root of the neck at the collar too, a few rows lower, under the hair)
        low = []
        for x in range(FW):
            ys = np.nonzero(head[:, x])[0]
            y = int(ys[0]) if len(ys) else -1
            while 0 <= y < FH - 1 and head[y + 1, x]:
                y += 1
            low.append(y)
        hb = low[ax]
        xl = xr = ax
        while xl > 0 and low[xl - 1] == hb:
            xl -= 1
        while xr < FW - 1 and low[xr + 1] == hb:
            xr += 1
        if xr - xl < 4 or hb + 1 >= FH:
            return False
        runs = []
        for x in range(xl + 1, xr):
            y1 = hb + 1
            while y1 < FH and canvas[y1, x, 3] == 0:
                y1 += 1
            if y1 == hb + 1:
                continue
            # (a single row is enough above the head's own neck root, which reaches up nearer the skull)
            short = 1 if uncovered or (y1 < FH and who[y1, x] == LAYERS["head"]) else 2
            if y1 >= FH or y1 - hb - 1 > SLOT or y1 - hb - 1 < short or who[y1, x] not in ends:
                return False
            runs.append((x, y1))
        if not runs and not uncovered:
            return False
        plans[c] = (xl, xr, hb, runs)
    outline = [_pack(sk.get(s, s)) for s in SKIN[3:]]
    light = [_pack(sk.get(s, s)) for s in SKIN[:3]]
    shape = (PH + 2 * _PADY, PW + 2 * _PADX)
    found, fits, caps = np.zeros(shape, bool), np.ones(shape, bool), {}
    for c, (xl, xr, hb, runs) in plans.items():
        canvas, who, ax, oy, ox = staged[c][0], staged[c][1], staged[c][4], staged[c][5], staged[c][6]
        edge, inner = canvas[hb, ax].copy(), canvas[hb - 1, ax].copy()
        first = shade if tuple(int(v) for v in inner[:3]) == skin else inner
        m = np.zeros((FH, FW), bool)
        for x, y1 in runs:
            for y in range(hb + 1, y1):
                if opn[c][y, x]:
                    continue
                canvas[y, x] = edge if x in (xl + 1, xr - 1) else first if y == hb + 1 else inner
                m[y, x] = True
        who[m] = LAYERS["gap"]
        # the outline cap of the neck's root at the collar (the shadow the hair cast there), one or two rows between
        # the neck drawn and light skin under it, in the neck's inner columns; drawn as the neck where some frame finds
        # it and every frame shows there the cap or light skin
        key = np.where(canvas[..., 3] == 255, _pack_img(canvas), -1)
        root = np.isin(who, (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"], LAYERS["head"])) & np.isin(key, outline)
        lit = np.isin(key, light)
        cap = np.zeros((FH, FW), bool)
        for x, y1 in runs:
            y = y1
            while x not in (xl + 1, xr - 1) and y < FH and y - y1 < 2 and root[y, x] and not opn[c][y, x]:
                y += 1
            if y1 < y < FH and lit[y, x]:
                cap[y1:y, x] = True
        caps[c] = (cap, inner)
        found |= _shift_mask(cap, -oy + _PADY, -ox + _PADX, shape)
        fits &= _shift_mask(cap | lit, -oy + _PADY, -ox + _PADX, shape)
    for c, (cap, inner) in caps.items():
        canvas, who, oy, ox = staged[c][0], staged[c][1], staged[c][5], staged[c][6]
        m = _shift_mask(found & fits, oy - _PADY, ox - _PADX) & cap
        canvas[m] = inner
        who[m] = LAYERS["gap"]
    return True


def _flare_back_necks(staged, opn):
    """Flare the base of a generated rear neck into a sufficiently wide collar."""
    plans = []
    landing = (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"])
    gap = LAYERS["gap"]
    for c, (canvas, who, _, ay, ax, *_) in staged.items():
        if not 4 <= ax < FW - 4:
            return
        ys = [y for y in range(max(1, ay - 1), min(FH - 1, ay + 7))
              if np.all(who[y, ax - 3:ax + 4] == gap)]
        if len(ys) < 2 or ys[-1] != ys[-2] + 1:
            return
        y = ys[-1]
        sides = [ax - 4, ax + 4]
        if (canvas[y, sides, 3].any() or opn[c][y, sides].any()
                or not np.isin(who[y + 1, sides], landing).all()
                or not np.isin(who[y + 1, ax - 3:ax + 4], landing).all()):
            return
        plans.append((canvas, who, y, ax, sides))
    for canvas, who, y, ax, sides in plans:
        edges = [ax - 3, ax + 3]
        canvas[y, sides] = canvas[y, edges]
        canvas[y, edges] = canvas[y, [ax - 2, ax + 2]]
        who[y, sides] = gap


def _pack(rgb):
    """An (r, g, b) colour as one int (see _pack_img)."""
    return (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])


def _pack_img(img):
    """The colours of an RGB(A) image as ints, (r << 16) | (g << 8) | b."""
    a = img[..., :3].astype(np.int64)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


BAND_PX = 3         # the narrowest band _close_hidden_slots closes under a hat


def _close_hidden_slots(canvas, who, under, ay, hidden):
    """Close the slot a hat leaves above the collar where its allow mask hid all of a short hair's lower edge under
    it (a cap, a straw hat, a soft hat seen from behind on hair that ends at the nape): without the hat the hair
    goes on down to the body there (see _close_slots), with it a band of background showed between the brim and the
    collar, and the hat seemed to float over the neck. The slot is closed from the hidden hair's own lower edge, as
    it would be without the hat, but only below the hat (where the hidden hair ends under it) and only over
    background: a hat whose sheet shows the neck under it shows the neck. hidden: the hair as pasted before the allow
    mask, where the mask hid it. Returns the mask of filled pixels."""
    filled = np.zeros((FH, FW), bool)
    hm = hidden[..., 3] > 0
    if not hm.any():
        return filled
    cv = canvas.copy()
    wh = who.copy()
    cv[hm] = hidden[hm]
    wh[hm] = LAYERS["hair"]
    for x, y, y1 in _slot_runs(cv, wh, ay, {LAYERS["hair"]: SLOT}):
        if who[y, x] != LAYERS["hat"] or not hm[y, x] or canvas[y + 1:y1, x, 3].any():
            continue
        if _close_run(cv, wh, under, x, y, y1):
            canvas[y + 1:y1, x] = cv[y + 1:y1, x]
            filled[y + 1:y1, x] = True
    for ys, xs in _components(filled):
        # a band, or the corner of one beside the collar, not a pinhole: a slot a column or two wide with the hat
        # and the body all round it (under a veil that hangs to the collar) is closed with what is beside it (see
        # _steady_slots), and the hidden hair's colour there would be a speck
        if len(set(xs.tolist())) >= BAND_PX:
            continue
        piece = np.zeros((FH, FW), bool)
        piece[ys, xs] = True
        ring = _grow8(piece) & ~piece
        if (canvas[..., 3][ring] > 0).all():
            canvas[ys, xs] = 0
            filled[ys, xs] = False
    return filled


def _slot_runs(canvas, who, ay, reach):
    """The slots of a frame (see _close_slots), column by column from the top: (x, y, y1) with y the last row of the
    hair or head and y1 the first of the body under it, at most reach[layer of y] rows of background between."""
    op = canvas[..., 3] > 0
    body = np.isin(who, (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"]))
    lo, hi = max(1, ay - 4), min(FH - 1, ay + CHIN + 10)
    runs = []
    for x in range(FW):
        y = lo
        while y < hi:
            if who[y, x] not in reach or op[y + 1, x]:
                y += 1
                continue
            y1 = y + 1
            while y1 < FH and not op[y1, x]:
                y1 += 1
            if y1 <= hi and y1 - y - 1 <= reach[who[y, x]] and body[y1, x]:
                runs.append((x, y, y1))
            y = y1
    return runs


def _close_run(canvas, who, under, x, y, y1):
    """Close one slot (see _slot_runs) in column x, from the hair or head at row y down to the body at row y1.
    Returns False, closing nothing, where the hair's own sheet showed background there."""
    ys = np.arange(y + 1, y1)
    ua = under[ys, x, 3] if under is not None and who[y, x] == LAYERS["hair"] else np.zeros(len(ys), np.uint8)
    if (ua == 128).any():
        return False
    if (ua == 255).any():
        for yy, a in zip(ys, ua):
            canvas[yy, x] = under[yy, x] if a == 255 else canvas[yy - 1, x]
    else:
        # the lower edge (its outline) moves down to the body, the shade above the edge fills in
        edge = canvas[y, x].copy()
        canvas[y:y1 - 1, x] = canvas[y - 1, x] if who[y - 1, x] == who[y, x] else edge
        canvas[y1 - 1, x] = edge
    return True


def _unclose_edge(canvas, who, before, x, ys):
    """Put back the outline the slot closing moved down (see _close_run) where a closed slot opens again, in column x
    on rows ys (the own look's background, a lock's end down the body's outer edge, see _edge_bars). Closed, the
    hair's or the head's last row above the slot took the shade above it and its outline went on down to the body;
    opened, the lock or the chin ends where it was drawn, in its outline (a chin's tip, a lock's end), not in that
    shade. Where closed rows stay above the opened ones (a lock a row longer in another walk frame), the lowest of
    them is the end, in the outline. before: (canvas, who) before the slots were closed."""
    cv0, who0 = before[0], before[1]
    ys = np.asarray(ys, int)
    for yt in ys[np.r_[True, np.diff(ys) > 1]] if len(ys) else ():
        y = yt - 1
        while y > 0 and who[y, x] == LAYERS["gap"] and cv0[y, x, 3] == 0:
            y -= 1
        if (yt < 2 or y < 1 or who[y, x] not in (LAYERS["hair"], LAYERS["head"]) or who0[y, x] != who[y, x]
                or who0[y - 1, x] != who[y, x] or cv0[y + 1, x, 3] or (canvas[y, x] == cv0[y, x]).all()
                or (canvas[y, x] != cv0[y - 1, x]).any() or (canvas[yt - 1, x] != canvas[y, x]).any()):
            continue
        canvas[yt - 1, x] = cv0[y, x]


PEEK_CRUMB, PEEK_NEAR = 2, 3     # the largest crumb of a dropped band that goes with it, and how near it lies


def _drop_peeks(hat, allow, who, oy, ox, bridged=None, cx=None):
    """The hat frame without the pieces that its own sheet showed only between strands of hair (128 in its allow
    mask: a headband seen through the fringe) where the hair now drawn does not lie around them: on another
    hairstyle such a piece would float on the forehead or over an eye. A crumb of such a band (PEEK_CRUMB px or
    fewer) that the new hair happens to lie round goes too when a piece of it that went lies within PEEK_NEAR px:
    alone it reads as a speck in the hair. who: the layer of each frame pixel so far. bridged: the hat's pixels
    its own sheet drew its hair over and a patch bridged (overrides.json "under_own_hair_px"): a piece touching such
    a bridge is part of a band the patch drew whole for other hairs, and stays with it under any hair or none, in
    every facing alike (judged by the hair round it, the band went in front under a fringe parted over the forehead
    and stayed in the side views, so it showed only as the figure turned). Where the head worn has nothing under
    such a band, compose clips it (see _band_bed). cx: seen from the front or behind, the head's centre column (head
    space): a piece the hair round it would drop, but which touches the hair, stays when its mirror piece stays (a
    pair of clips at the temples, one a pixel further inside the hairstyle's edge than the other, is kept or dropped
    as a pair, or the front is lopsided)."""
    if allow is None:
        return hat
    pk = (allow == 128) & (hat[..., 3] > 0)
    if bridged is not None and pk.any():
        both = pk | (bridged & (hat[..., 3] > 0))
        pk = np.zeros(pk.shape, bool)
        for ys, xs in _components(both, diag=True):
            if (allow[ys, xs] == 128).any() and not bridged[ys, xs].any():
                pk[ys, xs] = True
    if not pk.any():
        return hat
    hat = hat.copy()
    op = hat[..., 3] > 0
    hair = who == LAYERS["hair"]
    gone = np.zeros(pk.shape, bool)
    pieces, keep, touch = list(_components(pk, diag=True)), [], []
    for ys, xs in pieces:
        piece = np.zeros(pk.shape, bool)
        piece[ys, xs] = True
        p = np.pad(piece, 1)
        ring = (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & ~op
        ry, rx = np.nonzero(ring)
        ty, tx = ry + oy, rx + ox
        ok = (ty >= 0) & (ty < FH) & (tx >= 0) & (tx < FW)
        n = int(hair[ty[ok], tx[ok]].sum())
        keep.append(n >= 0.5 * len(ry))
        touch.append(n > 0)
    if cx is not None:
        # (the mirror piece: a piece the hair keeps that the mirrored spots lie on, for half of them or more)
        held = np.zeros(pk.shape, bool)
        for (ys, xs), k in zip(pieces, keep):
            if k:
                held[ys, xs] = True
        for i, (ys, xs) in enumerate(pieces):
            if keep[i] or not touch[i]:
                continue
            my, mx = ys, 2 * cx - xs
            ok = (mx >= 0) & (mx < pk.shape[1])
            if ok.any() and held[my[ok], mx[ok]].sum() * 2 >= len(ys):
                keep[i] = True
    for (ys, xs), k in zip(pieces, keep):
        if not k:
            hat[ys, xs] = 0
            gone[ys, xs] = True
    if gone.any():
        # the end of a band whose middle went, kept only because the new hair lies round that end
        gy, gx = np.nonzero(gone)
        for ys, xs in _components(pk & ~gone, diag=True):
            if len(ys) <= PEEK_CRUMB and np.maximum(np.abs(gy[:, None] - ys[None]),
                                                    np.abs(gx[:, None] - xs[None])).min() <= PEEK_NEAR:
                hat[ys, xs] = 0
    return hat


def _band_bed(hat, allow, bridged, bed):
    """The pixels of a hat frame that a band bridged for other hairs (see _drop_peeks) lays on the head: its pieces
    joined to a bridge, and the hat's pixels its own sheet draws lying on its own hair (bed: that hair's frame; a
    band's ends turned up round a bushy hairstyle). Cut from that hairstyle, the band keeps its width: on a head with
    nothing under those pixels (past a bald skull, a slicker hairstyle's edge) they would hang in the air, and compose
    clips them there. What the own sheet draws hanging free of its hair (a headband's tails) is not among them."""
    op = hat[..., 3] > 0
    out = op & bed if bed is not None else np.zeros(op.shape, bool)
    both = op & (bridged | (allow == 128))
    for ys, xs in _components(both, diag=True):
        if bridged[ys, xs].any():
            out[ys, xs] = True
    return out


def _band_air(hat, bed, who, oy, ox):
    """The pixels of a band's bed (see _band_bed) with nothing under them in a frame (who: the layers drawn before the
    hat), piece by 8-connected piece: (clip, root). A piece is clipped unless taking it away would cut the hat in two:
    then it is the root of a piece the own sheet draws hanging from the band (a headband's knot and tail seen from the
    side), and it stays, or the tail would float apart from the band."""
    op = hat[..., 3] > 0
    clip, root = np.zeros(op.shape, bool), np.zeros(op.shape, bool)
    ys, xs = np.nonzero(bed & op)
    ty, tx = ys + oy, xs + ox
    ok = (ty >= 0) & (ty < FH) & (tx >= 0) & (tx < FW)
    air = ~ok
    air[ok] = who[ty[ok], tx[ok]] == 0
    if not air.any():
        return clip, root
    mask = np.zeros(op.shape, bool)
    mask[ys[air], xs[air]] = True
    n = len(_components(op, diag=True))
    for ys, xs in _components(mask, diag=True):
        rest = op.copy()
        rest[ys, xs] = False
        m = len(_components(rest, diag=True))
        if m > n:
            root[ys, xs] = True
        else:
            clip[ys, xs] = True
            op, n = rest, m
    return clip, root


SETTLE_PX, SETTLE_DROP = 12, 3     # the largest hat piece _settle moves, and the furthest it drops it


def _settle(canvas, hat_op, ay, oy, ox):
    """A small piece of a hat left in the air above the head, a pixel or three clear of the rest of the sprite: the
    points of a crown drawn standing on a taller hood or a fuller hairstyle than this one, seen from behind. It drops
    straight down until it stands on what is under it, or failing that touches it at a corner. The hat's pieces in
    the air drop all together or not at all: if any of them is too big to move or too far off to reach anything (a
    mage's antennae, the one a pixel bigger than its twin), the hat stands free of the hair there, as its own sheet
    draws it, and its twin dropped alone would sit lopsided. Only plans the drops (see _steady_settle): returns
    {piece: drop}, each piece a tuple of its head-space (y, x) pixels, or None where the pieces stay in the air."""
    op = canvas[..., 3] > 0
    plan = {}
    for ys, xs in _components(op, diag=True):
        if not hat_op[ys, xs].all() or ys.max() > ay + CHIN:
            continue
        if len(ys) > SETTLE_PX:
            return None
        rest = np.pad(op, 1)
        rest[ys + 1, xs + 1] = False
        on, touch = None, None
        for k in range(1, SETTLE_DROP + 1):
            ny = ys + k
            if ny.max() + 1 >= canvas.shape[0]:
                break
            if touch is None and any(rest[ny + 1 + dy, xs + 1 + dx].any() for dy in (-1, 0, 1) for dx in (-1, 1)):
                touch = k
            if rest[ny + 2, xs + 1].any():
                on = k
                break
        k = on or touch
        if not k:
            return None
        plan[tuple(zip((ys - oy).tolist(), (xs - ox).tolist()))] = k
    return plan


def _steady_settle(plans, stands):
    """The drops _settle plans in the standing frames, for every walk frame of the facing: the hat is the same in all
    of them, but the hair under it sways in a step, and a piece dropped frame by frame would rise and fall as the
    character walks (a crown's point resting on a lock in one frame and not the next). A piece either standing frame
    drops drops in all of them, by the least drop found; none drops if a standing frame keeps the pieces in the air."""
    out = {}
    for c in stands:
        p = plans.get(c, {})
        if p is None:
            return {}
        for piece, k in p.items():
            out[piece] = min(k, out.get(piece, k))
    return out


def _seat_floating_crown(staged, below_hat, facing):
    """Seat unsupported crown ornaments on the scalp with one offset per facing."""
    pieces = {}
    needs_seat = False
    for c, (canvas, who, _, ay, _, *_) in staged.items():
        crown = who == LAYERS["hat"]
        if not crown.any():
            return
        scalp = (canvas[..., 3] > 0) & ~crown
        scalp[ay - 2:] = False
        near = _grow8(scalp)
        components = _components(crown, diag=True)
        needs_seat |= any(not near[ys, xs].any() for ys, xs in components)
        original = canvas[..., 3] > 0
        base = original.copy()
        base[crown] = below_hat[c][0][..., 3][crown] > 0
        pieces[c] = (components, np.nonzero(crown), scalp, near, ay, base, _enclosed(original))
    if not needs_seat:
        return

    side = -1 if facing == LEFT else 1 if facing == RIGHT else 0
    shifts = {(dy, side * shift) for dy in range(8) for shift in range(9)} - {(0, 0)}
    for dy, dx in sorted(shifts, key=lambda move: (move[0] + abs(move[1]), abs(move[1]))):
        valid = True
        for components, (ys, xs), scalp, near, ay, base, holes in pieces.values():
            y, x = ys + dy, xs + dx
            if y.max() >= ay - 1 or x.min() < 0 or x.max() >= FW or scalp[y, x].sum() < 3:
                valid = False
                break
            if not all(near[py + dy, px + dx].any() for py, px in components):
                valid = False
                break
            trial = base.copy()
            trial[y, x] = True
            fresh = _enclosed(trial) & ~holes
            if any(len(yy) > 2 for yy, _ in _components(fresh)):
                valid = False
                break
        if not valid:
            continue
        for c, (_, (ys, xs), *_) in pieces.items():
            canvas, who = staged[c][:2]
            before, before_who, _ = below_hat[c]
            pixels = canvas[ys, xs].copy()
            canvas[ys, xs], who[ys, xs] = before[ys, xs], before_who[ys, xs]
            canvas[ys + dy, xs + dx], who[ys + dy, xs + dx] = pixels, LAYERS["hat"]
        return


def _bald_crown_shift(hats, skulls, facing, cy, offsets):
    """The move (dy, dx) in head space that seats a crown on the bald skull (see _seat_floating_crown), found before
    the walk frames are drawn: seated only after them, a crown standing above the frame's top on a body that carries
    the head high has lost its top rows to the clip and its side points to the clip of crumbs at the frame's edge,
    and only its middle point is seated. The same moves are tried in the same order against the skull alone, in
    head space (rows above the chin's two, as there); hats, skulls: {c: head-space alpha of the hat and of the head
    (with the face) in each walk frame}; offsets: {c: (oy, ox)}. None when every piece already rests on the skull or
    no move seats them all."""
    pieces = {}
    needs_seat = False
    for c, crown in hats.items():
        if not crown.any():
            return None
        scalp = skulls[c] & ~crown
        scalp[cy - 2:] = False
        near = _grow8(scalp)
        components = _components(crown, diag=True)
        needs_seat |= any(not near[ys, xs].any() for ys, xs in components)
        pieces[c] = (components, np.nonzero(crown), scalp, near, skulls[c], _enclosed(skulls[c] | crown))
    if not needs_seat:
        return None
    side = -1 if facing == LEFT else 1 if facing == RIGHT else 0
    shifts = {(dy, side * shift) for dy in range(8) for shift in range(9)} - {(0, 0)}
    for dy, dx in sorted(shifts, key=lambda move: (move[0] + abs(move[1]), abs(move[1]))):
        valid = True
        for c, (components, (ys, xs), scalp, near, base, holes) in pieces.items():
            y, x = ys + dy, xs + dx
            ox = offsets[c][1]
            if (y.max() >= cy - 1 or x.min() < 0 or x.max() >= PW or x.min() + ox < 0 or x.max() + ox >= FW
                    or scalp[y, x].sum() < 3):
                valid = False
                break
            if not all(near[py + dy, px + dx].any() for py, px in components):
                valid = False
                break
            trial = base.copy()
            trial[y, x] = True
            fresh = _enclosed(trial) & ~holes
            if any(len(yy) > 2 for yy, _ in _components(fresh)):
                valid = False
                break
        if valid:
            return dy, dx
    return None


HAT_TOP_KEEP = 2     # a squashed hat's top rows (its outline and the row under it) kept whole (see _squash_rows)
HAT_SQUASH_COST = 2  # the most pixels a row taken out of a hat may differ from the row beside it, per walk frame


def _squash_rows(hats, below, k):
    """The head-space rows taken out of a hat that would rise k rows past the frame's top on the body worn, so that it
    fits whole: its top outline is drawn, not cut flat, and the cut no longer depends on how high the body carries the
    head. Only rows of the hat's crown above the skull (below: the head's top row in the facing), under its top
    HAT_TOP_KEEP rows, are taken: one at a time, each the row most like a row beside it (the fewest pixels differing
    from it, summed over the walk frames: a run of like rows in a chef's puff or a cap's crown loses one of them
    unseen), and none differing from both rows beside it by more than HAT_SQUASH_COST pixels a walk frame (a row of a
    cone, a dome or an ornament: taken out, the shape breaks); on a tie the one farthest from the rows already taken,
    then the lowest. The same rows in every walk frame of the facing, so the hat does not change shape as the
    character walks. hats: {c: head-space RGBA of the hat in each walk frame}. Returns the rows taken (original
    head-space rows), fewer than k when the crown has no more."""
    frames = [h.astype(np.int64) for h in hats.values()]
    ops = [h[..., 3] > 0 for h in frames]
    tops = [np.flatnonzero(o.any(1)) for o in ops]
    if not any(t.size for t in tops):
        return []
    top = min(int(t[0]) for t in tops if t.size)
    rows = list(range(frames[0].shape[0]))      # the original row each current row holds
    taken = []
    for _ in range(k):
        best = None
        for i in range(top + HAT_TOP_KEEP + len(taken), min(below + len(taken), len(rows) - 1)):
            y = rows[i]
            if y >= below:
                break
            cost = 0
            for h, o in zip(frames, ops):
                def differ(a, b):
                    return int(((o[a] != o[b]) | (o[a] & o[b] & (h[a, :, :3] != h[b, :, :3]).any(-1))).sum())
                cost += min(differ(i, i - 1), differ(i, i + 1))
            if cost > HAT_SQUASH_COST * len(frames):
                continue
            spread = min((abs(y - t) for t in taken), default=0)
            key = (cost, -spread, -y)
            if best is None or key < best[0]:
                best = (key, i)
        if best is None:
            break
        i = best[1]
        taken.append(rows[i])
        for n, (h, o) in enumerate(zip(frames, ops)):
            frames[n] = np.concatenate([np.zeros_like(h[:1]), h[:i], h[i + 1:]])
            ops[n] = np.concatenate([np.zeros_like(o[:1]), o[:i], o[i + 1:]])
        rows = [-1] + rows[:i] + rows[i + 1:]
    return sorted(taken)


def _squash_map(a, taken, fill):
    """A head-space frame (or a band of them, rows first) with the rows taken out (see _squash_rows): what lay above
    each comes down a row, the rows freed at the top filled with fill."""
    out = np.full_like(a, fill)
    keep = [y for y in range(a.shape[0]) if y not in taken]
    out[a.shape[0] - len(keep):] = a[keep]
    return out


def _sheet_clip(lib, meta, r):
    """The head-space row a part's own sheet already cut it at in facing r (the clip in compose, on that sheet's body):
    a part rising past the frame's top no higher than there is drawn as its sheet drew it, cut flat. 0 when the
    sheet's body is not known."""
    b = lib.base("body", meta["source"][:-4])
    if not b:
        return 0
    a = lib.parts["body"][b]["anchors"]
    return lib.canon[r][0] - min(a[r][c][0] for c in range(COLS))


def _top_outline(hats, clip):
    """A hat (or hair) still rising past the frame's top after _squash_rows is cut at head-space row clip (see
    compose): its new top row there, where the part went on above it, is drawn in the part's top outline colour (the
    colour it draws most where nothing of it lies above, in the facing), so the top reads as an edge, not a slice.
    hats: {c: head-space RGBA of the part in each walk frame}, changed in place; the same in every walk frame."""
    tally = {}
    for h in hats.values():
        op = h[..., 3] > 0
        edge = op.copy()
        edge[1:] &= ~op[:-1]
        for col in map(tuple, h[edge][:, :3].tolist()):
            tally[col] = tally.get(col, 0) + 1
    if not tally or clip < 1:
        return
    ink = max(sorted(tally), key=tally.get)
    for h in hats.values():
        row = (h[clip, :, 3] > 0) & (h[clip - 1, :, 3] > 0)
        h[clip, row, :3] = ink


def _sheet_floor(lib, meta, r):
    """The head-space row of the frame's last row on a part's own sheet in facing r (its lowest over the walk frames):
    a part reaching no lower than there was never cut by the frame's bottom on its own sheet. PH when the sheet's
    body is not known."""
    b = lib.base("body", meta["source"][:-4])
    if not b:
        return PH
    a = lib.parts["body"][b]["anchors"]
    return FH - 1 - max(a[r][c][0] for c in range(COLS)) + lib.canon[r][0]


def _tail_end(hairs, floors):
    """Hair hanging past the frame's bottom is cut at head-space row floors[c] in walk frame c (see compose): its last
    row there, where the hair went on below it, is drawn in the hair's bottom outline colour (the colour it draws
    most where nothing of it lies below, in the facing), so a long tail reads as ending, not as a slice.
    hairs: [{c: head-space RGBA of the hair, or of its layer behind the body, in each walk frame}], changed in place."""
    tally = {}
    for part in hairs:
        for h in part.values():
            op = h[..., 3] > 0
            edge = op.copy()
            edge[:-1] &= ~op[1:]
            for col in map(tuple, h[edge][:, :3].tolist()):
                tally[col] = tally.get(col, 0) + 1
    if not tally:
        return
    ink = max(sorted(tally), key=tally.get)
    for part in hairs:
        for c, h in part.items():
            row = floors[c]
            if 0 <= row < h.shape[0] - 1:
                cut = (h[row, :, 3] > 0) & (h[row + 1, :, 3] > 0)
                h[row, cut, :3] = ink


def _moved(a, dy, dx, fill):
    """A frame moved down dy rows and across dx columns, what it leaves behind filled with fill."""
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    out[dy:, max(dx, 0):w + min(dx, 0)] = a[:h - dy, max(-dx, 0):w - max(dx, 0)]
    return out


def _seat_floating_ornaments(staged, below_hat):
    """Fit each detached ornament independently, preserving the same fit on every step. A piece sharing an edge with
    the scalp in every walk frame is seated; one meeting it only at a corner stands off it by a pixel of air, and is
    fitted like a detached one. So is one that touches it but runs beside it a pixel off for STANDOFF_ROWS rows or
    more in a walk frame (a ribbon meeting a narrower skull only at its tip)."""
    frames = {}
    for c, (canvas, who, _, ay, ax, oy, ox, *_) in staged.items():
        hat = who == LAYERS["hat"]
        scalp = np.isin(who, (LAYERS["head"], LAYERS["hair"])) & (np.arange(FH)[:, None] < ay)
        islands = sorted(_components(hat, diag=True), key=lambda pos: (pos[1].mean(), pos[0].mean()))
        frames[c] = (canvas, who, scalp, _grow4(scalp), islands, ax, oy, ox)
    counts = {len(frame[4]) for frame in frames.values()}
    if len(counts) != 1:
        return
    for piece in range(counts.pop()):
        normalized = [(islands[piece][0].mean() - oy, islands[piece][1].mean() - ox)
                      for _, _, _, _, islands, _, oy, ox in frames.values()]
        if np.ptp(normalized, axis=0).max() > 2:
            continue
        if all(near[islands[piece]].any() and _stands_off(*islands[piece], canvas[..., 3] > 0, scalp, ax) < STANDOFF_ROWS
               for canvas, _, scalp, near, islands, ax, *_ in frames.values()):
            continue
        _, _, _, _, islands, ax, *_ = next(iter(frames.values()))
        toward = 1 if islands[piece][1].mean() < ax else -1
        shifts = [(dy, toward * dx) for dy in range(-2, 7) for dx in range(7) if dy or dx]
        shifts.sort(key=lambda move: (abs(move[0]) + abs(move[1]), abs(move[0]), move))
        for dy, dx in shifts:
            for _, who, scalp, _, frame_parts, *_ in frames.values():
                ys, xs = frame_parts[piece]
                y, x = ys + dy, xs + dx
                if y.min() < 0 or y.max() >= FH or x.min() < 0 or x.max() >= FW:
                    break
                other_hats = who == LAYERS["hat"]
                other_hats[ys, xs] = False
                if not scalp[y, x].any() or other_hats[y, x].any() or (who[y, x] == LAYERS["face"]).any():
                    break
            else:
                for c, (canvas, who, _, _, frame_parts, *_) in frames.items():
                    ys, xs = frame_parts[piece]
                    before, before_who, _ = below_hat[c]
                    pixels = canvas[ys, xs].copy()
                    canvas[ys, xs], who[ys, xs] = before[ys, xs], before_who[ys, xs]
                    canvas[ys + dy, xs + dx], who[ys + dy, xs + dx] = pixels, LAYERS["hat"]
                break


def _trim_disconnected_hat_hair(canvas, who, unmasked, whole=None, held=None):
    """Drop a dangling tip when hair formerly joined to it is hidden by the worn hat.

    Seen from the side, in a step, a tip lying in part where the standing frames keep hair (``held``: their hair,
    lined up on the head and grown by two pixels) is a tail the step swings out: rather than go, it gets back the
    hidden hair in the air that joins it to the hat (``whole``: the hair before the mask), when that is no larger
    than the tip, so it hangs from the hat as drawn.
    """
    disconnected = [points for points in _components(canvas[..., 3] > 0, diag=True)
                    if (who[points] == LAYERS["hair"]).all() and unmasked[points].all()]
    if not disconnected:
        return
    for ys, xs in _components(unmasked, diag=True):
        if not (who[ys, xs] == LAYERS["hat"]).any():
            continue
        piece = np.zeros(unmasked.shape, bool)
        piece[ys, xs] = True
        for tip in disconnected:
            if piece[tip].all() and (piece & (who == LAYERS["hair"])).sum() > len(tip[0]):
                if held is not None and held[tip].any():
                    hung = False
                    link = np.zeros(unmasked.shape, bool)
                    link[tip] = True
                    for ly, lx in _components(link | (unmasked & (who == 0)), diag=True):
                        if link[ly, lx].any():
                            root = np.zeros(unmasked.shape, bool)
                            root[ly, lx] = True
                            root &= ~link
                            if root.any() and root.sum() <= len(tip[0]) and (
                                    _grow8(root) & (who == LAYERS["hat"])).any():
                                canvas[root], who[root] = whole[root], LAYERS["hair"]
                                hung = True
                    if hung:
                        continue
                canvas[tip], who[tip] = 0, 0


def _fit_bald_hat_rim(staged, facing):
    """Take up narrow air between a cap's front rim and the exposed forehead."""
    if facing not in (LEFT, RIGHT):
        return
    to_face = 1 if facing == LEFT else -1
    plans = []
    for canvas, who, _, ay, ax, *_ in staged.values():
        rows = []
        for y in range(max(0, ay - 10), max(0, ay - 2)):
            head = np.flatnonzero(who[y] == LAYERS["head"])
            if not head.size:
                continue
            edge = int(head[0] if facing == LEFT else head[-1])
            for distance in range(1, 5):
                rim = edge - distance * to_face
                if not 0 <= rim < FW:
                    break
                if who[y, rim]:
                    if distance > 1 and who[y, rim] == LAYERS["hat"]:
                        rows.append((y, rim, edge))
                    break
        # An isolated notch at a brim tip is part of the hat's shape. Closing
        # a run of facing edges keeps a hood fitted through the whole walk.
        rows = [(y, rim, edge) for y, rim, edge in rows
                if any(abs(y - other_y) == 1 and abs(edge - other_edge) <= 1
                       for other_y, _, other_edge in rows)]
        if not rows:
            return
        plans.append((canvas, who, rows))
    for canvas, who, rows in plans:
        for y, rim, edge in rows:
            gap = slice(min(rim, edge) + 1, max(rim, edge))
            canvas[y, gap] = canvas[y, rim]
            who[y, gap] = LAYERS["hat"]


BAND_END_PX = 16    # the largest band end past a bald skull's outline that is cut back (see _clip_bald_band_ends): a
                    # circlet's back end with the pendants hanging from it is as large as 15 px, and left on while
                    # the front end goes, the circlet is lopsided


def _clip_bald_band_ends(staged, below_hat):
    """On the bald head, cut back the ends of a band its own sheet wrapped round a fuller hairstyle (a headband, a
    circlet, a tiara's band), standing out past the skull's outline over the air. A band row is one where the hat
    lies over the skull's whole width, from its outline on one side to the other (what the frame drew before the
    hat: the head, and the face in front; bows or flowers at its two sides are no band), below rows where the head
    still shows: a cap or a crown that covers the skull's top has none. What the
    hat draws over the air more than a pixel past the skull there (a band wraps round the head, so it stands out by
    its own thickness) goes, with what it joins over the air out there above the band or below it down to the
    head's anchor row (an end turned up or down round the missing hair), when it lies in a band row or a row next to one
    (a ring drawn rising from the band at one end): each such end no larger than BAND_END_PX, and none whose taking away
    would cut the hat in two (the root of a knot and tail its own sheet hangs from the band's end, seen from the
    side). Decided in head space, only where every walk frame of the facing agrees, so the band does not blink as the
    character walks. Where an end was cut, the band's outermost pixel left in that row takes the colour its own end
    (the outermost pixel cut) was drawn in. staged: as in _steady_slots; below_hat: {c: what the hat was drawn over}."""
    found = {}
    for c, st in staged.items():
        canvas, who, ay, oy, ox = st[0], st[1], st[3], st[5], st[6]
        before_who = below_hat[c][1]
        skull = np.isin(before_who, (LAYERS["head"], LAYERS["face"]))
        hat = who == LAYERS["hat"]
        head_now = who == LAYERS["head"]
        spans = {}
        for y in range(min(ay, FH)):
            xs = np.flatnonzero(skull[y])
            if xs.size >= 3 and hat[y, xs[0]:xs[-1] + 1].all() and head_now[:y, xs[0]:xs[-1] + 1].any():
                spans[y] = (int(xs[0]), int(xs[-1]))
        if not spans:
            return
        rows = sorted(spans)
        out = np.zeros((FH, FW), bool)
        seeds = np.zeros((FH, FW), bool)
        for y in range(0, min(FH, ay)):
            left, right = spans[min(rows, key=lambda row: abs(row - y))]
            xs = np.arange(FW)
            out[y] = hat[y] & (before_who[y] == 0) & ((xs < left - 1) | (xs > right + 1))
            if y in spans or y - 1 in spans or y + 1 in spans:
                seeds[y] = out[y]
        op = canvas[..., 3] > 0
        n = len(_components(op, diag=True))
        cut = set()
        for ys, xs in _components(out, diag=True):
            if not seeds[ys, xs].any() or len(ys) > BAND_END_PX:
                continue
            rest = op.copy()
            rest[ys, xs] = False
            if len(_components(rest, diag=True)) > n:
                continue
            cut |= set(zip((ys - oy).tolist(), (xs - ox).tolist()))
        found[c] = cut
    keep = set.intersection(*found.values()) if found else set()
    if not keep:
        return
    for c, st in staged.items():
        canvas, who, ax, oy, ox, hat_op = st[0], st[1], st[4], st[5], st[6], st[9]
        before, before_who, _ = below_hat[c]
        ys = np.array([y + oy for y, _ in keep])
        xs = np.array([x + ox for _, x in keep])
        ok = (ys >= 0) & (ys < FH) & (xs >= 0) & (xs < FW)
        ys, xs = ys[ok], xs[ok]
        on = who[ys, xs] == LAYERS["hat"]
        ys, xs = ys[on], xs[on]
        ends = {}
        for y, x in zip(ys.tolist(), xs.tolist()):
            sign = 1 if x > ax else -1
            far, near = ends.get((y, sign), (x, x))
            ends[(y, sign)] = (far if (far - x) * sign >= 0 else x, near if (x - near) * sign >= 0 else x)
        colours = {k: canvas[k[0], far].copy() for k, (far, _) in ends.items()}
        canvas[ys, xs], who[ys, xs] = before[ys, xs], before_who[ys, xs]
        hat_op[ys, xs] = False
        for (y, sign), (_, near) in ends.items():
            # the band's outermost pixel left in the row, just inward of the end cut
            x = near - sign
            if 0 <= x < FW and who[y, x] == LAYERS["hat"]:
                canvas[y, x] = colours[(y, sign)]


def _join_bald_hat_tie(canvas, who, ay):
    """Reconnect a cap's hanging tie when hair no longer covers its root."""
    hat = who == LAYERS["hat"]
    pieces = sorted(_components(canvas[..., 3] > 0, diag=True), key=lambda p: -len(p[0]))
    if len(pieces) < 2:
        return
    main = np.column_stack(pieces[0])
    main = main[hat[pieces[0]] & (main[:, 0] < ay)]
    if not len(main):
        return
    for ys, xs in pieces[1:]:
        if not hat[ys, xs].all():
            continue
        tail = np.column_stack((ys, xs))
        distances = np.abs(main[:, None] - tail).max(axis=2)
        a, b = np.unravel_index(distances.argmin(), distances.shape)
        span = distances[a, b]
        if not 1 < span <= 3:
            continue
        points = np.rint(np.linspace(main[a], tail[b], span + 1))[1:-1].astype(int)
        yy, xx = points.T
        if not who[yy, xx].any():
            canvas[yy, xx] = canvas[tuple(tail[b])]
            who[yy, xx] = LAYERS["hat"]


def _drop_piece(canvas, who, cover, hat_op, under, piece, k, oy, ox):
    """Move one piece of the hat (head-space pixels, see _settle) down k rows in a frame; what it was drawn over
    (under: the frame's canvas, layers and cover before the hat) shows again where it was. Nothing moves where the
    frame does not have the hat there (a hat that sways in a step)."""
    py, px = np.array(piece).T
    ys, xs = py + oy, px + ox
    if (ys.min() < 0 or xs.min() < 0 or ys.max() + k >= FH or xs.max() >= FW
            or not (who[ys, xs] == LAYERS["hat"]).all()):
        return
    pix, w = canvas[ys, xs].copy(), who[ys, xs].copy()
    bc, bw, bv = under
    canvas[ys, xs], who[ys, xs], cover[ys, xs], hat_op[ys, xs] = bc[ys, xs], bw[ys, xs], bv[ys, xs], False
    canvas[ys + k, xs], who[ys + k, xs], cover[ys + k, xs], hat_op[ys + k, xs] = pix, w, True, True


CLIPPED_PX = 8          # the largest floating piece of hair or hat at the frame's edge, or of a lock the allow mask
                        # cut from its root, the composer drops
NUB_PX = 5              # the largest nub of hair poking out through a hat's side that goes (see compose)
SLIVER_PX = 4           # the largest line of a lock's outline a step's shed crumb leaves standing apart (compose)
WIRE_PX = 24            # the largest one-pixel strand of a hidden fringe's front edge hanging from a top hat's brim
WIRE_ROWS = 4           # in front of the face that goes, and the fewest rows it runs down (see compose)
BRIMLINE_HEAD = 3       # the most pixels of the head a strand of hair traced round a hat's edge may touch (compose)
LONE_PAIR_PX = 24       # the largest piece of a step's hair that goes with a lone piece the other step loses
                        # (see _lone_locks)
STEP_PX, LOCK_NEAR = 12, 2  # the largest lock a step alone swings out from under the hat that goes, and how near
LOCK_MIN = 4            # the fewest pixels of a lock below the hat the standing frames show that a step keeps (compose)
                            # hair the other walk frames draw keeps it (see compose)


def _components(mask, diag=False):
    """4-connected (8-connected with diag) pieces of a mask, each as (ys, xs) arrays."""
    steps = ((1, 0), (-1, 0), (0, 1), (0, -1)) + (((1, 1), (1, -1), (-1, 1), (-1, -1)) if diag else ())
    seen = np.zeros_like(mask)
    out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack, pts = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for dy, dx in steps:
                ny, nx = y + dy, x + dx
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append((np.array([p[0] for p in pts]), np.array([p[1] for p in pts])))
    return out


BEARD_PX = 8            # hair pixels on the front view's chin that make a hair one that draws a beard (see hair_beard)


def hair_beard(lib, meta):
    """Whether a hair part draws a beard of its own: BEARD_PX or more of its pixels on the chin in the front view's
    first standing frame (head space, two to six rows below the eye line and up to three columns either side of
    the middle: below the mouth, where hair falling beside the face does not reach; long locks reach 4 pixels there,
    the hairs that draw a beard or a moustache 9 or more)."""
    cy, cx = lib.canon[0]           # the front view
    chin = lib.image(meta["file"])[cy + 2:cy + 7, cx - 3:cx + 4, 3]
    return int((chin > 0).sum()) >= BEARD_PX


MASK_PX = 3             # body pixels across the face's middle that make a body one that covers the face (body_masks_face)


def body_masks_face(lib, meta):
    """Whether a body draws over the middle of the face: a mask over the nose and mouth, or the beard and moustache
    its own sheet draws on the body. MASK_PX or more of its pixels on one of the three rows below the eye line, up to
    three columns either side of the middle, in the front view's first standing frame (a collar, a scarf or a chin
    line puts one pixel there at most, a mask seven)."""
    ay, ax = meta["anchors"][0][0]
    op = lib.image(meta["file"])[:FH, :FW, 3] > 0
    return max(int(op[ay + k, ax - 3:ax + 4].sum()) for k in (1, 2, 3)) >= MASK_PX


def face_beard(meta, im, canon):
    """A face part's beard, moustache and stubble (head space, im the part's image): its pixels in its hair ramps'
    colours or in the colours overrides.json names as its beard ("beard_colors": a beard drawn in shades of its
    own, not the hair's), below the eye line, and those on the eye line right above one of them (a moustache's top
    drawn level with the eyes); and below the eye rows, every pixel of the face joined to them (the mouth and the
    skin's shading the sheet draws inside its beard). Brows, and eye whites drawn in a beard's grey, lie on the eye
    line or above it."""
    cols = [int(v[1:], 16) for rr in meta["ramps"] if rr["role"] == "hair" for v in rr["colors"]]
    cols += [int(v[1:], 16) for v in meta.get("beard_colors", [])]
    out = np.zeros(im.shape[:2], bool)
    if not cols:
        return out
    solid = im[..., 3] > 0
    rgb = im[..., :3].astype(np.int64)
    hit = np.isin((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2], cols) & solid
    for r in range(ROWS):
        y = r * PH + canon[r][0]
        out[y + 1:(r + 1) * PH] = hit[y + 1:(r + 1) * PH]
        out[y] = hit[y] & out[y + 1]
        for c in range(COLS):
            fr = (slice(y + EYE_ROWS[1] + 1, (r + 1) * PH), slice(c * PW, (c + 1) * PW))
            for ys, xs in _components(solid[fr], diag=True):
                if out[fr][ys, xs].any():
                    out[fr][ys, xs] = True
    return out


EAR_GAP = 2             # how far an ear may stand apart from a narrower hairstyle and still be joined to it
EAR_PX = 9              # the largest exposed pointed ear in the head library


def _ear_roots(canvas, who, ax):
    """An ear standing out from the side of the head (an elf's) is drawn against its own sheet's hair, which hides
    the skull it grows from. Beside a hairstyle narrower there it floats a pixel or two apart from the hair, seen
    from behind: its root goes on in to the hair, row by row, in its own innermost pixel's colour on the row. A
    piece of the head alone, apart from the rest of the figure, small and off the frame's edges; ax: the head's
    anchor column. Returns the mask of filled pixels."""
    filled = np.zeros((FH, FW), bool)
    op = canvas[..., 3] > 0
    comps = _components(op, diag=True)
    if len(comps) < 2:
        return filled
    big = max(len(ys) for ys, xs in comps)
    for ys, xs in comps:
        if (len(ys) == big or len(ys) > EAR_PX or not (who[ys, xs] == LAYERS["head"]).all()
                or ys.min() == 0 or xs.min() == 0 or ys.max() == FH - 1 or xs.max() == FW - 1):
            continue
        step = 1 if xs.mean() < ax else -1
        for y in np.unique(ys):
            row = xs[ys == y]
            x0 = row.max() if step == 1 else row.min()
            x = x0 + step
            while 0 <= x < FW and not op[y, x] and abs(x - x0) <= EAR_GAP:
                x += step
            if 0 <= x < FW and op[y, x] and abs(x - x0) > 1:
                gap = np.arange(x0 + step, x, step)
                canvas[y, gap] = canvas[y, x0]
                filled[y, gap] = True
    return filled


def _crown_under_hair(head, hair, skull):
    """A head its own sheet drew with a crown taller than the shared skull (a bald man's high dome) stands out above
    a hairstyle cut to the skull: its scalp's outline arcs a row over the hair's top, and shows in the gaps between
    the strands standing up from it. In a column where the hair worn covers the skull's top pixel, the head above
    the skull's top is hidden, as it is for a head no taller than the skull. Elsewhere (beside a narrower
    hairstyle, in a parting) the head's own crown stays. Seen from the side, a dome reaching a column past the skull's back or brow is the same crown: there the
    skull's top is its edge column's (from the front and behind, the column past the skull is an ear's). head, hair:
    head-space sheets (the head's is copied); skull: the shared skull's mask, the same in every walk frame of a facing."""
    head = head.copy()
    ys = np.arange(PH)[:, None]
    for r in range(ROWS):
        sk = skull[r * PH:(r + 1) * PH, 0:PW] > 0
        on = sk.any(0)
        st = np.where(on, sk.argmax(0), PH)
        if r in (LEFT, RIGHT) and on.any():
            x0, x1 = np.nonzero(on)[0][[0, -1]]
            for x, e in ((x0 - 1, x0), (x1 + 1, x1)):
                if 0 <= x < PW:
                    on[x], st[x] = True, st[e]
        for c in range(COLS):
            a = hair[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW, 3] > 0
            hairy = on & a[np.minimum(st, PH - 1), np.arange(PW)]
            cut = (ys < st[None, :]) & hairy[None, :]
            if cut.any():
                head[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW][cut] = 0
    return head


def _clear_fringe_shadows(head, canon, tones):
    """Remove shading cast by a previous fringe when a different hairstyle exposes the forehead.
    The head sheet is a private copy aligned at the same eye anchor in all four frames."""
    frames = head.reshape(ROWS, PH, COLS, PW, 4).transpose(0, 2, 1, 3, 4)
    y, x = canon[0]
    brow = frames[0, :, y - 2, x - 2:x + 3]
    # Five shadow pixels spanning both brows in every frame form one dark line.
    # Leave the ends under the eyebrows and light the skin above the nose.
    if (brow == (*tones[3], 255)).all():
        brow[:, 1:4, :3] = tones[1]

    for facing, direction in ((LEFT, 1), (RIGHT, -1)):
        y, x = canon[facing]
        temple_x = x + 4 * direction
        start = min(temple_x, temple_x + direction)
        temple = frames[facing, :, y - 2:y + CHIN, start:start + 2]
        standing = temple[0]
        light = np.zeros(standing.shape[:2], dtype=bool)
        for tone in tones[:3]:
            light |= (standing == (*tone, 255)).all(axis=-1)
        steady = light & (standing == temple[2]).all(axis=-1)
        restores = []
        for step in (temple[1], temple[3]):
            shadow = (step == (*tones[3], 255)).all(axis=-1) | (step == (*tones[4], 255)).all(axis=-1)
            restores.append(steady & shadow)
        # A step's shadow there is the old fringe's only where it adds to the shadow the standing frames draw round
        # the temple. Many heads draw the cheek's own shadow line a column over in the steps as the head turns: a
        # step with no more shadow round the temple than the standing frames keeps its line. Decided once for the
        # facing, so all four walk frames agree.
        around = frames[facing, :, y - 2:y + CHIN, start - 2:start + 4]
        shade = (around == (*tones[3], 255)).all(axis=-1) | (around == (*tones[4], 255)).all(axis=-1)
        shade = shade.sum(axis=(1, 2))
        base = max(shade[0], shade[2])
        if all(shade[c] - base >= restore.sum() for c, restore in zip((1, 3), restores) if restore.any()):
            for step, restore in zip((temple[1], temple[3]), restores):
                step[restore] = standing[restore]


HAIRSHADE_PX = 2    # how far from the hair worn the skin its own sheet shades under it is shaded (see _hair_shade)


def _hair_shade(head, hair, face, under, tones, shine, hidden=None):
    """The shading a hairstyle casts on the skin where it meets the forehead and the sides of the head, drawn as its own
    sheet draws it. A head is cut with the skin its own hair hid rebuilt flat, and seen under another sheet's hair that
    flat skin runs right up to the strands with no shade under them (the look of a wig). The hair's under image holds
    the skin its own sheet shows round it. Where that skin, within HAIRSHADE_PX of the hair, is a darker skin shade
    than the head worn has there, and no lighter than the ramp's base (the shadow line under a fringe, the dark column
    beside a side lock), the head takes that shade, in the skin tone worn. A shadow only: the lit forehead and the
    shine a sheet draws between its locks go with that sheet's own lit cheeks and nose, and on another face (on a dark
    skin above all) they read as a pale band or blotch. Grown from the hair's edge outward, a pixel at a time, never
    darker than the shaded pixel or the hair it grows from, so the shade is darkest at the hair and no shadow pixel
    floats loose from it (a strand's shadow its sheet draws across a lit forehead is a streak on a flat one). The
    outline shade its sheet draws at the tip of a parting is taken one step lighter, and only inside the head worn
    (never its edge, where that sheet's outline is its own head's). Only on the head's own skin shades, only where the
    hair leaves the head bare and the face draws nothing, and only above the eyes: above the first row, in any walk
    frame of the facing, where the face worn or the hair's sheet draws anything but skin (its eyes, its brows); below
    that the hair's sheet's skin is the shading of its own face, not of its hair. All in head space, frame by frame, so
    the shade moves only where the hair's sheet moves it.
    head, hair, face: head-space sheets (the head's is changed in place; face may be None); under: the hair's under
    image in its own sheet's colours; tones: the skin ramp worn, lightest first, by SKIN's order; shine: the head's
    forehead shine in the tone worn. A tone just off the skin ramp that the hair's sheet draws its skin in (the shadow
    line under a fringe a shade between two of the ramp's, see skin_like_map) is that skin, read as the ramp shade
    nearest it in lightness (a sheet drawing its whole skin a flat step off the ramp: that shade), never a feature
    marking the eye line; and a near-white within 4 levels of the shine or of white (the forehead or nose shine some
    sheets draw in #ffffff, the #fffdfe on the forehead under a fringe's tips) is the shine. hidden: under a hat,
    the head-space pixels the hat covers or its allow mask hides the hair at: only the hair it leaves showing casts
    the shade, and nothing within HAIRSHADE_PX of the hair it hides is shaded (a fringe a brim cuts away framed
    that shading). Never under a cover hat."""
    ha = hair[..., 3] > 0
    off = np.zeros(ha.shape, bool)
    if hidden is not None:
        gone = ha & hidden
        ha = ha & ~hidden
        for dy in range(-HAIRSHADE_PX, HAIRSHADE_PX + 1):
            for dx in range(-HAIRSHADE_PX, HAIRSHADE_PX + 1):
                off |= _shift_mask(gone, dy, dx, ha.shape)
    near = ha.copy()
    for dy in range(-HAIRSHADE_PX, HAIRSHADE_PX + 1):
        for dx in range(-HAIRSHADE_PX, HAIRSHADE_PX + 1):
            near |= _shift_mask(ha, dy, dx, ha.shape)
    rows = np.arange(ha.shape[0]) % PH
    cols = np.arange(ha.shape[1]) % PW
    # (never across from one walk frame to the next)
    inside = ((rows[:, None] >= HAIRSHADE_PX) & (rows[:, None] < PH - HAIRSHADE_PX)
              & (cols[None, :] >= HAIRSHADE_PX) & (cols[None, :] < PW - HAIRSHADE_PX))
    bare = ~ha & inside & (head[..., 3] == 255) & (under[..., 3] == 255)
    if face is not None:
        bare &= face[..., 3] == 0
    if not bare.any():
        return
    ur, hr = _pack_img(under[..., :3]), _pack_img(head[..., :3])
    # the hair's sheet's skin drawn a tone off the ramp, read as the ramp shade it stands for
    seen = {tuple(int(v) for v in c) for c in np.unique(under[under[..., 3] == 255][:, :3], axis=0)}
    for c in skin_like_map(seen - set(SKIN) - {SHINE}, {s: s for s in SKIN}):
        flat = [s for s in SKIN if len({a - b for a, b in zip(c, s)}) == 1 and abs(c[0] - s[0]) <= 12]
        if flat:
            s = min(flat, key=lambda s: abs(c[0] - s[0]))
        else:
            s = min([SHINE] + SKIN[:4], key=lambda s: abs(hls(s)[1] - hls(c)[1]))
        ur[(ur == _pack(c)) & (under[..., 3] == 255)] = _pack(s)
    # the shine some sheets draw a near-white off SHINE (#ffffff, #fffdfe): the shine, not an eye
    for c in seen - {SHINE}:
        if any(max(abs(a - b) for a, b in zip(c, s)) <= 4 for s in (SHINE, (255, 255, 255))):
            ur[(ur == _pack(c)) & (under[..., 3] == 255)] = _pack(SHINE)
    # the skin's shades by how dark they are: the near-white shine, then the ramp lightest first (not its outline)
    src = [_pack(SHINE)] + [_pack(t) for t in SKIN[:4]]
    dst = [shine] + list(tones[:4])
    rank_u = np.full(ur.shape, -9)
    rank_h = np.full(hr.shape, -9)
    for i, (a, b) in enumerate(zip(src, dst)):
        rank_u[ur == a] = i
        rank_h[hr == _pack(b)] = i
    # the eye line, per facing: the first row anything but skin shows on the face worn or the hair's sheet's
    feature = (under[..., 3] == 255) & ~np.isin(ur, src + [_pack(SKIN[4])])
    if face is not None:
        fr = _pack_img(face[..., :3])
        feature |= (face[..., 3] > 0) & ~np.isin(fr, [_pack(t) for t in tones] + [_pack(shine)])
    eyes = np.zeros(ha.shape, bool)
    for r in range(ROWS):
        band = feature[r * PH:(r + 1) * PH]
        ys = np.nonzero(band.any(axis=1))[0]
        top = int(ys.min()) if len(ys) else PH
        eyes[r * PH:r * PH + top] = True
    # the outline shade at a parting's tip, one step lighter, only inside the head worn
    solid = head[..., 3] == 255
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        solid &= _shift_mask(head[..., 3] == 255, dy, dx, ha.shape)
    rank_u[(ur == _pack(SKIN[4])) & solid] = len(dst) - 1
    known = bare & (rank_u >= 0) & (rank_h >= 0)
    # darker only, never above the ramp's base: the shade under a fringe, beside a lock, as the hair's sheet draws it
    want = np.where(known & eyes & near & ~off & (rank_u >= 2) & (rank_u > rank_h), rank_u, -9)
    # grown from the hair outward: a pixel takes its shade, at most as dark as the hair-side neighbour it grows from
    # (the hair itself, any shade), where that is darker than the head has
    def grow(want):
        cap = np.full(ha.shape, -9)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cap[_shift_mask(ha, dy, dx, ha.shape) & inside] = len(dst)
        got = np.full(ha.shape, -9)
        while True:
            new = np.where(want >= 0, np.minimum(want, cap), -9)
            new[new <= rank_h] = -9
            if (new == got).all():
                return got
            got = new
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                shifted = np.full(ha.shape, -9)
                ys, yd = (slice(dy, None), slice(None, -dy or None)) if dy >= 0 else (slice(None, dy), slice(-dy, None))
                xs, xd = (slice(dx, None), slice(None, -dx or None)) if dx >= 0 else (slice(None, dx), slice(-dx, None))
                shifted[ys, xs] = got[yd, xd]
                cap = np.maximum(cap, np.where(inside, shifted, -9))
    got = grow(want)
    if hidden is not None:
        # steady over the walk: a shade pixel the hat leaves in only some walk frames of a facing, where the head
        # bare-headed is shaded in all of them (a step's strand nearer a temple kept flat beside the hat in the
        # standing frames), is left out in every frame, and the shade regrown without it
        free = head.copy()
        _hair_shade(free, hair, face, under, tones, shine)
        tiles = lambda m: m.reshape(ROWS, PH, COLS, PW).transpose(0, 2, 1, 3)
        steady = tiles((free != head).any(-1)).all(axis=1)
        while True:
            mine = tiles(got >= 0)
            drop = steady & mine.any(axis=1) & ~mine.all(axis=1)
            if not drop.any():
                break
            gone = np.repeat(drop[:, None], COLS, axis=1).transpose(0, 2, 1, 3).reshape(ha.shape)
            want = np.where(gone, -9, want)
            got = grow(want)
    for i, col in enumerate(dst):
        head[got == i, :3] = col


def _own_shade(head, face, under, skull, canon, tones, off=None):
    """The skin shades a sheet draws on the forehead (the shadow its fringe casts, the lines of a brow's wrinkles) in
    a look whose head and hair are that sheet's. Every head is cut with them levelled to the shared skull's plain
    skin above the eyes (extract.py), so that another hairstyle shows no shadow of this one; the hair's under image
    keeps them as its sheet draws them, and the own look takes them back from it, in the skin tone worn, exactly
    where the cut levelled them: inside the skull (not at its edge), no lower than three rows above the eye anchor,
    where the under image holds a shade of the ramp darker than its base and the head a lighter one, and the face
    draws nothing. head, face: head-space sheets (the head's is changed in place; face may be None); under: the
    hair's under image in its sheet's colours; skull: the shared skull's mask; tones: the skin ramp worn, lightest
    first, by SKIN's order; off: the pixels near the hair a hat hides, left plain (its shadow with it)."""
    ur, hr = _pack_img(under[..., :3]), _pack_img(head[..., :3])
    rank_u = np.full(ur.shape, -9)
    rank_h = np.full(hr.shape, -9)
    for i, (s, t) in enumerate(zip(SKIN, tones)):
        rank_u[(ur == _pack(s)) & (under[..., 3] == 255)] = i
        rank_h[(hr == _pack(t)) & (head[..., 3] == 255)] = i
    sk = skull > 0
    ps = np.pad(sk, 1)
    inner = sk & ps[:-2, 1:-1] & ps[2:, 1:-1] & ps[1:-1, :-2] & ps[1:-1, 2:]
    rows = np.arange(head.shape[0])
    above = (rows % PH <= np.array([canon[r][0] - 3 for r in rows // PH]))[:, None]
    want = inner & above & (rank_u >= 2) & (rank_h >= 0) & (rank_u > rank_h)
    if face is not None:
        want &= face[..., 3] == 0
    if off is not None:
        want &= ~off
    for i in range(2, len(SKIN)):
        head[want & (rank_u == i), :3] = tones[i]


def _shade_bare_scalp(head, raw, canon, tones):
    """Shade the flat, reconstructed scalp when a character wears no hair."""
    rear_y, rear_x = canon[UP]
    rear = raw[UP * PH + rear_y - 10:UP * PH + rear_y - 5, rear_x - 5:rear_x + 6]
    if ((rear[..., 3] == 255) & np.isin(_pack_img(rear), [_pack(SKIN[0]), _pack(SHINE)])).any():
        # The naturally bald donor already has a hand-painted highlight.
        return head

    head = head.copy()
    _clear_fringe_shadows(head, canon, tones)
    frames = head.reshape(ROWS, PH, COLS, PW, 4).transpose(0, 2, 1, 3, 4)
    # Coordinates in each head's eye-anchor space. Light comes from the upper left,
    # alternating with the facing. Shade the sides and rear without changing
    # the outline, ears, brows, exposed neckline or placement of any attachment.
    light = ((-10, -2, 2), (-9, -4, 3), (-8, -4, 4), (-7, -5, 3),
             (-6, -5, 2), (-5, -4, 0))
    profile = ((-9, 2, 5), (-8, 0, 7), (-7, -1, 7), (-6, -1, 6),
               (-5, -1, 5), (-4, 0, 3))
    rear_light = ((-10, -1, 1), (-9, -3, 3), (-8, -4, 4), (-7, -4, 3),
                  (-6, -4, 2), (-5, -3, 0))
    edge = ((-8, 5, 5), (-7, 5, 5), (-6, 5, 5), (-5, 4, 5), (-4, 5, 5))
    profile_edge = ((-8, 8, 8), (-7, 8, 9), (-6, 8, 9), (-5, 7, 9),
                    (-4, 8, 9), (-3, 9, 9))
    rear_edge = ((-8, 5, 5), (-7, 5, 5), (-6, 4, 5), (-5, 4, 5), (-4, 3, 5),
                 (-3, -5, -5), (-3, 2, 5), (-2, -5, -4), (-2, 2, 5), (-1, -5, -4), (-1, 1, 4))

    def paint(facing, shading, tone):
        cy, cx = canon[facing]
        for y, left, right in shading:
            if facing == RIGHT:
                left, right = -right, -left
            band = frames[facing, :, cy + y, cx + left:cx + right + 1]
            # Leave donor pixels intact and apply shading to the same positions in every stride.
            flat = (band == (*tones[1], 255)).all(axis=(0, 2))
            band[:, flat, :3] = tones[tone]

    for facing, highlight, shadow in ((0, light, edge), (LEFT, profile, profile_edge),
                                     (RIGHT, profile, profile_edge), (UP, rear_light, rear_edge)):
        paint(facing, highlight, 0)
        paint(facing, shadow, 2)
    return head


def _round_bald_forehead(staged, facing, outline):
    """Step the exposed forehead into the dome without opening a gap at a brim."""
    front = -1 if facing == LEFT else 1
    for dy, inset in ((-9, 2), (-8, 1)):
        plans = []
        for canvas, who, _, ay, ax, *_ in staged.values():
            y = ay + dy
            x = ax + 2 * front
            new_edge = x - inset * front
            trim = np.arange(x, new_edge, -front)
            if not (1 <= y < FH - 1 and 1 <= min(x, new_edge) <= max(x, new_edge) < FW - 1):
                break
            if (not np.all(who[y, np.append(trim, new_edge)] == LAYERS["head"])
                    or not np.all(canvas[y, x, :3] == outline)
                    or np.any(who[y-1:y+2, trim.min()-1:trim.max()+2] == LAYERS["hat"])):
                break
            plans.append((canvas, who, y, trim, new_edge))
        if len(plans) != len(staged):
            continue
        for canvas, who, y, trim, new_edge in plans:
            canvas[y, trim], who[y, trim] = 0, 0
            canvas[y, new_edge, :3] = outline


def _shade_bald_nape(canvas, who, ay, ax, tones):
    """Blend the scalp into the neck while keeping the outside contour dark."""
    y = ay + 1
    if not (0 <= y < FH and 4 <= ax < FW - 4):
        return
    bottom = slice(ax - 4, ax + 5)
    if not (np.all(who[y, bottom] == LAYERS["head"])
            and np.all(canvas[y, bottom, :3] == tones[3])):
        return
    canvas[y, ax-3:ax+4, :3] = [tones[t] for t in (2, 2, 1, 1, 1, 2, 2)]


DEFAULT_SPEC = {"gender": "F", "body": None, "head": None, "face": None, "hair": None, "hat": None,
                "skin": "light", "hair_color": None, "eye_color": None, "hat_color": None, "cloth": None,
                "palette": None}


def compose(spec, lib=None, bg=None, frames=None, trace=None):
    """A 128x192 RGBA walk sheet from a spec (see DEFAULT_SPEC). bg='green' paints the v4 green behind it.
    frames: only draw these (row, col) frames (the rest stay empty), for quick thumbnails.
    trace: a dict to receive, per frame, (canvas, which layer drew each pixel, anchor y, anchor x).
    A facing where a step's loose lock went whole (see _steady_spikes) is drawn again without that rule, and that
    drawing is kept when the standing frames differ between the two (the gaps the walk frames vote on closing, the
    standing frames' among them, stay as they were with the lock)."""
    lib = lib or Library()
    rows, got = set(), {}
    img = _compose_once(spec, lib, frames, got, rows)
    if rows:
        alt = {}
        img2 = _compose_once(spec, lib, frames, alt, None)
        out, out2 = np.array(img), np.array(img2)
        for r in sorted(rows):
            if any(not np.array_equal(got[k][0], alt[k][0]) or not np.array_equal(got[k][1], alt[k][1])
                   for k in ((r, 0), (r, 2)) if k in got):
                out[r * FH:(r + 1) * FH] = out2[r * FH:(r + 1) * FH]
                got.update({k: v for k, v in alt.items() if k[0] == r})
        img = Image.fromarray(out, "RGBA")
    if trace is not None:
        trace.update(got)
    if bg == "green":
        base = Image.new("RGBA", img.size, BG + (255,))
        base.alpha_composite(img)
        img = base
    return img


def _compose_once(spec, lib, frames, trace, loose_rows):
    """compose's drawing; loose_rows: a set that gets each facing where a step's loose lock went whole (None:
    no loose lock goes)."""
    spec = {**DEFAULT_SPEC, **{k: v for k, v in spec.items() if v is not None}}
    if not spec["body"]:
        raise PartError("a character needs a body")
    names = {s: (lib.resolve(s, spec[s]) if spec[s] else None) for s in SLOTS}
    metas = {s: (lib.meta(s, names[s]) if names[s] else None) for s in SLOTS}
    # a part named by a sheet merged into it (a recolour of the same shape, Library.tint) is drawn in that sheet's own
    # colours: they come first, and the skin and the rest move them as they would that sheet's own part. A colour the
    # spec chooses for the slot moves the part's own colours as it always does, and the sheet's map leaves those alone
    tint = {s: lib.tint(s, spec[s]) for s in SLOTS}
    for s in SLOTS:
        if tint[s] is not None:
            # (its own sheet: a face of it under hair of it keeps the brows and beard it was drawn with)
            metas[s] = {**metas[s], "source": spec[s] + ".png"}
    sk = skin_map(spec["skin"])
    # the colours the spec chooses, by the part's own colours they replace
    chosen = {s: {} for s in SLOTS}
    hair_dye = hair_ramp_map(metas["hair"], colour(spec["hair_color"], "hair")) if metas["hair"] else {}
    chosen["hair"] = hair_dye
    if metas["hat"]:
        chosen["hat"] = ramp_map(metas["hat"], "hat", colour(spec["hat_color"], "cloth"))
    cloth = spec["cloth"] or []
    if isinstance(cloth, dict):
        cloth = [cloth.get(f"cloth{i + 1}") for i in range(max([0] + [int(k[5:]) for k in cloth]))]
    positioned = next((r for r in metas["body"]["ramps"] if "positions" in r), None)
    for i, c in enumerate(cloth):
        role = f"cloth{i + 1}"
        if not positioned or role != positioned["role"]:
            chosen["body"].update(ramp_map(metas["body"], role, colour(c, "cloth")))
    keep = {s: {k: v for k, v in (tint[s] or {}).items() if k not in chosen[s]} for s in SLOTS}
    look = {s: tint_meta(metas[s], keep[s]) for s in SLOTS}     # each part's ramps in the colours it is drawn in
    if metas["face"]:
        chosen["face"] = face_hair_map(metas["face"], look["hair"], colour(spec["hair_color"], "hair"))
        keep["face"] = {k: v for k, v in keep["face"].items() if k not in chosen["face"]}
        look["face"] = tint_meta(metas["face"], keep["face"])
    # a skin shade a part has in a ramp of its own (brown hair drawn in the skin's browns) is not its skin
    own = {s: {hex_rgb(c) for r in look[s]["ramps"] if r["role"] != "skin" and "positions" not in r for c in r["colors"]}
           if metas[s] else set() for s in SLOTS}
    maps = {s: {k: v for k, v in sk.items() if k not in own[s]} for s in SLOTS}
    maps["head"].update(shine_map(sk))
    if metas["head"] and sk:
        # (and a near-white within a few levels of those two that a few heads draw their shine in, off the ramp: the
        # #fffdfe on the forehead between a fringe's tips, which on a dark skin stood as a white streak)
        head_shine = shine_map(sk)
        for col in off_ramp(look["head"]):
            near = min(head_shine, key=lambda s: max(abs(p - q) for p, q in zip(col, s)))
            if col not in head_shine and max(abs(p - q) for p, q in zip(col, near)) <= 4:
                maps["head"][col] = head_shine[near]
    for s in ("head", "face", "hair", "body"):
        if metas[s]:
            maps[s].update(skin_like_map(off_ramp(look[s]), sk))
    if sk and metas["body"].get("skin_shadows"):
        # These nonstandard skin shades are confirmed on the original body (knee crease,
        # inside wrist, upper-arm shadow). Keep their position in the selected skin ramp.
        levels = [hls(t)[1] for t in reversed(SKIN)]
        target = np.array([sk[t] for t in reversed(SKIN)])
        for shade in metas["body"]["skin_shadows"]:
            c = hex_rgb(shade)
            light = hls(c)[1]
            maps["body"][c] = tuple(int(round(np.interp(light, levels, channel))) for channel in target.T)
    if SHINE in off_ramp(look["body"]):
        # the shine on bare skin (a shoulder, a knee) drawn in the head's near-white moves with the skin like the head's
        maps["body"].update({k: v for k, v in shine_map(sk).items() if k == SHINE})
    if metas["face"] and SHINE in off_ramp(look["face"]):
        # (and on a face: the lit nose between glasses' lenses, a lit spot over the brow, which the cut gave the face
        # though it lies on the skin)
        maps["face"].update({k: v for k, v in shine_map(sk).items() if k == SHINE})
    if metas["hat"] and SHINE in off_ramp(look["hat"]):
        # (and on a hat: the lit forehead between a tiara's fringe locks, beside goggles' rims)
        maps["hat"].update({k: v for k, v in shine_map(sk).items() if k == SHINE})
    if metas["hat"] and metas["hat"].get("own_hair_only"):
        # (and the skin the hat's own sheet shows between its own locks, held in the hat, "own_hair_only" below: it
        # moves with the skin tone like the head's own shading)
        maps["hat"].update(skin_like_map([hex_rgb(c) for c in metas["hat"]["own_hair_only"]], sk))
    for s in SLOTS:
        if keep[s]:
            # a merged sheet's colour, then the skin's map on it; a chosen colour straight from the part's own
            t, ch = keep[s], chosen[s]
            maps[s] = {c: ch[c] if c in ch else maps[s].get(t.get(c, c), t.get(c, c)) for c in {*t, *ch, *maps[s]}}
        else:
            maps[s].update(chosen[s])
    if metas["hair"] and metas["hair"].get("hat_trim") and lib.hat_fits(names["hair"], names["hat"]):
        # A hood edge seen between strands of its own fringe travels with that hair.
        # It uses the hood's dye, including the selected hat's shadow on the cheek.
        for fringe, rim in metas["hair"]["hat_trim"].items():
            source = hex_rgb(fringe)
            maps["hair"][source] = maps["hat"].get(hex_rgb(rim), source)
    eye_map = (ramp_map(metas["face"], "eyes", colour(spec["eye_color"], "eyes"), skip=eye_white)
               if metas["face"] else {})
    sheets = {s: apply_map(lib.image(metas[s]["file"]), maps[s]) for s in SLOTS if metas[s]}
    if positioned:
        # These fabric swatches share RGB values with other materials elsewhere on the sheet.
        # Restore the fabric's native colours when its own dye slot is empty. Fabric that dyes with another slot
        # ("with": shoes drawn in a dress's outline greys) takes that slot's dye, its swatches weighed in on it.
        slot = positioned.get("with", positioned["role"])
        i = int(slot[5:]) - 1
        target = colour(cloth[i], "cloth") if i < len(cloth) else None
        if target is not None or maps["body"]:
            dye = ramp_map(metas["body"], slot, target, union="with" in positioned)
            sheets["body"] = sheets["body"].copy()
            pixels = sheets["body"].reshape(-1, 4)
            for shade, positions in zip(positioned["colors"], positioned["positions"]):
                rgb = hex_rgb(shade)
                pixels[positions, :3] = dye.get(rgb, rgb)
    if metas["hair"] and metas["hair"].get("bare") and metas["hat"] and lib.hat_fits(names["hair"], names["hat"]):
        # the skin the hair's own sheet shows through it under its own hat (overrides.json "bare", in its index entry:
        # [row, col, y, x] in head space, the skin between goggles' lenses), which a redraw of the hair closes for every
        # other look: under that sheet's hat the hair is left open there, as the sheet draws it
        sheets["hair"] = sheets["hair"].copy()          # never the library's cached image
        for hr, hc, hy, hx in metas["hair"]["bare"]:
            sheets["hair"][hr * PH + hy, hc * PW + hx] = 0
    cut_hair = sheets.get("hair")       # (before own_px: see _crown_under_hair below)
    own_px = metas["hair"].get("own_px") if metas["hair"] else None
    if own_px and spec["hair_color"] is None and spec["hat_color"] is None and not any(cloth):
        # the pixels the hair's own sheet draws where a hair patch changed them for every other look (overrides.json
        # "own_px", in its index entry: {sheet: [[row, col, y, x, "#rrggbb" or null], ...]} in head space, a band's
        # tip the patch gave the fringe colour, an outline it redrew in the hair's own brown so a dye takes it): in
        # that sheet's own look (its body, head and hair, under its own hat or bare when it has none, hair and hat
        # undyed, no cloth recoloured: a coat's navy beside the hair would not follow the coat's new colour) they
        # are drawn as the sheet draws them (null: left empty)
        def stem(s):
            return spec[s] if spec[s] in {names[s]} | set(metas[s].get("also", [])) else names[s]
        me = stem("hair")
        has_hat = any(me == k or me in m.get("also", []) for k, m in lib.parts["hat"].items())
        if me in own_px and all(metas[s] and stem(s) == me for s in ("body", "head")) and (
                bool(metas["hat"]) and stem("hat") == me if has_hat else not metas["hat"]):
            sheets["hair"] = sheets["hair"].copy()          # never the library's cached image
            own_shine = shine_map(sk)
            own_cloth = {hex_rgb(col) for ramp in look["body"]["ramps"] if ramp["role"].startswith("cloth")
                         for col in ramp["colors"]}
            for hr, hc, hy, hx, c in own_px[me]:
                pixel = sheets["hair"][hr * PH + hy, hc * PW + hx]
                if c:
                    rgb = hex_rgb(c)
                    # a skin shade the sheet draws there (its neckline beside a braid, an arm or a forehead the
                    # hair patch drew over) follows the skin worn, unless it is one of the hair's own shades drawn
                    # on the hair
                    if rgb not in own["body"] and (not pixel[3] or rgb not in own["hair"]):
                        rgb = sk.get(rgb, rgb)
                    # and the forehead shine a hair patch took off the hair (a near-white, no cloth's) follows the
                    # skin worn as the head's own shine does: a stock near-white on a dark forehead is a white blaze
                    if own_shine and min(rgb) >= 0xf0 and rgb not in own_cloth:
                        rgb = min(own_shine.items(), key=lambda kv: sum(abs(a - b) for a, b in zip(kv[0], rgb)))[1]
                    pixel[:] = (*rgb, 255)
                else:
                    pixel[:] = 0
    bald_tones = None
    reconstructed_scalp = False
    hair_shade = False
    own_shade = False
    own_specks = []
    if "head" in sheets and "hair" in sheets and lib.index.get("skull"):
        # a crown taller than the skull, under a hair that covers the skull's (see _crown_under_hair); the hair as
        # cut: a pixel own_px draws back at the top of a jaw's column (a lock's tip on the cheek) covers no crown
        sheets["head"] = _crown_under_hair(sheets["head"], cut_hair, lib.image(lib.index["skull"]["file"])[..., 3])
        head_sources = {names["head"], *metas["head"].get("also", [])}
        hair_sources = {names["hair"], *metas["hair"].get("also", [])}
        if head_sources.isdisjoint(hair_sources):
            _clear_fringe_shadows(sheets["head"], lib.canon, [sk.get(tone, tone) for tone in SKIN])
            # the shade the hair casts on the forehead and the temples, as its own sheet draws it (see _hair_shade),
            # once the hat's allow mask is known; never under a cover hat, which wraps the hairline whole
            hair_shade = bool(metas["hair"].get("under")) and (not metas["hat"] or metas["hat"].get("kind") != "cover")
        else:
            # the head's and hair's own sheet: the shades it draws on the forehead (see _own_shade)
            own_shade = bool(metas["hair"].get("under"))
            # ...and the skin it shows between the hair's strands, which the cut took off every head or out of the
            # hair, a freckle or a dark dot on another hairstyle (the head's index entry's "own_shade" for that sheet)
            own_specks = metas["head"].get("own_shade", {}).get(
                spec["hair"] if spec["hair"] in hair_sources else names["hair"], [])
    elif "head" in sheets and "hair" not in sheets:
        source = spec["body"] if lib.base("body", spec["body"]) else names["body"]
        # Some original sheets have only headwear. Keep their drawn face and scalp
        # shading when reassembling the source outfit with its own hat.
        own_hairless_hat = (names["hat"] and lib.base("hat", source) == names["hat"]
                             and lib.base("head", source) == names["head"] and not lib.base("hair", source))
        held = metas["head"].get("own_shade", {}).get(source) if own_hairless_hat else None
        if held:
            # the shades its sheet draws on the forehead under its hat (the brim's shadow), which extract levels on
            # every head (its index entry's "own_shade"): drawn back in its own look, in the skin tone worn
            sheets["head"] = sheets["head"].copy()          # never the library's cached image
            for hr, hc, hy, hx, col in held:
                rgb = hex_rgb(col)
                sheets["head"][hr * PH + hy, hc * PW + hx, :3] = sk.get(rgb, rgb)
        if not own_hairless_hat:
            raw_head = lib.image(metas["head"]["file"])
            bald_tones = [sk.get(tone, tone) for tone in SKIN]
            shaded = _shade_bare_scalp(sheets["head"], raw_head, lib.canon, bald_tones)
            reconstructed_scalp = shaded is not sheets["head"]
            sheets["head"] = shaded
    # hair its own sheet hid behind the head or the body (an elf's ear standing out in front of it, the near shoulder a
    # ponytail swings in behind in a step), redrawn (patches/)
    behind = (apply_map(lib.image(metas["hair"]["behind"]), maps["hair"])
              if metas["hair"] and metas["hair"].get("behind") else None)
    if eye_map:
        # the eye colour only on the eye rows: a beard, a mouth line or a pale cheek below them can share the
        # eyes' ramp, and must not take the colour
        # (a face drawn in a merged sheet's colours: its own eye colours, from the part's)
        eyed = (apply_map(lib.image(metas["face"]["file"]), {**maps["face"], **eye_map}) if keep["face"] else
                apply_map(sheets["face"], eye_map))
        sheets["face"] = sheets["face"].copy()          # never the library's cached image
        for r in range(ROWS):
            cy = lib.canon[r][0]
            y0, y1 = r * PH + max(0, cy - EYE_ROWS[0]), r * PH + min(PH, cy + EYE_ROWS[1] + 1)
            sheets["face"][y0:y1] = eyed[y0:y1]
    body_holes = lib.image(metas["body"]["holes"], "L") if metas["body"].get("holes") else None
    allow = lib.image(metas["hat"]["allow"], "L") if metas["hat"] else None
    if allow is not None and metas["hair"]:
        # a recolour merged into the hat keeps its own sheet's allow mask where it differs ("allows", extract.py):
        # under that sheet's own hair (cut around the hat on that sheet) the hair shows where that sheet drew it
        # beside the hat, not only where the part's own sheet did
        hair_sheets = {names["hair"]} | set(metas["hair"].get("also", []))
        if names["hat"] not in hair_sheets:
            held = sorted(set(metas["hat"].get("allows", {})) & hair_sheets)
            if held:
                allow = np.maximum.reduce([lib.image(metas["hat"]["allows"][s], "L") for s in held])
    # the hat's colours that are its own sheet's forehead, seen between that sheet's own fringe locks under it
    # (overrides.json "own_hair_only", in its index entry: the arch under a bow, the lit strip under a tiara's band):
    # under any other hair, or none, they are left out of the hat, and the hair or head worn shows there through the
    # hat's open allow mask; under its own sheet's hair they are drawn as that sheet draws them
    if metas["hat"] and metas["hat"].get("own_hair_only") and not (
            metas["hair"] and lib.hat_fits(names["hair"], names["hat"])):
        held = np.array([hex_rgb(c) for c in metas["hat"]["own_hair_only"]], np.uint8)
        raw = lib.image(metas["hat"]["file"])
        gone = (raw[..., 3] > 0) & (raw[..., None, :3] == held).all(-1).any(-1)
        if gone.any():
            sheets["hat"] = sheets["hat"].copy()        # never the library's cached image
            sheets["hat"][gone] = 0
    if hair_shade:
        # (under a hat, only where it leaves the hair showing: not beside the fringe a brim covers or its allow mask
        # cuts away, where the sources draw the hair or the brim's shadow)
        hidden = None
        if metas["hat"]:
            hidden = sheets["hat"][..., 3] > 0
            if allow is not None:
                hidden |= allow == 0
        _hair_shade(sheets["head"], sheets["hair"], sheets.get("face"), lib.image(metas["hair"]["under"]),
                    [sk.get(tone, tone) for tone in SKIN], shine_map(sk).get(SHINE, SHINE), hidden)
    if own_shade or own_specks:
        # (under another sheet's hat, not near the hair it covers or its allow mask hides: that hair's shadow goes
        # with it)
        off = None
        if metas["hat"] and not lib.hat_fits(names["hair"], names["hat"]):
            gone = (sheets["hair"][..., 3] > 0) & (sheets["hat"][..., 3] > 0)
            if allow is not None:
                gone |= (sheets["hair"][..., 3] > 0) & (allow == 0)
            off = np.zeros(gone.shape, bool)
            for dy in range(-HAIRSHADE_PX, HAIRSHADE_PX + 1):
                for dx in range(-HAIRSHADE_PX, HAIRSHADE_PX + 1):
                    off |= _shift_mask(gone, dy, dx, gone.shape)
        if own_shade:
            _own_shade(sheets["head"], sheets.get("face"), lib.image(metas["hair"]["under"]),
                       lib.image(lib.index["skull"]["file"])[..., 3], lib.canon, [sk.get(tone, tone) for tone in SKIN],
                       off)
        for hr, hc, hy, hx, col in own_specks:
            if off is None or not off[hr * PH + hy, hc * PW + hx]:
                rgb = hex_rgb(col)
                sheets["head"][hr * PH + hy, hc * PW + hx, :3] = sk.get(rgb, rgb)
    # the hat's own see-through holes (overrides.json "open", in its index entry): [row, col, y, x] in head space, that
    # no gap fill closes while it is worn (the hole a veil's flared hem leaves against its back in a side step)
    hat_open = {}
    for hr, hc, hy, hx in (metas["hat"].get("open", []) if metas["hat"] else []):
        hat_open.setdefault((hr, hc), []).append((hy, hx))
    # the facings in which the hat's own sheet draws its hair over it (overrides.json "under_own_hair", in its index
    # entry: a small crown set into the front of a bun, hidden behind the bun from the back). Under that sheet's own
    # hair the hat is left out there wherever the hair is drawn; under any other hair it is drawn as it is
    under_own = (set(metas["hat"].get("under_own_hair", [])) if metas["hat"] and metas["hair"]
                 and lib.hat_fits(names["hair"], names["hat"]) else set())
    # (only the hat's pixels its patch drew where that hair covers it, when its index entry lists them,
    # "under_own_drawn": a band drawn whole under a fringe its sheet shows it through in pieces keeps those pieces)
    drawn_px = {}
    for hr, hc, hy, hx in (metas["hat"].get("under_own_drawn", []) if under_own else []):
        drawn_px.setdefault((hr, hc), set()).add((hy, hx))
    # and the hat's own pixels that sheet draws its hair over (overrides.json "under_own_hair_px", in its index entry: a
    # lock falling across a headband, the band bridged there for other hairs), by walk frame: left out the same way
    bridged = {}
    if metas["hat"]:
        for hr, hc, hy, hx in metas["hat"].get("under_own_hair_px", []):
            bridged.setdefault((hr, hc), []).append((hy, hx))
    under_own_px = bridged if metas["hair"] and lib.hat_fits(names["hair"], names["hat"]) else {}
    # (on another head, the hat's own sheet's hair: what such a band lies on there, see _band_bed)
    band_bed = None
    if bridged and not under_own_px:
        own_hair = lib.base("hair", lib.base("hat", names["hat"]))
        if own_hair:
            band_bed = lib.image(lib.parts["hair"][own_hair]["file"])[..., 3] > 0
    # the hat is the hair's own sheet's: what the allow mask leaves of the hair is what that sheet showed under it
    own_hat = bool(metas["hat"] and metas["hair"] and lib.hat_fits(names["hair"], names["hat"]))
    # a hat whose pixels in the skin's shades are its own shading on the face it shows (overrides.json "shade", in its
    # index entry: the shadow a helmet's visor casts on the nose, seen through its opening): on its own sheet the face
    # under it is bare there, so what the face worn draws there in its own colours (glasses, a moustache, a mask) is
    # in front of that shading. The hat's skin pixels, and the face's pixels that are not its skin (its skin ramp, or a
    # pale tone just off the skin that moves with it, see skin_like_map) in every walk frame of the facing, in the
    # parts' own colours: a colour the face draws in some walk frames only (a pale sheen under the eyes a step adds)
    # leaves the hat's shading over it in all of them, so nothing blinks. A hat without the key hides the face under
    # its skin pixels (the skin between goggles' rims)
    hat_shade = face_own = None
    if metas["hat"] and metas["hat"].get("shade") and metas["face"]:
        def skin_drawn(meta, like=()):
            tone = [int(v[1:], 16) for rr in meta["ramps"] if rr["role"] == "skin" for v in rr["colors"]]
            tone += [(a << 16) | (b << 8) | d for a, b, d in like]
            im = lib.image(meta["file"])
            rgb = im[..., :3].astype(np.int64)
            return im[..., 3] > 0, np.isin((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2], tone)
        solid, tone = skin_drawn(metas["hat"])
        hat_shade = solid & tone
        solid, tone = skin_drawn(metas["face"], skin_like_map(off_ramp(metas["face"]), {s: s for s in SKIN}))
        face_own = solid & ~tone
        # (not the face's head hair: a piece of its hair ramp that reaches above the eye line, a fringe over the eyes
        # or a brow or lock seen from the side, is hair the hat hides; hair wholly at or below the eye line, a
        # moustache or a beard, is drawn on the face as glasses are)
        fringe_hair = [int(v[1:], 16) for rr in metas["face"]["ramps"] if rr["role"] == "hair" for v in rr["colors"]]
        if fringe_hair:
            fim = lib.image(metas["face"]["file"])
            frgb = fim[..., :3].astype(np.int64)
            fhair = np.isin((frgb[..., 0] << 16) | (frgb[..., 1] << 8) | frgb[..., 2], fringe_hair) & (fim[..., 3] > 0)
            for r in range(ROWS):
                for c in range(COLS):
                    for ys, xs in _components(fhair[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW], diag=True):
                        if ys.min() < lib.canon[r][0]:
                            face_own[r * PH + ys, c * PW + xs] = False
        face_own = face_own.reshape(ROWS, PH, COLS, PW)
        face_own = np.broadcast_to(face_own.all(2, keepdims=True), face_own.shape).reshape(ROWS * PH, COLS * PW)
        if not (hat_shade & face_own).any():
            hat_shade = face_own = None
    # under a closed helmet (overrides.json "shade") that is not the face's own sheet's, a fringe the face draws over
    # its eyes goes: a piece of its hair ramp reaching from above the eye line down to it or below is head hair the
    # hat hides, and would show in the visor's slits. In every walk frame, and the head's skin shows there; a brow
    # wholly above the eye line stays, as the face's eyes do. Where the helmet's own sheet has a face, the helmet's own
    # sheet's eyes show in the visor instead of that skin: each piece of that face overlapping the fringe cleared, where
    # the face worn is now empty, in the eye colour of the look (a face whose sheet hid its eyes under the fringe
    # would show none)
    if metas["hat"] and metas["hat"].get("shade") and "face" in sheets:
        face_src = {lib.base("face", names["face"]) or names["face"]} | set(metas["face"].get("also", []))
        hat_src = {names["hat"], lib.base("hat", names["hat"])} | set(metas["hat"].get("also", []))
        fringe_hair = [int(v[1:], 16) for rr in metas["face"]["ramps"] if rr["role"] == "hair" for v in rr["colors"]]
        if fringe_hair and not face_src & hat_src:
            fim = lib.image(metas["face"]["file"])
            frgb = fim[..., :3].astype(np.int64)
            fhair = np.isin((frgb[..., 0] << 16) | (frgb[..., 1] << 8) | frgb[..., 2], fringe_hair) & (fim[..., 3] > 0)
            gone_fringe = np.zeros(fhair.shape, bool)
            for r in range(ROWS):
                for c in range(COLS):
                    for ys, xs in _components(fhair[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW], diag=True):
                        if r != UP and ys.min() < lib.canon[r][0] <= ys.max():
                            gone_fringe[r * PH + ys, c * PW + xs] = True
            if gone_fringe.any():
                sheets["face"] = sheets["face"].copy()      # never the library's cached image
                sheets["face"][gone_fringe] = 0
                hat_face = sorted(n for n in hat_src if n and n in lib.parts["face"])
                if hat_face:
                    hmeta = lib.parts["face"][hat_face[0]]
                    him = apply_map(lib.image(hmeta["file"]), {**maps["face"], **ramp_map(
                        hmeta, "eyes", colour(spec["eye_color"], "eyes"), skip=eye_white)})
                    for r in range(ROWS):
                        for c in range(COLS):
                            fr = (slice(r * PH, (r + 1) * PH), slice(c * PW, (c + 1) * PW))
                            for ys, xs in _components(him[fr][..., 3] > 0, diag=True):
                                if gone_fringe[fr][ys, xs].any():
                                    keep_px = sheets["face"][fr][ys, xs, 3] == 0
                                    sheets["face"][fr][ys[keep_px], xs[keep_px]] = him[fr][ys[keep_px], xs[keep_px]]
    # one beard to a look. A hair from another sheet that draws a beard of its own (hair_beard: its sheet's face draws
    # none) brings the whole beard: the face's beard, moustache and stubble (face_beard) are not drawn under it, and
    # the skin shows where the hair's beard leaves gaps, as on the hair's own sheet (drawn under it, the face's beard
    # showed through those gaps in its own shape and shade: a grey moustache inside a brown beard). Under any other
    # hair or none, a face's beard on another sheet's body hangs over that body's collar and chin line (beard_over):
    # the body's pixels above the chin line go back over the head and face everywhere else, and drew a body's dark
    # chin line across the beard. A body that draws over the middle of the face (body_masks_face: a mask, or its
    # own sheet's beard and moustache) keeps all of it in front of the face's beard, which sat on top of the mask
    beard_over = None
    if "face" in sheets and metas["face"]:
        def sheets_of(s):
            return ({spec[s], names[s], lib.base(s, names[s])} | set(metas[s].get("also", []))) - {None}
        beard = face_beard(metas["face"], lib.image(metas["face"]["file"]), lib.canon)
        worn = bool(metas["hair"]) and not sheets_of("face") & sheets_of("hair") and hair_beard(lib, metas["hair"])
        if beard.any() and worn:
            sheets["face"] = sheets["face"].copy()          # never the library's cached image
            sheets["face"][beard] = 0
        elif beard.any() and not sheets_of("face") & sheets_of("body") and not body_masks_face(lib, metas["body"]):
            beard_over = beard & (sheets["face"][..., 3] > 0)
    # the hair's pixels its own sheet draws its collar over (extract "collar": [row, col, y, x] in head space), where
    # the collar of the body worn goes back on top of the hair
    collar = {}
    for hr, hc, hy, hx in (metas["hair"].get("collar", []) if metas["hair"] else []):
        collar.setdefault((hr, hc), set()).add((hy, hx))
    mine = {names["hair"]} | set(metas["hair"].get("also", [])) if metas["hair"] else set()
    own_body = bool(({names["body"]} | set(metas["body"].get("also", []))) & mine)
    # ...and its own head and hat too, or no hat (see seen_open)
    def sheet_of_hair(s):
        return bool(metas[s]) and bool(({names[s]} | set(metas[s].get("also", []))) & mine)
    own_look = own_body and sheet_of_hair("head") and (not metas["hat"] or sheet_of_hair("hat"))
    if collar and not own_body:
        # on another sheet's body, only the band the collar hides at the foot of the hair (every hair pixel below it in
        # its column is under the collar too): a strap the own sheet draws across the hair higher up is that sheet's
        # alone, and another body's collar drawn there would show in its shape
        solid = sheets["hair"][..., 3] > 0
        for (hr, hc), pts in collar.items():
            hf = solid[hr * PH:(hr + 1) * PH, hc * PW:(hc + 1) * PW]
            collar[(hr, hc)] = {(y, x) for y, x in pts
                                if all((y + 1 + d, x) in pts for d in np.nonzero(hf[y + 1:, x])[0])}
        # and only where the worn body's own sheet showed it: under its own hair or hat (but for the collar that sheet
        # draws over its hair) the body is rebuilt, and drawn over this hair it is a notch of cloth or skin, or a speck
        worn = {names["body"]} | set(metas["body"].get("also", []))
        hidden_own = {}     # (row) head-space pixels the worn body's own hair or hat hid in any walk frame
        for slot in ("hair", "hat"):
            for n, m in lib.parts[slot].items():
                if not ({n} | set(m.get("also", []))) & worn:
                    continue
                on = lib.image(m["file"])[..., 3] > 0
                kept = {}
                for hr, hc, hy, hx in (m.get("collar", []) if slot == "hair" else []):
                    kept.setdefault((hr, hc), set()).add((hy, hx))
                for hr in range(ROWS):
                    for hc in range(COLS):
                        ys, xs = np.nonzero(on[hr * PH:(hr + 1) * PH, hc * PW:(hc + 1) * PW])
                        hidden_own.setdefault(hr, set()).update(
                            p for p in zip(ys.tolist(), xs.tolist()) if p not in kept.get((hr, hc), ()))
        for (hr, hc), pts in collar.items():
            collar[(hr, hc)] = pts - hidden_own.get(hr, set())
    under = skin_under = None
    if metas["hair"] and metas["hair"].get("under"):
        u = lib.image(metas["hair"]["under"])
        if (u[..., 3] == 254).any():
            # (a piece of the hair's own sheet beside its head that no part keeps, the arm of glasses or a sideburn's
            # edge, see extract.clear_under: what that sheet draws there in its own look, with its own face too and
            # nothing dyed; unknown in any other look, where it would fill a gap with a speck of the sheet's colours)
            u = u.copy()                                    # never the library's cached image
            held = u[..., 3] == 254
            if (own_look and (not metas["face"] or sheet_of_hair("face")) and spec["hair_color"] is None
                    and spec["hat_color"] is None and not any(cloth)):
                u[held, 3] = 255
            else:
                u[held] = 0
        cols = {tuple(int(v) for v in c) for c in np.unique(u[u[..., 3] > 0][:, :3], axis=0)}
        # (and the hair's own colours there, a lock's tip or its shadow on the cheek, with the dye: a gap filled from
        # it is not left in the hair's old colour)
        dye = {k: v for k, v in hair_dye.items() if k not in sk}
        if metas["hair"].get("hat_trim") and lib.hat_fits(names["hair"], names["hat"]):
            # (a hood edge between strands of the fringe, in the hood's dye as on the hair drawn over it)
            dye.update({hex_rgb(f): maps["hair"][hex_rgb(f)] for f in metas["hair"]["hat_trim"]})
        if keep["hair"]:
            # (a merged sheet's hair colours there too; not its skin's, the head's under the hair)
            t = {k: v for k, v in keep["hair"].items() if k not in SKIN}
            rest = {**sk, **shine_map(sk), **skin_like_map({t.get(c, c) for c in cols}, sk)}
            under = apply_map(u, {c: dye[c] if c in dye else rest.get(t.get(c, c), t.get(c, c)) for c in cols})
        else:
            under = apply_map(u, {**sk, **shine_map(sk), **skin_like_map(cols, sk), **dye})
        if not own_body:
            # (the under image's skin, and the skin's colours on the body worn: see _cloth_gaps)
            urgb = u[..., :3].astype(np.int64)
            sc = [(a << 16) | (b << 8) | d
                  for a, b, d in list(SKIN) + [SHINE] + list(skin_like_map(cols, {s: s for s in SKIN}))]
            skin_under = np.zeros_like(u)
            skin_under[..., 3] = np.where((u[..., 3] == 255) & np.isin((urgb[..., 0] << 16) | (urgb[..., 1] << 8)
                                                                       | urgb[..., 2], sc), 255, 0)
            skin_tones = [(a << 16) | (b << 8) | d for a, b, d in
                          {tuple(sk.get(s, s)) for s in SKIN} | {tuple(v) for v in shine_map(sk).values()} | {SHINE}]
            # (the hair's own sheet's clothes in its under image, foreign to every head and to the body worn: see
            # _foreign_gaps)
            hair_sheet = {names["hair"]} | set(metas["hair"].get("also", []))
            cloth_cols = {int(col[1:], 16) for n, m in lib.parts["body"].items()
                          if ({n} | set(m.get("also", []))) & hair_sheet
                          for rp in m["ramps"] if rp["role"].startswith("cloth") for col in rp["colors"]}
            # (a colour a head, face or hair part holds only as an accent, an ornament of another sheet such as the
            # gold of a collar's ends kept beside the jaw, counts only when that part is worn: left in a gap by the
            # hair's under image it is that sheet's clothes all the same)
            cloth_cols -= {int(col[1:], 16) for slot in ("head", "face", "hair") for n, m in lib.parts[slot].items()
                           for rp in m["ramps"] if rp["role"] != "accent" or n == names[slot] for col in rp["colors"]}
            cloth_cols -= {int(col[1:], 16) for rp in metas["body"]["ramps"] for col in rp["colors"]}
            cloth_cols = np.array(sorted(cloth_cols), np.int64)
    anchors = metas["body"]["anchors"]
    out = np.zeros((ROWS * FH, COLS * FW, 4), np.uint8)
    for r in range(ROWS):
        cy, cx = lib.canon[r]
        cs = [c for c in range(COLS) if frames is None or (r, c) in frames]
        if not cs:
            continue
        # head rows that leave the frame at the top in any walk frame of this facing are left out of all of them, so
        # a tall hat does not lose and regain its top row as the body bobs
        clip = cy - min(anchors[r][c][0] for c in cs)
        if (bald_tones is not None and metas["hat"] and r in metas["hat"].get("seat_crown", ())
                and not any(metas["hat"].get(k) for k in ("open", "shade", "under_own_hair_px"))):
            # on the bald head a crown is seated on the skull before anything is drawn (see _bald_crown_shift): the
            # hat and its allow mask move together, in every walk frame of the facing
            band = slice(r * PH, (r + 1) * PH)
            hats = {c: sheets["hat"][band, c * PW:(c + 1) * PW, 3] > 0 for c in range(COLS)}
            skulls = {c: (sheets["head"][band, c * PW:(c + 1) * PW, 3] > 0)
                      | ((sheets["face"][band, c * PW:(c + 1) * PW, 3] > 0) if "face" in sheets and r != UP else False)
                      for c in range(COLS)}
            move = _bald_crown_shift(hats, skulls, r, cy, {c: (anchors[r][c][0] - cy, anchors[r][c][1] - cx)
                                                          for c in range(COLS)})
            if move:
                dy, dx = move
                sheets["hat"] = sheets["hat"].copy()        # never the library's cached image
                allow = allow.copy() if allow is not None else None
                for c in range(COLS):
                    cols = slice(c * PW, (c + 1) * PW)
                    sheets["hat"][band, cols] = _moved(sheets["hat"][band, cols], dy, dx, 0)
                    if allow is not None:
                        allow[band, cols] = _moved(allow[band, cols], dy, dx, 255)
        if metas["hat"] and clip > _sheet_clip(lib, metas["hat"], r):
            # a tall hat rising past the frame's top on a body that carries the head high is squashed to fit where
            # its crown has rows to spare (see _squash_rows): the rows taken out, the same in every walk frame of the
            # facing, its allow mask and the head-space marks that go with the hat moving with it; what still rises
            # past the top is cut as before, its new top row drawn as an outline (see _top_outline)
            band = slice(r * PH, (r + 1) * PH)
            hats = {c: sheets["hat"][band, c * PW:(c + 1) * PW] for c in range(COLS)}
            heads = sheets["head"][band, :, 3] > 0 if "head" in sheets else np.zeros((PH, 1), bool)
            below = int(np.flatnonzero(heads.any(1))[0]) if heads.any() else PH
            top = min((int(np.flatnonzero((h[..., 3] > 0).any(1))[0]) for h in hats.values() if h[..., 3].any()),
                      default=PH)
            taken = _squash_rows(hats, below, clip - top) if top < clip else []
            if taken and any(hr == r and min(y, sy) <= max(taken)
                             for hr, _, y, _, sy, _ in metas["hat"].get("hat_tie_roots", ())):
                taken = []
            if top < clip:
                sheets["hat"] = sheets["hat"].copy()        # never the library's cached image
            if taken:
                def lower(y):
                    return y + sum(1 for t in taken if t > y)
                allow = allow.copy() if allow is not None else None
                for c in range(COLS):
                    cols = slice(c * PW, (c + 1) * PW)
                    sheets["hat"][band, cols] = _squash_map(sheets["hat"][band, cols], taken, 0)
                    if allow is not None:
                        allow[band, cols] = _squash_map(allow[band, cols], taken, 255)
                    if hat_shade is not None:
                        hat_shade[band, cols] = _squash_map(hat_shade[band, cols], taken, False)
                    if band_bed is not None:
                        band_bed[band, cols] = _squash_map(band_bed[band, cols], taken, False)
                    for marks in (hat_open, bridged):
                        if (r, c) in marks:
                            marks[(r, c)] = [(lower(y), x) for y, x in marks[(r, c)] if y not in taken]
                    if (r, c) in drawn_px:
                        drawn_px[(r, c)] = {(lower(y), x) for y, x in drawn_px[(r, c)] if y not in taken}
            if top + len(taken) < clip:
                _top_outline({c: sheets["hat"][band, c * PW:(c + 1) * PW] for c in range(COLS)}, clip)
        if metas["hair"] and clip > _sheet_clip(lib, metas["hair"], r):
            # (so is hair rising past the frame's top: its new top row there drawn as its outline, see _top_outline;
            # neither when the part's own sheet already cut it there or lower, and drew it so)
            band = slice(r * PH, (r + 1) * PH)
            if (sheets["hair"][band][:clip, :, 3] > 0).any():
                sheets["hair"] = sheets["hair"].copy()      # never the library's cached image
                _top_outline({c: sheets["hair"][band, c * PW:(c + 1) * PW] for c in range(COLS)}, clip)
        if metas["hair"]:
            # hair hanging past the frame's bottom on a body that carries the head low (a floor-length tail on a short
            # sheet) is cut there by the frame: its last row in the frame is drawn as its outline (see _tail_end); not
            # when the hair's own sheet reaches as low, where the frame never cut it or the sheet drew it so
            band = slice(r * PH, (r + 1) * PH)
            floors = {c: FH - 1 - anchors[r][c][0] + cy for c in range(COLS)}
            if min(floors.values()) < _sheet_floor(lib, metas["hair"], r):
                layers = []
                if any((sheets["hair"][band, c * PW:(c + 1) * PW][floors[c] + 1:, :, 3] > 0).any() for c in range(COLS)):
                    sheets["hair"] = sheets["hair"].copy()  # never the library's cached image
                    layers.append({c: sheets["hair"][band, c * PW:(c + 1) * PW] for c in range(COLS)})
                if behind is not None and any((behind[band, c * PW:(c + 1) * PW][floors[c] + 1:, :, 3] > 0).any()
                                              for c in range(COLS)):
                    behind = behind.copy()
                    layers.append({c: behind[band, c * PW:(c + 1) * PW] for c in range(COLS)})
                if layers:
                    _tail_end(layers, floors)
        ear_shut = None
        if allow is not None and metas["hair"]:
            # a skin pixel the hair holds in every walk frame of the facing, lined up on the head (the pointed ear an
            # elf's hair carries beside the head), that the hat's allow mask lets through in some walk frames but not
            # in others is left out of all of them; so is a piece of it the hat and its allow mask leave showing in
            # some walk frames, none of whose pixels shows in all of them (the ear's tip beside a hood's edge that
            # the hood swings over in the steps). Shown in some frames only, the piece blinks beside the hood or veil,
            # which its own sheet drew over its own hair there. An ear the hood's edge slides over while part of it
            # shows in every frame keeps that edge, as the hair round a hood does
            held = {hex_rgb(h) for rp in metas["hair"].get("ramps", ()) if rp["role"] == "skin"
                    for h in rp["colors"]} & set(SKIN)
            if held:
                band = slice(r * PH, (r + 1) * PH)
                hp = lib.image(metas["hair"]["file"])[band]
                held = np.array(sorted(held), np.uint8)
                ear = np.logical_and.reduce([
                    (f[..., 3] > 0) & (f[..., None, :3] == held).all(-1).any(-1)
                    for f in (hp[:, c * PW:(c + 1) * PW] for c in range(COLS))])
                if ear.any():
                    frs = [allow[band, c * PW:(c + 1) * PW] > 0 for c in range(COLS)]
                    some, every = np.logical_or.reduce(frs), np.logical_and.reduce(frs)
                    ear_shut = {c: ear & some & ~every for c in range(COLS)}
                    seen = {c: ear & frs[c] & ~ear_shut[c] & ~(sheets["hat"][band, c * PW:(c + 1) * PW, 3] > 0)
                            for c in range(COLS)}
                    core = np.logical_and.reduce(list(seen.values()))
                    for c in range(COLS):
                        for ys, xs in _components(seen[c], diag=True):
                            if not core[ys, xs].any():
                                ear_shut[c][ys, xs] = True
        staged, slots, drawn, shed, clipped, gone, below_hat, settle = {}, {}, {}, {}, {}, {}, {}, {}
        horn_runs = []      # each walk frame's fringe tips out in front of a cover hat (see the crumb search)
        wedges = {}         # the bun wedge each walk frame finds (see _wedges, _steady_wedges)
        antennas = {}       # the bun side each walk frame finds standing above the hat beside it (see _antennas)
        spikes = {}         # the spikes of hair each walk frame finds beside a top or cover hat (see _hat_spikes)
        drew = {}           # where the hair part draws hair in each such walk frame, hidden or not
        crumbs = {}         # the crumbs of hair among them, whose spots the gap fill may still close
        hidden = {}         # the hair the hat's allow mask hid, where it hid it (see _close_hidden_slots)
        masked = {}         # the same, in every walk frame where the hat hid some
        pocketed, hid_at = {}, {}   # the pocket pixels filled with hidden hair, and that hair, per walk frame
        lift = {}           # the hair's collar pixels the worn body's collar goes back over, per walk frame
        if any(k[0] == r for k in collar):
            # (head space) what the worn body draws above the chin in each walk frame of the facing
            tops = {}
            for c in range(COLS):
                ay, ax = anchors[r][c]
                ys, xs = np.nonzero(sheets["body"][r * FH:r * FH + ay + CHIN + 1, c * FW:(c + 1) * FW, 3] > 0)
                tops[c] = set(zip((ys - ay + cy).tolist(), (xs - ax + cx).tolist()))
            # a spot where the worn body has its collar in some walk frame but the own sheet draws the hair over the
            # collar there (a strap that swings across the back as the character walks) is left as hair in all of
            # them: lifted in some frames only, a collar that stays put would blink
            # (on the hair's own sheet's body every spot is lifted where its walk frame lists it: the body is the one
            # the sheet drew, so what moves is the sheet's own drawing, and holding it back left the hair over a strap)
            for c in cs:
                lift[c] = [p for p in collar.get((r, c), ())
                           if own_body or all(p in collar.get((r, c2), ()) or p not in tops[c2] for c2 in range(COLS))]
        opn = {}            # the hat's open pixels in each walk frame (see hat_open)
        seen_at = {}        # on the hair's own body, what its own sheet showed open in each step (see seen_open)
        band_air, band_root = set(), set()  # a bridged band's spots clipped, and kept as a tail's root, in any walk frame
        band_at = {}        # the band's bed and its hat frame in each walk frame (see _band_bed, _band_air)
        for c in cs:
            ay, ax = anchors[r][c]
            oy, ox = ay - cy, ax - cx
            opn[c] = _open_mask(hat_open.get((r, c), ()), oy, ox)
            canvas = sheets["body"][r * FH:(r + 1) * FH, c * FW:(c + 1) * FW].copy()
            body_op = canvas[..., 3] > 0
            who = np.where(body_op, LAYERS["body"], 0)

            def part(slot):
                p = (behind if slot == "behind" else sheets[slot])[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW]
                if clip > 0:
                    p = p.copy()
                    p[:clip] = 0
                return p
            cover = np.zeros((FH, FW), bool)
            al = allow[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW] if allow is not None else None
            hair_al = np.where(ear_shut[c], 0, al) if ear_shut is not None and ear_shut[c].any() else al
            top = canvas.copy()
            top[ay + CHIN + 1:] = 0             # the body above the chin line: collars, scarves, raised arms
            def lay(slot, painted, who=who):
                who[painted] = LAYERS[slot]
                return painted
            if "head" in sheets:
                cover |= lay("head", _paste(canvas, part("head"), oy, ox))
            if "face" in sheets and r != UP:
                cover |= lay("face", _paste(canvas, part("face"), oy, ox))
            if "head" in sheets:
                # the head is whole now, so what the body had in front of it goes back on top (but for the beard of a
                # face from another sheet, which hangs over it: see beard_over)
                m = top[..., 3] > 0
                if beard_over is not None and r != UP:
                    m &= ~_shift_mask(beard_over[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW], oy, ox)
                canvas[m] = top[m]
                lay("top", m)
            hair_op = np.zeros((FH, FW), bool)
            hid = None
            pre = (canvas.copy(), who.copy(), cover.copy())     # what the hair and hat are drawn over
            if "hair" in sheets:
                if behind is not None:
                    # the hair behind an elf's ear or a shoulder shows only where nothing is drawn yet: beside a head
                    # with no such ear, past the edge of a narrower body
                    back = part("behind").copy()
                    ys, xs = np.nonzero(back[..., 3] > 0)
                    ty, tx = ys + oy, xs + ox
                    ok = (ty >= 0) & (ty < FH) & (tx >= 0) & (tx < FW)
                    shut = who[ty[ok], tx[ok]] != 0
                    back[ys[ok][shut], xs[ok][shut]] = 0
                    # and only in pieces that still join the hair: a tip that would show alone, below a narrower
                    # body's leg the rest of it hangs behind, stays hidden
                    near = _grow8(part("hair")[..., 3] > 0)
                    for ys, xs in _components(back[..., 3] > 0):
                        if not near[ys, xs].any():
                            back[ys, xs] = 0
                    hair_op |= lay("hair", _paste(canvas, back, oy, ox, allow=hair_al))
                hair_op |= lay("hair", _paste(canvas, part("hair"), oy, ox, allow=hair_al))
                cover |= hair_op
                if al is not None:
                    # the hair the hat's allow mask hid
                    whole = np.zeros((FH, FW, 4), np.uint8)
                    hid = _paste(whole, part("hair"), oy, ox) & ~hair_op
                    if hair_al is not al:
                        # (not the ear pixels left out above: no pocket or slot fill brings them back in one frame)
                        hid &= ~_paste(np.zeros((FH, FW, 4), np.uint8), part("hair"), oy, ox,
                                       allow=ear_shut[c].astype(np.uint8))
                if lift.get(c):
                    # a collar its own sheet draws over the hair (a fur collar or a ruff seen from behind, risen over
                    # the nape): the hair there is the back of the head rebuilt under it, for other bodies. The body
                    # worn draws what it has above the chin back on top there, as the own sheet does; a body with
                    # nothing there keeps the hair
                    # (the hair's own sheet's body below the chin line too: a shoulder pad its sheet draws over the
                    # tip of a lock, which a patch fills for other bodies)
                    over = sheets["body"][r * FH:(r + 1) * FH, c * FW:(c + 1) * FW] if own_body else top
                    back = _open_mask(lift[c], oy, ox) & hair_op & (over[..., 3] > 0)
                    if back.any():
                        canvas[back] = over[back]
                        hair_op &= ~back
                        lay("top", back)
            hat_op = np.zeros((FH, FW), bool)
            if "hat" in sheets:
                below_hat[c] = (canvas.copy(), who.copy(), cover.copy())    # what the hat is drawn over
                hp = part("hat")
                joined = None
                if (r, c) in under_own_px and r not in under_own:
                    # (the hat's pixels its own sheet draws its hair over, where that hair is drawn, go before the
                    # pieces seen between the locks are judged: those stand as that sheet draws them)
                    hy, hx = np.array(under_own_px[(r, c)]).T
                    ty, tx = hy + oy, hx + ox
                    ok = (ty >= 0) & (ty < FH) & (tx >= 0) & (tx < FW)
                    over = np.zeros(len(hy), bool)
                    over[ok] = who[ty[ok], tx[ok]] == LAYERS["hair"]
                    if over.any():
                        hp = hp.copy()      # never the library's cached image
                        hp[hy[over], hx[over]] = 0
                elif (r, c) in bridged and (r, c) not in under_own_px:
                    # (under another hair those pixels bridge the band's pieces: they go or stay with them)
                    joined = np.zeros(hp.shape[:2], bool)
                    joined[tuple(np.array(bridged[(r, c)]).T)] = True
                kept = _drop_peeks(hp, al, who, oy, ox, joined, cx if r in (0, UP) else None)
                ys, xs = np.nonzero((hp[..., 3] > 0) & (kept[..., 3] == 0))
                gone.setdefault(c, []).extend(zip(ys.tolist(), xs.tolist()))
                fitted = not names["hair"] and metas["hat"].get("fitted_band")
                if joined is not None or fitted:
                    # (a band bridged for other hairs keeps its own hairstyle's width: where nothing is under it on
                    # this head it is clipped, and the spot goes from every walk frame of the facing, see below)
                    if fitted:
                        # A knotless band rests against the bare head around its entire circumference.
                        bed = kept[..., 3] > 0
                    else:
                        source_bed = band_bed[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW] if band_bed is not None else None
                        bed = _band_bed(kept, al, joined, source_bed)
                    band_at[c] = (bed, kept)
                    air, root = _band_air(kept, bed, who, oy, ox)
                    band_root |= set(zip(*[v.tolist() for v in np.nonzero(root)]))
                    if air.any():
                        band_air |= set(zip(*[v.tolist() for v in np.nonzero(air)]))
                        kept = kept.copy()      # never the library's cached image
                        kept[air] = 0
                if r in under_own:
                    # (the hat's own sheet draws its hair over it in this facing: what that hair covers stays hair)
                    ys, xs = np.nonzero(kept[..., 3] > 0)
                    ty, tx = ys + oy, xs + ox
                    ok = (ty >= 0) & (ty < FH) & (tx >= 0) & (tx < FW)
                    hair_over = np.zeros(len(ys), bool)
                    hair_over[ok] = who[ty[ok], tx[ok]] == LAYERS["hair"]
                    if drawn_px:
                        drawn_here = drawn_px.get((r, c), set())     # (not `mine`: sheet_of_hair reads that)
                        hair_over &= np.array([(y, x) in drawn_here for y, x in zip(ys.tolist(), xs.tolist())], bool)
                    if hair_over.any():
                        kept = kept.copy()      # never the library's cached image
                        kept[ys[hair_over], xs[hair_over]] = 0
                if hat_shade is not None and r != UP:
                    # (the hat's shading on the face goes under what the face draws there in its own colours, where
                    # the face is what shows: not under hair or a collar drawn over it)
                    ys, xs = np.nonzero(hat_shade[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW] & (kept[..., 3] > 0)
                                        & face_own[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW])
                    ty, tx = ys + oy, xs + ox
                    ok = (ty >= 0) & (ty < FH) & (tx >= 0) & (tx < FW)
                    shaded = np.zeros(len(ys), bool)
                    shaded[ok] = who[ty[ok], tx[ok]] == LAYERS["face"]
                    if shaded.any():
                        kept = kept.copy()      # never the library's cached image
                        kept[ys[shaded], xs[shaded]] = 0
                hat_op = lay("hat", _paste(canvas, kept, oy, ox))
                cover |= hat_op
                if al is not None and hat_op.any():
                    # the edge of the head showing through a notch in the hat's outline (the dip in a fedora's crown
                    # seen from behind) where the hat's own sheet drew the air: the skull a hat sits on is wider
                    # than the one its sheet drew, and its pink outline pokes out of the dip. The head is hidden
                    # there, as it is under the rest of the hat; inside the outline it stays (a hood's opening)
                    ys, xs = np.nonzero((who == LAYERS["head"]) & _grow8(canvas[..., 3] == 0))
                    py, px = ys - oy, xs - ox
                    ok = (py >= 0) & (py < PH) & (px >= 0) & (px < PW)
                    ys, xs, py, px = ys[ok], xs[ok], py[ok], px[ok]
                    shut = al[py, px] == 0
                    ys, xs = ys[shut], xs[shut]
                    if len(ys):
                        under_px = sheets["body"][r * FH + ys, c * FW + xs]
                        canvas[ys, xs] = under_px
                        who[ys, xs] = np.where(under_px[:, 3] > 0, LAYERS["body"], 0)
                        cover[ys, xs] = False
            if hid is not None and hat_op.any() and hid.any():
                # a pocket of the background the hat and the hair shut in, all of it hair the allow mask hid (a fold in
                # a hood's back, the hair showing past it on either side): the hair shows there, as anywhere it lies
                # around the hat, or the pocket is a hole through the head. It cannot reach the air
                op = canvas[..., 3] > 0
                for ys, xs in _components(~op):
                    if len(ys) <= SEAL_PX and ys.min() > 0 and xs.min() > 0 and ys.max() < FH - 1 and xs.max() < FW - 1                             and hid[ys, xs].all():
                        piece = np.zeros((FH, FW), bool)
                        piece[ys, xs] = True
                        if (_grow8(piece) & hat_op).any():
                            canvas[ys, xs] = whole[ys, xs]
                            hair_op[ys, xs] = True
                            hid[ys, xs] = False
                            cover[ys, xs] = True
                            lay("hair", piece)
                            pocketed.setdefault(c, set()).update(zip((ys - oy).tolist(), (xs - ox).tolist()))
                hid_at[c] = (whole, hid)
            if (hair_op | hat_op).any():
                # the clip at the top, the frame's sides or a hat's allow mask can cut the tip off a spike, a strand or a
                # feather, leaving a pixel or two of it floating in the air. Long hair on a body whose head sits lower
                # runs past the frame's foot, and the clip there can leave a little more of a curled tip floating, its
                # lock lost below the frame. So can the allow mask, hiding a lock's root beside the hat (a ribbon's
                # tail flying out past a cap that hides its band): a piece of hair that ran on into hidden hair
                op = canvas[..., 3] > 0
                for ys, xs in _components(op, diag=True):
                    edge = ys.min() == 0 or xs.min() == 0 or ys.max() == FH - 1 or xs.max() == FW - 1
                    cut = False
                    if not edge and hid is not None and len(ys) <= CLIPPED_PX and (who[ys, xs] == LAYERS["hair"]).all():
                        piece = np.zeros((FH, FW), bool)
                        piece[ys, xs] = True
                        cut = bool((_grow8(piece) & hid).any())
                    if len(ys) <= (CLIPPED_PX if edge or cut else 3) and (hair_op | hat_op)[ys, xs].all():
                        if not edge and (who[ys, xs] == LAYERS["hat"]).all():
                            gone.setdefault(c, []).extend(zip((ys - oy).tolist(), (xs - ox).tolist()))
                        canvas[ys, xs] = 0
                        cover[ys, xs] = False
                        who[ys, xs] = 0
                        if edge:
                            clipped.setdefault(c, []).extend(zip((ys - oy).tolist(), (xs - ox).tolist()))
                if hid is not None and hid.any():
                    # the tip of a lock the allow mask cut from its root can be left lying against the clothes alone,
                    # touching them only at a corner or along an edge (a lock a step swings forward under a helmet's
                    # chin guard, its tip below the guard's line): with no hair, head, face or hat beside it, it is a
                    # stray mark on the figure, not hair. It goes like a piece floating in the air. A tip only a pixel
                    # from the rest of its lock across what was hidden (a tail's end below a seam a hood's mask cut) is
                    # still read as the lock's end, and the gaps closed later join it up again: it stays. So does a tip
                    # whose lock the mask hid all the way up under the hat (a lock a step swings out below a hood's
                    # side): it comes out from under the hat, as hair does at any hat's edge
                    held = np.isin(who, (LAYERS["head"], LAYERS["face"], LAYERS["hat"]))
                    hair_now = who == LAYERS["hair"]
                    beneath = np.zeros((FH, FW), bool)
                    for ys, xs in _components(hid, diag=True):
                        if hat_op[ys, xs].any():
                            beneath[ys, xs] = True
                    for ys, xs in _components(who == LAYERS["hair"], diag=True):
                        if (len(ys) > CLIPPED_PX or ys.min() == 0 or xs.min() == 0 or ys.max() == FH - 1
                                or xs.max() == FW - 1):
                            continue
                        piece = np.zeros((FH, FW), bool)
                        piece[ys, xs] = True
                        ring = _grow8(piece) & ~piece
                        if ((ring & hid).any() and not (ring & held).any() and not (ring & beneath).any()
                                and not (_grow8(ring & hid) & hair_now & ~piece).any()):
                            canvas[ys, xs] = 0
                            cover[ys, xs] = False
                            who[ys, xs] = 0
            if hid is not None and hat_op.any() and hid.any():
                masked[c] = hid.copy()
            if r == UP and hid is not None and hat_op.any() and hid.any():
                # (from behind only: from the front and the side the hair a brim or a hood's side hides beside the
                # face is meant to be hidden, and the collar there is the body's)
                hidden[c] = np.where(hid[..., None], whole, 0).astype(np.uint8)
            if hat_op.any():
                settle[c] = _settle(canvas, hat_op, ay, oy, ox)
            if hair_op.any() and hat_op.any():
                # a crumb of the hair the hat's allow mask leaves on the sprite's outer edge against the hat (a pixel of
                # a sideburn by a brim's tip, the outline of a fuller hairstyle just past a cap's side or a hood's hem):
                # a speck the hat seems to shed. The standing frames find it, and it goes from every walk frame of the
                # facing: a step's locks swung aside can leave a crumb of their own, and a pixel gone only while
                # stepping would blink. Under the hair's own sheet's hat (own_hat) a crumb is that sheet's own (the
                # fringe tips a cap's peak lets peek out from the side) and stays
                air = np.pad(canvas[..., 3] == 0, 1, constant_values=True)
                hat_p = np.pad(who == LAYERS["hat"], 1)
                for ys, xs in _components(who == LAYERS["hair"], diag=True):
                    if len(ys) > 3 or own_hat:
                        continue
                    ny = (ys[:, None] + 1 + np.array([-1, -1, -1, 0, 0, 1, 1, 1])[None]).ravel()
                    nx = (xs[:, None] + 1 + np.array([-1, 0, 1, -1, 1, -1, 0, 1])[None]).ravel()
                    if air[ny, nx].any() and hat_p[ny, nx].any() and not _walled(who, pre[0], ys, xs):
                        shed.setdefault(c, []).extend(zip((ys - oy).tolist(), (xs - ox).tolist()))
                if hid is not None and hid.any():
                    # and a stub of hair the mask leaves jutting out at the hat's edge (see _spurs), the same way
                    shed.setdefault(c, []).extend((y - oy, x - ox) for y, x in _spurs(canvas, who, hid))
                    # and, seen from the side, the foot of a bun the mask cut away, left jutting out past the hat's
                    # back as a wedge several rows tall (see _wedges): found here, it goes once every walk frame of
                    # the facing is drawn (see _steady_wedges)
                    wedges[c] = _wedges(canvas, who, hid, r, ax)
                    # and, seen from the front or behind, the side of a bun the mask cut away, left standing above a
                    # hat narrower than the hair beside it as a spike (see _antennas): the same way
                    antennas[c] = _antennas(canvas, who, hid, r)
                if metas["hat"].get("kind") in ("top", "cover") and not own_hat:
                    # and a spike of hair left in the air beside a top or cover hat's crown, or the cut-off foot of a
                    # wide hairstyle left as a horn below its hem (see _hat_spikes): it goes from this walk frame,
                    # what it was drawn over showing again
                    shows = None
                    if metas["hat"].get("kind") == "cover":
                        # (where the hat's own sheet shows its own hair beside it, lined up on this frame)
                        hat_hair = lib.base("hair", lib.base("hat", names["hat"]))
                        shows = np.zeros((FH, FW), bool)
                        if hat_hair:
                            # (seen from the side, all of it where it shows its own hair behind the hat: the back of
                            # a hairstyle hanging out below it, as the back view shows it)
                            own_img = lib.image(lib.parts["hair"][hat_hair]["file"])
                            if r in (LEFT, RIGHT) and (own_img[UP * PH:(UP + 1) * PH, :, 3] > 0).any():
                                shows[:] = True
                            sy, sx = np.nonzero(own_img[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW, 3] > 0)
                            sy, sx = sy + oy, sx + ox
                            inside = (sy >= 0) & (sy < FH) & (sx >= 0) & (sx < FW)
                            shows[sy[inside], sx[inside]] = True
                    spikes[c] = _hat_spikes(canvas, who, hid, r, pre[1], shows, crumbs.setdefault(c, set()))
                    drew[c] = whole[..., 3] > 0 if hid is not None else hair_op.copy()
                if (r in (LEFT, RIGHT) and metas["hat"].get("kind") in ("top", "cover") and not own_hat
                        and hid is not None):
                    # and, seen from the side under a top hat (a brimmed hat, a cap), the front edge of a fringe drawn
                    # forward of the face, the fringe itself under the hat or hidden by its allow mask: a strand of
                    # hair (8-connected, apart from the rest of the hair) one pixel thick (two on three rows at
                    # the most) running down WIRE_ROWS rows or more from the hat, of WIRE_PX pixels or fewer, wholly
                    # in front of the skull's front and no lower than the chin line, every pixel of it touching the
                    # air, nothing drawn under it but for two pixels at the most, and touching hair the hat covers or
                    # its mask hid. Its own sheet draws it as the edge of a full fringe; left alone it is a wire of
                    # hair colour from the brim down the air in front of the face. It goes as a crumb does. A lock
                    # two pixels thick, hair lying on the face, and a strand under the hair's own sheet's hat stay
                    op = canvas[..., 3] > 0
                    air_near = _grow8(~op)
                    hat_m = who == LAYERS["hat"]
                    lost = hid | (hat_m & (whole[..., 3] > 0))
                    # (under a cover hat too, a hood or a turban, where the same strand runs down the hat's front
                    # edge; not within a pixel of where the hat's own sheet shows its own hair, which is that hat's
                    # look on any hairstyle. All but two of its pixels touch the air: the brim or the hood's edge
                    # shuts in a pixel of it in one side view and not in its mirror image, and the wire went from
                    # one side view alone)
                    wire_own = None
                    wire_hair = lib.base("hair", lib.base("hat", names["hat"]))
                    if wire_hair and metas["hat"].get("kind") == "cover":
                        wire_own = _grow8(_shift_mask(
                            lib.image(lib.parts["hair"][wire_hair]["file"])[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW, 3] > 0,
                            oy, ox))
                    for ys, xs in _components(who == LAYERS["hair"], diag=True):
                        rows = np.bincount(ys - ys.min())
                        if (len(rows) < WIRE_ROWS or len(ys) > WIRE_PX or rows.max() > 2 or (rows > 1).sum() > 3
                                or ys.max() > ay + CHIN
                                or (xs.max() >= ax - HORN_FRONT if r == LEFT else xs.min() <= ax + HORN_FRONT)):
                            continue
                        piece = np.zeros((FH, FW), bool)
                        piece[ys, xs] = True
                        ring = _grow8(piece) & ~piece
                        if (not (ring & hat_m)[:ys.min() + 1].any() or not (ring & lost).any()
                                or (~air_near[ys, xs]).sum() > 2 or (pre[1][ys, xs] != 0).sum() > 2
                                or wire_own is not None and wire_own[ys, xs].any()):
                            continue
                        shed.setdefault(c, []).extend(zip((ys - oy).tolist(), (xs - ox).tolist()))
                        # (and a step's strand swung a pixel aside goes whole with the standing frames', as a
                        # fringe's tip does: see horn_near)
                        horn_runs.append((c, set(zip((ys - oy).tolist(), (xs - ox).tolist()))))
                if r in (LEFT, RIGHT):
                    # and, seen from the side, a nub of hair poking out through the hat's side or back above its lower
                    # edge, with the hat above it, below it and all round it but for the air (a longer hairstyle's
                    # back showing in a notch of a hood's outline above its cape): a stray pixel on the hat's outline,
                    # not hair hanging below it. Behind the head only: in front, a tuft of the fringe between a
                    # helmet and its visor, or a brim and the goggles on it, is meant
                    op = canvas[..., 3] > 0
                    hat_m = who == LAYERS["hat"]
                    for ys, xs in _components(who == LAYERS["hair"], diag=True):
                        if not 3 < len(ys) <= NUB_PX or (xs.min() <= ax if r == LEFT else xs.max() >= ax):
                            continue
                        piece = np.zeros((FH, FW), bool)
                        piece[ys, xs] = True
                        ring = _grow8(piece) & ~piece & op
                        x0, x1 = max(xs.min() - 1, 0), xs.max() + 2
                        if (ring.any() and hat_m[ring].all() and (~op & _grow8(piece)).any()
                                and hat_m[ys.max() + 1:, x0:x1].any() and hat_m[:ys.min(), x0:x1].any()):
                            shed.setdefault(c, []).extend(zip((ys - oy).tolist(), (xs - ox).tolist()))
                    if hid is not None and hid.any():
                        # and in front of the face, the end of a lock the allow mask cut from its root, out in the air
                        # past the front of a helmet or hood whose own sheet shows no hair, with nothing round it but
                        # the hat (a longer fringe below the line of its brow). Not under a brim, whose fringe is
                        # meant to show below it; nor a tuft with the hat above and below it (between a helmet and
                        # its visor). Under a hat whose own sheet shows hair too, only a piece wholly above the hat's
                        # lowest row in the columns from it back to the head's centre (beside a helmet's front wall
                        # that goes on down past it): a fringe hanging below the hat there is meant to show. Under
                        # another sheet's brim, though, a piece with the brim above it and the background between it
                        # and the face on some row (on the others the air and then the hat, the face or other hair)
                        # goes: it floats in front of the face as a drip from the brim, its root (the fringe it hung
                        # from) hidden
                        wraps = metas["hat"].get("covers_hair")
                        hat_cols = hat_m.any(0)
                        wall_low = np.where(hat_cols, FH - 1 - np.argmax(hat_m[::-1], 0), -1)
                        hid_near = _grow8(hid)
                        for ys, xs in _components(who == LAYERS["hair"], diag=True):
                            if len(ys) > CLIPPED_PX or (xs.max() >= ax if r == LEFT else xs.min() <= ax):
                                continue
                            piece = np.zeros((FH, FW), bool)
                            piece[ys, xs] = True
                            ring = _grow8(piece) & ~piece & op
                            if not ring.any() or not hat_m[ring].all() or not hid_near[ys, xs].any():
                                continue
                            x0, x1 = xs.min(), xs.max() + 1
                            if hat_m[ys.max() + 1:, x0:x1].any() and hat_m[:ys.min(), x0:x1].any():
                                continue
                            if not wraps:
                                w0, w1 = (xs.min(), ax + 1) if r == LEFT else (ax, xs.max() + 1)
                                if not (wall_low[w0:w1] > ys.max()).any():
                                    # (the drip: on every row, from its inner edge towards the head's centre, the
                                    # air and then the hat, the hair, the head or the face; on some row the air and
                                    # then the head or the face)
                                    gaps = []
                                    for y in sorted(set(ys.tolist())):
                                        x, step = (xs[ys == y].max() + 1, 1) if r == LEFT else (xs[ys == y].min() - 1, -1)
                                        n = 0
                                        while 0 <= x < FW and canvas[y, x, 3] == 0 and (x < ax if r == LEFT else x > ax):
                                            x, n = x + step, n + 1
                                        lid = who[y, x] if 0 <= x < FW else 0
                                        gaps.append((n, lid))
                                    drip = (not own_hat and hat_m[:ys.min(), x0:x1].any()
                                            and all(lid in (LAYERS["hat"], LAYERS["hair"], LAYERS["head"], LAYERS["face"]) for n, lid in gaps)
                                            and any(n and lid in (LAYERS["head"], LAYERS["face"]) for n, lid in gaps))
                                    if not drip:
                                        continue
                            if all(not (hat_m[y, :xs[ys == y].min()] if r == LEFT else hat_m[y, xs[ys == y].max() + 1:]).any()
                                   for y in set(ys.tolist())):
                                shed.setdefault(c, []).extend(zip((ys - oy).tolist(), (xs - ox).tolist()))
                    if metas["hat"].get("kind") == "cover" and not own_hat:
                        # and above the eyes, the tip of a fringe out in the air in front of a hood, veil or helmet
                        # that wraps the forehead: along a row, from the front, a run of hair in front of the skull's
                        # front with nothing drawn under it (past the profile of the head and face) and the hat right
                        # behind it lies outside the hat's front edge, and reads as a horn on it (a fringe drawn
                        # forward of a bare forehead, worn under a hood whose tip is the front of the head). A fringe
                        # over the forehead, the head under it, stays; so does hair above the skull beside a veil, and
                        # a fringe the hat's own sheet draws under it (own_hat: that sheet's own look). So does a tip
                        # within a pixel of where the hat's own sheet shows its own hair (a fringe peeking out in front
                        # under a headscarf's rim is that hat's look, on any hairstyle)
                        bare = (who == LAYERS["hair"]) & (pre[1] == 0)
                        if r == RIGHT:
                            bare[:, :ax + HORN_FRONT + 1] = False
                        else:
                            bare[:, max(ax - HORN_FRONT, 0):] = False
                        hat_hair = lib.base("hair", lib.base("hat", names["hat"]))     # (not `mine`: sheet_of_hair reads that)
                        if hat_hair:
                            looks = lib.image(lib.parts["hair"][hat_hair]["file"])[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW, 3] > 0
                            if al is not None:
                                looks &= al > 0
                            looks = _grow8(looks)
                        order = range(FW - 1, -1, -1) if r == RIGHT else range(FW)
                        for y in range(min(ay, FH)):
                            run = []
                            for x in order:
                                if canvas[y, x, 3] == 0 and not run:
                                    continue
                                if bare[y, x]:
                                    run.append(x)
                                    continue
                                if run and who[y, x] == LAYERS["hat"] and not (hat_hair and any(
                                        0 <= y - oy < PH and 0 <= rx - ox < PW and looks[y - oy, rx - ox] for rx in run)):
                                    shed.setdefault(c, []).extend((y - oy, rx - ox) for rx in run)
                                    horn_runs.append((c, {(y - oy, rx - ox) for rx in run}))
                                break
                        # and just under the rim, the lower edge of a fringe drawn out in front of the forehead, its
                        # upper part under the hat, left jutting out in front of the rim like a cap's peak: below the
                        # hat's lowest row at the front of the head (the rim), for RIM_PEAK rows and above the eyes, a
                        # run of hair from the front with nothing drawn under it, wholly in front of the rim's front
                        # pixel, goes as a horn does. A fringe the hat's own sheet shows under its rim stays
                        rim = None
                        for y in range(min(ay, FH)):
                            hxs = np.nonzero(who[y] == LAYERS["hat"])[0]
                            hxs = hxs[hxs > ax] if r == RIGHT else hxs[hxs < ax]
                            if len(hxs):
                                rim = (y, int(hxs.max() if r == RIGHT else hxs.min()))
                        if rim is not None:
                            for y in range(rim[0] + 1, min(rim[0] + 1 + RIM_PEAK, ay, FH)):
                                run = []
                                for x in order:
                                    if canvas[y, x, 3] == 0 and not run:
                                        continue
                                    if bare[y, x] and (x > rim[1] if r == RIGHT else x < rim[1]):
                                        run.append(x)
                                        continue
                                    break
                                if run and not (hat_hair and any(
                                        0 <= y - oy < PH and 0 <= rx - ox < PW and looks[y - oy, rx - ox] for rx in run)):
                                    shed.setdefault(c, []).extend((y - oy, rx - ox) for rx in run)
                                    horn_runs.append((c, {(y - oy, rx - ox) for rx in run}))
                        # and what such a tip, or the allow mask, leaves of the fringe's front edge at the eye line or
                        # below it: a piece of hair (8-connected, the tips found above left out) of HORN_REST pixels
                        # or fewer down to the chin line, all of it in front of the skull's front with nothing drawn
                        # under it, touching one of those tips or hair the allow mask hid. The lock it ended is gone,
                        # and it is left as a dot in the air in front of the nose; it goes as a horn does. A piece
                        # within a pixel of where the hat's own sheet shows its own hair stays, as a tip does
                        tips = np.zeros((FH, FW), bool)
                        for sc, run in horn_runs:
                            if sc == c:
                                for hy, hx in run:
                                    tips[hy + oy, hx + ox] = True
                        cut = tips | hid if hid is not None else tips
                        for ys, xs in _components((who == LAYERS["hair"]) & ~tips, diag=True):
                            # (or of HORN_LOCK pixels or fewer, no more than two on any row: the lower end of a
                            # long front lock or of a wispy fringe's edge, a line hanging off the nose)
                            if ((len(ys) > HORN_REST and (len(ys) > HORN_LOCK or np.bincount(ys - ys.min()).max() > 2))
                                    or ys.max() > ay + CHIN or not bare[ys, xs].all()):
                                continue
                            piece = np.zeros((FH, FW), bool)
                            piece[ys, xs] = True
                            if not (_grow8(piece) & cut).any():
                                continue
                            if hat_hair and any(0 <= y - oy < PH and 0 <= x - ox < PW and looks[y - oy, x - ox]
                                                for y, x in zip(ys.tolist(), xs.tolist())):
                                continue
                            shed.setdefault(c, []).extend(zip((ys - oy).tolist(), (xs - ox).tolist()))
                            horn_runs.append((c, set(zip((ys - oy).tolist(), (xs - ox).tolist()))))
                if r != UP and not own_hat:
                    # and a strand of the hair one pixel thick lying along the outside of the hat's edge above the
                    # eyes and running slantwise (a fuller fringe traced round a brim's lower front edge): a line of
                    # hair colour drawn round the hat, not hair showing below it. Every pixel of it touches the air
                    # and the hat, and nothing opaque round it is anything but the hat or a corner of the head. A
                    # tuft 2 pixels thick, a lock touching the face or the rest of the hair, and an upright run
                    # beside a bandana's front stay. The standing frames find it, the same way as a crumb
                    op = canvas[..., 3] > 0
                    hat_m = who == LAYERS["hat"]
                    hat_p = np.pad(hat_m, 1)
                    air_p = np.pad(~op, 1, constant_values=True)
                    for ys, xs in _components(who == LAYERS["hair"], diag=True):
                        if (len(ys) > CLIPPED_PX or ys.max() >= ay or len(set(ys.tolist())) < 3
                                or len(set(xs.tolist())) < 3 or (r == LEFT and xs.max() >= ax)
                                or (r == RIGHT and xs.min() <= ax)):
                            continue
                        py, px = ys + 1, xs + 1
                        if not (air_p[py - 1, px] | air_p[py + 1, px] | air_p[py, px - 1] | air_p[py, px + 1]).all():
                            continue
                        if not np.array([hat_p[py + dy, px + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]).any(0).all():
                            continue
                        piece = np.zeros((FH, FW), bool)
                        piece[ys, xs] = True
                        ring = _grow8(piece) & ~piece & op
                        if (hat_m[ring] | (who[ring] == LAYERS["head"])).all() and (who[ring] == LAYERS["head"]).sum() <= BRIMLINE_HEAD:
                            shed.setdefault(c, []).extend(zip((ys - oy).tolist(), (xs - ox).tolist()))
            drawn[c] = (canvas, who, cover, pre, lay, ay, ax, oy, ox, body_op, hat_op)
        if pocketed:
            # a pocket one walk frame fills is filled in all of them: a step's body a row lower or its locks swung
            # aside shut a pocket between a bandana's tail and the nape that the standing frames leave open at its
            # foot, and filled in the steps alone the curl swelled and shrank as the character walked. Lined up on
            # the head, each frame fills the same pixels where the allow mask hid hair there and the spot is
            # background, in pieces that touch the hat; the hat's open pixels stay open
            spots = set().union(*pocketed.values()) - set(p for k, v in hat_open.items() if k[0] == r for p in v)
            for c in cs:
                if c not in hid_at:
                    continue
                whole, hid = hid_at[c]
                canvas, who, cover, pre, lay, ay, ax, oy, ox, body_op, hat_op = drawn[c]
                add = _open_mask(spots, oy, ox) & hid & (canvas[..., 3] == 0)
                for ys, xs in _components(add):
                    piece = np.zeros((FH, FW), bool)
                    piece[ys, xs] = True
                    if (_grow8(piece) & hat_op).any():
                        canvas[ys, xs] = whole[ys, xs]
                        hid[ys, xs] = False
                        cover[ys, xs] = True
                        lay("hair", piece)
                        if c in hidden:
                            hidden[c][ys, xs] = 0
        # the bun's foot goes in every walk frame of the facing or in none, decided by the standing frames (a step's
        # hat a pixel short at its back corner would keep it while stepping, and it would blink). It goes from each
        # frame, the hair's back edge on its rows taking the wedge tip's colour; what it was drawn over shows again
        for c, (wedge, wedge_edge) in _steady_wedges(drawn, wedges, cs, r).items():
            canvas, who, cover, pre = drawn[c][0], drawn[c][1], drawn[c][2], drawn[c][3]
            for y, x in wedge:
                canvas[y, x], who[y, x], cover[y, x] = pre[0][y, x], pre[1][y, x], pre[2][y, x]
            for (y, x), col in wedge_edge.items():
                canvas[y, x] = col
        # (only when every walk frame finds it, the same lined up on the head: gone in some frames only, or not
        # the same in all of them, the spike would blink)
        found = [{(y - drawn[c][7], x - drawn[c][8]) for y, x in antennas.get(c, ([], {}))[0]} for c in cs]
        if found[0] and all(f == found[0] for f in found):
            for c in cs:
                canvas, who, cover, pre = drawn[c][0], drawn[c][1], drawn[c][2], drawn[c][3]
                for y, x in antennas[c][0]:
                    canvas[y, x], who[y, x], cover[y, x] = pre[0][y, x], pre[1][y, x], pre[2][y, x]
                for (y, x), col in antennas[c][1].items():
                    canvas[y, x] = col
        # (each walk frame its own, and a step's piece the standing frames shed too: see _steady_spikes). Where
        # one went, lined up on the head, no gap fill closes the spot in any walk frame: a step's hood hem lower by
        # the shoulder shuts it in, and filled with the hair's own sheet's colours there the spike came back as a
        # sliver of hair in every frame. A crumb's spot it may still close (the outline where a hat meets the
        # shoulders), drawn as the gap fill and not as the crumb of hair it was
        shed_spikes = set()
        crumb_at = {(y - drawn[c][7], x - drawn[c][8]) for c, crumb in crumbs.items() for y, x in crumb}
        step_bits = set()   # (what a step sheds of a crumb's hair seen whole: a crumb's spot, not opened against the
                            # gap's fill, see _steady_spikes)
        step_fill = {}      # (and where the standing frames show the hat there, the hat's pixel they show; None
                            # for the rest of what the step sheds so)
        fill_was = {}       # (and what each such pixel was, should the gaps need it back: see below)
        loose_px = set() if loose_rows is not None else None    # (a step's loose lock that went whole: see compose)
        # (not seen from the front: there the hair beside a hood's edge frames the face, as p_slotstripe.py keeps it)
        for c, spike in _steady_spikes(drawn, spikes, cs, crumbs, drew, step_bits,
                                       step_fill if r in (LEFT, RIGHT, UP) else None, loose_px).items():
            canvas, who, cover, pre = drawn[c][0], drawn[c][1], drawn[c][2], drawn[c][3]
            for y, x in spike:
                if step_fill.get((c, y, x)) is not None:
                    fill_was[(c, y, x)] = (canvas[y, x].copy(), who[y, x], cover[y, x], drawn[c][10][y, x])
                    canvas[y, x], who[y, x], cover[y, x] = step_fill[(c, y, x)], LAYERS["hat"], True
                    drawn[c][10][y, x] = True
                    continue
                canvas[y, x], who[y, x], cover[y, x] = pre[0][y, x], pre[1][y, x], pre[2][y, x]
                if (not pre[0][y, x, 3] and (y - drawn[c][7], x - drawn[c][8]) not in crumb_at
                        and (c, y - drawn[c][7], x - drawn[c][8]) not in step_bits):
                    shed_spikes.add((y - drawn[c][7], x - drawn[c][8]))
        if loose_px:
            loose_rows.add(r)
        if shed_spikes:
            for c in cs:
                opn[c] = opn[c] | _open_mask(shed_spikes, drawn[c][7], drawn[c][8])
        if r in (LEFT, RIGHT, UP) and not own_hat:
            # a step's lock swung out from under another sheet's hat onto the coat, where no standing frame shows
            # hair, goes whole: see _step_locks (in front the hair by a hood's edge frames the face, and stays; under
            # the hair's own sheet's hat, own_hat, the lock is that sheet's own look)
            for c, lock in _step_locks(drawn, cs).items():
                canvas, who, cover, pre = drawn[c][0], drawn[c][1], drawn[c][2], drawn[c][3]
                for y, x in lock:
                    canvas[y, x], who[y, x], cover[y, x] = pre[0][y, x], pre[1][y, x], pre[2][y, x]
        hat_bare = {}
        if metas["hat"] and not own_hat:
            # a step's hair bared past the outline of another sheet's hat that sways or draws its side in while
            # stepping, where every standing frame shows the hat, is hidden as there: see _hat_sway (where the hat's
            # own sheet draws its own hair there in that step, the source shows hair while stepping, and it stays).
            # Found here, hidden once every other pass is done, so no gap, slot or steady pass sees it gone
            own_b = next((lib.base("hair", n) for n in (spec["hat"], names["hat"]) if n and lib.base("hair", n)), None)
            own_op = lib.image(lib.parts["hair"][own_b]["file"])[..., 3] > 0 if own_b else None
            hat_bare = _hat_sway(drawn, cs, own_op, r)
        if band_air:
            # a bridged band's spot clipped in one walk frame (nothing under it there: a step's hair swung from under
            # it) goes from every walk frame of the facing, or it would blink; what it was drawn over shows again. A
            # spot that is a tail's root in any of them stays in all of them, drawn back where a frame clipped it
            for c in cs:
                if c not in band_at:
                    continue
                canvas, who, cover, hat_op, oy, ox = drawn[c][0], drawn[c][1], drawn[c][2], drawn[c][10], drawn[c][7], drawn[c][8]
                bed, hf = band_at[c]
                bc, bw, bv = below_hat[c]
                for y, x in band_air:
                    ty, tx = y + oy, x + ox
                    if not (0 <= ty < FH and 0 <= tx < FW and bed[y, x]):
                        continue
                    if (y, x) in band_root:
                        if who[ty, tx] == bw[ty, tx] and hf[y, x, 3] > 0:
                            canvas[ty, tx], who[ty, tx], cover[ty, tx], hat_op[ty, tx] = hf[y, x], LAYERS["hat"], True, True
                    elif who[ty, tx] == LAYERS["hat"]:
                        canvas[ty, tx], who[ty, tx], cover[ty, tx] = bc[ty, tx], bw[ty, tx], bv[ty, tx]
                        hat_op[ty, tx] = False
        stands = [c for c in cs if c in (0, 2)] or cs
        # seen from the side, a crumb behind the head only a step finds goes too where every standing frame draws the
        # hat on that spot (a veil's hem hanging narrower in a step, the outline of a longer hairstyle just past it):
        # the hair shows there in that step alone, and would blink; shed, the spot is hidden in every walk frame, as
        # under the hat in the standing ones. In front, hair by the cheek where a band's tail swings aside is meant.
        hat_at = [{(y - drawn[sc][7], x - drawn[sc][8]) for y, x in zip(*np.nonzero(drawn[sc][1] == LAYERS["hat"]))}
                  for sc in stands]
        step_crumbs = {p for c in cs if c not in stands for p in shed.get(c, ())
                       if r in (LEFT, RIGHT) and (p[1] > cx if r == LEFT else p[1] < cx) and all(p in h for h in hat_at)}
        shed = {p for c in stands for p in shed.get(c, ())} | step_crumbs
        # a fringe's tip in front of a cover hat that a step swings a pixel further out or a row lower: the standing
        # frames' spots take only part of it, or miss it, and it would show in that step alone. A step's run within a
        # pixel of the standing frames' tips goes whole with them
        horn_near = {(y + dy, x + dx) for sc, run in horn_runs if sc in stands for y, x in run
                     for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
        for sc, run in horn_runs:
            if sc not in stands and run & horn_near:
                shed |= run
        clipped = {p for c in stands for p in clipped.get(c, ())}
        gone = {p for c in stands for p in gone.get(c, ())}
        drops = _steady_settle(settle, stands)
        # (head space) the background each standing frame shows open to the air once its crumbs are shed
        stand_open, reopen_at, sliver_at = [], {}, {}
        if shed and len(stands) < len(cs):
            for sc in stands:
                scv, sw, spre, soy, sox = drawn[sc][0], drawn[sc][1], drawn[sc][3], drawn[sc][7], drawn[sc][8]
                op = scv[..., 3] > 0
                for y, x in shed:
                    if 0 <= y + soy < FH and 0 <= x + sox < FW and sw[y + soy, x + sox] == LAYERS["hair"]:
                        op[y + soy, x + sox] = spre[0][y + soy, x + sox, 3] > 0
                ys, xs = np.nonzero(~op & ~_enclosed(op))
                stand_open.append(set(zip((ys - soy).tolist(), (xs - sox).tolist())))
        for c in cs:
            canvas, who, cover, pre, lay, ay, ax, oy, ox, body_op, hat_op = drawn[c]
            for piece, k in drops.items():
                _drop_piece(canvas, who, cover, hat_op, below_hat[c], piece, k, oy, ox)
            if clipped and c not in stands:
                # a tip the standing frames lost at the frame's edge stands a pixel lower in a step, off the edge, and
                # would float there alone (a lock standing up from the crown, its root under a fez): it goes too
                op = canvas[..., 3] > 0
                hh = np.isin(who, (LAYERS["hair"], LAYERS["hat"]))
                for ys, xs in _components(op, diag=True):
                    if (len(ys) <= CLIPPED_PX and hh[ys, xs].all()
                            and any((y - oy, x - ox) in clipped for y, x in zip(ys.tolist(), xs.tolist()))):
                        canvas[ys, xs] = 0
                        cover[ys, xs] = False
                        who[ys, xs] = 0
            if gone:
                # a piece of the hat the standing frames drop, with no hair around it (a gem its own sheet showed on a
                # bun, by a hairstyle with none) or alone in the air, can lie against a lock a step swings under it,
                # or have hair round it in the other standing frame, and stay there: it goes from every walk frame of
                # the facing, or it would blink as the character walks. What it was drawn over shows again
                bits = (who == LAYERS["hat"]) & (canvas[..., 3] > 0)
                for ys, xs in _components(bits, diag=True):
                    at = [(y - oy, x - ox) in gone for y, x in zip(ys.tolist(), xs.tolist())]
                    if any(at) and (len(ys) <= 3 or all(at)):
                        bc, bw, bv = below_hat[c]
                        canvas[ys, xs], who[ys, xs], cover[ys, xs] = bc[ys, xs], bw[ys, xs], bv[ys, xs]
                        hat_op[ys, xs] = False
            if shed:
                # what the crumb was drawn over shows again
                ys, xs = np.array(sorted(shed)).T
                ys, xs = ys + oy, xs + ox
                ok = (ys >= 0) & (ys < FH) & (xs >= 0) & (xs < FW)
                ys, xs = ys[ok], xs[ok]
                m = who[ys, xs] == LAYERS["hair"]
                ys, xs = ys[m], xs[m]
                if c not in stands:
                    was = canvas[..., 3] > 0
                    hit = (ys, xs, canvas[ys, xs].copy(), who[ys, xs].copy(), cover[ys, xs].copy())
                canvas[ys, xs], who[ys, xs], cover[ys, xs] = pre[0][ys, xs], pre[1][ys, xs], pre[2][ys, xs]
                # the standing frames' crumb can take only part of a step frame's (its lock swung a pixel aside), or be
                # the root of a bigger piece the step swings out past the hat (the back of a hairstyle bulging out
                # past a bandana's tail): what is left of it floats, and shows in that step only
                op = canvas[..., 3] > 0
                hh = np.isin(who, (LAYERS["hair"], LAYERS["hat"]))
                root = np.zeros((FH, FW), bool)
                root[ys, xs] = True
                for c2, hy, hx in step_bits:
                    # (and where the step's crumb went already, with the hair seen whole beside it)
                    if c2 == c and 0 <= hy + oy < FH and 0 <= hx + ox < FW and (hy, hx) in shed:
                        root[hy + oy, hx + ox] = True
                root = _grow8(root)
                for ys, xs in _components(op, diag=True):
                    if (len(ys) <= 3 or (len(ys) <= CLIPPED_PX and root[ys, xs].any())) and hh[ys, xs].all():
                        canvas[ys, xs] = 0
                        cover[ys, xs] = False
                        who[ys, xs] = 0
                if c not in stands:
                    # or the rest of a lock the step swings out past the hat's edge (the back tuft of a hairstyle below
                    # a cap's back, seen from the side): with its crumb gone, what is left is a thin line of its outline
                    # hanging off the hat, no fill, shown in the steps only. A piece of hair touching where the crumb
                    # was, with only the hat and the air round it, goes with its crumb, unless the standing frames still
                    # draw hair where it lies (the step's copy of a lock they show too)
                    stand_hair = set()
                    for sc in stands:
                        sw, soy, sox = drawn[sc][1], drawn[sc][7], drawn[sc][8]
                        sy, sx = np.nonzero(sw == LAYERS["hair"])
                        stand_hair |= set(zip((sy - soy).tolist(), (sx - sox).tolist()))
                    stand_hair -= shed
                    op = canvas[..., 3] > 0
                    hat_m = who == LAYERS["hat"]
                    for ys, xs in _components(who == LAYERS["hair"], diag=True):
                        if len(ys) > CLIPPED_PX or not root[ys, xs].any():
                            continue
                        if stand_hair & set(zip((ys - oy).tolist(), (xs - ox).tolist())):
                            continue
                        piece = np.zeros((FH, FW), bool)
                        piece[ys, xs] = True
                        ring = _grow8(piece) & ~piece & op
                        if ring.any() and hat_m[ring].all():
                            canvas[ys, xs], who[ys, xs], cover[ys, xs] = pre[0][ys, xs], pre[1][ys, xs], pre[2][ys, xs]
                    # and where their spots cut through the middle of a lock the step swings a pixel further out, the
                    # outer edge of the lock stands apart beside the gap: see sliver_at below
                    cut = np.zeros((FH, FW), bool)
                    cut[hit[0], hit[1]] = True
                    sliver_at[c] = (cut, stand_hair)
                    # a crumb's spot the step's lock swung over, solid round it, comes back where clearing it shut in a
                    # pocket of background that was open (a pinhole by the cheek: the strand's edge in the standing
                    # frames, its middle here) and putting it back closes the whole pocket, but only where every
                    # standing frame shows the spot open to the air: a spot they shut in themselves (hair seen through
                    # a crown's loop) is closed by the gap fill there, and the same way here. It is put back last,
                    # once the gap fill is done (see below)
                    shut = _enclosed(canvas[..., 3] > 0)
                    fresh = shut & ~_enclosed(was)
                    gy, gx, gc, gw, gv = hit
                    back = np.zeros((FH, FW), bool)
                    for y, x in zip(gy.tolist(), gx.tolist()):
                        back[y, x] = all((y - oy, x - ox) in so for so in stand_open)
                    for py, px in _components(shut):
                        if len(py) <= SEAL_PX and fresh[py, px].any() and back[py, px].all():
                            pocket = np.zeros((FH, FW), bool)
                            pocket[py, px] = True
                            m = pocket[gy, gx]
                            reopen_at.setdefault(c, []).append((gy[m], gx[m], gc[m], gw[m]))
        if shed and r in (LEFT, RIGHT) and len(stands) < len(cs):
            # seen from the side, the step's own copy of the ends the standing frames shed below a hood's or a veil's
            # back hem, drawn a column further back and a row higher, so that none of their spots fall on it: a piece
            # of hair behind the head of CLIPPED_PX pixels or fewer within two pixels of a spot they shed, with only
            # the hat and the air round it and the air on some side, that no standing frame draws hair on, goes with
            # them, as the rest of a lock does. Only when every such small piece by those spots in both steps goes:
            # a lock's end one step lays against the body stays, and the other step's keeps it company, or the two
            # steps would disagree
            stand_hair = set()
            for sc in stands:
                sw, soy, sox = drawn[sc][1], drawn[sc][7], drawn[sc][8]
                sy, sx = np.nonzero(sw == LAYERS["hair"])
                stand_hair |= set(zip((sy - soy).tolist(), (sx - sox).tolist()))
            stand_hair -= shed
            by_shed = {(y + dy, x + dx) for y, x in shed for dy in range(-2, 3) for dx in range(-2, 3)}
            tufts, kept = {}, False
            for c in cs:
                if c in stands:
                    continue
                canvas, who, cover, pre, lay, ay, ax, oy, ox, body_op, hat_op = drawn[c]
                op = canvas[..., 3] > 0
                hat_m = who == LAYERS["hat"]
                tufts[c] = []
                for ys, xs in _components(who == LAYERS["hair"], diag=True):
                    if len(ys) > CLIPPED_PX or (xs.min() <= ax if r == LEFT else xs.max() >= ax):
                        continue
                    spots = set(zip((ys - oy).tolist(), (xs - ox).tolist()))
                    if not spots & by_shed:
                        continue
                    piece = np.zeros((FH, FW), bool)
                    piece[ys, xs] = True
                    ring = _grow8(piece) & ~piece & op
                    if (ring.any() and hat_m[ring].all() and (_grow8(piece) & ~op).any()
                            and not spots & stand_hair):
                        tufts[c].append((ys, xs))
                    else:
                        kept = True
            if not kept:
                for c, pieces in tufts.items():
                    canvas, who, cover, pre = drawn[c][:4]
                    for ys, xs in pieces:
                        canvas[ys, xs], who[ys, xs], cover[ys, xs] = pre[0][ys, xs], pre[1][ys, xs], pre[2][ys, xs]
        steps = [c for c in cs if c not in stands and c in masked]
        unlocked = {}       # the pixels of each step's lock cleared below, and their colours
        kept_for = {}       # each step's locks kept for their mirror image in the other step (see mirror_of)
        if steps and len(stands) < len(cs) and not lib.hat_fits(names["hair"], names["hat"]):
            # the end of a lock a step swings out from under another sheet's hat, cut off from the rest of the hair
            # by the allow mask (a side lock's tip below a helmet's cheek guard, which hides it whole in the
            # standing frames): a piece of STEP_PX pixels or fewer off the frame's edges, against the hat, the air
            # and the hidden rest of its lock, shows in that step alone and blinks as the character walks. It goes,
            # what it was drawn over showing again, where no standing frame draws hair on it or within LOCK_NEAR
            # pixels of it, lined up on the head, nor the other step but for such a piece of its own: a lock the
            # standing frames show too, swung a pixel or two aside, stays, and so does a lock the hair's own sheet
            # swings out from under its own hat. Seen from the front or behind the two steps are mirror images (the
            # walk swings a lock out to one side in one step, to the other in the other): a step's piece stays when
            # at least half of its spots, flipped about the head's centre column, lie within a pixel of hair the other
            # step keeps, so the two sides stay alike (a band's tail swung out under a brim, a pixel or two smaller in
            # one step than in the other, stays in both); it is decided again until no piece changes sides
            def hair_at(c):
                sw, soy, sox = drawn[c][1], drawn[c][7], drawn[c][8]
                sy, sx = np.nonzero(sw == LAYERS["hair"])
                return set(zip((sy - soy).tolist(), (sx - sox).tolist()))

            def grown(spots):
                return {(y + dy, x + dx) for y, x in spots
                        for dy in range(-LOCK_NEAR, LOCK_NEAR + 1) for dx in range(-LOCK_NEAR, LOCK_NEAR + 1)}
            near = grown(set().union(*(hair_at(sc) for sc in stands)))
            locks = {}
            for c in steps:
                canvas, who, cover, pre, lay, ay, ax, oy, ox, body_op, hat_op = drawn[c]
                op = canvas[..., 3] > 0
                hat_m = who == LAYERS["hat"]
                locks[c] = []
                for ys, xs in _components(who == LAYERS["hair"], diag=True):
                    if (len(ys) > STEP_PX or ys.min() == 0 or xs.min() == 0 or ys.max() == FH - 1
                            or xs.max() == FW - 1):
                        continue
                    piece = np.zeros((FH, FW), bool)
                    piece[ys, xs] = True
                    ring = _grow8(piece) & ~piece
                    spots = set(zip((ys - oy).tolist(), (xs - ox).tolist()))
                    if (ring & masked[c]).any() and (ring & hat_m).any() and (ring & ~op).any() and not spots & near:
                        locks[c].append((ys, xs, spots))
            if r not in (LEFT, RIGHT):
                def mirror_of(spots):
                    return {(y, 2 * cx - x) for y, x in spots}
                while True:
                    kept = {c2: hair_at(c2) - {p for _, _, s in locks.get(c2, ()) for p in s}
                            for c2 in cs if c2 not in stands}
                    pruned = False
                    for c in steps:
                        other = set().union(*(h for c2, h in kept.items() if c2 != c))
                        near1 = {(y + dy, x + dx) for y, x in other for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
                        keep = [lk for lk in locks[c] if 2 * len(mirror_of(lk[2]) & near1) >= len(lk[2])]
                        if keep:
                            locks[c] = [lk for lk in locks[c] if not any(lk is k for k in keep)]
                            kept_for.setdefault(c, []).extend(keep)
                            pruned = True
                    if not pruned:
                        break
            for c in steps:
                others = set()
                for c2 in cs:
                    if c2 != c and c2 not in stands:
                        others |= hair_at(c2) - {p for _, _, s in locks.get(c2, ()) for p in s}
                others = grown(others)
                canvas, who, cover, pre = drawn[c][:4]
                for ys, xs, spots in locks[c]:
                    if not spots & others:
                        unlocked.setdefault(c, []).append((ys, xs, canvas[ys, xs].copy()))
                        canvas[ys, xs], who[ys, xs], cover[ys, xs] = pre[0][ys, xs], pre[1][ys, xs], pre[2][ys, xs]
                        # and a crumb's spot of the same lock waiting to be put back (see reopen_at) goes with it
                        piece = np.zeros((FH, FW), bool)
                        piece[ys, xs] = True
                        near_p = _grow8(piece)
                        reopen_at[c] = [(py[~near_p[py, px]], px[~near_p[py, px]], pc[~near_p[py, px]],
                                         pw[~near_p[py, px]]) for py, px, pc, pw in reopen_at.get(c, ())]
        if (r in (LEFT, RIGHT) and metas["hat"] and metas["hair"] and stands and len(stands) < len(cs)
                and not lib.hat_fits(names["hair"], names["hat"])):
            # seen from the side, a step that swings a lock far back beside another sheet's hat, where the allow mask
            # hides it (a ponytail its own sheet swings back and up), loses all of it below the hat, its tip left
            # floating and cleared above, while the standing frames show it hanging below the hat's back: the lock
            # blinks out once per walk cycle. Such a step (one whose hair the mask hid behind the lock's front) draws
            # the lock the standing frames share instead, lined up on the head, in the first standing frame's colours:
            # a piece of LOCK_MIN pixels or more of the hair every standing frame draws behind the head below the hat
            # (in a column the hat reaches, under its lowest pixel there), all background in the step, which draws no
            # hair from the piece's front column back (below the hat). Only on the background, and only in pieces
            # that touch the hat or the hair
            def hat_low(who):
                hat_m = who == LAYERS["hat"]
                return np.where(hat_m.any(0), FH - 1 - np.argmax(hat_m[::-1], 0), -1)

            def back(xs, x0):
                return xs >= x0 if r == LEFT else xs <= x0

            held = []
            for sc in stands:
                canvas, who, oy, ox = drawn[sc][0], drawn[sc][1], drawn[sc][7], drawn[sc][8]
                low = hat_low(who)
                ys, xs = np.nonzero(who == LAYERS["hair"])
                sel = (low[xs] >= 0) & (ys > low[xs]) & ((xs - ox > cx) if r == LEFT else (xs - ox < cx))
                held.append({(y - oy, x - ox): canvas[y, x].copy() for y, x in zip(ys[sel].tolist(), xs[sel].tolist())})
            share = set(held[0]).intersection(*held[1:])
            for c in cs:
                if c in stands or c not in masked or len(share) < LOCK_MIN:
                    continue
                canvas, who, cover, lay, oy, ox = drawn[c][0], drawn[c][1], drawn[c][2], drawn[c][4], drawn[c][7], drawn[c][8]
                miss = np.zeros((FH, FW), bool)
                for y, x in share:
                    if 0 <= y + oy < FH and 0 <= x + ox < FW and canvas[y + oy, x + ox, 3] == 0:
                        miss[y + oy, x + ox] = True
                low = hat_low(who)
                hy, hx = np.nonzero(who == LAYERS["hair"])
                hx = hx[hy > low[hx]]
                my, mx = np.nonzero(masked[c])
                touch = np.isin(who, (LAYERS["hat"], LAYERS["hair"]))
                for ys, xs in _components(miss, diag=True):
                    x0 = xs.min() if r == LEFT else xs.max()
                    if len(ys) < LOCK_MIN or back(hx, x0).any() or not back(mx, x0).any():
                        continue
                    piece = np.zeros((FH, FW), bool)
                    piece[ys, xs] = True
                    if not (_grow8(piece) & touch).any():
                        continue
                    for y, x in zip(ys.tolist(), xs.tolist()):
                        canvas[y, x] = held[0][(y - oy, x - ox)]
                    cover[ys, xs] = True
                    lay("hair", piece)
        # A cropped haircut exposes the nape on a different body. Draw the neck
        # from the uncovered head first, so neither hair nor a band obscures the
        # skull outline used to find it. Keep the cut ends above the shoulders.
        nape = (r == UP and "head" in sheets and not own_body and (
            "hair" not in sheets or not sheets["hair"][r * PH + cy + CHIN + 1:(r + 1) * PH, :, 3].any()
        ))
        if nape:
            bare = {}
            for c in cs:
                pre, lay, ay, ax, oy, ox = drawn[c][3:9]
                skin_canvas, skin_who = pre[:2]
                bare[c] = (skin_canvas, skin_who, lay, ay, ax, oy, ox)
            nape = _back_necks(bare, opn, sk, uncovered=True)
        for c in cs:
            canvas, who, cover, pre, lay, ay, ax, oy, ox, body_op, hat_op = drawn[c]
            if nape:
                neck = (pre[1] == LAYERS["gap"]) & ~cover & ~opn[c]
                canvas[neck] = pre[0][neck]
                lay("gap", neck)
            # an ear floating beside a hairstyle narrower than its own sheet's (see _ear_roots)
            cover |= lay("head", _ear_roots(canvas, who, ax))
            if body_holes is not None:
                holes = body_holes[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW] > 0
                before = canvas[..., 3] > 0
                _fill_from_row(canvas, holes & ~cover)
                lay("rebuilt", (canvas[..., 3] > 0) & ~before)
            uf = None
            if under is not None:
                # what lay under the hair in its own standing frame, for every walk frame: the face there is the
                # same in all of them, but a step's shoulder rising beside it is not, and filled in from it the
                # gap beside the cheek would blink as the character walks
                uf = np.zeros((FH, FW, 4), np.uint8)
                _paste(uf, under[r * PH:(r + 1) * PH, 0:PW], oy, ox)
            seen_open = uf
            if uf is not None and c != 0 and own_body:
                # on the hair's own body, and where the standing frame's hair hides what lay under it, the background
                # the hair's own sheet showed there in this walk frame (a lock's tip a step swings a pixel higher,
                # with a row of background between it and the shoulder): that sheet drew the slot over this very
                # body, so it is meant to be seen through in this frame (see _close_slots). On another body a
                # step's slot is a row taller than the standing frames' and is closed, or the hair's ends would blink
                uc = np.zeros((FH, FW, 4), np.uint8)
                _paste(uc, under[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW], oy, ox)
                seen = (uf[..., 3] == 0) & (uc[..., 3] == 128)
                if seen.any():
                    seen_open = uf.copy()
                    seen_open[seen] = uc[seen]
                    seen_at[c] = seen
            cv0, who0 = canvas.copy(), who.copy()
            closed = _close_slots(canvas, who, seen_open, ay, cropped=nape)
            if c in hidden and not nape:
                closed |= _close_hidden_slots(canvas, who, seen_open, ay, hidden[c])
            if opn[c].any():
                # the hat's open pixels stay as they were (see hat_open). So, seen from behind, does what that
                # leaves of a closed slot beside them, less than BAND_PX columns wide with the background beside it
                # on every row: a stripe of the slot's fill standing alone in the air by the hat's edge (the rest of
                # its band a spike's spot shed by a hood's drape), a crumb of the hidden hair's colour, not a band.
                # From the front or the side such a stripe is the hair framing the face under a hood, and stays
                back = closed & opn[c]
                canvas[back], who[back] = cv0[back], who0[back]
                closed &= ~opn[c]
                if back.any() and r == UP:
                    air = canvas[..., 3] == 0
                    for ys, xs in _components(closed):
                        piece = np.zeros((FH, FW), bool)
                        piece[ys, xs] = True
                        if len(set(xs.tolist())) >= BAND_PX or not (_grow8(piece) & back).any():
                            continue
                        if all((xs[ys == y].min() > 0 and air[y, xs[ys == y].min() - 1])
                               or (xs[ys == y].max() + 1 < FW and air[y, xs[ys == y].max() + 1])
                               for y in set(ys.tolist())):
                            canvas[ys, xs], who[ys, xs] = cv0[ys, xs], who0[ys, xs]
                            closed[ys, xs] = False
            slots[c] = (cv0, who0, lay("gap", closed))
            staged[c] = (canvas, who, lay, ay, ax, oy, ox, uf, body_op, hat_op)
        _steady_slots(staged, slots, brim=bool(hidden), side=r in (LEFT, RIGHT), front=r == 0)
        for c, cleared in unlocked.items():
            # a spot of a step's lock cleared above that the slot closing closed again (a crumb under a brim's back
            # corner, a step's hat drawn a pixel short there, left a slot between the hat and the collar, filled from
            # the hidden hair with a bright mid-tone): the lock's own pixel comes back, the hair's edge, not a colour
            # guessed from the hair round it. What the gap fill closes later keeps the fill's colour
            # Only where no standing frame shows hair or a closed slot at the spot, lined up on the head: where they
            # do, the slot closing gave the step their colour and the walk stays steady (a lone dot of the lock's
            # colour in a nape slot the standing frames fill dark would blink as the character walks)
            canvas, who, oy, ox = staged[c][0], staged[c][1], staged[c][5], staged[c][6]
            stand_gh = set()
            for sc in stands:
                if sc in staged:
                    sw, soy, sox = staged[sc][1], staged[sc][5], staged[sc][6]
                    sy, sx = np.nonzero((sw == LAYERS["hair"]) | (sw == LAYERS["gap"]))
                    stand_gh |= set(zip((sy - soy).tolist(), (sx - sox).tolist()))
            for ys, xs, cols in cleared:
                back = (who[ys, xs] == LAYERS["gap"]) & np.array([(y - oy, x - ox) not in stand_gh
                                                                   for y, x in zip(ys.tolist(), xs.tolist())], bool)
                canvas[ys[back], xs[back]] = cols[back]
                who[ys[back], xs[back]] = LAYERS["hair"]
        stalks = {}
        for c, pieces in kept_for.items():
            # a lock kept for its mirror image in the other step hangs free of a body narrower than its own sheet's
            # (a band's tail its own sheet lays on a wide shoulder): a slot closed under it, touching no other hair,
            # would run a stalk of the hair's under colour from its root down to the shoulder that the other step
            # does not have
            who, who0 = staged[c][1], slots[c][1]
            shut = (who == LAYERS["gap"]) & (who0 != LAYERS["gap"])
            lock_m = np.zeros((FH, FW), bool)
            for ys, xs, _ in pieces:
                lock_m[ys, xs] = True
            other_hair = (who == LAYERS["hair"]) & ~lock_m
            for ys, xs in (_components(shut, diag=True) if shut.any() else ()):
                piece = np.zeros((FH, FW), bool)
                piece[ys, xs] = True
                ring = _grow8(piece) & ~piece
                if (ring & lock_m).any() and not (ring & other_hair).any():
                    stalks.setdefault(c, []).append((ys, xs))
        for c, found in stalks.items():
            # It stays closed only where the other step closes a slot at the mirrored spot or within LOCK_NEAR of it
            # that stays closed (not such a stalk under the mirrored lock, which opens too: kept for each other, the
            # two stalks stayed), so the two steps stay alike; otherwise it opens again, a whole slot at a time
            canvas, who, oy, ox = staged[c][0], staged[c][1], staged[c][5], staged[c][6]
            cv0, who0 = slots[c][0], slots[c][1]
            mirrored = set()
            for c2 in steps:
                if c2 != c and c2 in staged:
                    w2, oy2, ox2 = staged[c2][1], staged[c2][5], staged[c2][6]
                    shut2 = (w2 == LAYERS["gap"]) & (slots[c2][1] != LAYERS["gap"])
                    for ys2, xs2 in stalks.get(c2, ()):
                        shut2[ys2, xs2] = False
                    ys2, xs2 = np.nonzero(shut2)
                    mirrored |= {(y + dy, x + dx) for y, x in zip((ys2 - oy2).tolist(), (2 * cx - (xs2 - ox2)).tolist())
                                 for dy in range(-LOCK_NEAR, LOCK_NEAR + 1) for dx in range(-LOCK_NEAR, LOCK_NEAR + 1)}
            for ys, xs in found:
                if set(zip((ys - oy).tolist(), (xs - ox).tolist())) & mirrored:
                    continue
                canvas[ys, xs], who[ys, xs] = cv0[ys, xs], who0[ys, xs]
        for c, st in staged.items():
            if opn[c].any():
                # (a slot the other walk frames close, carried here, does not close the hat's open pixels either)
                back = opn[c] & (st[1] == LAYERS["gap"])
                st[0][back], st[1][back] = slots[c][0][back], slots[c][1][back]
        # the root of an ear beside a hairstyle with no sideburn (see _ear_slots)
        _ear_slots(staged, slots, opn, bald_tones if r == 0 and "hair" not in sheets else None)
        if r == UP:
            # the back of the neck under a bald head (see _back_necks)
            _back_necks(staged, opn, sk)
        # which gaps to close is decided in each walk frame, then only what every frame agrees on is closed; the hat's
        # open pixels are open in every frame's vote
        def vote_gaps():
            return _steady_gaps({c: _gap_targets(_gap_candidates(st[0], st[3], st[8])
                                                 | _sheet_nooks(st[0], st[1], st[7], st[3], st[4], r),
                                                 st[7], st[9], st[1])
                                    & ~opn[c]
                                 for c, st in staged.items()},
                                {c: st[0][..., 3] > 0 for c, st in staged.items()},
                                {c: (st[5], st[6]) for c, st in staged.items()})
        gaps = vote_gaps()
        # (a step's hair that took the hat's pixel the standing frames show (see _steady_spikes' fills) takes its hair
        # back when the walk frames would close other gaps with the hat's pixel there: the gaps, the standing frames'
        # among them, stay as they were without it)
        fill_was = {k: v for k, v in fill_was.items() if staged[k[0]][1][k[1], k[2]] == LAYERS["hat"]}
        if fill_was:
            def put(vals):
                for (c, y, x), (px, w, cv, ho) in vals.items():
                    staged[c][0][y, x], staged[c][1][y, x], drawn[c][2][y, x], staged[c][9][y, x] = px, w, cv, ho
            now = {(c, y, x): (staged[c][0][y, x].copy(), staged[c][1][y, x], drawn[c][2][y, x], staged[c][9][y, x])
                   for c, y, x in fill_was}
            put(fill_was)
            back = vote_gaps()
            if all(np.array_equal(gaps[c], back[c]) for c in gaps):
                put(now)
            else:
                gaps = back
        dones, near = {}, {}
        for c, (canvas, who, lay, ay, ax, oy, ox, uf, body_op, hat_op) in staged.items():
            before = _enclosed(canvas[..., 3] > 0)
            done = _fill_gaps(canvas, uf, gaps[c] & ~opn[c])
            # a gap the other walk frames close, filled at the mouth of a pocket that was open to the air in this
            # frame (a brim's tip a pixel higher in a step), shuts the rest of that pocket in: drawn in the other
            # frames, it would show as a hole here alone, and blink as the character walks
            sealed = _enclosed(canvas[..., 3] > 0) & ~before & ~opn[c]
            if sealed.any():
                small = np.zeros_like(sealed)
                for ys, xs in _components(sealed):
                    if len(ys) <= SEAL_PX:
                        small[ys, xs] = True
                done |= _fill_gaps(canvas, uf, small)
            lay("gap", done)
            dones[c] = done
            near[c] = done & ~(uf[..., 3] == 255) if uf is not None else done
        # and one colour for each of them in every walk frame (see _steady_fills)
        _steady_fills(staged, dones, near)
        # a pinhole of a pixel or two still shut in round the head is closed where every walk frame shuts it in or
        # draws it (see _pinholes, _steady_pinholes). Of the hat's open pixels only a hole the hat alone shuts in
        # stays open: a notch its own sheet leaves open to the air (a hood's hem in a side step) that another hair's
        # lock shuts in is a pinhole like any other
        held = {c: opn[c] & _enclosed(st[9]) for c, st in staged.items()}
        pins = _steady_pinholes(
            {c: _pinholes(st[0], st[1], st[3], st[8], st[9],
                          None if under is None else under[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW], st[5], st[6])
                & ~held[c]
             for c, st in staged.items()},
            {c: st[0][..., 3] > 0 for c, st in staged.items()},
            {c: (st[5], st[6]) for c, st in staged.items()})
        for c, (canvas, who, lay, ay, ax, oy, ox, uf, body_op, hat_op) in staged.items():
            if (pins[c] & ~held[c]).any():
                lay("gap", _fill_pinholes(canvas, who, uf, pins[c] & ~held[c]))
        if metas["hat"] and metas["hat"].get("kind") == "small" and not own_hat:
            # a small hat's piece a step lays a pixel or two off a narrower hair than its own sheet's, where the
            # standing frames lay it on the hair, stays on the hair (see _hat_slits)
            _hat_slits(staged)
        if skin_under is not None:
            # the bare shoulder of the hair's own sheet the fills left on another body's clothes takes the clothes,
            # the same in every walk frame (see _cloth_gaps)
            _cloth_gaps(staged, skin_under, skin_tones, r)
            # and a gap filled with a piece of the hair's own sheet's clothes takes a colour of the sprite worn, the
            # same in every walk frame (see _foreign_gaps)
            _foreign_gaps(staged, cloth_cols)
        if r == 0 and "head" in sheets and under is not None:
            # seen from the front, a gap filled with the skin's outline shade right beside the worn head's own
            # outline takes the next lighter skin shade, the same in every walk frame (see _double_outlines)
            _double_outlines(staged, sk.get(SKIN[-1], SKIN[-1]), sk.get(SKIN[-2], SKIN[-2]))
        if metas["hair"] and not own_body:
            # a gap filled from the nearest pixel in a colour of the hair's accent ramps (an ornament's: an earring,
            # a tie) takes the nearest other colour, but for a pocket of it, which stays (see _accent_fills)
            # (the second outline's shade and the hair's own dark edge lines, meta "dye_lines", are dyed with the hair:
            # they are the hair's, not an ornament's; so is a colour a hair ramp holds too)
            mine = ({hex_rgb(col) for col in metas["hair"].get("dye_lines", [])} | {OUTLINE, OUTLINE2, SHINE} | set(SKIN)
                    | {hex_rgb(col) for rp in metas["hair"]["ramps"] if rp["role"] != "accent" for col in rp["colors"]})
            ornament = {tuple(int(v) for v in maps["hair"].get(hex_rgb(col), hex_rgb(col)))
                        for rp in metas["hair"]["ramps"] if rp["role"] == "accent"
                        for col in rp["colors"] if hex_rgb(col) not in mine}
            if ornament:
                _accent_fills(staged, {(a << 16) | (b << 8) | d for a, b, d in ornament})
        if metas["head"] and not own_body:
            # and so beside an ornament the worn head carries (an earring at the jaw: its accent ramps), but for a
            # colour its other ramps hold too
            head_own = ({OUTLINE, OUTLINE2, SHINE} | set(SKIN)
                        | {hex_rgb(col) for rp in metas["head"]["ramps"] if rp["role"] != "accent" for col in rp["colors"]})
            head_ornament = {tuple(int(v) for v in maps["head"].get(hex_rgb(col), hex_rgb(col)))
                             for rp in metas["head"]["ramps"] if rp["role"] == "accent"
                             for col in rp["colors"] if hex_rgb(col) not in head_own}
            if head_ornament:
                _accent_fills(staged, {(a << 16) | (b << 8) | d for a, b, d in head_ornament}, "head")
        edge_open = {}
        if r in (0, UP) and metas["hair"]:
            # seen from the front or behind, a slot closed under a lock's end down the body's outer edge opens again
            # in every walk frame (see _edge_bars)
            edge_open = _edge_bars(staged, slots)
        if slots:
            # a lock's end closed down to the body beside a pocket of background opens again (see _pocket_stalks)
            _pocket_stalks(staged, slots)
        # a small piece of hair a step alone draws out in the air, cut off from the rest of the sprite, goes (see
        # _lone_locks)
        _lone_locks(staged, {c: drawn[c][3] for c in staged}, r, cx)
        if metas["hat"]:
            # a tip of the head a walk frame's hat edge alone leaves showing goes (see _head_tips)
            _head_tips(staged)
        if metas["hat"] and not own_hat and r in metas["hat"].get("seat_crown", ()):
            _seat_floating_crown(staged, below_hat, r)
        if metas["hat"] and not own_hat and metas["hat"].get("seat_ornaments"):
            _seat_floating_ornaments(staged, below_hat)
        for c, (canvas, who, lay, ay, ax, oy, ox, uf, body_op, hat_op) in staged.items():
            if c in seen_at or own_look and under is not None:
                # (see seen_open) nor does a gap fill, a pinhole fill or a slot the other walk frames close shut what
                # the hair's own sheet showed open in this step, on its own body; and where the head and the hat are
                # that sheet's too (or there is no hat), in any walk frame where that sheet showed the background: a
                # step's slot left open there is a pocket in that step, and the gap fill, the same in every walk
                # frame, would close it in the standing frames too, where the sheet shows the background
                back = seen_at[c] if c in seen_at else np.zeros((FH, FW), bool)
                if own_look:
                    uc = np.zeros((FH, FW, 4), np.uint8)
                    _paste(uc, under[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW], oy, ox)
                    back = back | (uc[..., 3] == 128)
                back = back & (who == LAYERS["gap"])
                if c in seen_at and metas["hat"] and not sheet_of_hair("hat"):
                    # (but not a pinhole a hat from another sheet shuts in there: a cap's corner coming down beside
                    # the shoulder where the step drops its corner. The hair's own sheet drew no such hat, and opened
                    # in the step alone the pinhole blinks, the standing frames drawing the shoulder there. Not a slit
                    # the standing frames show open too, which the step only shuts in: a bow's loop, a hanging tail)
                    back &= ~_hat_pinholes(canvas, who, back, ay, _held(staged, c))
                canvas[back], who[back] = 0, 0
                if c in slots:
                    # (the lock's or the chin's end above it gets its outline back, as drawn)
                    for bx in np.nonzero(back.any(axis=0))[0]:
                        _unclose_edge(canvas, who, slots[c], bx, np.nonzero(back[:, bx])[0])
                if own_look and names["hair"] in {names["body"]} | set(metas["body"].get("also", [])):
                    # (and on the sheet's own look, the body where the sheet shows the background: a slit beside a
                    # lock of hair that a redraw of the body closes for other hairstyles stays open, as drawn. Only
                    # with the hair cut from this sheet: a hair merged into another sheet's has that sheet's under)
                    bare = (uc[..., 3] == 128) & np.isin(who, (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"]))
                    canvas[bare], who[bare] = 0, 0
            for py, px, pc, pw in reopen_at.get(c, ()):
                # (see the crumb's spot a step's lock swung over, above) put back last, so the gap fill decides as
                # it did with the pocket shut in: where the walk frames fill it, it stays filled
                if not (canvas[py, px, 3] > 0).any():
                    canvas[py, px], who[py, px] = pc, pw
            if c in sliver_at:
                # the outer edge of a lock the step swings a pixel further out than the standing frames, which their
                # crumb's spots cut through the middle of: the line of its outline left standing apart beside the cut,
                # a pixel wide, joined to the rest at a corner at most, shows in that step alone (a headscarf's drape
                # over a long lock's side). A piece of hair sharing no side with other hair, of SLIVER_PX pixels or
                # fewer and a pixel wide on every row, beside a spot the crumb cleared, with nothing but the hat drawn
                # beside it, goes, unless the standing frames draw hair where it lies. Decided last, once the gap fill
                # and the spots put back are done: only a line still standing apart goes, and the fill decides as
                # it did with it there
                cut, stand_hair = sliver_at[c]
                beside = _grow4(cut) & ~cut
                pre = drawn[c][3]
                for ys, xs in _components(who == LAYERS["hair"]):
                    if (len(ys) > SLIVER_PX or np.bincount(ys - ys.min()).max() > 1 or not beside[ys, xs].any()
                            or stand_hair & set(zip((ys - oy).tolist(), (xs - ox).tolist()))):
                        continue
                    piece = np.zeros((FH, FW), bool)
                    piece[ys, xs] = True
                    ring = _grow4(piece) & ~piece & (canvas[..., 3] > 0)
                    if not ring.any() or (who[ring] == LAYERS["hat"]).all():
                        canvas[ys, xs], who[ys, xs] = pre[0][ys, xs], pre[1][ys, xs]
            if c in hid_at and not own_hat and metas["hat"].get("trim_hat_strands"):
                held = None
                if r in (LEFT, RIGHT) and c % 2:
                    # (seen from the side, a step's tip by the hair the standing frames keep, lined up on the head,
                    # is a tail the step swings out: it hangs from the hat by its hidden root, see the trim)
                    held = np.zeros((FH, FW), bool)
                    for k in (0, 2):
                        if k in staged:
                            hy, hx = np.nonzero(staged[k][1] == LAYERS["hair"])
                            hy, hx = hy + ay - staged[k][3], hx + ax - staged[k][4]
                            ok = (hy >= 0) & (hy < FH) & (hx >= 0) & (hx < FW)
                            held[hy[ok], hx[ok]] = True
                    held = _grow8(_grow8(held))
                _trim_disconnected_hat_hair(canvas, who, hid_at[c][0][..., 3] > 0, hid_at[c][0], held)
            if metas["hat"] and not own_hat:
                for hr, hc, y, x, sy, sx in metas["hat"].get("hat_tie_roots", ()):
                    if (hr, hc) == (r, c) and 0 <= y + oy < FH and 0 <= x + ox < FW and (
                            0 <= sy + oy < FH and 0 <= sx + ox < FW):
                        if not who[y + oy, x + ox] and who[sy + oy, sx + ox] == LAYERS["hat"]:
                            canvas[y + oy, x + ox], who[y + oy, x + ox] = canvas[sy + oy, sx + ox], LAYERS["hat"]
        if (metas["hair"] or metas["hat"]) and not own_body and r != UP:
            # a tip of the body's collar or ruff the hair and the hat worn cut off from the body, a pixel off them
            # where the body's own sheet drew its hair or hat, goes in every walk frame (see _cut_off_tops); not from
            # behind, where what shows past the hair is a thing the body carries on its back (a bow's limb)
            body_sheet = {names["body"]} | set(metas["body"].get("also", []))
            own_hid = [lib.image(m["file"])[r * PH:(r + 1) * PH] for slot in ("hair", "hat")
                       for n, m in lib.parts[slot].items() if ({n} | set(m.get("also", []))) & body_sheet]
            if own_hid:
                heads, own_drawn = {}, {}
                for c, st in staged.items():
                    heads[c] = np.zeros((FH, FW), bool)
                    for s in ("head", "face"):
                        if s in sheets:
                            heads[c] |= _shift_mask(sheets[s][r * PH:(r + 1) * PH, c * PW:(c + 1) * PW, 3] > 0,
                                                    st[5], st[6])
                    own_drawn[c] = np.zeros((FH, FW), bool)
                    for im in own_hid:
                        own_drawn[c] |= _shift_mask(im[:, c * PW:(c + 1) * PW, 3] > 0, st[5], st[6])
                _cut_off_tops(staged, heads, own_drawn)
        if metas["hat"] and metas["hat"].get("kind") == "small" and metas["hair"] and not own_hat:
            # a small hat's piece its own sheet laid on that sheet's hair, a pixel or two off the hair worn, has the
            # hair carried out to it in every walk frame (see _hat_lobe_slits)
            hat_sheet = {names["hat"]} | set(metas["hat"].get("also", []))
            hat_hair = [lib.image(m["file"])[r * PH:(r + 1) * PH] for n, m in lib.parts["hair"].items()
                        if ({n} | set(m.get("also", []))) & hat_sheet]
            if hat_hair:
                _hat_lobe_slits(staged, {c: np.any([_shift_mask(im[:, c * PW:(c + 1) * PW, 3] > 0, st[5], st[6])
                                                    for im in hat_hair], axis=0) for c, st in staged.items()})
        if bald_tones is not None and metas["hat"]:
            if metas["hat"].get("kind") in ("cover", "top"):
                _fit_bald_hat_rim(staged, r)
            if metas["hat"].get("hat_tie_roots"):
                for canvas, who, _, ay, *_ in staged.values():
                    _join_bald_hat_tie(canvas, who, ay)
            # the ends of a band wrapped round a fuller hairstyle, past the skull (see _clip_bald_band_ends)
            _clip_bald_band_ends(staged, below_hat)
        if reconstructed_scalp and r in (LEFT, RIGHT):
            _round_bald_forehead(staged, r, bald_tones[3])
        if r == UP and not metas["hat"] and (not metas["hair"] or (nape and not own_look)):
            # Flare the exposed nape after the slot and pinhole passes.
            _flare_back_necks(staged, opn)
        if r == UP and metas["hat"] and metas["hat"].get("kind") == "cover" and metas["hair"] and not own_hat:
            # seen from behind, a small piece of a step's hair pushed out past the hood's corner, where no standing
            # frame shows hair, goes (see _hood_corners)
            _hood_corners(staged, drawn, edge_open)
        if metas["hat"] and metas["hat"].get("kind") == "cover" and metas["hair"] and not own_hat:
            # a step's curl or lock swung out from under another sheet's cover hat, where no standing frame shows
            # hair, goes (see _step_curls)
            _step_curls(staged, drawn, r, sheets["hair"], lib.canon[r], edge_open)
        if metas["hat"] and metas["hat"].get("kind") == "cover" and metas["hair"] and not own_hat:
            # a crumb of the hair inside another sheet's cover hat's outline that the hat covers in some walk frames
            # only goes from all of them, each spot in one colour (see _hood_crumbs): last, so that no slot, gap or
            # steady pass sees it gone
            _hood_crumbs(staged, drawn)
        for c, bare in hat_bare.items():
            # (see _hat_sway) where the step draws nothing under the hair there, the step shows the air, as the hat's
            # own sheet shows past its hat in that step. Where it draws the head, the body or the clothes under it, the
            # hair stays: they would show in that step alone. A spot a later pass gave something else keeps it, and so
            # does one whose air the sprite would shut in (a pinhole by the hem): the air goes only where it is open,
            # and one the step draws something right above and below once the rest has gone (not a lone pixel of the
            # hair with no hair round it: that one goes with them below): it would cut a slit of background one pixel
            # tall into the hair (a bandana's tail swung in from the hair's edge)
            canvas, who, pre = staged[c][0], staged[c][1], drawn[c][3]
            gone = [(y, x, canvas[y, x].copy()) for y, x in bare
                    if who[y, x] == LAYERS["hair"] and not pre[1][y, x] and not pre[0][y, x, 3]]
            for y, x, _ in gone:
                canvas[y, x], who[y, x] = pre[0][y, x], pre[1][y, x]
            while gone:
                op = canvas[..., 3] > 0
                shut = _enclosed(op)
                hairy = np.isin(who, (LAYERS["hair"], LAYERS["gap"]))

                def firm(y, x):
                    return op[y, x] and (who[y, x] != LAYERS["hair"]
                                         or hairy[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].sum() > 1)
                back = [g for g in gone if shut[g[0], g[1]]
                        or (0 < g[0] < FH - 1 and firm(g[0] - 1, g[1]) and firm(g[0] + 1, g[1]))]
                if not back:
                    break
                for y, x, px in back:
                    canvas[y, x], who[y, x] = px, LAYERS["hair"]
                put = {(y, x) for y, x, _ in back}
                gone = [g for g in gone if (g[0], g[1]) not in put]
            # a pixel of that hair the hidden ones leave floating on its own (a tip that hung off them, nothing drawn
            # under it) goes with them: alone in the air it would read as a speck
            op = canvas[..., 3] > 0
            for y, x, _ in gone:
                for yy in range(max(y - 1, 0), min(y + 2, FH)):
                    for xx in range(max(x - 1, 0), min(x + 2, FW)):
                        if (who[yy, xx] == LAYERS["hair"] and not pre[1][yy, xx] and not pre[0][yy, xx, 3]
                                and op[max(yy - 1, 0):yy + 2, max(xx - 1, 0):xx + 2].sum() == 1):
                            canvas[yy, xx], who[yy, xx] = pre[0][yy, xx], pre[1][yy, xx]
                            op[yy, xx] = False
            # and a pixel of that hair they leave with no hair or gap fill round it (8 directions), kept by _hat_sway
            # for lying right under a hat pixel (under the hem) or beside one, nothing drawn under it: where every
            # standing frame shows the hat or the air there, lined up on the head, it is a dot of hair colour on the
            # hat's outline in that step alone, and goes with them. Not where the air it leaves would be shut in
            oy, ox = staged[c][5], staged[c][6]
            hairy = np.isin(who, (LAYERS["hair"], LAYERS["gap"]))
            for y, x, _ in gone:
                for yy in range(max(y - 1, 0), min(y + 2, FH)):
                    for xx in range(max(x - 1, 0), min(x + 2, FW)):
                        if (who[yy, xx] != LAYERS["hair"] or pre[1][yy, xx] or pre[0][yy, xx, 3]
                                or hairy[max(yy - 1, 0):yy + 2, max(xx - 1, 0):xx + 2].sum() != 1):
                            continue
                        if not all(0 <= yy - oy + staged[k][5] < FH and 0 <= xx - ox + staged[k][6] < FW
                                   and staged[k][1][yy - oy + staged[k][5], xx - ox + staged[k][6]] in (0, LAYERS["hat"])
                                   for k in (0, 2) if k in staged):
                            continue
                        px = canvas[yy, xx].copy()
                        canvas[yy, xx], who[yy, xx] = pre[0][yy, xx], pre[1][yy, xx]
                        if _enclosed(canvas[..., 3] > 0)[yy, xx]:
                            canvas[yy, xx], who[yy, xx] = px, LAYERS["hair"]
                        else:
                            hairy[yy, xx] = False
        for c, (canvas, who, _, ay, ax, *_) in staged.items():
            if r == UP and reconstructed_scalp:
                _shade_bald_nape(canvas, who, ay, ax, bald_tones)
            if trace is not None:
                trace[(r, c)] = (canvas.copy(), who, ay, ax)
            out[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW] = canvas
    return Image.fromarray(out, "RGBA")


BULGE_PX = 4            # the largest piece of step hair past a hood's corner that goes (see _hood_corners)
CURL_PX = 40            # the largest step-only curl or lock below a cover hat that goes (see _step_curls)...
CURL_ROOT = 3           # ...and the most pixels of the hair a standing frame shows that may touch it
CURL_KEEP = 1           # ...and how many pixels less hair than the standing frames show the step may then show


def _hood_corners(staged, drawn, opened=None):
    """Seen from behind, a hood's back is drawn a pixel narrower at its lower corner in a step (the hem swung in),
    and another sheet's hair drawn swung out by a pixel or two in that step (or the gap fill closing it down to the
    body) shows past the corner: a lump of the hair's colour beside the hood's corner in the steps only, which blinks
    at every step. In each step frame, of the hair and the gap fill over the air or the body's outline (its pixels
    beside the air, 4 directions) on spots where neither standing frame shows hair or gap fill (lined up on the
    head), a piece (8-connected) of up to BULGE_PX pixels touching the hat (8 directions) and the background (4
    directions) goes: the step shows there what it shows with no hair, unless the air it would show is shut in by
    the hood, the hair and the body (a hole), when the piece stays. staged, drawn: _compose_once's per walk frame
    state of the facing; opened: as in _step_curls (a slot a step alone opened counts as the gap fill it was, and
    a lock's end that runs down it is no small piece: the whole lock is _step_curls' to weigh)."""
    if 0 not in staged or 2 not in staged:
        return
    hairy = (LAYERS["hair"], LAYERS["gap"])
    stand = [(np.isin(staged[k][1], hairy), staged[k][3], staged[k][4]) for k in (0, 2)]
    for c in (1, 3):
        if c not in staged or c not in drawn:
            continue
        canvas, who, _, ay, ax = staged[c][:5]
        under_canvas, under = drawn[c][3][0], drawn[c][3][1]
        rim = (under == LAYERS["body"]) & _grow4(under == 0)
        loose = np.isin(who, hairy) & ((under == 0) | rim)
        if opened and c in opened:
            loose |= opened[c]
        ys, xs = np.nonzero(loose)
        for m, say, sax in stand:
            yy, xx = ys - ay + say, xs - ax + sax
            ok = (yy >= 0) & (yy < FH) & (xx >= 0) & (xx < FW)
            seen = np.zeros(len(ys), bool)
            seen[ok] = m[yy[ok], xx[ok]]
            loose[ys[seen], xs[seen]] = False
        if not loose.any():
            continue
        hat, bare = who == LAYERS["hat"], who == 0
        for ys, xs in _components(loose, diag=True):
            if len(ys) > BULGE_PX:
                continue
            piece = np.zeros((FH, FW), bool)
            piece[ys, xs] = True
            if not ((_grow8(piece) & hat).any() and (_grow4(piece) & bare).any()):
                continue
            was = canvas[ys, xs].copy(), who[ys, xs].copy()
            canvas[ys, xs] = under_canvas[ys, xs]
            who[ys, xs] = under[ys, xs]
            air = canvas[..., 3] == 0
            for py, px in _components(air):
                if piece[py, px].any() and not (py.min() == 0 or px.min() == 0 or py.max() == FH - 1
                                                 or px.max() == FW - 1):
                    # the air it would show is shut in by the hood, the hair and the body (a hole that blinks
                    # at every step): the piece stays
                    canvas[ys, xs], who[ys, xs] = was
                    break


def _specks(op):
    """How many pieces (8-connected) of SPUR_PX + 1 pixels or fewer a sprite's opaque mask has: specks in the air."""
    return sum(len(ys) <= SPUR_PX + 1 for ys, xs in _components(op, diag=True))


def _step_curls(staged, drawn, r, hair_part, canon, opened=None):
    """A curl or lock of another sheet's hair that a step swings out from under a cover hat, where no standing frame
    shows hair: the hat hides it while standing, and shown in the steps alone it blinks at every step (a ringlet
    hanging below a nun's hood in the front steps, a lock beside a shawl's edge at shoulder height). In each step
    frame, of the hair on spots where neither standing frame shows hair or gap fill (lined up on the head), a piece
    (8-connected) of more than SPUR_PX and up to CURL_PX pixels, touching the hat (8 directions) and held to the hair
    the standing frames show too by CURL_ROOT pixels of that hair or fewer (8 directions), goes: the step shows there what it
    shows with no hair. A piece with more of it against that hair is the hair's own swing (a ponytail or a long
    lock shifted aside, a hem of hair a row lower) and stays. Where the piece lies over the head or the face, the
    step shows the hat pixel there if both standing frames show the hat there in one colour; elsewhere a piece over
    the head or the face where a standing frame does not show them stays (they would show only while stepping). So
    does one whose air the sprite would shut in (a hole), unless the hole is a pinhole of PINHOLE_PX pixels or fewer
    every standing frame draws, or of 2 * PINHOLE_PX pixels or fewer both standing frames draw in one colour, which
    takes the first standing frame's pixel there. A pixel of hair or gap fill it leaves touching nothing goes with it,
    and so does the gap fill that closed the slot under it: a piece of gap fill (8-connected) beside the piece, on
    spots where neither standing frame shows hair or gap fill and the other step no gap fill, left touching no
    hair, unless the air it leaves would be shut in or a speck would be left in the air;
    a piece whose going would leave other hair floating in the air (a speck) stays.
    Only hair the hat hides while standing goes, never the hair's own swing: at least half of the piece must lie
    where the hair's own standing frames draw hair (the hair alone, lined up on the head, a pixel's slack), and the
    step without it must still show, on the piece's side of the head (front and back views), no more than CURL_KEEP
    pixels less hair and gap fill than the standing frames do, and in the whole frame no more than half the piece less. A tie, braid or long hair
    the hair's own sheet swings out in its steps where its standing frames draw none, or hair the standing frames
    show elsewhere, swung out in the step, stays.
    staged, drawn, r: _compose_once's per walk frame state of the facing, and the facing; hair_part: the hair's
    head-space image as drawn (its sheet); canon: the facing's head-space anchor (y, x); opened: {c: mask} of the
    slot a step alone opened under its lock's end (see _edge_bars), which counts there as the gap fill it was."""
    if 0 not in staged or 2 not in staged:
        return
    hairy = (LAYERS["hair"], LAYERS["gap"])
    face = (LAYERS["head"], LAYERS["face"])
    stand = [(np.isin(staged[k][1], hairy), staged[k][1], staged[k][3], staged[k][4], staged[k][0]) for k in (0, 2)]
    for c in (1, 3):
        if c not in staged or c not in drawn:
            continue
        canvas, who, _, ay, ax = staged[c][:5]
        under_canvas, under = drawn[c][3][0], drawn[c][3][1]
        hair = who == LAYERS["hair"]
        loose = hair.copy()
        ys, xs = np.nonzero(hair)
        for m, _sw, say, sax, _sc in stand:
            yy, xx = ys - ay + say, xs - ax + sax
            ok = (yy >= 0) & (yy < FH) & (xx >= 0) & (xx < FW)
            seen = np.zeros(len(ys), bool)
            seen[ok] = m[yy[ok], xx[ok]]
            loose[ys[seen], xs[seen]] = False
        if not loose.any():
            continue
        kept = hair & ~loose
        hat = who == LAYERS["hat"]
        # the hair's own standing frames (the hair alone, as its own sheet draws it), lined up on the head in this step
        stood = np.zeros((FH, FW), bool)
        for k in (0, 2):
            stood |= _shift_mask(hair_part[r * PH:(r + 1) * PH, k * PW:(k + 1) * PW, 3] > 0,
                                 ay - canon[0], ax - canon[1])
        stood = _grow8(stood)
        for ys, xs in _components(loose, diag=True):
            if not SPUR_PX < len(ys) <= CURL_PX:
                continue
            piece = np.zeros((FH, FW), bool)
            piece[ys, xs] = True
            ring = _grow8(piece)
            if (ring & kept).sum() > CURL_ROOT or not (ring & hat).any():
                continue
            if 2 * stood[ys, xs].sum() < len(ys):
                # (most of the piece lies where the hair's own standing frames draw no hair, even a pixel off: the
                # hair's own sheet swings it out there in its steps (a headband's tie, a braid or long hair swung
                # behind the back), and it is the hair's own swing, not hair the hat hides in the standing frames)
                continue
            bad, lend = False, []
            for y, x in zip(ys.tolist(), xs.tolist()):
                if under[y, x] in face:
                    got = []
                    for _m, sw, say, sax, sc in stand:
                        sy, sx = y - ay + say, x - ax + sax
                        if not (0 <= sy < FH and 0 <= sx < FW):
                            got = None
                            break
                        got.append((int(sw[sy, sx]), sc[sy, sx]))
                    if got is None:
                        bad = True
                    elif all(w in face for w, _px in got):
                        pass
                    elif all(w == LAYERS["hat"] for w, _px in got) and (got[0][1] == got[1][1]).all():
                        # (where every standing frame shows the hat there in one colour, lined up on the head, the
                        # step shows that hat pixel, as the standing frames do, not a head or face pixel)
                        lend.append((y, x, got[0][1]))
                    else:
                        bad = True
            if bad:
                continue
            shut = _enclosed(canvas[..., 3] > 0)
            snap = canvas.copy(), who.copy()
            specks = _specks(canvas[..., 3] > 0)
            was = canvas[ys, xs].copy(), who[ys, xs].copy()
            canvas[ys, xs] = under_canvas[ys, xs]
            who[ys, xs] = under[ys, xs]
            for y, x, px in lend:
                canvas[y, x], who[y, x] = px, LAYERS["hat"]
            hole = _enclosed(canvas[..., 3] > 0) & ~shut
            if hole.any():
                # (the air it would show is shut in: a pinhole of PINHOLE_PX pixels or fewer that every standing frame
                # draws, lined up on the head, or of 2 * PINHOLE_PX or fewer both draw in one colour, takes the first
                # standing frame's pixel there, as the standing frames show it; a larger hole, or one a standing
                # frame shows open, would blink, and the piece stays)
                fill, steady = [], []
                for hy, hx in zip(*np.nonzero(hole)):
                    got = []
                    for k in (0, 2):
                        sy, sx = hy - ay + staged[k][3], hx - ax + staged[k][4]
                        if 0 <= sy < FH and 0 <= sx < FW and staged[k][0][sy, sx, 3]:
                            got.append((staged[k][0][sy, sx], staged[k][1][sy, sx]))
                    if len(got) < 2:
                        fill = None
                        break
                    fill.append((hy, hx) + got[0])
                    steady.append(got[1])
                if fill is None or len(fill) > 2 * PINHOLE_PX or (
                        len(fill) > PINHOLE_PX and not all((f[2] == g[0]).all() for f, g in zip(fill, steady))):
                    canvas[ys, xs], who[ys, xs] = was
                    continue
                for hy, hx, px, w in fill:
                    canvas[hy, hx], who[hy, hx] = px, w
            op = canvas[..., 3] > 0
            for y, x in zip(*np.nonzero(_grow8(piece) & np.isin(who, hairy) & ~piece)):
                if op[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].sum() == 1:
                    canvas[y, x], who[y, x] = under_canvas[y, x], under[y, x]
                    op[y, x] = canvas[y, x, 3] > 0
            whole = np.ones((FH, FW), bool)
            side = whole.copy()
            if r not in (LEFT, RIGHT):
                # (front and back views: the hair on the piece's side of the head's centre column, lined up on the
                # head, and in the whole frame; a side view counts the whole frame)
                side[:, :ax] = xs.mean() < ax
                side[:, ax:] = xs.mean() >= ax
            # (a slot the step alone opened under its lock's end counts as the gap fill it was: see _edge_bars)
            now = np.isin(who, hairy) | (opened[c] if opened and c in opened else False)
            if any(int((now & part).sum())
                   < min(int((np.isin(sw, hairy) & _shift_mask(part, say - ay, sax - ax)).sum())
                         for _m, sw, say, sax, _sc in stand) - slack for part, slack in ((side, CURL_KEEP),
                                                                                         (whole, len(ys) // 2))):
                # (the step would show less hair on the piece's side than the standing frames do, or less in all by
                # more than half the piece: the piece is hair the standing frames show elsewhere, swung out in the
                # step as the hair's sheet draws it (a headband tie swung to the other side, a braid or long hair
                # swung behind the back), and without it the hair would vanish in the step: it stays)
                canvas[...], who[...] = snap
                continue
            if _specks(canvas[..., 3] > 0) > specks:
                # (a piece of the hair the standing frames show, held to the rest only through the piece, would be left
                # floating in the air: the piece stays, as a speck alone in the air would blink too)
                canvas[...], who[...] = snap
                continue
            # (the piece is gone) the gap fill that closed the slot under it, from the lock's end down to the body, is
            # left as a dash of the lock's colour over the shoulder with a row of background between it and the hair:
            # a piece of gap fill (8-connected) beside the piece, all of it on spots where neither standing frame shows
            # hair or gap fill (lined up on the head), touching no hair now, goes with the lock, the step showing
            # there what it shows with no hair; not where the air it leaves would be shut in (a hole) or what it
            # leaves would be a speck (4 pixels or fewer) in the air
            fill = who == LAYERS["gap"]
            fy, fx = np.nonzero(fill)
            for m, _sw, say, sax, _sc in stand:
                yy, xx = fy - ay + say, fx - ax + sax
                ok = (yy >= 0) & (yy < FH) & (xx >= 0) & (xx < FW)
                seen = np.zeros(len(fy), bool)
                seen[ok] = m[yy[ok], xx[ok]]
                fill[fy[seen], fx[seen]] = False
            if 4 - c in staged:
                # (nor where the other step fills the same spot: taken from one step alone it would blink)
                yy, xx = fy - ay + staged[4 - c][3], fx - ax + staged[4 - c][4]
                ok = (yy >= 0) & (yy < FH) & (xx >= 0) & (xx < FW)
                seen = np.zeros(len(fy), bool)
                seen[ok] = staged[4 - c][1][yy[ok], xx[ok]] == LAYERS["gap"]
                fill[fy[seen], fx[seen]] = False
            hair_near = _grow8(who == LAYERS["hair"])
            for gy, gx in (_components(fill, diag=True) if (fill & ring).any() else ()):
                if not ring[gy, gx].any() or hair_near[gy, gx].any():
                    continue
                shut = _enclosed(canvas[..., 3] > 0)
                specks = sum(len(sy) <= 4 for sy, _ in _components(canvas[..., 3] > 0, diag=True))
                was = canvas[gy, gx].copy(), who[gy, gx].copy()
                canvas[gy, gx], who[gy, gx] = under_canvas[gy, gx], under[gy, gx]
                if ((_enclosed(canvas[..., 3] > 0) & ~shut).any()
                        or sum(len(sy) <= 4 for sy, _ in _components(canvas[..., 3] > 0, diag=True)) > specks):
                    canvas[gy, gx], who[gy, gx] = was


def _double_outlines(staged, dark, soft):
    """Seen from the front, where the gap fill (from the hair's under image: the edge of the hair's own sheet's head, an ear's root)
    drew the skin's outline shade right beside the worn head's own outline: a gap pixel in the darkest skin shade
    whose neighbour on its row toward the head's centre column is a pixel of the head in that same shade, the gap
    pixel lying outside the head there, on two rows or more one above the other (a block of 2x2 pixels at the
    least; one such pixel alone thickens the outline by a pixel on one row and stays). The worn head is a pixel narrower than the hair's own sheet's at that row,
    and the two outlines side by side read as a dark block on the temple. The gap pixel takes the next lighter
    skin shade, the soft edge the skin has past an outline (the hair's own sheet's ear or cheek, shaded). It is
    decided for the whole facing, lined up on the head: a spot found in any walk frame is recoloured in every walk
    frame where it is gap fill in the outline shade, so the walk stays steady; a spot where some walk frame draws
    that shade with anything but gap fill (the collar's or the jaw's own outline, hair) is left as it is in all of
    them, or it would be lighter in the frames that fill it than in the one that draws it. Nothing but those gap
    pixels' colour changes. staged: {c: (canvas, who, lay, ay, ax, oy, ox, ...)} as in compose; dark, soft: the skin's
    darkest shade and the next lighter one in the skin tone worn, as (r, g, b)."""
    dark, soft = np.array(dark, np.uint8), np.array(soft, np.uint8)
    spots = set()
    marks = {}
    drawn_dark = set()
    for c, st in staged.items():
        canvas, who, ax, oy, ox = st[0], st[1], st[4], st[5], st[6]
        is_dark = (canvas[..., 3] > 0) & (canvas[..., :3] == dark).all(-1)
        marks[c] = is_dark & (who == LAYERS["gap"])
        head_dark = is_dark & (who == LAYERS["head"])
        ys, xs = np.nonzero(is_dark & ~marks[c])
        drawn_dark |= set(zip((ys - oy).tolist(), (xs - ox).tolist()))
        found = set()
        for y, x in zip(*np.nonzero(marks[c])):
            nx = x + 1 if x < ax else x - 1
            if x != ax and 0 <= nx < FW and head_dark[y, nx]:
                found.add((int(y), int(x)))
        spots |= {(y - oy, x - ox) for y, x in found if (y - 1, x) in found or (y + 1, x) in found}
    spots -= drawn_dark
    if not spots:
        return
    for c, st in staged.items():
        canvas, oy, ox = st[0], st[5], st[6]
        for y, x in spots:
            if 0 <= y + oy < FH and 0 <= x + ox < FW and marks[c][y + oy, x + ox]:
                canvas[y + oy, x + ox, :3] = soft


def _accent_fills(staged, cols, owner="hair"):
    """A gap closed from the nearest pixel (a slot closing, a gap or a pinhole fill, see _fill_gaps) beside an
    ornament the hair carries (an earring, a ribbon's tail, a headband's tie: the hair's accent ramps), or the head
    worn (an earring at the jaw: owner "head", the layer that draws it), takes the ornament's colour, and the
    ornament grows: an earring of two pixels becomes a bar of four, the shadow of a tie hanging behind the neck a
    slab between it and a narrower back. Each gap pixel in such a colour that the hair's under image did not give
    (lined up on the head, the same in every walk frame), and that does not repeat what the hair itself draws on
    that spot in another walk frame, takes the nearest pixel on its row
    (toward the head's centre column first) or column that is neither such a fill nor the ornament itself, one
    colour for the spot in every walk frame, the first frame's that has it (the standing frames first). A piece
    (4-connected) of ACCENT_OPEN such pixels or more is a pocket between the ornament and the body, where the
    hair's own sheet drew a wider body: it stays filled as it is (opened, it would be a hole of background shut
    into the sprite), in every walk frame that fills one of its spots so. staged: {c: (canvas, who, lay, ay, ax, oy, ox, under, ...)} as in
    compose; cols: the colours of the hair's accent ramps as drawn, as 0xrrggbb, without the outline colours, the
    skin's and the hair's own shades; a colour another layer than the owner draws in the facing is left alone. Where
    this says the hair, read the owner."""
    order = sorted(staged, key=lambda c: (c not in (0, 2), c))
    keys, drawn = {}, set()
    for c in order:
        canvas, who = staged[c][0], staged[c][1]
        rgb = canvas[..., :3].astype(np.int64)
        keys[c] = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        on = canvas[..., 3] > 0
        drawn |= set(np.unique(keys[c][on & ~np.isin(who, (LAYERS["gap"], LAYERS[owner]))]).tolist())
    cols = np.array(sorted(set(int(v) for v in cols) - drawn), np.int64)
    if not len(cols):
        return
    bad, opened = {}, set()
    for c in order:
        canvas, who, oy, ox, under = staged[c][0], staged[c][1], staged[c][5], staged[c][6], staged[c][7]
        bad[c] = (canvas[..., 3] > 0) & (who == LAYERS["gap"]) & np.isin(keys[c], cols)
        if under is not None:
            bad[c] &= under[..., 3] != 255
        for o in order:
            # a fill that repeats what the hair itself draws on that spot in another walk frame keeps it steady
            who_o, dy, dx = staged[o][1], staged[o][5] - oy, staged[o][6] - ox
            ys, xs = np.nonzero(bad[c])
            ok = (ys + dy >= 0) & (ys + dy < FH) & (xs + dx >= 0) & (xs + dx < FW)
            ys, xs = ys[ok], xs[ok]
            same = (who_o[ys + dy, xs + dx] == LAYERS[owner]) & (keys[o][ys + dy, xs + dx] == keys[c][ys, xs])
            bad[c][ys[same], xs[same]] = False
        for ys, xs in _components(bad[c]):
            if len(ys) >= ACCENT_OPEN:
                opened |= set(zip((ys - oy).tolist(), (xs - ox).tolist()))
    if not any(b.any() for b in bad.values()):
        return
    got = {}
    for c in order:
        canvas, who, ax, oy, ox = staged[c][0], staged[c][1], staged[c][4], staged[c][5], staged[c][6]
        mine = (who == LAYERS[owner]) & np.isin(keys[c], cols)
        for ys, xs in _components(bad[c]):
            if len(ys) >= ACCENT_OPEN or opened & set(zip((ys - oy).tolist(), (xs - ox).tolist())):
                continue
            for y, x in zip(ys.tolist(), xs.tolist()):
                k = (y - oy, x - ox)
                if k not in got:
                    s = 1 if x <= ax else -1
                    for d in range(1, max(FH, FW)):
                        hit = next(((ny, nx) for ny, nx in ((y, x + s * d), (y, x - s * d), (y - d, x), (y + d, x))
                                    if 0 <= ny < FH and 0 <= nx < FW and canvas[ny, nx, 3]
                                    and not bad[c][ny, nx] and not mine[ny, nx]), None)
                        if hit is not None:
                            got[k] = canvas[hit].copy()
                            break
                if k in got:
                    canvas[y, x] = got[k]


def _pocket_stalks(staged, before):
    """A slot closed under a lock's end (see _close_slots), with the fills after it, can shut in a pocket of
    background between the lock and the neck that neither part's sheet draws (the lock ends a few rows above another
    body's higher shoulder, in the air its own sheet's collar filled), or run the lock down to the body as a stalk a
    pixel wide beside such a pocket (the lock's end resting on the shoulder shuts it in). Such a slot opens again,
    and the lock ends where it was drawn: a run of closed pixels (the gap layer, open before the slots were closed)
    in one column, two rows or more, right under the hair, beside a pocket of more than PINHOLE_PX pixels of
    background that the hat alone does not shut in (a hood's opening), where opening it lets that pocket out to the
    air, or where it is a stalk: the background on one side of it on every row and the sprite on the other. Only
    where the pixels it opens shut in no pocket of their own: a band of fill between a long tail and the back stays
    whole. It runs after the gap fill, so it sees the pockets the sprite is left with. Lined up on the head, such a
    run under the hair in the same column on the same rows of another walk frame (a step whose shoulder is a row
    lower, with no pocket beside it) opens too, where it shuts in no pocket of its own either, so the lock's end does
    not blink as the character walks. staged: {c:
    (canvas, who, lay, ay, ax, oy, ox, ...)} as in compose; before: {c: (canvas, who before the slots were closed,
    closed mask)}."""
    opened = []     # (column, first row, last row) of each run opened, lined up on the head

    def pockets(op, who):
        hat_in = _enclosed(who == LAYERS["hat"])
        out = np.zeros((FH, FW), bool)
        for ys, xs in _components(_enclosed(op)):
            if len(ys) > PINHOLE_PX and not hat_in[ys, xs].all():
                out[ys, xs] = True
        return out
    busy = True
    while busy:
        busy = False
        for c, st in staged.items():
            if c not in before:
                continue
            canvas, who, oy, ox = st[0], st[1], st[5], st[6]
            shut = (who == LAYERS["gap"]) & (before[c][0][..., 3] == 0)
            if not shut.any():
                continue
            op = canvas[..., 3] > 0
            pocket = pockets(op, who)
            for x in np.nonzero(shut.any(axis=0))[0]:
                ys = np.nonzero(shut[:, x])[0]
                for run in np.split(ys, np.nonzero(np.diff(ys) > 1)[0] + 1):
                    y0, y1 = int(run[0]), int(run[-1])
                    if y1 == y0 or y0 == 0 or who[y0 - 1, x] != LAYERS["hair"] or not shut[y0:y1 + 1, x].all():
                        continue
                    rows = slice(y0, y1 + 1)
                    lined = any(k == x - ox and y0 - oy <= b + 1 and y1 - oy >= a - 1 for k, a, b in opened)
                    beside = pocket[rows, max(x - 1, 0):x + 2].any()
                    if not lined and not beside:
                        continue
                    stalk = any(0 <= x - d < FW and 0 <= x + d < FW and not op[rows, x + d].any()
                                and op[rows, x - d].all() for d in (-1, 1))
                    trial = op.copy()
                    trial[rows, x] = False
                    after = _enclosed(trial)
                    run_m = np.zeros((FH, FW), bool)
                    run_m[rows, x] = True
                    if any(not (pocket[ys2, xs2].any()) for ys2, xs2 in _components(after)
                           if run_m[ys2, xs2].any()):
                        continue
                    if not stalk and not lined:
                        near = _grow4(run_m)
                        if not any(near[ys2, xs2].any() and not after[ys2, xs2].all()
                                   for ys2, xs2 in _components(pocket)):
                            continue
                    canvas[rows, x], who[rows, x] = 0, 0
                    _unclose_edge(canvas, who, before[c], x, range(y0, y1 + 1))
                    opened.append((x - ox, y0 - oy, y1 - oy))
                    busy = True
                    op = canvas[..., 3] > 0
                    pocket = pockets(op, who)


def _edge_bars(staged, before):
    """Seen from the front or behind, the slot closing (see _close_slots) can run a lock's end down the outside of a
    body narrower than the hair's own sheet's: the lock ended on that sheet's wide cloak or sleeve, and here its
    column lies past the body's edge down to where the shoulder widens. Closed, the slot is a bar of the lock's
    outline colour standing on the sprite's outer silhouette beside the neck. Such a slot opens again, and the lock
    ends in the air as it does beside any narrower body: a run of closed slot pixels in one column, right under
    the hair and down to the body (or to the air, in a step whose shoulder is a row lower), with the open
    background (not a pocket the sprite encloses) beside it on every row on the side away from the head's centre column, not filled from the hair's
    under image (in a step alone, the lock may go on outward beside the slot's first rows: see below). It runs after
    the gap fill, so that a pixel a later fill closed in one walk frame opens with the
    others. It is decided for the whole facing, lined up on the head: a column opens where both standing
    frames close such a slot of EDGE_ROWS rows or more there, from the first row (lined up on the head) under
    the lowest hair pixel any walk frame draws in that column down (where one frame draws the lock a row longer,
    the others keep that row closed, so the lock ends on the same row in every walk frame), and only when every
    walk frame that closed a slot or a gap under the hair in that column closed one of this kind (a
    walk frame that only copied the others' fill there, under no hair of its own, opens with them; a
    step's arm raised beside it keeps it closed in all of them, or the lock's end would blink). A slot of one row
    stays closed (a notch under the lock's end). staged: {c: (canvas, who, lay, ay, ax, oy, ox, under, ...)} as in
    compose; before: {c: (canvas, who before the slots were closed, closed mask)}; only what was open then
    opens. Returns {c: mask} of what a step alone opened (see _step_curls)."""
    stand = [c for c in staged if c in (0, 2)]
    if len(stand) < 2:
        return {}
    body_l = (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"])
    bars, other, free, swung, odd = {}, {}, {}, {}, {}
    for c, st in staged.items():
        canvas, who, ax, ox, under = st[0], st[1], st[4], st[6], st[7]
        shut = (who == LAYERS["gap"]) & (before[c][0][..., 3] == 0)
        op = canvas[..., 3] > 0
        free[c] = ~op & ~_enclosed(op)
        bars[c], other[c], swung[c], odd[c] = {}, set(), {}, set()
        for x in range(1, FW - 1):
            if x == ax or not shut[:, x].any():
                continue
            d = -1 if x < ax else 1
            ys = np.nonzero(shut[:, x])[0]
            for run in np.split(ys, np.nonzero(np.diff(ys) > 1)[0] + 1):
                y0, y1 = int(run[0]), int(run[-1])
                if y0 == 0 or who[y0 - 1, x] != LAYERS["hair"]:
                    continue
                # (the lock may go on outward beside the slot's first rows: its end swung out past the body's edge,
                # hanging in the air below; such a slot opens only in a step, see below)
                h = 0
                while y0 + h < y1 and who[y0 + h, x + d] == LAYERS["hair"]:
                    h += 1
                if (y1 + 1 < FH and (who[y1 + 1, x] in body_l or not op[y1 + 1, x])
                        and free[c][y0 + h:y1 + 1, x + d].all() and who[y0 - 1, x + d] not in body_l
                        and not (under is not None and (under[y0:y1 + 1, x, 3] == 255).any())):
                    if h:
                        swung[c][x - ox] = (x, y0, y1)
                        other[c].add(x - ox)
                    else:
                        bars[c][x - ox] = (x, y0, y1)
                else:
                    other[c].add(x - ox)
                    odd[c].add(x - ox)
    cols = set(bars[stand[0]])
    for c in stand:
        cols &= {k for k, (x, y0, y1) in bars[c].items() if y1 - y0 + 1 >= EDGE_ROWS}
    for k in sorted(cols):
        if any(k in other[c] for c in staged):
            continue
        top = max(bars[c][k][1] - staged[c][5] for c in staged if k in bars[c])
        low = max(bars[c][k][2] - staged[c][5] for c in stand)
        for c, st in staged.items():
            if 0 <= k + st[6] < FW:
                hy = np.nonzero(st[1][:, k + st[6]] == LAYERS["hair"])[0] - st[5]
                hy = hy[hy <= low]
                if len(hy):
                    top = max(top, int(hy.max()) + 1)
        deep = max(bars[c][k][2] - staged[c][5] for c in staged if k in bars[c])
        todo = []
        for c, st in staged.items():
            x = k + st[6]
            if k in bars[c]:
                todo.append((st, x, np.arange(max(bars[c][k][1], top + st[5]), bars[c][k][2] + 1)))
            elif 0 < x < FW - 1:
                # a walk frame whose fill there hangs under no hair of its own (a copy of the others' fill)
                ys = np.nonzero((st[1][:, x] == LAYERS["gap"]) & (before[c][0][:, x, 3] == 0))[0]
                ys = ys[(ys - st[5] >= top) & (ys - st[5] <= deep)]
                if len(ys) and not free[c][ys, x + (-1 if x < st[4] else 1)].all():
                    todo = None
                    break
                todo.append((st, x, ys))
        for st, x, ys in todo or ():
            st[0][ys, x], st[1][ys, x] = 0, 0
            _unclose_edge(st[0], st[1], next(before[c] for c in staged if staged[c] is st), x, ys)
    # a column only a step closes such a slot in (EDGE_ROWS rows or more), where neither standing frame closes a slot
    # under the hair or fills a gap, lined up on the head: the step's lock's end swung out past a shoulder it draws a
    # column in, and the bar stood on the outer silhouette in that step alone, or the lock went on outward beside
    # the slot's first rows and down past the body's edge, and the bar joined it to the shoulder below as a loop of
    # outline round a hole of background. It opens in that step
    opened = {}
    for c, st in staged.items():
        if c in stand:
            continue
        for k, (x, y0, y1) in {**swung[c], **bars[c]}.items():
            if (k in cols or y1 - y0 + 1 < EDGE_ROWS or k in odd[c] or k in bars[c] and k in swung[c]
                    or any(k in bars[s] or k in other[s] for s in stand)):
                continue
            ok = True
            for s in stand:
                xs, ys = k + staged[s][6], np.arange(y0, y1 + 1) - st[5] + staged[s][5]
                if not 0 <= xs < FW or ys.min() < 0 or ys.max() >= FH or (staged[s][1][ys, xs] == LAYERS["gap"]).any():
                    ok = False
            if ok:
                st[0][y0:y1 + 1, x], st[1][y0:y1 + 1, x] = 0, 0
                _unclose_edge(st[0], st[1], before[c], x, np.arange(y0, y1 + 1))
                opened.setdefault(c, np.zeros((FH, FW), bool))[y0:y1 + 1, x] = True
    return opened


def _hood_crumbs(staged, drawn):
    """Crumbs of another sheet's hair inside a cover hat's outline that blink as the hat sways: a piece of hair
    (8-connected) of CRUMB_IN pixels or fewer that touches the hat and not the open air (a few pixels of a fuller
    hairstyle's sideburn left along the cheek inside a headscarf) in a standing frame, one of whose spots the hat
    itself covers in another walk frame of the facing, lined up on the head, in another colour than the crumb's
    there (the scarf's edge drawn a pixel further in while stepping); another walk frame's crumb of that kind sharing a spot
    with it goes with it. Shown in some walk frames and under the hat in the others, it blinks once per walk cycle;
    it goes from all of them. A piece any of whose spots lies, in some walk frame, in a larger piece of hair (a lock
    the walk swings over the spot) or in a small piece that is no such crumb (one out in the open air) stays, and so does a crumb the hat never covers, or covers in the crumb's own
    colour (steady along the face, the same in every walk frame).
    It goes once every other pass is done, so no slot closing, gap fill or steady pass sees it gone and draws its
    neighbours another way in some walk frames. Each spot takes one colour in every walk frame that showed the
    crumb there: the head's or the face's pixel under it in the first walk frame that has one (the standing frames
    first), else the nearest pixel drawn under the hair on its row toward the head's centre column in the first
    standing frame (the cheek's or the jaw's edge), drawn as gap fill; a crumb with the body or its top
    under one of its spots in some walk frame stays whole; a gap another pass filled on the spot in the crumb's colour, in a walk
    frame that did not show the crumb, takes the colour too. A spot of the crumb that the hat covers in the crumb's own colour in another walk frame
    stays as it is (it reads as the hat's edge in every walk frame). A crumb one of whose spots finds no colour stays
    whole, and so does every crumb sharing a spot with it.
    staged, drawn: _compose_once's per walk frame state of the facing."""
    if 0 not in staged or 2 not in staged:
        return
    cs = sorted(staged, key=lambda c: (c not in (0, 2), c))
    body = (LAYERS["body"], LAYERS["top"], LAYERS["rebuilt"])
    skin = (LAYERS["head"], LAYERS["face"])
    hats, large, found = {}, set(), []
    for c in cs:
        canvas, who, oy, ox = staged[c][0], staged[c][1], staged[c][5], staged[c][6]
        op = canvas[..., 3] > 0
        hat = who == LAYERS["hat"]
        open_air = ~op & ~_enclosed(op)
        ys, xs = np.nonzero(hat)
        hats[c] = {(y - oy, x - ox): tuple(canvas[y, x, :3]) for y, x in zip(ys.tolist(), xs.tolist())}
        for ys, xs in _components(who == LAYERS["hair"], diag=True):
            spots = {(y - oy, x - ox): tuple(canvas[y, x, :3]) for y, x in zip(ys.tolist(), xs.tolist())}
            if len(ys) > CRUMB_IN:
                large |= set(spots)
                continue
            piece = np.zeros((FH, FW), bool)
            piece[ys, xs] = True
            ring = _grow8(piece) & ~piece
            if (ring & hat).any() and not (ring & open_air).any():
                found.append((c, spots))
            else:
                # (a small piece that is not such a crumb stays, and so does a crumb sharing a spot with it)
                large |= set(spots)
    crumbs = []
    for c, spots in found:
        if c in (0, 2) and not set(spots) & large and any(p in hats[c2] and hats[c2][p] != col
                                                           for c2 in cs if c2 != c for p, col in spots.items()):
            crumbs.append((c, set(spots)))
    out = set().union(*(s for _, s in crumbs)) if crumbs else set()
    for c, spots in found:
        # another walk frame's own copy of such a crumb (a step's, drawn a pixel off; the other standing frame's,
        # which the hat covers in the crumb's own colour) goes whole with it
        if set(spots) & out and not set(spots) & large and (c, set(spots)) not in crumbs:
            crumbs.append((c, set(spots)))
    out = set().union(*(s for _, s in crumbs)) if crumbs else set()
    colour = {}
    for hy, hx in sorted(out):
        got = None
        for c in cs:
            pre, oy, ox = drawn[c][3], staged[c][5], staged[c][6]
            y, x = hy + oy, hx + ox
            if 0 <= y < FH and 0 <= x < FW and pre[1][y, x] in skin and pre[0][y, x, 3]:
                got = (pre[0][y, x].copy(), int(pre[1][y, x]))
                break
        if got is None:
            c = cs[0]
            pre, ax, oy, ox = drawn[c][3], staged[c][4], staged[c][5], staged[c][6]
            y, x = hy + oy, hx + ox
            if 0 <= y < FH and 0 <= x < FW and x != ax:
                step = 1 if x < ax else -1
                nx = x + step
                while nx != ax and not pre[0][y, nx, 3]:
                    nx += step
                if pre[0][y, nx, 3] and pre[1][y, nx] in skin:
                    got = (pre[0][y, nx].copy(), LAYERS["gap"])
        colour[(hy, hx)] = got
    # a crumb one of whose spots finds no colour stays whole, and with it every crumb sharing a spot with it
    stay = {p for p in out if colour[p] is None}
    for c in cs:
        # (nor one with the body or its top under a spot in some walk frame: they move against the head as the
        # figure walks, and the spot would change colour from frame to frame where the crumb held one)
        pre, oy, ox = drawn[c][3], staged[c][5], staged[c][6]
        stay |= {(hy, hx) for hy, hx in out if 0 <= hy + oy < FH and 0 <= hx + ox < FW
                 and pre[0][hy + oy, hx + ox, 3] and pre[1][hy + oy, hx + ox] in body}
    while True:
        more = set().union(*(s for _, s in crumbs if s & stay)) - stay
        if not more:
            break
        stay |= more
    crumbs = [(c, s) for c, s in crumbs if not s & stay]
    was = {}
    for c, spots in found:
        if (c, set(spots)) in crumbs:
            for p, col in spots.items():
                was.setdefault(p, set()).add(col)
    gone = set().union(*(s for _, s in crumbs)) if crumbs else set()
    # (a spot the hat covers in the crumb's own colour in another walk frame reads as the hat's edge in all of
    # them: it stays as it is)
    gone = {p for p in gone if not any(hats[c].get(p) in was[p] for c in cs)}
    for c in cs:
        canvas, who, oy, ox = staged[c][0], staged[c][1], staged[c][5], staged[c][6]
        pre = drawn[c][3]
        mine = set().union(*(s for k, s in crumbs if k == c)) if any(k == c for k, _ in crumbs) else set()
        for hy, hx in gone:
            y, x = hy + oy, hx + ox
            if not (0 <= y < FH and 0 <= x < FW):
                continue
            # the crumb itself, or a gap another pass filled there in the crumb's colour to match it
            if not ((hy, hx) in mine and who[y, x] == LAYERS["hair"]
                    or who[y, x] == LAYERS["gap"] and tuple(canvas[y, x, :3]) in was[(hy, hx)]):
                continue
            canvas[y, x], who[y, x] = colour[(hy, hx)]


def uncovered(spec, lib):
    """How many rebuilt body pixels (what the body's own sheet hid under hair or a hat) a combination shows."""
    body = lib.meta("body", spec["body"])
    if not body.get("holes"):
        return 0
    hair = lib.meta("hair", spec["hair"]) if spec.get("hair") else None
    hat = lib.meta("hat", spec["hat"]) if spec.get("hat") else None
    bh = lib.image(body["holes"], "L")
    total = 0
    for r in range(ROWS):
        cy, cx = lib.canon[r]
        for c in (0, 1):
            ay, ax = body["anchors"][r][c]
            oy, ox = ay - cy, ax - cx
            cover = np.zeros((FH, FW), bool)
            for m in (hair, hat):
                if m:
                    lay = lib.image(m["file"])[r * PH:(r + 1) * PH, c * PW:(c + 1) * PW]
                    cover |= _shift_mask(lay[..., 3] > 0, oy, ox)
            total += int((bh[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW] > 0)[~cover].sum())
    return total


# --------------------------------------------------------------------------
# randomising
# --------------------------------------------------------------------------

def random_spec(lib, gender="any", rng=None, hat_chance=0.25, recolour=0.6, tries=10, accessory_face_weight=0.15):
    """A random character. Hair is drawn several times and the one that best covers the
    body and head it lands on is kept, so long-haired sources rarely leave gaps."""
    rng = rng or random.Random()
    g = gender if gender in ("M", "F") else rng.choice("MF")
    pick = lambda slot: rng.choice(lib.names(slot, g)) if lib.names(slot, g) else None
    faces = lib.names("face", g)
    weights = [accessory_face_weight if lib.parts["face"][n].get("accessory") else 1.0 for n in faces]
    spec = {"gender": g, "body": pick("body"), "head": pick("head"),
            "face": rng.choices(faces, weights)[0] if faces else None, "hat": None}
    if rng.random() < hat_chance:
        spec["hat"] = pick("hat")
    best = None
    hairs = lib.names("hair", g, spec["hat"])
    for _ in range(tries):
        spec["hair"] = rng.choice(hairs) if hairs else None
        u = uncovered(spec, lib)
        if best is None or u < best[0]:
            best = (u, spec["hair"])
        if u == 0:
            break
    spec["hair"] = best[1]
    tones, weights = zip(*PALETTES["skin_weights"].items())
    spec["skin"] = rng.choices(tones, weights)[0]
    if rng.random() < recolour:
        spec["hair_color"] = rng.choice(list(PALETTES["hair"]))
    if rng.random() < recolour:
        spec["eye_color"] = rng.choice(list(PALETTES["eyes"]))
    cloth_ramps = [r for r in lib.meta("body", spec["body"])["ramps"] if r["role"].startswith("cloth")]
    if cloth_ramps and "positions" not in cloth_ramps[-1]:
        cloth_ramps = cloth_ramps[:4]
    # the outfit is dyed by one palette (palettes.json "schemes"), so its colours go together, or keeps its own
    spec["cloth"] = [None] * len(cloth_ramps)
    spec["palette"] = None
    if SCHEMES and rng.random() < recolour:
        spec["palette"] = rng.choice(list(SCHEMES))
        spec["cloth"] = scheme_cloth(lib, spec["body"], spec["palette"])[:len(cloth_ramps)]
        if spec["hat"]:
            spec["hat_color"] = SCHEMES[spec["palette"]]["hat"]
    elif spec["hat"] and rng.random() < recolour:
        spec["hat_color"] = rng.choice(list(PALETTES["cloth"]))
    return spec


# --------------------------------------------------------------------------
# sheets and command line
# --------------------------------------------------------------------------

def contact(images, per=10, scale=3, labels=None, frames="down"):
    """A preview: the first walk frame (or the whole sheet with frames='all') of each image."""
    tiles = []
    for im in images:
        tiles.append(im if frames == "all" else im.crop((0, 0, FW, FH)))
    tw, th = tiles[0].size
    rows = (len(tiles) + per - 1) // per
    lh = 10 if labels else 0
    out = Image.new("RGBA", (per * (tw + 2) * scale, rows * (th * scale + lh)), BG + (255,))
    d = ImageDraw.Draw(out)
    for i, t in enumerate(tiles):
        x, y = (i % per) * (tw + 2) * scale, (i // per) * (th * scale + lh)
        out.alpha_composite(t.resize((tw * scale, th * scale), Image.NEAREST), (x, y + lh))
        if labels:
            d.text((x + 2, y), labels[i][:(tw * scale) // 6], fill=(0, 0, 0, 255))
    return out


def cmd_random(a):
    lib = Library()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    imgs = []
    for i in range(a.count):
        spec = random_spec(lib, a.gender, rng, hat_chance=a.hat_chance)
        img = compose(spec, lib, bg=a.bg)
        stem = f"random_{spec['gender']}_{a.seed if a.seed is not None else 'x'}_{i + 1:03d}"
        if not a.sheet_only:
            img.save(os.path.join(a.out, stem + ".png"))
            with open(os.path.join(a.out, stem + ".json"), "w", encoding="utf-8") as f:
                json.dump(spec, f, indent=1)
        imgs.append(img)
    if a.sheet or a.sheet_only:
        p = os.path.join(a.out, f"random_sheet_{a.gender}_{a.seed}.png")
        contact(imgs, per=min(10, len(imgs)), frames="all" if a.all_frames else "down").save(p)
        print(p)
    print(f"{len(imgs)} characters in {a.out}")


def cmd_build(a):
    lib = Library()
    rng = random.Random(a.seed)
    spec = random_spec(lib, a.gender, rng, hat_chance=0)
    for k in ("body", "head", "face", "hair", "hat", "skin", "hair_color", "eye_color", "hat_color"):
        v = getattr(a, k)
        if v is not None:
            spec[k] = None if v == "none" else v
    for k in SLOTS:
        if spec.get(k):
            spec[k] = lib.full(k, spec[k])         # store full names so the spec can be rebuilt
    if a.cloth is not None:
        spec["cloth"] = [None if c in ("", "keep") else c for c in a.cloth.split(",")]
    elif not a.keep_random_cloth:
        spec["cloth"] = None
        spec["palette"] = None
    if a.palette:
        if a.palette not in SCHEMES:
            raise PartError(f"unknown palette {a.palette!r} (have: {', '.join(SCHEMES)})")
        spec["palette"] = a.palette
        spec["cloth"] = scheme_cloth(lib, spec["body"], a.palette)
        if spec["hat"] and a.hat_color is None:
            spec["hat_color"] = SCHEMES[a.palette]["hat"]
    img = compose(spec, lib, bg=a.bg)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, (a.name or "character") + ".png")
    img.save(p)
    print(p)
    print(json.dumps(spec, indent=1))


def cmd_list(a):
    lib = Library()
    slots = [a.slot] if a.slot else SLOTS
    for s in slots:
        names = lib.names(s, a.gender)
        print(f"{s} ({len(names)})")
        if a.slot:
            for n in names:
                print("  " + n)
    if not a.slot:
        for k in ("skin", "hair", "eyes", "cloth"):
            print(f"{k} colours: {', '.join(PALETTES[k])}")
        print(f"palettes: {', '.join(SCHEMES)}")


def cmd_sheet(a):
    """Every part of one slot on one model."""
    lib = Library()
    rng = random.Random(a.seed)
    g = a.gender if a.gender in ("M", "F") else "F"
    model = random_spec(lib, g, rng, hat_chance=0, recolour=0)
    model["cloth"] = None
    names = lib.names(a.slot, g)
    imgs = []
    for n in names:
        spec = dict(model, **{a.slot: n})
        imgs.append(compose(spec, lib))
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, f"sheet_{a.slot}_{g}.png")
    contact(imgs, per=a.per, frames="all" if a.all_frames else "down").save(p)
    print(p, f"({len(imgs)} parts)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    out = os.path.join(ROOT, "Output")

    r = sub.add_parser("random", help="random characters")
    r.add_argument("--gender", default="any", choices=("M", "F", "any"))
    r.add_argument("--count", type=int, default=10)
    r.add_argument("--seed", type=int)
    r.add_argument("--hat-chance", dest="hat_chance", type=float, default=0.25)
    r.add_argument("--bg", choices=("green",), help="paint the v4 green behind the sprite")
    r.add_argument("--sheet", action="store_true", help="also write a contact sheet")
    r.add_argument("--sheet-only", dest="sheet_only", action="store_true", help="only write the contact sheet")
    r.add_argument("--all-frames", dest="all_frames", action="store_true", help="contact sheet shows every frame")
    r.add_argument("--out", default=out)
    r.set_defaults(fn=cmd_random)

    b = sub.add_parser("build", help="one character from named parts; unnamed slots are random")
    b.add_argument("--gender", default="F", choices=("M", "F"))
    for k in ("body", "head", "face", "hair", "hat"):
        b.add_argument(f"--{k}", help=f"a {k} name (or a unique piece of one); 'none' for no {k}")
    b.add_argument("--skin", help=f"one of: {', '.join(PALETTES['skin'])}")
    b.add_argument("--hair-color", dest="hair_color")
    b.add_argument("--eye-color", dest="eye_color")
    b.add_argument("--hat-color", dest="hat_color")
    b.add_argument("--cloth", help="comma-separated colours for the body's cloth ramps, 'keep' to leave one")
    b.add_argument("--keep-random-cloth", dest="keep_random_cloth", action="store_true")
    b.add_argument("--palette", help="a whole-outfit palette (see list): dyes cloth1-cloth3 and the hat")
    b.add_argument("--seed", type=int)
    b.add_argument("--bg", choices=("green",))
    b.add_argument("--name")
    b.add_argument("--out", default=out)
    b.set_defaults(fn=cmd_build)

    ls = sub.add_parser("list", help="list parts and colours")
    ls.add_argument("slot", nargs="?", choices=SLOTS)
    ls.add_argument("--gender", choices=("M", "F"))
    ls.set_defaults(fn=cmd_list)

    sh = sub.add_parser("sheet", help="every part of one slot on one model")
    sh.add_argument("slot", choices=SLOTS)
    sh.add_argument("--gender", default="F", choices=("M", "F"))
    sh.add_argument("--seed", type=int, default=1)
    sh.add_argument("--per", type=int, default=20)
    sh.add_argument("--all-frames", dest="all_frames", action="store_true")
    sh.add_argument("--out", default=out)
    sh.set_defaults(fn=cmd_sheet)

    a = ap.parse_args(argv)
    try:
        return a.fn(a) or 0
    except PartError as e:
        print("error:", e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
