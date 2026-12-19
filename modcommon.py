"""Shared constants and colour helpers for the CharSprites v4 modular character maker.

The source sheets are RPG Maker XP walk sheets: 128x192, 4 columns (walk frames)
by 4 rows (facing down, left, right, up), so every frame is 32x48.
"""
import colorsys
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.normpath(os.path.join(ROOT, "..", "CharSprites v4", "Adult Humans"))
PARTS = os.path.join(ROOT, "parts")
INDEX = os.path.join(PARTS, "index.json")

FW, FH = 32, 48                 # source / output frame
COLS, ROWS = 4, 4
DOWN, LEFT, RIGHT, UP = 0, 1, 2, 3
DIRS = ("down", "left", "right", "up")

# Head-space parts (hat, hair, head, face) are stored in a padded frame so they
# can be moved onto any body without clipping. PAD_X columns each side, PAD_TOP rows above.
PAD_X, PAD_TOP, PAD_BOTTOM = 8, 16, 0
PW, PH = FW + 2 * PAD_X, FH + PAD_TOP + PAD_BOTTOM

BG = (132, 168, 106)            # the green every v4 sheet is drawn on
OUTLINE = (73, 51, 87)          # the shared dark-purple outline of the RTP style
# The RTP skin ramp, lightest to darkest. 652 of the 761 standard adult sheets use it exactly.
SKIN = [(255, 235, 206), (255, 200, 155), (232, 160, 141), (170, 113, 98), (124, 81, 63)]
SKIN_SET = set(SKIN)
SHINE = (255, 255, 243)          # the forehead shine many sheets draw one step paler than SKIN[0]

SLOTS = ("body", "head", "face", "hair", "hat")
HEAD_SPACE = ("head", "face", "hair", "hat")

# class ids used while cutting
C_NONE, C_BODY, C_HEAD, C_FACE, C_HAIR, C_HAT = 0, 1, 2, 3, 4, 5
CLASS_NAMES = {C_BODY: "body", C_HEAD: "head", C_FACE: "face", C_HAIR: "hair", C_HAT: "hat"}


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def hex_rgb(v):
    v = v.strip().lstrip("#")
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))


def rgb_hex(c):
    return "#%02x%02x%02x" % tuple(int(x) for x in c[:3])


def hls(c):
    return colorsys.rgb_to_hls(*(x / 255 for x in c[:3]))


def from_hls(h, l, s):
    return tuple(int(round(x * 255)) for x in colorsys.hls_to_rgb(h % 1.0, min(max(l, 0), 1), min(max(s, 0), 1)))


def lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def neutral(c):
    h, l, s = hls(c)
    return s < 0.14 or l < 0.10 or l > 0.94


def hue_dist(a, b):
    d = abs(a - b) % 1.0
    return min(d, 1 - d)


# --------------------------------------------------------------------------
# ramps: groups of colours that shade one material (a hair ramp, a cloth ramp)
# --------------------------------------------------------------------------

def adjacency(rgba):
    """{(colourA, colourB): count} for 4-neighbouring opaque pixels of different colours."""
    a = rgba
    op = a[..., 3] > 0
    out = {}
    for dy, dx in ((0, 1), (1, 0)):
        p = a[: a.shape[0] - dy, : a.shape[1] - dx]
        q = a[dy:, dx:]
        m = op[: a.shape[0] - dy, : a.shape[1] - dx] & op[dy:, dx:] & np.any(p[..., :3] != q[..., :3], axis=-1)
        for u, v in zip(map(tuple, p[m][:, :3].tolist()), map(tuple, q[m][:, :3].tolist())):
            k = (u, v) if u < v else (v, u)
            out[k] = out.get(k, 0) + 1
    return out


def ramps(colours, adj, fixed=(), pale=0.0):
    """Group colours into ramps: neighbouring colours of a similar hue (or neutral greys of
    similar lightness) shade the same material. Colours in 'fixed' stay out of every ramp. pale: a pale colour
    (lightness over 0.75) with less chroma than this is a grey too: its HLS saturation overstates its colour
    (#f0e6ef, a white skirt's lit shade, is a "saturated" lilac), and as a ramp of its own, recoloured, it would
    blot the white it shades."""
    grey = (neutral if not pale else
            lambda c: neutral(c) or (max(c[:3]) - min(c[:3]) < pale * 255 and hls(c)[1] > 0.75))
    cols = [c for c in colours if c not in fixed]
    parent = {c: c for c in cols}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    def similar(a, b):
        ha, la, sa = hls(a)
        hb, lb, sb = hls(b)
        na, nb = grey(a), grey(b)
        if na and nb:
            return abs(la - lb) < 0.34
        if na != nb:
            # a dark outline or a pale highlight of a chromatic ramp
            n, c = (a, b) if na else (b, a)
            hn, ln, sn = hls(n)
            hc, lc, sc = hls(c)
            return (ln < 0.2 and lc < 0.45) or (ln > 0.9 and lc > 0.7 and sc < 0.6)
        return hue_dist(ha, hb) < 0.075 and abs(la - lb) < 0.5
    # a dark or pale neutral can shade any ramp, so it must not chain two different hues together:
    # groups merge only while every pair of their chromatic colours stays close in hue
    hues = {c: ([hls(c)[0]] if not grey(c) else []) for c in cols}
    for (u, v), n in sorted(adj.items(), key=lambda kv: -kv[1]):
        if u in parent and v in parent and similar(u, v):
            ru, rv = find(u), find(v)
            if ru != rv and all(hue_dist(a, b) < 0.11 for a in hues[ru] for b in hues[rv]):
                parent[ru] = rv
                hues[rv] = hues[rv] + hues[ru]
    groups = {}
    for c in cols:
        groups.setdefault(find(c), []).append(c)
    return [sorted(g, key=lum, reverse=True) for g in groups.values()]


def ramp_stats(ramp, counts):
    """Pixel-weighted mean hue / lightness / saturation of a ramp."""
    tot = sum(counts.get(c, 1) for c in ramp) or 1
    x = y = 0.0
    L = S = 0.0
    for c in ramp:
        w = counts.get(c, 1) / tot
        h, l, s = hls(c)
        x += math.cos(h * 2 * math.pi) * w * s
        y += math.sin(h * 2 * math.pi) * w * s
        L += l * w
        S += s * w
    H = (math.atan2(y, x) / (2 * math.pi)) % 1.0
    return H, L, S


HUE_LEAN = 0.04     # the most a recoloured shade's hue leans from the new colour (a ramp's own lean, softly capped)
DYE_SAT_KNEE = 1.6  # a cloth's or hat's shade keeps its saturation's ratio to its ramp's mean up to this many times the
DYE_SAT_CAP = 2.5   # dye's saturation odds, s / (1 - s), then eased in, and is dyed no more than this many times them
DYE_DARK_EASE = (0.75, 1.5)     # a cloth's or hat's dark shade keeps its share of the colour, not its saturation, not
                                # at all at this ratio of its saturation to its ramp's mean or below, whole at this or above
DYE_SPREAD = (0.5, 0.2)     # the least share of its lightness step from its ramp's mean a cloth's or hat's shade keeps
                            # dyed near white (a shade lighter than the mean) and near black (a shade darker)
WHITE_TINT = (0.10, 0.135)  # a cloth's or hat's ramp with at least this share of its pixels near white (lightness above
                            # 0.94) and no shade of more chroma than this is a white shaded in faint tints: dyed as grey
HAIR_DROP = 0.10    # the most a hair's mean is dyed darker than a near-white dye, so its lit shades keep their steps


def dye_mean_lightness(tl, top, floor, L, lmax, lmin):
    """The lightness a cloth's or hat's ramp mean (L) is dyed to under a dye of lightness tl: tl, unless the dye is near
    white and would leave the shades lighter than the mean less than DYE_SPREAD[0] of their steps up to the lightest a
    dyed shade takes (top), or near black and would leave the shades darker than the mean less than DYE_SPREAD[1] of
    theirs down to the darkest (floor): then the mean is dyed that much darker (lighter). Dyed the palette's white
    (#eeeeee, lightness 0.93), a garment's main shades above a mean its outline and shadows pull down were squeezed
    into three near-equal whites between 0.93 and 0.98, a flat shape with no folds; they now keep half their steps,
    down to about 0.80. Near white eases in from lightness 0.85 to 0.93 and near black from 0.20 to 0.16, so ivory,
    umber and every palette colour but white and black are dyed as before. Black keeps only a fifth: held to half, a
    black coat came out mid grey."""
    near_white = min(1.0, max(0.0, (tl - 0.85) / 0.08))
    near_black = min(1.0, max(0.0, (0.20 - tl) / 0.04))
    if near_white and lmax - L >= 0.02:
        return min(tl, top - near_white * DYE_SPREAD[0] * (lmax - L))
    if near_black and L - lmin >= 0.02:
        return max(tl, floor + near_black * DYE_SPREAD[1] * (L - lmin))
    return tl


def recolour_map(ramp, counts, target, cloth=False, hair=False):
    """{old colour: new colour} moving a ramp onto a target colour, keeping its shading. cloth: a cloth's or a hat's
    ramp, which four more rules hold (DYE_SAT_CAP, DYE_DARK_EASE, DYE_SPREAD and WHITE_TINT, see below and
    dye_mean_lightness). hair: a hair's ramp, whose mean is dyed a little darker than a dye too light to leave its
    lit shades half their steps (HAIR_DROP): dyed white or platinum, a brown hair's four lit shades came out four
    near-equal whites within 0.04 of each other, a white cap with no strands."""
    H, L, S = ramp_stats(ramp, counts)
    th, tl, ts = hls(target)
    room = lambda v: 1 - abs(2 * v - 1)         # how much colour a lightness can hold (HLS chroma per saturation)
    # each shade keeps its step in lightness from the ramp's mean, but the steps shrink where they would run out of
    # room: dyed a pale colour, a ramp's highlights would all turn white, dyed black its darks all #000000
    ls = [hls(c)[1] for c in ramp]
    step = 1.0 if tl > 0.15 else 0.8
    top, floor = max(0.94, min(0.98, tl + 0.05)), min(0.06, tl / 2)
    lmax = max([l for l in ls if l <= 0.94], default=L)
    lmin = min([l for l in ls if l >= 0.06], default=L)
    # the ramp's mean is dyed to the dye's lightness (a cloth's or hat's to a little darker under a near-white dye, a
    # little lighter under a near-black one, so the shades keep some of their steps: see dye_mean_lightness)
    ml = dye_mean_lightness(tl, top, floor, L, lmax, lmin) if cloth else tl
    if hair and lmax - L >= 0.02:
        # (a hair's to up to HAIR_DROP darker, where its lit shades would keep less than DYE_SPREAD[0] of their
        # steps up to the lightest a dyed shade takes)
        ml = max(tl - HAIR_DROP, min(tl, top - DYE_SPREAD[0] * (lmax - L)))
    up = step if lmax - L < 0.02 else min(step, max(0.0, (top - ml) / (lmax - L)))
    down = step if L - lmin < 0.02 else min(step, max(0.0, (ml - floor) / (L - lmin)))
    # a cloth's or hat's white whose folds the sheet shades in faint tints (pale blue-greys on a white shirt, bonnet
    # or stocking, warm greys on an apron; WHITE_TINT) is dyed as a grey ramp, as a white shaded in greys is: the HLS
    # saturation of its pale tints, which overstates a pale colour, set it among the coloured ramps, where its whites
    # pulled the mean saturation down and the folds were dyed at about twice it, the whites at half the dye's: dyed
    # red, a white bonnet came out a dull mauve flecked in vivid red, white stockings dyed tan an orange-grey checker
    tot = sum(counts.get(c, 1) for c in ramp) or 1
    tint = (cloth and S >= 0.08 and max(hls(c)[2] * room(hls(c)[1]) for c in ramp) <= WHITE_TINT[1]
            and sum(counts.get(c, 1) for c in ramp if hls(c)[1] > 0.94) >= WHITE_TINT[0] * tot)
    out = {}
    for c in ramp:
        h, l, s = hls(c)
        # each shade keeps the lean of its hue from the ramp's, but only a small lean: in a ramp of two hues (pale
        # aqua hair shaded in blue, yellow-green hair shaded in a dark green) the lean is large, and kept whole, dyed
        # red that hair shows orange edges, dyed pink magenta streaks
        lean = (h - H + 0.5) % 1.0 - 0.5 if S > 0.12 and not tint else 0.0
        nh = th + HUE_LEAN * math.tanh(lean / HUE_LEAN)
        nl = ml + (l - L) * (up if l > L else down)
        grey = ts * (0.55 + 0.45 * (1 - abs(l - 0.5) * 2))
        if S < 0.08 or tint:
            ns = grey
        else:
            if cloth and s < 0.14:
                # a cloth's or hat's tinted grey more than an eighth turn off its ramp's hue counts only its
                # tint's share along that hue (whole at an eighth turn, none past a quarter): counted whole, a
                # blue-grey corner of a black skirt whose dark red pulls its ramp just off grey was dyed at more
                # than the dye's own saturation, a vivid orange L at the hem dyed rust among muted rust-browns
                s *= min(1.0, max(0.0, math.cos(2 * math.pi * hue_dist(h, H))) * math.sqrt(2))
            k = s / max(S, 0.05)
            chroma = s * room(l) / max(S * room(L), 1e-3)
            if l > L and k > 1:
                # a pale shade's HLS saturation overstates its colour (a near-white reads as "saturated"): more
                # saturated than its ramp only by that measure, not by its colour, it takes the ramp's saturation,
                # or a cream highlight pulled darker turns salmon and white hair dyed brown turns orange
                k = min(k, max(1.0, chroma))
            if l < L and k > 1 and not cloth:
                # ...and so does a dark shade's: lifted toward the middle by a paler colour, a dark shade keeps its
                # share of the colour, not its saturation, or the shadow of dark blonde hair dyed pink turns neon
                k = min(k, chroma * room(tl) / max(room(nl), 1e-3))
            if l < L and cloth:
                # (a cloth's or hat's dark shade keeps that share eased in by its saturation's ratio to the ramp's
                # mean, not at all at DYE_DARK_EASE[0] or below, whole at DYE_DARK_EASE[1] or above, so the rule has
                # no step: kept whole just above the mean saturation and not at all just below it, two near-equal
                # dark reds of a blouse's folds dyed ivory came out one mustard and one grey-khaki. r: the share's
                # saturation over the shade's own)
                r = room(l) * room(ml) / max(room(L) * room(nl), 1e-3)
                if r < 1:
                    k *= r ** min(1.0, max(0.0, (k - DYE_DARK_EASE[0]) / (DYE_DARK_EASE[1] - DYE_DARK_EASE[0])))
            if l < 0.10 or l > 0.94:
                # a near-black's or near-white's hue and saturation are noise (#070100 is a "saturated red"): it
                # takes the new colour's hue, and no more than its saturation, or a black coat dyed tan shows neon
                # green pixels
                nh, k = th, min(k, 1.0)
            if cloth and k > 1 and 0 < ts < 1:
                # a cloth's or hat's shade far more saturated than its ramp's mean (a green dress in a ramp of grey
                # cloak shades, khaki trousers under a grey-brown coat, the teals of a black bodysuit) is dyed no
                # more than DYE_SAT_CAP times as saturated as the dye, eased in above DYE_SAT_KNEE times so the
                # shades keep their order, both counted in saturation odds, s / (1 - s), so a vivid dye has room
                # left under full saturation too: kept whole, its ratio to a mean that greys pull down turned a
                # muted plum dress neon magenta, an olive bodysuit highlighter yellow, umber trousers orange
                odds = ts / (1 - ts)
                r = k * ts / (1 - k * ts) / odds if k * ts < 1 else math.inf
                if r > DYE_SAT_KNEE:
                    w = DYE_SAT_CAP - DYE_SAT_KNEE
                    r = DYE_SAT_KNEE + w * math.tanh((r - DYE_SAT_KNEE) / w)
                    k = r * odds / (1 + r * odds) / ts
            ns = k * ts
            if neutral(c) and ns < grey:
                # a grey shade of a coloured ramp (a sheen, a shadow, a black coat under coloured trim) takes the
                # new colour like its neighbours, or a recoloured coat comes out grey
                nh, ns = th, grey
        out[c] = from_hls(nh, nl, min(ns, 1.0))
    return out
