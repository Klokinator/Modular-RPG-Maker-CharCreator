"""Telling a hat from the hair under it, by material.

Every colour on the head belongs to a material: a ramp of shades that touch each other
(the blue of a cap, the brown of the hair under it). A hat and the hair it sits on are
almost always different materials, so the split is made per material, not per pixel:

1.  Materials are found by grouping the head's colours into ramps (modcommon.ramps).
2.  Each material is described: its mean colour, where it sits on the back of the head
    (crown or nape), how much of it touches the face (hair frames the face; a hat is the
    outer layer), how much hangs below the chin, how much of it the clothes also use.
3.  The file name usually gives the hair colour ("BrownHair") and often the hat colour
    ("BlueCap", "StrawHat", "WhiteHood"). The material nearest each named colour takes that
    role when it is close enough. What the name does not settle is decided by the cues.
4.  Small materials (a hat band, a feather, a ribbon, a clip) go with whichever of hat and
    hair they touch most.
5.  Colours that both use (a shared dark outline shade) are marked 'amb' and settled per
    pixel by segment.py, by whichever side they lie closest to.

A sheet in overrides.json can name colours outright: {"hat": ["#rrggbb", ...], "hair": [...]}.
"""
import numpy as np
from collections import Counter

from modcommon import COLS, DOWN, FH, FW, LEFT, RIGHT, ROWS, SKIN, UP, adjacency, hls, hue_dist

# colours a file name can give a hat (on top of the hair colours in segment.NAMED)
HAT_NAMED = {
    "Black": (40, 38, 48), "Brown": (120, 80, 50), "White": (236, 236, 236), "Grey": (140, 140, 146),
    "Gray": (140, 140, 146), "Silver": (190, 192, 200), "Red": (196, 52, 44), "Orange": (232, 132, 52),
    "Pink": (236, 120, 170), "Purple": (130, 80, 170), "Blue": (60, 92, 200), "Green": (70, 150, 70),
    "Teal": (50, 150, 150), "Lavender": (190, 160, 220), "Olive": (150, 150, 100), "Tan": (205, 170, 120),
    "Straw": (220, 160, 70), "Navy": (40, 50, 110), "Maroon": (120, 30, 40), "Cream": (240, 230, 200),
    "Khaki": (195, 176, 120), "Turquoise": (60, 190, 200), "Gold": (220, 180, 50), "Golden": (220, 180, 50),
    "Yellow": (230, 210, 60), "Beige": (220, 200, 160), "Dark": (50, 45, 50), "Crimson": (160, 20, 40),
}
SKIN_LIGHT = [tuple(c) for c in SKIN[:3]]
HAIR_NAMED = {}             # filled from segment.NAMED

# what each colour word in a file name can look like, as colour families (see family())
NAME_FAMILIES = {
    "Black": {"black"}, "Dark": {"black", "brown", "navy"},
    "White": {"white", "grey", "cream"}, "Cream": {"white", "cream", "blonde", "tan"},
    "Silver": {"grey", "white"}, "Grey": {"grey", "white", "black"}, "Gray": {"grey", "white", "black"},
    "Brown": {"brown", "tan", "orange"}, "Auburn": {"brown", "red", "orange"}, "Chestnut": {"brown", "red"},
    "Tan": {"tan", "brown", "orange", "blonde", "cream"}, "Khaki": {"tan", "olive", "brown", "blonde"},
    "Beige": {"tan", "cream", "blonde", "white"}, "Straw": {"tan", "orange", "blonde", "brown"},
    "Blonde": {"blonde", "tan", "cream", "orange"}, "Golden": {"blonde", "orange", "tan"},
    "Gold": {"blonde", "orange", "tan"}, "Yellow": {"blonde", "cream"},
    "Red": {"red", "pink", "orange", "brown"}, "Crimson": {"red", "pink"}, "Maroon": {"red", "brown", "pink"},
    "Orange": {"orange", "red", "brown", "tan"}, "Ginger": {"orange", "red", "brown"},
    "Pink": {"pink", "red", "purple"}, "Purple": {"purple", "pink", "navy", "blue"},
    "Lavender": {"purple", "pink", "blue", "white"}, "Violet": {"purple", "blue"},
    "Blue": {"blue", "navy", "teal", "purple"}, "Navy": {"navy", "blue"},
    "Teal": {"teal", "blue", "green"}, "Turquoise": {"teal", "blue", "green"},
    "Green": {"green", "olive", "teal"}, "Olive": {"olive", "green", "grey", "tan"},
}


def family(rgb):
    """A rough colour family for a material's mean colour."""
    h, l, s = hls(rgb)
    deg = h * 360
    if l < 0.12 or (s < 0.18 and l < 0.3):
        return "black"
    if s < 0.16 or (s < 0.25 and l > 0.85):
        return "white" if l > 0.78 else "grey"
    if l > 0.86:
        return "cream"
    if deg < 12 or deg >= 345:
        return "red" if l >= 0.3 else "brown"
    if deg < 45:
        if l < 0.42:
            return "brown"
        return "orange" if s > 0.6 else "tan"
    if deg < 70:
        if l < 0.33:
            return "brown" if deg < 55 else "olive"
        return "blonde" if s > 0.35 else ("olive" if deg > 55 else "tan")
    if deg < 160:
        return "olive" if (s < 0.35 and deg < 100) else "green"
    if deg < 200:
        return "teal"
    if deg < 250:
        return "navy" if l < 0.32 else "blue"
    if deg < 290:
        return "purple"
    return "pink" if l > 0.45 else "purple"


def word_of(target, table):
    for k, v in table.items():
        if v == target:
            return k
    return None


def pack(c):
    return (int(c[0]) << 16) | (int(c[1]) << 8) | int(c[2])


def unpack(v):
    return (int(v) >> 16 & 255, int(v) >> 8 & 255, int(v) & 255)


def named_hat(name, hat_words):
    """The colour a file name gives its headwear ('BlueCap' -> blue, 'OliveTopHat' -> olive), or None."""
    import re
    for w in name.split("{")[0].split("-")[1:]:
        parts = re.findall(r"[A-Z][a-z]+", w)
        for i, p in enumerate(parts):
            if p in hat_words:
                for q in parts[:i][::-1]:
                    if q in HAT_NAMED:
                        return q
    return None


def colour_dist(a, b):
    """A perceptual-ish distance between two RGB colours (0 = same)."""
    d = np.array(a, float) - np.array(b, float)
    r = (a[0] + b[0]) / 2
    return float(np.sqrt((2 + r / 256) * d[0] ** 2 + 4 * d[1] ** 2 + (2 + (255 - r) / 256) * d[2] ** 2))


def is_neutral(c):
    h, l, sat = hls(c)
    return sat < 0.16 or l < 0.13


DARK_L = 0.26


def materials_of(colours, adj, counts):
    """Colours grouped into materials.

    Shades of one material interleave: every pixel of a shade sits against the next shade, so the
    shades touch a lot for their size. Two materials only meet along a line. So light shades are
    joined when they touch a lot (relative to the smaller one's pixel count) and have a similar hue,
    lightness and saturation. Dark shades are placed afterwards: a dark shade (or a group of dark
    shades that touch each other a lot) that mostly edges one material joins it; one that mostly
    touches itself is a material of its own (black hair, a black hat); one that edges several stays
    on its own, and segment.py settles it pixel by pixel as a shared outline."""
    info = {c: hls(c) for c in colours}
    dark = {c for c in colours if info[c][1] < DARK_L}
    parent = {c: c for c in colours}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    def norm(u, v):
        n = adj.get((u, v), 0) + adj.get((v, u), 0)
        return n / max(1, min(counts.get(u, 1), counts.get(v, 1)))
    hues = {c: ([info[c][0]] if not is_neutral(c) else []) for c in colours}
    pairs = sorted({(min(u, v), max(u, v)) for (u, v) in adj if u in parent and v in parent and u != v},
                   key=lambda uv: -norm(*uv))
    for u, v in pairs:
        if (u in dark) != (v in dark):
            continue
        if norm(u, v) < 0.3:
            continue
        (hu, lu, su), (hv, lv, sv) = info[u], info[v]
        nu, nv = is_neutral(u), is_neutral(v)
        if nu != nv:
            continue
        if u in dark:
            if abs(lu - lv) > 0.15 or (not nu and hue_dist(hu, hv) > 0.08):
                continue
        elif nu:
            if abs(lu - lv) > 0.3:
                continue
        elif hue_dist(hu, hv) > 0.06 or abs(lu - lv) > 0.45 or abs(su - sv) > 0.35:
            continue
        ru, rv = find(u), find(v)
        if ru != rv and all(hue_dist(x, y) < 0.09 for x in hues[ru] for y in hues[rv]):
            parent[ru] = rv
            hues[rv] = hues[rv] + hues[ru]
    groups = {}
    for c in colours:
        groups.setdefault(find(c), []).append(c)
    light_groups = [g for g in groups.values() if g[0] not in dark]
    dark_groups = [g for g in groups.values() if g[0] in dark]
    owner = {c: i for i, g in enumerate(light_groups) for c in g}
    out = [list(g) for g in light_groups]
    for g in dark_groups:
        gs = set(g)
        inner = sum(adj.get((u, v), 0) for u in g for v in g if u != v)
        ext = Counter()
        for (u, v), n in adj.items():
            if u in gs and v in owner:
                ext[owner[v]] += n
            elif v in gs and u in owner:
                ext[owner[u]] += n
        size = sum(counts.get(c, 0) for c in g)
        tot = sum(ext.values())
        if tot and ext.most_common(1)[0][1] >= 0.75 * tot and inner < 2.0 * tot:
            target = ext.most_common(1)[0][0]
            target_size = sum(counts.get(c, 0) for c in light_groups[target])
            if size < 1.5 * target_size:
                out[target] += g                    # the shading or outline of one material
                continue
        out.append(list(g))                         # its own material, or a shared outline
    return out


class Material:
    def __init__(self, colours):
        self.colours = colours                  # packed ints
        self.n = 0
        self.crown = self.nape = self.face = self.low = self.body = self.top = 0
        self.mean = (0, 0, 0)

    def __repr__(self):
        return "Material(%s n=%d crown=%d nape=%d face=%d low=%d top=%d body=%d)" % (
            "#%02x%02x%02x" % self.mean, self.n, self.crown, self.nape, self.face, self.low, self.top, self.body)


def describe(P, A, cols, body_counts, chin, frame_of):
    """Group the head colours into materials and measure each one."""
    from segment import YS, XS, N4, BG_P
    colset = set(cols)
    adj = {}
    for r in range(ROWS):
        for c in range(COLS):
            ay, ax = A[(r, c)]
            f = frame_of(P, r, c)
            keep = (YS <= ay + chin) & np.isin(f, np.array(cols, np.int64))
            rgba = np.zeros((FH, FW, 4), np.int64)
            rgba[..., 0], rgba[..., 1], rgba[..., 2] = f >> 16 & 255, f >> 8 & 255, f & 255
            rgba[..., 3] = keep * 255
            for k, v in adjacency(rgba).items():
                adj[k] = adj.get(k, 0) + v
    pix = Counter()
    for r in range(ROWS):
        for c in range(COLS):
            ay, ax = A[(r, c)]
            f = frame_of(P, r, c)
            keep = (YS <= ay + chin) & np.isin(f, np.array(cols, np.int64))
            for v, n in zip(*np.unique(f[keep], return_counts=True)):
                pix[unpack(int(v))] += int(n)
    groups = materials_of([unpack(c) for c in cols], adj, pix)
    mats = [Material([pack(c) for c in g]) for g in groups]
    owner = {c: m for m in mats for c in m.colours}
    # colours the front of the body uses about as much as the head does: clothes, not long hair
    clothes = {pack(c): True for c in pix if body_counts.get(pack(c), 0) / 4 >= 0.5 * pix[c] / 16}
    counts = Counter()
    light = np.array([pack(c) for c in SKIN_LIGHT], np.int64)
    for r in range(ROWS):
        for c in range(COLS):
            ay, ax = A[(r, c)]
            f = frame_of(P, r, c)
            op = f != BG_P
            hz = YS <= ay + chin
            skin = np.isin(f, light) & op & hz & (YS >= ay - 8)
            sk_n = np.zeros((FH, FW), bool)
            for dy, dx in N4:
                sk_n |= np.roll(np.roll(skin, dy, 0), dx, 1)
            for y, x in zip(*np.nonzero(op & np.isin(f, np.array(cols, np.int64)))):
                m = owner[int(f[y, x])]
                if y <= ay + chin:
                    m.n += 1
                    counts[(id(m), int(f[y, x]))] += 1
                    if r == UP:
                        if y <= ay - 9:
                            m.crown += 1
                        elif y >= ay - 1 and abs(x - ax) <= 6:
                            m.nape += 1
                    elif sk_n[y, x]:
                        m.face += 1
                    if y <= ay - 10 and r != UP:
                        m.top += 1
                elif r == UP and not clothes.get(int(f[y, x])):
                    m.low += 1
    for m in mats:
        w = sum(counts[(id(m), c)] for c in m.colours) or 1
        m.mean = tuple(int(round(sum(unpack(c)[i] * counts[(id(m), c)] for c in m.colours) / w)) for i in range(3))
        m.body = sum(body_counts.get(c, 0) for c in m.colours)
    # how much each material touches each other one
    touch = Counter()
    for (u, v), n in adj.items():
        mu, mv = owner.get(pack(u)), owner.get(pack(v))
        if mu is not None and mv is not None and mu is not mv:
            touch[(id(mu), id(mv))] += n
            touch[(id(mv), id(mu))] += n
    touch_c = Counter()
    for (u, v), n in adj.items():
        pu, pv = pack(u), pack(v)
        touch_c[(pu, pv)] += n
        touch_c[(pv, pu)] += n
    return mats, owner, touch, touch_c


def split(name, P, A, cols, body_counts, kind, hair_named, hat_words, chin, frame_of, forced=None):
    """{colour: 'hat' | 'hair' | 'amb'} for a sheet that wears headwear, and notes on how it was decided."""
    mats, owner, touch, touch_c = describe(P, A, cols, body_counts, chin, frame_of)
    if not mats:
        return {}, "no head colours"
    hat_word = named_hat(name, hat_words)
    hair_word = hair_named if isinstance(hair_named, str) else None
    total = sum(m.n for m in mats) or 1
    big = [m for m in mats if m.n >= 0.06 * total]
    role = {}
    why = []
    pinned = set()
    if forced and kind == "small" and forced.get("hat") and not forced.get("hair"):
        # a bow, band or flower given by its colours: exactly those colours, everything else is hair
        hat_c = {int(c.lstrip("#"), 16) for c in forced["hat"]}
        return ({c: ("hat" if c in hat_c else "hair") for m in mats for c in m.colours},
                "small headwear colours from overrides.json; the rest is hair")
    if forced:
        for key in ("hat", "hair", "geo"):
            for c in forced.get(key, []):
                role[int(c.lstrip("#"), 16)] = key
                pinned.add(int(c.lstrip("#"), 16))
        for m in mats:
            votes = Counter(role[c] for c in m.colours if c in role)
            if votes and len(votes) == 1:
                r = next(iter(votes))
                for c in m.colours:
                    role.setdefault(c, r)
                    pinned.add(c)
        if pinned:
            why.append("colours from overrides.json")

    def nearest(word, among):
        """The material a colour word names: one of the colour families the word allows, the nearest
        to the word's colour (the bigger one when two are about as near)."""
        if not among or word is None:
            return None
        ok = [m for m in among if family(m.mean) in NAME_FAMILIES.get(word, {word.lower()})]
        if not ok:
            return None
        target = HAT_NAMED.get(word) or HAIR_NAMED.get(word)
        order = sorted(ok, key=lambda m: colour_dist(m.mean, target))
        if len(order) > 1 and colour_dist(order[1].mean, target) < 1.2 * colour_dist(order[0].mean, target) \
                and order[1].n > 1.5 * order[0].n:
            return order[1]
        return order[0]

    def hairiness(m):
        """Above 0: it frames the face, shows at the nape or hangs below the chin. Below 0: it sits on the crown."""
        n = max(m.n, 1)
        back = max(m.crown + m.nape, 1)
        return (2.0 * m.face / n + (m.nape - m.crown) / back + (1.0 if m.low > 0.3 * n else 0.0)
                - (0.6 * m.top / n if kind != "cover" else 0.0))

    def unlike(m, other):
        """Whether two materials are clearly different stuff (not one material's light and dark ends)."""
        (h1, l1, s1), (h2, l2, s2) = hls(m.mean), hls(other.mean)
        if is_neutral(m.mean) and is_neutral(other.mean):
            return abs(l1 - l2) > 0.45 or (min(l1, l2) < 0.5 and abs(l1 - l2) > 0.3)
        if is_neutral(m.mean) != is_neutral(other.mean):
            return True
        return hue_dist(h1, h2) > 0.04 or abs(s1 - s2) > 0.3 or abs(l1 - l2) > 0.3

    def hair_score(m):
        n = max(m.n, 1)
        return (m.nape - m.crown) / (m.nape + m.crown + 1) + 3.0 * m.face / n + 2.0 * m.low / n

    def fits(word, m):
        return word is not None and family(m.mean) in NAME_FAMILIES.get(word, {word.lower()})

    def target_of(word):
        return HAT_NAMED.get(word) or HAIR_NAMED.get(word)
    hair_m = hat_m = None
    if hair_word and hat_word:
        pairs = [(colour_dist(h.mean, target_of(hair_word)) + colour_dist(t.mean, target_of(hat_word)), h, t)
                 for h in big for t in big if h is not t and fits(hair_word, h) and fits(hat_word, t)]
        if pairs:
            _, hair_m, hat_m = min(pairs, key=lambda x: x[0])
    if hair_m is None:
        hair_m = nearest(hair_word, big)
    if hat_m is None:
        hat_m = nearest(hat_word, [m for m in big if m is not hair_m])
    if hair_m is not None and hat_m is not None and kind != "small" and hair_score(hat_m) > hair_score(hair_m) + 0.3:
        hair_m, hat_m = hat_m, hair_m          # the names fit both ways round; where they sit does not
        why.append("swapped by position")
    if hair_m is not None:
        why.append("hair %s by name" % ("#%02x%02x%02x" % hair_m.mean))
    if hat_m is not None:
        why.append("hat %s by name" % ("#%02x%02x%02x" % hat_m.mean))
    if hat_word is not None and hair_m is not None and hat_m is None and nearest(hat_word, [hair_m]) is hair_m:
        # the hat is named in the same colour as the hair: one material, split per pixel by shape
        why.append("hat and hair are one material: split by shape")
        for c in hair_m.colours:
            role[c] = role[c] if c in pinned else "geo"
        hair_m = None
    if hat_m is not None and hair_m is None and kind != "cover":
        n = max(hat_m.n, 1)
        others = [m for m in mats if m is not hat_m and m.n >= 0.03 * total and hair_score(m) > 0.3]
        if hat_m.low > 0.1 * n and hat_m.nape >= 0.6 * hat_m.crown and not others:
            # the named hat's material also hangs below the chin at the back: hair and hat share it
            why.append("the hat's material is also the hair: split by shape")
            for c in hat_m.colours:
                role[c] = role[c] if c in pinned else "geo"
            hat_m = None
    if kind == "cover" and hair_word is None and hair_m is None:
        # a helmet or hood on a sheet that names no hair: hair shows only if some other material frames the face
        hood = hat_m or (max(big, key=lambda m: m.n) if big else None)
        fringe = [m for m in mats if hood is not None and m is not hood and m.n >= 0.03 * total
                  and m.face >= 0.03 * m.n and unlike(m, hood) and family(m.mean) not in ("cream",)]
        if fringe:
            hat_m = hood
            hair_m = max(fringe, key=lambda m: m.n)
            why.append("hair %s shows under the hood" % ("#%02x%02x%02x" % hair_m.mean))
        elif not any(hair_score(m) > 0.4 for m in big if m is not hat_m):
            why.append("covering headwear, no hair named or seen: all headwear")
            for m in mats:
                for c in m.colours:
                    role.setdefault(c, "hat")
            return role, "; ".join(why)
    rest = [m for m in big if m is not hair_m and m is not hat_m and not any(role.get(c) == "geo" for c in m.colours)]
    if hair_m is None and hat_m is None:
        # nothing in the name: the most face-framing material is the hair, the most crown-bound the hat
        if len(big) >= 2:
            order = sorted(big, key=hairiness)
            hat_m, hair_m = order[0], order[-1]
            if hairiness(hair_m) - hairiness(hat_m) < 0.4:
                why.append("hat and hair not told apart by position")
                hair_m = None if kind != "small" else hair_m
            else:
                why.append("by position")
        elif big:
            if kind == "small":
                hair_m = big[0]                 # the piece is too small to be a material of its own
                why.append("one material: the hair")
            elif hat_word is None or not fits(hat_word, big[0]):
                small_hair = [m for m in mats if m is not big[0] and m.n >= 0.02 * total and hair_score(m) > 0.3]
                if small_hair:
                    hat_m, hair_m = big[0], max(small_hair, key=lambda m: (hair_score(m), m.n))
                    why.append("one big material: the hat; hair %s frames the face" % ("#%02x%02x%02x" % hair_m.mean))
                else:
                    hair_m = big[0]
                    why.append("one material, not the hat's colour: all hair")
            else:
                small_hair = [m for m in mats if m is not big[0] and m.n >= 0.02 * total and hair_score(m) > 0.3]
                if small_hair:
                    hat_m, hair_m = big[0], max(small_hair, key=lambda m: (hair_score(m), m.n))
                    why.append("one big material: the hat; hair %s frames the face" % ("#%02x%02x%02x" % hair_m.mean))
                else:
                    for c in big[0].colours:
                        role[c] = role[c] if c in pinned else "geo"
                    why.append("one material: split by shape")
        rest = [m for m in big if m is not hair_m and m is not hat_m
                and not any(role.get(c) == "geo" for c in m.colours)]
    if hair_m is None and hat_m is not None:
        # the hat is known: of the other big materials, the one that most frames the face, shows at the
        # nape or hangs below the chin is the hair
        cands = [m for m in mats if m is not hat_m and m.n >= 0.03 * total and unlike(m, hat_m)
                 and (m.face >= 0.02 * m.n or m.nape >= 0.5 * m.crown or m.low >= 0.05 * m.n)
                 and not (m.crown > 3 * max(m.nape, 1) and m.face < 0.02 * m.n)
                 and family(m.mean) not in ("cream",)]
        if cands:
            hair_m = max(cands, key=lambda m: m.n)
            rest = [m for m in big if m is not hair_m and m is not hat_m]
            why.append("hair %s frames the face" % ("#%02x%02x%02x" % hair_m.mean))
    if hat_m is None and hair_m is not None:
        # the hair is known: the biggest other material that sits on the crown is the hat
        crowning = [m for m in rest if m.crown > m.nape or m.top > 0.25 * m.n]
        if crowning:
            hat_m = max(crowning, key=lambda m: m.n)
            rest = [m for m in rest if m is not hat_m]
            why.append("hat %s on the crown" % ("#%02x%02x%02x" % hat_m.mean))
    for m in rest:
        # another big material: decided by position, then by which of hat and hair it sits against
        h = hairiness(m)
        if hair_m is None:
            role_m = "hair" if h > 0.5 else "hat"
        elif hat_m is None:
            role_m = "hat" if h < -0.2 else "hair"
        else:
            t_hat, t_hair = touch[(id(m), id(hat_m))], touch[(id(m), id(hair_m))]
            if h > 0.6:
                role_m = "hair"
            elif h < -0.4:
                role_m = "hat"
            else:
                role_m = "hat" if t_hat >= t_hair else "hair"
        for c in m.colours:
            role.setdefault(c, role_m)
    for m, r in ((hair_m, "hair"), (hat_m, "hat")):
        if m is not None:
            for c in m.colours:
                role.setdefault(c, r)
    for m in mats:
        if m in big:
            continue
        # a small material: a hat band, a feather, a ribbon, a clip - it goes with what it touches most
        t_hat = sum(touch[(id(m), id(o))] for o in mats if any(role.get(c) == "hat" for c in o.colours))
        t_hair = sum(touch[(id(m), id(o))] for o in mats if any(role.get(c) == "hair" for c in o.colours))
        r = "hat" if t_hat > t_hair else "hair" if t_hair > t_hat else ("hat" if hairiness(m) < 0 else "hair")
        for c in m.colours:
            role.setdefault(c, r)
    # a dark shade that edges both the hat and the hair is a shared outline: settled per pixel
    dark_mat = {c for m in mats if hls(m.mean)[1] < 0.25 for c in m.colours}
    for c, r in list(role.items()):
        if r not in ("hat", "hair") or hls(unpack(c))[1] >= 0.22 or c in dark_mat or c in pinned:
            continue
        t = {"hat": 0, "hair": 0}
        for (u, v), n in touch_c.items():
            if u == c and v in role and role[v] in t:
                t[role[v]] += n
        other = "hair" if r == "hat" else "hat"
        if t["hat"] + t["hair"] and t[other] >= 0.25 * (t["hat"] + t["hair"]):
            role[c] = "amb"
    return role, "; ".join(why)
