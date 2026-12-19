"""Pixel classification for extract.py: which part every pixel of a sheet belongs to.

The decisions, in order:

1.  Skin. Skin connected to the face is the head; any other skin (hands, bare
    shoulders that rise above the chin line) is body. Seen from behind, skin beside
    the neck below the eyes is the top of a shoulder.
2.  Hat or hair, by position. Seen from behind, a hat sits on the crown and hair
    shows at the nape, so every head colour is scored by where it appears in the
    back view. Colours that appear in both places (a shared dark shade), or only in
    the front view, are settled pixel by pixel from what they touch. File names only
    say whether there is headwear at all and what kind (a hood covers, a tiara does not).
3.  Face. Non-skin pixels on the eye and mouth rows with skin on both sides, then
    anything in the face band in the same colours (the eye at the edge of a profile)
    and what touches it (glasses frames).
4.  Below the chin. Hair and hat colours are followed down from the head. A colour
    the clothes also use is not followed across dark outline pixels or into the
    middle of the torso, and the result is checked for leaks.
5.  Clean-up. Specks of one class inside another join what surrounds them; clothing
    pixels stranded above the chin join the hair or hat they touch.
"""
import re
from collections import Counter, deque

import numpy as np

from modcommon import (BG, C_BODY, C_FACE, C_HAIR, C_HAT, C_HEAD, COLS, DOWN, FH, FW, LEFT, OUTLINE, RIGHT, ROWS,
                       SKIN, UP, adjacency, hls, ramps)

CHIN = 4                    # rows below the eye line that still belong to the head
FACE_UP, FACE_DOWN = 3, 2   # face feature rows around the eye line
NECK_HALF = 3               # seen from behind, how far either side of the anchor the neck reaches
SMALL_MIN = 8               # the fewest pixels of a small headpiece (band, tiara, bow) worth a part of its own

# headwear words in file names, by how the piece sits
COVER_WORDS = {"Hood", "Helmet", "Helm", "Veil", "Headscarf", "Cowl", "Wimple", "Turban", "Kabuto", "Shawl", "Mitre",
               "Bride"}                     # a bride wears a veil
SMALL_WORDS = {"Tiara", "Crown", "Headband", "Goggles", "Hairband", "Circlet", "Visor", "Bandana"}
TOP_WORDS = {"Hat", "Cap", "Beret", "Fez", "Fedora", "Bowler", "Tricorn", "Bonnet", "Headdress"}
HAT_WORDS = COVER_WORDS | SMALL_WORDS | TOP_WORDS
HAIR_WORDS = ("Hair", "Pigtails", "Ponytail", "Curls", "Buns", "Updo", "Braid", "Braids", "Ringlets")
NAMED = {
    "Black": (40, 38, 50), "Brown": (125, 82, 52), "Blonde": (236, 204, 120), "Golden": (230, 180, 60),
    "White": (236, 236, 236), "Silver": (196, 198, 210), "Grey": (150, 150, 156), "Gray": (150, 150, 156),
    "Red": (196, 52, 44), "Orange": (232, 132, 52), "Pink": (240, 140, 180), "Purple": (130, 80, 170),
    "Blue": (60, 92, 200), "Green": (70, 150, 70), "Teal": (50, 150, 150), "Lavender": (190, 160, 220),
    "Auburn": (150, 60, 40), "Ginger": (210, 100, 40), "Dark": (50, 45, 50), "Beige": (220, 200, 160),
}


def pack(a):
    a = a.astype(np.int64)
    return a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2]


def unpack(v):
    return (int(v) >> 16 & 255, int(v) >> 8 & 255, int(v) & 255)


BG_P = pack(np.array(BG))
OUT_P = pack(np.array(OUTLINE))
OUT2_P = pack(np.array((92, 71, 102)))     # the paler purple-grey second outline (extract.OUTLINE2)
SKIN_P = np.array([pack(np.array(c)) for c in SKIN])
DARK_SKIN = {int(v) for v in SKIN_P[3:].tolist()}
EYE_WHITE = int(pack(np.array((255, 255, 243))))
YS, XS = np.mgrid[0:FH, 0:FW]
N8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def pframe(P, r, c):
    return P[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW]


def name_words(name):
    return name.split("{")[0].split("-")[1:]


def flat_words(name):
    out = set()
    for w in name_words(name):
        out |= set(re.findall(r"[A-Z][a-z]+", w))
    return out


def named_hair_word(name):
    """The hair colour word a file name gives ('BrownHair' -> 'Brown'), or None."""
    for w in name_words(name):
        for hw in HAIR_WORDS:
            if w.endswith(hw):
                for p in re.findall(r"[A-Z][a-z]+", w[: -len(hw)])[::-1]:
                    if p in NAMED:
                        return p
    return None


def named_hair(name):
    """The hair colour a file name gives ('BrownHair' -> brown), or None."""
    w = named_hair_word(name)
    return NAMED[w] if w else None


def neutral_dark(p):
    h, l, sat = hls(unpack(p))
    return l < 0.2 or (sat < 0.14 and l < 0.3)


def count(values):
    u, n = np.unique(values, return_counts=True)
    return Counter(dict(zip(u.tolist(), n.tolist())))


_DARK = {}


def is_dark(p):
    p = int(p)
    if p not in _DARK:
        _DARK[p] = hls(unpack(p))[1] < 0.27
    return _DARK[p]


_OUTL = {}


def is_outline(p):
    """Dark, or a dull dark-mid shade such as the purple-grey outline many sheets draw their clothes in."""
    p = int(p)
    if p not in _OUTL:
        h, l, sat = hls(unpack(p))
        _OUTL[p] = l < 0.27 or (l < 0.36 and sat < 0.3)
    return _OUTL[p]


def components(mask, conn=N8):
    """Connected components of a boolean mask, as lists of (y, x)."""
    seen = np.zeros(mask.shape, bool)
    out = []
    H, W = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        q, comp = deque([(y, x)]), []
        seen[y, x] = True
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy, dx in conn:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        out.append(comp)
    return out


# --------------------------------------------------------------------------
# colour statistics and roles
# --------------------------------------------------------------------------

def colour_stats(P, A):
    """Where each colour appears: crown and nape of the back view, anywhere on the head, the torso core."""
    crown, nape, head, core, body = Counter(), Counter(), Counter(), Counter(), Counter()
    for c in range(COLS):
        ay, ax = A[(UP, c)]
        f = pframe(P, UP, c)
        op = f != BG_P
        crown += count(f[(YS <= ay - 9) & op])
        nape += count(f[(YS >= ay - 1) & (YS <= ay + CHIN) & (np.abs(XS - ax) <= 6) & op])
        head += count(f[(YS <= ay - 1) & op])
        for r in (DOWN, LEFT, RIGHT):
            ay, ax = A[(r, c)]
            f = pframe(P, r, c)
            x0, x1 = face_window(r, ax)
            beside = (YS <= ay + 1) & ((XS < x0 - 1) | (XS > x1 + 1))
            head += count(f[((YS <= ay - FACE_UP - 1) | beside) & (f != BG_P)])
        ay, ax = A[(DOWN, c)]
        f = pframe(P, DOWN, c)
        op = f != BG_P
        core += count(f[(np.abs(XS - ax) <= 3) & (YS >= ay + 9) & (YS <= ay + 26) & op])
        body += count(f[(YS > ay + CHIN) & op])
    # brown hair is sometimes drawn in the two darkest skin shades: they stay in the count when they
    # cover the back of the head (a face only shows a few pixels of them there, as ears and neck)
    keep = {int(k) for k in SKIN_P[3:].tolist() if crown.get(int(k), 0) + nape.get(int(k), 0) >= 40}

    def lone(k, light):
        # pixels of shade k above the face in the front and side views, nowhere near lighter skin (a face
        # shades its edges and the ears with the darker skin shades, always against the lighter ones)
        n = 0
        for r in (DOWN, LEFT, RIGHT):
            for c in range(COLS):
                ay, ax = A[(r, c)]
                f = pframe(P, r, c)
                n += int(((f == k) & (YS <= ay - 5) & (neighbours(np.isin(f, light)) == 0)).sum())
        return n
    # ...or when, seen from the front and the sides, they lie all over the hair above the face (a back view
    # drawn without them)
    keep |= {int(k) for k in SKIN_P[3:].tolist() if lone(int(k), np.array(SKIN_P[:3], np.int64)) >= 4 * 3 * COLS}
    # ...and a few sheets light such hair with the middle skin shade too
    mid = int(SKIN_P[2])
    MID_HAIR[0] = bool(keep) and lone(mid, np.array(SKIN_P[:2], np.int64)) >= 4 * 3 * COLS
    if MID_HAIR[0]:
        keep.add(mid)
    for k in list(SKIN_P.tolist()) + [int(OUT_P), int(BG_P)]:
        if k in keep:
            continue
        for t in (crown, nape, head):
            t.pop(k, None)
    return crown, nape, head, core, body


def headwear_kind(name):
    """(has headwear word, kind) where kind is 'cover', 'top' or 'small'."""
    words = flat_words(name)
    if words & TOP_WORDS:
        return True, "top"
    if words & COVER_WORDS:
        return True, "cover"
    if words & SMALL_WORDS:
        return True, "small"
    return False, None


def head_ramps(P, A, HC):
    """The head colours grouped into ramps by how they touch above the chin."""
    adj = {}
    hc = np.array(list(HC), np.int64)
    for r in range(ROWS):
        for c in range(COLS):
            ay, ax = A[(r, c)]
            f = pframe(P, r, c)
            keep = (YS <= ay + CHIN) & np.isin(f, hc)
            rgba = np.zeros((FH, FW, 4), np.int64)
            rgba[..., 0], rgba[..., 1], rgba[..., 2] = f >> 16 & 255, f >> 8 & 255, f & 255
            rgba[..., 3] = keep * 255
            for k, v in adjacency(rgba).items():
                adj[k] = adj.get(k, 0) + v
    groups = ramps([unpack(c) for c in HC], adj)
    return [[int(pack(np.array(c))) for c in g] for g in groups]


WHY = [None]               # how the last sheet's hat and hair were told apart (for the report)


def colour_roles(name, stats, P=None, A=None, forced=None):
    """{colour: 'hair' | 'hat' | 'amb'} for every head colour, plus the headwear kind (None: no headwear)."""
    crown, nape, head, core, body = stats
    words = flat_words(name)
    not_head = {int(c.lstrip("#"), 16) for c in (forced or {}).get("body", [])}
    HC = [c for c, n in head.items() if n >= 4 and c not in not_head]
    has_hat, kind = headwear_kind(name)
    if forced and forced.get("kind") in ("top", "cover", "small"):
        has_hat, kind = True, forced["kind"]
    has_hair_word = any(w.endswith(hw) for w in name_words(name) for hw in HAIR_WORDS)
    named = named_hair(name)
    tot = sum(head[c] for c in HC) or 1

    def shared(c):          # also a clothing colour: as common on the body (per frame) as on the head
        return body.get(c, 0) / 4 >= 0.5 * head[c] / 16

    crown_only = [c for c in HC if crown[c] >= 4 and nape[c] <= 0.2 * crown[c]]
    nape_only = [c for c in HC if nape[c] >= 4 and crown[c] <= 0.2 * nape[c]]
    if not has_hat:
        if not has_hair_word and not words & {"Bald", "Beard", "Moustache"}:
            # nothing said about the head: a helmet or shawl if it is made of the clothes' colours
            sh = sum(head[c] for c in HC if shared(c))
            if sh >= 0.6 * tot:
                has_hat, kind = True, "cover"
    if (not has_hat or (kind == "small" and not (forced and forced.get("kind")))) and crown_only and nape_only:
        # an unnamed cap: a crown-only material in the clothes' colours, with hair under it (not where
        # overrides.json says what the headwear is)
        cap = sum(head[c] for c in crown_only if shared(c))
        # ...and a different material from the hair: grey hair over a grey coat has light shades only on
        # the crown too, but they are the same ramp as the shades at the nape
        one_ramp = any(set(g) & set(crown_only) and set(g) & set(nape_only) for g in head_ramps(P, A, HC))
        if cap >= 0.15 * tot and cap >= 0.6 * sum(head[c] for c in crown_only) and not one_ramp:
            has_hat, kind = True, "top"
    if not has_hat:
        WHY[0] = None
        # a colour the clothes use far more than the head (a high collar, a cape at the nape) is not hair,
        # unless it is the hair colour the name gives
        import hatsplit
        word = named_hair_word(name)
        main = max(HC, key=lambda c: (crown[c], head[c])) if HC else None
        hair_ramp = set()
        if main is not None and P is not None:
            hair_ramp = next((set(g) for g in head_ramps(P, A, HC) if main in g), {main})
        keep = []
        for c in HC:
            per_body, per_head = body.get(c, 0) / 4, head[c] / 16
            is_named = word is not None and hatsplit.family(unpack(c)) in hatsplit.NAME_FAMILIES.get(word, ())
            dark = hatsplit.hls(unpack(c))[1] < 0.36         # outlines and the deepest shade: shared by everything
            if (not dark and c not in hair_ramp and not is_named
                    and per_body >= 1.5 * max(per_head, 0.5) and per_body >= 8):
                continue
            keep.append(c)
        return {c: "hair" for c in keep}, None
    import hatsplit
    hatsplit.HAIR_NAMED.update(NAMED)
    roles, why = hatsplit.split(name, P, A, HC, body, kind, named_hair_word(name), HAT_WORDS, CHIN, pframe,
                                forced=forced)
    for c in HC:
        roles.setdefault(c, "amb")
    WHY[0] = why
    return roles, kind


# --------------------------------------------------------------------------
# one frame
# --------------------------------------------------------------------------

def face_window(r, ax):
    if r == DOWN:
        return ax - 5, ax + 5
    if r == LEFT:
        return ax - 2, ax + 6
    return ax - 6, ax + 2


def face_core(r, ax):
    """The columns the eyes and mouth are drawn in. Hair-coloured pixels boxed in by skin outside these are
    strands of hair against the cheek or ear, not the face."""
    if r == DOWN:
        return ax - 5, ax + 5
    return ax - 3, ax + 3


def classify_frame(f, r, ay, ax, roles, kind, shared_cols, face_cols=None, use_shared=True):
    """A class id for every pixel of one frame (packed colours f)."""
    op = f != BG_P
    skin = np.isin(f, SKIN_P) & op
    hairy = np.array([c for c in roles if c in DARK_SKIN or (MID_HAIR[0] and c == SKIN_P[2])], np.int64)
    if len(hairy):
        # dark skin shades this sheet also uses for hair: skin only where they sit against lighter skin
        light = np.isin(f, SKIN_P[:3]) & op
        near = light | (neighbours(light) > 0)
        if MID_HAIR[0] and r != UP:
            # the hair takes the middle shade as well: on the head only the two lightest shades vouch for skin.
            # Around the face its shading runs a step further (the jaw's dark rim lies beyond the middle shade),
            # but not into the hair above it; below the chin (arms, legs) nothing changes
            light2 = np.isin(f, SKIN_P[:2]) & op
            near2 = light2 | (neighbours(light2) > 0)
            x0, x1 = face_window(r, ax)
            fb = (YS >= ay - FACE_UP) & (YS <= ay + CHIN) & (XS >= x0 - 1) & (XS <= x1 + 1)
            near2 |= fb & (neighbours(np.isin(f, hairy) & near2 & op) > 0)
            near = np.where(YS <= ay + CHIN, near2, near)
        skin = skin & ~(np.isin(f, hairy) & ~near)
    hz = (YS <= ay + CHIN)
    if r != UP and SHINE_COLS[0]:
        # many sheets light the forehead (or the nose) with a shine paler than the skin ramp, often the same
        # near-white as the eye whites: a patch of it reaching up the forehead, enough of it against skin, is skin
        for c, share in SHINE_COLS[0].items():
            sh = (f == c) & op & (YS <= ay + 1) & (np.abs(XS - ax) <= 8)
            for comp in components(sh, conn=N4):
                top = min(y for y, x in comp)
                nose = r == DOWN and all(abs(x - ax) <= 1 for y, x in comp) and top <= ay - 1
                ring = [(y + dy, x + dx) for y, x in comp for dy, dx in N4
                        if 0 <= y + dy < FH and 0 <= x + dx < FW and not sh[y + dy, x + dx]]
                if top <= ay - 3:
                    need = share if len(comp) >= 3 else 0.5          # a lone glint: half skin
                elif nose:
                    need = min(share, 0.2)
                else:
                    need = 0.75     # a glint on the cheek: skin nearly all round (an eye white touches the eye)
                if ring and sum(bool(skin[p]) for p in ring) >= need * len(ring):
                    for y, x in comp:
                        skin[y, x] = True
    cls = np.zeros((FH, FW), np.int64)
    # 1. skin: the head is the skin joined to the face
    head_skin = skin & hz
    if r == UP:
        # seen from behind the hair hides the face, so the head is the skin around the anchor; but from two rows
        # below the eyes, skin beside the neck is the top of a bare shoulder, and on another body it floats
        ok = head_skin & (np.abs(XS - ax) <= 10) & ~((YS >= ay + 2) & (np.abs(XS - ax) >= NECK_HALF + 1))
    else:
        x0, x1 = face_window(r, ax)
        seed = head_skin & (YS >= ay - 4) & (YS <= ay + 3) & (XS >= x0) & (XS <= x1)
        ok = np.zeros_like(skin)
        for comp in components(head_skin):
            if any(seed[y, x] for y, x in comp):
                for y, x in comp:
                    ok[y, x] = True
    # ears: skin beside the face that the hair cuts off from it
    if r == DOWN:
        ok |= head_skin & (np.abs(XS - ax) <= 11) & (YS >= ay - 5) & (YS <= ay + 2)
    elif r == LEFT:
        ok |= head_skin & (XS >= ax - 3) & (XS <= ax + 12) & (YS >= ay - 5) & (YS <= ay + 2)
    elif r == RIGHT:
        ok |= head_skin & (XS >= ax - 12) & (XS <= ax + 3) & (YS >= ay - 5) & (YS <= ay + 2)
    cls[ok] = C_HEAD
    cls[skin & ~ok] = C_BODY
    # 2. head colours by role
    hair_c = np.array([c for c, v in roles.items() if v == "hair"], np.int64)
    hat_c = np.array([c for c, v in roles.items() if v == "hat"], np.int64)
    amb_c = np.array([c for c, v in roles.items() if v == "amb"], np.int64)
    geo_c = np.array([c for c, v in roles.items() if v == "geo"], np.int64)
    m = hz & op & ~skin
    is_hair, is_hat, is_amb = np.isin(f, hair_c), np.isin(f, hat_c), np.isin(f, amb_c)
    cls[m & is_hair] = C_HAIR
    cls[m & is_hat] = C_HAT
    if len(geo_c):
        split_by_shape(cls, f, m, np.isin(f, geo_c), skin, r, ay, ax)
        is_hair, is_hat = is_hair | (cls == C_HAIR), is_hat | (cls == C_HAT)
    # the skin's own outline (the jaw, the cheeks) belongs to the head
    near_head = neighbours4(cls == C_HEAD) > 0
    cls[m & (f == OUT_P) & near_head & (YS >= ay - 1)] = C_HEAD
    # a collar or cape that rises past the chin line is still the body: clothes carry on up from below
    # through colours the head does not use
    plain = m & (cls == 0) & ~is_amb
    q = deque((y, x) for y, x in zip(*np.nonzero(plain & (YS == ay + CHIN)))
              if op[min(FH - 1, y + 1), x] and not skin[min(FH - 1, y + 1), x])
    seen_q = set(q)
    while q:
        y, x = q.popleft()
        cls[y, x] = C_BODY
        for dy, dx in N4:
            ny, nx = y + dy, x + dx
            if 0 <= ny < FH and 0 <= nx < FW and plain[ny, nx] and (ny, nx) not in seen_q and ny >= ay:
                seen_q.add((ny, nx))
                q.append((ny, nx))
    # 3. face features
    band = (YS >= ay - FACE_UP - 1) & (YS <= ay + FACE_DOWN + 1)
    # a headband, circlet or tiara crossing the forehead under the fringe shows between the strands, against the
    # skin, in the hat's own shades: above the eyes it stays the hat (a brow or lash drawn in its dark shade does not)
    light_hat = np.array([c for c in hat_c if not is_dark(c)], np.int64) if kind == "small" else hat_c[:0]
    circlet = np.isin(f, light_hat) & (YS <= ay - 3)
    if r != UP:
        cx0, cx1 = face_core(r, ax)
        for y in range(max(0, ay - FACE_UP), min(FH, ay + FACE_DOWN + 1)):
            row = skin[y]
            for x in range(FW):
                if not op[y, x] or row[x]:
                    continue
                if not (row[max(0, x - 6):x].any() and row[x + 1:x + 7].any()):
                    continue
                if is_hair[y, x] or is_hat[y, x] or f[y, x] == OUT_P:
                    # beside the eyes and mouth, hair colours and outlines are a strand against the cheek
                    if not (cx0 <= x <= cx1):
                        continue
                if circlet[y, x]:
                    continue
                if (is_hair[y, x] or is_hat[y, x]) and f[y, x] != OUT_P:
                    # a strand of hair over the face stays hair unless skin boxes it in
                    if not (x and row[x - 1]) or not (x + 1 < FW and row[x + 1]):
                        continue
                    # ...and the tip of a strand hanging onto the forehead stays with the strand above it
                    if y <= ay - 2 and y and (is_hair[y - 1, x] or is_hat[y - 1, x]) and not skin[y - 1, x]:
                        continue
                cls[y, x] = C_FACE
        if face_cols is not None and len(face_cols):
            x0, x1 = face_window(r, ax)
            near = band & (XS >= x0 - 4) & (XS <= x1 + 4) & m & (cls != C_FACE)
            cls[near & np.isin(f, face_cols) & ~is_hair & ~is_hat] = C_FACE
            # ...but a bobble or tie on a lock beside the cheek, below the eyes, holds the hair: it is hair, or the
            # lock under it comes loose from the rest. Hair has to wrap it (three sides or more), or the jaw line
            # where the cheek meets a lock goes with it
            tie = near & np.isin(f, face_cols) & ~skin & (YS >= ay + 2) & ((XS < cx0) | (XS > cx1)) & (cls == C_FACE)
            for comp in components(tie):
                if sum(1 for y, x in comp for dy, dx in N4
                       if 0 <= y + dy < FH and 0 <= x + dx < FW and is_hair[y + dy, x + dx]) >= 3:
                    for y, x in comp:
                        cls[y, x] = C_HAIR
            # glasses frames and the like: unclaimed pixels in the band that touch the face features
            for _ in range(3):
                grow = []
                for y, x in zip(*np.nonzero(band & m & (cls == 0) & ~is_amb)):
                    if any(0 <= y + dy < FH and 0 <= x + dx < FW and cls[y + dy, x + dx] == C_FACE for dy, dx in N4):
                        grow.append((y, x))
                for y, x in grow:
                    cls[y, x] = C_FACE
                if not grow:
                    break
    if r != UP:
        x0, x1 = face_window(r, ax)
        # the white of the eye is never hair, even when the hair's shine uses the same white
        # ...nor is any near-white the hair only uses a little of (a lens, a glint): in the eye box it is the face
        whites = np.array([EYE_WHITE] + list(EYE_COLS), np.int64)
        cx0, cx1 = face_core(r, ax)
        eye = (YS >= ay - 2) & (YS <= ay + 1) & (XS >= cx0) & (XS <= cx1) & np.isin(f, whites) & op
        cls[eye & (cls != C_HEAD)] = C_FACE
        # an iris drawn in the outline colour, hair over the cheek beside the eye: skin boxes it in on one side
        # only, but the eye's own pale pixels lie on the other, past the iris. It is the eye's, as it is when skin
        # shows on both sides (outline pixels the face already holds are passed over, up to three)
        iris = []
        for y, x in zip(*np.nonzero((YS >= ay - 2) & (YS <= ay + 1) & (XS >= cx0) & (XS <= cx1) & (f == OUT_P)
                                    & (cls == C_HEAD))):
            sl, sr = skin[y, max(0, x - 6):x].any(), skin[y, x + 1:x + 7].any()
            if sl == sr:
                continue
            step = 1 if sl else -1
            nx = x + step
            while 0 <= nx < FW and abs(nx - x) <= 3 and f[y, nx] == OUT_P:
                nx += step
            if 0 <= nx < FW and abs(nx - x) <= 3 and cls[y, nx] == C_FACE and not skin[y, nx]:
                iris.append((y, x))
        for y, x in iris:
            cls[y, x] = C_FACE
        box = (YS >= ay - FACE_UP - 1) & (YS <= ay + FACE_DOWN) & (XS >= cx0) & (XS <= cx1)
        for k in (C_HAIR, C_HAT):
            for comp in components(cls == k):
                if len(comp) <= 14 and all(box[y, x] for y, x in comp) and not any(circlet[y, x] for y, x in comp):
                    touches = sum(1 for y, x in comp for dy, dx in N4
                                  if 0 <= y + dy < FH and 0 <= x + dx < FW and cls[y + dy, x + dx] in (C_HEAD, C_FACE))
                    if touches >= len(comp):
                        for y, x in comp:
                            cls[y, x] = C_FACE
    # 4. what is left in the head zone takes the class around it
    pend = [(y, x) for y, x in zip(*np.nonzero(m & (cls == 0)))]
    order = (C_FACE, C_HEAD, C_HAIR, C_HAT, C_BODY)
    below_body = ~hz & op                      # everything below the chin votes as body for now
    for _ in range(6):
        nxt, sets = [], []
        for y, x in pend:
            votes = Counter()
            amb = is_amb[y, x]
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < FH and 0 <= nx < FW):
                    continue
                k = cls[ny, nx] or (C_BODY if below_body[ny, nx] else 0)
                if not k:
                    continue
                if amb and k not in (C_HAIR, C_HAT):
                    continue                    # a head colour is hair or hat, whatever else it touches
                if k == C_FACE and not band[y, x]:
                    k = C_HEAD
                if k == C_HEAD and f[y, x] != OUT_P and not is_dark(f[y, x]) and not band[y, x]:
                    continue                    # only outlines join the skin outside the face band
                votes[k] += 1
            if not votes:
                nxt.append((y, x))
                continue
            best = max(votes.values())
            sets.append((y, x, next(k for k in order if votes.get(k) == best)))
        for y, x, k in sets:
            cls[y, x] = k
        pend = nxt
        if not sets:
            break
    # where a hat and the hair share shades the colours alone leave speckle: each pixel joins the local majority
    # (not for a band or bow given by its own colours: it is thin, and the hair around it would swallow it)
    if len(hat_c) and len(hair_c) and not EXACT_SMALL[0]:
        for _ in range(3):
            flips = []
            hh = (cls == C_HAIR) | (cls == C_HAT)
            for y, x in zip(*np.nonzero(hh & hz)):
                n_hair = n_hat = 0
                for dy, dx in N8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < FH and 0 <= nx < FW:
                        n_hair += cls[ny, nx] == C_HAIR
                        n_hat += cls[ny, nx] == C_HAT
                other = n_hat if cls[y, x] == C_HAIR else n_hair
                same = n_hair if cls[y, x] == C_HAIR else n_hat
                if other >= 5 and other >= 2 * max(same, 1) + 1:
                    flips.append((y, x, C_HAT if cls[y, x] == C_HAIR else C_HAIR))
            for y, x, k in flips:
                cls[y, x] = k
            if not flips:
                break
    default = C_HAT if kind == "cover" else C_HAIR if len(hair_c) or kind is None or kind == "small" else C_HAT
    for y, x in pend:
        cls[y, x] = default if is_amb[y, x] or not op[min(FH - 1, ay + CHIN + 1), x] else C_BODY
    # 5. below the chin: clothes, except hair and hat followed down from the head
    low = ~hz & op & ~skin
    cls[low] = C_BODY
    hair_set = set(hair_c.tolist()) | set(geo_c.tolist())   # unsure shades (amb) are not followed below the chin
    hat_set = set(hat_c.tolist())
    if r == DOWN:
        core = (np.abs(XS - ax) <= 3) & (YS >= ay + 9)
    elif r in (LEFT, RIGHT):
        # the middle of the body seen from the side: around the legs' column
        legs = op & (YS >= ay + 16)
        bx = int(np.median(XS[legs])) if legs.any() else ax
        core = (np.abs(XS - bx) <= 2) & (YS >= ay + 9)
    else:
        core = np.zeros_like(op)
    # head-coloured pieces at the chin that do not reach the hair or hat above them are collars
    own_hair = hair_set - shared_cols - FRONT_CLOTH[0]
    for k in (C_HAIR, C_HAT):
        for comp in components((cls == k) & hz):
            top = min(y for y, x in comp)
            if top >= ay + 1 and any(y == ay + CHIN and low[min(FH - 1, y + 1), x] for y, x in comp):
                if (k == C_HAIR and top <= ay + 2
                        and (r in (LEFT, RIGHT) or (r == DOWN and all(abs(x - ax) <= 4 for y, x in comp)))
                        and sum(int(f[y, x]) in own_hair for y, x in comp) >= 0.6 * len(comp)
                        and any(0 <= y + dy < FH and 0 <= x + dx < FW and (cls[y + dy, x + dx] in (C_HEAD, C_FACE) or skin[y + dy, x + dx])
                                for y, x in comp for dy, dx in N4)):
                    continue            # a beard: seen from the side it grows from the cheek, apart from the hair; from
                                        # the front, a goatee under the mouth
                if k == C_HAIR and (kind in ("top", "small") or (kind == "cover" and r != DOWN)) and any(
                        0 <= y + dy < FH and 0 <= x + dx < FW and y + dy <= top and cls[y + dy, x + dx] == C_HAT
                        for y, x in comp for dy, dx in N8):
                    continue            # hair hanging below a hat's brim or a hood, seen from behind
                for y, x in comp:
                    cls[y, x] = C_BODY
    deepest = {C_HAIR: FH, C_HAT: FH}
    if kind == "small" and r != DOWN:
        # a bow or clasp at the nape hangs a little below the chin line, seen from behind and the side
        hat_set = set(hat_c.tolist())
        deepest[C_HAT] = ay + CHIN + 4
    elif kind != "cover":
        hat_set = set()                         # a hat or a tiara stops at the chin; a hood or veil hangs below it
    else:
        hat_set = set(hat_c.tolist()) - shared_cols
    for k, cols in ((C_HAIR, hair_set), (C_HAT, hat_set)):
        if not cols:
            continue
        q = deque((y, x) for y, x in zip(*np.nonzero((cls == k) & hz)))
        while q:
            y, x = q.popleft()
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < FH and 0 <= nx < FW) or not low[ny, nx] or cls[ny, nx] != C_BODY or ny > deepest[k]:
                    continue
                p = int(f[ny, nx])
                if p not in cols:
                    continue
                if p in shared_cols:
                    if not use_shared or is_dark(p) or core[ny, nx]:
                        continue
                cls[ny, nx] = k
                q.append((ny, nx))
        # embroidery and trim in a shared colour are thin lines; hair is a mass. Keep what has body to it.
        if shared_cols and use_shared:
            sh = np.isin(f, np.array(list(shared_cols), np.int64))
            for _ in range(2):
                thin = []
                for y, x in zip(*np.nonzero(low & (cls == k) & sh)):
                    n = sum(1 for dy, dx in N8 if 0 <= y + dy < FH and 0 <= x + dx < FW and cls[y + dy, x + dx] == k)
                    if n < 4:
                        thin.append((y, x))
                for y, x in thin:
                    cls[y, x] = C_BODY
            keepm = np.zeros_like(op)
            for comp in components(cls == k):
                if any(hz[y, x] for y, x in comp):
                    for y, x in comp:
                        keepm[y, x] = True
            cls[(cls == k) & ~keepm & low] = C_BODY
        if k == C_HAIR:
            # a ponytail or braid below a tie, bow or clasp: a piece in the hair's own colours that the tie cuts
            # off from the hair. The piece is hair, and so is the tie (what lies just above the piece's top)
            reach = (cls == C_HAIR) | ((cls == C_HAT) if kind is not None else False)
            own = cols - shared_cols - FRONT_CLOTH[0]
            mine = np.isin(f, np.array(sorted(own), np.int64)) if own else None
            if mine is not None:
                for comp in components(low & (cls == C_BODY) & mine):
                    if len(comp) < 6 or any(core[y, x] for y, x in comp):
                        continue
                    # a line one pixel thick in the hair's dark shade is the outline of a cape or collar drawn in
                    # it, not a tail: a tail has body to it
                    cs = set(comp)
                    if (all(is_dark(int(f[y, x])) for y, x in comp)
                            and not any({(y + 1, x), (y, x + 1), (y + 1, x + 1)} <= cs for y, x in comp)):
                        continue
                    top = min(y for y, x in comp)
                    xs = [x for y, x in comp if y == top]
                    bx0, bx1 = min(xs) - 1, max(xs) + 1
                    # a big piece (the end of a tail hanging below a wide ribbon) may sit under a taller tie
                    up, most = (4, 30) if len(comp) >= 12 else (3, 20)
                    bridge = [(y, x) for y in range(max(0, top - up), top + 1) for x in range(max(0, bx0), min(FW, bx1 + 1))
                              if cls[y, x] == C_BODY and op[y, x] and not skin[y, x]]
                    pts = comp + bridge
                    rch = reach
                    ys_c = [y for y, x in comp]
                    if (r in (LEFT, RIGHT) and top <= ay + CHIN + 1 and max(ys_c) - top >= 4
                            and all(sum(1 for y2, x2 in comp if y2 == y) <= 4 for y in set(ys_c))):
                        # seen from the side, a braid over the shoulder hangs from behind the neck, apart from the
                        # hair: a narrow strip of the hair's colours, starting at the chin
                        rch = reach | (cls == C_HEAD)
                    if len(bridge) > most or not any(0 <= y + dy < FH and 0 <= x + dx < FW and rch[y + dy, x + dx]
                                                   for y, x in pts for dy, dx in N8):
                        continue
                    # only what connects: bridge pixels joined to the piece through the bridge
                    keep, q = set(comp), deque(comp)
                    bset = set(bridge)
                    while q:
                        y, x = q.popleft()
                        for dy, dx in N8:
                            nb = (y + dy, x + dx)
                            if nb in bset and nb not in keep:
                                keep.add(nb)
                                q.append(nb)
                    if not any(0 <= y + dy < FH and 0 <= x + dx < FW and rch[y + dy, x + dx]
                               for y, x in keep for dy, dx in N8):
                        continue
                    for y, x in keep:
                        cls[y, x] = C_HAIR
                # the rest of the tail beyond the piece found, through the hair's colours
                q = deque((y, x) for y, x in zip(*np.nonzero((cls == k) & low)))
                while q:
                    y, x = q.popleft()
                    for dy, dx in N8:
                        ny, nx = y + dy, x + dx
                        if (0 <= ny < FH and 0 <= nx < FW and low[ny, nx] and cls[ny, nx] == C_BODY
                                and int(f[ny, nx]) in own and not core[ny, nx]):
                            cls[ny, nx] = k
                            q.append((ny, nx))
        if k == C_HAIR and kind == "top":
            # under a hat the head shows only the ends of the hair, so its lighter shades may be missing from the
            # head's colours: a shade of the hair's own hue that shows only where the hair hangs (nearly every pixel
            # of it against the hair) is the hair's too
            import hatsplit
            fams = {hatsplit.family(unpack(c)) for c in cols - shared_cols}
            near = neighbours(cls == k) > 0
            body_k = low & (cls == C_BODY)
            more = []
            for v in np.unique(f[body_k]):
                v = int(v)
                m = body_k & (f == v)
                if (v in cols or v in SKIN_P or is_dark(v) or hatsplit.family(unpack(v)) not in fams
                        or m.sum() < 2 or (m & near).sum() < 0.85 * m.sum()):
                    continue
                more.append(v)
            if more:
                q = deque((y, x) for y, x in zip(*np.nonzero((cls == k) & low)))
                while q:
                    y, x = q.popleft()
                    for dy, dx in N8:
                        ny, nx = y + dy, x + dx
                        if (0 <= ny < FH and 0 <= nx < FW and body_k[ny, nx] and cls[ny, nx] == C_BODY
                                and int(f[ny, nx]) in more):
                            cls[ny, nx] = k
                            q.append((ny, nx))
        # the outline of what was followed down: dark shades this part's outline uses above the chin (a black
        # collar or dress is not the outline of the hair that lies on it)
        edge = {int(v) for v in np.unique(f[(cls == k) & hz])} | {int(OUT_P)}
        ends = set()
        if r != DOWN and k == C_HAIR:
            # ...and, seen from behind or the side, a dark shade drawn only along the hair hanging below the chin (the outline of
            # its ends, which the head never shows): nearly every pixel of it lies against the hair, so where it runs
            # between the hair and the clothes it is the hair's
            # ...a darker shade of the hair's own tint, not the dark red of an epaulette the hair falls over
            def tint(v):
                t = sum(unpack(v)) + 1e-9
                return np.array(unpack(v)[:2]) / t
            tints = [tint(int(v)) for v in edge if int(v) != int(OUT_P)]
            near = neighbours(cls == k) > 0
            for v in np.unique(f[low & (cls == C_BODY)]):
                v = int(v)
                m = low & (f == v)
                if (v not in edge and is_outline(v) and m.sum() >= 3 and (m & near).sum() >= 0.85 * m.sum()
                        and any(np.abs(tint(v) - t).max() <= 0.1 for t in tints)):
                    ends.add(v)
            edge |= ends
        for _ in range(2):
            sets = []
            for y, x in zip(*np.nonzero(low & (cls == C_BODY))):
                p = int(f[y, x])
                if p not in edge or not (p == OUT_P or is_outline(p)):
                    continue
                n_k = n_o = 0
                for dy, dx in N8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < FH and 0 <= nx < FW and op[ny, nx]:
                        if cls[ny, nx] == k:
                            n_k += 1
                        elif not (f[ny, nx] == OUT_P or is_outline(int(f[ny, nx]))):
                            n_o += 1
                if n_k >= 2 and (n_k > n_o or p in ends):
                    sets.append((y, x))
            for y, x in sets:
                cls[y, x] = k
    # below the chin, hair is a mass: a line one pixel thick running down from it beside the clothes is the
    # outline of a cape or collar that the hair's outline touched, and belongs to the clothes
    for k in (C_HAIR, C_HAT):
        hk = cls == k
        blk = np.zeros_like(hk)
        sq = hk[:-1, :-1] & hk[1:, :-1] & hk[:-1, 1:] & hk[1:, 1:]
        for dy in (0, 1):
            for dx in (0, 1):
                blk[dy:FH - 1 + dy, dx:FW - 1 + dx] |= sq
        for comp in components(low & hk & ~blk):
            if len(comp) < 4:
                continue
            beside = sum(1 for y, x in comp if any(0 <= y + dy < FH and 0 <= x + dx < FW and cls[y + dy, x + dx] == C_BODY
                                                   for dy, dx in N4))
            if beside >= 0.75 * len(comp):
                for y, x in comp:
                    cls[y, x] = C_BODY
    if kind in ("small", "top") and r != DOWN:
        # the tails of a headband, seen from behind or the side, hang below the chin in a colour the clothes share,
        # so they were not followed down: a narrow strip of the hat's colours hanging from the hat, that nothing joins
        # to the clothes (the hair lies between), is the hat's
        hcols = {int(v) for v in hat_c}
        comps = components(low & (cls == C_BODY))
        big = max(comps, key=len) if comps else []
        for comp in comps:
            if comp is big or len(comp) > 16 or min(y for y, x in comp) > ay + CHIN + 2:
                continue
            xs = [x for y, x in comp]
            if max(xs) - min(xs) > 2 or not all(int(f[y, x]) in hcols for y, x in comp):
                continue
            if any(0 <= y + dy < FH and 0 <= x + dx < FW and cls[y + dy, x + dx] == C_HAT
                   for y, x in comp for dy, dx in N8):
                for y, x in comp:
                    cls[y, x] = C_HAT
    if kind in ("small", "top"):
        # a piece of headwear colour lying wholly below the eye line is an earring or a collar, not headwear
        for comp in components((cls == C_HAT) & hz):
            if min(y for y, x in comp) >= ay + 1:
                to = C_BODY if max(y for y, x in comp) >= ay + CHIN - 1 else C_HEAD
                for y, x in comp:
                    cls[y, x] = to
    if kind == "top":
        loose_hat_pieces(cls, f, skin, ay, ax, r)
    return cls


GEO_FLOOR = [None]         # per sheet: the brim line of a one-material hat, rows below the eye line
FORCED_FLOOR = [None]      # the same, from overrides.json ("floor")
EXACT_SMALL = [False]      # per sheet: a bow or band given by its exact colours in overrides.json
FORCED_HAT = [np.zeros(0, np.int64)]    # per sheet: the headwear's colours from overrides.json ("hat")
FORCED_BODY = [np.zeros(0, np.int64)]   # per sheet: colours overrides.json says are clothes ("body")
FORCED_FACE = [np.zeros(0, np.int64)]   # per sheet: colours overrides.json says are the face's ("face")
NO_TIPS = [False]          # set by extract.settle_tips: cut the sheet again without lock_tips
TIPS = [{}]                # per sheet: {(r, c): the lock tips lock_tips gave the hair} (see extract.settle_tips)
NOFOLLOW = [False]         # per sheet: overrides.json says the hair is not followed down through shared colours
NOTIPS = [False]           # per sheet: overrides.json says no lock tips below the chin go back to the hair
BACK_FLOOR = [None]        # per sheet: overrides.json's lowest row of the hair seen from behind ("backfloor")
HAIR_FLOOR = [None]        # per sheet: overrides.json's lowest row of the hair in each facing ("hairfloor")
FRONT_CLOTH = [set()]      # per sheet: head colours the clothes use as much as the head does (seen from the front)
SHINE_COLS = [{}]          # per sheet: {colour: share of its border that must be skin} for a skin shine
SKIN0 = SKIN[0]
MID_HAIR = [False]          # per sheet: the hair is lit with the middle skin shade (colour_stats)


def split_by_shape(cls, f, m, geo, skin, r, ay, ax):
    """Hat and hair drawn in one material: split it into the pieces its dark lines enclose, and tell each piece
    by where it is. The piece that reaches the top of the head is the hat; a piece that touches the face, or
    hangs at the sides and back below the brim, is hair. Dark lines then join the nearest piece."""
    head_space = m & (geo | (cls == C_HAT) | (cls == C_HAIR))
    if not head_space.any():
        return
    if GEO_FLOOR[0] is not None and (r == UP or FORCED_FLOOR[0] is not None):
        # seen from behind nothing touches the face: the hat is what lies above its brim line
        g = geo & m
        cls[g & (YS <= ay + GEO_FLOOR[0])] = C_HAT
        cls[g & (YS > ay + GEO_FLOOR[0])] = C_HAIR
        return
    top = int(np.nonzero(head_space.any(1))[0].min())
    light = geo & np.vectorize(lambda p: not is_dark(int(p)) and int(p) != int(OUT_P))(f)
    face = skin & (YS <= ay + CHIN) & (YS >= ay - 8)
    face_n = neighbours4(face) > 0
    for comp in components(light & m, N4):
        ys = [y for y, x in comp]
        top_c, mid = min(ys), sum(ys) / len(ys)
        touches_face = any(face_n[y, x] for y, x in comp)
        if top_c <= top + 1 and not (touches_face and mid > ay - 5):
            k = C_HAT
        elif touches_face:
            k = C_HAIR
        elif r == UP:
            k = C_HAT if mid < ay - 7 else C_HAIR
        else:
            k = C_HAT if mid < ay - 6 else C_HAIR
        for y, x in comp:
            cls[y, x] = k
    # the dark lines of the material: whichever piece is nearer, the hat when equally near
    dark = geo & m
    for _ in range(4):
        sets = []
        for y, x in zip(*np.nonzero(dark & (cls == 0))):
            n_hat = n_hair = 0
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < FH and 0 <= nx < FW:
                    n_hat += cls[ny, nx] == C_HAT
                    n_hair += cls[ny, nx] == C_HAIR
            if n_hat or n_hair:
                sets.append((y, x, C_HAT if n_hat >= n_hair else C_HAIR))
        for y, x, k in sets:
            cls[y, x] = k
        if not sets:
            break


def loose_hat_pieces(cls, f, skin, ay, ax, r):
    """A scrap of hat colour apart from a hat, down by the face, is not part of the hat: a dark one on the face,
    over the eyes (an eyepatch and its strap, drawn in the hat's black) is the face's; a small one in the hair
    (a ribbon tied at the side or the nape) the hair's. Bonnet ties and earrings beside the cheeks stay the
    hat's. Run before and after the hat's dark loose ends are trimmed (which can cut a scrap free)."""
    pieces = sorted(components(cls == C_HAT), key=len, reverse=True)
    if not pieces:
        return
    bottom = max(y for y, x in pieces[0])
    face_n = neighbours(skin | (cls == C_FACE)) > 0
    cx0, cx1 = face_core(r, ax)
    in_core = (XS >= cx0) & (XS <= cx1) & (YS >= ay - FACE_UP - 1) & (YS <= ay + FACE_DOWN + 1)
    for comp in pieces[1:]:
        top = min(y for y, x in comp)
        if len(comp) > 0.2 * len(pieces[0]) or top < ay - 6:
            continue
        on_face = sum(1 for y, x in comp if face_n[y, x])
        core = sum(1 for y, x in comp if in_core[y, x])
        dark = sum(1 for y, x in comp if is_dark(f[y, x]))
        if on_face >= 0.3 * len(comp):
            if r == UP or len(comp) > 30 or core < 0.6 * len(comp) or dark < 0.8 * len(comp):
                continue
            to = C_FACE
        elif len(comp) <= 12 and len(comp) <= 0.15 * len(pieces[0]) and (top > ay - 3 or (r != DOWN and top > bottom)):
            to = C_HAIR
        else:
            continue
        for y, x in comp:
            cls[y, x] = to


def tidy(cls, f, ay, ax, r=DOWN, kind=None):
    """Specks of one class inside another join what surrounds them; clothes stranded above the chin
    join the hair or hat they touch. kind: the sheet's headwear kind."""
    op = f != BG_P
    skin = np.isin(f, SKIN_P) & op
    hz = YS <= ay + CHIN
    soft = (C_BODY, C_HAIR, C_HAT)

    def beside(comp):
        """Hair showing between a crown's or tiara's spikes or past the ends of its band: open to the air, and in
        none of the colours overrides.json gives the piece. Ringed by the piece on the other sides, it is not a
        pattern inside it: on other hair it would stand as specks of this hair's colour."""
        return (kind == "small" and len(FORCED_HAT[0]) and not np.isin([f[y, x] for y, x in comp], FORCED_HAT[0]).any()
                and any(not (0 <= y + dy < FH and 0 <= x + dx < FW) or not op[y + dy, x + dx]
                        for y, x in comp for dy, dx in N8))

    def band_bit(comp):
        """A speck of a band, circlet or tiara crossing the forehead under the fringe, showing between the strands
        against the skin above the eyes in its lighter shades (a brow or lash in its dark shade is the face's)."""
        return (kind == "small" and r != UP and all(y <= ay - 3 for y, x in comp)
                and not all(is_dark(f[y, x]) for y, x in comp)
                and any(skin[y + dy, x + dx] for y, x in comp for dy, dx in N4 if 0 <= y + dy < FH and 0 <= x + dx < FW))
    # in a walk frame the far arm or leg is drawn in the paler purple-grey outline (with a cuff or a hand), and the
    # hair's outline, the same colour, may touch it: a solid piece of the hair below the chin that is mostly that grey,
    # and hardly lies along the hair's own shades (a tail's outline runs along the tail all the way down), is the limb.
    # A band's tail in that grey is a strip with no inside. Seen from the side, a limb mostly in that grey is the limb
    # even where long hair hangs over it (from behind, the same grey is the hair's own lower edge across the back).
    # (Here, after the leak check: a frame that followed the limb into clothes in the hair's colours has followed
    # them, and is cut again without the shared colours.)
    low = ~hz & op & ~skin
    hk = cls == C_HAIR
    if (hk & low).any():
        hv = [int(v) for v in np.unique(f[hk & hz])]
        own = [v for v in hv if v not in (OUT_P, OUT2_P)]
        if sum(hls(unpack(v))[1] >= 0.2 for v in own) >= 2:
            own = [v for v in own if hls(unpack(v))[1] >= 0.2]     # not the near-black outline of a light hair
        inner = hk & np.isin(f, np.array(own, np.int64))
        by = neighbours(inner) > 0
        for comp in components(low & hk & ~inner):
            m = np.zeros(cls.shape, bool)
            m[tuple(np.array(comp).T)] = True
            grey = sum(1 for y, x in comp if f[y, x] == OUT2_P) / len(comp)
            along = sum(1 for y, x in comp if by[y, x]) / len(comp)
            if (len(comp) >= 6 and ((neighbours4(m) == 4) & m).sum() >= 2 and grey >= 0.4
                    and (along <= 0.25 or (r in (LEFT, RIGHT) and grey >= 0.6 and along <= 0.85))):
                for y, x in comp:
                    cls[y, x] = C_BODY
    for k in soft:
        mask = (cls == k) & ~skin
        for comp in components(mask):
            if len(comp) > 2:
                continue
            if k == C_HAT and band_bit(comp):
                continue
            votes = Counter()
            for y, x in comp:
                for dy, dx in N8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < FH and 0 <= nx < FW and op[ny, nx] and (ny, nx) not in comp:
                        votes[cls[ny, nx]] += 1
            tot = sum(votes.values())
            if not tot:
                continue
            best, n = votes.most_common(1)[0]
            if k == C_HAIR and best == C_HAT and beside(comp):
                continue
            if best != k and best in soft and n >= 0.6 * tot and n >= 3:
                for y, x in comp:
                    cls[y, x] = best
    # a patch of skin colour ringed by hair is a highlight in the hair, not the head
    for comp in components(cls == C_HEAD):
        if len(comp) > 30:
            continue
        inside = set(comp)
        votes = Counter()
        open_side = False
        for y, x in comp:
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < FH and 0 <= nx < FW) or not op[ny, nx]:
                    open_side = True
                elif (ny, nx) not in inside:
                    votes[cls[ny, nx]] += 1
        tot = sum(votes.values())
        ring = votes[C_HAIR] + votes[C_HAT]
        if tot and not open_side and ring >= 0.9 * tot:
            best = C_HAIR if votes[C_HAIR] >= votes[C_HAT] else C_HAT
            for y, x in comp:
                cls[y, x] = best
    # a band or badge inside a hat is part of the hat: hair ringed by hat, touching no skin (gold on a crown, the
    # pattern on a band, a cap's edge, in the hair's colours). But hair hanging below the eyes between the tails of
    # a band, seen from behind or the side, is hair, unless it is a jewel or a knot: a few pixels shut in. So is a
    # tail hanging out from under a helmet, seen from the side as it swings against it: it is open to the air more
    # than it is ringed
    for comp in components((cls == C_HAIR) & hz):
        if len(comp) > 40:
            continue
        inside = set(comp)
        votes = Counter()
        air = 0
        for y, x in comp:
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < FH and 0 <= nx < FW) or not op[ny, nx]:
                    air += 1
                elif (ny, nx) not in inside:
                    votes[cls[ny, nx]] += 1
        tot = sum(votes.values())
        low_end = max(y for y, x in comp) >= ay
        if kind == "small" and low_end and (air or len(comp) > 6):
            continue
        if beside(comp):
            continue
        if low_end and air >= 1.5 * tot:
            continue
        if tot and votes[C_HAT] >= 0.8 * tot and not votes[C_HEAD] and not votes[C_FACE]:
            for y, x in comp:
                cls[y, x] = C_HAT
    # a speck of hat or hair colour sitting on the face (a brow, a lash) belongs to the face; beside the eyes
    # and mouth it is the end of a strand against the cheek, and stays hair. A band's speck above the eyes, in its
    # lighter shades, is the band showing between the strands
    cx0, cx1 = face_core(r, ax) if r != UP else (-1, -1)
    in_core = (XS >= cx0) & (XS <= cx1) & (YS >= ay - FACE_UP - 1) & (YS <= ay + FACE_DOWN + 1)
    for k in (C_HAT, C_HAIR):
        for comp in components((cls == k) & hz):
            if len(comp) > 3 or not all(in_core[y, x] for y, x in comp):
                continue
            if k == C_HAT and band_bit(comp):
                continue
            inside = set(comp)
            votes = Counter()
            for y, x in comp:
                for dy, dx in N8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < FH and 0 <= nx < FW and op[ny, nx] and (ny, nx) not in inside:
                        votes[cls[ny, nx]] += 1
            tot = sum(votes.values())
            if tot and votes[C_HEAD] + votes[C_FACE] >= 0.75 * tot:
                for y, x in comp:
                    cls[y, x] = C_FACE
    # the dark outline of the hair's sides is not the hat: trim dark one-pixel lines hanging off a hat (but not the
    # dark lower edge of a band lying across the forehead, on the skin)
    if (cls == C_HAT).any():
        for _ in range(14):
            ends = []
            hat = cls == C_HAT
            nb = neighbours(hat)
            for y, x in zip(*np.nonzero(hat & (nb <= 1))):
                p = int(f[y, x])
                if kind == "small" and r != UP and y <= ay - 3 and skin[y + 1, x]:
                    continue
                if p == OUT_P or is_dark(p):
                    ends.append((y, x))
            if not ends:
                break
            for y, x in ends:
                votes = Counter()
                for dy, dx in N8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < FH and 0 <= nx < FW and op[ny, nx] and cls[ny, nx] != C_HAT:
                        votes[cls[ny, nx]] += 1
                best = votes.most_common(1)[0][0] if votes else (C_HAIR if hz[y, x] else C_BODY)
                cls[y, x] = C_HEAD if best == C_FACE else best
    if kind == "top":
        loose_hat_pieces(cls, f, skin, ay, ax, r)
    # a loose speck of hair or hat joins whatever it sits against
    for k in (C_HAIR, C_HAT):
        comps = components(cls == k)
        if len(comps) < 2:
            continue
        for comp in comps:
            if len(comp) > 2 or (k == C_HAT and band_bit(comp)):
                continue
            inside = set(comp)
            votes = Counter()
            for y, x in comp:
                for dy, dx in N8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < FH and 0 <= nx < FW and op[ny, nx] and (ny, nx) not in inside:
                        votes[cls[ny, nx]] += 1
            if votes:
                best = votes.most_common(1)[0][0]
                if best in (C_HEAD, C_FACE) and not all(in_core[y, x] for y, x in comp):
                    continue
                for y, x in comp:
                    cls[y, x] = C_FACE if best in (C_HEAD, C_FACE) and not skin[y, x] else best
    # a small piece in a hair colour apart from the hair, touching only the clothes (the tip of a bow or a
    # quiver poking up behind the head), belongs with them: on another body it floats in the air
    comps = components(cls == C_HAIR)
    if len(comps) > 1:
        for comp in comps:
            if len(comp) > 8 or not all(hz[y, x] for y, x in comp):
                continue
            inside = set(comp)
            near = {cls[y + dy, x + dx] for y, x in comp for dy, dx in N8
                    if 0 <= y + dy < FH and 0 <= x + dx < FW and op[y + dy, x + dx] and (y + dy, x + dx) not in inside}
            if near == {C_BODY}:
                for y, x in comp:
                    cls[y, x] = C_BODY
    # seen from the side, thin threads of body colour rising up the back of the head against the hair are the
    # hair's outline, a ribbon end or an earring, not a collar: they join the hair (a real collar is wider)
    if r in (LEFT, RIGHT) and (cls == C_HAIR).any():
        back = (XS >= ax + 4) if r == LEFT else (XS <= ax - 4)
        for _ in range(6):
            body = (cls == C_BODY) & ~skin & hz & (YS <= ay + CHIN - 1) & back
            hair = cls == C_HAIR
            moved = []
            for y, x in zip(*np.nonzero(body)):
                if not any(0 <= y + dy < FH and 0 <= x + dx < FW and hair[y + dy, x + dx] for dy, dx in N4):
                    continue
                x0 = x
                while x0 - 1 >= 0 and cls[y, x0 - 1] == C_BODY:
                    x0 -= 1
                x1 = x
                while x1 + 1 < FW and cls[y, x1 + 1] == C_BODY:
                    x1 += 1
                if x1 - x0 + 1 <= 2:
                    moved.append((y, x))
            for y, x in moved:
                cls[y, x] = C_HAIR
            if not moved:
                break
    # the outline of a shoulder or a pauldron rising into the head zone, in a near-black the hair also uses: a run
    # of it lying along the clothes and barely touching the hair is the clothes' outline, not a strand
    if FRONT_CLOTH[0] and (cls == C_HAIR).any():
        hair = cls == C_HAIR
        cloth_dark = [c for c in FRONT_CLOTH[0] if hls(unpack(c))[1] < 0.36]
        cand = hair & (YS >= ay + 1) & np.isin(f, np.array(cloth_dark, np.int64)) if cloth_dark else None
        # ...or, however much the hair's ends rest on it, a run of a grey or a dark of another tint than the
        # hair's lit shades, which the hair never draws above the eyes (a pauldron's rim under brown hair; seen
        # from behind, such a dark along the nape is the hair's own lower edge)
        def tint(v):
            u = unpack(v)
            return np.array(u[:2]) / (sum(u) + 1e-9)
        up = {int(v) for v in np.unique(f[hair & (YS <= ay - 2)])}
        lit_c = [v for v in up if hls(unpack(v))[1] >= 0.36]
        lit = [tint(v) for v in lit_c]
        # (a true grey is another tint than a hair whose every lit shade is coloured, however dusty that colour is)
        coloured = bool(lit_c) and all(hls(unpack(v))[2] >= 0.15 for v in lit_c)
        alien = {c for c in cloth_dark if c not in up and lit and all(np.abs(tint(c) - t).max() > 0.1 for t in lit)}
        grey = {c for c in cloth_dark if c not in up and coloured and hls(unpack(c))[2] < 0.08}
        for comp in components(cand) if cand is not None else []:
            inside = set(comp)
            on_body = sum(1 for y, x in comp if any(0 <= y + dy < FH and 0 <= x + dx < FW and cls[y + dy, x + dx] == C_BODY
                                                    for dy, dx in N4))
            on_hair = sum(1 for y, x in comp if any(0 <= y + dy < FH and 0 <= x + dx < FW and hair[y + dy, x + dx]
                                                    and (y + dy, x + dx) not in inside for dy, dx in N8))
            # (a grey run must lie along the clothes: one running through a lock is the collar seen between strands)
            rim = r != UP and len(comp) >= 5 and (all(int(f[y, x]) in alien for y, x in comp)
                                                  or (2 * on_hair <= len(comp) and all(int(f[y, x]) in alien | grey for y, x in comp)))
            if 2 * on_body >= len(comp) and (4 * on_hair <= len(comp) or rim):
                for y, x in comp:
                    cls[y, x] = C_BODY
    # a tie round a braid or ponytail below the chin, drawn in dark shades the clothes use too: a short dark band
    # with the hair just above and just below it in its columns, against little but the hair, is the hair's
    if (cls == C_HAIR).any():
        hair = cls == C_HAIR
        for comp in components((cls == C_BODY) & ~skin & ~hz):
            if len(comp) > 10 or max(y for y, x in comp) - min(y for y, x in comp) > 2:
                continue
            if not all(f[y, x] == OUT_P or is_outline(f[y, x]) for y, x in comp):
                continue
            inside = set(comp)
            cols = sorted({x for y, x in comp})
            above = below = 0
            for c in cols:
                ys = [y for y, x in comp if x == c]
                above += min(ys) > 0 and hair[min(ys) - 1, c]
                below += max(ys) + 1 < FH and hair[max(ys) + 1, c]
            ring = Counter(int(cls[y + dy, x + dx]) for y, x in comp for dy, dx in N4
                           if 0 <= y + dy < FH and 0 <= x + dx < FW and op[y + dy, x + dx] and (y + dy, x + dx) not in inside)
            tot = sum(ring.values())
            if 2 * above >= len(cols) and 2 * below >= len(cols) and tot and ring[C_HAIR] >= 0.6 * tot:
                for y, x in comp:
                    cls[y, x] = C_HAIR
    # nothing above the chin is body unless it is joined to the body below: a floating piece is an ear
    # (skin beside the head), or belongs with the hair or hat (a tuft, a ribbon end, a feather)
    has_hair, has_hat = bool((cls == C_HAIR).any()), bool((cls == C_HAT).any())
    for comp in components(cls == C_BODY):
        if any(not hz[y, x] for y, x in comp):
            continue
        votes = Counter()
        for y, x in comp:
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < FH and 0 <= nx < FW and cls[ny, nx] in (C_HAIR, C_HAT):
                    votes[cls[ny, nx]] += 1
        if all(skin[y, x] for y, x in comp):
            if all(abs(x - ax) <= 13 for y, x in comp):
                for y, x in comp:
                    cls[y, x] = C_HEAD
            continue
        if votes:
            best = votes.most_common(1)[0][0]
        elif has_hair or not has_hat:
            best = C_HAIR
        else:
            best = C_HAT
        for y, x in comp:
            if not skin[y, x]:
                cls[y, x] = best
    # a dark piece over the brow left with the skin (a helmet's crest, the rivets of a cap's band) is not the skin's
    # outline unless the head draws its outline in that colour lower down too: it goes with the hair or hat it
    # touches, the one that uses its colour if only one does (only a dark piece: the forehead's shine and pale
    # off-ramp skin stay with the head)
    if r != UP:
        hd = (cls == C_HEAD) & ~skin & op
        low_cols = {int(v) for v in np.unique(f[hd & (YS > ay - 3)])} | {int(OUT_P)}
        used = {k: {int(v) for v in np.unique(f[cls == k])} for k in (C_HAT, C_HAIR)}
        for _ in range(4):
            flips = []
            for y, x in zip(*np.nonzero(hd & (YS <= ay - 3))):
                if int(f[y, x]) in low_cols or not is_dark(f[y, x]):
                    continue
                nb = Counter(int(cls[y + dy, x + dx]) for dy, dx in N8 if 0 <= y + dy < FH and 0 <= x + dx < FW)
                cand = [k for k in (C_HAT, C_HAIR) if nb[k]]
                own = [k for k in cand if int(f[y, x]) in used[k]]
                if cand:
                    flips.append((y, x, own[0] if len(own) == 1 else max(cand, key=lambda k: nb[k])))
            for y, x, k in flips:
                cls[y, x] = k
                hd[y, x] = False
            if not flips:
                break
    # a sheet that lights the whole face pale lights the chin as well: that shine, below the eyes and inside the
    # face, taken for hair (it borders no skin of the lightest shades) is the head's when half its border is
    if r != UP and SHINE_COLS[0]:
        x0, x1 = face_window(r, ax)
        for c in SHINE_COLS[0]:
            sh = (f == c) & (cls == C_HAIR) & (YS > ay + 1) & (YS <= ay + CHIN) & (XS >= x0) & (XS <= x1)
            for comp in components(sh, conn=N4):
                ring = [(y + dy, x + dx) for y, x in comp for dy, dx in N4
                        if 0 <= y + dy < FH and 0 <= x + dx < FW and not sh[y + dy, x + dx]]
                if ring and sum(cls[p] in (C_HEAD, C_FACE) for p in ring) >= 0.5 * len(ring):
                    for y, x in comp:
                        cls[y, x] = C_HEAD
    # the whites of the eyes are greys: the palest neutrals on the face (the forehead's near-white shine, a pure
    # white) are its light, on the cheek in front of the eye, down the nose or between the eyes. A patch of them
    # half bordered by the head's skin is the head's, so it takes the skin's tone; a glint ringed by the iris, or
    # teeth inside the mouth's line, stays the face's
    if r != UP:
        pale = [c for c in np.unique(f[cls == C_FACE]).tolist() if min(unpack(c)) >= 240
                and max(unpack(c)) - min(unpack(c)) <= 16]
        if pale:
            sh = np.isin(f, pale) & (cls == C_FACE)
            for comp in components(sh, conn=N4):
                ring = [(y + dy, x + dx) for y, x in comp for dy, dx in N4
                        if 0 <= y + dy < FH and 0 <= x + dx < FW and not sh[y + dy, x + dx]]
                if len(comp) <= 12 and ring and sum(cls[p] == C_HEAD for p in ring) >= 0.5 * len(ring):
                    for y, x in comp:
                        cls[y, x] = C_HEAD
    # the face's softer lower outline: many sheets draw the jaw and the underside of the chin in the paler second
    # outline (or a grey that close to it), which shades their hair too. A thin line of it between the head's skin
    # and the background or the clothes, under the chin or along the front of a face seen from the side, is the
    # head's outline, not a strand: left with the hair it draws a jaw line on whatever head the hair is worn over
    if r != UP:
        o2 = unpack(OUT2_P)
        jaw = skin & (cls == C_HEAD)
        out = ~op | (cls == C_BODY)
        d = -1 if r == LEFT else 1
        for _ in range(3):
            new = []
            for y, x in zip(*np.nonzero((cls == C_HAIR) & (YS > ay) & (YS <= ay + CHIN + 1))):
                if max(abs(a - b) for a, b in zip(unpack(f[y, x]), o2)) > 24:
                    continue
                if sum(cls[y + dy, x + dx] == C_HAIR for dy, dx in N4 if 0 <= y + dy < FH and 0 <= x + dx < FW) > 2:
                    continue
                under = 1 <= y < FH - 1 and jaw[y - 1, x] and out[y + 1, x]
                front = (r in (LEFT, RIGHT) and (x - ax) * d >= -1 and 0 <= x + d < FW and 0 <= x - d < FW
                         and out[y, x + d] and jaw[y, x - d])
                if under or front:
                    new.append((y, x))
            if not new:
                break
            for y, x in new:
                cls[y, x] = C_HEAD
                jaw[y, x] = True
    return cls


# --------------------------------------------------------------------------
# a whole sheet
# --------------------------------------------------------------------------

EYE_COLS = set()          # per sheet: pale colours that are face, not hair, inside the eye box (set by classify_sheet)
OVERRIDES = None
KIND_WORD = {"top": "Hat", "cover": "Hood", "small": "Tiara"}


def overrides():
    """overrides.json beside this file, by sheet name:
    {"kind": null | "top" | "cover" | "small"} for sheets whose names say the wrong thing about their headwear,
    and/or {"hat": ["#rrggbb", ...], "hair": [...]} to name which colours are which, and {"accent": [...]}: colours of
    the cut hair that are not dyed with it (extract.split_accent), {"skin_extra": [...]}: colours of the cut body
    that are the skin's detail, not clothes (a speck of skin shading drawn too pale to be called skin), which keep their
    colour (extract.skin_extra_ramp), {"cloth_join": {"#rrggbb": "#rrggbb", ...}}: colours of the cut body that are a
    shade of one of its cloths (the lit corners of a collar drawn in a plain grey), put into the cloth ramp holding the
    second colour so they recolour with it, or, for a colour that names itself, into a cloth ramp of its own (a trim
    the ramps fold into the next cloth) (extract.cloth_join_ramp), {"cloth_order": [...]}: a colour of each cloth of
    the cut body, in the order its cloth slots are numbered, cloth1 first (two cloths drawn in almost the same number of
    pixels, which a redraw of a few would swap: extract.cloth_order_ramp), {"hat_ramp": [...]}: colours of the cut hat that
    are its own shades and recolour with it (extract.join_ramp), {"hair_ramp": [...]}: colours of the cut hair that the
    ramps split off as an accent but are its own shades and are dyed with it (extract.join_ramp), {"hair_skin": [...]}:
    skin shades of the cut hair that it holds as many pixels of as its own colours, the outline of the pointed ears it
    carries, put back into its skin ramp so they take the worn skin tone (extract.join_ramp), {"hat_accent": [...]}: colours of the cut hat that are
    not dyed with it (a thick black rim round a pale brim, which would pull the dyed brim far off the colour picked)
    (extract.split_accent), {"gender": "M" | "F"} for a sheet its name files
    under the wrong one, {"hair_beside": "show"} for a small perched cap that hides no hair beside it, {"eyes":
    [...]}: the iris colours of the cut face, which take the eye colour, or a list of them for each eye of a face that
    draws the two in two colours (extract.eye_ramp), {"face_accent": [...]}: colours of the cut face its hair ramp took
    that are not dyed with the hair (a blush in the hair's lightest shade), {"face_hair": [...]}: colours of the cut
    face that are its beard's or moustache's hair though a skin shade or the eyes' dark is the same colour, put in the
    face's hair ramp and moved with the hair worn (extract.face_hair_ramp), {"beard_colors": [...]}: colours of the
    cut face that are its beard's, moustache's or stubble's though not of its hair ramp (a beard in greys of its own),
    left out under a hair that draws a beard of its own (extract copies those the face draws into its index entry,
    charmaker.face_beard reads them there), {"open": [[row, col, y, x], ...]}: pixels of the cut hat in head space, a see-through hole its sheet draws that the hat and the body wall in together (the
    hole a veil's flared hem leaves against its back in a side step), which the composer's gap fill leaves open
    wherever the hat is worn (extract copies them into the hat's index entry, charmaker reads them there),
    {"under_own_hair": [row, ...]}: the facings in which the cut hat's own sheet draws its hair over it (a small crown
    set into the front of a bun, hidden behind the bun from the back), where the composer leaves the hat out wherever
    that sheet's own hair is drawn and draws it as it is over any other hair (extract copies them into the hat's index
    entry, charmaker reads them there); where the hat's patch draws a band whole under the fringe its sheet shows it
    through in pieces, only the pixels the patch drew there are left out under that hair (the index entry's
    "under_own_drawn"), and the pieces seen between the strands, joined to the whole band, are no longer dropped on
    another hairstyle, {"under_own_hair_px": [[row, col, y, x], ...]}: the same for single pixels of
    the cut hat in head space (a lock its sheet draws falling across a headband, where a patch bridges the band for
    other hairs) (extract copies them into the hat's index entry, charmaker reads them there), {"shade": true}: the
    cut hat's pixels in the skin's shades are its own shading
    on the face it shows (the shadow a helmet's visor casts on the nose, seen through its opening), which the composer
    draws under what the face worn draws there in its own colours (glasses, a moustache, a mask); without it a hat's
    skin pixels hide the face under them (the skin between goggles' rims) (extract copies it into the hat's index
    entry, charmaker reads it there), {"bare": [[row, col, y, x], ...]}: pixels of the cut hair in head space where
    its sheet shows the skin through the hair under its own hat (between goggles' lenses), which a hair patch closes
    for every other look and the composer leaves open under that hat (extract copies them into the hair's index
    entry, charmaker reads them there), {"own_hair_only": ["#rrggbb", ...]}: colours of the cut hat that are its
    sheet's forehead seen between that sheet's own fringe locks under it (the arch under a bow, the lit strip under a
    tiara's band), which the composer draws only under that sheet's own hair, moved with the skin tone, and leaves
    out under any other hair or none (extract copies them into the hat's index entry, charmaker reads them there),
    {"own_px": [[row, col, y, x, "#rrggbb" or null], ...]}: pixels of the cut hair in head space where the sheet's
    hair patch recolours or clears what the sheet draws, so the hair works on every other body, hat and dye (a band's
    tip given the fringe colour, an outline in the coat's navy redrawn in the hair's own brown), with the colour the
    sheet itself draws there (null: nothing), which the composer draws only in that sheet's own look with the hair
    and hat undyed (extract copies them into the hair's index entry under the sheet's name, charmaker reads them
    there)."""
    global OVERRIDES
    if OVERRIDES is None:
        import json
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "overrides.json")
        OVERRIDES = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    return OVERRIDES


def run_sheet(P, A, roles, kind, core):
    """Classify every frame with fixed colour roles. Returns ({(r, c): classes}, leaks)."""
    shared = {c for c in roles if core.get(c, 0) >= 6}
    face_cols, plain = Counter(), {}
    TIPS[0] = {}
    for r in (DOWN, LEFT, RIGHT):
        for c in range(COLS):
            ay, ax = A[(r, c)]
            f = pframe(P, r, c)
            k = plain[(r, c)] = classify_frame(f, r, ay, ax, roles, kind, shared)
            face_cols += count(f[k == C_FACE])
    sure = {c for c, v in roles.items() if v in ("hair", "hat")}
    fc = np.array([c for c, n in face_cols.items() if n >= 3 and c not in sure and c != int(OUT_P)], np.int64)
    GEO_FLOOR[0] = FORCED_FLOOR[0] if FORCED_FLOOR[0] is not None else geo_floor(P, A, roles, kind, shared)
    C, leaks = {}, 0
    for r in range(ROWS):
        first = {}
        for c in range(COLS):
            ay, ax = A[(r, c)]
            f = pframe(P, r, c)
            k = classify_frame(f, r, ay, ax, roles, kind, shared, fc)
            low = (YS > ay + CHIN) & (f != BG_P)
            followed = low & np.isin(k, (C_HAIR, C_HAT))
            leak = False
            if shared and followed.any():
                if r == DOWN:
                    leak = (followed & (np.abs(XS - ax) <= 3) & (YS >= ay + 9)).sum() > 4
                leak = leak or followed.sum() > 0.6 * low.sum()
                if r == UP and not leak:
                    wide = 0
                    for y in range(ay + 9, FH):
                        n_row = int(low[y].sum())
                        if n_row >= 8 and followed[y].sum() >= 0.85 * n_row:
                            wide += 1
                    leak = wide >= 5
            first[c] = (k, leak, int(followed.sum()))
        K, F = {}, {}
        for c in range(COLS):
            ay, ax = A[(r, c)]
            f = pframe(P, r, c)
            k, leak, n_fol = first[c]
            # the frames of one facing show the same hair: one that followed no more of it than a frame that did not
            # leak (long hair swinging out over the back in a step) has not leaked into the clothes either
            if leak and any(not lk and n_fol <= 1.2 * n + 10 for c2, (_, lk, n) in first.items() if c2 != c):
                leak = False
            # ...and one that followed far more of it than another frame did (a step that brings the hair against a
            # robe in its colours) has
            if not leak and shared and any(n_fol > 3 * n + 40 for c2, (_, lk, n) in first.items() if c2 != c):
                leak = True
            if NOFOLLOW[0] and shared and n_fol:
                leak = True             # overrides.json: the clothes are drawn in the hair's colours
            if leak:
                leaks += 1
                k = classify_frame(f, r, ay, ax, roles, kind, shared, fc, use_shared=False)
            K[c], F[c] = k, f
        carry_tail(K, F, A, r, shared)
        tips = {} if NOFOLLOW[0] or NO_TIPS[0] or NOTIPS[0] else lock_tips(K, F, A, r, shared)
        for c in range(COLS):
            ay, ax = A[(r, c)]
            k = forced_face(forced_body(tidy(K[c], F[c], ay, ax, r, kind), F[c]), F[c], ay, ax, r)
            k = peel_face(open_eyes(k, F[c], ay, ax, r, kind), F[c], ay, ax, r)
            if r == UP and BACK_FLOOR[0] is not None:
                # overrides.json: seen from behind the hair ends at its outline that many rows below the eye line,
                # and what lies lower in its shades is a cape's or hood's folds
                k[(k == C_HAIR) & (YS > ay + BACK_FLOOR[0])] = C_BODY
            if HAIR_FLOOR[0] and HAIR_FLOOR[0][r] is not None:
                # overrides.json: in this facing the hair ends that many rows below the eye line, and what lies lower
                # in its shades is something the character holds (a stick by the side, its grip under the shoulder);
                # [rows, "left"] or [rows, "right"] cuts on that side of the anchor only (as the sheet shows it)
                fl = HAIR_FLOOR[0][r]
                below, side = (fl, None) if isinstance(fl, int) else fl
                cut = (k == C_HAIR) & (YS > ay + below)
                if side == "left":
                    cut &= XS < ax
                elif side == "right":
                    cut &= XS > ax
                k[cut] = C_BODY
            C[(r, c)] = face_marks(k, F[c], ay, ax, r)
            if c in tips:
                # what the head took from it is the chin's, not a lock: as it was
                C[(r, c)][tips[c] & (C[(r, c)] == C_HEAD)] = C_BODY
                tips[c] &= C[(r, c)] == C_HAIR
        steps_like_stands(C, F, A, r)
        for c, m in tips.items():
            # a lock's tip is no cape's edge swung out by the step: no clothes have its colours
            C[(r, c)][m & (C[(r, c)] == C_BODY)] = C_HAIR
            TIPS[0][(r, c)] = m
        face_like_stands(C, F, A, r)
        for c in range(COLS):
            ay, ax = A[(r, c)]
            C[(r, c)] = face_strays(face_crumbs(C[(r, c)], F[c], ay, ax, r), F[c], ay, ax, r, plain.get((r, c)))
    return C, leaks


def face_like_stands(C, F, A, r):
    """Around the face the walk frames show the same head, bobbing: an earring or the tip of a lock that most frames
    cut as the face's (or the hair's) is theirs in the others too, or with another hair it blinks out at every
    other step. Where most of the frames with the same colour on the same spot of the face say face or hair, the
    rest follow (a stand frame, the step drawn from it, counts a half more). A step's shoulder rising to an earring
    takes it into the body, and the body hands it to the hair: a face feature cut as the body goes back to the face
    (but never the body to the hair: a shoulder that rises where the hair was is still the shoulder)."""
    if r == UP:
        return
    ay0, ax0 = A[(r, 0)]
    plain = {OUT_P, OUT2_P, BG_P} | {int(v) for v in SKIN_P.tolist()}
    change = []
    for y in range(max(0, ay0 - 7), min(FH, ay0 + CHIN + 2)):
        for x in range(max(0, ax0 - 8), min(FW, ax0 + 9)):
            at = {}
            for c in range(COLS):
                ay, ax = A[(r, c)]
                yy, xx = y - ay0 + ay, x - ax0 + ax
                if 0 <= yy < FH and 0 <= xx < FW and C[(r, c)][yy, xx] in (C_FACE, C_HAIR, C_BODY):
                    at.setdefault(int(F[c][yy, xx]), []).append((c, yy, xx, int(C[(r, c)][yy, xx])))
            for col, got in at.items():
                votes = Counter()
                for c, _, _, k in got:
                    votes[k] += 1.5 if c in (0, 2) else 1
                fh = {k: v for k, v in votes.items() if k != C_BODY}
                if len(fh) == 2:
                    best = max(fh, key=fh.get)
                    if fh[best] > sum(fh.values()) / 2:
                        change += [(c, yy, xx, best) for c, yy, xx, k in got if k not in (best, C_BODY)]
                if votes[C_BODY] and col not in plain and votes[C_FACE] > sum(votes.values()) / 2:
                    change += [(c, yy, xx, C_FACE) for c, yy, xx, k in got if k == C_BODY]
    for c, yy, xx, k in change:
        C[(r, c)][yy, xx] = k


def shifted(m, dy, dx):
    """A mask moved by (dy, dx), without wrapping round."""
    o = np.zeros_like(m)
    o[max(0, dy):FH + min(0, dy), max(0, dx):FW + min(0, dx)] = m[max(0, -dy):FH + min(0, -dy), max(0, -dx):FW + min(0, -dx)]
    return o


def steps_like_stands(C, F, A, r):
    """A step frame is the stand with the limbs moved. A piece of hair or headwear in a step, away from where the
    stand frames show that part, that matches what a stand frame shows a few pixels off (a sleeve swung forward, a
    cravat or collar bobbing with the head, a hand, a foot) and that the stand frame cut as clothes, is the clothes:
    the step had followed the hair's or hat's colours into them where they met. So are a few pixels on its edge in a
    colour only the stand frames' clothes have. And the step's hat, where a stand frame shows the same pixels as hair,
    is hair; where both stand frames show them as clothes, clothes."""
    for k in (C_HAIR, C_HAT):
        for c in (1, 3):
            ay, ax = A[(r, c)]
            near = np.zeros((FH, FW), bool)
            for c2 in (0, 2):
                by, bx = A[(r, c2)]
                near |= shifted(C[(r, c2)] == k, ay - by, ax - bx)
            for _ in range(2):
                near |= neighbours(near) > 0
            f, cls = F[c], C[(r, c)]
            for comp in components((cls == k) & ~near):
                if len(comp) < 4:
                    continue
                best, cut = 0, []
                for c2 in (0, 2):
                    f2, k2 = F[c2], C[(r, c2)]
                    for dy in range(-3, 4):
                        for dx in range(-3, 4):
                            hit = [(y + dy, x + dx) for y, x in comp
                                   if 0 <= y + dy < FH and 0 <= x + dx < FW and f2[y + dy, x + dx] == f[y, x]]
                            if len(hit) > best:
                                best, cut = len(hit), [int(k2[p]) for p in hit]
                if best >= 0.45 * len(comp) and sum(1 for v in cut if v == C_BODY) >= 0.8 * best:
                    for y, x in comp:
                        cls[y, x] = C_BODY
    # a few pixels on the edge of a step's hair or headwear, beside the clothes, in a colour that part has in neither
    # stand frame but their clothes have (the end of a cape's outline, a collar or pauldron's edge the step followed
    # in), are the clothes'
    for k in (C_HAIR, C_HAT):
        own, cloth = set(), set()
        for c2 in (0, 2):
            own |= set(np.unique(F[c2][C[(r, c2)] == k]).tolist())
            cloth |= set(np.unique(F[c2][C[(r, c2)] == C_BODY]).tolist())
        odd = sorted(cloth - own)
        for c in (1, 3):
            f, cls = F[c], C[(r, c)]
            for comp in components((cls == k) & np.isin(f, odd) & (neighbours(cls == C_BODY) > 0)):
                if len(comp) <= 6:
                    for y, x in comp:
                        cls[y, x] = C_BODY
    # a piece from the chin down, apart from the step's hair or headwear and hardly near where the stand frames show
    # it, is the clothes too: the edge of a cape swung out by the step, drawn in the hair's shades
    for k in (C_HAIR, C_HAT):
        for c in (1, 3):
            ay, ax = A[(r, c)]
            near = np.zeros((FH, FW), bool)
            for c2 in (0, 2):
                by, bx = A[(r, c2)]
                near |= shifted(C[(r, c2)] == k, ay - by, ax - bx)
            for _ in range(2):
                near |= neighbours(near) > 0
            cls = C[(r, c)]
            for comp in components(cls == k):
                if (len(comp) >= 4 and min(y for y, x in comp) >= ay + CHIN
                        and sum(1 for y, x in comp if near[y, x]) <= 0.25 * len(comp)):
                    for y, x in comp:
                        cls[y, x] = C_BODY
    # the hair's outline running along a hat's edge, which a step's art breaks off the rest of the hair (a pixel left
    # out), is taken there for a band inside the hat (tidy): where a stand frame, moved with the head, shows the same
    # colour there as hair, the step's is hair too, or it would blink into the hat at every step (a pixel or two only
    # in a colour the rest of the step's headwear does not use: the hair seen between a headband's tails)
    for c in (1, 3):
        ay, ax = A[(r, c)]
        f, cls = F[c], C[(r, c)]
        back = np.zeros((FH, FW), bool)
        for c2 in (0, 2):
            by, bx = A[(r, c2)]
            f2, k2 = F[c2], C[(r, c2)]
            for y, x in zip(*np.nonzero(cls == C_HAT)):
                y2, x2 = y - (ay - by), x - (ax - bx)
                if 0 <= y2 < FH and 0 <= x2 < FW and f2[y2, x2] == f[y, x] and k2[y2, x2] == C_HAIR:
                    back[y, x] = True
        rest = set(np.unique(f[(cls == C_HAT) & ~back]).tolist())
        for comp in components(back):
            if len(comp) >= 3 or not {int(f[y, x]) for y, x in comp} & rest:
                for y, x in comp:
                    cls[y, x] = C_HAIR
    # so too the edge of a pauldron, collar or cape a step's headwear ran into (a pixel or two where they meet), and a
    # hood's hem the stand frames left to the clothes: where both stand frames, moved with the head, show the same
    # colour there as clothes, the step's is clothes, or it would blink into the hat at every step
    for c in (1, 3):
        ay, ax = A[(r, c)]
        f, cls = F[c], C[(r, c)]
        ys, xs = np.nonzero(cls == C_HAT)
        ok = np.ones(len(ys), bool)
        for c2 in (0, 2):
            by, bx = A[(r, c2)]
            y2, x2 = ys - (ay - by), xs - (ax - bx)
            inside = (y2 >= 0) & (y2 < FH) & (x2 >= 0) & (x2 < FW)
            y2, x2 = np.clip(y2, 0, FH - 1), np.clip(x2, 0, FW - 1)
            ok &= inside & (F[c2][y2, x2] == f[ys, xs]) & (C[(r, c2)][y2, x2] == C_BODY)
        cls[ys[ok], xs[ok]] = C_BODY


def carry_tail(K, F, A, r, shared=()):
    """The frames of one facing show the same hair: a tail or braid hanging below the chin that one frame cut as
    hair (its highlight running unbroken down it) is looked for in the others, where a step breaks the highlight up,
    in the same place (give or take a pixel of swing) and the same colours, joined to their hair. Only the colours
    the hair shows above the chin are carried: a bow or brooch a frame's hair ran into stays with the clothes. Nor
    is a light colour the clothes share: a frame that did not take it below the chin was kept from a leak."""
    tails, above = {}, set()
    for c in K:
        ay, ax = A[(r, c)]
        # only what hangs from the hair, or from under the headwear (the nape between a bandana's tails): a piece on
        # its own below the chin is a cape's edge a step took in
        joined = np.zeros((FH, FW), bool)
        by_hat = neighbours(K[c] == C_HAT) > 0
        for comp in components(K[c] == C_HAIR):
            if min(y for y, x in comp) <= ay + CHIN or any(by_hat[y, x] for y, x in comp):
                for y, x in comp:
                    joined[y, x] = True
        tails[c] = (YS > ay + CHIN) & joined
        above |= {int(v) for v in np.unique(F[c][(YS <= ay + CHIN) & (K[c] == C_HAIR)])}
    b = max(K, key=lambda c: int(tails[c].sum()))
    nb = int(tails[b].sum())
    if nb < 8:
        return
    cols = {int(v) for v in np.unique(F[b][tails[b]])} & (above | {int(OUT_P)})
    light = np.array(sorted(v for v in cols if v in shared and not is_dark(v)), np.int64)
    cols = np.array(sorted(v for v in cols if v not in shared or is_dark(v)), np.int64)
    by, bx = A[(r, b)]
    ys0, xs0 = np.nonzero(tails[b])
    for c in K:
        if c == b:
            continue
        ay, ax = A[(r, c)]
        ys, xs = ys0 + ay - by, xs0 + ax - bx
        ok = (ys >= 0) & (ys < FH) & (xs >= 0) & (xs < FW)
        t = np.zeros((FH, FW), bool)
        t[ys[ok], xs[ok]] = True
        k, f = K[c], F[c]
        hair = k == C_HAIR
        miss = t & ~hair & ~(neighbours(hair) > 0)      # what this frame lacks of the tail, beyond a pixel's swing
        nm, n = int(miss.sum()), int(tails[c].sum())
        if nm < 8 and n >= 0.6 * nb:
            continue
        t |= neighbours(t) > 0
        # from the chin row: a tail hanging from the nape crosses it, and a step that cut it there with the collar
        # would leave the rest of the tail cut off from its hair
        cand = t & (YS >= ay + CHIN) & (k == C_BODY) & np.isin(f, cols) & ~np.isin(f, SKIN_P)
        grown = np.zeros_like(cand)
        q = deque(zip(*np.nonzero(k == C_HAIR)))
        while q:
            y, x = q.popleft()
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < FH and 0 <= nx < FW and cand[ny, nx] and not grown[ny, nx]:
                    grown[ny, nx] = True
                    q.append((ny, nx))
        if grown.any() and len(light):
            # ...and the light shade it shares with the clothes, between the tail's pixels found
            mid = t & (YS > ay + CHIN) & (k == C_BODY) & np.isin(f, light) & ~grown
            for _ in range(2):
                add = mid & (neighbours4(grown) >= 2)
                grown |= add
                mid &= ~add
        got = int((grown & (neighbours(miss) + miss > 0)).sum())
        # a step with none of the tail a stand frame has has it behind the step's body, narrower: less of it found
        # in its place will do (but a tail only a step shows is no surer than the stands that lack it)
        need = 0.4 if n == 0 and b in (0, 2) and c in (1, 3) else 0.6
        if (n + grown.sum() >= 0.6 * nb or (nm >= 8 and got >= need * nm)) and grown.sum() <= nb:
            k[grown] = C_HAIR


LOCK_TIP = 16       # the most pixels of a lock's tip below the chin line lock_tips gives back to the hair, a frame


def lock_tips(K, F, A, r, shared=()):
    """A lock hanging past the chin (in front of the shoulder seen from the side, over it from the front) is hair,
    though everything below the chin line was cut as clothes: what of it lies there, hanging from the hair or from
    under the chin (a lock on the far side of the face shows there, cut off from the rest of the hair; two rows
    or more, three pixels or more (fewer would be a speck in the hair) and no more than LOCK_TIP pixels a frame: a
    row along the hair is a collar's edge, more is a cape or a scarf) in the shades the hair is drawn in above the
    chin, goes back to the hair, with what of it lies on the row above the chin line. Not its pixels in a colour the
    hair shares with the clothes or the clothes use anywhere else in the facing (a collar's outline in the hair's
    darkest shade stays the collar's; a white dress's neckline under white hair, cut off from the rest of the dress
    by another shade, stays the dress's), nor in one the hair holds only a few pixels of, the head holds (the chin's
    outline) or the face holds a quarter as much of as the hair does (a beard's shades). A lock's end of a pixel or
    two just showing under the chin stays with the clothes (in the hair it would be a speck), and so does a step's
    tip where it lies: the clothes keep it in every walk frame. Returns the pixels given back, by frame."""
    hair, head, face, tips = Counter(), Counter(), Counter(), {}
    for c in K:
        ay, ax = A[(r, c)]
        hair.update(F[c][(YS <= ay + CHIN) & (K[c] == C_HAIR)].tolist())
        head.update(F[c][K[c] == C_HEAD].tolist())
        face.update(F[c][K[c] == C_FACE].tolist())
    hcols = {int(v) for v, n in hair.items() if n >= 3 * len(K) and head[v] < 2 and n >= 4 * face[v]}
    hcols -= {int(v) for v in shared} | {int(v) for v in SKIN_P} | {int(BG_P)}
    if not hcols:
        return tips
    def grow(c, cols):
        ay, ax = A[(r, c)]
        k, f = K[c], F[c]
        m = (k == C_BODY) & (YS >= ay + CHIN) & np.isin(f, cols)
        got = np.zeros_like(m)
        q = deque(zip(*np.nonzero((k == C_HAIR) | ((k == C_HEAD) & (YS <= ay + CHIN)))))
        while q:
            y, x = q.popleft()
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < FH and 0 <= nx < FW and m[ny, nx] and not got[ny, nx]:
                    got[ny, nx] = True
                    q.append((ny, nx))
        return got
    cols = np.array(sorted(hcols), np.int64)

    def beside(t):
        out = t.copy()
        for dy, dx in N8:
            out[max(dy, 0):FH + min(dy, 0), max(dx, 0):FW + min(dx, 0)] |= t[max(-dy, 0):FH + min(-dy, 0),
                                                                             max(-dx, 0):FW + min(-dx, 0)]
        return out
    cand, clothes, ends = {}, set(), set()
    for c in K:
        k, f = K[c], F[c]
        ay, ax = A[(r, c)]
        cand[c], t = [], np.zeros((FH, FW), bool)
        for comp in components(grow(c, cols)):
            if len(comp) <= 2:
                ends |= {(y - ay, x - ax) for y, x in comp}
            elif len(comp) <= LOCK_TIP and len({y for y, x in comp}) >= 2:
                cand[c].append(comp)
            else:
                continue
            for y, x in comp:
                t[y, x] = True
        # the clothes' own use of a colour: anywhere the clothes are but in or beside a lock's tip or end
        clothes |= {int(v) for v in np.unique(f[(k == C_BODY) & np.isin(f, cols) & ~beside(t)])}
    for c in K:
        k, f = K[c], F[c]
        ay, ax = A[(r, c)]
        m = np.zeros((FH, FW), bool)
        for comp in cand[c]:
            for y, x in comp:
                if int(f[y, x]) not in clothes and (y - ay, x - ax) not in ends:
                    m[y, x] = True
        for comp in components(m):
            if len(comp) < 3 or len({y for y, x in comp}) < 2:
                continue
            got = np.zeros((FH, FW), bool)
            for y, x in comp:
                got[y, x] = True
            # ...and the lock's pixels on the row above the chin line, which the cut gave the clothes as well
            own = ~np.isin(f, np.array(sorted(clothes), np.int64))
            got |= beside(got) & (k == C_BODY) & (YS == ay + CHIN - 1) & np.isin(f, cols) & own
            K[c][got] = C_HAIR
            tips[c] = tips.get(c, np.zeros((FH, FW), bool)) | got
    return tips


def forced_body(cls, f):
    """Colours overrides.json gives as clothes ("body") stay clothes around the head too: a high collar standing
    beside the face, ringed by hair, would otherwise go with the hair. A piece in those colours that the cut left
    in the hair goes back to the body when it touches the body. A piece only in near-black shades can be the
    hair's own outline, so it goes back only when it lies along the body (half its pixels touch it), not when
    it hangs off the hair and meets the collar at one end."""
    if not len(FORCED_BODY[0]):
        return cls
    cand = (cls == C_HAIR) & np.isin(f, FORCED_BODY[0])
    for comp in components(cand):
        touch = sum(any(0 <= y + dy < FH and 0 <= x + dx < FW and cls[y + dy, x + dx] == C_BODY for dy, dx in N4)
                    for y, x in comp)
        dark = all(max(unpack(f[y, x])) <= 64 for y, x in comp)
        if touch and (not dark or 2 * touch >= len(comp)):
            for y, x in comp:
                cls[y, x] = C_BODY
    return cls


def forced_face(cls, f, ay, ax, r):
    """Colours overrides.json gives as the face's ("face"): an eyepatch, or eyelashes drawn in the hair's black.
    Around the eyes (the face's rows, a little wider than the face) they are the face, whatever the cut said."""
    if not len(FORCED_FACE[0]) or r == UP:
        return cls
    x0, x1 = face_window(r, ax)
    band = (YS >= ay - FACE_UP - 2) & (YS <= ay + FACE_DOWN + 1) & (XS >= x0 - 2) & (XS <= x1 + 2)
    cls[band & np.isin(f, FORCED_FACE[0]) & np.isin(cls, (C_HAIR, C_HAT, C_HEAD))] = C_FACE
    return cls


def eye_boxes(r, ax):
    """The columns of each eye, as nearly every sheet draws it, on the rows ay-2..ay+1."""
    if r == DOWN:
        return ((ax - 4, ax - 2), (ax + 2, ax + 4))
    if r == LEFT:
        return ((ax, ax + 2),)
    return ((ax - 2, ax),)


def open_eyes(cls, f, ay, ax, r, kind=None):
    """An eye drawn in the hair's shades (the lashes and the pupil in its darkest brown or black, the white in its
    silver) where the hair covers the temples touches the hair, and was cut with it: on another hair the eye is a
    white speck, and the hair carries a pair of pupils onto every face. What of the hair or hat lies inside an eye's
    box, joined to the face pixels there, is the eye (if the eye shows at all: a fringe over it leaves none). Not
    the pieces of a small headpiece (goggles over the eyes)."""
    if r == UP:
        return cls
    take = (C_HAIR,) if kind == "small" else (C_HAIR, C_HAT)
    for x0, x1 in eye_boxes(r, ax):
        box = (YS >= ay - 2) & (YS <= ay + 1) & (XS >= x0) & (XS <= x1)
        grown = box & (cls == C_FACE)
        if not grown.any():
            continue
        free = box & np.isin(cls, take)
        while True:
            nxt = grown | (free & (neighbours4(grown) > 0))
            if nxt.sum() == grown.sum():
                break
            grown = nxt
        cls[grown & free] = C_FACE
    # the eye's own dark lines (a lash's end at the corner, the inner corner's tick, the pupil's rim) in the outline
    # purple or another dark colour of the face, left with the head because the head's outline is drawn in it: on
    # another head that eye lacks its corner, and this head draws a stray dark pixel beside every other face's eye.
    # What of the head is in such a colour inside an eye's box (a column wider on each side), joined to the eye, is
    # the eye's. Not a skin shade or a light: the cheek's shine beside the eye is the head's.
    held = cls == C_FACE
    dark = {int(v) for v in f[held].tolist() if sum(unpack(v)) < 300} - {int(v) for v in SKIN_P.tolist()}
    dark.add(int(OUT_P))
    for x0, x1 in eye_boxes(r, ax):
        box = (YS >= ay - 2) & (YS <= ay + 1) & (XS >= x0 - 1) & (XS <= x1 + 1)
        grown = box & held
        if not grown.any():
            continue
        free = box & (cls == C_HEAD) & np.isin(f, list(dark))
        while True:
            nxt = grown | (free & (neighbours4(grown) > 0))
            if nxt.sum() == grown.sum():
                break
            grown = nxt
        cls[grown & free] = C_FACE
    return cls


def peel_face(cls, f, ay, ax, r):
    """A piece of the face apart from the eyes and the mouth that touches the hair or hat (the tip of a strand
    between the eyes, a sideburn beside the eye seen from the side, a jewel of a tiara, a clip) is theirs: as the
    face's it floats on the forehead or the cheek under another hair. Not one in a colour the face draws round its
    eyes or mouth (the arms of glasses, the end of a moustache), in skin, or one overrides.json gives the face."""
    if r == UP:
        return cls
    keep = YS >= ay + 2
    box = np.zeros(cls.shape, bool)
    for x0, x1 in eye_boxes(r, ax):
        box |= (YS >= ay - 2) & (YS <= ay + 1) & (XS >= x0) & (XS <= x1)
    keep |= box
    held = np.zeros(cls.shape, bool)
    lone = []
    for comp in components(cls == C_FACE):
        if any(keep[y, x] for y, x in comp):
            held[tuple(np.array(comp).T)] = True
        else:
            lone.append(comp)
    if not lone:
        return cls
    drawn = set(f[held & ~box].tolist()) | set(SKIN_P.tolist()) | set(FORCED_FACE[0].tolist())
    for comp in lone:
        if any(int(f[y, x]) in drawn for y, x in comp):
            continue
        votes = Counter(int(cls[y + dy, x + dx]) for y, x in comp for dy, dx in N8
                        if 0 <= y + dy < FH and 0 <= x + dx < FW and cls[y + dy, x + dx] in (C_HAIR, C_HAT))
        if votes:
            best = votes.most_common(1)[0][0]
            for y, x in comp:
                cls[y, x] = best
    return cls


def face_marks(cls, f, ay, ax, r):
    """A small piece of the hair on the face, ringed by skin, down to the chin (a mouth and the chin's ticks drawn in
    the hair's dark brown, a moustache apart from the hair) is the face's: as the hair's it draws that mouth on every
    face. (The cut's own rule stops above the mouth.)"""
    if r == UP:
        return cls
    op = f != BG_P
    cx0, cx1 = face_core(r, ax)
    box = (YS >= ay - FACE_UP - 1) & (YS <= ay + CHIN) & (XS >= cx0) & (XS <= cx1)
    for comp in components(cls == C_HAIR):
        if len(comp) > 16 or not all(box[y, x] for y, x in comp):
            continue
        inside = set(comp)
        ring, air = Counter(), 0
        for y, x in comp:
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < FH and 0 <= nx < FW) or not op[ny, nx]:
                    air += 1
                elif (ny, nx) not in inside:
                    ring[int(cls[ny, nx])] += 1
        tot = sum(ring.values())
        if not air and tot and ring[C_HEAD] + ring[C_FACE] >= 0.75 * tot:
            for y, x in comp:
                cls[y, x] = C_FACE
    return cls


def face_crumbs(cls, f, ay, ax, r):
    """A piece of the face of a pixel or two, away from the eyes, that touches a pixel of its own colour in another
    part: the top of a collar's outline under the jaw, a lock's dark edge beside the cheek, a fringe's shade between
    its strands, a shine on a lock by the jaw. The face's colours took it, but it is drawn as part of that other
    piece, and as the face's it is a stray mark on every other head. It goes to the part it touches. A blush, a
    brow or a mouth's tick drawn on its own stays the face's."""
    if r == UP:
        return cls
    box = np.zeros(cls.shape, bool)
    for x0, x1 in eye_boxes(r, ax):
        box |= (YS >= ay - 2) & (YS <= ay + 1) & (XS >= x0) & (XS <= x1)
    for comp in components(cls == C_FACE):
        if len(comp) > 2 or any(box[y, x] for y, x in comp):
            continue
        votes = Counter()
        for y, x in comp:
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < FH and 0 <= nx < FW and cls[ny, nx] not in (0, C_FACE) and f[ny, nx] == f[y, x]:
                    votes[int(cls[ny, nx])] += 1
        if votes:
            best = votes.most_common(1)[0][0]
            for y, x in comp:
                cls[y, x] = best
    return cls


def face_strays(cls, f, ay, ax, r, plain=None):
    """A piece of the face of a pixel or two, away from the eyes, that is no mark on it: one on the head's edge,
    touching the backdrop (the outline at a brow, nose, cheek or chin seen from the side), one out past the eye and
    mouth columns (the light on an ear, a collar's tip beside the jaw), one the clothes hold more than the head does
    (a collar's tip under the jaw), or one the hair or a hat holds on most sides (a fringe's dark tip at the brow, a
    circlet's band glimpsed between strands). The face's colours took it, but as the face's it lands on every other head
    as a stray mark, and the head it came from loses a pixel of its edge. It goes back to what the cut took it for
    before the face's colours claimed it (plain: the classes without them), when it touches that; else to what holds
    it most, the head before the clothes, the hair or a hat. A blush, a brow, a shine or a mouth's tick inside the
    face stays the face's."""
    if r == UP:
        return cls
    op = f != BG_P
    cx0, cx1 = face_core(r, ax)
    box = np.zeros(cls.shape, bool)
    for x0, x1 in eye_boxes(r, ax):
        box |= (YS >= ay - 2) & (YS <= ay + 1) & (XS >= x0) & (XS <= x1)
    rank = {C_HEAD: 4, C_BODY: 3, C_HAIR: 2, C_HAT: 1}
    for comp in components(cls == C_FACE):
        if len(comp) > 2 or any(box[y, x] for y, x in comp):
            continue
        votes, edge = Counter(), False
        for y, x in comp:
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < FH and 0 <= nx < FW):
                    continue
                if not op[ny, nx]:
                    edge |= dy == 0 or dx == 0
                elif int(cls[ny, nx]) in rank:
                    votes[int(cls[ny, nx])] += 1
        if not votes:
            continue
        was = {int(plain[y, x]) for y, x in comp} if plain is not None else set()
        best = was.pop() if len(was) == 1 and next(iter(was)) in votes else max(votes, key=lambda k: (votes[k], rank[k]))
        held = best in (C_HAIR, C_HAT) and 2 * votes[best] > sum(votes.values())
        if edge or not all(cx0 <= x <= cx1 for y, x in comp) or best == C_BODY or held:
            for y, x in comp:
                cls[y, x] = best
    return cls


def geo_floor(P, A, roles, kind, shared):
    """The brim line of a hat drawn in the hair's own material: the median lowest hat row (from the eye line)
    in the facings where the face shows, or None when the sheet has no such hat."""
    geo_c = np.array([c for c, v in roles.items() if v == "geo"], np.int64)
    if not len(geo_c):
        return None
    GEO_FLOOR[0] = None
    rows = []
    for r in (DOWN, LEFT, RIGHT):
        for c in range(COLS):
            ay, ax = A[(r, c)]
            f = pframe(P, r, c)
            k = classify_frame(f, r, ay, ax, roles, kind, shared)
            hat = (k == C_HAT) & np.isin(f, geo_c)
            if hat.any():
                rows.append(int(np.nonzero(hat.any(1))[0].max()) - ay)
    return int(np.median(rows)) if rows else None


def neighbours4(mask):
    """How many of each pixel's 4 neighbours are in the mask."""
    p = np.pad(mask.astype(np.int64), 1)
    return sum(p[1 + dy:1 + dy + FH, 1 + dx:1 + dx + FW] for dy, dx in N4)


def neighbours(mask):
    """How many of each pixel's 8 neighbours are in the mask."""
    p = np.pad(mask.astype(np.int64), 1)
    return sum(p[1 + dy:1 + dy + FH, 1 + dx:1 + dx + FW] for dy, dx in N8)


def hat_quality(C):
    """How believable the hat/hair split is, over the first frame of each facing. Returns
    (hat px per frame, share of hat px that are interior, share of px swallowed by the other class,
    the weakest facing's largest-piece share, the weakest facing's hat px, the weakest facing's interior share)."""
    hat_n = inner = swallowed = 0
    share, counts, inners = [], [], []
    for r in range(ROWS):
        k = C[(r, 0)]
        hat, hair = k == C_HAT, k == C_HAIR
        n = int(hat.sum())
        i = int((hat & (neighbours(hat) >= 6)).sum())
        hat_n += n
        inner += i
        swallowed += int((hair & (neighbours(hat) >= 5)).sum()) + int((hat & (neighbours(hair) >= 5)).sum())
        counts.append(n)
        inners.append(i / max(n, 1))
        share.append(max(len(c) for c in components(hat)) / n if n else 0.0)
    return hat_n / ROWS, inner / max(hat_n, 1), swallowed / max(hat_n, 1), min(share), min(counts), min(inners)


def piece_shades(C, P):
    """A band, bow or tiara's own outline or glint left in the hair: a hair colour lying almost only against the
    piece, of the piece's colour family or nearer its colours than the hair's. Returns the set of colours."""
    import hatsplit
    tot, near, hat_cols, core = Counter(), Counter(), Counter(), Counter()
    for (r, c), k in C.items():
        f = pframe(P, r, c)
        hat, hair = k == C_HAT, k == C_HAIR
        adj = neighbours(hat) > 0
        tot += count(f[hair])
        near += count(f[hair & adj])
        hat_cols += count(f[hat])
        core += count(f[hair & ~adj])
    hat_rgb = [unpack(c) for c, n in hat_cols.items() if n >= 4]
    if not hat_rgb:
        return set()
    hat_fam = {hatsplit.family(c) for c in hat_rgb}

    def dist(c, cols):
        return min((sum((a - b) ** 2 for a, b in zip(unpack(c), q)) for q in cols), default=1 << 30)

    take = set()
    for c, n in tot.items():
        if n < 4 or c in DARK_SKIN or c in set(SKIN_P.tolist()):
            continue
        share = near[c] / n
        if n - near[c] > 16 or share < 0.75:
            continue
        core_rgb = [unpack(o) for o, m in core.items() if m >= 8 and o != c]        # the hair's other shades
        fam = hatsplit.family(unpack(c))
        core_fam = {hatsplit.family(o) for o in core_rgb}
        if share >= 0.95 or (fam in hat_fam and fam not in core_fam) or dist(c, hat_rgb) < dist(c, core_rgb):
            take.add(int(c))
    return take


def absorb_piece_shades(C, P, take):
    """Give the piece the pixels of its shades (take) that join it, frame by frame."""
    cols = np.array(sorted(take), np.int64)
    for (r, c), k in C.items():
        grow = (k == C_HAIR) & np.isin(pframe(P, r, c), cols)
        cur = k == C_HAT
        while True:
            new = grow & (neighbours(cur) > 0) & ~cur
            if not new.any():
                break
            cur |= new
        k[cur & grow] = C_HAT


CLOTH_LOW = 3       # rows below the eye line from which a speck of the clothes in the hair is the clothes'


def cloth_in_hair(C, P, A):
    """The clothes seen between the strands of long hair, low on the head (the red of a dress between the locks over
    a shoulder) and cut with the hair: a colour the hair has a few pixels of in the whole sheet, nearly all low, never
    above the eyes, that the clothes have twenty times as many of, is the clothes' there, where it touches them. Left
    with the hair, worn on another body it is a speck of this sheet's dress at the hair's edge, dyed with the hair.
    (A ribbon or a tie in a cloth colour is a bigger share of what the hair has of it, or ties the hair above the
    eyes.) Returns the colours."""
    hair_n, body_n, low_n, high_n = Counter(), Counter(), Counter(), Counter()
    for (r, c), k in C.items():
        ay, ax = A[(r, c)]
        f = pframe(P, r, c)
        hk = k == C_HAIR
        hair_n += count(f[hk])
        body_n += count(f[k == C_BODY])
        low_n += count(f[hk & (YS >= ay + CLOTH_LOW)])
        high_n += count(f[hk & (YS <= ay)])
    fixed = set(SKIN_P.tolist()) | {int(OUT_P), int(OUT2_P)}
    cloth = [v for v, n in hair_n.items() if v not in fixed and n <= 64 and body_n[v] >= 20 * n
             and low_n[v] >= 0.6 * n and not high_n[v]]
    if not cloth:
        return []
    cols = np.array(cloth, np.int64)
    for (r, c), k in C.items():
        ay, ax = A[(r, c)]
        grow = (k == C_HAIR) & np.isin(pframe(P, r, c), cols) & (YS >= ay + CLOTH_LOW)
        while True:
            new = grow & (neighbours4(k == C_BODY) > 0)
            if not new.any():
                break
            k[new] = C_BODY
            grow &= ~new
    return ["#%06x" % v for v in sorted(cloth)]


def classify_sheet(name, a, A):
    """({(row, col): class map}, info) for a sheet (RGB array a, anchors A).

    A sheet that claims headwear is checked after cutting. If what was found is scraps or
    outlines, the sheet has no real hat (the name is wrong) and everything on the head is hair.
    If the hat and the hair come out tangled (they share their shades), they are kept together as
    one piece of headwear that covers the hair, which is whole and usable; a clean split gives a hat."""
    P = pack(a)
    stats = colour_stats(P, A)
    crown, nape, head, core, body = stats
    stem0 = name[:-4] if name.endswith(".png") else name
    roles, kind = colour_roles(name, stats, P, A, overrides().get(stem0) if stem0 != "_about" else None)
    tot = sum(head[c] for c in roles) or 1
    EYE_COLS.clear()
    for c in roles:
        h, l, sat = hls(unpack(c))
        if l > 0.88 and sat < 0.25 and head[c] < 0.08 * tot:
            EYE_COLS.add(int(c))
    FRONT_CLOTH[0] = {int(c) for c in body if body[c] >= 8 and body[c] > 0.5 * head.get(c, 0)}
    # a shine is the eye-white near-white or a pale tone just off the lightest skin, never on the back of the head
    SHINE_COLS[0] = {}
    for c in sorted(np.unique(P).tolist(), key=lambda c: c != EYE_WHITE):      # the near-white first: a pale
        c = int(c)                                                            # tone beside it may lean on it
        if crown.get(c, 0) + nape.get(c, 0) >= 4:
            continue
        if c == EYE_WHITE:
            SHINE_COLS[0][c] = 0.15
        else:
            rgb = unpack(c)
            if hls(rgb)[1] > 0.85 and max(abs(int(v) - w) for v, w in zip(rgb, SKIN0)) <= 24:
                SHINE_COLS[0][c] = 0.4
    stem = name[:-4] if name.endswith(".png") else name
    forced = overrides().get(stem) if stem != "_about" else None
    FORCED_FLOOR[0] = forced.get("floor") if forced else None
    EXACT_SMALL[0] = bool(forced and forced.get("kind") == "small" and forced.get("hat") and not forced.get("hair"))
    FORCED_BODY[0] = np.array([int(c.lstrip("#"), 16) for c in (forced or {}).get("body", [])], np.int64)
    FORCED_HAT[0] = np.array([int(c.lstrip("#"), 16) for c in (forced or {}).get("hat", [])], np.int64)
    FORCED_FACE[0] = np.array([int(c.lstrip("#"), 16) for c in (forced or {}).get("face", [])], np.int64)
    NOFOLLOW[0] = bool(forced and forced.get("nofollow"))
    NOTIPS[0] = bool(forced and forced.get("notips"))
    BACK_FLOOR[0] = forced.get("backfloor") if forced else None
    HAIR_FLOOR[0] = forced.get("hairfloor") if forced else None
    note = None
    if forced is not None:
        if "kind" in forced:
            fk = forced["kind"]
            note = "override: " + str(fk)
            if fk is None:
                roles, kind = {c: "hair" for c in roles}, None
            else:
                roles, kind = colour_roles(name, stats, P, A, forced)
        elif kind is not None or forced.get("body"):
            note = "override: colours"
    why = WHY[0]
    C, leaks = run_sheet(P, A, roles, kind, core)
    if kind is not None and (forced is None or not ({"hat", "geo", "nogate"} & set(forced))):
        per, inner, swallowed, share, least, least_inner = hat_quality(C)
        front_n = int((C[(DOWN, 0)] == C_HAT).sum())
        if kind == "small":
            seen = [max(len(c) for c in components(C[(r, 0)] == C_HAT)) / (C[(r, 0)] == C_HAT).sum()
                    for r in range(ROWS) if (C[(r, 0)] == C_HAT).sum() >= 6]
            if per < 6 or min(seen or [0]) < 0.6 or front_n < 10:
                # jewels without their crown, or a few stray pixels: leave them in the hair
                roles, kind = {c: "hair" for c in roles}, None
                note = "headwear found only as scattered bits (%d px a frame): left in the hair" % per
                C, leaks = run_sheet(P, A, roles, kind, core)
        elif per < 25 or inner < 0.2:
            roles, kind = {c: "hair" for c in roles}, None
            note = "no real headwear found (%d px a frame, %d%% of it solid): all hair" % (per, inner * 100)
            C, leaks = run_sheet(P, A, roles, kind, core)
    elif kind == "small" and max(int((C[(r, 0)] == C_HAT).sum()) for r in (DOWN, UP)) < SMALL_MIN:
        # a piece overrides.json names that is too small to wear on its own (a tiara's jewel under the fringe):
        # it stays with the hair it was drawn in, and off the face
        for k in C.values():
            k[k == C_HAT] = C_HAIR
        kind = None
        note = "override: the headwear is too small to wear (a jewel): left in the hair"
    take = piece_shades(C, P) if kind == "small" else set()
    if take:
        absorb_piece_shades(C, P, take)
    cloth = cloth_in_hair(C, P, A)
    lost = total = hairlow = 0
    n = Counter()
    for (r, c), k in C.items():
        ay, ax = A[(r, c)]
        f = pframe(P, r, c)
        low = (YS > ay + CHIN) & (f != BG_P)
        total += low.sum()
        lost += (low & (k != C_BODY)).sum()
        if r == DOWN:
            hairlow += (low & (k == C_HAIR)).sum()
        for cid in (C_HAIR, C_HAT, C_FACE, C_HEAD):
            n[cid] += int((k == cid).sum())
    info = {"kind": kind, "roles": Counter(roles.values()), "leaks": leaks, "note": note, "why": why,
            "body_lost": float(lost / max(total, 1)), "front_hair_below_chin": float(hairlow / max(total / 4, 1)),
            "hair_px": n[C_HAIR] / 16, "hat_px": n[C_HAT] / 16,
            "covers": n[C_HAT] > 0 and n[C_HAIR] / 16 < 6, "bald": "Bald" in name}
    if take:
        info["piece_shades"] = ["#%06x" % c for c in sorted(take)]
    if cloth:
        info["cloth_in_hair"] = cloth
    return C, info
