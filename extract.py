#!/usr/bin/env python3
"""Cut the CharSprites v4 adult human sheets into modular parts.

    python extract.py              # rebuild parts/ from ../CharSprites v4/Adult Humans
    python extract.py --qa 40      # also write segmentation previews of 40 sheets to qa/

Every source sheet that uses the standard RTP skin ramp is cut into five parts:

    body   everything below the chin (clothes, arms, legs, neck), in the sheet's own position
    head   the skin of the head (face, ears)
    face   the features drawn on the face (eyes, brows, lashes, mouth marks)
    hair   the hair and anything worn in it (ribbons, clips, beards)
    hat    headwear, for sheets whose name says they wear some (Hat, Cap, Hood, Helmet...)

How it works
------------
1.  Anchor. Every face in this style is drawn on the same template, so a small
    template of skin and outline pixels around the eyes (learned from the sheets
    themselves) is matched in each frame. The match is the eye line: a fixed point
    that lines heads up with each other and with bodies. Anchors are cached in
    anchors_cache.json.
2.  Classes. segment.py decides which part every pixel belongs to (see its
    docstring): hat or hair by where a colour sits on the back of the head, the
    face, hair followed below the chin, and a clean-up of specks. Sheets whose
    names say the wrong thing about their headwear are fixed in overrides.json.
3.  Rebuilding. What hair or a hat hid of a body is rebuilt (rebuild_body), and
    every head is made whole on a shared skull (make_skull).
4.  Parts. Head-space parts (head, face, hair, hat) are moved so their anchor sits
    on a shared canonical anchor, in a padded 48x64 frame. Bodies stay where they
    were drawn and remember their anchors, so any head lands on any body.
5.  Gates. Fragments are dropped instead of kept, and recolours of the same
    shape are merged. parts/index.json reports every decision.

    python extract.py --debug NAME ...   # qa/debug.png: how matching sheets are cut
"""
import argparse
import hashlib
import os
import re
import sys
from collections import Counter, deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from modcommon import (BG, C_BODY, C_FACE, C_HAIR, C_HAT, C_HEAD, C_NONE, COLS, DOWN, FH, FW, HEAD_SPACE,
                       INDEX, LEFT, OUTLINE, PAD_TOP, PAD_X, PARTS, PH, PW, RIGHT, ROOT, ROWS, SHINE, SKIN,
                       SKIN_SET, SOURCE, UP, adjacency, hex_rgb, hls, hue_dist, load_json, lum, ramp_stats, ramps,
                       rgb_hex, save_json)
from segment import CHIN, CLOTH_LOW, N8, NO_TIPS, SMALL_MIN, TIPS, classify_sheet, components, named_hair, overrides


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def frame(a, r, c):
    return a[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW]


def gender_of(name):
    m = re.match(r"^[^-]+-(M|F)-", name)
    return m.group(1) if m else None


def name_words(name):
    stem = name.split("{")[0]
    out = []
    for tok in stem.split("-")[1:]:
        out.append(tok)
    return out


PATCHES = os.path.join(ROOT, "patches")


def apply_patches(stem, g, parts, extras):
    """Redraws: pixels no cut can get right (clothes seen through a slit between two locks, boxed in by hair),
    drawn over the cut part in the part's own colours. patches/<slot>/<gender>/<sheet>.json holds
    {"_note": why, "pixels": [[row, col, y, x, new, was], ...]}: the walk frame, the pixel in that frame of the
    part (head space for the head's parts), its new colour ("#rrggbb", or null to clear it) and the colour the cut
    gave it (null: clear). A body pixel a patch clears is no longer one the rebuild drew (extras["guess"]), so the
    composer does not fill it back in; a hat pixel a patch clears is one the hat no longer hides hair under
    (extras["allow"]), or the hair around what it cleared would be cut to its shape. A pixel the cut no longer gives that colour is left alone and reported, so a patch
    never paints over a cut that has changed under it. A hair patch may also hold "behind": [[row, col, y, x, new],
    ...], hair its own sheet hid behind the head or the body (an elf's ear standing out in front of it, the near
    shoulder or the rear leg a long tail swings in behind in a step): they go to extras["behind"], a layer of their
    own the composer draws only where nothing else is drawn yet, in pieces that join the hair, and must lie where the
    hair itself is clear once the patch's pixels are drawn. The hat pixels a patch draws where the cut left none
    (a band drawn whole under the fringe that hid it) are marked in extras["hat_drawn"] (see join_peeks and
    own_drawn). A body's "positioned_cloth" lists runs [row, col, y, x, [expected colours]] for fabric that shares
    colours with skin or another garment. The guarded pixels form an additional dye ramp without changing the artwork.
    With "positioned_with" naming a slot ("cloth1"), they dye with that slot instead and add no slot of their own
    (shoes drawn in a dress's outline greys): their colours weigh in on its dye (its "dye_weights").
    A hair patch may also hold "under": [[row, col, y, x, new, was], ...], the skin its own sheet shows round the hair
    (extras["under"], see cut_sheet), redrawn where the sheet draws something else there (an eyepatch's strap across
    the forehead under the fringe, which set the eye line above the shade the hair casts on another head): new and
    was a skin colour ("#rrggbb") or null (nothing known); a pixel the cut gives another colour, or the background, is
    left alone and reported.
    Returns the patch files used."""
    used = []
    for slot, img in parts.items():
        path = os.path.join(PATCHES, slot, g, stem + ".json")
        if not os.path.isfile(path):
            continue
        w, h = (FW, FH) if slot == "body" else (PW, PH)
        stale = 0
        patch = load_json(path)
        for r, c, y, x, new, was in patch.get("pixels", []):
            assert 0 <= r < ROWS and 0 <= c < COLS and 0 <= y < h and 0 <= x < w, (path, r, c, y, x)
            px = img[r * h + y, c * w + x]
            now = rgb_hex(px) if px[3] else None
            if now != was:
                stale += 1
                continue
            px[:] = (0, 0, 0, 0) if new is None else hex_rgb(new) + (255,)
            if new is None and slot == "body":
                extras["guess"][r * h + y, c * w + x] = 0
            if new is None and slot == "hat" and extras.get("allow") is not None:
                extras["allow"][r * h + y, c * w + x] = 255
            if slot == "hat" and (was is None or new is None):
                drawn = extras.setdefault("hat_drawn", np.zeros(img.shape[:2], bool))
                drawn[r * h + y, c * w + x] = new is not None
        # (after the redraw: a lock it clears may be drawn behind the head instead)
        if patch.get("behind"):
            assert slot == "hair", path
            back = np.zeros_like(img)
            for r, c, y, x, new in patch["behind"]:
                assert 0 <= r < ROWS and 0 <= c < COLS and 0 <= y < h and 0 <= x < w, (path, r, c, y, x)
                if img[r * h + y, c * w + x, 3]:
                    stale += 1
                    continue
                back[r * h + y, c * w + x] = hex_rgb(new) + (255,)
            extras["behind"] = back
        if patch.get("under"):
            assert slot == "hair", path
            under = extras["under"]
            for r, c, y, x, new, was in patch["under"]:
                assert 0 <= r < ROWS and 0 <= c < COLS and 0 <= y < h and 0 <= x < w, (path, r, c, y, x)
                px = under[r * h + y, c * w + x]
                now = rgb_hex(px) if px[3] == 255 else None if px[3] == 0 else "background"
                if now != was:
                    stale += 1
                    continue
                px[:] = (0, 0, 0, 0) if new is None else hex_rgb(new) + (255,)
        if patch.get("positioned_cloth"):
            assert slot == "body", path
            positions = {}
            for r, c, y, x, colours in patch["positioned_cloth"]:
                assert 0 <= r < ROWS and 0 <= c < COLS and 0 <= y < FH and 0 <= x < x + len(colours) <= FW, path
                py, px = r * FH + y, c * FW + x
                for i, colour in enumerate(colours):
                    pixel = img[py, px + i]
                    if pixel[3] and rgb_hex(pixel) == colour:
                        positions.setdefault(colour, []).append(py * img.shape[1] + px + i)
                    else:
                        stale += 1
            offsets = [i for group in positions.values() for i in group]
            assert len(offsets) == len(set(offsets)), (path, "overlapping positioned cloth")
            if positions:
                colours = sorted(positions, key=lambda c: -sum(hex_rgb(c)))
                extras["positioned_cloth"] = {"colors": colours, "counts": [len(positions[c]) for c in colours],
                                              "positions": [positions[c] for c in colours]}
                if patch.get("positioned_with"):
                    extras["positioned_cloth"]["with"] = patch["positioned_with"]
        if stale:
            print(f"  {os.path.relpath(path, ROOT)}: {stale} pixels no longer as the patch found them, left alone")
        used.append(os.path.relpath(path, PATCHES).replace(os.sep, "/"))
    return used


def clear_under(parts, extras):
    """Mark (alpha 254) the pixels of the hair's under image (extras["under"], see cut_sheet) that are neither skin
    nor the shine and that the sheet's own head and face, as cut and patched, do not draw: pieces the cut first took
    for the head and later gave the hair or the hat, or dropped (a sideburn, the arm of glasses, an earring hanging
    under the hair). They are not what lay under the hair: the composer would fill another head's gap with them,
    unrecoloured (a grey strip at the side of a dark face), and one above the eyes would set the eye line there. In
    the sheet's own look, undyed, they are what the sheet draws where no part does, and only there the composer reads
    them as known (see charmaker's _compose_once). Run after apply_patches. Returns how many it marked."""
    under = extras.get("under")
    if under is None:
        return 0
    drawn = np.zeros(under.shape[:2], bool)
    for slot in ("head", "face"):
        if slot in parts:
            drawn |= parts[slot][..., 3] > 0
    u = under[..., :3].astype(np.int64)
    skin = np.isin(u[..., 0] << 16 | u[..., 1] << 8 | u[..., 2], [a << 16 | b << 8 | c for a, b, c in SKIN + [SHINE]])
    stale = (under[..., 3] == 255) & ~skin & ~drawn
    under[stale, 3] = 254
    return int(stale.sum())


def join_peeks(hat, allow, drawn, rows):
    """A piece of a band its sheet showed only between strands of the fringe (128 in the allow mask, which the
    composer drops on another hairstyle where no hair lies round it) that a hat patch joins to the band it draws whole
    under the fringe (drawn: the pixels the patch drew where the cut left none, touching the piece at a side or a
    corner) is part of a whole band now: on another hairstyle it does not float, so it is no longer marked (255).
    Only in the facings (rows) where its sheet's own hair is drawn over the band (overrides.json "under_own_hair")."""
    op = hat[..., 3] > 0
    for r in rows:
        for c in range(COLS):
            sl = (slice(r * PH, (r + 1) * PH), slice(c * PW, (c + 1) * PW))
            al = allow[sl]
            pk = (al == 128) & op[sl]
            if not pk.any():
                continue
            p = np.pad(drawn[sl] & op[sl], 1)
            near = np.zeros(pk.shape, bool)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    near |= p[1 + dy:1 + dy + pk.shape[0], 1 + dx:1 + dx + pk.shape[1]]
            for comp in components(pk):
                ys, xs = np.array(comp).T
                if near[ys, xs].any():
                    al[ys, xs] = 255


def own_drawn(parts, drawn, a, A, canon):
    """The hat pixels a patch drew where the cut left none (drawn) that the sheet draws its own hair over: the hair
    part is drawn there in the colour the sheet shows (a band drawn whole under the fringe that hid it, not a piece of
    the band the cut had given the hair), as [row, col, y, x]. Under a hat with overrides.json "under_own_hair" the
    composer leaves them out where that sheet's hair is drawn, in those facings."""
    if drawn is None or "hat" not in parts or "hair" not in parts:
        return []
    out = []
    for r in range(ROWS):
        cy, cx = canon[r]
        for c in range(COLS):
            ay, ax = A[(r, c)]
            sl = (slice(r * PH, (r + 1) * PH), slice(c * PW, (c + 1) * PW))
            h, s = parts["hair"][sl], frame(a, r, c)
            ys, xs = np.nonzero(drawn[sl] & (parts["hat"][sl][..., 3] > 0) & (h[..., 3] > 0))
            fy, fx = ys + ay - cy, xs + ax - cx
            ok = (fy >= 0) & (fy < FH) & (fx >= 0) & (fx < FW)
            ys, xs, fy, fx = ys[ok], xs[ok], fy[ok], fx[ok]
            m = (h[ys, xs, :3] == s[fy, fx, :3]).all(-1)
            out += [[r, c, int(y), int(x)] for y, x in zip(ys[m], xs[m])]
    return sorted(out)


NEAR_BG = (3, 5)    # how close (in every channel) a shade of the background green is the background: anywhere / touching it
BLEND_BG = (16, 0.5, 5)  # at the sprite's edge, a shade this close to it, or it mixed with a colour beside that pixel
                         # with at most this much of that colour (within this much in every channel), is a blend into it


def clean_bg(a):
    """The sheet with its stray shades of the background green made the background. Some sheets (most of them
    {Slim}'s) have a pixel or a few one step off it (#84a76a) at the sprite's edge or in a gap between the legs: a
    part would keep them as green specks on any other background."""
    d = np.abs(a - np.array(BG)).max(-1)
    bg = d <= NEAR_BG[0]
    near = d <= NEAR_BG[1]
    while True:
        g = bg.copy()
        g[1:] |= bg[:-1]
        g[:-1] |= bg[1:]
        g[:, 1:] |= bg[:, :-1]
        g[:, :-1] |= bg[:, 1:]
        g &= near
        if (g == bg).all():
            break
        bg = g
    # a pixel at the sprite's edge blended most of the way into the background (the tip of a {Slim} lock, the rim of
    # an {Unknown} armour drawn soft into the green): on any other background it is a green speck at the edge. It is
    # a shade close to the background, or the background mixed with a colour beside it, at most half and half, and
    # the sheet draws its colour nowhere but at the sprite's edge (a green cloth or hood is drawn inside too). A blend
    # two pixels deep is the background once the outer one is
    af = a.astype(float)
    code = a @ np.array([65536, 256, 1])
    H, W = bg.shape
    for _ in range(3):
        g = np.zeros_like(bg)
        g[1:] |= bg[:-1]
        g[:-1] |= bg[1:]
        g[:, 1:] |= bg[:, :-1]
        g[:, :-1] |= bg[:, 1:]
        edge = g & ~bg
        mix = d <= BLEND_BG[0]
        pa, pb = np.pad(af, ((1, 1), (1, 1), (0, 0))), np.pad(bg, 1, constant_values=True)
        for dy, dx in N8:
            n, nbg = pa[1 + dy:1 + dy + H, 1 + dx:1 + dx + W], pb[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
            v = n - np.array(BG)
            den = (v * v).sum(-1)
            t = ((af - np.array(BG)) * v).sum(-1) / np.maximum(den, 1)
            err = np.abs(np.array(BG) + t[..., None] * v - af).max(-1)
            mix |= ~nbg & (den >= 900) & (t > 0) & (t <= BLEND_BG[1]) & (err <= BLEND_BG[2])
        new = edge & (d > NEAR_BG[1]) & mix & ~np.isin(code, code[~bg & ~edge])
        if not new.any():
            break
        bg |= new
    a = a.copy()
    a[bg] = BG
    # a pixel of pure green (no red or blue at all, a colour no sheet draws with) is a slip of the pen: a speck at the
    # hem of a kilt, the tip of a shoe or a sleeve in a step frame only, blinking bright green at every step. On the
    # sprite's edge it is the background; inside it, the colour of most of its neighbours
    for y, x in zip(*np.nonzero((a[..., 0] == 0) & (a[..., 2] == 0) & (a[..., 1] >= 200))):
        nb = [tuple(a[v, u]) for v, u in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1))
              if 0 <= v < a.shape[0] and 0 <= u < a.shape[1] and not (a[v, u, 0] == 0 and a[v, u, 2] == 0)]
        if not nb or tuple(BG) in nb:
            a[y, x] = BG
        else:
            a[y, x] = max(set(nb), key=nb.count)
    # a faint smudge apart from the sprite, drawn in the background green blended toward white or black (a soft
    # brush's trace beside a gown's hem in a step frame): no part of the character. Kept with the clothes, it would be
    # recoloured with them and float as a mark beside another body
    for r in range(ROWS):
        for c in range(COLS):
            f = a[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW]
            pieces = components((f != np.array(BG)).any(-1))
            if len(pieces) < 2:
                continue
            big = max(pieces, key=len)
            for comp in pieces:
                if comp is not big and len(comp) <= SMUDGE_PX and all(bg_tint(f[y, x]) for y, x in comp):
                    for y, x in comp:
                        f[y, x] = BG
    return a


SMUDGE_PX = 12          # the largest smudge of background tints clean_bg takes off


def bg_tint(p):
    """Whether a colour is the background green blended toward white or toward black."""
    bg, p = np.array(BG, float), np.asarray(p, float)
    for to in (np.full(3, 255.0), np.zeros(3)):
        t = (p[1] - bg[1]) / (to[1] - bg[1])
        if 0 < t < 1 and np.abs(bg + t * (to - bg) - p).max() <= 3:
            return True
    return False


def load_sources(folder):
    out, skipped = [], {}
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".png"):
            continue
        im = Image.open(os.path.join(folder, f))
        if im.size != (COLS * FW, ROWS * FH):
            skipped[f] = "not a 128x192 sheet"
            continue
        if "Headless" in f:
            skipped[f] = "headless template"
            continue
        g = gender_of(f)
        if not g:
            skipped[f] = "no M/F in the name"
            continue
        a = clean_bg(np.array(im.convert("RGB")).astype(np.int32))
        flat = set(map(tuple, a.reshape(-1, 3).tolist()))
        if not all(c in flat for c in SKIN[:3]):
            skipped[f] = "does not use the standard skin ramp"
            continue
        out.append((f, g, a))
    return out, skipped


# --------------------------------------------------------------------------
# anchors
# --------------------------------------------------------------------------

WY0, WY1, WX0, WX1 = -6, 6, -7, 8


def classes3(fr):
    """0 other, 1 skin, 2 the shared outline."""
    c = np.zeros(fr.shape[:2], np.int64)
    for s in SKIN:
        c[(fr == s).all(-1)] = 1
    c[(fr == OUTLINE).all(-1)] = 2
    return c


def strict_eye(fr, r):
    """The lower-lash pattern, when it appears exactly once."""
    C = classes3(fr)
    s, o = C == 1, C == 2
    hits = []
    if r == DOWN:
        for y in range(2, 40):
            for x in range(0, FW - 7):
                if o[y, x] and o[y, x + 1] and s[y, x + 2] and s[y, x + 3] and s[y, x + 4] and o[y, x + 5] and o[y, x + 6]:
                    hits.append((y, x + 3))
        if not hits:
            return None
        y = max(h[0] for h in hits)
        hits = [h for h in hits if h[0] == y]
        return hits[0] if len(hits) == 1 else None
    if r == RIGHT:
        p = strict_eye(fr[:, ::-1], LEFT)
        return (p[0], FW - 1 - p[1]) if p else None
    for y in range(2, 40):
        for x in range(1, FW - 1):
            if o[y, x] and o[y, x + 1] and o[y + 1, x - 1] and not o[y + 1, x] and o[y + 2, x - 1] and o[y + 2, x]:
                hits.append((y + 2, x - 1))
    return hits[0] if len(hits) == 1 else None


def learn_templates(sources):
    T = {}
    for r in (DOWN, LEFT, RIGHT):
        acc = np.ones((WY1 - WY0, WX1 - WX0, 3))
        for _, _, a in sources:
            for c in range(COLS):
                fr = frame(a, r, c)
                p = strict_eye(fr, r)
                if not p:
                    continue
                y, x = p
                if y + WY0 < 0 or y + WY1 > FH or x + WX0 < 0 or x + WX1 > FW:
                    continue
                w = classes3(fr)[y + WY0:y + WY1, x + WX0:x + WX1]
                for k in range(3):
                    acc[:, :, k] += w == k
        T[r] = np.log(acc / acc.sum(-1, keepdims=True))
    return T


def tmatch(fr, r, T):
    """(score, (y, x)) of the best template position."""
    C = classes3(fr)
    pad = np.zeros((FH + 20, FW + 20), np.int64)
    pad[10:10 + FH, 10:10 + FW] = C
    win = sliding_window_view(pad, (WY1 - WY0, WX1 - WX0))      # [Y, X, h, w]
    L = T[r]
    sc = (L[..., 0] * (win == 0) + L[..., 1] * (win == 1) + L[..., 2] * (win == 2)).sum((-1, -2))
    # window top-left at pad (Y, X) -> anchor at frame (Y + 10 - 10 - WY0, X - WX0) = (Y - WY0 - 10 + 10 ...)
    ys, xs = np.mgrid[0:sc.shape[0], 0:sc.shape[1]]
    ay, ax = ys - 10 - WY0, xs - 10 - WX0
    ok = (ay >= 2) & (ay < 42) & (ax >= 0) & (ax < FW)
    sc = np.where(ok, sc, -1e9)
    i = np.unravel_index(np.argmax(sc), sc.shape)
    return float(sc[i]), (int(ay[i]), int(ax[i]))


FACE_COLS = np.array(list(SKIN) + [SHINE, OUTLINE])


def register(ref, fr, y, x):
    """The (dy, dx) that best moves the head around (y, x) in ref onto fr. The face decides (its skin, shine and the
    outline around the eyes all bob with the head); the whole head and shoulders only break a tie, or decide when
    little face shows. Long hair swinging and shoulders that stay put must not keep a bobbing head in place."""
    # windows stay 2 px inside the frame so every shift is tried: a head near the top edge must still be able to bob up
    y0, y1, x0, x1 = max(2, y - 16), min(FH - 2, y + CHIN + 2), max(2, x - 13), min(FW - 2, x + 13)
    win = ref[y0:y1, x0:x1]
    fy0, fy1, fx0, fx1 = max(2, y - 7), min(FH - 2, y + 3), max(2, x - 6), min(FW - 2, x + 7)
    fwin = ref[fy0:fy1, fx0:fx1]
    fmask = (fwin[..., None, :] == FACE_COLS[None, None]).all(-1).any(-1)
    if fmask.sum() < 15:
        fmask[:] = False
    best = None
    for dy in (0, 1, -1, 2, -2):
        for dx in (0, 1, -1, 2, -2):
            if y0 + dy < 0 or y1 + dy > FH or x0 + dx < 0 or x1 + dx > FW:
                continue
            other = fr[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            used = (win != BG).any(-1) | (other != BG).any(-1)
            bad = ((win != other).any(-1) & used).sum()
            fbad = ((fr[fy0 + dy:fy1 + dy, fx0 + dx:fx1 + dx] != fwin).any(-1) & fmask).sum()
            if best is None or (fbad, bad) < best[0]:
                best = ((fbad, bad), dy, dx)
    return best[1], best[2]


def find_anchors(a, T):
    """{(row, col): (y, x)} for all 16 frames, or (None, reason)."""
    A, scores = {}, {}
    for r in (DOWN, LEFT, RIGHT):
        res = [tmatch(frame(a, r, c), r, T) for c in range(COLS)]
        ref = max(range(COLS), key=lambda c: res[c][0])
        scores[r] = res[ref][0]
        ry, rx = res[ref][1]
        for c in range(COLS):
            if c == ref:
                A[(r, c)] = (ry, rx)
            else:
                dy, dx = register(frame(a, r, ref), frame(a, r, c), ry, rx)
                A[(r, c)] = (ry + dy, rx + dx)
    if scores[DOWN] < -165:
        return None, "no face found facing down"
    fy, fx = A[(DOWN, 0)]
    if not (8 <= fy <= 25 and 11 <= fx <= 20):
        return None, f"the face found facing down ({fx}, {fy}) is not where a head can be"
    for r in (LEFT, RIGHT):
        if any(abs(A[(r, c)][0] - A[(DOWN, c)][0]) > 1 for c in range(COLS)):
            return None, f"face facing {('left', 'right')[r - 1]} does not line up with the face facing down"
    for c in range(COLS):
        # the back of the head sits where the front was; register the back frames against each other
        A[(UP, c)] = A[(DOWN, c)]
    return A, scores


# --------------------------------------------------------------------------
# pixel classes: see segment.py
# --------------------------------------------------------------------------

def zones(ay):
    ys = np.arange(FH)[:, None] * np.ones((1, FW), int)
    return ys <= ay + CHIN


def nearest_ramp(groups, counts, target):
    def dist(g):
        w = sum(counts.get(c, 1) for c in g)
        m = sum(np.array(c) * counts.get(c, 1) for c in g) / w
        d = m - np.array(target)
        return float((d * d * (2, 4, 3)).sum()) / max(w, 1) ** 0.15
    return min(groups, key=dist)


def akin(a, b):
    """Two colours of one cloth: about the same hue, or both greys (white, grey, black)."""
    ca, cb = max(a) - min(a), max(b) - min(b)
    if ca < 24 or cb < 24:
        return ca < 24 and cb < 24
    d = abs(hls(a)[0] - hls(b)[0])
    return min(d, 1 - d) < 0.07


def steady_rebuild(body, guess, r, A):
    """The walk frames of one facing guess the same hidden clothes. A rebuilt pixel inside the body takes the colour
    another frame shows for real at the same place (aligned by the head's anchor), else the standing frames' guess,
    so the back of a dress does not change colour with each step."""
    fr = [body[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW] for c in range(COLS)]
    gs = [guess[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW] > 0 for c in range(COLS)]
    inner = []
    for f in fr:
        p = np.pad(f[..., 3] > 0, 1)
        inner.append(p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
    was = [f.copy() for f in fr]
    skin = {tuple(c) for c in SKIN}
    for c in range(COLS):
        ay, ax = A[(r, c)]
        for y, x in zip(*np.nonzero(gs[c] & inner[c])):
            votes = Counter()
            for c2 in range(COLS):
                y2, x2 = y + A[(r, c2)][0] - ay, x + A[(r, c2)][1] - ax
                if not (0 <= y2 < FH and 0 <= x2 < FW and inner[c2][y2, x2]):
                    continue
                col = tuple(int(v) for v in was[c2][y2, x2, :3])
                if col in skin and c2 != c:
                    continue                    # a hand swinging past the back
                if not gs[c2][y2, x2]:
                    votes[col] += 8             # another frame shows it for real
                else:
                    votes[col] += 2 if c2 in (0, 2) and c2 != c else 1
            if votes:
                fr[c][y, x, :3] = votes.most_common(1)[0][0]


def steady_stand(body, guess, a, C, r, A):
    """The two standing frames of a facing rebuild the same clothes under the hair: lined up on the head, where the
    sheet's standing frames show the same colour, both class it hair or hat, and one of them rebuilt the pixel, the
    pixel is the same in both. A frame that shows it for real gives it; else the first standing frame's guess, or the
    guess one frame drew where the other left the clothes out (an outline pixel rebuilt in one frame only), so the neck
    does not change between the standing frames under a shorter hairstyle."""
    (ay0, ax0), (ay2, ax2) = A[(r, 0)], A[(r, 2)]
    dy, dx = ay2 - ay0, ax2 - ax0
    b = [body[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW] for c in (0, 2)]
    g = [guess[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW] for c in (0, 2)]
    s = [frame(a, r, c) for c in (0, 2)]
    k = [C[(r, c)] for c in (0, 2)]
    for y, x in zip(*np.nonzero((g[0] > 0) | np.roll(np.roll(g[1] > 0, -dy, 0), -dx, 1))):
        y2, x2 = y + dy, x + dx
        if not (0 <= y2 < FH and 0 <= x2 < FW):
            continue
        p = [(0, y, x), (1, y2, x2)]
        if not all(k[i][yy, xx] in (C_HAIR, C_HAT) for i, yy, xx in p):
            continue
        if (s[0][y, x] != s[1][y2, x2]).any():
            continue
        px = [b[i][yy, xx] for i, yy, xx in p]
        gs = [g[i][yy, xx] > 0 for i, yy, xx in p]
        if (px[0][3] == 0 and px[1][3] == 0) or (px[0][3] and px[1][3] and (px[0][:3] == px[1][:3]).all()):
            continue
        real = [i for i in (0, 1) if not gs[i] and px[i][3]]
        if real:
            src = real[0]
        elif all(gs) and px[0][3] and px[1][3]:
            src = 0
        else:
            src = 0 if px[0][3] else 1     # the frame that rebuilt the pixel; the other left it out
        dst = 1 - src
        _, yy, xx = p[dst]
        b[dst][yy, xx] = px[src]
        g[dst][yy, xx] = 255


def sheet_outlines(C, frs):
    """The outline a sheet draws round each colour of its clothes, from all its frames: {colour: outline}, the
    commonest darker colour on the silhouette just outside it, where the body meets the background (not hair or a
    hat)"""
    pairs = {}
    for key, k in C.items():
        fr, b = frs[key], k == C_BODY
        for y, x in zip(*np.nonzero(b)):
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= y + dy < FH and 0 <= x + dx < FW and k[y + dy, x + dx] != C_NONE:
                    continue
                iy, ix = y - dy, x - dx
                if not (0 <= iy < FH and 0 <= ix < FW and b[iy, ix]):
                    continue
                o, i = tuple(int(v) for v in fr[y, x][:3]), tuple(int(v) for v in fr[iy, ix][:3])
                if hls(i)[1] > hls(o)[1] + 0.04:
                    pairs.setdefault(i, Counter())[o] += 1
    return {i: n.most_common(1)[0][0] for i, n in pairs.items()}


def rebuild_body(body, hole, r, ax, front=None, extent=None, front_guess=None, outlines=None):
    """Fill the part of a body frame that hair or a hat covered (hole), so the clothes are whole.

    Only inside the body's outline: between its pixels on a row, across the body's middle
    (facing down or up), or, seen from behind, where the front view of the same frame has body.
    A hole pixel takes, in this order: the colour mirrored across the body's middle; seen from
    behind, the front view's pixel with small details (buttons, ties, emblems) replaced by the
    row's main cloth colour; the nearest clothing pixel. The new silhouette edge is given the
    outline of its cloth. front is the front view's RGBA frame; extent marks pixels that count as the
    body's for its width though they are not drawn; front_guess marks the front view's own rebuilt pixels, which
    are not gone by (a guess of a guess: one walk frame's highlight carried under its hair would stripe the back);
    outlines is sheet_outlines' map of the sheet. Returns the filled mask."""
    have = body[..., 3] > 0
    wide = have if extent is None else have | extent
    inside = np.zeros_like(have)
    for y in range(FH):
        xs = np.nonzero(wide[y])[0]
        if len(xs):
            inside[y, xs.min():xs.max() + 1] = True
    if r in (DOWN, UP):
        mir = np.zeros_like(have)
        ys, xs = np.nonzero(wide)
        mx = 2 * ax - xs
        ok = (mx >= 0) & (mx < FW)
        mir[ys[ok], mx[ok]] = True
        inside |= mir
    if front is not None:
        inside |= front[..., 3] > 0
    target = hole & ~have & inside
    if not target.any():
        return target
    n4 = ((1, 0), (-1, 0), (0, 1), (0, -1))

    def dark_of(img):
        d = np.zeros(img.shape[:2], bool)
        for y, x in zip(*np.nonzero(img[..., 3] > 0)):
            c = tuple(int(v) for v in img[y, x, :3])
            d[y, x] = c == OUTLINE or hls(c)[1] < 0.27
        return d
    dark = dark_of(body)
    # the outline colour of this body: the commonest dark colour on its silhouette edge
    edge_cols = Counter()
    ref = body if have.sum() > 40 or front is None else front
    rh, rd = ref[..., 3] > 0, dark_of(ref)
    for y, x in zip(*np.nonzero(rh & rd)):
        if any(not (0 <= y + dy < FH and 0 <= x + dx < FW) or not rh[y + dy, x + dx] for dy, dx in n4):
            edge_cols[tuple(int(v) for v in ref[y, x, :3])] += 1
    edge = edge_cols.most_common(1)[0][0] if edge_cols else OUTLINE
    src = have & ~dark
    filled = np.zeros_like(have)
    if r in (DOWN, UP):
        for y, x in zip(*np.nonzero(target)):
            mx = 2 * ax - x
            if 0 <= mx < FW and src[y, mx]:
                body[y, x] = body[y, mx]
                filled[y, x] = True
    skin = {tuple(c) for c in SKIN}

    def row_main(img, mask, win=0):
        """{row: its main colour} over the masked pixels of an image (and of the rows win either side of it): the
        commonest cloth colour, or skin where the row is mostly bare. Rows are then smoothed so a one-row stripe does
        not appear."""
        out = {}
        for y in range(FH):
            cols = Counter(tuple(int(v) for v in img[yy, x, :3]) for yy in range(max(0, y - win), min(FH, y + win + 1))
                           for x in np.nonzero(mask[yy])[0])
            cloth = Counter({c: n for c, n in cols.items() if c not in skin})
            bare = sum(n for c, n in cols.items() if c in skin)
            if bare > 1.5 * sum(cloth.values()) and bare >= 3:
                out[y] = max((c for c in cols if c in skin), key=lambda c: cols[c])
            elif sum(cloth.values()) >= 3:
                out[y] = cloth.most_common(1)[0][0]
        for y in sorted(out):
            if y - 1 in out and y + 1 in out and out[y - 1] == out[y + 1] != out[y]:
                out[y] = out[y - 1]
        return out

    def put(y, x, c):
        body[y, x, :3] = c
        body[y, x, 3] = 255
        filled[y, x] = True
    # the cloth that shows on the same row (a cape under long hair) carries across the hole: the cloth right
    # beside the hole (a vest either side of a braid), else the row's main cloth
    mine = row_main(body, src)
    for y in range(FH):
        xs = np.nonzero(target[y] & ~filled[y])[0]
        if not len(xs):
            continue
        cuts = np.nonzero(np.diff(xs) > 1)[0]
        for x0, x1 in zip(np.r_[xs[0], xs[cuts + 1]], np.r_[xs[cuts], xs[-1]]):
            if r == UP and x1 - x0 >= 8:
                continue                        # the whole back under long hair: the sleeves either side are not it
            near = Counter()
            for x, d in [(x0 - d, d) for d in range(1, 5)] + [(x1 + d, d) for d in range(1, 5)]:
                if 0 <= x < FW and src[y, x]:
                    near[tuple(int(v) for v in body[y, x, :3])] += 5 - d
            cloth = Counter({c: n for c, n in near.items() if c not in skin})
            bare = sum(n for c, n in near.items() if c in skin)
            if cloth and sum(cloth.values()) >= bare:
                c = cloth.most_common(1)[0][0]
            elif bare and r == DOWN:
                c = max((c for c in near if c in skin), key=lambda c: near[c])
            elif bare:
                continue                        # bare arms beside long hair seen from behind: the back is not bare
            elif y in mine:
                c = mine[y]
            else:
                continue
            for x in range(x0, x1 + 1):
                put(y, x, c)
    if r == UP:
        # seen from behind with the whole row hidden (long hair down the back): the back's own cloth carries on
        # up from below it, column by column, a few rows from where it shows (further up, a stripe of the waist or a
        # bow carried to the shoulders makes a block; the front's plain cloth is the better guess there). Skin is
        # not carried: below a skirt or a coat's hem it is the legs. Nor is a colour seen on one pixel only in the
        # rows below (the top of a sock between strands): it is a detail, not the back's cloth
        reach = np.where(src, 0, np.where(filled, 1, 99))
        for y in range(FH - 2, -1, -1):
            ys, xs = np.nonzero(src[y + 1:y + 7])
            below = Counter(tuple(int(v) for v in body[yy + y + 1, xx, :3]) for yy, xx in zip(ys, xs))
            for x in np.nonzero(target[y] & ~filled[y])[0]:
                for yy in range(y + 1, min(FH, y + 5)):
                    if filled[yy, x] or src[yy, x]:
                        c = tuple(int(v) for v in body[yy, x, :3])
                        if reach[yy, x] + yy - y <= 5 and c not in skin and below[c] >= 2:
                            put(y, x, c)
                            reach[y, x] = reach[yy, x] + yy - y
                        break
    if front is not None:
        # seen from behind with the whole row hidden: the front view's cloth, without its small details
        fh, fd = front[..., 3] > 0, dark_of(front)
        real = fh & ~fd if front_guess is None else fh & ~fd & ~front_guess
        cols = Counter(tuple(int(v) for v in p[:3]) for p in front[real].tolist())
        total = sum(cols.values()) or 1
        # what the front shows for real on a row that hair mostly hid there (a tie, the neck) is no guide to the back
        # on its own: the rows either side of it vote too
        theirs = row_main(front, real, 0 if front_guess is None else 1)
        for y, x in zip(*np.nonzero(target & ~filled)):
            if not fh[y, x]:
                continue
            c = tuple(int(v) for v in front[y, x, :3])
            xs = np.nonzero(fh[y])[0]
            # what only the front has: an outline or a small detail, a cloth of another colour than the row's own
            # (an apron, a shirt front, a sash), bare skin away from the arms (a neckline): plain cloth instead
            front_only = (fd[y, x] or (front_guess is not None and front_guess[y, x])
                          or (c not in skin and cols[c] < 0.03 * total)
                          or (y in theirs and c not in skin and not akin(c, theirs[y]))
                          or (c in skin and min(x - xs.min(), xs.max() - x) > 3))
            if front_only:
                if y not in theirs:
                    continue
                c = theirs[y]
            put(y, x, c)
    # rows with nothing to go by take the nearest row's colour
    known = sorted(mine)
    for y, x in zip(*np.nonzero(target & ~filled)):
        if known:
            put(y, x, mine[min(known, key=lambda k: abs(k - y))])
    left = target & ~filled
    if left.any():
        # clothes so dark that every shade passed for an outline (a dark uniform under long hair): the nearest
        # row's main colour of what is there now, anything but the outline itself
        rows_all = row_main(body, (body[..., 3] > 0) & ~np.all(body[..., :3] == edge, -1))
        near_rows = sorted(rows_all)
        for y, x in zip(*np.nonzero(left)):
            if near_rows:
                put(y, x, rows_all[min(near_rows, key=lambda k: abs(k - y))])
    full = body[..., 3] > 0
    # the outlines the sheet draws round its own cloth and skin: a pixel on the silhouette, against the background
    # beside or below it (not against hair, a hat or the head), clearly darker than a pixel inside it, with the
    # colours it outlines
    rims = []
    for y, x in zip(*np.nonzero(full & ~filled)):
        if not any(not (0 <= y + dy < FH and 0 <= x + dx < FW) or not (full[y + dy, x + dx] or hole[y + dy, x + dx])
                   for dy, dx in ((1, 0), (0, 1), (0, -1))):
            continue
        c = tuple(int(v) for v in body[y, x, :3])
        inner = {tuple(int(v) for v in body[y + dy, x + dx, :3]) for dy, dx in n4
                 if 0 <= y + dy < FH and 0 <= x + dx < FW and full[y + dy, x + dx] and not filled[y + dy, x + dx]}
        inner = {i for i in inner if hls(i)[1] > hls(c)[1] + 0.12}
        if inner:
            rims.append((y, x, c, inner))
    outline = []
    for y, x in zip(*np.nonzero(filled)):
        # outline the new sides and bottom; the top edge is where the hole met the chin line, under the head. The
        # sheets outline each cloth in its own dark shade, so the outline goes by what it encloses, the pixel inside
        # it across from the background: a pixel already filled with an outline the body draws there (a sleeve's
        # dark red, a bare arm's brown, carried across the hole) keeps it; else it takes the outline the same cloth
        # has close by; else the outline the sheet draws round that cloth in its other frames, or round the colour
        # closest to it (a shoe's navy, the commonest dark edge, on a vest would be wrong)
        out = [(dy, dx) for dy, dx in ((1, 0), (0, 1), (0, -1))
               if not (0 <= y + dy < FH and 0 <= x + dx < FW) or not full[y + dy, x + dx]]
        if not out:
            continue
        own = tuple(int(v) for v in body[y, x, :3])
        ins = [tuple(int(v) for v in body[y - dy, x - dx, :3]) for dy, dx in out
               if 0 <= y - dy < FH and 0 <= x - dx < FW and full[y - dy, x - dx]] or [own]
        if any(rc == own and max(abs(ry - y), abs(rx - x)) <= 6 for ry, rx, rc, inner in rims):
            continue
        if outlines and any(outlines.get(i) == own for i in ins):
            continue
        near = [(max(abs(ry - y), abs(rx - x)), rc) for ry, rx, rc, inner in rims
                if inner & (set(ins) | {own}) and max(abs(ry - y), abs(rx - x)) <= 3]
        if near:
            outline.append((y, x, min(near)[1]))
            continue
        if outlines:
            known = [i for i in ins if i in outlines]
            i = known[0] if known else min(outlines, key=lambda k: sum((a - b) ** 2 for a, b in zip(k, ins[0])))
            outline.append((y, x, outlines[i]))
            continue
        outline.append((y, x, edge))
    for y, x, c in outline:
        body[y, x, :3] = c
    return filled


# --------------------------------------------------------------------------

def grow(mask, n=1):
    for _ in range(n):
        p = np.pad(mask, 1)
        mask = mask | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return mask


def rebuild_hair(hair, under, skull=None, back=False, up=False):
    """Fill the hair that a band, tiara or bow covered (under) with the hair around it.

    A gap pixel is filled where hair lies above and below it in its column (a band across the hair), or where
    hair lies on both sides of its row and the pixel is within the head's round (a bow on the crown is wider
    than the head: filling all of it gives the hair square corners). Each pixel takes the nearest hair below or
    above it, else beside it, from the hair's inner shades (not its outline, so the piece's edge is not
    smeared into stripes); the new edge is then drawn in the hair's own outline colour. The crown of the skull a
    piece hid, above the hair's top, is hair too. Seen from behind, hair covers the whole skull, so anything the
    piece hid within two pixels of it is hair. up: the gap is under the hair (a collar), so it takes the shades
    above it first (what lies below is the clothes' edge, not the hair)."""
    have = hair[..., 3] > 0
    H, W = have.shape
    inside = np.zeros_like(have)
    for y in range(H):
        xs = np.nonzero(have[y])[0]
        if len(xs):
            inside[y, xs.min():xs.max() + 1] = True
    cols = np.zeros_like(have)
    for x in range(W):
        ys = np.nonzero(have[:, x])[0]
        if len(ys):
            cols[ys.min():ys.max() + 1, x] = True
    head = grow(skull, 3) if skull is not None else np.ones_like(have)
    gap = under & ~have & (cols | (inside & head))
    if skull is not None:
        # a tiara on the crown: the top of the skull it hid, with no hair above it in its column, is hair (drawn
        # without the piece, or under a lower one, the bare scalp would show over the hair)
        top = np.where(have.any(0), have.argmax(0), H)
        gap |= under & ~have & grow(skull, 1) & (np.arange(H)[:, None] < top[None, :])
    if back and skull is not None:
        gap |= under & ~have & grow(skull, 2)
    if not gap.any():
        return gap
    P = hair[..., :3].astype(np.int64)
    P = P[..., 0] << 16 | P[..., 1] << 8 | P[..., 2]
    ph = np.pad(have, 1)
    rim = have & ~(ph[:-2, 1:-1] & ph[2:, 1:-1] & ph[1:-1, :-2] & ph[1:-1, 2:])
    # the outline is read off the hair's outer edge, not the edge of the hole the piece left
    po = np.pad(~have & ~under, 1)
    outer = rim & (po[:-2, 1:-1] | po[2:, 1:-1] | po[1:-1, :-2] | po[1:-1, 2:])
    edge_c = Counter(P[outer if outer.any() else rim].tolist()).most_common(1)[0][0]
    dark = {int(c) for c in np.unique(P[have]) if lum(unpack_rgb(c)) <= lum(unpack_rgb(edge_c)) + 8}
    # nor skin: an ear seen between the strands is not a shade of the hair
    src = have & ~np.isin(P, list(dark)) & ~np.isin(P, [a << 16 | b << 8 | c for a, b, c in SKIN])
    if not src.any():
        src = have
    sy, sx = np.nonzero(src)
    for y, x in zip(*np.nonzero(gap)):
        best = None
        for d in range(1, max(H, W)):
            look = ((y - d, x), (y, x - d), (y, x + d), (y + d, x)) if up else ((y + d, x), (y - d, x), (y, x - d), (y, x + d))
            for ny, nx in look:
                if 0 <= ny < H and 0 <= nx < W and src[ny, nx]:
                    best = (ny, nx)
                    break
            if best:
                break
        if best is None:              # no inner shade straight above, below or beside: the nearest one
            i = int(np.argmin((sy - y) ** 2 + (sx - x) ** 2))
            best = (sy[i], sx[i])
        hair[y, x] = hair[best]
    hair[gap, 3] = 255
    # the top corners of a filled crown are rounded off (the piece's flat underside is not the head's shape);
    # only rebuilt pixels are trimmed or re-outlined, the hair's own outline stays as drawn
    now = have | gap
    for _ in range(2):
        p = np.pad(now, 1)
        now &= ~(gap & ~p[:-2, 1:-1] & (~p[1:-1, :-2] | ~p[1:-1, 2:]))
    if back and not up:
        # (seen from behind, what a hat hid) nor is the middle of a wider row over the skull left standing alone as a
        # nub: nothing above it and nothing beside it
        p = np.pad(now, 1)
        now &= ~(gap & ~p[:-2, 1:-1] & ~p[1:-1, :-2] & ~p[1:-1, 2:])
    hair[~now] = 0
    pn = np.pad(now, 1)
    new_rim = now & gap & ~(pn[:-2, 1:-1] & pn[2:, 1:-1] & pn[1:-1, :-2] & pn[1:-1, 2:])
    hair[new_rim, :3] = unpack_rgb(edge_c)
    return gap & now


def unpack_rgb(v):
    return (int(v) >> 16 & 255, int(v) >> 8 & 255, int(v) & 255)


def to_canon(src_frame, keep, ay, ax, canon):
    """Move the kept pixels of a source frame so (ay, ax) lands on canon (in the padded frame)."""
    out = np.zeros((PH, PW, 4), np.uint8)
    cy, cx = canon
    ys, xs = np.nonzero(keep)
    ty, tx = ys - ay + cy, xs - ax + cx
    ok = (ty >= 0) & (ty < PH) & (tx >= 0) & (tx < PW)
    out[ty[ok], tx[ok], :3] = src_frame[ys[ok], xs[ok]]
    out[ty[ok], tx[ok], 3] = 255
    return out


def moved(img, dy, dx):
    """An image (or mask) moved dy rows down and dx columns right; what moves in from outside is empty."""
    out = np.zeros_like(img)
    H, W = img.shape[:2]
    out[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] = \
        img[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
    return out


def rigid_step(stand, step):
    """(dy, dx) when a step frame's part is just its stand frame's moved a pixel (to within two pixels), else None."""
    def bad(p, q):
        used = (p[..., 3] > 0) | (q[..., 3] > 0)
        return int((used & (np.abs(p.astype(int) - q.astype(int)).sum(-1) > 0)).sum())
    if not (stand[..., 3] > 0).any() or not (step[..., 3] > 0).any():
        return None
    b0 = bad(stand, step)
    best = min((bad(moved(stand, dy, dx), step), dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    return best[1:] if best[0] <= 2 and b0 >= 8 else None


def mask_to_canon(mask, ay, ax, canon):
    """A whole-frame mask moved like to_canon, its edge rows and columns carried on past the frame: the source
    frame's edge is not where the mask ends (hair from a sheet anchored higher hangs further down the frame)."""
    cy, cx = canon
    ys = np.clip(np.arange(PH) - (cy - ay), 0, FH - 1)
    xs = np.clip(np.arange(PW) - (cx - ax), 0, FW - 1)
    return mask[ys[:, None], xs[None, :]]


def slot_between(a, b):
    """Pixels in neither mask lying in a run along their row with one mask at one end and the other at the other"""
    out = np.zeros(a.shape, bool)
    for y in range(a.shape[0]):
        end = np.where(a[y], 1, np.where(b[y], 2, 0))
        xs = np.nonzero(end)[0]
        for x0, x1 in zip(xs[:-1], xs[1:]):
            if x1 > x0 + 1 and end[x0] != end[x1]:
                out[y, x0 + 1:x1] = True
    return out


def sheet_of(frames, w, h):
    img = np.zeros((ROWS * h, COLS * w, frames[(0, 0)].shape[2]), np.uint8)
    for (r, c), f in frames.items():
        img[r * h:(r + 1) * h, c * w:(c + 1) * w] = f
    return img


OUTLINE2 = (92, 71, 102)        # the paler purple-grey second outline many sheets draw hair and clothes in
PEEK = 10                       # most pixels in a piece of hat seen between strands of hair (see cut_sheet)


def _chroma(c):
    return (max(c) - min(c)) / 255


def fold_shades(groups, roles, main, counts, adj):
    """A hair's own shade split off its ramp (a shadow leaning to another hue, a highlight a big step paler, a
    sheen in the shine colour) is recoloured with the hair, or it stays behind in the old colour. An accent is
    such a shade when it mostly touches the hair, is about as colourful, leans no further in hue, and is one or
    a few close shades: a ribbon, a tie or a clip is its own ramp (several shades, often a pure-white glint). The
    bulk of the hair split from the shading its name matched, and a scrap of a few pixels, are the hair's too."""
    if main not in roles:
        return groups, roles
    m = roles.index(main)
    hc = groups[m]
    H = ramp_stats(hc, counts)[0]
    hn = sum(counts[c] for c in hc)
    HC = sum(_chroma(c) * counts[c] for c in hc) / hn
    hs = set(hc)
    keep_g, keep_r, extra = [], [], []
    for g, role in zip(groups, roles):
        if role == "accent":
            gs = set(g)
            n = sum(counts[c] for c in g)
            tot = sum(k for (p, q), k in adj.items() if p in gs or q in gs)
            touch = sum(k for (p, q), k in adj.items() if (p in gs and q in hs) or (q in gs and p in hs))
            AC = sum(_chroma(c) * counts[c] for c in g) / n
            ls = [hls(c)[1] for c in g]
            # a dark shadow the artist shifted in hue (a wine shadow under orange hair) that lies almost wholly
            # inside the hair is the hair's too
            shadow = (len(g) <= 2 and sum(hls(c)[1] * counts[c] for c in g) / n <= 0.3
                      and tot and touch >= 0.85 * tot)
            # ...and so is the bulk of the hair split from its shading (pale aqua hair whose blue shadows the name
            # matched, a dark green shadow ramp nearly as big as the green it shades): a big ramp of about the
            # hair's hue that touches it a lot and is no more colourful (a gold circlet on brown hair is)
            bulk = (n >= 0.5 * hn and tot and touch >= 0.3 * tot and min(AC, HC) >= 0.08 and AC <= HC + 0.1
                    and hue_dist(ramp_stats(g, counts)[0], H) <= 0.15)
            # ...and a scrap of three pixels or fewer in all sixteen frames (a pixel the cut took from a uniform's
            # trim): left in its own colour it would be a red speck at the edge of the hair dyed teal
            scrap = n <= 3 and OUTLINE2 not in gs
            if bulk or scrap or (OUTLINE2 not in gs and (255, 255, 255) not in gs and len(g) <= 3 and max(ls) - min(ls) <= 0.25
                    and tot and touch >= 0.6 * tot and abs(AC - HC) <= 0.25
                    and (AC < 0.1 or HC < 0.1
                         or hue_dist(ramp_stats(g, counts)[0], H) <= (0.22 if shadow else 0.14))):
                extra += g
                continue
        keep_g.append(g)
        keep_r.append(role)
    if extra:
        i = keep_r.index(main)
        keep_g[i] = sorted(keep_g[i] + extra, key=lum, reverse=True)
    return keep_g, keep_r


def palette_info(rgba, role_of, fold=None, lines=(OUTLINE,), own_skin=0, keep2=False, split=None):
    """Colour ramps of a part, each with a role ('skin', 'outline', 'hair', 'cloth1'...). fold: a role whose
    split-off shades are folded back into its ramp (see fold_shades). lines: the outline colours, which no
    recolour moves (a body's include the second outline, the far arm and leg of a walk frame and the clothes'
    paler edges: as a cloth ramp of its own, recoloured, the far leg would turn one flat colour). own_skin: a
    skin shade with at least this many pixels is one of the part's own colours (brown hair drawn, or outlined,
    in the skin's darker browns), which takes the hair colour and not the skin tone. keep2: the second outline,
    when it is under a tenth of the ramp it joined and drawn as lines that reach the part's edge, is an accent of
    its own that no recolour moves: a few lines of it where black hair meets the cheek are the face's outline,
    and dyed with the hair they show as pale streaks down the cheeks (pale blue on hair dyed blue, near-white on
    blonde). Where it is more (purple hair shaded in it), or a pixel of it lies alone inside the hair (a shade
    dotted in the strands, a purple speck on hair dyed blonde), it stays a shade. split(ramp, counts): the colours
    of a ramp to take out of it; all it takes form one ramp of their own, before the roles are given (a face's brows
    drawn in shades that joined its eyes' or its accents' ramps)."""
    op = rgba[..., 3] > 0
    counts = Counter(map(tuple, rgba[op][:, :3].tolist()))
    adj = adjacency(rgba)
    skin = [c for c in SKIN if not (own_skin and counts.get(c, 0) >= own_skin)]
    fixed = set(skin) | set(lines)
    groups = merge_twins(ramps(list(counts), adj, fixed=fixed, pale=0.05), counts)
    if keep2 and OUTLINE2 in counts:
        o2 = op & (rgba[..., :3] == OUTLINE2).all(-1)
        p = np.pad(~op, 1)
        near_air = np.zeros_like(op)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                near_air |= p[dy:dy + op.shape[0], dx:dx + op.shape[1]]
        lined = sum(len(cc) for cc in components(o2) if any(near_air[y, x] for y, x in cc))
        for g in groups:
            if (OUTLINE2 in g and len(g) > 1 and counts[OUTLINE2] < 0.1 * sum(counts[c] for c in g)
                    and lined >= 0.9 * counts[OUTLINE2]):
                g.remove(OUTLINE2)
                groups.append([OUTLINE2])
                break
    if split:
        picked = [c for g in groups for c in split(g, counts)]
        if picked:
            groups = [g for g in ([c for c in g if c not in picked] for g in groups) if g] + [picked]
    groups.sort(key=lambda g: -sum(counts[c] for c in g))
    out = []
    sk = [c for c in skin if c in counts]
    if sk:
        out.append({"role": "skin", "colors": [rgb_hex(c) for c in sk], "counts": [counts[c] for c in sk]})
    ln = [c for c in lines if c in counts]
    if ln:
        out.append({"role": "outline", "colors": [rgb_hex(c) for c in ln], "counts": [counts[c] for c in ln]})
    roles = role_of(groups, counts)
    if fold:
        groups, roles = fold_shades(groups, roles, fold, counts, adj)
    for g, role in zip(groups, roles):
        out.append({"role": role, "colors": [rgb_hex(c) for c in g], "counts": [counts[c] for c in g]})
    return out


TWIN = 2            # how close (in every channel) two colours are to be one shade drawn twice (see merge_twins)


def merge_twins(groups, counts):
    """The ramps with one that is the same material drawn a shade off in other frames (a skirt in #e0e698 where the
    rest of the frames have #e1e698) folded into it: never touching, the two are ramps of their own, and as two
    cloth slots, dyed apart, the skirt would blink between two colours at every step. A ramp each of whose colours
    is within TWIN, in every channel, of a colour of a larger ramp goes into that ramp."""
    size = [sum(counts[c] for c in g) for g in groups]
    order = sorted(range(len(groups)), key=lambda i: -size[i])
    into = {}
    for n, i in enumerate(order):
        for j in order[:n]:
            if j not in into and all(any(max(abs(u - v) for u, v in zip(c, d)) <= TWIN for d in groups[j])
                                     for c in groups[i]):
                into[i] = j
                break
    return [list(g) + [c for i in sorted(into) if into[i] == j for c in groups[i]]
            for j, g in enumerate(groups) if j not in into]


def roles_main(main):
    def f(groups, counts):
        return [main if i == 0 else "accent" for i in range(len(groups))]
    return f


def roles_named(main, target):
    """The ramp nearest a named colour gets the main role (the largest one when nothing is named)."""
    def f(groups, counts):
        if not groups:
            return []
        # only a large ramp can be the hair: a name that gives the wrong colour must not make a ribbon the hair
        sizes = [sum(counts[c] for c in g) for g in groups]
        big = [g for g, n in zip(groups, sizes) if n >= 0.35 * max(sizes)]
        pick = nearest_ramp(big, counts, target) if target else groups[0]
        return [main if g is pick else "accent" for g in groups]
    return f


def roles_face(img, canon, hair=()):
    """The eye colour is the most saturated ramp with a few pixels whose strongest shade (of middling
    lightness) lies in the eye rows, two above the anchor to one below: a shade drawn mostly higher is a brow or
    a strand of hair, lower a mouth line, a moustache or stubble. A grey ramp is no eye colour (it is a brow or
    a beard; such eyes are drawn in the outline colour). hair: the colours of the sheet's hair. A ramp drawn
    mostly in them, off the eye rows, is the face's hair (a beard, stubble, brows), which takes the hair colour;
    not the whites of the eyes (white hair shares their greys) and not a black mask. So is a shade of the hair drawn
    mostly on the row of the line over the eye or above it (brow): the brows, that line itself and the tips of strands
    drawn in the hair's colours, which a dyed hair would leave in the sheet's own hair colour. The eyes' own rows below
    it keep theirs: an iris, the whites or an eye outline drawn in a shade of the hair is no brow. The rest are
    accents."""
    from modcommon import hls
    op = img[..., 3] > 0
    rel = np.zeros(img.shape[:2], int)
    for r in range(ROWS):
        rel[r * PH:(r + 1) * PH] = (np.arange(PH) - canon[r][0])[:, None]

    def rows_of(g):
        packed = img[..., 0].astype(np.int64) << 16 | img[..., 1].astype(np.int64) << 8 | img[..., 2]
        return rel[op & np.isin(packed, [c[0] << 16 | c[1] << 8 | c[2] for c in g])]

    def facial_hair(g, counts):
        n = sum(counts[c] for c in g)
        ys = rows_of(g)
        return (n >= 8 and sum(counts[c] for c in g if c in hair) >= 0.5 * n and len(ys)
                and ((ys >= -2) & (ys <= 1)).mean() < 0.4
                and not all(hls(c)[1] >= 0.78 and hls(c)[2] < 0.3 for c in g)
                and not all(hls(c)[1] < 0.06 for c in g))

    # the hair's own hue: the mean of its coloured shades, each weighed by its saturation
    hue = [(hls(c)[0], hls(c)[2]) for c in hair if hls(c)[2] >= 0.08]
    hue = (np.angle(sum(s * np.exp(2j * np.pi * h) for h, s in hue)) / (2 * np.pi)) % 1 if hue else None

    def brow(c):
        # at least half its pixels two rows over the anchor or higher; not black (a mask, an eyepatch's strap), not
        # the near-white of the eyes, and of the hair's hue (a gold jewel on the brow whose shade the hair part
        # also holds is no brow); a grey takes any
        ys = rows_of([c])
        h, l, s = hls(c)
        off = 0 if hue is None or s < 0.08 else min(abs(h - hue), 1 - abs(h - hue))
        return (c in hair and len(ys) > 0 and (ys <= -2).mean() >= 0.5 and l >= 0.06 and off <= 0.2
                and not (l >= 0.78 and s < 0.3))

    whole = {}

    def split(g, counts):
        # the brows out of a ramp (not out of a beard's, which moves whole); what is left of it is judged as an eye
        # colour by the whole ramp, as it was: a brown brow over brown lines beside the eyes leaves those lines, which
        # are no iris
        if facial_hair(g, counts):
            return []
        b = [c for c in g if brow(c)]
        if b and len(b) < len(g):
            whole[tuple(c for c in g if c not in b)] = list(g)
        return b

    def f(groups, counts):
        best, score = None, 0
        for i, g in enumerate(groups):
            if hair and all(brow(c) for c in g):
                continue
            g = whole.get(tuple(g), g)
            # saturation of the middling shades only: a near-white reads as fully saturated
            top = max([c for c in g if 0.12 < hls(c)[1] < 0.85] or g, key=lambda c: hls(c)[2])
            s = hls(top)[2]
            l = sum(hls(c)[1] for c in g) / len(g)
            n = sum(counts[c] for c in g)
            if not (n >= 2 and s >= 0.1 and 0.12 < l < 0.85 and s * min(n, 12) > score):
                continue
            # the bluish near-white of the eye whites (where the iris is grey or drawn in the outline colour), the
            # second outline, and a speck seen in a frame or two (an iris shows in all twelve frames facing us)
            if all(hls(c)[1] >= 0.78 and hls(c)[2] < 0.3 for c in g) or OUTLINE2 in g or n < 8:
                continue
            ys = rel[op & np.all(img[..., :3] == np.array(top, np.uint8), axis=-1)]
            if len(ys) and ((ys >= -2) & (ys <= 1)).mean() >= 0.6:
                best, score = i, s * min(n, 12)
        return ["eyes" if i == best else "hair" if hair and (all(brow(c) for c in g) or facial_hair(g, counts))
                else "accent" for i, g in enumerate(groups)]
    f.split = split if hair else None
    return f


def roles_body(img):
    """cloth1, cloth2... by size. But a small dark ramp that borders mostly skin (the outline of a hand), or the shine
    on a bare shoulder, is the skin's detail, 'skin_extra': it keeps its colour, or moves with the skin tone. As a
    cloth ramp of its own it would take a cloth colour, and draw green outlines round the hands."""
    def f(groups, counts):
        adj = adjacency(img)
        sk = set(SKIN) | {SHINE}
        total = sum(counts.values())
        out = []
        for g in groups:
            gs = set(g)
            border = on = 0
            for (u, v), k in adj.items():
                if (u in gs) != (v in gs):
                    border += k
                    on += k if (v if u in gs else u) in sk else 0
            small = sum(counts[c] for c in g) <= 0.05 * total
            # ...an outline (dark, in the skin's reds and browns or a grey) or the shine: a paler piece beside bare
            # skin (a crop top, the shoes under bare legs) or one of another colour (green bracers) is clothes
            line = all(tuple(c) == SHINE or (hls(c)[1] < 0.5 and (hls(c)[2] < 0.2 or hue_dist(hls(c)[0], 0.04) < 0.1))
                       for c in g)
            out.append("skin_extra" if border and on >= 0.5 * border and small and line else "cloth")
        n = 0
        for i, role in enumerate(out):
            if role == "cloth":
                n += 1
                out[i] = f"cloth{n}"
        return out
    return f


def join_ramp(ramps_, role, cols):
    """The ramps with the named colours taken out of the accents into the ramp of the given role (overrides.json
    "hat_ramp": a hat's middle shade that the ramps split off as an accent of its own; left out of the recolour it
    keeps its old colour and the hat comes out two-toned; "hair_ramp": a hair's own dark shades split off the same
    way, left brown in a dyed hair; "hair_skin": a skin shade a hair holds as much of as its own colours, the
    outline of the pointed ears it carries, which takes the worn skin tone)."""
    cols = {c.lower() for c in cols}
    main = next((r for r in ramps_ if r["role"] == role), None)
    if main is None:
        return ramps_
    got = []
    out = []
    for r in ramps_:
        if r["role"] == "accent" and any(c in cols for c in r["colors"]):
            got += [(c, k) for c, k in zip(r["colors"], r["counts"]) if c in cols]
            keep = [(c, k) for c, k in zip(r["colors"], r["counts"]) if c not in cols]
            if not keep:
                continue
            r = dict(r, colors=[c for c, _ in keep], counts=[k for _, k in keep])
        out.append(r)
    if got:
        both = list(zip(main["colors"], main["counts"])) + got
        both.sort(key=lambda ck: -sum(hex_rgb(ck[0])))
        joined = dict(main, colors=[c for c, _ in both], counts=[k for _, k in both])
        out = [joined if r is main else r for r in out]
    return out


def split_accent(ramps_, cols, role="hair"):
    """The ramps with the named colours taken out of the hair's ramps into an accent of their own (overrides.json
    "accent": a headband drawn in greys next to black hair, which the ramps join to it, is not dyed with the hair),
    or with role "hat" out of the hat's (overrides.json "hat_accent": a hat's thick black rim, not dyed with it)."""
    cols = {c.lower() for c in cols}
    out, acc, n = [], [], []
    for r in ramps_:
        if r["role"] == role:
            keep = [(c, k) for c, k in zip(r["colors"], r["counts"]) if c not in cols]
            acc += [c for c in r["colors"] if c in cols]
            n += [k for c, k in zip(r["colors"], r["counts"]) if c in cols]
            if not keep:
                continue
            r = dict(r, colors=[c for c, _ in keep], counts=[k for _, k in keep])
        out.append(r)
    if acc:
        out.append({"role": "accent", "colors": acc, "counts": n})
    return out


def skin_extra_ramp(ramps_, cols):
    """The body's ramps with the named colours taken out of its cloth ramps into its skin_extra, which keeps its
    colour (overrides.json "skin_extra": a speck of the skin's shading drawn too pale or too grey for roles_body to
    call it the skin's; as a cloth ramp of its own it would take a cloth colour and draw coloured specks on the skin).
    The cloth ramps left are numbered again, cloth1, cloth2, ... with no gap."""
    cols = {c.lower() for c in cols}
    out, got = [], []
    for r in ramps_:
        if r["role"].startswith("cloth") and any(c in cols for c in r["colors"]):
            got += [(c, k) for c, k in zip(r["colors"], r["counts"]) if c in cols]
            keep = [(c, k) for c, k in zip(r["colors"], r["counts"]) if c not in cols]
            if not keep:
                continue
            r = dict(r, colors=[c for c, _ in keep], counts=[k for _, k in keep])
        out.append(r)
    if not got:
        return ramps_
    extra = next((r for r in out if r["role"] == "skin_extra"), None)
    if extra is None:
        out.append({"role": "skin_extra", "colors": [c for c, _ in got], "counts": [k for _, k in got]})
    else:
        both = list(zip(extra["colors"], extra["counts"])) + got
        out = [dict(r, colors=[c for c, _ in both], counts=[k for _, k in both]) if r is extra else r for r in out]
    n = 0
    for i, r in enumerate(out):
        if r["role"].startswith("cloth"):
            n += 1
            out[i] = dict(r, role=f"cloth{n}")
    return out


def cloth_join_ramp(ramps_, joins):
    """The body's ramps with each named colour taken out of the ramp that has it into the cloth ramp holding the shade
    it names (overrides.json "cloth_join": {"#colour": "#shade of the cloth"}: the lit corners of a collar drawn in a
    plain grey, which the ramps split off as a cloth slot of their own; they recolour with the collar). A colour that
    names itself ({"#c": "#c"}) leaves the cloth ramp that has it for a cloth ramp of its own (a trim the ramps fold
    into the next cloth). Ramps left empty go, and the cloth ramps are numbered again, cloth1, cloth2, ... with no
    gap."""
    joins = {c.lower(): s.lower() for c, s in joins.items()}
    out = [dict(r) for r in ramps_]
    for c, shade in joins.items():
        held = next((r for r in out if c in r["colors"]), None)
        if c == shade:
            into = None
            if held is not None and held["role"].startswith("cloth") and len(held["colors"]) > 1:
                into = {"role": "cloth", "colors": [], "counts": []}
                out.append(into)
        else:
            into = next((r for r in out if r["role"].startswith("cloth") and shade in r["colors"]), None)
        if into is None or held is None or held is into:
            continue
        k = held["counts"][held["colors"].index(c)]
        held["counts"] = [n for x, n in zip(held["colors"], held["counts"]) if x != c]
        held["colors"] = [x for x in held["colors"] if x != c]
        both = list(zip(into["colors"], into["counts"])) + [(c, k)]
        both.sort(key=lambda ck: -sum(hex_rgb(ck[0])))
        into["colors"], into["counts"] = [x for x, _ in both], [n for _, n in both]
    out = [r for r in out if r["colors"]]
    n = 0
    for i, r in enumerate(out):
        if r["role"].startswith("cloth"):
            n += 1
            out[i] = dict(r, role=f"cloth{n}")
    return out


def cloth_order_ramp(ramps_, order):
    """The body's cloth ramps numbered in the order overrides.json "cloth_order" gives (["#colour", ...]: a colour of
    each cloth, cloth1 first): two cloths drawn in almost the same number of pixels swap slots when a redraw changes
    either by a few, and a saved character's colours would move to the other cloth. The cloth ramps holding none of
    the colours follow in their own order."""
    order = [c.lower() for c in order]
    cloth = [r for r in ramps_ if r["role"].startswith("cloth")]
    ranked = sorted(cloth, key=lambda r: min([order.index(c) for c in r["colors"] if c in order] or [len(order)]))
    out, n = [], 0
    for r in ramps_:
        if r["role"].startswith("cloth"):
            r = dict(ranked[n], role=f"cloth{n + 1}")
            n += 1
        out.append(r)
    return out


def face_hair_ramp(ramps_, cols):
    """The face's ramps with the named colours taken out of whatever ramp holds them into its hair ramp, made when it
    has none (overrides.json "face_hair": a beard drawn in a shade of its hair that is also a skin shade or the eyes'
    dark, which the ramps give to the skin or the eyes; in the hair ramp it moves with the hair's colour). Ramps left
    empty go; the hair ramp runs light to dark."""
    cols = {c.lower() for c in cols}
    out, got = [], []
    for r in ramps_:
        if r["role"] != "hair" and any(c in cols for c in r["colors"]):
            got += [(c, k) for c, k in zip(r["colors"], r["counts"]) if c in cols]
            keep = [(c, k) for c, k in zip(r["colors"], r["counts"]) if c not in cols]
            if not keep:
                continue
            r = dict(r, colors=[c for c, _ in keep], counts=[k for _, k in keep])
        out.append(r)
    if not got:
        return ramps_
    hair = next((r for r in out if r["role"] == "hair"), None)
    both = (list(zip(hair["colors"], hair["counts"])) if hair else []) + got
    both.sort(key=lambda ck: -sum(hex_rgb(ck[0])))
    joined = {"role": "hair", "colors": [c for c, _ in both], "counts": [k for _, k in both]}
    return [joined if r is hair else r for r in out] if hair else out + [joined]


def eye_ramp(ramps_, cols):
    """The ramps with the named colours taken out of the face's ramps into one of their own that takes the eye
    colour (overrides.json "eyes": an iris the ramps join to the whites' greys, or one smaller than the gold strand,
    the monocle's rim or the sideburn beside it, which took the eye colour in its place); the ramp that had it keeps
    its own colours, an accent. cols: a list of colours, one iris ramp, or a list of lists, a ramp for each (the two
    eyes of a face drawn with one of each colour, each of which takes the whole eye colour, not a shade of it)."""
    groups = [cols] if all(isinstance(c, str) for c in cols) else cols
    groups = [{c.lower() for c in g} for g in groups]
    every = set().union(*groups)
    out, eyes = [], [[] for _ in groups]
    for r in ramps_:
        if any(c in every for c in r["colors"]):
            keep = [(c, k) for c, k in zip(r["colors"], r["counts"]) if c not in every]
            for g, eye in zip(groups, eyes):
                eye += [(c, k) for c, k in zip(r["colors"], r["counts"]) if c in g]
            if not keep:
                continue
            r = dict(r, colors=[c for c, _ in keep], counts=[k for _, k in keep])
        if r["role"] == "eyes":
            r = dict(r, role="accent")
        out.append(r)
    for eye in eyes:
        if eye:
            eye.sort(key=lambda ck: -sum(hex_rgb(ck[0])))
            out.append({"role": "eyes", "colors": [c for c, _ in eye], "counts": [k for _, k in eye]})
    return out


def dye_lines(img, ramps_):
    """The colours of a hair outside its hair ramps that a dye moves with them: a dark one- or two-colour accent
    lining the hair (its own edge or second outline drawn in a brown, a wine or a teal of its own, the ribs of a
    crown), most of whose neighbours are the hair itself and few another accent - not a grey on a coloured hair (a
    tie's or a band's edge), not one off the hair's hue unless it is a long line that touches nothing but hair; and
    the outline purple where the hair is purple too and shades with it. Left in the old colour they read as blobs and
    scribbles on a dyed hair's edge. (The second outline's purple-grey moves with the dye anyway, in charmaker.)"""
    hr = [(hex_rgb(c), k) for r in ramps_ if r["role"] == "hair" for c, k in zip(r["colors"], r["counts"])]
    if not hr:
        return []
    H, _, S = ramp_stats([c for c, _ in hr], dict(hr))
    op = img[..., 3] > 0
    key = (img[..., 0].astype(np.int64) << 16) | (img[..., 1].astype(np.int64) << 8) | img[..., 2]
    key[~op] = -1
    role = {}
    for r in ramps_:
        for c in r["colors"]:
            role.setdefault(int(c[1:], 16), r["role"])
    p = np.pad(key, 1, constant_values=-1)
    nbs = [p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]
    o2 = int(rgb_hex(OUTLINE2)[1:], 16)
    out = []
    for r in ramps_:
        if r["role"] in ("hair", "skin"):
            continue
        for c in r["colors"]:
            k = int(c[1:], 16)
            if k == o2:
                continue
            mk = key == k
            n = int(mk.sum())
            hair = other = 0
            for nb in nbs:
                for u in nb[mk].tolist():
                    if u in (-1, k):
                        continue
                    ru = role.get(u)
                    if ru == "hair" or (u == o2 and ru != "hair"):
                        hair += 1
                    elif ru != "skin":
                        other += 1
            skin = sum(1 for nb in nbs for u in nb[mk].tolist() if u not in (-1, k) and role.get(u) == "skin")
            tot = hair + other + skin
            h_share, a_share = (hair / tot, other / tot) if tot else (0.0, 0.0)
            ch, cl, cs = hls(hex_rgb(c))
            dh = hue_dist(ch, H) if cs > 0.08 and S > 0.08 else None
            if c == rgb_hex(OUTLINE):
                if S >= 0.12 and dh is not None and dh <= 0.08:
                    out.append(c)
                continue
            if r["role"] != "accent" or len(r["colors"]) > 2 or not 0.05 < cl <= 0.36:
                continue
            if h_share < 0.6 or a_share > 0.35:
                continue
            if cs < 0.08 and S >= 0.12:
                continue
            if dh is not None and dh > 0.2 and (h_share < 0.95 or n < 40):
                continue
            out.append(c)
    return out


def shape_key(rgba, variant_shades=()):
    """Same shape and the same shading pattern, whatever the colours: for merging recolours."""
    op = rgba[..., 3] > 0
    # A few matching hats add edge shades whose brightness order reverses between dyes.
    cols = sorted(set(map(tuple, rgba[op][:, :3].tolist())), key=lambda c: (c in variant_shades, lum(c), c))
    rank = {c: i for i, c in enumerate(cols)}
    idx = np.zeros(op.shape, np.int16) - 1
    ys, xs = np.nonzero(op)
    for y, x in zip(ys, xs):
        c = tuple(rgba[y, x, :3].tolist())
        idx[y, x] = -2 if c in SKIN_SET else -3 if c == OUTLINE else rank[c]
    return hashlib.sha1(idx.tobytes()).hexdigest()


def own_tint(base, img):
    """The colours of a recolour merged into a part (shape_key alike): {"#base": "#own"} for each colour of the part
    that the recolour draws in another, pixel by pixel. With the colours a part's colour is drawn in where the
    recolour draws two or more for it (a skin shade, which shape_key does not tell apart), as (None, those)."""
    op = base[..., 3] > 0
    assert (op == (img[..., 3] > 0)).all()
    key = lambda a: a[..., 0].astype(np.int64) << 16 | a[..., 1].astype(np.int64) << 8 | a[..., 2]
    pairs = np.unique(np.stack([key(base[op]), key(img[op])], 1), axis=0)
    hx = lambda v: f"#{int(v):06x}"
    froms, n = np.unique(pairs[:, 0], return_counts=True)
    if (n > 1).any():
        return None, {hx(f): [hx(t) for t in pairs[pairs[:, 0] == f, 1]] for f in froms[n > 1]}
    return {hx(a): hx(b) for a, b in pairs if a != b}, None


def save_png(arr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path)


ANCHOR_CACHE = os.path.join(ROOT, "anchors_cache.json")
ANCHOR_VERSION = 3          # bump when anchoring changes: the cache is redone


def all_anchors(sources, folder):
    """{name: anchors} and {name: reason} for every source, cached by file time (the slow step)."""
    cache = load_json(ANCHOR_CACHE, {})
    T = None
    anchors, rejected = {}, {}
    for name, g, a in sources:
        stamp = os.stat(os.path.join(folder, name)).st_mtime_ns
        hit = cache.get(name)
        if not hit or hit["stamp"] != stamp or hit.get("version") != ANCHOR_VERSION:
            if T is None:
                T = learn_templates(sources)
            A, info = find_anchors(a, T)
            hit = cache[name] = {"stamp": stamp, "version": ANCHOR_VERSION,
                                 "anchors": None if A is None else [[list(A[(r, c)]) for c in range(COLS)] for r in range(ROWS)],
                                 "reason": info if A is None else None}
        if hit["anchors"] is None:
            rejected[name] = hit["reason"]
        else:
            anchors[name] = {(r, c): tuple(hit["anchors"][r][c]) for r in range(ROWS) for c in range(COLS)}
    save_json(ANCHOR_CACHE, cache)
    return anchors, rejected


def largest_share(mask):
    """How much of a mask its biggest connected piece holds (1.0: one piece)."""
    n = int(mask.sum())
    if not n:
        return 0.0
    return max(len(c) for c in components(mask)) / n


def make_skull(sources, anchors, classes, canon):
    """A whole bald head for each facing, in the padded frame, for every head part to be built on.

    A head part only has the skin its own hair left showing. The skull is the part of the head every
    hairstyle covers (so it never pokes out from under one), drawn in plain skin with a darker rim,
    joined to the skin most sheets show (the face, the ears). Returns {row: RGBA frame}."""
    skull = {}
    skin_cols = [tuple(c) for c in SKIN]
    for r in range(ROWS):
        cy, cx = canon[r]
        cover = np.zeros((PH, PW))
        skin = np.zeros((PH, PW, len(SKIN)))
        n = 0
        for name, g, a in sources:
            if name not in classes or classes[name][1]["kind"] is not None:
                continue                        # hats hide the shape of the head; learn it from bare heads
            C = classes[name][0]
            for c in range(COLS):
                ay, ax = anchors[name][(r, c)]
                k = C[(r, c)]
                fr = frame(a, r, c)
                head_space = np.isin(k, (C_HEAD, C_FACE, C_HAIR)) & zones(ay)
                cover += to_canon(fr, head_space, ay, ax, canon[r])[..., 3] > 0
                hs = to_canon(fr, k == C_HEAD, ay, ax, canon[r])
                for i, col in enumerate(skin_cols):
                    skin[..., i] += (hs[..., 3] > 0) & (hs[..., :3] == col).all(-1)
                n += 1
        core = cover >= 0.92 * n
        for _ in range(2):                      # stay inside the hair's own outline
            p = np.pad(core, 1)
            core = core & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        seen = skin.sum(-1)
        mask = core | (seen >= 0.5 * n)
        # close pinholes (eyes): a gap with skull on both sides of its row and above it
        for y in range(1, PH):
            xs = np.nonzero(mask[y])[0]
            if len(xs) and mask[y - 1].any():
                row = np.zeros(PW, bool)
                row[xs.min():xs.max() + 1] = True
                mask[y] |= row & (mask[y - 1] | np.roll(mask[y - 1], 1) | np.roll(mask[y - 1], -1))
        # close notches in the outline (a parting at the crown): a gap with skull on both sides of its row and below it
        pn = np.pad(mask, 1)
        mask |= pn[1:-1, :-2] & pn[1:-1, 2:] & pn[2:, 1:-1]
        out = np.zeros((PH, PW, 4), np.uint8)
        pm = np.pad(mask, 1)
        rim = mask & ~(pm[:-2, 1:-1] & pm[2:, 1:-1] & pm[1:-1, :-2] & pm[1:-1, 2:])
        for y, x in zip(*np.nonzero(mask)):
            if seen[y, x] >= 0.5 * n:
                col = skin_cols[int(np.argmax(skin[y, x]))]       # what most sheets show here
            else:
                col = skin_cols[3] if rim[y, x] else skin_cols[1]
            out[y, x, :3] = col
            out[y, x, 3] = 255
        skull[r] = out
    return skull


SPIKE_ROWS = (2, 8)     # how tall a spike of outline taken off the top of the clothes is, at least and at most
HEM_ROWS = 3            # how far below the chin the tip of a hood's hem may stand (see outline_spikes)


def outline_spikes(k, fr, ay, keep_cols=(), small_hat=False):
    """Thin spikes standing up from the top of the clothes into where hair, a hood or a veil was: the end of its
    outline, drawn down to the shoulder in a dark shade the clothes share, so it was not followed down. Left on the
    clothes, each stands beside the shoulder of any other head like a stray hook.

    A spike is one or two pixels wide on every row, two rows tall or more, with no clothes beside it or above its
    tip and hair or a hat beside it (open air on both sides is a staff or bow tip; the head alone, the collar beside
    the neck), down to where it meets the wider clothes within a few rows, or to where it turns into a colour that
    is neither an outline shade nor one of the hair's or hat's (the collar it stands on). Its tip is no lower
    than the chin: lower down, a line of clothes beside a ponytail is the outline of the back. Only the end of a
    hood's hem, right under the hood, on the sprite's edge and in a dull dark outline, may stand a few rows lower (a
    hood drawn down to the shoulders; left on the clothes, its tips make a shelf in them). It goes to what lies
    beside and above its tip most, the hair, the hat or the head (the jaw's outline drawn in a shade the clothes share,
    which goes on from the face's outline; the line just outside it goes on from the hair's); its paler
    pixels go to the hair or the hat, whichever has their colour (the end of a veil beside the hair is the veil's, a
    ribbon in a lock of hair the hat's), and its dark ones with them where that part has their shade too. A spike
    with a paler colour neither has stays, and so does one only a small hat has (a crown or a band sits on top of the
    head; its colours by the shoulder are the clothes'). Skin (a finger, a bare shoulder's outline) and colours
    overrides.json gives as clothes stay, and so does a spike all in strong colours of the clothes of another hue
    than the hair (the edge of a red hood or cape beside blue or black hair); a spike whose foot only is in them
    leaves its foot. Returns the pixels moved."""
    keep = set(int(c) for c in keep_cols) | {(a << 16) | (b << 8) | c for a, b, c in SKIN}
    fi = fr.astype(np.int64)
    packed = fi[..., 0] << 16 | fi[..., 1] << 8 | fi[..., 2]
    body = k == C_BODY
    cols_of = {cid: set(np.unique(packed[k == cid]).tolist()) for cid in (C_HAIR, C_HAT, C_HEAD)}
    parts = (C_HAIR,) if small_hat else (C_HAIR, C_HAT)        # what a spike may join besides the head
    head_cols = cols_of[C_HAIR] | cols_of[C_HAT]

    def dark(c):
        return hls(((c >> 16) & 255, (c >> 8) & 255, c & 255))[1] <= 0.4

    def dull_dark(c):
        _, l, s = hls(((c >> 16) & 255, (c >> 8) & 255, c & 255))
        return l <= 0.4 and s < 0.3

    def spike_colour(c):
        return c in head_cols or dark(c)

    hues = [hls(fr[y, x]) for y, x in zip(*np.nonzero(k == C_HAIR))]
    hues = [(h, s) for h, l, s in hues if s >= 0.15 and 0.1 < l < 0.9]
    hair_hue = (np.angle(sum(s * np.exp(2j * np.pi * h) for h, s in hues)) / (2 * np.pi)) % 1 if hues else None

    def clothes_line(c):
        # a strong colour of the clothes, of another hue than the hair and in none of the head's colours: the edge of
        # a robe, cape, scarf or collar drawn up beside the hair (a red hood's outline beside blue hair), which on
        # another hairstyle would stand beside it as red specks
        h, l, s = hls(((c >> 16) & 255, (c >> 8) & 255, c & 255))
        if c in head_cols or c in cols_of[C_HEAD] or s < 0.35 or int((packed[body] == c).sum()) < 4:
            return False
        return hair_hue is None or min(abs(h - hair_hue), 1 - abs(h - hair_hue)) >= 1 / 9

    def run_at(y, x):
        x0 = x1 = x
        while x0 > 0 and body[y, x0 - 1]:
            x0 -= 1
        while x1 < FW - 1 and body[y, x1 + 1]:
            x1 += 1
        return x0, x1

    moved = []
    for y in range(max(ay - 6, 1), min(ay + CHIN + 1 + HEM_ROWS, FH - 1)):  # tips no lower than the chin...
        for x in range(FW):
            if not body[y, x]:
                continue
            yy, (x0, x1) = y, run_at(y, x)
            if x0 < x or body[y - 1, max(x0 - 1, 0):x1 + 2].any():      # from the run's left end, at the tip
                continue
            spike, side, base, above = [], Counter(), False, Counter()
            for xx in range(max(x0 - 1, 0), min(x1 + 2, FW)):         # what the tip goes on from: twice straight up
                if k[y - 1, xx] in (C_HAIR, C_HAT, C_HEAD, C_FACE):
                    above[C_HEAD if k[y - 1, xx] == C_FACE else int(k[y - 1, xx])] += 2 if x0 <= xx <= x1 else 1
            if y > ay + CHIN and not any(k[y - 1, xx] == C_HAT for xx in range(x0, x1 + 1)):
                continue                    # ...but the end of a hood's hem, right under the hood
            while yy < FH and len(spike) < SPIKE_ROWS[1]:
                if x1 - x0 > 1 or not all(spike_colour(int(packed[yy, xx])) for xx in range(x0, x1 + 1)):
                    base = True
                    break
                spike.append([(yy, xx) for xx in range(x0, x1 + 1)])
                for xx in (x0 - 1, x1 + 1):
                    if 0 <= xx < FW and k[yy, xx] in (C_HAIR, C_HAT, C_HEAD, C_FACE):
                        side[C_HEAD if k[yy, xx] == C_FACE else int(k[yy, xx])] += 1
                nxt = [xx for xx in range(max(x0 - 1, 0), min(x1 + 2, FW)) if yy + 1 < FH and body[yy + 1, xx]]
                if not nxt:
                    break
                runs = {run_at(yy + 1, xx) for xx in nxt}
                if len(runs) > 1:
                    base = True
                    break
                yy += 1
                x0, x1 = runs.pop()
            px = [p for row in spike for p in row]
            if (not base or not (side[C_HAIR] or side[C_HAT]) or len(spike) < SPIKE_ROWS[0]
                    or any(int(packed[p]) in keep for p in px)):
                continue
            if y > ay + CHIN and not (all(dull_dark(int(packed[p])) for p in px) and any(
                    0 <= xx < FW and k[y, xx] == C_NONE for xx in (spike[0][0][1] - 1, spike[0][-1][1] + 1))):
                continue                    # (a hood's hem ends in its dull dark outline, on the sprite's edge;
                                            # the top of a shoulder plate there is a dark shade of its colour)
            if all(clothes_line(int(packed[p])) for p in px):
                continue
            while all(clothes_line(int(packed[p])) for p in spike[-1]):     # its foot in the clothes' own colour
                spike.pop()                                                 # (a collar's edge) stays with them
            px = [p for row in spike for p in row]
            side += above
            near = max(parts + (C_HEAD,), key=lambda cid: side[cid])        # hair first on a tie
            if not side[near]:
                continue
            to = {}
            for p in px:
                cv = int(packed[p])
                if not dark(cv):
                    fits = [cid for cid in parts if cv in cols_of[cid]]
                    if not fits:
                        break
                    to[p] = max(fits, key=lambda cid: (side[cid], cid == near))
            else:
                pale = Counter(to.values())
                for p in px:
                    if p not in to:
                        cv = int(packed[p])
                        to[p] = next((cid for cid, _ in pale.most_common() if cv in cols_of[cid]), near)
                for p in px:
                    k[p] = to[p]
                    body[p] = False
                moved += px
    return moved


def hat_in_hair(name, frames, gap, hat_shift):
    """The glints of a tiara or bow left in the hair it sits on: a pixel next to the hat, in a colour the hat is drawn
    in and the hair's own ramp is not (the white highlights of a silver tiara across a blonde fringe), is the hat's.
    Left in the hair it shows as white streaks across the fringe when the hair is worn without the hat. It goes to the
    hat, and the hair under it is rebuilt with the rest of the hat's gap. frames, gap: cut_sheet's, changed in
    place; hat_shift: {(r, c): (dy, dx)} a step frame's hat was moved by to line up with its stand frame."""
    hats = [f for f in frames["hat"].values() if (f[..., 3] > 0).any()]
    if not hats:
        return
    hair_img = sheet_of(frames["hair"], PW, PH)
    if not (hair_img[..., 3] > 0).any():
        return
    main = {hex_rgb(c) for r in palette_info(hair_img, roles_named("hair", named_hair(name)), fold="hair",
                                             own_skin=64) if r["role"] == "hair" for c in r["colors"]}
    hat_cols = {tuple(v) for f in hats for v in f[f[..., 3] > 0][:, :3].tolist()}
    move = np.array([a << 16 | b << 8 | c for a, b, c in hat_cols - main - SKIN_SET - {OUTLINE, OUTLINE2}], np.int64)
    if not len(move):
        return
    for key, f in frames["hair"].items():
        dy, dx = hat_shift.get(key, (0, 0))
        h = frames["hat"][key]
        fi = f[..., :3].astype(np.int64)
        cand = (f[..., 3] > 0) & np.isin(fi[..., 0] << 16 | fi[..., 1] << 8 | fi[..., 2], move)
        while True:
            # the hat where the hair has it (a step frame's hat was moved off the hair's step)
            hm = moved(h[..., 3] > 0, dy, dx)
            p = np.pad(hm, 1)
            near = hm.copy()
            for oy in (0, 1, 2):
                for ox in (0, 1, 2):
                    near |= p[oy:oy + PH, ox:ox + PW]
            m = cand & near
            if not m.any():
                break
            got = np.zeros_like(f)
            got[m] = f[m]
            got = moved(got, -dy, -dx)
            h[got[..., 3] > 0] = got[got[..., 3] > 0]
            f[m] = 0
            cand &= ~m
            gap[key] |= m


SCRAP_PX = 30           # the largest piece of the clothes head_scraps hands to the hair or hat
CRUMB_PX = 6            # the largest speck of a hat or hair hat_crumbs/hair_crumbs hand back to the clothes


def hat_crumbs(k, ay):
    """A speck of the hat of a few pixels, apart from the rest of it and lower than the eyes, is the clothes' own colour
    taken for the hat's: a white collar under a white cap, an orange robe under an orange hat, the trim of a cape or
    a sleeve in a headdress's colours, often the end of the collar's outline that outline_spikes handed to the hat for
    its colour. On another body it floats by the neck (and, cut in a step frame only, blinks at every step): it goes
    back to the clothes. (Not on a sheet whose veil is cut from its shoulders: see veil_off.)"""
    pieces = components(k == C_HAT)
    if len(pieces) < 2:
        return
    big = max(pieces, key=len)
    for comp in pieces:
        if comp is not big and len(comp) <= CRUMB_PX and min(y for y, x in comp) > ay:
            for y, x in comp:
                k[y, x] = C_BODY


def hat_strays(k, fr):
    """A speck of the hat of a pixel or two, apart from the rest of it, with a colour the rest of the hat in that frame
    does not use (the dark outline between a cheek and the hair, below a witch's brim; the top of a strap down the
    temple whose upper pixel shares a goggle rim's grey) is not the hat's: the hat's own bits seen between strands
    (a band, a circlet) are drawn wholly in its colours. On another head it floats by the cheek; it goes to the
    hair, head or face it touches most. (A speck whose other colours the hair also uses in that frame, a veil's grey
    beside a pixel of the hair's outline, is left to hat_blinks, which weighs that colour over all the walk frames.)"""
    pieces = components(k == C_HAT)
    if len(pieces) < 2:
        return
    big = max(pieces, key=len)
    own = {tuple(fr[y, x].tolist()) for y, x in big}
    hair = {tuple(v) for v in fr[k == C_HAIR].tolist()}
    for comp in pieces:
        cols = {tuple(fr[y, x].tolist()) for y, x in comp}
        if comp is big or len(comp) > 2 or cols <= own or (cols & own and cols - own <= hair):
            continue
        touch = Counter(int(k[y + dy, x + dx]) for y, x in comp for dy, dx in N8
                        if 0 <= y + dy < FH and 0 <= x + dx < FW and k[y + dy, x + dx] in (C_HAIR, C_HEAD, C_FACE))
        if touch:
            to = touch.most_common(1)[0][0]
            for y, x in comp:
                k[y, x] = to


def hair_crumbs(k, ay):
    """A speck of the hair of a few pixels, apart from the rest of it, below the chin and shut in by the clothes all
    round, is a stud, clasp or fold of the clothes in the hair's colours: a pale clasp on silver armour, a pale fold
    of a blue robe under blue hair. On another body it is a spot of the wrong colour on the chest, and cut in a step
    frame only it blinks at every step: it goes back to the clothes. (A tip of long hair cut off by an arm or a
    carried thing touches the outside or that thing, and stays hair.)"""
    pieces = components(k == C_HAIR)
    if len(pieces) < 2:
        return
    big = max(pieces, key=len)
    for comp in pieces:
        if comp is big or len(comp) > CRUMB_PX or min(y for y, x in comp) <= ay + CHIN:
            continue
        own = set(comp)
        ring = {(y + dy, x + dx) for y, x in comp for dy in (-1, 0, 1) for dx in (-1, 0, 1)} - own
        if all(0 <= y < FH and 0 <= x < FW and k[y, x] == C_BODY for y, x in ring):
            for y, x in comp:
                k[y, x] = C_BODY


def nape_strokes(k, fr, ay):
    """Seen from behind, the head is the skull, and below it, down to the chin line, the skin is the neck between
    the hair and the collar, drawn in the lighter skin shades, the darkest only at its edges, and on the clothes. A
    piece there all in the darkest shade, with the hair over it and some of it taken for the head, is the hair's own
    lines drawn in that shade (the strokes between a blonde bob's locks and its lower edge, down to the collar): it
    goes to the hair. Left on the head (and the clothes at its ends), it shows under a shorter hairstyle as a dark
    block with two dark marks across the nape, like a face. (A dark pixel of the clothes alone by the hair's foot is
    the outline of a shoulder, and stays.) k: the classes of the back view's frame, changed in place."""
    fi = fr.astype(np.int64)
    packed = fi[..., 0] << 16 | fi[..., 1] << 8 | fi[..., 2]
    skin = np.isin(packed, [a << 16 | b << 8 | c for a, b, c in SKIN])
    darkest = packed == (SKIN[-1][0] << 16 | SKIN[-1][1] << 8 | SKIN[-1][2])
    rows = np.arange(FH)[:, None]
    zone = (rows >= ay + 2) & (rows <= ay + CHIN)
    hair = k == C_HAIR
    for comp in components(zone & skin & np.isin(k, (C_HEAD, C_BODY))):
        if not all(darkest[y, x] for y, x in comp) or not any(k[y, x] == C_HEAD for y, x in comp):
            continue
        if any(y > 0 and hair[y - 1, x] for y, x in comp):
            for y, x in comp:
                k[y, x] = C_HAIR


def head_scraps(k, ay):
    """A piece of the clothes of four pixels or more, apart from the rest of them, high on the sprite and touching
    nothing but the hair, the hat and the air, is no clothes at all: a hair tie or a bun's ribbon drawn in a colour
    the hair does not use, a fold of a veil over the hair, the end of a veil's or a bonnet's edge in a step frame
    swung away from the shoulders. Left on the body it floats beside another hairstyle; it goes to the hair or hat
    it touches most, kept as drawn (a ribbon keeps its colour). Its top must stand no lower than the chin, or, for
    a piece touching only the hat, the few rows of a hood's hem below it (smaller pieces: see loose in cut_sheet).
    Returns where the pieces were."""
    moved = np.zeros((FH, FW), bool)
    pieces = components(k == C_BODY)
    if len(pieces) < 2:
        return moved
    big = max(pieces, key=len)
    for comp in pieces:
        if comp is big or not 3 < len(comp) <= SCRAP_PX:
            continue
        inside = set(comp)
        touch = Counter(int(k[y + dy, x + dx]) for y, x in comp for dy, dx in N8
                        if 0 <= y + dy < FH and 0 <= x + dx < FW and (y + dy, x + dx) not in inside)
        if set(touch) - {C_NONE, C_HAIR, C_HAT} or not (touch[C_HAIR] or touch[C_HAT]):
            continue
        top = min(y for y, x in comp)
        if top > ay + CHIN + (HEM_ROWS if not touch[C_HAIR] else 0):
            continue
        to = C_HAIR if touch[C_HAIR] > touch[C_HAT] else C_HAT
        for y, x in comp:
            k[y, x] = to
            moved[y, x] = True
    return moved


def lock_tips(k, fr, ay):
    """The end of a lock of long hair, below the chin, drawn in shades the clothes share (a blonde lock over a suit's
    gold trim): the cut follows the lock down through them but hands its thin tip to the clothes, apart from them.
    Left on the body it floats beside the waist under another hairstyle. A piece of the clothes apart from the rest
    of them, hanging from the hair, touching nothing else but the air, is the hair's if it is drawn mostly in the
    shades of the hair right round it (the lock it ends), or lies inside the hair on every side (a highlight of a
    hat hanging down the back, cut with the hair). Not a wrist (it has skin in it), and not a pauldron's tip beside
    long hair, in shades of its own. Returns where the pieces were."""
    moved = np.zeros((FH, FW), bool)
    pieces = components(k == C_BODY)
    if len(pieces) < 2:
        return moved
    big = max(pieces, key=len)
    for comp in pieces:
        if comp is big or len(comp) > SCRAP_PX or min(y for y, x in comp) <= ay + CHIN:
            continue
        inside = set(comp)
        touch = Counter(int(k[y + dy, x + dx]) for y, x in comp for dy, dx in N8
                        if 0 <= y + dy < FH and 0 <= x + dx < FW and (y + dy, x + dx) not in inside)
        if set(touch) - {C_NONE, C_HAIR} or not touch[C_HAIR]:
            continue
        if not any(y and 0 <= x + dx < FW and k[y - 1, x + dx] == C_HAIR for y, x in comp for dx in (-1, 0, 1)):
            continue
        cols = [tuple(fr[y, x].tolist()) for y, x in comp]
        if any(c in SKIN_SET for c in cols):
            continue
        near = {tuple(fr[y + dy, x + dx].tolist()) for y, x in comp for dy in range(-2, 3) for dx in range(-2, 3)
                if 0 <= y + dy < FH and 0 <= x + dx < FW and k[y + dy, x + dx] == C_HAIR}
        if 2 * sum(c in near for c in cols) < len(comp) and set(touch) != {C_HAIR}:
            continue
        for y, x in comp:
            k[y, x] = C_HAIR
            moved[y, x] = True
    return moved


def veil_colours(C, a, A):
    """For a sheet whose veil hangs to the shoulders, blended into the hair (overrides.json "veil"; its hat and hair
    are dropped): the colours the clothes use lower down, below the hem's few rows (see veil_off)."""
    low = set()
    for (r, c), k in C.items():
        fr, ay = frame(a, r, c), A[(r, c)][0]
        rows = np.arange(FH)[:, None] > ay + CHIN + HEM_ROWS
        low |= set(map(tuple, fr[(k == C_BODY) & rows].tolist()))
    return low


def veil_off(k, fr, ay, low):
    """The ends of the veil and of the hair under it, left on the shoulders down to the hem's rows below the chin:
    a pixel of the body there in a colour the clothes use nowhere lower down, and not skin, is the veil's. It goes
    with the dropped hat, and the shoulders under it are rebuilt."""
    rows = np.arange(FH)[:, None] <= ay + CHIN + HEM_ROWS
    for y, x in zip(*np.nonzero((k == C_BODY) & rows)):
        col = tuple(int(v) for v in fr[y, x])
        if col not in low and col not in SKIN_SET:
            k[y, x] = C_HAT


BLINK_PX = 12           # the most pixels of one colour hat_blinks takes off a hat in one frame


def hair_rim(C, frs):
    """Hair drawn round the face inside a hood (a nun's green hair) is outlined in its own darkest shade, and where
    that outline meets the hood the segmenter can give it to the hat. On another hairstyle it frames the face in
    this one's colour (dark green crumbs by a brown-haired cheek). A colour the hair uses that the hat uses nowhere
    but against the hair, in any frame, is the hair's: those pixels go to the hair, so the hat's allow mask lets
    the composite's own hair show there. Hoods and the like only (a tiara in a blonde's shades, all of it lying on
    the hair, stays the hat's; so does a pixel with the hat's own colours on all four sides, a headband's tail
    drawn over the hair)."""
    hair_cols = set()
    for rc, k in C.items():
        fr = frs[rc]
        hair_cols |= {tuple(v) for v in fr[k == C_HAIR].tolist()}
    hair_cols -= SKIN_SET | {OUTLINE, OUTLINE2, SHINE}
    found, bad = {}, set()
    for rc, k in C.items():
        fr = frs[rc]
        for y, x in zip(*np.nonzero(k == C_HAT)):
            col = tuple(fr[y, x].tolist())
            if col not in hair_cols:
                continue
            if all(0 <= y + dy < FH and 0 <= x + dx < FW and k[y + dy, x + dx] == C_HAT
                   and tuple(fr[y + dy, x + dx].tolist()) not in hair_cols
                   for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                continue
            if any(0 <= y + dy < FH and 0 <= x + dx < FW and k[y + dy, x + dx] == C_HAIR for dy, dx in N8):
                found.setdefault(col, []).append((rc, y, x))
            else:
                bad.add(col)
    for col, px in found.items():
        if col not in bad:
            for rc, y, x in px:
                C[rc][y, x] = C_HAIR


def hat_blinks(C, frs):
    """A colour the sheet draws its hair in, left on the hat's edge in only one or two walk frames of a facing: the
    hair's edge drawn above a bandana in one stand frame, the hair's outline under a brim in one step. On another
    hairstyle it is a line of the wrong colour round the hat that blinks as the character walks. Where it touches
    the hair it is the hair's; where it touches nothing but the hat and the air it is the background, as in the
    other frames (touching the clothes, head or face, it stays)."""
    hair_n, hat_n = Counter(), Counter()
    for key, k in C.items():
        hair_n.update(map(tuple, frs[key][k == C_HAIR].tolist()))
        hat_n.update(map(tuple, frs[key][k == C_HAT].tolist()))

    def near(mask, conn):
        p = np.pad(mask, 1)
        out = np.zeros(mask.shape, bool)
        for dy, dx in conn:
            out |= p[1 + dy:1 + dy + mask.shape[0], 1 + dx:1 + dx + mask.shape[1]]
        return out
    for r in range(ROWS):
        per = [Counter(map(tuple, frs[(r, c)][C[(r, c)] == C_HAT].tolist())) for c in range(COLS)]
        for col in set().union(*per):
            on = [c for c in range(COLS) if per[c][col]]
            if len(on) > 2 or hair_n[col] < 3 * hat_n[col]:
                continue
            for c in on:
                k, fr = C[(r, c)], frs[(r, c)]
                m = (k == C_HAT) & (fr == np.array(col, fr.dtype)).all(-1)
                if m.sum() > BLINK_PX or (m & ~near(k != C_HAT, ((-1, 0), (1, 0), (0, -1), (0, 1)))).any():
                    continue
                hair = m & near(k == C_HAIR, N8)
                other = near(np.isin(k, (C_BODY, C_HEAD, C_FACE)), N8)
                air = m & ~hair & ~other
                k[hair] = C_HAIR
                k[air] = C_NONE


FACINGS = {"down": DOWN, "left": LEFT, "right": RIGHT, "up": UP}
PART_CLASS = {"body": C_BODY, "head": C_HEAD, "face": C_FACE, "hair": C_HAIR, "hat": C_HAT}


def recut(C, A, stem, frs):
    """overrides.json "recut": pixels the cut gives to the wrong part, each entry [facing, part, right part, top row,
    bottom row, left column, right column] and, if only some walk frames are wrong, a list of them (0-3), and, if only
    some colours in the box are, a list of those ("#rrggbb"). In that box of the facing's first (listed) frame, and
    in the same box moved with the head in its other frames, what the cut gave to the one part goes to the other (a
    gown's collar frills, drawn in the hat's pinks beside the jaw, are the clothes; the hair's outline beside a hood
    drawn a pixel narrower in a step is the hair; so are the hair's shadow shades along a hood's inner edge).
    Returns, per frame, the pixels it moved: they keep the colours drawn (an earring hanging under the hair, in the
    dress's reds, is not a speck of the dress to dye with the hair)."""
    moved = {key: np.zeros((FH, FW), bool) for key in C}
    for entry in (overrides().get(stem) or {}).get("recut", []):
        facing, was, to, y0, y1, x0, x1 = entry[:7]
        cols, colours = range(COLS), None
        for extra in entry[7:]:
            if extra and isinstance(extra[0], str):
                colours = [[int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)] for h in extra]
            else:
                cols = extra
        r = FACINGS[facing]
        by, bx = A[(r, cols[0])]
        for c in cols:
            ay, ax = A[(r, c)]
            k = C[(r, c)]
            box = np.zeros((FH, FW), bool)
            box[max(0, y0 + ay - by):max(0, y1 + 1 + ay - by), max(0, x0 + ax - bx):max(0, x1 + 1 + ax - bx)] = True
            if colours is not None:
                box &= np.isin(frs[(r, c)] @ np.array([65536, 256, 1]), [(cr << 16) | (cg << 8) | cb for cr, cg, cb in colours])
            box &= k == PART_CLASS[was]
            k[box] = PART_CLASS[to]
            moved[(r, c)] |= box
    return moved


def cut_sheet(name, a, A, canon, C=None, info=None, skull=None):
    """Build one sheet's part images (classifying it first unless C and info are given).
    Returns (parts, extras, info, C)."""
    if C is None:
        C, info = settle_tips(name, a, A, *classify_sheet(name, a, A))
    covers = bool(info["covers"])
    forced_body = [int(c.lstrip("#"), 16) for c in (overrides().get(name[:-4]) or {}).get("body", [])]
    veil = veil_colours(C, a, A) if (overrides().get(name[:-4]) or {}).get("veil") else None
    # overrides.json "hair_beside": "show": a small cap perched on the crown, with no brim, hides no hair beside or
    # above it (the bun, the pigtail buns or the root of a ponytail another hairstyle draws there), though its own
    # sheet's hair is cut as for any hat on top
    beside = (overrides().get(name[:-4]) or {}).get("hair_beside") == "show"
    body = np.zeros((ROWS * FH, COLS * FW, 4), np.uint8)
    guess = np.zeros((ROWS * FH, COLS * FW), np.uint8)
    frames = {s: {} for s in HEAD_SPACE}
    hhole, allow, under, gap, hat_shift, figure = {}, {}, {}, {}, {}, {}
    # the clean-up of each frame's classes first, for all the frames (hat_blinks compares the walk frames)
    frs, scraps = {}, {}
    for r in range(ROWS):
        for c in range(COLS):
            fr, k = frame(a, r, c).copy(), C[(r, c)]
            ay = A[(r, c)][0]
            # a few pixels apart from the sprite on the frame's edge are a stray mark in the sheet (the end of a line
            # drawn across from the next frame), not part of the character
            pieces = components(k != C_NONE)
            if len(pieces) > 1:
                for comp in pieces:
                    if len(comp) <= 6 and any(y in (0, FH - 1) or x in (0, FW - 1) for y, x in comp):
                        for y, x in comp:
                            k[y, x] = C_NONE
            outline_spikes(k, fr, ay, forced_body, info["kind"] == "small")
            if veil is not None:
                veil_off(k, fr, ay, veil)
            scraps[(r, c)] = head_scraps(k, ay) | lock_tips(k, fr, ay)
            if veil is None:
                hat_crumbs(k, ay)
            hat_strays(k, fr)
            hair_crumbs(k, ay)
            if r == UP:
                nape_strokes(k, fr, ay)
            frs[(r, c)] = fr
    hat_blinks(C, frs)
    if info["kind"] == "cover":
        hair_rim(C, frs)
    # handing the hat's edge to the hair there can leave a speck of the hat apart from the rest (a hood's hem
    # below the hair in a step): the crumbs and strays are looked for again
    for key, k in C.items():
        if veil is None:
            hat_crumbs(k, A[key][0])
        hat_strays(k, frs[key])
    for key, m in recut(C, A, name[:-4], frs).items():
        scraps[key] = scraps[key] | m
    outlines = sheet_outlines(C, frs)
    for r in range(ROWS):
        for c in range(COLS):
            fr, k = frs[(r, c)], C[(r, c)]
            scrap = scraps[(r, c)]
            ay, ax = A[(r, c)]

            def paint_like(px, cls, where, foreign=frozenset()):
                # pixels of the clothes handed to the hair or hat take its colours: kept, a pixel of a red dress in
                # black hair is a red speck on the hair it moves with, dyed with the hair a pink one in blonde hair.
                # Skin, the outlines and any colour the hair itself uses stay as drawn (but not the 'foreign' ones)
                own = (set(map(tuple, fr[k == cls].tolist())) - foreign) | SKIN_SET | {OUTLINE, OUTLINE2, SHINE}
                for y, x in px:
                    if not where[y, x] or tuple(int(v) for v in fr[y, x]) in own:
                        continue
                    near = Counter(tuple(int(v) for v in fr[y + dy, x + dx]) for dy, dx in N8
                                   if 0 <= y + dy < FH and 0 <= x + dx < FW and k[y + dy, x + dx] == cls)
                    near = [v for v, n in near.most_common() if v not in foreign]
                    fill = [v for v in near if v not in (OUTLINE, OUTLINE2)] or near
                    if fill:
                        fr[y, x] = fill[0]
            sl =(slice(r * FH, (r + 1) * FH), slice(c * FW, (c + 1) * FW))
            m = k == C_BODY
            bf = np.zeros((FH, FW, 4), np.uint8)
            bf[m, :3] = fr[m]
            bf[m, 3] = 255
            below = ~zones(ay)

            def loose(filled=None):
                # a piece of the clothes of one to three pixels apart from the rest of the body showed between
                # strands of hair or beside a hat (a collar pixel behind a ponytail, the end of a wire): on another
                # hair it floats in the air, and as the only cloth seen on its row it would colour the whole rebuilt
                # row. It goes with the hair or hat it touches; one touching only the head is the head's; one touching
                # nothing is a stray mark in the sheet. Returns where the pieces were
                out = np.zeros((FH, FW), bool)
                pieces = components(bf[..., 3] > 0)
                if len(pieces) > 1 and max(len(p) for p in pieces) > 3:
                    for comp in pieces:
                        if len(comp) > 3:
                            continue
                        votes = Counter(int(k[y + dy, x + dx]) for y, x in comp for dy, dx in N8
                                        if 0 <= y + dy < FH and 0 <= x + dx < FW
                                        and k[y + dy, x + dx] in (C_HAIR, C_HAT, C_HEAD, C_FACE))
                        best = votes.most_common(1)[0][0] if votes else C_NONE
                        if best in (C_HAIR, C_HAT):
                            paint_like(comp, best, k == C_BODY)
                        for y, x in comp:
                            bf[y, x] = 0
                            out[y, x] = True
                            if filled is not None:
                                filled[y, x] = False
                            if k[y, x] == C_BODY:
                                k[y, x] = C_HEAD if best == C_FACE else best
                return out
            was = loose()
            # ...but a piece all in skin shades (the outline of a braid hanging over the shoulder) says nothing of
            # how wide the clothes are
            for comp in components(was):
                if all(tuple(int(v) for v in fr[y, x][:3]) in SKIN_SET for y, x in comp):
                    for y, x in comp:
                        was[y, x] = False
            hole = below & np.isin(k, (C_HAIR, C_HAT))
            # rebuild what hair or a hat covered; seen from behind, the front view shows where the body is. The
            # pieces handed to the hair still mark how wide the body is there
            front = body[DOWN * FH:(DOWN + 1) * FH, c * FW:(c + 1) * FW] if r == UP else None
            fg = guess[DOWN * FH:(DOWN + 1) * FH, c * FW:(c + 1) * FW] > 0 if r == UP else None
            filled = rebuild_body(bf, hole, r, ax, front, extent=was & hole, front_guess=fg, outlines=outlines)
            # ...and a piece the rebuild left apart from the rest
            loose(filled)
            # ...and a piece wholly rebuilt, that touches none of the clothes it was rebuilt from (the rebuild reached
            # out to a scrap beyond a ponytail, then the scrap went with the hair): it would float beside another hair
            pieces = components(bf[..., 3] > 0)
            if any(not filled[y, x] for comp in pieces for y, x in comp):
                for comp in pieces:
                    if all(filled[y, x] for y, x in comp):
                        for y, x in comp:
                            bf[y, x] = 0
                            filled[y, x] = False
            # ...and the specks of the clothes left in long hair low on the head, not touching the body (between the
            # strands; see segment.cloth_in_hair). Not a piece head_scraps handed over: that keeps its colours
            if info.get("cloth_in_hair"):
                foreign = {hex_rgb(v) for v in info["cloth_in_hair"]}
                low = np.argwhere((k == C_HAIR) & (np.arange(FH)[:, None] >= ay + CLOTH_LOW) & ~scrap)
                paint_like([(y, x) for y, x in low.tolist() if tuple(int(v) for v in fr[y, x]) in foreign],
                           C_HAIR, k == C_HAIR, foreign)
            body[sl] = bf
            guess[sl][filled] = 255
            for slot, cid in (("head", C_HEAD), ("face", C_FACE), ("hair", C_HAIR), ("hat", C_HAT)):
                frames[slot][(r, c)] = to_canon(fr, k == cid, ay, ax, canon[r])
            gap[(r, c)] = frames["hat"][(r, c)][..., 3] > 0       # where the hat hid this sheet's hair
            # what lay under and around the hair in this sheet, down to the shoulders: the composer fills a gap
            # another head or body leaves inside the sprite from it. Alpha 255: skin or face; 128: background
            # here (a loop of hair is meant to be see-through); 0: clothes, the hat, or nothing known (254: what the
            # cut later gives the hair or the hat, or drops, known only in the sheet's own look: see clear_under).
            zone = (np.arange(FH)[:, None] <= ay + CHIN + 8) & np.ones((1, FW), bool)
            fi = fr.astype(np.int64)
            skin_px = np.isin(fi[..., 0] << 16 | fi[..., 1] << 8 | fi[..., 2], [a << 16 | b << 8 | c for a, b, c in SKIN])
            u = to_canon(fr, zone & (np.isin(k, (C_HEAD, C_FACE)) | ((k == C_BODY) & skin_px)), ay, ax, canon[r])
            bgm = to_canon(np.zeros((FH, FW, 3), np.uint8), zone & (k == C_NONE), ay, ax, canon[r])[..., 3] > 0
            u[bgm, 3] = 128
            under[(r, c)] = u
            figure[(r, c)] = to_canon(np.zeros((FH, FW, 3), np.uint8), np.isin(k, (C_BODY, C_HEAD, C_FACE, C_HAIR)),
                                      ay, ax, canon[r])[..., 3] > 0
            # head holes: what covered the skull in this sheet, inside the head's outline on each row
            hz = zones(ay)
            hm = np.zeros((FH, FW), bool)
            for y in range(FH):
                xs = np.nonzero(k[y] == C_HEAD)[0]
                if hz[y, 0] and len(xs):
                    hm[y, xs.min():xs.max() + 1] = True
            hm &= (k != C_HEAD)
            hhole[(r, c)] = to_canon(np.zeros((FH, FW, 3), np.uint8), hm, ay, ax, canon[r])[..., 3][..., None]
            # where hair may show under this hat: where this sheet showed hair or head, and below the hat
            hatm = k == C_HAT
            # a piece of the hat seen only between strands of hair (a headband behind the fringe): on another
            # hairstyle it would float on the forehead or over an eye, so it is marked (128 in the allow mask, where
            # hair still shows) and the composer draws it only where hair lies around it again
            peek = np.zeros((FH, FW), bool)
            for comp in components(hatm):
                if len(comp) <= PEEK:
                    piece = np.zeros((FH, FW), bool)
                    piece[tuple(np.array(comp).T)] = True
                    ring = grow(piece) & ~hatm
                    if ring.any() and (k[ring] == C_HAIR).mean() >= 0.6:
                        peek |= piece
            if c in (1, 3) and hatm.any():
                # a hat drawn without the walk bob: in a step frame it is the stand frame's hat a pixel off (the artist
                # left it where it was while the face stepped down). Over another hair it would jump against the
                # hair at every step, so it goes back to where the stand frame has it
                d = rigid_step(frames["hat"][(r, 0)], frames["hat"][(r, c)])
                if d:
                    hat_shift[(r, c)] = d
                    frames["hat"][(r, c)] = moved(frames["hat"][(r, c)], -d[0], -d[1])
                    hatm = moved(hatm, -d[0], -d[1])
                    peek = moved(peek, -d[0], -d[1])
            if hatm.any() and info["kind"] != "small" and not beside:
                # a band, bow or tiara sits on whatever hair is there, and hides none of it.
                # Otherwise hair may show wherever this sheet showed hair or skin (another hairstyle lies over the same
                # head), and anywhere below the hat's lower edge; it is hidden only where this sheet showed
                # nothing beside or above the hat (where a taller or wider hairstyle would poke through it) and
                # under the hat itself. The lower edge is taken column by column, so hair hanging below the
                # rim of a wide hat or headdress shows; beyond the hat's sides, its outermost column's edge counts
                # (a brim's tip: hair wider than the brim does not rise past it). But a hat or cap narrower than the
                # hair, the hair running on past its side along its lower edge (a fez, a cap perched on the crown),
                # sits on the hair: past that side hair shows at any height, or a fuller hairstyle's sides or buns
                # would be sliced off level with the cap's edge, out in the air beside it.
                # On a hat or cap, a tie, ribbon or string hanging beside the face below a gap does not lower the
                # edge: hair beside it, under the brim, shows. Only a piece that starts above the brow (a feather over
                # the crown) does. A hood, veil or helmet wraps the face, so all of it counts: hair does not poke out
                # of its face opening.
                cols = np.nonzero(hatm.any(0))[0]
                low = np.full(FW, -1)
                for x in cols:
                    ys = np.nonzero(hatm[:, x])[0]
                    runs = np.split(ys, np.nonzero(np.diff(ys) > 1)[0] + 1)
                    keep = ([run for run in runs if run[0] < ay - 3] if info["kind"] == "top" else runs) or runs[:1]
                    low[x] = keep[-1][-1]
                seen = np.isin(k, (C_HAIR, C_HEAD, C_FACE))
                edge = {}
                for x0, d in ((cols.min(), -1), (cols.max(), 1)):
                    run = 0
                    for y in (low[x0] - 1, low[x0]):
                        n = 0
                        while 0 <= y and 0 <= x0 + d * (n + 1) < FW and seen[y, x0 + d * (n + 1)]:
                            n += 1
                        run = max(run, n)
                    edge[d] = -1 if info["kind"] == "top" and run >= 2 else low[x0]
                low[:cols.min()] = edge[-1]
                low[cols.max() + 1:] = edge[1]
                show = seen | (np.arange(FH)[:, None] > low[None, :])
                show &= ~hatm
                # a notch in the hat's own edge (the ragged hem of a veil seen from behind), where this sheet showed
                # its clothes through it: the hair under the hat shows there, or the notch is a hole down to another
                # body's collar. Not where it showed the background: a taller hairstyle does not poke through that.
                # (Past the frame's edge counts as background, or a hat touching the edge would close onto it.)
                shut = ~grow(~grow(np.pad(hatm, 1)))[1:-1, 1:-1]
                if r == UP:
                    # seen from behind, so is a slot beside a fold of the hem that hangs lower and turns out a pixel at
                    # its foot: the hat above it and below it in the same column
                    shut |= np.maximum.accumulate(hatm, 0) & np.maximum.accumulate(hatm[::-1], 0)[::-1]
                for comp in components(shut & ~hatm & ~show & (k == C_BODY)):
                    if len(comp) <= 6:
                        show[tuple(np.array(comp).T)] = True
            else:
                show = np.ones((FH, FW), bool)
            al = np.where(mask_to_canon(show, ay, ax, canon[r]), 255, 0).astype(np.uint8)
            al[to_canon(np.zeros((FH, FW, 3), np.uint8), peek, ay, ax, canon[r])[..., 3] > 0] = 128
            allow[(r, c)] = al[..., None]
        if info["kind"] != "small" and all((frames["hat"][(r, c)][..., 3] > 0).any() for c in range(COLS)):
            # a step frame's hat is drawn a little differently (a neck guard swung lower, a hood's hem lifted), and its
            # lower edge, carried out past its sides, moves with it: hair beside the hat would show while standing and
            # vanish at each step, or poke out of the hood's side for one frame. Outside the hats, a step frame shows
            # hair where the stand frames do.
            stand = (allow[(r, 0)][..., 0] == 255) | (allow[(r, 2)][..., 0] == 255)
            worn = (frames["hat"][(r, 0)][..., 3] > 0) | (frames["hat"][(r, 2)][..., 3] > 0)
            # a notch of the background between two runs of the standing frames' hats in a column (above a flap's
            # tip that curls out under it while standing), where a step's hat, within a column either side, ends
            # higher than theirs and the step shows hair below its end: the step lifts the tip, and the hair hanging
            # below it shows through the notch in that step (see below). So it does while standing, or the lock's
            # top is cut back to the tip there, a dent of the background between the hood and the lock that comes
            # and goes with the steps. Not a gap the standing frames' hats close round the neck or the clothes, nor
            # one no step shows hair in (a helmet's slot), or the hair would poke through it in every frame
            wlow = np.where(worn.any(0), PH - 1 - np.argmax(worn[::-1], 0), -1)
            lift = np.zeros(worn.shape, bool)
            for c in (1, 3):
                hat = frames["hat"][(r, c)][..., 3] > 0
                low = np.where(hat.any(0), PH - 1 - np.argmax(hat[::-1], 0), PH)
                slow = np.pad(np.where(hat.any(0), low, -1), 1, constant_values=-1)
                lifted = np.maximum(np.maximum(slow[:-2], slow[1:-1]), slow[2:]) < wlow
                lift |= ((allow[(r, c)][..., 0] == 255) & ~figure[(r, c)] & lifted[None, :]
                         & (np.arange(PH)[:, None] > low[None, :]))
            dent = (np.maximum.accumulate(worn, 0) & np.maximum.accumulate(worn[::-1], 0)[::-1] & ~worn & lift
                    & ~figure[(r, 0)] & ~figure[(r, 2)])
            for c in (0, 2):
                al = allow[(r, c)][..., 0]
                al[dent & (al == 0)] = 255
            stand = (allow[(r, 0)][..., 0] == 255) | (allow[(r, 2)][..., 0] == 255)
            for c in (0, 2):
                # so can the two standing frames' hats differ by a pixel the artist drew (a hood's back a pixel further
                # out in one of them), the lower edge carried out past its side moving with it: hair beside the hat
                # would show in one standing frame and not the other, and blink as the character walks. Outside both
                # their hats, each shows hair where either does
                al = allow[(r, c)][..., 0]
                m = ~worn & (al != 128)
                al[m] = np.where(stand[m], 255, 0)
            for c in (1, 3):
                al = allow[(r, c)][..., 0]
                # (not below the step's own hat in a column it covers: a bandana's tail the step swings out past the
                # standing frames' hats hides no more of the hair hanging below its end than any hat's edge does, or a
                # ribbon hanging below it while standing is cut off at the tail's end for one step. But only past the
                # standing frames' hats' columns, or where the step frame showed the air (a hood's hem drawn a row
                # shorter, the hair below closing the notch): where a standing frame's hat covers the column and the
                # step showed the face or clothes, a helmet's chin guard left off in the step, the standing frames
                # say hair is hidden there, or a lock pops out at the chin for one step)
                # (nor in a notch of the background in the side of the standing frames' hats, above their lowest
                # pixel in that column: a hood's front lock drawn a column narrower in the step ends that column above
                # the notch beside the face, and another hairstyle would poke out of the hood's front for one step)
                hat = frames["hat"][(r, c)][..., 3] > 0
                low = np.where(hat.any(0), PH - 1 - np.argmax(hat[::-1], 0), PH)
                tip = np.arange(PH)[:, None] > low[None, :]
                wlow = np.where(worn.any(0), PH - 1 - np.argmax(worn[::-1], 0), -1)
                # (only where the step's hat, within a column either side, reaches as low as the standing frames'
                # hats: its side drawn narrower. Where it ends higher, the step lifts the tip of a flap that curls
                # out under a notch while standing, and the hair hanging below the tip shows through the notch)
                slow = np.pad(np.where(hat.any(0), low, -1), 1, constant_values=-1)
                near = np.maximum(np.maximum(slow[:-2], slow[1:-1]), slow[2:])
                notch = (np.arange(PH)[:, None] < wlow[None, :]) & (near >= wlow)[None, :]
                m = ~hat & ~worn & (al != 128) & ~(tip & (~worn.any(0)[None, :] | (~figure[(r, c)] & ~notch)))
                al[m] = np.where(stand[m], 255, 0)
                # where a stand frame's hat reaches and the step's does not, and the step frame showed the background
                # there (the hat's side drawn a pixel narrower, not its hem lifted off the clothes), hair shows no
                # more than while standing: another hairstyle's locks would fill the notch for one step. Not in a
                # slot of background between the step's hat and the figure on the same row (a cape swung off the
                # back): the hair under it hangs into the gap, as its own sheet draws it, and is not cut in two. Nor
                # below the step's hat in a column it covers (a hood's flap tip lifted a row or two in the step): the
                # hair hanging below the tip would be cut off a row short of it, a notch of the clothes showing
                # between the hood and the hair for one step
                m = ~hat & worn & (al == 255) & (under[(r, c)][..., 3] == 128) & ~slot_between(hat, figure[(r, c)]) & ~tip
                al[m] = np.where(stand[m], 255, 0)
        steady_rebuild(body, guess, r, A)
        steady_stand(body, guess, a, C, r, A)
    levelled = {}
    if skull is not None:
        # every head is whole: the shared skull with this sheet's own skin over it
        for (r, c), f in frames["head"].items():
            whole = skull[r].copy()
            m = f[..., 3] > 0
            # a speck of skin showing between the strands of a fringe or the links of a circlet is not this
            # head's shape: on another hairstyle it reads as freckles. Keep only specks that stick out (ears).
            sk = skull[r][..., 3] > 0
            drop = np.zeros_like(m)
            for comp in components(m):
                if len(comp) <= 3 and all(sk[y, x] for y, x in comp):
                    for y, x in comp:
                        m[y, x] = False
                        drop[y, x] = True
            # ...nor are the shadows strands of hair cast on the forehead: above the eyes, inside the skull, the
            # skull's plain skin replaces this sheet's darker shades
            ps = np.pad(sk, 1)
            inner = sk & ps[:-2, 1:-1] & ps[2:, 1:-1] & ps[1:-1, :-2] & ps[1:-1, 2:]
            fi = f[..., :3].astype(np.int64)
            dark = np.isin(fi[..., 0] << 16 | fi[..., 1] << 8 | fi[..., 2],
                           [a << 16 | b << 8 | c for a, b, c in SKIN[2:]])
            lev = m & dark & inner & (np.arange(PH)[:, None] <= canon[r][0] - 3)
            m &= ~lev
            whole[m] = f[m]
            # (what they were, and the specks, for the sheet's own look: see build's "own_shade"; alpha 254: a speck)
            levelled[(r, c)] = np.where(lev[..., None], f, 0).astype(np.uint8)
            levelled[(r, c)][drop, :3] = f[drop, :3]
            levelled[(r, c)][drop, 3] = 254
            # a piece of skin apart from the head above the brow is skin colour in the hair or a hat (an ear is lower),
            # and one of a pixel or two is an earlobe between strands: on another hairstyle both float beside it
            pieces = components(whole[..., 3] > 0)
            if len(pieces) > 1:
                main = max(pieces, key=len)
                for comp in pieces:
                    if comp is not main and (len(comp) <= 2 or max(y for y, x in comp) < canon[r][0] - 5):
                        for y, x in comp:
                            whole[y, x] = 0
            frames["head"][(r, c)] = whole
    if info["kind"] == "small":
        hat_in_hair(name, frames, gap, hat_shift)
        for (r, c), f in frames["hair"].items():
            rebuild_hair(f, gap[(r, c)], skull[r][..., 3] > 0 if skull is not None else None,
                         back=r == UP)
    if skull is not None and info["kind"] in (None, "small"):
        # a high collar, a ruff or a raised cape hides the back of the head: the hair stops at it, and on a body
        # without one the bare scalp shows under the hair. Seen from behind or (behind the ear) from the side,
        # the skull the clothes hid is hair
        xs = np.arange(PW)[None, :]
        for (r, c), f in frames["hair"].items():
            if r == DOWN or not (f[..., 3] > 0).any():
                continue
            ay, ax = A[(r, c)]
            cx = canon[r][1]
            back = np.ones((PH, PW), bool) if r == UP else (xs >= cx + 4) if r == LEFT else (xs <= cx - 4)
            sk = skull[r][..., 3] > 0
            hid = (to_canon(frame(a, r, c), C[(r, c)] == C_BODY, ay, ax, canon[r])[..., 3] > 0) & sk & back
            hid &= ~(f[..., 3] > 0)
            if hid.sum() >= 3:
                rebuild_hair(f, hid, sk, back=True, up=True)
    for f in frames["hair"].values():
        # a pixel or two of hair apart from the rest (a sideburn's tip past the cheek, a speck between the strands of
        # a fringe) floats beside another head
        pieces = components(f[..., 3] > 0)
        if len(pieces) > 1 and max(len(p) for p in pieces) > 10:
            for comp in pieces:
                if len(comp) <= 2:
                    for y, x in comp:
                        f[y, x] = 0
    own = {}
    for (r, c) in frames["hair"]:
        # the sheet's own body, head and face in head space, under each frame of the hair
        ay, ax = A[(r, c)]
        b = body[r * FH:(r + 1) * FH, c * FW:(c + 1) * FW]
        own[(r, c)] = [to_canon(b[..., :3], b[..., 3] > 0, ay, ax, canon[r])] + [
            frames[s][(r, c)] for s in ("head", "face") if (r, c) in frames[s]]
    lone = lone_skin(frames["hair"], own)
    parts = {"body": body}
    for slot in HEAD_SPACE:
        parts[slot] = sheet_of(frames[slot], PW, PH)
    extras = {"guess": guess, "head_holes": sheet_of(hhole, PW, PH)[..., 0], "allow": sheet_of(allow, PW, PH)[..., 0],
              "under": sheet_of(under, PW, PH), "levelled": sheet_of(levelled, PW, PH) if levelled else None,
              "lone": lone}
    return parts, extras, info, C


def lone_skin(hair, own):
    """Drop from the hair a pixel of skin that lies alone in it in one frame of a facing and near no skin of the hair in
    that facing's other frames, where its own sheet's head, face or body has skin under it: the dark line between two
    strands of a fringe closed to a single pixel in one step, a rim pixel of the neck caught at the hair's edge. The
    other frames give that skin to the head or the body, and on another figure it is a dark dot in the hair, there for
    one step. Over clothes or nothing (the rim of a hand that hangs under the end of long hair seen from behind, where
    the body under the hair is rebuilt in its clothes) it stays: dropped, the hair's own sheet would lose the hand. A
    skin shade the hair is drawn in (as many pixels as palette_info's own_skin, 64) is the hair's own colour and stays.
    own: per frame, the sheet's own body, head and face in head space. Returns what it dropped, [(row, col, y, x,
    (r, g, b)), ...] in head space: under the sheet's own hair it is drawn back (see build's "own_shade")."""
    dropped = []
    n = Counter()
    for f in hair.values():
        n.update(map(tuple, f[f[..., 3] > 0][:, :3].tolist()))
    cols = [a << 16 | b << 8 | c for a, b, c in SKIN if n.get((a, b, c), 0) < 64]
    if not cols:
        return dropped
    sk = {}
    for rc, f in hair.items():
        fi = f[..., :3].astype(np.int64)
        sk[rc] = (f[..., 3] > 0) & np.isin(fi[..., 0] << 16 | fi[..., 1] << 8 | fi[..., 2], cols)
    for (r, c), m in sk.items():
        if not m.any():
            continue
        near = np.zeros_like(m)
        for (r2, c2), m2 in sk.items():
            if r2 == r and c2 != c and m2.any():
                p = np.pad(m2, 1)
                for dy in (0, 1, 2):
                    for dx in (0, 1, 2):
                        near |= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
        for comp in components(m):
            y, x = comp[0]
            under = [tuple(int(v) for v in l[y, x, :3]) for l in own[(r, c)] if l[y, x, 3]]
            if len(comp) == 1 and not near[y, x] and under and all(u in SKIN_SET for u in under):
                dropped.append((int(r), int(c), int(y), int(x), tuple(int(v) for v in hair[(r, c)][y, x, :3])))
                hair[(r, c)][y, x] = 0
    return dropped


def gates(name, info, C):
    """Which parts of a sheet are worth keeping: ({slot: bool}, {slot: why not})."""
    kind = info["kind"]
    keep = {"body": True, "head": True, "face": True, "hair": True, "hat": kind is not None}
    why = {}
    hat_front, hat_back = C[(DOWN, 0)] == C_HAT, C[(UP, 0)] == C_HAT
    if kind is not None:
        need = SMALL_MIN if kind == "small" else 30
        if hat_front.sum() < need and hat_back.sum() < need:
            keep["hat"] = False
            why["hat"] = f"only {int(hat_front.sum())} px of headwear found facing down"
        elif kind != "small" and max(largest_share(hat_front), largest_share(hat_back)) < 0.5:
            keep["hat"] = False
            why["hat"] = "the headwear found is in scattered pieces"
        if kind != "small":
            keep["hair"] = False          # hair cut around a hat is kept only under that hat
        else:
            # a band, tiara or bow sits in the hair: the hair is kept (its gap rebuilt) unless the piece hid
            # a large part of it
            for r in (DOWN, UP):
                hat_n = int((C[(r, 0)] == C_HAT).sum())
                hair_n = int((C[(r, 0)] == C_HAIR).sum())
                if hat_n > 0.3 * (hat_n + hair_n):
                    keep["hair"] = False
                    why["hair"] = "the headwear hid too much of the hair to rebuild it"
    hair_front = int((C[(DOWN, 0)] == C_HAIR).sum())
    hair_back = int((C[(UP, 0)] == C_HAIR).sum())
    for slot in (overrides().get(name[:-4]) or {}).get("drop", []):
        keep[slot] = False
        why[slot] = "overrides.json: dropped"
    if keep["hair"]:
        if info["bald"] and hair_back < 2 * 50:
            # a bald head keeps a fringe of real hair round the back and sides as a hairstyle of its own (its scalp's
            # shine is the head's), seen from behind as fully as a whole head of hair, but not a few strands or a
            # stubble line
            keep["hair"] = False
            why["hair"] = f"a bald head with too little hair ({hair_back} px facing up)"
        elif hair_front < 40 or hair_back < 50:
            keep["hair"] = False
            why["hair"] = f"too little hair ({hair_front} px facing down, {hair_back} px facing up)"
        elif info["front_hair_below_chin"] > 0.45:
            keep["hair"] = False
            why["hair"] = "the hair found runs over most of the body"
    return keep, why


def collar_over(parts, a, A, canon):
    """The hair's pixels its own sheet draws its body's collar over: [row, col, y, x] in head space where the hair part
    is drawn, the body part is drawn, and the sheet shows the body's colour there, not the hair's (a fur collar or a
    ruff seen from behind, risen over the nape; a strap across the back of the hair; below the chin line, a shoulder
    pad drawn over the tip of a lock that a patch fills for other bodies). The cut hair there is the back of the head
    rebuilt under it, for other bodies; the composer draws the body's collar back over it (index "collar"), on any
    body above the chin line, and below it on the hair's own sheet's body alone."""
    if "hair" not in parts or "body" not in parts:
        return []
    out = []
    for r in range(ROWS):
        cy, cx = canon[r]
        for c in range(COLS):
            ay, ax = A[(r, c)]
            h = parts["hair"][r * PH:(r + 1) * PH, c * PW:(c + 1) * PW]
            b, s = frame(parts["body"], r, c), frame(a, r, c)
            ys, xs = np.nonzero(h[..., 3] > 0)
            fy, fx = ys + ay - cy, xs + ax - cx
            ok = (fy >= 0) & (fy < FH) & (fx >= 0) & (fx < FW)
            ys, xs, fy, fx = ys[ok], xs[ok], fy[ok], fx[ok]
            m = ((b[fy, fx, 3] > 0) & (b[fy, fx, :3] == s[fy, fx, :3]).all(-1)
                 & (h[ys, xs, :3] != s[fy, fx, :3]).any(-1))
            out += [[r, c, int(y), int(x)] for y, x in zip(ys[m], xs[m])]
    return out


def hat_hair(name, info, keep, why):
    """Whether hair the gates dropped only because of its sheet's headwear is kept all the same, and how: "hat" where
    it was cut around its sheet's hat (a hat, cap, hood or helmet, or a band, bow or tiara that hid too much of it)
    and that hat is kept, as a hair part worn only under that hat (index "hat_only"): with no hat or another one it
    would look cut off, but the sheet's own look keeps the hair it draws. "own" where the sheet keeps no hat (its
    headwear too small or dropped as scraps, or overrides.json dropping the hair for a veil, goggles, a hat on the
    back or a beard drawn in its colours): no hat fits it, so it is never offered and only the sheet's own look
    wears it (index "own_only" as well). None where overrides.json drops the hair of a sheet that keeps a hat (it
    would be offered under that hat), where the gates found too little hair or a bald head, or where the hair found
    runs over most of the body."""
    if keep["hair"]:
        return None
    dropped = "hair" in (overrides().get(name[:-4]) or {}).get("drop", [])
    if dropped:
        if keep["hat"]:
            return None
    elif info["kind"] is None or why.get("hair") not in (None, "the headwear hid too much of the hair to rebuild it"):
        return None
    if info["front_hair_below_chin"] > 0.45:
        return None
    return "hat" if keep["hat"] else "own"


def settle_tips(name, a, A, C, info):
    """(C, info) of a sheet as classify_sheet cut it, or, if the cut gave the tips of locks below the chin back to the
    hair (segment.lock_tips) and the sheet's hair is not kept, as cut without that: there they would be lost from the
    sheet's own look."""
    tips, TIPS[0] = TIPS[0], {}
    if any(m.any() for m in tips.values()) and not gates(name, info, C)[0]["hair"]:
        NO_TIPS[0] = True
        try:
            C, info = classify_sheet(name, a, A)
        finally:
            NO_TIPS[0] = False
        TIPS[0] = {}
    return C, info


def build(args):
    sources, skipped = load_sources(args.source)
    print(f"{len(sources)} sheets use the standard skin ramp; {len(skipped)} skipped")
    anchors, rejected = all_anchors(sources, args.source)
    report = {"skipped": skipped, "rejected": rejected, "dropped": {}, "sheets": {}}
    print(f"{len(anchors)} anchored, {len(rejected)} rejected")
    # the canonical anchor of each direction: the median, placed in the padded frame
    canon = {}
    for r in range(ROWS):
        ys = [A[(r, c)][0] for A in anchors.values() for c in range(COLS)]
        xs = [A[(r, c)][1] for A in anchors.values() for c in range(COLS)]
        canon[r] = (int(np.median(ys)) + PAD_TOP, int(np.median(xs)) + PAD_X)
    if args.debug:
        debug(sources, anchors, canon, args.debug)
        return
    if os.path.isdir(PARTS):
        import shutil
        shutil.rmtree(PARTS)
    index = {"canon": {str(r): canon[r] for r in canon}, "frame": [FW, FH], "part_frame": [PW, PH],
             "pad": [PAD_X, PAD_TOP], "parts": {s: {} for s in ("body",) + HEAD_SPACE}}
    seen = {}
    beards = {}
    classes = {}
    patched = []
    for n, (name, g, a) in enumerate(sources):
        if name in anchors:
            C, info = settle_tips(name, a, anchors[name], *classify_sheet(name, a, anchors[name]))
            classes[name] = ({k: v.astype(np.uint8) for k, v in C.items()}, info)
        if (n + 1) % 100 == 0:
            print(f"  classified {n + 1}/{len(sources)}")
    skull = make_skull(sources, anchors, classes, canon)
    skull_sheet = sheet_of({(r, c): skull[r] for r in range(ROWS) for c in range(COLS)}, PW, PH)
    save_png(skull_sheet, os.path.join(PARTS, "skull.png"))
    index["skull"] = {"file": "skull.png"}
    for n, (name, g, a) in enumerate(sources):
        if name not in anchors:
            continue
        A = anchors[name]
        forced = overrides().get(name[:-4]) or {}
        g = forced.get("gender", g)           # a sheet whose name files it under the wrong gender
        if forced.get("reject"):
            report["rejected"][name] = "overrides.json: " + forced["reject"]
            continue
        parts, extras, info, C = cut_sheet(name, a, A, canon, classes[name][0], classes[name][1], skull)
        patched += apply_patches(name[:-4], g, parts, extras)
        clear_under(parts, extras)
        band_rows = sorted({int(v) for v in (overrides().get(name[:-4]) or {}).get("under_own_hair", [])})
        if extras.get("hat_drawn") is not None and extras.get("allow") is not None and "hat" in parts and band_rows:
            # (a band a patch draws whole under the fringe: its pieces seen between the strands no longer float)
            join_peeks(parts["hat"], extras["allow"], extras["hat_drawn"], band_rows)
        hat_over = own_drawn(parts, extras.get("hat_drawn"), a, A, canon)
        collar = collar_over(parts, a, A, canon)
        report["sheets"][name] = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in info.items()}
        if info["body_lost"] > 0.6:
            report["rejected"][name] = f"{info['body_lost']:.0%} of the body below the chin looked like hair or hat"
            continue
        stem = name[:-4]
        keep, why = gates(name, info, C)
        bound = hat_hair(name, info, keep, why)
        if bound == "hat":
            # kept, but only under its own hat
            report.setdefault("hat_only", {})[name] = why.pop("hair", "cut around the hat")
            keep["hair"] = True
        elif bound == "own":
            # kept, but only for the sheet's own look
            report.setdefault("own_only", {})[name] = why.pop("hair", "cut around headwear not kept")
            keep["hair"] = True
        if why:
            report["dropped"][name] = why
        # a sheet with no hair of its own (its headwear hides every strand, or there is none): the shades it draws on
        # the forehead (a brim's shadow) that the cut levelled on its head, and the specks of skin it dropped from it,
        # still the skull's plain skin after the patches, [row, col, y, x, "#rrggbb"] in head space; charmaker draws
        # them back in that sheet's own look under its own hat. A sheet with hair has the forehead's shades in its
        # hair's under image (see charmaker's _own_shade): it keeps the specks (the skin between two strands of its
        # fringe), and the pixel of skin lone_skin took out of its hair where its head has skin under it, that
        # charmaker draws back on the head under that sheet's own hair
        own_lev = []
        if extras.get("levelled") is not None and keep["head"]:
            lv = extras["levelled"]
            bare = not (keep["hair"] and parts["hair"][..., 3].sum() >= 255 * 20)
            still = ((lv[..., 3] > 0) if bare else (lv[..., 3] == 254)) & (parts["head"] == skull_sheet).all(-1)
            own_lev = [[int(y) // PH, int(x) // PW, int(y) % PH, int(x) % PW, rgb_hex(tuple(lv[y, x, :3]))]
                       for y, x in zip(*np.nonzero(still))]
            for r, c, y, x, rgb in ([] if bare else extras["lone"]):
                held = parts["head"][r * PH + y, c * PW + x]
                if held[3] and not parts["hair"][r * PH + y, c * PW + x, 3] and tuple(int(v) for v in held[:3]) != rgb:
                    own_lev.append([r, c, y, x, rgb_hex(rgb)])
        # the sheet's hair ramp, kept or not: what its face's beard and brows are drawn in
        hair_ref = None
        if "hair" in parts and (parts["hair"][..., 3] > 0).any():
            hair_ref = next((r for r in join_ramp(split_accent(palette_info(parts["hair"], roles_named("hair", named_hair(name)),
                                                                            fold="hair", own_skin=64), forced.get("accent", [])),
                                                    "hair", forced.get("hair_ramp", []))
                             if r["role"] == "hair"), None)
        # (not the outlines it shares with the face: the paler one draws the side of a cheek)
        hair_cols = {hex_rgb(c) for c in hair_ref["colors"]} - {OUTLINE, OUTLINE2} if hair_ref else set()
        # overrides.json "open": the hat's own see-through holes, [row, col, y, x] in head space, that the composer
        # leaves open wherever the hat is worn (the hole a veil's flared hem leaves against its back in a side step)
        hat_open = [[int(v) for v in p] for p in forced.get("open", [])]
        for p in hat_open:
            assert len(p) == 4 and 0 <= p[0] < ROWS and 0 <= p[1] < COLS and 0 <= p[2] < PH and 0 <= p[3] < PW, (name, p)
        # overrides.json "under_own_hair": the facings in which the hat's own sheet draws its hair over it (a small
        # crown set into the front of a bun, hidden behind it from the back), which the composer leaves the hat out of
        # wherever that sheet's own hair is drawn
        under_own = sorted({int(v) for v in forced.get("under_own_hair", [])})
        assert all(0 <= v < ROWS for v in under_own), (name, under_own)
        # overrides.json "under_own_hair_px": [row, col, y, x] pixels of the cut hat in head space that its own sheet
        # draws its hair over (a lock falling across a headband, which a patch bridges for other hairs), which the
        # composer leaves out wherever that sheet's own hair is drawn
        under_px = [[int(v) for v in p] for p in forced.get("under_own_hair_px", [])]
        for p in under_px:
            assert len(p) == 4 and 0 <= p[0] < ROWS and 0 <= p[1] < COLS and 0 <= p[2] < PH and 0 <= p[3] < PW, (name, p)
        # overrides.json "shade": the hat's pixels in the skin's shades are its own shading on the face it shows (the
        # shadow a helmet's visor casts on the nose, seen through its opening), which the composer draws under what
        # the face worn draws there in its own colours (glasses, a moustache, a mask); without it they hide the face
        # (the skin between goggles' rims)
        hat_shade = forced.get("shade") is True
        # overrides.json "own_hair_only": colours of the cut hat that are its sheet's forehead seen between that sheet's
        # own fringe locks under it (the arch under a bow, the lit strip under a tiara's band), which the composer
        # draws only under that sheet's own hair
        own_hair_only = [rgb_hex(hex_rgb(c)) for c in forced.get("own_hair_only", [])]
        # overrides.json "bare": the skin the sheet shows through its hair under its own hat, [row, col, y, x] in head
        # space (between goggles' lenses), which a hair patch closes for every other look: the composer leaves the hair
        # open there under that hat
        hair_bare = [[int(v) for v in p] for p in forced.get("bare", [])]
        for p in hair_bare:
            assert len(p) == 4 and 0 <= p[0] < ROWS and 0 <= p[1] < COLS and 0 <= p[2] < PH and 0 <= p[3] < PW, (name, p)
        # overrides.json "own_px": what the sheet itself draws at pixels its hair patch recoloured or cleared for every
        # other look, [row, col, y, x, "#rrggbb" or null] in head space (a band's tip the patch gave the fringe colour),
        # or at a speck of its hair the cut dropped (a beard's tip under the jaw, apart from the rest): the composer
        # draws them so only in this sheet's own undyed look
        hair_own_px = [[int(v) for v in p[:4]] + [rgb_hex(hex_rgb(p[4])) if p[4] else None]
                       for p in forced.get("own_px", [])]
        for p in hair_own_px:
            assert 0 <= p[0] < ROWS and 0 <= p[1] < COLS and 0 <= p[2] < PH and 0 <= p[3] < PW, (name, p)
        assert len({tuple(p[:4]) for p in hair_own_px}) == len(hair_own_px), (name, "own_px twice")
        if bound == "own" and "hat" in parts and "hair" in parts:
            # a hair only its own sheet wears carries the headwear that sheet draws but does not keep as a hat
            worn = parts["hat"][..., 3:] > 0
            parts["hair"] = np.where(worn, parts["hat"], parts["hair"])
        for slot, img in parts.items():
            if not keep[slot]:
                continue
            if img[..., 3].sum() < 255 * 20:
                # too little to be a part (a hair a helmet hid almost whole): lost, and the report says so
                n_px = int((img[..., 3] > 0).sum())
                held = report.get("hat_only" if bound == "hat" else "own_only", {}).pop(name, None) \
                    if slot == "hair" and bound else None
                report["dropped"].setdefault(name, why)[slot] = (f"{held}: " if held else "") + f"only {n_px} px"
                continue
            # (hair worn only under its hat, or only in its own look, stays apart)
            shared = {hex_rgb(c) for c in forced.get("hat_variant_shades", [])} if slot == "hat" else ()
            key = (slot, g, shape_key(img, shared), bound if slot == "hair" else None)
            positioned = extras.get("positioned_cloth") if slot == "body" else None
            if positioned:
                key += tuple(zip(positioned["colors"], map(tuple, positioned["positions"])))
            # Some hats share a silhouette but have a different dye material or allowance.
            if slot == "hat" and forced.get("distinct_hat"):
                key += (stem,)
            # A head shaded in skin tones of its own that a merge would lose (one colour of the part in two) when
            # a redraw alone gave it another head's shape.
            if slot == "head" and forced.get("distinct_head"):
                key += (stem,)
            if key in seen:
                index["parts"][slot][seen[key]]["also"].append(stem)
                if slot == "head" and own_lev:
                    # (and the shades its sheet drew on the forehead, under its own name)
                    index["parts"][slot][seen[key]].setdefault("own_shade", {})[stem] = own_lev
                if slot == "hair" and collar:
                    # (a recolour merged into another part: the collar its own sheet draws over that hair too)
                    held = index["parts"][slot][seen[key]].setdefault("collar", [])
                    held.extend(p for p in collar if p not in held)
                if slot == "hair" and hair_bare:
                    # (and the skin its own sheet shows through that hair under its own hat)
                    held = index["parts"][slot][seen[key]].setdefault("bare", [])
                    held.extend(p for p in hair_bare if p not in held)
                if slot == "hair" and hair_own_px:
                    # (and what its own sheet draws where the hair patch changed it, under its own name)
                    index["parts"][slot][seen[key]].setdefault("own_px", {})[stem] = [list(p) for p in hair_own_px]
                # the merged sheet's own colours, a map from those of the part it merged into (charmaker draws the part
                # in them when a character names the merged sheet); none when one colour goes to two
                base = np.array(Image.open(os.path.join(PARTS, index["parts"][slot][seen[key]]["file"])).convert("RGBA"))
                tint, mixed = own_tint(base, img)
                if tint is None:
                    report.setdefault("tint_mixed", {})[f"{slot}/{stem}"] = mixed
                    print(f"  tint: {slot} {stem} draws one colour of {seen[key]} in two: {mixed}")
                else:
                    index["parts"][slot][seen[key]].setdefault("tints", {})[stem] = tint
                if slot == "hat" and hat_open:
                    # (a recolour merged into another part draws the same shape: its holes are that part's too)
                    held = index["parts"][slot][seen[key]].setdefault("open", [])
                    held.extend(p for p in hat_open if p not in held)
                if slot == "hat" and under_own:
                    # (and the facings its own hair hides it in, under that hair, which the part's hat_fits names)
                    held = index["parts"][slot][seen[key]].setdefault("under_own_hair", [])
                    held.extend(v for v in under_own if v not in held)
                    held.sort()
                    px = [p for p in hat_over if p[0] in under_own]
                    if px:
                        held = index["parts"][slot][seen[key]].setdefault("under_own_drawn", [])
                        held.extend(p for p in px if p not in held)
                        held.sort()
                if slot == "hat" and under_px:
                    # (and the pixels its own hair is drawn over, the same shape)
                    held = index["parts"][slot][seen[key]].setdefault("under_own_hair_px", [])
                    held.extend(p for p in under_px if p not in held)
                if slot == "hat" and hat_shade:
                    # (and its shading on the face: it draws the same shape, so the part's skin pixels are that too)
                    index["parts"][slot][seen[key]]["shade"] = True
                if slot == "hat" and own_hair_only:
                    # (and its forehead between its own locks: the colours the part draws on those pixels)
                    want = np.zeros(img.shape[:2], bool)
                    for c in own_hair_only:
                        want |= (img[..., 3] > 0) & (img[..., :3] == hex_rgb(c)).all(-1)
                    got = sorted({rgb_hex(p) for p in base[want][:, :3]})
                    if got:
                        held = index["parts"][slot][seen[key]].setdefault("own_hair_only", [])
                        held.extend(c for c in got if c not in held)
                if slot == "hat" and extras.get("allow") is not None:
                    # (and its own allow mask, where it differs from the part's: made from where its own sheet showed
                    # hair, so its own hair, cut around the hat on that sheet, shows where that sheet drew it, a top
                    # edge a row higher beside the hat than the part's sheet drew its hair; charmaker uses it under
                    # that sheet's own hair)
                    held = np.array(Image.open(os.path.join(PARTS, index["parts"][slot][seen[key]]["allow"])))
                    if not np.array_equal(held, extras["allow"]):
                        ap = f"hat/{g}/{stem}.allow.png"
                        save_png(extras["allow"], os.path.join(PARTS, ap))
                        index["parts"][slot][seen[key]].setdefault("allows", {})[stem] = ap
                continue
            seen[key] = stem
            rel = f"{slot}/{g}/{stem}.png"
            save_png(img, os.path.join(PARTS, rel))
            role = (roles_face(img, canon, hair_cols) if slot == "face" else
                    {"body": roles_body(img), "head": roles_main("skin_extra"),
                     "hair": roles_named("hair", named_hair(name)), "hat": roles_main("hat")}[slot])
            meta = {"gender": g, "file": rel, "source": name, "also": [],
                    "ramps": palette_info(img, role, fold="hair" if slot == "hair" else None,
                                          lines=(OUTLINE, OUTLINE2) if slot == "body" else (OUTLINE,),
                                          own_skin=64 if slot == "hair" else 0, keep2=slot in ("hair", "hat"),
                                          split=getattr(role, "split", None))}
            if slot == "hair" and forced.get("accent"):
                meta["ramps"] = split_accent(meta["ramps"], forced["accent"])
            if slot == "hair" and forced.get("hair_ramp"):
                meta["ramps"] = join_ramp(meta["ramps"], "hair", forced["hair_ramp"])
            if slot == "hair" and forced.get("hair_skin"):
                meta["ramps"] = join_ramp(meta["ramps"], "skin", forced["hair_skin"])
            if slot == "body" and forced.get("skin_extra"):
                meta["ramps"] = skin_extra_ramp(meta["ramps"], forced["skin_extra"])
            if slot == "body" and forced.get("skin_shadows"):
                meta["skin_shadows"] = forced["skin_shadows"]
            if slot == "body" and forced.get("cloth_join"):
                meta["ramps"] = cloth_join_ramp(meta["ramps"], forced["cloth_join"])
            if slot == "body" and forced.get("cloth_order"):
                meta["ramps"] = cloth_order_ramp(meta["ramps"], forced["cloth_order"])
            if slot == "body" and forced.get("cloth_dye_weights"):
                for ramp in meta["ramps"]:
                    weights = forced["cloth_dye_weights"].get(ramp["role"])
                    if weights:
                        ramp["dye_weights"] = weights
            if positioned and positioned.get("with"):
                # (fabric that dyes with another slot: its swatches weigh in on that slot's dye, as reference swatches)
                host = next(r for r in meta["ramps"] if r["role"] == positioned["with"])
                host["dye_weights"] = {**dict(zip(positioned["colors"], positioned["counts"])),
                                       **host.get("dye_weights", {})}
                meta["ramps"].append({"role": "with_" + positioned["with"], **positioned})
            elif positioned:
                number = 1 + sum(r["role"].startswith("cloth") for r in meta["ramps"])
                meta["ramps"].append({"role": f"cloth{number}", **positioned})
            if slot == "hat":
                for key in ("seat_crown", "seat_ornaments", "trim_hat_strands", "hat_tie_roots"):
                    if forced.get(key):
                        meta[key] = forced[key]
            if slot == "hat" and forced.get("fitted_band"):
                meta["fitted_band"] = True
            if slot == "hat" and forced.get("hat_ramp"):
                meta["ramps"] = join_ramp(meta["ramps"], "hat", forced["hat_ramp"])
            if slot == "hat" and forced.get("hat_accent"):
                meta["ramps"] = split_accent(meta["ramps"], forced["hat_accent"], "hat")
            if slot == "hat" and hat_open:
                meta["open"] = [list(p) for p in hat_open]  # never gap-filled while the hat is worn (charmaker)
            if slot == "hat" and under_own:
                meta["under_own_hair"] = list(under_own)    # left out under its own sheet's hair there (charmaker)
                px = [p for p in hat_over if p[0] in under_own]
                if px:
                    meta["under_own_drawn"] = px   # only these: what its patch drew under that hair (charmaker)
            if slot == "hat" and under_px:
                meta["under_own_hair_px"] = [list(p) for p in under_px]     # the same, pixel by pixel (charmaker)
            if slot == "hat" and hat_shade:
                meta["shade"] = True    # its skin pixels go under the worn face's own colours (charmaker)
            if slot == "hat" and own_hair_only:
                drawn = {rgb_hex(p) for p in img[img[..., 3] > 0][:, :3]}
                if any(c in drawn for c in own_hair_only):
                    meta["own_hair_only"] = [c for c in own_hair_only if c in drawn]    # own hair only (charmaker)
            if slot == "face":
                words = set(re.findall(r"[A-Z][a-z]+", stem.split("{")[0]))
                # glasses, masks and eyepatches: offered, but less often than bare faces
                meta["accessory"] = bool(words & {"Glasses", "Goggles", "Mask", "Masked", "Eyepatch", "Visor",
                                                  "Sunglasses", "Monocle", "Blindfold", "Veil"})
                if forced.get("face_accent"):
                    # a blush or a mark in a shade the sheet's hair shares, which the ramps call the brows' hair
                    meta["ramps"] = split_accent(meta["ramps"], forced["face_accent"])
                if forced.get("eyes"):
                    meta["ramps"] = eye_ramp(meta["ramps"], forced["eyes"])
                if forced.get("face_hair"):
                    # a beard in a shade of the hair that the skin or the eyes share: the face's hair all the same
                    meta["ramps"] = face_hair_ramp(meta["ramps"], forced["face_hair"])
                if forced.get("beard_colors"):
                    # a beard, moustache or stubble drawn in shades of its own, not the hair's: the face's facial hair
                    # all the same, left out under a hair that draws a beard of its own (charmaker face_beard)
                    drawn = {rgb_hex(p) for p in img[img[..., 3] > 0][:, :3]}
                    meta["beard_colors"] = [c for c in (rgb_hex(hex_rgb(v)) for v in forced["beard_colors"])
                                            if c in drawn]
                ref = hair_ref
                if forced.get("fringe"):
                    # hair drawn over the eyes (a fringe under a helmet), no eye showing: what took the eye colour is
                    # hair, and moves as the sheet's hair (or else its own ramp) would onto the hair worn
                    for r in meta["ramps"]:
                        if r["role"] == "eyes":
                            r["role"], ref = "hair", ref or r
                if any(r["role"] == "hair" for r in meta["ramps"]):
                    # the hair ramp the beard and brows were drawn with: they move with it onto a new hair colour
                    meta["hair_ref"] = {"colors": ref["colors"], "counts": ref["counts"]}
                elif forced.get("beard"):
                    # a beard drawn in a hair ramp, the sheet's own hair all under its hat: nothing of the sheet
                    # tells it from an accent, so overrides.json names a sheet whose hair has that ramp
                    beards[stem] = forced["beard"]
            if slot == "head" and own_lev:
                meta["own_shade"] = {stem: own_lev}     # its sheet's own shades and specks, for its own look
            if slot == "body":
                meta["anchors"] = [[list(A[(r, c)]) for c in range(COLS)] for r in range(ROWS)]
                if extras["guess"].any():
                    hp = f"body/{g}/{stem}.holes.png"
                    save_png(extras["guess"], os.path.join(PARTS, hp))
                    meta["holes"] = hp                 # pixels that were rebuilt (hair or a hat covered them)
                    meta["hole_px"] = int((extras["guess"] > 0).sum())
            if slot == "hair":
                up = f"hair/{g}/{stem}.under.png"
                save_png(extras["under"], os.path.join(PARTS, up))
                meta["under"] = up
                # (not the colours overrides.json names as the hair's accents: they are not dyed with it)
                named = {c.lower() for c in forced.get("accent", [])}
                lines = [c for c in dye_lines(img, meta["ramps"]) if c not in named]
                if lines:
                    meta["dye_lines"] = lines           # colours outside the hair ramps a hair dye moves too
                if extras.get("behind") is not None:
                    bp = f"hair/{g}/{stem}.behind.png"
                    save_png(extras["behind"], os.path.join(PARTS, bp))
                    meta["behind"] = bp                 # hair redrawn behind the head (patches/)
                if forced.get("hair_hat_trim"):
                    meta["hat_trim"] = forced["hair_hat_trim"]
                if forced.get("hair_dye_even"):
                    meta["dye_even"] = True             # dyed as one hue and saturation (charmaker hair_recolour_map)
                if bound:
                    meta["hat_only"] = True             # cut around its sheet's hat: worn only under that hat
                if collar:
                    meta["collar"] = collar             # its sheet draws the body's collar over it here (charmaker)
                if hair_bare:
                    meta["bare"] = [list(p) for p in hair_bare]     # left open under its sheet's own hat (charmaker)
                if hair_own_px:
                    # drawn as its sheet draws them in that sheet's own undyed look (charmaker)
                    meta["own_px"] = {stem: [list(p) for p in hair_own_px]}
                if bound == "own":
                    meta["own_only"] = True             # its sheet keeps no hat: only that sheet's own look wears it
            if slot == "hat":
                ap = f"hat/{g}/{stem}.allow.png"
                save_png(extras["allow"], os.path.join(PARTS, ap))
                meta["allow"] = ap
                meta["covers_hair"] = bool(info["covers"])
                meta["kind"] = info["kind"]
            index["parts"][slot][stem] = meta
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(sources)}")
    every = sorted(os.path.relpath(os.path.join(d, f), PATCHES).replace(os.sep, "/") for d, _, fs in os.walk(PATCHES)
                   for f in fs if f.endswith(".json"))
    for p in every:
        if p not in patched:
            print("  patch for no sheet cut:", p)
    report["patched"] = sorted(patched)
    for stem, src in beards.items():
        # ...its ramps in that hair's colours are the face's hair, and move as that hair would onto the hair worn
        meta = index["parts"]["face"][stem]
        hm = next((m for k, m in index["parts"]["hair"].items() if src == k or src in m["also"]), None)
        ref = next((r for r in hm["ramps"] if r["role"] == "hair"), None) if hm else None
        cols = set(ref["colors"]) if ref else set()
        for r in meta["ramps"]:
            if r["role"] == "accent" and cols & set(r["colors"]):
                r["role"] = "hair"
        if any(r["role"] == "hair" for r in meta["ramps"]):
            meta["hair_ref"] = {"colors": ref["colors"], "counts": ref["counts"]}
        else:
            print("  beard: no ramp of", stem, "in the hair of", src)
    index["report"] = report
    index["counts"] = {s: {g: sum(1 for m in v.values() if m["gender"] == g) for g in "MF"}
                       for s, v in index["parts"].items()}
    save_json(INDEX, index)
    print("parts:", index["counts"])
    print("dropped:", dict(Counter(s for d in report["dropped"].values() for s in d)))


QA_COL = {C_BODY: (70, 110, 220), C_HEAD: (255, 150, 110), C_FACE: (240, 40, 40), C_HAIR: (250, 230, 40),
          C_HAT: (40, 210, 90)}


def debug(sources, anchors, canon, patterns):
    """qa/debug.png: for each sheet whose name contains a pattern, every facing as source, classes
    (body blue, head orange, face red, hair yellow, hat green) and the rebuilt body."""
    from PIL import ImageDraw
    pick = [(n, g, a) for n, g, a in sources if n in anchors and any(p.lower() in n.lower() for p in patterns)]
    Z = 3
    out = Image.new("RGB", (ROWS * (FW * 3 + 2) * Z, max(1, len(pick)) * (FH * Z + 14)), (40, 40, 44))
    d = ImageDraw.Draw(out)
    for i, (name, g, a) in enumerate(pick):
        parts, extras, info, C = cut_sheet(name, a, anchors[name], canon)
        keep, why = gates(name, info, C)
        print(name, {k: (dict(v) if isinstance(v, Counter) else v) for k, v in info.items()}, why)
        y0 = i * (FH * Z + 14)
        d.text((2, y0), name + ("   DROPPED: " + str(why) if why else ""), fill=(255, 255, 255))
        for r in range(ROWS):
            fr = frame(a, r, 0).astype(np.uint8)
            k = C[(r, 0)]
            ov = np.zeros_like(fr)
            ov[:] = (132, 168, 106)
            for cid, col in QA_COL.items():
                ov[k == cid] = col
            b = parts["body"][r * FH:(r + 1) * FH, 0:FW]
            bv = np.zeros_like(fr)
            bv[:] = (132, 168, 106)
            bv[b[..., 3] > 0] = b[b[..., 3] > 0][:, :3]
            both = np.concatenate([fr, ov, bv], 1)
            out.paste(Image.fromarray(both).resize((FW * 3 * Z, FH * Z), Image.NEAREST),
                      (r * (FW * 3 + 2) * Z, y0 + 12))
    os.makedirs(os.path.join(ROOT, "qa"), exist_ok=True)
    p = os.path.join(ROOT, "qa", "debug.png")
    out.save(p)
    print(p, out.size)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cut CharSprites v4 adult sheets into modular parts.")
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--debug", nargs="+", metavar="NAME",
                    help="do not rebuild: write qa/debug.png showing how sheets with these words in their name are cut")
    build(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
