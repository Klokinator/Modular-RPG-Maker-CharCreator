#!/usr/bin/env python3
"""Review the cut parts: numbered sheets of every part's own pixels, and a speck report.

    python review.py sheets [slot ...]     # qa/raw_<slot>_<n>.png: each part, 4 facings, first walk frame
    python review.py specks [slot ...]     # parts with the most loose specks, and qa/specks_<slot>.png
    python review.py part NAME [slot]      # qa/part.png: one sheet's parts, enlarged, all 16 frames

A speck is a piece of 1-2 pixels that touches nothing else in its part: usually a pixel the
cutter gave to the wrong part.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from modcommon import BG, FH, FW, INDEX, PARTS, PH, PW, ROOT, SLOTS
from segment import components

QA = os.path.join(ROOT, "qa")
GREEN = BG + (255,)


def load_index():
    with open(INDEX, encoding="utf-8") as f:
        return json.load(f)


def frame_size(slot):
    return (FW, FH) if slot == "body" else (PW, PH)


def part_image(idx, slot, name):
    return Image.open(os.path.join(PARTS, idx["parts"][slot][name]["file"])).convert("RGBA")


def sheets(idx, slots, per_img=54, per_row=6, z=2):
    os.makedirs(QA, exist_ok=True)
    for slot in slots:
        names = sorted(idx["parts"][slot])
        fw, fh = frame_size(slot)
        crop = (0, 0, FW, FH) if slot == "body" else (4, 8, 44, 56)
        cw, ch = crop[2] - crop[0], crop[3] - crop[1]
        tw, th = 4 * cw * z + 6, ch * z + 12
        for start in range(0, len(names), per_img):
            chunk = names[start:start + per_img]
            rows = (len(chunk) + per_row - 1) // per_row
            out = Image.new("RGB", (per_row * tw, rows * th), (60, 60, 66))
            d = ImageDraw.Draw(out)
            for i, n in enumerate(chunk):
                im = part_image(idx, slot, n)
                x0, y0 = (i % per_row) * tw, (i // per_row) * th
                for r in range(4):
                    fr = im.crop((0, r * fh, fw, (r + 1) * fh)).crop(crop)
                    bg = Image.new("RGBA", fr.size, GREEN)
                    bg.alpha_composite(fr)
                    out.paste(bg.convert("RGB").resize((cw * z, ch * z), Image.NEAREST), (x0 + r * cw * z, y0 + 12))
                d.text((x0 + 2, y0), f"{start + i} {n[:46]}", fill=(255, 255, 255))
            p = os.path.join(QA, f"raw_{slot}_{start:04d}.png")
            out.save(p)
            print(p, out.size)


def speck_count(img, slot):
    """(specks, their pixel positions) over all 16 frames of a part image."""
    a = np.array(img)[..., 3] > 0
    fw, fh = frame_size(slot)
    n, where = 0, []
    for r in range(4):
        for c in range(4):
            f = a[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw]
            for comp in components(f):
                if len(comp) <= 2:
                    n += 1
                    where += [(r, c, y, x) for y, x in comp]
    return n, where


def specks(idx, slots, top=36, z=4):
    os.makedirs(QA, exist_ok=True)
    for slot in slots:
        rows = []
        for n in sorted(idx["parts"][slot]):
            k, where = speck_count(part_image(idx, slot, n), slot)
            if k:
                rows.append((k, n, where))
        rows.sort(reverse=True)
        total = sum(r[0] for r in rows)
        print(f"{slot}: {total} specks in {len(rows)} of {len(idx['parts'][slot])} parts")
        for k, n, _ in rows[:12]:
            print(f"   {k:3d}  {n}")
        if slot == "face":
            continue                    # a face is made of specks (eyes, brows)
        fw, fh = frame_size(slot)
        per = 6
        pick = rows[:top]
        if not pick:
            continue
        out = Image.new("RGB", (per * (2 * fw * z + 6), ((len(pick) + per - 1) // per) * (fh * z + 12)), (60, 60, 66))
        d = ImageDraw.Draw(out)
        for i, (k, n, where) in enumerate(pick):
            im = part_image(idx, slot, n)
            x0, y0 = (i % per) * (2 * fw * z + 6), (i // per) * (fh * z + 12)
            for j, r in enumerate((0, 3)):
                fr = im.crop((0, r * fh, fw, (r + 1) * fh))
                bg = Image.new("RGBA", fr.size, GREEN)
                bg.alpha_composite(fr)
                px = bg.load()
                for (rr, cc, y, x) in where:
                    if rr == r and cc == 0:
                        px[x, y] = (255, 0, 255, 255)        # specks in magenta
                out.paste(bg.convert("RGB").resize((fw * z, fh * z), Image.NEAREST), (x0 + j * fw * z, y0 + 12))
            d.text((x0 + 2, y0), f"{k} {n[:40]}", fill=(255, 255, 255))
        p = os.path.join(QA, f"specks_{slot}.png")
        out.save(p)
        print("  ", p, out.size)


def one(idx, name, slots, z=3):
    os.makedirs(QA, exist_ok=True)
    tiles = []
    for slot in slots:
        hit = [n for n in idx["parts"][slot] if name.lower() in n.lower()]
        for n in hit[:2]:
            im = part_image(idx, slot, n)
            bg = Image.new("RGBA", im.size, GREEN)
            bg.alpha_composite(im)
            tiles.append((f"{slot}: {n}", bg.convert("RGB").resize((im.width * z, im.height * z), Image.NEAREST)))
    if not tiles:
        print("no part matches", name)
        return
    out = Image.new("RGB", (sum(t.width + 8 for _, t in tiles), max(t.height for _, t in tiles) + 14), (60, 60, 66))
    d = ImageDraw.Draw(out)
    x = 0
    for label, t in tiles:
        out.paste(t, (x, 14))
        d.text((x + 2, 0), label[:t.width // 6], fill=(255, 255, 255))
        x += t.width + 8
    p = os.path.join(QA, "part.png")
    out.save(p)
    print(p, out.size)


def main(argv):
    if len(argv) < 1 or argv[0] not in ("sheets", "specks", "part"):
        print(__doc__)
        return 1
    idx = load_index()
    if argv[0] == "part":
        one(idx, argv[1], argv[2:] or list(SLOTS))
    else:
        slots = argv[1:] or list(SLOTS)
        (sheets if argv[0] == "sheets" else specks)(idx, slots)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
