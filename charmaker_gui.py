#!/usr/bin/env python3
"""CharSprites v4 Modular - a window for trying every combination of cut parts.

    python charmaker_gui.py [spec.json]        (or double-click CharMaker.bat)

Left: the character walking in all four directions, and its full walk sheet.
Right: one row per slot (Body, Head, Face, Hair, Hat) and per colour.

    Space            randomise everything that is not locked
    Up / Down        pick a row (the selected row's label is highlighted)
    Left / Right     previous / next part (or colour) in the selected row
    B                browse the selected row as a grid of thumbnails
    Ctrl+Z / Ctrl+Y  undo / redo
    Ctrl+S           save the walk sheet as a PNG
"""
import json
import os
import random
import sys
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageTk
    import charmaker as cm
    from modcommon import BG, COLS, FH, FW, ROOT, ROWS, SLOTS, hex_rgb, rgb_hex
except ImportError as exc:                      # started with pythonw: say why nothing opened
    _r = tk.Tk()
    _r.withdraw()
    messagebox.showerror("Character Maker", f"{exc}\n\nThe maker needs Pillow and NumPy (pip install pillow numpy).")
    raise SystemExit(1)

PREFS = os.path.join(ROOT, "editor_prefs.json")
ORIGINAL = "(original)"
CUSTOM = "Custom..."
NONE = "(none)"
SLOT_LABELS = {"body": "Body", "head": "Head", "face": "Face", "hair": "Hair", "hat": "Hat"}
PART_ORDER = ("hat", "hair", "head", "face", "body")              # top of the head down, as the rows are shown
COLOUR_ORDER = ("hat_color", "hair_color", "skin", "eye_color")
MAX_CLOTH = 6
DIR_NAMES = ("Down", "Left", "Right", "Up")
BACKGROUNDS = ("Green", "Checker", "White", "Black")
PANEL = "#2b2d33"
FG = "#e6e6e6"
DIM = "#9a9ca3"
SEL = "#3d5a99"


def load_prefs():
    try:
        with open(PREFS, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_prefs(data):
    try:
        with open(PREFS, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
    except OSError:
        pass


def backdrop(w, h, kind, cell=8):
    if kind == "Checker":
        img = Image.new("RGBA", (w, h), (205, 205, 205, 255))
        d = ImageDraw.Draw(img)
        for y in range(0, h, cell):
            for x in range(0, w, cell):
                if (x // cell + y // cell) % 2:
                    d.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(240, 240, 240, 255))
        return img
    col = {"Green": BG, "White": (255, 255, 255), "Black": (16, 16, 18)}[kind]
    return Image.new("RGBA", (w, h), col + (255,))


def on_bg(img, kind, scale):
    big = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    base = backdrop(big.width, big.height, kind, cell=max(4, scale * 4))
    base.alpha_composite(big)
    return base


def short(name):
    """'Villager-F-BrownHair-GreenDress{Unknown}' -> 'Villager-F-BrownHair-GreenDress {Unknown}'."""
    return name.replace("{", "  {") if name else NONE


class Tip:
    """A tooltip."""

    def __init__(self, widget, text_fn):
        self.widget, self.text_fn, self.win = widget, text_fn, None
        widget.bind("<Enter>", self._show, add="+")
        widget.bind("<Leave>", self._hide, add="+")

    def _show(self, _e):
        text = self.text_fn() if callable(self.text_fn) else self.text_fn
        if not text:
            return
        self.win = tk.Toplevel(self.widget)
        self.win.wm_overrideredirect(True)
        x, y = self.widget.winfo_rootx() + 12, self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.win.geometry(f"+{x}+{y}")
        tk.Label(self.win, text=text, bg="#ffffe0", fg="#000", relief="solid", bd=1, justify="left",
                 padx=4, pady=2).pack()

    def _hide(self, _e=None):
        if self.win:
            self.win.destroy()
            self.win = None


# --------------------------------------------------------------------------
# the browse window: every option of one row as a thumbnail on the current character
# --------------------------------------------------------------------------

class Gallery(tk.Toplevel):
    def __init__(self, app, key):
        super().__init__(app.root)
        self.app, self.key = app, key
        self.title(f"Browse - {app.row_title(key)}")
        self.configure(bg=PANEL)
        self.geometry(app.prefs.get("gallery_geometry", "980x640"))
        top = tk.Frame(self, bg=PANEL)
        top.pack(fill="x", padx=6, pady=4)
        tk.Label(top, text="Filter:", bg=PANEL, fg=FG).pack(side="left")
        self.filter = tk.StringVar()
        e = tk.Entry(top, textvariable=self.filter, width=30)
        e.pack(side="left", padx=4)
        e.focus_set()
        self.filter.trace_add("write", lambda *_: self.reflow())
        self.facing = tk.StringVar(value="Down")
        for d in DIR_NAMES:
            tk.Radiobutton(top, text=d, value=d, variable=self.facing, command=self.rerender, bg=PANEL, fg=FG,
                           selectcolor=PANEL, activebackground=PANEL, activeforeground=FG).pack(side="left")
        self.nohat = tk.BooleanVar(value=key in ("hair", "head", "face", "hair_color", "eye_color"))
        if key != "hat":
            tk.Checkbutton(top, text="Without hat", variable=self.nohat, command=self.rerender, bg=PANEL, fg=FG,
                           selectcolor=PANEL, activebackground=PANEL, activeforeground=FG).pack(side="left", padx=8)
        self.info = tk.Label(top, text="", bg=PANEL, fg=DIM, anchor="w")
        self.info.pack(side="left", fill="x", expand=True, padx=8)
        body = tk.Frame(self, bg=PANEL)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg="#1e1f23", highlightthickness=0)
        sb = tk.Scrollbar(body, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.reflow())
        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<Motion>", self._hover)
        self.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-e.delta // 120 * 2, "units"))
        self.bind("<Escape>", lambda e: self.close())
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.options = app.options(key)
        self.thumbs, self.photos, self.cells = {}, {}, []
        self.job = None
        self.rerender()

    def tile_size(self):
        z = 3
        if self.app.is_head_row(self.key):
            return 32 * z, 30 * z, z
        return 32 * 2, 48 * 2, 2

    def rerender(self):
        self.thumbs.clear()
        self.photos.clear()
        self.queue = list(self.options)
        if self.job:
            self.after_cancel(self.job)
        self.job = self.after(1, self._work)
        self.reflow()

    def _work(self):
        r = DIR_NAMES.index(self.facing.get())
        tw, th, z = self.tile_size()
        for _ in range(12):
            if not self.queue:
                self.job = None
                break
            opt = self.queue.pop(0)
            try:
                spec = self.app.spec_with(self.key, opt)
                if self.nohat.get():
                    spec["hat"] = None
                img = cm.compose(spec, self.app.lib, frames={(r, 0)})
                fr = img.crop((0, r * FH, FW, r * FH + th // z))
                self.thumbs[opt] = on_bg(fr, self.app.bg.get(), z)
            except cm.PartError:
                self.thumbs[opt] = None
        self.reflow(redraw_only=True)
        if self.queue:
            self.job = self.after(1, self._work)
        self.info.config(text=f"{len(self.options)} options" + (f"  (drawing {len(self.queue)}...)" if self.queue else ""))

    def visible(self):
        f = self.filter.get().lower().strip()
        return [o for o in self.options if not f or f in self.app.option_label(self.key, o, long=True).lower()]

    def reflow(self, redraw_only=False):
        if not hasattr(self, "options"):
            return
        c = self.canvas
        c.delete("all")
        tw, th, z = self.tile_size()
        W = max(c.winfo_width(), tw + 8)
        per = max(1, W // (tw + 8))
        self.cells = []
        cur = self.app.current_option(self.key)
        for i, opt in enumerate(self.visible()):
            x, y = (i % per) * (tw + 8) + 4, (i // per) * (th + 22) + 4
            self.cells.append((x, y, x + tw, y + th + 18, opt))
            if opt == cur:
                c.create_rectangle(x - 3, y - 3, x + tw + 2, y + th + 18, outline="#ffcc33", width=2)
            img = self.thumbs.get(opt)
            if img is not None:
                ph = self.photos.get(opt)
                if ph is None:
                    ph = self.photos[opt] = ImageTk.PhotoImage(img)
                c.create_image(x, y, image=ph, anchor="nw")
            else:
                c.create_rectangle(x, y, x + tw, y + th, outline="#444", fill="#26272b")
            c.create_text(x + 2, y + th + 2, text=self.app.option_label(self.key, opt)[: tw // 6], anchor="nw",
                          fill=DIM, font=("Segoe UI", 7))
        rows = (len(self.cells) + per - 1) // per
        c.configure(scrollregion=(0, 0, W, rows * (th + 22) + 8))

    def _at(self, e):
        x, y = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        for x0, y0, x1, y1, opt in self.cells:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return opt
        return None

    def _hover(self, e):
        opt = self._at(e)
        if opt is not None:
            self.info.config(text=self.app.option_label(self.key, opt, long=True))

    def _click(self, e):
        opt = self._at(e)
        if opt is not None:
            self.app.set_option(self.key, opt)
            self.reflow(redraw_only=True)

    def close(self):
        self.app.prefs["gallery_geometry"] = self.geometry()
        if self.job:
            self.after_cancel(self.job)
        self.destroy()


# --------------------------------------------------------------------------
# the main window
# --------------------------------------------------------------------------

class App:
    def __init__(self, root, path=None):
        self.root = root
        self.prefs = load_prefs()
        root.title("Character Maker - CharSprites v4 Modular")
        root.configure(bg=PANEL)
        try:
            self.lib = cm.Library()
        except cm.PartError as e:
            messagebox.showerror("Character Maker", f"{e}\n\nRun extract.py once to cut the parts.")
            raise SystemExit(1)
        self.rng = random.Random()
        self.history, self.future = [], []
        self.photos = {}
        self.frame_i = 0
        self.selected = "hat"
        self.galleries = {}
        self.zoom = tk.IntVar(value=self.prefs.get("zoom", 4))
        self.sheet_zoom = tk.IntVar(value=self.prefs.get("sheet_zoom", 3))
        self.bg = tk.StringVar(value=self.prefs.get("bg", "Green"))
        self.animate = tk.BooleanVar(value=self.prefs.get("animate", True))
        self.both = tk.BooleanVar(value=self.prefs.get("both_genders", False))
        self.hat_chance = tk.IntVar(value=self.prefs.get("hat_chance", 25))
        self.recolour = tk.IntVar(value=self.prefs.get("recolour", 60))
        self.save_green = tk.BooleanVar(value=self.prefs.get("save_green", False))
        self.locks = {k: tk.BooleanVar(value=False) for k in self.row_keys()}
        self.build_ui()
        spec = None
        if path:
            spec = self._read_spec(path)
        if spec is None and self.prefs.get("last_spec"):
            try:
                cm.compose(self.prefs["last_spec"], self.lib, frames={(0, 0)})
                spec = self.prefs["last_spec"]
            except (cm.PartError, KeyError, TypeError, ValueError):
                spec = None
        self.spec = self.normal(spec or cm.random_spec(self.lib, self.prefs.get("gender", "F"), self.rng))
        self.refresh()
        self.tick()
        root.protocol("WM_DELETE_WINDOW", self.quit)

    # ---- rows and their options -------------------------------------------

    def row_keys(self):
        return list(PART_ORDER) + list(COLOUR_ORDER) + ["palette"] + [f"cloth{i}" for i in range(1, MAX_CLOTH + 1)]

    def row_title(self, key):
        if key in SLOT_LABELS:
            return SLOT_LABELS[key]
        if key == "palette":
            return "Palette"
        if key.startswith("cloth"):
            return f"Cloth {key[5:]}"
        return {"skin": "Skin", "hair_color": "Hair colour", "eye_color": "Eye colour", "hat_color": "Hat colour"}[key]

    def is_head_row(self, key):
        return key in ("head", "face", "hair", "hat", "hair_color", "eye_color", "hat_color", "skin")

    def gender_filter(self):
        return None if self.both.get() else self.spec["gender"]

    def cloth_count(self, spec=None):
        spec = spec or self.spec
        meta = self.lib.meta("body", spec["body"])
        return sum(1 for r in meta["ramps"] if r["role"].startswith("cloth"))

    def options(self, key):
        if key in SLOTS:
            names = self.lib.names(key, self.gender_filter() if key != "body" else self.spec["gender"],
                                   self.spec.get("hat") if key == "hair" else None)
            # (a part drawn like another in other colours only is not listed, nor a recolour merged into a part:
            # the colour rows and palettes recolour; one worn is listed while it is worn)
            names = [n for n in names if n not in self.lib.dupes.get(key, {})]
            cur = self.spec.get(key)
            if cur and cur not in names:
                names = names + [cur]
            # (listed by display name, part_names.json)
            names = sorted(names, key=lambda n: (self.lib.label(key, n).lower(), n))
            return ([None] if key in ("hat", "hair") else []) + names
        if key == "skin":
            return list(cm.PALETTES["skin"])
        if key == "palette":
            return [None] + list(cm.SCHEMES)
        table = {"hair_color": "hair", "eye_color": "eyes", "hat_color": "cloth"}.get(key, "cloth")
        # (listed family by family, palettes.json "families")
        fams = cm.PALETTES.get("families", {}).get(table, {})
        out = [None] + [n for ns in fams.values() for n in ns if n in cm.PALETTES[table]]
        out += [n for n in cm.PALETTES[table] if n not in out]
        cur = self.current_option(key)
        if isinstance(cur, str) and cur not in out:
            out.append(cur)
        return out

    def current_option(self, key):
        if key.startswith("cloth"):
            cl = self.spec.get("cloth") or []
            i = int(key[5:]) - 1
            return cl[i] if i < len(cl) else None
        return self.spec.get(key)

    def option_label(self, key, opt, long=False):
        if opt is None:
            if key == "hair":
                return "(bald)"
            return NONE if key in SLOTS else ORIGINAL
        if key in SLOTS:
            name = self.lib.label(key, opt)
            if not long:
                return short(name) if name == opt else name
            # (the long label also names the part's key, the source sheet it was cut from, which a spec keeps)
            src = f"   [{opt}]" if name != opt else ""
            if opt not in self.lib.parts[key]:
                # (a sheet merged into a part: that part, in the sheet's own colours, which may be the part's)
                kind = "a recolour of" if self.lib.tint(key, opt) else "the same part as"
                base = self.lib.base(key, opt)
                return name + src + f"   ({kind} {self.lib.label(key, base)})"
            m = self.lib.meta(key, opt)
            also = m.get("also", [])
            return name + src + (f"   (also drawn in {len(also)} other sheet{'s' * (len(also) > 1)})" if also else "")
        if key == "palette":
            sc = cm.SCHEMES.get(opt)
            return f"{sc['family']}: {opt}" if sc else opt
        if key in ("hair_color", "eye_color", "hat_color") or key.startswith("cloth"):
            table = {"hair_color": "hair", "eye_color": "eyes"}.get(key, "cloth")
            for fam, ns in cm.PALETTES.get("families", {}).get(table, {}).items():
                if opt in ns:
                    return f"{fam}: {opt.replace('_', ' ')}"
        return opt

    def spec_with(self, key, opt):
        s = json.loads(json.dumps(self.spec))
        if key == "palette":
            # (a palette dyes the outfit and the hat; no palette gives them back their own colours)
            s["palette"] = opt
            s["cloth"] = cm.scheme_cloth(self.lib, s["body"], opt) if opt else None
            s["hat_color"] = cm.SCHEMES[opt]["hat"] if opt else None
            return s
        if key.startswith("cloth") or key == "hat_color":
            s["palette"] = None                 # (a colour chosen by hand leaves the palette)
        if key.startswith("cloth"):
            cl = list(s.get("cloth") or [])
            i = int(key[5:]) - 1
            cl += [None] * (i + 1 - len(cl))
            cl[i] = opt
            s["cloth"] = cl
        else:
            s[key] = opt
        return s

    def normal(self, spec):
        s = {**cm.DEFAULT_SPEC, **spec}
        for k in SLOTS:
            if s.get(k):
                s[k] = self.lib.full(k, s[k])
        # (a colour name of an older build reads as the colour that replaced it; a palette dyes the body worn)
        for k, table in (("hair_color", "hair"), ("eye_color", "eyes"), ("hat_color", "cloth")):
            s[k] = cm.colour_name(s.get(k), table)
        s["cloth"] = [cm.colour_name(c, "cloth") for c in (s.get("cloth") or [])] or None
        if s.get("palette") not in cm.SCHEMES:
            s["palette"] = None
        elif s.get("body"):
            s["cloth"] = cm.scheme_cloth(self.lib, s["body"], s["palette"])
        n = self.cloth_count(s)
        cl = list(s.get("cloth") or [])[:n]
        s["cloth"] = cl + [None] * (n - len(cl))
        return s

    # ---- changing the character -------------------------------------------

    def change(self, spec, record=True):
        spec = self.normal(spec)
        if spec == self.spec:
            return
        if record:
            self.history.append(self.spec)
            self.history = self.history[-200:]
            self.future.clear()
        self.spec = spec
        self.refresh()

    def set_option(self, key, opt):
        s = self.spec_with(key, opt)
        if key == "hat" and not self.hair_fits(s):
            # a hair cut around its own sheet's hat is not worn under another hat or none
            names = self.lib.names("hair", s["gender"], s.get("hat"))
            s["hair"] = self.rng.choice(names) if names else None
        self.change(s)

    def hair_fits(self, s):
        """Whether the hair of spec s may be worn under its hat (a hair flagged "hat_only" only under the hat it was
        cut around)."""
        hair = s.get("hair")
        return not (hair and self.lib.parts["hair"].get(self.lib.base("hair", hair) or "", {}).get("hat_only")
                    and not self.lib.hat_fits(hair, s.get("hat")))

    def cycle(self, key, step):
        opts = self.options(key)
        if not opts:
            return
        cur = self.current_option(key)
        i = opts.index(cur) if cur in opts else -1
        self.set_option(key, opts[(i + step) % len(opts)])

    def random_option(self, key):
        opts = self.options(key)
        if key in SLOTS and key != "hat":
            opts = [o for o in opts if o]
        if opts:
            self.set_option(key, self.rng.choice(opts))

    def set_gender(self, g):
        if g == self.spec["gender"]:
            return
        s = dict(self.spec, gender=g)
        for k in SLOTS:
            if self.locks[k].get() and k != "body":
                continue
            # (a hair cut around its sheet's hat is listed with the hat worn)
            names = self.lib.names(k, None if (self.both.get() and k != "body") else g,
                                   s.get("hat") if k == "hair" else None, merged=True)
            if s.get(k) and self.lib.base(k, s[k]) not in names:
                s[k] = self.rng.choice(names) if names else None
            if k == "body" and s[k] not in names:
                s[k] = self.rng.choice(names)
        if not self.hair_fits(s):
            # the hat changed for the new gender: as in randomize, a locked hair keeps its hat, else it is drawn again
            if self.locks["hair"].get() and not self.locks["hat"].get():
                s["hat"] = self.spec.get("hat")
            if not self.hair_fits(s):
                names = self.lib.names("hair", None if self.both.get() else g, s.get("hat"))
                s["hair"] = self.rng.choice(names) if names else None
        self.change(s)

    def randomize(self, colours_only=False):
        g = self.spec["gender"]
        fresh = cm.random_spec(self.lib, g, self.rng, hat_chance=self.hat_chance.get() / 100,
                               recolour=self.recolour.get() / 100)
        if self.both.get() and not colours_only:
            for k in ("head", "face", "hair", "hat"):
                if k != "hat" or fresh.get("hat"):
                    fresh[k] = self.rng.choice(self.lib.names(k))
        s = dict(self.spec)
        for k in self.row_keys():
            if self.locks[k].get() or (colours_only and k in SLOTS):
                continue
            if k.startswith("cloth"):
                continue
            s[k] = fresh.get(k)
        if not self.locks["body"].get() and not colours_only:
            s["body"] = fresh["body"]
        n = self.cloth_count(s)
        old = list(self.spec.get("cloth") or [])
        new = list(fresh.get("cloth") or [])
        body_ramp = self.lib.meta("body", s["body"])["ramps"][-1]
        fresh_ramp = self.lib.meta("body", fresh["body"])["ramps"][-1]
        positioned_role = (body_ramp["role"] if "positions" in body_ramp and "positions" in fresh_ramp
                           and body_ramp["role"] == fresh_ramp["role"] else None)
        cl = []
        for i in range(n):
            key = f"cloth{i + 1}"
            if self.locks.get(key) and self.locks[key].get() and i < len(old):
                cl.append(old[i])
            else:
                use_fresh = i < len(new) and (i < 4 or key == positioned_role)
                cl.append(new[i] if use_fresh else (self.rng.choice(list(cm.PALETTES["cloth"]))
                                                    if self.rng.random() < self.recolour.get() / 160 else None))
        s["cloth"] = cl
        if not self.hair_fits(s):
            # a locked hair cut around its own sheet's hat keeps that hat; else the hair is drawn again for the hat
            if self.locks["hair"].get() and not self.locks["hat"].get():
                s["hat"] = self.spec.get("hat")
            if not self.hair_fits(s):
                names = self.lib.names("hair", s["gender"], s.get("hat"))
                s["hair"] = self.rng.choice(names) if names else None
        self.change(s)

    def reset_colours(self):
        s = dict(self.spec, hair_color=None, eye_color=None, hat_color=None, skin="light", palette=None)
        s["cloth"] = [None] * self.cloth_count()
        self.change(s)

    def undo(self):
        if self.history:
            self.future.append(self.spec)
            self.change(self.history.pop(), record=False)

    def redo(self):
        if self.future:
            self.history.append(self.spec)
            self.change(self.future.pop(), record=False)

    # ---- building the window ----------------------------------------------

    def build_ui(self):
        root = self.root
        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TCombobox", fieldbackground="#3a3c43", background="#3a3c43", foreground=FG,
                        arrowcolor=FG)
        style.map("TCombobox", fieldbackground=[("readonly", "#3a3c43")], foreground=[("readonly", FG)])
        for cls in ("Button", "Checkbutton", "Radiobutton"):
            root.option_add(f"*{cls}.takeFocus", 0)     # Space randomizes; it must not also press a button
        root.option_add("*TCombobox*Listbox.background", "#3a3c43")
        root.option_add("*TCombobox*Listbox.foreground", FG)
        root.option_add("*TCombobox*Listbox.selectBackground", SEL)

        left = tk.Frame(root, bg=PANEL)
        left.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        right = tk.Frame(root, bg=PANEL)
        right.pack(side="right", fill="y", padx=(0, 8), pady=8)

        # preview
        bar = tk.Frame(left, bg=PANEL)
        bar.pack(fill="x")
        tk.Checkbutton(bar, text="Walk", variable=self.animate, bg=PANEL, fg=FG, selectcolor=PANEL,
                       activebackground=PANEL, activeforeground=FG).pack(side="left")
        tk.Label(bar, text="  Zoom", bg=PANEL, fg=FG).pack(side="left")
        tk.Spinbox(bar, from_=1, to=8, width=3, textvariable=self.zoom, command=self.draw_preview).pack(side="left")
        tk.Label(bar, text="  Sheet zoom", bg=PANEL, fg=FG).pack(side="left")
        tk.Spinbox(bar, from_=1, to=6, width=3, textvariable=self.sheet_zoom,
                   command=self.draw_preview).pack(side="left")
        tk.Label(bar, text="  Background", bg=PANEL, fg=FG).pack(side="left")
        cb = ttk.Combobox(bar, values=BACKGROUNDS, textvariable=self.bg, width=8, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: (self.draw_preview(), self.refresh_galleries()))
        self.walk = tk.Canvas(left, bg=PANEL, highlightthickness=0, height=200)
        self.walk.pack(fill="x", pady=(6, 2))
        tk.Label(left, text="Walk sheet (the PNG that is saved)", bg=PANEL, fg=DIM, anchor="w").pack(fill="x")
        self.sheet = tk.Canvas(left, bg=PANEL, highlightthickness=0)
        self.sheet.pack(fill="both", expand=True)
        self.status = tk.Label(left, text="", bg=PANEL, fg=DIM, anchor="w", justify="left", wraplength=560)
        self.status.pack(fill="x", pady=(4, 0))

        # gender
        g = tk.Frame(right, bg=PANEL)
        g.pack(fill="x")
        tk.Label(g, text="Gender", bg=PANEL, fg=FG, width=11, anchor="w", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.gender = tk.StringVar(value="F")
        for val, txt in (("M", "Male"), ("F", "Female")):
            tk.Radiobutton(g, text=txt, value=val, variable=self.gender, command=lambda: self.set_gender(self.gender.get()),
                           bg=PANEL, fg=FG, selectcolor=PANEL, activebackground=PANEL,
                           activeforeground=FG).pack(side="left")
        c = tk.Checkbutton(g, text="Head parts from both genders", variable=self.both, command=self.refresh,
                           bg=PANEL, fg=FG, selectcolor=PANEL, activebackground=PANEL, activeforeground=FG)
        c.pack(side="left", padx=(10, 0))
        Tip(c, "Offer male and female heads, faces, hair and hats for either body.")

        self.rows = {}
        grid = tk.Frame(right, bg=PANEL)
        grid.pack(fill="x", pady=(6, 0))
        r = 0
        for section, keys in (("Parts", list(PART_ORDER)),
                              ("Colours", list(COLOUR_ORDER)),
                              ("Clothes", ["palette"] + [f"cloth{i}" for i in range(1, MAX_CLOTH + 1)])):
            tk.Label(grid, text=section, bg=PANEL, fg=FG, anchor="w", font=("Segoe UI", 10, "bold")).grid(
                row=r, column=0, columnspan=8, sticky="w", pady=(8, 2))
            r += 1
            for k in keys:
                self.rows[k] = self.make_row(grid, k, r)
                r += 1

        acts = tk.Frame(right, bg=PANEL)
        acts.pack(fill="x", pady=(10, 0))

        def btn(parent, text, cmd, tip=None):
            b = tk.Button(parent, text=text, command=cmd, bg="#3a3c43", fg=FG, activebackground=SEL,
                          activeforeground=FG, relief="flat", padx=8, pady=3)
            if tip:
                Tip(b, tip)
            return b
        row1 = tk.Frame(acts, bg=PANEL)
        row1.pack(fill="x")
        btn(row1, "Randomize (Space)", self.randomize, "Everything that is not locked").pack(side="left", padx=(0, 4))
        btn(row1, "Random colours", lambda: self.randomize(colours_only=True),
            "Keep the parts, roll the unlocked colours").pack(side="left", padx=4)
        btn(row1, "Original colours", self.reset_colours).pack(side="left", padx=4)
        btn(row1, "Undo", self.undo, "Ctrl+Z").pack(side="left", padx=4)
        btn(row1, "Redo", self.redo, "Ctrl+Y").pack(side="left", padx=4)
        row2 = tk.Frame(acts, bg=PANEL)
        row2.pack(fill="x", pady=(6, 0))
        btn(row2, "Save PNG...", self.save_png, "Ctrl+S: the 128x192 walk sheet").pack(side="left", padx=(0, 4))
        tk.Checkbutton(row2, text="with green", variable=self.save_green, bg=PANEL, fg=FG, selectcolor=PANEL,
                       activebackground=PANEL, activeforeground=FG).pack(side="left")
        btn(row2, "Save spec...", self.save_spec, "A .json that rebuilds this character").pack(side="left", padx=4)
        btn(row2, "Load spec...", self.load_spec).pack(side="left", padx=4)
        btn(row2, "Copy spec", self.copy_spec, "Copy the spec as JSON").pack(side="left", padx=4)
        row3 = tk.Frame(acts, bg=PANEL)
        row3.pack(fill="x", pady=(8, 0))
        tk.Label(row3, text="Randomize: hat chance %", bg=PANEL, fg=DIM).pack(side="left")
        tk.Spinbox(row3, from_=0, to=100, increment=5, width=4, textvariable=self.hat_chance).pack(side="left")
        tk.Label(row3, text="  recolour chance %", bg=PANEL, fg=DIM).pack(side="left")
        tk.Spinbox(row3, from_=0, to=100, increment=5, width=4, textvariable=self.recolour).pack(side="left")
        tk.Label(right, text="Space randomize · Up/Down pick a row · Left/Right step through it · B browse",
                 bg=PANEL, fg=DIM, anchor="w").pack(fill="x", pady=(10, 0))

        root.bind("<Key>", self.on_key)
        root.bind("<Control-z>", lambda e: self.undo())
        root.bind("<Control-y>", lambda e: self.redo())
        root.bind("<Control-s>", lambda e: self.save_png())

    def make_row(self, parent, key, r):
        lab = tk.Label(parent, text=self.row_title(key), bg=PANEL, fg=FG, width=11, anchor="w", cursor="hand2")
        lab.grid(row=r, column=0, sticky="w")
        lab.bind("<Button-1>", lambda e: self.select(key))
        sw = tk.Canvas(parent, width=34, height=18, bg=PANEL, highlightthickness=0)
        sw.grid(row=r, column=1, padx=(0, 4))
        prev = tk.Button(parent, text="◀", width=2, command=lambda: self.cycle(key, -1), bg="#3a3c43", fg=FG,
                         relief="flat", activebackground=SEL)
        prev.grid(row=r, column=2)
        var = tk.StringVar()
        cb = ttk.Combobox(parent, textvariable=var, width=52 if key in SLOTS else 22, state="readonly")
        cb.grid(row=r, column=3, sticky="w", padx=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self.combo_pick(key))
        nxt = tk.Button(parent, text="▶", width=2, command=lambda: self.cycle(key, 1), bg="#3a3c43", fg=FG,
                        relief="flat", activebackground=SEL)
        nxt.grid(row=r, column=4)
        dice = tk.Button(parent, text="Rnd", width=3, command=lambda: self.random_option(key), bg="#3a3c43", fg=FG,
                         relief="flat", activebackground=SEL)
        dice.grid(row=r, column=5, padx=(4, 0))
        Tip(dice, "A random choice for this row")
        browse = tk.Button(parent, text="Browse", width=6, command=lambda: self.open_gallery(key), bg="#3a3c43", fg=FG,
                           relief="flat", activebackground=SEL)
        browse.grid(row=r, column=6, padx=2)
        Tip(browse, "Browse every option as thumbnails on this character (B)")
        lock = tk.Checkbutton(parent, text="lock", variable=self.locks[key], bg=PANEL, fg=DIM, selectcolor=PANEL,
                              activebackground=PANEL, activeforeground=FG)
        lock.grid(row=r, column=7)
        Tip(lock, "Randomize leaves a locked row alone")
        widgets = (lab, sw, prev, cb, nxt, dice, browse, lock)
        Tip(lab, lambda: self.option_label(key, self.current_option(key), long=True) if key in SLOTS else None)
        return {"label": lab, "swatch": sw, "combo": cb, "var": var, "widgets": widgets}

    def combo_pick(self, key):
        row = self.rows[key]
        i = row["combo"].current()
        opts = self.options(key) + ([] if key in SLOTS or key == "skin" else [CUSTOM])
        if i < 0 or i >= len(opts):
            return
        opt = opts[i]
        if opt == CUSTOM:
            cur = self.current_option(key)
            start = cur if isinstance(cur, str) and cur.startswith("#") else None
            got = colorchooser.askcolor(color=start, title=self.row_title(key))
            if got and got[1]:
                self.set_option(key, got[1].lower())
            else:
                self.refresh()
            return
        self.set_option(key, opt)

    def select(self, key):
        self.selected = key
        for k, row in self.rows.items():
            row["label"].config(bg=SEL if k == key else PANEL)

    def visible_keys(self):
        n = self.cloth_count()
        return [k for k in self.row_keys() if not k.startswith("cloth") or int(k[5:]) <= n]

    def on_key(self, e):
        if isinstance(e.widget, (tk.Entry, tk.Spinbox, ttk.Combobox)) and e.keysym not in ("space",):
            return
        if isinstance(e.widget, (tk.Entry, tk.Spinbox)):
            return
        keys = self.visible_keys()
        if e.keysym == "space":
            self.randomize()
            return "break"
        if e.keysym in ("Up", "Down"):
            i = keys.index(self.selected) if self.selected in keys else 0
            self.select(keys[(i + (1 if e.keysym == "Down" else -1)) % len(keys)])
            return "break"
        if e.keysym in ("Left", "Right"):
            self.cycle(self.selected, 1 if e.keysym == "Right" else -1)
            return "break"
        if e.keysym.lower() == "b":
            self.open_gallery(self.selected)

    def open_gallery(self, key):
        g = self.galleries.get(key)
        if g and g.winfo_exists():
            g.lift()
            return
        self.galleries[key] = Gallery(self, key)

    def refresh_galleries(self):
        for key, g in list(self.galleries.items()):
            if g.winfo_exists():
                g.options = self.options(key)
                g.rerender()

    # ---- showing the character --------------------------------------------

    def swatch_colours(self, key):
        """The colour(s) a row's swatch shows: the chosen colour, or the part's own ramp."""
        cur = self.current_option(key)
        if key in SLOTS:
            return []
        if key == "skin":
            return [hex_rgb(c) for c in cm.PALETTES["skin"][cur or "light"][:3]]
        if key == "palette":
            return [cm.colour(c, "cloth") for c in cm.SCHEMES[cur]["cloth"]] if cur in cm.SCHEMES else []
        table = {"hair_color": "hair", "eye_color": "eyes", "hat_color": "cloth"}.get(key, "cloth")
        if cur:
            return [cm.colour(cur, table)]
        slot, role = {"hair_color": ("hair", "hair"), "eye_color": ("face", "eyes"),
                      "hat_color": ("hat", "hat")}.get(key, ("body", key))
        name = self.spec.get(slot)
        if not name:
            return []
        for rp in self.lib.own_meta(slot, name)["ramps"]:
            if rp["role"] == role:
                return [hex_rgb(c) for c in rp["colors"][:4]]
        return []

    def refresh(self):
        s = self.spec
        self.gender.set(s["gender"])
        n = self.cloth_count()
        for key, row in self.rows.items():
            show = not key.startswith("cloth") or int(key[5:]) <= n
            for w in row["widgets"]:
                if show:
                    w.grid()
                else:
                    w.grid_remove()
            if not show:
                continue
            opts = self.options(key)
            labels = [self.option_label(key, o) for o in opts]
            if key not in SLOTS and key != "skin":
                labels.append(CUSTOM)
            row["combo"]["values"] = labels
            cur = self.current_option(key)
            row["var"].set(self.option_label(key, cur))
            dis = key == "hat_color" and not s.get("hat")
            row["combo"].config(state="disabled" if dis else "readonly")
            sw = row["swatch"]
            sw.delete("all")
            cols = self.swatch_colours(key)
            if key in SLOTS:
                if key != "hat" or s.get("hat"):
                    opts_n = len([o for o in opts if o])
                    i = opts.index(cur) + (0 if key == "hat" else 1) if cur in opts else "–"
                    sw.create_text(17, 9, text=f"{i}/{opts_n}", fill=DIM, font=("Segoe UI", 7))
            else:
                w = 34 // max(1, len(cols)) if cols else 34
                for i, c in enumerate(cols):
                    sw.create_rectangle(i * w, 2, (i + 1) * w - 1, 16, fill=rgb_hex(c), outline="")
                if cur is None and key not in ("skin",):
                    sw.create_line(0, 17, 33, 1, fill="#ffffff")
        self.select(self.selected if self.selected in self.visible_keys() else PART_ORDER[0])
        try:
            self.img = cm.compose(s, self.lib)
        except cm.PartError as e:
            messagebox.showerror("Character Maker", str(e))
            return
        gaps = cm.uncovered(s, self.lib)
        parts = "\n".join(f"{SLOT_LABELS[k]}: {s[k] or NONE}" for k in PART_ORDER)
        self.status.config(text=parts + f"\nRebuilt body pixels showing (clothing the original hair hid, guessed by the cutter): {gaps}")
        self.draw_preview()
        self.refresh_galleries()
        self.prefs["last_spec"] = s

    def draw_preview(self):
        if not hasattr(self, "img"):
            return
        try:
            z, sz = max(1, int(self.zoom.get())), max(1, int(self.sheet_zoom.get()))
        except (tk.TclError, ValueError):
            return
        self.walk.config(height=FH * z + 24, width=ROWS * (FW * z + 12))
        self.draw_walk()
        big = on_bg(self.img, self.bg.get(), sz)
        self.photos["sheet"] = ImageTk.PhotoImage(big)
        self.sheet.delete("all")
        self.sheet.create_image(0, 0, image=self.photos["sheet"], anchor="nw")
        self.sheet.config(width=big.width, height=big.height)

    def draw_walk(self):
        try:
            z = max(1, int(self.zoom.get()))
        except (tk.TclError, ValueError):
            z = 4
        c = self.frame_i % COLS
        self.walk.delete("all")
        for r in range(ROWS):
            fr = self.img.crop((c * FW, r * FH, (c + 1) * FW, (r + 1) * FH))
            ph = self.photos[f"walk{r}"] = ImageTk.PhotoImage(on_bg(fr, self.bg.get(), z))
            x = r * (FW * z + 12)
            self.walk.create_image(x, 0, image=ph, anchor="nw")
            self.walk.create_text(x + 2, FH * z + 4, text=DIR_NAMES[r], anchor="nw", fill=DIM)

    def tick(self):
        if self.animate.get() and hasattr(self, "img"):
            self.frame_i += 1
            self.draw_walk()
        self.root.after(170, self.tick)

    # ---- files -------------------------------------------------------------

    def default_name(self):
        return f"character_{self.spec['gender']}"

    def save_png(self):
        p = filedialog.asksaveasfilename(defaultextension=".png", initialfile=self.default_name() + ".png",
                                         initialdir=self.prefs.get("save_dir", os.path.join(ROOT, "Output")),
                                         filetypes=[("PNG", "*.png")])
        if not p:
            return
        self.prefs["save_dir"] = os.path.dirname(p)
        img = cm.compose(self.spec, self.lib, bg="green" if self.save_green.get() else None)
        img.save(p)
        with open(os.path.splitext(p)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump(self.spec, f, indent=1)
        self.status.config(text=f"Saved {p}\n(and its spec beside it as .json)")

    def save_spec(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", initialfile=self.default_name() + ".json",
                                         initialdir=self.prefs.get("save_dir", os.path.join(ROOT, "Output")),
                                         filetypes=[("Character spec", "*.json")])
        if p:
            self.prefs["save_dir"] = os.path.dirname(p)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.spec, f, indent=1)

    def _read_spec(self, p):
        try:
            with open(p, encoding="utf-8") as f:
                spec = json.load(f)
            cm.compose(spec, self.lib, frames={(0, 0)})
            return spec
        except (OSError, ValueError, cm.PartError, KeyError) as e:
            messagebox.showerror("Character Maker", f"Could not load {p}:\n{e}")
            return None

    def load_spec(self):
        p = filedialog.askopenfilename(initialdir=self.prefs.get("save_dir", os.path.join(ROOT, "Output")),
                                       filetypes=[("Character spec", "*.json")])
        if p:
            spec = self._read_spec(p)
            if spec:
                self.change(spec)

    def copy_spec(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(json.dumps(self.spec, indent=1))
        self.status.config(text="Spec copied to the clipboard.")

    def quit(self):
        self.prefs.update(zoom=self.zoom.get(), sheet_zoom=self.sheet_zoom.get(), bg=self.bg.get(),
                          animate=self.animate.get(), both_genders=self.both.get(),
                          hat_chance=self.hat_chance.get(), recolour=self.recolour.get(),
                          save_green=self.save_green.get(), gender=self.spec["gender"],
                          geometry=self.root.geometry())
        for g in self.galleries.values():
            if g.winfo_exists():
                self.prefs["gallery_geometry"] = g.geometry()
        save_prefs(self.prefs)
        self.root.destroy()


def main():
    root = tk.Tk()
    app = App(root, sys.argv[1] if len(sys.argv) > 1 else None)
    if app.prefs.get("geometry"):
        try:
            root.geometry(app.prefs["geometry"])
        except tk.TclError:
            pass
    root.mainloop()


if __name__ == "__main__":
    main()
