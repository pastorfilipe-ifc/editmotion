#!/usr/bin/env python3
"""Cenas: the scene families, learned by measuring two reference Reels on 2026-12-31 (rhythm and technique only, every drawing is ours).

The whole frame is composed here. The video alternates, every 2 to 4 seconds and always on a spoken word, between the speaker cut out over a
graphic ground (rosto), the speaker inside a window with a list that grows (janela) and a full screen illustrated card (cartela). Lines of
text fit one column and land on their word, a wipe with shapes hides every change of scene, and a typographic card closes the video.

luz-marfim is light: ivory, beams of light, thin gold, light letters. faixas-retro is colourful: slanted bands, black letters, paper edges.
plan() decides the scenes, Quadro draws them. kinetic.Stage calls it for each frame, motion.py writes the captions as in every family."""
import functools
import math
import re

import cv2
import numpy as np

import icons
import meaning
from common import hex_rgb, norm

FAMILIES = {"luz-marfim": "clara", "faixas-retro": "colorida"}
KINDS = ("rosto", "segue", "janela", "cartela", "final")
DRAWINGS = ("caminho", "peso", "menina", "colo", "onda", "carro")
TEXT_TOP, TEXT_LOW = .180, .335         # where the lines live, share of the height: under the header, always above the head
HEAD_TOP = .352                         # the head starts under the lines, and the size of the face keeps the chin above the caption
HOOK_LOW, HOOK_HEAD = .378, .392        # the title is larger, so he stands a little lower and smaller under it
WIPE = .24                              # half of a change of scene, in seconds. At the middle nothing of the video is seen
COLS = {
    "clara": {"fundo": "#F5F1E6", "luz": "#FFFEFA", "sombra": "#E3DCC9", "tinta": "#2A2620", "forte": "#7F5F12", "ouro": "#B8923A", "papel": "#FFFDF7", "cinza": "#6F6858",
              "pele": "#C89B78", "cabelo": "#4A3B2C", "camisa": "#D9C9A3", "calca": "#6F6858", "bolsa": "#B8923A", "bolsa2": "#7F5F12", "vestido": "#EFE3C2"},
    "colorida": {"noite": "#10212B", "petroleo": "#0F5058", "ameixa": "#54214A", "tijolo": "#CB4431", "mostarda": "#F4B63A", "creme": "#FFF4DE", "coral": "#F28E7B", "verde": "#1F9E8B",
                 "tinta": "#10212B", "forte": "#F4B63A", "papel": "#FFF4DE", "ouro": "#F4B63A", "cinza": "#10212B",
                 "pele": "#D9A27C", "cabelo": "#33201A", "camisa": "#FFF4DE", "calca": "#0F5058", "bolsa": "#CB4431", "bolsa2": "#54214A", "vestido": "#F28E7B"},
}


def is_cenas(style):
    return (style.get("recipe") or {}).get("familia") in FAMILIES


# ---------------------------------------------------------------- what happens and when

def _find(words, phrase, after=0.0):
    """Index of a spoken phrase at or after a moment. 'pesado#2' is the second time it is said in the whole speech."""
    phrase, _, k = str(phrase).partition("#")
    p, n = [norm(x) for x in phrase.split() if norm(x)], [norm(w["text"]) for w in words]
    hits = [i for i in range(len(n) - len(p) + 1) if p and n[i:i + len(p)] == p]
    if k.isdigit():
        return hits[int(k) - 1] if 0 < int(k) <= len(hits) else None
    return next((i for i in hits if words[i]["start"] >= after - .01), None)


def parse(wanted, words):
    """--scenes 'cartela=carro: meu carro@carro, *na oficina@oficina; janela@crianças: a pé@pé, até a escola@escola; rosto: *vamos andando@andando'.

    Scenes are separated by ';'. kind[=drawing][@word that opens it]: lines. '@word' is the spoken word a line lands on, '*' the strong line,
    'x ' before a line of a janela marks it as refused. 'segue' is a rosto that goes on without a change of scene, and 'final=drawing: lines' dresses the closing card."""
    scenes, missing, after = [], [], 0.0
    for chunk in (x.strip() for x in str(wanted).split(";") if x.strip()):
        head, _, rest = chunk.partition(":")
        head, _, opens = head.partition("@")
        kind, _, art = (x.strip() for x in head.partition("="))
        if kind not in KINDS or (art and art not in DRAWINGS and art not in icons.NAMES):
            missing.append(chunk)
            continue
        first = _find(words, opens, after) if opens else None
        if opens and first is None:
            missing.append(f"{kind}@{opens}")
        lines = []
        for r in (x.strip() for x in rest.split(",") if x.strip()):
            text, _, trig = r.partition("@")
            strong, text = text.startswith("*"), text.lstrip("* ").strip()
            no, text = text.startswith("x "), text.removeprefix("x ").strip()
            i = _find(words, trig or text, words[first]["start"] if first is not None else after)
            if i is None:
                missing.append(r)
                continue
            at = words[i]["start"]
            lines.append({"text": text, "at": round(at, 3), "strong": strong, "no": no})
            after = max(after, at)
        if not lines and first is None:
            continue
        start = words[first]["start"] if first is not None else lines[0]["at"] - .25
        scenes.append({"kind": kind, "art": art or None, "lines": lines, "start": start})
        after = max(after, start)
    return scenes, missing


def suggest(words, after, until, emphasis=()):
    """Scenes from the speech alone: a card for a concrete word, the speaker with the strong word, a window for a sentence with commas. Never better than an agent."""
    out, last, kind = [], after, "rosto"
    groups, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if w["text"][-1] in ".?!…" or i + 1 == len(words):
            groups.append(cur)
            cur = []
    strong = {norm(x) for e in emphasis for x in e.split()}
    for g in groups:
        a = words[g[0]]["start"]
        if a < last + (1.6 if out else 0) or a >= until - 1.2:
            continue
        good = [i for i in g if norm(words[i]["text"]) not in meaning.GENERIC and len(norm(words[i]["text"])) > 3]
        if not good:
            continue
        icon = next(((i, icons.match(words[i]["text"])) for i in good if icons.match(words[i]["text"])), None)
        top = next((i for i in good if norm(words[i]["text"]) in strong), good[-1])
        clean = lambda i: re.sub(r"^\W+|\W+$", "", words[i]["text"])  # noqa: E731
        if icon and kind != "cartela":
            kind, i = "cartela", icon[0]
            out.append({"kind": kind, "art": icon[1], "lines": [{"text": clean(i), "at": words[i]["start"], "strong": True, "no": False}], "start": a})
        elif len(good) >= 3 and kind != "janela":
            kind = "janela"
            out.append({"kind": kind, "art": None, "lines": [{"text": clean(i), "at": words[i]["start"], "strong": False, "no": False} for i in good[:3]], "start": a})
        else:
            kind = "rosto"
            out.append({"kind": kind, "art": None, "lines": [{"text": clean(top), "at": words[top]["start"], "strong": True, "no": False}], "start": a})
        last = a
    return out


@functools.lru_cache(8)
def dark_moments(source, fps):
    """Stretches of source frames where the picture dips to black. The speaker cannot be cut out there."""
    import reframe
    from common import probe
    info = probe(source)
    lv = np.array([f.mean() for f in reframe.frames_iter(source, fps, 64, 84, gray=True)] or [0], np.float32)
    k = int(3 * fps)
    out, i = [], 0
    base = np.array([np.median(lv[max(0, j - k):j + k]) for j in range(0, len(lv), 5)]).repeat(5)[:len(lv)]
    bad = lv < .62 * base
    while i < len(bad):
        if bad[i]:
            j = i
            while j < len(bad) and bad[j]:
                j += 1
            out.append((max(0, i - 1), min(j + 1, int(info["duration"] * fps) + 1)))
            i = j
        i += 1
    return tuple(out)


def plan(pl, wanted, hook, hook_end, closing, total, emphasis=()):
    """(scenes, dark stretches, joins, not found). Scenes cover the video from 0 to the end without holes, each at least 1.1 s long."""
    F, words = pl["fps"], pl["words"]
    dark, joins, acc = [], [], 0
    moments = dark_moments(pl["source"], F) if pl.get("source") else ()
    for a, b in pl["segments"]:
        for p, q in moments:
            p, q = max(a, p), min(b, q)
            if q > p:
                dark.append((round((acc + p - a) / F, 3), round((acc + q - a) / F, 3)))
        acc += b - a
        joins.append(round(acc / F, 3))
    end = closing["start"] if closing else total
    scenes, missing = parse(wanted, words) if wanted and wanted not in ("auto", "off") else ([] if wanted == "off" else suggest(words, hook_end, end, emphasis), [])
    last = next((s for s in scenes if s["kind"] == "final"), None)
    scenes = [s for s in scenes if s["kind"] != "final"]
    first = {"kind": "rosto", "art": None, "start": 0.0, "hook": True, "lines": [{"text": x, "at": -1.0, "strong": i == n - 1, "no": False} for ls in [hook_lines(hook)] for n in [len(ls)] for i, x in enumerate(ls)]}
    out = [first]
    for s in sorted(scenes, key=lambda s: s["start"]):
        a = max(s["start"] - .05, hook_end)
        if s["kind"] != "segue":                    # the change hides a dip to black when there is one near
            near = min((.5 * (p + q) for p, q in dark), key=lambda m: abs(m - a), default=None)
            lands = min([ln["at"] for ln in s["lines"]] or [a + 1])
            if near is not None and abs(near - a) < .7 and near >= hook_end and near < lands + .35:
                a = near
        if a >= end - .9:
            missing.append(f"cena {s['kind']} aos {a:.1f} s (já é o fechamento)")
            continue
        if a - out[-1]["start"] < 1.1:
            a = out[-1]["start"] + 1.1
        out.append({**s, "start": round(a, 3), "hook": False})
    if closing:
        said = [ln for ln in last["lines"] if ln["at"] >= closing["start"] - .2] if last else []
        out.append({"kind": "final", "art": last and last["art"], "start": closing["start"], "hook": False, "lines": said or closing_lines(words[closing["first"]:closing["last"] + 1], closing)})
    for i, s in enumerate(out):
        s["end"] = round(out[i + 1]["start"] if i + 1 < len(out) else total, 3)
        s["n"] = i
        s["g"] = i if s["kind"] != "segue" else out[i - 1]["g"]     # a scene that goes on keeps its ground
        for ln in s["lines"]:
            if not s["hook"]:
                ln["at"] = round(min(max(ln["at"] - .06, s["start"] + (.06 if s["kind"] != "segue" else 0)), s["end"] - .3), 3)
    return out, dark, joins, missing


def closing_lines(words, closing):
    """The closing phrase as lines, each one landing when it is said. The line of the strong word is the strong one."""
    out, i, strong = [], 0, set(closing.get("strong") or [])
    for text in hook_lines(" ".join(re.sub(r"[.,;:]+$", "", w["text"]) for w in words)):
        n = len(text.split())
        out.append({"text": text, "at": words[i]["start"], "strong": any(closing["first"] + k in strong for k in range(i, i + n)), "no": False})
        i += n
    return out


def hook_lines(text):
    """The title in lines that breathe where the sentence breathes, at most four."""
    parts = [p.strip() for p in re.split(r"(?<=[?!.,;:])\s+", str(text or "").strip()) if p.strip()]
    out = []
    for p in parts:
        w = p.split()
        n = max(1, math.ceil(len(p) / 15))
        while w and n > 1:
            goal, cur = sum(len(x) + 1 for x in w) / n, []
            while w and (not cur or len(" ".join(cur + [w[0]])) <= goal + 1):
                cur.append(w.pop(0))
            out.append(" ".join(cur))
            n -= 1
        if w:
            out.append(" ".join(w))
    return out[:4]


# ---------------------------------------------------------------- where the letters stand

def fit(T, text, cap, wide):
    px = int(cap)
    while px > 12 and T.width(text, px) > wide:
        px -= 1
    return px


def layout(scenes, W, H, types, look, closing=None):
    """Adds to each line its px, x, y (middle of the capitals) and font, and to each scene its box. Lines fit one column, as in a poster."""
    for s in scenes:
        ls = s["lines"]
        if s["kind"] == "janela":
            n = max(1, len(ls))
            row = min(.050 * H, (TEXT_LOW + .012 - TEXT_TOP) * H / n)
            for i, ln in enumerate(ls):
                ln.update(font="media", px=fit(types["media"], ln["text"], min(.050 * W, .56 * row), .62 * W), x=.15 * W, y=TEXT_TOP * H + row * (i + .5), align="left", h=.86 * row)
            s["box"] = [.10 * W, TEXT_TOP * H, .90 * W, TEXT_TOP * H + n * row]
            continue
        top, low = TEXT_TOP * H, (HOOK_LOW if s["hook"] else TEXT_LOW) * H
        if s["kind"] == "final":
            top, low = (.170 * H, .345 * H) if s["art"] else (.25 * H, .55 * H)
        col = .80 * W
        for ln in ls:
            ln["font"] = "forte" if ln["strong"] else "leve"
            ln["said"] = ln["text"].upper()
            ln["px"] = fit(types[ln["font"]], ln["said"], (.190 if ln["strong"] else .130) * W, col)
        tall = lambda: sum(1.12 * ln["px"] for ln in ls)  # noqa: E731
        while ls and tall() > low - top:
            big = max(ls, key=lambda ln: ln["px"])
            big["px"] = int(big["px"] * .95)
        y = top if s["kind"] == "cartela" else top + (low - top - tall()) * (.5 if s["kind"] == "final" else .85)
        for ln in ls:
            ln.update(x=W / 2, y=y + .56 * ln["px"], align="center")
            y += 1.12 * ln["px"]
        wide = max([types[ln["font"]].width(ln["said"], ln["px"]) for ln in ls] or [0])
        s["box"] = [W / 2 - wide / 2, min([ln["y"] - .5 * ln["px"] for ln in ls] or [top]), W / 2 + wide / 2, max([ln["y"] + .5 * ln["px"] for ln in ls] or [top])]
    return scenes


# ---------------------------------------------------------------- pictures

def track(faces, breaks, W, H):
    """[(t, x middle, y middle, height)] of the head, calm inside each shot: sizes far from the usual of the shot are faces of somebody else."""
    keys, cuts = [], [-1e9, *sorted(breaks), 1e9]
    for a, b in zip(cuts, cuts[1:]):
        part = np.array([(f[0], (f[1] + f[3]) / 2 * W, (f[2] + f[4]) / 2 * H, (f[4] - f[2]) * H) for f in faces if a <= f[0] < b])
        if not len(part):
            continue
        h = np.median(part[:, 3])
        part = part[(part[:, 3] > .6 * h) & (part[:, 3] < 1.6 * h)]
        mx = np.array([np.median(part[np.abs(part[:, 0] - t) <= .7, 1]) for t in part[:, 0]])
        part = part[np.abs(part[:, 1] - mx) < 1.3 * h]
        for t in part[:, 0]:
            w = np.exp(-((part[:, 0] - t) / .30) ** 2)
            w /= w.sum()
            keys.append((float(t), float(w @ part[:, 1]), float(w @ part[:, 2]), float(h), len(keys) and 0, a, b))
    return [(k[0], k[1], k[2], k[3], k[5], k[6]) for k in keys]


class Quadro:
    """Draws the scenes of one video over the frames that kinetic.Stage receives."""

    def __init__(self, stage):
        self.st, s = stage, stage.s
        self.W, self.H, self.look = stage.W, stage.H, s["cenas"]["look"]
        self.sc, self.dark = s["cenas"]["scenes"], s["cenas"]["dark"]
        self.col = {k: tuple(v / 255 for v in hex_rgb(c)[::-1]) for k, c in COLS[self.look].items()}
        stage.col.update(self.col)
        self.keys = track(s.get("faces", []), [x for a, b in self.dark for x in (a, b)] + list(s["cenas"]["joins"]), self.W, self.H)
        self.base, self.good, self.lastm, self.lastt, self.crown = {}, None, None, -9, None
        self.k = __import__("kinetic")

    # ---- small helpers

    def rgb(self, role):
        return tuple(int(255 * v) for v in self.col[role])

    def fill(self, c, pts, role, a=1.0):
        self.st.fill(c, pts, self.st.c8(role, a) if c.shape[2] == 4 else self.rgb(role))

    def rr(self, c, x0, y0, x1, y1, r, role, a=1.0):
        self.fill(c, np.array(icons._round(x0, y0, x1 - x0, y1 - y0, r)), role, a)

    def pen(self, c, pts, role, w, a=1.0, closed=False):
        self.st.pen(c, pts, self.st.c8(role, a), w, closed)

    def dot(self, c, x, y, r, role, a=1.0):
        cv2.circle(c, (int(16 * x), int(16 * y)), int(16 * r), self.st.c8(role, a), -1, cv2.LINE_AA, 4)

    def shadow(self, bg, m, dx, dy, k, s, a):
        z = self.k.soft(self.k.shifted(m, int(dx), int(dy)), k, s)
        return self.k.mul(bg, 255 - cv2.convertScaleAbs(z, alpha=a))

    # ---- grounds

    def ground(self, s, t):
        W, H, n = self.W, self.H, s["g"]
        if self.look == "clara":
            if "g" not in self.base:
                yy, xx = np.mgrid[0:H, 0:W + 400].astype(np.float32)
                v = (xx + .30 * yy) / W
                beam = sum(np.clip(1 - np.abs(((v - o) % 1.30) - .20) / w, 0, 1) ** p * g for o, w, p, g in ((0, .13, .35, .55), (.46, .07, .3, .40), (.80, .17, .5, .35)))
                beam = cv2.GaussianBlur(np.clip(beam, 0, 1), (0, 0), 1.5)[..., None]
                edge = np.clip(np.abs(yy / H - .42) * 1.1, 0, .6)[..., None]
                f, l, d = (255 * np.array(self.col[k], np.float32) for k in ("fundo", "luz", "sombra"))
                g = f * (1 - edge) + d * edge
                self.base["g"] = np.clip(g * (1 - .8 * beam) + l * .8 * beam, 0, 255).astype(np.uint8)
            x = int(200 + 120 * math.sin(.16 * t + 1.9 * n))
            bg = self.base["g"][:, x:x + W].copy()
            if "fr" not in self.base:               # a thin gold frame, stronger at the corners
                c, m, L = self.st.canvas(), .030 * W, .075 * W
                r = np.array(icons._round(m, m, W - 2 * m, H - 2 * m, .04 * W))
                self.pen(c, r, "ouro", .003 * W, .55, True)
                for ax, ay, sx, sy in ((m, m, 1, 1), (W - m, m, -1, 1), (m, H - m, 1, -1), (W - m, H - m, -1, -1)):
                    q = [(ax, ay + sy * L), *[(ax + sx * .04 * W * (1 - math.cos(z)), ay + sy * .04 * W * (1 - math.sin(z))) for z in np.linspace(0, math.pi / 2, 9)], (ax + sx * L, ay)]
                    self.pen(c, q, "ouro", .008 * W)
                self.base["fr"] = c
            return self.k.lay(bg, self.base["fr"])
        key = n % 4
        if key not in self.base:                    # the bands behind the lines are always dark, so that light letters are read without help
            roles = (("mostarda", "noite", "petroleo", "coral", "tijolo", "creme"), ("verde", "ameixa", "noite", "mostarda", "verde", "coral"),
                     ("creme", "petroleo", "noite", "tijolo", "mostarda", "verde"), ("coral", "noite", "ameixa", "verde", "creme", "tijolo"))[key]
            tilt = (-.27, .24, .27, -.24)[key]
            big = np.zeros((H, W + 240, 3), np.uint8)
            e = (-.40, .075, .255, .440, .555, .68, 1.6)
            line = lambda v: [(-20, v * H + tilt * (-20 - W / 2 - 120)), (W + 260, v * H + tilt * (W / 2 + 140))]  # noqa: E731
            for i, r in enumerate(roles):
                a, b = line(e[i]), line(e[i + 1])
                self.st.fill(big, [*a, *b[::-1]], self.rgb(r))
                sh = np.zeros_like(big[:, :, 0])
                cv2.fillPoly(sh, [np.array([*a, (a[1][0], a[1][1] + .012 * H), (a[0][0], a[0][1] + .012 * H)], np.int32)], 90)
                if i:
                    big = self.k.mul(big, 255 - cv2.GaussianBlur(sh, (0, 0), 5))
                mark = np.zeros_like(big)
                if i in (0, 4):                     # short strokes, like a woven band
                    for x in np.arange(-10, W + 260, .042 * W):
                        y = (e[i] + .55 * (min(e[i + 1], 1.0) - max(e[i], -.02))) * H if i else .025 * H
                        y += tilt * (x - W / 2 - 120)
                        cv2.line(mark, (int(x), int(y - .018 * H)), (int(x - tilt * .036 * H), int(y + .018 * H)), (26, 26, 26), int(.013 * W), cv2.LINE_AA)
                    big = cv2.subtract(big, mark)
                elif i == 1:
                    for x in np.arange(-10, W + 260, .05 * W):
                        cv2.circle(mark, (int(x), int((e[1] + .028) * H + tilt * (x - W / 2 - 120))), int(.0045 * W), (52, 52, 52), -1, cv2.LINE_AA)
                    big = cv2.add(big, mark)
            self.base[key] = big
        x = int(120 + 100 * math.sin(.22 * t + 1.3 * n))
        return self.base[key][:, x:x + W].copy()

    def foot(self, bg, t, cap=True):
        """What stays still under every scene: the ground the body sinks into, and the woven bands of the colourful look."""
        W, H = self.W, self.H
        if "foot" not in self.base:
            a = np.clip((np.arange(H, dtype=np.float32) / H - .70) / .16, 0, 1)
            self.base["foot"] = np.repeat((255 * (a * a * (3 - 2 * a))).astype(np.uint8)[:, None], W, 1)
        m = self.base["foot"]
        bg = cv2.add(self.k.mul(bg, 255 - m), self.k.mul(np.full_like(bg, self.rgb("fundo" if self.look == "clara" else "noite")), m))
        c = self.st.canvas()
        if self.look == "clara":
            if cap:                                 # a tiny meter of the voice under the caption
                for i in range(41):
                    q = abs(i - 20) / 20
                    h = (.0014 + .0085 * self.st.level(max(0, t - .045 * abs(i - 20))) * (1 - q) ** .7 * (.55 + .45 * self.k.rnd(i, int(12 * t)))) * H
                    self.pen(c, [(W / 2 + (i - 20) * .0092 * W, .678 * H - h), (W / 2 + (i - 20) * .0092 * W, .678 * H + h)], "ouro", .0035 * W, 1 - .75 * q)
            return self.k.lay(self.k.lay(bg, c), self.base["fr"])
        for i, (y, r) in enumerate(((.885, "tijolo"), (.918, "mostarda"), (.955, "verde"), (.985, "petroleo"))):
            z = lambda x, v: v * H - .055 * (x - W / 2)  # noqa: E731, B023
            self.fill(c, [(-5, z(-5, y)), (W + 5, z(W + 5, y)), (W + 5, H + 60), (-5, H + 60)], r)
            if r == "mostarda":
                for x in np.arange(-.06 * W + (18 * t) % (.06 * W), W + 20, .06 * W):
                    self.fill(c, [(x, z(x, .929)), (x + .024 * W, z(x + .024 * W, .929)), (x + .024 * W, z(x + .024 * W, .943)), (x, z(x, .943))], "tijolo")
        return self.k.lay(bg, c)

    # ---- the speaker

    def where(self, t):
        """Middle of the face and its height at t, inside the shot of that moment."""
        if not self.keys:
            return self.W / 2, .40 * self.H, .13 * self.H
        near = min(self.keys, key=lambda k: abs(k[0] - t))
        same = [k for k in self.keys if k[4] <= t < k[5]] or [k for k in self.keys if k[4:] == near[4:]]
        ts = [k[0] for k in same]
        return tuple(float(np.interp(t, ts, [k[i] for k in same])) for i in (1, 2, 3))

    def cut(self, im, x, y, h):
        """Mask of the speaker, from a tight picture around his bust: the hands and the hair come out cleaner than from the whole frame."""
        W, H, net = self.W, self.H, self.st.sp.net
        if net is None:
            return self.st.sp.cut(im, [x - .4 * h, y - .5 * h, x + .4 * h, y + .5 * h])
        x0, x1 = (int(self.k.clamp(v, 0, W)) for v in (x - 2.7 * h, x + 2.7 * h))
        y0, y1 = (int(self.k.clamp(v, 0, H)) for v in (y - 1.7 * h, y + 4.2 * h))
        part = im[y0:y1, x0:x1]
        ph, pw = part.shape[:2]
        q = 448 / max(ph, pw)
        sw, sh = (max(32, round(v * q / 32) * 32) for v in (pw, ph))
        z = (cv2.resize(part, (sw, sh), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        a = net.run(None, {net.get_inputs()[0].name: z})[0][0, 0]
        core = cv2.morphologyEx((a > .55).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(core)
        if n < 2:
            return None
        cx, cy = (x - x0) / pw * sw, (y - y0) / ph * sh
        body = lab[int(self.k.clamp(cy, 0, sh - 1)):, int(self.k.clamp(cx - .1 * sw, 0, sw - 1)):int(self.k.clamp(cx + .1 * sw, 1, sw))]
        ids = np.bincount(body.ravel(), minlength=n)
        ids[0] = 0
        who = int(ids.argmax())
        if not who or st[who][4] < .05 * sw * sh:
            return None
        keep = cv2.GaussianBlur(cv2.dilate((lab == who).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 1)
        a = np.clip((a * keep - .12) / .80, 0, 1)
        a = (cv2.resize(a, (pw, ph), interpolation=cv2.INTER_CUBIC).clip(0, 1) * 255).astype(np.uint8)
        # Bits of a screen behind him stick to the profile: strong blue or pink at the edge of the head is never skin nor hair.
        low = int(self.k.clamp(y + .75 * h - y0, 1, ph))
        hsv, k = cv2.cvtColor(part[:low], cv2.COLOR_BGR2HSV), 2 * int(.13 * h) + 1
        odd = ((hsv[:, :, 0] > 92) & (hsv[:, :, 0] < 176) & (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 165)).astype(np.uint8)
        inside = cv2.erode((a > 128).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[:low]
        odd = cv2.dilate(cv2.morphologyEx(odd & (1 - inside), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8))
        a[:low] = cv2.min(a[:low], cv2.GaussianBlur((1 - odd) * 255, (0, 0), 1.2))
        solid, tags, st, _ = cv2.connectedComponentsWithStats((a > 100).astype(np.uint8))      # what this set loose goes away too
        if solid > 2:
            big = 1 + int(st[1:, 4].argmax())
            a = cv2.min(a, cv2.dilate((tags == big).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)))
        m = np.zeros((H, W), np.uint8)
        m[y0:y1, x0:x1] = a
        return m

    def speaker(self, im, t):
        """(picture, mask, middle, top of the hair, height of the face) of him now. In a dip to black the last good moment stays."""
        off = any(a <= t < b for a, b in self.dark)
        if off and self.good:
            return self.good
        x, y, h = self.where(t)
        m = self.cut(im, x, y, h)
        if m is None:
            return self.good or (im, np.zeros((self.H, self.W), np.uint8), x, y - .92 * h, h)
        if self.good and self.lastm is not None and 0 <= t - self.lastt < .1 and abs(self.good[2] - x) < .2 * h and abs(self.good[4] - h) < 1:
            m = cv2.addWeighted(m, .80, self.lastm, .20, 0)
        # The top of the hair is read in the cut-out itself: a face box is late when he bows or turns.
        a, b, q = int(max(0, x - .7 * h)), int(min(self.W, x + .7 * h)), int(max(0, y - 2.4 * h))
        rows = np.flatnonzero((m[q:int(y + .3 * h), a:b] > 128).sum(1) > .28 * h) if b > a else []
        top = self.k.clamp(q + float(rows[0]) if len(rows) else y - .92 * h, y - 2.2 * h, y - .5 * h)
        if self.crown is not None and 0 <= t - self.lastt < .1 and abs(self.crown - top) < .5 * h:
            top = .86 * self.crown + .14 * top
        self.lastm, self.lastt, self.crown = m, t, top
        got = (im.copy(), m, x, top, h)
        if not off:
            self.good = got
        return got

    def place(self, who, s, t):
        """His picture and mask moved so that the head stands where the scene wants it, whatever the camera did."""
        im, m, x, y, h = who
        W, H, win = self.W, self.H, s["kind"] == "janela"
        u = t - s["start"]
        want = (.112 if win or s["hook"] else .128) * H * (1 + .035 * min(1, u / 4)) * (1 + .05 * (1 - self.k.out(u, .45)) * (s["n"] > 0))
        z = self.k.clamp(want / h, .9, 2.0)
        top = (HOOK_HEAD if s["hook"] else HEAD_TOP + (.012 if win else 0)) * H                 
        ty = top - y * z                                            # y is the top of the hair
        tx = W / 2 - x * z
        lo, hi = W - W * z, 0
        if z >= 1:
            tx = min(max(tx, lo), hi)
        A = np.float32([[z, 0, tx], [0, z, ty]])
        p = cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        k = cv2.warpAffine(m, A, (W, H), flags=cv2.INTER_LINEAR)
        if z > 1.05:
            p = cv2.addWeighted(p, 1.45, cv2.GaussianBlur(p, (0, 0), 1.6), -.45, 0)
        p = cv2.convertScaleAbs(p, alpha=1.10, beta=6)              # stage light is dim against these grounds
        return p, k

    def person(self, bg, im, s, t):
        W, H = self.W, self.H
        p, m = self.place(self.speaker(im, t), s, t)
        if s["kind"] == "janela":
            x0, y0, x1, y1 = .115 * W, .385 * H, .885 * W, .745 * H
            tilt = 0 if self.look == "clara" else (-.012, .012)[s["n"] % 2]
            shape = [(x0, y0 - tilt * W), (x1, y0 + tilt * W), (x1, y1 + tilt * W), (x0, y1 - tilt * W)] if tilt else icons._round(x0, y0, x1 - x0, y1 - y0, .035 * W)
            box = np.zeros((H, W), np.uint8)
            cv2.fillPoly(box, [np.round(np.array(shape) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            bg = self.shadow(bg, box, .012 * W, .016 * W, 4, 5, .35 if self.look == "clara" else .5)
            if self.look == "clara":
                g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None] * .55
                inside = np.broadcast_to(255 * (np.array(self.col["luz"]) * (1 - g) + np.array(self.col["sombra"]) * g), (H, W, 3)).astype(np.uint8)
            else:
                inside = np.full((H, W, 3), self.rgb(("verde", "mostarda", "coral")[s["n"] % 3]), np.uint8)
                c = self.st.canvas()
                for i in range(-3, 12):
                    q = i * .13 * W + (14 * t) % (.13 * W)
                    self.fill(c, [(q, y0 - 40), (q + .05 * W, y0 - 40), (q + .05 * W - .2 * W, y1 + 40), (q - .2 * W, y1 + 40)], "tinta", .10)
                inside = self.k.lay(inside, c)
            bg = cv2.add(self.k.mul(bg, 255 - box), self.k.mul(inside, box))
            c = self.st.canvas()
            self.pen(c, shape, "ouro" if self.look == "clara" else "papel", (.0045 if self.look == "clara" else .014) * W, 1, True)
            bg = self.k.lay(bg, c)
            free = box.copy()                       # the head may leave the window through the top, the body never through the sides
            free[:int(y0 + 12)] = 255
            free[:, :int(x0)] = free[:, int(x1):] = 0
            m = cv2.min(m, free)
        if self.look == "clara":
            bg = self.shadow(bg, m, .006 * W, .010 * W, 4, 6, .30)
        else:
            o = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
            o = cv2.GaussianBlur(o, (0, 0), 1.0)
            if s["kind"] == "janela":
                o = cv2.min(o, free)
            bg = self.shadow(bg, o, .014 * W, .014 * W, 4, 4, .45)
            bg = cv2.add(self.k.mul(bg, 255 - o), self.k.mul(np.full_like(bg, self.rgb("papel")), o))
        return cv2.add(self.k.mul(bg, 255 - m), self.k.mul(p, m))

    # ---- letters

    def line(self, c, under, ln, t, wipe_last=None):
        """One line, letter by letter. c gets only the letters, in full colour from the first instant; under gets their thickness."""
        u, T, px = t - ln["at"], self.st.type[ln["font"]], ln["px"]
        if u < 0:
            return
        text = ln.get("said", ln["text"])
        light = self.look == "clara"
        role = ln.get("role") or (("forte" if ln["strong"] else "tinta") if light else ("forte" if ln["strong"] else "papel"))
        wide = T.width(text, px)
        x0 = ln["x"] - wide / 2 if ln["align"] == "center" else ln["x"]
        col = self.col[role]
        ink = self.st.ink
        for i, (ch, at, _) in enumerate(T.set(text, px)):
            if ch == " ":
                continue
            v = u - (.018 if light else .024) * i
            if v <= 0:
                continue
            mk, ox, oy = T.mask(ch, px)
            bob = 0 if ln["at"] < -5 else .0024 * self.H * math.sin(2.0 * t + .10 * i + ln["y"])      # the line floats as one, the header stands still
            if light:                               # rises from behind its own base line
                p = self.k.out(v, .42)
                M, clip = self.k.matrix(x0 + at, ln["y"] + bob + (1 - p) * 1.15 * px, ox, oy), (0, ln["y"] - 1.2 * px, self.W, ln["y"] + .74 * px)
            else:                                   # pops with a spring, a little turned
                q = self.k.spring(v, 3.0, .50)
                M, clip = self.k.matrix(x0 + at, ln["y"] + bob + (1 - q) * .5 * px, ox, oy, q, q, (1 - q) * (16 if i % 2 else -16)), None
            if not light and under is not None and ln["font"] != "media":
                d = max(3, int(.055 * px))
                edge, ex, ey = T.mask(ch, px, max(3, int(.045 * px)))
                S = M.copy()
                S[:, 2] = M[:, :2] @ np.array([ox - ex, oy - ey]) + M[:, 2]
                for j in (d, d // 2, 0):
                    Q = S.copy()
                    Q[:, 2] += (j, j)
                    ink.c, ink.box = under, None
                    ink.blit(cv2.max(edge, 0 * edge), Q, self.col["tinta"])
                    Q = M.copy()
                    Q[:, 2] += (j, j)
                    ink.blit(mk, Q, self.col["tinta"])
            ink.c, ink.box = c, None
            ink.blit(mk, M, col, 1.0, clip)

    def words(self, s, t):
        """(letters, what stands right under them) of a scene."""
        W, H, light = self.W, self.H, self.look == "clara"
        c, b = self.st.canvas(), self.st.canvas()
        if light and s["kind"] != "final":          # header: the theme, the series and a line that is the progress of the video
            T = self.st.type["media"]
            for k, (text, al) in enumerate(zip(self.st.s["cenas"]["header"], ("left", "right"))):
                px = fit(T, text, .026 * W, .52 * W)
                x = .09 * W if al == "left" else .91 * W - T.width(text, px)
                self.line(c, None, {"text": text, "at": -9, "font": "media", "px": px, "x": x, "y": .1515 * H, "align": "left", "strong": False, "role": "forte" if not k else "cinza"}, t)
            p = self.k.clamp(t / self.st.s["cenas"]["total"])
            self.pen(b, [(.09 * W, .166 * H), (.91 * W, .166 * H)], "ouro", .002 * W, .45)
            self.pen(b, [(.09 * W, .166 * H), ((.09 + .82 * p) * W, .166 * H)], "forte", .004 * W)
            self.dot(b, (.09 + .82 * p) * W, .166 * H, .007 * W, "forte")
        for i, ln in enumerate(s["lines"]):
            u = t - ln["at"]
            if u < 0:
                continue
            if s["kind"] == "janela":
                q = self.k.spring(u, 2.4, .62)
                h, dx = ln["h"], (1 - q) * .10 * W * (1 if i % 2 else -1)
                x0, x1, y = .115 * W + dx, .885 * W + dx, ln["y"]
                if light:
                    self.rr(b, x0 + 3, y - h / 2 + 5, x1 + 3, y + h / 2 + 5, h / 2, "tinta", .10)
                    self.rr(b, x0, y - h / 2, x1, y + h / 2, h / 2, "ouro")
                    self.rr(b, x0 + 2, y - h / 2 + 2, x1 - 2, y + h / 2 - 2, h / 2 - 2, "papel")
                else:
                    self.rr(b, x0 + 6, y - h / 2 + 6, x1 + 6, y + h / 2 + 6, .012 * W, "tinta", .55)
                    self.rr(b, x0, y - h / 2, x1, y + h / 2, .012 * W, "papel")
                self.line(c, None, {**ln, "x": ln["x"] + dx, "role": "tinta"}, t)
                v = self.k.spring(u - .38, 3, .45)
                if v > .02:                         # the mark: done, or refused
                    r, mx = .30 * h * v, x1 - .55 * h
                    role = "tijolo" if ln["no"] and not light else "forte" if light else "verde"
                    self.rr(b, mx - r, y - r, mx + r, y + r, .35 * r, role)
                    w = max(2, .24 * r)
                    if ln["no"]:
                        self.pen(b, [(mx - .4 * r, y - .4 * r), (mx + .4 * r, y + .4 * r)], "papel", w)
                        self.pen(b, [(mx + .4 * r, y - .4 * r), (mx - .4 * r, y + .4 * r)], "papel", w)
                    else:
                        self.pen(b, [(mx - .5 * r, y + .02 * r), (mx - .12 * r, y + .4 * r), (mx + .5 * r, y - .38 * r)], "papel", w)
            else:
                self.line(c, b, ln, t)
        if s["kind"] == "final" and self.st.s["cenas"].get("sign"):
            u = t - s["start"] - .5
            if u > 0:
                T, text = self.st.type["media"], self.st.s["cenas"]["sign"]
                px = fit(T, text, .036 * W, .70 * W)
                wd, y = T.width(text, px), .632 * H
                if not light:
                    self.rr(b, W / 2 - wd / 2 - .03 * W, y - 1.0 * px, W / 2 + wd / 2 + .03 * W, y + 1.0 * px, .008 * W, "tijolo")
                self.line(c, None, {"text": text, "at": s["start"] + .5, "font": "media", "px": px, "x": W / 2, "y": y, "align": "center", "strong": False, "role": "forte" if light else "papel"}, t)
        return c, b

    # ---- drawings, all made of shapes

    def art(self, s, t):
        c, W, H = self.st.canvas(), self.W, self.H
        if not s.get("art"):
            return c
        u, a = t - s["start"], s["art"]
        final = s["kind"] == "final"
        mid, size = (.480 if final else .455) * H, (.225 if final else .195) * H
        getattr(self, "d_" + a, functools.partial(self.d_icone, a))(c, W / 2, mid, size, u, t, s)
        return c

    def d_icone(self, name, c, cx, cy, z, u, t, s):
        """Any icon of the skill on a plate of paper, in parts that spring in."""
        q, r = self.k.spring(u - .05, 2.2, .55), .62 * z
        if q <= .02:
            return
        g = math.radians(-4 + 2 * math.sin(1.3 * t))
        R = np.array([[math.cos(g), math.sin(g)], [-math.sin(g), math.cos(g)]]) * q
        p = (np.array(icons._round(-r, -r * .82, 2 * r, 1.64 * r, .12 * r))) @ R
        self.fill(c, p + (cx + 9, cy + 11), "tinta", .22)
        self.fill(c, p + (cx, cy), "papel")
        self.pen(c, p + (cx, cy), "ouro", .006 * self.W, 1, True)
        self.st.icon(c, name, cx, cy, 1.05 * z, u - .12, t, roles={"a": "tinta" if self.look == "clara" else "petroleo", "b": "papel", "c": "forte" if self.look == "clara" else "tijolo"})

    def d_carro(self, c, cx, cy, z, u, t, s):
        """The car drives in and stops at the workshop, where the gear turns."""
        W, y = self.W, cy + .36 * z
        self.pen(c, [(.10 * W, y), (.90 * W, y)], "ouro", .010 * W)
        go = self.k.out(u, 1.1, 3)
        for i in range(8):
            x = .10 * W + ((i * .11 + .9 * (1 - go)) % .86) * W
            self.pen(c, [(x, y + .05 * z), (x + .05 * W, y + .05 * z)], "papel" if self.look != "clara" else "forte", .006 * W)
        roles = {"a": "tinta" if self.look == "clara" else "mostarda", "b": "papel" if self.look == "clara" else "tinta", "c": "forte" if self.look == "clara" else "papel"}
        self.st.icon(c, "engrenagem", .73 * W, cy - .16 * z, .52 * z * self.k.spring(u - .5, 2, .6), 9, t, roles={**roles, "a": "ouro" if self.look == "clara" else "coral"})
        self.st.icon(c, "carro", (-.25 + .65 * go) * W, cy + .02 * z + 2 * math.sin(26 * t) * (1 - go), .92 * z, 9, .15 * t, roles=roles)

    def d_caminho(self, c, cx, cy, z, u, t, s):
        """A winding road with its stops. The walker reaches the last one at the end of the scene."""
        W = self.W
        v = np.linspace(0, 1, 60)
        p = np.column_stack([(.14 + .72 * v) * W, cy + .30 * z * np.sin(v * 2 * math.pi * 1.25 + .5) - .10 * z * (v - .5)])
        n = max(2, int(60 * self.k.out(u, .5)))
        self.pen(c, p[:n], "papel" if self.look != "clara" else "sombra", .034 * W)
        self.pen(c, p[:n], "ouro", .005 * W, .8)
        go = self.k.smooth(u - .25, max(.8, s["end"] - s["start"] - .7))
        k = max(1, int(59 * go))
        self.pen(c, p[:k + 1], "forte" if self.look == "clara" else "tijolo", .016 * W)
        for q in (0, .33, .66, 1):
            i = int(59 * q)
            if n > i:
                r = .017 * W * (1.25 if go >= q else 1)
                self.dot(c, *p[i], r, "forte" if self.look == "clara" else "tijolo")
                self.dot(c, *p[i], .5 * r, "papel" if go < q else "ouro")
        for name, q, dy in (("casa", 0, -.36), ("curva", .66, .36)):
            i = int(59 * q)
            w = self.k.spring(u - .2 - .5 * q, 2.4, .5)
            if w > .05:
                self.st.icon(c, name, p[i][0], p[i][1] + dy * z, .40 * z * w, 9, t, roles={"a": "tinta" if self.look == "clara" else "mostarda", "b": "papel" if self.look == "clara" else "tinta", "c": "ouro" if self.look == "clara" else "papel"})
        x, y = p[k]
        self.menina(c, x, y - .02 * z, .40 * z, t, go < .99)

    def d_peso(self, c, cx, cy, z, u, t, s):
        """A weight falls on a line, and the line gives way."""
        W, hit = self.W, .30
        fall = min(1, (u / hit) ** 2) if u > 0 else 0
        v = max(0, u - hit)
        sag = (.34 + .10 * math.exp(-4 * v) * math.cos(17 * v)) * z * (u > hit) * self.k.clamp(v / .05) + .012 * z * math.sin(2.2 * t)
        x = np.linspace(.10 * W, .90 * W, 50)
        y0 = cy - .02 * z
        y = y0 + sag * np.exp(-((x - cx) / (.21 * W)) ** 2)
        for q in (.10 * W, .90 * W):
            self.rr(c, q - .012 * W, y0 - .16 * z, q + .012 * W, y0 + .52 * z, .01 * W, "ouro" if self.look == "clara" else "papel")
        self.pen(c, list(zip(x, y)), "forte" if self.look == "clara" else "coral", .014 * W)
        wy = y0 - .30 * z + sag - (1 - fall) * .9 * z
        self.st.icon(c, "peso", cx, wy, .66 * z, 9, .3 * t, roles={"a": "tinta" if self.look == "clara" else "mostarda", "b": "papel" if self.look == "clara" else "tinta", "c": "ouro" if self.look == "clara" else "papel"})
        if 0 < v < .5:
            for i in range(10):
                g = math.radians(200 + 14 * i)
                r = (.30 + .55 * self.k.out(v, .5)) * z
                self.dot(c, cx + r * math.cos(g), wy + .25 * z + .6 * r * math.sin(g), .010 * W * (1 - v / .5), "ouro")

    def d_onda(self, c, cx, cy, z, u, t, s):
        """The voice as a line that follows the real sound of this moment."""
        W, lv = self.W, self.st.level(t)
        x = np.linspace(.12 * W, .88 * W, 90)
        env = np.exp(-((x - cx) / (.23 * W)) ** 2)
        y = cy + (.05 + .40 * lv) * z * env * np.sin((x / W) * 34 - 7 * t) * (.6 + .4 * np.sin((x / W) * 13 + 2 * t))
        self.pen(c, list(zip(x, y)), "forte" if self.look == "clara" else "mostarda", .009 * W)

    def body(self, c, pts, x, y, z, role, flip=1):
        p = np.array(pts, np.float64)
        self.fill(c, np.column_stack([x + flip * p[:, 0] * z, y + p[:, 1] * z]), role)

    def oval(self, c, x, y, rx, ry, role):
        g = np.linspace(0, 2 * math.pi, 28, endpoint=False)
        self.fill(c, np.column_stack([x + rx * np.cos(g), y + ry * np.sin(g)]), role)

    def menina(self, c, x, y, z, t, walk=True):
        """A girl seen from behind under a backpack that is too big for her. (x, y) is the floor, z her height."""
        st = math.sin(9 * t) if walk else 0
        y -= abs(st) * .025 * z
        for k, q in ((-1, st), (1, -st)):
            self.rr(c, x + (k * .10 - .045) * z, y - .24 * z, x + (k * .10 + .045) * z, y - max(0, q) * .07 * z, .02 * z, "pele")
            self.rr(c, x + (k * .10 - .06) * z, y - (.05 + max(0, q) * .07) * z, x + (k * .10 + .06) * z, y - max(0, q) * .07 * z, .02 * z, "tinta")
        self.body(c, [(-.15, -.62), (.15, -.62), (.27, -.18), (-.27, -.18)], x, y, z, "vestido")
        for k in (-1, 1):
            self.st.pen(c, [(x + k * .17 * z, y - .56 * z), (x + k * .29 * z, y - (.36 + .02 * st * k) * z)], self.st.c8("pele"), .075 * z)
            self.oval(c, x + k * .215 * z, y - (.80 + .01 * st) * z, .065 * z, .10 * z, "cabelo")
        self.oval(c, x, y - .83 * z, .165 * z, .17 * z, "cabelo")
        self.pen(c, [(x, y - .99 * z), (x, y - .70 * z)], "tinta", .010 * z, .35)
        for k in (-1, 1):
            self.dot(c, x + k * .19 * z, y - .885 * z, .03 * z, "bolsa")
            self.dot(c, x + k * .16 * z, y - .205 * z, .038 * z, "tinta")
        self.rr(c, x - .23 * z, y - .69 * z, x + .23 * z, y - .21 * z, .09 * z, "bolsa")
        self.pen(c, [(x - .07 * z, y - .69 * z), (x - .07 * z, y - .745 * z), (x + .07 * z, y - .745 * z), (x + .07 * z, y - .69 * z)], "bolsa2", .025 * z)
        self.rr(c, x - .16 * z, y - .43 * z, x + .16 * z, y - .25 * z, .04 * z, "bolsa2")
        self.pen(c, [(x - .19 * z, y - .54 * z), (x + .19 * z, y - .54 * z)], "bolsa2", .016 * z)
        self.rr(c, x - .025 * z, y - .44 * z, x + .025 * z, y - .39 * z, .01 * z, "ouro")

    def d_menina(self, c, cx, cy, z, u, t, s):
        W = self.W
        y = cy + .50 * z
        q = self.k.out(u, .7)
        self.pen(c, [(.10 * W, y), (.90 * W, y)], "ouro", .008 * W)
        for i in range(7):                          # the pavement runs, she walks on the spot
            x = .10 * W + ((i * .125 - .10 * u) % .80) * W
            self.pen(c, [(x, y + .05 * z), (min(.90 * W, x + .05 * W), y + .05 * z)], "ouro", .005 * W, .7)
        self.menina(c, cx - (1 - q) * .55 * W, y, 1.02 * z, t)

    def d_colo(self, c, cx, cy, z, u, t, s):
        """The father from behind: the backpack is now on his back and the girl rests on his shoulder. Light opens behind them."""
        W, q = self.W, self.k.spring(u, 1.8, .7)
        y = cy + .52 * z
        for i in range(16):
            g, w = math.radians(22.5 * i + 5 * t), math.radians(5.5)
            r = (.56 + .02 * math.sin(2 * t + i)) * z * q
            self.fill(c, [(cx + .40 * z * math.cos(g - w), cy + .40 * z * math.sin(g - w)), (cx + r * math.cos(g - .5 * w), cy + r * math.sin(g - .5 * w)), (cx + r * math.cos(g + .5 * w), cy + r * math.sin(g + .5 * w)),
                          (cx + .40 * z * math.cos(g + w), cy + .40 * z * math.sin(g + w))], "ouro" if i % 2 else "papel", .55 if self.look == "clara" else .95)
        self.dot(c, cx, cy, .455 * z * q, "luz" if self.look == "clara" else "mostarda")
        if self.look == "clara":
            self.st.pen(c, self.st.arc(cx, cy, .455 * z * q, 0, 360), self.st.c8("ouro"), .005 * W)
        y += (1 - self.k.out(u, .5)) * .5 * z
        sw = .008 * z * math.sin(2.1 * t)
        for k in (-1, 1):
            self.body(c, [(k * .02, -.36), (k * .17, -.36), (k * .15, 0), (k * .03, 0)], cx, y, z, "calca")
            self.rr(c, cx + (k * .09 - .07) * z, y - .03 * z, cx + (k * .09 + .07) * z, y + .01 * z, .015 * z, "tinta")
        gx, gy = cx + .155 * z + sw, y - .90 * z                    # her legs hang at his side, her head is on his shoulder
        for d in (0, .055):
            self.st.pen(c, [(cx + (.19 + d) * z, y - .52 * z), (cx + (.215 + d) * z + sw, y - .33 * z)], self.st.c8("pele"), .055 * z)
            self.dot(c, cx + (.22 + d) * z + sw, y - .325 * z, .036 * z, "tinta")
        self.body(c, [(.05, -.80), (.27, -.76), (.30, -.50), (.10, -.46)], cx, y, z, "vestido")
        self.body(c, [(-.12, -.80), (.12, -.80), (.215, -.70), (.20, -.33), (-.20, -.33), (-.215, -.70)], cx, y, z, "camisa")
        self.st.pen(c, [(cx - .19 * z, y - .69 * z), (cx - .255 * z, y - .52 * z), (cx - .17 * z, y - .43 * z)], self.st.c8("camisa"), .085 * z)
        self.st.pen(c, [(cx + .19 * z, y - .69 * z), (cx + .275 * z, y - .55 * z), (cx + .19 * z, y - .47 * z)], self.st.c8("camisa"), .085 * z)
        self.dot(c, cx + .185 * z, y - .465 * z, .04 * z, "pele")
        self.rr(c, cx - .045 * z, y - .84 * z, cx + .045 * z, y - .77 * z, .02 * z, "pele")
        self.oval(c, cx - .015 * z, y - .915 * z, .088 * z, .10 * z, "cabelo")
        self.oval(c, gx, gy, .078 * z, .082 * z, "cabelo")
        self.oval(c, gx + .088 * z, gy + .035 * z, .03 * z, .05 * z, "cabelo")
        self.dot(c, gx + .072 * z, gy - .012 * z, .016 * z, "bolsa")
        self.st.pen(c, [(cx + .13 * z, y - .80 * z), (cx - .02 * z, y - .785 * z), (cx - .09 * z, y - .755 * z)], self.st.c8("pele"), .042 * z)
        self.rr(c, cx - .125 * z, y - .70 * z, cx + .125 * z, y - .40 * z, .05 * z, "bolsa")
        self.rr(c, cx - .085 * z, y - .54 * z, cx + .085 * z, y - .43 * z, .025 * z, "bolsa2")
        self.pen(c, [(cx - .10 * z, y - .61 * z), (cx + .10 * z, y - .61 * z)], "bolsa2", .012 * z)

    # ---- the change of scene

    def wipe(self, t):
        """Canvas that covers everything at the middle of a change of scene, or None."""
        s = next((s for s in self.sc if s["n"] and s["kind"] != "segue" and abs(t - s["start"]) < WIPE), None)
        if not s:
            return None
        W, H, u, light, c = self.W, self.H, t - s["start"], self.look == "clara", self.st.canvas()
        kind = s["n"] % 3
        n = (7, 6, 9)[kind]
        roles = ("papel", "luz", "fundo") if light else ("mostarda", "tijolo", "creme", "verde", "coral", "petroleo")
        for i in range(n):
            lag = .055 * (i / (n - 1) if kind != 2 else self.k.rnd(i, s["n"]))
            a, b = (self.k.smooth(v, WIPE - .06) for v in (u + WIPE - lag, u - lag))
            if a <= 0 or b >= 1:
                continue
            r = roles[i % len(roles)]
            if kind == 0:                           # columns that fall through
                x0, x1, d = W * i / n, W * (i + 1) / n + 1, 1 if light and i % 2 else 0
                y0, y1 = (H * b, H * a) if not d else (H * (1 - a), H * (1 - b))
                q = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            elif kind == 1:                         # slanted bands that cross
                L, sl, x = H / n, .30 * W, i % 2
                y0, y1 = i * L * 1.36 - .18 * H, (i + 1) * L * 1.36 - .18 * H + 1
                xa, xb = (-.05 * W + 1.1 * W * b, -.05 * W + 1.1 * W * a) if not x else (1.05 * W - 1.1 * W * a, 1.05 * W - 1.1 * W * b)
                v = lambda x_: -sl * (x_ / W - .5)  # noqa: E731, B023
                q = [(xa, y0 + v(xa)), (xb, y0 + v(xb)), (xb, y1 + v(xb)), (xa, y1 + v(xa))]
            else:                                   # blinds
                y0, y1 = H * i / n, H * (i + 1) / n + 1
                xa, xb = (W * b, W * a) if i % 2 else (W * (1 - a), W * (1 - b))
                q = [(xa, y0), (xb, y0), (xb, y1), (xa, y1)]
            self.fill(c, q, r)
            if light:
                self.pen(c, q, "ouro", .003 * W, .8, True)
        return c

    def bare_contrast(self):
        """{scene: worst contrast of its lines against the ground alone}. The outline does not count, as the user asked on 2026-12-24."""
        import readable
        res = {}
        for s in self.sc:
            if s["kind"] == "janela" or not s["lines"]:
                continue
            for t in (s["start"], (s["start"] + s["end"]) / 2, s["end"]):
                L = readable.luminance(self.ground(s, t))
                for ln in s["lines"]:
                    w = self.st.type[ln["font"]].width(ln["said"], ln["px"])
                    z = L[int(ln["y"] - .5 * ln["px"]):int(ln["y"] + .5 * ln["px"]), int(max(0, ln["x"] - w / 2)):int(ln["x"] + w / 2)]
                    role = ("forte" if ln["strong"] else "tinta") if self.look == "clara" else ("forte" if ln["strong"] else "papel")
                    me = float(readable.luminance(np.array(self.rgb(role), np.uint8)))
                    for g in np.percentile(z, (3, 97)):
                        res[s["n"]] = min(res.get(s["n"], 99), (max(me, g) + .05) / (min(me, g) + .05))
        return res

    # ---- one frame

    def at(self, t):
        return next((s for s in reversed(self.sc) if s["start"] <= t), self.sc[0])

    def letters(self, t):
        """Only the letters that can be seen now: what the gate measures."""
        c, w = self.words(self.at(t), t)[0], self.wipe(t)
        if w is not None:
            c = cv2.multiply(c, cv2.merge([255 - w[:, :, 3]] * 4), scale=1 / 255)
        return c

    def ink(self, t):
        """Everything drawn on the ground, for the measure of movement."""
        s = self.at(t)
        c, b = self.words(s, t)
        return cv2.max(cv2.max(c[:, :, 3], b[:, :, 3]), self.art(s, t)[:, :, 3])

    def frame(self, im, t):
        s = self.at(t)
        bg = self.ground(s, t)
        if s["kind"] in ("rosto", "segue", "janela"):
            bg = self.person(bg, im, s, t)
        elif s["kind"] == "final" and self.look != "clara":
            bg = self.k.mul(bg, np.full((self.H, self.W), 235, np.uint8))
        if s["kind"] != "final" or self.look == "clara":
            bg = self.foot(bg, t, s["kind"] != "final")
        else:
            bg = self.foot(bg, t, False)
        if s.get("art"):
            c = self.art(s, t)
            bg = self.k.lay(self.shadow(bg, c[:, :, 3], .010 * self.W, .012 * self.W, 4, 4, .28), c)
        c, b = self.words(s, t)
        bg = self.k.lay(self.k.lay(bg, b), c)
        w = self.wipe(t)
        return bg if w is None else self.k.lay(bg, w)
