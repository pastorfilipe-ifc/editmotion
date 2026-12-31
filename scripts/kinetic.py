"""Kinetic engine: draws title, giant words, cards and closing frame by frame, letter by letter, over and behind the speaker.

motion.build() decides words, sizes, places and times and writes them to a .kinetic.json beside the ASS. This file turns that into
pictures: springs, real motion blur, shapes that react to the word, depth with the speaker cut out, freeze, macro and transitions.
Everything is a function of the time, so the same plan always gives the same video. Nothing is downloaded: shapes and scenes are drawn here.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cenas
import icons
from common import FONTS, THREADS, hex_rgb, log, read_json, write_json

MODEL = Path(__file__).resolve().parent.parent / "models" / "modnet.onnx"
TAU = 2 * math.pi

# The movement of each family. moves: one per giant word, in turns. enter/exit: letters. back: behind the speaker. front: before him.
# fx: what happens to the picture. wipe: how cards open. mark: ground of the strong line. idle: what never stops moving.
SIGN = {
    "livre": {"moves": [("salto", "cai", ["barras"], ["tracos"], ["soco"]), ("mascara", "sobe", ["raios"], [], ["rgb"]), ("impacto", "zoom", ["eco"], ["particulas"], ["tremor"])],
              "hook": ("salto", "cai", ["barras"]), "wipe": "laminas", "mark": "caixa", "idle": "onda", "stagger": .026},
    "serifa-dourada": {"moves": [("escrita", "esvai", ["disco"], ["rabisco"], []), ("mascara", "sobe", ["aneis"], ["poeira"], []), ("escrita", "esvai", ["feixes"], ["rabisco"], ["macro"])],
                       "hook": ("escrita", "esvai", ["disco", "aneis"]), "wipe": "iris", "mark": "traco", "idle": "flutua", "stagger": .032},
    "duas-vozes": {"moves": [("mascara", "sobe", ["feixes"], ["moldura"], []), ("foco", "esvai", ["disco"], [], []), ("mascara", "sobe", ["eco"], ["moldura"], ["macro"])],
                   "hook": ("mascara", "sobe", ["feixes"]), "wipe": "cortina", "mark": "cor", "idle": "flutua", "stagger": .035},
    "brilho-noturno": {"moves": [("neon", "esvai", ["aneis"], [], []), ("neon", "zoom", ["feixes"], ["poeira"], ["rgb"]), ("neon", "esvai", ["grade"], ["moldura"], [])],
                       "hook": ("neon", "zoom", ["aneis"]), "wipe": "iris", "mark": "brilho", "idle": "pulsa", "stagger": .03, "glow": .60, "dark": .66},
    "bloco-amarelo": {"moves": [("queda", "cai", ["barras"], ["particulas"], ["tremor"]), ("impacto", "zoom", ["raios"], [], ["congela"]), ("queda", "cai", ["disco"], ["particulas"], ["tremor"])],
                      "hook": ("queda", "cai", ["barras"]), "wipe": "persiana", "mark": "caixa", "idle": "firme", "stagger": .034},
    "contorno-cinema": {"moves": [("contorno", "zoom", ["grade"], [], ["silhueta"]), ("contorno", "sobe", ["eco"], ["moldura"], []), ("contorno", "zoom", ["raios"], ["tracos"], ["congela"])],
                        "hook": ("contorno", "zoom", ["grade"]), "wipe": "zoom", "mark": "cor", "idle": "flutua", "stagger": .03},
    "papel-rasgado": {"moves": [("tapa", "cai", ["raios"], [], []), ("tapa", "cai", ["disco"], ["rabisco"], ["congela"]), ("tapa", "chicote", ["barras"], [], ["soco"])],
                      "hook": ("tapa", "cai", ["raios"]), "wipe": "rasgo", "mark": "papel", "idle": "ferve", "stagger": .05},
    "nota-a-mao": {"moves": [("escrita", "esvai", ["disco"], ["rabisco", "faiscas"], []), ("salto", "cai", ["rabisco_grande"], ["faiscas"], []), ("escrita", "esvai", ["raios"], ["rabisco"], ["congela"])],
                   "hook": ("escrita", "esvai", ["rabisco_grande"]), "wipe": "iris", "mark": "traco", "idle": "ferve", "stagger": .036},
    "faixa-vermelha": {"moves": [("chicote", "chicote", ["barras", "onda"], [], ["soco"]), ("mascara", "sobe", ["onda"], ["moldura"], ["rgb"]), ("impacto", "chicote", ["barras"], ["tracos"], ["tremor"])],
                       "hook": ("chicote", "chicote", ["barras"]), "wipe": "laminas", "mark": "caixa", "idle": "firme", "stagger": .018},
    "caixa-cobalto": {"moves": [("vira", "vira", ["aneis", "moldura"], [], []), ("mascara", "sobe", ["grade"], ["moldura"], []), ("vira", "vira", ["disco"], ["poeira"], ["macro"])],
                      "hook": ("vira", "vira", ["grade", "aneis"]), "wipe": "persiana", "mark": "caixa", "idle": "flutua", "stagger": .028},
    "soco-pb": {"moves": [("impacto", "zoom", ["raios"], ["tracos"], ["rgb", "tremor"]), ("impacto", "chicote", ["eco"], ["particulas"], ["macro"]), ("queda", "cai", ["barras"], ["tracos"], ["congela"])],
                "hook": ("impacto", "zoom", ["raios"]), "wipe": "zoom", "mark": "caixa", "idle": "firme", "stagger": .012},
    "cine-turquesa": {"moves": [("foco", "esvai", ["feixes"], ["cinema"], []), ("mascara", "sobe", ["disco"], ["cinema"], ["macro"]), ("foco", "esvai", ["aneis"], ["cinema", "poeira"], [])],
                      "hook": ("foco", "esvai", ["feixes"]), "wipe": "cortina", "mark": "cor", "idle": "flutua", "stagger": .04},
    "cinetica-pastel": {"moves": [("chicote", "chicote", ["eco"], ["particulas"], []), ("salto", "cai", ["disco"], ["faiscas"], ["soco"]), ("vira", "chicote", ["barras"], [], [])],
                        "hook": ("chicote", "chicote", ["disco"]), "wipe": "laminas", "mark": "cor", "idle": "onda", "stagger": .022, "tilt": -5},
    "contagem-neon": {"moves": [("pixel", "pixel", ["grade", "onda"], [], ["rgb"]), ("pixel", "pixel", ["barras"], ["moldura"], ["tremor"]), ("impacto", "pixel", ["onda"], ["particulas"], ["congela"])],
                      "hook": ("pixel", "pixel", ["grade"]), "wipe": "pixel", "mark": "caixa", "idle": "firme", "stagger": .02, "final": "pixel"},
    "pb-rubro": {"moves": [("mascara", "sobe", ["disco"], [], ["rgb"]), ("impacto", "zoom", ["eco"], ["tracos"], ["tremor"]), ("mascara", "sobe", ["raios"], ["poeira"], ["macro"])],
                 "hook": ("mascara", "sobe", ["disco"]), "wipe": "iris", "mark": "cor", "idle": "flutua", "stagger": .03},
    "palco-papel": {"moves": [("salto", "esvai", ["pontos"], [], []), ("mascara", "sobe", ["pontos"], ["rabisco"], []), ("escrita", "esvai", ["pontos"], [], ["macro"])],
                    "hook": ("salto", "esvai", ["pontos"]), "wipe": "palco", "mark": "palco", "idle": "firme", "stagger": .02},
    "luz-marfim": {"moves": [("mascara", "esvai", [], [], [])], "hook": ("mascara", "esvai", []), "wipe": "laminas", "mark": "cena", "idle": "flutua", "stagger": .018},
    "faixas-retro": {"moves": [("salto", "esvai", [], [], [])], "hook": ("salto", "esvai", []), "wipe": "laminas", "mark": "cena", "idle": "flutua", "stagger": .024},
    "moldura": {"moves": [("vira", "sobe", ["aneis"], ["moldura"], []), ("mascara", "sobe", ["disco"], ["moldura"], []), ("contorno", "esvai", ["feixes"], ["poeira"], ["silhueta"])],
                "hook": ("mascara", "sobe", ["aneis"]), "wipe": "cortina", "mark": "caixa", "idle": "flutua", "stagger": .034},
}
LAND = {"impacto": .13, "queda": .21, "tapa": .12, "chicote": .16, "salto": .10}         # when the letters hit, for sound and shake
EXIT = .30


def sign(style):
    return SIGN.get((style.get("recipe") or {}).get("familia", "livre"), SIGN["livre"])


def move_of(style, n):
    m = sign(style)["moves"]
    return dict(zip(("enter", "exit", "back", "front", "fx"), m[n % len(m)]))


# ---------------------------------------------------------------- time

def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def out(u, d, k=4):
    return 1 - (1 - clamp(u / d)) ** k


def into(u, d, k=3):
    return clamp(u / d) ** k


def smooth(u, d):
    x = clamp(u / d)
    return x * x * (3 - 2 * x)


def spring(u, f=2.8, z=.52):
    """From 0 to 1 with overshoot, like a mass on a spring."""
    if u <= 0:
        return 0.0
    w, d = TAU * f, math.sqrt(1 - z * z)
    return 1 - math.exp(-z * w * u) * (math.cos(w * d * u) + z / d * math.sin(w * d * u))


def bounce(u, d):
    """Falls, hits, and bounces twice. 0 at the top, 1 on the ground."""
    x = clamp(u / d)
    for a, b, c in ((.5, 0, 0), (.78, .5, .16), (.93, .78, .045), (1.0, .93, .012)):
        if x < a:
            m = (a + b) / 2
            return (x / .5) ** 2 if a == .5 else 1 - c * (1 - ((x - m) / (a - m)) ** 2)
    return 1.0


def rnd(*k):
    """A number from 0 to 1 that depends only on its key."""
    x = math.sin(sum((v + 1.37) * p for v, p in zip(k, (12.9898, 78.233, 37.719, 4.581)))) * 43758.5453
    return x - math.floor(x)


# ---------------------------------------------------------------- letters

class Type:
    """Letters of one font as masks, with the pairs kerned."""
    _all = {}

    def __new__(cls, path):
        if path not in cls._all:
            cls._all[path] = o = super().__new__(cls)
            o.path, o.fonts, o.masks, o.sets = str(path), {}, {}, {}
        return cls._all[path]

    def font(self, px):
        if px not in self.fonts:
            self.fonts[px] = ImageFont.truetype(self.path, px)
        return self.fonts[px]

    def width(self, t, px):
        return self.font(px).getlength(t)

    def ink(self, t, px):
        """Top and bottom of the drawn letters against the base line (top is negative)."""
        b = self.font(px).getbbox(t, anchor="ls")
        return b[1], b[3]

    def set(self, t, px):
        """(letter, centre, advance) from the start of the line."""
        if (t, px) not in self.sets:
            f, res = self.font(px), []
            for i, c in enumerate(t):
                b = f.getlength(t[:i + 1])
                w = f.getlength(c)
                res.append((c, b - w / 2, w))
            self.sets[t, px] = res
        return self.sets[t, px]

    def mask(self, c, px, line=0):
        """(mask, x, y): x, y is the middle of the letter on the middle of the capitals. line > 0 gives only the contour."""
        k = (c, px, line)
        if k not in self.masks:
            f, p = self.font(px), int(.45 * px) + 2 * line + 3
            w = int(f.getlength(c)) + 2 * p
            cap = -f.getbbox("H", anchor="ls")[1]
            im = Image.new("L", (w, int(1.5 * px) + 2 * p))
            base = p + int(1.05 * px)
            d = ImageDraw.Draw(im)
            d.text((p, base), c, font=f, fill=255, anchor="ls", stroke_width=line)
            m = np.asarray(im, np.uint8)
            if line:
                im = Image.new("L", im.size)
                ImageDraw.Draw(im).text((p, base), c, font=f, fill=255, anchor="ls")
                m = cv2.subtract(m, np.asarray(im, np.uint8))
            self.masks[k] = (m, p + f.getlength(c) / 2, base - cap / 2)
        return self.masks[k]

    def strip(self, t, px, line):
        """A whole word as one mask, for the rows that repeat it."""
        k = ("strip", t, px, line)
        if k not in self.masks:
            f = self.font(px)
            im = Image.new("L", (int(f.getlength(t)) + 2 * line + 2, int(1.35 * px)))
            at = (line, int(1.05 * px))
            ImageDraw.Draw(im).text(at, t, font=f, fill=255, anchor="ls", stroke_width=line)
            hole = Image.new("L", im.size)
            ImageDraw.Draw(hole).text(at, t, font=f, fill=255, anchor="ls")
            self.masks[k] = cv2.subtract(np.asarray(im, np.uint8), np.asarray(hole, np.uint8)) if line else np.asarray(im, np.uint8)
        return self.masks[k]


class Ink:
    """Canvas for letters, that knows which part of it was touched."""

    def __init__(self, W, H):
        self.W, self.H, self.c = W, H, np.zeros((H, W, 4), np.uint8)
        self.box = None

    def wipe(self):
        if self.box:
            x0, y0, x1, y1 = self.box
            self.c[y0:y1, x0:x1] = 0
        self.box = None

    def blit(self, m, M, col, a=1.0, clip=None, edge=None):
        """A mask through the 2x3 matrix M, in one colour. clip: rectangle. edge: (x, soft), only what is left of x shows."""
        h, w = m.shape
        p = M[:, :2] @ np.array([[0, w, 0, w], [0, 0, h, h]], np.float64) + M[:, 2:]
        lim = clip or (0, 0, self.W, self.H)
        x0, y0 = max(0, int(p[0].min()), int(lim[0])), max(0, int(p[1].min()), int(lim[1]))
        x1, y1 = min(self.W, int(p[0].max()) + 2, int(lim[2])), min(self.H, int(p[1].max()) + 2, int(lim[3]))
        if x1 - x0 < 2 or y1 - y0 < 2 or a <= .004:
            return
        A = M.copy()
        A[:, 2] -= (x0, y0)
        r = cv2.warpAffine(m, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        if edge:
            ramp = np.clip((edge[0] - np.arange(x0, x1, dtype=np.float32)) / edge[1], 0, 1)
            r = cv2.multiply(r, np.repeat((255 * ramp).astype(np.uint8)[None], y1 - y0, 0), scale=1 / 255)
        if a < .996:
            r = cv2.convertScaleAbs(r, alpha=a)
        q = self.c[y0:y1, x0:x1]
        new = cv2.merge([cv2.convertScaleAbs(r, alpha=v) for v in col] + [r])
        q[:] = cv2.add(cv2.multiply(q, cv2.merge([255 - r] * 4), scale=1 / 255), new)
        b = self.box
        self.box = (x0, y0, x1, y1) if not b else (min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1))


def matrix(x, y, ox, oy, sx=1.0, sy=1.0, rot=0.0, shear=0.0):
    """Letter centre (ox, oy) goes to (x, y), scaled, leaning and turned (degrees, clockwise)."""
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    a = np.array([[c * sx, (-s + c * -shear) * sy], [s * sx, (c + s * -shear) * sy]])
    return np.column_stack([a, np.array([x, y]) - a @ np.array([ox, oy])])


def enter(kind, u, i, n, px, W, seed):
    """State of one letter u seconds after its turn: dx, dy, sx, sy, rot, shear, alpha."""
    side = -1 if seed % 2 else 1
    if kind == "salto":
        s = spring(u, 3.0, .46)
        return 0, (1 - s) * .55 * px, s, s, (1 - s) * (34 if i % 2 else -34), 0, clamp(u / .05)
    if kind in ("mascara", "escrita"):
        p = out(u, .50)
        return 0, (1 - p) * 1.25 * px if kind == "mascara" else 0, 1, 1, (1 - p) * 9 if kind == "mascara" else 0, 0, 1 if u > 0 else 0
    if kind == "queda":
        p = bounce(u, .46)
        hit = math.exp(-14 * (u - .23)) * (u > .23)
        return 0, -(1 - p) * 2.6 * px, 1 + .16 * hit, 1 - .22 * hit, (1 - out(u, .5)) * (14 * rnd(i, seed) - 7), 0, clamp(u / .05)
    if kind == "chicote":
        s = spring(u, 2.5, .60)
        return (1 - s) * side * 1.05 * W, 0, 1, 1, 0, (1 - s) * side * -1.1, clamp(u / .03)
    if kind == "impacto":
        p = clamp(u / .13) ** 2
        v = max(0, u - .13)
        s = 3.4 - 2.4 * p + (.07 * math.exp(-11 * v) * math.cos(46 * v) if v else 0)
        return 0, 0, s, s, 0, 0, clamp(p * 1.5)
    if kind == "tapa":
        p = out(u, .16, 3)
        v = max(0, u - .12)
        s = 1.9 - .9 * p + .05 * math.exp(-13 * v) * math.sin(50 * v)
        return (1 - p) * side * .6 * px, -(1 - p) * .9 * px, s, s, (1 - p) * side * 26, 0, clamp(u / .04)
    if kind == "vira":
        s = spring(u, 2.4, .48)
        return 0, (1 - s) * -.35 * px, .75 + .25 * s, s, 0, (1 - s) * .5, clamp(u / .04)
    if kind == "foco":
        p = out(u, .75, 3)
        return (i - (n - 1) / 2) * (1 - p) * .16 * px, 0, 1 + .22 * (1 - p), 1 + .22 * (1 - p), 0, 0, p
    if kind == "neon":
        k = int(u * 24)
        lit = 1.0 if u > .42 else (1.0 if rnd(k, i, seed) < .25 + 1.7 * u else .10)
        return 0, 0, 1, 1, 0, 0, lit if u > 0 else 0
    return 0, 0, 1, 1, 0, 0, 1.0 if u >= 0 else 0        # contorno and pixel are drawn in their own way


def leave(kind, v, i, n, px, W, seed):
    """The same, v seconds after the letter began to leave."""
    if v <= 0 or kind == "nada":
        return 0, 0, 1, 1, 0, 0, 1
    side = 1 if seed % 2 else -1
    if kind == "sobe":
        return 0, -into(v, .24) * 1.3 * px, 1, 1, 0, 0, 1
    if kind == "cai":
        return (rnd(i, seed, 3) - .5) * 260 * v, 5200 * v * v - 260 * v, 1, 1, (rnd(i, seed) - .5) * 420 * v, 0, 1 - clamp((v - .16) / .1)
    if kind == "chicote":
        p = into(v, .2)
        return p * side * 1.2 * W, 0, 1, 1, 0, -p * side, 1
    if kind == "vira":
        p = into(v, .2, 2)
        return 0, p * .3 * px, 1, max(.02, 1 - p), 0, -.5 * p, 1 - into(v, .22, 6)
    if kind == "zoom":
        return 0, 0, 1, 1, 0, 0, 1 - into(v, .24, 2)        # the whole block flies through the camera, see block()
    return 0, 0, 1, 1, 0, 0, 1 - smooth(v, .24)             # esvai, pixel


# ---------------------------------------------------------------- the speaker

class Speaker:
    """Cuts the speaker out of a frame. Says no when the cut would not be clean, and then nothing goes behind him."""

    def __init__(self, on=True):
        self.net = None
        self.last = None
        if on and MODEL.is_file():
            try:
                import onnxruntime as ort
                o = ort.SessionOptions()
                o.intra_op_num_threads, o.enable_cpu_mem_arena, o.log_severity_level = int(THREADS), False, 3
                self.net = ort.InferenceSession(str(MODEL), o, providers=["CPUExecutionProvider"])
            except Exception as e:      # an old environment without onnxruntime still gets every other effect
                log("no cut-out of the speaker:", str(e)[:100])

    def cut(self, im, face):
        """uint8 mask of the person that owns the face (pixels), or None."""
        if self.net is None or face is None:
            return None
        h, w = im.shape[:2]
        L = 384
        sw, sh = (max(32, round(v * L / h / 32) * 32) for v in (w, h))
        x = (cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        a = self.net.run(None, {self.net.get_inputs()[0].name: x})[0][0, 0]
        core = cv2.erode((a > .55).astype(np.uint8), np.ones((3, 3), np.uint8))      # thin bridges to a guitar or a stand are cut
        n, lab = cv2.connectedComponents(core)
        fx0, fy0, fx1, fy1 = (int(clamp(v / s, 0, 1) * (z - 1)) for v, s, z in zip(face, (w, h, w, h), (sw, sh, sw, sh)))
        inner = lab[fy0:fy1 + 1, fx0:fx1 + 1]
        ids = np.bincount(inner.ravel(), minlength=n)
        who = int(ids[1:].argmax()) + 1 if n > 1 else 0
        if not who or ids[who] < .66 * inner.size:
            return None
        keep = cv2.dilate((lab == who).astype(np.uint8), np.ones((9, 9), np.uint8))
        a = np.clip((a * keep - .08) / .84, 0, 1)
        m = (cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR) * 255).astype(np.uint8)
        if self.last is not None:           # a little of the frame before, against flicker at the edge
            m = cv2.addWeighted(m, .78, self.last, .22, 0)
        self.last = m
        return m


def whole(m, face, crown=.60):
    """Is he all there? Black hair or a black shirt on a black stage is often lost: a face with no hair, or a chest with holes.
    crown: how much of the hair is asked for. An outline drawn around him asks for .90, since it shows every bite. Measured on eight real videos."""
    if m is None or face is None:
        return False
    x0, y0, x1, y1 = face
    w, h = x1 - x0, y1 - y0

    def share(a, b, c, d):
        z = m[max(0, int(b)):max(0, int(d)), max(0, int(a)):max(0, int(c))]
        return float(z.mean()) / 255 if z.size else 1.0             # out of the picture: nothing to miss
    side = max(share(x0 - .30 * w, y0 - .05 * h, x0, y0 + .25 * h), share(x1, y0 - .05 * h, x1 + .30 * w, y0 + .25 * h))      # hair beside the forehead, not only a tuft on top
    return side >= .15 and share(x0 + .15 * w, y0 - .20 * h, x1 - .15 * w, y0) >= crown and share(x0 - .30 * w, y1 + .50 * h, x1 + .30 * w, y1 + 1.40 * h) >= .90


# ---------------------------------------------------------------- pictures

def mul(im, k):
    """Image times a mask (uint8, one channel)."""
    return cv2.multiply(im, cv2.merge([k, k, k]), scale=1 / 255)


def lay(im, c):
    """A premultiplied BGRA uint8 canvas over an image."""
    return cv2.add(mul(im, 255 - c[:, :, 3]), c[:, :, :3])


def soft(im, k, s):
    """Cheap wide blur at 1/k of the size."""
    h, w = im.shape[:2]
    q = cv2.GaussianBlur(cv2.resize(im, (w // k, h // k), interpolation=cv2.INTER_AREA), (0, 0), s)
    return cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)


def zoomed(im, z, cx, cy, dx=0.0, dy=0.0, rot=0.0):
    h, w = im.shape[:2]
    M = cv2.getRotationMatrix2D((cx, cy), rot, z)
    M[:, 2] += (dx, dy)
    return cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def shifted(m, dx, dy):
    return cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)


def polys(path):
    """The shapes of a libass path as (points, is_hole)."""
    res = []
    for part in path.split("m ")[1:]:
        v = [float(x) for x in part.replace("l", " ").split()]
        p = np.array(v, np.float32).reshape(-1, 2)
        if len(p) > 2:
            area = float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum())
            if abs(area) > 1:
                res.append((p, area < 0))
    return res


class Stage:
    """Everything needed to draw the graphics of one video."""

    def __init__(self, spec, voice=None, matte=True):
        self.s, self.W, self.H, self.F = spec, spec["W"], spec["H"], spec["fps"]
        self.voice = voice if voice is not None else np.zeros(1, np.float32)
        self.type = {k: Type(v) for k, v in spec["fonts"].items()}
        self.col = {k: tuple(v / 255 for v in hex_rgb(c)[::-1]) for k, c in spec["colors"].items()}
        self.col["deep"] = tuple(.40 * a + .60 * b for a, b in zip(self.col["accent"], self.col["ink"]))   # ground for letters in the accent colour
        self.sg = SIGN.get(spec["family"], SIGN["livre"])
        self.pace = 1.9 if self.sg["idle"] in ("flutua", "pulsa") else 1.0      # calm letters: the shapes behind them run faster
        self.ink = Ink(self.W, self.H)
        self.sp = Speaker(matte)
        self.held, self.memo, self.good = {}, {}, None
        self.side = ThreadPoolExecutor(1)           # the cut-out runs while the letters are drawn
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        d = np.sqrt(((xx - self.W / 2) / (.72 * self.W)) ** 2 + ((yy - self.H / 2) / (.72 * self.H)) ** 2)
        self.vig = (255 * np.clip(1.12 - .62 * d ** 2.2, .2, 1)).astype(np.uint8)
        g = np.random.default_rng(3).normal(0, 1, (self.H + 64, self.W + 64)).astype(np.float32)
        self.noise = np.clip(128 + 15 * g, 0, 255).astype(np.uint8)
        faces = [f for f in spec.get("faces", [])]
        self.ft = np.array([f[0] for f in faces]) if faces else None
        self.fb = np.array([f[1:] for f in faces]) if faces else None
        self.quadro = cenas.Quadro(self) if spec["family"] in cenas.FAMILIES else None      # these families compose the whole frame

    # ---- helpers

    def face(self, t, near=False):
        """The face at t in pixels, or None when it was not seen near this moment. near: also between two sightings up to 3 s apart, when he only looked down."""
        if self.ft is None:
            return None
        i = int(np.abs(self.ft - t).argmin())
        if abs(self.ft[i] - t) > .5:
            a, b = self.ft[self.ft < t], self.ft[self.ft > t]
            if not (near and len(a) and len(b) and b[0] - a[-1] <= 3):
                return None
        return [float(np.interp(t, self.ft, self.fb[:, k])) * (self.W, self.H)[k % 2] for k in range(4)]

    def head(self, t, box=None):
        f = self.face(t, True)
        if f:
            return (f[0] + f[2]) / 2, (f[1] + f[3]) / 2, f[3] - f[1]
        return self.W / 2, (box[1] + box[3]) / 2 if box else .4 * self.H, .1 * self.H

    def level(self, t):
        """How loud the voice is, 0 to 1."""
        i = t * self.F
        return float(np.interp(i, np.arange(len(self.voice)), self.voice))

    def c8(self, role, a=1.0):
        return tuple(int(255 * a * v) for v in (*self.col[role], 1))

    def canvas(self):
        return np.zeros((self.H, self.W, 4), np.uint8)

    @staticmethod
    def fill(c, pts, col):
        cv2.fillPoly(c, [np.round(np.asarray(pts, np.float64) * 16).astype(np.int32)], col, cv2.LINE_AA, 4)

    @staticmethod
    def pen(c, pts, col, w, closed=False):
        if len(pts) > 1:
            cv2.polylines(c, [np.round(np.asarray(pts, np.float64) * 16).astype(np.int32)], closed, col, max(1, int(round(w))), cv2.LINE_AA, 4)

    def stamp(self, c, m, x, y, col):
        """A mask at a place of a uint8 canvas. col is premultiplied."""
        h, w = m.shape
        x, y = int(round(x)), int(round(y))
        a, b, p, q = max(0, x), max(0, y), min(self.W, x + w), min(self.H, y + h)
        if p <= a or q <= b:
            return
        k = m[b - y:q - y, a - x:p - x]
        z = c[b:q, a:p]
        new = cv2.merge([cv2.convertScaleAbs(k, alpha=v / 255) for v in col])
        z[:] = cv2.add(cv2.multiply(z, cv2.merge([255 - k] * 4), scale=1 / 255), new)

    # ---- shapes. u: seconds since the word. left: seconds until it goes. All of them keep moving while they are there

    def gone(self, left, d=.26):
        return 1 - out(d - left, d, 3) if left < d else 1.0

    def barras(self, c, it, t, u, left):
        x0, y0, x1, y1 = it["box"]
        h, W, g = max(y1 - y0, .12 * self.H), self.W, 1 - self.gone(left)       # a short word still gets strong bars
        y0 = (y0 + y1 - h) / 2
        # Letters without a box run over the wide bars and are always light, so these stay dark. The bright ones pass above and below the text.
        rows = ((-.34, .30, "ink", 1, .92), (.02, .50, "deep", -1, 1), (.55, .30, "ink", 1, .92), (.93, .10, "accent", -1, 1), (-.52, .07, "accent", -1, 1))
        for i, (y, k, colour, way, a) in enumerate(rows):
            p = out(u - .045 * i, .42) - g
            if p <= 0:
                continue
            yy, hh, lean = y0 + (y + .12) * h, k * h, .30 * k * h
            wide = (W + 2 * lean) * p
            slide = way * (18 + 9 * i) * u
            a0, a1 = (-lean, -lean + wide) if way > 0 else (W + lean - wide, W + lean)
            self.fill(c, [(a0 + slide * (a0 > 0) + lean, yy), (a1 + slide * (a1 < W) + lean, yy), (a1 + slide * (a1 < W) - lean, yy + hh), (a0 + slide * (a0 > 0) - lean, yy + hh)], self.c8(colour, a))
            tone = tuple(int(255 * a * (.86 * v + .14 * w)) for v, w in zip(self.col[colour], self.col["accent"])) + (int(255 * a),)
            if p > .9 and k > .15:                  # stripes of light that run along the wide bars
                for j in range(5):
                    q = (j / 5 + way * (.32 + .1 * i) * t) % 1 * (W + 4 * hh) - 2 * hh
                    self.fill(c, [(q + .5 * hh, yy), (q + 1.0 * hh, yy), (q + .3 * hh, yy + hh), (q - .2 * hh, yy + hh)], tone)

    def raios(self, c, it, t, u, left):
        cx, cy, _ = self.head(t, it["box"])
        k, R, n = spring(u, 2.0, .6) * self.gone(left), 1.25 * self.H, 14
        turn = 26 * t
        for i in range(n):
            a, w = math.radians(turn + 360 * i / n), math.radians(360 / n * .27) * k
            self.fill(c, [(cx, cy), (cx + R * math.cos(a - w), cy + R * math.sin(a - w)), (cx + R * math.cos(a + w), cy + R * math.sin(a + w))], self.c8("deep", .82 if i % 2 else .62))

    def disco(self, c, it, t, u, left):
        cx, cy, h = self.head(t, it["box"])
        r = min(.46 * self.W, 2.2 * h) * spring(u, 1.7, .5) * self.gone(left) * (1 + .05 * self.level(t))
        if r < 2:
            return
        cy -= .1 * h
        cv2.circle(c, (int(cx * 16), int(cy * 16)), int(r * 16), self.c8("deep"), -1, cv2.LINE_AA, 4)
        for k, w, colour in ((1.13, .012, "accent"), (1.27, .005, "paper")):
            q = r * (1 + (k - 1) * spring(u - .10, 1.8, .42))
            self.pen(c, self.arc(cx, cy, q, 40 * t * (1 if k < 1.2 else -1.4), 300 * out(u - .08, .7)), self.c8(colour), w * self.W)

    @staticmethod
    def arc(cx, cy, r, a0, sweep, ry=None):
        n = max(2, int(abs(sweep) / 5) + 1)
        a = np.radians(np.linspace(a0, a0 + sweep, n))
        return np.column_stack([cx + r * np.cos(a), cy + (ry or r) * np.sin(a)])

    def aneis(self, c, it, t, u, left):
        cx, cy, h = self.head(t, it["box"])
        g = self.gone(left)
        for i in range(4):
            r = (1.25 + .62 * i) * h * spring(u - .07 * i, 1.9, .5) * g * (1 + .035 * self.level(t - .05 * i))
            if r < 3:
                continue
            if i % 2:
                for k in range(24):
                    self.pen(c, self.arc(cx, cy, r, 15 * k + (-34 if i == 1 else 22) * self.pace * t, 7), self.c8("paper", .9), .006 * self.W)
            else:
                self.pen(c, self.arc(cx, cy, r, 55 * self.pace * t * (1 if i else -1), 285 * out(u - .06 * i, .8)), self.c8("accent"), (.016 - .002 * i) * self.W)

    def eco(self, c, it, t, u, left):
        """The word again and again, in contour, running behind the speaker at two speeds."""
        w = max((ln["text"] for ln in it["lines"]), key=len).strip(".,;:!?") + "  "
        px = int(.125 * self.W)
        m = self.type["display"].strip(w, px, max(1, px // 34))
        n, g = 9, self.gone(left)
        top = .06 * self.H
        for r in range(n):
            p = out(u - .035 * abs(r - n // 2), .4) * g
            if p <= .02:
                continue
            y, way = top + r * .105 * self.H, 1 if r % 2 else -1
            x = (way * (70 + 45 * (r % 3)) * t + 131 * r) % m.shape[1] - m.shape[1] + (1 - p) * way * -self.W
            a = .85 if r % 3 == 1 else .5
            while x < self.W:
                self.stamp(c, m, x, y, self.c8("accent" if r % 3 == 1 else "paper", 1) if a > .8 else tuple(v * .5 for v in self.c8("paper")))
                x += m.shape[1]

    def grade(self, c, it, t, u, left):
        """A floor and a wall of lines, that run towards the camera."""
        p, W, H = out(u, .5) * self.gone(left), self.W, self.H
        hz, col, thin = .52 * H, self.c8("accent", .85), max(1, .0025 * W)
        for i in range(14):                         # floor
            z = ((i + (1.1 * self.pace * t) % 1) / 14) ** 2.4
            y = hz + (H - hz) * z
            self.pen(c, [(W / 2 - W * p, y), (W / 2 + W * p, y)], col, thin * (1 + 2 * z))
        for i in range(-9, 10):
            self.pen(c, [(W / 2 + i * .05 * W, hz), (W / 2 + i * (.05 + .42 * p) * W, hz + (H - hz) * p)], col, thin)
        for i in range(1, 9):                       # wall
            y = hz - i * .066 * H
            q = clamp(p * 1.6 - .08 * i)
            self.pen(c, [(0, y), (W * q, y)] if i % 2 else [(W * (1 - q), y), (W, y)], self.c8("accent", .38), thin)
        for i in range(0, 11):
            x = W * i / 10
            self.pen(c, [(x, hz), (x, hz - .56 * H * clamp(p * 1.5 - .04 * i))], self.c8("accent", .38), thin)
        y = hz - ((.9 * self.pace * t) % 1) * .54 * H             # a scan line
        self.pen(c, [(0, y), (W * p, y)], self.c8("paper", .9), thin * 1.6)

    def feixes(self, c, it, t, u, left):
        pass                                        # light, not paint: see light()

    def onda(self, c, it, t, u, left):
        """Bars that follow the voice, the newest in the middle."""
        x0, y0, x1, y1 = it["box"]
        p = out(u, .35) * self.gone(left)
        n, y = 41, y1 + .055 * self.H if it.get("depth") or y1 < .36 * self.H else y0 - .055 * self.H
        for i in range(n):
            k = abs(i - n // 2)
            v = self.level(t - .028 * k) * (1 - .55 * k / (n / 2)) * (.72 + .5 * rnd(i, 5)) + .07
            h, w = .062 * self.H * v * p * clamp(p * 2.4 - k / n), .42 * self.W / n
            x = self.W * (i + .5) / n
            if h > .6:
                self.fill(c, [(x - w, y - h), (x + w, y - h), (x + w, y + h), (x - w, y + h)], self.c8("accent" if i % 4 else "paper"))

    def moldura(self, c, it, t, u, left):
        x0, y0, x1, y1 = it["box"]
        cx, cy, g = (x0 + x1) / 2, (y0 + y1) / 2, self.gone(left)
        s = (2.2 - 1.2 * spring(u, 2.2, .5)) + .03 * math.sin(2.4 * t)
        w, h = (x1 - x0) / 2 * s + .01 * self.W, (y1 - y0) / 2 * s + .012 * self.H
        L, k = .07 * self.W, max(2, .009 * self.W)
        if g < .05:
            return
        for sx in (-1, 1):
            for sy in (-1, 1):
                x, y = cx + sx * w, cy + sy * h
                self.pen(c, [(x - sx * L * g, y), (x, y), (x, y - sy * L * g)], self.c8("accent" if sx * sy > 0 else "paper"), k)
        run = (t * .9) % 1                          # a light that runs along the upper and the lower side
        for sy, way in ((-1, 1), (1, -1)):
            a = cx + way * w * (2 * run - 1)
            self.pen(c, [(clamp(a - .08 * self.W, cx - w, cx + w), cy + sy * h), (clamp(a + .08 * self.W, cx - w, cx + w), cy + sy * h)], self.c8("paper", .9 * g), max(1, k * .45))

    def cinema(self, c, it, t, u, left):
        h = int(.055 * self.H * out(u, .5) * self.gone(left))
        c[:h], c[self.H - h:] = self.c8("ink"), self.c8("ink")
        self.pen(c, [(0, h), (self.W * out(u - .1, .6), h)], self.c8("accent"), 2)

    def tracos(self, c, it, t, u, left):
        """Speed lines from the edges, only around the hit."""
        a = clamp(u / .06) * (1 - clamp((u - .30) / .22))
        if a <= .02:
            return
        x0, y0, x1, y1 = it["box"]
        cx, cy, k = (x0 + x1) / 2, (y0 + y1) / 2, int(t * 15)
        for i in range(30):
            g = math.radians(360 * (i + .8 * rnd(i, k)) / 30)
            r0 = (.62 + .22 * rnd(i, k, 2)) * self.W * (1.25 - .25 * a)
            x, y, w = math.cos(g), math.sin(g), (.004 + .012 * rnd(i, k, 7)) * self.W * a
            self.fill(c, [(cx + r0 * x, cy + r0 * y), (cx + 2 * self.H * x - w * 6 * y, cy + 2 * self.H * y + w * 6 * x), (cx + 2 * self.H * x + w * 6 * y, cy + 2 * self.H * y - w * 6 * x)], self.c8("paper" if i % 3 else "accent", .9))

    def particulas(self, c, it, t, u, left, n=34, power=1.0):
        x0, y0, x1, y1 = it["box"]
        u -= it.get("land", .1)
        if u <= 0 or u > 1.3:
            return
        for i in range(n):
            a, v = TAU * rnd(i, 1), (.5 + .9 * rnd(i, 2)) * self.W * power
            drag = (1 - math.exp(-2.6 * u)) / 2.6
            x = (x0 + x1) / 2 + (rnd(i, 3) - .5) * (x1 - x0) * .8 + v * math.cos(a) * drag
            y = (y0 + y1) / 2 + v * math.sin(a) * drag + 620 * u * u
            r, g = (.006 + .012 * rnd(i, 4)) * self.W * (1 - clamp((u - .7) / .5)), TAU * (rnd(i, 5) + 1.6 * u * (rnd(i, 6) - .5))
            sq = abs(math.cos(6 * u + i))
            p = [(x + r * (math.cos(g) * p_ - math.sin(g) * q * sq), y + r * (math.sin(g) * p_ + math.cos(g) * q * sq)) for p_, q in ((-1, -.7), (1, -.7), (1, .7), (-1, .7))]
            if r > .5:
                self.fill(c, p, self.c8(("accent", "paper", "block")[i % 3]))

    def poeira(self, c, it, t, u, left):
        a = clamp(u / .4) * clamp(left / .3)
        for i in range(26):
            z = .3 + .7 * rnd(i, 1)
            x = (rnd(i, 2) + .03 * math.sin(.8 * t + i)) * self.W
            y = (rnd(i, 3) - .10 * z * t) % 1 * self.H
            cv2.circle(c, (int(16 * x), int(16 * y)), int(16 * z * .0062 * self.W), self.c8("accent" if i % 3 else "paper", a * (.35 + .6 * rnd(i, int(3 * t)))), -1, cv2.LINE_AA, 4)

    def boil(self, t, *k):
        """Tremble of a drawing made by hand, eight drawings a second."""
        return rnd(int(8 * t), *k) - .5

    def loop(self, c, cx, cy, rx, ry, p, t, colour, w, seed=0, turns=2.1):
        n, pts = 190, []
        for i in range(int(n * p) + 1):
            a = math.radians(-120 + 360 * turns * i / n)
            j = int(8 * t) * 2.4 + seed
            k = 1 + .035 * math.sin(3 * a + seed) - .05 * i / n + .010 * math.sin(1.7 * a + j) + .006 * math.sin(4.3 * a + 1.9 * j)
            pts.append((cx + rx * k * math.cos(a), cy + ry * k * math.sin(a) + .05 * ry * i / n))
        self.pen(c, pts, self.c8(colour), w)

    def rabisco(self, c, it, t, u, left):
        """A pen that circles the word, or strikes twice under it when there is no room around."""
        x0, y0, x1, y1 = it["box"]
        p, w = out(u - .12, .55, 3) * self.gone(left, .2), .011 * self.W
        if p <= 0:
            return
        if len(it["lines"]) == 1 and x1 - x0 < .62 * self.W:
            return self.loop(c, (x0 + x1) / 2, (y0 + y1) / 2, .60 * (x1 - x0), .72 * (y1 - y0), p, t, "paper", w, it["n"])
        for k in range(2):
            q = clamp(2 * p - .7 * k)
            a, b, y = x0 + .04 * self.W * k, x1 - .05 * self.W * k, y1 + (.012 + .017 * k) * self.H
            e = [(a + (b - a) * i / 24, y - .006 * self.H * math.sin(math.pi * i / 24) + .004 * self.H * self.boil(t, i // 4, k)) for i in range(int(24 * q) + 1)]
            self.pen(c, e if k == 0 else [(a + b - x, z) for x, z in e], self.c8("accent" if k == 0 else "paper"), w * (1.25 - .4 * k))

    def rabisco_grande(self, c, it, t, u, left):
        """Scribbles and arrows as large as the screen, behind the speaker."""
        p, W, H = out(u, .9, 2) * self.gone(left), self.W, self.H
        cx, cy, h = self.head(t, it["box"])
        self.loop(c, cx, cy + .2 * h, 1.75 * h, 1.9 * h, p, t, "accent", .016 * W, 3, 2.6)
        for s in (-1, 1):
            pts = [(cx + s * (2.2 * h + .6 * h * abs(math.sin(i / 60 * 16))), cy - 1.5 * h + .5 * h * math.sin(i / 60 * 16) + 2.4 * h * i / 60 + 3 * math.sin(.3 * i + 2.4 * int(8 * t))) for i in range(int(60 * p) + 1)]
            self.pen(c, pts, self.c8("paper"), .011 * W)

    def faiscas(self, c, it, t, u, left):
        """Three short strokes at each upper corner of the word."""
        x0, y0, x1, y1 = it["box"]
        p, L = spring(u - .16, 2.8, .45) * self.gone(left), .075 * self.W
        if p <= .02:
            return
        for s, x in ((-1, x0), (1, x1)):
            for k, a in enumerate((-78, -45, -12)):
                g = math.radians(a + 6 * self.boil(t, k, s + 2))
                dx, dy = s * math.cos(g), math.sin(g)
                q0, q1 = .25 * L, (.25 + (.55 if k != 1 else .8) * p) * L
                x_ = clamp(x, .09 * self.W, .91 * self.W)
                self.pen(c, [(x_ + dx * q0, y0 + dy * q0), (x_ + dx * q1, y0 + dy * q1)], self.c8("accent" if k == 1 else "paper"), .011 * self.W)

    # ---- light and picture

    def light(self, im, t, a, colour="accent", spots=3):
        """Beams of coloured light from above, that sweep the scene."""
        if a <= .02:
            return im
        q = np.zeros((self.H // 4, self.W // 4, 3), np.uint8)
        for i in range(spots):
            x = (.5 + .42 * math.sin(.9 * t + 2.1 * i)) * q.shape[1]
            g = .42 * math.sin(.7 * t + 1.7 * i)
            L, w = 1.3 * q.shape[0], .085 * q.shape[1] * (1 + .4 * i)
            b = q.copy()
            p = [(x - .2 * w, -4), (x + .2 * w, -4), (x + g * L + 3 * w, L), (x + g * L - 3 * w, L)]
            cv2.fillPoly(b, [np.round(np.array(p) * 16).astype(np.int32)], tuple(int(150 * a * v) for v in self.col[colour if i % 2 == 0 else "paper"]), cv2.LINE_AA, 4)
            q = cv2.add(q, cv2.subtract(b, q))
        q = cv2.GaussianBlur(q, (0, 0), 5)
        fall = np.linspace(1, .12, q.shape[0], dtype=np.float32)[:, None, None]
        q = cv2.resize((q * fall).astype(np.uint8), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return cv2.subtract(255, cv2.multiply(255 - im, 255 - q, scale=1 / 255))        # screen, so that nothing burns out

    def grain(self, im, f, a=1.0):
        x, y = int(64 * rnd(f, 1)), int(64 * rnd(f, 2))
        n = self.noise[y:y + self.H, x:x + self.W]
        n = cv2.addWeighted(n, a, n, 0, 128 * (1 - a))
        return cv2.addWeighted(im, 1, cv2.merge([n, n, n]), 1, -128)

    def split(self, im, d):
        """Red and blue slide apart, like a lens under a hit."""
        d = int(round(d))
        if d < 1:
            return im
        r = im.copy()
        r[:, d:, 2] = im[:, :-d, 2]
        r[:, :-d, 0] = im[:, d:, 0]
        return r

    def outline(self, m, w):
        """A band of w pixels around the speaker."""
        s = cv2.resize(m, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        k = max(3, int(w) | 1)
        d = cv2.GaussianBlur(cv2.dilate((s > 110).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), (0, 0), 1.1)
        d = cv2.resize(d, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.multiply(cv2.subtract(d, 90), 3)

    # ---- text

    def ground(self, c, ln, li, it, u, left, t):
        """What stands behind the strong line: a box that opens, a strip of paper, or nothing."""
        kind = it.get("mark")
        if kind not in ("caixa", "papel") or not ln.get("strong"):
            return
        w, h, x, y = ln["w"] + .34 * ln["px"], ln["ink"][1] - ln["ink"][0] + .26 * ln["px"], ln["x"], (ln["ink"][0] + ln["ink"][1]) / 2
        w = min(w, self.W * .985)
        u -= .035 * li
        if kind == "papel":
            dx, dy, sx, _, rot, _, a = enter("tapa", u, li, 1, ln["px"], self.W, it["n"] + li)
            v = EXIT - left - .03 * li
            ex = leave("cai", v, li, 1, ln["px"], self.W, it["n"])
            rot += (-2.2, 1.7, -1.4)[li % 3] + 1.1 * self.boil(t, li, 3) + ex[4] * .12
            y += dy + ex[1]
            x += dx + ex[0]
            if a <= 0:
                return
            pts = max((p for p, _ in polys(icons.torn(w * sx, h * sx, li + 3 * it["n"]))), key=len) - np.array([w * sx / 2, h * sx / 2])
            k = math.radians(rot)
            pts = pts @ np.array([[math.cos(k), math.sin(k)], [-math.sin(k), math.cos(k)]])
            self.fill(c, pts + (x + .05 * ln["px"], y + .08 * ln["px"]), tuple(int(v * .5) for v in self.c8("ink")))
            self.fill(c, pts + (x, y), self.c8("accent" if ln["role"] == "ink" and li % 2 == 0 else "paper"))
            return
        p, q = out(u, .30), 1 - self.gone(left - .04, .2)
        way = 1 if (li + it["n"]) % 2 else -1
        for lag, colour, off in ((0, "ink" if ln["role"] != "accent" else "paper", .07), (.05, ln.get("on", "block"), 0)):
            a, b = out(u - lag, .30), q
            if a <= b:
                continue
            l, r = (x - w / 2 + w * b, x - w / 2 + w * a) if way > 0 else (x + w / 2 - w * a, x + w / 2 - w * b)
            d, sk = off * ln["px"], .05 * ln["px"]
            self.fill(c, [(l + sk + d, y - h / 2 + d), (r + sk + d, y - h / 2 + d), (r - sk + d, y + h / 2 + d), (l - sk + d, y + h / 2 + d)], self.c8(colour))
            if not off:                             # stripes run through the box, on the side of the colour that is farther from the letters
                away = "ink" if sum(self.col[ln["role"]]) > sum(self.col[colour]) else "paper"
                tone = tuple(int(255 * (.80 * v + .20 * k)) for v, k in zip(self.col[colour], self.col[away])) + (255,)
                step, m = .62 * h, .30 * h
                for j in range(int((r - l) / step) + 3):
                    g = l - 2 * step + step * (j + (way * 1.5 * t) % 1)
                    x0, x1, x2, x3 = (clamp(v, l + sk, r - sk) for v in (g + .5 * h, g + .5 * h + m, g - .5 * h + m, g - .5 * h))
                    self.fill(c, [(x0, y - h / 2), (x1, y - h / 2), (x2, y + h / 2), (x3, y + h / 2)], tone)

    def line(self, ln, li, it, t, kin, kout, block):
        """One line, letter by letter. block: the movement of the whole group (scale, centre, turn)."""
        T, px, y = self.type[ln.get("font", "display")], ln["px"], ln["y"]
        st, idle, n = self.sg["stagger"], self.sg["idle"], len(ln["text"])
        x = ln["x"] - T.width(ln["text"], px) / 2
        word, at, end = 0, ln.get("at"), it["end"]
        if kin == "foco" and not at:                             # it lands slowly: on a long line the last letter would arrive as the word leaves
            st = min(st, .20 / max(1, n - 1))
        k, bx, by, turn = block
        cs, sn = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        clip = (0, ln["ink"][0] - .08 * px, self.W, ln["ink"][1] + .05 * px)
        first, centre = 0, []
        if at:
            p = 0
            for w_ in ln["text"].split(" "):
                a_, b_ = T.width(ln["text"][:p], px), T.width(ln["text"][:p + len(w_)], px)
                centre.append((a_ + b_) / 2)
                p += len(w_) + 1
        for i, (ch, cx, _) in enumerate(T.set(ln["text"], px)):
            if ch == " ":
                word, first = word + 1, i + 1
                continue
            j = i - first if at else i
            order = abs(i - (n - 1) / 2) if kin in ("salto", "vira") and not at else j
            if at:
                u = t - at[min(word, len(at) - 1)] - st * .6 * order
            else:
                u = t - it["start"] - it.get("pre", 0) - .07 * li - st * order
            wide = kin in ("chicote", "tapa", "impacto")            # these move as one block of letters
            if wide:
                u += st * .75 * order
            dx, dy, sx, sy, rot, lean, a = enter(kin, u, i, n, px, self.W, it["n"] + li)
            if a <= 0:
                continue
            v = t - (end - EXIT) - (0 if kout in ("chicote", "zoom", "esvai", "pixel") else .008 * i) + .02
            ex = leave(kout, v, i, n, px, self.W, it["n"] + li)
            dx, dy, sx, sy, rot, lean, a = dx + ex[0], dy + ex[1], sx * ex[2], sy * ex[3], rot + ex[4], lean + ex[5], a * ex[6]
            w = clamp((u - .5) / .4)
            if idle == "onda":
                dy += w * .035 * px * math.sin(5.2 * t - .55 * i)
            elif idle == "ferve":
                dx, dy, rot = dx + .022 * px * self.boil(t, i, 1), dy + .026 * px * self.boil(t, i, 2), rot + 4.5 * self.boil(t, i, 4)
            elif idle == "flutua":
                dy, rot = dy + w * .020 * px * math.sin(3.4 * t + .45 * i), rot + w * 1.0 * math.sin(2.6 * t + .6 * i)
            elif idle == "pulsa" and w:
                beat = 1 + w * .022 * math.sin(9 * t + i)        # it beats in size: see-through letters lose contrast over a light shirt
                sx, sy = sx * beat, sy * beat
                dy += w * .020 * px * math.sin(3.4 * t + .45 * i)
            gx, gy = x + cx + dx, y + dy
            if kin in ("impacto", "tapa") and sx != 1:              # the whole line (or word) grows, not each letter in its place
                mid = x + centre[word] if at else ln["x"]
                gx = mid + (x + cx - mid) * sx + dx
            gx, gy = gx - bx, gy - by
            gx, gy = bx + k * (gx * cs - gy * sn), by + k * (gx * sn + gy * cs)
            box = clip if (kin == "mascara" and u < .52) or (kout == "sobe" and v > 0) else None
            colour = self.col[ln["roles"][word] if ln.get("roles") else ln["role"]]
            edge = None
            if kin == "escrita":
                full = ln["w"] + .5 * px
                since = t - (at[min(word, len(at) - 1)] if at else it["start"] + it.get("pre", 0) + .10 * li)
                if at:
                    a *= smooth(since - st * j, .16)
                else:
                    edge = (x - .2 * px + full * smooth(since, .16 + .30 * n / 9) * 1.15, .30 * px)
            if kin == "pixel" or kout == "pixel" and v > 0:
                p = 1 - clamp(v / .26) if kout == "pixel" and v > 0 else out(u, .5, 2)
                m, ox, oy = self.blocks(T, ch, px, p, i, it["n"])
            else:
                m, ox, oy = T.mask(ch, px)
            M = matrix(gx, gy, ox, oy, sx * k, sy * k, rot + turn, lean)
            if kin == "contorno":
                o, oxx, oyy = T.mask(ch, px, max(1, round(.022 * px)))
                self.ink.blit(o, matrix(gx, gy, oxx, oyy, sx * k, sy * k, rot + turn, lean), colour, a * clamp(u / .10))
                rise = smooth(u - .22, .42)
                top = ln["ink"][1] - (ln["ink"][1] - ln["ink"][0] + .1 * px) * rise
                if rise > 0:
                    self.ink.blit(m, M, colour, a, (0, top if k == 1 or rise < 1 else 0, self.W, self.H))
                continue
            self.ink.blit(m, M, colour, a, box, edge)

    def blocks(self, T, ch, px, p, i, seed):
        """A letter that comes together out of squares."""
        m, ox, oy = T.mask(ch, px)
        if p >= 1:
            return m, ox, oy
        q = max(2, int(px * (.16 - .10 * p)))
        h, w = (v // q + 1 for v in m.shape)
        full = np.zeros((h * q, w * q), np.uint8)
        full[:m.shape[0], :m.shape[1]] = m
        s = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
        r = np.random.default_rng(97 * i + seed).random((h, w)).astype(np.float32)
        s = np.where(r < 1.25 * p, np.where(s > 71, 255, 0), 0).astype(np.uint8)
        b = cv2.resize(s, (w * q, h * q), interpolation=cv2.INTER_NEAREST)
        return b, ox, oy

    def words(self, it, t, kin, kout, fast):
        """All the lines, with real motion blur while they are fast. Returns a premultiplied uint8 canvas or None."""
        n = 3 if fast else 1
        x0, y0, x1, y1 = it["box"]
        acc, box = None, None
        for s in range(n):
            q = t - s * .5 / self.F / n
            u, v = q - it["start"], q - (it["end"] - EXIT)
            k = 1 + .028 * max(0, u) * (it["kind"] != "closing")
            if it["kind"] == "closing":
                k = 1.045 - .045 * out(u, 2.5, 2)
            if kout == "zoom" and v > 0:
                k *= 1 + 5.5 * into(v, EXIT, 3)
            turn = it.get("tilt", 0) * (1 if u > .2 else clamp(u / .2))
            self.ink.wipe()
            for li, ln in enumerate(it["lines"]):
                self.line(ln, li, it, q, kin, kout, (k, (x0 + x1) / 2, (y0 + y1) / 2, turn))
            b = self.ink.box
            if not b:
                continue
            if acc is None:
                acc = np.zeros((self.H, self.W, 4), np.uint16) if n > 1 else self.ink.c
            if n > 1:
                acc[b[1]:b[3], b[0]:b[2]] += self.ink.c[b[1]:b[3], b[0]:b[2]]
            box = b if not box else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
        if acc is None:
            return None
        c = self.canvas()
        x0, y0, x1, y1 = box
        c[y0:y1, x0:x1] = (acc[y0:y1, x0:x1] // n).astype(np.uint8) if n > 1 else acc[y0:y1, x0:x1]
        return c

    def safe(self, txt, ground):
        """A dark letter exists only where its box or paper already is (or still is). Outside of it, the same letter is light."""
        if txt is None:
            return None
        a, top = txt[:, :, 3].astype(np.uint16), txt[:, :, :3].max(2)
        dark = (a > 0) & (top < .45 * a)
        if not dark.any():
            return txt
        y, x = np.flatnonzero(dark.any(1)), np.flatnonzero(dark.any(0))
        y0, y1, x0, x1 = y[0], y[-1] + 1, x[0], x[-1] + 1
        k = (1 - self.lit(ground)[y0:y1, x0:x1].astype(np.float32) / 255) * dark[y0:y1, x0:x1]
        q = txt[y0:y1, x0:x1]
        light = q[:, :, 3:].astype(np.float32) * np.array(self.col["paper"], np.float32)
        out_ = txt.copy()
        out_[y0:y1, x0:x1, :3] = np.clip(q[:, :, :3] * (1 - k[..., None]) + light * k[..., None], 0, 255).astype(np.uint8)
        return out_

    @staticmethod
    def lit(ground):
        """Where a canvas has a coloured or light ground. The dark shadow of a box is not one."""
        a = ground[:, :, 3]
        return np.where(ground[:, :, :3].max(2) > .5 * a, a, 0).astype(np.uint8)

    def shade(self, im, c, a, glow=0.0, colour="accent", ground=None):
        """Soft shadow of the letters, their light when they are neon, and a thin dark edge around light letters that have no box."""
        s = soft(cv2.max(cv2.max(c[:, :, 0], c[:, :, 1]), c[:, :, 2]), 4, 3.2 + .004 * self.W)     # dark letters stand on a box and need none
        s = cv2.addWeighted(s, 1.5 * a, s, 0, 0)
        im = mul(im, 255 - s)
        if glow > 0:
            for k, sig, g in ((4, 3.5, 1.0), (8, 7, .9)):
                q = soft(c[:, :, 3], k, sig).astype(np.float32) * glow * g
                im = cv2.add(im, cv2.convertScaleAbs(cv2.merge([q * v for v in self.col[colour]])))
        k = max(3, round(.0055 * self.W)) * 2 + 1
        top = c[:, :, :3].max(2)
        edge = cv2.dilate(np.where(top > .45 * c[:, :, 3], top, 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        if ground is not None:
            edge = cv2.multiply(edge, 255 - self.lit(ground), scale=1 / 255)
        return mul(im, 255 - cv2.convertScaleAbs(cv2.GaussianBlur(edge, (0, 0), 1), alpha=.86))

    # ---- moments

    def word(self, im, it, t, f, only=False):
        """Title and giant words: picture effects, shapes behind the speaker, the speaker, shapes and letters in front."""
        mv, u, left = it["move"], t - it["start"], it["end"] - t
        title = it["kind"] == "hook"
        u0 = u - it.get("pre", 0)
        fast = u0 < .55 or left < EXIT + .05
        fx, hit = mv["fx"], u0 - it.get("land", .1)
        need = bool(set(mv["back"]) - {"feixes"}) or it.get("depth") or "congela" in fx or "silhueta" in fx
        cut = self.side.submit(self.sp.cut, im, self.face(t)) if need and not only and not (it["n"] in self.held and left > .22) else None
        txt = self.words(it, t, mv["enter"], mv["exit"], fast)
        if only:
            return self.camera(txt, fx, hit) if only == "seen" and txt is not None else txt
        env = clamp(u0 / .18) * clamp(left / .26)
        if it.get("depth") and it.get("alt") and it["n"] not in self.memo:      # is the cut good enough to put letters behind him?
            self.memo[it["n"]] = True
            if not whole(cut.result(), self.face(t)):
                it.update(it.pop("alt"), depth=False)
                txt = self.words(it, t, mv["enter"], mv["exit"], fast)
        cx, cy, hh = self.head(t, it["box"])
        light = float(im[::16, ::16].mean())
        if "congela" in fx and it["n"] not in self.held:            # the brightest picture since the word began is the one that stops
            m = cut.result() if whole(cut.result(), self.face(t), .90) else None
            if (m is not None, light) > self.memo.get(("best", it["n"]), ((False, 0),))[0]:         # one where he is whole comes first
                self.memo["best", it["n"]] = (m is not None, light), im.copy(), m, t
        if "congela" in fx and hit >= 0 and left > .22:             # the picture stops, the voice goes on
            if it["n"] not in self.held:
                _, pic, m, _ = self.memo.pop(("best", it["n"]))
                self.held[it["n"]] = (pic, m, hit)
            im, m, h0 = self.held[it["n"]]
            z = 1.03 + .05 * (hit - h0)
            im = zoomed(im, z, cx, cy)
            m = zoomed(m, z, cx, cy) if m is not None else None
            frozen = True
        else:
            m, frozen = cut.result() if cut else None, False
            if not it.get("depth") and not whole(m, self.face(t), .90 if "silhueta" in fx else .60):
                m = None
        if m is None and need:
            m = self.good if it.get("depth") else None              # one bad frame does not bring the letters over the face
            self.sp.last = None
        elif need:
            self.good = m
        if need and not frozen and not it.get("depth"):             # a cut that comes and goes would make the background blink: after the first bad one, lines until the end
            if m is None:
                self.memo["bad", it["n"]] = min(t, self.memo.get(("bad", it["n"]), t))
            elif t >= self.memo.get(("bad", it["n"]), 1e9):
                m = None
        clean = im
        dark = self.sg.get("dark", .52) * env * (.75 if title else 1) * clamp(float(im[::16, ::16].mean()) / 75, .35, 1)      # a dark scene needs less
        bg = cv2.addWeighted(im, 1 - dark, np.full_like(im, [int(255 * v) for v in self.col["ink"]]), dark, 0) if dark > .01 else im
        if frozen:
            g = cv2.cvtColor(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            bg = cv2.addWeighted(bg, .25, g, .75, 0)
        back = self.canvas()
        # Without a clean cut the large shapes would cover the face, so only a faint version made of lines stays, with a hole around the face.
        # With no face in the whole moment (he left the picture, or has his back turned) shapes made of lines are drawn, a little lighter.
        # Solid ones could cover him, so rings take their place.
        if ("alone", it["n"]) not in self.memo:
            self.memo["alone", it["n"]] = all(self.face(it["start"] + k * (it["end"] - it["start"]) / 6) is None for k in range(7))
        alone = m is None and self.memo["alone", it["n"]]
        lines = ("grade", "aneis", "eco") if alone else ("aneis",)       # letters or a grid would run over his chest and arms, only the face has a hole
        faint = alone or m is None and self.face(t, True) is not None    # with a face and no cut, the same light shapes, kept away from the face
        for name in dict.fromkeys(x if not faint or x in (*lines, "barras", "onda", "moldura", "feixes") else "aneis" for x in mv["back"]):
            if name == "feixes":
                bg = self.light(bg, t, env)
            elif m is not None or name in ("barras", "onda", "moldura"):
                getattr(self, name)(back, it, t, u0, left)
            elif faint:
                getattr(self, name)(c := self.canvas(), it, t, u0, left)
                back = cv2.add(cv2.multiply(back, cv2.merge([255 - cv2.convertScaleAbs(c[:, :, 3], alpha=.7)] * 4), scale=1 / 255), cv2.convertScaleAbs(c, alpha=.7))
        if m is None and mv["back"] and self.face(t, True):         # keep the face free
            x0, y0, x1, y1 = self.face(t, True)
            r = (x1 - x0) * .95
            hole = np.zeros((self.H, self.W), np.uint8)
            cv2.ellipse(hole, (int((x0 + x1) / 2), int((y0 + y1) / 2)), (int(r), int(1.25 * (y1 - y0))), 0, 0, 360, 255, -1, cv2.LINE_AA)
            hole = cv2.GaussianBlur(hole, (0, 0), 9)
            back = cv2.multiply(back, cv2.merge([255 - hole] * 4), scale=1 / 255)
        im = lay(bg, back)
        depth = it.get("depth") and m is not None
        if txt is not None and depth:
            im = lay(self.shade(im, txt, .55, self.sg.get("glow", 0)), txt)
        if m is not None:
            if frozen or "silhueta" in fx:
                w = .020 * self.W * (spring(hit + .02, 2.6, .5) if frozen else env)
                o = self.outline(m, max(3, w))
                col = self.c8("paper" if frozen else "accent")
                im = lay(im, cv2.merge([cv2.convertScaleAbs(o, alpha=v / 255) for v in col[:3]] + [o]))
            elif mv["back"]:                                        # contact shadow of the speaker on the shapes
                s = soft(shifted(m, int(.012 * self.W), 0), 4, 4)
                im = mul(im, 255 - cv2.multiply(s, .5 * env))
            im = cv2.add(mul(im, 255 - m), mul(clean, m))
        front = self.canvas()
        for li, ln in enumerate(it["lines"]):
            self.ground(front, ln, li, it, u0, left, t)
        base = front.copy()
        if not depth:
            txt = self.safe(txt, base)
            if 0 <= hit < .12 and mv["enter"] in ("impacto", "queda", "tapa"):      # the flash stays behind the letters
                a = .30 * (1 - hit / .12)
                im = cv2.addWeighted(im, 1 - a, np.full_like(im, [int(255 * v) for v in self.col["paper"]]), a, 0)
        for name in mv["front"]:
            getattr(self, name)(front, it, t, u0, left)
        im = lay(im, front)
        if txt is not None and not depth:
            im = lay(self.shade(im, txt, .85 if not it.get("mark") in ("papel",) else .12, self.sg.get("glow", 0), ground=base), txt)
        return self.hit(im, it, t, u0, hit, left, fx, f, (cx, cy))

    def camera(self, im, fx, hit):
        """The whole picture jumps when the letters land."""
        z, dx, dy, rot = 1.0, 0.0, 0.0, 0.0
        if hit >= 0:
            e = math.exp(-8.5 * hit)
            if "soco" in fx or "congela" in fx:
                z += .075 * e
            if "tremor" in fx:
                z += .05 * e + .012 * math.exp(-3 * hit)
                dx, dy, rot = .013 * self.W * e * math.sin(58 * hit), .011 * self.W * e * math.sin(71 * hit + 1), .7 * e * math.sin(49 * hit)
        return zoomed(im, z, self.W / 2, .42 * self.H, dx, dy, rot) if z > 1 else im

    def hit(self, im, it, t, u, hit, left, fx, f, eye):
        im = self.camera(im, fx, hit)
        if "rgb" in fx and hit >= 0:
            im = self.split(im, .017 * self.W * math.exp(-7 * hit))
        return im

    def macro(self, im, t, f):
        """Extreme close on the face with grain and contrast, for the strongest words. It ends as fast as it began."""
        for a, b in self.s.get("macros", []):
            if a <= t < b:
                p = min(out(t - a, .22), 1 - into(t - (b - .14), .14))
                fc = self.face(t)
                if not fc or p <= 0:
                    return im
                z = 1 + (min(1.58, max(1.15, .30 * self.H / (fc[3] - fc[1]))) - 1) * p + .06 * (t - a)
                cx, cy = (fc[0] + fc[2]) / 2, (fc[1] + fc[3]) / 2
                h = self.H / z
                y0 = clamp(cy - .40 * h, 0, self.H - h)
                x0 = clamp(cx - self.W / z / 2, 0, self.W - self.W / z)
                im = cv2.warpAffine(im, np.array([[z, 0, -z * x0], [0, z, -z * y0]]), (self.W, self.H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
                sharp = cv2.addWeighted(im, 1 + .5 * p, cv2.GaussianBlur(im, (0, 0), 2.2), -.5 * p, 0)
                im = cv2.convertScaleAbs(sharp, alpha=1 + .16 * p, beta=-14 * p)
                return self.grain(mul(im, cv2.addWeighted(self.vig, p, np.full_like(self.vig, 255), 1 - p, 0)), f, .9 * p)
        return im

    # ---- cards

    def matte(self, kind, p, eye, seed):
        """uint8 mask of the part already taken by the new picture, for p from 0 to 1."""
        W, H = self.W, self.H
        m = np.zeros((H, W), np.uint8)
        if p <= 0:
            return m
        if p >= 1:
            m[:] = 255
            return m
        way = 1 if seed % 2 else -1
        if kind == "iris":
            cv2.circle(m, (int(eye[0] * 16), int(eye[1] * 16)), int(16 * 1.15 * H * p ** 1.6), 255, -1, cv2.LINE_AA, 4)
        elif kind == "persiana":
            for i in range(7):
                q = clamp(p * 1.9 - .15 * (i if way > 0 else 6 - i))
                a, b, h = W * i / 7, W * (i + 1) / 7 + 1, H * out(q, 1, 3)
                self.fill(m, [(a, 0), (b, 0), (b, h), (a, h)] if i % 2 else [(a, H), (b, H), (b, H - h), (a, H - h)], 255)
        elif kind == "cortina":
            h = .5 * W * out(p, 1, 3)
            m[:, int(W / 2 - h):int(W / 2 + h)] = 255
        elif kind == "pixel":
            q = W // 12
            ny, nx = H // q + 1, W // q + 1
            r = np.random.default_rng(seed).random((ny, nx)).astype(np.float32) * .55 + .45 * np.abs(np.linspace(-1, 1, ny))[:, None]
            s = ((r < 1.02 * p) * 255).astype(np.uint8)
            m[:] = np.kron(s, np.ones((q, q), np.uint8))[:H, :W]
        elif kind == "rasgo":
            n = 26
            x = -.15 * W + 1.3 * W * out(p, 1, 2.2)
            e = [(x + .055 * W * (rnd(i, seed) - .5) + .10 * W * math.sin(i / n * 3 + seed), H * i / n) for i in range(n + 1)]
            e = e if way > 0 else [(W - a, b) for a, b in e]
            self.fill(m, [(-9 if way > 0 else W + 9, 0), *e, (-9 if way > 0 else W + 9, H)], 255)
        else:                                       # laminas, zoom
            for i in range(4):
                q, k = out(clamp(p * 1.7 - .22 * i), 1, 3), .42 * W
                y0, y1, L = H * i / 4, H * (i + 1) / 4 + 1, (W + 2 * k) * q
                a = -k if (i % 2) ^ (way > 0) else W + k - L
                self.fill(m, [(a + .3 * k, y0), (a + L + .3 * k, y0), (a + L - .3 * k, y1), (a - .3 * k, y1)], 255)
        return m

    def swap(self, a, b, u, d, eye, seed):
        """From picture a to picture b in d seconds, with two bands of colour in front of the new picture."""
        kind = self.sg["wipe"]
        if u <= 0:
            return a
        if u >= d + .12:
            return b
        if kind == "zoom":                          # the camera flies through
            p = clamp(u / (d + .12))
            q = p ** 3 / (p ** 3 + (1 - p) ** 3)
            x = zoomed(a, 1 + 1.9 * q, *eye)
            y = zoomed(b, .45 + .55 * out(p, 1, 3), self.W / 2, .4 * self.H)
            r = cv2.addWeighted(x, 1 - smooth(p - .3, .4), y, smooth(p - .3, .4), 0)
            s = soft(r, 4, 1 + 7 * math.sin(math.pi * p))
            return cv2.addWeighted(r, 1 - .8 * math.sin(math.pi * p), s, .8 * math.sin(math.pi * p), 0)
        r = a
        for lag, what in ((0, "accent"), (.055, "paper"), (.11, None)):
            m = self.matte(kind, smooth(u - lag, d), eye, seed)
            new = b if what is None else np.full_like(a, [int(255 * v) for v in self.col[what]])
            r = cv2.add(mul(r, 255 - m), mul(new, m))
        return r

    def icon(self, c, name, cx, cy, size, u, t, dark=False, roles=None):
        """The icon in parts: each one springs in after the other and floats at its own depth."""
        roles = roles or {"a": "paper" if dark else "ink", "b": "ink" if dark else "accent", "c": "accent" if dark else "paper"}
        for shadow in (True, False):
            for k, (role, path) in enumerate(icons.layers(name, 100)):
                s = spring(u - .07 * k, 2.6, .42) * size / 100
                if s <= .01:
                    continue
                g = math.radians((1 - spring(u - .07 * k, 2.2, .5)) * -50 + 3.2 * math.sin(2.3 * t))
                ox, oy = cx + (2 + 3 * k) * math.sin(1.9 * t), cy + .03 * size * math.sin(2.8 * t + .5 * k)
                R = np.array([[math.cos(g), math.sin(g)], [-math.sin(g), math.cos(g)]]) * s
                if shadow and (role != "a" or roles.get("a") == "block"):
                    continue
                for p, hole in polys(path):
                    q = (p - 50) @ R + ((ox + .06 * size, oy + .09 * size) if shadow else (ox, oy))
                    self.fill(c, q, tuple(int(v * .55) for v in self.c8("ink")) if shadow else self.c8(roles[role] if not hole else "ink"))

    def scene(self, it, t):
        """A small world drawn here: sky, sun, three rows of hills at different speeds, a road and the object of the word."""
        u, W, H, dark = t - it["start"], self.W, self.H, it["n"] % 2
        top, low = (np.array(self.col[k]) for k in (("ink", "accent") if dark else ("accent", "paper")))
        g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None] ** 1.3
        im = np.broadcast_to(255 * (top * (1 - g * .55) + low * g * .55), (H, W, 3)).astype(np.uint8).copy()
        c = self.canvas()
        far = "paper" if dark else "ink"
        for i in range(26):                         # stars or dust, far away and slow
            x, y = (rnd(i, 1) * W - 14 * t * (1 + rnd(i, 2))) % W, rnd(i, 3) * .5 * H
            cv2.circle(c, (int(x * 16), int(y * 16)), int(16 * (1 + 2.4 * rnd(i, 4))), self.c8(far, .25 + .5 * rnd(i, int(4 * t))), -1, cv2.LINE_AA, 4)
        sx, sy, r = .5 * W, (.62 - .34 * out(u, .9, 3)) * H, .30 * W
        for k in range(12):
            a, w = math.radians(30 * k + 22 * t), math.radians(5.5)
            self.fill(c, [(sx, sy), (sx + H * math.cos(a - w), sy + H * math.sin(a - w)), (sx + H * math.cos(a + w), sy + H * math.sin(a + w))], tuple(int(v * .30) for v in self.c8("paper")))
        cv2.circle(c, (int(sx * 16), int(sy * 16)), int(16 * r * (1 + .02 * math.sin(3 * t))), self.c8("accent" if dark else "paper"), -1, cv2.LINE_AA, 4)
        self.pen(c, self.arc(sx, sy, 1.14 * r, 50 * t, 250), self.c8("paper" if dark else "ink"), .006 * W)
        im = lay(im, c)
        ink, acc = np.array(self.col["ink"]), np.array(self.col["accent"])
        for k, (y, amp, v, mix) in enumerate(((.43, .045, 40, .55), (.49, .05, 95, .32), (.56, .03, 190, .10))):
            rise = (1 - out(u - .05 * k, .55)) * .35 * H
            x = np.linspace(-10, W + 10, 40)
            s = x + v * t + 400 * k
            e = y * H + rise - amp * H * (np.sin(s / W * 3.1 + k) + .5 * np.sin(s / W * 7.3 + 2 * k))
            col = tuple(int(255 * q) for q in ink * (1 - mix) + acc * mix)
            self.fill(im, [(-10, H + 5), *zip(x, e), (W + 10, H + 5)], col)
        ry = .60 * H + (1 - out(u - .1, .5)) * .3 * H
        for i in range(9):                          # dashes of the road, fast because they are near
            z = ((i / 9 + 1.5 * t) % 1) ** 2
            y, w, h = ry + (H - ry) * z, (.008 + .05 * z) * W, (.006 + .07 * z) * H
            self.fill(im, [(W / 2 - w, y), (W / 2 + w, y), (W / 2 + 1.25 * w, y + h), (W / 2 - 1.25 * w, y + h)], tuple(int(255 * q) for q in self.col["accent"]))
        c = self.canvas()
        self.icon(c, it["icon"], W / 2, it["icon_y"], it["icon_size"], u - .12, t, bool(dark))
        self.particulas(c, {**it, "box": [W * .3, it["icon_y"] - 40, W * .7, it["icon_y"] + 40], "land": .22}, t, u, 9, 26, 1.1)
        return lay(im, c)

    def collage(self, im, it, t, m):
        """The speaker cut out like a photo, with a white border, over paper with running shapes. The voice never loses its owner."""
        u, W, H = t - it["start"], self.W, self.H
        dark = it["n"] % 2
        bg = np.full((H, W, 3), [int(255 * v) for v in self.col["block" if dark else "accent"]], np.uint8)
        c = self.canvas()
        step = W / 13
        q = int(H / step) + 3
        for j in range(q):                          # halftone that flows upwards
            y = (j * step - 46 * t) % (q * step) - step
            r = step * .40 * clamp(y / H + .05) ** 1.2
            if r > 1:
                for i in range(15):
                    cv2.circle(c, (int(16 * (i * step + (step / 2 if j % 2 else 0))), int(16 * y)), int(16 * r), tuple(int(v * .20) for v in self.c8("ink")), -1, cv2.LINE_AA, 4)
        bg = lay(bg, c)
        c = self.canvas()
        fake = {**it, "lines": [{"text": it["text"]}], "box": it["box"]}
        self.eco(c, fake, t, u, 9)
        bg = cv2.addWeighted(lay(bg, c), .75, bg, .25, 0)
        c = self.canvas()
        cx, cy, h = self.head(t)
        cv2.circle(c, (int(16 * cx), int(16 * (cy + .4 * h))), int(16 * 2.35 * h * spring(u - .05, 1.9, .5)), self.c8("ink" if not dark else "accent"), -1, cv2.LINE_AA, 4)
        self.icon(c, it["icon"], W / 2, it["icon_y"], it["icon_size"], u - .16, t, bool(dark) or it["icon_y"] > cy - 2.2 * h)
        bg = lay(bg, c)
        z = 1.05 + .05 * u
        rock = 1.3 * math.sin(2.6 * t)
        person, mm = zoomed(im, z, cx, cy + 2 * h, 0, .01 * H, rock), zoomed(m, z, cx, cy + 2 * h, 0, .01 * H, rock)
        o = self.outline(mm, .026 * W)
        s = soft(shifted(o, int(.022 * W), int(.02 * W)), 4, 3)
        bg = mul(bg, 255 - cv2.multiply(s, .55))
        bg = lay(bg, cv2.merge([cv2.convertScaleAbs(o, alpha=v) for v in self.col["paper"]] + [o]))
        return cv2.add(mul(bg, 255 - mm), mul(person, mm))

    def card(self, im, it, t, f, only=False):
        u, left, d = t - it["start"], it["end"] - t, .26
        tit = {**it, "start": it["start"] + .14, "end": it["end"] - .16, "kind": "emphasis"}
        cut = self.side.submit(self.sp.cut, im, self.face(t)) if it["look"] == "recorte" and not only else None
        txt = self.words(tit, t, it["move"]["enter"], "zoom" if self.sg["wipe"] == "zoom" else "esvai", u < .7 or left < .5) if u > .14 and left > .16 else None
        if only:
            if only == "seen" and txt is not None and self.sg["wipe"] == "zoom" and min(u, left) < d + .12:      # the door moves and fades the whole card, see swap()
                come, p = left >= d + .12, clamp((u if left >= d + .12 else d + .12 - left) / (d + .12))
                q, w = p ** 3 / (p ** 3 + (1 - p) ** 3), smooth(p - .3, .4)
                return cv2.convertScaleAbs(zoomed(txt, .45 + .55 * out(p, 1, 3), self.W / 2, .4 * self.H) if come else zoomed(txt, 1 + 1.9 * q, *self.head(t)[:2]), alpha=(w if come else 1 - w) * (1 - .8 * math.sin(math.pi * p)))
            return txt
        k, m = ("card", it["n"]), None
        if it["look"] == "recorte":                 # decided on the first frame, so the card never changes its kind on the way
            m = cut.result()
            if k not in self.held and not whole(m, self.face(t), .90):
                it["look"], m = "cena", None
            self.held[k] = m = m if m is not None else self.held.get(k)
        new = self.collage(im, it, t, m) if m is not None else self.scene(it, t)
        front = self.canvas()
        for li, ln in enumerate(it["lines"]):
            self.ground(front, ln, li, tit, t - tit["start"], tit["end"] - t, t)
        new = lay(new, front)
        if txt is not None:
            txt = self.safe(txt, front)
            new = lay(self.shade(new, txt, .38, ground=front), txt)
        eye = self.head(t)[:2]
        if left < d + .12:                          # the video comes back through the same door
            return self.swap(new, im, d + .12 - left, d, eye, it["n"] + 1)
        return self.swap(im, new, u, d, eye, it["n"])

    # ---- closing

    def closing(self, im, it, t, f, only=False):
        """The picture goes far and dark, a light crosses it, and the phrase is built on the voice, word by word."""
        u, left = t - it["start"], it["end"] - t
        land = it["full_from"]
        txt = self.words(it, t, it["move"]["enter"], "nada", True)
        c = self.canvas()
        for li, ln in enumerate(it["lines"]):
            for x, w, at in ln.get("marks", []):
                b = t - at
                if b < 0:
                    continue
                px, (a0, a1) = ln["px"], ln["ink"]
                if it["mark"] in ("caixa", "papel"):
                    part = {**ln, "x": x, "w": w - .10 * px, "strong": True, "on": "block" if it["mark"] == "caixa" else "accent", "role": "ink" if it["mark"] == "papel" else ln["role"]}
                    self.ground(c, part, 0, {**it, "n": li}, b, 9, t)
                elif it["mark"] == "traco":
                    q = out(b - .08, .4, 3)
                    e = [(x - w / 2 + w * i / 20, a1 + .10 * px + .05 * px * math.sin(i / 3.2) + .03 * px * self.boil(t, i // 4, li)) for i in range(int(20 * q) + 1)]
                    self.pen(c, e, self.c8("accent"), .075 * px)
        if it.get("sign"):
            s, p = it["sign"], out(u - .35, .8)
            T = self.type["base"]
            wide = T.width(s["text"], s["px"])
            gap = .16 * s["px"] * p                 # the letters open up as they appear
            tot = wide + gap * (len(s["text"]) - 1)
            self.ink.wipe()
            for i, (ch, cx, _) in enumerate(T.set(s["text"], s["px"])):
                mk, ox, oy = T.mask(ch, s["px"])
                self.ink.blit(mk, matrix(self.W / 2 - tot / 2 + cx + gap * i, s["y"], ox, oy), self.col["paper"], .9 * p)
            sg = self.ink.c.copy()
        else:
            sg = None
        h = t - land
        jolt = math.exp(-8 * h) if 0 <= h < .5 else 0

        def jump(im):
            return zoomed(im, 1 + .035 * jolt, self.W / 2, .42 * self.H, .006 * self.W * jolt * math.sin(50 * h), 0) if jolt else im
        if only == "seen":                          # only the letters, not their boxes, and where the jump takes them
            r = [v for v in (txt, sg) if v is not None]
            return jump(r[0] if len(r) == 1 else cv2.add(cv2.multiply(r[0], cv2.merge([255 - sg[:, :, 3]] * 4), scale=1 / 255), sg)) if r else None
        if only:
            r = c if txt is None else cv2.add(cv2.multiply(c, cv2.merge([255 - txt[:, :, 3]] * 4), scale=1 / 255), txt)
            return r if sg is None else cv2.add(cv2.multiply(r, cv2.merge([255 - sg[:, :, 3]] * 4), scale=1 / 255), sg)
        p = smooth(u, .45)
        far = soft(zoomed(im, 1 + .10 * p + .02 * u, self.W / 2, .42 * self.H), 8, .3 + 3.4 * p)
        bg = cv2.addWeighted(im, 1 - p, far, p, 0)
        d = it["dark"] * p
        bg = cv2.addWeighted(bg, 1 - d, np.full_like(bg, [int(255 * v) for v in self.col["ink"]]), d, 0)
        back = self.canvas()
        if self.s["family"] in ("contorno-cinema", "contagem-neon", "caixa-cobalto", "brilho-noturno"):
            self.grade(back, it, t, u, 9)
            bg = cv2.addWeighted(lay(bg, back), .30, bg, .70, 0)
        elif self.s["family"] in ("cinetica-pastel", "soco-pb", "pb-rubro", "livre", "bloco-amarelo", "faixa-vermelha"):
            self.eco(back, {**it, "lines": [{"text": it["key"]}]}, t, u, 9)
            bg = cv2.addWeighted(lay(bg, back), .20, bg, .80, 0)
        else:
            soft_idle = self.sg["idle"] == "flutua"     # calm letters, so the rays behind them carry the movement
            self.raios(back, {**it, "box": [0, .2 * self.H, self.W, .7 * self.H]}, (1.0 if soft_idle else .35) * t, u, 9)
            k = .20 if soft_idle else .12
            bg = cv2.addWeighted(lay(bg, back), k, bg, 1 - k, 0)
        bg = self.light(bg, t, .55 * p, spots=2)    # side light over a dark edge
        bg = mul(bg, cv2.addWeighted(self.vig, p, np.full_like(self.vig, 255), 1 - p, 0))
        front = self.canvas()
        self.poeira(front, it, t, u, 9)
        if self.sg.get("final") == "pixel":         # squares that pile up from the floor
            q = self.W / 15
            for i in range(16):
                for j in range(int(2 + 4 * rnd(i, 8))):
                    a = u - .25 - .05 * j - .4 * rnd(i, 9)
                    if a > 0:
                        y = self.H - q * (j + 1) * 1 - (1 - bounce(a, .5)) * .6 * self.H
                        self.fill(front, [(i * q, y), (i * q + q - 3, y), (i * q + q - 3, y + q - 3), (i * q, y + q - 3)], self.c8(("accent", "paper", "block")[int(3 * rnd(i, j, 2))], .95))
        bg = lay(bg, front)
        if t > land:                                # the last word lands
            self.particulas(back := self.canvas(), {**it, "land": 0}, t, t - land, 9, 46, 1.35)
            bg = lay(bg, back)
        bg = lay(bg, c)
        if txt is not None:
            txt = self.safe(txt, c)
            bg = lay(self.shade(bg, txt, .5, self.sg.get("glow", 0) * .8, ground=c), txt)
        if sg is not None:
            bg = lay(bg, sg)
        if u < .12:
            a = it["flash"] * (1 - u / .12)
            bg = cv2.addWeighted(bg, 1 - a, np.full_like(bg, [int(255 * v) for v in self.col["accent"]]), a, 0)
        return self.grain(jump(bg), f, .45 * p)

    # ---- palco-papel: paper stage on top, boards that grow, camera below and full at the climax

    def pontos(self, c, it, t, u, left):
        """Dots of the paper, drifting slowly. The idle movement of the palco-papel family."""
        step = self.W / 18
        off = (t * 7) % step
        for i in range(19):
            for j in range(12):
                x, y = i * step - off, j * step + (off if i % 2 else -off)
                if 0 <= y < .44 * self.H:
                    cv2.circle(c, (int(x * 16), int(y * 16)), int(.0035 * self.W * 16), self.c8("accent", .35), -1, cv2.LINE_AA, 4)

    def _palco_face(self, t):
        """Face centre, top and width in pixels, smoothed over a moment so the camera does not jitter."""
        got = [self.face(t + d, True) for d in (-.35, 0, .35)]
        got = [f for f in got if f]
        if not got:
            return None
        f = np.median(np.array(got), axis=0)
        return (f[0] + f[2]) / 2, f[1], f[2] - f[0], f[3] - f[1]

    def _palco_camera(self, im, t, stage_h):
        """The speaker below the paper, tighter than the full frame, face whole and uncovered. Full frame at the climax."""
        W, H = self.W, self.H
        cam_h = int(round(H - stage_h))
        if cam_h >= H - 2:
            return im.copy()
        face = self._palco_face(t)
        if face:
            cx, top, fw, fh = face
            cw = min(W, max(.94 * W, 4.2 * fw))   # head to below the knees, never cut at the waist
        else:
            cx, top, cw = W / 2, .16 * H, W
        ch = cw * cam_h / W
        if ch > H:
            ch, cw = H, H * W / cam_h
        # The face sits low enough that the caption pill on the seam never touches it.
        y0 = min(max(top - .16 * ch, 0), H - ch)
        x0 = min(max(cx - cw / 2, 0), W - cw)
        p = clamp(stage_h / (.44 * H)) if stage_h else 0.0     # 1 on the stage, 0 full screen: grow the crop back
        x0, y0, cw, ch = x0 * p, y0 * p, cw + (W - cw) * (1 - p), ch + (H - ch) * (1 - p)
        crop = im[int(y0):int(y0 + ch), int(x0):int(x0 + cw)]
        cam = cv2.resize(crop, (W, cam_h), interpolation=cv2.INTER_LINEAR)
        out = np.zeros((H, W, 3), np.uint8)
        out[int(round(stage_h)):int(round(stage_h)) + cam_h] = cam
        return out

    def _palco_text(self, c, el, t):
        u = t - el["at"]
        if u < 0:
            return
        T, px = self.type[el.get("font", "base")], el["px"]
        s = .72 + .28 * spring(u, 2.9, .5)
        a = clamp(u / .06) if el["at"] > 0 else 1.0
        wide = T.width(el["text"], px) * s
        x = el["x"] - wide / 2 if el.get("align") == "center" else el["x"]
        bob = .0035 * self.H * math.sin(2.1 * t + el["x"] / 120)   # the paper breathes, nothing stands frozen
        col = tuple(v / 255 for v in self.c8(el["role"])[:3])
        self.ink.c = c
        self.ink.box = None
        for ch, centre, _ in T.set(el["text"], px):
            m, ox, oy = T.mask(ch, px)
            self.ink.blit(m, matrix(x + centre * s, el["y"] + bob, ox, oy, s, s), col, a)

    def _palco_ink(self, t, dots=False):
        """Only what is drawn on the paper (and the climax pill text): the letters the gate measures."""
        c = self.canvas()
        if dots and t < self.s.get("palco", {}).get("climax_start", 1e9):
            self.pontos(c, {}, t, t, 9)
        for it in self.active(t):
            for el in it.get("elements", []):
                kind, u = el["kind"], t - el.get("at", it["start"])
                if kind == "text":
                    self._palco_text(c, el, t)
                elif kind == "icon" and u >= 0:
                    bob = .006 * self.H * math.sin(2.2 * t + el["x"] / 90)
                    self.icon(c, el["icon"], el["x"], el["y"] + bob, el["size"], u, t,
                              roles={"a": "block", "b": "paper", "c": "ink"})
                elif kind == "rule" and u >= 0:
                    p = clamp((t - el["at"]) / max(.1, el["until"] - el["at"]))
                    self.pen(c, [(el["x0"], el["y"]), (el["x1"], el["y"])], self.c8("ink", .35), .006 * self.W)
                    self.pen(c, [(el["x0"], el["y"]), (el["x0"] + (el["x1"] - el["x0"]) * p, el["y"])],
                             self.c8("block"), .008 * self.W)
                elif kind in ("line", "route") and u >= 0:
                    pts = [tuple(q) for q in el["points"]]
                    total = sum(math.dist(a, b) for a, b in zip(pts, pts[1:])) or 1
                    want = total * out(u, max(.2, el["until"] - el["at"]), 2)
                    drawn, left = [pts[0]], want
                    for a, b in zip(pts, pts[1:]):
                        d = math.dist(a, b)
                        if left >= d:
                            drawn.append(b)
                            left -= d
                        else:
                            drawn.append((a[0] + (b[0] - a[0]) * left / d, a[1] + (b[1] - a[1]) * left / d))
                            break
                    self.pen(c, pts, self.c8("ink", .30), .010 * self.W)
                    self.pen(c, drawn, self.c8("block"), .015 * self.W)
                    for q in pts:
                        cv2.circle(c, (int(q[0] * 16), int(q[1] * 16)), int(.012 * self.W * 16),
                                   self.c8("block"), -1, cv2.LINE_AA, 4)
                    if kind == "route" and drawn:
                        hx, hy = drawn[-1]
                        cv2.circle(c, (int(hx * 16), int(hy * 16)), int(.020 * self.W * 16), self.c8("ink"), -1, cv2.LINE_AA, 4)
                        cv2.circle(c, (int(hx * 16), int(hy * 16)), int(.009 * self.W * 16), self.c8("paper"), -1, cv2.LINE_AA, 4)
                elif kind == "step" and u >= 0:
                    r = el["size"] / 2 * (.7 + .3 * spring(u, 2.9, .5))
                    cv2.circle(c, (int(el["x"] * 16), int(el["y"] * 16)), int(r * 16), self.c8("block"), -1, cv2.LINE_AA, 4)
                    if u < .8:                      # a ring that opens when the step lands
                        rr = r * (1 + .9 * out(u, .8))
                        self.pen(c, self.arc(el["x"], el["y"], rr, 0, 360), self.c8("block", .8 * (1 - out(u, .8))), .006 * self.W)
                    self._palco_text(c, {"text": str(el["n"]), "x": el["x"], "y": el["y"], "px": int(el["size"] * .62),
                                         "role": "paper", "at": el["at"] - .2, "align": "center", "font": "display"}, t)
                elif kind == "dot" and u >= 0:
                    r = el["size"] * (.7 + .3 * spring(u, 2.9, .5)) * (1 + .12 * math.sin(3 * t))
                    cv2.circle(c, (int(el["x"] * 16), int(el["y"] * 16)), int(r * 16), self.c8("block"), -1, cv2.LINE_AA, 4)
            if it.get("sign") and t >= it["start"] + .3:
                s = it["sign"]
                self._palco_text(c, {"text": s["text"], "x": self.W / 2, "y": s["y"], "px": s["px"], "role": "paper",
                                     "at": it["start"], "align": "center", "font": "base"}, t)
        return c

    def palco_frame(self, im, f, only=False):
        t = f / self.F
        if only:
            return self._palco_ink(t)
        climax = self.s.get("palco", {}).get("climax_start", 1e9)
        stage_h = .44 * self.H * (1 - smooth(t - climax, .45))
        out = self._palco_camera(im, t, stage_h)
        if stage_h > 2:
            paper = np.array([int(255 * v) for v in self.col["paper"]], np.uint8)
            out[:int(round(stage_h))] = paper
            dots = self.canvas()
            self.pontos(dots, {}, t, t, 9)
            out = lay(out, dots)
            cv2.line(out, (0, int(round(stage_h))), (self.W, int(round(stage_h))),
                     tuple(int(255 * v) for v in self.col["block"]), max(3, int(.005 * self.H)))
        for it in self.active(t):                   # the climax pill, dark over the full camera
            for el in it.get("elements", []):
                if el["kind"] == "pill":
                    x0, y0, x1, y1 = (int(v) for v in el["box"])
                    r = int(.035 * self.W)
                    ink = tuple(int(255 * v) for v in self.col["ink"])
                    cv2.rectangle(out, (x0 + r, y0), (x1 - r, y1), ink, -1)
                    cv2.rectangle(out, (x0, y0 + r), (x1, y1 - r), ink, -1)
                    for qx, qy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
                        cv2.circle(out, (qx, qy), r, ink, -1, cv2.LINE_AA)
        return lay(out, self._palco_ink(t))

    # ---- one frame

    def active(self, t):
        return [it for it in self.s["items"] if it["start"] <= t < it["end"]]

    def frame(self, im, f):
        t = f / self.F
        if self.s.get("family") == "palco-papel":
            return self.palco_frame(im, f)
        if self.quadro:
            return self.quadro.frame(im, t)
        im = self.macro(im, t, f)
        for it in self.active(t):
            im = {"card": self.card, "closing": self.closing}.get(it["kind"], self.word)(im, it, t, f)
        return im

    def moving(self, n=7):
        """How alive each moment is, measured on flat gray: share of the drawn pixels that change within two frames, n times along it."""
        res = []
        gray = np.full((self.H, self.W, 3), 110, np.uint8)
        small = lambda f: cv2.resize(self.frame(gray, f), (180, 180 * self.H // self.W), interpolation=cv2.INTER_AREA if self.W > 180 else cv2.INTER_LINEAR).astype(np.int16)  # noqa: E731
        macros, self.s["macros"] = self.s.get("macros"), []

        def body(im, face):                         # there is no person on gray, so a plain figure stands in for him
            if face is None:
                return None
            m, (x0, y0, x1, y1) = np.zeros((self.H, self.W), np.uint8), face
            w = x1 - x0
            cv2.rectangle(m, (int(x0 - .8 * w), int(y1)), (int(x1 + .8 * w), self.H), 255, -1)
            cv2.rectangle(m, (int(x0), int(y0)), (int(x1), int(y1)), 255, -1)
            cv2.rectangle(m, (int(x0 - .3 * w), int(y0 - .3 * (y1 - y0))), (int(x1 + .3 * w), int(y0 + .25 * (y1 - y0))), 255, -1)
            return m
        self.sp.cut = body
        for it in list(self.s["items"]):
            if it["kind"] in ("palco", "cenas"):
                continue
            a, b = int(it["start"] * self.F) + 2, int(it["end"] * self.F) - 4
            if self.quadro or self.s.get("family") == "palco-papel":   # the paper itself is not movement: measure the ink on it
                ink = lambda f: cv2.resize(self.quadro.ink(f / self.F) if self.quadro else self._palco_ink(f / self.F, dots=True)[:, :, 3], (180, 180 * self.H // self.W),  # noqa: E731
                                           interpolation=cv2.INTER_AREA)
                def ink_change(f):
                    a_, b_ = ink(f).astype(np.int16), ink(f + 10).astype(np.int16)   # boards grow on words: measure over a third of a second
                    drawn = (a_ > 14) | (b_ > 14)
                    return min(1.0, float((np.abs(a_ - b_) > 12).sum() / max(1, drawn.sum())))
                res.append((it, [ink_change(f) for f in np.linspace(a, max(a, b), n).astype(int)]))
            else:
                res.append((it, [change(small(f), small(f + 2), 110) for f in np.linspace(a, max(a, b), n).astype(int)]))
        self.s["macros"] = macros
        return res

    def letters(self, f, seen=False):
        """Only the letters of one frame (premultiplied BGRA), for the checks. None when there are none. seen: where the jump of the picture takes them."""
        t, r = f / self.F, None
        if self.s.get("family") == "palco-papel":
            return self._palco_ink(t)
        if self.quadro:
            return self.quadro.letters(t)
        for it in self.active(t):
            c = {"card": self.card, "closing": self.closing}.get(it["kind"], self.word)(None, it, t, f, only="seen" if seen else True)
            r = c if r is None or c is None else cv2.add(r, c)
        return r


def change(a, b, flat):
    """Share of what is drawn (not flat) in two pictures that differs from one to the other."""
    drawn = (np.abs(a - flat).max(2) > 14) | (np.abs(b - flat).max(2) > 14)
    return min(1.0, float((np.abs(a - b).max(2) > 12).sum() / max(1, drawn.sum())))


# ---------------------------------------------------------------- files

def path_of(ass):
    return Path(ass).with_suffix(".kinetic.json")


def voice_of(x, sr, fps, n):
    """Loudness of the voice for each frame, 0 to 1. x: samples, one channel."""
    k = sr / fps
    v = np.array([np.sqrt((x[int(i * k):int((i + 1) * k)].astype(np.float32) ** 2).mean() + 1e-9) if int(i * k) < len(x) else 0 for i in range(n)], np.float32)
    top = float(np.percentile(v, 95)) or 1.0
    return np.clip(v / top, 0, 1) ** .8


def run(ass, src, dst, voice=None):
    """Read raw BGR frames from src, draw, write them to dst."""
    st = Stage(read_json(path_of(ass)), voice)
    size, f = st.W * st.H * 3, 0
    while len(b := src.read(size)) == size:
        if st.active(f / st.F) or any(a <= f / st.F < z for a, z in st.s.get("macros", [])):
            im = st.frame(np.frombuffer(b, np.uint8).reshape(st.H, st.W, 3), f)
            b = np.ascontiguousarray(im).tobytes()
        dst.write(b)
        f += 1
    save(ass, st.s)                                 # with what was decided on seeing the pictures
    return f


def save(ass, spec):
    write_json(path_of(ass), spec)


def font_file(d):
    f = Path(d["file"]).expanduser()
    return str(f if f.is_absolute() else FONTS / f)
