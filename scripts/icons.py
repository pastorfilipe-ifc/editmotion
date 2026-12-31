"""Simple icons and shapes drawn here as vector paths for libass. Nothing is downloaded, so there is no licence to check."""
import math

from common import norm

# ---- path helpers. Shapes turn clockwise and holes the other way, because libass fills by winding.


def _area(p):
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(p, p[1:] + p[:1]))


def poly(p, hole=False):
    p = [tuple(map(float, q)) for q in p]
    if (_area(p) < 0) != hole:
        p = p[::-1]
    return f"m {p[0][0]:.1f} {p[0][1]:.1f} l " + " ".join(f"{x:.1f} {y:.1f}" for x, y in p[1:])


def circle(x, y, r, hole=False, ry=None, n=20):
    ry = ry or r
    return poly([(x + r * math.cos(2 * math.pi * i / n), y + ry * math.sin(2 * math.pi * i / n)) for i in range(n)], hole)


def _round(x, y, w, h, r):
    r, p = min(r, w / 2, h / 2), []
    for cx, cy, a in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
        p += [(cx + r * math.cos(math.radians(a + d)), cy + r * math.sin(math.radians(a + d))) for d in (0, 18, 36, 54, 72, 90)]
    return p


def rrect(w, h, r, hole=False):
    return poly(_round(0, 0, w, h, r), hole)


def rect(w, h):
    return poly([(0, 0), (w, 0), (w, h), (0, h)])


def stroke(points, w):
    """A thick line with round ends, as a union of shapes."""
    out = []
    for (a, b), (c, d) in zip(points, points[1:]):
        n = math.hypot(c - a, d - b) or 1
        u, v = -(d - b) / n * w / 2, (c - a) / n * w / 2
        out.append(poly([(a + u, b + v), (c + u, d + v), (c - u, d - v), (a - u, b - v)]))
    return " ".join(out + [circle(x, y, w / 2, n=12) for x, y in points])


def frame(size):
    """Two empty corners, so that every layer of one icon has the same centre and scales together."""
    return f"m 0 0 l 0 0 0 0 m {size:.0f} {size:.0f} l {size:.0f} {size:.0f} {size:.0f} {size:.0f}"


def rays(w, h, size):
    """Short strokes around a w x h block."""
    W, H, out = w + 4 * size, h + 4 * size, []
    for a in (-152, -128, -52, -28, 28, 52, 128, 152):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        k = min((w / 2) / abs(c), (h / 2) / abs(s))
        x, y = k * c, k * s
        out.append(stroke([(W / 2 + x + .55 * size * c, H / 2 + y + .55 * size * s), (W / 2 + x + 1.5 * size * c, H / 2 + y + 1.5 * size * s)], .24 * size))
    return f"m 0 0 l 0 0 0 0 m {W:.0f} {H:.0f} l {W:.0f} {H:.0f} {W:.0f} {H:.0f} " + " ".join(out)


def brush(w, h):
    """An underline that is thicker in the middle, like a pen stroke."""
    top = [(w * i / 12, h * .5 - h * (.18 + .32 * math.sin(math.pi * i / 12)) + h * .25 * math.sin(i / 12 * 5)) for i in range(13)]
    low = [(w * i / 12, h * .5 + h * (.18 + .32 * math.sin(math.pi * i / 12)) + h * .25 * math.sin(i / 12 * 5)) for i in range(12, -1, -1)]
    return poly([(x, max(0, y)) for x, y in top + low])


def torn(w, h, seed=0):
    """A strip of paper: clean above and below, torn at both ends. Always the same for the same seed."""
    e, n = .16 * h, 7
    j = lambda i: ((math.sin(12.9898 * (i + 1 + 17 * seed)) * 43758.5453) % 1)  # noqa: E731
    right = [(w - e * j(i), h * i / n) for i in range(n + 1)]
    left = [(e * j(i + 40), h * i / n) for i in range(n, -1, -1)]
    top = [(w * i / 6, .035 * h * j(i + 80)) for i in range(1, 6)]
    low = [(w * i / 6, h - .035 * h * j(i + 120)) for i in range(5, 0, -1)]
    return f"m 0 0 l 0 0 0 0 m {w:.0f} {h:.0f} l {w:.0f} {h:.0f} {w:.0f} {h:.0f} " + poly([left[-1], *top, *right, *low, *left[:-1]])


def oval(w, h, t):
    """A loop drawn by hand around a block, not quite closed on itself."""
    p = [(w / 2 + (w / 2 - t) * (1 - .05 * i / 40) * math.cos(math.radians(-115 + 395 * i / 40)),
          h / 2 + (h / 2 - t) * (1 - .10 * i / 40) * math.sin(math.radians(-115 + 395 * i / 40))) for i in range(41)]
    return f"m 0 0 l 0 0 0 0 m {w:.0f} {h:.0f} l {w:.0f} {h:.0f} {w:.0f} {h:.0f} " + stroke(p, t)


def window(W, H, m, r):
    """The whole screen with a rounded hole, for a frame around the picture."""
    return poly([(0, 0), (W, 0), (W, H), (0, H)]) + " " + poly(_round(m, m, W - 2 * m, H - 2 * m, r), True)


def dots(W, H, step):
    """Halftone: dots that grow towards the bottom."""
    out, y, k = [f"m 0 0 l 0 0 0 0 m {W} {H} l {W} {H} {W} {H}"], step / 2, 0
    while y < H * 1.04:
        r = step * .42 * (y / H) ** 1.3
        if r > 1.5:
            x = step / 2 + (step / 2 if k % 2 else 0)
            while x < W + step / 2:
                out.append(circle(x, y, r, n=10))
                x += step
        y, k = y + step * .87, k + 1
    return " ".join(out)


# ---- icons on a 100 x 100 grid. Layers from back to front: a = main colour, b = ground colour (cuts out), c = detail colour.

def _arc(x, y, r, a, b, n=12):
    return [(x + r * math.cos(math.radians(a + (b - a) * i / n)), y + r * math.sin(math.radians(a + (b - a) * i / n))) for i in range(n + 1)]


def _heart():
    p = []
    for i in range(40):
        t = 2 * math.pi * i / 40
        p.append((50 + 2.7 * 16 * math.sin(t) ** 3, 46 - 2.7 * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))))
    return p


def _star(n=5, R=48, r=20, x=50, y=52):
    return [(x + (r if i % 2 else R) * math.sin(math.pi * i / n), y - (r if i % 2 else R) * math.cos(math.pi * i / n)) for i in range(2 * n)]


def _gear():
    p = []
    for i in range(8):
        for d, r in ((-13, 36), (-9, 48), (9, 48), (13, 36)):
            a = math.radians(45 * i + d)
            p.append((50 + r * math.cos(a), 50 + r * math.sin(a)))
    return p


def _drop():
    return [(50, 4)] + [(50 + 32 * math.cos(math.radians(a)), 64 + 32 * math.sin(math.radians(a))) for a in range(-28, 209, 14)]


def _flame(s=1.0, y=96):
    p = [(50, 0), (62, 20), (78, 38), (84, 62), (74, 86), (50, 96), (26, 86), (16, 62), (24, 44), (34, 50), (38, 28)]
    return [(50 + (x - 50) * s, y - (96 - v) * s) for x, v in p]


R = _round
ICONS = {
    "mochila": [("a", [stroke(_arc(50, 18, 13, 180, 360), 7), poly(R(18, 16, 64, 80, 22)), poly(R(6, 50, 14, 36, 6)), poly(R(80, 50, 14, 36, 6))]),
                ("b", [poly(R(28, 52, 44, 34, 7)), poly(R(34, 30, 32, 7, 3))]), ("a", [poly(R(32, 64, 36, 5, 2)), poly(R(46, 64, 8, 13, 3))])],
    "carro": [("a", [poly([(18, 50), (30, 26), (70, 26), (82, 50)]), poly(R(6, 46, 88, 30, 10)), circle(26, 78, 12), circle(74, 78, 12)]),
              ("b", [poly([(28, 47), (36, 33), (48, 33), (48, 47)]), poly([(53, 47), (53, 33), (64, 33), (72, 47)]), circle(26, 78, 5), circle(74, 78, 5)]),
              ("c", [poly(R(84, 54, 8, 7, 3)), poly(R(8, 54, 8, 7, 3))])],
    "casa": [("a", [poly([(50, 6), (96, 48), (86, 48), (86, 94), (14, 94), (14, 48), (4, 48)])]), ("b", [poly(R(41, 58, 18, 36, 3)), poly(R(22, 54, 12, 12, 2)), poly(R(66, 54, 12, 12, 2))])],
    "escola": [("a", [stroke([(50, 4), (50, 30)], 4), poly([(50, 24), (80, 46), (20, 46)]), poly([(4, 52), (96, 52), (96, 94), (4, 94)])]),
               ("c", [poly([(52, 4), (74, 11), (52, 18)])]),
               ("b", [poly(R(42, 68, 16, 26, 3)), *[poly(R(x, y, 10, 10, 2)) for x in (12, 26, 64, 78) for y in (60, 76)], circle(50, 39, 4)])],
    "cruz": [("a", [poly(R(41, 4, 18, 92, 4)), poly(R(18, 28, 64, 18, 4))])],
    "coracao": [("a", [poly(_heart())]), ("b", [stroke(_arc(32, 36, 14, 175, 265, 6), 5)])],
    "livro": [("a", [poly([(50, 20), (34, 12), (6, 12), (6, 82), (34, 82), (50, 90), (66, 82), (94, 82), (94, 12), (66, 12)])]),
              ("b", [stroke([(50, 24), (50, 84)], 3), stroke([(16, 30), (38, 32)], 4), stroke([(16, 46), (38, 48)], 4), stroke([(16, 62), (38, 64)], 4),
                     poly(R(70, 26, 6, 38, 2)), poly(R(61, 37, 24, 6, 2))])],
    "peso": [("a", [stroke(_arc(50, 30, 19, 150, 390), 10), poly([(28, 42), (72, 42), (92, 94), (8, 94)])]), ("b", [stroke([(36, 72), (64, 72)], 8)])],
    "relogio": [("a", [circle(50, 50, 46)]), ("b", [circle(50, 50, 36)]), ("a", [stroke([(50, 26), (50, 52), (67, 62)], 7)])],
    "gota": [("a", [poly(_drop())]), ("b", [stroke(_arc(50, 64, 20, 100, 170, 6), 6)])],
    "lampada": [("a", [circle(50, 38, 32), poly([(34, 60), (66, 60), (62, 78), (38, 78)]), poly(R(37, 81, 26, 6, 3)), poly(R(42, 90, 16, 6, 3))]),
                ("b", [stroke([(40, 42), (46, 50), (50, 42), (54, 50), (60, 42)], 4), stroke([(50, 52), (50, 72)], 4)])],
    "seta": [("a", [stroke([(10, 50), (84, 50)], 14), stroke([(56, 20), (88, 50), (56, 80)], 14)])],
    "curva": [("a", [stroke([(20, 94), (20, 52), *_arc(42, 52, 22, 180, 270, 6), (78, 30)], 14), stroke([(60, 8), (84, 30), (60, 52)], 14)])],
    "telefone": [("a", [poly(R(24, 2, 52, 96, 11))]), ("b", [poly(R(30, 14, 40, 66, 3)), circle(50, 89, 4)]), ("c", [poly(R(36, 24, 28, 14, 4))])],
    "chama": [("a", [poly(_flame())]), ("c", [poly(_flame(.5, 92))])],
    "estrela": [("a", [poly(_star())])],
    "pessoas": [("a", [circle(50, 26, 16), poly(R(26, 48, 48, 48, 22)), circle(16, 40, 10), circle(84, 40, 10), poly(R(2, 54, 20, 34, 10)), poly(R(78, 54, 20, 34, 10))])],
    "crianca": [("a", [circle(50, 26, 20), poly(R(32, 50, 36, 34, 12)), stroke([(34, 58), (14, 42)], 9), stroke([(66, 58), (86, 42)], 9), stroke([(42, 80), (40, 94)], 10), stroke([(58, 80), (60, 94)], 10)]),
                ("b", [circle(43, 25, 3), circle(57, 25, 3), stroke(_arc(50, 28, 9, 30, 150, 6), 3)])],
    "colo": [("a", [circle(38, 18, 14), poly(R(18, 36, 42, 60, 16)), circle(74, 38, 10), stroke([(30, 52), (56, 66), (84, 58)], 12), stroke([(72, 52), (80, 74)], 12)]),
             ("b", [stroke([(34, 76), (58, 80), (80, 72)], 3)])],
    "chave": [("a", [circle(26, 50, 22), stroke([(44, 50), (92, 50)], 11), stroke([(74, 50), (74, 68)], 10), stroke([(89, 50), (89, 66)], 10)]), ("b", [circle(24, 50, 9)])],
    "sol": [("a", [circle(50, 50, 24), *[stroke([(50 + 34 * math.cos(math.radians(a)), 50 + 34 * math.sin(math.radians(a))), (50 + 45 * math.cos(math.radians(a)), 50 + 45 * math.sin(math.radians(a)))], 8) for a in range(0, 360, 45)]])],
    "balao": [("a", [poly(R(4, 10, 92, 62, 16)), poly([(22, 66), (46, 66), (22, 94)])]), ("b", [circle(30, 41, 6), circle(50, 41, 6), circle(70, 41, 6)])],
    "engrenagem": [("a", [poly(_gear())]), ("b", [circle(50, 50, 15)])],
    "montanha": [("a", [poly([(2, 90), (38, 20), (58, 58), (68, 42), (98, 90)])]), ("c", [poly([(38, 20), (28, 40), (36, 46), (41, 38), (48, 42)])]), ("a", [circle(80, 20, 9)])],
    "dinheiro": [("a", [circle(50, 50, 46)]), ("b", [circle(50, 50, 38)]), ("a", [stroke([*_arc(50, 39, 12, -20, -270, 8), *_arc(50, 62, 12, -90, 160, 8)], 7), stroke([(50, 18), (50, 82)], 6)])],
    "nota": [("a", [stroke([(36, 78), (36, 16), (80, 8), (80, 68)], 9), circle(25, 80, 15, ry=11), circle(69, 70, 15, ry=11), poly([(32, 14), (84, 5), (84, 24), (32, 33)])])],
    "seta-curva": [("a", [stroke([(62, 2), (48, 22), (44, 46), (50, 74)], 10), stroke([(26, 62), (52, 90), (72, 56)], 10)])],
}
NAMES = sorted(k for k in ICONS if k != "seta-curva")
WORDS = {
    "mochila": "mochila mala bagagem", "carro": "carro onibus viagem dirigir estrada transito", "casa": "casa lar porta moradia", "escola": "escola colegio faculdade aula professor",
    "cruz": "cruz calvario salvacao igreja cristo evangelho", "coracao": "coracao amor paixao amar", "livro": "biblia livro palavra versiculo leitura escritura", "peso": "peso fardo carga",
    "relogio": "relogio tempo hora minuto atraso", "gota": "agua lagrima choro chuva batismo sede", "lampada": "ideia luz lampada", "curva": "esquina curva desvio", "seta": "caminho direcao frente",
    "telefone": "telefone celular whatsapp instagram mensagem", "chama": "fogo chama espirito avivamento", "estrela": "estrela milagre sonho", "pessoas": "familia povo multidao amigos irmaos",
    "crianca": "crianca filho filha bebe menino menina", "chave": "chave segredo", "sol": "sol manha dia", "balao": "conversa conselho pergunta resposta",
    "engrenagem": "oficina trabalho maquina problema conserto", "montanha": "montanha monte deserto", "dinheiro": "dinheiro divida salario conta dizimo oferta", "nota": "musica louvor cancao"}
_BY = {w: k for k, v in WORDS.items() for w in v.split()}
SKIP = {"dia", "palavra", "conta", "frente", "hora", "monte", "minuto", "filha", "filho", "casa"}     # too common to call for a card on their own


def match(word):
    """The icon of a word, with a plain plural, or None. Common words only when somebody asks for them by name."""
    t = norm(word)
    for x in (t, t[:-1] if t.endswith("s") else t):
        if x in _BY and x not in SKIP:
            return _BY[x]
    return None


def _scaled(path, k):
    return " ".join(x if x in ("m", "l") else f"{float(x) * k:.1f}" for x in path.split())


def layers(name, size):
    k = size / 100
    return [(role, frame(size) + " " + " ".join(_scaled(p, k) for p in paths)) for role, paths in ICONS[name]]


def path(name, size):
    return layers(name, size)[0][1]
