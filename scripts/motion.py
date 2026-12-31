"""Motion design layer: animated title, giant words, live captions, icon cards, closing card, progress bar, camera kicks and sounds.

plan() decides what happens and when, always on a spoken word. build() draws it as two ASS files: the text (checked against
the safe area) and the full screen graphics under it. libass animates everything, so the render stays one ffmpeg pass.
"""
import copy
import math
import re
from pathlib import Path

import numpy as np

import cenas
import icons
import kinetic
import meaning
import palco
from common import SR, ass_color, ass_font_scale, contrast, font_path, norm, read_json, write_json

LOOKS = ("caixa", "dupla", "papel", "brilho", "contorno", "texto")       # titles and giant words that only the families use
WORDS = ("brilho", "serifa", "contorno", "papel", "oval", "pb", "barra", "cinetica")
GROW = 1.10                 # peak of the overshoot. Every size leaves room for it inside the safe area
FACE_Y = .42                # vertical centre of the zoom, the same as in render.zoom_filter
TS_END = re.compile(r"[.?!…]$")


def on(style):
    return bool(style.get("motion", {}).get("enabled"))


def kinetic_on(style):
    """The engine of kinetic.py. Old edits have no 'engine' and keep what they were approved with."""
    return on(style) and style["motion"].get("engine", "classico") == "cinetico" and not style["motion"].get("static")


def palette(style):
    """Accent, ink (dark) and paper (light), and the text colour that reads on the accent."""
    m = style["motion"]
    accent = m["accent"] or style["caption"]["highlight_color"]
    return {"accent": accent, "ink": m["ink"], "paper": m["paper"],
            "on_accent": max(m["ink"], m["paper"], key=lambda c: contrast(c, accent))}


# ---------------------------------------------------------------- what happens and when

def hook_end(style, total_s):
    return min(float(style["hook"]["seconds"]), total_s) if style["hook"].get("text") else 0.0


def pick_closing(words, wanted, st):
    """(first, last) word of the closing phrase. A phrase chosen by the agent, else the end of the last sentence."""
    if not words or wanted == "off" or not st["closing"]:
        return None, False
    n = [norm(w["text"]) for w in words]
    if wanted and wanted != "auto":
        p = [norm(x) for x in wanted.split() if norm(x)]
        at = [i for i in range(len(n) - len(p) + 1) if p and n[i:i + len(p)] == p]
        if at:
            return (at[-1], at[-1] + len(p) - 1), False
    last, best = len(words) - 1, None
    for i in range(last - 3, max(-1, last - st["closing_max_words"]), -1):
        if i < 0:
            break
        end = words[i - 1]["text"][-1] if i else "."
        if end in ".?!…,;:" and words[last]["end"] - words[i]["start"] >= 1.5:
            best = i
            if end in ".?!…":
                break
    return ((best, last) if best is not None else None), bool(wanted and wanted != "auto")


def pick_cards(words, wanted, st, busy, total_s):
    """Full screen icon cards on a spoken word. wanted: 'carro, mochila@2, esquina=seta', None for the lexicon, 'off' for none."""
    if wanted == "off" or not words or st["cards_per_minute"] <= 0:
        return [], []
    cand, missing, chosen = [], [], bool(wanted and wanted != "auto")
    if chosen:
        for x in (x.strip() for x in wanted.split(",") if x.strip()):
            t, _, icon = (y.strip() for y in x.partition("="))
            t, _, k = t.partition("@")
            p = [norm(y) for y in t.split() if norm(y)]
            at = [i for i in range(len(words) - len(p) + 1) if p and [norm(w["text"]) for w in words[i:i + len(p)]] == p]
            at = at[int(k) - 1:int(k)] if k.isdigit() and int(k) else at[:1]
            if not at or icon and icon not in icons.NAMES:
                missing.append(x)
                continue
            cand.append((at[0], len(p), icon or icons.match(t) or "estrela"))
    else:
        seen = set()
        for i, w in enumerate(words):
            icon = icons.match(w["text"])
            if icon and icon not in seen:
                seen.add(icon)
                cand.append((i, 1, icon))
    out, most = [], max(1, round(total_s * st["cards_per_minute"] / 60))
    for i, n, icon in sorted(cand):
        a = max(0, words[i]["start"] - .08)
        b = a + st["card_s"]
        clash = any(a < q + .1 and b > p - .1 for p, q in busy) or (out and a - out[-1]["end"] < (.4 if chosen else 3.5))
        if clash or (not chosen and len(out) >= most) or b > total_s - .3:
            if chosen:
                missing.append(" ".join(w["text"] for w in words[i:i + n]).strip(".,;:!?") + " (o momento já está ocupado)")
            continue
        text = re.sub(r"^\W+|\W+$", "", " ".join(w["text"] for w in words[i:i + n])).upper()
        out.append({"text": text, "icon": icon, "start": round(a, 3), "end": round(b, 3)})
    return out, missing


def plan(pl, style, choices):
    """Adds plan['motion'] and the final hold to a timeline made by plan_edit. choices: cards, closing, lower_third."""
    st, F, words = style["motion"], pl["fps"], pl["words"]
    total = pl["total_frames"] / F
    h_end = hook_end(style, total)
    m = {"cards": [], "closing": None, "lower_third": None, "kicks": [], "sounds": [], "missing": []}
    cl, lost = pick_closing(words, choices.get("closing"), st)
    if cl and words[cl[0]]["start"] < h_end + .3:
        cl = None
    if lost:
        m["missing"].append(f"frase final \"{choices['closing']}\"")
    if cl:
        a, z = cl
        tail = z == len(words) - 1
        end = total if tail else min(words[z + 1]["start"], words[z]["end"] + .5)
        m["closing"] = {"first": a, "last": z, "start": round(max(0, words[a]["start"] - .1), 3), "end": round(end, 3), "strong": [],
                        "text": " ".join(w["text"] for w in words[a:z + 1])}
        if tail and st["closing_hold_s"] > 0:       # the last word is spoken on the last frame, and nobody could read it
            k = int(round(st["closing_hold_s"] * F))
            pl.update(hold_frames=k, total_frames=pl["total_frames"] + k)
            pl["duration_s"] = round(pl["total_frames"] / F, 3)
            pl["scenes"][-1]["f1"] = pl["total_frames"]
            total = pl["total_frames"] / F
            m["closing"]["end"] = round(total, 3)
        keep = []
        for e in pl["emphasis"]:                    # inside the closing phrase the word is highlighted, not repeated
            if m["closing"]["start"] <= e["start"] < m["closing"]["end"]:
                m["closing"]["strong"] += [i for i in range(a, z + 1) if e["start"] - .01 <= words[i]["start"] and norm(words[i]["text"]) in
                                           [norm(x) for x in e["text"].split()]][:len(e["text"].split())]
            else:
                e["end"] = min(e["end"], m["closing"]["start"])
                keep.append(e)
        pl["emphasis"] = keep
        if not m["closing"]["strong"]:
            sc = meaning.scores(words[a:z + 1])
            top = max(((s, i) for i, s in enumerate(sc) if s is not None), default=None)
            m["closing"]["strong"] = [a + top[1]] if top else [z]
    if palco.is_palco(style):
        # The stage owns the story and the climax owns the end: boards grow until the last sentence takes the screen.
        climax = palco.sentence_start(words, m["closing"]["first"]) if m["closing"] else total
        wanted = choices.get("boards")
        if not wanted and choices.get("cards") not in (None, "auto", "off"):
            wanted = "; ".join(x.split("=")[0].strip() for x in choices["cards"].split(",") if x.strip())
        boards, lost = palco.plan(words, wanted, h_end, climax, total, [e["text"] for e in pl["emphasis"]])
        m["boards"], m["palco"] = boards, {"stage_pct": palco.STAGE_PCT, "climax_start": round(climax, 3), "boards_off": wanted == "off"}
        m["missing"] += [f"board {x}" for x in lost]
    if cenas.is_cenas(style):
        sc, dark, joins, lost = cenas.plan(pl, choices.get("scenes"), style["hook"].get("text"), h_end, m["closing"], total, [e["text"] for e in pl["emphasis"]])
        m["cenas"] = {"scenes": sc, "dark": dark, "joins": joins}
        m["missing"] += [f"cena {x}" for x in lost]
    # A word said twice within the time of the first card would blink, so it stays only once.
    shown = [e for e in pl["emphasis"] if e["start"] >= h_end]
    # Moments when the picture is covered on purpose, so nobody looks for the face there.
    m["covers"] = [{"start": 0, "end": h_end}] if h_end and st["hook_look"] == "tela" and not kinetic_on(style) else []
    if st["shape"] == "tela" and not kinetic_on(style):
        for e in shown:
            e["end"] = min(e["end"], e["start"] + 1.0)
            m["covers"].append({"start": max(0, min(e["start"], e["end"] - .7)), "end": e["end"]})
    busy = [(0, h_end)] + [(e["start"], e["end"]) for e in shown] + [(b["f0"] / F, b["f1"] / F) for b in pl.get("broll", [])]
    if m["closing"]:
        busy.append((m["closing"]["start"], m["closing"]["end"]))
    if palco.is_palco(style) or cenas.is_cenas(style):
        m["cards"] = []                     # a full screen card would cover the stage: its word becomes a board instead
    else:
        m["cards"], lost = pick_cards(words, choices.get("cards"), st, busy, total)
        m["missing"] += [f"cartela {x}" for x in lost]
    if cenas.is_cenas(style):                # the drawings hide him on purpose
        m["covers"] = [{"start": s["start"], "end": s["end"]} for s in m["cenas"]["scenes"] if s["kind"] == "cartela"]
    if choices.get("lower_third") and not cenas.is_cenas(style):
        name, _, role = choices["lower_third"].partition("|")
        full = sorted(busy + [(c["start"], c["end"]) for c in m["cards"]])
        a, need = h_end + .3, 2.4
        for p, q in full:
            if a + need > p and a < q:
                a = q + .2
        if a + need <= total:
            nxt = min([p for p, _ in full if p > a] + [total])
            m["lower_third"] = {"name": name.strip(), "role": role.strip(), "start": round(a, 3), "end": round(min(a + 4, nxt - .1), 3)}
        else:
            m["missing"].append("nome e cargo (sem espaço livre)")
    m["mono"] = [(round(e["start"], 3), round(e["end"], 3)) for e in shown] if st["shape"] == "pb" else []
    count = {}
    for w in words:
        count[meaning.root(w["text"])] = count.get(meaning.root(w["text"]), 0) + 1
    if not palco.is_palco(style) and not cenas.is_cenas(style):           # the stage is calm: no camera kicks under the boards
        for e in shown:
            strong = any(count.get(meaning.root(x), 0) > 1 or norm(x) in meaning.FAITH for x in e["text"].split())
            m["kicks"].append({"f": int(round(e["start"] * F)), "zoom": st["kick_zoom"], "shake": st["shake"] if strong else 0})
    if st["sounds"]:
        if palco.is_palco(style):
            m["sounds"] += [{"t": 0.0, "kind": "whoosh"}] if h_end else []
            m["sounds"] += [{"t": round(x["at"], 3), "kind": "pop"} for b in m.get("boards", []) for x in b["items"]]
            m["sounds"] += [{"t": max(0, m["palco"]["climax_start"] - .1), "kind": "deep"}] if m["closing"] else []
        elif cenas.is_cenas(style):         # one breath of air per change of scene, a soft tick on the strong lines only
            m["sounds"] += [{"t": round(max(0, s["start"] - .16), 3), "kind": "deep" if s["kind"] == "final" else "whoosh"} for s in m["cenas"]["scenes"] if s["n"] and s["kind"] != "segue"]
            m["sounds"] += [{"t": ln["at"], "kind": "pop"} for s in m["cenas"]["scenes"] if not s["hook"] and s["kind"] != "final" for ln in s["lines"] if ln["strong"] or s["kind"] == "janela"]
        else:
            m["sounds"] += [{"t": 0.0, "kind": "whoosh"}] if h_end else []
            m["sounds"] += [{"t": e["start"], "kind": "pop"} for e in shown]
            m["sounds"] += [{"t": max(0, c["start"] - .06), "kind": "whoosh"} for c in m["cards"]]
            m["sounds"] += [{"t": max(0, m["closing"]["start"] - .1), "kind": "deep"}] if m["closing"] else []
        m["sounds"].sort(key=lambda x: x["t"])
    pl["motion"] = m
    return pl


def pivot(faces, info):
    """The height that the zoom keeps still. With the head near the top of the picture, a zoom around the middle would cut it."""
    tall = (info["height"] / info["width"]) / (16 / 9) if info["width"] / info["height"] < 9 / 16 else 1.0
    top = [(f[2] - .5) * tall + .5 for f in faces or [] if f[1] is not None]
    y = float(np.percentile(top, 10)) if len(top) > 5 else FACE_Y
    return FACE_Y if y >= .22 else round(max(.05, y), 3)


def camera(pl, W, H, f):
    """Extra zoom and shift (pixels) of the kicks at one frame. The shift always fits in the margin that the kick opens."""
    z = dx = dy = 0.0
    calm = pl.get("pivot_y", FACE_Y) / FACE_Y       # less room above a high pivot, so less shake up and down
    for k in pl.get("motion", {}).get("kicks", []):
        n = f - k["f"]
        if 0 <= n < 14:
            d = (1 - n / 14) ** 2
            z += k["zoom"] * d
            dx += k["shake"] * W * d * math.sin(n * 2.4)
            dy += calm * k["shake"] * W * d * math.sin(n * 3.1 + 1)
    return z, dx, dy


def camera_terms(pl, W):
    """The same movement as camera(), as ffmpeg expressions of the frame number: zoom, x, y."""
    z, x, y, n = [], [], [], "(on-1)"
    calm = pl.get("pivot_y", FACE_Y) / FACE_Y
    for k in pl.get("motion", {}).get("kicks", []):
        a = k["f"]
        d = f"between({n},{a},{a + 13})*pow(1-({n}-{a})/14,2)"
        z.append(f"{d}*{k['zoom']}")
        if k["shake"]:
            x.append(f"{d}*{k['shake'] * W:.2f}*sin(({n}-{a})*2.4)")
            y.append(f"{d}*{calm * k['shake'] * W:.2f}*sin(({n}-{a})*3.1+1)")
    return "+".join(z), "+".join(x), "+".join(y)


def face_boxes(faces, track, info, pl):
    """Where the face is in the result: (time, x0, y0, x1, y1) in fractions of the frame, with the zoom of each moment."""
    import reframe
    cw = track["crop_w"] if track else reframe.crop_share(info)
    F, out, acc, tall, FY = pl["fps"], [], 0, 1.0, pl.get("pivot_y", FACE_Y)
    if info["width"] / info["height"] < 9 / 16:
        tall = (info["height"] / info["width"]) / (16 / 9)
    for a, b in pl["segments"]:
        for t, x, y, w, h, _ in faces:
            if x is None or not a <= t * F < b:
                continue
            f = acc + t * F - a
            s = next((s for s in pl["scenes"] if s["f0"] <= f < s["f1"]), pl["scenes"][-1])
            z = s["zoom_from"] + (s["zoom_to"] - s["zoom_from"]) * (f - s["f0"]) / max(1, s["f1"] - s["f0"]) + camera(pl, 1, 1, f)[0]
            left = reframe.x_at(track, t) if track else (1 - cw) / 2
            xs = [.5 + ((v - left) / cw - .5) * z for v in (x, x + w)]
            ys = [FY + ((v - .5) * tall + .5 - FY) * z for v in (y, y + h)]
            if xs[1] > 0 and xs[0] < 1:
                out.append([round(v, 4) for v in (f / F, xs[0], ys[0], xs[1], ys[1])])
        acc += b - a
    return out


def lift_pages(pages, tops, faces, cx, after, offset=0.0):
    """Caption pages that would cover the mouth because the speaker bent down: {page: lowest edge the page may have}, as a share of the height. tops: where each page starts.
    Pages in a row share one height, so that the captions move once and not at every page."""
    low = {}
    for i, page in enumerate(pages):
        a, b = page[0]["start"] + offset, page[-1]["end"] + offset
        near = [f for f in faces if a - .2 <= f[0] <= b + .2]
        hit = [f for f in near if f[1] < cx + .25 and f[3] > cx - .25 and f[4] - .35 * (f[4] - f[2]) > tops[i]]
        if a >= after and len(hit) >= max(1, .25 * len(near)):
            low[i] = min(f[2] - .32 * (f[4] - f[2]) for f in near) - .015
    for i in sorted(low):
        if i - 1 in low:
            low[i] = min(low[i], low[i - 1])
    for i in sorted(low, reverse=True):
        if i + 1 in low:
            low[i] = min(low[i], low[i + 1])
    return low


# ---------------------------------------------------------------- drawing

def lift(path):
    """Distance from the middle of the line of a font to the middle of its capitals, in em. Positive when the letters stand low."""
    from PIL import ImageFont
    import struct
    b = Path(path).read_bytes()
    t = {b[12 + 16 * i:16 + 16 * i]: struct.unpack(">I", b[20 + 16 * i:24 + 16 * i])[0] for i in range(struct.unpack(">H", b[4:6])[0])}
    upem = struct.unpack(">H", b[t[b"head"] + 18:t[b"head"] + 20])[0]
    asc, desc = (v / upem for v in struct.unpack(">HH", b[t[b"OS/2"] + 74:t[b"OS/2"] + 78]))
    return (asc - desc + ImageFont.truetype(str(path), 1000).getbbox("H", anchor="ls")[1] / 1000) / 2


def halves(words):
    """The small first part and the giant last part of a 'dupla' title, split where the sentence breathes."""
    from build_captions import is_weak
    if len(words) < 3:
        return [], words
    size = [len(w) + 1 for w in words]

    def cost(i):
        c = abs(sum(size[i:]) / sum(size) - .5)
        return c - (.5 if words[i - 1][-1] in ".,:;?!" else 0) + (.35 if is_weak({"text": words[i - 1]}) else 0)
    i = min(range(1, len(words)), key=cost)
    return words[:i], words[i:]


def grown(w, h, tilt=0.0, k=GROW):
    r = math.radians(abs(tilt))
    return k * (w * math.cos(r) + h * math.sin(r)), k * (h * math.cos(r) + w * math.sin(r))


def alpha(a):
    return f"&H{int(max(0, min(255, a))):02X}&"


def pop(dur, start=30, exit_=130, tilt=0.0):
    """Scale in past the final size, settle, and shrink away. Times in ms."""
    s = (f"\\fscx{start}\\fscy{start}\\frz{-4 * tilt:.1f}\\t(0,110,\\fscx{GROW * 100:.0f}\\fscy{GROW * 100:.0f}\\frz{-tilt * .4:.1f})"
         f"\\t(110,190,\\fscx96\\fscy96\\frz{-tilt:.1f})\\t(190,260,\\fscx100\\fscy100)")
    if exit_ and dur > 260 + exit_:
        s += f"\\t({dur - exit_},{dur},\\fscx55\\fscy55\\alpha&HFF&)"
    return s


def build(pl, style, W, H, ass_out, layout_out, offset=0.0):
    import build_captions as bc
    ts, esc = bc.ts, bc.esc
    m, col, c, e, st = pl["motion"], palette(style), style["caption"], style["emphasis"], style["motion"]
    fp = font_path(style)
    k = ass_font_scale(fp)
    total = pl["total_frames"] / pl["fps"]
    safe = style["safe_area"]
    x0, x1, y0, y1 = safe["left"] * W, (1 - safe["right"]) * W, safe["top"] * H, (1 - safe["bottom"]) * H
    cx, room, text, under, layout = (x0 + x1) / 2, x1 - x0, [], [], []
    col["block"], col["block_ink"] = (st["block"], st["block_ink"] or col["paper"]) if st.get("block") else (col["accent"], col["on_accent"])
    tag = {n: ass_color(v)[4:] for n, v in col.items()}
    h_end, static = hook_end(style, total), st.get("static")
    disp = st.get("display")
    dp = font_path({"font": disp}) if disp else fp      # title, giant words and closing may have a font of their own
    kd, fit = ass_font_scale(dp), bc.Fitter(dp)
    big_ = str.upper if not disp or disp.get("upper") else str
    drop = lift(dp) if disp else 0.0                    # how far the letters stand below the middle of their line, in em

    class Spaced(bc.Fitter):
        """Words of a live caption stand a little apart, so that the box behind one never touches the next."""
        def width(self, t, px):
            w = t.split()
            return sum(bc.Fitter.width(self, x, px) for x in w) + (len(w) - 1) * self.gap(px)

        def gap(self, px):
            return bc.Fitter.width(self, " ", px) + .12 * px
    live, loud = Spaced(fp), Spaced(dp)
    kin = kinetic_on(style)
    items = []                                          # what kinetic.py draws instead of the ASS

    def add(to, layer, a, b, tags, body, name="Txt"):
        if ts(b) > ts(a):
            to.append(f"Dialogue: {layer},{ts(a)},{ts(b)},{name},,0,0,0,,{{{tags}}}{body}")

    def glow(a, b, x, y, px, body, colour, tags="", wide=.10):
        """A soft light (or shadow) behind letters. It lives with the graphics, because only letters are measured."""
        for grow, soft, al in ((wide, .16, 90), (wide * .4, .06, 60)):
            add(under, 16, a, b, f"\\an5\\pos({x:.1f},{y - drop * px:.1f})\\shad0\\bord{grow * px:.1f}\\blur{soft * px:.1f}\\3c&H{tag[colour]}&\\1c&H{tag[colour]}&\\alpha{alpha(al)}{tags}\\fs{px * kd:.1f}", body, "Big")

    def letters(layer, a, b, x, y, px, body, colour, tags=""):
        add(text, layer, a, b, f"\\an5\\pos({x:.1f},{y - drop * px:.1f})\\bord0\\shad0{tags}\\fs{px * kd:.1f}\\1c&H{tag[colour]}&", body, "Big")

    def shape(to, layer, a, b, x, y, path, colour, tags=""):
        add(to, layer, a, b, f"\\an5\\pos({x:.1f},{y:.1f})\\bord0\\shad0\\1c&H{tag[colour]}&{tags}\\p1", path)

    def words_at(line, px, x, f):
        """Centre of each word of a centred line."""
        w = [f.width(t, px) for t in line]
        gap = f.gap(px) if isinstance(f, Spaced) else f.width(" ", px)
        p, out = x - (sum(w) + gap * (len(w) - 1)) / 2, []
        for v in w:
            out.append((p + v / 2, v))
            p += v + gap
        return out

    # ---- captions first, because everything else must find a place around them
    cl = m["closing"]
    is_palco, is_cenas = palco.is_palco(style), cenas.is_cenas(style)
    # On the paper stage the caption stays on the seam even at the climax, under the central phrase.
    skip = range(cl["first"], cl["last"] + 1) if cl and not is_palco else ()
    ol, sh = c["outline_pct"] * H / 100, 0 if c["box_color"] else c["shadow_pct"] * H / 100
    pad = .35 * c["size_pct"] * H / 100 if c["box_color"] else .18 * c["size_pct"] * H / 100 + ol
    maxw = (room - 2 * pad) * (.90 if is_palco else 1 if is_cenas else .96)   # the seam pill stays inside the safe area, chip included
    up = (lambda t: t.upper()) if style["font"]["uppercase"] else (lambda t: t)
    floor = int(c["min_width_pct"] * W / 100)
    base = max(int(c["size_pct"] * H / 100), floor)
    roomy = max(floor, int(.85 * base))
    fits = lambda p: (2 if live.over([up(esc(w["text"])) for w in p], base, maxw, c["max_lines"]) else 0) if is_palco or is_cenas else live.over([up(esc(w["text"])) for w in p], roomy, maxw, c["max_lines"])  # noqa: E731
    pages, cues, sheets, taken = [], [], [], []
    groups = [list(pl["words"]), [], []] if is_palco else \
        [[w for i, w in enumerate(pl["words"]) if not cl or i < cl["first"]], [pl["words"][i] for i in skip],
         [w for i, w in enumerate(pl["words"]) if cl and i > cl["last"]]]
    split = lambda g: bc.paginate(g, c["words_per_page"], fits, c["min_page_s"], total, is_cenas) if g else []  # noqa: E731
    if c["enabled"]:
        first, spoken, rest = (split(g) for g in groups)
        pages = first + rest
        cues = [(p, q) for p, q in zip(first + spoken + rest, (first + spoken + rest)[1:] + [None])]
    accent_cards = [(x["start"], x["end"]) for i, x in enumerate(m["cards"]) if i % 2 == 0]
    fitted = [live.fit([up(esc(w["text"])) for w in p], base, maxw, c["max_lines"], floor) for p in pages]
    tall = [len(ls) * bc.LINE * px + 2 * pad for ls, px in fitted]
    mids = [min(max(c["center_y_pct"] / 100 * H, y0 + h / 2), y1 - h / 2) for h in tall]
    lifted = {} if is_palco or is_cenas else lift_pages(pages, [(y - h / 2) / H for y, h in zip(mids, tall)], pl.get("faces_out", []), cx / W, h_end, offset)
    for pi, page in enumerate(pages):
        texts = [up(esc(w["text"])) for w in page]
        (lines, px), h, cy = fitted[pi], tall[pi], mids[pi]
        if pi in lifted and lifted[pi] * H - h >= y0:       # he bent down behind the captions: this page goes above the head
            cy = lifted[pi] * H - h / 2
        w = max(live.width(" ".join(x), px) for x in lines) + 2 * pad
        box = [round(v, 1) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]
        start = max(0, page[0]["start"] + offset)
        nxt = pages[pi + 1][0]["start"] + offset if pi + 1 < len(pages) else total
        if cl and start < cl["start"] and not is_palco:
            nxt = min(nxt, cl["start"])
        end = min(nxt, page[-1]["end"] + offset + .35, total)
        if end <= start:
            continue
        layout.append({"kind": "caption", "start": round(start, 3), "end": round(end, 3), "text": " ".join(texts),
                       "plain": " ".join(x["text"] for x in page), "size_px": px, "bbox": box})
        sheets.append((layout[-1], page, lines, px, cy, w, h, start, end))
    caps = [x for x in layout if x["kind"] == "caption"]

    # ---- a free place: inside the safe area, off the face of that moment and off the captions of that moment
    def is_free(box, a, b, over=False, hidden=False):
        if box[1] < y0 - 1 or box[3] > y1 + 1 or box[0] < x0 - 1 or box[2] > x1 + 1:
            return False
        if not over and any(x["start"] < b and x["end"] > a and x["bbox"][1] < box[3] and x["bbox"][3] > box[1] for x in caps):
            return False
        if hidden:                                  # a full screen covers the face and any text of the source
            return True
        near = [f for f in pl.get("faces_out", []) if a - .1 <= f[0] <= b + .1]
        hit = [f for f in near if min(box[2], f[3] * W) > max(box[0], f[1] * W) and min(box[3], f[4] * H) > max(box[1], f[2] * H + .02 * H)]
        if len(hit) > .08 * len(near):
            return False
        return not any(p * H / 100 < box[3] and q * H / 100 > box[1] for p, q in style.get("text_bands", []))

    def biggest(words, top, least, lines_max, a, b, tilt, centers, inner=.30, leading=1.0, over=False, hidden=False, head=0.0):
        """The largest text that has a free place, with the first free centre. None when there is none."""
        px = int(top)
        while px >= least:
            r = fit.wrap(words, px, room / GROW - 2 * inner * px - (abs(tilt) / 57) * px, lines_max)
            if r:
                w = max(fit.width(" ".join(x), px) for x in r) + 2 * inner * px
                h = (len(r) - 1) * leading * px + (1.22 + head) * px
                gw, gh = grown(w, h, tilt)
                for q in centers:
                    y = q * H / 100
                    y = min(max(y, y0 + gh / 2), y1 - gh / 2)
                    box = [cx - gw / 2, y - gh / 2, cx + gw / 2, y + gh / 2]
                    if is_free(box, a, b, over, hidden):
                        return r, px, y, w, h, [round(v, 1) for v in box]
            px = int(px * .95)
        return None

    def title(said, look):
        """The titles of the families. Returns when the title ends, or 0 when there was no free place."""
        spots = (18, 21, 24, 27, 30, 34, 38, 42, 46, 50, 55, 60)
        lead, body = halves(said) if look == "dupla" else ([], said)
        gap = {"papel": 1.36, "caixa": 1.16, "texto": 1.14}.get(look, 1.16)
        got = biggest(body, st["hook_size_pct"] * (1.25 if look in ("dupla", "contorno") else 1.05) * H / 100, .055 * W, 4, 0, h_end, 0, spots,
                      .34 if look in ("papel", "caixa") else .12, gap, head=.62 if lead else .3 if look == "texto" else 0)
        if not got:
            return 0
        lines, px, y, w, h, box = got
        layout.append({"kind": "hook", "start": 0.0, "end": round(h_end, 3), "text": " ".join(said), "size_px": px, "bbox": box})
        out_, mid = "" if static else "\\fad(0,140)", y + (.31 * px if lead else 0)
        if lead:
            sf = st.get("small") or {}
            sp = font_path({"font": sf}) if sf else fp
            sfit, sz, txt = bc.Fitter(sp), int(.50 * px), " ".join(lead)
            while sfit.width(txt, sz) > .94 * room and sz > 12:
                sz -= 1
            ly = mid - ((len(lines) - 1) / 2 * gap + .86) * px
            for to, more in ((under, f"\\bord{.07 * sz:.1f}\\blur{.12 * sz:.1f}\\3c&H{tag['ink']}&\\1c&H{tag['ink']}&"), (text, f"\\bord{.035 * sz:.1f}\\3c&H{tag['ink']}&\\1c&H{tag['paper']}&")):
                add(to, 6 if to is text else 16, 0, h_end, f"\\an5\\pos({cx:.1f},{ly:.1f})\\shad0{more}{out_}\\fs{sz * ass_font_scale(sp):.1f}", txt, "Small")
        if look == "caixa":
            grow = "" if static else "\\fscx92\\fscy92\\t(0,140,\\fscx102\\fscy102)\\t(140,220,\\fscx100\\fscy100)"
            add(text, 4, 0, h_end, f"\\an5\\pos({cx:.1f},{y:.1f})\\bord0\\shad0\\1c&H{tag['block']}&{grow}{out_}\\p1", icons.rrect(w, h + .10 * px, .06 * px))
            for li, line in enumerate(lines):
                letters(6, 0, h_end, cx, y + (li - (len(lines) - 1) / 2) * gap * px, px, " ".join(line), "block_ink", grow + out_)
            return h_end
        for li, line in enumerate(lines):
            t, last, ly = " ".join(line), li == len(lines) - 1, mid + (li - (len(lines) - 1) / 2) * gap * px
            a = 0 if static else .09 * li
            colour = "accent" if last or look == "dupla" else "paper"
            if look == "papel":
                lw, tilt = fit.width(t, px) + .66 * px, (-1.6, 1.2, -1.0, 1.5)[li % 4]
                mv = f"\\frz{tilt}" if static else f"\\frz{tilt}\\fscx{88 if li == 0 else 60}\\t(0,150,\\fscx103)\\t(150,220,\\fscx100)" + out_
                add(under, 15, a, h_end, f"\\an5\\pos({cx + .05 * px:.1f},{ly + .07 * px:.1f})\\bord0\\shad0\\blur{.05 * px:.1f}{mv}\\1c&H{tag['ink']}&\\1a&H70&\\p1", icons.torn(lw, 1.28 * px, li))
                add(text, 5, a, h_end, f"\\an5\\pos({cx:.1f},{ly:.1f})\\bord0\\shad0{mv}\\1c&H{tag['accent' if last else 'paper']}&\\p1", icons.torn(lw, 1.28 * px, li))
                letters(6, a, h_end, cx, ly, px, t, "ink", mv)
                continue
            mv = "" if static else (f"\\fscx{92 if li == 0 else 70}\\fscy{92 if li == 0 else 70}\\t(0,130,\\fscx103\\fscy103)\\t(130,210,\\fscx100\\fscy100)") + out_
            glow(a, h_end, cx, ly, px, t, "accent" if look == "brilho" and last else "ink", mv, .10 if look == "brilho" else .07)
            edge = f"\\bord{.03 * px:.1f}\\3c&H{tag['ink']}&"
            if look == "contorno" and li and not static:    # the lines are drawn empty and fill one after the other
                full_ = min(.35 * li, h_end - .5)
                add(text, 6, 0, full_, f"\\an5\\pos({cx:.1f},{ly - drop * px:.1f})\\shad0\\1a&HFF&\\bord{.022 * px:.1f}\\3c&H{tag[colour]}&\\fs{px * kd:.1f}", t, "Big")
                a, mv = full_, out_
            letters(6, a, h_end, cx, ly, px, t, "paper" if look == "brilho" else colour, mv + (edge if look != "brilho" else f"\\bord{.02 * px:.1f}\\3c&H{tag['accent' if last else 'ink']}&"))
        if look == "texto":                                 # a pen line under the last words
            uw, uy = min(room, 1.02 * fit.width(" ".join(lines[-1]), px)), y + h / 2 - .10 * px
            tags = "" if static else f"\\clip({cx - uw / 2:.0f},0,{cx - uw / 2:.0f},{H})\\t(150,520,0.6,\\clip({cx - uw / 2:.0f},0,{cx + uw / 2 + 4:.0f},{H}))" + out_
            shape(text, 5, 0, h_end, cx, uy, icons.brush(uw, .15 * px), "accent", tags)
        return h_end

    def giant(x, said, shp, a, b, n):
        """The giant words of the families. False when there was no free place."""
        top = st["word_size_pct"] * H / 100 * (1.15 if shp in ("contorno", "cinetica") else 1)
        inner, gap = {"papel": .42, "barra": .34, "oval": .62}.get(shp, .10), 1.16 if disp and "Anton" in disp["family"] else 1.08
        rows = 1 if len(said) < 2 else 2
        if shp == "oval":                                   # a loop needs more air around two lines than around one word
            inner = .62 if rows == 1 else .95
        air = (.45 if rows == 1 else .95) if shp == "oval" else 0
        got = biggest(said, top, .085 * W, rows, a, b, 0, (24, 22, 20, 18, 27, 30, 34, 38, 42, 46, 50, 54, 58, 61), inner, gap, head=air)
        ideal = min(top, room / GROW / max(.1, fit.width(" ".join(said), 100) / 100 + 2 * inner))
        if not got or got[1] < .75 * ideal:                 # no room above the face: the word stands in for the captions, as in the other looks
            z = min(b, a + st["takeover_s"])
            alt = biggest(said, top, .1 * W, rows, a, z, 0, (56, 58, 54, 60, 52, 50, 48), inner, gap, True, head=air)
            if alt and (not got or alt[1] > 1.2 * got[1]):
                got, b = alt, z
                taken.append((a, b))
        if not got:
            return False
        lines, px, y, w, h, box = got
        layout.append({"kind": "emphasis", "start": round(a, 3), "end": round(b, 3), "text": x["text"], "size_px": px, "bbox": box})
        colour, edge = ("accent", "paper")[n % 2], f"\\bord{.035 * px:.1f}\\3c&H{tag['ink']}&"
        rise = "\\fscx72\\fscy72\\t(0,120,\\fscx105\\fscy105)\\t(120,200,\\fscx100\\fscy100)\\fad(40,130)"
        if shp == "papel":
            tilt = (-3, 2.4, -1.8)[n % 3]
            mv = f"\\frz{tilt}\\fscx40\\t(0,140,\\fscx104)\\t(140,210,\\fscx100)\\fad(30,130)"
            add(under, 15, a, b, f"\\an5\\pos({cx + .06 * px:.1f},{y + .09 * px:.1f})\\bord0\\shad0\\blur{.06 * px:.1f}{mv}\\1c&H{tag['ink']}&\\1a&H70&\\p1", icons.torn(w, h, n))
            add(text, 5, a, b, f"\\an5\\pos({cx:.1f},{y:.1f})\\bord0\\shad0{mv}\\1c&H{tag[colour]}&\\p1", icons.torn(w, h, n))
        elif shp == "barra":
            l, r_ = cx - w / 2, cx + w / 2
            add(text, 5, a, b, f"\\an5\\pos({cx:.1f},{y:.1f})\\bord0\\shad0\\1c&H{tag['block']}&\\clip({l:.0f},0,{l:.0f},{H})\\t(0,190,0.6,\\clip({l:.0f},0,{r_ + 2:.0f},{H}))\\fad(0,120)\\p1", icons.rect(w, h))
        elif shp == "oval":
            l, r_ = cx - w / 2, cx + w / 2
            shape(text, 4, a + .10, b, cx, y, icons.oval(w, h, .055 * px), "paper" if colour == "accent" else "accent",
                  f"\\clip({l:.0f},0,{l:.0f},{H})\\t(0,340,0.7,\\clip({l:.0f},0,{r_ + 4:.0f},{H}))\\fad(0,120)")
        for li, line in enumerate(lines):
            t, ly = " ".join(line), y + (li - (len(lines) - 1) / 2) * gap * px
            if shp == "papel":
                letters(6, a, b, cx, ly, px, t, "ink", mv)
            elif shp == "barra":
                letters(6, a + .07, b, cx, ly, px, t, "block_ink", "\\fad(90,120)")
            elif shp == "brilho":
                flick = "\\t(60,90,\\alpha&HC0&)\\t(90,130,\\alpha&H5A&)"
                glow(a, b, cx, ly, px, t, "accent", rise + flick, .14)
                letters(6, a, b, cx, ly, px, t, "paper", rise + f"\\bord{.018 * px:.1f}\\3c&H{tag['accent']}&")
            elif shp == "serifa":                           # no card and no bounce: the word opens from the left like a sentence being written
                l = cx - w / 2
                wipe = f"\\clip({l:.0f},0,{l:.0f},{H})\\t(0,300,0.7,\\clip({l:.0f},0,{cx + w / 2 + 4:.0f},{H}))\\fad(0,160)"
                glow(a, b, cx, ly, px, t, "ink", "\\fad(160,160)", .06)
                letters(6, a, b, cx, ly, px, t, colour, wipe + f"\\bord{.02 * px:.1f}\\3c&H{tag['ink']}&")
            elif shp == "contorno":
                glow(a, b, cx, ly, px, t, "ink", "\\fad(60,120)", .05)
                add(text, 6, a, a + .20, f"\\an5\\pos({cx:.1f},{ly - drop * px:.1f})\\shad0\\1a&HFF&\\bord{.022 * px:.1f}\\3c&H{tag[colour]}&\\fs{px * kd:.1f}", t, "Big")
                letters(6, a + .20, b, cx, ly, px, t, colour, edge + "\\fscx103\\fscy103\\t(0,90,\\fscx100\\fscy100)\\fad(0,120)")
            elif shp == "cinetica":                         # one line in each colour, each from its own side
                way, c_ = (-1 if (li + n) % 2 else 1), ("accent", "paper")[(li + n) % 2]
                glow(a + .06 * li, b, cx, ly, px, t, "ink", "\\fad(120,120)", .06)
                add(text, 6, a + .06 * li, b, f"\\an5\\move({cx - way * .5 * (room - fit.width(t, px)):.1f},{ly - drop * px:.1f},{cx:.1f},{ly - drop * px:.1f},0,160)\\shad0{edge}\\fad(60,120)\\fs{px * kd:.1f}\\1c&H{tag[c_]}&", t, "Big")
            else:                                           # oval and pb
                glow(a, b, cx, ly, px, t, "ink", rise, .06)
                letters(6, a, b, cx, ly, px, t, "accent" if shp == "pb" else colour, rise + edge)
        return True

    corner = {"pilula": .61, "bloco": .04}.get(st["shape"], .16) if style.get("recipe") else .16
    # ---- the kinetic engine: only sizes, places and times are decided here, kinetic.py draws them
    def stack(words, wide, top, tall, most, reserve=.0):
        """Lines that each fill the width, like a poster: short lines get large letters. words: texts. Returns [(first, last, px)] or None."""
        T, N, best = kinetic.Type(dp), len(words), None
        cap = -T.ink("H", 100)[0] / 100

        def rec(i, k):
            if i == N:
                yield []
            elif k:
                for j in range(i + 1, N + 1):
                    for r in rec(j, k - 1):
                        yield [(i, j), *r]
        for cut in rec(0, most):
            size = [min(top, (wide / (T.width(" ".join(words[i:j]), 100) / 100 + reserve))) for i, j in cut]
            low = min(size)
            size = [min(s, 2.0 * low) for s in size]
            h = sum((cap + .27) * s for s in size)
            size = [s * min(1, tall / h) for s in size]
            v = sum(s * sum(len(w) for w in words[i:j]) for s, (i, j) in zip(size, cut)) / sum(map(len, words))
            v *= 1 - .10 * sum(bc.is_weak({"text": words[j - 1]}) for _, j in cut[:-1]) + .12 * sum(words[j - 1][-1] in ".,;:!?" for _, j in cut[:-1]) - .22 * sum(sum(map(len, words[i:j])) <= 3 for i, j in cut if len(cut) > 1)
            if best is None or v > best[0]:
                best = (v, [(i, j, int(s)) for s, (i, j) in zip(size, cut)])
        return best[1] if best and min(s for *_, s in best[1]) > 8 else None

    def poster(rows, words, y):
        """The stack as drawn lines with y as its middle. The ink of each line is measured, so nothing touches."""
        T, out_, at = kinetic.Type(dp), [], 0.0
        for i, j, px in rows:
            t = " ".join(words[i:j])
            up, down = T.ink(t, px)
            hh = -T.ink("H", px)[0]
            at += .13 * px if out_ else 0
            out_.append({"text": t, "px": px, "x": round(cx, 1), "y": at - up - hh / 2, "w": round(T.width(t, px), 1), "ink": [at, at + down - up], "words": [i, j]})
            at += down - up
        for ln in out_:
            ln["y"] = round(ln["y"] + y - at / 2, 1)
            ln["ink"] = [round(v + y - at / 2, 1) for v in ln["ink"]]
        w = max(ln["w"] for ln in out_)
        return out_, [round(v, 1) for v in (cx - w / 2, y - at / 2, cx + w / 2, y + at / 2)]

    def place(words, top, least, most, a, b, spots, depth=False, over=False, tilt=0.0, reserve=0.0):
        """The largest poster with a free place. depth: it may go behind the head, as long as the letters can still be read."""
        head = [f for f in pl.get("faces_out", []) if a - .1 <= f[0] <= b + .1]
        lean, k = math.sin(math.radians(abs(tilt))), 1.07
        size = top
        while size >= least:
            rows = stack(words, room / k * (1 - .5 * lean), size, .30 * H, most, reserve)
            if rows and min(r[2] for r in rows) >= .7 * least:
                _, box = poster(rows, words, 0)
                h = k * (box[3] - box[1]) + lean * (box[2] - box[0]) + 2 * reserve * .4 * rows[-1][2]
                w = min(room, k * (box[2] - box[0]) * (1 + .3 * lean) + reserve * rows[-1][2])
                if depth and len(head) > 2:
                    f = np.array(head)[:, 1:] * (W, H, W, H)
                    fx0, fy0, fx1, fy1 = np.percentile(f[:, 0], 10), np.percentile(f[:, 1], 25), np.percentile(f[:, 2], 90), np.median(f[:, 3])
                    hw, crown = 1.25 * float(np.median(f[:, 2] - f[:, 0])), fy0 - .32 * (fy1 - fy0)
                    for part in (.55, .45, .35, .25):       # how much of the block goes behind the head
                        y = crown + part * h - h / 2
                        bx = [cx - w / 2, y - h / 2, cx + w / 2, y + h / 2]
                        inside = fx0 > bx[0] - .1 * W and fx1 < bx[2] + .1 * W
                        if inside and hw * part * h <= .15 * w * h and bx[3] < fy0 + .62 * (fy1 - fy0) and is_free(bx, a, b, over, True):
                            return poster(rows, words, y), True
                for q in spots:
                    y = min(max(q * H / 100, y0 + h / 2), y1 - h / 2)
                    if is_free([cx - w / 2, y - h / 2, cx + w / 2, y + h / 2], a, b, over):
                        return poster(rows, words, y), False
            size *= .94
        return None

    def cinetico():
        rng, fam = (18, 21, 24, 27, 30, 34, 38, 42, 46, 50, 55, 60), (style.get("recipe") or {}).get("familia", "livre")
        sg, sounds, macros = kinetic.sign(style), [], []
        mark, tilt = sg["mark"], sg.get("tilt", 0)
        boxed = mark in ("caixa", "papel")
        res = .40 if boxed else 0.0

        def paint(lines, strong):
            """Colours. strong: the lines that carry the accent."""
            for i, ln in enumerate(lines):
                s = i in strong
                ln["strong"] = s or mark == "papel"
                ln["role"] = "ink" if mark == "papel" else ("block_ink" if boxed else "accent") if s else "paper"
            return lines

        skip = {v.strip() for v in str(st.get("skip") or "").split(",")}

        def item(kind, a, b, lines, box, n, mv, **kw):
            full = mv.get("back")
            mv = {k: [v for v in x if v not in skip] if isinstance(x, list) else x for k, x in mv.items()}
            if full and not mv["back"] and "aneis" not in skip:          # the only shape was left out: rings keep the moment alive
                mv["back"] = ["aneis"]
            land = kinetic.LAND.get(mv["enter"], .12) + .02 * len(lines)
            items.append({"kind": kind, "start": round(a, 3), "end": round(b, 3), "n": n, "lines": lines, "box": box, "move": mv, "mark": mark, "land": round(land, 3), **kw})
            return items[-1]

        def note(kind, it, said, size, **kw):
            layout.append({"kind": kind, "start": it["start"], "end": it["end"], "text": said, "size_px": int(size), "bbox": it["box"], **kw})

        def ring(t, kind):
            sounds.append({"t": round(max(0, t), 3), "kind": kind})
        hits = {"impacto": "hit", "queda": "hit", "tapa": "snap", "salto": "pop", "chicote": "snap", "vira": "pop", "neon": "zap", "pixel": "ticks", "contorno": "rise"}
        stop = 0.0
        until = h_end
        if until:                                           # the title is already moving on the first frame
            said = big_(esc(str(style["hook"]["text"]))).split()
            mv = dict(zip(("enter", "exit", "back"), sg["hook"]), front=[], fx=["soco"])
            got = place(said, .15 * H, .052 * W, 4, 0, until, rng, depth=False, tilt=tilt, reserve=res)
            mean = lambda g: sum(ln["px"] for ln in g[0][0]) / len(g[0][0]) if g else 0  # noqa: E731
            if mean(got) < .085 * W:                        # no room beside the face: the title stands in for the captions, never smaller than them
                z = min(until, 1.9)
                # Four lines may be too tall between the chin and the end of the safe area: then three, then two.
                alt = next((g for g in (place(said, .15 * H, .07 * W, k, 0, z, (56, 58, 54, 60, 52, 50, 48), over=True, tilt=tilt, reserve=res) for k in (4, 3, 2)) if g), None)
                if mean(alt) > 1.2 * mean(got):
                    got, until = alt, z
                    taken.append((0, z))
            if got:
                (lines, box), _ = got
                pre = {"queda": -.42, "neon": -.40, "foco": -.40, "contorno": -.64, "pixel": -.30, "escrita": -.50, "mascara": -.44, "vira": -.36, "salto": -.32}.get(mv["enter"], -.20)
                it = item("hook", 0, until, paint(lines, {len(lines) - 1}), box, 0, mv, pre=pre, tilt=tilt)
                note("hook", it, " ".join(said), min(ln["px"] for ln in lines))
                stop = until
                ring(0, "whoosh")
                ring(until - .30, "whoosh")
        n, k_ = 0, 0
        for x in pl["emphasis"] if e["enabled"] else []:
            a, b = max(0, x["start"] + offset), min(total, x["end"] + offset)
            if a < stop or b - a < .2:
                continue
            if b - a < .9:
                a = max(min(a, b - .9), stop)
            if any(q["start"] < b and q["end"] > a for q in m["cards"]):
                continue
            mv = kinetic.move_of(style, n)
            said, box_ = big_(esc(x["text"])).split(), boxed and (n % 2 == 0 or mark == "papel")
            rows, lean = 1 if len(said) < 2 else 2 if len(said) < 5 else 3, tilt if n % 2 == 0 else -tilt * .6
            opt = dict(top=.175 * H, least=.085 * W, most=rows, tilt=lean, reserve=.40 if box_ else 0)
            front = place(said, a=a, b=b, spots=(24, 22, 20, 18, 27, 30, 34, 38, 42, 46, 50, 54, 58, 61), **opt)
            deep = place(said, a=a, b=b, spots=(), depth=True, **opt) if front and not box_ and mv["enter"] != "tapa" and "fundo" not in str(style["motion"].get("skip") or "") else None
            size = lambda g: sum(ln["px"] for ln in g[0][0]) / len(g[0][0]) if g else 0  # noqa: E731
            seen = [f[4] for f in pl.get("faces_out", []) if a <= f[0] <= b]
            low = front and seen and (front[0][1][1] + front[0][1][3]) / 2 > float(np.median(seen)) * H       # right over the captions it would be said twice
            if low or size(front) < .75 * min(.12 * H, room / max(1, kinetic.Type(dp).width(max(said, key=len), 100)) * 100):
                z = min(b, a + 1.35)                        # no room above the face: for a moment the word stands in for the captions
                alt = place(said, a=a, b=z, spots=(56, 58, 54, 60, 52, 50, 48), over=True, **opt)
                if alt and size(alt) > (.8 if low else 1.2) * size(front):
                    front, deep, b = alt, None, z
                    taken.append((a, b))
            if not front:
                continue
            use = deep if deep and size(deep) >= .9 * size(front) else front
            strong = {len(use[0][0]) - 1} if box_ or n % 2 == 0 or len(use[0][0]) > 1 else set()
            paint(use[0][0], strong)
            if not box_ and boxed:
                for i, ln in enumerate(use[0][0]):
                    ln.update(strong=False, role="accent" if i in strong or len(use[0][0]) == 1 else "paper")
            kw = {}
            if use is deep:
                lines, box = front[0]
                paint(lines, {len(lines) - 1})
                if boxed:
                    for i, ln in enumerate(lines):
                        ln.update(strong=False, role="accent" if i == len(lines) - 1 else "paper")
                kw = {"depth": True, "alt": {"lines": lines, "box": box}}
            it = item("emphasis", a, b, *use[0], n + 1, mv, tilt=lean, **kw)
            if not box_ and mark != "papel":
                it["mark"] = "nada"
            if "macro" in it["move"]["fx"] and a - .62 > stop and not any(q["start"] < a and q["end"] > a - .62 for q in m["cards"] + items[:-1]):
                macros.append([round(a - .60, 3), round(a, 3)])
                ring(a - .60, "whoosh")
            note("emphasis", it, x["text"], min(ln["px"] for ln in use[0][0]), depth=use is deep)
            ring(a + max(0, it["land"] - .05), hits.get(mv["enter"], "pop"))
            if "congela" in it["move"]["fx"]:
                ring(a + it["land"], "shutter")
            ring(b - .30, "whoosh")
            n += 1
        for x in m["cards"]:
            a, b = max(0, x["start"] + offset), min(total, x["end"] + offset)
            near = [f for f in pl.get("faces_out", []) if a <= f[0] <= b]
            crown = float(np.percentile([f[2] - .40 * (f[4] - f[2]) for f in near], 20)) * H if len(near) > 2 else 0
            look = "recorte" if crown - y0 > .19 * H and k_ % 2 == 0 and "recorte" not in skip else "cena"
            said = [big_(esc(x["text"]))]
            on_ = [q["bbox"] for q in caps if q["start"] < b - .2 and q["end"] > a + .16]
            roof = min([q[1] for q in on_] + [y1])
            size = .15 * H
            while size > .05 * W:
                lines, box = poster([(0, 1, int(min(size, room / 1.07 / (kinetic.Type(dp).width(said[0], 100) / 100 + res))))], said, 0)
                h = 1.07 * (box[3] - box[1]) + .4 * res * lines[0]["px"]
                if look == "recorte":
                    si = min(.13 * H, .45 * (crown - y0))
                    iy, y = y0 + .55 * si, y0 + 1.10 * si + h / 2 + .012 * H
                    ok = y + h / 2 < crown + .02 * H
                else:
                    si, iy = .19 * H, y0 + .125 * H
                    y = min(.455 * H, roof - h / 2 - .012 * H)
                    ok = y - h / 2 > iy + .42 * si
                if ok:
                    break
                size *= .9
            lines, box = poster([(0, 1, lines[0]["px"])], said, y)
            for ln in paint(lines, {0} if boxed else set()):
                ln["role"] = ln["role"] if boxed else "paper"
            mv = {"enter": {"tapa": "tapa", "neon": "salto", "foco": "mascara", "contorno": "salto"}.get(sg["hook"][0], sg["hook"][0]), "exit": "esvai", "back": [], "front": [], "fx": []}
            it = item("card", a, b, lines, box, k_, mv, icon=x["icon"], text=x["text"], look=look, icon_y=round(iy, 1), icon_size=round(si, 1))
            layout.append({"kind": "card", "start": round(a + .30, 3), "end": round(b - .30, 3), "text": x["text"], "size_px": lines[0]["px"], "bbox": box, "icon": x["icon"], "look": look})
            x["look"] = look
            for t, s in ((a - .05, "whoosh"), (a + .16, "hit"), (b - .34, "whoosh")):
                ring(t, s)
            k_ += 1
        cl_ = m["closing"]
        if cl_:
            a, b = max(0, cl_["start"] + offset), cl_["end"]
            ids = list(range(cl_["first"], cl_["last"] + 1))
            said = [big_(esc(pl["words"][i]["text"])) for i in ids]
            tall = (y1 - y0) * (.78 if st["signature"] else .92)
            rows = stack(said, room / 1.09, .15 * H, tall, min(7, max(1, len(said))) if len(said) <= 14 else 6, .50 if mark in ("caixa", "papel") else .12)     # a box is wider than its word: border, lean and shadow
            lines, box = poster(rows, said, y0 + (y1 - y0) * (.46 if st["signature"] else .5))
            at = [min(max(a + .05, pl["words"][i]["start"] + offset), b - .1) for i in ids]
            for ln in lines:
                i, j = ln.pop("words")
                ln["at"], ln["roles"], ln["marks"], ln["role"] = [round(v, 3) for v in at[i:j]], [], [], "paper"
                p, T = 0, kinetic.Type(dp)
                for q in range(i, j):
                    l_, r_ = (T.width(ln["text"][:p + z], ln["px"]) for z in (0, len(said[q])))
                    p += len(said[q]) + 1
                    s = ids[q] in cl_["strong"]
                    ln["roles"].append(("ink" if mark == "papel" else "block_ink" if mark == "caixa" else "accent") if s else "paper")
                    if s:
                        ln["marks"].append([round(ln["x"] - ln["w"] / 2 + (l_ + r_) / 2, 1), round(r_ - l_, 1), round(at[q], 3)])
            enter_ = {"chicote": "vira", "tapa": "salto", "queda": "impacto", "contorno": "mascara"}.get(sg["hook"][0], sg["hook"][0])
            last = min(at[-1] + .22, b - .2)
            kw = {}
            if st["signature"]:
                sp = int(.036 * W)
                T, sig = kinetic.Type(fp), esc(st["signature"]).upper()
                while T.width(sig, sp) * 1.0 + .16 * sp * len(sig) > room:
                    sp -= 1
                kw["sign"] = {"text": sig, "px": sp, "y": round(y1 - .9 * sp, 1)}
            key = " ".join(big_(esc(pl["words"][i]["text"])).strip(".,;:!?") for i in cl_["strong"][-2:])
            it = item("closing", a, b, lines, box, 0, {"enter": enter_, "exit": "nada", "back": [], "front": [], "fx": []}, full_from=round(last, 3), dark=st["closing_dark"], flash=.8 * st["flash"], key=key, **kw)
            note("closing", it, " ".join(said), min(ln["px"] for ln in lines), full_from=round(last, 3))
            for t, s in ((a - .1, "deep"), (last - .04, "hit")):
                ring(t, s)
        for it in items:
            for ln in it["lines"] + it.get("alt", {}).get("lines", []):
                ln.pop("words", None)
        if st["sounds"]:
            m["sounds"] = sorted(sounds, key=lambda s: s["t"])
        m["macros"] = macros
        kinetic.save(ass_out, {"W": W, "H": H, "fps": pl["fps"], "family": fam, "fonts": {"display": str(dp), "base": str(fp)},
                               "colors": {n: col[n] for n in ("accent", "ink", "paper", "block", "block_ink")},
                               "faces": pl.get("faces_out", []), "macros": macros, "items": sorted(items, key=lambda i: i["start"])})
        return stop

    def palco_data():
        """Hook, boards and climax of the paper stage, laid out large. Shared by both engines."""
        boards, climax = m.get("boards", []), m.get("palco", {}).get("climax_start", total)
        data = []
        hook_text = str(style["hook"].get("text") or "")
        hook_until = min(climax, max(h_end, boards[0]["start"] if boards else climax))
        if hook_text and hook_until > 0:
            els, box, px = palco.hook_layout(hook_text, W, H, dp, boards[0].get("icon") if boards else None)
            for el in els:
                el["at"] = -0.25                     # already landed on the first frame, still settling
            data.append({"kind": "hook", "start": 0.0, "end": round(hook_until, 3), "elements": els, "box": box,
                         "text": hook_text, "size_px": px})
        for i, b in enumerate(boards):
            els, box, px = palco.layout(b, W, H, dp, fp)
            data.append({"kind": "board", "start": b["start"], "end": b["end"], "elements": els, "box": box,
                         "text": b["title"], "size_px": px, "board_kind": b["kind"], "n": i})
        if cl:
            phrase = hook_text or cl["text"]
            els, box, px = palco.climax_layout(phrase, W, H, dp)
            for el in els:
                if el["kind"] == "text":
                    el["at"] = round(climax, 3)
            if st["signature"]:
                sp = int(.028 * W)
                els[0]["box"][3] = round(els[0]["box"][3] + .042 * H, 1)
                box[3] = els[0]["box"][3]
                els.append({"kind": "text", "text": esc(st["signature"]).upper(), "x": cx, "y": box[3] - .028 * H,
                            "px": sp, "role": "accent", "at": round(climax + .3, 3), "align": "center", "font": "base"})
            data.append({"kind": "closing", "start": round(climax, 3), "end": round(total, 3), "elements": els,
                         "box": box, "text": phrase, "size_px": px,
                         "full_from": round(min(total - .2, climax + .6), 3)})
        if m.get("lower_third"):
            lt = m["lower_third"]
            a, b = lt["start"] + offset, lt["end"] + offset
            px = int(.045 * W)
            els = [{"kind": "pill", "box": [round(v, 1) for v in (x0, .56 * H, x0 + .62 * W, .56 * H + 2.6 * px)]},
                   {"kind": "text", "text": esc(lt["name"]).upper(), "x": x0 + .04 * W, "y": .56 * H + .8 * px,
                    "px": px, "role": "paper", "at": round(a, 3), "align": "left", "font": "display"},
                   {"kind": "text", "text": esc(lt["role"]), "x": x0 + .04 * W, "y": .56 * H + 1.9 * px,
                    "px": int(.8 * px), "role": "accent", "at": round(a, 3), "align": "left", "font": "base"}]
            data.append({"kind": "lower_third", "start": round(a, 3), "end": round(b, 3), "elements": els,
                         "box": els[0]["box"], "text": f"{lt['name']} {lt['role']}".strip(), "size_px": px})
        for d in data:
            d["lines"] = [{"text": e["text"], "px": e["px"], "x": e["x"], "y": e["y"],
                           "w": round(kinetic.Type(dp if e.get("font") == "display" else fp).width(e["text"], e["px"]), 1),
                           "ink": [round(e["y"] - e["px"] / 2, 1), round(e["y"] + e["px"] / 2, 1)],
                           "role": e["role"], "strong": e["role"] in ("block", "accent"), "at": [e.get("at", d["start"])]}
                          for e in d["elements"] if e["kind"] == "text"]
            layout.append({"kind": d["kind"], "start": d["start"], "end": d["end"], "text": d["text"],
                           "size_px": int(d["size_px"]), "bbox": d["box"],
                           **({"board_kind": d["board_kind"]} if d["kind"] == "board" else {}),
                           **({"full_from": d["full_from"]} if d["kind"] == "closing" else {})})
        # The animated words land inside the boards: that is where the gate and the plan look for them.
        for x in pl["emphasis"] if e["enabled"] else []:
            a = x["start"] + offset
            host = next((d for d in data if d["start"] - .1 <= a < d["end"]), data[-1] if data else None)
            if not host:
                continue
            word = norm(x["text"].split()[0]) if x["text"].split() else ""
            el = next((q for q in host["elements"] if q["kind"] == "text" and word and word in norm(q["text"])),
                      next((q for q in host["elements"] if q["kind"] == "text"), None))
            if el:
                w = kinetic.Type(dp if el.get("font") == "display" else fp).width(el["text"], el["px"])
                bx = [el["x"] - w / 2 if el.get("align") == "center" else el["x"], el["y"] - el["px"] / 2,
                      el["x"] + w / 2 if el.get("align") == "center" else el["x"] + w, el["y"] + el["px"] / 2]
                layout.append({"kind": "emphasis", "start": round(a, 3), "end": round(min(total, x["end"] + offset), 3),
                               "text": x["text"], "size_px": int(el["px"]), "bbox": [round(v, 1) for v in bx]})
        return data, climax

    def palco_kinetic():
        data, climax = palco_data()
        items = [{"kind": "palco", "start": 0.0, "end": round(total, 3), "n": 0, "lines": [], "box": [0, 0, W, H],
                  "move": {"enter": "salto", "exit": "nada", "back": ["pontos"], "front": [], "fx": []},
                  "mark": "palco", "land": 0, "elements": []}]
        for i, d in enumerate(data):
            items.append({"kind": d["kind"], "start": d["start"], "end": d["end"], "n": i, "lines": d["lines"],
                          "box": d["box"], "move": {"enter": "salto", "exit": "esvai", "back": ["pontos"], "front": [], "fx": []},
                          "mark": "palco", "land": .12, "elements": d["elements"]})
        kinetic.save(ass_out, {"W": W, "H": H, "fps": pl["fps"], "family": "palco-papel",
                               "fonts": {"display": str(dp), "base": str(fp)},
                               "colors": {n: col[n] for n in ("accent", "ink", "paper", "block", "block_ink")},
                               "faces": pl.get("faces_out", []), "macros": [], "palco": {"climax_start": climax},
                               "items": sorted(items, key=lambda i: i["start"])})
        return h_end

    def palco_classic():
        """The paper stage as ASS over the picture. The camera is not recomposed: that needs the kinetic engine."""
        data, climax = palco_data()
        stage_h = palco.STAGE_PCT * H / 100
        add(under, 10, 0, climax, f"\\an7\\pos(0,0)\\bord0\\shad0\\1c&H{tag['paper']}&\\p1", icons.rect(W, stage_h))
        add(under, 11, 0, climax, f"\\an7\\pos(0,{stage_h:.0f})\\bord0\\shad0\\1c&H{tag['block']}&\\p1", icons.rect(W, 5))
        for d in data:
            for el in d["elements"]:
                a, b = max(d["start"], el.get("at", d["start"])), d["end"]
                if el["kind"] == "text":
                    x = el["x"] if el.get("align") == "center" else el["x"] + kinetic.Type(dp).width(el["text"], el["px"]) / 2
                    letters(6, a, b, x, el["y"], el["px"], esc(el["text"]), el["role"], "\\fad(60,120)")
                elif el["kind"] == "icon":
                    for layer, (role, path) in enumerate(icons.layers(el["icon"], el["size"])):
                        shape(text, 4 + layer, a, b, el["x"], el["y"], path,
                              {"a": "block", "b": "paper", "c": "ink"}[role], "\\fad(60,120)")
                elif el["kind"] == "pill":
                    bx = el["box"]
                    add(text, 4, d["start"], b, f"\\an5\\pos({(bx[0] + bx[2]) / 2:.0f},{(bx[1] + bx[3]) / 2:.0f})\\bord0\\shad0"
                        f"\\1c&H{tag['ink']}&\\p1", icons.rrect(bx[2] - bx[0], bx[3] - bx[1], .035 * W))
                elif el["kind"] in ("rule", "line", "route"):
                    pts = el.get("points") or [[el["x0"], el["y"]], [el["x1"], el["y"]]]
                    for (px0, py0), (px1, py1) in zip(pts, pts[1:]):
                        w, h = max(6, abs(px1 - px0)), max(6, abs(py1 - py0))
                        shape(text, 3, a, b, (px0 + px1) / 2, (py0 + py1) / 2, icons.rrect(w, h, 3), "block", "\\fad(60,120)")
                elif el["kind"] in ("step", "dot"):
                    shape(text, 4, a, b, el["x"], el["y"], icons.rrect(el["size"], el["size"], el["size"] / 2), "block", "\\fad(60,120)")
                    if el["kind"] == "step":
                        letters(6, a, b, el["x"], el["y"], int(el["size"] * .62), str(el["n"]), "paper", "\\fad(60,120)")
        return h_end

    def cenas_kinetic():
        """The scenes laid out, for kinetic.py. Every text that is drawn goes to the layout, so that the gate measures it."""
        mc, fam = m["cenas"], style["recipe"]["familia"]
        types = {"forte": str(dp), "leve": str(font_path({"font": st.get("small") or disp})), "media": str(fp)}
        sc = cenas.layout(copy.deepcopy(mc["scenes"]), W, H, {n: kinetic.Type(v) for n, v in types.items()}, cenas.FAMILIES[fam])
        for s in sc:
            if not s["lines"]:
                continue
            kind = "hook" if s["hook"] else "closing" if s["kind"] == "final" else "cena"
            e_ = {"kind": kind, "start": round(max(s["start"], min(ln["at"] for ln in s["lines"])), 3), "end": s["end"], "text": " ".join(ln["text"] for ln in s["lines"]),
                  "size_px": min(ln["px"] for ln in s["lines"]), "bbox": [round(v, 1) for v in s["box"]], "scene": s["kind"]}
            if kind == "closing":
                e_["full_from"] = round(max(ln["at"] for ln in s["lines"]) + .3, 3)
            layout.append(e_)
        for x in pl["emphasis"]:                        # the animated words are the lines of the scenes
            near = next((s for s in sc if s["start"] - .3 <= x["start"] < s["end"] and any(norm(q) in [norm(z) for ln in s["lines"] for z in ln["text"].split()] for q in x["text"].split())), None)
            if near and not near["hook"]:
                layout.append({"kind": "emphasis", "start": round(x["start"], 3), "end": near["end"], "text": x["text"], "size_px": near["lines"][0]["px"], "bbox": [round(v, 1) for v in near["box"]]})
        head = [v.strip() for v in str(st.get("header") or "").split("|")]
        items = [{"kind": "cenas", "start": 0.0, "end": round(total + 1, 3), "n": 0, "lines": [], "box": [0, 0, W, H], "move": {}, "mark": "cena", "land": 0}]
        items += [{"kind": "cena", "start": s["start"], "end": s["end"], "n": s["n"], "lines": [{"text": ln["text"], "at": [ln["at"]]} for ln in s["lines"]], "box": s["box"], "move": {}, "mark": "cena", "land": 0}
                  for s in sc]
        kinetic.save(ass_out, {"W": W, "H": H, "fps": pl["fps"], "family": fam, "fonts": {"display": str(dp), "base": str(fp), **types},
                               "colors": {n: col[n] for n in ("accent", "ink", "paper", "block", "block_ink")}, "faces": pl.get("faces_out", []), "macros": [], "items": items,
                               "cenas": {"look": cenas.FAMILIES[fam], "scenes": sc, "dark": mc["dark"], "joins": mc["joins"], "total": total,
                                         "header": (head + ["", ""])[:2], "sign": st["signature"]}})
        return h_end

    # ---- title
    if is_cenas:
        h_end = cenas_kinetic()
        cl = m["closing"]
    elif is_palco and kin:
        h_end = palco_kinetic()
        cl = m["closing"]
    elif kin:
        h_end = cinetico()
        cl = m["closing"]
    if is_palco and not kin:
        h_end = palco_classic()
    if h_end and not kin and not is_palco and not is_cenas:
        said = big_(esc(str(style["hook"]["text"]))).split()
        # On the cover the speaker must be seen, so a full screen title becomes stacked cards there.
        look = "pilhas" if static and st["hook_look"] == "tela" else st["hook_look"]
        full = look == "tela"
        if look in LOOKS:
            h_end = title(said, look)
        got = None if look in LOOKS else biggest(said, st["hook_size_pct"] * (1.25 if full else 1) * H / 100, .055 * W, 5 if full else 4, 0, h_end, 1.5,
                      (36, 33, 30, 40, 27, 24, 44, 48, 52) if full else (18, 21, 24, 27, 30, 34, 38, 42, 46, 50, 55, 60),
                      leading=1.16 if full else 1.34, hidden=full)
        if got and look != "pilhas":
            lines, px, y, w, h, box = got
            layout.append({"kind": "hook", "start": 0.0, "end": round(h_end, 3), "text": " ".join(said), "size_px": px, "bbox": box})
            lead, to = 1.16 if full else 1.34, text if static else under
            if full:
                rect = icons.rect(W * 1.02, H * 1.02)
                add(under, 20, 0, h_end - .2, f"\\an5\\pos({W / 2},{H / 2})\\bord0\\shad0\\1c&H{tag['accent']}&\\p1", rect)
                add(under, 21, 0, h_end - .2, f"\\an5\\pos({W / 2},{H / 2})\\bord0\\shad0\\1c&H{tag['ink']}&\\1a&HE4&\\p1", icons.dots(W, H, W / 14))
                add(under, 20, h_end - .2, h_end, f"\\an5\\move({W / 2},{H / 2},{W / 2},{-H * .55:.0f})\\bord0\\shad0\\1c&H{tag['accent']}&\\p1", rect)
            else:
                bh = (len(lines) - 1) * lead * px + 1.75 * px
                out_ = "" if static else "\\fad(0,160)"
                add(to, 4 if static else 20, 0, h_end, f"\\an5\\pos({W / 2},{y:.1f})\\bord0\\shad0\\1c&H{tag['ink']}&\\1a&H18&{out_}\\p1", icons.rect(W * 1.02, bh))
                for side in (-1, 1):                # two lines of colour that open from the middle
                    grow = "" if static else "\\fscx30\\t(0,380,0.5,\\fscx100)"
                    add(to, 5 if static else 21, 0, h_end, f"\\an5\\pos({W / 2},{y + side * bh / 2:.1f})\\bord0\\shad0\\1c&H{tag['accent']}&{out_}{grow}\\p1", icons.rect(W * 1.02, .13 * px))
            stop = h_end - .16 if full else h_end
            for li, line in enumerate(lines):
                last = li == len(lines) - 1
                ink = col["ink"] if full else col["accent"] if last else col["paper"]
                ly = y + (li - (len(lines) - 1) / 2) * lead * px
                mv = "" if static else f"\\fscx{94 - 3 * li}\\fscy{94 - 3 * li}\\t(0,{140 + 60 * li},\\fscx103\\fscy103)\\t({140 + 60 * li},{230 + 60 * li},\\fscx100\\fscy100)\\fad(0,100)"
                add(text, 6, 0, stop, f"\\an5\\pos({cx:.1f},{ly:.1f})\\bord0\\shad0{mv}\\fs{px * kd:.1f}\\1c{ass_color(ink)}&", " ".join(line), "Big")
        elif got:
            lines, px, y, w, h, box = got
            # A wide first card leaves its box while it enters turned 6 degrees at 82%: move the stack down by what would stick out.
            half = (fit.width(" ".join(lines[0]), px) + .60 * px) / 2
            over = y0 - (y - (len(lines) - 1) / 2 * 1.34 * px - max(.82 * (.61 * px + half * .105), .61 * px + half * .0262))
            if over > 0:
                y, box = y + over + 1, [box[0], box[1] + over + 1, box[2], box[3] + over + 1]
            layout.append({"kind": "hook", "start": 0.0, "end": round(h_end, 3), "text": " ".join(said), "size_px": px, "bbox": box})
            for li, line in enumerate(lines):
                t, last = " ".join(line), li == len(lines) - 1
                ly, lw = y + (li - (len(lines) - 1) / 2) * 1.34 * px, fit.width(" ".join(line), px) + .60 * px
                back, ink = ("accent", col["on_accent"]) if last else ("paper", col["ink"])
                a, ms = 0 if li == 0 else .10 * li, int(1000 * (h_end - .10 * li))
                tilt = (-1.5, 1.0, -1.0, 1.5)[li % 4]
                # The first line is already on the first frame, slightly small, because that frame is the thumbnail of the feed.
                mv = f"\\frz{tilt}" if static else pop(ms, 82 if li == 0 else 40, 150, tilt)
                if static:
                    a = 0
                body = f"\\an5\\pos({cx:.1f},{ly:.1f})\\bord0\\shad0{mv}"
                off = .07 * px
                add(text, 4, a, h_end, f"\\an5\\pos({cx + off:.1f},{ly + off:.1f})\\bord0\\shad0{mv}\\1c&H{tag['ink']}&\\p1", icons.rrect(lw, 1.22 * px, corner * px))
                add(text, 5, a, h_end, f"{body}\\1c&H{tag[back]}&\\p1", icons.rrect(lw, 1.22 * px, corner * px))
                add(text, 6, a, h_end, f"{body}\\fs{px * kd:.1f}\\1c{ass_color(ink)}&", t, "Big")
            # An arrow that draws itself towards the speaker, only when there is room for it.
            s = .055 * H
            spot = [cx - s, box[3] + .005 * H, cx + s, box[3] + .005 * H + 1.7 * s]
            if not static and spot[3] < y1 and is_free(spot, 0, h_end):
                ax, ay = cx, (spot[1] + spot[3]) / 2
                shape(text, 4, .45, h_end - .1, ax, ay, icons.path("seta-curva", 1.5 * s), "accent",
                      f"\\clip(0,0,{W},{spot[1]:.0f})\\t(0,350,\\clip(0,0,{W},{spot[3] + 4:.0f}))\\fad(0,120)")
        elif look not in LOOKS:
            h_end = 0

    # ---- giant words
    n = 0
    for x in pl["emphasis"] if e["enabled"] and not kin and not is_palco else []:
        a, b = max(0, x["start"] + offset), min(total, x["end"] + offset)
        if a < h_end or b - a < .2:
            continue
        if b - a < .7:
            a = max(min(a, b - .7), h_end)
        if any(q["start"] < b and q["end"] > a for q in m["cards"]):
            continue
        shp = st["shape"]
        tilt = (3, -2.5, 2)[n % 3] * st["tilt"] / 3 if shp in ("bloco", "tela") else 0
        said = big_(esc(x["text"])).split() if disp else esc(x["text"]).split()
        if shp in WORDS:
            if giant(x, said, shp, a, b, n):
                n += 1
            continue
        if shp == "tela":
            got = biggest(said, 1.5 * st["word_size_pct"] * H / 100, .085 * W, 3, a, b, tilt, (36, 33, 40, 30, 27, 24, 44, 52, 56), .1, 1.08, hidden=True)
            if not got:
                continue
            lines, px, y, w, h, box = got
            ground, front = (("accent", "ink"), ("ink", "accent"))[n % 2]
            rect, way, ms = icons.rect(W * 1.02, H * 1.02), 1 if n % 2 else -1, int(1000 * (b - a))
            for p, q, u, v in ((a, a + .12, way, 0), (a + .12, b - .12, 0, 0), (b - .12, b, 0, -way)):
                add(under, 12, p, q, f"\\an5\\move({W / 2:.0f},{H * (.5 + 1.03 * u):.0f},{W / 2:.0f},{H * (.5 + 1.03 * v):.0f})\\bord0\\shad0\\1c&H{tag[ground]}&\\p1", rect)
            shape(under, 13, a + .1, b - .12, cx, y, icons.rays(w * 1.05, h * 1.1, .2 * px), "paper" if ground == "ink" else "ink", "\\fscx70\\fscy70\\t(0,200,\\fscx108\\fscy108)\\fad(0,120)")
            for li, line in enumerate(lines):
                dy = (li - (len(lines) - 1) / 2) * 1.08 * px
                add(text, 6, a + .06, b - .1, f"\\an5\\pos({cx:.1f},{y + dy:.1f})\\org({cx:.1f},{y:.1f})\\bord0\\shad0{pop(ms - 160, 60, 90, tilt)}\\fs{px * kd:.1f}\\1c&H{tag[front]}&",
                    " ".join(line), "Big")
            layout.append({"kind": "emphasis", "start": round(a, 3), "end": round(b, 3), "text": x["text"], "size_px": px, "bbox": box})
            n += 1
            continue
        got = biggest(said, st["word_size_pct"] * H / 100, .085 * W, 1 if len(said) < 3 else 2, a, b, tilt,
                      (24, 22, 20, 18, 27, 30, 34, 38, 42, 46, 50, 54, 58, 61), .26, 1.08)
        # With the face high in the picture there is little room above it. Then the giant word takes the place of the
        # captions while it is on, which loses nothing: it is the word being said.
        if not got or got[1] < .75 * min(st["word_size_pct"] * H / 100, room / GROW / max(.1, fit.width(x["text"], 100) / 100 + .6)):
            z = min(b, a + st["takeover_s"])
            alt = biggest(said, st["word_size_pct"] * H / 100, .1 * W, 1 if len(said) < 2 else 2, a, z, tilt, (56, 58, 54, 60, 52, 50, 48), .26, 1.08, True)
            if alt and (not got or alt[1] > 1.2 * got[1]):
                got, b = alt, z
                taken.append((a, b))
        if not got:
            continue
        lines, px, y, w, h, box = got
        ms, off, look = int(1000 * (b - a)), .09 * px, n % 3
        back, ink = (("accent", col["on_accent"]), ("ink", col["accent"]), ("paper", col["ink"]))[look]
        layout.append({"kind": "emphasis", "start": round(a, 3), "end": round(b, 3), "text": x["text"], "size_px": px, "bbox": box})
        if shp == "faixa":                          # a band that shoots in from one edge of the screen and stops after the word
            side = 1 if n % 2 else -1
            colour, front, thin = (("accent", "on_accent", "paper"), ("ink", "accent", "accent"))[n % 2]
            wide = w / 2 + (cx if side < 0 else W - cx) + .1 * px
            bx = (wide - .02 * W) / 2 if side < 0 else W - (wide - .02 * W) / 2
            for lay, dy, hh, c_, lag in ((12, 0, h, colour, 0), (11, h / 2 + .09 * px, .12 * px, thin, .07)):
                add(under, lay, a + lag, a + lag + .16, f"\\an5\\move({bx + side * wide:.0f},{y + dy:.1f},{bx:.0f},{y + dy:.1f})\\bord0\\shad0\\1c&H{tag[c_]}&\\p1", icons.rect(wide, hh))
                add(under, lay, a + lag + .16, b, f"\\an5\\pos({bx:.0f},{y + dy:.1f})\\bord0\\shad0\\1c&H{tag[c_]}&\\fad(0,120)\\p1", icons.rect(wide, hh))
            for li, line in enumerate(lines):
                dy = (li - (len(lines) - 1) / 2) * 1.08 * px
                add(text, 6, a + .08, b, f"\\an5\\pos({cx:.1f},{y + dy:.1f})\\bord0\\shad0\\fscx85\\fscy85\\t(0,110,\\fscx104\\fscy104)\\t(110,180,\\fscx100\\fscy100)\\fad(60,120)"
                    f"\\fs{px * kd:.1f}\\1c{ass_color(col[front])}&", " ".join(line), "Big")
            n += 1
            continue
        if shp == "sublinhado":                     # no card: the word itself, and a pen stroke that draws itself under it
            for li, line in enumerate(lines):
                dy = (li - (len(lines) - 1) / 2) * 1.08 * px
                add(text, 6, a, b, f"\\an5\\pos({cx:.1f},{y + dy:.1f})\\bord{.055 * px:.1f}\\3c&H{tag['ink']}&\\shad{.03 * px:.1f}\\fscx70\\fscy70\\t(0,120,\\fscx105\\fscy105)\\t(120,200,\\fscx100\\fscy100)"
                    f"\\fad(40,140)\\fs{px * kd:.1f}\\1c&H{tag['accent' if n % 2 else 'paper']}&", " ".join(line), "Big")
            uy, bw = y + h / 2 - .06 * px, min(w * .98, room)
            for lay, grow, c_ in ((4, .035 * px, "ink"), (5, 0, "paper" if n % 2 else "accent")):
                shape(text, lay, a + .1, b, cx, uy, icons.brush(bw - 2 * (.035 * px - grow), .17 * px + 2 * grow), c_,
                      f"\\clip({cx - bw / 2:.0f},0,{cx - bw / 2:.0f},{H})\\t(0,280,0.6,\\clip({cx - bw / 2:.0f},0,{cx + bw / 2 + 4:.0f},{H}))\\fad(0,120)")
            n += 1
            continue
        card = .61 if shp == "pilula" else .12
        mv = pop(ms, 30, 130, tilt)
        for layer, dx, colour in ((4, off, "accent" if back == "ink" else "ink"), (5, 0, back)):
            add(text, layer, a, b, f"\\an5\\pos({cx + dx * .6:.1f},{y + dx * .6:.1f})\\bord0\\shad0{mv}\\1c&H{tag[colour]}&\\p1", icons.rrect(w, h, card * h if shp == "pilula" else card * px))
        for li, line in enumerate(lines):           # the lines open up together with the card
            dy = (li - (len(lines) - 1) / 2) * 1.08 * px
            add(text, 6, a, b, f"\\an5\\move({cx:.1f},{y + .3 * dy:.1f},{cx:.1f},{y + dy:.1f},0,110)\\org({cx:.1f},{y:.1f})\\bord0\\shad0{mv}"
                f"\\fs{px * kd:.1f}\\1c{ass_color(ink)}&", " ".join(line), "Big")
        # Short strokes burst out of the card, and a line draws itself under the word.
        burst = f"\\fscx60\\fscy60\\t(0,160,\\fscx112\\fscy112)\\fad(0,140)\\frz{-tilt}"
        shape(under, 3, a + .06, min(b, a + .46), cx, y, icons.rays(w * 1.02, h * 1.05, .22 * px), "accent", burst)
        uy = y + h / 2 + .24 * px
        spot = [cx - w * .42, uy - .1 * px, cx + w * .42, uy + .12 * px]
        if is_free(spot, a, b):
            shape(text, 4, a + .18, b - .1, cx, uy, icons.brush(w * .84, .13 * px), "accent" if back != "accent" else "paper",
                  f"\\clip({spot[0]:.0f},0,{spot[0]:.0f},{H})\\t(0,260,0.6,\\clip({spot[0]:.0f},0,{spot[2] + 4:.0f},{H}))\\fad(0,90)")
        n += 1

    # ---- the captions are drawn now, since a giant word may have taken their place for a moment
    for item, page, lines, px, cy, w, h, start, end in sheets:
        for p, q in taken:
            if start < p < end:
                end = p
            elif p <= start < q:
                start = q
        if end - start < .2:
            layout.remove(item)
            continue
        item.update(start=round(start, 3), end=round(end, 3))
        hidden = sum(1 for x in page[1:] if x["start"] + offset <= start)        # words already said while the giant word was there
        slide, IN = min(.30 * px, max(0, y1 - cy - h / 2)), .13       # the page, box included, never comes in from outside the safe area

        def enter(a, y):
            """Position and transparency of something that starts at a, while the page is still sliding in."""
            p = min(1, (a - start) / IN)
            left = int(1000 * (IN - (a - start)))
            q = 1 - (1 - p) ** 2
            if left <= 10 or is_cenas:                              # there is a solid box, so nothing fades
                return f"\\pos(@,{y:.1f})", ""
            return f"\\move(@,{min(y + slide * (1 - q), y1 - .7 * px):.1f},@,{y:.1f},0,{left})", f"\\alpha{alpha(200 * (1 - p))}\\t(0,{left},\\alpha&H00&)"
        if c["box_color"]:
            pos, _ = enter(start, cy)                               # the box is solid at once: while it faded in, the letters stood on the shirt
            add(text, 0, start, end, f"\\an5{pos.replace('@', f'{cx:.1f}')}\\bord0\\shad0\\1c{ass_color(c['box_color'])}&\\p1",
                icons.rrect(w, h, (.5 * h if c.get("pill") else .28 * px)))
        idx, slid = 0, None
        for li, line in enumerate(lines):
            y = cy + (li - (len(lines) - 1) / 2) * bc.LINE * px
            for t, (x, ww) in zip(line, words_at(line, px, cx, live)):
                a = max(start, page[idx]["start"] + offset) if idx > hidden else start
                a = min(a, end)                                     # a giant word may have ended the page before this word was said
                b = min(end, page[idx + 1]["start"] + offset) if idx + 1 < len(page) else end
                b = max(b, a) if idx >= hidden else a
                for p, q, colour in ((start, a, c["upcoming_color"] or c["color"]), (b, end, c["color"])):
                    pos, fade = enter(p, y)
                    add(text, 2, p, q, f"\\an5{pos.replace('@', f'{x:.1f}')}\\fs{px * k:.1f}\\1c{ass_color(colour)}&{fade}", t, "Cap")
                pos, fade = enter(a, y)
                pos = pos.replace("@", f"{x:.1f}")
                bump = "\\fscx86\\fscy86\\t(0,70,\\fscx106\\fscy106)\\t(70,130,\\fscx100\\fscy100)"
                chip = "block" if is_palco else "paper"   # deep blue box on the navy seam pill: the light word reads at every instant if any(p <= a < q for p, q in accent_cards) else "accent"
                if is_cenas:                                        # the mark is there from the first instant, so no letter waits for its ground
                    if st["word_mark"] == "caixa":
                        add(text, 1, a, b, f"\\an5{pos}\\bord0\\shad0\\1c&H{tag['accent']}&\\frz{(-1.5, 1.2)[idx % 2]}\\p1", icons.rrect(ww + .30 * px, 1.12 * px, .06 * px))
                    else:
                        py, _ = enter(a, y + .58 * px)
                        add(text, 1, a, b, f"\\an5{py.replace('@', f'{x:.1f}')}\\bord0\\shad0\\1c&H{tag['accent']}&\\fscx25\\t(0,140,\\fscx100)\\p1", icons.rect(ww, .07 * px))
                    add(text, 3, a, b, f"\\an5{pos}\\fs{px * k:.1f}\\bord0\\shad0\\1c&H{tag['ink' if st['word_mark'] == 'caixa' else 'accent']}&", t, "Cap")
                    idx += 1
                    continue
                if st["word_mark"] in ("espera", "solta"):          # the words light up as they are said, or stand still
                    add(text, 3, a, b, f"\\an5{pos}\\fs{px * k:.1f}\\1c{ass_color(c['color'])}&{fade}" + ("\\bord0\\shad0" if c["box_color"] else ""), t, "Cap")
                    idx += 1
                    continue
                if kin and st["word_mark"] in ("caixa", "linha"):       # one mark for the whole page, that runs from word to word
                    box_ = st["word_mark"] == "caixa"
                    my, mw = (y, ww + .30 * px) if box_ else (y + .56 * px, ww)
                    if slid and a - start > IN:
                        go = f"\\an5\\move({slid[0]:.1f},{slid[1]:.1f},{x:.1f},{my:.1f},0,110)\\fscx{100 * slid[2] / mw:.0f}\\t(0,90,\\fscx{106 if box_ else 100})\\t(90,150,\\fscx100)"
                    else:
                        py, _ = enter(a, my)
                        go = f"\\an5{py.replace('@', f'{x:.1f}')}\\fscx20\\t(0,110,\\fscx100)"
                    add(text, 1, a, b, f"{go}\\bord{0 if box_ else .03 * px:.1f}\\3c&H{tag['ink']}&\\shad0\\1c&H{tag[chip]}&\\p1",
                        icons.rrect(mw, 1.10 * px, .20 * px) if box_ else icons.rect(mw, .10 * px))
                    ink = (col["paper"] if is_palco else col["on_accent"] if chip == "accent" else col["ink"]) if box_ else col["paper"]
                    # The box needs 110 ms to arrive. Until then the word stays light with its outline, and only then it turns dark.
                    dark = (f"\\1c{ass_color(ink)}&\\bord0\\shad0" if is_palco else
                            f"\\1c{ass_color(col['paper'])}&\\t(110,111,\\1c{ass_color(ink)}&\\bord0\\shad0)") if box_ else f"\\1c{ass_color(ink)}&"
                    add(text, 3, a, b, f"\\an5{pos}\\fs{px * k:.1f}{dark}{bump}", t, "Cap")
                    slid = (x, my, mw)
                    idx += 1
                    continue
                if st["word_mark"] != "caixa":
                    line_ = st["word_mark"] == "linha"
                    add(text, 3, a, b, f"\\an5{pos}\\fs{px * k:.1f}\\1c&H{tag['paper' if line_ else chip]}&{bump}", t, "Cap")
                    if line_:
                        py, _ = enter(a, y + .56 * px)
                        add(text, 1, a, b, f"\\an5{py.replace('@', f'{x:.1f}')}\\bord{.03 * px:.1f}\\3c&H{tag['ink']}&\\shad0\\1c&H{tag[chip]}&\\fscx30\\t(0,110,\\fscx100)\\p1", icons.rect(ww, .10 * px))
                    idx += 1
                    continue
                add(text, 1, a, b, f"\\an5{pos}\\bord0\\shad0\\1c&H{tag[chip]}&{bump}\\p1", icons.rrect(ww + .30 * px, 1.10 * px, .20 * px))
                ink = col["on_accent"] if chip == "accent" else col["ink"]
                add(text, 3, a, b, f"\\an5{pos}\\fs{px * k:.1f}\\bord0\\shad0\\1c{ass_color(ink)}&{bump}", t, "Cap")
                idx += 1

    # ---- icon cards: a two colour wipe, an icon and the word, with the captions still on top
    for i, x in enumerate([] if kin or is_palco else m["cards"]):
        a, b = max(0, x["start"] + offset), min(total, x["end"] + offset)
        ground, front, detail = (("accent", "ink", "paper"), ("ink", "accent", "paper"))[i % 2]
        for layer, colour, lag in ((10, detail, 0), (11, ground, .05)):
            rect, way = icons.rect(W * 1.02, H * 1.02), 1 if i % 2 == 0 else -1
            for p, q, u, v in ((a + lag, a + lag + .17, -way, 0), (a + lag + .17, b - .22 + lag, 0, 0), (b - .22 + lag, b - .05 + lag, 0, way)):
                add(under, layer, p, q, f"\\an5\\move({W * (.5 + 1.03 * u):.0f},{H / 2:.0f},{W * (.5 + 1.03 * v):.0f},{H / 2:.0f})"
                    f"\\bord0\\shad0\\1c&H{tag[colour]}&\\p1", rect)
        add(under, 12, a + .2, b - .2, f"\\an5\\move({W * .5:.0f},{H * .5:.0f},{W * .5:.0f},{H * .485:.0f})\\bord0\\shad0\\1c&H{tag[front]}&\\1a&HE0&\\fad(80,40)\\p1",
            icons.dots(W, H, W / 14))
        size, iy, ms = .20 * H, .275 * H, int(1000 * (b - a - .3))
        for layer, (role, path) in enumerate(icons.layers(x["icon"], size)):
            shape(under, 14 + layer, a + .12, b - .18, W / 2, iy, path, {"a": front, "b": ground, "c": detail}[role],
                  f"\\fscx20\\fscy20\\frz-14\\t(0,130,\\fscx112\\fscy112\\frz5)\\t(130,220,\\fscx100\\fscy100\\frz0)\\t({ms - 110},{ms},\\fscx70\\fscy70\\alpha&HFF&)")
        said = esc(x["text"]).split()
        px = int(st["word_size_pct"] * H / 100)
        while px > 20 and not fit.wrap(said, px, room / GROW, 1):
            px = int(px * .95)
        # Under the icon, smaller when the captions are close, or below them when they take that place.
        on_ = [q["bbox"] for q in caps if q in layout and q["start"] < b - .2 and q["end"] > a + .16]
        spots = [(int(px * z), v * H) for z in (1, .82, .66, .5) for v in (.445, .425, .60, .57)]
        px, y = next(((z, v) for z, v in spots if v + .6 * z <= y1 and not any(q[1] < v + .6 * z and q[3] > v - .6 * z for q in on_)), (px, .445 * H))
        w = fit.width(" ".join(said), px)
        layout.append({"kind": "card", "start": round(a + .2, 3), "end": round(b - .22, 3), "text": x["text"], "size_px": px,
                       "bbox": [round(v, 1) for v in (cx - GROW * w / 2, y - .6 * px, cx + GROW * w / 2, y + .6 * px)], "icon": x["icon"]})
        add(text, 6, a + .16, b - .2, f"\\an5\\pos({cx:.1f},{y - drop * px:.1f})\\bord0\\shad0{pop(int(1000 * (b - a - .36)), 40, 90)}\\fs{px * kd:.1f}\\1c&H{tag[front]}&",
            " ".join(said), "Big")

    # ---- closing phrase: the picture goes soft and dark, and each word lands when it is said
    if cl and not kin and not is_palco and not is_cenas:
        a, b = max(0, cl["start"] + offset), cl["end"]
        said = [big_(esc(pl["words"][i]["text"])) for i in skip]
        big, best = int(st["closing_size_pct"] * H / 100), None
        while big >= .07 * W and not best:
            r = loud.wrap(said, big, (room - .5 * big) / 1.08, 7)
            if r and len(r) * 1.3 * big <= (y1 - y0) * (.8 if st["signature"] else .96):
                best = r
            else:
                big = int(big * .95)
        lines = best or [said]
        mid = (y0 + y1) / 2
        rect = icons.rect(W * 1.02, H * 1.02)
        add(under, 0, a, b, f"\\an5\\pos({W / 2},{H / 2})\\bord0\\shad0\\1c&H{tag['ink']}&\\alpha&HFF&\\t(0,260,\\alpha{alpha(255 * (1 - st['closing_dark']))})\\p1", rect)
        shape(under, 1, a, min(b, a + .16), W / 2, H / 2, rect, "paper", f"\\alpha{alpha(255 * (1 - st['flash']))}\\t(0,150,\\alpha&HFF&)")
        ys = [mid + (i - (len(lines) - 1) / 2) * 1.3 * big for i in range(len(lines))]
        i, wide = 0, 0
        for line, y in zip(lines, ys):
            wide = max(wide, loud.width(" ".join(line), big))
            for t, (x, ww) in zip(line, words_at(line, big, cx, loud)):
                at = max(a + .05, pl["words"][cl["first"] + i]["start"] + offset)
                at = min(at, b - .1)
                strong = cl["first"] + i in cl["strong"]
                mv = f"\\alpha&HFF&\\fscx55\\fscy55\\t(0,90,\\alpha&H00&\\fscx108\\fscy108)\\t(90,170,\\fscx100\\fscy100)"
                if strong and st["closing_look"] == "cor":
                    letters(8, at, b, x, y, big, t, "accent", mv)
                    i += 1
                    continue
                if strong:
                    add(text, 7, at, b, f"\\an5\\pos({x:.1f},{y:.1f})\\bord0\\shad0{mv}\\1c&H{tag['accent']}&\\p1", icons.rrect(ww + .30 * big, 1.14 * big, .16 * big))
                add(text, 8, at, b, f"\\an5\\pos({x:.1f},{y - drop * big:.1f})\\fs{big * kd:.1f}{mv}" + (f"\\bord0\\shad0\\1c{ass_color(col['on_accent'])}&" if strong else f"\\1c&H{tag['paper']}&"), t, "Big")
                i += 1
        gw, gh = 1.08 * wide + .3 * big, len(lines) * 1.3 * big
        last = min(pl["words"][cl["last"]]["start"] + offset + .15, b - .2)
        layout.append({"kind": "closing", "start": round(a, 3), "end": round(b, 3), "text": " ".join(said), "size_px": big, "full_from": round(last, 3),
                       "bbox": [round(v, 1) for v in (cx - gw / 2, mid - gh / 2, cx + gw / 2, mid + gh / 2)]})
        uy = ys[-1] + .95 * big
        if uy + .1 * big < y1:
            uw = min(.5 * room, wide)
            shape(text, 7, last, b, cx, uy, icons.brush(uw, .14 * big), "accent",
                  f"\\clip({cx - uw / 2:.0f},0,{cx - uw / 2:.0f},{H})\\t(0,350,0.6,\\clip({cx - uw / 2:.0f},0,{cx + uw / 2 + 4:.0f},{H}))")
        if st["signature"]:                         # small and always in the same place: the series is recognised by it
            sp, sig = int(.036 * W), esc(st["signature"]).upper()
            add(text, 7, a + .3, b, f"\\an5\\pos({cx:.1f},{y1 - .9 * sp:.1f})\\bord0\\shad0\\fad(250,0)\\fs{sp * k:.1f}\\1c&H{tag['paper']}&\\1a&H30&", sig, "Cap")

    # ---- name and role
    lt = None if is_palco else m["lower_third"]
    if lt:
        a, b = lt["start"] + offset, lt["end"] + offset
        px = int(.05 * W)
        name, role = esc(lt["name"]).upper(), esc(lt["role"])
        while px > .03 * W and max(fit.width(name, px), fit.width(role, .72 * px)) + 1.2 * px > room:
            px -= 1
        nw = fit.width(name, px) + .8 * px
        rw = fit.width(role, int(.72 * px)) + .8 * px if role else 0
        h = 1.5 * px + (1.2 * px if role else 0)
        for q in (63, 61, 20, 17, 24, 28, 32, 48, 44, 40, 52, 56):
            top = min(max(q * H / 100 - h / 2, y0), y1 - h)
            if is_free([x0, top, x0 + max(nw, rw), top + h], a, b):
                ny, ry = top + .75 * px, top + 1.5 * px + .6 * px
                for bx, by, bw, bh, colour, ink, t, size, lag in ((x0 + nw / 2, ny, nw, 1.5 * px, "accent", col["on_accent"], name, px, 0),
                                                                  (x0 + rw / 2, ry, rw, 1.2 * px, "ink", col["paper"], role, int(.72 * px), .1)):
                    if t:
                        clip = f"\\clip({x0:.0f},0,{x0:.0f},{H})\\t(0,260,0.5,\\clip({x0:.0f},0,{bx + bw / 2 + 2:.0f},{H}))\\fad(0,160)"
                        add(text, 4, a + lag, b, f"\\an5\\pos({bx:.1f},{by:.1f})\\bord0\\shad0\\1c&H{tag[colour]}&{clip}\\p1", icons.rect(bw, bh))
                        add(text, 5, a + lag, b, f"\\an5\\pos({bx:.1f},{by:.1f})\\bord0\\shad0\\fs{size * kd:.1f}\\1c{ass_color(ink)}&{clip}", t, "Big")
                layout.append({"kind": "lower_third", "start": round(a, 3), "end": round(b, 3), "text": f"{name} {role}".strip(), "size_px": px,
                               "bbox": [round(v, 1) for v in (x0, top, x0 + max(nw, rw), top + h)]})
                break

    if st.get("fade"):
        for i in range(24):
            add(under, 0, 0, total, f"\\an7\\pos(0,{H * (.52 + .02 * i):.0f})\\bord0\\shad0\\1c&H{tag['ink']}&\\1a{alpha(255 - 170 * ((i + 1) / 24) ** 1.2)}\\p1", icons.rect(W, .02 * H + (1 if i == 23 else 0)))
    if st.get("frame"):
        add(under, 25, 0, total, f"\\an7\\pos(0,0)\\bord0\\shad0\\1c&H{tag[st['frame']]}&\\p1", icons.window(W, H, .026 * W, .07 * W))

    # ---- progress bar at the very top, over everything
    if st["progress"] and not static:
        bh, ms = max(6, round(.0065 * H)), int(1000 * total)
        add(under, 30, 0, total, f"\\an7\\pos(0,0)\\bord0\\shad0\\1c&H{tag['ink']}&\\1a&H90&\\p1", icons.rect(W, bh))
        add(under, 31, 0, total, f"\\an7\\pos(0,0)\\bord0\\shad0\\1c&H{tag['accent']}&\\fscx0\\t(0,{ms},\\fscx100)\\p1", icons.rect(W, bh))

    fam, small = style["font"]["family"], st.get("small") or {}
    row = "Style: {},{},{:.1f},{},&H00FFFFFF,{},&H78000000,0,{},0,0,100,100,0,0,1,{:.1f},{:.1f},5,0,0,0,1"
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{row.format('Cap', fam, base * k, ass_color(c['color']), ass_color(c['outline_color']), 0, 0 if c['box_color'] else ol, sh)}
{row.format('Txt', fam, base * k, ass_color(c['color']), ass_color(c['outline_color']), 0, 0, 0)}
{row.format('Big', disp['family'] if disp else fam, base * kd, ass_color(c['color']), ass_color(c['outline_color']), -1 if disp and disp.get('italic') else 0, 0 if c['box_color'] else ol, sh)}
{row.format('Small', small.get('family', fam), base * k, ass_color(c['color']), ass_color(c['outline_color']), -1 if small.get('italic') else 0, 0, 0)}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    Path(ass_out).write_text(head + "\n".join(text) + "\n", "utf8")
    graphics(ass_out).write_text(head + "\n".join(under) + "\n", "utf8")
    out = []
    for p, q in cues:
        a = max(0, p[0]["start"] + offset)
        b = min(q[0]["start"] + offset if q else total, p[-1]["end"] + offset + .35, total)
        if b > a:
            out.append({"kind": "caption", "start": round(a, 3), "end": round(b, 3), "plain": " ".join(w["text"] for w in p)})
    write_json(layout_out, {"width": W, "height": H, "offset_s": offset, "safe_px": [round(v, 1) for v in (x0, y0, x1, y1)],
                            "events": layout, "cues": out})


def settle(ass, layout):
    """Copies to the layout what the kinetic engine only decided on seeing the pictures: a word that did not go behind the speaker."""
    f = kinetic.path_of(ass)
    if not f.is_file():
        return
    seen, lay = {(i["kind"], i["start"]): i for i in read_json(f)["items"]}, read_json(layout)
    for e in lay["events"]:
        i = seen.get((e["kind"], e["start"]))
        if i and e.get("depth") and not i.get("depth"):
            e.update(bbox=i["box"], depth=False)
    write_json(layout, lay)


def graphics(ass):
    """The file with the full screen graphics that goes under the text of this ASS."""
    return Path(ass).with_suffix(".motion.ass")


# ---------------------------------------------------------------- sound

def sound(kind, sr=SR, family="classico"):
    """Short mono sounds made from nothing, always the same. Peak 1."""
    rng = np.random.default_rng(7)
    tones = {("suave", "pop"): (.45, ((880, 1, 9), (1320, .5, 12), (2640, .15, 20)), .004), ("suave", "deep"): (.95, ((110, 1, 3), (165, .7, 3.4), (220, .5, 4)), .12),
             ("tambor", "pop"): (.30, ((82, 1, 14), (123, .4, 22)), .002), ("tambor", "deep"): (.90, ((46, 1, 5), (69, .5, 7)), .003)}.get((family, kind))
    if tones:                                       # soft bell and warm chord, or a drum: a few decaying tones
        d, parts, rise = tones
        t = np.arange(int(d * sr)) / sr
        drop = 5 * (1 - np.exp(-t * 30)) if family == "tambor" else 0
        x = sum(g * np.sin(2 * np.pi * (f * t + drop)) * np.exp(-t * v) for f, g, v in parts) * np.minimum(1, t / rise)
        if family == "tambor":
            n = int(.012 * sr)
            x[:n] += .5 * rng.standard_normal(n) * np.linspace(1, 0, n)
    elif kind == "pop":
        t = np.arange(int(.11 * sr)) / sr
        x = np.sin(2 * np.pi * (170 * t + 9 * (1 - np.exp(-t * 38)))) * np.exp(-t * 34)
        x[:int(.004 * sr)] += .25 * rng.standard_normal(int(.004 * sr)) * np.linspace(1, 0, int(.004 * sr))
    elif kind in ("hit", "snap", "shutter", "zap", "ticks", "rise"):        # the impacts of the kinetic engine
        d = {"hit": .42, "snap": .14, "shutter": .16, "zap": .34, "ticks": .36, "rise": .40}[kind]
        t = np.arange(int(d * sr)) / sr
        air = rng.standard_normal(len(t))
        crisp = np.concatenate([[0], np.diff(air)])
        if kind == "hit":
            x = np.sin(2 * np.pi * (54 * t + 7 * (1 - np.exp(-t * 26)))) * np.exp(-t * 9) + .35 * crisp * np.exp(-t * 70)
        elif kind == "snap":
            x = crisp * np.exp(-t * 60) + .5 * np.sin(2 * np.pi * (240 * t + 4 * (1 - np.exp(-t * 60)))) * np.exp(-t * 40)
        elif kind == "shutter":
            x = crisp * (np.exp(-t * 130) + .8 * (t > .06) * np.exp(-np.maximum(0, t - .06) * 110))
        elif kind == "zap":
            x = np.sign(np.sin(2 * np.pi * 120 * t)) * (rng.random(len(t) // 1200 + 1).repeat(1200)[:len(t)] > .45) * np.exp(-t * 5) * .5 + .15 * crisp * np.exp(-t * 9)
        elif kind == "ticks":
            x = sum((t >= q) * np.sin(2 * np.pi * (900 + 260 * i) * np.maximum(0, t - q)) * np.exp(-np.maximum(0, t - q) * 90) for i, q in enumerate(np.arange(6) * .05))
        else:
            x = np.sin(2 * np.pi * (180 * t + 420 * t ** 2)) * (t / d) ** 2 * .6 + .3 * crisp * (t / d) ** 3
    else:
        d, lo, hi = {"suave": (.5, 300, 2600), "tambor": (.24, 250, 3600)}.get(family, (.34, 500, 5200)) if kind == "whoosh" else (.75, 60, 900)
        n = int(d * sr)
        t = np.arange(n) / n
        spec, f = np.fft.rfft(rng.standard_normal(n)), np.fft.rfftfreq(n, 1 / sr)
        x = np.fft.irfft(spec * np.exp(-((np.log(np.maximum(f, 1) / math.sqrt(lo * hi)) / math.log(hi / lo) * 2.4) ** 2)), n)
        x = x / np.abs(x).max() * np.sin(np.pi * t ** .7) ** 2
        if kind == "deep":
            s = np.arange(n) / sr
            x = .5 * x + .7 * np.sin(2 * np.pi * (52 * s + 6 * (1 - np.exp(-s * 9)))) * np.exp(-s * 5) * np.minimum(1, s / .01)
    x = x * np.minimum(1, np.arange(len(x), 0, -1) / (.01 * sr))
    return (x / np.abs(x).max()).astype(np.float32)


def speech_level(x):
    """RMS of the loud part of the voice, ignoring pauses. x is float, one channel or two."""
    n = SR // 20
    y = x if x.ndim == 1 else x.mean(axis=1)
    y = y[:len(y) // n * n].reshape(-1, n)
    r = np.sqrt((y ** 2).mean(axis=1)) if len(y) else np.zeros(1)
    return float(np.percentile(r, 80)) or 1.0


def mix(x, pl, style, music=None):
    """Adds the short sounds, and the bed (the user's music or our own track) when there is one, to the int16 stereo voice."""
    st, y = style["motion"], x.astype(np.float32)
    voice = speech_level(y)
    trim = st.get("sounds_trim_db", 0.0)
    for s in pl["motion"]["sounds"]:
        w = sound(s["kind"], family=st["sound_set"])
        w = w / np.sqrt((w ** 2).mean()) * voice * 10 ** ((st["sounds_db"] + trim - (3 if s["kind"] in ("hit", "snap", "shutter") else 0)) / 20)
        a = int(s["t"] * SR)
        w = w[:max(0, len(y) - a)]
        y[a:a + len(w)] += w[:, None]
    if music is not None and len(music):
        z = np.tile(music.astype(np.float32), (len(y) // len(music) + 1, 1))[:len(y)]
        n = SR // 10                                # the music steps back while somebody speaks
        lv = np.sqrt((np.pad(x.astype(np.float32).mean(axis=1), (0, -len(x) % n)).reshape(-1, n) ** 2).mean(axis=1))
        duck = np.where(lv > .2 * voice, 1.0, st.get("music_duck", 1.8))
        duck = np.convolve(np.pad(duck, 4, mode="edge"), np.ones(9) / 9, "valid")
        g = np.interp(np.arange(len(y)), np.arange(len(duck)) * n + n / 2, duck)
        k = np.arange(len(y), dtype=np.float32)
        fade = np.minimum(np.minimum(1, k / (st.get("music_fade_in_s", .5) * SR)), np.minimum(1, (len(y) - k) / (st.get("music_fade_out_s", 1.2) * SR)))
        fade = np.sin(np.pi / 2 * fade) ** 2          # starts and ends softly, without a corner
        y += z / speech_level(z) * voice * 10 ** (st["music_db"] / 20) * (g * fade)[:, None]
    top = np.abs(y).max()
    return (y * min(1, 32000 / top) if top else y).astype(np.int16)


def room_tone(x, n):
    """n samples of the quietest moment of the recording, so that the final hold is not digital silence."""
    k = SR // 5
    if len(x) < 2 * k:
        return np.zeros((n, x.shape[1]), np.int16)
    blocks = x[:len(x) // k * k].reshape(-1, k, x.shape[1]).astype(np.float32)
    q = blocks[int(np.argmin((blocks ** 2).mean(axis=(1, 2)) + 1e9 * ((blocks ** 2).mean(axis=(1, 2)) < 1)))]
    loop = np.concatenate([q, q[::-1]])             # forwards and backwards, so the joint never clicks
    y = np.tile(loop, (n // len(loop) + 1, 1))[:n]
    return (y * np.linspace(1, .3, n)[:, None]).astype(np.int16)
