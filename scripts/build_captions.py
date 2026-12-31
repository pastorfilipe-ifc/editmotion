#!/usr/bin/env python3
"""Turn a plan into an ASS file with word highlighting, emphasis text and a layout report."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_env  # noqa: E402

setup_env.reexec()
from PIL import ImageFont  # noqa: E402
from common import ass_color, ass_font_scale, font_path, load_style, norm, read_json, write_json  # noqa: E402

LINE = 1.2
# Words that lean on the next one. A page that ends in one of them leaves the reader hanging.
WEAK = set("""a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela pelos pelas para pra pro com sem sob sobre
ate e ou mas que se como quando onde porque ao aos me te lhe lhes meu minha meus minhas seu sua seus suas nosso nossa nossos nossas
cada the an of to in on at for with and or but that my your his her their our""".split())
LIGHT = set("nao ja eu ele ela voce eles elas voces vai vou ta esta foi e muito mais tao outra outro outras outros esse essa este esta".split())
END, COMMA = re.compile(r"[.?!…][\"'”’)]*$"), re.compile(r"[,;:]$")


def ts(t):
    cs = max(0, int(round(t * 100)))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def esc(t):
    return t.replace("\\", "/").replace("{", "(").replace("}", ")")


class Fitter:
    def __init__(self, path):
        self.path, self.cache, self.known = str(path), {}, {}

    def width(self, text, px):
        if (text, px) not in self.known:        # the search for a place asks for the same words many times
            if px not in self.cache:
                self.cache[px] = ImageFont.truetype(self.path, px)
            self.known[text, px] = self.cache[px].getlength(text)
        return self.known[text, px]

    def wrap(self, words, px, maxw, max_lines):
        """Fewest lines that fit, then the most even split. None when it does not fit."""
        lines, cur = [], []
        for w in words:
            if cur and self.width(" ".join(cur + [w]), px) > maxw:
                lines.append(cur)
                cur = []
            cur.append(w)
        lines.append(cur)
        if len(lines) > max_lines or any(self.width(" ".join(x), px) > maxw for x in lines):
            return None
        if len(lines) == 2:
            opts = [(words[:i], words[i:]) for i in range(1, len(words))]
            best = min(opts, key=lambda o: max(self.width(" ".join(x), px) for x in o))
            lines = list(best)
        elif len(lines) > 2:                    # the same number of lines, as even as possible, so no word is left alone at the end
            n, N = len(lines), len(words)
            wide = lambda i, j: self.width(" ".join(words[i:j]), px)  # noqa: E731
            best = {(0, 0): (0, [])}
            for k in range(1, n + 1):
                for j in range(k, N - (n - k) + 1):
                    best[k, j] = min(((max(best[k - 1, i][0], wide(i, j)), best[k - 1, i][1] + [words[i:j]]) for i in range(k - 1, j) if (k - 1, i) in best), key=lambda x: x[0])
            lines = best[n, N][1]
        return lines

    def over(self, words, px, maxw, max_lines):
        """0 when the words fit in max_lines, 1 when they need one line more, 2 when not even that is enough."""
        return next((i for i in (0, 1) if self.wrap(words, px, maxw, max_lines + i) is not None), 2)

    def fit(self, words, px, maxw, max_lines, least=8):
        """Shrinks down to the smallest legible size, and under it only when a single word would not fit."""
        size = px
        while size > 8:
            r = self.wrap(words, size, maxw, max_lines)
            if r:
                return r, size
            if size <= least and len(words) > 1:        # one more line, before letters nobody can read
                r = self.wrap(words, size, maxw, max_lines + 1)
                if r:
                    return r, size
            size = max(least, int(size * .94)) if size > least else int(size * .94)
        return [words], size


def is_weak(w):
    """'e' is weak and 'é' is not, so the accents of the short verbs count."""
    t = re.sub(r"\W", "", w["text"].lower())
    return norm(t) in WEAK and t not in ("é", "dá", "dás", "nós", "pôr", "quê")


def paginate(words, n, fits=None, min_s=.7, total=None, loose=False):
    """Split the speech in pages of about n words, choosing all the breaks together.

    In order of importance: no page with a single word, no page that ends in an article, preposition or unstressed
    pronoun, no page too short to read, and breaks where the sentence breaks. n=1 is typographic emphasis, one word each.
    loose: one large line only (scene families). A strong word may stand alone, and then no page crosses a sentence or ends weak.
    """
    if n <= 1 or len(words) < 2:
        return [[w] for w in words]
    N = len(words)
    end = [bool(END.search(w["text"])) for w in words]
    comma = [bool(COMMA.search(w["text"])) for w in words]
    gap = [words[i + 1]["start"] - words[i]["end"] if i + 1 < N else 9 for i in range(N)]

    def cost(i, j):
        k, last = j - i, j - 1
        c = ((18 if len(norm(words[i]["text"])) > 3 else 300) if loose else 100) if k == 1 else 0
        if is_weak(words[last]) and not end[last] and j < N:
            c += 15 if comma[last] else 260 if loose else 60
        elif norm(words[last]["text"]) in LIGHT and not end[last] and not comma[last] and j < N:
            c += 5
        for m in range(i, last):
            c += (160 if loose else 30) * end[m] + (14 if loose else 3.5) * comma[m] + 25 * (gap[m] > .6)
        c += 0 if end[last] or j == N else .5 if comma[last] else 3
        c += 4 * (k - n) ** 1.5 if k > n else .8 * (n - k)
        shown = (words[j]["start"] if j < N and gap[last] < .35 else min(words[last]["end"] + .35, total or 1e9)) - words[i]["start"]
        c += (55 if loose else 90) * max(0, min_s - shown) / min_s
        c += loose * (45 * (shown < .34) + 300 * (shown < .21))       # a flash nobody reads, or a page that would be dropped
        if fits and k > 1:                      # one line more is bad, letters under the smallest size are much worse
            c += (0, 110, 600)[min(2, fits(words[i:j]))]
        return c
    best = [0.0] + [1e18] * N
    back = [0] * (N + 1)
    for j in range(1, N + 1):
        for i in range(max(0, j - n - 2), j):
            v = best[i] + cost(i, j)
            if v < best[j]:
                best[j], back[j] = v, i
    pages, j = [], N
    while j:
        pages.append(words[back[j]:j])
        j = back[j]
    return pages[::-1]


def bad_breaks(texts, n, loose=False):
    """Pages (as text) with a single word, or that end in a weak word. The last page may end in anything."""
    if n <= 1:
        return []
    out = []
    for k, t in enumerate(texts):
        w = t.split()
        if len(w) == 1 and len(texts) > 1 and not (loose and len(norm(w[0])) > 3):
            out.append(t)
        elif k + 1 < len(texts) and is_weak({"text": w[-1]}) and not re.search(r"\W$", w[-1]):
            out.append(t)
    return out


def build(plan, style, W, H, ass_out, layout_out, offset=0.0):
    if plan.get("motion") and style["motion"]["enabled"]:
        import motion
        return motion.build(plan, style, W, H, ass_out, layout_out, offset)
    c, e, safe = style["caption"], style["emphasis"], style["safe_area"]
    fp = font_path(style)
    k, fit = ass_font_scale(fp), Fitter(fp)
    ol = c["outline_pct"] * H / 100
    sh = 0 if c["box_color"] else c["shadow_pct"] * H / 100
    pad = .35 * c["size_pct"] * H / 100 if c["box_color"] else ol + sh + 2
    x0, x1 = safe["left"] * W, (1 - safe["right"]) * W
    y0, y1 = safe["top"] * H, (1 - safe["bottom"]) * H
    # The horizontal centre follows the safe area, and the pop animation needs 4% of slack.
    cx, maxw = (x0 + x1) / 2, (x1 - x0 - 2 * pad) * .96
    up = (lambda t: t.upper()) if style["font"]["uppercase"] else (lambda t: t)
    total = plan["total_frames"] / plan["fps"]
    ev, layout = [], []

    def place(lines, px, center):
        h = len(lines) * LINE * px + 2 * pad
        cy = min(max(center / 100 * H, y0 + h / 2), y1 - h / 2)
        w = max(fit.width(" ".join(x), px) for x in lines) + 2 * pad
        ys = [cy + (i - (len(lines) - 1) / 2) * LINE * px for i in range(len(lines))]
        return ys, [round(v, 1) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]

    floor = int(c["min_width_pct"] * W / 100)
    base = max(int(c["size_pct"] * H / 100), floor)
    roomy = max(floor, int(.85 * base))         # a page that would shrink more than this is split instead
    said = plan["words"] if c["enabled"] else []
    pages = paginate(said, c["words_per_page"], min_s=c["min_page_s"], total=total,
                     fits=lambda p: fit.over([up(esc(w["text"])) for w in p], roomy, maxw, c["max_lines"]))
    zones = []
    for pi, page in enumerate(pages):
        texts = [up(esc(w["text"])) for w in page]
        lines, px = fit.fit(texts, base, maxw, c["max_lines"], floor)
        ys, box = place(lines, px, c["center_y_pct"])
        zones.append(box)
        start = page[0]["start"] + offset
        nxt = pages[pi + 1][0]["start"] + offset if pi + 1 < len(pages) else total
        end = min(nxt, page[-1]["end"] + offset + .35, total)
        start = max(0, start)
        if end <= start:
            continue
        layout.append({"kind": "caption", "start": round(start, 3), "end": round(end, 3),
                       "text": " ".join(texts), "plain": " ".join(w["text"] for w in page), "size_px": px, "bbox": box})
        if c["box_color"]:
            bw, bh, r = box[2] - box[0], box[3] - box[1], .28 * px
            d = (f"m {r:.0f} 0 l {bw - r:.0f} 0 b {bw:.0f} 0 {bw:.0f} 0 {bw:.0f} {r:.0f} l {bw:.0f} {bh - r:.0f} "
                 f"b {bw:.0f} {bh:.0f} {bw:.0f} {bh:.0f} {bw - r:.0f} {bh:.0f} l {r:.0f} {bh:.0f} "
                 f"b 0 {bh:.0f} 0 {bh:.0f} 0 {bh - r:.0f} l 0 {r:.0f} b 0 0 0 0 {r:.0f} 0")
            col = ass_color(c["box_color"])
            ev.append(f"Dialogue: 0,{ts(start)},{ts(end)},Cap,,0,0,0,,{{\\an7\\pos({box[0]:.0f},{box[1]:.0f})\\bord0"
                      f"\\1c{col}&\\1a&H{int(255 * (1 - c['box_opacity'])):02X}&\\p1}}{d}")
        for wi in range(len(page)):
            a = max(0, page[wi]["start"] + offset) if wi else start
            b = page[wi + 1]["start"] + offset if wi + 1 < len(page) else end
            if ts(a) == ts(b) or b <= a:
                continue
            idx = 0
            for li, line in enumerate(lines):
                parts = []
                for word in line:
                    col = (c["highlight_color"] if idx == wi else
                           c["upcoming_color"] if idx > wi and c["upcoming_color"] else c["color"])
                    parts.append(f"{{\\1c{ass_color(col)}&}}{word}")
                    idx += 1
                pop = "\\fscx92\\fscy92\\t(0,90,\\fscx100\\fscy100)" if wi == 0 else ""
                ev.append(f"Dialogue: 2,{ts(a)},{ts(b)},Cap,,0,0,0,,{{\\an5\\pos({cx:.0f},{ys[li]:.0f})"
                          f"\\fs{px * k:.1f}{pop}}}{' '.join(parts)}")

    hook, hook_end = style.get("hook") or {}, 0
    if hook.get("text"):
        hook_end = min(float(hook["seconds"]), total)
        zone = [z for z, p in zip(zones, pages) if p[0]["start"] + offset < hook_end]
        busy = [(min(z[1] for z in zone), max(z[3] for z in zone))] if zone else []
        others = [(a * H / 100, b * H / 100) for a, b in style.get("avoid_bands", [])]
        words = esc(str(hook["text"])).upper().split()
        # First without covering anything, then smaller, then only without covering the captions.
        found = None
        for avoid in (busy + others, busy):
            for scale in (1, .85, .7):
                lines, px = fit.fit(words, int(hook["size_pct"] * scale * H / 100), maxw, 3)
                for center in (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60):
                    ys, box = place(lines, px, center)
                    if all(box[3] <= a or box[1] >= b for a, b in avoid):
                        found = found or (lines, px, ys, box)
                if found:
                    break
            if found:
                break
        if found:
            lines, px, ys, box = found
            layout.append({"kind": "hook", "start": 0.0, "end": round(hook_end, 3), "text": " ".join(words), "size_px": px, "bbox": box})
            for li, line in enumerate(lines):   # no fade in: the hook must be on the very first frame
                col = e["color"] if li == len(lines) - 1 else c["color"]
                ev.append(f"Dialogue: 4,{ts(0)},{ts(hook_end)},Emp,,0,0,0,,{{\\an5\\pos({cx:.0f},{ys[li]:.0f})\\fs{px * k:.1f}"
                          f"\\1c{ass_color(col)}&\\fad(0,120)}}{' '.join(line)}")
        else:
            hook_end = 0

    # Emphasis goes to its own zone and moves when that zone would touch the captions.
    zt, zb = (min(z[1] for z in zones), max(z[3] for z in zones)) if zones else (H, H)
    avoid = [(zt, zb)] + [(a * H / 100, b * H / 100) for a, b in style.get("avoid_bands", [])]
    ebase = int(e["size_pct"] * H / 100)
    for m in plan["emphasis"] if e["enabled"] else []:
        found = None
        for scale in (1, .85, .72):             # a smaller word beats a word that silently disappears
            lines, px = fit.fit([esc(m["text"])], int(ebase * scale), maxw / 1.06, 1)
            for center in (e["center_y_pct"], 22, 20, 18, 16, 28, 34, 40, 46, 52, 58, 61):
                ys, box = place(lines, px, center)
                if all(box[3] <= a or box[1] >= b for a, b in avoid):
                    found = True
                    break
            if found:
                break
        if not found:
            continue
        a, b = max(0, m["start"] + offset), min(total, m["end"] + offset)
        if a < hook_end:
            continue
        if b - a < .7:                          # the last word of the video comes in a little early, or nobody would see it
            a = max(min(a, b - .7), hook_end, layout[-1]["end"] if layout and layout[-1]["kind"] == "emphasis" else 0)
        if b - a < .2:
            continue
        layout.append({"kind": "emphasis", "start": round(a, 3), "end": round(b, 3), "text": m["text"],
                       "size_px": px, "bbox": box})
        ev.append(f"Dialogue: 3,{ts(a)},{ts(b)},Emp,,0,0,0,,{{\\an5\\pos({cx:.0f},{ys[0]:.0f})\\fs{px * k:.1f}"
                  f"\\fscx60\\fscy60\\t(0,110,\\fscx106\\fscy106)\\t(110,190,\\fscx100\\fscy100)\\fad(60,100)}}"
                  f"{lines[0][0]}")
    fam = style["font"]["family"]
    fmt = ("Style: {},{},{:.1f},{},&H00FFFFFF,{},&H00000000,0,0,0,0,100,100,0,0,1,{:.1f},{:.1f},5,0,0,0,1")
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{fmt.format('Cap', fam, base * k, ass_color(c['color']), ass_color(c['outline_color']), 0 if c['box_color'] else ol, sh)}
{fmt.format('Emp', fam, ebase * k, ass_color(e['color']), ass_color(e['outline_color']), ol * 1.3, sh)}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    Path(ass_out).write_text(head + "\n".join(ev) + "\n", "utf8")
    write_json(layout_out, {"width": W, "height": H, "offset_s": offset,
                            "safe_px": [round(v, 1) for v in (x0, y0, x1, y1)], "events": layout})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan")
    ap.add_argument("--style", default="escuro")
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--offset", type=float, default=0.0, help="shift captions in seconds")
    ap.add_argument("-o", "--out", required=True, help=".ass path, the layout goes beside it")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    build(read_json(a.plan), load_style(a.style), w, h, a.out, str(Path(a.out).with_suffix(".layout.json")), a.offset)
    print(a.out)
