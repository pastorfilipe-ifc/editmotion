#!/usr/bin/env python3
"""Palco-papel: the paper stage family (approved by the user on 2026-12-29, test 20).

A light paper stage takes the top 44% of the frame while the story is told. On it, boards stay and grow on the exact
spoken word: a line that completes itself, an object that gains a part, a list that grows, a route that draws itself,
numbered steps at the payoff. One deep blue for every drawing, dark ink on light paper, the caption on the seam, the
camera tighter on the speaker below and full screen at the climax with the central phrase on top.

This module plans the boards (what, and on which word each part lands) and lays them out large on the paper.
kinetic.py draws them frame by frame; motion.py decides the rest of the video as it does for every family.
The agent who read the speech can command the boards with --boards; without it, a suggestion is made from the
concrete words, the lists and the steps of the speech. A weak suggestion never blocks the render and never makes a
small empty board: when in doubt, fewer boards and larger.
"""
import re

import icons
import kinetic
import meaning
from common import norm

STAGE_PCT = 44.0            # the paper stage, % of the height, as approved in test 20
SEAM_PCT = 44.5             # caption centre on the seam
TOP_PCT = 15.0              # board content starts below the safe top (14%), so nothing drawn is hidden by the app
BOTTOM_PCT = 39.5           # and ends above the caption pill on the seam
VERBS = {"pegar", "botar", "colocar", "levar", "tirar", "abrir", "fechar", "entrar", "sair", "subir", "descer",
         "olhar", "ouvir", "falar", "orar", "crer", "confiar", "entregar", "receber", "voltar", "seguir", "parar"}


def is_palco(style):
    return (style.get("recipe") or {}).get("familia") == "palco-papel"


def sentence_start(words, first):
    """Start of the sentence that contains word `first`: where the climax begins, not only its last phrase."""
    i = first
    while i > 0 and words[i - 1]["text"][-1] not in ".?!…" and words[first]["start"] - words[i - 1]["start"] < 9:
        i -= 1
    return words[i]["start"] if words else 0.0


def _find(words, phrase, after=0.0, occurrence=1):
    """Index of a spoken phrase (first match at or after `after`, or the nth in the whole speech)."""
    p = [norm(x) for x in str(phrase).split() if norm(x)]
    if not p:
        return None
    n = [norm(w["text"]) for w in words]
    hits = [i for i in range(len(n) - len(p) + 1) if n[i:i + len(p)] == p]
    if occurrence > 1:
        return hits[occurrence - 1] if len(hits) >= occurrence else None
    return next((i for i in hits if words[i]["start"] >= after - .01), hits[0] if hits else None)


def _item(words, text, trigger=None, after=0.0):
    """One board item that lands on its trigger word. None when the trigger is not in the speech."""
    text = re.sub(r"^\d+(?:[.)]\s*|\s+)", "", str(text)).strip(" ,.;:")
    if not text:
        return None
    trig, occ = trigger or text, 1
    m = re.search(r"#(\d+)$", str(trig))
    if m:
        trig, occ = str(trig)[:m.start()], int(m.group(1))
    i = _find(words, trig, after, occ)
    if i is None:                                   # the last content word of the item is usually the one that lands
        for w in reversed([x for x in text.split() if norm(x) not in meaning.GENERIC]):
            i = _find(words, w, after)
            if i is not None:
                trig = w
                break
    if i is None:
        return None
    return {"text": text, "word": str(trig).strip(), "at": round(words[i]["start"], 3), "icon": icons.match(text) or icons.match(trig) or ("crianca" if norm(text) in ("ape", "pe", "andando") else "casa" if "predio" in norm(text) else None)}


def _kind(title, items):
    t = norm(title)
    if items and all(re.match(r"^\d", x.get("raw", "")) for x in items):
        return "passos"
    if any(x.get("icon") == "curva" for x in items) or t in ("rota", "caminho") or "esquina" in t:
        return "rota"
    if len(items) >= 3 and items[0].get("icon") and all(x.get("icon") for x in items):
        return "linha"
    return "lista" if len(items) > 1 else "objeto"


def parse(wanted, words):
    """--boards 'carro > a pé > escola; a mochila: mochila, rodinha@rodinha, nas costas@costas; passos: 1 pegar@pegar, 2 botar@botar'.

    Boards are separated by ';'. '>' makes a line that completes itself. 'title: a, b, c' makes a list (or numbered
    steps when the items start with a number). '@word' is the spoken word each part lands on; without it, the item
    itself is searched in the speech, in order. 'word#2' is the second time the word is said and 'item=icon' chooses the drawing."""
    boards, missing, after = [], [], 0.0
    for chunk in (x.strip() for x in str(wanted).split(";") if x.strip()):
        if ">" in chunk:
            title, raw = "", [x.strip() for x in chunk.split(">") if x.strip()]
        elif ":" in chunk:
            title, rest = (x.strip() for x in chunk.split(":", 1))
            raw = [x.strip() for x in rest.split(",") if x.strip()]
        else:
            title, raw = "", [chunk]
        items = []
        for r in raw:
            text, _, trig = r.partition("@")
            text, _, icon = text.partition("=")          # 'tá pesado=peso@pesado' chooses the drawing
            it = _item(words, text, trig.strip() or None, after)
            if it is not None and icon.strip():
                it["icon"] = icon.strip()
            if it is None:
                missing.append(r)
                continue
            it["raw"] = r
            items.append(it)
            after = it["at"]
        if not items:
            missing.append(chunk)
            continue
        title = title or items[0]["text"]
        boards.append({"title": title, "kind": "linha" if ">" in chunk else _kind(title, items), "items": items,
                       "icon": next((x["icon"] for x in items if x.get("icon")), icons.match(title))})
    return boards, missing


def _sentences(words):
    groups, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if w["text"][-1] in ".?!…" or i + 1 == len(words):
            groups.append(cur)
            cur = []
    return groups


def _steps(words, climax):
    """A sentence that lists actions ('pegar a mochila, botar nas costas e pegar ela no colo') becomes numbered steps."""
    best = None
    for g in _sentences(words):
        if words[g[0]]["start"] >= climax:
            continue
        text = " ".join(words[i]["text"] for i in g)
        parts = [p.strip(" ,.;:") for p in re.split(r",| e (?=[a-zà-ÿ]+(?:ar|er|ir)\b)", text) if p.strip(" ,.;:")]
        items, after = [], words[g[0]]["start"]
        for p in parts:
            head = next((w for w in p.split() if norm(w) in VERBS or re.search(r"(ar|er|ir)$", norm(w))), None)
            if not head:
                continue
            short = " ".join(p.split()[p.split().index(head):][:4]).strip(" ,.;:")
            it = _item(words, short, head, after)
            if it and (not items or it["at"] > items[-1]["at"]):
                it["raw"] = f"{len(items) + 1} {short}"
                items.append(it)
                after = it["at"]
        if len(items) >= 3:
            best = {"title": "o que ele faz", "kind": "passos", "items": items[:4], "icon": None}
    return best


def suggest(words, hook_end, climax, emphasis=()):
    """Boards from the concrete words of the speech: icon words in order, grouped when they tell a path, plus steps."""
    hits, seen = [], set()
    for i, w in enumerate(words):
        icon = icons.match(w["text"])
        if icon and icon not in seen and icon not in ("peso", "coracao", "chama", "estrela", "lampada") and w["start"] < climax - .8:
            seen.add(icon)
            hits.append((i, w, icon))
    boards, used = [], set()
    # A path: three concrete things in a row, close in time, become one line that completes itself.
    for k in range(len(hits) - 2):
        trio = hits[k:k + 3]
        if trio[-1][1]["start"] - trio[0][1]["start"] <= 16 and not any(x[0] in used for x in trio):
            items = []
            for _, w, icon in trio:
                it = _item(words, re.sub(r"\W+$", "", w["text"]), w["text"])
                it.update(icon=icon, raw=w["text"])
                items.append(it)
                used.add(_find(words, w["text"]))
            boards.append({"title": "o caminho", "kind": "linha", "items": items, "icon": trio[0][2]})
            break
    for i, w, icon in hits:
        if i in used:
            continue
        sent = next((g for g in _sentences(words) if i in g), [i])
        extra = []
        for j in sent:
            if j > i and len(extra) < 2 and norm(words[j]["text"]) not in meaning.GENERIC and len(norm(words[j]["text"])) >= 5 \
                    and not icons.match(words[j]["text"]):
                it = _item(words, re.sub(r"\W+$", "", words[j]["text"]), words[j]["text"], w["start"])
                if it:
                    it["raw"] = words[j]["text"]
                    extra.append(it)
        first = _item(words, re.sub(r"\W+$", "", w["text"]), w["text"])
        first.update(icon=icon, raw=w["text"])
        items = [first, *extra]
        boards.append({"title": first["text"], "kind": "lista" if len(items) > 1 else "objeto", "items": items, "icon": icon})
    steps = _steps(words, climax)
    if steps:
        boards = [b for b in boards if b["items"][0]["at"] < steps["items"][0]["at"] - 1] + [steps]
    if not boards:                                  # no concrete word: the animated words themselves, large and few
        for text in list(emphasis)[:4]:
            it = _item(words, text)
            if it and it["at"] < climax - .8:
                it["raw"] = text
                boards.append({"title": text, "kind": "objeto", "items": [it], "icon": it.get("icon") or "estrela"})
    return boards


def plan(words, wanted, hook_end, climax, total, emphasis=()):
    """Boards with start/end. The hook owns the first seconds; the climax owns the end. Fewer and larger wins."""
    if wanted == "off":
        return [], []
    boards, missing = parse(wanted, words) if wanted and wanted != "auto" else (suggest(words, hook_end, climax, emphasis), [])
    boards = [b for b in boards if b["items"] and b["items"][0]["at"] < climax - .6]
    boards.sort(key=lambda b: b["items"][0]["at"])
    out = []
    for b in boards:                                # two boards on top of each other become one, with the later parts
        if out and b["items"][0]["at"] - out[-1]["items"][0]["at"] < 2.0 and len(out[-1]["items"]) + len(b["items"]) <= 5:
            out[-1]["items"] += [x for x in b["items"] if x["at"] > out[-1]["items"][-1]["at"]]
            out[-1]["kind"] = _kind(out[-1]["title"], out[-1]["items"]) if out[-1]["kind"] not in ("passos", "linha") else out[-1]["kind"]
        else:
            out.append(b)
    boards = out[:5]
    for i, b in enumerate(boards):
        start = max(hook_end, b["items"][0]["at"] - 1.2)   # the board opens a little before its first part lands
        if i and start < boards[i - 1]["end"] + .1:
            start = boards[i - 1]["end"] + .1
        end = boards[i + 1]["items"][0]["at"] - .08 if i + 1 < len(boards) else climax
        b.update(start=round(start, 3), end=round(max(start + .8, min(end, climax)), 3))
        for it in b["items"]:                       # a part spoken before its board opens is already there, growing no more
            it["at"] = round(min(max(it["at"], start), b["end"] - .2), 3)
    return [b for b in boards if b["end"] - b["start"] >= .8], missing


# ---------------------------------------------------------------- layout on the paper

def _fit(T, text, px, wide):
    while px > 18 and T.width(text, px) > wide:
        px -= 2
    return px


def _wrap(T, text, px, wide, most=2):
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if cur and T.width(f"{cur} {w}", px) > wide:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines[:most] if len(lines) <= most else None


def layout(board, W, H, display, base):
    """Where every part of a board stands on the paper, large. Returns (elements, box, smallest text px).

    Elements: text (x, y centre, px, role, at, align), icon (cx, cy, size, at), line/route (points, at, until)."""
    Td, Tb = kinetic.Type(display), kinetic.Type(base)
    x0, x1, y0, y1 = .075 * W, .925 * W, TOP_PCT * H / 100, BOTTOM_PCT * H / 100
    cx, room, els = W / 2, x1 - x0, []
    title = str(board["title"]).strip()
    items = board["items"][:5]
    kind = board["kind"]
    tpx = _fit(Td, title.upper(), int(.068 * W), room)
    lines = _wrap(Td, title.upper(), tpx, room) or [title.upper()]
    ty = y0 + .5 * tpx
    for ln in lines:
        els.append({"kind": "text", "text": ln, "x": cx, "y": ty, "px": tpx, "role": "ink", "at": board["start"], "align": "center", "font": "display"})
        ty += 1.08 * tpx
    top = ty + .012 * H
    # A blue rule under the title that grows with the board: the paper is never still, and the eye knows where it is.
    els.append({"kind": "rule", "x0": x0, "x1": x1, "y": top - .008 * H, "at": board["start"], "until": board["end"]})
    tall = y1 - top
    if kind == "linha":
        n = len(items)
        size = min(.27 * W, room / n * .86, tall * .66)
        cy = top + tall * .42
        pts = [(x0 + room * (i + .5) / n, cy) for i in range(n)]
        els.append({"kind": "line", "points": [[round(x, 1), round(y, 1)] for x, y in pts],
                    "at": items[0]["at"], "until": items[-1]["at"] + .35})
        for (x, y), it in zip(pts, items):
            if it.get("icon"):
                els.append({"kind": "icon", "icon": it["icon"], "x": x, "y": y, "size": size, "at": it["at"]})
            px = _fit(Tb, it["text"], int(.062 * W), room / n * .96)
            els.append({"kind": "text", "text": it["text"], "x": x, "y": y + size * .62 + .5 * px, "px": px,
                        "role": "ink", "at": it["at"], "align": "center", "word": it["word"], "font": "base"})
    elif kind == "passos":
        n = len(items)
        row = tall / n
        px0 = int(min(.070 * W, row * .66))
        for i, it in enumerate(items):
            y = top + row * (i + .5)
            text = re.sub(r"^\d+[.)]\s*", "", it["text"])
            px = _fit(Tb, text, px0, room - .17 * W)
            els.append({"kind": "step", "n": i + 1, "x": x0 + .055 * W, "y": y, "size": min(.11 * W, row * .8), "at": it["at"]})
            els.append({"kind": "text", "text": text, "x": x0 + .14 * W, "y": y, "px": px, "role": "ink",
                        "at": it["at"], "align": "left", "word": it["word"], "font": "base"})
    elif kind == "rota":
        it = items[0]
        pts = [[x0 + .04 * W, y1 - .03 * H], [x0 + .34 * W, y1 - .03 * H], [x0 + .34 * W, top + .10 * H],
               [x1 - .16 * W, top + .10 * H]]
        els.append({"kind": "route", "points": [[round(x, 1), round(y, 1)] for x, y in pts],
                    "at": it["at"], "until": it["at"] + 1.1})
        els.append({"kind": "icon", "icon": it.get("icon") or board.get("icon") or "curva",
                    "x": x1 - .11 * W, "y": top + .10 * H, "size": min(.20 * W, tall * .55), "at": it["at"] + .55})
        for j, extra in enumerate(items[1:]):
            px = _fit(Tb, extra["text"], int(.056 * W), room * .8)
            els.append({"kind": "text", "text": extra["text"], "x": cx, "y": y1 - .105 * H - j * 1.15 * px, "px": px,
                        "role": "ink", "at": extra["at"], "align": "center", "word": extra["word"], "font": "base"})
    else:                                           # lista / objeto: the drawing large on the left, the parts growing on the right
        icon = board.get("icon") or next((x["icon"] for x in items if x.get("icon")), "estrela")
        size = min(.34 * W, tall * .92)
        els.append({"kind": "icon", "icon": icon, "x": x0 + size / 2, "y": top + tall / 2, "size": size,
                    "at": items[0]["at"]})
        rest = items if kind == "lista" else items[1:]
        if not rest:                                # one object only: its name large beside the drawing
            px = _fit(Td, items[0]["text"].upper(), int(.085 * W), room - size - .04 * W)
            els.append({"kind": "text", "text": items[0]["text"].upper(), "x": x0 + size + .03 * W, "y": top + tall / 2,
                        "px": px, "role": "block", "at": items[0]["at"], "align": "left", "word": items[0]["word"], "font": "display"})
        else:
            row = tall / len(rest)
            px0 = int(min(.066 * W, row * .64))
            for i, it in enumerate(rest):
                y = top + row * (i + .5)
                px = _fit(Tb, it["text"], px0, room - size - .10 * W)
                els.append({"kind": "dot", "x": x0 + size + .035 * W, "y": y, "size": .022 * W, "at": it["at"]})
                els.append({"kind": "text", "text": it["text"], "x": x0 + size + .075 * W, "y": y, "px": px,
                            "role": "ink", "at": it["at"], "align": "left", "word": it["word"], "font": "base"})
    texts = [e["px"] for e in els if e["kind"] == "text"]
    return els, [round(v, 1) for v in (x0, y0, x1, y1)], min(texts or [0])


def hook_layout(text, W, H, display, icon=None):
    """The hook on the paper, already on the first frame: big title, and the drawing of the story under it."""
    T = kinetic.Type(display)
    x0, x1, y0, y1 = .075 * W, .925 * W, TOP_PCT * H / 100, BOTTOM_PCT * H / 100
    words, px, lines = str(text).upper().split(), int(.13 * W), None
    while px >= .055 * W:
        lines = _wrap(T, " ".join(words), px, x1 - x0, 3)
        if lines and len(lines) * 1.08 * px <= (y1 - y0) * (.62 if icon else .92):
            break
        px = int(px * .94)
        lines = None
    lines = lines or _wrap(T, " ".join(words), px, x1 - x0, 4) or [" ".join(words)]
    els, ty = [], y0 + .52 * px
    for ln in lines:
        els.append({"kind": "text", "text": ln, "x": W / 2, "y": ty, "px": px, "role": "ink", "at": 0.0, "align": "center", "font": "display"})
        ty += 1.08 * px
    if icon:
        size = min(.20 * W, y1 - ty - .01 * H)
        if size > .08 * W:
            els.append({"kind": "icon", "icon": icon, "x": W / 2, "y": ty + size / 2, "size": size, "at": 0.0})
    return els, [round(v, 1) for v in (x0, y0, x1, y1)], px


def climax_layout(text, W, H, display):
    """The central phrase in a dark pill at the top, over the full camera, never over the face below it."""
    T = kinetic.Type(display)
    x0, x1, y0 = .07 * W, .93 * W, TOP_PCT * H / 100
    px, lines = int(.072 * W), None
    while px >= .05 * W:
        lines = _wrap(T, str(text).upper(), px, (x1 - x0) * .88, 3)
        if lines:
            break
        px = int(px * .94)
    lines = lines or [str(text).upper()]
    h = len(lines) * 1.12 * px + .55 * px
    els = [{"kind": "pill", "box": [round(v, 1) for v in (x0, y0, x1, y0 + h)]}]
    ty = y0 + .28 * px + .5 * px
    for ln in lines:
        els.append({"kind": "text", "text": ln, "x": W / 2, "y": ty, "px": px, "role": "paper", "at": 0.0, "align": "center", "font": "display"})
        ty += 1.12 * px
    return els, [round(v, 1) for v in (x0, y0, x1, y0 + h)], px
