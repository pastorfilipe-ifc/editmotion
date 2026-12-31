"""Spelling of the transcript: Portuguese word list, church glossary, corrections and the words a person must check."""
import difflib
import functools
import gzip
import math
import re

from common import SKILL, norm, read_json

DATA = SKILL / "data"
KNOWN, COMMON = 100, 500        # occurrences in the word list that make a word known, and clearly common
SENTENCE = re.compile(r"[.?!…][\"'”’)]*$")
MUSIC = {"cantar", "cantou", "canta", "musica", "portugal", "portugues", "portuguesa", "guitarra", "lisboa", "cantora", "fadista"}
PLURAL = {"minhas", "meus", "suas", "seus", "nossas", "nossos", "tuas", "teus"}


@functools.lru_cache(1)
def lexicon():
    """(occurrences by exact word, best written form by word without accents)."""
    count, best = {}, {}
    p = DATA / "palavras-pt.txt.gz"
    if p.is_file():
        with gzip.open(p, "rt", encoding="utf8") as f:
            for line in f:
                w, _, n = line.rstrip("\n").partition(" ")
                count[w] = int(n)
                best.setdefault(norm(w), w)     # the list goes from the most to the least used
    return count, best


def freq(t):
    """How common a word is, whatever its accents."""
    count, best = lexicon()
    w = best.get(norm(t))
    return max(count.get(bare(t).lower(), 0), count.get(w, 0) if w else 0)


def bare(t):
    return re.sub(r"^\W+|\W+$", "", t)


@functools.lru_cache(1)
def church():
    p = DATA / "glossario-igreja.json"
    return read_json(p) if p.is_file() else {"glossary": [], "known_names": []}


def full_glossary(*more):
    """The church glossary, then rules and the names of this run, without repetition."""
    out, seen = [], set()
    for t in [*church()["glossary"], *(x.strip() for m in more for x in (m.split(",") if isinstance(m, str) else m or []))]:
        if t and norm(t) not in seen:
            seen.add(norm(t))
            out.append(t)
    return out


# ---------------------------------------------------------------- editing a list of timed words

def splice(words, edits):
    """Replace stretches of words. edits: (first, end, [new words], source). Returns words, old-to-new index map and a log."""
    out, where, log, i = [], {}, [], 0
    for a, b, new, source in sorted(edits, key=lambda e: e[0]):
        if a < i or not new:                    # two corrections for the same words: the first one stays
            continue
        while i < a:
            where[i] = len(out)
            out.append(words[i])
            i += 1
        old = words[a:b]
        if old:
            t0, t1 = old[0]["start"], old[-1]["end"]
        else:                                   # added words take the gap, or half of the word before
            t0 = out[-1]["end"] if out else 0.0
            t1 = words[a]["start"] if a < len(words) else t0 + .3 * len(new)
            if t1 - t0 < .08 * len(new) and out:
                t0 = round((out[-1]["start"] + out[-1]["end"]) / 2, 3)
                out[-1] = {**out[-1], "end": t0}
        new = list(new)
        if old:
            tail = re.search(r"\W*$", old[-1]["text"]).group()
            if tail and not re.search(r"\W$", new[-1]):
                new[-1] += tail
            if bare(old[0]["text"])[:1].isupper() and (a == 0 or SENTENCE.search(words[a - 1]["text"])):
                new[0] = new[0][:1].upper() + new[0][1:]
        elif a < len(words) and (a == 0 or SENTENCE.search(words[a - 1]["text"])):     # a sentence gained a new first word
            new[0], follow = new[0][:1].upper() + new[0][1:], words[a]["text"]
            if norm(follow) not in {norm(x) for x in church()["known_names"]} and freq(follow) >= 50000:
                words = [*words[:a], {**words[a], "text": follow[:1].lower() + follow[1:]}, *words[a + 1:]]
        for k in range(a, b):
            where[k] = len(out) + min(k - a, len(new) - 1)
        size, done = sum(len(x) + 1 for x in new), 0
        for k, x in enumerate(new):
            if len(new) == len(old):
                s, e = old[k]["start"], old[k]["end"]
            else:
                s = t0 + (t1 - t0) * done / size
                done += len(x) + 1
                e = t0 + (t1 - t0) * done / size
            out.append({"text": x, "start": round(s, 3), "end": round(e, 3), "prob": .99, "fixed": source})
        log.append({"heard": " ".join(w["text"] for w in old), "written": " ".join(new), "start": round(t0, 2), "source": source})
        i = b
    while i < len(words):
        where[i] = len(out)
        out.append(words[i])
        i += 1
    return out, where, log


def remap(decisions, where):
    """Decisions point at words by index, so a correction that changes the number of words must move them."""
    for d in decisions:
        d["first_word"], d["last_word"] = where[d["first_word"]], where[d["last_word"]]


def habits(words):
    """Mistakes that Whisper makes often in these videos and that grammar or context settles."""
    n, out = [norm(w["text"]) for w in words], []
    for i, w in enumerate(words):
        t, prev, nxt = bare(w["text"]), n[i - 1] if i else "", n[i + 1] if i + 1 < len(n) else ""
        if t == "Manda" and i and not SENTENCE.search(words[i - 1]["text"]):    # a capital in the middle of a sentence is a name
            out.append((i, i + 1, ["Amanda"], "glossário"))
        elif n[i] in ("fado", "fados") and not MUSIC & set(n[max(0, i - 10):i + 11]):
            out.append((i, i + 1, ["fardo" + n[i][4:]], "glossário"))
        elif n[i] == "a" and nxt == "lia" and prev.endswith("r") and i + 2 < len(n) and w["text"][-1].isalpha():
            out.append((i, i + 2, ["ali", "a"], "gramática"))
        elif n[i] in ("na", "no", "da", "do", "pela", "pelo") and nxt in PLURAL and w["text"][-1].isalpha():
            out.append((i, i + 1, [t + "s"], "gramática"))
    return out


def asked(words, fixes, done=()):
    """Corrections typed as 'heard=right'. Every occurrence changes, whatever the capitals and punctuation.

    done is the log of an earlier run: a resumed job asks again for what is already corrected.
    """
    n, out = [norm(w["text"]) for w in words], []
    for f in fixes:
        a, eq, b = f.partition("=")
        a, b = [norm(x) for x in a.split() if norm(x)], b.split()
        if not eq or not a or not b:
            raise SystemExit(f"Write a correction as 'heard=right': {f}")
        hits = [i for i in range(len(n) - len(a) + 1) if n[i:i + len(a)] == a]
        if not hits and any([norm(y) for y in x["heard"].split() if norm(y)] == a for x in done):
            continue
        if not hits:
            raise SystemExit(f"Not in the transcript: {f.partition('=')[0]}")
        out += [(i, i + len(a), b, "pedido") for i in hits]
    return out


# ---------------------------------------------------------------- the captions already burned in the picture

def split_glued(t):
    """OCR often drops spaces: 'PEGOUA' is 'pegou a' and 'JÁCOMEÇAA' is 'já começa a'. A known word is never split."""
    w = bare(t)
    if len(w) < 4 or freq(w) >= KNOWN or not w.isalpha():
        return [t]
    low, count = w.lower(), lexicon()[0]

    def value(x):                               # accents that were read count, so 'daía' is 'daí a' and not 'da ía'
        n = count.get(x, 0) if x != norm(x) else freq(x)
        return math.log(n / 3e8) if n >= COMMON and (len(x) > 1 or x in "aeoéà") else None
    best = {0: (0.0, [])}
    for j in range(1, len(low) + 1):
        for i in range(max(0, j - 16), j):
            v = value(low[i:j]) if i in best else None
            if v is not None and (j not in best or best[i][0] + v > best[j][0]):
                best[j] = (best[i][0] + v, best[i][1] + [w[i:j]])
    got = best.get(len(low))
    return got[1] if got and len(got[1]) <= 4 and got[0] > math.log(.5 / 3e8) else [t]


def written(t, names):
    """An OCR word in normal writing: names as in the glossary, accents from the word list."""
    count, best = lexicon()
    if norm(t) in names:
        return names[norm(t)]
    low = bare(t).lower()
    return low if low != norm(low) and low in count else best.get(norm(t), low)


def from_burned(words, read, glossary):
    """Compare the transcript with the captions read in the picture, which somebody already revised."""
    names = {norm(x): x for x in [*glossary, *church()["known_names"]]}
    a, b = [norm(w["text"]) for w in words], [norm(r["text"]) for r in read]
    ops, out = difflib.SequenceMatcher(None, a, b, False).get_opcodes(), []
    for k, (op, i0, i1, j0, j1) in enumerate(ops):
        new = read[j0:j1]
        if op not in ("replace", "insert") or not 0 < len(new) <= 4 or i1 - i0 > 4:
            continue
        if any(r["score"] < .85 or (freq(r["text"]) < KNOWN and norm(r["text"]) not in names) for r in new):
            continue
        if op == "insert":                      # only between words that both sides agree on
            if not (0 < k < len(ops) - 1 and len(new) <= 3):
                continue
            t = words[i0 - 1]["end"]
            ok = True
        else:
            t = (words[i0]["start"] + words[i1 - 1]["end"]) / 2
            alike = difflib.SequenceMatcher(None, "".join(a[i0:i1]), "".join(b[j0:j1]), False).ratio()
            same = "".join(a[i0:i1]) == "".join(b[j0:j1])
            ok = alike >= .5 or min(w.get("prob", 1) for w in words[i0:i1]) < .6
            if same:                            # only the spaces differ, and the OCR is the one that loses spaces
                ok = any(norm(r["text"]) in names for r in new)
            elif len(new) < i1 - i0:            # the page may have been read by half
                ok = alike >= .7
        if ok and new[0]["start"] - 1 <= t <= new[-1]["end"] + 1:
            out.append((i0, i1, [written(r["text"], names) for r in new], "legenda original"))
    return out


# ---------------------------------------------------------------- what a person must look at

def doubts(words, glossary):
    """Words to check before publishing. 'name' marks an unknown word that looks like a name, which stops the render."""
    known = {norm(x) for g in glossary for x in g.split()} | {norm(x) for x in church()["known_names"]}
    out, seen = [], set()
    for i, w in enumerate(words):
        t, n, p = bare(w["text"]), norm(w["text"]), w.get("prob", 1)
        if not n or w.get("fixed") or n in known or n in seen or n.isdigit():
            continue
        rare = freq(t) < KNOWN
        middle = i > 0 and not SENTENCE.search(words[i - 1]["text"]) and words[i - 1]["text"][-1] not in ":\"“"
        name = t[:1].isupper() and (middle and (rare or p < .6 and freq(t) < 50000) or rare)
        if name or rare or (p < .45 and len(n) > 3):
            seen.add(n)
            why = ("parece nome próprio e não está no glossário" if name else "fora do dicionário" if rare else "ouvida com pouca certeza")
            out.append({"text": t, "start": w["start"], "prob": p, "why": why, "name": bool(name),
                        "around": " ".join(x["text"] for x in words[max(0, i - 3):i + 4])})
    return out
