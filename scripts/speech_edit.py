#!/usr/bin/env python3
"""Find hesitations, repeated words and retakes in the transcript. Doubtful ones are listed, never cut silently."""
import difflib
import re

from common import norm

# Sounds that carry no meaning. The pattern works on text without accents.
HESITATION = re.compile(r"^(e{2,}h*|a{2,}h*|o{3,}|u{2,}|h+u+m+|h?u+m{2,}|h+m+|m{2,}|a+h+n+|a+n+h+|e+h+|e+h+m+|u+h+|u+m+)$")
NOT_FILLER = {"um", "ee", "aa", "uu"}       # "um" is an article in Portuguese
SOFT = {"ne", "tipo", "sabe", "assim", "entao", "ai", "bom", "bem", "olha", "enfim"}
# Repeating these is a stumble. Repeating "muito" or "nunca" may be emphasis.
FUNCTION = set("""a o e as os de do da dos das em no na nos nas um uma que eu tu ele ela eles elas voce voces nos
se com por para pra pro meu minha seu sua quando como mas ou esse essa isso este esta entao porque foi era the i and to of""".split())
END = (".", "!", "?", "…")


def pause(words, i):
    """Silence between word i-1 and word i."""
    return words[i]["start"] - words[i - 1]["end"] if 0 < i < len(words) else 9.0


def isolated(words, i):
    """The word stands alone between commas or pauses, so removing it does not break a sentence."""
    left = i == 0 or words[i - 1]["text"][-1] in ",.?!…" or pause(words, i) > .15
    right = i + 1 == len(words) or words[i]["text"][-1] in ",.?!…" or pause(words, i + 1) > .15
    return left and right


def fillers(words, st, lang="pt"):
    keep, always = {norm(x) for x in st["never_cut"]}, {norm(x) for x in st["always_cut"]}
    out = []

    def add(i, j, kind, sure, why):
        out.append({"kind": kind, "first": i, "last": j, "sure": sure, "why": why})
    for i, w in enumerate(words):
        t = norm(w["text"])
        if not t or t in keep:
            continue
        long_e = t == "e" and w["end"] - w["start"] > .45 and (w["text"][-1] in ",.…" or pause(words, i + 1) > .25)
        if t in always:
            add(i, i, "filler", True, "regra aprendida: sempre cortar")
        elif (HESITATION.match(t) and (t not in NOT_FILLER or (lang == "en" and t == "um"))) or long_e:
            add(i, i, "filler", True, "hesitação sem significado")
        elif i + 1 < len(words) and norm(words[i + 1]["text"]) == t and w["text"][-1] not in ".?!…":
            sure = t in FUNCTION and pause(words, i + 1) < 1.5
            add(i, i, "repeat", sure, "palavra dobrada, fica a segunda" if sure else "repetição que pode ser ênfase")
        elif t == "entao" and any(norm(x["text"]) == t for x in words[max(0, i - 8):i]) and isolated(words, i):
            add(i, i, "filler", st["fillers"] == "all", "\"então\" repetido em poucas palavras")
        elif t in ("ne", "tipo", "sabe") and isolated(words, i):
            add(i, i, "filler", st["fillers"] == "all", "muleta de fala isolada")
        elif t in SOFT and st["fillers"] == "all" and isolated(words, i) and pause(words, i + 1) > .3:
            add(i, i, "filler", False, "possível muleta de fala")
    return out


def retakes(words, window_s=20, longest=30):
    """An attempt that starts again with the same words. The last attempt stays."""
    n = [norm(w["text"]) for w in words]
    out, i = [], 0
    while i < len(words) - 5:
        best = None
        for j in range(i + 3, min(len(words) - 2, i + longest + 1)):
            if words[j]["start"] - words[i]["start"] > window_s:
                break
            k = 0
            while i + k < j and j + k < len(n) and n[i + k] and n[i + k] == n[j + k]:
                k += 1
            if k < 3:
                continue
            first, second = n[i:j], n[j:j + j - i]
            alike = difflib.SequenceMatcher(None, first, second, False).ratio()
            tail = words[j - 1]["text"]         # "..." is how Whisper writes a sentence that was given up
            finished = tail.endswith(END) and not tail.endswith(("...", "…")) and words[j - 1].get("prob", 1) > .5
            # A finished sentence said again is often a deliberate repetition in a sermon.
            sure = not finished and k >= 3 and (alike >= .75 or (j - i - k <= 2 and k >= 4)) and pause(words, j) > .12
            if not sure and alike < .55 and k < 4:
                continue
            best = {"kind": "retake", "first": i, "last": j - 1, "sure": sure,
                    "why": (f"começa de novo com as mesmas {k} palavras" + (", tentativa abandonada" if sure else
                            ", mas a frase estava completa: pode ser ênfase" if finished else ", com continuação diferente")),
                    "kept": " ".join(w["text"] for w in words[j:j + max(k, min(j - i, 12))])}
            break
        if best:
            out.append(best)
            i = best["last"] + 1
        else:
            i += 1
    return out


def decide(words, style, lang="pt"):
    """Every candidate with an id, its text and an action: cut, or ask when a person should decide."""
    st, found = style["speech"], []
    if st["retakes"] != "off":
        found += retakes(words)
    if st["fillers"] != "off":
        inside = {i for f in found for i in range(f["first"], f["last"] + 1) if f["sure"]}
        found += [f for f in fillers(words, st, lang) if f["first"] not in inside]
    out, count = [], {}
    for f in sorted(found, key=lambda f: (f["first"], -f["last"])):
        letter = {"retake": "T", "filler": "F", "repeat": "D"}[f["kind"]]
        count[letter] = count.get(letter, 0) + 1
        seg = words[f["first"]:f["last"] + 1]
        out.append({"id": f"{letter}{count[letter]}", "kind": f["kind"], "action": "cut" if f["sure"] else "ask",
                    "first_word": f["first"], "last_word": f["last"], "start": seg[0]["start"], "end": seg[-1]["end"],
                    "text": " ".join(w["text"] for w in seg), "why": f["why"], **({"kept": f["kept"]} if "kept" in f else {})})
    return out


def apply_choices(decisions, accept="", reject=""):
    """accept and reject take ids separated by commas, or 'all' for every open question."""
    yes, no = ({x.strip().upper() for x in s.split(",") if x.strip()} for s in (accept, reject))
    known = {d["id"] for d in decisions}
    unknown = (yes | no) - known - {"ALL"}
    if unknown:
        raise SystemExit(f"Unknown decision: {', '.join(sorted(unknown))}. Known: {', '.join(sorted(known)) or 'none'}")
    for d in decisions:
        if d["id"] in no or ("ALL" in no and d["action"] == "ask"):
            d["action"] = "keep"
        elif d["id"] in yes or ("ALL" in yes and d["action"] == "ask"):
            d["action"] = "cut"
    return decisions


def dropped_words(decisions):
    label = {"retake": "retake", "filler": "filler", "repeat": "repeat"}
    return {i: label[d["kind"]] for d in decisions if d["action"] == "cut" and d["kind"] in label
            for i in range(d["first_word"], d["last_word"] + 1)}
