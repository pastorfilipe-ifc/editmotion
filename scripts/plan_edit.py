#!/usr/bin/env python3
"""Decide pause cuts, scenes, zooms and emphasis words from the real speech timestamps."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_env  # noqa: E402

setup_env.reexec()
import numpy as np  # noqa: E402
import meaning  # noqa: E402
from common import envelope_db, load_style, log, norm, probe, read_json, runs, write_json  # noqa: E402

HOP = 0.01
STOP = set("""a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela para pra pro com sem sob sobre
e ou mas que se como quando onde porque pois ate até então entao também tambem já ja não nao sim é era foi ser são sao
está esta estão isso isto esse essa esses essas este estes aquele aquela eu tu ele ela eles elas você voce vocês nós nos
me te lhe meu minha seu sua seus suas teu tua muito mais menos bem só so aqui ali lá la vai vou vão tem ter ao à às aos
cada tudo todo toda todos todas quem qual quais quanto quantos quantas depois antes agora ainda igual fazer pode
the a an of to in on at for with and or but that this these those is are was be it you i we they he she my your so
not just can will have has do does very""".split())


def levels(words, env, st):
    """Speech level, noise floor and the level under which sound counts as silence."""
    n = len(env)
    in_word = np.zeros(n, bool)
    for w in words:
        in_word[int(w["start"] / HOP): int(np.ceil(w["end"] / HOP))] = True
    speech = float(np.percentile(env[in_word], 85))
    floor = float(np.percentile(env, 4))
    reliable = speech - floor > 18
    thr = min(max(floor + 6, speech - 30) + st.get("silence_boost_db", 0), speech - 14)
    return speech, floor, reliable, thr, env < thr if reliable else ~in_word


def refine_words(words, env, st):
    """Move word edges to the real sound. After a pause Whisper often starts a word on the breath before it."""
    if not words or not len(env):
        return words
    speech, _, reliable, _, silent = levels(words, env, st)
    if not reliable:
        return words
    out = []
    for w in words:
        a, b = int(w["start"] / HOP), min(len(env), int(np.ceil(w["end"] / HOP)))
        for x, y in runs(silent[a:b]) if b > a else []:
            if y - x < 12:
                continue
            left, right = env[a:a + x], env[a + y:b]
            # Only a side much quieter than speech is given up, so a real syllable is never lost.
            if len(right) and right.max() > speech - 9 and (not len(left) or left.max() < speech - 10):
                w = {**w, "start": round((a + y) * HOP, 3)}
            elif len(left) and left.max() > speech - 9 and (not len(right) or right.max() < speech - 10):
                w = {**w, "end": round((a + x) * HOP, 3)}
                break
        out.append(w)
    return out


def audible_breaths(words, env, st, known=()):
    """Gaps between words that hold a breath loud enough to be noticed: (start, length) in seconds.

    known: words whose place is already sure. A soft consonant, as the S of 'Sobe', is part of the word and not a breath."""
    speech, _, reliable, _, silent = levels(words, env, st)
    for w in known:
        silent[int(w["start"] / HOP): int(np.ceil(w["end"] / HOP))] = True
    out = []
    for p, q in zip(words, words[1:]) if reliable else []:
        a, b = int(p["end"] / HOP) + 3, int(q["start"] / HOP) - 3
        if b - a > 25 and any(y - x >= 8 and speech + st["breath_threshold_db"] < env[a + x:a + y].max() < speech - 9
                              for x, y in runs(~silent[a:b])):
            out.append((round(a * HOP, 2), round((b - a) * HOP, 2)))
    return out


def speech_regions(words, env, st):
    """Protected speech intervals, the silence mask and the measured levels."""
    n = len(env)
    speech, floor, reliable, thr, silent = levels(words, env, st)
    prot = []
    for w in words:
        a, b = int(w["start"] / HOP), min(n, int(np.ceil(w["end"] / HOP)))
        loud = np.flatnonzero(~silent[a:b])
        # Whisper often stretches a word over the pause beside it. Only silent edges are trimmed.
        if not len(loud):
            prot.append([a, b])
            continue
        a, b = a + loud[0], a + loud[-1] + 1
        # No word holds 0.3 s of near silence. Such a stretch is a pause that the timestamp swallowed.
        for x, y in runs(env[a:b] < speech - 10) if reliable else []:
            sil = runs(silent[a + x:a + y])
            if y - x >= 30 and len(sil) and max(q - p for p, q in sil) >= 10:
                prot.append([a, a + x])
                prot.append([a + y, b])
                break
        else:
            prot.append([a, b])
    prot = [p for p in prot if p[1] > p[0]]
    if reliable:
        # Loud sound that Whisper did not transcribe may be speech, so it is protected too.
        extra = []
        edges = [0] + [x for p in prot for x in p] + [n]
        for a, b in zip(edges[::2], edges[1::2]):
            for x, y in runs(~silent[a:b]) if b > a else []:
                if y - x >= 20 and env[a + x:a + y].max() > speech - 9:
                    extra.append([a + x, a + y])
        prot = sorted(prot + extra)
    return prot, silent, dict(speech_db=round(speech, 1), floor_db=round(floor, 1),
                              silence_threshold_db=round(thr, 1), silence_reliable=reliable)


def plan_cuts(words, env, st):
    """Removed intervals in source seconds. They never overlap a protected speech interval."""
    prot, silent, info = speech_regions(words, env, st)
    before, after = st["margin_before_ms"] / 1000, st["margin_after_ms"] / 1000
    maxp = st["max_pause_ms"] / 1000
    if not info["silence_reliable"]:
        before, after, maxp = before + .06, after + .06, maxp + .2
    keep = max(st["keep_pause_ms"] / 1000, before + after)
    breath_db = info["speech_db"] + st["breath_threshold_db"]
    out, dur, end = [], len(env) * HOP, 0
    for i in range(len(prot) + 1):
        a = end * HOP
        b = prot[i][0] * HOP if i < len(prot) else dur
        lead, tail = i == 0, i == len(prot)
        gap, seg = b - a, slice(end, int(round(b / HOP)))
        if not tail:
            end = max(end, prot[i][1])
        if gap <= 0:
            continue
        breath = info["silence_reliable"] and any(
            y - x >= 8 and env[seg][x:y].max() > breath_db for x, y in runs(~silent[seg]))
        if not (lead or tail or gap > maxp or (breath and gap > keep + .12)):
            continue
        lo = 0 if lead else a + (after + .1 if tail else keep - before)
        hi = dur if tail else b - before
        if hi - lo >= (0.04 if lead or tail else st.get('min_saving_ms', 120) / 1000):
            out.append({"start": round(lo, 3), "end": round(hi, 3),
                        "why": "start" if lead else "end" if tail else "breath" if breath else "pause"})
    return out, info


def quiet_point(env, t, reach=.05):
    """The quietest instant near t, so that a cut between two joined words falls in the dip between them."""
    a, b = max(0, int((t - reach) / HOP)), min(len(env), int((t + reach) / HOP) + 1)
    return (a + int(env[a:b].argmin())) * HOP if b > a else t


def cut_words(words, dropped, env, st, dur):
    """Source intervals that remove the dropped words and leave a natural beat between the words that stay."""
    before, after = st["margin_before_ms"] / 1000, st["margin_after_ms"] / 1000
    out, i = [], 0
    while i < len(words):
        if i not in dropped:
            i += 1
            continue
        j = i
        while j + 1 < len(words) and j + 1 in dropped:
            j += 1
        lo = 0.0
        if i:
            gap = words[i]["start"] - words[i - 1]["end"]
            lo = words[i - 1]["end"] + after if gap > after else quiet_point(env, words[i]["start"])
        hi = dur
        if j + 1 < len(words):
            gap = words[j + 1]["start"] - words[j]["end"]
            hi = words[j + 1]["start"] - before if gap > before else quiet_point(env, words[j + 1]["start"])
        if hi > lo:
            out.append({"start": round(lo, 3), "end": round(hi, 3), "why": dropped[i]})
        i = j + 1
    return out


def merge_cuts(a, b):
    out = []
    for c in sorted(a + b, key=lambda c: c["start"]):
        if out and c["start"] <= out[-1]["end"] + .05:
            if c["end"] > out[-1]["end"]:
                out[-1]["end"] = c["end"]
            if c["why"] not in out[-1]["why"].split("+"):
                out[-1]["why"] += "+" + c["why"]
        else:
            out.append(dict(c))
    return out


def wanted_words(words, wanted):
    """Indexes of the chosen words. 'pesado' takes every time it is said, 'pesado@2' the second, and a phrase works too."""
    n, hits, missing = [norm(w["text"]) for w in words], {}, []
    for x in wanted:
        t, _, k = x.strip().partition("@")
        p = [norm(y) for y in t.split() if norm(y)]
        at = [i for i in range(len(n) - len(p) + 1) if p and n[i:i + len(p)] == p]
        if k.isdigit():
            at = at[int(k) - 1:int(k)] if int(k) else []
        if not at:
            missing.append(x.strip())
        hits.update({i: len(p) for i in at})
    return hits, missing


def pick_emphasis(words, st, wanted):
    if not st["enabled"]:
        return []
    clean = lambda t: re.sub(r"^\W+|\W+$", "", t)  # noqa: E731
    if wanted:
        cand, gap = wanted_words(words, wanted)[0], .4
    else:
        cand, gap = {i: 1 for i in meaning.emphasis(words, st, STOP)}, 0
    out, last = [], -9.0
    for i in sorted(cand):
        w = words[i]
        if w["start"] - last >= gap - .01:
            last = w["start"]
            out.append({"text": " ".join(clean(x["text"]) for x in words[i:i + cand[i]]).upper(), "start": w["start"],
                        "end": round(min(w["start"] + st["duration_s"], words[-1]["end"] + .3), 3)})
    for a, b in zip(out, out[1:]):
        a["end"] = min(a["end"], b["start"])
    return out


def plan_scenes(words, joins, total_f, fps, st):
    """Scene boundaries land on a word onset, preferring real cuts, then sentence ends, then commas."""
    dur, interval = total_f / fps, 60 / max(1, st["target_cuts_per_minute"])
    cand = []
    for p, w in zip(words, words[1:]):
        t = w["start"]
        s = 2.0 if any(p["end"] - .1 <= j <= t + .05 for j in joins) else 0
        s += 1.5 if p["text"][-1] in ".?!…" else 0.8 if p["text"][-1] in ",;:" else 0
        j = next((j for j in joins if p["end"] - .1 <= j <= t + .05), None)
        cand.append((j if j is not None else t, s))
    cuts, last = [], 0.0
    while True:
        lo, hi = last + st["min_scene_s"], last + 1.7 * max(interval, st["min_scene_s"])
        opts = [(s - 1.5 * abs(t - last - interval) / interval, t) for t, s in cand
                if lo <= t <= hi and t < dur - .6]
        if not opts:
            nxt = [t for t, _ in cand if hi < t < dur - .6]
            if not nxt:
                break
            opts = [(0, nxt[0])]
        last = max(opts)[1]
        cuts.append(int(round(last * fps)))
    b = [0, *cuts, total_f]
    out = []
    for i, (x, y) in enumerate(zip(b, b[1:])):
        base = st["punch_in_zoom"] if i % 2 else 1.0
        out.append({"f0": x, "f1": y, "zoom_from": round(base, 4), "zoom_to": round(base + st["drift_zoom"], 4)})
    return out


def build(video, words, style, limit=None, emphasis=(), fps=None, dropped=None):
    """dropped maps the index of a removed word to the reason, as decided in speech_edit."""
    info, dropped = probe(video), dropped or {}
    words = [dict(w) for w in words]
    F = fps or (30 if info["fps"] > 31 else info["fps"])
    env = envelope_db(video) if info["acodec"] else np.zeros(0)
    src_total = int(info["duration"] * F)
    if words and len(env):
        words = refine_words(words, env, style["pauses"])
        cuts, audio = plan_cuts(words, env, style["pauses"])
        cuts = merge_cuts(cuts, cut_words(words, dropped, env, style["pauses"], info["duration"]))
        words = [w for i, w in enumerate(words) if i not in dropped]
    else:
        cuts, audio = [], {"silence_reliable": False}
        log("no speech found, keeping the full video without captions")
    # Snap kept segments outwards to the output frame grid so picture and sound cut at the same instant.
    segs, pos = [], 0.0
    for c in cuts + [{"start": info["duration"], "end": info["duration"]}]:
        a, b = int(np.floor(pos * F + 1e-6)), min(src_total, int(np.ceil(c["start"] * F - 1e-6)))
        if segs and a < segs[-1][1]:
            a = segs[-1][1]
        if b > a:
            if segs and a == segs[-1][1]:
                segs[-1][1] = b
            else:
                segs.append([a, b])
        pos = info["duration"] if c.get("why", "").endswith("end") and c["end"] >= info["duration"] - .05 else c["end"]

    def to_out(t):
        f, acc = t * F, 0
        for a, b in segs:
            if f < a:
                return acc / F
            if f <= b:
                return (acc + f - a) / F
            acc += b - a
        return acc / F
    if limit and words:
        ok = [w for w in words if to_out(w["end"]) + .25 <= limit]
        ends = [i for i, w in enumerate(ok) if w["text"][-1] in ".?!" and to_out(w["end"]) > .7 * limit]
        ends = ends or [i for i, w in enumerate(ok) if w["text"][-1] in ",;:" and to_out(w["end"]) > .7 * limit]
        if ends:
            ok = ok[:ends[-1] + 1]
        if ok and len(ok) < len(words):
            nxt = words[len(ok)]["start"]
            stop = int(np.floor(min(ok[-1]["end"] + .25, max(ok[-1]["end"], nxt - .02)) * F))
            segs = [[a, min(b, stop)] for a, b in segs if a < stop]
            words = ok
            cuts = [c for c in cuts if c["end"] <= stop / F]
    elif limit:
        segs = [[0, min(src_total, int(limit * F))]]
    total = sum(b - a for a, b in segs)
    joins, acc = [], 0
    for a, b in segs[:-1]:
        acc += b - a
        joins.append(acc / F)
    ow = []
    for w in words:
        s, e = to_out(w["start"]), to_out(w["end"])
        ow.append({**w, "src": w["start"], "start": round(s, 3), "end": round(max(e, s + .06), 3)})
    return {"source": str(Path(video).resolve()), "fps": F, "total_frames": total,
            "duration_s": round(total / F, 3), "source_duration_s": round(info["duration"], 3),
            "segments": segs, "joins_s": [round(j, 3) for j in joins], "removed": cuts, "audio_levels": audio,
            "scenes": plan_scenes(ow, joins, total, F, style["rhythm"]) if ow else
            [{"f0": 0, "f1": total, "zoom_from": 1.0, "zoom_to": 1.0}],
            "emphasis": pick_emphasis(ow, style["emphasis"], emphasis) if ow else [], "words": ow}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--words", required=True)
    ap.add_argument("--style", default="escuro")
    ap.add_argument("--limit", type=float, help="maximum output seconds, ends on a whole sentence when possible")
    ap.add_argument("--emphasis", default="", help="comma separated words to animate")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    write_json(a.out, build(a.video, read_json(a.words)["words"], load_style(a.style), a.limit,
                            [x for x in a.emphasis.split(",") if x.strip()]))
    print(a.out)
