#!/usr/bin/env python3
"""Measure a reference Reel and write a reusable style profile. Copies parameters, never content."""
import argparse
import re
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_env  # noqa: E402

setup_env.reexec()
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import dna  # noqa: E402
from common import (DEFAULTS, PROFILES, SAFE, frames_iter, log, luma, merge, probe, read_json,  # noqa: E402
                    run, write_json)


def detect_cuts(path, dur, threshold=0.30):
    """Scene score of every frame. A cut is a local peak above the threshold, at least 0.35 s from the last."""
    out = run(["ffmpeg", "-v", "error", "-i", path, "-an", "-vf",
               "scale=320:-2,select='gte(scene,0)',metadata=print:file=-", "-f", "null", "-"]).stdout.decode()
    t = [float(x) for x in re.findall(r"pts_time:([\d.]+)", out)]
    s = [float(x) for x in re.findall(r"scene_score=([\d.]+)", out)]
    cuts = []
    for ti, si in zip(t, s):
        if si < threshold or ti < 0.2 or ti > dur - 0.1:
            continue
        if cuts and ti - cuts[-1][0] < 0.35:
            if si > cuts[-1][1]:
                cuts[-1] = (ti, si)
        else:
            cuts.append((ti, si))
    return [round(c[0], 3) for c in cuts]


def visual_changes(path, fps=4):
    """Animated scene changes that a cut detector misses, such as wipes and motion graphics."""
    g = np.array([f.copy() for f in frames_iter(path, fps, 180, 320, gray=True)]).astype(np.int16)
    if len(g) < 4:
        return []
    d = np.abs(g[2:] - g[:-2]).mean(axis=(1, 2))
    thr, out = max(10.0, 3 * float(np.median(d))), []
    for i, x in enumerate(d):
        t = (i + 1) / fps
        if x < thr or x < d[max(0, i - 2): i + 3].max():
            continue
        if not out or t - out[-1] >= 1.0:
            out.append(t)
    return [round(t, 2) for t in out]


def hexc(c):
    return "#%02X%02X%02X" % tuple(int(x) for x in c)


def palette(pixels, k):
    im = Image.fromarray(np.asarray(pixels, np.uint8).reshape(1, -1, 3))
    q = im.quantize(k, method=Image.Quantize.MEDIANCUT)
    pal = np.array(q.getpalette()[: k * 3]).reshape(-1, 3)
    n = np.bincount(np.asarray(q).ravel(), minlength=len(pal))[: len(pal)]
    return [(pal[i], n[i] / n.sum()) for i in np.argsort(-n) if n[i]]


def sat(c):
    return int(max(c)) - int(min(c))


def detect_caption(path, info, fps=4):
    """Find the horizontal band whose text keeps changing. Heuristic, so it reports a confidence."""
    W = 360
    H = int(round(W * info["height"] / info["width"] / 2)) * 2
    rows, frames = [], []
    for f in frames_iter(path, fps, W, H):
        g = f.astype(np.int16) @ np.array([299, 587, 114]) // 1000
        e = np.abs(np.diff(g, axis=1)) > 22
        d = e.mean(axis=1)
        rows.append((d > 0.035) & (d < 0.45))
        frames.append((f[:, ::4].copy(), e))
    if len(frames) < 8:
        return None
    R = np.array(rows)
    E = np.array([e for _, e in frames])
    persist = np.convolve(R.mean(axis=0), np.ones(5) / 5, mode="same")
    change = np.convolve((E[2:] != E[:-2]).mean(axis=(0, 2)), np.ones(5) / 5, mode="same")
    score = persist ** 2 * np.sqrt(change / (change.max() + 1e-9))
    score[: int(H * .05)] = score[int(H * .92):] = 0
    peak = int(score.argmax())
    if persist[peak] < 0.25:
        return None
    # Text lines are runs of rows that hold text about as often as the peak row does.
    raw = R.mean(axis=0) > 0.6 * persist[peak]
    runs = np.flatnonzero(np.diff(np.r_[0, raw.astype(int), 0])).reshape(-1, 2)
    joined = []
    for a, b in runs:                   # accents and thin strokes leave gaps of a row or two
        if joined and a - joined[-1][1] <= 3:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    runs = np.array([r for r in joined if r[1] - r[0] >= 5]).reshape(-1, 2)
    first = min(range(len(runs)), key=lambda i: abs(runs[i].mean() - peak), default=None)
    if first is None:
        return None
    height = int(runs[first][1] - runs[first][0])
    group = [first]
    for step in (-1, 1):
        i = first + step
        while 0 <= i < len(runs) and len(group) < 3:
            near = runs[group[-1 if step == 1 else 0]]
            gap = runs[i][0] - near[1] if step == 1 else near[0] - runs[i][1]
            h = runs[i][1] - runs[i][0]
            if gap > 1.6 * height or not 0.6 < h / height < 1.6:
                break
            group = group + [i] if step == 1 else [i] + group
            i += step
    lo, hi = int(runs[group[0]][0]), int(runs[group[-1]][1]) - 1
    # Page changes: the text mask of the band stops resembling the previous one.
    pages, last, start = [], None, 0
    for i in range(len(frames)):
        m = E[i, lo:hi + 1]
        changed = last is not None and (m & last).sum() / max(1, min(m.sum(), last.sum())) < 0.7
        if changed and i - start >= 2:
            pages.append((start / fps, i / fps))
            start = i
        last = m
    pages.append((start / fps, len(frames) / fps))
    band = np.concatenate([f[lo:hi + 1].reshape(-1, 3) for f, _ in frames[:: max(1, len(frames) // 40)]])
    pal = palette(band, 12)
    bg = pal[0][0]
    # Text colour comes from the strongest contrast pixels, since soft edges and fades wash out an average.
    diff = np.abs(band @ np.array([.299, .587, .114]) - luma(bg))
    top = np.percentile(diff, 99)
    text = np.median(band[diff >= .92 * top], axis=0) if top > 60 else None
    b16 = band.astype(np.int16)
    strong = band[(b16.max(1) - b16.min(1) > 90) & (np.abs(b16 - bg).sum(1) > 90)]
    vivid = [(c, n) for c, n in palette(strong, 5)] if len(strong) > 0.003 * len(band) else []
    return {"band_top_pct": round(100 * lo / H, 1), "band_bottom_pct": round(100 * (hi + 1) / H, 1),
            "center_y_pct": round(50 * (lo + hi + 1) / H, 1),
            "size_pct": round(100 * height / 0.7 / H, 2),
            "lines": len(group), "background": hexc(bg),
            "color": hexc(text) if text is not None else None,
            "highlight_color": hexc(max(vivid, key=lambda x: sat(x[0]) * x[1] ** .3)[0]) if vivid else None,
            "confidence": round(float(min(1, persist[peak])), 2), "pages": pages}


def analyze(path, name, words_file=None, ocr=True):
    info = probe(path)
    log(f"measuring {Path(path).name}: {info['width']}x{info['height']} {info['fps']} fps {info['duration']:.1f} s")
    with ThreadPoolExecutor(2) as ex:   # independent decodes
        f_cuts = ex.submit(detect_cuts, path, info["duration"])
        f_cap = ex.submit(detect_caption, path, info)
        f_px = ex.submit(lambda: np.concatenate([f.reshape(-1, 3) for f in frames_iter(path, 1, 64, 114)]))
        f_vis = ex.submit(visual_changes, path)
        f_jump = ex.submit(dna.jump_cuts, path, info)
        f_lufs = ex.submit(lambda: dna.loudness(path) if info["acodec"] else None)
        changes = f_vis.result()
        cuts, cap, px = f_cuts.result(), f_cap.result(), f_px.result()
    scene_cuts, jumps = cuts, f_jump.result()
    cuts = dna.merge_times(scene_cuts, jumps, gap=.3)
    words = read_json(words_file)["words"] if words_file else []
    read = dna.read_captions(path, info, words) if ocr else None
    ocr_cap = (read or {}).get("caption")
    if ocr_cap:
        cap = {**(cap or {"lines": 2, "pages": []}), **{k: v for k, v in ocr_cap.items() if v is not None}, "confidence": .95,
               "lines": max(1, round((ocr_cap["band_bottom_pct"] - ocr_cap["band_top_pct"]) / (1.45 * ocr_cap["size_pct"])))}
    # The perceived rhythm counts hard cuts and animated scene changes once each.
    beats = sorted(cuts + [t for t in changes if all(abs(t - c) > 0.6 for c in cuts)])
    b = [0, *beats, info["duration"]]
    shots = [y - x for x, y in zip(b, b[1:])]
    cpm = 60 * len(beats) / info["duration"]
    colors = [{"color": hexc(c), "share": round(float(n), 3)} for c, n in palette(px, 8)][:6]
    wpp, wpm = None, None
    if words:
        wpm = round(60 * len(words) / info["duration"])
        if ocr_cap:
            wpp = ocr_cap["words_per_page"]
        elif cap:
            n = [sum(a <= w["start"] < z for w in words) for a, z in cap["pages"]]
            n = [x for x in n if x]
            wpp = round(st.median(n)) if n else None
    measured = {
        "duration_s": round(info["duration"], 2), "width": info["width"], "height": info["height"],
        "fps": info["fps"], "hard_cuts": len(cuts), "hard_cuts_per_minute": round(60 * len(cuts) / info["duration"], 1),
        "scene_changes": len(beats), "scene_changes_per_minute": round(cpm, 1), "scene_change_times_s": beats,
        "average_shot_s": round(st.mean(shots), 2), "median_shot_s": round(st.median(shots), 2),
        "dominant_colors": colors,
        "caption": {k: v for k, v in cap.items() if k != "pages"} if cap else None,
        "caption_pages": len(cap["pages"]) if cap else None,
        "words_per_page": wpp, "words_per_minute": wpm,
        "jump_cuts_found_by_spike": len([t for t in jumps if all(abs(t - c) > .3 for c in scene_cuts)]),
        "caption_method": "ocr" if ocr_cap else "band estimate" if cap else None,
        "first_frame": (read or {}).get("first_frame"),
        "dna": dna.measure(info, beats, words, cap, wpp, f_lufs.result(), ocr_cap)}

    style = {"name": name, "origin": "reference",
             "rhythm": {"target_cuts_per_minute": round(cpm, 1) if beats else 6,
                        "min_scene_s": round(max(0.8, min(2.5, st.median(shots) * .5)), 2)}}
    notes = []
    if ocr_cap and (ocr_cap.get("caps_pct") or 0) >= 70:
        style["font"] = {"uppercase": True}
    if ocr and words and not read:
        notes.append("OCR is not installed, so the caption values are band estimates.")
    if cap:
        color = cap["color"] or "#FFFFFF"
        dark = luma(tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))) < 128
        edge = "#FFFFFF" if dark else "#000000"
        hl = cap["highlight_color"] or DEFAULTS["caption"]["highlight_color"]
        top, bottom = 100 * SAFE["top"], 100 * (1 - SAFE["bottom"])
        y = cap["center_y_pct"]
        half = max(3.0, (cap["band_bottom_pct"] - cap["band_top_pct"]) / 2)
        safe_y = round(min(max(y, top + half), bottom - half), 1)
        if safe_y != y:
            notes.append(f"Caption centre moved from {y}% to {safe_y}% to stay inside the safe area.")
        style["caption"] = {"color": color, "highlight_color": hl, "outline_color": edge,
                            "size_pct": round(min(max(cap["size_pct"], 2.4), 7), 2), "center_y_pct": safe_y,
                            "max_lines": min(3, max(1, cap["lines"]))}
        if wpp:
            style["caption"]["words_per_page"] = min(8, max(1, wpp))
        style["emphasis"] = {"color": hl, "outline_color": edge,
                             "center_y_pct": 55.0 if safe_y < 35 else 22.0}
        if cap["confidence"] < 0.5:
            notes.append("Low caption confidence. Look at the reference frames and correct the profile.")
    else:
        notes.append("No caption band detected. Caption values come from the defaults.")
    if wpp is None:
        notes.append("Words per page not measured. The default applies.")
    notes.append("The font is not identified. The profile uses a bundled open font of similar weight.")
    return {"measured": measured, "notes": notes, "style": merge(DEFAULTS, style)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("--name", required=True, help="profile name to save and reuse")
    ap.add_argument("--words", help="words.json of the reference, enables words per page")
    ap.add_argument("--transcribe", action="store_true", help="transcribe the reference first")
    ap.add_argument("--lang", default="pt")
    ap.add_argument("-o", "--out", help="output path, default is the skill's profiles folder")
    ap.add_argument("--no-ocr", action="store_true", help="use only the band estimate for captions")
    a = ap.parse_args()
    out = Path(a.out) if a.out else PROFILES / f"{a.name}.json"
    words = a.words
    if a.transcribe and not words:
        import tempfile
        from transcribe import transcribe
        words = str(Path(tempfile.mkdtemp()) / "words.json")
        transcribe(a.reference, words, lang=a.lang)
    write_json(out, analyze(a.reference, a.name, words, not a.no_ocr))
    print(out)
