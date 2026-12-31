"""Captions already burned in the source: find them, read them and explain the choice to the user."""
import difflib

import numpy as np

import dna
from common import frames_iter, norm, run
from wording import split_glued

W = 480
SURE = .4                       # share of the sampled moments whose picture shows the words being spoken
ENOUGH = 3                      # percent removed under which the video is considered already tight


def ocr_lines(img):
    """[(tokens, score, top, bottom)] with top and bottom as fractions of the picture."""
    r = dna.ocr_fast()(img)
    out = []
    for b, s, c in zip(r.boxes if r.boxes is not None else [], r.txts or [], r.scores or []):
        tok = [x for t in s.split() if norm(t) for x in split_glued(t)]
        if tok and c > .7:
            out.append((tok, float(c), float(b[:, 1].min()) / len(img), float(b[:, 1].max()) / len(img)))
    return out


def frame(path, info, t):
    H = int(round(W * info["height"] / info["width"] / 2)) * 2
    raw = run(["ffmpeg", "-v", "error", "-ss", f"{max(0, t):.3f}", "-i", path, "-frames:v", 1, "-vf", f"scale={W}:{H}",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3) if len(raw) == W * H * 3 else None


def judge(samples):
    """samples: per moment, the lines that repeat the speech of that moment as (text, top, bottom).

    A slide or poster behind the speaker may repeat the speech too, but it keeps saying the same thing. Captions sit
    at one height and change all the time.
    """
    flat = [(text, (a + b) / 2) for s in samples for text, a, b in s]
    if not flat:
        return None
    best = None
    for _, y in flat:
        hit = [[(t, a, b) for t, a, b in s if abs((a + b) / 2 - y) < .06] for s in samples]
        texts = {t for s in hit for t, _, _ in s}
        n = sum(bool(s) for s in hit)
        key = (min(n, len(texts)), n)
        if not best or key > best[0]:
            best = (key, hit, len(texts), n)
    _, hit, distinct, n = best
    share = min(n, distinct) / len(samples)
    tops, bottoms = [min(a for _, a, _ in s) for s in hit if s], [max(b for _, _, b in s) for s in hit if s]
    return {"confidence": round(share, 2), "sure": bool(share >= SURE and distinct >= 4),
            "band_top_pct": round(100 * float(np.percentile(tops, 10)), 1), "band_bottom_pct": round(100 * float(np.percentile(bottoms, 90)), 1),
            "examples": [" ".join(t for t, _, _ in s) for s in hit if s][:4]}


def detect(path, info, words, samples=12):
    """None when nothing repeats the speech. Needs the OCR."""
    if not words or not dna.ocr_engine():
        return None
    got = []
    for k in np.linspace(0, len(words) - 1, min(samples, len(words))):
        w = words[int(k)]
        t = (w["start"] + w["end"]) / 2
        img = frame(path, info, t)
        if img is None:
            continue
        near = {norm(x["text"]) for x in words if t - 1.5 < x["end"] and x["start"] < t + 1.5}
        got.append([(" ".join(norm(x) for x in tok), a, b) for tok, _, a, b in ocr_lines(img)
                    if sum(norm(x) in near for x in tok) >= .6 * len(tok) and max(len(norm(x)) for x in tok) > 2])
    return {**j, "method": "ocr"} if got and (j := judge(got)) else None


def pages_to_words(pages):
    """pages: (time, tokens, score) of each reading. The same page read twice counts once, and the fuller reading stays."""
    merged = []
    for t, tok, s in pages:
        key = "".join(norm(x) for x in tok)
        if merged:
            m = merged[-1]
            if key in m["key"] or m["key"] in key or difflib.SequenceMatcher(None, key, m["key"], False).ratio() > .75:
                if (len(key), s) > (len(m["key"]), m["score"]):
                    m.update(key=key, tok=tok, score=s)
                m["end"] = t
                continue
        merged.append({"key": key, "tok": tok, "score": s, "start": t, "end": t})
    return [{"text": x, "start": m["start"], "end": m["end"], "score": m["score"]} for m in merged for x in m["tok"]]


def read(path, info, found, every=.3, most=300):
    """Every caption page of the video, in order, read only inside the caption band."""
    H = int(round(W * info["height"] / info["width"] / 2)) * 2
    y0 = max(0, int((found["band_top_pct"] - 3) / 100 * H))
    y1 = min(H, int((found["band_bottom_pct"] + 3) / 100 * H))
    step, pages = max(every, info["duration"] / most), []
    for i, f in enumerate(frames_iter(path, 1 / step, W, H)):
        lines = sorted(ocr_lines(f[y0:y1, :, ::-1].copy()), key=lambda x: x[2])
        if lines:
            pages.append((round((i + .5) * step, 2), [x for tok, *_ in lines for x in tok], min(s for _, s, *_ in lines)))
    return pages_to_words(pages)


def message(found, removed_pct):
    """What the user reads when the edit stops."""
    seems = "já tem legenda gravada na imagem" if found.get("method") == "ocr" else "parece já ter legenda gravada na imagem"
    out = [f"PAREI ANTES DE RENDERIZAR: este vídeo {seems}, entre {found['band_top_pct']:.0f}% e {found['band_bottom_pct']:.0f}% da altura. "
           "Uma legenda nova por cima ficaria duplicada."]
    if found.get("examples"):
        out.append("Li na imagem: " + "; ".join(f'"{x}"' for x in found["examples"][:3]) + ".")
    if removed_pct < ENOUGH:
        out.append(f"RECOMENDAÇÃO: esse vídeo já está editado e enxuto, não precisa mexer. Os cortes tirariam só {removed_pct:.1f}%.")
    out += ["Opções:", "(a) só cortes, sem legenda nova: --no-captions", "(b) forçar legenda nova mesmo assim: --force-captions",
            "(c) mandar o vídeo bruto, sem legenda, para uma edição completa (é o que dá o melhor resultado)"]
    return out
