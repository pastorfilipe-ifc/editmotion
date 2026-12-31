"""Editing DNA of a video: jump cuts, rhythm, captions, speech, loudness and opening, plus a comparison of two videos."""
import re
import statistics as st

import numpy as np

from common import frames_iter, luma, norm, run, runs


def jump_cuts(path, info, share=.30, ratio=3.0, floor=4.0):
    """Cuts seen as a spike against the neighbouring frames.

    A jump cut in a talking video changes few pixels, so a fixed scene threshold misses it. Here each block of the
    picture is compared with its own movement in the frames around it, and a cut is an instant when many blocks
    spike together. A caption change touches few blocks, and animation lasts longer than one frame.
    """
    W, H, bw, bh = 90, 160, 9, 10
    if info["width"] > info["height"]:
        W, H, bw, bh = 160, 90, 10, 9
    prev, rows = None, []
    fps = min(info["fps"], 60)
    for f in frames_iter(path, fps, W, H, gray=True):
        f = f.astype(np.int16)
        if prev is not None:
            rows.append(np.abs(f - prev).reshape(H // bh, bh, W // bw, bw).mean(axis=(1, 3)).ravel())
        prev = f
    if len(rows) < 12:
        return []
    B, r = np.array(rows, np.float32), 6
    pad = np.pad(B, ((r, r), (0, 0)), mode="reflect")
    around = np.stack([pad[r + k: r + k + len(B)] for k in range(-r, r + 1) if abs(k) > 1])
    base = np.median(around, axis=0)
    part = (B > ratio * base + floor).mean(axis=1)
    out = []
    for i in np.flatnonzero(part >= share):
        t = (i + 1) / fps
        if .15 < t < info["duration"] - .1 and part[i] >= part[max(0, i - 3): i + 4].max():
            if not out or t - out[-1] >= .3:
                out.append(t)
    return [round(float(t), 3) for t in out]


def merge_times(*lists, gap=.2):
    out = []
    for t in sorted(t for x in lists for t in x):
        if not out or t - out[-1] >= gap:
            out.append(t)
    return out


def loudness(path):
    err = run(["ffmpeg", "-hide_banner", "-i", path, "-vn", "-af", "ebur128", "-f", "null", "-"]).stderr.decode()
    m = re.search(r"I:\s+(-?[\d.]+) LUFS", err[err.rfind("Summary"):])
    return float(m.group(1)) if m else None


_ocr = None


def ocr_engine():
    """RapidOCR when installed (setup_env.py --with-ocr), otherwise None and the band estimate is used."""
    global _ocr
    if _ocr is None:
        try:
            import logging
            from common import THREADS
            from rapidocr import RapidOCR
            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
            _ocr = RapidOCR(params={"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": THREADS,
                                    "EngineConfig.onnxruntime.inter_op_num_threads": 1})
        except Exception:
            _ocr = False
    return _ocr or None


_fast = None


def ocr_fast():
    """The same OCR without enlarging the picture first. Over five times faster, and enough for the large letters of a caption."""
    global _fast
    if _fast is None and ocr_engine():
        from common import THREADS
        from rapidocr import RapidOCR
        _fast = RapidOCR(params={"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": THREADS,
                                 "EngineConfig.onnxruntime.inter_op_num_threads": 1, "Det.limit_type": "max", "Det.limit_side_len": 960})
    return _fast


def read_captions(path, info, words, samples=14):
    """Read a few frames and keep the lines that match what is being said then. That is what makes them captions."""
    eng = ocr_engine()
    if not eng or not words:
        return None
    W = 480
    H = int(round(W * info["height"] / info["width"] / 2)) * 2
    # The middle of a word is a moment when a caption is on screen.
    pick = [words[int(i)] for i in np.linspace(0, len(words) - 1, min(samples, len(words)))]
    pages, first = [], None
    for k, w in enumerate(pick):
        t = 0.0 if k == 0 else (w["start"] + w["end"]) / 2
        raw = run(["ffmpeg", "-v", "error", "-ss", f"{max(0, t):.3f}", "-i", path, "-frames:v", 1, "-vf",
                   f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
        if len(raw) < W * H * 3:
            continue
        img = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
        r = eng(img[:, :, ::-1])
        lines = [(np.asarray(b), s) for b, s, c in zip(r.boxes if r.boxes is not None else [], r.txts or [], r.scores or []) if c > .7]
        if k == 0:
            first = {"has_text": bool(lines), "text_lines": len(lines),
                     "largest_text_pct": round(max([100 * (b[:, 1].max() - b[:, 1].min()) / H for b, _ in lines] or [0]), 1)}
        near = {norm(x["text"]) for x in words if t - 3 < x["start"] < t + 3}
        cap = []
        for b, s in lines:
            tok = [norm(x) for x in s.split() if norm(x)]
            if tok and sum(x in near for x in tok) / len(tok) >= .6:
                cap.append((b, s))
        if cap:
            pages.append((img, cap))
    if len(pages) < 4:
        return {"first_frame": first, "caption": None}
    # Titles also repeat spoken words. The caption is the group of lines at the height that recurs most.
    ys = np.array([b[:, 1].mean() / H for _, c in pages for b, _ in c])
    centre = max(ys, key=lambda y: (np.abs(ys - y) < .05).sum())
    n, tops, bottoms, heights, text, colors, vivid = [], [], [], [], "", [], []
    for img, c in pages:
        c = [(b, s) for b, s in c if abs(b[:, 1].mean() / H - centre) < .08]
        if not c:
            continue
        n.append(sum(len(s.split()) for _, s in c))
        tops.append(min(b[:, 1].min() for b, _ in c) / H)
        bottoms.append(max(b[:, 1].max() for b, _ in c) / H)
        heights += [(b[:, 1].max() - b[:, 1].min()) / H for b, _ in c]
        text += " ".join(s for _, s in c) + " "
        for b, _ in c:
            x0, y0, x1, y1 = (int(v) for v in (b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()))
            px = img[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3).astype(np.int16)
            if len(px) < 50:
                continue
            edge = np.median(np.concatenate([img[max(0, y0), max(0, x0):x1], img[min(H - 1, y1), max(0, x0):x1]]), axis=0)
            d = np.abs(px @ np.array([.299, .587, .114]) - luma(edge))
            if np.percentile(d, 97) > 50:
                colors.append(np.median(px[d >= .9 * np.percentile(d, 99)], axis=0))
            s = px.max(1) - px.min(1)
            if (s > 90).mean() > .02:
                vivid.append(np.median(px[s > 90], axis=0))
    if len(n) < 4:
        return {"first_frame": first, "caption": None}
    letters = [x for x in text if x.isalpha()]
    hexa = lambda c: "#%02X%02X%02X" % tuple(int(v) for v in c)  # noqa: E731
    return {"first_frame": first, "caption": {
        "band_top_pct": round(100 * float(np.median(tops)), 1), "band_bottom_pct": round(100 * float(np.median(bottoms)), 1),
        "center_y_pct": round(50 * float(np.median(tops) + np.median(bottoms)), 1),
        # A text box is about 1.15 times the em size of its line.
        "size_pct": round(100 * float(np.median(heights)) / 1.15, 2), "words_per_page": round(st.median(n)),
        "caps_pct": round(100 * sum(x.isupper() for x in letters) / max(1, len(letters))),
        "color": hexa(np.median(colors, axis=0)) if colors else None,
        "highlight_color": hexa(np.median(vivid, axis=0)) if len(vivid) >= 3 else None,
        "frames_read": len(pick), "frames_with_caption": len(n)}}


def text_in_band(path, info, top, bottom, samples=5):
    """Ask the OCR whether a band holds captions, which is text that changes. None when there is no OCR.

    A poster on the wall is also text, but it reads the same all the time and may be covered.
    """
    eng = ocr_engine()
    if not eng:
        return None
    H = int(round(480 * info["height"] / info["width"] / 2)) * 2
    y0, y1 = max(0, int((top - 2) * H / 100)), min(H, int((bottom + 2) * H / 100))
    seen = []
    for i in range(samples):
        raw = run(["ffmpeg", "-v", "error", "-ss", f"{info['duration'] * (i + .5) / samples:.2f}", "-i", path, "-frames:v", 1,
                   "-vf", f"scale=480:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]).stdout
        if len(raw) == 480 * H * 3:
            r = eng(np.frombuffer(raw, np.uint8).reshape(H, 480, 3)[y0:y1])
            words = {norm(w) for t, c in zip(r.txts or [], r.scores or []) if c > .7 for w in t.split() if len(norm(w)) >= 3}
            if words:
                seen.append(words)
    if len(seen) < samples / 2:
        return False
    alike = [len(a & b) / min(len(a), len(b)) for i, a in enumerate(seen) for b in seen[i + 1:]]
    return st.median(alike) < .5


def measure(info, beats, words, cap, wpp, lufs, ocr=None):
    """The numbers that describe an edit. Only style, never what is said or shown."""
    dur = info["duration"]
    b = [0, *beats, dur]
    shots = [y - x for x, y in zip(b, b[1:])]
    head = [w for w in words if w["start"] < 3]
    return {"cuts_per_minute": round(60 * len(beats) / dur, 1), "median_shot_s": round(st.median(shots), 2),
            "words_per_caption": wpp, "caps_pct": (ocr or {}).get("caps_pct") if ocr else None,
            "words_per_minute": round(60 * len(words) / dur) if words else None, "lufs": lufs,
            "caption_y_pct": cap["center_y_pct"] if cap else None,
            "hook_words_3s": len(head) if words else None,
            "hook_cuts_3s": sum(t < 3 for t in beats),
            "hook_speech_starts_s": round(words[0]["start"], 2) if words else None}


# metric: (label, tolerance for match, tolerance for close, relative)
METRICS = {"cuts_per_minute": ("cortes por minuto", .2, .45, True), "median_shot_s": ("plano mediano (s)", .25, .5, True),
           "words_per_caption": ("palavras por legenda", .2, .5, True), "caps_pct": ("% caixa alta", 12, 30, False),
           "words_per_minute": ("palavras por minuto", .12, .3, True), "lufs": ("volume (LUFS)", 1.0, 3.0, False),
           "caption_y_pct": ("altura da legenda (%)", 4, 12, False), "hook_words_3s": ("palavras nos 3 s iniciais", .25, .5, True),
           "hook_cuts_3s": ("cortes nos 3 s iniciais", 1, 2, False),
           "hook_speech_starts_s": ("início da fala (s)", .3, .8, False)}


def compare(ref, got):
    rows = []
    for k, (label, near, far, rel) in METRICS.items():
        a, b = ref.get(k), got.get(k)
        if a is None or b is None:
            rows.append({"metric": k, "label": label, "reference": a, "result": b, "verdict": "not measured"})
            continue
        d = abs(a - b) / max(abs(a), 1e-6) if rel else abs(a - b)
        rows.append({"metric": k, "label": label, "reference": a, "result": b,
                     "verdict": "match" if d <= near else "close" if d <= far else "off"})
    return rows


def full_screen_type(ref):
    """The reference shows its text over a flat screen of one colour, instead of over a filmed scene."""
    bg = (ref.get("caption") or {}).get("background")
    if not bg:
        return False
    rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)])  # noqa: E731
    return sum(c["share"] for c in ref.get("colors", []) if np.abs(rgb(c["color"]) - rgb(bg)).max() < 30) >= .5


SPEECH_ONLY = {"words_per_minute", "hook_words_3s", "hook_speech_starts_s"}     # they come from who speaks, not from the edit


def explain(style, rows):
    """What was copied from the reference and what was not, in plain Portuguese."""
    ref, cap = style.get("reference_info") or {}, style["caption"]
    was, yes, no, own = ref.get("caption") or {}, [], [], []
    num = lambda v: "não medido" if v is None else f"{v:g}".replace(".", ",") if isinstance(v, (int, float)) else str(v)  # noqa: E731
    apart = lambda a, b: max(abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) for i in (1, 3, 5))  # noqa: E731
    if cap["enabled"]:
        hl = was.get("highlight_color")
        if hl and hl == cap["highlight_color"]:
            yes.append(f"a cor de destaque da legenda ({hl})")
        elif hl and apart(hl, cap["highlight_color"]) <= 110:
            yes.append(f"a cor de destaque da legenda, mais clara para dar leitura ({hl} virou {cap['highlight_color']})")
        elif hl:
            no.append(f"a cor de destaque: a da referência é {hl} e usei {cap['highlight_color']}")
        if was.get("color") and apart(was["color"], cap["color"]) > 60:
            no.append(f"a cor da letra: a da referência ({was['color']}) sumiria sobre esta imagem, então usei {cap['color']} com contorno")
    for r in rows:
        if r["verdict"] == "not measured" or (not cap["enabled"] and r["metric"] != "lufs"):
            continue
        text = f"{r['label']}: referência {num(r['reference'])}, resultado {num(r['result'])}"
        (own if r["metric"] in SPEECH_ONLY else no if r["verdict"] == "off" else yes).append(
            text + (" (aproximado)" if r["verdict"] == "close" else ""))
    if full_screen_type(ref):
        no.append("a tipografia em tela cheia: a referência mostra texto sobre fundo liso, e isso não se aplica a um vídeo de pessoa falando")
    if not cap["enabled"]:
        no.append("a legenda, os zooms e o ritmo: esta edição foi só de cortes de pausa")
    no.append("a fonte: ela não é identificada, e usei uma fonte livre de peso parecido" if cap["enabled"] else "a fonte")
    no.append("falas, imagens, música e marca da referência, que nunca são copiadas")
    return {"copied": yes, "not_copied": no, "from_the_speaker": own}


def explain_md(x):
    return "\n".join(["# O que veio da referência", "", "## Copiei", "", *([f"- {v}" for v in x["copied"]] or ["- Nada mensurável."]), "",
                      "## Não copiei", "", *[f"- {v}" for v in x["not_copied"]], "",
                      *(["## Vem da sua fala, não da edição", "", *[f"- {v}" for v in x["from_the_speaker"]], ""] if x["from_the_speaker"] else [])])
