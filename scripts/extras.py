"""Files that go with the video: SRT and VTT captions, cover with the hook, and a timeline picture for self review."""
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import FONTS, decode_audio, font_path, frames_iter, probe, run


def stamp(t, sep):
    ms = max(0, int(round(t * 1000)))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}"


def subtitles(layout, base):
    """One cue per caption page, so the text matches what is burned in the picture."""
    cues = layout.get("cues") or [e for e in layout["events"] if e["kind"] == "caption"]
    srt = "\n".join(f"{i}\n{stamp(e['start'], ',')} --> {stamp(e['end'], ',')}\n{e['plain']}\n" for i, e in enumerate(cues, 1))
    vtt = "WEBVTT\n\n" + "\n".join(f"{stamp(e['start'], '.')} --> {stamp(e['end'], '.')}\n{e['plain']}\n" for e in cues)
    base.with_suffix(".srt").write_text(srt, "utf8")
    base.with_suffix(".vtt").write_text(vtt, "utf8")


def cover(video, out, ass, style, t, prepare=""):
    """The frame at t. With an ASS file of its own, the hook is drawn over it. prepare is a filter that runs before."""
    with tempfile.TemporaryDirectory() as td:
        vf = prepare or "null"
        if ass:
            c = Path(td) / "c.ass"
            c.write_text(ass, "utf8")
            vf += f",setpts=0,ass={c}:fontsdir='{font_path(style).parent}'"
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", video, "-frames:v", 1, "-vf", vf, "-q:v", 2, out])


def timeline(video, plan, out, seconds_per_row=15, cells=10):
    """Filmstrip, waveform, words and cut marks in one PNG. Lets an agent see the whole edit in one look."""
    info = probe(video)
    dur, W = info["duration"], 1600
    x0, cw = 40, (W - 50) / cells
    fh = int(cw * info["height"] / info["width"])
    per = max(seconds_per_row, dur / 6)
    rows = int(np.ceil(dur / per - 1e-6))
    step = per / cells
    # The middle of each cell, so a flash or cut at the edge does not mislead.
    frames = list(frames_iter(video, 1 / step, int(cw) - 2, fh, vf_extra=f"tpad=stop_mode=clone:stop_duration={step}"))
    wav = np.abs(decode_audio(video, 8000, 1)[:, 0].astype(np.float32)) / 32768 if info["acodec"] else np.zeros(1)
    rh = fh + 130
    im = Image.new("RGB", (W, rows * rh + 10), "#15151A")
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(str(FONTS / "Poppins-Bold.ttf"), 13)
    for r in range(rows):
        y, t0 = r * rh + 8, r * per
        px = lambda t: x0 + (t - t0) / per * (W - 50)  # noqa: E731
        inside = lambda t: t0 <= t < t0 + per  # noqa: E731
        for c in range(cells):
            k = r * cells + c
            if k < len(frames) and k * step < dur:
                im.paste(Image.fromarray(frames[k]), (int(x0 + c * cw), y))
                d.text((x0 + c * cw + 4, y + 2), f"{k * step:.1f}s", fill="#FFE14D", font=f, stroke_width=2, stroke_fill="black")
        mid, amp = y + fh + 38, 32
        for x in range(W - 50):
            a = int((t0 + x / (W - 50) * per) * 8000)
            s = wav[a: a + int(per / (W - 50) * 8000) + 1]
            if len(s):
                h = min(1, float(s.max()) * 1.2) * amp
                d.line([(x0 + x, mid - h), (x0 + x, mid + h)], fill="#5BC0EB")
        for i, w in enumerate(plan["words"]):
            if inside(w["start"]):
                d.text((px(w["start"]), mid + amp + 4 + 16 * (i % 3)), w["text"], fill="white", font=f)
        for s in plan["scenes"][1:]:
            if inside(s["f0"] / plan["fps"]):
                x = px(s["f0"] / plan["fps"])
                d.line([(x, y + fh), (x, mid + amp)], fill="#C8F52A", width=2)
        for t in plan["joins_s"]:
            if inside(t):
                d.line([(px(t), y + fh), (px(t), mid + amp)], fill="#FF5A5F", width=2)
        for e in plan["emphasis"] + [{"start": b["f0"] / plan["fps"], "end": b["f1"] / plan["fps"]} for b in plan.get("broll", [])] \
                + (plan.get("motion") or {}).get("cards", []) + [c for c in [(plan.get("motion") or {}).get("closing")] if c]:
            if inside(e["start"]):
                d.line([(px(e["start"]), y + fh + 3), (px(min(e["end"], t0 + per)), y + fh + 3)], fill="#FF9F1C", width=4)
    im.save(out)
