#!/usr/bin/env python3
"""Is every letter really readable? Measures the finished pictures: the colour of each letter against what is right around it.
A light letter on a light ground and a dark letter on a dark ground are both caught, also while boxes and letters are still moving."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

LEAST = 3.0                     # WCAG ratio for large text. Every text of these videos is large
LOST = .15                      # a frame is bad when more than this share of its letters cannot be read
_v = np.arange(256) / 255
LINEAR = np.where(_v <= .03928, _v / 12.92, ((_v + .055) / 1.055) ** 2.4).astype(np.float32)


def luminance(bgr):
    q = LINEAR[bgr]
    return .0722 * q[..., 0] + .7152 * q[..., 1] + .2126 * q[..., 2]


def letters_only(ass):
    """The same ASS without boxes and lines (drawings) and without outline or shadow: only the body of the letters is left."""
    out = []
    for ln in Path(ass).read_text("utf8").splitlines():
        if ln.startswith("Dialogue:"):
            if re.search(r"\\p1[}\\]", ln):
                continue
            ln = re.sub(r"\\(bord|shad)[\d.]+", r"\\\g<1>0", ln)
        elif ln.startswith("Style:"):
            f = ln.split(",")
            f[16] = f[17] = "0"
            ln = ",".join(f)
        out.append(ln)
    return "\n".join(out) + "\n"


def moments(plan, layout, F, n, fps=5):
    """Frames to look at: a steady grid, the first frames of every spoken word (the mark is still moving) and both ends of every graphic."""
    fs = set(range(0, n, max(1, round(F / fps))))
    for w in plan["words"]:
        a = int(round((w["start"] + layout.get("offset_s", 0)) * F))
        fs |= {a + 1, a + 3}
    for e in layout["events"]:
        if e["kind"] != "caption":
            fs |= {int(e["start"] * F) + k for k in (0, 3, 6, 9, 13)} | {int(e["end"] * F) - k for k in (3, 5, 7, 9, 11)}
    return sorted(f for f in fs if 0 <= f < n)


def pictures(cmd, w, h, ch):
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    try:
        while len(b := p.stdout.read(w * h * ch)) == w * h * ch:
            yield np.frombuffer(b, np.uint8).reshape((h, w, ch) if ch > 1 else (h, w))
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def score(img, mask, least=LEAST):
    """(letters seen, letters that cannot be read, boxes of the bad ones). mask: how solid the letters are, 0 to 255."""
    solid = (mask > 228).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n < 2:
        return 0, 0, []
    L, free, H, W, seen, bad = luminance(img), cv2.dilate(mask, np.ones((3, 3), np.uint8)) < 40, *mask.shape, 0, []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 24:
            continue
        a, b, c, d = max(0, y - 5), min(H, y + h + 5), max(0, x - 5), min(W, x + w + 5)
        me = (lab[a:b, c:d] == i).astype(np.uint8)
        ring = (cv2.dilate(me, np.ones((9, 9), np.uint8)) > 0) & free[a:b, c:d]
        if ring.sum() < 12:
            continue
        core = cv2.erode(me, np.ones((3, 3), np.uint8)) > 0
        core = core if core.sum() >= 8 else me > 0
        l, g = float(np.median(L[a:b, c:d][core])), L[a:b, c:d][ring]
        seen += 1
        if ((np.maximum(l, g) + .05) / (np.minimum(l, g) + .05) >= least).mean() < .5:
            bad.append((x, y, x + w, y + h))
    return seen, len(bad), bad


def check(video, plan, ass, layout, style, kin, W, H, F, fontsdir, keep=None):
    """[(second, letters, bad letters)] for every frame looked at. keep: folder for pictures of the worst ones."""
    n = plan["total_frames"]
    fs, w, h, res = moments(plan, layout, F, n), W // 4 * 2, H // 4 * 2, []
    want = set(fs)
    with tempfile.TemporaryDirectory() as td:
        t = Path(td) / "l.ass"
        t.write_text(re.sub(r"\\1c&H[0-9A-Fa-f]+&", r"\\1c&HFFFFFF&", re.sub(r"(Style: [^,]+,[^,]+,[^,]+,)[^,]+", r"\1&H00FFFFFF", letters_only(ass))), "utf8")
        text = pictures(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r={F}:d={n / F + 1}", "-vf",
                         f"format=rgb24,ass={t}:fontsdir='{fontsdir}',scale={w}:{h}:flags=area,format=gray", "-frames:v", str(n),
                         "-f", "rawvideo", "-pix_fmt", "gray", "-"], w, h, 1)
        film = pictures(["ffmpeg", "-v", "error", "-i", str(video), "-an", "-vf", f"scale={w}:{h}:flags=area", "-fps_mode", "passthrough",
                         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], w, h, 3)
        for f, (m, im) in enumerate(zip(text, film)):
            if f not in want:
                continue
            k = kin.letters(f, seen=True) if kin else None
            if k is not None:
                m = np.maximum(m, cv2.resize(k[:, :, 3], (w, h), interpolation=cv2.INTER_AREA))
            a, b, boxes = score(im, m)
            res.append((round(f / F, 2), a, b))
            if keep and a and b > LOST * a:
                Path(keep).mkdir(parents=True, exist_ok=True)
                pic = im.copy()
                for q in boxes:
                    cv2.rectangle(pic, q[:2], q[2:], (0, 0, 255), 1)
                cv2.imwrite(str(Path(keep) / f"contraste_{f / F:06.2f}s.jpg"), pic)
    if len(res) != len(fs):
        raise RuntimeError(f"contrast check saw {len(res)} of {len(fs)} frames")
    return res


def bad_moments(res):
    return [(t, a, b) for t, a, b in res if a and b > max(1, LOST * a)]
