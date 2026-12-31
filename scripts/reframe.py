"""Follow the speaker's face: a 9:16 crop with smooth camera movement, and the zone that captions must avoid.

YuNet (MIT, 0.2 MB, OpenCV Zoo) finds the face a few times per second. The camera path is the one already used by the
church's OpusClip Studio (camera_path.py): static whenever possible, early and slow when it must move.
"""
import bisect

import numpy as np

from camera_path import plan_cinematic_crop
from common import MODELS, THREADS, frames_iter

MODEL = MODELS / "face_detection_yunet_2023mar.onnx"
FPS = 6


def detect(path, info, fps=FPS, width=None):
    """One face per sample as (t, x, y, w, h, people) in fractions of the frame, or (t, None...)."""
    import cv2
    cv2.setNumThreads(THREADS)
    W = width or (640 if info["width"] > info["height"] else 360)
    H = int(round(W * info["height"] / info["width"] / 2)) * 2
    det = cv2.FaceDetectorYN.create(str(MODEL), "", (W, H), .6)
    det.setInputSize((W, H))
    out, last = [], None
    for i, f in enumerate(frames_iter(path, fps, W, H)):
        _, r = det.detect(f[:, :, ::-1].copy())
        best, people = None, 0
        if r is not None:
            def score(b):
                s = b[14] * (b[2] * b[3]) ** .5
                if last is not None:            # stay with the same person unless another is far more prominent
                    s *= 1.8 if abs(b[0] + b[2] / 2 - last[0]) < 1.2 * last[2] + .06 * W else 1
                return s
            best = max(r, key=score)
            last = (best[0] + best[2] / 2, best[1], best[2])
            people = int((r[:, 2] > .6 * r[:, 2].max()).sum())
        out.append((round(i / fps, 3), *([round(float(v) / d, 4) for v, d in zip(best[:4], (W, H, W, H))]
                                         if best is not None else [None] * 4), people))
    return out


def crop_share(info):
    """Width of the 9:16 crop as a fraction of the source width."""
    return min(1.0, info["height"] * 9 / 16 / info["width"])


def is_group(faces):
    """Three or more people of similar size most of the time, such as a choir. Following one face would be wrong."""
    n = [f[5] for f in faces if f[5]]
    return bool(n) and float(np.median(n)) >= 3


def black_edges(path, info):
    """Black strips a camera or a capture card leaves at the left and right, as fractions of the width. At most 5% each."""
    W = min(960, info["width"]) // 2 * 2
    seen = np.max([f.mean(0) for f in frames_iter(path, min(1.0, 20 / info["duration"]), W, 180, gray=True)] or [np.full(W, 255)], axis=0)
    lit = np.flatnonzero(seen.reshape(-1) > 8)
    if not len(lit):
        return 0.0, 0.0
    return tuple(float((n + 1.5) / W) if 0 < n <= .05 * W else 0.0 for n in (int(lit[0]), int(W - 1 - lit[-1])))


def plan(info, faces, cuts, edges=(0.0, 0.0)):
    """Left edge of the crop over source time, planned separately for each shot of the source."""
    cw, shots = crop_share(info), []
    seen = [f for f in faces if f[1] is not None]
    if cw > .97 or len(seen) < .4 * len(faces):
        return None
    bounds, w = [0, *cuts, info["duration"] + 1], info["width"]
    for a, b in zip(bounds, bounds[1:]):
        part = [f for f in faces if a - 1e-3 <= f[0] < b - .5 / FPS] or [f for f in faces if f[0] < b][-1:]
        ok = [f for f in part if f[1] is not None]
        t = np.array([f[0] for f in part])
        if ok:
            cx = np.interp(t, [f[0] for f in ok], [f[1] + f[3] / 2 for f in ok])
            fw = float(np.percentile([f[3] for f in ok], 90))
        else:                                   # a shot without a face keeps the centre
            cx, fw = np.full(len(t), .5), 0
        if len(t) > 2:
            margin = min(.45, max(.12, .65 * fw / cw))
            p = plan_cinematic_crop(t, cx * w, cw * w, w, FPS, min_margin_frac=margin,
                                    dead_frac=.22, lead_s=1.0, look_s=1.4, max_v=.15 * w, max_a=.22 * w)
            x = p.x0 / w
        else:
            x = np.clip(cx - cw / 2, 0, 1 - cw)
        x = np.clip(x, edges[0], max(edges[0], 1 - cw - edges[1]))
        shots.append({"t0": round(a, 3), "t": [round(float(v), 3) for v in t], "x": [round(float(v), 4) for v in x]})
    return {"mode": "face", "crop_w": round(cw, 5), "shots": shots,
            "faces_found_pct": round(100 * len(seen) / len(faces))}


def x_at(track, t):
    i = max(0, bisect.bisect_right([s["t0"] for s in track["shots"]], t + 1e-3) - 1)
    s = track["shots"][i]
    return float(np.interp(t, s["t"], s["x"]))


def source_time(segments, fps, n):
    for a, b in segments:
        if n < b - a:
            return (a + n) / fps
        n -= b - a
    return segments[-1][1] / fps


def commands(track, plan_, W, H, info):
    """sendcmd lines that move the crop, its first position, and the filters that come before it.

    Enlarging the whole source only to keep a tenth of it is slow. So a loose window is cut first, in source pixels, and
    only that is enlarged. The window rests while the exact crop moves inside it, and the two always move together."""
    k, slack = H / info["height"], 64
    sw = H * info["width"] / info["height"]
    ww = min(info["width"], int(np.ceil(W / k)) + 2 * slack) // 2 * 2
    big = int(round(ww * k / 2)) * 2
    lines, last, win, first = [], None, None, None
    F, n = plan_["fps"], 0
    for a, b in plan_["segments"]:
        for f in range(a, b):
            x = int(round(min(max(0, x_at(track, f / F) * sw), sw - W)))
            if win is None or not 0 <= x - win * k <= big - W - 1:
                win = int(min(max(0, round(x / k) - slack), info["width"] - ww))
            now = (win, int(min(max(0, round(x - win * big / ww)), big - W)))
            if now != last:
                # Half a frame early, so rounding never delays the move past a cut.
                t = f"{max(0, (n - .5) / F):.4f}"
                lines.append(f"{t} crop@near x {now[0]}, crop@face x {now[1]};")
                first, last = first or now, now
            n += 1
    first = first or (0, 0)
    return "\n".join(lines), first[1], f"crop@near=w={ww}:h={info['height']}:x={first[0]}:y=0,scale={big}:{H}:flags=lanczos"


def face_zone(info, faces, track, segments, fps, zoom, still=.42):
    """Vertical band (percent of the output) that holds the face most of the time, and how sure that is."""
    inside = [f for f in faces if any(a <= f[0] * fps < b for a, b in segments)]
    seen = [f for f in inside if f[1] is not None]
    if not inside or len(seen) < .3 * len(inside):
        return None
    cw = track["crop_w"] if track else crop_share(info)
    scale = 1.0
    if info["width"] / info["height"] < 9 / 16:     # taller than 9:16 loses top and bottom
        scale = (info["height"] / info["width"]) / (16 / 9)
    top, bottom = [], []
    for t, x, y, w, h, _ in seen:
        left = x_at(track, t) if track else (1 - cw) / 2
        if x + w < left or x > left + cw:
            continue
        a, b = ((v - .5) * scale + .5 for v in (y, y + h))
        top.append(still + (a - still) * zoom)
        bottom.append(still + (b - still) * zoom)
    if len(top) < .3 * len(inside):
        return None
    return [round(100 * float(np.percentile(top, 15)), 1), round(100 * float(np.percentile(bottom, 85)), 1)]


def frontal(row):
    """0 to 1: how much one detection looks at the camera. Uses the eyes, the nose and the mouth found by YuNet."""
    w, eye0, eye1, nose = row[2], row[4:6], row[6:8], row[8:10]
    mouth = (row[10:12] + row[12:14]) / 2
    apart, mid = float(np.hypot(*(eye1 - eye0))), (eye0 + eye1) / 2
    if apart < 1 or mouth[1] - mid[1] < 1:
        return 0.0
    turned = abs(float(nose[0] - (mid[0] + mouth[0]) / 2)) / apart
    nod = float((nose[1] - mid[1]) / (mouth[1] - mid[1]))          # about 0.57 facing the camera, more when looking down
    return max(0.0, 1 - 1.8 * turned) * min(1.0, apart / (.40 * float(w))) * max(0.0, 1 - 4 * max(0.0, abs(nod - .57) - .07))


def cover_time(path, info, segments, fps, samples=110):
    """(source second, score) of the best frame for a cover: face visible, facing the camera and sharp. None without a face."""
    import cv2
    cv2.setNumThreads(THREADS)
    W = min(1280 if info["width"] > info["height"] else 720, info["width"]) // 2 * 2
    H = int(round(W * info["height"] / info["width"] / 2)) * 2
    det = cv2.FaceDetectorYN.create(str(MODEL), "", (W, H), .6)
    det.setInputSize((W, H))
    rate, seen = min(3.0, samples / info["duration"]), []
    for i, f in enumerate(frames_iter(path, rate, W, H)):
        t = i / rate
        if not any(a <= t * fps < b - 1 for a, b in segments):
            continue
        img = f[:, :, ::-1].copy()
        _, r = det.detect(img)
        if r is None:
            continue
        b = max(r, key=lambda b: b[14] * b[2] * b[3])
        x, y, w, h = (int(max(0, v)) for v in b[:4])
        face = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY) if w > 8 and h > 8 else None
        if face is None or not face.size:
            continue
        seen.append((t, float(b[14]) * frontal(b), float(cv2.Laplacian(face, cv2.CV_64F).var()), float(w)))
    if not seen:
        return None
    sharp, size = (float(np.median([s[k] for s in seen])) or 1 for k in (2, 3))
    t, s = max(((t, f * min(1.2, (q / sharp) ** .3) * min(1.2, (w / size) ** .5)) for t, f, q, w in seen), key=lambda x: x[1])
    return round(t, 3), round(s, 3)
