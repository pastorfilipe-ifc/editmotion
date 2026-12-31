#!/usr/bin/env python3
"""Cinematic virtual-camera crop path from an offline face x-track.

Operator-like motion: drop detection outliers, heavy temporal smoothing,
a dead zone that prefers a static frame, look-ahead so the camera starts
gliding before the speaker reaches the crop edge, ease-in/ease-out with
capped velocity and acceleration.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np


def _rolling_median(y: np.ndarray, win: int) -> np.ndarray:
    win = int(win)
    if win < 3:
        return y.copy()
    if win % 2 == 0:
        win += 1
    r = win // 2
    n = len(y)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = float(np.median(y[max(0, i - r) : min(n, i + r + 1)]))
    return out


def _gaussian_smooth(y: np.ndarray, sigma_frames: float) -> np.ndarray:
    if sigma_frames <= 0.2 or len(y) < 5:
        return y.copy()
    radius = max(1, int(round(3.0 * sigma_frames)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_frames) ** 2)
    k /= k.sum()
    pad = np.pad(y.astype(np.float64), radius, mode="edge")
    return np.convolve(pad, k, mode="valid")


def clean_face_track(
    cx: np.ndarray,
    fps: float,
    src_w: float,
    outlier_px: float | None = None,
    spike_s: float = 0.12,
    median_s: float = 0.45,
    smooth_s: float = 2.0,
) -> np.ndarray:
    """Drop short outliers, then Gaussian-smooth over ~smooth_s seconds."""
    y = np.asarray(cx, dtype=np.float64).copy()
    n = len(y)
    if n == 0:
        return y
    if outlier_px is None:
        outlier_px = 0.085 * src_w  # ~163 px on 1920, ~326 on 3840
    med = _rolling_median(y, max(5, int(round(median_s * fps))))
    resid = np.abs(y - med)
    bad = resid > outlier_px
    # keep only short spikes as outliers (real walks persist)
    max_run = max(1, int(round(spike_s * fps)))
    i = 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if (j - i) <= max_run:
            y[i:j] = med[i:j]
        i = j
    y = np.clip(y, 0.0, src_w)
    sigma = max(0.8, smooth_s / 2.5 * fps)  # ~0.8 s sigma for 2.0 s window
    return _gaussian_smooth(y, sigma)


def _clamp_x0(x0: float, crop_w: float, src_w: float) -> float:
    return float(min(max(0.0, x0), max(0.0, src_w - crop_w)))


@dataclass
class CameraPath:
    t: np.ndarray
    face_cx: np.ndarray  # cleaned face center (same timeline)
    x0: np.ndarray  # crop left edge
    crop_w: float
    src_w: float
    fps: float
    metrics: dict


def path_metrics(x0: np.ndarray, face_cx: np.ndarray, crop_w: float, fps: float) -> dict:
    x0 = np.asarray(x0, dtype=np.float64)
    face_cx = np.asarray(face_cx, dtype=np.float64)
    if len(x0) < 3:
        return {}
    dx = np.diff(x0)
    ddx = np.diff(dx)
    abs_dx = np.abs(dx)
    static = abs_dx < 0.5
    in_frame = (face_cx >= x0) & (face_cx <= x0 + crop_w)
    # slightly stricter: 2% margin except at source edges (handled by caller)
    margin = 0.02 * crop_w
    comfortable = (face_cx >= x0 + margin) & (face_cx <= x0 + crop_w - margin)
    return {
        "n": int(len(x0)),
        "max_shift_px_per_frame": float(round(abs_dx.max(), 3)),
        "p95_shift_px_per_frame": float(round(np.percentile(abs_dx, 95), 3)),
        "mean_shift_px_per_frame": float(round(abs_dx.mean(), 3)),
        "max_accel_px_per_frame2": float(round(float(np.max(np.abs(ddx))), 3)),
        "p95_accel_px_per_frame2": float(round(float(np.percentile(np.abs(ddx), 95)), 3)),
        "pct_static": float(round(100.0 * static.mean(), 1)),
        "pct_face_in_frame": float(round(100.0 * in_frame.mean(), 2)),
        "pct_face_comfortable": float(round(100.0 * comfortable.mean(), 1)),
        "max_v_px_s": float(round(abs_dx.max() * fps, 1)),
        "max_a_px_s2": float(round(float(np.max(np.abs(ddx))) * fps * fps, 1)),
    }


def plan_cinematic_crop(
    t: np.ndarray,
    face_cx: np.ndarray,
    crop_w: float,
    src_w: float,
    fps: float,
    dead_frac: float = 0.38,
    lead_s: float = 2.2,
    look_s: float = 2.8,
    max_v: float = 280.0,
    max_a: float = 420.0,
    omega: float = 2.6,
    min_margin_frac: float = 0.10,
    smooth_s: float = 2.2,
    emergency_v: float = 720.0,
    emergency_a: float = 1600.0,
) -> CameraPath:
    """Build a crop-left path (x0) from an offline face-center track.

    Units are pixels in the source frame (e.g. 1920 or 3840 wide).
    max_v is px/s, max_a is px/s², omega is the spring frequency (rad/s).

    Look-ahead and hard safety use a lightly cleaned face track so a sprint
    is not lagged away by the heavy operator smoothing. When the upcoming
    path would leave the frame, velocity may rise up to emergency_v so the
    face stays inside; otherwise the camera prefers a static dead-zone hold.
    """
    t = np.asarray(t, dtype=np.float64)
    raw = np.asarray(face_cx, dtype=np.float64)
    assert len(t) == len(raw) and len(t) > 2
    # Lightly cleaned = real position (outliers dropped). Heavy smooth is
    # only used to prefer calm holds, never as the safety reference.
    face = clean_face_track(raw, fps, src_w, smooth_s=0.35)
    n = len(face)
    half = crop_w / 2.0
    dead_half = 0.5 * dead_frac * crop_w  # face may sit ±dead_half from crop center
    hard = min_margin_frac * crop_w
    lead_n = max(1, int(round(lead_s * fps)))
    look_n = max(lead_n, int(round(look_s * fps)))

    def in_dead(cam, cx):
        return abs(cx - (cam + half)) <= dead_half

    def in_hard(cam, cx):
        # Relax the margin only when the crop is already against the source
        # edge; the face center must still stay inside the crop.
        if cx < cam or cx > cam + crop_w:
            return False
        if cam <= 0.5 and cx < cam + hard:
            return True
        if cam >= src_w - crop_w - 0.5 and cx > cam + crop_w - hard:
            return True
        return (cam + hard) <= cx <= (cam + crop_w - hard)

    def future_holds(cam, i, src=None):
        src = face if src is None else src
        k1 = min(n, i + lead_n + 1)
        return all(in_dead(cam, src[k]) for k in range(i, k1))

    def cover_x0(lo, hi, prev):
        """x0 that covers [lo, hi] and stays as close as possible to prev."""
        # Dead-zone cover of the whole window (prefer a static hold).
        lo_hold = hi - half - dead_half
        hi_hold = lo - half + dead_half
        if lo_hold <= hi_hold:
            return float(np.clip(prev, lo_hold, hi_hold))
        # Window fits in the crop with a hard margin, not in the dead zone.
        lo_cov = hi - crop_w + hard
        hi_cov = lo - hard
        if lo_cov <= hi_cov:
            return float(np.clip(prev, lo_cov, hi_cov))
        # Sprint: window wider than the crop. Put the current face on the
        # trailing margin so there is room in the direction of travel.
        # Unused here — sprint is handled by the caller.
        return prev

    desired = np.empty(n, dtype=np.float64)
    prev = _clamp_x0(float(face[0]) - half, crop_w, src_w)
    for i in range(n):
        j = min(n, i + look_n + 1)
        window = face[i:j]
        lo, hi = float(window.min()), float(window.max())
        cx = float(face[i])
        later = float(face[min(n - 1, i + lead_n)])
        if (hi - lo) <= crop_w - 2.0 * hard:
            tgt = cover_x0(lo, hi, prev)
        else:
            # Cannot cover the whole look-ahead window. Lead in the
            # direction of travel while keeping the current face in frame.
            if later >= cx:
                tgt = cx - hard
            else:
                tgt = cx - (crop_w - hard)
        desired[i] = _clamp_x0(tgt, crop_w, src_w)
        prev = desired[i]
    # Tiny smooth only — a heavy blur would cancel the look-ahead.
    desired = _gaussian_smooth(desired, max(0.8, 0.12 * fps))

    x0 = np.empty(n, dtype=np.float64)
    x0[0] = desired[0]
    # Keep the first frame's face in the crop.
    if not in_hard(x0[0], face[0]):
        if face[0] < x0[0] + hard:
            x0[0] = _clamp_x0(face[0] - hard, crop_w, src_w)
        else:
            x0[0] = _clamp_x0(face[0] - (crop_w - hard), crop_w, src_w)
    vel = 0.0  # px/s

    for i in range(1, n):
        dt = max(1e-3, float(t[i] - t[i - 1]))
        cam = x0[i - 1]
        cx = float(face[i])
        target = desired[i]
        v_cap, a_cap = max_v, max_a

        # If a future face would leave the current crop, raise the speed
        # budget just enough to arrive in time (capped at emergency_v).
        viol = None
        k1 = min(n, i + look_n + 1)
        for k in range(i, k1):
            if not in_hard(cam, face[k]):
                viol = k
                break
        if viol is not None:
            t_left = max(dt, float(t[viol] - t[i - 1]))
            needed = abs(target - cam) / t_left
            v_cap = min(emergency_v, max(max_v, needed * 1.15))
            a_cap = min(emergency_a, max(max_a, v_cap / max(0.25, t_left)))

        if in_dead(cam, cx) and future_holds(cam, i) and viol is None:
            target = cam
            if vel > 0:
                vel = max(0.0, vel - a_cap * dt)
            elif vel < 0:
                vel = min(0.0, vel + a_cap * dt)
        else:
            acc = omega * omega * (target - cam) - 2.0 * omega * vel
            acc = float(np.clip(acc, -a_cap, a_cap))
            vel = vel + acc * dt
            vel = float(np.clip(vel, -v_cap, v_cap))

        cam = cam + vel * dt

        # Hard safety against the lightly cleaned (near-raw) face.
        if not in_hard(cam, cx):
            if cx < cam + hard:
                cam = _clamp_x0(cx - hard, crop_w, src_w)
            elif cx > cam + crop_w - hard:
                cam = _clamp_x0(cx - (crop_w - hard), crop_w, src_w)
            # If the crop is pinned at a source edge, just keep cx in frame.
            cam = _clamp_x0(cam, crop_w, src_w)
            if cx < cam:
                cam = _clamp_x0(cx, crop_w, src_w)
            elif cx > cam + crop_w:
                cam = _clamp_x0(cx - crop_w, crop_w, src_w)
            vel *= 0.25
        cam = _clamp_x0(cam, crop_w, src_w)
        x0[i] = cam

    # Integer pixel crop, then collapse leftover 1px jitter into holds
    x0_i = np.round(x0)
    x0_i = np.clip(x0_i, 0, max(0, src_w - crop_w))
    for i in range(1, n):
        if (
            abs(x0_i[i] - x0_i[i - 1]) <= 1
            and in_dead(x0_i[i - 1], face[i])
            and future_holds(x0_i[i - 1], i)
            and in_hard(x0_i[i - 1], face[i])
        ):
            x0_i[i] = x0_i[i - 1]
    # Final safety on the integer path (near-raw face).
    for i in range(n):
        cam = float(x0_i[i])
        cx = float(face[i])
        if cx < cam:
            x0_i[i] = np.round(_clamp_x0(cx, crop_w, src_w))
        elif cx > cam + crop_w:
            x0_i[i] = np.round(_clamp_x0(cx - crop_w, crop_w, src_w))

    metrics = path_metrics(x0_i, face, crop_w, fps)
    # Also report in-frame vs the caller-supplied track (no extra lag).
    vs_raw = path_metrics(x0_i, raw, crop_w, fps)
    metrics["pct_face_in_frame_raw"] = vs_raw["pct_face_in_frame"]
    metrics["pct_face_comfortable_raw"] = vs_raw["pct_face_comfortable"]
    return CameraPath(t=t, face_cx=face, x0=x0_i, crop_w=crop_w, src_w=src_w, fps=fps, metrics=metrics)


def interpolate_x0(path: CameraPath, src_t: float) -> int:
    if src_t <= path.t[0]:
        return int(path.x0[0])
    if src_t >= path.t[-1]:
        return int(path.x0[-1])
    return int(np.interp(src_t, path.t, path.x0))


def metrics_dict(path: CameraPath) -> dict:
    d = dict(path.metrics)
    d.update({"crop_w": path.crop_w, "src_w": path.src_w, "fps": path.fps})
    return d
