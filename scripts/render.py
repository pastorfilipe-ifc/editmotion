#!/usr/bin/env python3
"""Render a plan and its captions to a finished vertical MP4 with ffmpeg. One pass, streamed, no temp video."""
import argparse
import os
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_env  # noqa: E402

setup_env.reexec()
import numpy as np  # noqa: E402
from common import FONTS, SR, THREADS, decode_audio, font_path, load_style, log, probe, read_json, run  # noqa: E402
import kinetic  # noqa: E402
import motion  # noqa: E402
import reframe  # noqa: E402


def output_size(info, framing="crop", style=None):
    """1080x1920 at most. A smaller source keeps its own size, because upscaling adds no detail."""
    w, h = info["width"], info["height"]
    if framing == "blur":
        W = min(1080, w)
    else:
        W = min(1080, w, int(h * 9 / 16 + .5))
    if w / h > .58:                     # a crop of a horizontal picture is narrow, and captions need 720 to be crisp
        W = max(W, min(1080, int((style or {}).get("output", {}).get("min_width", 720))))
    W -= W % 2
    H = int(round(W * 16 / 9 / 2)) * 2
    return W, H


def cut_audio(plan, wav, style=None, music=None):
    """Cut at sample precision with 6 ms fades at each join, so no click is heard."""
    x = decode_audio(plan["source"], SR, 2)
    F, fade, parts = plan["fps"], int(.006 * SR), []
    ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
    done = 0
    for i, (a, b) in enumerate(plan["segments"]):
        s = int(round(a / F * SR))
        done_f = sum(q - p for p, q in plan["segments"][:i + 1])
        n = int(round(done_f / F * SR)) - done      # cumulative rounding, so no drift builds up
        done += n
        y = x[s:s + n].astype(np.float32)
        if len(y) < n:
            y = np.pad(y, ((0, n - len(y)), (0, 0)))
        if n > 2 * fade:
            y[:fade] *= ramp
            y[-fade:] *= ramp[::-1]
        parts.append(y.astype(np.int16))
    if plan.get("hold_frames"):
        parts.append(motion.room_tone(x, int(round(plan["total_frames"] / F * SR)) - done))
    y = np.concatenate(parts)
    bed = decode_audio(music, SR, 2) if music else None
    if bed is None and plan.get("trilha") and style and style.get("motion", {}).get("music_auto"):
        import trilha                           # our own bed, made here: nothing is downloaded
        bed = trilha.make(len(y) / SR, plan["trilha"].get("tema"), plan["trilha"].get("semente", "trilha"))
        log(f"trilha: {plan['trilha'].get('descricao', 'própria')}")
    if style and plan.get("motion") and motion.on(style) or bed is not None:
        sounds = plan if plan.get("motion") and motion.on(style) else {**plan, "motion": {"sounds": []}}
        y = motion.mix(y, sounds, style, bed)
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes(y.tobytes())


def loudnorm(wav, a):
    base = f"loudnorm=I={a['lufs']}:TP={a['true_peak']}:LRA=11"
    err = run(["ffmpeg", "-hide_banner", "-i", wav, "-af", base + ":print_format=json", "-f", "null", "-"]).stderr
    m = json.loads(re.findall(r"\{[^{}]+\}", err.decode())[-1])
    if m["input_i"] in ("-inf", "inf") or float(m["input_i"]) < -65:
        return "anull"
    return (f"{base}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
            f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true,aresample={SR}")


def remix(plan, style, out):
    """Only a new sound under a finished video: the picture is copied as it is, and the voice is cut again by the plan that made it,
    with the effects and the music of the style. The same voice, the same instants, so nothing drifts from the picture."""
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        cut_audio(plan, wav, style, plan.get("music"))
        part = Path(out).with_name(f".{Path(out).stem}.{os.getpid()}.part{Path(out).suffix}")
        try:                            # the old file stays whole until the new one is ready, and links to it keep the old sound
            run(["ffmpeg", "-v", "error", "-y", "-i", out, "-i", wav, "-map", "0:v:0", "-map", "1:a", "-c:v", "copy",
                 "-af", loudnorm(wav, style["audio"]), "-c:a", "aac", "-b:a", "192k", "-ar", SR, "-movflags", "+faststart", part])
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)


def zoom_filter(scenes, tr, fps, W, H, punch_ms, kicks=("", "", ""), still=.42):
    """Sub-pixel zoom. ffmpeg counts 'on' from 1, so on-1 is the frame index."""
    n = "(on-1)"
    terms, k = [], max(1, int(round((tr["ms"] if tr["type"] == "zoom" else punch_ms) / 1000 * fps)))
    prev = None
    for s in scenes:
        a, b, z0, z1 = s["f0"], s["f1"], s["zoom_from"], s["zoom_to"]
        t = f"({z0}+{(z1 - z0) / max(1, b - a):.8f}*({n}-{a})"
        if tr["type"] == "zoom" and prev is not None:
            t += f"+{prev - z0:.4f}*pow(max(0,1-({n}-{a}+1)/{k}),3)"
        terms.append(f"between({n},{a},{b - 1})*{t})")
        prev = z1
    if kicks[0]:
        terms.append(kicks[0])
    if all(s["zoom_from"] == s["zoom_to"] == 1 for s in scenes) and not kicks[0]:
        return None
    m = f"(1-1/max(1,{'+'.join(terms)}))"
    dx, dy = (f"+({k})" if k else "" for k in kicks[1:])
    x0, y0 = f"W*.5*{m}{dx}", f"H*{still}*{m}{dy}"
    x1, y1 = f"W-W*.5*{m}{dx}", f"H-H*{1 - still:.3f}*{m}{dy}"
    return (f"perspective=x0='{x0}':y0='{y0}':x1='{x1}':y1='{y0}':x2='{x0}':y2='{y1}':x3='{x1}':y3='{y1}'"
            ":interpolation=cubic:sense=source:eval=frame")


GRADES = {
    "noite": "eq=brightness=-0.045:contrast=1.12:saturation=0.92,vignette=PI/5",
    "quente": "colorbalance=rm=.05:gm=.01:bm=-.05:rh=.03:bh=-.03,eq=contrast=1.04:saturation=1.06",
    "turquesa": "colorbalance=rs=-.08:gs=.02:bs=.07:rm=-.02:bm=.02:rh=.05:bh=-.04,eq=contrast=1.08:saturation=0.92",
    "pb": "hue=s=0,eq=contrast=1.14:brightness=-0.02",
}


def grade(plan, style):
    """Colour of the picture, before any text. The moments in black and white belong to the giant words of 'pb'."""
    if not motion.on(style):
        return []
    out = [GRADES[style["motion"]["grade"]]] if style["motion"].get("grade") else []
    mono = plan.get("motion", {}).get("mono", [])
    if mono:
        out.append("hue=s=0:enable='" + "+".join(f"between(t,{a},{b})" for a, b in mono) + "'")
    return out + ["format=yuv420p"] if out else []


def compose(source, sink, ass, plan, wav):
    """Runs the kinetic engine between the ffmpeg that cuts the picture and the one that encodes it."""
    voice = None
    if wav:
        with wave.open(str(wav)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)[:, 0]
        voice = kinetic.voice_of(x, SR, plan["fps"], plan["total_frames"])
    with tempfile.TemporaryFile() as e1, tempfile.TemporaryFile() as e2:
        a = subprocess.Popen([str(c) for c in source], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=e1)
        b = subprocess.Popen([str(c) for c in sink], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=e2)
        n, broken = 0, False
        try:
            n = kinetic.run(ass, a.stdout, b.stdin, voice)
        except BrokenPipeError:         # the encoder died, and its own message says why
            broken = True
        finally:
            a.stdout.close()
            try:
                b.stdin.close()
            except BrokenPipeError:
                broken = True
            codes = a.wait(), b.wait()
        if broken or n != plan["total_frames"] or codes[1]:
            e1.seek(0), e2.seek(0)
            raise RuntimeError(f"kinetic render stopped at frame {n} of {plan['total_frames']}: " + (e2.read() + e1.read()).decode("utf8", "replace")[-1200:])


def render(plan, ass, style, out, framing="crop", draft=False):
    info = probe(plan["source"])
    W, H = output_size(info, framing, style)
    F, tr = plan["fps"], style["transition"]
    sel = "+".join(f"between(n,{a},{b - 1})" for a, b in plan["segments"])
    # Some files end the picture before the sound, so the last frame is held. trim ends that endless hold.
    # round(): N/30/TB gives 122.99999 for N=123 and ffmpeg cuts it to 122. Then the end was marked one frame early and the last frame
    # was lost, so the render stopped one frame short of the plan (8Q C03, 1991 frames, 29/12/2026).
    chain = [f"fps={F}:start_time=0", "tpad=stop=-1:stop_mode=clone",
             f"trim=end_frame={plan['segments'][-1][1]}", f"select='{sel}'", f"setpts=round(N/({F})/TB)"]
    chain.append(f"fps={F}")            # again: setpts forgets the rate in ffmpeg 7, and the raw output would fall to 25 a second
    if plan.get("hold_frames"):         # the last picture stays while the closing phrase is read
        chain.append(f"tpad=stop={plan['hold_frames']}:stop_mode=clone")
    if framing == "blur" and info["width"] / info["height"] > .57:
        chain.append(f"split[a][b];[a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,"
                     f"crop={W // 4}:{H // 4},gblur=12,scale={W}:{H}[bg];[b]scale={W}:-2[fg];"
                     "[bg][fg]overlay=(W-w)/2:(H-h)/2")
    elif plan.get("reframe"):
        # 4:4:4 while cropping, because 4:2:0 only allows steps of two pixels and the movement would look rough.
        chain.append("REFRAME")
    else:
        chain.append(f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}")
    # HDR phone video is converted after the resize, since doing it in 4K takes many times longer.
    if info["transfer"] in ("arib-std-b67", "smpte2084"):
        chain.append("zscale=t=linear:npl=203,format=gbrpf32le,tonemap=hable:desat=0,"
                     "zscale=p=bt709:t=bt709:m=bt709:r=tv")
    chain.append("format=yuv420p")
    chain.append("setsar=1")
    z = zoom_filter(plan["scenes"], tr, F, W, H, style["rhythm"]["punch_in_ms"],
                    motion.camera_terms(plan, W) if motion.on(style) else ("", "", ""), plan.get("pivot_y", .42))
    if z:
        chain.append(z)
    if tr["type"] == "flash" and len(plan["scenes"]) > 1:
        k = max(2, int(round(tr["ms"] / 1000 * F)))
        e = "+".join(f"between(n,{s['f0']},{s['f0'] + k - 1})*.22*(1-(n-{s['f0']})/{k})" for s in plan["scenes"][1:])
        chain.append(f"eq=brightness='{e}':eval=frame")
    chain += grade(plan, style)
    gfx, closing = motion.graphics(ass) if plan.get("motion") and motion.on(style) else None, None
    kin = gfx and motion.kinetic_on(style) and kinetic.path_of(ass).is_file()
    if gfx and not kin:
        closing = plan["motion"]["closing"]
    q = lambda p: str(p).replace("\\", "/").replace(":", "\\:").replace("'", "")  # noqa: E731
    track = plan.get("reframe")
    with tempfile.TemporaryDirectory() as td:
        # Neutral file names keep quotes and accents in user paths away from the filter parser.
        tass = Path(td) / "c.ass"
        tass.write_bytes(Path(ass).read_bytes())
        fd = font_path(style).parent if font_path(style).parent != FONTS else FONTS
        if track:
            text, x, near = reframe.commands(track, plan, W, H, info)
            (Path(td) / "crop.txt").write_text(text)
            chain[chain.index("REFRAME")] = (f"format={'yuv444p10le' if info['transfer'] in ('arib-std-b67', 'smpte2084') else 'yuv444p'},sendcmd=f={q(Path(td) / 'crop.txt')},{near},"
                                             f"crop@face=w={W}:h={H}:x={x}:y=0")
        cmd = ["ffmpeg", "-v", "error", "-y", "-filter_threads", THREADS, "-i", plan["source"]]
        broll = plan.get("broll", [])
        if info["acodec"]:
            wav = Path(td) / "a.wav"
            cut_audio(plan, wav, style, plan.get("music"))
            cmd += ["-i", wav]
            tail = ["-map", "[v]", "-map", "1:a", "-af", loudnorm(wav, style["audio"]),
                    "-c:a", "aac", "-b:a", "192k", "-ar", SR]
        else:
            tail = ["-map", "[v]"]
        graph, label = f"[0:v:0]{','.join(chain)}", "base"
        first = 2 if info["acodec"] else 1
        for i, b in enumerate(broll):
            n = b["f1"] - b["f0"]
            cmd += (["-loop", 1, "-framerate", F] if b["media"] == "image" else []) + ["-t", f"{n / F + .5:.3f}", "-i", b["file"]]
            graph += (f"[{label}];[{first + i}:v:0]fps={F},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,"
                      f"format=yuv420p,trim=end_frame={n},setpts=round((N+{b['f0']})/({F})/TB)[b{i}];"
                      f"[{label}][b{i}]overlay=eof_action=pass:enable='between(n,{b['f0']},{b['f1'] - 1})'")
            label = f"o{i}"
        if closing:                     # blurred at a quarter of the size, which looks the same and costs little
            a, b = closing["start"], closing["end"]
            graph += (f"[{label}];[{label}]split[sharp][soft];[soft]scale={W // 8 * 2}:{H // 8 * 2},gblur=6:enable='between(t,{a},{b})',"
                      f"scale={W}:{H}:flags=bilinear,format=yuva420p,fade=t=in:st={a}:d=0.25:alpha=1[blur];"
                      f"[sharp][blur]overlay=enable='between(t,{a},{b})'")
        over = ""
        if gfx:
            tgfx = Path(td) / "m.ass"
            tgfx.write_bytes(gfx.read_bytes())
            over = f"ass={q(tgfx)}:fontsdir='{q(fd)}',"
        over += f"ass={q(tass)}:fontsdir='{q(fd)}',format=yuv420p[v]"
        if not kin:
            graph += "," + over
        part = Path(out).with_name(f".{Path(out).stem}.{os.getpid()}.part{Path(out).suffix}")
        if kin:                         # decode, draw on every frame in Python, encode: three processes in a row, no temporary video
            draw = [*cmd, "-filter_complex", graph + ",scale=in_color_matrix=bt709:in_range=tv,format=bgr24[raw]", "-map", "[raw]", "-an",
                    "-frames:v", plan["total_frames"], "-f", "rawvideo", "-"]
            snd = ["-i", Path(td) / "a.wav"] if info["acodec"] else []
            cmd = ["ffmpeg", "-v", "error", "-y", "-filter_threads", THREADS, "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", F, "-i", "-", *snd]
            graph = f"[0:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,{over}"
        cmd += ["-filter_complex", graph, *tail, "-frames:v", plan["total_frames"],
                "-r", F, "-c:v", "libx264", "-preset", "ultrafast" if draft else "medium", "-crf", 26 if draft else 18,
                "-profile:v", "high", "-threads", THREADS, "-x264-params", "rc-lookahead=20", "-colorspace", "bt709",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", part]
        log(f"rendering {W}x{H}, {plan['duration_s']} s")
        try:                            # nobody sees half a file, and an older render that is still closing cannot spoil this one
            if kin:
                compose(draw, cmd, ass, plan, Path(td) / "a.wav" if info["acodec"] else None)
            else:
                run(cmd)
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)
    return W, H


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan")
    ap.add_argument("ass")
    ap.add_argument("--style", default="escuro")
    ap.add_argument("--framing", choices=["crop", "blur"], default="crop")
    ap.add_argument("--draft", action="store_true", help="fast low quality preview")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    render(read_json(a.plan), a.ass, load_style(a.style), a.out, a.framing, a.draft)
    print(a.out)
