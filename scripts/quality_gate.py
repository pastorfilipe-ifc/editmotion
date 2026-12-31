#!/usr/bin/env python3
"""Watch the finished video and fail it with a list of fixes. Measures pixels and sound, not only the plan."""
import argparse
import difflib
import re
import statistics as st
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_env  # noqa: E402

setup_env.reexec()
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import dna  # noqa: E402
import kinetic  # noqa: E402
import motion  # noqa: E402
import readable  # noqa: E402
import reframe  # noqa: E402
from analyze_reference import detect_cuts, visual_changes  # noqa: E402
from build_captions import bad_breaks  # noqa: E402
from common import DEFAULTS, envelope_db, font_path, load_style, norm, probe, read_json, run, runs, write_json  # noqa: E402
from plan_edit import audible_breaths, refine_words  # noqa: E402
from transcribe import transcribe  # noqa: E402

BG = 128


def own_sounds(plan):
    """Stretches of the low sound that opens the closing card. The edit put it there, so it is not a breath."""
    return [{"start": s["t"], "end": s["t"] + .95} for s in (plan.get("motion") or {}).get("sounds", []) if s["kind"] == "deep"]


def ear(style):
    """What counts as an audible breath. A correction round lowers the threshold to cut more, and the check must not get stricter with it."""
    p = style["pauses"]
    return {**p, "silence_boost_db": 0, "breath_threshold_db": max(p["breath_threshold_db"], DEFAULTS["pauses"]["breath_threshold_db"])}


def overlay_frames(ass, style, W, H, times):
    """Render only the text at the given seconds, over flat gray, with the same libass and fonts as the video."""
    src = f"color=c=0x808080:s={W}x{H}:r=1:d={len(times)}"
    pts = "+".join(f"eq(N,{i})*{t:.5f}" for i, t in enumerate(times))
    with tempfile.TemporaryDirectory() as td:
        t = Path(td) / "c.ass"
        t.write_bytes(Path(ass).read_bytes())
        raw = run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", src, "-vf",
                   f"settb=1/90000,setpts='({pts})/TB',format=rgb24,ass={t}:fontsdir='{font_path(style).parent}'", "-fps_mode", "passthrough",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
    return np.frombuffer(raw, np.uint8)


def over(base, letters):
    """The letters of the kinetic engine over the flat gray of the checks, in RGB."""
    if letters is None:
        return base
    a = letters[:, :, 3:].astype(np.float32) / 255
    return np.clip(base * (1 - a) + letters[:, :, 2::-1], 0, 255).astype(np.uint8)


def alive(stage, ass, style, W, H, F, ev):
    """[(event, changes along it)]. The same measure for both engines, on flat gray, so the movement of the speaker does not count."""
    if stage:
        return [({"kind": i["kind"], "start": i["start"], "text": " ".join(x["text"] for x in i["lines"])}, v) for i, v in stage.moving()]
    res = []
    for e in [e for e in ev if e["kind"] in ("hook", "emphasis", "card", "closing")]:
        fs = np.linspace(e["start"] * F + 2, max(e["start"] * F + 2, e["end"] * F - 4), 7).astype(int)
        ts = [t for f in fs for t in (f / F, (f + 2) / F)]
        pic = [overlay_frames(x, style, W, H, ts).reshape(-1, H, W, 3)[:, ::max(1, W // 180), ::max(1, W // 180)].astype(np.int16) for x in (motion.graphics(ass), ass)]
        both = np.where(np.abs(pic[1] - BG).max(3, keepdims=True) > 14, pic[1], pic[0])
        res.append((e, [kinetic.change(both[2 * i], both[2 * i + 1], BG) for i in range(len(fs))]))
    return res


def landed(items, t, fly=.45):
    """True when there are kinetic letters on screen and none is flying in. In a closing each word has its own turn ('at'), and all of them stay
    until the end, so a word skipped while it flies is always measured after it lands."""
    on = [it for it in items if it["start"] <= t <= it["end"]]
    return any(it["start"] + .75 <= t <= it["end"] - .35 for it in on) and not any(
        a <= t < a + fly for it in on for ln in it.get("lines", []) for a in ln.get("at") or [])


def cover_check(path):
    """The automatic cover beside the MP4: it exists, is 9:16 and still reads as a thumbnail (user rule, 2026-12-29)."""
    p = Path(path) if path else None
    if not p or not p.is_file() or not p.stat().st_size:
        return {"id": "cover", "status": "fail",
                "detail": f"sem capa: {p.name if p else 'capa.jpg'} não existe ao lado do vídeo. Toda edição entrega capa.jpg com o rosto de frente e o título do gancho."}
    try:
        im = Image.open(p).convert("L")
        im.load()
    except Exception as e:
        return {"id": "cover", "status": "fail", "detail": f"capa ilegível, não abre como imagem: {str(e)[:80]}"}
    W, H = im.size
    thumb = np.asarray(im.resize((180, max(1, round(180 * H / W)))), dtype=np.float32)
    spread = float(thumb.std())
    far = float((np.abs(thumb - np.median(thumb)) > 40).mean())
    ok = abs(W / H - 9 / 16) < .03 and W >= 360 and spread > 18 and far > .02
    return {"id": "cover", "status": "ok" if ok else "fail",
            "detail": f"capa {p.name} {W}x{H}, contraste em miniatura {spread:.0f}, {100 * far:.0f}% dos pixels longe do fundo"
                      + ("" if ok else ". Precisa ser 9:16, com rosto inteiro e título legível em miniatura.")}


def gate(video, plan, ass, layout, style, frames_dir=None, words_out=None, lang="pt", model="auto",
         glossary="", retranscribe=True, cover=None, hook_required=None):
    info, checks = probe(video), []
    W, H, F, dur = info["width"], info["height"], plan["fps"], plan["duration_s"]
    moving = plan.get("motion") if motion.on(style) else None

    kin = kinetic.Stage(read_json(kinetic.path_of(ass)), matte=False) if moving and motion.kinetic_on(style) and kinetic.path_of(ass).is_file() else None

    def add(cid, ok, detail, fix=None, warn=False):
        checks.append({"id": cid, "status": "ok" if ok else "warn" if warn else "fail", "detail": detail,
                       **({"fix": fix} if fix and not ok else {})})

    add("resolution", [W, H] == [layout["width"], layout["height"]] and abs(W / H - 9 / 16) < .01, f"{W}x{H}")
    add("codec", info["vcodec"] == "h264" and info["pix_fmt"] == "yuv420p", f"{info['vcodec']} {info['pix_fmt']}")
    add("duration", abs(info["duration"] - dur) < .15, f"{info['duration']:.2f} s, planned {dur:.2f} s")

    # 1. Text inside the safe area, measured on rendered pixels at 5 fps.
    ev = layout["events"]
    x0, y0, x1, y1 = layout["safe_px"]
    if ev:
        w2, h2 = W // 4 * 2, H // 4 * 2
        size, bad, box = w2 * h2 * 3, [], None
        step = 60       # seconds per chunk, so memory stays flat on long videos
        for t0 in range(0, int(dur) + 1, step):
            n = min(step, dur - t0)
            if n <= .2:
                break
            vf = f"scale={w2}:{h2}"
            src_vf = f"setpts=PTS+{t0}/TB," if t0 else ""
            with tempfile.TemporaryDirectory() as td:
                t = Path(td) / "c.ass"
                t.write_bytes(Path(ass).read_bytes())
                fr = frames_iter_lavfi(f"color=c=0x808080:s={W}x{H}:r=5:d={n}",
                                       f"{src_vf}format=rgb24,ass={t}:fontsdir='{font_path(style).parent}',{vf}",
                                       size, (h2, w2, 3))
                for i, f in enumerate(fr):
                    t = t0 + i / 5              # letters fly in and out on purpose, so they are measured once they have landed
                    if kin and landed(kin.s["items"], t):
                        f = over(f, cv2.resize(x, (w2, h2), interpolation=cv2.INTER_AREA) if (x := kin.letters(int(t * F))) is not None else None)
                    m = np.abs(f.astype(np.int16) - BG).max(axis=2) > 24
                    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
                    if not len(ys):
                        continue
                    b = [xs[0] * W / w2, ys[0] * H / h2, (xs[-1] + 1) * W / w2, (ys[-1] + 1) * H / h2]
                    box = b if box is None else [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
                    if b[0] < x0 - 3 or b[1] < y0 - 3 or b[2] > x1 + 3 or b[3] > y1 + 3:
                        bad.append(round(t0 + i / 5, 1))
        add("text_in_safe_area", box is not None and not bad,
            f"text pixels span x {box[0]:.0f}-{box[2]:.0f}, y {box[1]:.0f}-{box[3]:.0f}, allowed x {x0:.0f}-{x1:.0f}, "
            f"y {y0:.0f}-{y1:.0f}" + (f", outside at {bad[:8]} s" if bad else "") if box else "no text pixels rendered",
            {"text_scale": .88})

        # 2. The captions really are in the picture at the planned times.
        caps = [e for e in ev if e["kind"] == "caption"]
        pick = caps[:: max(1, len(caps) // 8)][:9]
        cards = [e for e in ev if e["kind"] in ("hook", "emphasis", "card", "closing", "lower_third")] if moving else []
        whole = cards[:: max(1, len(cards) // 6)][:7] + [e for e in cards if e["kind"] == "closing"]
        # The most stable instant of each caption, away from colour changes, pops and fades of any text.
        edges = [w["start"] + layout.get("offset_s", 0) for w in plan["words"]] + [e[k] for e in ev for k in ("start", "end")]

        def steady(e):
            ts = [e["start"] + (e["end"] - e["start"]) * k / 20 for k in range(3, 18)]
            return max(ts, key=lambda t: min(abs(t - x) for x in edges))
        # A card is read in the middle of its time, and the closing phrase once it is complete.
        when = {id(e): (max(e["full_from"] + .2, e["end"] - .3) if "full_from" in e else (e["start"] + e["end"]) / 2) for e in whole}
        fs = sorted({min(plan["total_frames"] - 1, int(t * F)) for t in [steady(e) for e in pick] + list(when.values())})
        sel = "select='" + "+".join(f"eq(n\\,{f})" for f in fs) + "'"
        ov = overlay_frames(ass, style, W, H, [f / F for f in fs]).reshape(-1, H, W, 3)
        if kin:
            ov = np.stack([over(o, kin.letters(f)) for f, o in zip(fs, ov)])
        raw = run(["ffmpeg", "-v", "error", "-i", video, "-an", "-vf", sel, "-fps_mode", "passthrough", "-f",
                   "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
        got = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
        miss = []
        for f, o, g in zip(fs, ov, got):
            m = np.abs(o.astype(np.int16) - BG).max(axis=2) > 60
            core = m & np.roll(m, 2, 0) & np.roll(m, -2, 0) & np.roll(m, 2, 1) & np.roll(m, -2, 1)
            err = np.abs(o[core].astype(np.int16) - g[core]).mean(axis=1) if core.any() else np.array([255])
            if (err < 45).mean() < .8:
                miss.append(round(f / F, 2))
        add("captions_visible", not miss and len(got) == len(fs),
            f"{len(fs) - len(miss)} of {len(fs)} sampled {'captions and cards' if moving else 'captions'} found in the picture" + (f", missing at {miss} s" if miss else ""))
        # Rule of the user (2026-12-23): never light letters on a light ground nor dark on dark, not even while they move.
        seen_ = readable.check(video, plan, ass, layout, style, kin, W, H, F, font_path(style).parent, frames_dir and Path(frames_dir) / "contraste")
        weak = readable.bad_moments(seen_)
        add("text_contrast", len(weak) <= .01 * len(seen_), f"letters can be read in {len(seen_) - len(weak)} of {len(seen_)} frames looked at"
            + (f", weak at {[t for t, *_ in weak][:10]} s" if weak else ""))
        if frames_dir:
            Path(frames_dir).mkdir(parents=True, exist_ok=True)
            for old in Path(frames_dir).glob("frame_*s.jpg"):      # pictures of an earlier round would mislead the review
                old.unlink()
            for f, g in list(zip(fs, got))[:: 1 if moving else max(1, len(fs) // 4)]:
                Image.fromarray(g).save(Path(frames_dir) / f"frame_{f / F:06.2f}s.jpg", quality=88)
        texts = [e["plain"] for e in caps]
        broken = bad_breaks(texts, style["caption"]["words_per_page"], motion.cenas.is_cenas(style))
        short = [round(e["start"], 1) for e in caps if e["end"] - e["start"] < .5]
        add("caption_breaks", not broken and len(short) <= .1 * len(caps), f"{len(caps)} pages, {len(broken)} with a loose word or a weak ending"
            + (f": {broken[:4]}" if broken else "") + f", {len(short)} under 0.5 s", warn=True)
        small = min([100 * e["size_px"] / W for e in caps if len(e["text"].split()) > 1] or [99])
        add("caption_size", small >= style["caption"]["min_width_pct"] - .3, f"smallest letter is {small:.1f}% of the width" if small < 99 else "single words only")
    elif plan["words"] and style["caption"]["enabled"]:
        add("captions_visible", False, "speech exists but no caption was produced")

    hook = next((e for e in ev if e["kind"] == "hook"), None)
    if plan["emphasis"] and style["emphasis"]["enabled"]:
        drawn = [e["text"] for e in ev if e["kind"] == "emphasis"]
        under = [m["text"] for m in plan["emphasis"] if hook and m["start"] < hook["end"]]
        lost = len(plan["emphasis"]) - len(drawn) - len(under)
        add("emphasis_shown", lost <= 0, f"{len(drawn)} of {len(plan['emphasis'])} animated words on screen"
            + (f", {', '.join(under)} left out while the title is on" if under else "") + (f", {lost} without a free place" if lost > 0 else ""), warn=True)
    if (style.get("hook") or {}).get("text"):
        o = overlay_frames(ass, style, W, H, [0.0]).reshape(H, W, 3)
        o = over(o, kin.letters(0)) if kin else o
        x, y, x2, y2 = (int(v) for v in hook["bbox"]) if hook else (0, 0, 1, 1)
        add("hook_first_frame", bool(hook) and (np.abs(o[y:y2, x:x2].astype(np.int16) - BG).max(axis=2) > 60).mean() > .05,
            "the hook is on frame 0" if hook else "sem gancho no primeiro quadro: não houve lugar livre para o título")
        if hook and kin:
            add("hook_size", hook["size_px"] >= .065 * W, f"smallest line of the hook {100 * hook['size_px'] / W:.1f}% of the width, at least 6.5% wanted", warn=True)
    elif hook_required is not False and plan["words"] and style["caption"]["enabled"]:
        # Hook-opening rule (user, 2026-12-29): frame 0 carries the climax phrase or the promise, no warm-up.
        add("hook_first_frame", False,
            "sem gancho no primeiro quadro: os primeiros 3 segundos precisam da frase do clímax ou da promessa em texto grande, "
            "sem apresentação pessoal. Escolha uma das 3 versões do plano e passe com --hook, ou --hook off só a pedido do usuário.")
    if cover is not None:
        checks.append(cover_check(cover))

    # Faces: never cut by the crop, never under a caption. Only the frames where the source shows a face count.
    seen = []
    if plan.get("face_zone") or plan.get("reframe"):
        broll = [(b["f0"] / F, b["f1"] / F) for b in plan.get("broll", [])]
        if moving:                              # the speaker is behind these on purpose
            broll += [(c["start"] - .1, c["end"] + .1) for c in moving["cards"] + moving.get("covers", []) + ([moving["closing"]] if moving["closing"] else [])]
        found = [f for f in reframe.detect(video, info, fps=3) if not any(a <= f[0] < b for a, b in broll)]
        seen = [f for f in found if f[1] is not None]
        if plan.get("reframe"):
            whole = [f for f in seen if f[1] > -.002 and f[1] + f[3] < 1.002]
            add("face_in_frame", len(seen) >= .5 * len(found) and len(whole) >= .97 * len(seen),
                f"face whole in {len(whole)} of {len(seen)} samples with a face, {len(found)} samples in all", warn=True)
        hit = 0
        for t, x, y, w, h, _ in seen:
            for e in ev:
                bx = e["bbox"]
                if (moving or e["kind"] != "emphasis") and not e.get("depth") and e["start"] <= t < e["end"]:
                    ow = min(bx[2], (x + w) * W) - max(bx[0], x * W)
                    oh = min(bx[3], (y + h) * H) - max(bx[1], y * H)
                    if ow > 0 and oh > .12 * h * H:
                        hit += 1
                        break
        add("caption_off_face", hit <= .1 * max(1, len(seen)), f"captions touch the face in {hit} of {len(seen)} samples", warn=True)

    if moving and moving.get("boards") is not None:
        # The paper stage has its own promises: big boards, the whole face under the seam, caption on the seam.
        boards = [e for e in ev if e["kind"] == "board"]
        climax = moving["palco"]["climax_start"]
        small = [e for e in boards if e["size_px"] < .042 * W or e["end"] - e["start"] < 1.2
                 or e["bbox"][3] > .415 * H or e["bbox"][1] < .14 * H]
        add("palco_board", (bool(boards) or moving["palco"].get("boards_off")) and not small,
            f"{len(boards)} boards, smallest text {min([100 * e['size_px'] / W for e in boards] or [0]):.1f}% of the width"
            + (", too small or out of the paper: " + ", ".join(e["text"][:24] for e in small) if small else
               ", none drawn" if not boards and not moving["palco"].get("boards_off") else ""))
        caps = [e for e in ev if e["kind"] == "caption" and e["start"] < climax - .3]
        seam = [50 * (e["bbox"][1] + e["bbox"][3]) / H for e in caps]
        over_board = [e for e in caps for b in boards
                      if e["start"] < b["end"] and b["start"] < e["end"] and e["bbox"][1] < b["bbox"][3] - 2]
        add("palco_caption_seam", bool(caps) and 42 <= st.median(seam) <= 47 and not over_board,
            f"caption centred at {st.median(seam):.1f}% of the height on the seam" if caps else "no caption before the climax")
        stage_faces = [f for f in seen if f[0] < climax - .5]
        whole = [f for f in stage_faces if f[1] >= 0 and f[1] + f[3] <= 1.0 and f[2] >= .50 and f[2] + f[4] <= 1.0]
        add("palco_face", len(stage_faces) >= 3 and len(whole) >= .8 * len(stage_faces),
            f"face whole and below the seam in {len(whole)} of {len(stage_faces)} samples on the stage",
            warn=len(stage_faces) < 3)
        cl_ev = next((e for e in ev if e["kind"] == "closing"), None)
        climax_faces = [f for f in seen if f[0] > climax + .6]
        covered = [f for f in climax_faces if cl_ev and f[2] * H < cl_ev["bbox"][3] - 4]
        add("palco_climax_face", not climax_faces or len(covered) <= .2 * len(climax_faces),
            f"central phrase above the face in {len(climax_faces) - len(covered)} of {len(climax_faces)} climax samples",
            warn=not climax_faces)

    if moving and moving.get("cenas") and kin:
        # The scene families: his head is whole, under the lines and over the caption, and no line needs its outline to be read.
        sc, caps = kin.s["cenas"]["scenes"], [e for e in ev if e["kind"] == "caption"]
        him = [(f, s) for f in seen for s in sc if s["start"] + .3 <= f[0] < s["end"] - .25 and s["kind"] in ("rosto", "segue", "janela")]
        bad_ = [round(f[0], 1) for f, s in him if f[1] < 0 or f[1] + f[3] > 1 or (f[2] - .22 * f[4]) * H < s["box"][3] - 2 or any(e["start"] <= f[0] < e["end"] and (f[2] + .94 * f[4]) * H > e["bbox"][1] for e in caps)]
        add("cenas_face", len(him) >= 3 and len(bad_) <= .08 * len(him), f"head whole, below the lines and above the caption in {len(him) - len(bad_)} of {len(him)} samples" + (f", not at {bad_[:8]} s" if bad_ else ""))
        flat = kin.quadro.bare_contrast()
        add("cenas_contrast", min(flat.values(), default=9) >= 3, "letters against the bare ground, without outline: at least " + f"{min(flat.values(), default=9):.1f}:1")
        long = [s for s in sc if s["end"] - s["start"] > 5.5]
        add("cenas_rhythm", not long, f"{len(sc)} scenes, the longest {max(s['end'] - s['start'] for s in sc):.1f} s", warn=True)

    if moving:
        cover = sum(c["end"] - c["start"] for c in moving["cards"] + moving.get("covers", []) if c.get("look") != "recorte")   # the cut-out keeps him on the screen
        zoom = max(max(s["zoom_from"], s["zoom_to"]) for s in plan["scenes"]) + max([k["zoom"] for k in moving["kicks"]] or [0])
        shake = max([k["shake"] for k in moving["kicks"]] or [0])
        marks = sorted([k["f"] / F for k in moving["kicks"]] + [c["start"] for c in moving["cards"]])
        rush = max([sum(a <= t < a + 5 for t in marks) for a in marks] or [0])
        close = moving.get("macros", [])
        add("motion_comfort", zoom <= 1.35 and shake <= .02 and cover <= (.5 if moving.get("cenas") else .3) * dur and rush <= 5 and len(close) <= max(1, dur / 12) and all(b - a <= .7 for a, b in close),
            f"{len(close)} extreme closes, " * bool(kin) + f"zoom up to {zoom:.2f}, shake {100 * shake:.1f}% of the width, cards hide the speaker {cover:.1f} s, at most {rush} hits in 5 s", warn=True)
        live = alive(kin, ass, style, W, H, F, ev)
        if live:                                # a moment is still when most of the time nothing drawn in it changes
            still = [e for e, v in live if sum(x >= .03 for x in v) < .7 * len(v)]
            add("motion_alive", len(still) <= .2 * len(live), f"{len(live) - len(still)} of {len(live)} graphic moments keep moving, median change "
                f"{100 * st.median(x for _, v in live for x in v):.0f}% of the drawn pixels" + (", still: " + ", ".join(f"{e['kind']} {e['text'][:24]}" for e in still[:6]) if still else ""),
                warn=not kin)
        cl = next((e for e in ev if e["kind"] == "closing"), None)
        if moving["closing"]:
            stay = cl["end"] - cl["full_from"] if cl else 0
            add("closing_readable", bool(cl) and stay >= .6 and cl["size_px"] >= .07 * W, f"the whole phrase stays {stay:.1f} s" if cl else "not drawn", warn=True)

    # 3 and 4. Sound, and the words heard again.
    sound, lufs = listen(video, plan, style, layout.get("offset_s", 0), words_out, lang, model, glossary, retranscribe, info)
    checks += sound
    # 5. Against the reference, number by number. A difference is information, so it never fails the video.
    rows = []
    if style.get("reference_dna"):
        cuts = dna.merge_times(detect_cuts(video, info["duration"]), dna.jump_cuts(video, info), gap=.3)
        beats = sorted(cuts + [t for t in visual_changes(video) if all(abs(t - c) > .6 for c in cuts)])
        caps = [e for e in ev if e["kind"] == "caption"]
        letters = [x for e in caps for x in e["text"] if x.isalpha()]
        y = {"center_y_pct": round(50 * st.median(e["bbox"][1] + e["bbox"][3] for e in caps) / H, 1)} if caps else None
        got = dna.measure(info, beats, plan["words"], y, round(st.median(len(e["text"].split()) for e in caps)) if caps else None,
                          lufs if info["acodec"] else None,
                          {"caps_pct": round(100 * sum(x.isupper() for x in letters) / max(1, len(letters)))})
        rows = dna.compare(style["reference_dna"], got)
        n = {v: sum(r["verdict"] == v for r in rows) for v in ("match", "close", "off")}
        add("reference_match", n["off"] <= n["match"] + n["close"], f"{n['match']} match, {n['close']} close, {n['off']} off"
            + (": " + ", ".join(r["label"] for r in rows if r["verdict"] == "off") if n["off"] else ""), warn=True)
    fails = [c for c in checks if c["status"] == "fail"]
    return {"video": str(video), "passed": not fails, "failed": [c["id"] for c in fails],
            "warnings": [c["id"] for c in checks if c["status"] == "warn"], "checks": checks, "reference_comparison": rows}


SOUND = ("audio_present", "loudness", "long_pauses", "edge_silence", "audible_breaths", "speech_intact", "caption_sync")


def voice_env(plan, video):
    """Level of the voice alone, cut by the same plan. Pauses and breaths belong to the voice: the effects and the music under it
    (design rule) would fill every silence of the finished sound. Without any of them it is the finished sound itself."""
    if not (plan.get("trilha") or plan.get("music") or (plan.get("motion") or {}).get("sounds")) or not Path(plan["source"]).is_file():
        return envelope_db(video)
    import render                               # here, because render loads the kinetic engine
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "voz.wav"
        render.cut_audio({**plan, "trilha": None, "music": None}, wav)     # no style: no effects and no music
        return envelope_db(str(wav))


def listen(video, plan, style, offset=0.0, words_out=None, lang="pt", model="auto", glossary="", retranscribe=True, info=None):
    """The checks of the sound ([check], LUFS): level of the finished sound, pauses and breaths of the voice,
    and the words heard again in the finished sound, against the captions moved by 'offset'."""
    info, checks, lufs = info or probe(video), [], None
    F, dur = plan["fps"], plan["duration_s"]

    def add(cid, ok, detail, fix=None, warn=False):
        checks.append({"id": cid, "status": "ok" if ok else "warn" if warn else "fail", "detail": detail,
                       **({"fix": fix} if fix and not ok else {})})

    add("audio_present", bool(info["acodec"]) or not probe(plan["source"])["acodec"], str(info["acodec"]))
    env = voice_env(plan, video) if plan["words"] and info["acodec"] else None
    if info["acodec"]:
        err = run(["ffmpeg", "-hide_banner", "-i", video, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr.decode()
        tail = err[err.rfind("Summary"):]
        lufs = float(re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", tail).group(1))
        peak = float(re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", tail).group(1))
        want = style["audio"]["lufs"]
        add("loudness", abs(lufs - want) <= 1.5 and peak <= -.5, f"{lufs} LUFS (target {want}), true peak {peak} dBFS",
            {"lufs_shift": round(want - lufs, 1)} if np.isfinite(lufs) else None, warn=not np.isfinite(lufs))
        if plan["words"]:
            lv = plan["audio_levels"]
            sp = np.zeros(len(env), bool)
            for w in plan["words"]:
                sp[int(w["start"] * 100): int(w["end"] * 100) + 1] = True
            if lv.get("silence_reliable") and sp.any():
                thr = float(np.percentile(env[sp], 85)) - (lv["speech_db"] - lv["silence_threshold_db"]) \
                    - style["pauses"].get("silence_boost_db", 0)
                sil = [(a / 100, b / 100) for a, b in runs(env < thr)]
                lim = max(style["pauses"]["max_pause_ms"], style["pauses"]["keep_pause_ms"] + 60) / 1000 + .15
                long = [(float(a), round(float(b - a), 2)) for a, b in sil if b - a > lim and a > .02 and b < dur - .05 - plan.get("hold_frames", 0) / F]
                add("long_pauses", not long, f"longest inner silence {max([b - a for a, b in sil if a > .02 and b < dur - .05] or [0]):.2f} s, "
                    f"limit {lim:.2f} s" + (f", at {long[:8]}" if long else ""), {"max_pause_ms": -90, "silence_boost_db": 6})
                head = next((b for a, b in sil if a <= .02), 0)
                end = next((round(dur - a, 2) for a, b in sil if b >= dur - .05), 0)
                end = round(max(0, end - plan.get("hold_frames", 0) / F), 2)        # the final hold is there on purpose
                add("edge_silence", head <= .35 and end <= .5, f"start {head:.2f} s, end {end:.2f} s", {"silence_boost_db": 6})
            else:
                add("long_pauses", False, "music or noise hides the silences, so pauses were judged by word timing only", warn=True)

    # Listen again: do captions match what is actually heard, with the music under it, and did a cut eat any word?
    if plan["words"] and info["acodec"] and retranscribe:
        out = words_out or str(Path(tempfile.mkdtemp()) / "check.json")
        transcribe(video, out, model, lang, glossary)
        ps = ear(style)
        heard = refine_words(read_json(out)["words"], env, ps)
        br = audible_breaths(heard, env, ps, plan["words"] + own_sounds(plan)) if heard else []
        add("audible_breaths", not br, f"{len(br)} left" + (f", at {br[:8]}" if br else ""),
            {"breath_threshold_db": -4, "silence_boost_db": 6})
        a, b = [norm(w["text"]) for w in plan["words"]], [norm(w["text"]) for w in heard]
        pairs = [(m.a + i, m.b + i) for m in difflib.SequenceMatcher(None, a, b, False).get_matching_blocks() for i in range(m.size)]
        ratio = len(pairs) / len(a)
        add("speech_intact", ratio >= .8, f"{len(pairs)} of {len(a)} words heard again in the result", {"margins_ms": 60})
        if len(pairs) >= 5:
            d = [plan["words"][i]["start"] + offset - heard[j]["start"] for i, j in pairs]
            med, p90 = st.median(d), sorted(abs(x) for x in d)[int(.9 * (len(d) - 1))]
            add("caption_sync", abs(med) <= .12 and p90 <= .35, f"median offset {med * 1000:+.0f} ms, 90% within {p90 * 1000:.0f} ms",
                {"offset_s": round(-med, 3)})
        else:
            add("caption_sync", False, "too few words matched to measure", warn=True)
    return checks, lufs


def frames_iter_lavfi(src, vf, size, shape):
    import subprocess
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", src, "-vf", vf, "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    try:
        while len(b := p.stdout.read(size)) == size:
            yield np.frombuffer(b, np.uint8).reshape(shape)
    finally:
        p.stdout.close()
        p.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--work", required=True, help="the .edit folder with plan.json, captions.ass and style.json")
    ap.add_argument("--lang", default="pt")
    ap.add_argument("--no-retranscribe", action="store_true")
    a = ap.parse_args()
    k = Path(a.work)
    capa = Path(a.video).with_name("capa.jpg")
    r = gate(a.video, read_json(k / "plan.json"), k / "captions.ass", read_json(k / "captions.layout.json"),
             load_style(k / "style.json"), k / "frames", lang=a.lang, retranscribe=not a.no_retranscribe,
             cover=capa if capa.is_file() else Path(a.video).with_suffix(".jpg"))
    write_json(k / "gate.json", r)
    for c in r["checks"]:
        print(f"{c['status']:5} {c['id']}: {c['detail']}")
    sys.exit(0 if r["passed"] else 1)
