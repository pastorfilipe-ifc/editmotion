#!/usr/bin/env python3
"""Edit one or many videos in a style: cut pauses, caption word by word, animate, render, check, fix."""
import argparse
import copy
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_env  # noqa: E402

setup_env.reexec()
import broll  # noqa: E402
import burned  # noqa: E402
import dna  # noqa: E402
import build_captions  # noqa: E402
import edl as EDL  # noqa: E402
import extras  # noqa: E402
import meaning  # noqa: E402
import motion  # noqa: E402
import plan_edit  # noqa: E402
import recipes  # noqa: E402
import reframe  # noqa: E402
import rules  # noqa: E402
import speech_edit  # noqa: E402
import trilha  # noqa: E402
import voice_only  # noqa: E402
import wording  # noqa: E402
from analyze_reference import analyze, detect_caption, detect_cuts  # noqa: E402
from common import DEFAULTS, PROFILES, legible, load_style, log, probe, read_json, set_param, write_json  # noqa: E402
from quality_gate import SOUND, gate, listen  # noqa: E402
from render import output_size, remix, render  # noqa: E402
from transcribe import transcribe  # noqa: E402

STOPPED_BURNED = 4              # exit code: the source already has captions and nobody chose what to do
VIDEO = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
SOUND_KEYS = ("sounds_trim_db", "music_auto", "music_db", "music_duck", "music_fade_in_s", "music_fade_out_s")


def avoid_existing_text(video, info, style, notes):
    """When the source already has burned captions, put ours where they are not."""
    if motion.palco.is_palco(style) or motion.cenas.is_cenas(style):
        return                      # the caption lives on the seam of the paper stage, by design
    cap = detect_caption(video, info, fps=2)
    if not cap or cap["confidence"] < .6 or len(cap["pages"]) < info["duration"] / 6:
        return
    a, b = cap["band_top_pct"] - 1, cap["band_bottom_pct"] + 1
    if dna.text_in_band(video, info, a, b) is False:    # shelves, clothes and leaves look like text to the band detector
        return
    style["avoid_bands"] = style["text_bands"] = [[a, b]]
    y, half = style["caption"]["center_y_pct"], style["caption"]["size_pct"] * 1.3
    if y + half > a and y - half < b:
        s = style["safe_area"]
        opts = [c for c in (58, 52, 46, 40, 34, 28, 22)
                if 100 * s["top"] <= c - half and c + half <= 100 * (1 - s["bottom"]) and (c - half >= b or c + half <= a)]
        if opts:
            style["caption"]["center_y_pct"] = opts[0]
            notes.append(f"O vídeo já tem legenda própria entre {a + 1:.0f}% e {b - 1:.0f}% da altura, "
                         f"então a nova foi de {y}% para {opts[0]}%.")
            return
    notes.append(f"O vídeo parece já ter legenda própria entre {a + 1:.0f}% e {b - 1:.0f}% da altura.")


def find_burned(video, info, words):
    """Captions already in the picture, or None. Without the OCR the band estimate is all there is, and it errs on the safe side."""
    if dna.ocr_engine():
        got = burned.detect(video, info, words)
        return got if got and got["sure"] else None
    cap = detect_caption(video, info, fps=2)
    if not words or not cap or cap["confidence"] < .6 or len(cap["pages"]) < info["duration"] / 6:
        return None
    return {**{k: cap[k] for k in ("band_top_pct", "band_bottom_pct", "confidence")}, "sure": True, "examples": [], "method": "band"}


def only_cuts(style):
    """Cuts and sound only. A zoom would push the captions that are already in the picture out of the frame."""
    style["caption"]["enabled"] = style["emphasis"]["enabled"] = False
    style["rhythm"].update(punch_in_zoom=1.0, drift_zoom=0.0)
    style["transition"]["type"] = "cut"
    style["motion"]["enabled"] = False


def choose_captions(edl, a, info):
    """Settle what happens to the captions. New ones over burned ones only when somebody asked for that."""
    if a.no_captions:
        edl["captions_mode"] = "none"
        only_cuts(edl["style"])
        edl["style"]["hook"]["text"] = None
        about = ("A letra", "Letra escura", "A cor de", "A legenda foi")       # nothing to say about captions that will not exist
        edl["notes"] = [n for n in edl["notes"] if not n.startswith(about)]
    elif edl["burned"] and a.force_captions:
        edl["captions_mode"] = "forced"
        if edl["burned"]["method"] == "ocr" and not edl["burned"].get("read"):
            log("reading the burned captions to check the transcript")
            read = burned.read(edl["source"], info, edl["burned"])
            edl["burned"]["read"] = " ".join(x["text"] for x in read)
            correct(edl, wording.from_burned(edl["words"], read, edl["glossary"].split(", ")))
        b = edl["burned"]
        edl["style"]["text_bands"] = [[b["band_top_pct"] - 1, b["band_bottom_pct"] + 1]]
        edl["style"]["avoid_bands"] = [[b["band_top_pct"] - 1, b["band_bottom_pct"] + 1]]
        edl["notes"].append(f"Legenda nova feita a pedido, com a original ainda visível entre {b['band_top_pct']:.0f}% e {b['band_bottom_pct']:.0f}% da altura.")
    else:
        edl["captions_mode"] = "undecided" if edl["burned"] else "new"


def correct(edl, edits):
    """Apply corrections to the words and keep the decisions pointing at the same speech."""
    edl["words"], where, done = wording.splice(edl["words"], edits)
    wording.remap(edl["decisions"], where)
    edl["fixes"] += done
    edl["doubts"] = wording.doubts(edl["words"], edl["glossary"].split(", "))


def choose_message(edl, a):
    """Title and animated words. 'suggested' means that nobody who understands the message has chosen yet."""
    ch, hook = edl["choices"], edl["style"]["hook"]
    if edl["captions_mode"] == "none":
        if a.hook and a.hook not in ("auto", "off"):    # a title over burned captions only when it was written on purpose
            hook["text"], ch["hook"] = a.hook, "chosen"
        return
    if a.emphasis:
        ch["emphasis"] = "chosen"
        if a.emphasis == "off":
            edl["style"]["emphasis"]["enabled"] = False
        else:
            edl["emphasis_words"] = [] if a.emphasis == "auto" else [x for x in a.emphasis.split(",") if x.strip()]
    if a.hook:
        ch["hook"] = "chosen"
        hook["text"] = {"off": None, "auto": edl.get("hook_suggestion")}.get(a.hook, a.hook)


def apply_fixes(report, style, state):
    """Turn failed checks into parameter changes. Returns a readable list of what changed."""
    done, seen = [], set()
    for c in report["checks"]:
        for k, v in (c.get("fix") or {}).items() if c["status"] == "fail" else []:
            if k in seen:                   # two checks may ask for the same change
                continue
            seen.add(k)
            p = style["pauses"]
            if k == "text_scale":
                style["caption"]["size_pct"] *= v
                style["emphasis"]["size_pct"] *= v
            elif k == "max_pause_ms":
                p[k] = max(180, p[k] + v)
            elif k in ("silence_boost_db", "breath_threshold_db"):
                p[k] += v
            elif k == "margins_ms":
                p["margin_before_ms"] += v
                p["margin_after_ms"] += v
                p["breath_threshold_db"] = 0
            elif k == "lufs_shift":
                style["audio"]["lufs"] += v
            elif k == "offset_s":
                state["offset"] += v
            done.append(f"{c['id']}: {k} {v:+}")
    return done


def place_captions(style, info, zone, notes):
    """Move the captions when they would cover the speaker's face."""
    if motion.palco.is_palco(style) or motion.cenas.is_cenas(style):
        return                      # on the seam between paper and camera, never moved
    if not zone:
        return
    a, b = zone[0] - 1, zone[1] + 1
    others = style.get("avoid_bands", [])
    style["avoid_bands"] = others + [[a, b]]
    s, y, half = style["safe_area"], style["caption"]["center_y_pct"], style["caption"]["size_pct"] * 1.3
    free = lambda c, bands: all(c - half >= z or c + half <= w for w, z in bands)  # noqa: E731
    if free(y, [[a, b]]):
        return
    ok = [c / 2 for c in range(int(200 * s["top"]), int(200 * (1 - s["bottom"])) + 1)
          if 100 * s["top"] <= c / 2 - half and c / 2 + half <= 100 * (1 - s["bottom"])]
    # The face matters more than text that is already in the picture.
    opts = [c for c in ok if free(c, style["avoid_bands"])] or [c for c in ok if free(c, [[a, b]])]
    if opts:
        # Below the chin is where people look for captions, so it wins over a nearer place above the head.
        new = min(opts, key=lambda c: (c < a, abs(c - y)))
        style["caption"]["center_y_pct"] = new
        notes.append(f"A legenda foi de {y}% para {new}% da altura para não cobrir o rosto ({zone[0]:.0f}% a {zone[1]:.0f}%).")
    else:
        notes.append("O rosto ocupa quase toda a área segura, então a legenda pode encostar nele. Tente enquadramento blur ou legenda menor.")


def frame_subject(video, info, framing, notes):
    """Choose the framing. 'auto' follows one face, shows the whole picture for a group and otherwise crops the centre."""
    wide = info["width"] / info["height"] > .58
    if framing == "blur" or (framing == "crop" and wide):
        return framing, [], None, {"blur": "vídeo inteiro com fundo desfocado", "crop": "recorte central"}[framing]
    try:
        faces = reframe.detect(video, info)
    except Exception as e:                      # captions still work without a face detector
        notes.append(f"A detecção de rosto não está disponível ({str(e)[:80]}).")
        return "crop", [], None, "recorte central"
    if not wide:
        return "crop", faces, None, "vertical, sem recorte lateral"
    if framing == "auto" and reframe.is_group(faces):
        notes.append("Há várias pessoas de tamanho parecido na tela, então o vídeo aparece inteiro. O enquadramento face segue uma só.")
        return "blur", [], None, "grupo de pessoas: vídeo inteiro com fundo desfocado"
    track = reframe.plan(info, faces, detect_cuts(video, info["duration"]), reframe.black_edges(video, info))
    if track:
        return "crop", faces, track, f"recorte 9:16 seguindo o rosto (visto em {track['faces_found_pct']}% das amostras)"
    notes.append("Nenhum rosto estável foi encontrado neste vídeo horizontal, então o recorte ficou no centro.")
    return "crop", faces, None, "recorte central"


def prepare(video, out, style, a, words_file=None):
    """Analyse once and write the plan. Nothing here renders, and the source is never written."""
    notes, style = [], copy.deepcopy(style)
    style, glossary, used = rules.apply(style)
    for s in a.set:                             # an explicit request for this run wins over a learned rule
        set_param(style, s)
    if a.fillers:
        style["speech"]["fillers"] = a.fillers
    if a.retakes:
        style["speech"]["retakes"] = a.retakes
    glossary = ", ".join(wording.full_glossary(glossary, a.glossary))
    work = out.parent / f"{out.stem}.edit"
    work.mkdir(parents=True, exist_ok=True)
    info, words_path = probe(video), work / "words.json"
    if isinstance(words_file, dict):
        write_json(words_path, words_file)
    elif words_file:
        if Path(words_file).resolve() != words_path.resolve():
            write_json(words_path, read_json(words_file))
    else:
        transcribe(video, words_path, a.model, a.lang, glossary, fillers=style["speech"]["fillers"] != "off",
                   # A limit needs only the start of a long video. Three times as much leaves room for every cut.
                   first_s=3 * a.limit + 15 if a.limit else None, best=True)
    data = read_json(words_path)
    words = data["words"]
    words, _, fixes = wording.splice(words, wording.habits(words))
    if a.fix:
        words, _, more = wording.splice(words, wording.asked(words, a.fix))
        fixes += more
    log("looking for captions already in the picture")
    found = find_burned(video, info, words)
    framing, faces, track, label = frame_subject(video, info, a.framing, notes)
    W, H = output_size(info, framing, style)
    if W < 1080:
        grown = info["width"] / info["height"] > .58 and framing != "blur" and info["height"] * 9 / 16 < 719
        notes.append(f"O original tem {info['width']}x{info['height']}, então o resultado sai em {W}x{H}"
                     + (", com a imagem ampliada." if grown else ", sem ampliar."))
    if style["hook"]["text"] and not a.hook:    # a title that came from a rule or --set
        a = argparse.Namespace(**{**vars(a), "hook": style["hook"]["text"]})
    style["hook"]["text"] = None
    notes += legible(style, W, H) if words and not a.no_captions else []
    edl = {"format": "edit-motion-edl/1", "source": str(Path(video).resolve()), "fingerprint": EDL.fingerprint(video),
           "output": str(out.resolve()), "size": [W, H], "framing": framing, "framing_label": label, "style": style,
           "language": data.get("language") or a.lang, "words": words, "limit_s": a.limit,
           "emphasis_words": [], "glossary": glossary, "burned": found, "fixes": fixes,
           "doubts": wording.doubts(words, glossary.split(", ")), "choices": {"hook": "suggested", "emphasis": "suggested"},
           "decisions": speech_edit.decide(words, style, a.lang), "reframe": track, "faces": faces, "broll": [],
           "broll_folder": str(Path(a.broll_dir).expanduser().resolve()) if a.broll_dir else None,
           "rules_used": used, "notes": notes}
    speech_edit.apply_choices(edl["decisions"], a.accept, a.reject)
    if a.motion == "on" and not motion.on(style):       # before the recipe, which only exists over the motion layer
        with_motion(style, "on")
    if a.theme or a.recipe:                     # before the places are measured, because the recipe moves the captions
        choose_recipe(edl, a, info)
    choose_motion(edl, a)
    choose_captions(edl, a, info)
    if not found and not a.keep_caption_position and edl["captions_mode"] == "new":
        avoid_existing_text(video, info, style, notes)
    replan(edl)
    if a.limit:                                 # nothing to decide about speech beyond the limit
        end = edl["plan"]["segments"][-1][1] / edl["plan"]["fps"]
        edl["decisions"] = [d for d in edl["decisions"] if d["start"] < end]
        replan(edl)
    if a.broll_dir:
        edl["broll"] = broll.choose(edl["plan"]["words"], broll.index(a.broll_dir))
        if not edl["broll"]:
            notes.append("Nenhuma palavra falada combinou com um arquivo da pasta de B-roll.")
        replan(edl)
    edl["hook_suggestion"] = meaning.title(edl["plan"]["words"], style["emphasis"], plan_edit.STOP)
    edl["hook_versions"] = meaning.hooks(edl["plan"]["words"], style["emphasis"], plan_edit.STOP)
    choose_message(edl, a)
    zone = reframe.face_zone(info, faces, track, edl["plan"]["segments"], edl["plan"]["fps"],
                             style["rhythm"]["punch_in_zoom"], motion.pivot(faces, info)) if faces else None
    edl["face_zone"] = zone
    if not a.keep_caption_position and edl["captions_mode"] != "none":
        place_captions(style, info, zone, notes)
    replan(edl)
    EDL.write(work, edl)
    return edl, work


def choose_recipe(edl, a, info):
    """Colours, shapes and rhythm of this video, different from the last ones. The agent names the theme after reading the speech."""
    style, key = edl["style"], edl["output"]
    if a.recipe == "off" or not motion.on(style) or edl.get("captions_mode") == "none":
        return
    old = edl.get("recipe")
    if old and not a.theme and not a.recipe:
        return
    theme = a.theme or (old or {}).get("theme") or recipes.guess(edl["words"])
    r = recipes.choose(theme, key, recipes.parse(a.recipe))
    style["motion"].setdefault("engine", "cinetico")    # an edit saved before this engine existed
    for x in a.set:
        if x.startswith("motion.engine="):      # before the recipe, because the times of the words depend on it
            set_param(style, x)
    recipes.apply(style, r)
    for s in a.set:                             # an explicit request for this video wins over the recipe
        set_param(style, s)
    W, H = edl["size"] = list(output_size(info, edl["framing"], style))
    edl["notes"] = [n for n in edl["notes"] if not n.startswith(("A letra subiu", "A legenda foi de"))]
    legible(style, W, H)
    edl["recipe"] = {"theme": theme, "chosen_by": "agent" if a.theme or a.recipe else "script", "axes": r, "producer": recipes.producer(r), "text": recipes.text(r)}
    if edl.get("face_zone") and not a.keep_caption_position:
        style.pop("avoid_bands", None)
        if edl["burned"]:
            style["avoid_bands"] = list(style.get("text_bands", []))
        place_captions(style, info, edl["face_zone"], edl["notes"])


def choose_motion(edl, a):
    """Cards, closing phrase, name and music. Each one keeps the earlier choice when the command does not mention it."""
    ch = edl.setdefault("motion_choices", {})
    for k, v in (("cards", a.cards), ("closing", a.closing), ("lower_third", a.lower_third), ("boards", getattr(a, "boards", None)), ("scenes", getattr(a, "scenes", None))):
        if v:
            ch[k] = v
    if a.lower_third == "off":
        ch.pop("lower_third")
    if a.music:
        f = Path(a.music).expanduser().resolve()
        if a.music != "off" and not f.is_file():
            raise SystemExit(f"Music file not found: {a.music}")
        edl["music"] = None if a.music == "off" else str(f)
        edl["music_off"] = a.music == "off"     # off means no music at all, not even our own bed
    if a.motion and (a.motion == "on") != motion.on(edl["style"]):      # already done by from_edl: the recipe owns the rhythm now
        with_motion(edl["style"], a.motion)


def with_motion(style, how):
    """'on' adds the motion layer to any style or profile, keeping its colours, font, places and rhythm."""
    style["motion"]["enabled"] = how == "on"
    if how == "on":
        style["rhythm"]["drift_zoom"] = max(.05, style["rhythm"]["drift_zoom"])
        style["rhythm"]["punch_in_zoom"] = max(1.15, style["rhythm"]["punch_in_zoom"])
        if style["transition"]["type"] == "cut":
            style["transition"].update(type="zoom", ms=200)


def missing_emphasis(edl):
    return plan_edit.wanted_words(edl["plan"]["words"], edl["emphasis_words"])[1]


def replan(edl, style=None):
    """Timeline from the decisions in the EDL. Uses the stored words, face track and style, so nothing is analysed again."""
    st = style or edl["style"]
    plan = plan_edit.build(edl["source"], edl["words"], st, edl["limit_s"], edl["emphasis_words"],
                           dropped=speech_edit.dropped_words(edl["decisions"]))
    if not plan["segments"]:
        raise RuntimeError("Every part of the video was removed. Reject some cuts.")
    if edl["reframe"]:
        plan["reframe"] = edl["reframe"]
    if edl.get("face_zone"):
        plan["face_zone"] = edl["face_zone"]
    if edl["faces"] and edl["framing"] != "blur":
        plan["pivot_y"] = motion.pivot(edl["faces"], probe(edl["source"]))
    plan["broll"] = broll.place(plan, edl["broll"])
    if edl.get("music"):
        plan["music"] = edl["music"]
    elif st.get("motion", {}).get("music_auto") and not edl.get("music_off"):  # without his file: our own bed, by the theme and the words
        plan["trilha"] = bed(edl)
    if motion.on(st):
        motion.plan(plan, st, edl.get("motion_choices") or {})
        if edl["framing"] != "blur":            # there the face is somewhere else, and nothing measured it
            plan["faces_out"] = motion.face_boxes(edl["faces"], edl["reframe"], probe(edl["source"]), plan)
    edl["plan"] = plan
    edl["summary"] = EDL.summary(plan, edl["decisions"], bool(edl["limit_s"]), EDL.stops(edl))
    if edl["captions_mode"] == "undecided":
        edl["burned"]["message"] = burned.message(edl["burned"], edl["summary"]["removed_pct"])
    return plan


def bed(edl):
    """Our own music under the voice: the theme of the recipe and the first words choose it, so the same video always gets the same one."""
    theme = (edl.get("recipe") or {}).get("theme") or (recipes.guess(edl["words"]) if edl["words"] else "consolo")
    seed = " ".join(w["text"] for w in edl["words"][:60]) or Path(edl["output"]).stem
    return {"tema": theme, "semente": seed, "descricao": trilha.describe(theme, seed)}


def sound_only(edl, work, a):
    """Only the sound again, under the picture that already passed (design rule). The plan that was rendered cuts the voice at the
    same instants, with the effects and the music of the current standard; the video stream is copied untouched. So the gate listens
    again and keeps its earlier verdicts about the picture, which is the same file: contrast, motion, captions and safe area."""
    out = Path(edl["output"])
    if not out.is_file() or not (work / "report.json").is_file() or not (work / "style.json").is_file() or not edl.get("plan"):
        raise SystemExit("Sound only needs a video already rendered from this EDL, with its report and style.")
    t0, plan, old_rep, old_gate = time.time(), edl["plan"], read_json(work / "report.json"), read_json(work / "gate.json")
    style = read_json(work / "style.json")      # the style that was rendered, with the corrections of the gate
    ruled = copy.deepcopy(style)
    for r in rules.load("usuario")["rules"] + rules.load(ruled.get("name", "usuario"))["rules"]:
        for s in r.get("set", []):
            fill_default(ruled, s)
    ruled, _, _ = rules.apply(ruled)
    m = style.setdefault("motion", {})
    for k in SOUND_KEYS:                        # only the sound settings of the rules: the rest made the picture, which stays
        if k in ruled.get("motion", {}):
            m[k] = ruled["motion"][k]
    for s in a.set:
        set_param(style, s)
    choose_motion(edl, a)                       # --music FILE, or off
    plan.pop("trilha", None), plan.pop("music", None)
    if edl.get("music"):
        plan["music"] = edl["music"]
    elif m.get("music_auto") and not edl.get("music_off"):
        plan["trilha"] = bed(edl)
    before = probe(out)
    log("sound only: the picture stays, new effects level and music")
    remix(plan, style, out)
    log("quality gate, sound only")
    lay = work / "captions.layout.json"
    layout = read_json(lay) if lay.is_file() else None
    sound, _ = listen(out, plan, {**style, "audio": edl["style"]["audio"]}, (layout or {}).get("offset_s", 0), work / "heard.json",
                      edl.get("language") or a.lang, a.model, edl["glossary"], not a.no_retranscribe)
    if layout is None:                          # the captions were not drawn again, so their timing is the one measured before
        sound = [c for c in sound if c["id"] != "caption_sync"] + [{**c, "detail": c["detail"] + " (medido antes: a legenda não mudou)"}
                                                                   for c in old_gate.get("checks", []) if c["id"] == "caption_sync"]
    end = probe(out)
    same = [end["width"], end["height"], end["vcodec"]] == [before["width"], before["height"], before["vcodec"]]
    checks = [{"id": "picture_kept", "status": "ok" if same and abs(end["duration"] - before["duration"]) < .15 else "fail",
               "detail": f"{end['width']}x{end['height']} {end['vcodec']}, {end['duration']:.2f} s (antes {before['duration']:.2f} s): imagem copiada como estava"}]
    checks += [c for c in old_gate.get("checks", []) if c["id"] not in SOUND] + sound
    for c in checks:
        log(f"  {c['status']:4} {c['id']}: {c['detail']}")
    fails = [c for c in checks if c["status"] == "fail"]
    rep = {"video": str(out), "passed": not fails, "failed": [c["id"] for c in fails], "warnings": [c["id"] for c in checks if c["status"] == "warn"],
           "checks": checks, "reference_comparison": old_gate.get("reference_comparison", old_rep.get("reference_comparison", []))}
    audio = {"trilha": (plan.get("trilha") or {}).get("descricao"), "musica": plan.get("music"),
             "efeitos_db": round(m.get("sounds_db", 0) + m.get("sounds_trim_db", 0), 1), "musica_db": m.get("music_db"),
             "musica_nas_pausas": m.get("music_duck"), "fade_s": [m.get("music_fade_in_s"), m.get("music_fade_out_s")], "lufs": style["audio"]["lufs"]}
    notes = [n for n in old_rep.get("notes", []) if not n.startswith("Só o som foi refeito")]
    notes.append(f"Só o som foi refeito em {time.strftime('%d/%m/%Y')}: efeitos mais baixos e "
                 + (f"trilha própria ({audio['trilha']})" if audio["trilha"] else "a música dada" if audio["musica"] else "sem música")
                 + "; a imagem é a mesma aprovada antes.")
    rounds = old_rep.get("rounds", []) + [{"round": len(old_rep.get("rounds", [])) + 1, "sound_only": True, "passed": rep["passed"], "failed": rep["failed"]}]
    extras.timeline(out, plan, work / "timeline.png")
    write_json(work / "style.json", style)
    EDL.write(work, edl)
    res = {**old_rep, "passed": rep["passed"], "remaining_problems": fails, "warnings": rep["warnings"], "duration_s": round(end["duration"], 2),
           "size": f"{end['width']}x{end['height']}", "rounds": rounds, "notes": notes, "audio": audio, "elapsed_s": round(time.time() - t0, 1)}
    write_json(work / "gate.json", {**rep, "rounds": rounds, "notes": notes})
    write_json(work / "report.json", res)
    show([res])
    return 0 if res["passed"] else 1


def produce(edl, work, a):
    """Render an EDL, check the result, fix and render again at most twice."""
    if edl["captions_mode"] == "undecided":     # the last barrier: no path may draw captions over captions unasked
        raise RuntimeError("The source already has captions. Choose --no-captions or --force-captions.")
    info = probe(edl["source"])
    if edl["style"]["name"] == "impacto" and not edl.get("recipe"):
        choose_recipe(edl, a, info)             # nobody named a theme, so the words of the speech do
        replan(edl)
    if edl.get("recipe"):
        recipes.remember(edl["output"], edl["recipe"]["theme"], edl["recipe"]["axes"], title=edl["style"]["hook"].get("text"))
    t0, notes, out = time.time(), list(edl["notes"]), Path(edl["output"])
    lost = missing_emphasis(edl)
    if lost:
        notes.append("Ênfases pedidas que não foram encontradas na fala: " + ", ".join(lost))
    if edl["doubts"] and edl["captions_mode"] != "none":
        notes.append("Conferir antes de publicar: " + ", ".join(d["text"] for d in edl["doubts"]))
    style, state = copy.deepcopy(edl["style"]), {"offset": 0.0}
    goal, video = copy.deepcopy(style), edl["source"]
    (W, H), plan = edl["size"], edl["plan"]
    open_ = [d["id"] for d in edl["decisions"] if d["action"] == "ask"]
    if open_:
        notes.append(f"Sem decisão, por isso mantidas no vídeo: {', '.join(open_)}.")
    rounds = []
    for r in range(3):                      # first render plus at most two correction rounds
        if r:
            before, plan = plan["segments"], replan(edl, style)
            if plan["segments"] == before and all(re.search(r" (breath_threshold_db|silence_boost_db|max_pause_ms) ", f) for f in rounds[-1]["fixes"]):
                notes.append("O portão pediu cortes mais fortes, mas não há mais pausa a tirar sem arriscar a fala. Não renderizei de novo o mesmo vídeo.")
                break
        write_json(work / "plan.json", plan)
        build_captions.build(plan, style, W, H, work / "captions.ass", work / "captions.layout.json", state["offset"])
        render(plan, work / "captions.ass", style, out, edl["framing"], a.draft)
        motion.settle(work / "captions.ass", work / "captions.layout.json")
        layout = read_json(work / "captions.layout.json")
        write_json(work / "style.json", style)
        log("quality gate, round", r + 1)
        hook_off = edl["choices"].get("hook") == "chosen" and not style["hook"].get("text")
        rep = gate(out, plan, work / "captions.ass", layout, {**style, "audio": goal["audio"]}, work / "frames",
                   work / "heard.json", a.lang, a.model, edl["glossary"], not a.no_retranscribe,
                   hook_required=not hook_off and edl["captions_mode"] != "none")
        rounds.append({"round": r + 1, "passed": rep["passed"], "failed": rep["failed"]})
        for c in rep["checks"]:
            log(f"  {c['status']:4} {c['id']}: {c['detail']}")
        if rep["passed"] or r == 2:
            break
        rounds[-1]["fixes"] = apply_fixes(rep, style, state)
        if not rounds[-1]["fixes"]:
            notes.append("O portão reprovou algo que não tem correção automática.")
            break
        log("fixing:", "; ".join(rounds[-1]["fixes"]))
    drawn = any(e["kind"] == "caption" for e in layout["events"])
    if drawn:
        extras.subtitles(layout, out)
    if plan.get("motion"):
        notes += [f"Não coube ou não foi encontrado: {x}." for x in plan["motion"]["missing"]]
    explained = None
    if style.get("reference_info"):
        explained = dna.explain(style, rep["reference_comparison"])
        (work / "comparacao.md").write_text(dna.explain_md(explained), "utf8")
    extras.timeline(out, plan, work / "timeline.png")
    capa = out.with_name("capa.jpg")
    if a.cover:                     # automatic cover in every edit (user rule, 2026-12-29), --no-cover turns it off
        make_cover(edl, plan, style, out, W, H, info, notes)
        if out.with_suffix(".jpg").is_file():
            shutil.copyfile(out.with_suffix(".jpg"), capa)
        from quality_gate import cover_check
        rep["checks"].append(cover_check(capa))
        rep["failed"] = [c["id"] for c in rep["checks"] if c["status"] == "fail"]
        rep["warnings"] = [c["id"] for c in rep["checks"] if c["status"] == "warn"]
        rep["passed"] = not rep["failed"]
    EDL.write(work, edl)                    # after corrections the plan on disk is the one that was rendered
    end = probe(out)
    if edl.get("recipe"):
        recipes.remember(edl["output"], edl["recipe"]["theme"], edl["recipe"]["axes"], "aprovada" if rep["passed"] else "reprovada")
    res = {"source": str(video), "output": str(out), "style": style["name"], "passed": rep["passed"], "recipe": edl.get("recipe"),
           "remaining_problems": [c for c in rep["checks"] if c["status"] == "fail"], "warnings": rep["warnings"],
           "duration_s": round(end["duration"], 2), "source_duration_s": round(info["duration"], 2),
           "size": f"{end['width']}x{end['height']}", "cuts": len(plan["segments"]) - 1, "summary": edl["summary"],
           "removed_s": edl["summary"]["removed_s"], "scenes": len(plan["scenes"]),
           "emphasis": [e["text"] for e in plan["emphasis"]], "motion": plan.get("motion"), "framing": edl["framing_label"],
           "reference_comparison": rep["reference_comparison"],
           "reference_explained": explained, "captions": edl["captions_mode"], "hook": style["hook"].get("text"),
           "hook_versions": edl.get("hook_versions"),
           "check_before_publishing": edl["doubts"] if edl["captions_mode"] != "none" else [],
           "files": {"video": str(out), "srt": str(out.with_suffix(".srt")) if drawn else None,
                     "vtt": str(out.with_suffix(".vtt")) if drawn else None,
                     "cover": str(capa) if a.cover else None, "cover_stem": str(out.with_suffix(".jpg")) if a.cover else None, "plan": str(work / "edit-plan.md"),
                     "edl": str(work / "edl.json"), "timeline": str(work / "timeline.png"), "gate": str(work / "gate.json")},
           "rounds": rounds, "notes": notes, "elapsed_s": round(time.time() - t0, 1)}
    write_json(work / "gate.json", {**rep, "rounds": rounds, "notes": notes})
    write_json(work / "report.json", res)
    return res


def palco_cover(edl, plan, style, out, W, H, info, t):
    """Cover in the same style as the video: title on the paper, the whole face below it, no caption."""
    import cv2
    import numpy as np
    F, src = plan["fps"], edl["source"]
    x = "(iw-ow)/2"
    if plan.get("reframe"):
        x = str(int(min(max(0, reframe.x_at(plan["reframe"], t) * H * info["width"] / info["height"]),
                        H * info["width"] / info["height"] - W)))
    tmp = out.with_suffix(".palco-frame.jpg")
    extras.cover(src, tmp, None, style, t,
                 f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}:{x}:(ih-oh)/2,setsar=1")
    frame = cv2.imread(str(tmp))
    tmp.unlink(missing_ok=True)
    if frame is None:
        raise RuntimeError("no frame for the palco cover")
    done = 0.0
    for a, b in plan["segments"]:
        if t * F < b:
            break
        done += (b - a) / F
    out_t = done + max(0.0, t - a / F)
    face = min((f for f in plan.get("faces_out", []) if len(f) >= 5), key=lambda f: abs(f[0] - out_t), default=None)
    boards = (plan.get("motion") or {}).get("boards") or []
    disp = style["motion"].get("display")
    dp = motion.font_path({"font": disp}) if disp else motion.font_path(style)
    els, box, px = motion.palco.hook_layout(str(style["hook"].get("text") or ""), W, H, dp,
                                            boards[0].get("icon") if boards else None)
    for el in els:
        el["at"] = -0.25
    pal = recipes.PALETTES[style["recipe"]["paleta"]]
    spec = {"W": W, "H": H, "fps": F, "family": "palco-papel",
            "fonts": {"display": str(dp), "base": str(motion.font_path(style))},
            "colors": {n: pal[n] for n in ("accent", "ink", "paper", "block", "block_ink")},
            "faces": [[0.0, *face[1:5]]] if face else [], "macros": [], "palco": {"climax_start": 1e9},
            "items": [{"kind": "hook", "start": 0.0, "end": 3.0, "n": 0, "lines": [], "box": box,
                       "move": {"enter": "salto", "exit": "esvai", "back": ["pontos"], "front": [], "fx": []},
                       "mark": "palco", "land": .12, "elements": els}]}
    stage = motion.kinetic.Stage(spec, matte=False)
    img = stage.frame(frame, int(.4 * F))
    cv2.imwrite(str(out.with_suffix(".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def cenas_cover(edl, plan, style, out, W, H, info, t):
    """Cover in the look of the video: the hook over the speaker cut out, drawn on a clean frame of the source, without caption."""
    import cv2
    F, x = plan["fps"], "(iw-ow)/2"
    if plan.get("reframe"):
        x = str(int(min(max(0, reframe.x_at(plan["reframe"], t) * H * info["width"] / info["height"]), H * info["width"] / info["height"] - W)))
    tmp, spec = out.with_suffix(".cenas-frame.jpg"), out.with_suffix(".cenas-capa.ass")
    extras.cover(edl["source"], tmp, None, style, t, f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}:{x}:(ih-oh)/2,setsar=1")
    frame = cv2.imread(str(tmp))
    tmp.unlink(missing_ok=True)
    done = 0.0
    for a, b in plan["segments"]:
        if t * F < b:
            break
        done += (b - a) / F
    now = done + max(0.0, t - a / F)
    face = min(plan.get("faces_out") or [], key=lambda f: abs(f[0] - now), default=None)
    build_captions.build(plan, style, W, H, spec, spec.with_suffix(".json"))
    s = read_json(motion.kinetic.path_of(spec))
    for f in (spec, spec.with_suffix(".json"), motion.graphics(spec), motion.kinetic.path_of(spec)):
        f.unlink(missing_ok=True)
    s["faces"] = [[0.0, *face[1:5]], [1.0, *face[1:5]]] if face else []
    s["cenas"].update(dark=[], joins=[], scenes=[{**s["cenas"]["scenes"][0], "end": 3.0}])
    cv2.imwrite(str(out.with_suffix(".jpg")), motion.kinetic.Stage(s).frame(frame, int(1.0 * F)), [cv2.IMWRITE_JPEG_QUALITY, 93])


def make_cover(edl, plan, style, out, W, H, info, notes):
    """The moment when the speaker faces the camera, taken from the source so that no caption is on it, with the title."""
    F, src = plan["fps"], edl["source"]
    try:
        best = reframe.cover_time(src, info, plan["segments"], F)
    except Exception as e:                      # the cover must not lose a finished video
        log("no face detector for the cover:", str(e)[:120])
        best = None
    if best and best[1] >= .25:
        t = best[0]
    else:
        notes.append("Nenhum quadro com o rosto de frente foi encontrado, então confira a capa.")
        t = best[0] if best else (plan["segments"][0][0] + .3 * (plan["segments"][0][1] - plan["segments"][0][0])) / F
    if motion.palco.is_palco(style) and style["hook"].get("text"):
        try:
            return palco_cover(edl, plan, style, out, W, H, info, t)
        except Exception as e:                  # the cover must not lose a finished video
            log("palco cover fell back:", str(e)[:160])
    if motion.cenas.is_cenas(style) and style["hook"].get("text"):
        try:
            return cenas_cover(edl, plan, style, out, W, H, info, t)
        except Exception as e:                  # the cover must not lose a finished video
            log("scene cover fell back:", str(e)[:160])
    ass = None
    if style["hook"].get("text"):
        st, tmp = copy.deepcopy(style), out.with_suffix(".cover.ass")
        st["motion"]["static"] = True
        # The face of the chosen moment is what the title must not cover, not the average of the video.
        face = min((f for f in edl["faces"] if f[1] is not None), key=lambda f: abs(f[0] - t), default=None)
        if face and abs(face[0] - t) < .5 and edl["framing"] != "blur":
            st["avoid_bands"] = [[100 * face[2] - 1, 100 * (face[2] + face[4]) + 1]]
            st["text_bands"] = st["avoid_bands"]
        bare = {**plan, "words": [], "emphasis": [], "faces_out": [], "motion": {"cards": [], "closing": None, "lower_third": None}}
        build_captions.build(bare, st, W, H, tmp, tmp.with_suffix(".json"))
        motion.graphics(tmp).unlink(missing_ok=True)
        ass = tmp.read_text("utf8")
        tmp.unlink(), tmp.with_suffix(".json").unlink()
    if edl["framing"] == "blur" or info["transfer"] in ("arib-std-b67", "smpte2084"):
        done = 0                                # these need the whole filter chain, so the frame comes from the result
        for a, b in plan["segments"]:
            if t * F < b:
                break
            done += b - a
        return extras.cover(out, out.with_suffix(".jpg"), None if ass and (done + t * F - a) / F < style["hook"]["seconds"] else ass,
                            style, (done + max(0, t * F - a)) / F)
    x = "(iw-ow)/2"
    if plan.get("reframe"):
        x = str(int(min(max(0, reframe.x_at(plan["reframe"], t) * H * info["width"] / info["height"]), H * info["width"] / info["height"] - W)))
    extras.cover(src, out.with_suffix(".jpg"), ass, style, t,
                 f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}:{x}:(ih-oh)/2,setsar=1")


def show_plan(edl, work):
    s = edl["summary"]
    print(f"PLAN {work / 'edit-plan.md'}")
    print(f"  {s['used_source_s']} s to {s['result_s']} s, {s['removed_pct']}% removed, {s['words_per_minute']} words/min")
    for d in edl["decisions"]:
        print(f"  {d['id']} {d['action']:4} {d['text'][:90]} ({d['why']})")
    for w in s["warnings"]:
        print("  warning:", w)
    if edl["captions_mode"] == "undecided":
        print("\n".join(edl["burned"]["message"]))
    elif edl["captions_mode"] != "none" and edl["words"]:
        ch = edl["choices"]
        print(f"  title ({ch['hook']}):", edl["style"]["hook"].get("text") or (edl["hook_suggestion"] if ch["hook"] == "suggested" else None) or "none")
        for i, v in enumerate(edl.get("hook_versions") or [], 1):
            print(f"  hook {i}{' (recomendada)' if v.get('recommended') else ''}: {v['screen_text']} | capa: {v['cover']}")
        if edl.get("recipe"):
            print(f"  recipe ({edl['recipe']['theme']}, by {edl['recipe']['chosen_by']}):", edl["recipe"]["text"])
        print(f"  emphasis ({ch['emphasis']}):", ", ".join(e["text"] for e in edl["plan"]["emphasis"]) or "none")
        m = edl["plan"].get("motion")
        if m:
            print("  cards:", ", ".join(f"{c['text']}={c['icon']} at {c['start']:.1f} s" for c in m["cards"]) or "none")
            for q in (m.get("cenas") or {}).get("scenes", []):
                print(f"  {q['start']:5.1f} s {q['kind']}{'=' + q['art'] if q['art'] else ''}: " + ", ".join(("*" if x["strong"] else "") + x["text"] for x in q["lines"]))
            if m.get("boards") is not None:
                print("  boards:", "; ".join(f"{b['title']} ({b['kind']}) " + ", ".join(f"{i['text']}@{i['word']}" for i in b["items"])
                                             for b in m["boards"]) or "none",
                      f"| câmera cheia aos {m['palco']['climax_start']:.1f} s")
            print("  closing:", m["closing"]["text"] if m["closing"] else "none")
            if m["missing"]:
                print("  no place or not found:", ", ".join(m["missing"]))
        if missing_emphasis(edl):
            print("  not in the speech:", ", ".join(missing_emphasis(edl)))
        for d in edl["doubts"]:
            print(f"  check: {d['text']} at {d['start']:.1f} s ({d['why']}): {d['around']}")
    print("  approval:", "needed, " + "; ".join(s["approval_reasons"]) if s["needs_approval"] else "not needed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", nargs="*", help="video files or folders")
    ap.add_argument("--plan-only", action="store_true", help="write edit-plan.md and edl.json and stop before the render")
    ap.add_argument("--stop-if-aggressive", action="store_true", help="render only when the plan needs no approval, else exit 3. Title and emphasis left to the script also need it")
    ap.add_argument("--from-edl", metavar="EDL", help="render an approved edl.json, or its folder, without analysing again")
    ap.add_argument("--accept", default="", help="decision ids to cut, or 'all' for every open question")
    ap.add_argument("--reject", default="", help="decision or B-roll ids to keep out of the edit")
    ap.add_argument("--fillers", choices=["off", "safe", "all"], help="default safe: cut hesitations, list the rest")
    ap.add_argument("--retakes", choices=["off", "safe"], help="default safe: cut abandoned attempts, list the rest")
    ap.add_argument("--hook", help="title on the first frame, 'auto' to accept the suggested one, 'off' for none")
    ap.add_argument("--broll-dir", help="local folder of photos and videos to insert on matching words")
    ap.add_argument("--no-ocr", action="store_true", help="measure the reference without reading its captions")
    ap.add_argument("--style", default="escuro", help="claro, escuro, tipografia, impacto, a saved profile or a JSON path")
    ap.add_argument("--theme", choices=list(recipes.THEMES), help="theme of the speech, for a visual recipe that differs from the last videos")
    ap.add_argument("--recipe", help="fix some axes, 'paleta=fogo,forma=faixa', or 'off' for the plain style. See recipes.py list")
    ap.add_argument("--motion", choices=["on", "off"], help="motion design layer over any style or profile. The style impacto already has it")
    ap.add_argument("--cards", help="full screen icon cards on spoken words: 'carro, mochila@2, esquina=curva', 'auto' or 'off'")
    ap.add_argument("--boards", help="palco-papel boards that grow on the spoken word, separated by ';': 'carro > a pé > escola; "
                    "a mochila: mochila, rodinha@rodinha; pai, tá pesado: 1 pegar@pegar, 2 botar@botar' ('>' a line, ':' a list, "
                    "numbered items steps, '@palavra' the word that lands it), 'auto' to suggest from the speech, 'off' for none")
    ap.add_argument("--scenes", help="scenes of luz-marfim and faixas-retro, separated by ';': 'cartela=carro: meu carro@carro, *na oficina@oficina; "
                    "janela@crianças: a pé@pé, até a escola@escola; rosto: *vamos andando@andando; final=colo: pegar você@pegar, *no colo@colo'. "
                    "kind[=drawing][@word that opens it]: lines, '@word' lands the line, '*' the strong line. 'auto' to suggest, 'off' for none")
    ap.add_argument("--closing", help="phrase from the speech for the closing card, 'auto' for the end of the last sentence, 'off' for none")
    ap.add_argument("--lower-third", metavar="NAME|ROLE", help="name and role on the screen")
    ap.add_argument("--music", metavar="FILE", help="the user's own music, played low under the voice. Nothing is ever downloaded")
    ap.add_argument("--voice-only", action="store_true", help="take the music of the service out from under the voice first, with Demucs. Slow, and the first run installs 1 GB")
    ap.add_argument("--reference", help="reference Reel to measure first, saved as a profile")
    ap.add_argument("--profile-name", help="name for the profile made from --reference")
    ap.add_argument("-o", "--out", help="output file for one video")
    ap.add_argument("--out-dir", help="output folder, default is 'editados' beside the first video")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="e.g. caption.words_per_page=2")
    ap.add_argument("--words", help="corrected words.json to reuse, one video only")
    ap.add_argument("--emphasis", default="", help="words or phrases to animate, separated by commas, word@2 for the second time it is said, 'auto' or 'off'")
    ap.add_argument("--no-captions", action="store_true", help="only cuts, for a video that already has captions")
    ap.add_argument("--force-captions", action="store_true", help="new captions even over the ones already in the picture")
    ap.add_argument("--fix", action="append", default=[], metavar="HEARD=RIGHT", help="correct the transcript, may be repeated")
    ap.add_argument("--glossary", default="", help="names to spell correctly")
    ap.add_argument("--lang", default="pt")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--limit", type=float, help="maximum seconds")
    ap.add_argument("--framing", choices=["auto", "face", "crop", "blur"], default="auto",
                    help="for horizontal sources: auto follows one face, or shows everything for a group")
    ap.add_argument("--cover", action=argparse.BooleanOptionalAction, default=True,
                    help="automatic capa.jpg beside the MP4, on by default; --no-cover turns it off")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--no-retranscribe", action="store_true", help="skip the listening check")
    ap.add_argument("--sound-only", action="store_true", help="with --from-edl: only a new sound (effects and music) under the finished picture, which is copied as it is")
    ap.add_argument("--keep-caption-position", action="store_true")
    a = ap.parse_args()
    if a.no_captions and a.force_captions:
        raise SystemExit("Use --no-captions or --force-captions, not both.")
    if a.from_edl:
        sys.exit(from_edl(a))
    if a.broll_dir and not Path(a.broll_dir).expanduser().is_dir():
        raise SystemExit(f"B-roll folder not found: {a.broll_dir}")
    vids = []
    for v in map(Path, a.videos):
        vids += sorted(p for p in v.iterdir() if p.suffix.lower() in VIDEO) if v.is_dir() else [v]
    missing = [str(v) for v in vids if not v.is_file()]
    if missing or not vids:
        raise SystemExit(f"Not found: {', '.join(missing) or 'no videos'}")
    if len(vids) > 1 and (a.out or a.words):
        raise SystemExit("--out and --words accept one video. Use --out-dir for a batch.")
    if a.reference:
        name = a.profile_name or Path(a.reference).stem
        tmp = PROFILES / f".{name}.words.json"
        transcribe(a.reference, tmp, a.model, a.lang, a.glossary)
        write_json(PROFILES / f"{name}.json", analyze(a.reference, name, tmp, not a.no_ocr))
        for v in vids:                      # same file as reference and source: transcribe once
            if v.resolve() == Path(a.reference).resolve() and not a.words and len(vids) == 1:
                a.words = str(tmp)
        a.style = name
        log("profile saved:", PROFILES / f"{name}.json")
    style = load_style(a.style)
    if a.words and Path(a.words).name.startswith("."):
        cached = read_json(a.words)
        Path(a.words).unlink()
        a.words = cached
    elif a.reference:
        tmp.unlink()
    outdir = Path(a.out_dir) if a.out_dir else vids[0].parent / "editados"
    results, used = [], set()
    for v in vids:
        out = Path(a.out) if a.out else outdir / f"{v.stem}-{style['name']}.mp4"
        if out in used:
            out = out.with_name(f"{out.stem}-{len(used)}.mp4")
        used.add(out)
        if out.resolve() == v.resolve():
            raise SystemExit("The output would overwrite the source.")
        out.parent.mkdir(parents=True, exist_ok=True)
        log(f"[{len(results) + 1}/{len(vids)}] {v.name}")
        try:
            src = voice_only.make(v, out.with_suffix(".edit") / f"so-voz-{EDL.fingerprint(v)}.mp4") if a.voice_only else v
            edl, work = prepare(src, out, style, a, a.words)
            if a.voice_only:
                edl["notes"].append("A música de fundo foi retirada e ficou só a voz. Ouça antes de publicar.")
                EDL.write(work, edl)
            show_plan(edl, work)
            if edl["captions_mode"] == "undecided" and not a.plan_only:
                results.append({"source": str(v), "passed": True, "planned": str(work), "burned": True, "summary": edl["summary"]})
            elif a.plan_only or (a.stop_if_aggressive and edl["summary"]["needs_approval"]):
                results.append({"source": str(v), "passed": True, "planned": str(work), "summary": edl["summary"]})
            else:
                results.append(produce(edl, work, a))
        except (SystemExit, KeyboardInterrupt):
            raise
        except Exception as e:              # one bad file must not stop the batch
            traceback.print_exc()
            results.append({"source": str(v), "passed": False, "error": str(e)[:600]})
    if len(vids) > 1:
        write_json(outdir / "batch-report.json", results)
    show(results)
    if any("burned" in r for r in results):
        sys.exit(STOPPED_BURNED if all(r["passed"] for r in results) else 1)
    if a.stop_if_aggressive and not a.plan_only and any("planned" in r for r in results):
        sys.exit(3)
    sys.exit(0 if all(r["passed"] for r in results) else 1)


def fill_default(style, assignment):
    """Gives an older saved style the standard value of a setting that a newer rule changes, so the rule can apply."""
    node, ref = style, DEFAULTS
    *parts, last = assignment.partition("=")[0].split(".")
    for p in parts:
        if not isinstance(ref.get(p), dict):
            return
        node, ref = node.setdefault(p, {}), ref[p]
    if last in ref:
        node.setdefault(last, copy.deepcopy(ref[last]))


def from_edl(a):
    edl = EDL.load(a.from_edl)
    p = Path(a.from_edl).resolve()
    work, before = p if p.is_dir() else p.parent, [d["action"] for d in edl["decisions"]]
    if a.sound_only:
        return sound_only(edl, work, a)
    ids = {b["id"]: b for b in edl["broll"]}
    no = [x.strip().upper() for x in a.reject.split(",") if x.strip()]
    for x in no:
        if x in ids:
            ids[x]["action"] = "keep-out"
    speech_edit.apply_choices(edl["decisions"], a.accept, ",".join(x for x in no if x not in ids))
    if a.out:
        edl["output"] = str(Path(a.out).resolve())
    for r in rules.load("usuario")["rules"] + rules.load(edl["style"].get("name", "usuario"))["rules"]:
        for s in r.get("set", []):
            fill_default(edl["style"], s)               # an edit saved before this setting existed gets the standard value first
    edl["style"], _, _ = rules.apply(edl["style"])     # a rule learned after the plan counts when the video is done again
    for s in a.set:
        set_param(edl["style"], s)
    if a.fix:
        correct(edl, wording.asked(edl["words"], a.fix, edl["fixes"]))
    if a.no_captions or a.force_captions:
        info = probe(edl["source"])
        choose_captions(edl, a, info)
        if edl["captions_mode"] == "forced" and not a.keep_caption_position:
            place_captions(edl["style"], info, edl.get("face_zone"), edl["notes"])
    choose_message(edl, a)
    if a.motion == "on" and not motion.on(edl["style"]):    # before the recipe, which only exists over the motion layer
        with_motion(edl["style"], "on")
    if a.theme or a.recipe or (edl["style"]["name"] == "impacto" and not edl.get("recipe")):
        choose_recipe(edl, a, probe(edl["source"]))
    choose_motion(edl, a)
    if edl["captions_mode"] == "none":
        only_cuts(edl["style"])
    a.lang = edl["language"] if edl["language"] else a.lang
    # A decision edited by hand in the JSON counts too, so the timeline is always rebuilt from the decisions.
    replan(edl)
    if not edl.get("hook_versions"):
        edl["hook_versions"] = meaning.hooks((edl.get("plan") or {}).get("words") or edl.get("words") or [], edl["style"]["emphasis"], plan_edit.STOP)
    log("decisions changed" if before != [d["action"] for d in edl["decisions"]] else "plan as approved")
    EDL.write(work, edl)
    show_plan(edl, work)
    if a.plan_only:
        return 0
    if edl["captions_mode"] == "undecided":
        return STOPPED_BURNED
    res = produce(edl, work, a)
    show([res])
    return 0 if res["passed"] else 1


def show(results):
    for r in results:
        if "error" in r:
            print(f"ERROR {r['source']}: {r['error']}")
            continue
        if "planned" in r:
            if r.get("burned"):
                print(f"STOPPED {r['planned']} (nothing rendered: choose --no-captions or --force-captions with --from-edl {r['planned']})")
                continue
            print(f"PLANNED {r['planned']} (render it with --from-edl {r['planned']})")
            continue
        print(f"{'PASSED' if r['passed'] else 'NOT PASSED'} {r['output']} {r['size']} {r['duration_s']} s "
              f"(source {r['source_duration_s']} s), {r['cuts']} cuts, {r['scenes']} scenes, "
              f"{len(r['rounds'])} round(s), {r['elapsed_s']} s")
        for p in r["remaining_problems"]:
            print(f"  remaining {p['id']}: {p['detail']}")
        for c in r["reference_comparison"]:
            print(f"  {c['verdict']:12} {c['label']}: reference {c['reference']}, result {c['result']}")
        if r["reference_explained"]:
            print("  copiei da referência:", "; ".join(r["reference_explained"]["copied"]) or "nada mensurável")
            print("  não copiei:", "; ".join(r["reference_explained"]["not_copied"]))
        for n in r["notes"]:
            print("  note:", n)


if __name__ == "__main__":
    main()
