#!/usr/bin/env python3
"""Word by word transcription with faster-whisper on CPU. Writes JSON with one timestamp pair per word."""
import argparse
import difflib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_env  # noqa: E402

setup_env.reexec()
from speech_edit import HESITATION, SOFT  # noqa: E402
from common import BIG_MODEL, THREADS, log, mem_available_mb, norm, probe, read_json, run, write_json  # noqa: E402


# Whisper drops hesitations unless the prompt shows them. The style of the prompt is what it imitates.
FILLERS = {"pt": "Ééé, então, hum, ahn... tipo, né, eu, eu acho que... é, assim, sabe?",
           "en": "Umm, so, uh, like, you know, I, I think that... hmm."}


def merge_passes(clean, verbatim):
    """Everything the verbatim pass heard, with its times, spelled as in the clean pass.

    Over a whole video Whisper silently leaves out hesitations and even a complete abandoned attempt. The verbatim
    pass hears each stretch between pauses on its own, so it cannot do that, but it spells names worse.
    """
    a, b = [norm(w["text"]) for w in clean], [norm(w["text"]) for w in verbatim]
    out = []

    def room(ws, j0, j1):
        """Words of the clean pass that fit between the verbatim neighbours."""
        lo = verbatim[j0 - 1]["end"] if j0 else 0
        hi = verbatim[j1]["start"] if j1 < len(verbatim) else 1e9
        return [w for w in ws if w["end"] > lo and w["start"] < hi and (w["start"] + w["end"]) / 2 >= lo - .1 and (w["start"] + w["end"]) / 2 <= hi + .1]

    def believable(ws, j0, j1):
        """An addition counts when it repeats its surroundings (a retake), is a hesitation, or was heard clearly."""
        near = set(b[max(0, j0 - 15):j0] + b[j1:j1 + 15])
        t = [norm(w["text"]) for w in ws]
        return (sum(x in near for x in t) >= .6 * len(t) or sum(w["prob"] for w in ws) / len(ws) > .75
                or all(HESITATION.match(x) or x in SOFT for x in t))
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a, b, False).get_opcodes():
        c, v = clean[i0:i1], verbatim[j0:j1]
        if op == "equal":
            out += [{**y, "text": x["text"], "prob": max(x["prob"], y["prob"])} for x, y in zip(c, v)]
        elif op == "replace" and len(c) == len(v):
            out += [{**y, "text": x["text"], "prob": x["prob"]} for x, y in zip(c, v)]
        elif op == "delete" or (op == "replace" and len(c) >= .6 * len(v)):
            out += room(c, j0, j1)
        elif believable(v, j0, j1):
            out += [{**w, "verbatim_only": True} for w in v]
        else:
            out += room(c, j0, j1)
    out.sort(key=lambda w: w["start"])
    for p, w in zip(out, out[1:]):
        if w["start"] < p["end"]:
            p["end"] = max(p["start"], w["start"])
    return out


def worker(wav, out, model, lang, glossary, fillers=""):
    import wave
    import numpy as np
    from faster_whisper import WhisperModel
    # Pass samples, not a path: faster-whisper's own decoder breaks with recent PyAV releases.
    with wave.open(wav) as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768
    opts = {"device": "cpu", "compute_type": "int8", "cpu_threads": THREADS}
    try:                                        # a cached model must work without a network
        m = WhisperModel(model, local_files_only=True, **opts)
    except Exception as e:
        if re.search("alloc|MemoryError|out of memory", str(e)):
            raise
        m = WhisperModel(model, **opts)

    def listen(prompt, **kw):
        segs, info = m.transcribe(audio, language=None if lang == "auto" else lang, word_timestamps=True,
                                  beam_size=5, condition_on_previous_text=False, initial_prompt=prompt or None, **kw)
        words = []
        for s in segs:
            for w in s.words or []:
                t = w.word.strip()
                if not t:
                    continue
                # Whisper splits "ChatGPT-4" or "10%" into pieces that carry no leading space.
                if words and not w.word.startswith(" ") and w.start - words[-1]["end"] < 0.05:
                    words[-1].update(text=words[-1]["text"] + t, end=round(w.end, 3))
                else:
                    words.append({"text": t, "start": round(w.start, 3), "end": round(w.end, 3),
                                  "prob": round(w.probability, 3)})
        return words, info
    # Whisper imitates the prompt, so a bare list of names would also remove the punctuation.
    glossary = f"Olá! Hoje o assunto é {glossary}. Vamos começar?" if glossary and lang == "pt" else f"{glossary}." if glossary else ""
    words, info = listen(glossary)
    if fillers and words:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        parts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=280, speech_pad_ms=120, min_speech_duration_ms=120))
        joined = []                             # at most one stretch every 3 s on average, to bound the time spent
        for p in parts:
            a, b = p["start"] / 16000, p["end"] / 16000
            if joined and (a - joined[-1][1] < .02 or len(joined) > len(audio) / 16000 / 3) and b - joined[-1][0] < 28:
                joined[-1][1] = b
            else:
                joined.append([a, b])
        if len(joined) > 1:
            clips = [round(t, 3) for c in joined for t in c]
            words = merge_passes(words, listen(f"{glossary} {fillers}".strip(), clip_timestamps=clips)[0])
    write_json(out, {"model": model, "language": info.language,
                     "language_probability": round(info.language_probability, 3), "words": words})


BIG_NEEDS_MB, BIG_LONGEST_S = 2600, 300      # it peaks at 1.65 GB and takes about 3.6 s per second of speech on the VPS


def fill_gaps(large, small):
    """The words of the large model, plus what the small one heard in the stretches that the large one skipped.

    With a glossary the large model may also stop punctuating, so the punctuation of the small one fills that in.
    """
    base = [dict(w) for w in large]
    stop = re.compile(r"[.?!…]$")
    pairs = difflib.SequenceMatcher(None, [norm(w["text"]) for w in base], [norm(w["text"]) for w in small], False).get_matching_blocks()
    at = {m.a + k: m.b + k for m in pairs for k in range(m.size)}
    for i, w in enumerate(base):
        if i not in at:
            continue
        j, y = at[i], small[at[i]]["text"]
        # Only when both heard the same next word too. Otherwise the pause may belong to another sentence.
        if w["text"][-1].isalnum() and not y[-1].isalnum() and (i + 1 == len(base) or at.get(i + 1) == j + 1):
            w["text"] += re.search(r"\W+$", y).group()
        if i and j and base[i - 1]["text"][-1].isalnum() and w["text"][0].isupper() and y[0].isupper() and stop.search(small[j - 1]["text"]):
            base[i - 1]["text"] += "."
        if w["text"][0].isupper() and y[0].islower() and i and not stop.search(base[i - 1]["text"]):
            w["text"] = w["text"][0].lower() + w["text"][1:]
    out = []
    for i in range(len(base) + 1):
        # A word stretched over a skipped sentence does not count as speech beyond the time it takes to say it.
        p, q = base[i - 1] if i else None, base[i] if i < len(base) else None
        lo = min(p["end"], p["start"] + .45 + .09 * len(p["text"])) if p else 0
        hi = q["start"] if q else 1e9
        near = {norm(w["text"]) for w in (p, q) if w}
        ws = [w for w in small if lo < (w["start"] + w["end"]) / 2 < hi] if hi - lo > .35 else []
        while ws and norm(ws[0]["text"]) in near and ws[0]["start"] < lo + .25:
            ws.pop(0)
        while ws and norm(ws[-1]["text"]) in near and ws[-1]["end"] > hi - .25:
            ws.pop()
        if len(ws) > 1 or ws and (ws[0]["prob"] > .75 or HESITATION.match(norm(ws[0]["text"]))):
            if p:
                p["end"] = max(p["start"], min(p["end"], ws[0]["start"]))
                k = next(k for k, w in enumerate(small) if w is ws[0])
                y = small[k - 1]["text"] if k else ""
                if norm(y) == norm(p["text"]) and p["text"][-1].isalnum() and not y[-1:].isalnum():
                    p["text"] += re.search(r"\W+$", y).group()
            out += [dict(w) for w in ws]
        if q:
            out.append(q)
    for p, w in zip(out, out[1:]):
        if w["start"] < p["end"]:
            p["end"] = max(p["start"], w["start"])
    return out


def second_opinion(wav, out, lang, glossary):
    """Listen again with the large model, which spells much better but may skip a whole sentence.

    So the large one says what is written, and the small one fills in what it skipped.
    """
    log(f"listening again with the large model ({mem_available_mb()} MB RAM available)")
    tmp = Path(wav).with_name("big.json")
    p = subprocess.run([sys.executable, __file__, "--worker", str(wav), str(tmp), str(BIG_MODEL), lang, glossary, ""],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if p.returncode or not tmp.is_file() or not read_json(tmp)["words"]:
        log(f"the large model failed ({p.returncode}), keeping the small one: {p.stderr.strip()[-200:]}")
        return
    first = read_json(out)
    write_json(out, {**first, "model": f"large-v3-turbo + {first['model']}", "words": fill_gaps(read_json(tmp)["words"], first["words"])})


def transcribe(video, out, model="auto", lang="pt", glossary="", fillers=False, first_s=None, best=False):
    """Run each attempt in its own process so the model memory is freed, falling back to smaller models.

    best also uses the large model when it is installed, the video is short enough and there is memory to spare.
    """
    extra = FILLERS.get(lang, "") if fillers else ""
    p = Path(video).resolve()
    key = f"{p}|{p.stat().st_mtime_ns}|{p.stat().st_size}|{lang}|{model}|{glossary}|{extra}|{first_s}"
    best = best and model == "auto" and (BIG_MODEL / "model.bin").is_file()
    key += "|best" if best else ""
    if Path(out).is_file() and read_json(out).get("source_key") == key:
        log("reusing the transcript in", out)      # keeps corrections made by hand in the file
        return
    if not probe(video)["acodec"]:
        write_json(out, {"model": None, "language": None, "words": []})
        return
    order = ["small", "base", "tiny"] if model == "auto" else [model]
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-af", "aresample=async=1:first_pts=0",
             "-ac", 1, "-ar", 16000, *(["-t", first_s] if first_s else []), wav])
        for m in order:
            log(f"transcribing with '{m}' ({mem_available_mb()} MB RAM available)")
            p = subprocess.run([sys.executable, __file__, "--worker", str(wav), str(out), m, lang, glossary, extra],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if p.returncode == 0:
                if best and min(probe(video)["duration"], first_s or 1e9) <= BIG_LONGEST_S and mem_available_mb() >= BIG_NEEDS_MB:
                    second_opinion(wav, out, lang, glossary)
                write_json(out, {**read_json(out), "source_key": key})
                return
            log(f"model '{m}' failed ({p.returncode}): {p.stderr.strip()[-300:]}")
            # Only a lack of memory justifies a smaller model. Any other error would just repeat.
            if p.returncode not in (-9, -6, 137) and not re.search("alloc|MemoryError|out of memory", p.stderr):
                break
    raise SystemExit("Transcription failed. See the message above.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:8])
        sys.exit()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--model", default="auto", help="auto, small, base, tiny or another faster-whisper model")
    ap.add_argument("--lang", default="pt", help="language code or 'auto'")
    ap.add_argument("--glossary", default="", help="names and terms to spell correctly, comma separated")
    ap.add_argument("--fillers", action="store_true", help="also write hesitations such as 'ééé' and 'hum'")
    a = ap.parse_args()
    transcribe(a.video, a.out, a.model, a.lang, a.glossary, a.fillers)
    print(a.out)
