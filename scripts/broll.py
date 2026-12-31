"""Local B-roll: photos and videos from the church's own folder, placed on the spoken word that names them.

A file is matched by the words in its name (batismo-no-rio.jpg) or by 'acervo.json' in the same folder:
{"IMG_1234.jpg": {"palavras": ["batismo", "águas"], "origem": "Batismo de março, foto da equipe IFC"}}
"""
import hashlib
from pathlib import Path

from common import norm, read_json

IMG = {".jpg", ".jpeg", ".png", ".webp"}
VID = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
GENERIC = {"foto", "fotos", "video", "videos", "imagem", "image", "whatsapp", "igreja", "final", "copia", "culto", "para", "como"}


def index(folder):
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise SystemExit(f"B-roll folder not found: {folder}")
    side = folder / "acervo.json"
    meta = read_json(side) if side.is_file() else {}
    out = []
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() not in IMG | VID or not p.is_file():
            continue
        m = meta.get(str(p.relative_to(folder)), meta.get(p.name, {}))
        keys = [norm(k) for k in m.get("palavras", [])]
        if not keys:
            name = "".join(c if c.isalpha() else " " for c in p.stem)
            keys = [norm(k) for k in name.split() if len(norm(k)) >= 4 and norm(k) not in GENERIC]
        out.append({"file": str(p.resolve()), "keys": keys, "kind": "image" if p.suffix.lower() in IMG else "video",
                    "origin": m.get("origem", f"acervo local: {folder.name}/{p.relative_to(folder)}")})
    return out


def same(word, key):
    """Exact word, or a plural or other short ending of a word with five letters or more."""
    return word == key or (len(key) >= 5 and len(word) >= 5 and abs(len(word) - len(key)) <= 2
                           and (word.startswith(key) or key.startswith(word)))


def choose(words, items, seconds=2.2, gap=5.0, first=2.5, limit=6):
    """At most one insert every few seconds, never over the opening, each file used once."""
    out, last, used = [], -99.0, set()
    end = words[-1]["end"] if words else 0
    for w in words:
        if len(out) >= limit or w["start"] < first or w["start"] - last < gap or w["start"] + 1 > end:
            continue
        it = next((i for i in items if i["file"] not in used and any(same(norm(w["text"]), k) for k in i["keys"])), None)
        if it:
            used.add(it["file"])
            last = w["start"]
            out.append({"id": f"B{len(out) + 1}", "kind": "broll", "action": "cut-in", "file": it["file"], "media": it["kind"],
                        "sha256": hashlib.sha256(Path(it["file"]).read_bytes()).hexdigest(), "origin": it["origin"],
                        "keyword": w["text"], "word_source_start": w["src"], "seconds": seconds})
    return out


def place(plan, inserts):
    """Output times for the inserts whose word is still in the edit."""
    out = []
    for b in inserts:
        w = next((w for w in plan["words"] if abs(w["src"] - b["word_source_start"]) < .15), None)
        if w and b["action"] == "cut-in" and Path(b["file"]).is_file():
            a = max(0, int((w["start"] - .1) * plan["fps"]))
            z = min(plan["total_frames"], a + int(b["seconds"] * plan["fps"]))
            out.append({**b, "f0": a, "f1": z})
    return out
