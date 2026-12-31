"""Shared helpers for the Edit-Motion skill. Standard library, numpy and PIL only."""
import copy
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
STYLES, PROFILES, FONTS = SKILL / "styles", SKILL / "profiles", SKILL / "fonts"
MODELS = SKILL / "models"
BIG_MODEL = SKILL / "cache" / "modelo-grande"     # large-v3-turbo, only where somebody put it: docs/modelo-transcricao.md
# Learned rules live outside the scripts so that an update never overwrites them.
RULES = Path(os.environ.get("EDIT_MOTION_RULES", SKILL / "rules"))
THREADS = int(os.environ.get("EDIT_MOTION_THREADS", 0)) or min(4, os.cpu_count() or 4)
VENV = Path(os.environ.get("EDIT_MOTION_VENV", SKILL / ".venv"))
SR = 48000

# Fractions of the frame that the Instagram interface covers (top bar, caption and buttons).
SAFE = {"top": 0.14, "bottom": 0.35, "left": 0.07, "right": 0.07}

DEFAULTS = {
    "schema": 1,
    "name": "default",
    "origin": "preset",
    "font": {"file": "Montserrat-ExtraBold.ttf", "family": "Montserrat ExtraBold", "uppercase": False},
    "caption": {
        "enabled": True,
        "min_width_pct": 8.5,       # letters are never smaller than this % of the frame width
        "min_page_s": 0.7,          # a page shorter than this cannot be read
        "shadow_pct": 0.14,         # drop shadow, % of frame height
        "size_pct": 3.6,            # letter size (em) as % of frame height
        "color": "#FFFFFF",
        "highlight_color": "#C8F52A",
        "upcoming_color": None,     # colour of words not spoken yet, null = same as color
        "outline_color": "#000000",
        "outline_pct": 0.28,        # % of frame height
        "box_color": None,          # rounded box behind the text, null = none
        "box_opacity": 0.9,
        "center_y_pct": 58.0,       # vertical centre of the caption, % of height
        "words_per_page": 3,
        "max_lines": 2,
    },
    "emphasis": {
        "enabled": True, "size_pct": 6.5, "color": "#C8F52A", "outline_color": "#000000",
        "center_y_pct": 22.0, "min_gap_s": 3.5, "duration_s": 1.3,
        "never": [],                # words that are never animated
    },
    "rhythm": {
        "target_cuts_per_minute": 20, "min_scene_s": 1.2,
        "punch_in_zoom": 1.12, "punch_in_ms": 160, "drift_zoom": 0.03,
    },
    "transition": {"type": "cut", "ms": 120},   # cut | flash | zoom
    "pauses": {
        "max_pause_ms": 350,        # longer pauses are shortened
        "keep_pause_ms": 140,       # natural breath left at each shortened pause
        "margin_before_ms": 60, "margin_after_ms": 90,
        "silence_boost_db": 0,      # raise to treat more low sound as silence
        "breath_threshold_db": -26, # audible breath above this (relative to speech level) is removed
        "min_saving_ms": 150,       # a cut that saves less than this only makes the picture nervous
    },
    "speech": {
        "fillers": "safe",          # off | safe (cuts hesitations, lists the rest) | all (cuts "ne", "tipo" too)
        "retakes": "safe",          # off | safe (cuts abandoned attempts, lists doubtful ones)
        "never_cut": [],            # words that are never cut as fillers
        "always_cut": [],           # words that are always cut as fillers
    },
    "hook": {"text": None, "seconds": 3.0, "size_pct": 5.6},
    "recipe": None,                 # the axes chosen by recipes.py, for the report
    "output": {"min_width": 720},   # a horizontal source is enlarged to this width, so that the text is crisp
    "motion": {                     # motion design layer, see motion.py. The preset 'impacto' turns it on
        "enabled": False,
        "engine": "cinetico",       # cinetico (kinetic.py: letters with physics, depth, transitions) | classico (only libass)
        "skip": "",                 # effects of kinetic.py to leave out of this video: "congela, macro, recorte, tremor, rgb, onda..."
        "accent": None,             # null = highlight colour of the captions
        "ink": "#121016", "paper": "#FFFFFF",
        "hook_size_pct": 7.5,       # largest letter of the title, % of height. It shrinks to fit
        "word_size_pct": 11.0,      # largest letter of the giant words
        "closing_size_pct": 6.2,
        "takeover_s": 0.85,         # how long a giant word may stand in for the captions when only their place is free
        "tilt": 3.0,                # degrees of the giant words
        "kick_zoom": 0.05,          # extra zoom that hits with a giant word and fades in half a second
        "shake": 0.010,             # shake with the strongest words, fraction of the width, 0 = none
        "flash": 0.55,              # strength of the flash that opens the closing card
        "progress": True,
        "cards_per_minute": 4.0, "card_s": 1.3,
        "closing": True, "closing_max_words": 14, "closing_dark": 0.62, "closing_hold_s": 0.9,
        "sounds": True, "sounds_db": -13.0,     # against the level of the voice (the recipe sets it per sound set)
        "sounds_trim_db": -11.0,    # Design rule: the effects only mark the movement, well under the voice
        "music_auto": True,         # Design rule: a low bed under every cut. Without his file, trilha.py makes one here
        "music_db": -25.0,          # bed against the voice while somebody speaks
        "music_duck": 1.6,          # the bed rises this much (x1.6 = +4 dB) only where nobody speaks
        "music_fade_in_s": 1.5, "music_fade_out_s": 2.5,
        # What recipes.py varies from one video to the next
        "shape": "bloco",           # giant words: bloco | pilula | faixa (band from the edge) | sublinhado | tela (full screen)
        "hook_look": "pilhas",      # title: pilhas (stacked cards) | faixa (band across) | tela (full screen, quick)
        "word_mark": "caixa",       # spoken word in the captions: caixa | cor | linha
        "sound_set": "classico",    # classico | suave | tambor
        # What a family of recipes.py adds. All of it is off in the plain looks
        "display": None,            # font of title, giant words and closing: {"file", "family", "italic", "upper"}
        "small": None,              # font of the small line over a 'dupla' title, same keys
        "block": None,              # ground of 'barra' and of the 'caixa' title when it is not the accent, with block_ink on it
        "block_ink": None,
        "closing_look": "caixa",    # strong words of the closing phrase: caixa | cor
        "grade": None,              # colour of the picture: noite | quente | turquesa | pb
        "frame": None,              # rounded frame around the picture: accent | paper | ink
        "fade": False,              # the lower half gets darker, for light captions without a box
        "header": None,             # scene families, light look: "left text|right text" over the progress line
        "signature": None,          # small line under the closing phrase, the same in the whole series
    },
    "audio": {"lufs": -14.0, "true_peak": -1.5},
    "safe_area": dict(SAFE),
}


def log(*a):
    print("[edit-motion]", *a, file=sys.stderr, flush=True)


def run(cmd, **kw):
    """Run a command, raising with the tail of stderr when it fails."""
    p = subprocess.run([str(c) for c in cmd], stdin=subprocess.DEVNULL, capture_output=True, **kw)
    if p.returncode:
        err = p.stderr if isinstance(p.stderr, str) else p.stderr.decode("utf8", "replace")
        raise RuntimeError(f"{Path(str(cmd[0])).name} failed ({p.returncode}): {err[-1500:]}")
    return p


def read_json(p):
    return json.loads(Path(p).read_text("utf8"))


def write_json(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2, default=float) + "\n", "utf8")


def merge(base, over):
    out = copy.deepcopy(base)           # a style that is changed later must never change the defaults
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_style(ref):
    """Accept a preset name, a saved profile name or a path to a JSON file."""
    cands = [Path(ref).expanduser(), PROFILES / f"{ref}.json", STYLES / f"{ref}.json"]
    for c in cands:
        if c.is_file():
            d = read_json(c)
            style = merge(DEFAULTS, d.get("style", d))
            if d.get("measured", {}).get("dna"):
                style["reference_dna"] = d["measured"]["dna"]
                style["reference_info"] = {"caption": d["measured"].get("caption") or {}, "colors": d["measured"].get("dominant_colors", [])}
            return style
    names = sorted({p.stem for d in (STYLES, PROFILES) for p in d.glob("*.json")})
    raise SystemExit(f"Style '{ref}' not found. Available: {', '.join(names)}")


def set_param(style, assignment):
    """Apply 'caption.words_per_page=2' to a style dict."""
    key, _, raw = assignment.partition("=")
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        val = raw
    node, parts = style, key.split(".")
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            raise SystemExit(f"Unknown parameter: {key}")
        node = node[p]
    if parts[-1] not in node:
        raise SystemExit(f"Unknown parameter: {key}")
    node[parts[-1]] = val


def probe(path):
    d = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]).stdout)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    if not v:
        raise RuntimeError(f"No video stream in {path}")
    w, h = v["width"], v["height"]
    rot = next((int(x["rotation"]) for x in v.get("side_data_list", []) if "rotation" in x), 0)
    if abs(rot) % 180 == 90:
        w, h = h, w

    def rate(s):
        n, _, m = (s or "0/1").partition("/")
        return float(n) / float(m or 1) if float(m or 1) else 0.0
    fps = rate(v.get("avg_frame_rate")) or rate(v.get("r_frame_rate")) or 30.0
    return {"width": w, "height": h, "fps": round(fps, 3), "duration": float(d["format"]["duration"]),
            "vcodec": v["codec_name"], "pix_fmt": v.get("pix_fmt"), "transfer": v.get("color_transfer"),
            "acodec": a["codec_name"] if a else None}


def decode_audio(path, sr, channels):
    """Decode to an int16 numpy array of shape (n, channels), aligned to t=0."""
    import numpy as np
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-af", "aresample=async=1:first_pts=0",
               "-ac", channels, "-ar", sr, "-f", "s16le", "-"]).stdout
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, channels)


def envelope_db(path, hop=0.01):
    """Speech band level in dBFS, one value per 10 ms."""
    import numpy as np
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-af",
               "aresample=async=1:first_pts=0,highpass=f=90", "-ac", 1, "-ar", 16000, "-f", "s16le", "-"]).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    n = int(16000 * hop)
    x = x[: len(x) // n * n].reshape(-1, n)
    rms = np.sqrt((x ** 2).mean(axis=1) + 1e-12)
    rms = np.convolve(rms, np.ones(3) / 3, mode="same")
    return 20 * np.log10(rms + 1e-6)


def frames_iter(path, fps, width, height, vf_extra="", gray=False):
    """Stream decoded frames as numpy arrays without holding the video in memory."""
    import numpy as np
    vf = f"{vf_extra + ',' if vf_extra else ''}fps={fps},scale={width}:{height}"
    ch = 1 if gray else 3
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", vf, "-f", "rawvideo",
                          "-pix_fmt", "gray" if gray else "rgb24", "-"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    size = width * height * ch
    try:
        while True:
            b = p.stdout.read(size)
            if len(b) < size:
                break
            yield np.frombuffer(b, np.uint8).reshape((height, width) if gray else (height, width, 3))
    finally:
        p.stdout.close()
        p.wait()


def font_path(style):
    f = Path(style["font"]["file"]).expanduser()
    f = f if f.is_absolute() else FONTS / f
    if not f.is_file():
        raise SystemExit(f"Font file not found: {f}")
    return f


def ass_font_scale(path):
    """libass sizes fonts by winAscent+winDescent. Return ASS size per pixel of em."""
    b = Path(path).read_bytes()
    n = struct.unpack(">H", b[4:6])[0]
    t = {b[12 + 16 * i:16 + 16 * i]: struct.unpack(">I", b[20 + 16 * i:24 + 16 * i])[0] for i in range(n)}
    upem = struct.unpack(">H", b[t[b"head"] + 18:t[b"head"] + 20])[0]
    asc, desc = struct.unpack(">HH", b[t[b"OS/2"] + 74:t[b"OS/2"] + 78])
    return (asc + desc) / upem


def ass_color(hexcolor, alpha=0):
    r, g, b = re.findall("..", hexcolor.lstrip("#"))
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def luma(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def contrast(a, b):
    """WCAG contrast ratio of two hex colours, from 1 to 21."""
    def lum(h):
        v = [x / 255 for x in hex_rgb(h)]
        v = [x / 12.92 if x <= .03928 else ((x + .055) / 1.055) ** 2.4 for x in v]
        return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]
    x, y = sorted((lum(a), lum(b)))
    return (y + .05) / (x + .05)


def lighten(h, against, least=4.5):
    """Mix a colour with white until it stands out from a dark one. The hue stays recognisable."""
    rgb, k = hex_rgb(h), 0.0
    while k < 1 and contrast(h, against) < least:
        k += .05
        h = "#%02X%02X%02X" % tuple(int(c + (255 - c) * min(k, 1)) for c in rgb)
    return h


def legible(style, W, H):
    """Size, outline and colours that can be read over any picture. Returns what changed, in plain words."""
    c, e, notes = style["caption"], style["emphasis"], []
    least = round(c["min_width_pct"] * W / H, 2)
    if c["size_pct"] < least:
        notes.append(f"A letra subiu de {c['size_pct']}% para {least}% da altura, o mínimo para ler no celular.")
        c["size_pct"] = least
    if c["box_color"]:
        if contrast(c["color"], c["box_color"]) < 4.5:
            c["color"] = max("#000000", "#FFFFFF", key=lambda x: contrast(x, c["box_color"]))
            notes.append("A cor da letra mudou para contrastar com a caixa.")
        if contrast(c["highlight_color"], c["box_color"]) < 3:
            c["highlight_color"] = c["color"]
    else:
        if luma(hex_rgb(c["color"])) < 128:
            c["color"], c["outline_color"] = "#FFFFFF", "#000000"
            notes.append("Letra escura sem caixa só funciona em fundo claro, então usei letra branca com contorno preto.")
        if contrast(c["color"], c["outline_color"]) < 4.5:
            c["outline_color"] = "#000000"
        c["outline_pct"] = max(c["outline_pct"], .28)
        new = lighten(c["highlight_color"], c["outline_color"], 7)
        if new != c["highlight_color"]:
            notes.append(f"A cor de destaque foi clareada de {c['highlight_color']} para {new}, para aparecer sobre o contorno preto.")
            c["highlight_color"] = new
    if luma(hex_rgb(e["outline_color"])) > 128 and not c["box_color"] or contrast(e["color"], e["outline_color"]) < 7:
        e["outline_color"] = "#000000"
        e["color"] = lighten(e["color"], "#000000", 7)
    return notes


def mem_available_mb():
    """The smaller of what the machine and the container still have."""
    try:
        room = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1)) // 1024
    except (OSError, AttributeError):
        room = 99999
    try:
        g = Path("/sys/fs/cgroup")
        top = (g / "memory.max").read_text().strip()
        if top != "max":
            cache = int(re.search(r"^inactive_file (\d+)", (g / "memory.stat").read_text(), re.M).group(1))
            room = min(room, (int(top) - int((g / "memory.current").read_text()) + cache) // 2**20)
    except (OSError, AttributeError, ValueError):
        pass
    return room


def norm(t):
    """Lower case letters and digits without accents, for comparing words."""
    import unicodedata
    t = unicodedata.normalize("NFD", t.lower())
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in t if unicodedata.category(c) != "Mn"))


def runs(mask):
    """Start and end (exclusive) of each stretch of true values."""
    import numpy as np
    return np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(int), 0])).reshape(-1, 2)
