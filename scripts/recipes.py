#!/usr/bin/env python3
"""Visual recipes with memory: every video of a series gets another combination of colour, shape, captions, title, rhythm,
font and sound, chosen by the theme of the speech and by what the last videos already used.

The history lives outside the scripts (rules/historico/receitas.json), so an update never erases it. Standard library only."""
import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RULES, norm, read_json, write_json  # noqa: E402

PAIR_WINDOW = 5             # palette + shape never comes back within this many videos, not even when asked by hand
FAMILY_WINDOW = 5           # nor does a family of the AI Producer collection
FULL_WINDOW = 60            # the complete combination never comes back within this many videos
SIGNATURE = "EditMotion"

# accent: cards and spoken word. ink: dark. paper: light. All accents read on black (7:1) and carry dark text.
PALETTES = {
    "ouro": {"accent": "#FFD21F", "ink": "#121016", "paper": "#FFFFFF"},
    "fogo": {"accent": "#FF8A3D", "ink": "#240B05", "paper": "#FFF1E4"},
    "ceu": {"accent": "#5CCBFF", "ink": "#06182E", "paper": "#FFFFFF"},
    "esmeralda": {"accent": "#35E0A1", "ink": "#04231B", "paper": "#F3FFF8"},
    "lilas": {"accent": "#CDA8FF", "ink": "#1D0F38", "paper": "#FFFFFF"},
    "rosa": {"accent": "#FF93AE", "ink": "#2E0A18", "paper": "#FFF7F2"},
    "areia": {"accent": "#EBCB98", "ink": "#2C1B0F", "paper": "#FFFAF0"},
    "limao": {"accent": "#C6F03A", "ink": "#12210A", "paper": "#FFFFFF"},
    # block: ground of bars and boxes, for colours too dark to be read as letters
    "rubro": {"accent": "#FF8577", "ink": "#1F0707", "paper": "#FFFFFF", "block": "#C4122B", "block_ink": "#FFFFFF"},
    "cobalto": {"accent": "#9DBDFF", "ink": "#060F33", "paper": "#FFFFFF", "block": "#1F36E0", "block_ink": "#FFFFFF"},
    "pessego": {"accent": "#FFC9A3", "ink": "#10201F", "paper": "#FFF6EE"},
    # palco-papel: light accent for the caption mark, one deep blue (block) for every drawing on the paper
    # cenas: the accent is the current word of the caption, on ivory (dark gold) or as a box under dark letters (mustard)
    "marfim": {"accent": "#7F5F12", "ink": "#2A2620", "paper": "#FFFDF7", "block": "#7F5F12", "block_ink": "#FFFDF7"},
    "retro": {"accent": "#F4B63A", "ink": "#10212B", "paper": "#FFF4DE", "block": "#CB4431", "block_ink": "#FFF4DE"},
    "azul": {"accent": "#5CCBFF", "ink": "#10233F", "paper": "#FFF8EC", "block": "#1D4ED8", "block_ink": "#FFFFFF"},
}
OLD_SHAPES, OLD_HOOKS, OLD_MARKS = "bloco pilula faixa sublinhado tela", "pilhas faixa tela", "caixa cor linha"
SHAPES = (*OLD_SHAPES.split(), "brilho", "serifa", "contorno", "papel", "oval", "pb", "barra", "cinetica")
HOOKS = (*OLD_HOOKS.split(), "caixa", "dupla", "papel", "brilho", "contorno", "texto")
MARKS = (*OLD_MARKS.split(), "espera", "solta")
CAPTIONS = {
    "baixa": {"center_y_pct": 60, "size_pct": 4.8, "words_per_page": 3},
    "baixa-grande": {"center_y_pct": 58, "size_pct": 5.8, "words_per_page": 2},
    "media": {"center_y_pct": 53, "size_pct": 4.8, "words_per_page": 4},
    "peito": {"center_y_pct": 46, "size_pct": 5.2, "words_per_page": 3},
    "emenda": {"center_y_pct": 44.5, "size_pct": 4.8, "words_per_page": 2},   # on the seam of the paper stage (palco-papel)
}
CAPTIONS["cena"] = {"center_y_pct": 61, "size_pct": 4.5, "min_width_pct": 8, "words_per_page": 3}      # on the chest, under the chin that cenas.py keeps above it
FONTS = {
    "montserrat-media": {"file": "Montserrat-Medium.ttf", "family": "Montserrat Medium", "uppercase": False},
    "montserrat": {"file": "Montserrat-ExtraBold.ttf", "family": "Montserrat ExtraBold", "uppercase": False},
    "poppins": {"file": "Poppins-Bold.ttf", "family": "Poppins", "uppercase": False},
    "montserrat-caixa": {"file": "Montserrat-Black.ttf", "family": "Montserrat Black", "uppercase": True},
    "poppins-caixa": {"file": "Poppins-Bold.ttf", "family": "Poppins", "uppercase": True},
    "serifa": {"file": "DMSerifDisplay-Regular.ttf", "family": "DM Serif Display", "uppercase": False},
    "archivo-caixa": {"file": "ArchivoBlack-Regular.ttf", "family": "Archivo Black", "uppercase": True},
    "mao": {"file": "CaveatBrush-Regular.ttf", "family": "Caveat Brush", "uppercase": False},
}
OLD_FONTS = "montserrat poppins montserrat-caixa poppins-caixa"
RHYTHMS = {
    "calmo": {"rhythm": {"target_cuts_per_minute": 14, "punch_in_zoom": 1.08, "punch_in_ms": 260, "drift_zoom": .03}, "transition": {"type": "zoom", "ms": 280},
              "motion": {"kick_zoom": .03, "shake": 0, "tilt": 1.5, "cards_per_minute": 2.5, "card_s": 1.5, "flash": .3}},
    "medio": {"rhythm": {"target_cuts_per_minute": 21, "punch_in_zoom": 1.13, "punch_in_ms": 180, "drift_zoom": .04}, "transition": {"type": "zoom", "ms": 200},
              "motion": {"kick_zoom": .045, "shake": .005, "tilt": 2.5, "cards_per_minute": 3.5, "card_s": 1.3, "flash": .45}},
    "intenso": {"rhythm": {"target_cuts_per_minute": 27, "punch_in_zoom": 1.18, "punch_in_ms": 140, "drift_zoom": .05}, "transition": {"type": "flash", "ms": 130},
                "motion": {"kick_zoom": .06, "shake": .010, "tilt": 3.5, "cards_per_minute": 4.5, "card_s": 1.2, "flash": .6}},
}
SOUNDS = {"classico": -13.0, "suave": -15.0, "tambor": -12.0}     # level against the voice

# Families learned from the presets of the AI Producer by OpusClip, frame by frame. Only the technique: no asset, text or footage of the
# presets is used. axes: what each one may vary. look: what it always is. The letters are open fonts (OFL).
ANTON = {"file": "Anton-Regular.ttf", "family": "Anton", "italic": False, "upper": True}
ARCHIVO = {"file": "ArchivoBlack-Regular.ttf", "family": "Archivo Black", "italic": False, "upper": True}
BLACK = {"file": "Montserrat-Black.ttf", "family": "Montserrat Black", "italic": False, "upper": True}
HAND = {"file": "CaveatBrush-Regular.ttf", "family": "Caveat Brush", "italic": False, "upper": False}
SERIF = {"file": "DMSerifDisplay-Regular.ttf", "family": "DM Serif Display", "italic": False, "upper": False}
ITALIC = {"file": "InstrumentSerif-Italic.ttf", "family": "Instrument Serif", "italic": True, "upper": False}
SLANT = {"file": "Poppins-BlackItalic.ttf", "family": "Poppins Black", "italic": True, "upper": False}
LEVE = {"file": "Montserrat-Light.ttf", "family": "Montserrat Light", "italic": False, "upper": True}
MEDIA = {"file": "Montserrat-Medium.ttf", "family": "Montserrat Medium", "italic": False, "upper": True}
FAMILIES = {
    "livre": {"presets": [], "about": "looks próprios do impacto, sem família do Producer",
              "axes": {"paleta": "ouro fogo ceu esmeralda lilas rosa areia limao", "forma": OLD_SHAPES, "marca": OLD_MARKS, "gancho": OLD_HOOKS, "fonte": OLD_FONTS}, "look": {}},
    "serifa-dourada": {"presets": ["Golden Serif Headroom", "Office Desk Explainer"], "about": "título em serifa com traço de caneta, palavra circulada à mão, legenda em caixa clara que acende",
                       "axes": {"paleta": "areia ouro", "forma": "oval", "marca": "espera", "gancho": "texto", "fonte": "poppins", "legenda": "media baixa", "ritmo": "calmo medio"},
                       "look": {"display": SERIF, "closing_look": "cor", "grade": "quente"}, "caption": {"color": "#17130F", "upcoming_color": "#8A8580", "box_color": "#FFFFFF"}},
    "duas-vozes": {"presets": ["Founder Car Confessional", "Dim Room Glass Timeline", "Story Arc Charts"], "about": "linha pequena sem serifa e palavra enorme em serifa itálica, sem cartela, com base escurecida",
                   "axes": {"paleta": "ceu areia pessego", "forma": "serifa", "marca": "espera", "gancho": "dupla", "fonte": "montserrat poppins", "legenda": "baixa media", "ritmo": "calmo medio"},
                   "look": {"display": ITALIC, "closing_look": "cor", "fade": True}, "caption": {"upcoming_color": "#A9A9A9"}},
    "brilho-noturno": {"presets": ["Night Glow Caps", "Desk Mic Globe Pop", "Wood Studio Serif"], "about": "letras com brilho de neon sobre imagem escurecida",
                       "axes": {"paleta": "ouro esmeralda limao lilas", "forma": "brilho", "marca": "cor", "gancho": "brilho", "fonte": "montserrat-caixa montserrat", "legenda": "baixa baixa-grande"},
                       "look": {"display": BLACK, "closing_look": "cor", "grade": "noite"}},
    "bloco-amarelo": {"presets": ["Yellow Block Words", "Yellow Keyword Hustle", "Retro Pop-Up Windows"], "about": "linha à mão e bloco condensado enorme, legenda em serifa colorida",
                      "axes": {"paleta": "ouro limao fogo", "forma": "cinetica", "marca": "solta", "gancho": "dupla", "fonte": "serifa", "legenda": "baixa media", "ritmo": "medio intenso"},
                      "look": {"display": ANTON, "small": HAND}, "caption": {"color": "accent"}},
    "contorno-cinema": {"presets": ["Awards Night Recap", "Red Film Montage"], "about": "letras condensadas que nascem em contorno e se preenchem",
                        "axes": {"paleta": "areia ceu esmeralda", "forma": "contorno", "marca": "linha", "gancho": "contorno", "fonte": "poppins montserrat", "legenda": "baixa media"},
                        "look": {"display": ANTON, "closing_look": "cor"}},
    "papel-rasgado": {"presets": ["Torn Paper Chapters", "Lantern Home Marker", "Cut-Paper Conversation"], "about": "tiras de papel rasgado com letra à mão",
                      "axes": {"paleta": "rosa lilas esmeralda", "forma": "papel", "marca": "caixa", "gancho": "papel", "fonte": "poppins montserrat", "legenda": "media baixa"},
                      "look": {"display": HAND, "grade": "quente"}},
    "nota-a-mao": {"presets": ["Lowercase Bedroom Notes", "Van Vlog Doodles", "Atelier Handwritten Interview"], "about": "anotação à mão com palavra circulada e legenda manuscrita",
                   "axes": {"paleta": "pessego limao rosa", "forma": "oval", "marca": "cor", "gancho": "texto", "fonte": "mao", "legenda": "baixa-grande peito"},
                   "look": {"display": HAND, "closing_look": "cor", "frame": "paper"}},
    "faixa-vermelha": {"presets": ["Red Bar Split Screen", "Pastel Podcast Memes"], "about": "barra vermelha com letra branca que se abre da esquerda",
                       "axes": {"paleta": "rubro", "forma": "barra", "marca": "espera", "gancho": "caixa", "fonte": "montserrat poppins", "legenda": "baixa media", "ritmo": "medio intenso"},
                       "look": {"display": ARCHIVO}, "caption": {"upcoming_color": "#A9A9A9"}},
    "caixa-cobalto": {"presets": ["Window Desk Serif", "Monitor Glow Course", "Cobalt Word Cards"], "about": "caixa azul cobalto com serifa branca",
                      "axes": {"paleta": "cobalto", "forma": "barra", "marca": "solta", "gancho": "caixa", "fonte": "serifa", "legenda": "baixa baixa-grande", "ritmo": "medio calmo"},
                      "look": {"display": SERIF, "grade": "noite"}},
    "soco-pb": {"presets": ["Orange Keyword Punch", "Fast Paper Collage"], "about": "a imagem perde a cor no instante da palavra forte",
                "axes": {"paleta": "fogo rubro", "forma": "pb", "marca": "caixa", "gancho": "pilhas", "fonte": "archivo-caixa montserrat-caixa", "legenda": "baixa media", "ritmo": "intenso medio"},
                "look": {"display": ARCHIVO}},
    "cine-turquesa": {"presets": ["Teal Podcast Words", "Salon Owner Talking Head", "Black Hoodie Talking Head"], "about": "cor de cinema turquesa e poucas palavras grandes cor de pêssego",
                      "axes": {"paleta": "pessego ceu", "forma": "serifa", "marca": "solta", "gancho": "texto", "fonte": "montserrat poppins", "legenda": "baixa-grande", "ritmo": "medio calmo"},
                      "look": {"display": SERIF, "closing_look": "cor", "grade": "turquesa"}, "caption": {"color": "accent"}},
    "cinetica-pastel": {"presets": ["Pastel Kinetic Podcast", "Sky Blue Kinetic"], "about": "linhas inclinadas em cores alternadas que entram dos lados",
                        "axes": {"paleta": "lilas ceu rosa", "forma": "cinetica", "marca": "cor", "gancho": "dupla", "fonte": "poppins", "legenda": "baixa peito", "ritmo": "medio intenso"},
                        "look": {"display": SLANT, "closing_look": "cor"}},
    "contagem-neon": {"presets": ["Gym Coach Countdown", "Gym Promo Bold Caps"], "about": "faixas verde-limão, letra em caixa alta e moldura escura",
                      "axes": {"paleta": "limao", "forma": "barra", "marca": "linha", "gancho": "pilhas", "fonte": "montserrat-caixa", "legenda": "media baixa", "ritmo": "medio intenso"},
                      "look": {"display": BLACK, "grade": "noite", "frame": "ink"}},
    "pb-rubro": {"presets": ["Grainy Collage Kinetic", "Red Caps Podcast", "Cinematic Gym Motivation"], "about": "vídeo inteiro em preto e branco, com serifa itálica e uma única cor",
                 "axes": {"paleta": "rubro fogo ouro", "forma": "serifa", "marca": "cor", "gancho": "dupla", "fonte": "montserrat", "legenda": "baixa media", "ritmo": "medio intenso"},
                 "look": {"display": ITALIC, "closing_look": "cor", "grade": "pb"}},
    "moldura": {"presets": ["Restaurant Founder Frames", "Bright Desk Word Pop", "Restaurant Documentary"], "about": "vídeo dentro de moldura arredondada, com serifa clássica",
                "axes": {"paleta": "esmeralda areia ceu", "forma": "contorno", "marca": "linha", "gancho": "caixa", "fonte": "serifa", "legenda": "media baixa", "ritmo": "calmo medio"},
                "look": {"display": SERIF, "closing_look": "cor", "frame": "accent"}},
    # Learned from the short-editing skill of video-agent-skills, adapted to the sermon and approved by the user on 2026-12-29
    # (test 20). Not a Producer preset: the paper stage on top, boards that stay and grow on the spoken word, caption on the seam.
    "palco-papel": {"presets": ["short-editing (video-agent-skills), adaptado e aprovado em 29/12/2026"],
                    "about": "palco de papel claro em cima com boards grandes que crescem na palavra falada, um azul só, legenda na emenda, câmera cheia no clímax",
                    "axes": {"paleta": "azul", "forma": "barra", "marca": "caixa", "gancho": "caixa", "fonte": "poppins montserrat", "legenda": "emenda", "ritmo": "calmo medio", "som": "suave classico"},
                    "look": {"display": BLACK, "closing_look": "cor"}, "caption": {"color": "#FFF8EC", "upcoming_color": "#9DB8D9", "box_color": "#10233F", "max_lines": 1}},
}
# Learned from two Reels measured on 2026-12-31 (analise/ANALISE-ALDERY.md). See cenas.py.
FAMILIES["luz-marfim"] = {"presets": ["Reels de referência claro, medido em 31/12/2026"], "about": "cenas que se alternam sobre marfim com luz e ouro fino: orador recortado, janela com lista e cartela desenhada",
                          "axes": {"paleta": "marfim", "forma": "sublinhado", "marca": "linha", "gancho": "texto", "fonte": "montserrat-media", "legenda": "cena", "ritmo": "calmo", "som": "suave"},
                          "look": {"display": MEDIA, "small": LEVE, "closing_look": "cor", "progress": False},
                          "caption": {"color": "#2A2620", "upcoming_color": "#857E70", "box_color": "#FFFDF7", "max_lines": 1, "pill": True}}
FAMILIES["faixas-retro"] = {"presets": ["Reels de referência colorido, medido em 31/12/2026"], "about": "cenas que se alternam sobre faixas inclinadas de cor: orador recortado com borda de papel, janela com lista e cartela desenhada",
                            "axes": {"paleta": "retro", "forma": "bloco", "marca": "caixa", "gancho": "texto", "fonte": "montserrat", "legenda": "cena", "ritmo": "medio", "som": "classico"},
                            "look": {"display": BLACK, "closing_look": "cor"},
                            "caption": {"color": "#FFF4DE", "upcoming_color": "#A9B7B8", "box_color": "#10212B", "max_lines": 1}}
BY_NAME = ("luz-marfim", "faixas-retro")    # out of the automatic rotation until the user approves them
# The paper stage needs a story or steps to draw. In the automatic rotation it only enters these themes; asking for it by
# name (--recipe familia=palco-papel) always works, because the agent who read the speech knows there is a board to draw.
PALCO_THEMES = ("historia", "ensino", "consolo", "fe")
AXES = {"familia": tuple(FAMILIES), "paleta": tuple(PALETTES), "forma": SHAPES, "legenda": tuple(CAPTIONS), "marca": MARKS, "gancho": HOOKS,
        "ritmo": tuple(RHYTHMS), "fonte": tuple(FONTS), "som": tuple(SOUNDS)}

# What suits each theme, best first. What is not listed is still possible, only less likely.
THEMES = {
    "guerra": {"familia": "brilho-noturno soco-pb pb-rubro bloco-amarelo faixa-vermelha contagem-neon",
        "paleta": "fogo ouro limao", "forma": "bloco tela faixa", "ritmo": "intenso medio", "som": "tambor classico", "gancho": "tela pilhas",
               "fonte": "montserrat-caixa poppins-caixa", "words": "guerra batalha luta exército inimigo soldado espada emboscada vitória demônio ataque"},
    "alerta": {"familia": "faixa-vermelha contagem-neon soco-pb pb-rubro caixa-cobalto brilho-noturno",
        "paleta": "limao ouro fogo ceu", "forma": "faixa bloco sublinhado", "ritmo": "medio intenso", "som": "classico tambor", "gancho": "faixa pilhas",
               "fonte": "montserrat-caixa montserrat", "words": "alerta cuidado perigo aviso evitar laço armadilha atento sensível discernir"},
    "consolo": {"familia": "duas-vozes moldura palco-papel serifa-dourada nota-a-mao cine-turquesa",
        "paleta": "ceu areia lilas esmeralda", "forma": "sublinhado pilula", "ritmo": "calmo", "som": "suave", "gancho": "faixa pilhas",
                "fonte": "poppins montserrat", "words": "socorro medo descanso colo fardo consolo cuidado livramento lágrima perto"},
    "fe": {"familia": "cinetica-pastel palco-papel brilho-noturno cine-turquesa caixa-cobalto duas-vozes",
        "paleta": "lilas ceu esmeralda ouro", "forma": "tela sublinhado pilula", "ritmo": "medio calmo", "som": "suave classico", "gancho": "tela faixa",
           "fonte": "poppins-caixa montserrat", "words": "fé olhos visão ver oração milagre anjos fogo céu espiritual revelar bênção"},
    "historia": {"familia": "palco-papel contorno-cinema moldura bloco-amarelo papel-rasgado cine-turquesa",
        "paleta": "areia fogo lilas ceu", "forma": "faixa bloco tela", "ritmo": "medio", "som": "classico tambor", "gancho": "faixa pilhas",
                 "fonte": "montserrat poppins", "words": "rei profeta versículo cidade texto história Eliseu Israel Síria capítulo"},
    "reconciliacao": {"familia": "serifa-dourada papel-rasgado duas-vozes moldura nota-a-mao cinetica-pastel",
        "paleta": "esmeralda rosa areia ceu", "forma": "pilula sublinhado faixa", "ritmo": "calmo medio", "som": "suave", "gancho": "pilhas faixa",
                      "fonte": "poppins montserrat", "words": "paz mesa banquete misericórdia perdão reconciliação recomeço vingança amor"},
    "humor": {"familia": "nota-a-mao papel-rasgado bloco-amarelo cinetica-pastel",
        "paleta": "limao rosa ouro", "forma": "pilula bloco", "ritmo": "intenso medio", "som": "classico", "gancho": "pilhas tela",
              "fonte": "poppins-caixa montserrat-caixa", "words": "criança engraçado risada desenho brincadeira lembra"},
    "ensino": {"familia": "palco-papel caixa-cobalto serifa-dourada contagem-neon duas-vozes nota-a-mao",
        "paleta": "ceu limao lilas ouro esmeralda", "forma": "faixa sublinhado bloco", "ritmo": "medio calmo", "som": "classico suave", "gancho": "pilhas faixa",
               "fonte": "montserrat poppins", "words": "aprenda porque significa entender princípio realidade"},
}


def where():
    return RULES / "historico" / "receitas.json"


def history():
    return read_json(where())["videos"] if where().is_file() else []


def remember(key, theme, recipe, status="escolhida", title=None):
    """One entry per video. Doing the same video again updates its entry and keeps its place in the order."""
    h = history()
    e = next((x for x in h if x["video"] == key), None)
    if not e:
        e = {"video": key}
        h.append(e)
    e.update({"data": datetime.date.today().isoformat(), "tema": theme, "receita": recipe, "estado": status, **({"titulo": title} if title else {})})
    write_json(where(), {"about": "Receitas já usadas, na ordem dos vídeos. Lido a cada edição por scripts/recipes.py.", "videos": h})


def guess(words):
    """Theme by the words, only for when nobody who read the speech has chosen."""
    said = [norm(w["text"]) for w in words]
    n = {t: sum(said.count(norm(x)) for x in d["words"].split()) for t, d in THEMES.items()}
    return max(n, key=n.get) if any(n.values()) else "ensino"


def parse(text):
    """'paleta=fogo, forma=faixa' to a dict, refusing what does not exist."""
    out = {}
    for x in (x.strip() for x in (text or "").split(",") if x.strip()):
        k, _, v = (y.strip() for y in x.partition("="))
        if k not in AXES or v not in AXES[k]:
            raise SystemExit(f"Receita desconhecida: {x}. Opções: " + "; ".join(f"{a}={'|'.join(o)}" for a, o in AXES.items()))
        out[k] = v
    return out


def near(h, key):
    """The other videos with their distance to this one. A video that is not in the history comes after all."""
    at = next((i for i, x in enumerate(h) if x["video"] == key), len(h))
    return [(abs(i - at), x["receita"]) for i, x in enumerate(h) if i != at]


def clash(recipe, others):
    """Why this recipe repeats a neighbour, or None."""
    for d, r in others:
        if d <= FULL_WINDOW and all(r.get(a) == recipe[a] for a in AXES):
            return f"combinação completa igual à de {d} vídeo(s) de distância"
        if d <= FAMILY_WINDOW and recipe["familia"] != "livre" and r.get("familia") == recipe["familia"]:
            return f"família igual à de {d} vídeo(s) de distância (mínimo {FAMILY_WINDOW + 1})"
        if d <= PAIR_WINDOW and (r.get("paleta"), r.get("forma")) == (recipe["paleta"], recipe["forma"]):
            return f"paleta e forma iguais às de {d} vídeo(s) de distância (mínimo {PAIR_WINDOW + 1})"
    return None


def choose(theme, key, wanted=None, h=None):
    """The recipe that suits the theme and was used least and longest ago. No dice: the same history gives the same answer."""
    if theme not in THEMES:
        raise SystemExit(f"Tema desconhecido: {theme}. Opções: {', '.join(THEMES)}")
    wanted, others = wanted or {}, near(history() if h is None else h, key)

    def cost(axis, v):
        likes = THEMES[theme].get(axis, "").split()
        # A calm message with drums is worse than a repeated colour, so rhythm and sound hold on to the theme.
        # A family outside the theme always comes after the last one of its list.
        c = 1.0 * likes.index(v) if v in likes else (40.0 if axis in ("ritmo", "som") else len(likes) + 1.0 if axis == "familia" else 3.0) if likes else 0
        c += (4.5 if axis == "familia" else 1.1) * sum(r.get(axis) == v for _, r in others)      # balance over the whole series: all the families come before a second round
        c += sum(6.0 / d for d, r in others if d <= 3 and r.get(axis) == v)      # and not like the last ones
        return c
    may = lambda f, a: FAMILIES[f]["axes"].get(a, " ".join(AXES[a])).split()  # noqa: E731
    if "familia" in wanted:
        families = [wanted["familia"]]
    else:                                           # the free looks only when no family can do what was asked by hand
        families = sorted((f for f in FAMILIES if f != "livre" and f not in BY_NAME and (f != "palco-papel" or theme in PALCO_THEMES)),
                          key=lambda f: (cost("familia", f), AXES["familia"].index(f)))
        families = [f for f in families if all(v in may(f, a) for a, v in wanted.items())] or ["livre"]
    why = None
    for f in families:
        opts = {a: [wanted[a]] if a in wanted else sorted(may(f, a), key=lambda v: (cost(a, v), AXES[a].index(v))) for a in AXES if a != "familia"}
        pairs = sorted(((cost("paleta", p) + cost("forma", s), i, j) for i, p in enumerate(opts["paleta"]) for j, s in enumerate(opts["forma"])))
        for _, i, j in pairs:
            r = {"familia": f, **{a: opts[a][0] for a in opts}}
            r.update(paleta=opts["paleta"][i], forma=opts["forma"][j])
            for cap in opts["legenda"]:
                r["legenda"] = cap
                why = clash(r, others)
                if not why:
                    return r
    raise SystemExit(f"Esta receita repetiria um vídeo vizinho: {why}. Troque um dos eixos.")


def apply(style, recipe):
    """Write the recipe into the style. Everything it controls is always set, so applying another one leaves nothing behind."""
    p, m, f = PALETTES[recipe["paleta"]], style["motion"], FAMILIES[recipe.get("familia", "livre")]
    m.update({"display": None, "small": None, "block": None, "block_ink": None, "closing_look": "caixa", "grade": None, "frame": None, "fade": False, "progress": True})
    m.update(f["look"])
    m.update(p, shape=recipe["forma"], hook_look=recipe["gancho"], word_mark=recipe["marca"], sound_set=recipe["som"], sounds_db=SOUNDS[recipe["som"]],
             signature=SIGNATURE)
    style["caption"].update(CAPTIONS[recipe["legenda"]], pill=False, highlight_color=p["accent"], color="#FFFFFF", outline_color="#000000", upcoming_color=None, box_color=None)
    style["caption"].update({k: p["accent"] if v == "accent" else v for k, v in f.get("caption", {}).items()})
    m.setdefault("engine", "cinetico")
    m.setdefault("skip", "")
    kin = m["engine"] == "cinetico"             # a word that enters, lives and leaves needs a little longer
    style["emphasis"].update(color=p["accent"], duration_s={"calmo": 2.0, "medio": 1.75, "intenso": 1.6}[recipe["ritmo"]] if kin else 1.0 if recipe["forma"] == "tela" else 1.25)
    style["font"].update(FONTS[recipe["fonte"]])
    for part, v in RHYTHMS[recipe["ritmo"]].items():
        style[part].update(v)
    if kin:
        m.update(card_s=max(1.6, m["card_s"] + .3), closing_hold_s=1.2)
    style["hook"]["seconds"] = 1.8 if recipe["gancho"] == "tela" and not kin else 2.6
    if recipe.get("familia") in BY_NAME:        # the scenes have their own camera, so the picture arrives still
        style["rhythm"].update(punch_in_zoom=1.0, drift_zoom=0)
        style["transition"].update(type="cut", ms=0)
        m.update(kick_zoom=0, shake=0, engine="cinetico", closing_hold_s=2.0)
        style["hook"]["seconds"] = 3.0
    style["recipe"] = dict(recipe)
    return style


def text(recipe):
    return ", ".join(f"{k} {recipe[k]}" for k in AXES if k in recipe)


def producer(recipe):
    """Where this look was learned from: presets of the AI Producer, or the skill palco-papel came from. Empty for the free looks."""
    return FAMILIES[recipe.get("familia", "livre")]["presets"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="every option of every axis, and the themes")
    sub.add_parser("history", help="recipes already used")
    p = sub.add_parser("suggest", help="what would be chosen now, without recording")
    p.add_argument("--theme", required=True, choices=list(THEMES))
    p.add_argument("--recipe", default="")
    a = ap.parse_args()
    if a.cmd == "list":
        print(json.dumps({"eixos": AXES, "temas": list(THEMES), "familias": {k: {"visual": v["about"], "origem": v["presets"]} for k, v in FAMILIES.items()}}, ensure_ascii=False, indent=2))
    elif a.cmd == "history":
        for i, x in enumerate(history(), 1):
            print(f"{i}. {x['video']} [{x['tema']}, {x['estado']}] {text(x['receita'])}")
    else:
        print(json.dumps(choose(a.theme, "", parse(a.recipe)), ensure_ascii=False))
