"""Guess which words and which sentence carry the message. Only a suggestion: whoever reads the text chooses better."""
import math

import wording
from common import norm

GENERIC = set("""coisa coisas gente hora horas vez vezes dia dias semana semanas mes meses ano anos momento jeito forma parte lado tempo
lugar tipo exemplo primeira primeiro primeiras segundo segunda terceiro ultimo ultima proximo outra outro outras outros mesmo mesma
pessoa pessoas nada algo alguem ninguem repente verdade assunto video sempre nunca talvez entao daqui dali porque quase apenas
somente certo certa bom boa grande pequeno pequena novo nova varios varias algum alguma alguns algumas nenhum nenhuma tanto tanta
estava estavam estou estamos estar tava tinha tinham tenho temos teve seria sendo sido era eram sou somos fosse fomos foram fica ficou ficar
faz fez fazem fazendo feito disse dizer diz fala falar falou falando comeca comecou comecar parou parar pegou pega pegar levar levou leva
colocar coloca colocou botar botou bota dar deu dando querer quer quero queria poder podia posso podem precisa preciso
vamos indo veio vem vir saber sabe sei acha acho achar olha olhar olhou carregar carrega voces dele dela deles delas nele nela
nosso nossa nossos nossas hoje ontem amanha ainda tambem depois antes agora desde dentro fora cima baixo papai filha filho""".split())
FAITH = set("""jesus deus cristo senhor espirito graca fe amor perdao cruz salvacao esperanca paz oracao milagre pecado
ressurreicao eternidade batismo cura gloria palavra igreja reino""".split())
BEFORE_NOUN = set("o a os as um uma no na nos nas do da dos das ao pelo pela seu sua seus suas meu minha meus minhas nosso nossa teu tua".split())
IS = {"ta", "esta", "e", "foi", "era", "to", "estou", "ficou"}
START = {"ele", "ela", "voce", "eu", "deus", "jesus", "a", "o", "nos"}
LEAD = {"e", "mas", "que", "porque", "dai", "entao", "ai", "pois", "so", "tambem", "sempre"}


def root(t):
    """Enough of a word to see that 'pesado' and 'pesados' are the same."""
    return norm(t).rstrip("s")[:7]


def scores(words, never=(), stop=()):
    """One score per word, None for words that never deserve attention."""
    n = [norm(w["text"]) for w in words]
    never, stop = {norm(x) for x in never}, {norm(x) for x in stop}
    count = {}
    for w in words:
        count[root(w["text"])] = count.get(root(w["text"]), 0) + 1
    end, out = words[-1]["end"] if words else 0, []
    for i, w in enumerate(words):
        t = n[i]
        if (t in never or t in stop or t in GENERIC or (len(t) < 4 and t not in FAITH) or (w.get("prob", 1) <= .5 and not w.get("fixed"))
                or t.isdigit()):
            out.append(None)
            continue
        s = .6 * math.log10(2e7 / (wording.freq(t) + 50)) + 1.5 * (min(count[root(t)], 4) - 1)
        s += 2.5 * (t in FAITH) + 2 * (w["start"] >= end * 2 / 3)
        before = n[i - 1] if i else ""
        s += 1 if before in BEFORE_NOUN else .7 if before in IS else 0
        s += .7 * bool(wording.SENTENCE.search(w["text"]))
        s -= 2.5 * t.endswith(("ar", "er", "ir", "ando", "endo", "indo")) + 1.5 * t.endswith("mente") + 1 * t.endswith(("ada", "ado")) * (before not in IS)
        out.append(round(s, 2))
    return out


def emphasis(words, st, stop=(), least=5.5):
    """Indexes of the words to animate: one per idea first, spaced, and few enough to mean something."""
    if not words:
        return []
    sc, gap = scores(words, st.get("never", []), stop), .7 * st["min_gap_s"]
    most = max(1, math.ceil(words[-1]["end"] / 7))
    ideas = {}
    for i, s in enumerate(sc):
        if s is not None:
            ideas.setdefault(root(words[i]["text"]), []).append((s, i))
    order = sorted((sorted(v, reverse=True) for v in ideas.values()), reverse=True)
    chosen = []
    for v in order:
        if len(chosen) >= most or (v[0][0] < least and chosen):
            break
        ok = next((i for s, i in v if s >= least - 1 or not chosen), None) if not chosen else next(
            (i for s, i in v if s >= least - 1 and all(abs(words[i]["start"] - words[j]["start"]) >= gap for j in chosen)), None)
        if ok is not None:
            chosen.append(ok)
    return sorted(chosen)


def clauses(words, st, stop=(), longest=8, sentence_only=False):
    """Short clauses of the speech ranked by strength, strongest first. Each: (score, order, word indexes, text)."""
    if not words:
        return []
    sc, groups, cur = scores(words, st.get("never", []), stop), [], []
    for i, w in enumerate(words):
        cur.append(i)
        if w["text"][-1] in (".?!…" if sentence_only else ".?!…,;:") or i + 1 == len(words):
            groups.append(cur)
            cur = []
    out = []
    for k, c in enumerate(groups):
        while len(c) > 3 and norm(words[c[0]]["text"]) in LEAD:
            c = c[1:]
        if not 4 <= len(c) <= longest:
            continue
        top = sorted((sc[i] for i in c if sc[i] is not None), reverse=True)[:2]
        if not top:
            continue
        s = sum(top) / 2 + 1.2 * (norm(words[c[0]]["text"]) in START) - 5 * (k == 0) + .15 * len(c) - .8 * sum(norm(words[i]["text"]) in GENERIC for i in c)
        text = " ".join(words[i]["text"] for i in c).strip(" ,.;:…")
        out.append((round(s, 2), k, c, text[:1].upper() + text[1:]))
    return sorted(out, key=lambda x: -x[0])


def title(words, st, stop=(), longest=8):
    """The strongest short clause, never the opening one when there is another."""
    ranked = clauses(words, st, stop, longest)
    return ranked[0][3] if ranked else None


def _screen(words, indexes, sc, most=7):
    """The strongest short window of the clause as big text: uppercase, no weak start or ending."""
    best = None
    for a in range(len(indexes)):
        for b in range(a + 3, min(len(indexes), a + most) + 1):
            win = indexes[a:b]
            if norm(words[win[0]]["text"]) in LEAD | BEFORE_NOUN or norm(words[win[-1]]["text"]) in BEFORE_NOUN | LEAD:
                continue
            score = sum(sc[i] or 0 for i in win) + .3 * len(win)
            if not best or score > best[0]:
                best = (score, win)
    win = best[1] if best else indexes[:most]
    return " ".join(words[i]["text"] for i in win).strip(" ,.;:…").upper()


def hooks(words, st, stop=()):
    """Three hook-opening versions for the plan. Suggestion only: whoever reads the speech rewrites them better.

    Rule (user, 2026-12-29): the first frame already carries the climax phrase or the promise of the video,
    in big text inside the first 3 seconds, with no personal introduction and no warm-up, and the video
    must keep the promise it makes.
    """
    ranked, seen, end = [], set(), words[-1]["end"] if words else 0
    for s, k, c, text in clauses(words, st, stop, longest=24, sentence_only=True):
        if norm(text) not in seen:
            seen.add(norm(text))
            # A hook promises the end of the video, so the conclusion and the faith words outrank the scenery.
            s += 3 * (words[c[0]]["start"] >= end * 2 / 3) + 2 * sum(norm(words[i]["text"]) in FAITH for i in c)
            ranked.append((round(s, 2), k, c, text))
    ranked.sort(key=lambda x: -x[0])
    if not ranked:
        return []

    def pick(test=lambda x: True):
        got = next((x for x in ranked if test(x)), None)
        if got:
            ranked.remove(got)
        return got

    chosen = []
    first = pick(lambda x: x[1] > 0) or pick()
    chosen.append((first, "a frase do clímax na frente", True,
                   "começa na ideia mais forte, sem aquecimento, e o vídeo cumpre a promessa no fim."))
    second = pick(lambda x: "?" in x[3] or "voce" in norm(x[3])) or pick()
    if second:
        question = "?" in second[3] or "voce" in norm(second[3])
        chosen.append((second, "a pergunta direta" if question else "a tensão da história", False,
                       "filtra quem precisa ouvir isto e segura o dedo nos primeiros 3 segundos."))
    third = pick(lambda x: bool({norm(words[i]["text"]) for i in x[2]} & FAITH)) or pick()
    if third:
        faith = bool({norm(words[i]["text"]) for i in third[2]} & FAITH)
        chosen.append((third, "o contraste da fé" if faith else "a promessa direta", False,
                       "entrega a tese logo no começo e a história vira a prova dela."))
    sc, out = scores(words, st.get("never", []), stop), []
    for (_, _, idx, text), name, recommended, why in chosen:
        out.append({"name": name, "recommended": recommended,
                    "first_phrase": text if text[-1] in ".?!" else text + ".",
                    "screen_text": _screen(words, idx, sc), "cover": _screen(words, idx, sc, 4), "why": why})
    return out
