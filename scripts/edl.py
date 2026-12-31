"""The edit decision list: a readable plan for a person (edit-plan.md) and the same plan for the machine (edl.json)."""
import hashlib
from pathlib import Path

import kinetic
import meaning
import motion
import plan_edit
from common import DEFAULTS, merge, read_json, write_json

AGGRESSIVE = 30         # percent removed that calls for an approval before the render
TOO_MUCH, TOO_FAST = 45, 190


def fingerprint(path):
    """Size and the first 4 MB. Survives a move or copy of the file and notices another file."""
    p = Path(path)
    with p.open("rb") as f:
        return f"{p.stat().st_size}-{hashlib.sha256(f.read(4 << 20)).hexdigest()[:16]}"


def clock(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def stops(edl):
    """Reasons, besides the cuts, to show the plan before the render."""
    out = []
    if edl.get("captions_mode") == "undecided":
        return ["o vídeo já tem legenda gravada, escolha o que fazer"]
    if edl.get("captions_mode") == "none":
        return out
    names = [d["text"] for d in edl.get("doubts", []) if d["name"]]
    if names:
        out.append("confirmar a grafia de " + ", ".join(names))
    if edl["words"] and edl.get("choices"):
        auto = [n for k, n in (("hook", "o título"), ("emphasis", "as palavras animadas")) if edl["choices"][k] == "suggested"]
        if auto:
            out.append("escolher " + " e ".join(auto) + " pelo sentido da mensagem")
    return out


def summary(plan, decisions, limited=False, more=()):
    """Numbers and warnings. With --limit, only the part of the source that was used counts as original time."""
    used = plan["segments"][-1][1] / plan["fps"] if limited else plan["source_duration_s"]
    out = plan["duration_s"]
    removed = max(0, used - out + plan.get("hold_frames", 0) / plan["fps"])
    pct = 100 * removed / used if used else 0
    wpm = 60 * len(plan["words"]) / out if out and plan["words"] else 0
    warn = []
    if pct > TOO_MUCH:
        warn.append(f"O corte remove {pct:.0f}% do trecho usado, acima de {TOO_MUCH}%. Confira se nada importante saiu.")
    if wpm > TOO_FAST:
        warn.append(f"O ritmo fica em {wpm:.0f} palavras por minuto, acima de {TOO_FAST}. Pode soar corrido.")
    # A lone "né" or a doubled "muito" is listed but is too small to hold up the render. A possible retake is not.
    ask = [d for d in decisions if d["action"] == "ask" and d["kind"] == "retake"]
    big = [d for d in decisions if d["action"] == "cut" and d["kind"] == "retake"]
    reasons = list(more) + ([f"{pct:.0f}% do tempo sai"] if pct > AGGRESSIVE else []) + ([f"{len(big)} retake(s) cortado(s)"] if big else []) \
        + ([f"{len(ask)} possível(is) retake(s) para decidir"] if ask else [])
    return {"used_source_s": round(used, 2), "result_s": out, "removed_s": round(removed, 2), "removed_pct": round(pct, 1),
            "words_per_minute": round(wpm), "warnings": warn, "needs_approval": bool(reasons), "approval_reasons": reasons}


def motion_lines(p, edl):
    """What the motion layer will put on the screen, for approval with the rest."""
    m = p.get("motion")
    if not m:
        return []
    ch = edl.get("motion_choices") or {}
    if m.get("cenas"):
        L = ["- **Cenas que se alternam na palavra falada**" + ("" if ch.get("scenes") else " (sugestão automática, o script não entende a mensagem)") + ":"]
        for s in m["cenas"]["scenes"]:
            L.append(f"  - {clock(s['start'])} a {clock(s['end'])} **{s['kind']}{' ' + s['art'] if s['art'] else ''}**: " + ", ".join(f"{x['text']} ({clock(max(0, x['at']))})" for x in s["lines"]))
        L.append("- **Troque as cenas** com `--scenes` (formato em `scripts/cenas.py`).")
        return L + ([f"- **Não coube ou não foi encontrado:** {', '.join(m['missing'])}."] if m["missing"] else [])
    if m.get("boards") is not None:
        L = ["- **Palco de papel (44% de cima, legenda na emenda, câmera mais fechada embaixo):** boards grandes que ficam e crescem na palavra exata"
             + ("" if ch.get("boards") else " (sugestão automática a partir da fala, o script não entende a mensagem)") + "."]
        for b in m["boards"]:
            L.append(f"  - {clock(b['start'])} a {clock(b['end'])} **{b['title']}** ({b['kind']}): "
                     + ", ".join(f"{i['text']} entra em '{i['word']}' ({clock(i['at'])})" for i in b["items"]))
        L.append(f"  - {clock(m['palco']['climax_start'])} **clímax:** o palco sai e a câmera abre cheia, com a frase central no topo.")
        L.append('- **Troque os boards** com `--boards "carro > a pé > escola; a mochila: mochila, rodinha@rodinha; '
                 'pai, tá pesado: 1 pegar@pegar, 2 botar@botar"` (`>` linha, `:` lista, número passo, `@palavra` a palavra que faz entrar) '
                 "ou `--boards off`.")
        if m["lower_third"]:
            L.append(f"- **Nome na tela:** {m['lower_third']['name']} {m['lower_third']['role']} ({clock(m['lower_third']['start'])}).")
        if p.get("music"):
            L.append(f"- **Música fornecida pelo usuário:** `{Path(p['music']).name}`, baixa e recuando na fala.")
        return L + ([f"- **Não coube ou não foi encontrado:** {', '.join(m['missing'])}."]
                    if m["missing"] else [])
    cards = ", ".join(f"{c['text']} ({clock(c['start'])}, ícone {c['icon']})" for c in m["cards"]) or "nenhuma"
    L = [f"- **Cartelas com ícone{'' if ch.get('cards') else ' (sugestão automática)'}:** {cards}. Troque com `--cards \"palavra, outra@2=ícone\"` ou `--cards off`."]
    c = m["closing"]
    L.append(f"- **Frase final em tela cheia{'' if ch.get('closing') else ' (sugestão automática)'}:** \"{c['text']}\" ({clock(c['start'])}). Troque com `--closing \"frase dita\"`."
             if c else "- **Frase final em tela cheia:** nenhuma.")
    if m["lower_third"]:
        L.append(f"- **Nome na tela:** {m['lower_third']['name']} {m['lower_third']['role']} ({clock(m['lower_third']['start'])}).")
    if p.get("music"):
        L.append(f"- **Música fornecida pelo usuário:** `{Path(p['music']).name}`, baixa e recuando na fala.")
    return L + ([f"- **Não coube ou não foi encontrado:** {', '.join(m['missing'])}."] if m["missing"] else [])


MOVES = {"salto": "letras saltam com mola", "mascara": "letras sobem por trás de uma linha", "impacto": "letras batem na tela", "escrita": "escrita à mão",
         "foco": "letras entram em foco", "neon": "neon que acende", "queda": "letras caem e quicam", "contorno": "contorno que se preenche",
         "tapa": "papel colado com um tapa", "chicote": "letras entram pelos lados", "vira": "letras viram", "pixel": "letras montadas em blocos"}
STILL = 8.0             # seconds with nothing new on the screen after which a vertical video feels stopped


def scene_rows(p, style):
    """The storyboard: every moment of the video in order, as (start, end, kind, on screen, movement). The gaps between graphics are rows too."""
    F, m, rows = p["fps"], p.get("motion") or {}, []
    total, kin = p["total_frames"] / F, bool(m) and motion.kinetic_on(style)
    how = lambda mv: MOVES.get(mv["enter"], mv["enter"]) if kin else "animação simples" if m else "texto fixo"  # noqa: E731
    text, hook_s = style["hook"].get("text"), 0
    palco = m.get("boards") is not None
    if m.get("cenas"):
        return [(s["start"], s["end"], s["kind"] + (f" {s['art']}" if s["art"] else ""), " / ".join(x["text"] for x in s["lines"]), "troca com formas, linhas na palavra") for s in m["cenas"]["scenes"]]
    if text:
        hook_s = motion.hook_end(style, total)
        if palco and m["boards"]:
            hook_s = max(hook_s, m["boards"][0]["start"])
        rows.append((0, hook_s, "gancho no papel" if palco else "título", text, how({"enter": kinetic.sign(style)["hook"][0]})))
    if palco:
        for b in m["boards"]:
            rows.append((b["start"], b["end"], f"board {b['kind']}",
                         b["title"] + ": " + ", ".join(f"{i['text']} em \"{i['word']}\"" for i in b["items"]),
                         "fica e cresce na palavra exata, legenda na emenda"))
        rows.append((m["palco"]["climax_start"], total, "clímax",
                     (m["closing"]["text"] if m.get("closing") else text or ""), "câmera cheia, frase central no topo"))
    n = 0
    for e in [] if palco else p["emphasis"]:
        if e["start"] >= hook_s:
            rows.append((e["start"], e["end"], "palavra gigante", e["text"], how(kinetic.move_of(style, n))))
            n += 1
    rows += [(c["start"], c["end"], "cartela", f"{c['text']}, ícone {c['icon']}", "abre com " + kinetic.sign(style)["wipe"] if kin else "animação simples") for c in m.get("cards", [])]
    if m.get("lower_third"):
        x = m["lower_third"]
        rows.append((x["start"], x["end"], "nome na tela", f"{x['name']} {x['role']}".strip(), "desliza"))
    if m.get("closing") and not palco:
        rows.append((m["closing"]["start"], m["closing"]["end"], "fechamento", m["closing"]["text"], "palavra por palavra, junto com a voz"))
    rows += [(b["f0"] / F, b["f1"] / F, "b-roll", Path(b["file"]).name, "corte") for b in p.get("broll", [])]
    rows.sort(key=lambda r: r[:2])
    full, t = [], 0.0
    for r in [*rows, (total, total, None, "", "")]:
        if r[0] - t >= .5:
            full.append((t, r[0], "fala", "pregador com legenda", "câmera"))
        if r[2]:
            full.append(r)
        t = max(t, r[1])
    return full


def scene_table(p, edl):
    """The storyboard as a table to approve before the render, with what a person would only notice after it."""
    F, rows = p["fps"], scene_rows(p, edl["style"])
    clean = lambda x: str(x).replace("|", "/").replace("\n", " ")  # noqa: E731
    L = ["## Roteiro de cenas (aprovar antes do render)", "", "| # | Tempo | Cena | O que se ouve | O que aparece | Movimento |", "|---|---|---|---|---|---|"]
    for i, (a, b, kind, what, how) in enumerate(rows, 1):
        said = [w["text"] for w in p["words"] if a - .05 <= w["start"] < b - .05]
        said = " ".join(said if len(said) <= 14 else [*said[:7], "(...)", *said[-5:]]) or "(sem fala)"
        L.append(f"| {i} | {clock(a)} a {clock(b)} | {kind} | {clean(said)} | {clean(what)} | {how} |")
    beats = sorted({0.0, p["total_frames"] / F, *(s["f0"] / F for s in p["scenes"]), *(t for r in rows if r[2] != "fala" for t in r[:2])})
    warn = [f"De {clock(a)} a {clock(b)} nada muda na tela ({b - a:.0f} s). Uma palavra animada ou cartela ali ajuda." for a, b in zip(beats, beats[1:]) if b - a > STILL]
    for a, b, kind, what, _ in rows:
        need = .5 + .3 * len(str(what).split())
        if kind == "título" and b - a < need - .3:
            warn.append(f"O título fica {b - a:.1f} s na tela e pede cerca de {need:.1f} s de leitura. Encurte.")
    return L + [""] + ([f"- **Atenção:** {w}" for w in warn] + [""] if warn else [])


def hook_lines(edl):
    """The three hook-opening versions, in the shape the user approved on 2026-12-29. Suggestions to rewrite."""
    versions = edl.get("hook_versions")
    if versions is None:
        versions = edl["hook_versions"] = meaning.hooks(edl["plan"]["words"], edl["style"]["emphasis"], plan_edit.STOP)
    if not versions:
        return []
    L = ["## Ganchos (hook-opening, aprovar junto)", "",
         "Regra: os primeiros 3 segundos param o dedo, filtram quem fica e fazem uma promessa que o vídeo cumpre. "
         "O primeiro quadro já traz a frase do clímax ou a promessa em texto grande, sem apresentação pessoal e sem aquecimento. "
         "Escolha uma versão, reescreva pelo sentido e passe o texto em tela com `--hook`.", ""]
    for i, v in enumerate(versions, 1):
        L += [f"### Versão {i}{' (recomendada)' if v.get('recommended') else ''}: {v['name']}", "",
              f"- **Primeira frase falada:** \"{v['first_phrase']}\"",
              f"- **Texto em tela:** {v['screen_text']} (grande, já no primeiro quadro)",
              f"- **Capa sugerida:** rosto de frente e inteiro, texto \"{v['cover']}\"",
              f"- **Por que funciona:** {v['why']}", ""]
    return L


def write(folder, edl):
    folder = Path(folder)
    write_json(folder / "edl.json", edl)
    p, s, dec = edl["plan"], edl["summary"], edl["decisions"]
    F, L = p["fps"], []
    L += [f"# Plano de edição: {Path(edl['source']).name}", "",
          f"- **Original:** {s['used_source_s']:.1f} s. **Resultado:** {s['result_s']:.1f} s. "
          f"**Sai:** {s['removed_s']:.1f} s ({s['removed_pct']:.0f}%).",
          f"- **Ritmo:** {s['words_per_minute']} palavras por minuto, {len(p['segments']) - 1} cortes, {len(p['scenes'])} cenas.",
          f"- **Estilo:** {edl['style']['name']}. **Enquadramento:** {edl['framing_label']}.",
          f"- **Precisa de aprovação:** {'sim, ' + '; '.join(s['approval_reasons']) if s['needs_approval'] else 'não'}.", ""]
    if edl.get("captions_mode") == "undecided":
        L += ["## Este vídeo já tem legenda", ""] + [f"- {x}" for x in edl["burned"]["message"]] + [""]
    if edl["words"] and edl.get("captions_mode") != "none":
        ch, hook = edl.get("choices", {}), edl["style"]["hook"].get("text")
        L += ["## Título e palavras animadas (aprovar junto)", ""]
        L.append(f"- **Título no primeiro quadro:** {hook}" if hook else
                 f"- **Título sugerido, ainda fora do vídeo:** {edl['hook_suggestion']}. Aprove com `--hook auto` ou escreva um melhor com `--hook \"TÍTULO\"`."
                 if ch.get("hook") == "suggested" and edl.get("hook_suggestion") else "- **Título:** sem título.")
        em = ", ".join(f"{e['text']} ({clock(e['start'])})" for e in p["emphasis"]) or "nenhuma"
        L.append(f"- **Palavras animadas{' (sugestão automática, o script não entende a mensagem)' if ch.get('emphasis') == 'suggested' else ''}:** {em}"
                 + (". Troque com `--emphasis \"palavra, outra@2\"`." if ch.get("emphasis") == "suggested" else "."))
        if edl.get("recipe"):
            r = edl["recipe"]
            L.append(f"- **Receita visual** (tema {r['theme']}{'' if r['chosen_by'] == 'agent' else ', deduzido pelas palavras'}): {r['text']}.")
        elif edl["style"]["name"] == "impacto":
            L.append("- **Receita visual:** ainda não escolhida. Leia a fala e indique o tema com `--theme`.")
        L += motion_lines(p, edl)
        L += ["", *hook_lines(edl), *scene_table(p, edl)]
    if edl.get("doubts") and edl.get("captions_mode") != "none":
        L += ["## Conferir antes de publicar", ""]
        L += [f"- **{d['text']}** em {clock(d['start'])} ({d['why']}): \"{d['around']}\"" for d in edl["doubts"]]
        L += ["", "Para corrigir: `--fix \"ouvido=certo\"`.", ""]
    if edl.get("fixes"):
        L += ["## Grafia corrigida", ""]
        L += [f"- {clock(x['start'])}: \"{x['heard'] or '(faltava)'}\" virou \"{x['written']}\" ({x['source']})" for x in edl["fixes"]] + [""]
    if s["warnings"]:
        L += ["## Avisos", ""] + [f"- {w}" for w in s["warnings"]] + [""]
    ask = [d for d in dec if d["action"] == "ask"]
    if ask:
        L += ["## Para você decidir (nada disto foi cortado)", ""]
        for d in ask:
            L.append(f"- **{d['id']}** em {clock(d['start'])}: \"{d['text']}\" ({d['why']})" + (f". Depois vem: \"{d['kept']}\"" if d.get("kept") else ""))
        L += ["", f"Para cortar: `--accept {ask[0]['id']}`. Para cortar todas: `--accept all`.", ""]
    cut = [d for d in dec if d["action"] == "cut"]
    L += ["## Falas que saem", ""]
    L += [f"- **{d['id']}** em {clock(d['start'])}: \"{d['text']}\" ({d['why']})" + (f". Fica: \"{d['kept']}\"" if d.get("kept") else "") for d in cut] \
        or ["- Nenhuma fala sai, só pausas."]
    if cut:
        L += ["", f"Para manter alguma: `--reject {cut[0]['id']}`."]
    kept = [d for d in dec if d["action"] == "keep"]
    if kept:
        L += ["", "Mantidas a pedido: " + ", ".join(f"{d['id']} \"{d['text']}\"" for d in kept) + "."]
    name = {"pause": "pausa", "breath": "respiro", "start": "início sem fala", "end": "fim sem fala", "retake": "retake",
            "filler": "muleta", "repeat": "palavra dobrada"}
    L += ["", "## Trechos removidos", "", "| Início | Fim | Tempo | Motivo |", "|---|---|---|---|"]
    L += [f"| {clock(c['start'])} | {clock(c['end'])} | {c['end'] - c['start']:.2f} s | {' + '.join(name.get(x, x) for x in c['why'].split('+'))} |"
          for c in p["removed"]] or ["| | | | nada |"]
    L += ["", "## O que fica", "", " ".join(w["text"] for w in p["words"]) or "(sem fala)", ""]
    if edl.get("broll"):
        L += ["## B-roll do acervo local", ""]
        L += [f"- **{b['id']}** na palavra \"{b['keyword']}\": `{Path(b['file']).name}` ({b['origin']})"
              + ("" if b["action"] == "cut-in" else " [recusado]") for b in edl["broll"]] + [""]
    if edl["rules_used"]:
        L += ["## Regras aprendidas aplicadas", ""] + [f"- {r}" for r in edl["rules_used"]] + [""]
    if edl["notes"]:
        L += ["## Observações", ""] + [f"- {n}" for n in edl["notes"]] + [""]
    L.append(f"Quadros por segundo: {F:g}. O vídeo original não é alterado.")
    (folder / "edit-plan.md").write_text("\n".join(L) + "\n", "utf8")


def load(path):
    p = Path(path)
    e = read_json(p / "edl.json" if p.is_dir() else p)
    if e.get("format") != "edit-motion-edl/1":
        raise SystemExit(f"{path} is not an Edit-Motion EDL.")
    if not Path(e["source"]).is_file():
        raise SystemExit(f"The source of this plan is missing: {e['source']}")
    if fingerprint(e["source"]) != e["fingerprint"]:
        raise SystemExit("The source file changed after the plan was made. Make the plan again.")
    e["style"] = merge(DEFAULTS, e["style"])    # a plan from before these fields existed keeps working
    for k, v in (("captions_mode", "new"), ("burned", None), ("fixes", []), ("doubts", []), ("hook_suggestion", None),
                 ("choices", {"hook": "chosen", "emphasis": "chosen"})):
        e.setdefault(k, v)
    return e
