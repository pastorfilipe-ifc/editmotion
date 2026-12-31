#!/usr/bin/env python3
"""Learned rules: every correction from the user becomes a rule that later edits always read."""
import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULTS, RULES, merge, read_json, set_param, write_json  # noqa: E402  (standard library only)

LISTS = {"never_cut": ("speech", "never_cut"), "always_cut": ("speech", "always_cut"),
         "never_emphasize": ("emphasis", "never")}


def path(scope):
    """'usuario' applies to every edit. Any other name applies to the style or profile with that name."""
    if "/" in scope or scope.startswith("."):
        raise SystemExit("Invalid scope name.")
    return RULES / f"{scope}.json"


def load(scope):
    p = path(scope)
    return read_json(p) if p.is_file() else {"scope": scope, "rules": []}


def apply(style):
    """Return the style with the user's rules and then the profile's rules, plus glossary and a readable list."""
    glossary, used, seen = [], [], []
    for scope in ("usuario", style["name"]):
        if scope in seen:
            continue
        seen.append(scope)
        for r in load(scope)["rules"]:
            for a in r.get("set", []):
                set_param(style, a)
            for k, (sec, key) in LISTS.items():
                style[sec][key] = sorted(set(style[sec][key]) | set(r.get(k, [])))
            glossary += r.get("glossary", [])
            used.append(f"[{scope} {r['id']}] {r['text']}")
    return style, glossary, used


def write_md():
    out = ["# Regras aprendidas", "", "Arquivo gerado por `scripts/rules.py`. O pipeline lê os JSON desta pasta em toda edição.", ""]
    for p in sorted(RULES.glob("*.json")):
        d = read_json(p)
        out += [f"## {d['scope']}" + (" (vale para todas as edições)" if d["scope"] == "usuario" else ""), ""]
        for r in d["rules"]:
            extra = {k: v for k, v in r.items() if k not in ("id", "text", "date") and v}
            out.append(f"- **{r['id']}** ({r['date']}): {r['text']}" + (f" `{json.dumps(extra, ensure_ascii=False)}`" if extra else ""))
        out.append("")
    (RULES / "regras-aprendidas.md").write_text("\n".join(out), "utf8")


def add(scope, text, sets=(), **lists):
    d = load(scope)
    for a in sets:
        set_param(merge(DEFAULTS, {}), a)       # refuses a parameter that does not exist
    n = 1 + max([int(r["id"][1:]) for r in d["rules"]] or [0])
    rule = {"id": f"R{n}", "date": datetime.date.today().isoformat(), "text": text, "set": list(sets),
            **{k: v for k, v in lists.items() if v}}
    d["rules"].append(rule)
    write_json(path(scope), d)
    write_md()
    return rule


def bring(files):
    """Add the rules of another copy of the skill. A rule already here is not repeated, and nothing is removed."""
    new = []
    for f in files:
        d = read_json(f)
        have = {r["text"] for r in load(d["scope"])["rules"]}
        for r in d["rules"]:
            if r["text"] not in have:
                new.append(add(d["scope"], r["text"], r.get("set", []), **{k: r.get(k, []) for k in (*LISTS, "glossary")}))
    return new


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add")
    p.add_argument("text", help="the correction in the user's own words")
    p.add_argument("--scope", default="usuario", help="'usuario' for every edit, or a style or profile name")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    for k in (*LISTS, "glossary"):
        p.add_argument("--" + k.replace("_", "-"), default="", help="comma separated words")
    sub.add_parser("list")
    p = sub.add_parser("import", help="add the rules of another copy, without repeating or removing any")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("remove")
    p.add_argument("id")
    p.add_argument("--scope", default="usuario")
    a = ap.parse_args()
    if a.cmd == "add":
        words = {k: [x.strip() for x in getattr(a, k).split(",") if x.strip()] for k in (*LISTS, "glossary")}
        print(json.dumps(add(a.scope, a.text, a.set, **words), ensure_ascii=False))
    elif a.cmd == "import":
        print("imported:", ", ".join(f"{r['id']} {r['text']}" for r in bring(a.files)) or "nothing new")
    elif a.cmd == "remove":
        d = load(a.scope)
        left = [r for r in d["rules"] if r["id"] != a.id]
        if len(left) == len(d["rules"]):
            raise SystemExit(f"No rule {a.id} in {a.scope}.")
        write_json(path(a.scope), {**d, "rules": left})
        write_md()
        print("removed", a.id)
    else:
        for p in sorted(RULES.glob("*.json")):
            for r in read_json(p)["rules"]:
                print(f"{p.stem} {r['id']} {r['date']} {r['text']}")
