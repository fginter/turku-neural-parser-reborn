"""Model card (README.md) for a pack root to be published as a Hugging Face Hub model repo.
python3 tools/model_card.py ROOT --name NAME --repo ORG/REPO [--runs RUNS --suffix r218 --ud UD_ROOT] > ROOT/README.md

The text is the template tools/model_card.md (edit it there); this script fills in its {{fields}}.

Per treebank: language, UD treebank, the treebank's license (from the pack's meta.json, i.e. the treebank README) and
train size;
with --runs/--ud also the test scores of the release build (raw text in, official CoNLL 2018 script against the
gold test; the run's <code>_<suffix>_raw/test.raw.conllu). The models are Apache-2.0 (owner decision 2026-11-24:
trained models do not inherit the data license); the card says so, with a disclaimer about the treebank licenses for
commercial use. Light CPU; standard library + the vendored scorer."""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from udmono import conll18_ud_eval as ude

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--name", required=True, help="public name of the parser (display)")
ap.add_argument("--package", help="pip/CLI name (default: --name lowercased)")
ap.add_argument("--repo", required=True, help="Hub repo id of these models")
ap.add_argument("--runs", help="training runs dir, for test scores")
ap.add_argument("--suffix", default="r218")
ap.add_argument("--ud", help="UD root with UD_*/<code>-ud-test.conllu, for test scores")
ap.add_argument("--template", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_card.md"),
                help="card template (default: tools/model_card.md)")
a = ap.parse_args()
pkg = a.package or a.name.lower()
METRICS = ("Tokens", "Sentences", "UPOS", "UFeats", "Lemmas", "LAS", "MLAS", "BLEX")

metas = [json.load(open(m, encoding="utf-8")) for m in sorted(glob.glob(os.path.join(a.root, "*", "meta.json")))]
if not metas:
    sys.exit(f"{a.root}: no packs")


def test_scores(m):
    if not (a.runs and a.ud):
        return None
    pred = os.path.join(a.runs, f"{m['code']}_{a.suffix}_raw", "test.raw.conllu")
    gold = os.path.join(a.ud, m["treebank"], f"{m['code']}-ud-test.conllu")
    if not (os.path.exists(pred) and os.path.exists(gold)):
        return None
    r = ude.evaluate(ude.load_conllu_file(gold), ude.load_conllu_file(pred))
    return {k: 100 * r[k].f1 for k in METRICS}


rows = [(m, test_scores(m)) for m in metas]
langs = sorted({m["language"] for m in metas})
ud = sorted({m["ud_version"] for m in metas})
ex = "fi_tdt" if any(m["code"] == "fi_tdt" for m in metas) else metas[0]["code"]


def table():
    """The per-treebank table (markdown): license and train size, plus the test scores where they were found."""
    hdr = "| Treebank | Language | Treebank license | Train sents |"
    if any(s for _, s in rows):
        hdr += " " + " | ".join(METRICS) + " |"
    lines = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for m, s in sorted(rows, key=lambda r: r[0]["code"]):
        line = f"| `{m['code']}` | {m['language_name']} | {m['license']} | {m['train_sentences']} |"
        if any(x for _, x in rows):
            line += " " + " | ".join(f"{s[k]:.2f}" if s else "–" for k in METRICS) + " |"
        lines.append(line)
    return "\n".join(lines)


fields = {"name": a.name, "package": pkg, "ud": ", ".join(ud), "n_treebanks": str(len(metas)),
          "n_languages": str(len(langs)), "languages": "".join(f"- {l}\n" for l in langs), "example": ex,
          "table": table()}
card = open(a.template, encoding="utf-8").read()
if card.startswith("<!--"):  # the template's own explanatory comment is not part of the card
    card = card[card.index("-->") + 3:].lstrip("\n")
for k, v in fields.items():
    card = card.replace("{{" + k + "}}", v)
left = sorted(set(re.findall(r"{{(\w+)}}", card)))
if left:
    sys.exit(f"{a.template}: unknown field(s) {', '.join(left)}; known: {', '.join(fields)}")
print(card)
