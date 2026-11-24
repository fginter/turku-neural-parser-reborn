"""Model card (README.md) for a pack root to be published as a Hugging Face Hub model repo.
python3 tools/model_card.py ROOT --name NAME --repo ORG/REPO [--runs RUNS --suffix r218 --ud UD_ROOT] > ROOT/README.md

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

print(f"""---
license: apache-2.0
library_name: {pkg}
base_model: FacebookAI/xlm-roberta-large
pipeline_tag: token-classification
tags:
- universal-dependencies
- dependency-parsing
- lemmatization
- part-of-speech
- morphology
- tokenization
- lora
language:
""" + "".join(f"- {l}\n" for l in langs) + f"""---

# {a.name} models (UD {', '.join(ud)})

Models for **{a.name}**: raw text in, CoNLL-U out. One model per Universal Dependencies treebank does sentence
splitting, tokenization, multiword-token expansion, UPOS/XPOS/FEATS, lemmas and dependency trees.

- {len(metas)} treebanks, {len(langs)} languages, UD {', '.join(ud)}.
- Every treebank is a small pack (~170 MB: LoRA adapters + heads) on one shared base encoder,
  [FacebookAI/xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large) (downloaded once). Any
  number of treebanks can be loaded at once, and switching between them is instant.
- Packs are downloaded on first use; only the treebanks you ask for are fetched.

## Usage

```bash
pip install {pkg}
{pkg} parse -t {ex} input.txt -o output.conllu
{pkg} list
```

```python
from {pkg} import Pipeline
nlp = Pipeline("{ex}")
doc = nlp("Your text here.")
print(doc.conllu)
```

Treebanks are selected by UD treebank code (`{ex}`), the prefix of the treebank's file names. See the table below
and the [UD website](https://universaldependencies.org/) for what each treebank contains.

## Treebanks and test scores

The scores are on the UD {', '.join(ud)} test sets, with raw text in: the model does its own sentence splitting and
tokenization. Scored with the official CoNLL 2018 evaluation script (F1).
""")
hdr = "| Treebank | Language | Treebank license | Train sents |"
if any(s for _, s in rows):
    hdr += " " + " | ".join(METRICS) + " |"
print(hdr)
print("|" + "---|" * (hdr.count("|") - 1))
for m, s in sorted(rows, key=lambda r: r[0]["code"]):
    line = f"| `{m['code']}` | {m['language_name']} | {m['license']} | {m['train_sentences']} |"
    if any(x for _, x in rows):
        line += " " + " | ".join(f"{s[k]:.2f}" if s else "–" for k in METRICS) + " |"
    print(line)
print(f"""
## Licenses

The models are released under the Apache License 2.0. Our position is that a trained model does not inherit the
license of its training data. Each pack is trained on one UD treebank, and the treebanks come under various licenses
(the Treebank license column, from each treebank's README), some of them non-commercial (CC BY-NC-*). If you use
the models commercially, establish for yourself that your use is compatible with the license of the treebank the
model was trained on. The base encoder (`FacebookAI/xlm-roberta-large`) is MIT-licensed.

## Training

One recipe for every treebank, with no per-treebank tuning:
- a LoRA adapter (r = 32) for the segmenter and one for the parser on the frozen XLM-R-large;
- checkpoints selected on the dev set (carved from train where a treebank has no dev split; test is never used).

Details are in the code repository: `docs/ARCHITECTURE.md`, `docs/REPRODUCE.md`, `docs/RESULTS.md` (test scores per treebank).

## Citation

TBA.
""")
