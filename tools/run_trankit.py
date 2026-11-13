"""Run Trankit (raw text -> CoNLL-U) on a UD release .txt and score it with the vendored official script.
Runs in $BASE/venv-trankit (not the udmono venv). Used only to get Trankit outputs for paired significance tests.
python tools/run_trankit.py --lang finnish --input X-ud-test.txt --output out.conllu [--gold X-ud-test.conllu]
  [--embedding xlm-roberta-large] [--cache-dir DIR]"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from udmono import conll18_ud_eval as ude  # stdlib only

METRICS = ["Tokens", "Sentences", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS",
           "MLAS", "BLEX"]

ap = argparse.ArgumentParser()
ap.add_argument("--lang", required=True, help="Trankit language/treebank name, e.g. finnish, korean-kaist")
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--gold")
ap.add_argument("--embedding", default="xlm-roberta-large")
ap.add_argument("--cache-dir", default=os.path.expandvars("$BASE/trankit_cache"))
a = ap.parse_args()

import torch
from trankit import Pipeline, trankit2conllu

t0 = time.time()
p = Pipeline(a.lang, embedding=a.embedding, cache_dir=a.cache_dir, gpu=torch.cuda.is_available())
t1 = time.time()
text = open(a.input, encoding="utf-8").read()
doc = p(text)
out = trankit2conllu(doc)
t2 = time.time()
with open(a.output, "w", encoding="utf-8") as f:
    f.write(out if out.endswith("\n\n") else out.rstrip("\n") + "\n\n")
print(f"TRANKIT {a.embedding} {a.lang}: chars={len(text)} load={t1 - t0:.1f}s run={t2 - t1:.1f}s", flush=True)
if a.gold:
    r = ude.evaluate(ude.load_conllu_file(a.gold), ude.load_conllu_file(a.output))
    print("TRANKIT-RAW " + " ".join(f"{m}={100 * r[m].f1:.2f}" for m in METRICS))
