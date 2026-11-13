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

import requests
import torch
from trankit import Pipeline, trankit2conllu
from trankit.utils.base_utils import unzip

HF_URL = "https://huggingface.co/uonlp/trankit/resolve/main/models/v1.0.0/{}/{}.zip"


def prefetch(cache_dir, embedding, lang):
    """Trankit 1.1.2 on PyPI still downloads from nlp.uoregon.edu (gone). Fetch the same zip from the HF mirror into
    the layout its download() expects (<cache>/<embedding>/<lang>/ + <lang>.downloaded), so it skips its own."""
    lang_dir = os.path.join(cache_dir, embedding, lang)
    marker = os.path.join(lang_dir, f"{lang}.downloaded")
    if os.path.exists(marker):
        return
    os.makedirs(lang_dir, exist_ok=True)
    url = HF_URL.format(embedding, lang)
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    n = 0
    with open(os.path.join(lang_dir, f"{lang}.zip"), "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
            n += len(chunk)
    if total and n != total:
        sys.exit(f"download of {url} incomplete: {n} of {total} bytes")
    unzip(lang_dir, f"{lang}.zip")
    open(marker, "w").close()
    print(f"fetched {url} ({n / 2**20:.0f} MB)", flush=True)


t0 = time.time()
prefetch(a.cache_dir, a.embedding, a.lang)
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
