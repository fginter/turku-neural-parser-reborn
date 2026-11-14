"""Packs + shared encoder give exactly the run-directory pipeline's output, also when switching treebanks.
python tests/test_packs.py --runs RUNS_DIR --ud UD_ROOT --suffix ud218 --out TMPDIR fi_tdt:UD_Finnish-TDT en_ewt:UD_English-EWT
Exports a pack per treebank (RUNS/<code>_<suffix>_{parser,seg}) into TMPDIR, parses each test .txt (and the test
.conllu with gold tokens) with Pipeline(parser=, seg=) and with one packs Pipeline holding all treebanks, in the
order A, B, A; the outputs must be byte-identical. Also runs the CLI. Prints PACKS PASS."""
import argparse
import gc
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch

from udmono import conll18_ud_eval as ude
from udmono import packs
from udmono.api import Pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--ud", required=True)
ap.add_argument("--suffix", default="ud218")
ap.add_argument("--ud-version", default="2.18")
ap.add_argument("--out", required=True)
ap.add_argument("treebanks", nargs="+", help="code:UD_dir")
a = ap.parse_args()
root = os.path.join(a.out, "packs")
tbs = [t.split(":") for t in a.treebanks]
fail = []


def mem():
    return f"{torch.cuda.memory_allocated() / 2**30:.2f}GB" if torch.cuda.is_available() else "-"


def score(gold, text):
    path = os.path.join(a.out, "score.conllu")
    open(path, "w", encoding="utf-8").write(text)
    r = ude.evaluate(ude.load_conllu_file(gold), ude.load_conllu_file(path))
    return " ".join(f"{m}={100 * r[m].f1:.2f}" for m in ("Sentences", "Tokens", "UPOS", "Lemmas", "LAS"))


def check(what, ref, got):
    if ref == got:
        print(f"OK {what}", flush=True)
    else:
        diff = sum(x != y for x, y in zip(ref.splitlines(), got.splitlines()))
        print(f"MISMATCH {what}: {diff} differing lines (lengths {len(ref)} / {len(got)})", flush=True)
        fail.append(what)


# 1. export
for code, d in tbs:
    print("exported", packs.export(f"{a.runs}/{code}_{a.suffix}_parser", f"{a.runs}/{code}_{a.suffix}_seg",
                                   f"{a.ud}/{d}", a.ud_version, root), flush=True)
cat = packs.build_catalog(root)
packs._save_json(cat, os.path.join(root, "catalog.json"))
print("catalog defaults:", cat["defaults"])
for code, _ in tbs:
    print(code, {k: v for k, v in cat["treebanks"][code].items()})

# 2. reference: run directories, one treebank at a time
inputs = {code: (open(f"{a.ud}/{d}/{code}-ud-test.txt", encoding="utf-8").read(),
                 open(f"{a.ud}/{d}/{code}-ud-test.conllu", encoding="utf-8").read(), f"{a.ud}/{d}/{code}-ud-test.conllu")
          for code, d in tbs}
ref = {}
for code, _ in tbs:
    p = Pipeline(parser=f"{a.runs}/{code}_{a.suffix}_parser", seg=f"{a.runs}/{code}_{a.suffix}_seg")
    t0 = time.time()
    p.parser(), p.segmenter()
    t1 = time.time()
    ref[code] = (p.to_string(p.parse_text(inputs[code][0])), p.to_string(p.parse_conllu(inputs[code][1])))
    print(f"REF {code}: load {t1 - t0:.1f}s parse {time.time() - t1:.1f}s mem {mem()} | raw {score(inputs[code][2], ref[code][0])}",
          flush=True)
    del p
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

# 3. packs: one Pipeline, all treebanks, switching A, B, A
t0 = time.time()
nlp = Pipeline([c for c, _ in tbs], models=root)
print(f"PACKS loaded {nlp.treebanks} in {time.time() - t0:.1f}s, mem {mem()}", flush=True)
order = [c for c, _ in tbs] + [tbs[0][0]]
for code in order:
    t1 = time.time()
    doc = nlp(inputs[code][0], treebank=code)
    print(f"PACKS {code}: parse {time.time() - t1:.1f}s | raw {score(inputs[code][2], doc.conllu)}", flush=True)
    check(f"{code} text", ref[code][0], doc.conllu)
    check(f"{code} conllu", ref[code][1], nlp.parse_conllu(inputs[code][1], treebank=code).conllu)
lang = cat["treebanks"][tbs[0][0]]["language"]
check(f"language code {lang!r}", ref[tbs[0][0]][0], nlp(inputs[tbs[0][0]][0], treebank=lang).conllu)
try:
    nlp("x", treebank="xx_nonexistent")
    fail.append("unknown treebank accepted")
except KeyError as e:
    print("OK unknown treebank:", e.args[0][:80])

# 4. CLI (fresh process)
code, d = tbs[-1]
out = os.path.join(a.out, "cli.conllu")
subprocess.run([sys.executable, "-m", "udmono", "parse", "--models", root, "-l", code, f"{a.ud}/{d}/{code}-ud-test.txt",
                "-o", out, "-v"], check=True)
check("CLI parse", ref[code][0], open(out, encoding="utf-8").read())
subprocess.run([sys.executable, "-m", "udmono", "list", "--models", root], check=True)

print("PACKS FAIL: " + ", ".join(fail) if fail else "PACKS PASS")
sys.exit(1 if fail else 0)
