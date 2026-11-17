"""Run Stanza (raw text -> CoNLL-U) on a UD release .txt, score it with the vendored official script, and log
detailed timings for the speed comparison. Runs in $BASE/venv-stanza (not the udmono venv).
python tools/run_stanza.py --lang fi --package default_accurate --input X-ud-test.txt --output out.conllu
  [--gold X-ud-test.conllu] [--tag test] [--cpu --threads 8]
--input/--output/--gold/--tag can be repeated (one model load for several files).
Log lines (grep-able):
  STANZA-MODEL  which package was used (FALLBACK if default_accurate is missing), and per processor its model file
                and whether it uses a transformer (bert_model) or a charlm
  STANZA-TIME   load time; per file: total run time, per-processor times, chars/tokens/words/sentences and rates,
                peak GPU memory
  STANZA-RAW    conll18 scores (F1) against --gold"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from udmono import conll18_ud_eval as ude  # stdlib only

METRICS = ["Tokens", "Sentences", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS",
           "MLAS", "BLEX"]
PROCESSORS = ["tokenize", "mwt", "pos", "lemma", "depparse"]

ap = argparse.ArgumentParser()
ap.add_argument("--lang", required=True, help="Stanza language code, e.g. fi, en, zh-hant")
ap.add_argument("--package", default="default", help="default | default_accurate | a treebank package name")
ap.add_argument("--treebank", help="treebank-matched accurate models (e.g. tdt): per processor the model for this "
                "treebank, preferring a transformer, then charlm, then nocharlm (from $STANZA_RESOURCES_DIR/"
                "resources.json); overrides --package")
ap.add_argument("--input", action="append", required=True)
ap.add_argument("--output", action="append", required=True)
ap.add_argument("--gold", action="append")
ap.add_argument("--tag", action="append", help="label printed in the log lines (default: input file name)")
ap.add_argument("--cpu", action="store_true", help="run on CPU even if a GPU is present (speed comparison)")
ap.add_argument("--threads", type=int, default=8, help="torch CPU threads (with --cpu)")
a = ap.parse_args()

import stanza
import torch
from stanza.utils.conll import CoNLL

use_gpu = torch.cuda.is_available() and not a.cpu
if a.cpu:
    torch.set_num_threads(a.threads)
dev_name = torch.cuda.get_device_name(0) if use_gpu else f"cpu ({torch.get_num_threads()} threads)"
NAME = f"{a.lang}/{a.package}" + ("/cpu" if a.cpu else "")


def sync():
    if use_gpu:
        torch.cuda.synchronize()
    return time.time()


def treebank_models(tb):
    """{processor: model name} for treebank tb: a transformer model if there is one, else charlm, else nocharlm."""
    import json
    res = json.load(open(os.path.join(os.environ["STANZA_RESOURCES_DIR"], "resources.json"), encoding="utf-8"))[a.lang]
    out = {}
    for p in PROCESSORS:
        names = [n for n in res.get(p, {}) if n == tb or n.startswith(tb + "_")]
        if p == "lemma" and not names and res.get("default_processors", {}).get("lemma") == "identity":
            names = ["identity"]
        rank = lambda n: 2 if n.endswith("_nocharlm") else 1 if n.endswith("_charlm") else 0
        if names:
            out[p] = sorted(names, key=lambda n: (rank(n), n))[0]
    # depparse needs lemmas; a treebank without its own lemmatizer (en_eslspok) gets the language default one
    if "depparse" in out and "lemma" not in out and res.get("default_processors", {}).get("lemma"):
        out["lemma"] = res["default_processors"]["lemma"]
    return out


def build(package):
    """Pipeline with the five UD processors; drop mwt if the language has none. Reuses the downloaded resources
    (no resources.json refresh on the compute node). package may be a {processor: model} dict (--treebank)."""
    kw = dict(lang=a.lang, use_gpu=use_gpu, verbose=False, download_method=stanza.DownloadMethod.REUSE_RESOURCES)
    if isinstance(package, dict):  # package=None: only these processors (else stanza adds its ner/sentiment/...)
        return stanza.Pipeline(processors=package, package=None, **kw)
    try:
        return stanza.Pipeline(processors=",".join(PROCESSORS), package=package, **kw)
    except Exception as e:
        print(f"STANZA-MODEL {NAME}: with mwt failed ({type(e).__name__}: {str(e)[:150]}); retrying without mwt",
              flush=True)
        return stanza.Pipeline(processors=",".join(p for p in PROCESSORS if p != "mwt"), package=package, **kw)


if a.treebank:
    a.package = treebank_models(a.treebank)
    NAME = f"{a.lang}/tb-{a.treebank}" + ("/cpu" if a.cpu else "")
    print(f"STANZA-MODEL {NAME}: treebank models {a.package}", flush=True)
t0 = sync()
used = a.package
try:
    nlp = build(a.package)
except Exception as e:
    if a.package != "default_accurate":
        raise
    print(f"STANZA-MODEL {NAME}: FALLBACK to default ({type(e).__name__}: {str(e)[:150]})", flush=True)
    used = "default"
    nlp = build("default")
t_load = sync() - t0
print(f"STANZA-MODEL {NAME}: stanza={stanza.__version__} torch={torch.__version__} device={dev_name} "
      f"package_used={used}", flush=True)
extra = [n for n in nlp.processors if n not in PROCESSORS]
if extra:
    print(f"STANZA-MODEL {NAME}: WARNING extra processors loaded (time counted separately): {extra}", flush=True)
for name, proc in nlp.processors.items():
    cfg = getattr(proc, "config", {}) or {}
    bert = cfg.get("bert_model")
    charlm = cfg.get("forward_charlm_path") or cfg.get("charlm_forward_file")
    mp = cfg.get("model_path", "-")
    mp = ",".join(os.path.basename(str(m)) for m in mp) if isinstance(mp, (list, tuple)) else os.path.basename(str(mp))
    print(f"STANZA-MODEL {NAME}: {name} model={mp} "
          f"transformer={bert or 'none'} charlm={'yes' if charlm else 'no'}", flush=True)
print(f"STANZA-TIME {NAME}: load={t_load:.1f}s", flush=True)

# per-processor timing: wrap each processor's process() with synchronized timers
proc_time = {}
for name, proc in nlp.processors.items():
    def timed(doc, _orig=proc.process, _name=name):
        s = sync()
        out = _orig(doc)
        proc_time[_name] = proc_time.get(_name, 0.0) + sync() - s
        return out
    proc.process = timed

for k, (inp, outp) in enumerate(zip(a.input, a.output)):
    tag = a.tag[k] if a.tag else os.path.basename(inp)
    text = open(inp, encoding="utf-8").read()
    proc_time.clear()
    if use_gpu:
        torch.cuda.reset_peak_memory_stats()
    t1 = sync()
    doc = nlp(text)
    t_run = sync() - t1
    t2 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    CoNLL.write_doc2conll(doc, outp)
    t_write = time.time() - t2
    n_tok = sum(len(s.tokens) for s in doc.sentences)
    n_word = sum(len(s.words) for s in doc.sentences)
    mem = f" peak_gpu_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if use_gpu else ""
    print(f"STANZA-TIME {NAME} {tag}: chars={len(text)} sents={len(doc.sentences)} tokens={n_tok} words={n_word} "
          f"run={t_run:.1f}s ({n_tok / t_run:.0f} tok/s, {len(text) / t_run:.0f} chars/s) write={t_write:.1f}s "
          + " ".join(f"{p}={t:.1f}s" for p, t in proc_time.items()) + mem, flush=True)
    if a.gold:
        r = ude.evaluate(ude.load_conllu_file(a.gold[k]), ude.load_conllu_file(outp))
        print(f"STANZA-RAW {NAME} {tag} " + " ".join(f"{m}={100 * r[m].f1:.2f}" for m in METRICS), flush=True)
