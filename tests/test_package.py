"""Stress test of the installed package over model packs: what a user can do through the Python API and the CLI.
python tests/test_package.py --models PACK_ROOT --ud UD_ROOT [--quick]

Checks (FAIL = broken promise, WARN = worth knowing, not a release blocker):
  1. switching: one Pipeline with many treebanks, documents parsed in a random interleaved order twice, equal to
     the first (sorted-order) pass byte for byte
  2. batch size: batch_size=1 vs 64 give the same output (WARN if not: padding numerics)
  3. input formats on gold test data: conllu (tokens and comments kept; keep=all reproduces the input columns),
     tokenized == conllu given the same tokens, sentences (one output sentence per input line, text preserved),
     metadata and paragraph marks, CoNLL-U with empty nodes (kept with keep=words,deps, else dropped)
  4. torture cases (tests/torture.py) through the packs API on non-Latin treebanks: the invariants of torture.check
  5. API errors: unknown treebank, language code, no treebank loaded -> clear exceptions
  6. CLI: stdin -> stdout, list, bad treebank and missing file -> non-zero exit with a message, no traceback
Prints PACKAGE PASS / PACKAGE FAIL."""
import argparse
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import torch

import torture
from udmono.api import Pipeline
from udmono.conllu import read_conllu

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True)
ap.add_argument("--ud", required=True, help="UD root with UD_*/<code>-ud-test.{txt,conllu} (e.g. data/ud-2.18/prep)")
ap.add_argument("--quick", action="store_true", help="fewer treebanks, no huge torture cases")
a = ap.parse_args()

TBS = {"fi_tdt": "UD_Finnish-TDT", "en_ewt": "UD_English-EWT", "ar_padt": "UD_Arabic-PADT", "zh_gsd": "UD_Chinese-GSD",
       "ja_gsd": "UD_Japanese-GSD", "he_htb": "UD_Hebrew-HTB", "ko_kaist": "UD_Korean-Kaist", "vi_vtb": "UD_Vietnamese-VTB",
       "de_gsd": "UD_German-GSD", "cs_pdtc": "UD_Czech-PDTC"}
if a.quick:
    TBS = {k: TBS[k] for k in ("fi_tdt", "ar_padt", "zh_gsd")}
fails, warns = [], []


def ok(what):
    print(f"OK   {what}", flush=True)


def fail(what):
    print(f"FAIL {what}", flush=True)
    fails.append(what)


def warn(what):
    print(f"WARN {what}", flush=True)
    warns.append(what)


def diff_lines(x, y):
    xs, ys = x.splitlines(), y.splitlines()
    return sum(p != q for p, q in zip(xs, ys)) + abs(len(xs) - len(ys))


def test_file(code, ext):
    return os.path.join(a.ud, TBS[code], f"{code}-ud-test.{ext}")


def gold(code, n):
    with open(test_file(code, "conllu"), encoding="utf-8") as f:
        return read_conllu(f)[:n]


def raw(code, n_chars=20000):
    with open(test_file(code, "txt"), encoding="utf-8") as f:
        return f.read()[:n_chars]


t0 = time.time()
nlp = Pipeline(sorted(TBS), models=a.models)
print(f"loaded {nlp.treebanks} in {time.time() - t0:.0f}s"
      + (f", GPU {torch.cuda.memory_allocated() / 2**30:.2f} GB" if torch.cuda.is_available() else ""), flush=True)

# ---- 1. switching ------------------------------------------------------------------------------------------------
texts = {c: raw(c) for c in TBS}
first = {c: nlp(texts[c], treebank=c).conllu for c in sorted(TBS)}
rng = random.Random(1)
for rnd in range(2):
    order = list(TBS)
    rng.shuffle(order)
    bad = [c for c in order if nlp(texts[c], treebank=c).conllu != first[c]]
    (fail if bad else ok)(f"switching round {rnd + 1} ({' '.join(order)})" + (f": differs for {bad}" if bad else ""))

# ---- 2. batch size -----------------------------------------------------------------------------------------------
for c in [x for x in ("fi_tdt", "zh_gsd") if x in TBS]:
    nlp1 = Pipeline(c, models=a.models, batch_size=1)
    out1 = nlp1(texts[c]).conllu
    d = diff_lines(first[c], out1)
    (warn if d else ok)(f"{c} batch_size 1 vs 64" + (f": {d} differing lines of {len(out1.splitlines())}" if d else ""))
    del nlp1

# ---- 3. input formats --------------------------------------------------------------------------------------------
COLS = ("form", "lemma", "upos", "xpos", "feats", "head", "deprel")
for c in [x for x in ("fi_tdt", "ar_padt", "zh_gsd", "he_htb") if x in TBS]:
    g = gold(c, 200)
    gtext = Pipeline.to_string(g)
    out = nlp.parse_conllu(gtext, treebank=c)
    same_tok = len(out) == len(g) and all([t.form for t in s.tokens] == [t.form for t in h.tokens]
                                          for s, h in zip(out, g))
    same_com = all(s.comments == h.comments for s, h in zip(out, g))
    (ok if same_tok and same_com else fail)(f"{c} conllu: tokens {'kept' if same_tok else 'CHANGED'}, "
                                            f"comments {'kept' if same_com else 'CHANGED'}")
    full = nlp.parse_conllu(gtext, keep=("words", "upos", "xpos", "feats", "lemma", "tree", "deps", "misc"), treebank=c)
    bad = [(si, col) for si, (s, h) in enumerate(zip(full, g)) for col in COLS
           if [getattr(w, col) for w in s.words] != [getattr(w, col) for w in h.words]]
    (fail if bad else ok)(f"{c} conllu keep=all reproduces the input" + (f": {bad[:3]}" if bad else ""))
    tok = nlp.parse_tokenized([[t.form for t in s.tokens] for s in g], treebank=c)
    d = sum(1 for s, h in zip(tok, out) for w, v in zip(s.words, h.words)
            if (w.form, w.upos, w.lemma, w.head, w.deprel) != (v.form, v.upos, v.lemma, v.head, v.deprel))
    # WARN: tokenized input has no SpaceAfter=No, so the encoder sees spaces the conllu text does not have
    (warn if d else ok)(f"{c} tokenized == conllu on the same tokens" + (f": {d} words differ" if d else ""))
    lines = [next(x[len("# text = "):] for x in s.comments if x.startswith("# text = ")) for s in g]
    sen = nlp.parse_sentences(lines, metadata=[{"line": i} for i in range(len(lines))],
                              newpars=[i % 50 == 0 for i in range(len(lines))], treebank=c)
    kept = all(torture.nows(lines[i]) == "".join(torture.nows(t.form) for t in s.tokens) for i, s in enumerate(sen))
    meta = all(f"# line = {i}" in s.comments for i, s in enumerate(sen))
    par = sum("# newpar" in s.comments for s in sen) == len(range(0, len(lines), 50))
    (ok if len(sen) == len(lines) and kept and meta and par else fail)(
        f"{c} sentences: {len(sen)}/{len(lines)} sentences, text {'kept' if kept else 'CHANGED'}, "
        f"metadata {'ok' if meta else 'MISSING'}, newpar {'ok' if par else 'WRONG'}")

# CoNLL-U with empty nodes (enhanced UD): kept with keep=words,deps, else dropped
en = "en_ewt" if "en_ewt" in TBS else None
if en:
    with open(test_file(en, "conllu"), encoding="utf-8") as f:
        blocks = f.read().split("\n\n")
    def is_empty(l):
        return l[:1].isdigit() and l.split("\t")[0].count(".") == 1
    withe = [b for b in blocks if any(is_empty(l) for l in b.splitlines())]
    if withe:
        src = "\n\n".join(withe[:20]) + "\n\n"
        try:
            n_in = sum(map(is_empty, src.splitlines()))
            for keep in (("misc",), ("words", "deps", "misc")):
                o = nlp.parse_conllu(src, keep=keep, treebank=en).conllu
                n_out = sum(map(is_empty, o.splitlines()))
                want = n_in if "deps" in keep else 0
                (ok if n_out == want else fail)(f"en_ewt conllu with {n_in} empty nodes, keep={','.join(keep)}: "
                                                f"{n_out} in the output (want {want})")
        except Exception as e:  # noqa: BLE001
            fail(f"en_ewt conllu with empty nodes crashed: {type(e).__name__}: {e}")

# ---- 4. torture through the packs API ----------------------------------------------------------------------------
HUGE = {"doc_1M_chars", "token_1M_chars", "sents_300_tokens_of_10k"}
cases = torture.cases(torture.unk_chars(nlp._store.tokenizer))
for c in [x for x in ("zh_gsd", "ar_padt") if x in TBS]:
    n_ok, slow = 0, []
    for name, text in cases.items():
        if (a.quick or c != "zh_gsd") and name in HUGE:
            continue
        t1 = time.time()
        try:
            doc = nlp(text, treebank=c)
            errs = torture.check(text, doc)
        except Exception as e:  # noqa: BLE001
            errs = [f"CRASH {type(e).__name__}: {str(e)[:200]}"]
        dt = time.time() - t1
        if errs:
            fail(f"torture {c} {name}: {errs[:2]}")
        else:
            n_ok += 1
        if dt > 60:
            slow.append(f"{name} {dt:.0f}s")
    ok(f"torture {c}: {n_ok} cases pass") if n_ok else None
    if slow:
        warn(f"torture {c} slow: {', '.join(slow)}")

# ---- 5. API errors -----------------------------------------------------------------------------------------------
for bad, exc in (("fi", KeyError), ("xx_nonexistent", KeyError)):
    try:
        nlp("x", treebank=bad)
        fail(f"treebank {bad!r} accepted")
    except exc as e:
        ok(f"treebank {bad!r} -> {exc.__name__}: {e.args[0]}")
    except Exception as e:  # noqa: BLE001
        fail(f"treebank {bad!r} -> {type(e).__name__} (expected {exc.__name__}): {e}")
try:
    Pipeline(models=a.models)("x")
    fail("no treebank loaded: no error")
except ValueError as e:
    ok(f"no treebank loaded -> ValueError: {e}")
except Exception as e:  # noqa: BLE001
    fail(f"no treebank loaded -> {type(e).__name__}: {e}")

# ---- 6. CLI ------------------------------------------------------------------------------------------------------
def cli(args, stdin=""):
    return subprocess.run([sys.executable, "-m", "udmono"] + args, input=stdin, capture_output=True, text=True)


c = sorted(TBS)[0]
r = cli(["parse", "--models", a.models, "-t", c], stdin=texts[c])
(ok if r.returncode == 0 and r.stdout == first[c] else fail)(f"CLI stdin->stdout {c}: exit {r.returncode}, "
                                                             f"{'same as API' if r.stdout == first[c] else 'DIFFERS'}")
r = cli(["list", "--models", a.models])
(ok if r.returncode == 0 and all(x in r.stdout for x in TBS) else fail)(f"CLI list: exit {r.returncode}")
for args, what in ((["parse", "--models", a.models, "-t", "fi"], "language code"),
                   (["parse", "--models", a.models, "-t", c, "/nonexistent/file.txt"], "missing input file"),
                   (["parse", "--models", "/nonexistent/root", "-t", c], "missing model root")):
    r = cli(args, stdin="Test.")
    good = r.returncode != 0 and "Traceback" not in r.stderr and r.stderr.strip()
    (ok if good else fail)(f"CLI {what}: exit {r.returncode}, stderr {r.stderr.strip().splitlines()[-1:] if r.stderr.strip() else 'EMPTY'}")

print(f"\n{len(fails)} FAIL, {len(warns)} WARN, {time.time() - t0:.0f}s")
print("PACKAGE FAIL" if fails else "PACKAGE PASS")
sys.exit(1 if fails else 0)
