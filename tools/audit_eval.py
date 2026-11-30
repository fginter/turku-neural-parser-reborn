#!/usr/bin/env python3
"""Audit of the UD 2.18 release evaluation: data hygiene, scores, Stanza comparison, timings.

python3 tools/audit_eval.py [--out DIR] [--upstream-scorer conll18_ud_eval.py] [--ud-tgz ud-treebanks-v2.18.tgz]
                            [--only CODE ...] [--jobs 8]
(roihu/audit.sbatch runs it on a compute node; standard library only, no GPU, no model loading.)

Every check prints WHAT it verifies, HOW, a CMD you can run yourself to verify one example by hand, and a RESULT:
  PASS / FAIL (something is wrong) / WARN (look at it) / INFO (numbers for you to judge) / SKIP (input missing).
The run ends with a summary table and AUDIT PASS (no FAIL) or AUDIT FAIL. Per-treebank TSVs go to --out.

  A  Data provenance    A1 test files are the release files (symlinks) · A2 train/dev: release or carved ·
                        A3 checksums against the official release tarball (--ud-tgz; your own download)
  B  Carved dev         B1 carved train + dev == release train, nothing else added or dropped
  C  Overlap            C1 test sentences also in train/dev: identical to the release's own overlap
  D  Training inputs    D1 parser and D2 segmenter logs name only train and dev · D3 one config for all ·
                        D4 build logs: one commit, test parsed only after training · D5 where the code reads test
  E  Scores             E1-E3 rescore every output (ours test+dev, Stanza x3) and compare with the numbers used in
                        the published tables · E3b Stanza outputs repaired before scoring · E4 vendored vs upstream scorer · E5 COMPARISON.md table vs data ·
                        E6 Wilcoxon-block significance counts vs data
  F  Dev-test gap       F1 test - dev per treebank (training on test would push test above dev)
  G  Recipe overfit     G1 margin over Stanza on treebanks touched during development vs never touched
  H  Stanza             H1 tb config used the treebank's own models · H2 versions/devices · H3 coverage and reasons
  I  Statistics         I1 significant wins/losses after Holm and Benjamini-Hochberg correction
  J  Timings            J1 speed table vs logs · J2 same input · J3 tok/s vs chars/s · J4 small inputs ·
                        J5 what is timed (code) · J6 run conditions
"""
import argparse
import ast
import collections
import csv
import glob
import hashlib
import importlib.util
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tarfile
from multiprocessing import Pool

BASE = os.environ.get("BASE", "/scratch/project_2000539/filip/tnpp-reborn")
METRICS = ["Tokens", "Sentences", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS",
           "MLAS", "BLEX"]
# not comparable (COMPARISON.md "Known limitations"): Coptic script unknown to XLM-R; 18-31 train sentences
SEVEN = {"cop_scriptorium", "cop_bohairic", "kk_ktb", "kpv_lattice", "bxr_bdt", "lij_glt", "kmr_kurmanji"}
STANZA_CFGS = ["tb", "default_accurate", "default"]
BUILD_COMMIT = "6ee603e"

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--base", default=BASE)
ap.add_argument("--code", default=os.getcwd(), help="checkout with udmono/, tools/, roihu/release218.txt, docs/")
ap.add_argument("--logs", default=None, help="build and Stanza logs (default: $BASE/turku-neural-parser-reborn/logs)")
ap.add_argument("--out", default=None, help="TSV output dir (default: $BASE/runs/audit/<SLURM_JOB_ID or 'local'>)")
ap.add_argument("--upstream-scorer", help="conll18_ud_eval.py downloaded by you (not the vendored copy)")
ap.add_argument("--ud-tgz", help="official UD 2.18 release tarball downloaded by you")
ap.add_argument("--eval-md", help="default: <code>/docs/internal/COMPARISON.md")
ap.add_argument("--only", nargs="*", help="restrict to these treebank codes (quick test)")
ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
a = ap.parse_args()

PREP = f"{a.base}/data/ud-2.18/prep"
ORIG = f"{a.base}/data/ud-2.18/ud-treebanks-v2.18"
RUNS = f"{a.base}/runs/xlm-roberta-large"
STZ = f"{a.base}/runs/stanza-1.15"
SIG = f"{a.base}/runs/signif"
LOGS = a.logs or f"{a.base}/turku-neural-parser-reborn/logs"
OUT = a.out or f"{a.base}/runs/audit/{os.environ.get('SLURM_JOB_ID', 'local')}"
EVAL_MD = a.eval_md or f"{a.code}/docs/internal/COMPARISON.md"
VENDORED = f"{a.code}/udmono/conll18_ud_eval.py"
os.makedirs(OUT, exist_ok=True)

RELEASE = [tuple(l.split()[:2]) for l in open(f"{a.code}/roihu/release218.txt")
           if l.strip() and not l.startswith("#")]
if a.only:
    RELEASE = [r for r in RELEASE if r[1] in a.only]
TB = {code: tb for tb, code in RELEASE}
CODES = [code for _, code in RELEASE]
EX_TB, EX = ("UD_Finnish-TDT", "fi_tdt") if "fi_tdt" in TB else (RELEASE[0][0], RELEASE[0][1])

# ---------------------------------------------------------------------------------------------- reporting
RESULTS = []


def check(cid, title, what, how, cmd):
    print("\n" + "=" * 110)
    print(f"[{cid}] {title}")
    print(f"WHAT  : {what}")
    print(f"HOW   : {how}")
    for c in ([cmd] if isinstance(cmd, str) else cmd):
        print(f"CMD   : {c}")


def result(cid, status, summary, details=(), limit=25, tsv=None):
    print(f"RESULT: {status}  {summary}")
    details = list(details)
    for d in details[:limit]:
        print(f"        {d}")
    if len(details) > limit:
        print(f"        ... {len(details) - limit} more" + (f" (all in {tsv})" if tsv else ""))
    if tsv:
        print(f"TSV   : {tsv}")
    RESULTS.append((cid, status, summary))
    sys.stdout.flush()


def write_tsv(name, header, rows):
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)
    return p


def f2(x):
    return "—" if x is None else f"{x:.2f}"


def p(path):  # paths in printed commands: $BASE-relative where possible
    return path.replace(a.base, "$BASE")


# ---------------------------------------------------------------------------------------------- CoNLL-U helpers
def sentences(path, full=False):
    """[(sent_id, key)] in file order; key = word forms (full=False) or every non-comment line (full=True)."""
    out, sid, rows = [], None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if rows:
                    out.append((sid, tuple(rows)))
                sid, rows = None, []
            elif line.startswith("#"):
                if line.startswith("# sent_id"):
                    sid = line.split("=", 1)[1].strip() if "=" in line else line
            else:
                if full:
                    rows.append(line)
                else:
                    c = line.split("\t")
                    if c[0].isdigit():
                        rows.append(c[1])
    if rows:
        out.append((sid, tuple(rows)))
    return out


def split_path(base, code, split, ext="conllu"):
    return f"{base}/{TB[code]}/{code}-ud-{split}.{ext}"


# ---------------------------------------------------------------------------------------------- A. provenance
def section_a():
    bad, carved, plain, missing = [], [], [], []
    for code in CODES:
        for ext in ("conllu", "txt"):
            f = split_path(PREP, code, "test", ext)
            want = split_path(ORIG, code, "test", ext)
            if not os.path.exists(f):
                missing.append(f"{code}: no {os.path.basename(f)}")
            elif not os.path.islink(f) or os.path.realpath(f) != os.path.realpath(want):
                bad.append(f"{code}: {os.path.basename(f)} -> {os.path.realpath(f)} (want the release file)")
    check("A1", "Test files are the UD 2.18 release files, not copies",
          "every prep/<TB>/*-ud-test.{conllu,txt} used for training/eval is a symlink to the release clone",
          "os.path.islink + realpath for all release treebanks",
          f"readlink -f {p(split_path(PREP, EX, 'test'))}")
    result("A1", "FAIL" if bad or missing else "PASS",
           f"{len(CODES) - len({x.split(':')[0] for x in bad + missing})}/{len(CODES)} treebanks OK", bad + missing)

    for code in CODES:
        d = f"{PREP}/{TB[code]}"
        is_carved = os.path.exists(f"{d}/CARVED.txt")
        for split in ("train", "dev"):
            f = split_path(PREP, code, split)
            if not os.path.exists(f):
                missing.append(f"{code}: no {split}")
            elif not is_carved and (not os.path.islink(f) or
                                    os.path.realpath(f) != os.path.realpath(split_path(ORIG, code, split))):
                bad.append(f"{code}: {split} is not the release file but there is no CARVED.txt")
        (carved if is_carved else plain).append(code)
    check("A2", "Train/dev are the release files, or a documented carve of the release train",
          "without CARVED.txt train and dev must be symlinks to the release; with it, see B1",
          "os.path.islink + realpath; CARVED.txt marks treebanks without a release dev split",
          [f"ls -l {p(PREP)}/{TB[EX]}/", f"cat {p(PREP)}/*/CARVED.txt"])
    result("A2", "FAIL" if bad or missing else "PASS",
           f"{len(plain)} treebanks use release train/dev, {len(carved)} have a carved dev: {' '.join(carved)}",
           bad + missing)
    return carved


def section_a3():
    check("A3", "Checksums against the official UD 2.18 tarball you downloaded yourself",
          "independent of this project: the release clone used here equals the official release",
          "sha256 of every *-ud-{train,dev,test}.{conllu,txt} in the tarball vs $BASE/data/ud-2.18/ud-treebanks-v2.18",
          ["tar -xzOf ud-treebanks-v2.18.tgz ud-treebanks-v2.18/" + TB[EX] + f"/{EX}-ud-test.conllu | sha256sum",
           f"sha256sum {p(split_path(ORIG, EX, 'test'))}"])
    if not a.ud_tgz:
        result("A3", "SKIP", "no --ud-tgz: download the UD 2.18 release (ud-treebanks-v2.18.tgz) from LINDAT "
               "(lindat.mff.cuni.cz, 'Universal Dependencies 2.18') and set UD_TGZ=... in roihu/audit.sbatch")
        return
    want = {}
    for code in CODES:
        for split in ("train", "dev", "test"):
            for ext in ("conllu", "txt"):
                f = split_path(ORIG, code, split, ext)
                if os.path.exists(f):
                    want[f"{TB[code]}/{os.path.basename(f)}"] = f
    seen, rows, fails, warns = set(), [], [], []
    with tarfile.open(a.ud_tgz) as t:
        for m in t:
            if not m.isfile():
                continue
            key = "/".join(m.name.split("/")[-2:])
            if key not in want:
                continue
            h = hashlib.sha256()
            src = t.extractfile(m)
            for chunk in iter(lambda: src.read(1 << 20), b""):
                h.update(chunk)
            h2 = hashlib.sha256(open(want[key], "rb").read()).hexdigest()
            same = h.hexdigest() == h2
            seen.add(key)
            rows.append((key, same))
            if not same:
                (fails if "-ud-test.conllu" in key else warns).append(f"{key}: differs")
    for key in sorted(set(want) - seen):
        warns.append(f"{key}: not in the tarball")
    tsv = write_tsv("A3_checksums.tsv", ["file", "identical"], rows)
    n_test = sum(1 for k, s in rows if "-ud-test.conllu" in k and s)
    result("A3", "FAIL" if fails else ("WARN" if warns else "PASS"),
           f"{sum(s for _, s in rows)}/{len(rows)} files identical; test CoNLL-U identical: {n_test}/{len(CODES)} "
           "(a .txt difference = our conllu_to_text.pl output differs from the release's; FAIL only for test gold)",
           fails + warns, tsv=tsv)


# ---------------------------------------------------------------------------------------------- B/C. carve, overlap
def tb_data(code):
    """Per-treebank data facts (worker)."""
    r = {"code": code}
    prep = {s: split_path(PREP, code, s) for s in ("train", "dev", "test")}
    orig = {s: split_path(ORIG, code, s) for s in ("train", "dev", "test")}
    cache = {}

    def sents(path, full=False):
        k = (os.path.realpath(path), full)
        if k not in cache:
            cache[k] = sentences(path, full) if os.path.exists(path) else []
        return cache[k]

    test = sents(prep["test"])
    r["n_test"] = len(test)
    r["n_train"] = len(sents(prep["train"]))
    r["n_dev"] = len(sents(prep["dev"]))
    prep_seen = {k for _, k in sents(prep["train"]) + sents(prep["dev"])}
    orig_seen = {k for _, k in sents(orig["train"]) + sents(orig["dev"])}
    r["ov_prep"] = sum(k in prep_seen for _, k in test)
    r["ov_orig"] = sum(k in orig_seen for _, k in test)
    r["ov_prep5"] = sum(k in prep_seen for _, k in test if len(k) >= 5)
    r["ov_orig5"] = sum(k in orig_seen for _, k in test if len(k) >= 5)
    r["ov_ids_differ"] = (sorted(i for i, (_, k) in enumerate(test) if k in prep_seen)
                          != sorted(i for i, (_, k) in enumerate(test) if k in orig_seen))
    ids_seen = {i for i, _ in sents(prep["train"]) + sents(prep["dev"]) if i}
    r["sid_overlap"] = sum(1 for i, _ in test if i and i in ids_seen)
    if os.path.exists(f"{PREP}/{TB[code]}/CARVED.txt"):
        tr, dv = sents(prep["train"], True), sents(prep["dev"], True)
        r["carve_equal"] = collections.Counter(tr + dv) == collections.Counter(sents(orig["train"], True))
        r["carve_dev_in_train"] = len({k for k in dv} & {k for k in tr})
        r["carve_orig_dev_exists"] = os.path.exists(orig["dev"])
    return r


def section_bc(data, carved):
    check("B1", "Carved dev splits come only from the release train",
          "for the treebanks without a release dev: carved train + carved dev is exactly the release train "
          "(same sentences, same lines, same multiset); dev sentences are not also left in train",
          "multiset of (sent_id, all token lines) per sentence; prep train+dev vs release train",
          f"diff <(cat $PREP/<TB>/<code>-ud-{{train,dev}}.conllu | grep '^# sent_id' | sort) "
          f"<(grep '^# sent_id' $ORIG/<TB>/<code>-ud-train.conllu | sort)   # TB/code from: cat {p(PREP)}/*/CARVED.txt")
    bad = []
    for code in carved:
        d = data[code]
        if not d.get("carve_equal"):
            bad.append(f"{code}: carved train+dev != release train")
        if d.get("carve_dev_in_train"):
            bad.append(f"{code}: {d['carve_dev_in_train']} dev sentences also in carved train (identical lines)")
        if d.get("carve_orig_dev_exists"):
            bad.append(f"{code}: carved although the release has a dev split")
    result("B1", "FAIL" if bad else "PASS", f"{len(carved) - len({b.split(':')[0] for b in bad})}/{len(carved)} "
           "carved treebanks are an exact partition of the release train", bad)

    check("C1", "No test sentence was added to the training data",
          "test sentences whose word sequence also occurs in the train/dev we trained on, vs in the release "
          "train/dev: must be the same sentences (UD itself has some, e.g. short formulaic sentences)",
          "word-form tuples; overlap computed for prep (used) and release (original) train+dev",
          f"comm -12 <(grep -h '^# text' {p(split_path(PREP, EX, 'test'))} | sort -u) "
          f"<(grep -h '^# text' {p(split_path(PREP, EX, 'train'))} {p(split_path(PREP, EX, 'dev'))} | sort -u) | wc -l")
    rows, bad, info = [], [], []
    for code in CODES:
        d = data[code]
        rows.append([code, d["n_train"], d["n_dev"], d["n_test"], d["ov_prep"], d["ov_orig"], d["ov_prep5"],
                     d["ov_orig5"], d["sid_overlap"]])
        if d["ov_prep"] != d["ov_orig"] or d["ov_ids_differ"]:
            bad.append(f"{code}: overlap used={d['ov_prep']} release={d['ov_orig']}")
    tsv = write_tsv("C1_overlap.tsv", ["code", "train", "dev", "test", "test_in_traindev_used",
                                       "test_in_traindev_release", "same_5plus_words_used",
                                       "same_5plus_words_release", "test_sent_ids_in_traindev"], rows)
    top = sorted(CODES, key=lambda c: -data[c]["ov_prep5"] / max(1, data[c]["n_test"]))[:10]
    info = [f"{c}: {data[c]['ov_prep5']}/{data[c]['n_test']} test sentences (>=5 words) also in release train/dev"
            for c in top if data[c]["ov_prep5"]]
    sid = [f"{c}: {data[c]['sid_overlap']} test sent_ids reused in train/dev" for c in CODES if data[c]["sid_overlap"]]
    tot = sum(data[c]["ov_prep"] for c in CODES)
    result("C1", "FAIL" if bad else "PASS",
           f"overlap identical to the release's own for {len(CODES) - len(bad)}/{len(CODES)} treebanks "
           f"({tot} test sentences in all; largest inherent overlaps of >=5-word sentences below, for your judgement)",
           bad + info + sid, tsv=tsv)


# ---------------------------------------------------------------------------------------------- D. training inputs
def kv_args(line):
    return dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)


def section_d():
    bad1, bad2 = [], []
    for code in CODES:
        want_tr, want_dv = split_path(PREP, code, "train"), split_path(PREP, code, "dev")
        f = f"{RUNS}/{code}_r218_parser/train.log"
        if not os.path.exists(f):
            bad1.append(f"{code}: no parser train.log")
        else:
            txt = open(f, encoding="utf-8", errors="replace").read()
            args = [kv_args(l) for l in txt.splitlines() if l.startswith("args ")]
            if not args:
                bad1.append(f"{code}: no args line")
            for g in args:
                if g.get("train") != want_tr or g.get("dev") != want_dv or g.get("test") != "None":
                    bad1.append(f"{code}: train={g.get('train')} dev={g.get('dev')} test={g.get('test')}")
            if "-ud-test" in txt:
                bad1.append(f"{code}: '-ud-test' appears in train.log")
        f = f"{RUNS}/{code}_r218_seg/seg_train.log"
        if not os.path.exists(f):
            bad2.append(f"{code}: no seg_train.log")
        else:
            txt = open(f, encoding="utf-8", errors="replace").read()
            args = [kv_args(l) for l in txt.splitlines() if l.startswith("args ")]
            if not args:
                bad2.append(f"{code}: no args line")
            for g in args:
                if g.get("train") != want_tr or g.get("dev") != want_dv or "test" in g:
                    bad2.append(f"{code}: train={g.get('train')} dev={g.get('dev')} test={g.get('test')}")
            if "-ud-test" in txt:
                bad2.append(f"{code}: '-ud-test' appears in seg_train.log")
    check("D1", "The parser was trained on train, selected on dev, and never given test",
          "every args line of every release parser train.log: train=prep train, dev=prep dev, test=None; "
          "no test path anywhere in the log",
          "parse 'args k=v ...' lines of $RUNS/<code>_r218_parser/train.log",
          f"grep '^args' {p(RUNS)}/{EX}_r218_parser/train.log | tr ' ' '\\n' | grep -E '^(train|dev|test)='")
    result("D1", "FAIL" if bad1 else "PASS", f"{len(CODES) - len({b.split(':')[0] for b in bad1})}/{len(CODES)} OK",
           bad1)
    check("D2", "The segmenter was trained on train, selected on dev, and never given test",
          "every args line of every release seg_train.log: train=prep train, dev=prep dev, no test option",
          "parse 'args' lines of $RUNS/<code>_r218_seg/seg_train.log",
          f"grep '^args' {p(RUNS)}/{EX}_r218_seg/seg_train.log | tr ' ' '\\n' | grep -E '^(train|dev|test)='")
    result("D2", "FAIL" if bad2 else "PASS", f"{len(CODES) - len({b.split(':')[0] for b in bad2})}/{len(CODES)} OK",
           bad2)

    check("D3", "One recipe for all treebanks (no per-treebank tuning)",
          "config.json (parser) and seg_config.json (segmenter) are the same for every release treebank",
          "distinct values per config key; train.log args other than paths",
          f"cat {p(RUNS)}/{EX}_r218_parser/config.json {p(RUNS)}/{EX}_r218_seg/seg_config.json")
    det, varying = [], []
    for name, sub in (("parser config.json", "parser/config.json"), ("seg_config.json", "seg/seg_config.json")):
        vals = collections.defaultdict(collections.Counter)
        for code in CODES:
            f = f"{RUNS}/{code}_r218_{sub}"
            if os.path.exists(f):
                for k, v in json.load(open(f)).items():
                    vals[k][json.dumps(v, sort_keys=True)] += 1
        for k, c in sorted(vals.items()):
            if len(c) > 1:
                varying.append(f"{name} {k}: " + ", ".join(f"{v} x{n}" for v, n in c.most_common()))
        det.append(f"{name}: " + " ".join(f"{k}={c.most_common(1)[0][0]}" for k, c in sorted(vals.items())
                                          if len(c) == 1))
    targs = collections.defaultdict(collections.Counter)
    for code in CODES:
        f = f"{RUNS}/{code}_r218_parser/train.log"
        if os.path.exists(f):
            for l in open(f, encoding="utf-8", errors="replace"):
                if l.startswith("args "):
                    for k, v in kv_args(l).items():
                        if k not in ("train", "dev", "test", "out"):
                            targs[k][v] += 1
                    break
    var = [f"train.log {k}: " + ", ".join(f"{v} x{n}" for v, n in c.most_common()) for k, c in targs.items()
           if len(c) > 1]
    result("D3", "WARN" if var or varying else "PASS",
           "identical across treebanks except the keys listed first (max_steps/eval_every 0 = auto, scaled by data "
           "size); then the shared values", var + varying + det, limit=40)
    return targs


def build_blocks():
    """{code: dict(commit, node, order_ok, time_test, chars_test, raw_test{}, raw_dev{})} from build logs."""
    out, nblocks = {}, collections.Counter()
    for f in sorted(glob.glob(f"{LOGS}/udmono_*.out")):
        cur = None
        for line in open(f, encoding="utf-8", errors="replace"):
            m = re.match(r"=== (\S+) (\S+) tb=(\S+) node=(\S+) start=(\S+ \S+)", line)
            if m:
                cur = {"commit": m.group(2), "node": m.group(4), "start": m.group(5), "log": f, "lines": [],
                       "code": m.group(3), "release": False}
                continue
            if cur is None:
                continue
            cur["lines"].append(line.rstrip("\n"))
            if "_r218_" in line and line.startswith("args"):
                cur["release"] = True
            if line.startswith("=== done"):
                if cur["release"]:
                    b = parse_block(cur)
                    nblocks[cur["code"]] += 1
                    if b.get("raw_test") or cur["code"] not in out:
                        out[cur["code"]] = b
                cur = None
    return out, nblocks


def parse_block(cur):
    b = {k: cur[k] for k in ("commit", "node", "start", "log")}
    L = cur["lines"]
    idx = lambda pred: next((i for i, l in enumerate(L) if pred(l)), None)
    i_par = idx(lambda l: l.startswith("--- parser done"))
    i_test = idx(lambda l: l.startswith("RAW test"))
    b["order_ok"] = i_test is None or (i_par is not None and i_par < i_test)
    b["test_before_parser"] = any("-ud-test" in l for l in L[:i_par or 0])
    for split in ("dev", "test"):
        i = idx(lambda l, s=split: l.startswith(f"RAW {s} "))
        if i is not None:
            b[f"raw_{split}"] = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", L[i]) if k in METRICS}
            t = next((L[j] for j in range(i - 1, max(i - 6, -1), -1) if L[j].startswith("TIME")), None)
            c = next((L[j] for j in range(i - 1, max(i - 6, -1), -1) if L[j].startswith("chars=")), None)
            if t:
                m = re.search(r"load=([\d.]+)s \| parse=([\d.]+)s \((\d+) tok/s, (\d+) chars/s\)", t)
                b[f"time_{split}"] = dict(load=float(m.group(1)), parse=float(m.group(2)), tok_s=int(m.group(3)),
                                         chars_s=int(m.group(4)))
            if c:
                b[f"chars_{split}"] = int(re.search(r"chars=(\d+)", c).group(1))
                b[f"tokens_{split}"] = int(re.search(r"tokens=(\d+)", c).group(1))
    return b


def section_d4(blocks, nblocks):
    check("D4", "Build logs: one code version, test parsed only after both models were trained",
          "for every release treebank there is a build log; all at the same commit; the first RAW test line comes "
          "after '--- parser done'; no test path is mentioned before that",
          "parse $LOGS/udmono_*.out blocks '=== <branch> <commit> tb=<code>' ... '=== done'",
          f"grep -n '^===\\|^--- \\|^RAW' {p(blocks[EX]['log']) if EX in blocks else '$LOGS/udmono_r40_*.out'}")
    bad, commits = [], collections.Counter()
    for code in CODES:
        b = blocks.get(code)
        if not b:
            bad.append(f"{code}: no build log block")
            continue
        commits[b["commit"]] += 1
        if not b["order_ok"]:
            bad.append(f"{code}: RAW test before 'parser done' ({b['log']})")
        if b["test_before_parser"]:
            bad.append(f"{code}: a test path appears before 'parser done' ({b['log']})")
    multi = [f"{c}: {n} release blocks (resumed/rerun; the last complete one is used)" for c, n in nblocks.items()
             if n > 1 and c in TB]
    st = "FAIL" if bad else ("WARN" if len(commits) > 1 else "PASS")
    result("D4", st, f"commits: {dict(commits)}; order OK for {len(CODES) - len(bad)}/{len(CODES)}", bad + multi)

    check("D5", "Where the training code at the build commit touches test (read it yourself)",
          "train.py reads --test only after training ('done. best sel'), and the release script never passes "
          "--test; seg_train.py has no test option",
          f"git show {BUILD_COMMIT}:<file> | grep",
          [f"git -C {a.code} show {BUILD_COMMIT}:udmono/train.py | grep -n 'a.test\\|done. best\\|\"--test\"'",
           f"git -C {a.code} show {BUILD_COMMIT}:udmono/seg_train.py | grep -n -i 'test'"])
    lines, st = [], "INFO"
    for f, pat in (("udmono/train.py", r"a\.test|done\. best|\"--test\""), ("udmono/seg_train.py", r"(?i)test")):
        try:
            src = subprocess.run(["git", "-C", a.code, "show", f"{BUILD_COMMIT}:{f}"], capture_output=True,
                                 text=True, check=True).stdout.splitlines()
        except Exception as e:  # noqa
            lines.append(f"{f}: git show failed ({e})")
            st = "WARN"
            continue
        hits = [(i + 1, l.strip()) for i, l in enumerate(src) if re.search(pat, l)]
        lines += [f"{f}:{n}: {l[:150]}" for n, l in hits] or [f"{f}: no match"]
        if f.endswith("train.py") and not f.endswith("seg_train.py"):
            done = next((n for n, l in hits if "done. best" in l), None)
            reads = [n for n, l in hits if "a.test" in l]
            if done is None or any(n < done for n in reads):
                st = "WARN"
    result("D5", st, "matching lines (line numbers at the build commit); a.test must appear only after 'done. best'",
           lines, limit=40)


# ---------------------------------------------------------------------------------------------- E. rescoring
_SCORERS = {}


def scorer(path):
    if path not in _SCORERS:
        spec = importlib.util.spec_from_file_location(f"scorer_{len(_SCORERS)}", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _SCORERS[path] = m
    return _SCORERS[path]


def score_job(job):
    key, gold, sysf, sc = job
    if not os.path.exists(sysf):
        return key, None, "no output file"
    try:
        m = scorer(sc)
        r = m.evaluate(m.load_conllu_file(gold), m.load_conllu_file(sysf))
        return key, {k: 100 * r[k].f1 for k in METRICS if k in r}, None
    except Exception as e:  # noqa
        return key, None, f"{type(e).__name__}: {e}"[:200]


def stanza_output(cfg, code):
    """The file the tables were computed from: the <UNK>-repaired copy if tools/compare_stanza.sh made one."""
    f = f"{STZ}/{cfg}/{code}/test.unkfixed.conllu"
    return f if os.path.exists(f) else f"{STZ}/{cfg}/{code}/test.conllu"


def load_json(cfg, code):
    f = f"{SIG}/r188_{cfg}/{code}.json"
    return json.load(open(f)) if os.path.exists(f) else None


def section_e(pool, upstream):
    jobs = []
    scorers = [("vendored", VENDORED)] + ([("upstream", upstream)] if upstream else [])
    for code in CODES:
        for name, sc in scorers:
            for split in ("test", "dev"):
                jobs.append(((name, "ours", split, code), split_path(PREP, code, split),
                             f"{RUNS}/{code}_r218_raw/{split}.raw.conllu", sc))
            for cfg in STANZA_CFGS:
                jobs.append(((name, f"stanza-{cfg}", "test", code), split_path(PREP, code, "test"),
                             stanza_output(cfg, code), sc))
    S, E = {}, {}
    for key, r, err in pool.imap_unordered(score_job, jobs, chunksize=1):
        S[key], E[key] = r, err
    rows = [[*k, *(f2(S[k].get(m)) if S[k] else "" for m in METRICS), E[k] or ""] for k in sorted(S)]
    tsv = write_tsv("E_rescored.tsv", ["scorer", "system", "split", "code", *METRICS, "error"], rows)

    # E1: ours scores without error
    check("E1", "Every one of our outputs is valid for the official scorer (test and dev)",
          "the scorer accepts each output; it also checks that the output's characters equal the gold's, i.e. the "
          "raw text was reproduced exactly",
          "conll18_ud_eval.evaluate(gold, system) for runs/<code>_r218_raw/{test,dev}.raw.conllu",
          f"python3 {p(VENDORED)} -v {p(split_path(PREP, EX, 'test'))} {p(RUNS)}/{EX}_r218_raw/test.raw.conllu")
    bad = [f"{k[3]} {k[2]}: {E[k]}" for k in S if k[0] == "vendored" and k[1] == "ours" and E[k]
           and not (k[2] == "dev" and not os.path.exists(split_path(PREP, k[3], "dev")))]
    result("E1", "FAIL" if bad else "PASS", f"{2 * len(CODES) - len(bad)}/{2 * len(CODES)} outputs scored", bad,
           tsv=tsv)

    # E2: rescored ours == numbers used for the tables (signif json 'a') and == build log
    check("E2", "Our numbers in the published tables are what the official scorer gives today",
          "rescored F1 (all 13 metrics) vs runs/signif/r188_tb/<code>.json 'a' (feeds COMPARISON.md) and vs the "
          "'RAW test' line in the build log",
          "abs difference <= 0.006 (logs and tables have 2 decimals)",
          [f"python3 -c \"import json; print(json.load(open('{p(SIG)}/r188_tb/{EX}.json'))['metrics']['LAS'])\"",
           f"grep '^RAW test' {p(BLOCKS[EX]['log']) if EX in BLOCKS else '$LOGS/...'}"])
    bad, n_json, n_log = [], 0, 0
    for code in CODES:
        r = S.get(("vendored", "ours", "test", code))
        if not r:
            continue
        j = load_json("tb", code)
        if j:
            n_json += 1
            for m, v in j["metrics"].items():
                if m in r and abs(r[m] - v["a"]) > 0.006:
                    bad.append(f"{code} {m}: rescored {r[m]:.2f} vs json {v['a']:.2f}")
        lg = BLOCKS.get(code, {}).get("raw_test")
        if lg:
            n_log += 1
            for m, v in lg.items():
                if m in r and abs(r[m] - v) > 0.006:
                    bad.append(f"{code} {m}: rescored {r[m]:.2f} vs build log {v:.2f}")
    result("E2", "FAIL" if bad else "PASS",
           f"{n_json} treebanks vs json, {n_log} vs build logs; {len(bad)} mismatches", bad)

    # E3: Stanza
    check("E3", "Stanza numbers in the tables are what the official scorer gives on Stanza's own output",
          "rescored Stanza outputs (runs/stanza-1.15/<cfg>/<code>/test.conllu, or test.unkfixed.conllu where "
          "tools/stanza_fix_unk.py repaired it, see E3b) vs json 'b' of r188_<cfg>",
          "abs difference <= 0.006",
          f"python3 {p(VENDORED)} -v {p(split_path(PREP, EX, 'test'))} {p(STZ)}/tb/{EX}/test.conllu")
    bad, n = [], collections.Counter()
    for cfg in STANZA_CFGS:
        for code in CODES:
            r, j = S.get(("vendored", f"stanza-{cfg}", "test", code)), load_json(cfg, code)
            if j and not r:
                bad.append(f"{cfg} {code}: json exists but rescoring failed: {E.get(('vendored', f'stanza-{cfg}', 'test', code))}")
            if r and j:
                n[cfg] += 1
                for m, v in j["metrics"].items():
                    if m in r and abs(r[m] - v["b"]) > 0.006:
                        bad.append(f"{cfg} {code} {m}: rescored {r[m]:.2f} vs json {v['b']:.2f}")
    result("E3", "FAIL" if bad else "PASS", f"compared: {dict(n)}; {len(bad)} mismatches", bad)

    check("E3b", "Stanza outputs that were repaired before scoring",
          "Stanza replaces overlong tokens (e.g. URLs) with the FORM '<UNK>', which the official scorer rejects; "
          "tools/stanza_fix_unk.py restores those FORMs from Stanza's own start_char/end_char. This helps Stanza "
          "(otherwise the file scores nothing); it should be stated in the results",
          "list test.unkfixed.conllu files; count restored tokens; diff must touch only the FORM column",
          f"diff {p(STZ)}/tb/en_ewt/test.conllu {p(STZ)}/tb/en_ewt/test.unkfixed.conllu | head")
    det, bad = [], []
    for cfg in STANZA_CFGS:
        for code in CODES:
            f = f"{STZ}/{cfg}/{code}/test.unkfixed.conllu"
            if not os.path.exists(f):
                continue
            o = open(f"{STZ}/{cfg}/{code}/test.conllu", encoding="utf-8").read().split("\n")
            r = open(f, encoding="utf-8").read().split("\n")
            if len(o) != len(r):
                bad.append(f"{cfg} {code}: line counts differ")
                continue
            nd = 0
            for x, y in zip(o, r):
                if x != y:
                    cx, cy = x.split("\t"), y.split("\t")
                    if len(cx) != 10 or len(cy) != 10 or cx[1] != "<UNK>" or cx[:1] + cx[2:] != cy[:1] + cy[2:]:
                        bad.append(f"{cfg} {code}: a change other than restoring an <UNK> FORM: {y[:80]}")
                        break
                    nd += 1
            det.append(f"{cfg} {code}: {nd} FORMs restored")
    result("E3b", "FAIL" if bad else ("INFO" if det else "PASS"),
           f"{len(det)} Stanza files repaired; not yet mentioned in COMPARISON.md" if det else "no repairs", bad + det)

    # E4: vendored vs upstream
    check("E4", "The vendored scorer is the official one",
          "sha256 of udmono/conll18_ud_eval.py vs the upstream file you downloaded; if they differ, every output "
          "is also scored with upstream and the scores compared",
          "sha256 + full rescoring with --upstream-scorer",
          [f"sha256sum {p(VENDORED)} <your download>", f"diff {p(VENDORED)} <your download>"])
    hv = hashlib.sha256(open(VENDORED, "rb").read()).hexdigest()
    if not upstream:
        result("E4", "SKIP", f"no --upstream-scorer (vendored sha256 {hv[:16]}...)")
    else:
        hu = hashlib.sha256(open(upstream, "rb").read()).hexdigest()
        bad = []
        for k, r in S.items():
            if k[0] != "upstream":
                continue
            rv = S.get(("vendored",) + k[1:])
            if (r is None) != (rv is None):
                bad.append(f"{k[1:]}: one scorer failed")
            elif r and any(abs(r[m] - rv[m]) > 1e-9 for m in r if m in rv):
                bad.append(f"{k[1:]}: scores differ")
        st = "PASS" if hv == hu else ("FAIL" if bad else "WARN")
        result("E4", st, f"vendored {hv[:16]} upstream {hu[:16]} ({'identical files' if hv == hu else 'files differ'}); "
               f"{len(bad)} score differences over {sum(1 for k in S if k[0] == 'upstream')} outputs", bad)
    return S, E


def section_e5():
    check("E5", "The full per-treebank table in COMPARISON.md matches the data",
          "every cell of the 'Against Stanza tb' table (value, delta, 🟢/🔴/⚪) vs runs/signif/r188_tb/<code>.json",
          "value = round(a,2), delta = round(a-b,2), mark = 🟢/🔴 iff p<0.05 with that sign, else ⚪",
          f"grep '^| {EX}' {p(EVAL_MD)}")
    if not os.path.exists(EVAL_MD):
        result("E5", "SKIP", f"no {EVAL_MD}")
        return
    txt = open(EVAL_MD, encoding="utf-8").read()
    sec = txt[txt.find("## Release: all 188"):]
    sec = sec[sec.find("### Against Stanza `tb`"):]
    hdr, bad, n = None, [], 0
    for line in sec.splitlines():
        if line.startswith("| TB |"):
            hdr = [c.strip() for c in line.strip("|").split("|")]
            continue
        if line.startswith("###") and hdr:
            break
        if not hdr or not line.startswith("| ") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        code = cells[0].rstrip("†")
        if code not in TB:
            continue
        j = load_json("tb", code)
        if not j:
            bad.append(f"{code}: in the table but no json")
            continue
        n += 1
        for m, c in zip(hdr[1:], cells[1:]):
            mm = re.match(r"([\d.]+) (\S)([+\-−][\d.]+)", c)
            if not mm or m not in j["metrics"]:
                continue
            v, mark, d = float(mm.group(1)), mm.group(2), float(mm.group(3).replace("−", "-"))
            J = j["metrics"][m]
            want = "🟢" if J["p"] < 0.05 and J["delta"] > 0 else ("🔴" if J["p"] < 0.05 and J["delta"] < 0 else "⚪")
            if abs(v - J["a"]) > 0.006 or abs(d - J["delta"]) > 0.006 or mark != want:
                bad.append(f"{code} {m}: table '{c}' vs json a={J['a']:.2f} d={J['delta']:+.2f} p={J['p']} ({want})")
    missing = [c for c in CODES if load_json("tb", c) and f"| {c}" not in sec]
    result("E5", "FAIL" if bad or not n else "PASS", f"{n} rows checked, {len(bad)} cell mismatches, "
           f"{len(missing)} treebanks with json but no row", bad + [f"no row: {c}" for c in missing])


def section_e6():
    check("E6", "Win/loss/significance counts in the Wilcoxon block of COMPARISON.md match the data",
          "per metric: sig. wins = #treebanks with p<0.05 and delta>0, sig. losses likewise, over all r188_tb jsons",
          "recount from runs/signif/r188_tb/*.json; compare with the first 'Wilcoxon signed-rank over N' block",
          f"sed -n '/Wilcoxon signed-rank over/,/^```/p' {p(EVAL_MD)} | head -16")
    if not os.path.exists(EVAL_MD) or a.only:
        result("E6", "SKIP", "no COMPARISON.md" if not a.only else "--only given (counts need all treebanks)")
        return
    js = [load_json("tb", c) for c in CODES]
    js = [j for j in js if j]
    txt = open(EVAL_MD, encoding="utf-8").read()
    sec = txt[txt.find("## Release: all 188"):]
    blk = sec[sec.find("Wilcoxon signed-rank over"):].split("```")[0].splitlines()
    bad, n = [], 0
    for line in blk[2:]:
        c = line.split()
        if len(c) < 10 or c[0] not in METRICS:
            continue
        m = c[0]
        ds = [(j["metrics"][m]["delta"], j["metrics"][m]["p"]) for j in js if m in j["metrics"]]
        sw = sum(1 for d, pv in ds if pv < 0.05 and d > 0)
        sl = sum(1 for d, pv in ds if pv < 0.05 and d < 0)
        n += 1
        if (int(c[-2]), int(c[-1])) != (sw, sl):
            bad.append(f"{m}: table sig wins/losses {c[-2]}/{c[-1]}, data {sw}/{sl}")
    result("E6", "FAIL" if bad or not n else "PASS", f"{n} metrics checked over {len(js)} treebanks", bad)


# ---------------------------------------------------------------------------------------------- F/G. gaps, overfit
def perm_test(x, y, n=10000, seed=0):
    """Two-sided permutation p-value for the difference of means."""
    rng, obs, pool_ = random.Random(seed), statistics.mean(x) - statistics.mean(y), list(x) + list(y)
    k, hit = len(x), 0
    for _ in range(n):
        rng.shuffle(pool_)
        if abs(statistics.mean(pool_[:k]) - statistics.mean(pool_[k:])) >= abs(obs) - 1e-12:
            hit += 1
    return obs, (hit + 1) / (n + 1)


def quart(v):
    v = sorted(v)
    q = lambda f: v[min(len(v) - 1, int(f * (len(v) - 1) + 0.5))]
    return f"min {v[0]:+.2f} q1 {q(.25):+.2f} median {q(.5):+.2f} q3 {q(.75):+.2f} max {v[-1]:+.2f}"


def section_f(S, data):
    check("F1", "Dev-test gap looks like honest held-out evaluation",
          "test - dev per treebank and metric (our raw-text scores, rescored). Dev chose the checkpoint, so dev is "
          "biased upward: an honest setup gives a median gap <= ~0. Training on test would show test well above "
          "dev, most strongly on small treebanks",
          "rescored dev.raw.conllu and test.raw.conllu (E1); buckets by train sentences",
          f"grep '^RAW' {p(BLOCKS[EX]['log']) if EX in BLOCKS else '$LOGS/...'}")
    rows, gaps = [], collections.defaultdict(list)
    for code in CODES:
        t, d = S.get(("vendored", "ours", "test", code)), S.get(("vendored", "ours", "dev", code))
        if not t or not d:
            continue
        g = {m: t[m] - d[m] for m in ("UPOS", "Lemmas", "LAS", "MLAS", "BLEX")}
        n = data[code]["n_train"]
        bucket = "<500" if n < 500 else ("500-5k" if n < 5000 else ">=5k")
        rows.append([code, n, bucket, *(f2(g[m]) for m in g), f2(t["LAS"]), f2(d["LAS"])])
        for m, v in g.items():
            gaps[(m, "all")].append(v)
            gaps[(m, bucket)].append(v)
    tsv = write_tsv("F1_dev_test_gap.tsv", ["code", "train_sents", "bucket", "d_UPOS", "d_Lemmas", "d_LAS", "d_MLAS",
                                            "d_BLEX", "test_LAS", "dev_LAS"], rows)
    det = []
    for m in ("LAS", "UPOS", "Lemmas", "MLAS", "BLEX"):
        for b in ("all", "<500", "500-5k", ">=5k"):
            v = gaps.get((m, b))
            if v:
                det.append(f"{m:6} {b:7} n={len(v):3}  test>dev in {sum(x > 0 for x in v):3}  mean {statistics.mean(v):+.2f}  "
                           + quart(v))
    big = sorted((r for r in rows if float(r[5]) > 5), key=lambda r: -float(r[5]))
    det += [f"test LAS > dev LAS + 5: {r[0]} (train {r[1]}, test {r[8]}, dev {r[9]})" for r in big]
    las = gaps.get(("LAS", "all"), [0])
    st = "INFO" if statistics.median(las) <= 1.0 else "WARN"
    result("F1", st, f"median test-dev LAS {statistics.median(las):+.2f} over {len(las)} treebanks "
           "(dev and test differ in size and genre per treebank, so single large gaps happen; look at the pattern)",
           det, limit=40, tsv=tsv)


def touched_codes():
    t = collections.defaultdict(set)
    for d in ("xlm-roberta-large", "xlm-roberta-base", "mmBERT-base"):
        for name in os.listdir(f"{a.base}/runs/{d}") if os.path.isdir(f"{a.base}/runs/{d}") else []:
            if "_r218_" in name:
                continue
            code = "_".join(name.split("_")[:2])
            t[code].add(f"{d}/{name}")
    return t


def section_g(S):
    t = touched_codes()
    touched = [c for c in CODES if c in t]
    check("G1", "The recipe was not tuned to the test sets of the treebanks used during development",
          "margin over Stanza tb on treebanks touched during development (any non-release run in runs/) vs the "
          "never-touched ones, excluding the 7 non-comparable. If development had (even indirectly) fitted test, "
          "the touched treebanks would show a larger margin",
          "mean delta (ours - Stanza tb, from r188_tb jsons) per group; two-sided permutation test, 10,000 draws",
          f"ls {p(a.base)}/runs/xlm-roberta-large | grep -v _r218_ | cut -d_ -f1-2 | sort -u")
    det = [f"touched ({len(touched)}): {' '.join(touched)}"]
    for m in ("UPOS", "UFeats", "Lemmas", "LAS", "MLAS", "BLEX"):
        x, y = [], []
        for c in CODES:
            j = load_json("tb", c)
            if not j or c in SEVEN or m not in j["metrics"]:
                continue
            (x if c in t else y).append(j["metrics"][m]["delta"])
        if len(x) > 1 and len(y) > 1:
            d, pv = perm_test(x, y)
            det.append(f"{m:6} touched n={len(x):3} mean {statistics.mean(x):+.2f} median {statistics.median(x):+.2f} | "
                       f"untouched n={len(y):3} mean {statistics.mean(y):+.2f} median {statistics.median(y):+.2f} | "
                       f"diff {d:+.2f} p={pv:.3f}")
    # dev-test gap by group as well
    for grp, sel in (("touched", lambda c: c in t), ("untouched", lambda c: c not in t)):
        v = [S[("vendored", "ours", "test", c)]["LAS"] - S[("vendored", "ours", "dev", c)]["LAS"] for c in CODES
             if sel(c) and S.get(("vendored", "ours", "test", c)) and S.get(("vendored", "ours", "dev", c))]
        if v:
            det.append(f"test-dev LAS, {grp}: n={len(v)} median {statistics.median(v):+.2f}")
    result("G1", "INFO", "touched treebanks are the big, well-resourced ones, so a somewhat smaller margin there is "
           "expected (Stanza is strongest there too); a LARGER margin on touched would be the warning sign", det)


# ---------------------------------------------------------------------------------------------- H. Stanza
def stanza_blocks():
    """{(cfg, code): dict} from the combined Stanza log; later blocks (fix reruns) win."""
    f = f"{LOGS}/stanza_r188_combined.out"
    out, node, cur = {}, None, None
    if not os.path.exists(f):
        return out
    for line in open(f, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        m = re.match(r"=== job=(\S+) node=(\S+) start=(\S+ \S+)", line)
        if m:
            node = (m.group(1), m.group(2), m.group(3))
            continue
        m = re.match(r"--- (\S+) (\S+) \d\d:\d\d", line)
        if m:
            cur = {"cfg": m.group(1), "code": m.group(2), "job": node, "lines": []}
            out[(m.group(1), m.group(2))] = cur
            continue
        if cur is not None:
            cur["lines"].append(line)
    for b in out.values():
        L = b["lines"]
        b["package"] = next((l.split("package_used=", 1)[1] for l in L if "package_used=" in l), None)
        b["version"] = next((re.search(r"stanza=(\S+) torch=(\S+) device=(.*?) package_used", l).groups()
                             for l in L if "package_used=" in l and "stanza=" in l), None)
        t = next((l for l in L if l.startswith("STANZA-TIME") and " test: " in l), None)
        if t:
            m = re.search(r"chars=(\d+) .*tokens=(\d+) .*run=([\d.]+)s \((\d+) tok/s, (\d+) chars/s\)", t)
            b["time"] = dict(chars=int(m.group(1)), tokens=int(m.group(2)), run=float(m.group(3)),
                             tok_s=int(m.group(4)), chars_s=int(m.group(5)))
        b["error"] = next((l for l in reversed(L) if re.search(r"Error|FAILED|Killed|OOM|out of memory", l)), None)
        b["transformers"] = sorted({m for l in L for m in re.findall(r"transformer=(\S+)", l) if m != "none"})
    return out


def section_h(SB):
    check("H1", "Stanza 'tb' used the models of the evaluated treebank",
          "every processor in package_used is the test treebank's own model (name starts with its short code); "
          "exceptions are listed",
          "parse 'STANZA-MODEL ... package_used={...}' of each '--- tb <code>' block in the combined Stanza log",
          f"grep -A2 '^--- tb {EX} ' {p(LOGS)}/stanza_r188_combined.out")
    bad, ok = [], 0
    for code in CODES:
        b = SB.get(("tb", code))
        if not b or not b["package"]:
            continue
        short = code.split("_", 1)[1]
        try:
            pk = ast.literal_eval(b["package"])
        except Exception:  # noqa
            bad.append(f"{code}: unparsable package {b['package'][:80]}")
            continue
        wrong = {k: v for k, v in pk.items() if not (v == short or v.startswith(short + "_"))}
        if wrong:
            bad.append(f"{code}: not the treebank's own model: {wrong}")
        else:
            ok += 1
    result("H1", "WARN" if bad else "PASS", f"{ok} treebanks used only their own models; exceptions below "
           "(expected: en_eslspok lemma from the language default, it has no lemmatizer of its own)", bad)

    check("H2", "One Stanza version, one device type",
          "stanza and torch versions and the device of every Stanza run",
          "the 'stanza=.. torch=.. device=..' part of STANZA-MODEL lines",
          f"grep -o 'stanza=.*package_used' {p(LOGS)}/stanza_r188_combined.out | sort | uniq -c")
    vs = collections.Counter(b["version"] for (cfg, c), b in SB.items() if b.get("version") and c in TB
                             and not cfg.endswith("-cpu"))
    result("H2", "PASS" if len(vs) == 1 else "WARN", f"{len(vs)} distinct", [f"{v}: {n} runs" for v, n in vs.items()])

    check("H3", "Stanza coverage: every treebank has a score or a stated reason",
          "per config: treebanks with a json (in the tables) vs without, with the last error line from the log",
          "runs/signif/r188_<cfg>/*.json + combined Stanza log",
          f"grep -B3 '^FAILED' {p(LOGS)}/stanza_r188_combined.out")
    det, rows = [], []
    for cfg in STANZA_CFGS:
        have = [c for c in CODES if load_json(cfg, c)]
        miss = [c for c in CODES if c not in have]
        det.append(f"{cfg}: {len(have)} scored, {len(miss)} not")
        for c in miss:
            b = SB.get((cfg, c))
            why = "not run" if not b else (b["error"] or ("no output" if not os.path.exists(
                f"{STZ}/{cfg}/{c}/test.conllu") else "output exists but no json"))
            det.append(f"   {cfg} {c}: {why[:140]}")
            rows.append([cfg, c, why])
    tsv = write_tsv("H3_stanza_missing.tsv", ["config", "code", "reason"], rows)
    result("H3", "INFO", "compare with 'Known limitations' in COMPARISON.md; any reason not documented there "
           "should be added to the results", det, limit=60, tsv=tsv)


# ---------------------------------------------------------------------------------------------- I. statistics
def section_i():
    check("I1", "Significance survives multiple-comparison correction",
          "per metric, the per-treebank paired-bootstrap p-values are corrected over all treebanks: Holm (family-wise "
          "error 5%) and Benjamini-Hochberg (false discovery rate 5%); counts of significant wins/losses",
          "from runs/signif/r188_tb/*.json; bootstrap p has a floor of 1/10,000",
          "(no single command: Holm = compare the k-th smallest p with 0.05/(m-k+1), in order)")
    det = []
    for excl, label in ((set(), "all"), (SEVEN, "without the 7")):
        det.append(f"{label}:   metric      m | uncorrected win/loss | Holm win/loss | BH win/loss")
        for m in METRICS:
            v = [(j["metrics"][m]["p"], j["metrics"][m]["delta"]) for c in CODES if c not in excl
                 for j in [load_json("tb", c)] if j and m in j["metrics"]]
            if not v:
                continue
            n = len(v)
            ps = sorted(range(n), key=lambda i: v[i][0])
            holm = set()
            for k, i in enumerate(ps):
                if v[i][0] <= 0.05 / (n - k):
                    holm.add(i)
                else:
                    break
            kmax = max([k + 1 for k, i in enumerate(ps) if v[i][0] <= 0.05 * (k + 1) / n], default=0)
            bh = set(ps[:kmax])
            cnt = lambda s: f"{sum(1 for i in s if v[i][1] > 0):3}/{sum(1 for i in s if v[i][1] < 0):3}"
            det.append(f"   {m:10} {n:4} | {cnt([i for i in range(n) if v[i][0] < 0.05]):>20} | {cnt(holm):>13} | "
                       f"{cnt(bh):>11}")
    result("I1", "INFO", "report the Holm or BH column in the results (or state the correction)", det, limit=40)


# ---------------------------------------------------------------------------------------------- J. timings
def section_j(SB):
    check("J1", "The speed table (runs/signif/r188.speed.md) is what the logs say",
          "udmono tok/s per treebank re-derived from the build logs (TIME line before 'RAW test') and Stanza tok/s "
          "from STANZA-TIME lines, vs the table",
          "exact integer match",
          [f"grep -B2 '^RAW test' {p(BLOCKS[EX]['log']) if EX in BLOCKS else '$LOGS/...'}",
           f"grep '^| {EX} ' {p(SIG)}/r188.speed.md"])
    f = f"{SIG}/r188.speed.md"
    bad, n = [], 0
    if os.path.exists(f):
        for line in open(f, encoding="utf-8"):
            if line.startswith("| TB (CPU)"):
                break  # the CPU table follows the GPU one
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) < 5 or c[0] not in TB or not c[1].isdigit():
                continue
            n += 1
            ours = BLOCKS.get(c[0], {}).get("time_test", {}).get("tok_s")
            if ours != int(c[1]):
                bad.append(f"{c[0]}: table {c[1]} vs log {ours}")
            for cfg, cell in zip(["default", "default_accurate", "tb"], c[2:5]):
                b = SB.get((cfg, c[0]))
                st = b.get("time", {}).get("tok_s") if b else None
                if cell.isdigit() and st is not None and abs(int(cell) - st) > 15:
                    bad.append(f"{c[0]} stanza {cfg}: table {cell} vs log {st}")
        result("J1", "FAIL" if bad else "PASS", f"{n} rows checked, {len(bad)} mismatches "
               "(Stanza: the table takes tok/s from the summary TSV, the log has the same value up to rounding)", bad)
    else:
        result("J1", "SKIP", f"no {f}")

    check("J2", "Both systems timed on the same input text",
          "characters of test input in our log and in Stanza's log == characters of the release *-ud-test.txt",
          "chars= in our 'chars=' line and in STANZA-TIME; len(open(txt).read())",
          f"python3 -c \"print(len(open('{p(split_path(PREP, EX, 'test', 'txt'))}').read()))\"")
    bad, n = [], 0
    for code in CODES:
        txt = split_path(PREP, code, "test", "txt")
        if not os.path.exists(txt):
            continue
        L = len(open(txt, encoding="utf-8", errors="replace").read())
        ours = BLOCKS.get(code, {}).get("chars_test")
        b = SB.get(("tb", code))
        st = b.get("time", {}).get("chars") if b else None
        n += 1
        if ours is not None and ours != L:
            bad.append(f"{code}: ours {ours} vs file {L}")
        if st is not None and st != L:
            bad.append(f"{code}: stanza tb {st} vs file {L}")
    result("J2", "FAIL" if bad else "PASS", f"{n} treebanks, {len(bad)} mismatches", bad)

    rows, rt, rc, big_t, big_c, faster = [], [], [], [], [], 0
    for code in CODES:
        o, b = BLOCKS.get(code, {}), SB.get(("tb", code))
        if not o.get("time_test") or not b or not b.get("time"):
            continue
        ot, st = o["time_test"], b["time"]
        r_t, r_c = ot["tok_s"] / max(1, st["tok_s"]), ot["chars_s"] / max(1, st["chars_s"])
        rt.append(r_t); rc.append(r_c)
        faster += r_c > 1
        if st["chars"] >= 50000:
            big_t.append(r_t); big_c.append(r_c)
        rows.append([code, st["chars"], o.get("tokens_test"), st["tokens"], ot["tok_s"], st["tok_s"], ot["chars_s"],
                     st["chars_s"], f"{r_t:.2f}", f"{r_c:.2f}", ot["parse"], st["run"], o.get("node"),
                     b["job"][1] if b.get("job") else ""])
    tsv = write_tsv("J_speed.tsv", ["code", "chars", "tokens_ours", "tokens_stanza", "tok_s_ours", "tok_s_stanza_tb",
                                    "chars_s_ours", "chars_s_stanza_tb", "speedup_tok", "speedup_chars",
                                    "parse_s_ours", "run_s_stanza", "node_ours", "node_stanza"], rows)
    check("J3", "Speed-up does not depend on how tokens are counted",
          "tok/s divides by each system's OWN predicted token count; chars/s has the same denominator for both. "
          "The two speed-up ratios (ours / Stanza tb) should agree",
          "per treebank ratios from J_speed.tsv; medians",
          f"column -t {p(OUT)}/J_speed.tsv | head")
    if rt:
        mt, mc = statistics.median(rt), statistics.median(rc)
        result("J3", "PASS" if abs(mt - mc) / mc < 0.05 else "WARN",
               f"median speed-up vs Stanza tb: {mt:.2f}x by tok/s, {mc:.2f}x by chars/s over {len(rt)} treebanks; "
               f"ours faster (chars/s) on {faster}/{len(rc)}", tsv=tsv)
    else:
        result("J3", "SKIP", "no timing pairs")

    check("J4", "Small test sets do not drive the speed claim",
          "fixed per-call overhead dominates tiny inputs; speed-up restricted to test sets >= 50k characters",
          "J_speed.tsv, chars >= 50000",
          f"awk -F'\\t' 'NR>1 && $2>=50000' {p(OUT)}/J_speed.tsv | wc -l")
    if big_c:
        small = sum(1 for r in rows if r[1] < 5000)
        result("J4", "INFO", f"{len(big_c)} treebanks >= 50k chars: median speed-up {statistics.median(big_c):.2f}x "
               f"(chars/s), {statistics.median(big_t):.2f}x (tok/s); {small} treebanks have < 5k chars")
    else:
        result("J4", "SKIP", "no treebank >= 50k chars")

    check("J5", "What exactly is timed (read the code)",
          "both exclude model loading and include the whole raw-text pipeline; GPU synchronized before the clock stops",
          f"udmono/pipeline.py at {BUILD_COMMIT} and tools/run_stanza.py",
          [f"git -C {a.code} show {BUILD_COMMIT}:udmono/pipeline.py | grep -n 't0 =\\|t1 =\\|t2 =\\|synchronize'",
           f"grep -n 'sync()\\|t_load\\|time.time()' {a.code}/tools/run_stanza.py"])
    det = []
    try:
        src = subprocess.run(["git", "-C", a.code, "show", f"{BUILD_COMMIT}:udmono/pipeline.py"], capture_output=True,
                             text=True, check=True).stdout.splitlines()
        det += [f"pipeline.py:{i + 1}: {l.strip()}" for i, l in enumerate(src)
                if re.search(r"t[012] = |synchronize|TIME load", l)]
    except Exception as e:  # noqa
        det.append(f"git show failed: {e}")
    f = f"{a.code}/tools/run_stanza.py"
    if os.path.exists(f):
        det += [f"run_stanza.py:{i + 1}: {l.strip()}" for i, l in enumerate(open(f, encoding="utf-8"))
                if re.search(r"def sync|t_load|= sync\(\)|time\.time\(\)", l)]
    result("J5", "INFO", "timed region per system", det, limit=30)

    check("J6", "Run conditions",
          "nodes and dates of the timed runs: one measurement per treebank and system, on different GH200 nodes",
          "node names from the build logs and the Stanza job headers",
          f"grep '^=== job' {p(LOGS)}/stanza_r188_combined.out")
    on = collections.Counter(r[12] for r in rows)
    sn = collections.Counter(r[13] for r in rows)
    result("J6", "INFO", f"ours on {len(on)} nodes, Stanza tb on {len(sn)} nodes; single runs, no repeats. For the "
           "paper: a same-node, repeated, warm benchmark on ~10 treebanks (roihu/bench.sbatch)",
           [f"ours  : {dict(on.most_common(8))}", f"stanza: {dict(sn)}"])


# ---------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    print(f"udmono evaluation audit  base={a.base}  code={a.code}  out={OUT}  treebanks={len(CODES)}  jobs={a.jobs}")
    try:
        head = subprocess.run(["git", "-C", a.code, "log", "-1", "--format=%h %s"], capture_output=True,
                              text=True).stdout.strip()
        print(f"audit code: {head}")
    except Exception:  # noqa
        pass
    carved = section_a()
    section_a3()
    with Pool(a.jobs) as pool:
        data = {r["code"]: r for r in pool.imap_unordered(tb_data, CODES)}
        section_bc(data, carved)
        section_d()
        BLOCKS, NB = build_blocks()
        section_d4(BLOCKS, NB)
        S, E = section_e(pool, a.upstream_scorer)
    section_e5()
    section_e6()
    section_f(S, data)
    section_g(S)
    SB = stanza_blocks()
    section_h(SB)
    section_i()
    section_j(SB)

    print("\n" + "=" * 110 + "\nSUMMARY")
    for cid, st, summ in RESULTS:
        print(f"  {cid:4} {st:5} {summ[:150]}")
    n_fail = sum(st == "FAIL" for _, st, _ in RESULTS)
    print(f"\n{'AUDIT PASS' if not n_fail else f'AUDIT FAIL ({n_fail} checks)'}  "
          f"(WARN/INFO need your judgement; SKIP = input not provided)   TSVs: {OUT}")
    sys.exit(1 if n_fail else 0)
