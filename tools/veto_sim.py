"""Simulated lexicon veto on one treebank, from the per-word top-K file of tools/lemma_topk.py (orig.tsv).

Rule: if the decoder's top-1 lemma fails the "known" check, replace it with the best-scoring candidate among ranks
2-5 that passes and is within t nats of the top-1; otherwise keep the top-1. The lexicon is the TRAIN lemmas.

Lemma-internal boundary markers are found from TRAIN alone: a non-alphanumeric character that occurs in at least
MIN_MARK lemmas and, in at least MARK_RATE of them, not in the form (Finnish TDT: '#').

Checks (the per-treebank setting a dev choice would pick from):
  whole  the full lemma (lowercased) is a train lemma
  all    every piece between markers is a known piece (pieces of train lemmas)       [only with markers]
  last   the last piece is known                                                      [only with markers]
  first  the first piece is known                                                     [only with markers]

Writes veto.json to the treebank's output dir and prints one block of lines.

  python tools/veto_sim.py --topk OUT/orig.tsv --train TRAIN.conllu --code fi_tdt
"""
import argparse
import collections
import json
import os
import re

MIN_MARK, MARK_RATE = 20, 0.8
TS = (1.0, 2.0, 3.0, 4.0)


def read_words(path):
    out = []
    for line in open(path, encoding="utf-8"):
        c = line.rstrip("\n").split("\t")
        if len(c) == 10 and c[0].isdigit():
            out.append((c[1], c[2]))
    return out


def markers(words):
    tot, nof = collections.Counter(), collections.Counter()
    for form, lemma in words:
        for ch in set(lemma):
            if not ch.isalnum() and not ch.isspace():
                tot[ch] += 1
                if ch not in form:
                    nof[ch] += 1
    return sorted(ch for ch, n in tot.items() if n >= MIN_MARK and nof[ch] / n >= MARK_RATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--code", required=True)
    a = ap.parse_args()
    train = read_words(a.train)
    res = {"code": a.code, "train_words": len(train)}
    if not train or sum(l == "_" for _, l in train) > 0.5 * len(train):
        res["skip"] = "no lemmas in train"
        print(f"{a.code}: skip (no lemmas)")
        json.dump(res, open(os.path.join(os.path.dirname(a.topk), "veto.json"), "w"), indent=1)
        return
    mk = markers(train)
    split = (lambda l: [p for p in re.split("[" + re.escape("".join(mk)) + "]", l) if p]) if mk else (lambda l: [l])
    whole = {l.lower() for _, l in train}
    pieces = {p.lower() for _, l in train for p in split(l)}
    checks = {"whole": lambda l: l.lower() in whole}
    if mk:
        checks["all"] = lambda l: bool(split(l)) and all(p.lower() in pieces for p in split(l))
        checks["last"] = lambda l: bool(split(l)) and split(l)[-1].lower() in pieces
        checks["first"] = lambda l: bool(split(l)) and split(l)[0].lower() in pieces
    rows = []
    for line in open(a.topk, encoding="utf-8"):
        r = line.rstrip("\n").split("\t")
        gold = r[1]
        c = []
        for x in r[6:]:
            if ":" in x:
                lem, sc = x.rsplit(":", 1)
                c.append((lem, float(sc)))
        if gold != "_" and c:
            rows.append((gold, c[:5]))
    N = len(rows)
    top1 = sum(c[0][0] == g for g, c in rows)
    rec5 = sum(g in [x[0] for x in c] for g, c in rows)
    res.update(markers="".join(mk), dev_words=N, top1=100 * top1 / max(N, 1), recall5=100 * rec5 / max(N, 1),
               dev_gold_known=100 * sum(g.lower() in whole for g, _ in rows) / max(N, 1), sim={})
    for name, ok in checks.items():
        trig = sum(not ok(c[0][0]) for _, c in rows)
        res["sim"][name] = {"trigger_rate": 100 * trig / max(N, 1)}
        for t in TS:
            fixed = broken = other = 0
            for g, c in rows:
                if ok(c[0][0]):
                    continue
                alt = next((x for x in c[1:5] if ok(x[0]) and c[0][1] - x[1] <= t), None)
                if alt is None:
                    continue
                if alt[0] == g:
                    fixed += 1
                elif c[0][0] == g:
                    broken += 1
                else:
                    other += 1
            res["sim"][name][str(t)] = {"fixed": fixed, "broken": broken, "other": other,
                                        "net_points": 100 * (fixed - broken) / max(N, 1)}
    json.dump(res, open(os.path.join(os.path.dirname(a.topk), "veto.json"), "w"), indent=1)
    print(f"{a.code}: dev {N} words, top-1 {res['top1']:.2f}, recall@5 {res['recall5']:.2f}, "
          f"dev gold lemma in train lemmas {res['dev_gold_known']:.1f}%, markers {res['markers'] or '-'}")
    for name, d in res["sim"].items():
        print(f"  {name:6} trigger {d['trigger_rate']:5.1f}%  " + "  ".join(
            f"t={t:g}: +{d[str(t)]['fixed']}/-{d[str(t)]['broken']} ({d[str(t)]['net_points']:+.2f})" for t in TS))


if __name__ == "__main__":
    main()
