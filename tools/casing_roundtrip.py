"""Round-trip check of the case-invariant lemma targets (udmono/casing.py) over every treebank's training data:
the distribution of gold casing classes and the share of lemmas no class reproduces (those keep their original-case
target, so the decoder must generate capitals itself). Lists treebanks above --warn % with example failures.
    python tools/casing_roundtrip.py UD_DIR [--warn 0.1]
"""
import argparse
import collections
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from udmono.casing import CLASSES, gold, lower  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ud")
    ap.add_argument("--warn", type=float, default=0.1)
    a = ap.parse_args()
    print(f"{'treebank':22} {'lemmas':>8} " + " ".join(f"{c:>6}" for c in CLASSES) + "  nonrepro%  examples")
    tot = collections.Counter()
    for path in sorted(glob.glob(os.path.join(a.ud, "UD_*", "*-ud-train.conllu"))):
        cnt, bad = collections.Counter(), collections.Counter()
        with open(path, encoding="utf-8") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                if len(c) != 10 or not c[0].isdigit() or c[2] == "_":
                    continue
                form, lemma = c[1], c[2]
                tgt, k = gold(lemma, form)
                if tgt == lemma and lower(lemma)[0] != lemma:
                    cnt["nonrepro"] += 1
                    bad[(form, lemma)] += 1
                else:
                    cnt[CLASSES[k]] += 1
        n = sum(cnt.values())
        if not n:
            continue
        tot.update(cnt)
        nr = 100 * cnt["nonrepro"] / n
        ex = " ".join(f"{f}/{l}" for (f, l), _ in bad.most_common(5)) if nr >= a.warn else ""
        code = os.path.basename(path)[:-len("-ud-train.conllu")]
        print(f"{code:22} {n:8} " + " ".join(f"{100 * cnt[c] / n:5.1f}%" for c in CLASSES) + f"  {nr:8.2f}  {ex}",
              flush=True)
    n = sum(tot.values())
    print(f"{'ALL':22} {n:8} " + " ".join(f"{100 * tot[c] / n:5.1f}%" for c in CLASSES)
          + f"  {100 * tot['nonrepro'] / n:8.2f}")


if __name__ == "__main__":
    main()
