"""Lemma errors of a parser on dev with gold tokens, in the original casing and recased (udmono/caseaug.py).

Prints per casing: lemma accuracy, the errors by kind, by gold UPOS and the most frequent ones, plus a random
sample with context; writes every error to OUT/<casing>.errors.tsv. Kinds (the first that applies):
  case     prediction equals the gold lemma up to casing
  compound gold lemma has a compound boundary '#' (fi, ...) and the prediction differs only there
  upos     the predicted UPOS is wrong too
  unseen   the gold lemma never occurs in train
  seen     the gold lemma occurs in train (the form->lemma pair itself is counted separately: "pair in train")
    python tools/lemma_errors.py --parser RUN --train T.conllu --dev D.conllu --out DIR [--casings orig,upper,title]
"""
import argparse
import collections
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from udmono.api import Pipeline  # noqa: E402
from udmono.caseaug import recase  # noqa: E402
from udmono.conllu import read_conllu  # noqa: E402

FORM, LEMMA, UPOS = 1, 2, 3


def kind(form, gold, pred, gupos, pupos, lemmas):
    if pred.lower() == gold.lower():
        return "case"
    if "#" in gold + pred and pred.replace("#", "").lower() == gold.replace("#", "").lower():
        return "compound"
    if pupos != gupos:
        return "upos"
    return "seen" if gold in lemmas else "unseen"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--casings", default="orig,upper,title")
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    train = read_conllu(a.train)
    lemmas = {w.cols[LEMMA] for s in train for w in s.words}
    pairs = {(w.cols[FORM].lower(), w.cols[LEMMA]) for s in train for w in s.words}
    gold = read_conllu(a.dev)
    nlp = Pipeline(parser=a.parser)
    rng = random.Random(1)
    for casing in a.casings.split(","):
        src = gold if casing == "orig" else [recase(s, casing) for s in gold]
        doc = nlp.parse_conllu(src, keep=("words",))
        errs, n = [], 0
        for si, (gs, ss, ps) in enumerate(zip(gold, src, doc)):
            forms = [w.cols[FORM] for w in ss.words]
            for i, (gw, pw) in enumerate(zip(gs.words, ps.words)):
                n += 1
                g, p = gw.cols[LEMMA], pw.cols[LEMMA]
                if g == p:
                    continue
                f = forms[i]
                ctx = " ".join(forms[max(0, i - 4):i] + [f"[{f}]"] + forms[i + 1:i + 5])
                errs.append({"si": si, "form": f, "gold": g, "pred": p, "gupos": gw.cols[UPOS], "pupos": pw.cols[UPOS],
                             "kind": kind(f, g, p, gw.cols[UPOS], pw.cols[UPOS], lemmas),
                             "pair": (f.lower(), g) in pairs, "ctx": ctx})
        print(f"\n===== {casing}: lemma accuracy {100 * (1 - len(errs) / n):.2f}% ({len(errs)} errors / {n} words)")
        kinds = collections.Counter(e["kind"] for e in errs)
        print("by kind:  " + "  ".join(f"{k} {v} ({100 * v / len(errs):.0f}%)" for k, v in kinds.most_common()))
        np_ = sum(e["pair"] for e in errs)
        print(f"form->gold lemma pair seen in train (form lowercased): {np_} ({100 * np_ / max(len(errs), 1):.0f}%)")
        print("by gold UPOS: " + "  ".join(f"{k} {v}" for k, v in
                                            collections.Counter(e["gupos"] for e in errs).most_common(12)))
        print(f"most frequent errors (count  form -> gold | predicted  kind):")
        top = collections.Counter((e["form"], e["gold"], e["pred"], e["kind"]) for e in errs)
        for (f, g, p, k), c in top.most_common(a.top):
            print(f"  {c:3}  {f:20} -> {g:20} | {p:20} {k}")
        print(f"random sample of {min(a.sample, len(errs))} (form -> gold | predicted  kind  gold/pred UPOS  context):")
        for e in sorted(rng.sample(errs, min(a.sample, len(errs))), key=lambda e: e["kind"]):
            print(f"  {e['form']:18} -> {e['gold']:18} | {e['pred']:18} {e['kind']:8} {e['gupos']}/{e['pupos']:5}  "
                  f"{e['ctx']}")
        with open(os.path.join(a.out, f"{casing}.errors.tsv"), "w", encoding="utf-8") as fo:
            print("sent\tform\tgold\tpred\tkind\tgold_upos\tpred_upos\tpair_in_train\tcontext", file=fo)
            for e in errs:
                print("\t".join(str(e[k]) for k in ("si", "form", "gold", "pred", "kind", "gupos", "pupos", "pair",
                                                    "ctx")), file=fo)


if __name__ == "__main__":
    main()
