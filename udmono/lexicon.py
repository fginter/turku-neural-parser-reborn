"""Lemma lexicon veto: when the greedy lemma is not a known word, prefer a close known alternative from the beam.

Rule (decided on dev per treebank, inference only; the model is unchanged):
  1. decode greedily, as always;
  2. a word whose greedy lemma fails the "known" check is re-decoded with a beam of K;
  3. the best-scoring beam candidate that passes the check and is within T nats (summed log-probability) of the
     beam's best is taken; if there is none, the greedy lemma stays.
"Known" = in the training lemmas (lowercased; the lemma "_" never counts). Treebanks whose lemmas join several
pieces with a boundary marker (Finnish TDT hoito#työ) check every piece instead: each must be a piece of some
training lemma. The markers are curated per treebank (MARKERS below, each checked against examples from train);
automatic detection picked up vowel marks, placeholders and the "_" lemma.

The veto is on for a treebank only if it helps on dev (fit()): fixed minus broken lemmas >= MIN_NET words and
>= MIN_GAIN points. Then lemma_lexicon.json is written next to the model; without that file nothing changes.
"""
import json
import os
import re

FILE = "lemma_lexicon.json"
K, T = 5, 3.0
MIN_NET, MIN_GAIN = 3, 0.05

# treebank code -> lemma-internal boundary markers (curated; examples from train)
MARKERS = {
    "fi_tdt": "#",             # compound: hoito#työ
    "et_edt": "_=+",           # compound / derivation / case-marked modifier: müügi_salong, liitu=nud, ema+de_päev
    "et_ewt": "_=",            # compound / derivation
    "nl_alpino": "_",          # compound / separable particle: verkeer_ongeval, mee_delen
    "nl_lassysmall": "_",
    "ko_gsd": "+", "ko_kaist": "+", "ko_ksl": "+",  # morpheme: 단체+는
    "hu_szeged": "+",          # verbal prefix: meg+fogad
    "sv_lines": "+",           # particle verb: ställa+in
    "la_ittb": "+",            # fused compound: in+quantum
    "qaf_arabizi": "_",        # word joiner in multi-word lemmas: le_coeur
    "da_ddt": "_",             # blandt_andet
}


class Lexicon:
    """Known-lemma check + choice among beam candidates. lemmas: training lemmas; markers: boundary characters ("" =
    whole-lemma check)."""

    def __init__(self, lemmas, markers="", k=K, t=T):
        self.markers, self.k, self.t = markers, k, t
        self.lemmas = sorted({l.lower() for l in lemmas if l and l != "_"})
        if markers:
            rx = re.compile("[" + re.escape(markers) + "]")
            self._split = lambda l: [p for p in rx.split(l.lower()) if p]
            self._known = {p for l in self.lemmas for p in self._split(l)}
        else:
            self._known = set(self.lemmas)

    def known(self, lemma):
        if self.markers:
            ps = self._split(lemma)
            return bool(ps) and all(p in self._known for p in ps)
        return lemma.lower() in self._known

    def choose(self, cands):
        """cands: [(lemma, score)] best first (the beam). The best known one within t of the best, or None."""
        if not cands:
            return None
        top = cands[0][1]
        return next((l for l, s in cands[:self.k] if top - s <= self.t and self.known(l)), None)

    def to_json(self):
        return {"markers": self.markers, "k": self.k, "t": self.t, "lemmas": self.lemmas}

    @classmethod
    def from_json(cls, d):
        return cls(d["lemmas"], d.get("markers", ""), d.get("k", K), d.get("t", T))


def load(path):
    """The Lexicon of a run directory or pack, or None (veto off)."""
    f = os.path.join(path, FILE)
    if not os.path.exists(f):
        return None
    with open(f, encoding="utf-8") as fh:
        return Lexicon.from_json(json.load(fh))


def code_of(train_path):
    """Treebank code from a UD train file name (fi_tdt-ud-train.conllu -> fi_tdt)."""
    return os.path.basename(train_path).split("-ud-")[0]


def fit(model, aligner, train_path, dev_path, out, log=print):
    """Decide the veto on dev for a trained model and write out/lemma_lexicon.json if it helps (else make sure there is
    none). Dev is parsed on its gold tokens and words; returns the summary dict."""
    from .conllu import read_conllu
    from .precision import autocast
    code = code_of(train_path)
    train = read_conllu(train_path)
    lemmas = [w.cols[2] for s in train for w in s.words]
    res = {"code": code, "markers": MARKERS.get(code, "")}
    if sum(l == "_" for l in lemmas) > 0.5 * max(len(lemmas), 1):
        res["on"], res["why"] = False, "no lemmas in train"
        log(f"lexicon {code}: off ({res['why']})")
        return res
    lex = Lexicon(lemmas, res["markers"])
    dev = read_conllu(dev_path)
    gold = [w.cols[2] for s in dev for w in s.words]
    preds = {}
    with autocast(model.device):
        for name, lx in (("greedy", None), ("veto", lex)):
            model.lexicon = lx
            preds[name] = [w.cols[2] for s in model.predict_sentences(dev, aligner, keep_words=True) for w in s.words]
    model.lexicon = None
    assert len(preds["greedy"]) == len(preds["veto"]) == len(gold)
    fixed = broken = other = changed = 0
    n = sum(g != "_" for g in gold)
    for g, a, b in zip(gold, preds["greedy"], preds["veto"]):
        if g == "_" or a == b:
            continue
        changed += 1
        if b == g:
            fixed += 1
        elif a == g:
            broken += 1
        else:
            other += 1
    gain = 100 * (fixed - broken) / max(n, 1)
    on = fixed - broken >= MIN_NET and gain >= MIN_GAIN
    res.update(on=on, dev_words=n, changed=changed, fixed=fixed, broken=broken, other=other, gain=gain,
               greedy_acc=100 * sum(a == g for g, a in zip(gold, preds["greedy"]) if g != "_") / max(n, 1))
    log(f"lexicon {code}: {'ON' if on else 'off'} markers={res['markers'] or '-'} dev changed {changed} fixed {fixed} "
        f"broken {broken} other {other} gain {gain:+.2f} (greedy lemma acc {res['greedy_acc']:.2f})")
    f = os.path.join(out, FILE)
    if on:
        with open(f, "w", encoding="utf-8") as fh:
            json.dump(lex.to_json(), fh, ensure_ascii=False)
    elif os.path.exists(f):  # an earlier fit's file would switch the veto on
        os.remove(f)
    return res


def main(argv=None):
    """Fit the veto for an existing run directory (no retraining):
    python -m udmono.lexicon --parser RUN --train TRAIN.conllu --dev DEV.conllu [--out DIR] [--json RES.json]"""
    import argparse
    import torch
    from .train import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", help="where lemma_lexicon.json goes (default: the run directory)")
    ap.add_argument("--json", help="also write the dev summary here")
    a = ap.parse_args(argv)
    out = a.out or a.parser
    os.makedirs(out, exist_ok=True)
    model, aligner = load_model(a.parser, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    model.lexicon = None  # fit compares against plain greedy, whatever the run directory has
    res = fit(model, aligner, a.train, a.dev, out)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
