"""Casing augmentation for parser training: the input forms of a sentence are rewritten in ALL CAPS, Title Case or
lowercase, while every annotation (lemmas, tags, trees) stays the gold one. The model then learns that the casing of
the text does not change the analysis, except where the data says it does (proper nouns, acronyms, German nouns).

Some treebanks annotate lemmas that copy the casing of the form (the lemma of a sentence-initial "Talo" is "Talo");
there, rewriting the casing of the form would contradict the annotation, so augmentation is switched off
(lemma_copies_case). Scripts without case are unchanged by the rewrite, so augmentation is a no-op for them.
"""
import copy
import random

MODES = (("upper", 0.5), ("title", 0.25), ("lower", 0.25))  # which rewrite, when a sentence is augmented
CASERS = {"upper": str.upper, "lower": str.lower, "title": lambda s: s[:1].upper() + s[1:]}


def recase(sent, mode):
    """A copy of the conllu.Sentence with every token and word form rewritten (lemmas and the rest unchanged)."""
    f = CASERS[mode]
    out = copy.deepcopy(sent)
    for t in out.tokens:
        t.form = f(t.form)
        for w in t.words:
            w.cols[1] = f(w.cols[1])
    return out


def lemma_copies_case(sents, min_cases=20, threshold=0.3):
    """(copies, rate, cases): does the treebank keep a sentence-initial capital in the lemma of a common word?
    Counted over sentence-initial non-PROPN/PUNCT words in Title Case (longer than one character) with a lemma."""
    cases = caps = 0
    for s in sents:
        ws = s.words
        if not ws:
            continue
        w = ws[0]
        form, lemma, upos = w.cols[1], w.cols[2], w.cols[3]
        if upos in ("PROPN", "PUNCT") or len(form) < 2 or lemma == "_":
            continue
        if form[0].isupper() and form[1:] == form[1:].lower():
            cases += 1
            caps += lemma[:1].isupper()
    rate = caps / cases if cases else 0.0
    return cases >= min_cases and rate >= threshold, rate, cases


class CaseAug:
    """Training-time sampler: item i, or with probability p a casing variant of it, featurized on demand (a few per
    batch at p=0.1; precomputing every variant would hold four copies of a large treebank in memory). A variant that
    leaves the forms unchanged (no case in the script) or exceeds max_subs subwords falls back to the item itself."""

    def __init__(self, sents, items, featurize, p, seed, max_subs):
        self.sents, self.items, self.featurize = sents, items, featurize
        self.p, self.max_subs, self.rng = p, max_subs, random.Random(seed)
        self.modes, self.weights = [m for m, _ in MODES], [w for _, w in MODES]

    def __call__(self, i):
        it = self.items[i]
        if self.rng.random() >= self.p:
            return it
        v = recase(self.sents[i], self.rng.choices(self.modes, self.weights)[0])
        if [t.form for t in v.tokens] == it.tok_forms:
            return it
        vi = self.featurize(v)
        return vi if len(vi.sub_ids) <= self.max_subs else it
