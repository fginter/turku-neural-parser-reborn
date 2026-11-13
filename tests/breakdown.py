"""Parser error breakdown of a gold-tokenized prediction file against gold.
python tests/breakdown.py gold.conllu pred.conllu [--encoder NAME]
With --encoder, also splits scores by whether a word's token shares a subword with a neighbouring token
(running-text tokenization, as the current Aligner does), and by MWT membership."""
import argparse
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")
from udmono.conllu import read_conllu

ap = argparse.ArgumentParser()
ap.add_argument("gold")
ap.add_argument("pred")
ap.add_argument("--encoder")
a = ap.parse_args()

gold, pred = read_conllu(a.gold), read_conllu(a.pred)
assert len(gold) == len(pred), (len(gold), len(pred))

shared = None
if a.encoder:
    from transformers import AutoTokenizer
    from udmono.data import Aligner
    al = Aligner(AutoTokenizer.from_pretrained(a.encoder))
    shared = []
    for s in gold:
        _, subs = al(*s.text_and_spans())
        owner = Counter(si for ss in subs for si in ss)
        shared.append([any(owner[si] > 1 for si in ss) for ss in subs])


def base(rel):
    return rel.split(":")[0]


def nonproj(heads):
    """Set of dependents whose gold arc is non-projective (heads are 1-based, 0 = root)."""
    out = set()
    for d, h in enumerate(heads, 1):
        if h <= 0:
            continue
        lo, hi = sorted((d, h))
        for k in range(lo + 1, hi):
            a_ = k
            while a_ not in (0, h) and a_ > 0:
                a_ = heads[a_ - 1]
            if a_ != h:
                out.add(d)
                break
    return out


# stats[group][key] = [n, head ok, head+label ok, label ok]
stats = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
conf = Counter()
skipped = 0
for si, (gs, ps) in enumerate(zip(gold, pred)):
    gw, pw = gs.words, ps.words
    if [w.form for w in gw] != [w.form for w in pw]:  # predicted MWT split differs: words do not align
        skipped += 1
        continue
    n = len(gw)
    gheads = [w.head for w in gw]
    np_ = nonproj(gheads)
    tok_of = [ti for ti, t in enumerate(gs.tokens) for _ in t.words]
    in_mwt = [gs.tokens[ti].is_mwt for ti in tok_of]
    for i, (g, p) in enumerate(zip(gw, pw)):
        hk, lk = g.head == p.head, g.deprel == p.deprel
        rec = (1, hk, hk and lk, lk)
        dist = "root" if g.head == 0 else abs(g.head - (i + 1))
        keys = {
            "all": "all",
            "deprel": g.deprel,
            "dist": dist if dist == "root" else ("1" if dist == 1 else "2" if dist == 2 else "3-4" if dist <= 4
                                                 else "5-7" if dist <= 7 else "8-15" if dist <= 15 else "16+"),
            "sentlen": "1-10" if n <= 10 else "11-20" if n <= 20 else "21-30" if n <= 30 else "31-50" if n <= 50 else "51+",
            "upos": g.upos,
            "upos_pred": "UPOS ok" if g.upos == p.upos else "UPOS wrong",
            "feats_pred": "UFeats ok" if g.feats == p.feats else "UFeats wrong",
            "punct": "punct" if g.upos == "PUNCT" else "non-punct",
            "nonproj": "non-projective arc" if (i + 1) in np_ else "projective arc",
            "mwt": "part of MWT" if in_mwt[i] else "plain word",
        }
        if shared is not None:
            keys["shared"] = "token shares subword" if shared[si][tok_of[i]] else "own subwords"
        for grp, k in keys.items():
            st = stats[grp][k]
            for j in range(4):
                st[j] += rec[j]
        if hk and not lk:
            conf[(g.deprel, p.deprel)] += 1


def show(grp, title, order=None, top=None, min_n=0):
    rows = stats[grp]
    keys = order or sorted(rows, key=lambda k: -rows[k][0])
    tot = sum(r[0] for r in rows.values())
    lost = sum(r[0] - r[2] for r in rows.values())
    print(f"\n== {title}")
    print(f"{'':28s} {'n':>6s} {'%words':>7s} {'UAS':>6s} {'LAS':>6s} {'LabAcc':>6s} {'%of LAS err':>11s}")
    for k in keys[:top] if top else keys:
        if k not in rows or rows[k][0] < min_n:
            continue
        n_, h, hl, l = rows[k]
        print(f"{str(k):28s} {n_:6d} {100 * n_ / tot:7.2f} {100 * h / n_:6.2f} {100 * hl / n_:6.2f} {100 * l / n_:6.2f} "
              f"{100 * (n_ - hl) / max(lost, 1):11.2f}")


print(f"sentences={len(gold)} skipped (word mismatch)={skipped}")
show("all", "overall")
show("deprel", "by gold deprel (top 30 by count)", top=30)
show("dist", "by gold arc length", order=["root", "1", "2", "3-4", "5-7", "8-15", "16+"])
show("sentlen", "by sentence length (words)", order=["1-10", "11-20", "21-30", "31-50", "51+"])
show("upos", "by gold UPOS of dependent")
show("upos_pred", "by UPOS correctness")
show("feats_pred", "by UFeats correctness")
show("punct", "punctuation")
show("nonproj", "projectivity")
show("mwt", "MWT membership")
if shared is not None:
    show("shared", f"subword sharing ({a.encoder}, running-text tokenization)")
print("\n== label confusions with correct head (gold -> pred), top 20")
for (g, p), c in conf.most_common(20):
    print(f"{c:5d}  {g:15s} -> {p}")
