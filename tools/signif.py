"""Significance of CoNLL 2018 metric differences between two systems on the same gold data (raw-text outputs allowed).

  python tools/signif.py pair --gold G.conllu --a A.conllu --b B.conllu [--names udmono trankit] [--boot 10000]
                              [--json out.json] [--label fi_tdt]
  python tools/signif.py wilcoxon out1.json out2.json ...      # across treebanks, per metric
  python tools/signif.py table out1.json ... [--format latex|html] [--show score|delta] [--alpha 0.05]
         # treebanks x metrics; light green = A significantly better, light red = significantly worse

pair: paired bootstrap over GOLD sentences (Koehn 2004; Berg-Kirkpatrick et al. 2012). Every gold word, token and
sentence span is credited to the gold sentence it starts in; every system item to the gold sentence its first
character falls in, so system outputs need not share the gold sentence segmentation. Each resample draws gold
sentences with replacement and recomputes F1 = 2*correct / (gold + system) for both systems on the SAME draw.
Reported per metric: F1 of A and B, delta, 95% percentile interval of the delta, two-sided p = 2*min(P(d*<=0),
P(d*>=0)) (resolution 1/boot).

The per-sentence counting below mirrors evaluate() in udmono/conll18_ud_eval.py (whose metric code is nested and not
importable). On every call the summed counts are checked against the official evaluate() and the tool stops on any
mismatch, so the scores are the official ones by construction.

wilcoxon: Wilcoxon signed-rank test of A vs B over treebanks (paired by treebank), per metric: exact two-sided p for
n <= 25 without ties in |d|, normal approximation otherwise; zero differences dropped (Wilcoxon's convention).
"""
import argparse
import bisect
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from udmono import conll18_ud_eval as ude  # noqa: E402
from udmono.conll18_ud_eval import DEPREL, FEATS, FORM, LEMMA, UPOS, XPOS  # noqa: E402

METRICS = ["Tokens", "Sentences", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS",
           "MLAS", "BLEX"]


# ---- word alignment: verbatim logic of conll18_ud_eval.evaluate() ---------------------------------------------------
def _beyond_end(words, i, end):
    if i >= len(words):
        return True
    if words[i].is_multiword:
        return words[i].span.start >= end
    return words[i].span.end > end


def _extend_end(word, end):
    if word.is_multiword and word.span.end > end:
        return word.span.end
    return end


def _find_multiword_span(gw, sw, gi, si):
    if gw[gi].is_multiword:
        end = gw[gi].span.end
        if not sw[si].is_multiword and sw[si].span.start < gw[gi].span.start:
            si += 1
    else:
        end = sw[si].span.end
        if not gw[gi].is_multiword and gw[gi].span.start < sw[si].span.start:
            gi += 1
    gs, ss = gi, si
    while not _beyond_end(gw, gi, end) or not _beyond_end(sw, si, end):
        if gi < len(gw) and (si >= len(sw) or gw[gi].span.start <= sw[si].span.start):
            end = _extend_end(gw[gi], end)
            gi += 1
        else:
            end = _extend_end(sw[si], end)
            si += 1
    return gs, ss, gi, si


def _lcs(gw, sw, gi, si, gs, ss):
    lcs = [[0] * (si - ss) for _ in range(gi - gs)]
    for g in reversed(range(gi - gs)):
        for s in reversed(range(si - ss)):
            if gw[gs + g].columns[FORM].lower() == sw[ss + s].columns[FORM].lower():
                lcs[g][s] = 1 + (lcs[g + 1][s + 1] if g + 1 < gi - gs and s + 1 < si - ss else 0)
            lcs[g][s] = max(lcs[g][s], lcs[g + 1][s] if g + 1 < gi - gs else 0)
            lcs[g][s] = max(lcs[g][s], lcs[g][s + 1] if s + 1 < si - ss else 0)
    return lcs


def align_words(gw, sw):
    """List of (gold word, system word) pairs, as conll18_ud_eval's align_words()."""
    pairs = []
    gi, si = 0, 0
    while gi < len(gw) and si < len(sw):
        if gw[gi].is_multiword or sw[si].is_multiword:
            gs, ss, gi, si = _find_multiword_span(gw, sw, gi, si)
            if si > ss and gi > gs:
                lcs = _lcs(gw, sw, gi, si, gs, ss)
                s, g = 0, 0
                while g < gi - gs and s < si - ss:
                    if gw[gs + g].columns[FORM].lower() == sw[ss + s].columns[FORM].lower():
                        pairs.append((gw[gs + g], sw[ss + s]))
                        g += 1
                        s += 1
                    elif lcs[g][s] == (lcs[g + 1][s] if g + 1 < gi - gs else 0):
                        g += 1
                    else:
                        s += 1
        else:
            if (gw[gi].span.start, gw[gi].span.end) == (sw[si].span.start, sw[si].span.end):
                pairs.append((gw[gi], sw[si]))
                gi += 1
                si += 1
            elif gw[gi].span.start <= sw[si].span.start:
                gi += 1
            else:
                si += 1
    return pairs


# ---- metric keys and filters: as in conll18_ud_eval.evaluate() -----------------------------------------------------
def _lem(w, ga):
    return w.columns[LEMMA] if ga(w).columns[LEMMA] != "_" else "_"


KEYS = {
    "UPOS": (lambda w, _: w.columns[UPOS], None),
    "XPOS": (lambda w, _: w.columns[XPOS], None),
    "UFeats": (lambda w, _: w.columns[FEATS], None),
    "AllTags": (lambda w, _: (w.columns[UPOS], w.columns[XPOS], w.columns[FEATS]), None),
    "Lemmas": (_lem, None),
    "UAS": (lambda w, ga: ga(w.parent), None),
    "LAS": (lambda w, ga: (ga(w.parent), w.columns[DEPREL]), None),
    "CLAS": (lambda w, ga: (ga(w.parent), w.columns[DEPREL]), lambda w: w.is_content_deprel),
    "MLAS": (lambda w, ga: (ga(w.parent), w.columns[DEPREL], w.columns[UPOS], w.columns[FEATS],
                            [(ga(c), c.columns[DEPREL], c.columns[UPOS], c.columns[FEATS])
                             for c in w.functional_children]), lambda w: w.is_content_deprel),
    "BLEX": (lambda w, ga: (ga(w.parent), w.columns[DEPREL], _lem(w, ga)), lambda w: w.is_content_deprel),
}


def counts(gold_ud, sys_ud):
    """Per gold sentence and metric: array (n_sent, n_metric, 3) of (gold, system, correct) counts."""
    if gold_ud.characters != sys_ud.characters:
        raise ude.UDError("gold and system text differ")
    starts = [s.start for s in gold_ud.sentences]
    n = len(starts)
    sent_of = lambda pos: max(0, bisect.bisect_right(starts, pos) - 1)
    C = np.zeros((n, len(METRICS), 3), dtype=np.int64)
    mi = {m: i for i, m in enumerate(METRICS)}

    def spans(name, gold_spans, sys_spans):
        k = mi[name]
        for sp in gold_spans:
            C[sent_of(sp.start), k, 0] += 1
        for sp in sys_spans:
            C[sent_of(sp.start), k, 1] += 1
        gi = si = 0  # spans_score()
        while gi < len(gold_spans) and si < len(sys_spans):
            if sys_spans[si].start < gold_spans[gi].start:
                si += 1
            elif gold_spans[gi].start < sys_spans[si].start:
                gi += 1
            else:
                if gold_spans[gi].end == sys_spans[si].end:
                    C[sent_of(gold_spans[gi].start), k, 2] += 1
                si += 1
                gi += 1

    spans("Tokens", gold_ud.tokens, sys_ud.tokens)
    spans("Sentences", gold_ud.sentences, sys_ud.sentences)
    pairs = align_words(gold_ud.words, sys_ud.words)
    sys2gold = {s: g for g, s in pairs}
    ga_gold = lambda w: w
    ga_sys = lambda w: sys2gold.get(w, "NotAligned") if w is not None else None
    gsent = {id(w): sent_of(w.span.start) for w in gold_ud.words}
    ssent = [sent_of(w.span.start) for w in sys_ud.words]
    for name in ["Words"] + list(KEYS):
        k = mi[name]
        key, flt = KEYS.get(name, (None, None))
        for w in gold_ud.words:
            if flt is None or flt(w):
                C[gsent[id(w)], k, 0] += 1
        for w, s in zip(sys_ud.words, ssent):
            if flt is None or flt(w):
                C[s, k, 1] += 1
        for g, s in pairs:
            if flt is not None and not flt(g):
                continue
            if key is None or key(g, ga_gold) == key(s, ga_sys):
                C[gsent[id(g)], k, 2] += 1
    # self-check against the official scorer
    off = ude.evaluate(gold_ud, sys_ud)
    tot = C.sum(0)
    for name, k in mi.items():
        o = off[name]
        if (o.gold_total, o.system_total, o.correct) != tuple(int(x) for x in tot[k]):
            raise AssertionError(f"{name}: per-sentence counts {tuple(tot[k])} != official "
                                 f"{(o.gold_total, o.system_total, o.correct)}")
    return C


def f1(t):
    """t[..., 3] -> F1 in percent"""
    d = t[..., 0] + t[..., 1]
    return np.where(d > 0, 200.0 * t[..., 2] / np.maximum(d, 1), 0.0)


def paired_bootstrap(CA, CB, boot=10000, seed=1, chunk=250):
    n = CA.shape[0]
    rng = np.random.default_rng(seed)
    dA = CA.reshape(n, -1).astype(np.float64)
    dB = CB.reshape(n, -1).astype(np.float64)
    deltas = []
    for b0 in range(0, boot, chunk):
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=min(chunk, boot - b0)).astype(np.float64)  # (b, n)
        a = (w @ dA).reshape(-1, len(METRICS), 3)
        b = (w @ dB).reshape(-1, len(METRICS), 3)
        deltas.append(f1(a) - f1(b))
    return np.concatenate(deltas)  # (boot, n_metric)


def wilcoxon(d):
    """Two-sided Wilcoxon signed-rank p for paired differences d (zeros dropped). Returns (n, W+, p)."""
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return 0, 0.0, 1.0
    a = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    ties = False
    while i < n:
        j = i
        while j + 1 < n and abs(d[a[j + 1]]) == abs(d[a[i]]):
            j += 1
        ties |= j > i
        for k in range(i, j + 1):
            ranks[a[k]] = (i + j) / 2 + 1
        i = j + 1
    wplus = sum(r for r, x in zip(ranks, d) if x > 0)
    total = n * (n + 1) / 2
    if n <= 25 and not ties:  # exact: distribution of W+ by DP over rank subsets
        dist = [1] + [0] * int(total)
        for r in range(1, n + 1):
            for s in range(int(total), r - 1, -1):
                dist[s] += dist[s - r]
        lo = min(wplus, total - wplus)
        p = 2 * sum(dist[: int(lo) + 1]) / 2 ** n
        return n, wplus, min(1.0, p)
    mu, sd = total / 2, math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (abs(wplus - mu) - 0.5) / sd
    return n, wplus, min(1.0, math.erfc(z / math.sqrt(2)))


TABLE_METRICS = ["Tokens", "Sentences", "Words", "UPOS", "UFeats", "Lemmas", "UAS", "LAS", "MLAS", "BLEX"]
GREEN, RED = "#d9f2d9", "#f8d7d7"  # light green / light red


def table(rs, metrics, fmt="latex", show="score", alpha=0.05):
    """Treebank x metric table of system A; cell colour = significance of A vs B (paired bootstrap p < alpha)."""
    na, nb = rs[0]["names"]
    cell = lambda r, m: r["metrics"][m]["delta" if show == "delta" else "a"]
    colour = lambda r, m: (None if r["metrics"][m]["p"] >= alpha else
                           "g" if r["metrics"][m]["delta"] > 0 else "r")
    fmtv = (lambda v: f"{v:+.2f}") if show == "delta" else (lambda v: f"{v:.2f}")
    if fmt == "latex":
        out = ["% \\usepackage[table]{xcolor}; \\definecolor{sigbetter}{HTML}{D9F2D9} \\definecolor{sigworse}{HTML}{F8D7D7}",
               f"% {na} vs {nb}: green = {na} significantly better, red = significantly worse (paired bootstrap, "
               f"p < {alpha})",
               "\\begin{tabular}{l" + "r" * len(metrics) + "}", "\\toprule",
               "Treebank & " + " & ".join(metrics) + " \\\\", "\\midrule"]
        for r in rs:
            cells = []
            for m in metrics:
                c = colour(r, m)
                pre = {"g": "\\cellcolor{sigbetter}", "r": "\\cellcolor{sigworse}"}.get(c, "")
                cells.append(pre + fmtv(cell(r, m)))
            out.append(r["label"].replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(out)
    rows = ["<table style='border-collapse:collapse;font-family:sans-serif;font-size:13px'>",
            f"<caption style='text-align:left;padding:4px'>{na} vs {nb}: "
            f"<span style='background:{GREEN}'>&nbsp;significantly better&nbsp;</span> "
            f"<span style='background:{RED}'>&nbsp;significantly worse&nbsp;</span> (paired bootstrap, p &lt; {alpha})"
            f"</caption>",
            "<tr><th style='text-align:left;padding:3px 8px'>Treebank</th>"
            + "".join(f"<th style='padding:3px 8px'>{m}</th>" for m in metrics) + "</tr>"]
    for r in rs:
        tds = []
        for m in metrics:
            bg = {"g": GREEN, "r": RED}.get(colour(r, m), "white")
            tip = f"{na} {r['metrics'][m]['a']:.2f} / {nb} {r['metrics'][m]['b']:.2f}, p={r['metrics'][m]['p']:.4f}"
            tds.append(f"<td style='background:{bg};text-align:right;padding:3px 8px' title='{tip}'>"
                       f"{fmtv(cell(r, m))}</td>")
        rows.append(f"<tr><td style='padding:3px 8px'>{r['label']}</td>" + "".join(tds) + "</tr>")
    return "\n".join(rows + ["</table>"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pair")
    p.add_argument("--gold", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--names", nargs=2, default=["A", "B"])
    p.add_argument("--label", default="")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--json")
    w = sub.add_parser("wilcoxon")
    w.add_argument("files", nargs="+")
    t = sub.add_parser("table")
    t.add_argument("files", nargs="+")
    t.add_argument("--format", choices=("latex", "html"), default="latex")
    t.add_argument("--show", choices=("score", "delta"), default="score")
    t.add_argument("--alpha", type=float, default=0.05)
    t.add_argument("--metrics", nargs="+", default=TABLE_METRICS)
    a = ap.parse_args()

    if a.cmd == "pair":
        gold = ude.load_conllu_file(a.gold)
        CA = counts(gold, ude.load_conllu_file(a.a))
        CB = counts(gold, ude.load_conllu_file(a.b))
        fa, fb = f1(CA.sum(0)), f1(CB.sum(0))
        D = paired_bootstrap(CA, CB, a.boot, a.seed)
        na, nb = a.names
        print(f"{a.label} gold sentences={CA.shape[0]} boot={a.boot}")
        print(f"{'metric':10s} {na:>8s} {nb:>8s} {'delta':>7s} {'95% CI':>17s} {'p':>8s}")
        res = {"label": a.label, "names": a.names, "n_sent": int(CA.shape[0]), "boot": a.boot, "metrics": {}}
        for k, m in enumerate(METRICS):
            d = fa[k] - fb[k]
            lo, hi = np.percentile(D[:, k], [2.5, 97.5])
            pv = min(1.0, 2 * min((D[:, k] <= 0).mean(), (D[:, k] >= 0).mean()))
            pv = max(pv, 1.0 / a.boot) if d != 0 else 1.0
            sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
            print(f"{m:10s} {fa[k]:8.2f} {fb[k]:8.2f} {d:+7.2f} [{lo:+6.2f}, {hi:+6.2f}] {pv:8.4f} {sig}")
            res["metrics"][m] = {"a": float(fa[k]), "b": float(fb[k]), "delta": float(d), "ci": [float(lo), float(hi)],
                                 "p": float(pv)}
        if a.json:
            with open(a.json, "w") as f:
                json.dump(res, f, indent=1)
    elif a.cmd == "table":
        print(table([json.load(open(f)) for f in a.files], a.metrics, a.format, a.show, a.alpha))
    else:
        rs = [json.load(open(f)) for f in a.files]
        na, nb = rs[0]["names"]
        print(f"Wilcoxon signed-rank over {len(rs)} treebanks: {na} vs {nb}")
        print(f"{'metric':10s} {'n':>3s} {'wins':>4s} {'ties':>4s} {'loss':>4s} {'mean d':>7s} {'W+':>7s} {'p':>9s}  "
              f"{'sig. wins':>9s} {'sig. losses':>11s}")
        for m in METRICS:
            d = [r["metrics"][m]["delta"] for r in rs]
            n, wp, pv = wilcoxon([round(x, 2) for x in d])
            wins = sum(x > 0.005 for x in d)
            loss = sum(x < -0.005 for x in d)
            sw = sum(r["metrics"][m]["delta"] > 0 and r["metrics"][m]["p"] < 0.05 for r in rs)
            sl = sum(r["metrics"][m]["delta"] < 0 and r["metrics"][m]["p"] < 0.05 for r in rs)
            print(f"{m:10s} {n:3d} {wins:4d} {len(d) - wins - loss:4d} {loss:4d} {np.mean(d):+7.2f} {wp:7.1f} {pv:9.2e}  "
                  f"{sw:9d} {sl:11d}")


if __name__ == "__main__":
    main()
