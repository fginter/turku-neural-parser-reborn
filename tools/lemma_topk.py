"""Top-K lemma candidates from udmono's own lemma decoder (beam search), to see whether a lexicon could pick the
right one: recall@k of the gold lemma, score gaps between candidates, confidence calibration, and a simulated
"veto" rule (replace the top candidate only if it is not a known word and a known word is close behind).

The parser runs normally on dev with gold tokens and predicted tags (Model.predict unchanged); the lemma decoder
call is intercepted, and the same decoder inputs are beam-searched here. Nothing in udmono/ is modified.

Score of a candidate = summed log-probability of its characters + EOS (nats, no length normalization).
"Known word" here = the lemma (for compounds: its last part) occurs as a lemma in TRAIN. That is a stand-in for a
corpus lexicon (a corpus would know more words), so the veto numbers are a lower bound on coverage.

  python tools/lemma_topk.py --parser RUN --train T.conllu --dev D.conllu --out DIR [--k 10]
"""
import argparse
import collections
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from udmono import casing                                   # noqa: E402
from udmono.caseaug import recase                           # noqa: E402
from udmono.conllu import Sentence, Token, Word, read_conllu  # noqa: E402
from udmono.data import PAD, UNK, BOS, EOS, SEP, SEP_CHAR   # noqa: E402
from udmono.precision import autocast                       # noqa: E402
from udmono.train import load_model                         # noqa: E402

KS = (1, 2, 3, 5)
GAPS = (0.25, 0.5, 1, 2, 3, 4, 6)


@torch.no_grad()
def beam(dec, exs, cond, K, max_extra=20):
    """Per example: [(lemma, score, complete)] best first, casing restored, duplicates removed."""
    dev = dec.null_cond.device
    b = dec.tensorize(exs, dev)
    inv = [{v: k for k, v in o.items()} for o in b["oovs"]]
    V = dec.V
    with torch.autocast(device_type=dev.type, enabled=False):
        h, mask, c, state = dec._encode(b, cond)
        n = h.size(0)
        Vx = V + b["n_oov"]

        def rep(t):
            return t.repeat_interleave(K, 0)
        h, mask, c, state = rep(h), rep(mask), rep(c), rep(state)
        bb = {"copy_ok": rep(b["copy_ok"]), "ext": rep(b["ext"]), "ext_low": rep(b["ext_low"]), "n_oov": b["n_oov"]}
        ctx = torch.zeros(n * K, h.size(2), device=dev)
        y = torch.full((n * K,), BOS, dtype=torch.long, device=dev)
        scores = torch.full((n, K), float("-inf"), device=dev)
        scores[:, 0] = 0
        done = torch.zeros(n * K, dtype=torch.bool, device=dev)
        hist = torch.zeros(n * K, 0, dtype=torch.long, device=dev)
        base = (torch.arange(n, device=dev) * K).unsqueeze(1)
        for _ in range(max(len(e.src) for e in exs) + max_extra):
            P, state, ctx = dec._step(y, state, ctx, h, mask, bb, c)
            lp = torch.log(P + 1e-12)
            lp[done] = float("-inf")
            lp[done, PAD] = 0.0
            top, idx = (scores.view(-1, 1) + lp).view(n, K * Vx).topk(K, -1)
            rows = (base + idx // Vx).view(-1)
            tok = (idx % Vx).view(-1)
            state, ctx, done, hist = state[rows], ctx[rows], done[rows], hist[rows]
            hist = torch.cat([hist, tok.unsqueeze(1)], 1)
            done = done | (tok == EOS)
            scores = top
            if done.all():
                break
            y = tok.masked_fill(tok >= V, UNK)
    itos = dec.vocabs.chars.itos
    cls = b["case_logits"].argmax(-1).tolist() if dec.lower_task is not None else None
    hist, done, scores = hist.tolist(), done.tolist(), scores.tolist()
    res = []
    for k in range(n):
        seen, cands = set(), []
        for j in range(K):
            r = k * K + j
            if scores[k][j] == float("-inf"):
                continue
            s = []
            for i in hist[r]:
                if i in (EOS, PAD):
                    break
                if i == SEP:
                    s.append(SEP_CHAR)
                elif i >= V:
                    s.append(inv[k].get(i, ""))
                elif i > SEP:
                    s.append(itos[i])
            s = "".join(s)
            if cls is not None and b["lower"][k]:
                s = casing.restore(s, casing.CLASSES[cls[k]], exs[k].src)
            if s not in seen:
                seen.add(s)
                cands.append((s, scores[k][j], done[r]))
        res.append(cands)
    return res


def run(model, aligner, sents, K):
    """Parse sents (gold tokens, own word split) -> (predicted Sentences, {id(word): candidates})."""
    dec = model.dec
    cands_by_word = {}
    orig_generate, orig_predict = dec.generate, model.predict
    pending = []

    def generate(exs, cond, **kw):
        out = orig_generate(exs, cond, **kw)
        if exs and exs[0].task == model.task_lemma:
            c = []
            for i in range(0, len(exs), 256):
                c += beam(dec, exs[i:i + 256], cond, K)
            pending.append((out, c))
        return out

    def predict(items, al):
        pending.clear()
        out = orig_predict(items, al)
        if pending:
            greedy, c = pending[0]
            it = iter(zip(greedy, c))
            for s in out:
                for w in s.words:
                    if len(w.cols[1]) <= 128:  # MAX_DEC_CHARS: longer forms are not decoded
                        g, cc = next(it)
                        cands_by_word[id(w)] = (g, cc)
        return out

    dec.generate, model.predict = generate, predict
    try:
        with autocast(model.device):
            pred = model.predict_sentences(sents, aligner, keep_words=True)
    finally:
        del dec.generate, model.predict
    return pred, cands_by_word


def head(lemma):
    return lemma.split("#")[-1].lower()


def q(xs, ps=(0.1, 0.25, 0.5, 0.75, 0.9)):
    if not xs:
        return "-"
    xs = sorted(xs)
    return " ".join(f"p{int(p * 100)}={xs[min(len(xs) - 1, int(p * len(xs)))]:.2f}" for p in ps)


def analyse(name, gold_sents, pred, cbw, train_forms, lexicon, K, full, out):
    rows = []
    for gs, ps in zip(gold_sents, pred):
        gw, pw = gs.words, ps.words
        if len(gw) != len(pw):
            continue
        for g, p in zip(gw, pw):
            if id(p) not in cbw:
                continue
            greedy, cands = cbw[id(p)]
            form, gold = g.cols[1], g.cols[2]
            rows.append(dict(form=form, gold=gold, upos=p.cols[3], feats=p.cols[5], greedy=greedy, cands=cands,
                             unseen=form.lower() not in train_forms, compound="#" in gold))
    N = len(rows)
    for r in rows:
        lem = [c[0] for c in r["cands"]]
        r["rank"] = lem.index(r["gold"]) + 1 if r["gold"] in lem else 0
    pct = lambda a, b: 100 * a / max(b, 1)  # noqa: E731
    print(f"\n===== {name}: {N} words, K={K}")
    print(f"greedy {pct(sum(r['greedy'] == r['gold'] for r in rows), N):.2f}   beam top-1 "
          f"{pct(sum(r['rank'] == 1 for r in rows), N):.2f}   greedy == beam top-1 "
          f"{pct(sum(r['cands'] and r['greedy'] == r['cands'][0][0] for r in rows), N):.2f}")
    groups = (("all", rows), ("seen", [r for r in rows if not r["unseen"]]), ("unseen", [r for r in rows if r["unseen"]]),
              ("compound", [r for r in rows if r["compound"]]))
    print("recall@k   " + "".join(f"{'@' + str(k):>8}" for k in KS + (K,)) + "   (n)")
    for gname, g in groups:
        print(f"  {gname:9}" + "".join(f"{pct(sum(0 < r['rank'] <= k for r in g), len(g)):8.2f}" for k in KS + (K,))
              + f"   ({len(g)})")
    err = [r for r in rows if r["rank"] != 1]
    rk = collections.Counter(min(r["rank"], 6) if r["rank"] else 0 for r in err)
    print(f"top-1 errors {len(err)}: gold at rank " + "  ".join(
        f"{lab}:{rk[v]}" for v, lab in ((2, "2"), (3, "3"), (4, "4"), (5, "5"), (6, f"6-{K}"), (0, "absent"))))
    for r in rows:  # p(top1) and posterior of top-1 within the beam
        sc = [c[1] for c in r["cands"]]
        r["p1"] = torch.tensor(sc[0]).exp().item() if sc else 0.0
        r["gap2"] = sc[0] - sc[1] if len(sc) > 1 else 99.0
        r["gapg"] = sc[0] - sc[r["rank"] - 1] if r["rank"] > 1 else None
    if not full:
        veto(rows, lexicon, quiet=True)
        return rows
    print("score gap (nats) top-1 minus gold, errors with gold at rank 2-5: "
          + q([r["gapg"] for r in err if 1 < r["rank"] <= 5]))
    print("score gap top-1 minus 2nd, correct top-1:                       "
          + q([r["gap2"] for r in rows if r["rank"] == 1]))
    print("p(top-1) calibration:  bucket  n  accuracy  share of all errors")
    for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, .99), (.99, 1.01)):
        g = [r for r in rows if lo <= r["p1"] < hi]
        print(f"  [{lo:.2f},{min(hi, 1):.2f})  {len(g):6}  {pct(sum(r['rank'] == 1 for r in g), len(g)):6.2f}  "
              f"{pct(sum(r['rank'] != 1 for r in g), len(err)):6.2f}")
    print("gap threshold t: correct words with a rank 2-5 candidate within t (at risk) vs errors with gold at rank 2-5 "
          "within t (fixable)")
    for t in GAPS:
        risk = sum(r["rank"] == 1 and r["gap2"] <= t for r in rows)
        fix = sum(1 < r["rank"] <= 5 and r["gapg"] <= t for r in err)
        print(f"  t={t:<5} at risk {risk:6}   fixable {fix:5}")
    print("lexicon = TRAIN lemmas (compounds: last part):")
    print(f"  top-1 errors whose top-1 is NOT a known word: {sum(head(r['cands'][0][0]) not in lexicon for r in err if r['cands'])}"
          f" / {len(err)};  correct top-1 that are NOT known: {sum(head(r['gold']) not in lexicon for r in rows if r['rank'] == 1)}"
          f" / {N - len(err)}")
    print(f"  errors with gold in top-5 and gold known: {sum(1 < r['rank'] <= 5 and head(r['gold']) in lexicon for r in err)}")
    veto(rows, lexicon)
    rnd = random.Random(1)
    show = lambda r: "  ".join(f"{c[0]}:{c[1]:.2f}" for c in r["cands"][:5])  # noqa: E731
    sel = [r for r in err if 1 < r["rank"] <= 5]
    print(f"\nsample: errors with gold in top-5 (form  gold  rank | candidates:score)")
    for r in rnd.sample(sel, min(40, len(sel))):
        print(f"  {r['form']:20} {r['gold']:18} {r['rank']} | {show(r)}")
    sel = [r for r in err if r["rank"] == 0]
    print(f"\nsample: errors with gold absent from the beam")
    for r in rnd.sample(sel, min(20, len(sel))):
        print(f"  {r['form']:20} {r['gold']:18} | {show(r)}")
    print("\nporo* words:")
    for r in rows:
        if r["form"].lower().startswith("poro") or "poro" in r["gold"].lower().split("#")[-1][:4]:
            print(f"  {r['form']:20} {r['gold']:18} {r['rank']} | {show(r)}")
    with open(os.path.join(out, f"{name}.tsv"), "w") as f:
        for r in rows:
            print(r["form"], r["gold"], r["upos"], r["feats"], int(r["unseen"]), r["rank"],
                  *(f"{c[0]}:{c[1]:.3f}" for c in r["cands"]), sep="\t", file=f)  # one candidate per column
    return rows


def veto(rows, lexicon, quiet=False):
    """Simulated veto: if top-1 (last part) is unknown, take the best candidate within t nats whose last part is
    known (rank 2-5); otherwise keep top-1. Counts words fixed and broken against gold."""
    if not quiet:
        print("veto simulation (top-1 unknown -> best known candidate within t, ranks 2-5):")
    for t in GAPS:
        fixed = broken = changed = 0
        for r in rows:
            c = r["cands"]
            if not c or head(c[0][0]) in lexicon:
                continue
            alt = next((x for x in c[1:5] if head(x[0]) in lexicon and c[0][1] - x[1] <= t), None)
            if alt is None:
                continue
            changed += 1
            fixed += alt[0] == r["gold"]
            broken += c[0][0] == r["gold"]
        if not quiet or t in (1, 3):
            print(f"  t={t:<5} changed {changed:5}  fixed {fixed:5}  broken {broken:5}  net {fixed - broken:+5}"
                  f"  ({100 * (fixed - broken) / max(len(rows), 1):+.2f} points)")


def probe_sents(texts):
    out = []
    for t in texts:
        toks = t.split()
        out.append(Sentence([f"# text = {t}"], [Token(f, "_", [Word([str(i + 1), f] + ["_"] * 8)])
                                                for i, f in enumerate(toks)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--casings", default="orig,upper,lower", help="dev variants; orig gets the full analysis")
    ap.add_argument("--no-probes", dest="probes", action="store_false", help="skip the Finnish probe sentences")
    a = ap.parse_args()
    print("args:", vars(a), flush=True)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, aligner = load_model(a.parser, dev)
    train = read_conllu(a.train)
    train_forms = {w.cols[1].lower() for s in train for w in s.words}
    lexicon = {head(w.cols[2]) for s in train for w in s.words}
    gold = read_conllu(a.dev)
    summary = {}
    for name in a.casings.split(","):
        full = name == "orig"
        sents = gold if name == "orig" else [recase(s, name) for s in gold]
        pred, cbw = run(model, aligner, sents, a.k)
        rows = analyse(name, gold, pred, cbw, train_forms, lexicon, a.k, full, a.out)
        summary[name] = {f"recall@{k}": 100 * sum(0 < r["rank"] <= k for r in rows) / max(len(rows), 1)
                         for k in KS + (a.k,)}
        sys.stdout.flush()
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    if not a.probes:
        return
    print("\nprobes (form  rank-ordered candidates:score):")
    probes = ["Porot juoksivat tunturissa .", "POROT JUOKSIVAT TUNTURISSA .", "Poron omistaja tuli paikalle .",
              "Porojen omistajat kokoontuivat .", "Öitä kaikille .", "Teurasporot kuljetettiin pois ."]
    pred, cbw = run(model, aligner, probe_sents(probes), a.k)
    for s in pred:
        for w in s.words:
            if id(w) in cbw and w.cols[3] not in ("PUNCT",):
                print(f"  {w.cols[1]:16} {w.cols[3]:6} | "
                      + "  ".join(f"{c[0]}:{c[1]:.2f}" for c in cbw[id(w)][1][:5]))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
