"""Diagnostic: can plain XLM-R's MLM head pick the right lemma among the lemma decoder's close candidates?

Input: the per-word top-K file of tools/lemma_topk.py (orig.tsv, dev word order) and the dev CoNLL-U (for context).
Words studied: those with a rank 2-5 candidate within --window nats of the top-1 (the only words a rerank could
change). Each candidate (compound marks '#' removed, first letter capitalized if the form's is) is scored with
xlm-roberta-large + its MLM head, no adapters:
  A_sum / A_mean  context-free: "<s> cand </s>", pseudo-log-likelihood (each subword masked in turn); sum / mean
  B_ind           in context: the word replaced by L masks (L = candidate's subword count), sum of log p of its
                  subwords (one pass per candidate; independence approximation)
  B_pll / B_mean  in context: candidate inserted, each subword masked in turn (L passes); sum / mean per subword
Reported: pairwise (does the MLM prefer gold over a wrong top-1; does it keep a correct top-1 over its closest
rival), the rerank table (argmax of decoder score + lam * MLM score within the window: fixed / broken / wrong->wrong),
and named examples with all scores.

  python tools/mlm_diag.py --topk runs/lemma_topk/fi_tdt/orig.tsv --dev DEV.conllu [--window 3]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from udmono.conllu import read_conllu  # noqa: E402

VARIANTS = ("A_sum", "A_mean", "B_ind", "B_pll", "B_mean")
LAMS = (0.25, 0.5, 1.0, 2.0, None)  # None = MLM score alone
EXAMPLES = ("porot", "Poron", "eloporot", "ajoporot", "teurasporot", "urosporoista", "jousipyssy", "puvuissa",
            "Johnun", "kaksikielisen", "Savukosken", "kiintiöitä", "eläinlääkintäalaa", "iäkkäänä", "Ehk", "suli",
            "täälläpäin", "dancea", "synkempi", "Pain", "yhdessäoloa", "artikkelilaskuri", "nukkumaanmenoa",
            "saapuneita", "kauneimman", "Viljamaalla")


def surface(lemma, form):
    s = lemma.replace("#", "")
    if form[:1].isupper() and s[:1].islower():
        s = s[:1].upper() + s[1:]
    return s


class Scorer:
    def __init__(self, name, dev, bs=128):
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.m = AutoModelForMaskedLM.from_pretrained(name).to(dev).eval()
        self.dev, self.bs = dev, bs
        self.mask, self.bos, self.eos, self.pad = (self.tok.mask_token_id, self.tok.bos_token_id,
                                                  self.tok.eos_token_id, self.tok.pad_token_id)
        self.cache = {}

    def ids(self, text):
        if text not in self.cache:
            self.cache[text] = self.tok(text, add_special_tokens=False)["input_ids"] if text else []
        return self.cache[text]

    @torch.no_grad()
    def run(self, items):
        """items: (ids, positions, targets) -> sum of log p(target) at the masked positions, per item."""
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
        res = [0.0] * len(items)
        for b in range(0, len(order), self.bs):
            idx = order[b:b + self.bs]
            L = max(len(items[i][0]) for i in idx)
            x = torch.full((len(idx), L), self.pad, dtype=torch.long)
            am = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                ids, pos, _ = items[i]
                x[r, :len(ids)] = torch.tensor(ids)
                am[r, :len(ids)] = 1
                for p in pos:
                    x[r, p] = self.mask
            lg = self.m(input_ids=x.to(self.dev), attention_mask=am.to(self.dev)).logits
            for r, i in enumerate(idx):  # log-softmax only at the masked positions
                _, pos, tgt = items[i]
                if pos:
                    lp = lg[r, pos].float().log_softmax(-1)
                    res[i] = lp[torch.arange(len(pos)), torch.tensor(tgt)].sum().item()
        return res

    def score(self, jobs):
        """jobs: (left text, cand, right text) -> dict variant -> list of scores."""
        A, Bi, Bp, meta = [], [], [], []
        for left, cand, right in jobs:
            c = self.ids(cand)
            # context-free PLL
            seq = [self.bos] + c + [self.eos]
            a0 = len(A)
            for k in range(len(c)):
                A.append((seq, [1 + k], [c[k]]))
            # in context
            lft, rgt = self.ids(left)[-200:], self.ids(right)[:200]
            seq = [self.bos] + lft + c + rgt + [self.eos]
            st = 1 + len(lft)
            pos = [p for p in range(st, st + len(c)) if p < len(seq) - 1]
            bi = len(Bi)
            Bi.append((seq, pos, [seq[p] for p in pos]))
            b0 = len(Bp)
            for p in pos:
                Bp.append((seq, [p], [seq[p]]))
            meta.append((a0, len(c), bi, b0, len(pos)))
        ra, rbi, rbp = self.run(A), self.run(Bi), self.run(Bp)
        out = {v: [] for v in VARIANTS}
        for a0, n, bi, b0, npos in meta:
            sa = sum(ra[a0:a0 + n])
            sb = sum(rbp[b0:b0 + npos])
            out["A_sum"].append(sa)
            out["A_mean"].append(sa / max(n, 1))
            out["B_ind"].append(rbi[bi])
            out["B_pll"].append(sb)
            out["B_mean"].append(sb / max(npos, 1))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    a = ap.parse_args()
    print("args:", vars(a), flush=True)
    rows = [l.rstrip("\n").split("\t") for l in open(a.topk, encoding="utf-8")]
    sents = read_conllu(a.dev)
    words = [(si, wi) for si, s in enumerate(sents) for wi in range(len(s.words))]
    pairs, j = [], 0  # align tsv rows to dev words by form (lemma_topk skips a few words)
    for r in rows:
        while j < len(words) and sents[words[j][0]].words[words[j][1]].cols[1] != r[0]:
            j += 1
        if j == len(words):
            break
        pairs.append((words[j], r))
        j += 1
    print(f"aligned {len(pairs)} of {len(rows)} rows ({len(words)} dev words)")
    sel = []
    for (si, wi), r in pairs:
        form, gold, upos, feats, unseen, rank = r[:6]
        cands = r[6:] if len(r) > 7 else r[6].split(" ")  # new format: one candidate per column
        c = [(x.rsplit(":", 1)[0], float(x.rsplit(":", 1)[1])) for x in cands if ":" in x][:5]
        c = [x for x in c if x[0] and c[0][1] - x[1] <= a.window]
        if len(c) < 2:
            continue
        ws = [w.cols[1] for w in sents[si].words]
        sel.append(dict(form=form, gold=gold, upos=upos, cands=c, left=" ".join(ws[:wi]), right=" ".join(ws[wi + 1:])))
    print(f"words with a rank 2-5 candidate within {a.window} nats: {len(sel)} "
          f"(top-1 correct {sum(s['cands'][0][0] == s['gold'] for s in sel)}, "
          f"gold among them but not top-1 {sum(s['gold'] in [c[0] for c in s['cands'][1:]] for s in sel)})", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = Scorer(a.model, dev)
    jobs = [(s["left"], surface(c[0], s["form"]), s["right"]) for s in sel for c in s["cands"]]
    res = sc.score(jobs)
    k = 0
    for s in sel:
        s["mlm"] = {v: res[v][k:k + len(s["cands"])] for v in VARIANTS}
        k += len(s["cands"])
    # pairwise
    print("\npairwise: errors (gold in window, top-1 wrong): MLM prefers gold over top-1 | "
          "correct top-1: MLM prefers top-1 over the best rival")
    err = [s for s in sel if s["cands"][0][0] != s["gold"] and s["gold"] in [c[0] for c in s["cands"]]]
    cor = [s for s in sel if s["cands"][0][0] == s["gold"]]
    for v in VARIANTS:
        e = sum(s["mlm"][v][[c[0] for c in s["cands"]].index(s["gold"])] > s["mlm"][v][0] for s in err)
        c = sum(s["mlm"][v][0] > s["mlm"][v][1] for s in cor)
        print(f"  {v:7} gold wins {e:4}/{len(err)} ({100 * e / max(len(err), 1):5.1f}%)   "
              f"correct top-1 kept {c:4}/{len(cor)} ({100 * c / max(len(cor), 1):5.1f}%)")
    print(f"\nrerank within {a.window} nats: argmax decoder + lam * MLM (lam=None: MLM alone)")
    for v in VARIANTS:
        for lam in LAMS:
            fixed = broken = other = 0
            for s in sel:
                sc_ = [(m if lam is None else d + lam * m) for (_, d), m in zip(s["cands"], s["mlm"][v])]
                j = max(range(len(sc_)), key=sc_.__getitem__)
                if j == 0:
                    continue
                new, old = s["cands"][j][0], s["cands"][0][0]
                if new == s["gold"]:
                    fixed += 1
                elif old == s["gold"]:
                    broken += 1
                else:
                    other += 1
            print(f"  {v:7} lam={str(lam):5} fixed {fixed:4}  broken {broken:4}  wrong->wrong {other:4}  "
                  f"net {fixed - broken:+5} ({100 * (fixed - broken) / 18308:+.2f} points)")
    print("\nexamples (cand: decoder | A_mean B_ind B_mean); * = gold")
    for s in sel:
        if s["form"] in EXAMPLES:
            print(f"  {s['form']} (gold {s['gold']}) ... {s['left'][-40:]} [_] {s['right'][:40]}")
            for i, (c, d) in enumerate(s["cands"]):
                m = s["mlm"]
                print(f"     {'*' if c == s['gold'] else ' '} {c:24} {d:6.2f} | {m['A_mean'][i]:7.2f} "
                      f"{m['B_ind'][i]:7.2f} {m['B_mean'][i]:7.2f}")


if __name__ == "__main__":
    main()
