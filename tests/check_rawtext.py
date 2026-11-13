"""Check .txt <-> CoNLL-U alignment and segmenter labels on every UD treebank that has training data, and
subword windowing on dev. python tests/check_rawtext.py UD_ROOT [--encoder NAME]"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, ".")
from udmono.conllu import read_conllu
from udmono.rawtext import S, T, AlignError, RawDoc, align, char_labels, ws_types

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--encoder", default="FacebookAI/xlm-roberta-large")
ap.add_argument("--only", nargs="*", help="treebank dir names to check (default: all)")
a = ap.parse_args()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.encoder)

n_ok = n_fail = 0
print(f"{'treebank':32s} {'split':5s} {'chars':>9s} {'sents':>6s} {'tokens':>7s} {'nl_in_par':>9s} {'blank':>6s} "
      f"{'S_noWS':>6s} {'S_punct':>7s} {'tok_ws':>6s} {'tok_in_sub':>10s} {'sub/char':>8s} {'max_tok_sub':>11s}")
for tb in sorted(glob.glob(os.path.join(a.root, "UD_*"))):
    if a.only and os.path.basename(tb) not in a.only:
        continue
    for split in ("train", "dev"):
        cs = glob.glob(os.path.join(tb, f"*-ud-{split}.conllu"))
        if not cs:
            continue
        txt_path = cs[0][:-len(".conllu")] + ".txt"
        name = os.path.basename(tb)
        if not os.path.exists(txt_path):
            print(f"{name:32s} {split:5s} NO TXT")
            n_fail += 1
            continue
        text = open(txt_path, encoding="utf-8").read()
        sents = read_conllu(cs[0])
        try:
            spans = align(text, sents)
        except AlignError as e:
            print(f"{name:32s} {split:5s} ALIGN FAIL: {e}")
            n_fail += 1
            continue
        n_ok += 1
        lab = char_labels(len(text), spans)
        before, after = ws_types(text)
        n_tok = sum(len(s) for s in spans)
        n_wrap = sum(1 for s in spans for a_, b_ in s if any(c.isspace() for c in text[a_:b_]))  # whitespace inside a token
        ends = [s[-1][1] - 1 for s in spans if s]
        s_nows = sum(1 for e in ends if after[e] == 0 and e + 1 < len(text))  # sentence end with no following space
        s_punct = sum(1 for e in ends if not text[e].isalnum())
        n_nl = text.count("\n")
        n_blank = text.count("\n\n")
        line = (f"{name:32s} {split:5s} {len(text):9d} {len(spans):6d} {n_tok:7d} {n_nl - 2 * n_blank:9d} {n_blank:6d} "
                f"{100 * s_nows / max(1, len(ends)):6.1f} {100 * s_punct / max(1, len(ends)):7.1f} {n_wrap:6d}")
        if split == "dev":  # subword view: how often a token boundary falls inside a subword
            t0 = time.time()
            doc = RawDoc(text, tok)
            bounds = {b for s in spans for _, b in s}
            inside = sum(1 for a_, b_ in doc.spans for c in range(a_ + 1, b_) if c in bounds)
            mx = 0
            for s in spans:
                for a_, b_ in s:
                    mx = max(mx, doc.char_sub[b_ - 1] - doc.char_sub[a_] + 1)
            assert len(doc.char_sub) == len(text)
            for s0, wa, wb, oa, ob in doc.predict_windows():
                assert wa <= oa <= ob <= wb, (s0, wa, wb, oa, ob)
            line += f" {100 * inside / max(1, n_tok):10.2f} {len(doc.ids) / max(1, len(text)):8.3f} {mx:11d}"
        print(line, flush=True)
print(f"\naligned {n_ok}, failed {n_fail}")
