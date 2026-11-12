"""Subword->UD-token alignment stats for one or more encoders' tokenizers, via the real Aligner.
python tests/check_alignment.py file.conllu [file2.conllu ...] -- encoder1 [encoder2 ...]"""
import sys
from collections import Counter

from transformers import AutoTokenizer

sys.path.insert(0, ".")
from udmono.conllu import read_conllu
from udmono.data import Aligner

i = sys.argv.index("--")
paths, encoders = sys.argv[1:i], sys.argv[i + 1:]
sents = [s for p in paths for s in read_conllu(p)]
for name in encoders:
    tok = AutoTokenizer.from_pretrained(name)
    al = Aligner(tok)
    n_tok = n_sub = n_empty = n_capped = n_shared = max_sent = 0
    per_tok = Counter()
    examples = {"empty": [], "shared": []}
    for s in sents:
        text, spans = s.text_and_spans()
        ids, subs = al(text, spans)
        n_tok += len(spans)
        n_sub += len(ids)
        max_sent = max(max_sent, len(ids))
        owner = Counter(si for ss in subs for si in ss)
        offs = [(x, y) for x, y in tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"] if y > x]
        for (a, b), ss in zip(spans, subs):
            per_tok[min(len(ss), 17)] += 1
            if not any(x < b and y > a for x, y in offs):  # Aligner then borrows a neighbour's subword
                n_empty += 1
                if len(examples["empty"]) < 5:
                    examples["empty"].append((text[a:b], text))
            if len(ss) >= al.k:
                n_capped += 1
            if any(owner[si] > 1 for si in ss):
                n_shared += 1
                if len(examples["shared"]) < 5:
                    examples["shared"].append((text[a:b], [tok.convert_ids_to_tokens(ids[si]) for si in ss]))
    print(f"== {name} ({type(tok).__name__}, fast={tok.is_fast}) prefix={al.prefix} suffix={al.suffix} "
          f"pad={tok.pad_token_id} model_max={tok.model_max_length}")
    print(f"sents={len(sents)} tokens={n_tok} subwords={n_sub} sub/token={n_sub / n_tok:.3f} max_sent_subwords={max_sent}")
    print(f"tokens with no overlapping subword (borrowed)={n_empty} ({100 * n_empty / n_tok:.4f}%)  capped at {al.k}={n_capped}  "
          f"sharing a subword with another token={n_shared} ({100 * n_shared / n_tok:.3f}%)")
    print("subwords/token histogram:", " ".join(f"{k}:{per_tok[k]}" for k in sorted(per_tok)))
    for kind, ex in examples.items():
        for e in ex:
            print(f"  {kind}: {e[0]!r}  {str(e[1])[:120]!r}")
