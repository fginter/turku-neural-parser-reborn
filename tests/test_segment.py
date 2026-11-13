"""Gold round trip for the segmenter decoding (no model): aligned gold labels -> decode -> CoNLL-U must score
Tokens = Sentences = 100, also after augmentation keeps text/labels in step. python3 tests/test_segment.py UD_DIR..."""
import glob
import io
import os
import random
import sys

sys.path.insert(0, os.getcwd())
from udmono import conll18_ud_eval as ude
from udmono.conllu import read_conllu, write_conllu
from udmono.rawtext import O, S, align, char_labels
from udmono.segment import augment, decode, to_conllu

ok = True
for d in sys.argv[1:]:
    gold = glob.glob(os.path.join(d, "*-ud-dev.conllu"))[0]
    text = open(gold[:-len(".conllu")] + ".txt", encoding="utf-8").read()
    sents = read_conllu(gold)
    lab = char_labels(len(text), align(text, sents))
    f = io.StringIO()
    write_conllu(to_conllu(text, decode(text, lab)), f)
    f.seek(0)
    r = ude.evaluate(ude.load_conllu_file(gold), ude.load_conllu(f))
    tk, se = 100 * r["Tokens"].f1, 100 * r["Sentences"].f1
    # augmentation: labels stay aligned (every T/S char is non-space, sentence count only drops by merging)
    rng = random.Random(1)
    bad = 0
    for _ in range(2000):
        st = rng.randrange(len(text) - 3000)
        t, l = augment(text[st:st + 3000], lab[st:st + 3000], rng, p=1.0)
        bad += len(t) != len(l) or any(l[i] != O and t[i].isspace() for i in range(len(t)))
    print(f"{os.path.basename(d):28s} Tokens={tk:.2f} Sentences={se:.2f} aug_bad={bad}")
    ok &= tk == 100 and se == 100 and bad == 0
print("PASS" if ok else "FAIL")
