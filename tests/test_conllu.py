"""CoNLL-U reader/writer and keep-merging without models (standard library only; runs anywhere).
python tests/test_conllu.py [FILE.conllu ...]   extra files: read -> write must reproduce them byte for byte"""
import copy
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from udmono import formats
from udmono.conllu import read_conllu, write_conllu

fails = []


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        fails.append(name)


def roundtrip(text):
    f = io.StringIO()
    write_conllu(read_conllu(io.StringIO(text)), f)
    return f.getvalue()


# empty nodes: before the first word, after a word, inside a multiword token; enhanced DEPS pointing at them
SRC = """# sent_id = e1
# text = Sam's gone, and Kim too.
0.1\tgo\tgo\tVERB\t_\t_\t_\t_\t_\t_
1-2\tSam's\t_\t_\t_\t_\t_\t_\t_\t_
1\tSam\tSam\tPROPN\tNNP\t_\t3\tnsubj\t3:nsubj\t_
1.1\tbe\tbe\tAUX\t_\t_\t_\t_\t_\t_
2\t's\tbe\tAUX\tVBZ\t_\t3\taux\t3:aux\t_
3\tgone\tgo\tVERB\tVBN\t_\t0\troot\t0:root\tSpaceAfter=No
4\t,\t,\tPUNCT\t,\t_\t6\tpunct\t4.1:punct\t_
4.1\tgone\tgo\tVERB\t_\t_\t_\t_\t3:conj\t_
5\tand\tand\tCCONJ\tCC\t_\t6\tcc\t4.1:cc\t_
6\tKim\tKim\tPROPN\tNNP\t_\t3\tconj\t4.1:nsubj\t_
7\ttoo\ttoo\tADV\tRB\t_\t6\tadvmod\t4.1:advmod\tSpaceAfter=No
8\t.\t.\tPUNCT\t.\t_\t3\tpunct\t3:punct\t_

"""
check("round trip with empty nodes (start, inside MWT, after a word)", roundtrip(SRC) == SRC)
sents = read_conllu(io.StringIO(SRC))
check("empty nodes are not words", len(sents[0].words) == 8 and len(sents[0].empties) == 3)


def fake_pred(sents):
    """A 'prediction': same tokens and word split, different annotation, no empty nodes."""
    out = copy.deepcopy(sents)
    for s in out:
        s.empties = []
        for w in s.words:
            w.cols[2], w.cols[8] = "X", "_"
    return out


for keep, want in ((("misc",), 0), (("words",), 0), (("words", "deps"), 3), (("deps",), 3)):
    got = formats.merge_kept(sents, fake_pred(sents), keep)
    n = sum(len(s.empties) for s in got)
    check(f"keep={','.join(keep)}: {n} empty nodes kept (want {want})", n == want)
got = formats.merge_kept(sents, fake_pred(sents), ("words", "deps", "lemma", "upos", "xpos", "feats", "tree", "misc"))
f = io.StringIO()
write_conllu(got, f)
check("keep=all reproduces the input", f.getvalue() == SRC)

for path in sys.argv[1:]:
    text = open(path, encoding="utf-8").read()
    check(f"round trip {os.path.basename(path)}", roundtrip(text) == text)

print("CONLLU FAIL" if fails else "CONLLU PASS")
sys.exit(1 if fails else 0)
