"""Casing augmentation (udmono/caseaug.py): recase keeps the annotation; the lemma-casing convention check."""
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from udmono.caseaug import CaseAug, lemma_copies_case, recase  # noqa: E402
from udmono.conllu import _read  # noqa: E402

DOC = """# text = Öitä kaikille.
1\tÖitä\työ\tNOUN\t_\tCase=Par|Number=Plur\t0\troot\t_\t_
2-3\tkaikille.\t_\t_\t_\t_\t_\t_\t_\t_
2\tkaikille\tkaikki\tPRON\t_\t_\t1\tobl\t_\t_
3\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_

"""


def sents(text, n=1):
    return _read(io.StringIO(text * n), "<test>")


def main():
    s = sents(DOC)[0]
    for mode, forms in (("upper", ["ÖITÄ", "KAIKILLE", "."]), ("lower", ["öitä", "kaikille", "."]),
                        ("title", ["Öitä", "Kaikille", "."])):
        r = recase(s, mode)
        assert [w.cols[1] for w in r.words] == forms, (mode, [w.cols[1] for w in r.words])
        assert r.tokens[1].form == forms[1] + ".", (mode, r.tokens[1].form)  # the multiword token too
        assert [w.cols[2:] for w in r.words] == [w.cols[2:] for w in s.words], mode  # annotation unchanged
    assert [w.cols[1] for w in s.words] == ["Öitä", "kaikille", "."]  # the original is untouched
    assert lemma_copies_case(sents(DOC, 30))[0] is False
    assert lemma_copies_case(sents(DOC.replace("\työ\t", "\tYö\t"), 30))[0] is True
    assert lemma_copies_case(sents(DOC.replace("\työ\t", "\tYö\t"), 5))[0] is False  # too few cases to decide

    class It:
        def __init__(self, s):
            self.tok_forms, self.sub_ids = [t.form for t in s.tokens], list("x" * len(s.tokens))
    ss = sents(DOC, 200)
    items = [It(x) for x in ss]
    aug = CaseAug(ss, items, It, 0.5, 1, 100)
    out = [aug(i) for i in range(len(ss))]
    n = sum(o is not it for o, it in zip(out, items))
    assert 60 < n < 140, n  # p=0.5; every mode changes this sentence
    assert all(o.tok_forms != it.tok_forms for o, it in zip(out, items) if o is not it)
    print("test_caseaug OK")


if __name__ == "__main__":
    main()
