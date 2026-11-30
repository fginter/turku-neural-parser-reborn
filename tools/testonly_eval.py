"""Test-only treebanks (a test set, no training data) scored with the models of other treebanks of the same language.

  pairs UD_DIR PACK_ROOT      one line per (model, test-only treebank): model<TAB>code<TAB>test.txt<TAB>test.conllu
  table OUT_DIR               all pairs as TSV (13 F1 metrics), from OUT_DIR/<model>/<code>.scores.txt;
                              column best = 1 on the highest-LAS model of each test-only treebank

Same language = same code prefix (fi_pud -> fi_tdt, fi_ftb). Runs by roihu/testonly.sbatch. Standard library only.
"""
import os
import sys

METRICS = ("Tokens", "Sentences", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS",
           "MLAS", "BLEX")


def pairs(ud, root):
    packs = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "meta.json")))
    for tb in sorted(os.listdir(ud)):
        files = os.listdir(os.path.join(ud, tb))
        if any(f.endswith("-ud-train.conllu") for f in files):
            continue
        gold = [f for f in files if f.endswith("-ud-test.conllu")]
        if not gold:
            continue
        code = gold[0][:-len("-ud-test.conllu")]
        txt = os.path.join(ud, tb, f"{code}-ud-test.txt")
        for m in packs:
            if m.split("_")[0] == code.split("_")[0]:
                print(m, code, txt, os.path.join(ud, tb, gold[0]), sep="\t")


def read_scores(path):
    f1 = {}
    for line in open(path, encoding="utf-8"):
        cells = [c.strip() for c in line.split("|")]
        if len(cells) >= 4 and cells[0] in METRICS:
            f1[cells[0]] = float(cells[3])
    return f1


def table(out):
    rows = []
    for m in sorted(os.listdir(out)):
        if not os.path.isdir(os.path.join(out, m)):
            continue
        for f in sorted(os.listdir(os.path.join(out, m))):
            if f.endswith(".scores.txt"):
                s = read_scores(os.path.join(out, m, f))
                if len(s) == len(METRICS):
                    rows.append((f[:-len(".scores.txt")], m, s))
    best = {}
    for code, m, s in rows:
        if code not in best or s["LAS"] > best[code][1]:
            best[code] = (m, s["LAS"])
    print("test_treebank", "model", "best", *METRICS, sep="\t")
    for code, m, s in sorted(rows):
        print(code, m, int(best[code][0] == m), *(f"{s[k]:.2f}" for k in METRICS), sep="\t")


if __name__ == "__main__":
    if sys.argv[1:2] == ["pairs"] and len(sys.argv) == 4:
        pairs(sys.argv[2], sys.argv[3])
    elif sys.argv[1:2] == ["table"] and len(sys.argv) == 3:
        table(sys.argv[2])
    else:
        sys.exit(__doc__)
