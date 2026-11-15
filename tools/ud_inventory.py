"""Inventory of a UD release directory, one row per treebank (TSV): what it makes sense to train on.
python3 tools/ud_inventory.py $BASE/data/ud-2.18/ud-treebanks-v2.18 > inventory.tsv
Columns: treebank, code, language, train/dev/test sentences and words, withheld (share of '_' forms in train: the
text is not distributed, so no raw-text model), license, genres, lemmas/features annotation source (README)."""
import glob
import os
import re
import sys


def count(path):
    """(sentences, words, share of '_' forms) of a CoNLL-U file; (0, 0, 0) if missing."""
    if not path or not os.path.exists(path):
        return 0, 0, 0.0
    s = w = u = 0
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("1\t"):
            s += 1
        c = line.split("\t", 2)
        if len(c) > 2 and c[0].isdigit():
            w += 1
            u += c[1] == "_"
    return s, w, u / max(w, 1)


def readme(d, field):
    for f in ("README.md", "README.txt", "README"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            for line in open(p, encoding="utf-8", errors="replace"):
                m = re.match(rf"^{field}:\s*(.+?)\s*$", line)
                if m:
                    return m.group(1)
    return ""


root = sys.argv[1]
# directories not in the release repo list (written by roihu/setup_ud_release.sh) are old clones under a former repo
# name (e.g. UD_Czech-PDT = UD_Czech-PDTC): left out
repos = os.path.join(root, "..", "repos.txt")
release = set(open(repos).read().split()) if os.path.exists(repos) else None
cols = ["treebank", "code", "language", "train_sents", "train_words", "dev_sents", "dev_words", "test_sents",
        "test_words", "withheld", "license", "genre", "lemmas", "features"]
print("\t".join(cols))
for d in sorted(glob.glob(os.path.join(root, "UD_*"))):
    if release is not None and os.path.basename(d) not in release:
        print(f"skip {os.path.basename(d)}: not in {repos}", file=sys.stderr)
        continue
    files = {sp: (glob.glob(os.path.join(d, f"*-ud-{sp}.conllu")) or [None])[0] for sp in ("train", "dev", "test")}
    any_f = next((f for f in files.values() if f), None)
    code = os.path.basename(any_f).split("-ud-")[0] if any_f else ""
    tr, dv, te = count(files["train"]), count(files["dev"]), count(files["test"])
    name = os.path.basename(d)[3:].rsplit("-", 1)[0].replace("_", " ")
    row = [os.path.basename(d), code, name, tr[0], tr[1], dv[0], dv[1], te[0], te[1], f"{tr[2]:.2f}",
           readme(d, "License"), readme(d, "Genre"), readme(d, "Lemmas"), readme(d, "Features")]
    print("\t".join(str(x) for x in row))
