"""Derived copy of a UD release in which every treebank with a train split also has a dev split.

python3 tools/carve_dev.py SRC OUT [--frac 0.1] [--max-dev 1000] [--c2t $BASE/data/ud-tools/conllu_to_text.pl]
                                   [--dry-run [--force CODE ...]]
- Treebanks with dev: OUT/<TB>/ holds symlinks to the original files (nothing copied, nothing changed).
- Treebanks with train but no dev (owner decision 2026-11-14, option A): the last documents of train (by '# newdoc')
  become dev, about --frac of the train sentences and at most --max-dev; without document markers, or when the
  last document alone is too big, the cut is at a sentence boundary. The *.txt of the new train and dev are
  regenerated with UD's conllu_to_text.pl (the release tool); test is a symlink, untouched. OUT/<TB>/CARVED.txt
  records the numbers.
- Treebanks without train are skipped (nothing to train).
Dev is used only for checkpoint selection (segmenter and parser) and for reported dev scores.
--dry-run prints the plan without writing; --force CODE plans a carve for a treebank that has dev (testing)."""
import argparse
import glob
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--frac", type=float, default=0.1)
ap.add_argument("--max-dev", type=int, default=1000)
ap.add_argument("--c2t", default=os.path.join(os.environ.get("BASE", "/scratch/project_2000539/filip/tnpp-reborn"),
                                              "data/ud-tools/conllu_to_text.pl"))
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--force", nargs="*", default=[])
a = ap.parse_args()


def blocks(path):
    """Sentences as raw text blocks (comments and token lines, trailing blank line included), file order."""
    out, cur = [], []
    for line in open(path, encoding="utf-8"):
        cur.append(line)
        if not line.strip():
            if any(not x.startswith("#") and x.strip() for x in cur):
                out.append("".join(cur))
            cur = []
    if any(not x.startswith("#") and x.strip() for x in cur):
        out.append("".join(cur) + "\n")
    return out


def cut_point(sents):
    """Index where dev starts: the last documents reaching the target size, else a sentence boundary."""
    n = len(sents)
    target = max(1, min(a.max_dev, round(a.frac * n)))
    starts = [i for i, s in enumerate(sents) if any(l.startswith("# newdoc") for l in s.splitlines())]
    doc_cut = None
    for i in reversed(starts):
        if i == 0:
            break
        if n - i >= target:
            doc_cut = i
            break
    # accept a document cut only if it does not overshoot the target by more than 50%
    if doc_cut is not None and n - doc_cut <= 1.5 * target:
        return doc_cut, "document"
    return n - target, "sentence"


def text(conllu, lang, txt):
    with open(conllu, encoding="utf-8") as f, open(txt, "w", encoding="utf-8") as o:
        subprocess.run(["perl", a.c2t, "--language", lang], stdin=f, stdout=o, check=True)


def link_all(d, od, skip=()):
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if f in skip or os.path.isdir(p):
            continue
        q = os.path.join(od, f)
        if not os.path.lexists(q):
            os.symlink(p, q)


repos = os.path.join(a.src, "..", "repos.txt")  # release repo list from roihu/setup_ud_release.sh
release = set(open(repos).read().split()) if os.path.exists(repos) else None
n_link = n_carve = n_skip = 0
for d in sorted(glob.glob(os.path.join(a.src, "UD_*"))):
    tb = os.path.basename(d)
    if release is not None and tb not in release:  # old clone under a former repo name (UD_Czech-PDT)
        print(f"skip {tb}: not in {repos}", file=sys.stderr)
        continue
    train = glob.glob(os.path.join(d, "*-ud-train.conllu"))
    if not train:
        n_skip += 1
        continue
    code = os.path.basename(train[0])[:-len("-ud-train.conllu")]
    has_dev = os.path.exists(os.path.join(d, f"{code}-ud-dev.conllu"))
    od = os.path.join(a.out, tb)
    if has_dev and code not in a.force:
        n_link += 1
        if not a.dry_run:
            os.makedirs(od, exist_ok=True)
            link_all(d, od)
        continue
    sents = blocks(train[0])
    k, how = cut_point(sents)
    n_carve += 1
    msg = (f"{tb}: train {len(sents)} -> train {k} + dev {len(sents) - k} "
           f"({100 * (len(sents) - k) / len(sents):.1f}%, cut at {how} boundary)")
    print(("PLAN " if a.dry_run else "CARVED ") + msg, flush=True)
    if a.dry_run:
        continue
    os.makedirs(od, exist_ok=True)
    mine = {f"{code}-ud-train.conllu", f"{code}-ud-train.txt", f"{code}-ud-dev.conllu", f"{code}-ud-dev.txt"}
    link_all(d, od, skip=mine)
    for split, part in (("train", sents[:k]), ("dev", sents[k:])):
        p = os.path.join(od, f"{code}-ud-{split}.conllu")
        with open(p, "w", encoding="utf-8") as f:
            f.writelines(part)
        text(p, code.split("_")[0], p[:-len(".conllu")] + ".txt")
    with open(os.path.join(od, "CARVED.txt"), "w", encoding="utf-8") as f:
        f.write(f"dev carved from the release train by tools/carve_dev.py (frac={a.frac}, max={a.max_dev}): {msg}\n")
print(f"{n_link} treebanks with dev (linked), {n_carve} carved, {n_skip} without train (skipped)", file=sys.stderr)
