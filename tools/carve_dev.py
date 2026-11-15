"""Derived copy of a UD release in which every treebank with a train split also has a dev split.

python3 tools/carve_dev.py SRC OUT [--frac 0.1] [--max-dev 1000] [--c2t $BASE/data/ud-tools/conllu_to_text.pl]
                                   [--dry-run [--force CODE ...]]
- Treebanks with dev: OUT/<TB>/ holds symlinks to the original files (nothing copied, nothing changed).
- Treebanks with train but no dev (owner decision 2026-11-14, option A): every k-th document (or 20-sentence chunk
  when there are no usable '# newdoc' markers) becomes dev, spread evenly through the file because train files are
  often ordered by source/genre/date; about --frac of the sentences, at most --max-dev. Where a split skips removed
  sentences a '# newpar' is added, so the regenerated text has a paragraph break there. The *.txt of the new train and dev are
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
a.src, a.out = os.path.abspath(a.src), os.path.abspath(a.out)  # symlinks must not depend on the cwd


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


CHUNK = 20  # sentences per unit (fewer for small treebanks) when a treebank has no usable document markers


def split_units(sents):
    """Dev = every k-th unit, spread evenly through the file (files are often ordered by source/genre/date, so a
    contiguous tail would be one genre only). Units: documents ('# newdoc') if there are at least 50 of them and none
    is huge, else chunks of min(CHUNK, n // 50) consecutive sentences (at least 1). k >= 1/frac, raised until dev <= --max-dev sentences.
    Returns (train indices, dev indices, description)."""
    n = len(sents)
    starts = [i for i, s in enumerate(sents) if any(l.startswith("# newdoc") for l in s.splitlines())]
    if starts and starts[0] != 0:
        starts = [0] + starts
    units = [(st, en) for st, en in zip(starts, starts[1:] + [n])] if starts else []
    if len(units) >= 50 and max(en - st for st, en in units) <= max(3 * a.frac * n, CHUNK):
        kind = "documents"
    else:
        c = max(1, min(CHUNK, n // 50))
        units, kind = [(i, min(i + c, n)) for i in range(0, n, c)], f"{c}-sentence chunks"
    k = max(2, round(1 / a.frac))
    while True:
        dev_units = [u for j, u in enumerate(units) if j % k == k // 2]
        if sum(en - st for st, en in dev_units) <= a.max_dev or k > len(units):
            break
        k += 1
    dev = {i for st, en in dev_units for i in range(st, en)}
    if not dev:  # tiny treebank: one unit in the middle
        st, en = units[len(units) // 2]
        dev = set(range(st, en))
    return [i for i in range(n) if i not in dev], sorted(dev), f"1 in {k} of {len(units)} {kind}"


def with_breaks(sents, idx):
    """Blocks for one split; where the split jumps over removed sentences, the next sentence gets '# newpar' (unless
    it starts a document or paragraph) so the regenerated .txt has a paragraph break, not glued-together text."""
    out = []
    for j, i in enumerate(idx):
        blk = sents[i]
        if j > 0 and idx[j - 1] != i - 1 and not any(l.startswith(("# newdoc", "# newpar"))
                                                      for l in blk.splitlines()):
            blk = "# newpar\n" + blk
        out.append(blk)
    return out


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
if not a.dry_run:  # fail before writing anything if the release tool cannot run (e.g. a containerized python's perl)
    r = subprocess.run(["perl", a.c2t, "--language", "en"], input="1\tx\t_\t_\t_\t_\t0\troot\t_\t_\n\n",
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"conllu_to_text.pl does not run with this perl ({r.stderr.strip()[:200]}); run this script with the "
                 "login node's own python3 (no venv/module loaded)")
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
    tr_idx, dv_idx, how = split_units(sents)
    n_carve += 1
    msg = (f"{tb}: train {len(sents)} -> train {len(tr_idx)} + dev {len(dv_idx)} "
           f"({100 * len(dv_idx) / len(sents):.1f}%, {how})")
    print(("PLAN " if a.dry_run else "CARVED ") + msg, flush=True)
    if a.dry_run:
        continue
    os.makedirs(od, exist_ok=True)
    mine = {f"{code}-ud-train.conllu", f"{code}-ud-train.txt", f"{code}-ud-dev.conllu", f"{code}-ud-dev.txt"}
    link_all(d, od, skip=mine)
    for split, part in (("train", with_breaks(sents, tr_idx)), ("dev", with_breaks(sents, dv_idx))):
        p = os.path.join(od, f"{code}-ud-{split}.conllu")
        with open(p, "w", encoding="utf-8") as f:
            f.writelines(part)
        text(p, code.split("_")[0], p[:-len(".conllu")] + ".txt")
    with open(os.path.join(od, "CARVED.txt"), "w", encoding="utf-8") as f:
        f.write(f"dev carved from the release train by tools/carve_dev.py (frac={a.frac}, max={a.max_dev}): {msg}\n")
print(f"{n_link} treebanks with dev (linked), {n_carve} carved, {n_skip} without train (skipped)", file=sys.stderr)
