"""Markdown table from tools/signif.py pair JSONs: per treebank A's score with a 🟢/🔴/⚪ mark (A significantly
better / worse / n.s. at --alpha) and the delta A-B; then one Wilcoxon line per metric.
python3 tools/signif_md.py DIR/*.json [--metrics Tokens Sentences ...] [--marks TSV] [--alpha 0.05]
--marks: TSV with columns code and mark; the mark is appended to the treebank name (e.g. † = no transformer)."""
import argparse
import csv
import json
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--metrics", nargs="+",
                default=["Tokens", "Sentences", "Words", "UPOS", "UFeats", "Lemmas", "LAS", "MLAS", "BLEX"])
ap.add_argument("--marks")
ap.add_argument("--alpha", type=float, default=0.05)
a = ap.parse_args()

marks = {}
if a.marks:
    marks = {r["code"]: r["mark"] for r in csv.DictReader(open(a.marks, encoding="utf-8"), delimiter="\t")}
rs = sorted((json.load(open(f)) for f in a.files), key=lambda r: r["label"])
na, nb = rs[0]["names"]
print(f"{na} vs {nb}: {na}'s score, 🟢/🔴/⚪ = {na} significantly better/worse/n.s. (p<{a.alpha}), delta {na}−{nb}\n")
print("| TB | " + " | ".join(a.metrics) + " |")
print("|" + "---|" * (len(a.metrics) + 1))
for r in rs:
    cells = []
    for m in a.metrics:
        x = r["metrics"][m]
        s = "⚪" if x["p"] >= a.alpha else "🟢" if x["delta"] > 0 else "🔴"
        cells.append(f"{x['a']:.2f} {s}{x['delta']:+.2f}")
    print(f"| {r['label']}{marks.get(r['label'], '')} | " + " | ".join(cells) + " |")
print()
sys.stdout.flush()
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "signif.py"), "wilcoxon"]
               + a.files, check=True)
