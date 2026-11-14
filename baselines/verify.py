"""Round-trip check of the baseline TSVs: re-read every number from the source snapshots by a different route
(regexes over the raw HTML/LaTeX in document order; Stanza 1.5.1 names from the GitHub links) and diff, then
report how many of our treebanks join each table.
python3 baselines/verify.py [treebank-list=roihu/final28.txt]   (run from the repo root)"""
import csv
import re
import sys

M13 = ["Tokens", "Sentences", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS", "MLAS",
       "BLEX"]
S = "baselines/sources/"
MODELS = ["mBERT", "XLM-R", "mmBERT", "HPLT-1.2", "HPLT-2.0", "HPLT-3.0-GPT-BERT"]


def rows(p):
    return list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"))


def check_stanza(html, tsv, by_link):
    h = open(S + html, encoding="utf-8").read()
    t = h[h.find("<table"):h.find("</table>")]
    if by_link:
        found = re.findall(r'github\.com/UniversalDependencies/(UD_[^"]+)">.*?((?:<td[^>]*>[\d.]*){13})', t)
    else:
        found = re.findall(r"<td[^>]*>(UD_[^<]+)((?:<td[^>]*>[\d.]*){13})", t)
    src = {n: re.findall(r">([\d.]*)", cells) for n, cells in found}
    T = {r["treebank"]: [r[m] for m in M13] for r in rows("baselines/" + tsv)}
    both = set(src) & set(T)
    diff = sorted(n for n in both if src[n] != T[n])
    ok = not diff and set(src) == set(T)
    print(f"{tsv}: source {len(src)} rows, tsv {len(T)} rows, {13 * len(both)} values compared, "
          f"mismatching rows {diff}, only in source {sorted(set(src) - set(T))}, only in tsv {sorted(set(T) - set(src))}"
          f" -> {'OK' if ok else 'FAIL'}")
    return ok


def check_hplt():
    src = {}
    for line in open(S + "hplt3_src/tables/gpt-bert-full.tex", encoding="utf-8"):
        m = re.match(r"^([a-z]{3})\\_([A-Z][a-z]{3})\s*&", line)
        if m:
            body = re.sub(r"(\d) -\s*&", r"\1 &", line[m.end():])  # known LaTeX typo: tha_Thai "77.8 -"
            src[f"{m.group(1)}_{m.group(2)}"] = re.findall(r"(?<![\w.])(\d+(?:\.\d+)?|-)(?![\w.])", body)
    T = {}
    for r in rows("baselines/hplt_ud213.tsv"):
        T.setdefault(r["language"], {})[r["model"]] = r
    bad, dropped, ntok = [], [], [k for k, v in src.items() if len(v) != 24]
    for lang, v in src.items():
        if lang not in T:
            if any(x != "-" for x in v[:18]):
                dropped.append(lang)
            continue
        for k, mod in enumerate(MODELS):
            want = [v[k], v[6 + k], v[12 + k]]
            got = T[lang].get(mod)
            g = [got[m] or "-" for m in ("AllTags", "Lemmas", "LAS")] if got else ["-"] * 3
            if want != g:
                bad.append((lang, mod, want, g))
    ok = not bad and not dropped and not ntok
    print(f"hplt_ud213.tsv: source {len(src)} languages ({len(src) - len(T)} NER-only), tsv {len(T)} languages, "
          f"rows not 24 values {ntok}, mismatches {bad}, UD languages missing from tsv {dropped} "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def check_udpipe2(tsv, ver):
    """Second route: for each model id, the 11 numbers right after its "Raw text" cell, in document order."""
    h = open(S + "udpipe2_models.html", encoding="utf-8").read()
    found = re.findall(r">([a-z_]+-[a-z_]+-ud-" + re.escape(ver) + r"-\d+)(?:</span>)?</td>\s*<td[^>]*>Raw text</td>"
                       + r"((?:\s*<td[^>]*>[^<]*</td>){11})", h)
    src = {m: re.findall(r">([^<]*)</td>", cells) for m, cells in found}
    cols = ["Words", "Sentences", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "MLAS", "BLEX"]
    T = {r["model"]: [r[c] for c in cols] for r in rows("baselines/" + tsv)}
    both = set(src) & set(T)
    diff = sorted(m for m in both if src[m] != T[m])
    empty_name = sum(1 for r in rows("baselines/" + tsv) if not r["treebank"])
    ok = not diff and set(src) == set(T)
    print(f"{tsv}: source {len(src)} rows, tsv {len(T)} rows, {11 * len(both)} values compared, mismatching rows "
          f"{diff}, only in source {sorted(set(src) - set(T))}, only in tsv {sorted(set(T) - set(src))}, "
          f"{empty_name} rows with no UD 2.5 treebank -> {'OK' if ok else 'FAIL'}")
    return ok


def joins(tblist):
    tbs = [l.split()[0] for l in open(tblist) if l.strip() and not l.startswith("#")]
    for tsv in ("stanza_ud25.tsv", "stanza_ud212.tsv", "hplt_ud213.tsv", "udpipe2_ud26.tsv", "udpipe2_ud215.tsv"):
        have = {r["treebank"] for r in rows("baselines/" + tsv)}
        print(f"{tsv}: {sum(t in have for t in tbs)}/{len(tbs)} of {tblist} joined; "
              f"missing {[t for t in tbs if t not in have]}")


if __name__ == "__main__":
    ok = check_stanza("stanza_v100performance.html", "stanza_ud25.tsv", False)
    ok &= check_stanza("stanza_performance_1.5.1_ud2.12.html", "stanza_ud212.tsv", True)
    ok &= check_hplt()
    ok &= check_udpipe2("udpipe2_ud26.tsv", "2.6")
    ok &= check_udpipe2("udpipe2_ud215.tsv", "2.15")
    joins(sys.argv[1] if len(sys.argv) > 1 else "roihu/final28.txt")
    sys.exit(0 if ok else 1)
