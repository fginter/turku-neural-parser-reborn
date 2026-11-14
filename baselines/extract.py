"""Extract published baseline scores from the snapshots in baselines/sources/ into TSVs (no hand-typed numbers).
python3 baselines/extract.py   (run from the repo root)"""
import json
import os
import re

SRC = "baselines/sources"
M13 = ["Tokens", "Sentences", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS", "MLAS",
       "BLEX"]


def html_rows(path):
    """Rows of the single <table> in a Stanza docs page (cells are not closed in their HTML)."""
    h = open(path, encoding="utf-8").read()
    t = h[h.find("<table"):h.find("</table>")]
    rows = []
    for tr in t.split("<tr>")[1:]:
        cells = [re.sub(r"<[^>]+>", "", c).replace("\u200b", "").strip() for c in re.split(r"<t[dh][^>]*>", tr)[1:]]
        rows.append(cells)
    return rows


def write_tsv(path, header, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    print(f"{path}: {len(rows)} rows")


def stanza_v100():
    rows = html_rows(f"{SRC}/stanza_v100performance.html")
    assert rows[0] == ["Treebank"] + M13, rows[0]
    src = ("https://stanfordnlp.github.io/stanza/v100performance.html, table conll18-results "
           "(snapshot baselines/sources/stanza_v100performance.html, 2026-11-14)")
    out = [[r[0], "stanza", "1.0 (UD 2.5, raw text)"] + r[1:14] + [src] for r in rows[1:] if r[0].startswith("UD_")]
    write_tsv("baselines/stanza_ud25.tsv", ["treebank", "system", "version"] + M13 + ["source"], out)


def stanza_151():
    rows = html_rows(f"{SRC}/stanza_performance_1.5.1_ud2.12.html")
    assert rows[0] == ["Language", "Treebank", "lcode", "Default"] + M13, rows[0]
    src = ("https://stanfordnlp.github.io/stanza/performance.html, table conll18-results; charlm models, "
           "not transformers (snapshot baselines/sources/stanza_performance_1.5.1_ud2.12.html, 2026-11-14)")
    h = open(f"{SRC}/stanza_performance_1.5.1_ud2.12.html", encoding="utf-8").read()
    names = re.findall(r'github\.com/UniversalDependencies/(UD_[^"]+)"', h[h.find("<table"):h.find("</table>")])
    data = [r for r in rows[1:] if r[1]]  # skip macro average
    assert len(names) == len(data), (len(names), len(data))
    out = []
    for tb, r in zip(names, data):  # treebank name from the GitHub link: "Chinese (Traditional)" etc. don't rebuild
        out.append([tb, "stanza", "1.5.1 charlm (UD 2.12, raw text)"] + r[4:17] + [src])
    write_tsv("baselines/stanza_ud212.tsv", ["treebank", "system", "version"] + M13 + ["source"], out)


def hplt():
    """Table 4 of the HPLT 3.0 paper (arXiv 2511.01066v3, tables/gpt-bert-full.tex): per language, AllTags,
    lemma accuracy and LAS for I=mBERT, II=XLM-R, III=mmBERT, HPLT 1.2, HPLT 2.0, HPLT 3.0 GPT-BERT."""
    tb_map = json.load(open(f"{SRC}/hplt_language_treebank_mapping_3_0.json"))
    special = {"kat_Geor": "2.15", "tha_Thai": "2.17", "ara_Arab": "2.17"}  # appendices/a.tex, sec. "Universal Dependencies"
    models = ["mBERT", "XLM-R", "mmBERT", "HPLT-1.2", "HPLT-2.0", "HPLT-3.0-GPT-BERT"]
    out = []
    for line in open(f"{SRC}/hplt3_src/tables/gpt-bert-full.tex", encoding="utf-8"):
        m = re.match(r"^([a-z]{3})\\_([A-Z][a-z]{3}) &(.*)\\\\", line.strip())
        if not m:
            continue
        lang = f"{m.group(1)}_{m.group(2)}"
        cells = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", c).strip() for c in m.group(3).split("&")]
        if len(cells) != 24:
            print(f"skip {lang}: {len(cells)} cells")
            continue
        for k, name in enumerate(models):
            v = [cells[k], cells[6 + k], cells[12 + k]]  # POS(AllTags), Lemmas, LAS
            if all(x == "-" for x in v):
                continue
            note = ""
            if any(x.endswith(" -") for x in v):  # tha_Thai mmBERT LAS cell reads "77.8 -" in the source
                v = [x[:-2] if x.endswith(" -") else x for x in v]
                note = "; source cell has a stray ' -' after the number (LaTeX typo), dropped"
            out.append([lang, tb_map.get(lang, ""), name, "UD " + special.get(lang, "2.13")]
                       + ["" if x == "-" else x for x in v]
                       + ["arXiv 2511.01066v3 Table 4 (tables/gpt-bert-full.tex); treebank from HPLT-WP4 "
                          "evaluation/ud/language_treebank_mapping_3_0.json" + note])
    write_tsv("baselines/hplt_ud213.tsv", ["language", "treebank", "model", "setting", "AllTags", "Lemmas", "LAS",
                                           "source"], out)


UD25 = "/scratch/project_2000539/filip/tnpp-reborn/data/ud-2.5/ud-treebanks-v2.5"
UDPIPE2_COLS = {"Words": "Words", "Sents": "Sentences", "UPOS": "UPOS", "XPOS": "XPOS", "UFeats": "UFeats",
                "AllTags": "AllTags", "Lemma": "Lemmas", "UAS": "UAS", "LAS": "LAS", "MLAS": "MLAS", "BLEX": "BLEX"}


def udpipe2(release, out_name):
    """UDPipe 2 models page, the "Raw text" rows of the table for one release (e.g. "2.6-200830"). The page reports
    no Tokens or CLAS. treebank = the UD 2.5 directory whose lowercased name equals the model prefix, else empty."""
    h = open(f"{SRC}/udpipe2_models.html", encoding="utf-8").read()
    ud_names = {d[3:].lower(): d for d in os.listdir(UD25) if d.startswith("UD_")}
    src = (f"https://ufal.mff.cuni.cz/udpipe/2/models, Model Performance table of the UD {release.split('-')[0]} "
           f"models, Raw text rows (snapshot baselines/sources/udpipe2_models.html, 2026-11-14)")
    out = []
    for t in re.findall(r"<table.*?</table>", h, re.S):
        head = re.findall(r"<th[^>]*>(.*?)</th>", t)
        if head[:2] != ["Model", "Mode"] or f"-ud-{release}" not in t:
            continue
        assert set(head[2:]) == set(UDPIPE2_COLS), head
        for tr in re.findall(r"<tr>(.*?)</tr>", t, re.S):
            cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
            if not cells or cells[1] != "Raw text":
                continue
            model = cells[0]
            prefix = model.split(f"-ud-{release.split('-')[0]}-")[0]
            vals = dict(zip((UDPIPE2_COLS[c] for c in head[2:]), cells[2:]))
            out.append([ud_names.get(prefix, ""), model, "udpipe2", f"UD {release}, raw text"]
                       + [vals.get(m, "") for m in M13] + [src])
    write_tsv(f"baselines/{out_name}", ["treebank", "model", "system", "version"] + M13 + ["source"], out)


if __name__ == "__main__":
    stanza_v100()
    stanza_151()
    hplt()
    udpipe2("2.6-200830", "udpipe2_ud26.tsv")
    udpipe2("2.15-241121", "udpipe2_ud215.tsv")
