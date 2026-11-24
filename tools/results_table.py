"""Results tables of a release: test scores per treebank (raw text in, official CoNLL 2018 scorer) + train size.

python3 tools/results_table.py [--logs 'logs/udmono_r[2e4][1s0]*_*.out'] [--catalog $BASE/packs/r218/catalog.json]
                               [--out docs]

Reads the "RAW test" line the release build prints per treebank (roihu/release218.sbatch; the line follows the
"=== HEAD ... tb=<code>" line of its task) and the pack catalog (language, treebank, train sentences). Writes
OUT/results.tsv (data), OUT/RESULTS.md (Markdown, renders on GitHub) and OUT/results.html (one self-contained
page, no external scripts: search box and sortable columns). Standard library only; seconds on a login node.
"""
import argparse
import glob
import html
import json
import os
import re
import sys

BASE = os.environ.get("BASE", "/scratch/project_2000539/filip/tnpp-reborn")
METRICS = ("Tokens", "Sentences", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS",
           "MLAS", "BLEX")

ap = argparse.ArgumentParser()
ap.add_argument("--logs", default="logs/udmono_r[2e4][1s0]*_*.out", help="glob of the release build's task logs")
ap.add_argument("--catalog", default=f"{BASE}/packs/r218/catalog.json")
ap.add_argument("--out", default="docs")
a = ap.parse_args()

# ---- data ---------------------------------------------------------------------------------------------------------
scores = {}
for f in sorted(glob.glob(a.logs)):
    tb = None
    for line in open(f, encoding="utf-8", errors="replace"):
        m = re.match(r"=== HEAD \S+ tb=(\S+)", line)
        if m:
            tb = m.group(1)
        elif line.startswith("RAW test") and tb:
            if tb in scores:
                sys.exit(f"{tb}: two RAW test lines (a rerun?); keep only the release log")
            kv = dict(x.split("=", 1) for x in line.split()[2:])
            scores[tb] = {k: float(kv[k]) for k in METRICS}
cat = json.load(open(a.catalog, encoding="utf-8"))["treebanks"]
missing = sorted(set(cat) - set(scores))
if missing:
    sys.exit(f"no RAW test line for {len(missing)} treebanks: {missing[:10]}")
ud = sorted({t["ud_version"] for t in cat.values()})
rows = []
for code, t in sorted(cat.items(), key=lambda kv: (kv[1]["language_name"], kv[0])):
    name = t["treebank"].rsplit("-", 1)[-1]  # UD_Finnish-TDT -> TDT
    rows.append({"code": code, "language": t["language_name"], "treebank": name, "train": t["train_sentences"],
                 **scores[code]})
mean = {k: sum(r[k] for r in rows) / len(rows) for k in METRICS}
os.makedirs(a.out, exist_ok=True)

# ---- TSV ----------------------------------------------------------------------------------------------------------
with open(os.path.join(a.out, "results.tsv"), "w", encoding="utf-8") as f:
    print("\t".join(("code", "language", "treebank", "train_sentences") + METRICS), file=f)
    for r in rows:
        print("\t".join([r["code"], r["language"], r["treebank"], str(r["train"])]
                        + [f"{r[k]:.2f}" for k in METRICS]), file=f)

# ---- Markdown -----------------------------------------------------------------------------------------------------
INTRO = f"""Test-set scores of the released models, UD {', '.join(ud)}, {len(rows)} treebanks (every treebank with
training data). Input is the raw test text (`*-ud-test.txt`): the models do their own sentence splitting and
tokenization, so segmentation errors count in every metric. Scored with the official CoNLL 2018 shared task script
(F1, %). One model per treebank, trained on that treebank's training data only; checkpoints were selected on dev."""
NOTES = """- **Coptic** (cop_scriptorium, cop_bohairic): the base encoder (XLM-R) does not know the Coptic script, so the
  scores there are low.
- Treebanks with very little training data (a few dozen sentences) score accordingly; the train size is in the table.
- A table you can search and sort: [results.html](results.html) (open it in a browser); data: [results.tsv](results.tsv)."""
with open(os.path.join(a.out, "RESULTS.md"), "w", encoding="utf-8") as f:
    print(f"# Results\n\n{INTRO}\n\n{NOTES}\n", file=f)
    head = ["Treebank", "Language", "Train sent."] + list(METRICS)
    print("| " + " | ".join(head) + " |", file=f)
    print("|" + "|".join([":--", ":--", "--:"] + ["--:"] * len(METRICS)) + "|", file=f)
    print("| **mean** | | | " + " | ".join(f"**{mean[k]:.2f}**" for k in METRICS) + " |", file=f)
    for r in rows:
        print(f"| {r['code']} | {r['language']} {r['treebank']} | {r['train']:,} | "
              + " | ".join(f"{r[k]:.2f}" for k in METRICS) + " |", file=f)

# ---- HTML ---------------------------------------------------------------------------------------------------------
data = json.dumps([[r["code"], r["language"], r["treebank"], r["train"]] + [r[k] for k in METRICS] for r in rows],
                  ensure_ascii=False)
page = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>udmono results, UD __UD__</title>
<style>
  :root { --fg: #1d1d1f; --muted: #6e6e73; --bg: #fff; --line: #e5e5ea; --head: #f5f5f7; --hi: #eef3fb;
          --accent: #2456a6; }
  @media (prefers-color-scheme: dark) {
    :root { --fg: #e8e8ed; --muted: #a1a1a6; --bg: #161617; --line: #2c2c2e; --head: #1f1f21; --hi: #1c2533;
            --accent: #8ab4f8; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 32px 24px 48px; background: var(--bg); color: var(--fg);
         font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 1400px; margin: 0 auto; }
  h1 { font-size: 22px; font-weight: 600; margin: 0 0 8px; }
  p { color: var(--muted); max-width: 900px; margin: 0 0 16px; }
  .bar { display: flex; gap: 16px; align-items: center; margin: 20px 0 12px; flex-wrap: wrap; }
  input { font: inherit; padding: 8px 12px; width: 320px; max-width: 100%; border: 1px solid var(--line);
          border-radius: 8px; background: var(--bg); color: var(--fg); }
  input:focus { outline: 2px solid var(--accent); outline-offset: -1px; }
  .count { color: var(--muted); }
  .wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; }
  table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
  th, td { padding: 6px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
  th { position: sticky; top: 0; background: var(--head); font-weight: 600; text-align: right; cursor: pointer;
       user-select: none; }
  th.l, td.l { text-align: left; }
  td { text-align: right; }
  th:hover { color: var(--accent); }
  th .arrow { display: inline-block; width: 1em; color: var(--accent); }
  td.sorted { background: var(--hi); }
  tr.mean td { font-weight: 600; border-bottom: 2px solid var(--line); }
  tbody tr:hover td { background: var(--hi); }
  td.code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; }
  .muted { color: var(--muted); }
  footer { margin-top: 16px; color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<main>
<h1>udmono: test scores, UD __UD__</h1>
<p>__INTRO__</p>
<div class="bar">
  <input id="q" type="search" placeholder="Filter: language, treebank or code (e.g. finnish, tdt, fi_)" autofocus>
  <span class="count" id="count"></span>
</div>
<div class="wrap"><table>
  <thead><tr id="head"></tr></thead>
  <tbody id="body"></tbody>
</table></div>
<footer>Click a column header to sort; click again to reverse. The mean row is the macro-average over the rows
shown. Coptic: the base encoder does not know the script, so its scores are low.</footer>
</main>
<script>
const METRICS = __METRICS__;
const COLS = [["code", "Code", "l"], ["language", "Language", "l"], ["treebank", "Treebank", "l"],
              ["train", "Train sent.", ""]].concat(METRICS.map(m => [m, m, ""]));
const ROWS = __DATA__.map(r => Object.fromEntries(COLS.map((c, i) => [c[0], r[i]])));
let sortKey = null, sortDir = 1;
const fmt = (k, v) => k === "train" ? v.toLocaleString("en") : typeof v === "number" ? v.toFixed(2) : v;
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

function render() {
  const q = document.getElementById("q").value.trim().toLowerCase();
  let rows = ROWS.filter(r => !q || (r.code + " " + r.language + " " + r.treebank).toLowerCase().includes(q));
  if (sortKey) rows = rows.slice().sort((a, b) =>
    (typeof a[sortKey] === "number" ? a[sortKey] - b[sortKey] : String(a[sortKey]).localeCompare(b[sortKey]))
    * sortDir);
  document.getElementById("head").innerHTML = COLS.map(([k, label, cls]) =>
    `<th class="${cls}" data-k="${k}">${label}<span class="arrow">${k === sortKey ? (sortDir > 0 ? "▲" : "▼") : ""}`
    + `</span></th>`).join("");
  const cell = (r, [k, , cls]) => `<td class="${cls}${k === sortKey ? " sorted" : ""}${k === "code" ? " code" : ""}">`
    + `${esc(fmt(k, r[k]))}</td>`;
  let out = "";
  if (rows.length) {
    const mean = {code: "mean", language: "", treebank: "", train: ""};
    METRICS.forEach(m => mean[m] = rows.reduce((s, r) => s + r[m], 0) / rows.length);
    out += `<tr class="mean">` + COLS.map(c => c[0] === "train" ? `<td></td>` : cell(mean, c)).join("") + `</tr>`;
  }
  out += rows.map(r => "<tr>" + COLS.map(c => cell(r, c)).join("") + "</tr>").join("");
  document.getElementById("body").innerHTML = out
    || `<tr><td class="l muted" colspan="${COLS.length}">No treebank matches.</td></tr>`;
  document.getElementById("count").textContent = `${rows.length} of ${ROWS.length} treebanks`;
}
document.getElementById("q").addEventListener("input", render);
document.getElementById("head").addEventListener("click", e => {
  const th = e.target.closest("th");
  if (!th) return;
  const k = th.dataset.k;
  if (sortKey === k) sortDir = -sortDir;
  else { sortKey = k; sortDir = COLS.find(c => c[0] === k)[2] === "l" ? 1 : -1; }  // numbers: best first
  render();
});
render();
</script>
</body>
</html>
"""
page = (page.replace("__UD__", ", ".join(ud)).replace("__INTRO__", html.escape(" ".join(INTRO.split()))
        .replace("`", "")).replace("__METRICS__", json.dumps(list(METRICS))).replace("__DATA__", data))
with open(os.path.join(a.out, "results.html"), "w", encoding="utf-8") as f:
    f.write(page)
print(f"{len(rows)} treebanks -> {a.out}/results.tsv, RESULTS.md, results.html", file=sys.stderr)
