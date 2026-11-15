"""Speed table, UD 2.18 test raw text: udmono vs Stanza configs, tokens/s excluding model loading.
python3 tools/speed_table.py <stanza_summary.tsv> [ours-suffix=ud218_raw] [treebank-list] [gpu-log-glob]
udmono GPU numbers come from the raw-run logs (default logs/udmono_u218raw_*.out; the release build: logs/udmono_r40_*.out, line "TIME load=.. | parse=..s (N tok/s"
before "RAW test"); CPU numbers from logs/udmono_u218cpu_*.out (same format). Stanza numbers from the TSV of
tools/stanza_log.py. Same input text, same GH200 node type; CPU = 8 threads on the node's Grace CPU."""
import csv
import glob
import re
import sys

summary = sys.argv[1]
lst = sys.argv[3] if len(sys.argv) > 3 else "roihu/ud218_28.txt"
codes = [l.split()[1] for l in open(lst) if l.strip() and not l.startswith("#")]


def ours(pattern):
    """{code: tok/s} from udmono pipeline logs: the TIME line preceding the 'RAW test' line."""
    out = {}
    for f in glob.glob(pattern):
        code, last = None, None
        for line in open(f, encoding="utf-8", errors="replace"):
            m = re.search(r" tb=(\S+)", line)
            if line.startswith("===") and m:
                code = m.group(1)
            if line.startswith("TIME"):
                last = re.search(r"parse=([\d.]+)s \((\d+) tok/s", line)
            if line.startswith("RAW test") and code and last:
                out[code] = int(last.group(2))
    return out


st = {}
for r in csv.DictReader(open(summary, encoding="utf-8"), delimiter="\t"):
    st[(r["config"], r["code"])] = r
gpu, cpu = ours(sys.argv[4] if len(sys.argv) > 4 else "logs/udmono_u218raw_*.out"), ours("logs/udmono_u218cpu_*.out")
cfgs = ["default", "default_accurate", "tb"]


def cell(cfg, c):
    r = st.get((cfg, c))
    return f"{int(r['tok_per_s'])}" if r else "—"


print("Tokens/s on UD 2.18 test raw text, excluding model loading (GH200; CPU = 8 Grace threads).\n")
print("| TB | udmono GPU | Stanza default GPU | Stanza accurate GPU | Stanza tb GPU | Stanza tb transformer |")
print("|---|---|---|---|---|---|")
for c in codes:
    tr = st.get(("tb", c), {}).get("transformers", "—")
    print(f"| {c} | {gpu.get(c, '—')} | " + " | ".join(cell(k, c) for k in cfgs) + f" | {tr} |")
rows = [c for c in codes if ("tb-cpu", c) in st or c in cpu]
if rows:
    print("\n| TB (CPU) | udmono CPU | Stanza default CPU | Stanza accurate CPU | Stanza tb CPU |")
    print("|---|---|---|---|---|")
    for c in rows:
        print(f"| {c} | {cpu.get(c, '—')} | " + " | ".join(cell(k + "-cpu", c) for k in cfgs) + " |")
