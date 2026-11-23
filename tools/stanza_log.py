"""Summarize a Stanza job log (roihu/stanza/run_ud218.sbatch) as a TSV, one row per (config, treebank):
config, code, package used, transformer(s) used by any processor, load s, run s, chars, tokens, tok/s, chars/s,
per-processor seconds, peak GPU memory, and the conll18 scores.
python3 tools/stanza_log.py logs/stanza_ud218_<job>.out > stanza_summary.tsv"""
import re
import sys

PROCS = ["tokenize", "mwt", "pos", "lemma", "depparse"]
METRICS = ["Tokens", "Sentences", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS",
           "MLAS", "BLEX"]


def parse(path):
    rows, cur = [], None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"^--- (\S+) (\S+) ", line)
        if m:
            cur = {"config": m.group(1), "code": m.group(2), "transformers": set(), "fallback": False}
            rows.append(cur)
            continue
        if cur is None or not line.startswith("STANZA"):
            continue
        if "FALLBACK" in line:
            cur["fallback"] = True
        m = re.search(r"package_used=(\S+)", line)
        if m:
            cur["package"] = m.group(1) if not line.split("package_used=")[1].startswith("{") else "treebank"
        m = re.search(r": (\w+) model=\S+ transformer=(\S+)", line)
        if m and m.group(2) != "none":
            cur["transformers"].add(m.group(2))
        m = re.search(r"STANZA-TIME \S+: load=([\d.]+)s", line)
        if m:
            cur["load"] = float(m.group(1))
        m = re.search(r"STANZA-TIME \S+ test: chars=(\d+) sents=(\d+) tokens=(\d+) words=(\d+) run=([\d.]+)s", line)
        if m:
            cur.update(chars=int(m.group(1)), tokens=int(m.group(3)), run=float(m.group(5)))
            # rates as logged (from the unrounded time): recomputing them from run=, which is rounded to 0.1 s,
            # is off by up to ~1.5% on short runs
            r = re.search(r"\((\d+) tok/s, (\d+) chars/s\)", line)
            if r:
                cur.update(tok_s=int(r.group(1)), chars_s=int(r.group(2)))
            for p in PROCS:
                t = re.search(rf" {p}=([\d.]+)s", line)
                cur[p] = float(t.group(1)) if t else 0.0
            g = re.search(r"peak_gpu_mem=([\d.]+)GB", line)
            cur["gpu_mem"] = float(g.group(1)) if g else ""
        if line.startswith("STANZA-RAW"):
            for k, v in re.findall(r"(\w+)=([\d.]+)", line):
                cur[k] = float(v)
    return [r for r in rows if "run" in r]


if __name__ == "__main__":
    rows = parse(sys.argv[1])
    head = ["config", "code", "package", "fallback", "transformers", "load_s", "run_s", "chars", "tokens", "tok_per_s",
            "chars_per_s"] + [f"{p}_s" for p in PROCS] + ["gpu_mem_gb"] + METRICS
    print("\t".join(head))
    for r in rows:
        print("\t".join(str(x) for x in [
            r["config"], r["code"], r.get("package", ""), r["fallback"], ",".join(sorted(r["transformers"])) or "none",
            r.get("load", ""), r["run"], r["chars"], r["tokens"], r.get("tok_s", round(r["tokens"] / r["run"])),
            r.get("chars_s", round(r["chars"] / r["run"]))] + [r[p] for p in PROCS] + [r["gpu_mem"]] + [r.get(m, "") for m in METRICS]))
