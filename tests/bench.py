"""User-facing benchmark over model packs: load time, throughput and memory, on GPU or CPU.
python tests/bench.py --models PACK_ROOT --ud UD_ROOT [--device cpu] [--chars 50000] CODE:UD_DIR ...

Per treebank: time to load its pack into a Pipeline that already holds the base encoder (the first one also loads
the base), parse time and tokens/s on the first --chars characters of its test .txt (raw text in, after one small
warm-up parse), and memory: process peak RSS, and on GPU torch's peak allocated memory. Model loading is excluded
from tokens/s. Prints one BENCH line per treebank and a summary."""
import argparse
import os
import resource
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch

from udmono.api import Pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True)
ap.add_argument("--ud", required=True)
ap.add_argument("--device")
ap.add_argument("--chars", type=int, default=50000)
ap.add_argument("treebanks", nargs="+", help="code:UD_dir")
a = ap.parse_args()
dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
gpu = dev.startswith("cuda")


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KB on Linux


print(f"device {dev}, torch threads {torch.get_num_threads()}, torch {torch.__version__}", flush=True)
t0 = time.time()
nlp = Pipeline(models=a.models, device=dev)
print(f"catalog in {time.time() - t0:.1f}s", flush=True)
rows = []
for spec in a.treebanks:
    code, d = spec.split(":")
    text = open(os.path.join(a.ud, d, f"{code}-ud-test.txt"), encoding="utf-8").read()[:a.chars]
    t1 = time.time()
    nlp.load(code)
    t_load = time.time() - t1
    nlp(text[:200], treebank=code)  # warm-up
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t2 = time.time()
    doc = nlp(text, treebank=code)
    if gpu:
        torch.cuda.synchronize()
    t_parse = time.time() - t2
    ntok = sum(len(s.tokens) for s in doc)
    mem = f"gpu_peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GB " if gpu else ""
    print(f"BENCH {code} load={t_load:.1f}s parse={t_parse:.1f}s tokens={ntok} tok/s={ntok / t_parse:.0f} "
          f"chars/s={len(text) / t_parse:.0f} {mem}rss_peak={rss_gb():.2f}GB", flush=True)
    rows.append((code, t_load, ntok / t_parse))
print(f"SUMMARY {dev}: {len(rows)} treebanks loaded together, total {time.time() - t0:.0f}s; first load (with base) "
      f"{rows[0][1]:.1f}s, later loads {sum(r[1] for r in rows[1:]) / max(len(rows) - 1, 1):.1f}s each; "
      f"tok/s median {sorted(r[2] for r in rows)[len(rows) // 2]:.0f}; "
      + (f"GPU allocated now {torch.cuda.memory_allocated() / 2**30:.2f}GB; " if gpu else "")
      + f"process peak RSS {rss_gb():.2f}GB", flush=True)
