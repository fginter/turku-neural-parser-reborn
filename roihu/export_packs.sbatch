#!/bin/bash
#SBATCH --job-name=udmono_export
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/api
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Release stage 1: export the 40 r218 models (roihu/release40.txt) as packs into $BASE/packs/r218, then the pack test
# (byte-identical to the run-directory pipeline, switching treebanks, CLI) on 5 of them: fi_tdt en_ewt ar_padt (MWT)
# ja_gsd zh_gsd (no spaces). Must print PACKS PASS. Then all 40 packs loaded in one Pipeline: load time and GPU memory.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname)"
UD=$BASE/data/ud-2.18/prep
bash tools/export_packs.sh roihu/release40.txt r218 $BASE/packs/r218 $UD
OUT=$(mktemp -d)
python tests/test_packs.py --runs $BASE/runs/xlm-roberta-large --ud $UD --suffix r218 --out $OUT \
  fi_tdt:UD_Finnish-TDT en_ewt:UD_English-EWT ar_padt:UD_Arabic-PADT ja_gsd:UD_Japanese-GSD zh_gsd:UD_Chinese-GSD
python - <<'PY'
import time, torch
from udmono.api import Pipeline
t = time.time()
nlp = Pipeline(models="/scratch/project_2000539/filip/tnpp-reborn/packs/r218")
codes = sorted(nlp.available)
nlp.load(*codes)
print(f"ALL {len(codes)} packs loaded in {time.time() - t:.0f}s, GPU mem {torch.cuda.memory_allocated() / 2**30:.2f}GB")
for c in codes:
    doc = nlp("Test.", treebank=c)
    assert doc.conllu.strip(), c
print("ALL smoke OK")
PY
