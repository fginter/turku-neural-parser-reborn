#!/bin/bash
#SBATCH --job-name=udmono_gate_release
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Release gate (~70 min): before a model release or a change to the pack format. roihu/gate.sbatch (the per-merge
# gate), then over the whole pack collection $PACKS (default: the release being prepared, $BASE/packs/ud2.18-v2):
#  6) tests/test_package.py
#  7) all packs load into one Pipeline and parse a sentence each (~35 min: ~20 GB of adapters from Lustre)
# Prints RELEASE GATE PASS only if everything passes.
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
UD=$BASE/data/ud-2.18/prep
export PACKS=${PACKS:-$BASE/packs/ud2.18-v2}
OUT=$BASE/runs/gate/$SLURM_JOB_ID
ok=1
fail() { echo "FAIL: $*"; ok=0; }
bash roihu/gate.sbatch | tee $BASE/runs/gate/$SLURM_JOB_ID.gate.log
grep -q "^GATE PASS" $BASE/runs/gate/$SLURM_JOB_ID.gate.log || fail "per-merge gate"
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false

echo "--- 6. package"
python tests/test_package.py --models $PACKS --ud $UD > $OUT/test_package.log 2>&1 || fail test_package
grep -E "^(FAIL|WARN)" $OUT/test_package.log; tail -1 $OUT/test_package.log

echo "--- 7. all packs"
python - <<'PY' || fail "all packs"
import os, time, torch
from udmono.api import Pipeline
t = time.time()
nlp = Pipeline(models=os.environ["PACKS"])
codes = sorted(nlp.available)
nlp.load(*codes)
print(f"ALL {len(codes)} packs loaded in {time.time() - t:.0f}s, GPU mem {torch.cuda.memory_allocated() / 2**30:.2f}GB")
bad = [c for c in codes if not nlp("Test.", treebank=c).conllu.strip()]
assert not bad, bad
print("ALL smoke OK")
PY

[ $ok = 1 ] && echo "RELEASE GATE PASS" || echo "RELEASE GATE FAIL"
