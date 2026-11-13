#!/bin/bash
#SBATCH --job-name=udmono_btest
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --array=3
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=logs/%x_%A_%a.out
# Gate for exp_nov13: per branch worktree, MST test + tiny-encoder overfit (tests/run_tests.sh), then an
# XLM-R-large overfit on 50 French-GSD sentences (many MWTs, exercises the two-pass path); fails unless that
# reaches LAS >= 98 and Words >= 99.5.  sbatch roihu/branch_test.sbatch
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
case $SLURM_ARRAY_TASK_ID in
  1) WT=parser-heads ;;
  2) WT=two-pass ;;
  3) WT=per-token ;;
esac
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
cd $BASE/wt/$WT
echo "=== $WT $(git rev-parse --short HEAD) node=$(hostname)"
TB=$BASE/data/UD_French-GSD
TMPD=$(mktemp -d)
# tests/run_tests.sh, with its /tmp paths made private to this task
python tests/test_mst.py
python tests/make_tiny_encoder.py $TMPD/tiny $TB/fr_gsd-ud-train.conllu
python -m udmono.train --encoder $TMPD/tiny --train $TB/fr_gsd-ud-train.conllu --dev x --out $TMPD/overfit \
  --overfit 50 --lora-r 0 --lr-enc 1e-3 --max-steps 300 --eval-every 150 --batch-size 16
OUT=$BASE/runs/overfit/xlmr_large_fr_$WT
rm -rf $OUT
python -m udmono.train --encoder FacebookAI/xlm-roberta-large --train $TB/fr_gsd-ud-train.conllu --dev x \
  --out $OUT --overfit 50 --max-steps 300 --eval-every 150 --batch-size 16
grep "^FINAL dev" $OUT/train.log | awk '{for(i=3;i<=NF;i++){split($i,kv,"=");m[kv[1]]=kv[2]}
  ok = m["LAS"] >= 98 && m["Words"] >= 99.5; print (ok ? "OVERFIT PASS" : "OVERFIT FAIL"), $0; exit !ok}'
