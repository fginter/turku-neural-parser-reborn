#!/bin/bash
#SBATCH --job-name=udmono_ematest
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/ema
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Gate for ema_runs: MST test, tiny-encoder overfit, XLM-R-large overfit on 50 French-GSD sentences with EMA and
# gradient diagnostics on; fails unless LAS >= 98 and Words >= 99.5 and GRAD/EVAL-EMA lines appear.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname)"
TB=$BASE/data/UD_French-GSD
TMPD=$(mktemp -d)
python tests/test_mst.py
python tests/make_tiny_encoder.py $TMPD/tiny $TB/fr_gsd-ud-train.conllu
python -m udmono.train --encoder $TMPD/tiny --train $TB/fr_gsd-ud-train.conllu --dev x --out $TMPD/overfit \
  --overfit 50 --lora-r 0 --lr-enc 1e-3 --max-steps 300 --eval-every 150 --batch-size 16
OUT=$TMPD/xl
python -m udmono.train --encoder FacebookAI/xlm-roberta-large --train $TB/fr_gsd-ud-train.conllu --dev x \
  --out $OUT --overfit 50 --max-steps 300 --eval-every 150 --batch-size 16 --eval-live --grad-diag-every 50
grep -q "^GRAD step" $OUT/train.log && grep -q "^EVAL-EMA" $OUT/train.log
grep "^FINAL dev" $OUT/train.log | awk '{for(i=3;i<=NF;i++){split($i,kv,"=");m[kv[1]]=kv[2]}
  ok = m["LAS"] >= 98 && m["Words"] >= 99.5; print (ok ? "OVERFIT PASS" : "OVERFIT FAIL"), $0; exit !ok}'
