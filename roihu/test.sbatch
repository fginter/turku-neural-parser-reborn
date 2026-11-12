#!/bin/bash
#SBATCH --job-name=udmono_test
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=logs/%x_%j.out
# Smoke tests on a GPU node (login nodes are too slow): MST + tiny-encoder overfit (shared and per-task layer
# mix) + loading a model saved by an older code version.  sbatch roihu/test.sbatch
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
TB=$BASE/data/UD_French-GSD
bash tests/run_tests.sh $TB
echo "=== overfit with --per-task-mix"
python -m udmono.train --encoder /tmp/udmono_tiny --train $TB/fr_gsd-ud-train.conllu --dev x --out /tmp/udmono_overfit_ptm \
  --overfit 50 --lora-r 0 --lr-enc 1e-3 --max-steps 300 --eval-every 150 --batch-size 16 --per-task-mix
echo "=== load old checkpoint"
python -c "
from udmono.train import load_model
m, _ = load_model('$BASE/runs/mmBERT-base/fi_tdt_3035121', 'cuda')
print('loaded old checkpoint, mix groups:', list(m.mix.keys()))
"
