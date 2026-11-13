#!/bin/bash
#SBATCH --job-name=udmono_segsmoke
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/segmenter
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Segmenter smoke test: gold round trip (decode) + 40 training steps on fr_gsd with two dev evals and reload.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.5/ud-treebanks-v2.5
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname)"
python tests/test_segment.py $R/UD_French-GSD $R/UD_Chinese-GSD
OUT=$(mktemp -d)
python -m udmono.seg_train --encoder FacebookAI/xlm-roberta-large \
  --train $R/UD_French-GSD/fr_gsd-ud-train.conllu --dev $R/UD_French-GSD/fr_gsd-ud-dev.conllu \
  --out $OUT --max-steps 40 --eval-every 20
echo SMOKE PASS
