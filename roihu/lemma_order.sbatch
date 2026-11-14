#!/bin/bash
#SBATCH --job-name=udmono_lemord
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=1-3
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-order
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# Lemma decoder source order on fi_tdt UD 2.18 (final recipe, gold tokens, dev only):
#   1 = tags after chars (Universal Lemmatizer order) seed 1, 2 = same seed 2, 3 = baseline (tags first) seed 2.
# Baseline seed 1 = runs/xlm-roberta-large/fi_tdt_ud218_parser. Then the lemma probe (tests/lemma_probe.py).
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.18/ud-treebanks-v2.18/UD_Finnish-TDT
case $SLURM_ARRAY_TASK_ID in
  1) SEED=1; FLAG=--lemma-tags-after; NAME=fi_tdt_ud218_tagsafter_s1 ;;
  2) SEED=2; FLAG=--lemma-tags-after; NAME=fi_tdt_ud218_tagsafter_s2 ;;
  3) SEED=2; FLAG=; NAME=fi_tdt_ud218_parser_s2 ;;
esac
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
OUT=$BASE/runs/xlm-roberta-large/$NAME
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) run=$NAME node=$(hostname) start=$(date '+%F %T')"
python -m udmono.train --encoder FacebookAI/xlm-roberta-large --seed $SEED $FLAG \
  --train $R/fi_tdt-ud-train.conllu --dev $R/fi_tdt-ud-dev.conllu --out $OUT
python tests/lemma_probe.py $OUT
[ $SLURM_ARRAY_TASK_ID = 3 ] && { echo "--- probe baseline s1"; python tests/lemma_probe.py $BASE/runs/xlm-roberta-large/fi_tdt_ud218_parser; } || true
