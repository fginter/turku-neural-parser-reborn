#!/bin/bash
#SBATCH --job-name=udmono_fb
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=1-12
#SBATCH --dependency=afterok:__GATE__
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/feats-bundle
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# FEATS head: whole-bundle vs factored, current recipe otherwise (per-token, EMA, regularization), UD 2.5 dev.
# Tasks from roihu/fb_runs.txt. Decide on dev UFeats/MLAS (and no loss in LAS/Lemmas) only.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.5/ud-treebanks-v2.5
read -r MODE TB CODE SEED < <(grep -v '^#' roihu/fb_runs.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
TAG=$([ $MODE = bundle ] && echo fbundle || echo ffact)
OUT=$BASE/runs/xlm-roberta-large/${CODE}_${TAG}_s$SEED
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) mode=$MODE tb=$CODE seed=$SEED job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
python -m udmono.train --encoder FacebookAI/xlm-roberta-large --seed $SEED --feats-mode $MODE \
  --train $R/$TB/$CODE-ud-train.conllu --dev $R/$TB/$CODE-ud-dev.conllu --out $OUT
