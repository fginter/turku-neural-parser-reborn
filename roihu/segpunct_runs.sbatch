#!/bin/bash
#SBATCH --job-name=udmono_segpunct
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=1-14
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/seg-punct
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# Segmenter: conditional punctuation-drop augmentation ("new") vs always on ("base" = --punct-drop-max-rate 1.01),
# UD 2.5 dev Tokens/Sentences. Tasks from roihu/segpunct_runs.txt.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.5/ud-treebanks-v2.5
read -r VAR TB CODE SEED < <(grep -v '^#' roihu/segpunct_runs.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
if [ $VAR = new ]; then OUT=$BASE/runs/xlm-roberta-large/${CODE}_segpunct_s$SEED; X=""
else OUT=$BASE/runs/xlm-roberta-large/${CODE}_seg_s$SEED; X="--punct-drop-max-rate 1.01"; fi
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) var=$VAR tb=$CODE seed=$SEED job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
python -m udmono.seg_train --encoder FacebookAI/xlm-roberta-large --seed $SEED $X \
  --train $R/$TB/$CODE-ud-train.conllu --dev $R/$TB/$CODE-ud-dev.conllu --out $OUT
