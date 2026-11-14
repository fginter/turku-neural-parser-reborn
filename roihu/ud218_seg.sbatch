#!/bin/bash
#SBATCH --job-name=udmono_u218seg
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=1-28
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/final
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# Final-recipe segmenter (conditional punctuation drop), seed 1, for the 28 treebanks in roihu/ud218_28.txt (UD 2.18, from GitHub r2.18 tags; see roihu/setup_ud218_github.sh).
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.18/ud-treebanks-v2.18
read -r TB CODE < <(grep -v '^#' /scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/roihu/ud218_28.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
OUT=$BASE/runs/xlm-roberta-large/${CODE}_ud218_seg
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tb=$CODE job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
python -m udmono.seg_train --encoder FacebookAI/xlm-roberta-large \
  --train $R/$TB/$CODE-ud-train.conllu --dev $R/$TB/$CODE-ud-dev.conllu --out $OUT --seed 1
