#!/bin/bash
#SBATCH --job-name=udmono_m15par
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=1-15
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/segmenter
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# Parser (main recipe: per-token, EMA), seed 1, gold tokens, for the 15 treebanks in roihu/multi15.txt (UD 2.5).
# REG: extra recipe flags, set once the fi_tdt regularization test (job 3074313) is decided.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.5/ud-treebanks-v2.5
REG="__REG__"
read -r TB CODE < <(grep -v '^#' roihu/multi15.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
OUT=$BASE/runs/xlm-roberta-large/${CODE}_parser_s1
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tb=$CODE reg='$REG' job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
python -m udmono.train --encoder FacebookAI/xlm-roberta-large --seed 1 $REG \
  --train $R/$TB/$CODE-ud-train.conllu --dev $R/$TB/$CODE-ud-dev.conllu --test $R/$TB/$CODE-ud-test.conllu --out $OUT
