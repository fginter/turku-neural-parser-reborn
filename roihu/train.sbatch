#!/bin/bash
#SBATCH --job-name=udmono
#SBATCH --account=project_2000539
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=1-3
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=logs/%x_%A_%a.out
# Usage (after roihu/setup.sh; logs/ must exist):  sbatch roihu/train.sbatch
# Extra args are passed to udmono.train, e.g.  sbatch roihu/train.sbatch --lora-r 0
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
ENCODER=${ENCODER:-jhu-clsp/mmBERT-base}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
read -r TB CODE < <(sed -n "${SLURM_ARRAY_TASK_ID}p" roihu/treebanks.txt)
D=$BASE/data/$TB
OUT=$BASE/runs/$(basename $ENCODER)/$CODE
mkdir -p $OUT
echo "=== treebank=$TB code=$CODE encoder=$ENCODER job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
echo "=== out=$OUT extra_args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m udmono.train --encoder $ENCODER \
  --train $D/$CODE-ud-train.conllu --dev $D/$CODE-ud-dev.conllu --test $D/$CODE-ud-test.conllu \
  --out $OUT "$@"
