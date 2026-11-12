#!/bin/bash
#SBATCH --job-name=udmono_fi
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=1-6
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=logs/%x_%A_%a.out
# fi_tdt encoder/seed/fine-tuning comparison (2026-11-12 overnight batch).  sbatch roihu/overnight.sbatch
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
case $SLURM_ARRAY_TASK_ID in
  1) ENCODER=FacebookAI/xlm-roberta-large; TAG=lora_s1; ARGS="--seed 1" ;;
  2) ENCODER=FacebookAI/xlm-roberta-large; TAG=lora_s2; ARGS="--seed 2" ;;
  3) ENCODER=jhu-clsp/mmBERT-base;         TAG=lora_s2; ARGS="--seed 2" ;;
  4) ENCODER=jhu-clsp/mmBERT-base;         TAG=fullft_s1; ARGS="--seed 1 --lora-r 0" ;;
  5) ENCODER=FacebookAI/xlm-roberta-base;  TAG=lora_s1; ARGS="--seed 1" ;;
  6) ENCODER=FacebookAI/xlm-roberta-large; TAG=fullft_s1; ARGS="--seed 1 --lora-r 0" ;;
esac
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
D=$BASE/data/UD_Finnish-TDT
OUT=$BASE/runs/$(basename $ENCODER)/fi_tdt_$TAG
mkdir -p $OUT
echo "=== encoder=$ENCODER tag=$TAG args=$ARGS job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m udmono.train --encoder $ENCODER \
  --train $D/fi_tdt-ud-train.conllu --dev $D/fi_tdt-ud-dev.conllu --test $D/fi_tdt-ud-test.conllu \
  --out $OUT $ARGS
