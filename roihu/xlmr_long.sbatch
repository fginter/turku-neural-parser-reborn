#!/bin/bash
#SBATCH --job-name=udmono_xll
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=1-3
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=logs/%x_%A_%a.out
# fi_tdt, XLM-R-large + LoRA: does per-task layer mix keep gaining with longer training? Follows 3042993
# (ptm at 10k steps lost 0.2 sel; ptm at 20k looked better than shared at 20k).  sbatch roihu/xlmr_long.sbatch
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
ENCODER=FacebookAI/xlm-roberta-large
case $SLURM_ARRAY_TASK_ID in
  1) TAG=ptm_steps30k_s1; ARGS="--seed 1 --per-task-mix --max-steps 30000" ;;
  2) TAG=steps30k_s1;     ARGS="--seed 1 --max-steps 30000" ;;
  3) TAG=ptm_steps20k_s2; ARGS="--seed 2 --per-task-mix --max-steps 20000" ;;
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
