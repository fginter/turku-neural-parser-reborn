#!/bin/bash
#SBATCH --job-name=udmono_reg
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=1-3
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/regularize
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# fi_tdt: one textbook regularized variant (subword masking 0.15, head dropout 0.33, label smoothing 0.1) vs the
# EMA recipe (fi_tdt_ema_s{1,2}: EMA dev sel 90.76/90.75). Task 3 = recipe baseline s1 with train curves only.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
ENCODER=FacebookAI/xlm-roberta-large
REG="--sub-mask 0.15 --head-dropout 0.33 --label-smoothing 0.1"
case $SLURM_ARRAY_TASK_ID in
  1) TAG=reg_s1;         ARGS="--seed 1 $REG" ;;
  2) TAG=reg_s2;         ARGS="--seed 2 $REG" ;;
  3) TAG=emacurve_s1;    ARGS="--seed 1" ;;
esac
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
D=$BASE/data/UD_Finnish-TDT
OUT=$BASE/runs/$(basename $ENCODER)/fi_tdt_$TAG
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tag=$TAG args=$ARGS job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
python -m udmono.train --encoder $ENCODER --train-eval 1000 $ARGS \
  --train $D/fi_tdt-ud-train.conllu --dev $D/fi_tdt-ud-dev.conllu --test $D/fi_tdt-ud-test.conllu --out $OUT
