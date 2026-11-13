#!/bin/bash
#SBATCH --job-name=udmono_ema
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --array=1-4
#SBATCH --dependency=afterok:3069667
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/ema
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# Per-token recipe + EMA (0.999, scored alongside live weights at every eval) + task-gradient cosine logging.
# fi_tdt / fr_gsd x seeds 1, 2; compare live vs EMA in the same run, and live against <tb>_pertoken_s<seed>.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
ENCODER=FacebookAI/xlm-roberta-large
case $SLURM_ARRAY_TASK_ID in
  1) TB=UD_Finnish-TDT; CODE=fi_tdt; SEED=1 ;;
  2) TB=UD_Finnish-TDT; CODE=fi_tdt; SEED=2 ;;
  3) TB=UD_French-GSD;  CODE=fr_gsd; SEED=1 ;;
  4) TB=UD_French-GSD;  CODE=fr_gsd; SEED=2 ;;
esac
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
D=$BASE/data/$TB
OUT=$BASE/runs/$(basename $ENCODER)/${CODE}_ema_s$SEED
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tb=$CODE seed=$SEED job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
python -m udmono.train --encoder $ENCODER --seed $SEED \
  --train $D/$CODE-ud-train.conllu --dev $D/$CODE-ud-dev.conllu --test $D/$CODE-ud-test.conllu --out $OUT
