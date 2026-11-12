#!/bin/bash
#SBATCH --job-name=udmono_overfit
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=logs/%x_%j.out
# Overfit sanity check with a real encoder and the frozen recipe (LoRA, default lrs): train and eval on the
# first 50 fi_tdt train sentences.  sbatch roihu/overfit.sbatch
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
ENCODER=${ENCODER:-FacebookAI/xlm-roberta-large}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
OUT=$BASE/runs/overfit/$(basename $ENCODER)
echo "=== encoder=$ENCODER job=$SLURM_JOB_ID node=$(hostname) out=$OUT"
python -m udmono.train --encoder $ENCODER --train $BASE/data/UD_Finnish-TDT/fi_tdt-ud-train.conllu --dev x \
  --out $OUT --overfit 50 --max-steps 300 --eval-every 150 --batch-size 16
