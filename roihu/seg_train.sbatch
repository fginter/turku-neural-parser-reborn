#!/bin/bash
#SBATCH --job-name=udmono_seg
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=1-3
#SBATCH --dependency=afterok:3063820
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/segmenter
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# Segmenter (seg LoRA adapter + char conv head) on UD 2.5 release .txt, selected on dev .txt Tokens/Sentences.
# Gated on the smoke test.  sbatch roihu/seg_train.sbatch
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.5/ud-treebanks-v2.5
case $SLURM_ARRAY_TASK_ID in
  1) TB=UD_Finnish-TDT; CODE=fi_tdt ;;
  2) TB=UD_English-EWT; CODE=en_ewt ;;
  3) TB=UD_French-GSD;  CODE=fr_gsd ;;
esac
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
OUT=$BASE/runs/xlm-roberta-large/${CODE}_seg_s1
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tb=$CODE job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
python -m udmono.seg_train --encoder FacebookAI/xlm-roberta-large \
  --train $R/$TB/$CODE-ud-train.conllu --dev $R/$TB/$CODE-ud-dev.conllu --out $OUT --seed 1
