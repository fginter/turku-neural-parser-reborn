#!/bin/bash
#SBATCH --job-name=udmono_breakdown
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=logs/%x_%j.out
# CPU-only parser error breakdown on fi_tdt dev (short, so it runs on the GPU test partition):
# XLM-R-large LoRA baseline, seeds 1 and 2.  sbatch roihu/breakdown.sbatch
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
G=$BASE/data/UD_Finnish-TDT/fi_tdt-ud-dev.conllu
for s in 1 2; do
  echo "######## fi_tdt dev, xlm-roberta-large LoRA seed $s"
  python tests/breakdown.py $G $BASE/runs/xlm-roberta-large/fi_tdt_lora_s$s/dev.pred.conllu --encoder FacebookAI/xlm-roberta-large
done
