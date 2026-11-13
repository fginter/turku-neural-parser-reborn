#!/bin/bash
#SBATCH --job-name=udmono_pt_en
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/segmenter
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# en_ewt parser with per-token tokenization (main recipe), for the raw-text pipeline.  sbatch roihu/pertoken_en.sbatch
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
D=$BASE/data/UD_English-EWT
OUT=$BASE/runs/xlm-roberta-large/en_ewt_pertoken_s1
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
python -m udmono.train --encoder FacebookAI/xlm-roberta-large \
  --train $D/en_ewt-ud-train.conllu --dev $D/en_ewt-ud-dev.conllu --test $D/en_ewt-ud-test.conllu --out $OUT --seed 1
