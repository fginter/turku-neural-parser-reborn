#!/bin/bash
#SBATCH --job-name=udmono_lemordL
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=1-5
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-order
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# Lemma tags-after (Universal Lemmatizer order) on 5 more treebanks, UD 2.18, final recipe, seed 1, dev only.
# Compare FINAL dev with the seed-1 baselines runs/xlm-roberta-large/<code>_ud218_parser/train.log.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.18/ud-treebanks-v2.18
read -r TB CODE < <(grep -v '^#' roihu/lemma_order_langs.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
OUT=$BASE/runs/xlm-roberta-large/${CODE}_ud218_tagsafter_s1
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tb=$CODE node=$(hostname) start=$(date '+%F %T')"
python -m udmono.train --encoder FacebookAI/xlm-roberta-large --seed 1 --lemma-tags-after \
  --train $R/$TB/$CODE-ud-train.conllu --dev $R/$TB/$CODE-ud-dev.conllu --out $OUT
