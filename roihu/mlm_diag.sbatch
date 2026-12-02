#!/bin/bash
#SBATCH --job-name=udmono_mlm_diag
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-topk
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-topk/logs/%x_%j.out
# Can plain XLM-R's MLM head pick the right lemma among the decoder's close candidates? (tools/mlm_diag.py)
# Input: the fi_tdt top-K file of roihu/lemma_topk.sbatch.
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
D=$BASE/data/ud-2.18/prep/UD_Finnish-TDT
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
python tools/mlm_diag.py --topk $BASE/runs/lemma_topk/fi_tdt/orig.tsv --dev $D/fi_tdt-ud-dev.conllu --window 3 2>&1 \
  | grep --line-buffered -vE "flash-attn|Loading weights"
echo "rc=${PIPESTATUS[0]}"
echo "=== done $(date '+%F %T')"
