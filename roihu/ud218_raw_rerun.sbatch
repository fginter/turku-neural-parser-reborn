#!/bin/bash
#SBATCH --job-name=udmono_u218raw
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=15,23-27
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/final
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# RERUN (tasks dropped by Slurm on 2026-11-14) of ud218_raw.sbatch. Raw text -> segmenter -> parser -> conll18 eval, on dev (for decisions) and test (final external check vs
# Trankit only), for the 28 treebanks in roihu/ud218_28.txt.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.18/ud-treebanks-v2.18
RUNS=$BASE/runs/xlm-roberta-large
read -r TB CODE < <(grep -v '^#' /scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/roihu/ud218_28.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
OUT=$RUNS/${CODE}_ud218_raw
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tb=$CODE node=$(hostname) start=$(date '+%F %T')"
for SPLIT in dev test; do
  grep "FINAL $SPLIT" $RUNS/${CODE}_ud218_parser/train.log | sed "s/^/GOLD-TOK $SPLIT parser: /" || true
  grep "FINAL dev" $RUNS/${CODE}_ud218_seg/seg_train.log | sed "s/^/SEG /" || true
  python -m udmono.pipeline --seg $RUNS/${CODE}_ud218_seg --parser $RUNS/${CODE}_ud218_parser \
    --input $R/$TB/$CODE-ud-$SPLIT.txt --output $OUT/$SPLIT.raw.conllu --gold $R/$TB/$CODE-ud-$SPLIT.conllu 2>&1 \
    | sed "s/^RAW /RAW $SPLIT /"
done
