#!/bin/bash
#SBATCH --job-name=trankit_all
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=1-180
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# Trankit outputs (raw text -> CoNLL-U) on UD 2.5 dev and test for paired significance tests against udmono.
# Tasks 1-90: xlm-roberta-large, 91-180: xlm-roberta-base; all 90 Trankit treebanks in roihu/trankit/treebanks_all.txt.
# Outputs: runs/trankit/<embedding>/<code>/{dev,test}.conllu. Test scores must match Trankit's published ones.
set -uo pipefail
export BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.5/ud-treebanks-v2.5
i=$(( (SLURM_ARRAY_TASK_ID - 1) % 90 + 1 ))
EMB=$([ $SLURM_ARRAY_TASK_ID -le 90 ] && echo xlm-roberta-large || echo xlm-roberta-base)
read -r TB CODE LANG < <(grep -v '^#' roihu/trankit/treebanks_all.txt | sed -n "${i}p")
module load python-pytorch
source $BASE/venv-trankit/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
OUT=$BASE/runs/trankit/$EMB/$CODE
mkdir -p $OUT
echo "=== $EMB $CODE ($LANG) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date '+%F %T')"
for SPLIT in dev test; do
  [ -f $R/$TB/$CODE-ud-$SPLIT.txt ] || { echo "no $SPLIT split"; continue; }
  python tools/run_trankit.py --lang $LANG --embedding $EMB --input $R/$TB/$CODE-ud-$SPLIT.txt \
    --output $OUT/$SPLIT.conllu --gold $R/$TB/$CODE-ud-$SPLIT.conllu | sed "s/^TRANKIT-RAW /TRANKIT-RAW $SPLIT /"
done
