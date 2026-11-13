#!/bin/bash
#SBATCH --job-name=trankit_all
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Trankit outputs (raw text -> CoNLL-U) on UD 2.5 dev (where present) and test, for all 90 Trankit treebanks in
# roihu/trankit/treebanks_all.txt, xlm-roberta-large then xlm-roberta-base, in ONE job (one model load per
# treebank). Resumable: a treebank whose outputs exist is skipped; a failing treebank is logged and skipped.
# Outputs: runs/trankit/<embedding>/<code>/{dev,test}.conllu. Test scores must match Trankit's published ones.
set -uo pipefail
export BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.5/ud-treebanks-v2.5
module load python-pytorch
source $BASE/venv-trankit/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== job=$SLURM_JOB_ID node=$(hostname) start=$(date '+%F %T')"
for EMB in xlm-roberta-large xlm-roberta-base; do
  grep -v '^#' roihu/trankit/treebanks_all.txt | while read -r TB CODE LANG; do
    OUT=$BASE/runs/trankit/$EMB/$CODE
    ARGS=()
    for SPLIT in dev test; do
      [ -f $R/$TB/$CODE-ud-$SPLIT.txt ] || continue
      [ -s $OUT/$SPLIT.conllu ] && continue
      ARGS+=(--input $R/$TB/$CODE-ud-$SPLIT.txt --output $OUT/$SPLIT.conllu --gold $R/$TB/$CODE-ud-$SPLIT.conllu --tag $SPLIT)
    done
    [ ${#ARGS[@]} -eq 0 ] && { echo "SKIP $EMB $CODE (done)"; continue; }
    mkdir -p $OUT
    echo "--- $EMB $CODE ($LANG) $(date '+%T')"
    python tools/run_trankit.py --lang $LANG --embedding $EMB "${ARGS[@]}" < /dev/null 2>&1 \
      | grep -E "^(TRANKIT|fetched)|Error|error" || true
    [ -s $OUT/test.conllu ] || echo "FAILED $EMB $CODE"
  done
done
echo "=== done $(date '+%F %T')"
