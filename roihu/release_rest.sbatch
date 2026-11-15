#!/bin/bash
#SBATCH --job-name=udmono_rest
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --array=1-64
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/release
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# UD 2.18 RELEASE BUILD, STAGE 3 (the remaining 128 treebanks, roihu/release_rest.txt). 128 tasks exceed the
# per-user submit limit (AssocMaxSubmitJobLimit), so task i builds list lines i, i+64 (one large + one small; list
# is largest first), one after the other; a failed treebank does not stop the next.
# Per treebank: segmenter -> parser (final recipe, seed 1) -> raw-text eval on
# dev and test. One task per treebank (not three dependent arrays: queue limit ~200, and aftercorr dropped tasks).
# Code: pinned worktree wt/release. Data: $BASE/data/ud-2.18/prep (tools/carve_dev.py: dev carved where missing).
# Resumable: a finished stage (model file present) is skipped. Check with tools/check_build.sh afterwards.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.18/prep
RUNS=$BASE/runs/xlm-roberta-large
LIST=$BASE/turku-neural-parser-reborn/roihu/release_rest.txt
K=64
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false

build() {  # $1 = UD dir, $2 = treebank code. Explicit 'return 1': set -e is off under '||'
  local TB=$1 CODE=$2
  local D=$R/$TB
  local SEG=$RUNS/${CODE}_r218_seg PAR=$RUNS/${CODE}_r218_parser RAW=$RUNS/${CODE}_r218_raw
  mkdir -p $SEG $PAR $RAW
  echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tb=$CODE node=$(hostname) start=$(date '+%F %T')"
  if [ ! -s $SEG/seg.pt ]; then
    python -m udmono.seg_train --encoder FacebookAI/xlm-roberta-large \
      --train $D/$CODE-ud-train.conllu --dev $D/$CODE-ud-dev.conllu --out $SEG --seed 1 || return 1
  fi
  echo "--- seg done $(date '+%T')"
  if [ ! -s $PAR/model.pt ] || ! grep -q '^FINAL dev' $PAR/train.log; then
    python -m udmono.train --encoder FacebookAI/xlm-roberta-large --seed 1 \
      --train $D/$CODE-ud-train.conllu --dev $D/$CODE-ud-dev.conllu --out $PAR || return 1
  fi
  echo "--- parser done $(date '+%T')"
  for SPLIT in dev test; do
    [ -f $D/$CODE-ud-$SPLIT.conllu ] || continue
    python -m udmono.pipeline --seg $SEG --parser $PAR --input $D/$CODE-ud-$SPLIT.txt \
      --output $RAW/$SPLIT.raw.conllu --gold $D/$CODE-ud-$SPLIT.conllu 2>&1 | sed "s/^RAW /RAW $SPLIT /" || return 1
  done
  echo "=== done $CODE $(date '+%F %T')"
}

N=$(grep -vc '^#' $LIST)
for ((i = SLURM_ARRAY_TASK_ID; i <= N; i += K)); do
  read -r TB CODE < <(grep -v '^#' $LIST | sed -n "${i}p")
  ( build $TB $CODE ) || echo "=== FAILED $CODE $(date '+%F %T')"
done
