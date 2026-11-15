#!/bin/bash
# Export a build (runs/xlm-roberta-large/<code>_<suffix>_{parser,seg}) as packs into OUT and write its catalog.json.
# Light CPU work (~10 s per treebank): login node from a normal shell, or inside a job (roihu/export_packs.sbatch):
#   module load python-pytorch && source $BASE/venv/bin/activate && bash tools/export_packs.sh [list] [suffix] [out] [ud]
# Defaults: the old-recipe 28 (roihu/ud218_28.txt, ud218, $BASE/packs/ud218, the plain release). The release build:
#   bash tools/export_packs.sh LIST r218 $BASE/packs/r218 $BASE/data/ud-2.18/prep   (prep: dev carved where missing)
# Treebanks whose parser or segmenter is not finished yet are skipped (rerun later; existing packs are rewritten).
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
LIST=${1:-roihu/ud218_28.txt}; SUF=${2:-ud218}; OUT=${3:-$BASE/packs/ud218}
UD=${4:-$BASE/data/ud-2.18/ud-treebanks-v2.18}
RUNS=$BASE/runs/xlm-roberta-large
cd "$(dirname "$0")/.."
mkdir -p $OUT
grep -v '^#' $LIST | while read -r TB C; do
  [ -z "$TB" ] && continue
  if [ -s $RUNS/${C}_${SUF}_parser/model.pt ] && [ -s $RUNS/${C}_${SUF}_seg/seg.pt ]; then
    python -m udmono.packs export --parser $RUNS/${C}_${SUF}_parser --seg $RUNS/${C}_${SUF}_seg \
      --ud-dir $UD/$TB --ud-version 2.18 --out $OUT
  else
    echo "skip $C (not finished)"
  fi
done
python -m udmono.packs catalog $OUT
du -sh $OUT
