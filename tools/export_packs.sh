#!/bin/bash
# Export the UD 2.18 build (runs/xlm-roberta-large/<code>_ud218_{parser,seg}) as packs into $BASE/packs/ud218 and
# write its catalog.json. Light CPU work (~10 s per treebank): fine on the login node, from a normal shell:
#   module load python-pytorch && source $BASE/venv/bin/activate && bash tools/export_packs.sh [treebank-list]
# Treebanks whose parser or segmenter is not finished yet are skipped (rerun later; existing packs are rewritten).
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
LIST=${1:-roihu/ud218_28.txt}
RUNS=$BASE/runs/xlm-roberta-large
UD=$BASE/data/ud-2.18/ud-treebanks-v2.18
OUT=$BASE/packs/ud218
cd "$(dirname "$0")/.."
mkdir -p $OUT
grep -v '^#' $LIST | while read -r TB C; do
  [ -z "$TB" ] && continue
  if [ -s $RUNS/${C}_ud218_parser/model.pt ] && [ -s $RUNS/${C}_ud218_seg/seg.pt ]; then
    python -m udmono.packs export --parser $RUNS/${C}_ud218_parser --seg $RUNS/${C}_ud218_seg \
      --ud-dir $UD/$TB --ud-version 2.18 --out $OUT
  else
    echo "skip $C (not finished)"
  fi
done
python -m udmono.packs catalog $OUT
du -sh $OUT
