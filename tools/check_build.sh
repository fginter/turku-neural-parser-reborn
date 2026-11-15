#!/bin/bash
# Which treebanks of a build are complete? A treebank is done when its segmenter, parser and raw test output exist.
#   bash tools/check_build.sh [list=roihu/release218.txt] [tag=r218]
# Prints MISSING lines (with the array index to resubmit) and a summary.
cd "$(dirname "$0")/.."
LIST=${1:-roihu/release218.txt}; TAG=${2:-r218}
RUNS=/scratch/project_2000539/filip/tnpp-reborn/runs/xlm-roberta-large
i=0; ok=0; miss=()
while read -r TB C; do
  i=$((i+1))
  s=$RUNS/${C}_${TAG}_seg/seg.pt; p=$RUNS/${C}_${TAG}_parser/model.pt; r=$RUNS/${C}_${TAG}_raw/test.raw.conllu
  if [ -s $s ] && [ -s $p ] && [ -s $r ]; then ok=$((ok+1)); else
    echo "MISSING $i $C seg=$([ -s $s ] && echo y || echo n) parser=$([ -s $p ] && echo y || echo n) raw=$([ -s $r ] && echo y || echo n)"
    miss+=($i)
  fi
done < <(grep -v '^#' $LIST)
echo "$ok/$i complete"; [ ${#miss[@]} -gt 0 ] && echo "resubmit: --array=$(IFS=,; echo "${miss[*]}")"
