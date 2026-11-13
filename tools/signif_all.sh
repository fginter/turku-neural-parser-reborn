#!/bin/bash
# udmono vs Trankit-large paired significance on UD 2.5 test (raw text) for every treebank where both outputs exist,
# then the coloured summary. Light CPU: fine on the login node (python3 with numpy).
#   bash tools/signif_all.sh [udmono-run-suffix=raw_s1] [trankit-embedding=xlm-roberta-large]
R=/scratch/project_2000539/filip/tnpp-reborn
SUF=${1:-raw_s1}; EMB=${2:-xlm-roberta-large}
OUT=$R/runs/signif/test_${SUF}_${EMB}
mkdir -p $OUT
cd "$(dirname "$0")/.."
for G in $R/data/ud-2.5/ud-treebanks-v2.5/*/*-ud-test.conllu; do
  c=$(basename $G -ud-test.conllu)
  U=$R/runs/xlm-roberta-large/${c}_$SUF/test.raw.conllu; T=$R/runs/trankit/$EMB/$c/test.conllu
  [ -s $U ] && [ -s $T ] || continue
  [ -s $OUT/$c.json ] && [ $OUT/$c.json -nt $U ] && [ $OUT/$c.json -nt $T ] && continue
  python3 tools/signif.py pair --gold $G --a $U --b $T --names udmono trankit-${EMB#xlm-roberta-} --label $c \
    --json $OUT/$c.json > /dev/null || echo "PAIR FAILED $c"
done
ls $OUT/*.json >/dev/null 2>&1 || { echo "no pairs yet"; exit 0; }
python3 tools/signif.py wilcoxon $OUT/*.json
python3 tools/signif.py table $OUT/*.json --format html > $OUT/table.html
python3 tools/signif.py table $OUT/*.json --format latex > $OUT/table.tex
echo "tables: $OUT/table.html $OUT/table.tex"
