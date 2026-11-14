#!/bin/bash
# udmono (UD 2.18 build) vs Stanza 1.15 on UD 2.18 test raw text: paired significance per treebank, per Stanza
# configuration, then markdown/html/latex tables and the speed summary. Light CPU: fine on the login node.
#   bash tools/compare_stanza.sh <stanza-job-log> [ours-suffix=ud218_raw] [treebank-list=roihu/ud218_28.txt]
# Outputs in $BASE/runs/signif/ud218_<config>/ : <code>.json, table.md, table.html, table.tex; stanza_summary.tsv,
# marks.tsv († = Stanza used no transformer for that treebank/config) and speed.md in $BASE/runs/signif/.
set -uo pipefail
R=/scratch/project_2000539/filip/tnpp-reborn
LOG=$1; SUF=${2:-ud218_raw}; LIST=${3:-roihu/ud218_28.txt}
G=$R/data/ud-2.18/ud-treebanks-v2.18
S=$R/runs/signif
cd "$(dirname "$0")/.."
mkdir -p $S
python3 tools/stanza_log.py $LOG > $S/stanza_summary.tsv
for CFG in tb default_accurate default; do
  OUT=$S/ud218_$CFG
  mkdir -p $OUT
  awk -F'\t' -v c=$CFG 'NR==1 {print "code\tmark"} $1==c {print $2 "\t" ($5=="none" ? "†" : "")}' \
    $S/stanza_summary.tsv > $OUT/marks.tsv
  grep -v '^#' $LIST | while read -r TB C; do
    [ -z "$TB" ] && continue
    U=$R/runs/xlm-roberta-large/${C}_$SUF/test.raw.conllu; T=$R/runs/stanza-1.15/$CFG/$C/test.conllu
    [ -s $U ] && [ -s $T ] || { echo "missing pair $CFG $C"; continue; }
    # Stanza writes '<UNK>' for overlong tokens; restore their forms so the scorer accepts the file
    if grep -q $'\t<UNK>\t' $T; then
      python3 tools/stanza_fix_unk.py $T $G/$TB/$C-ud-test.txt > ${T%.conllu}.unkfixed.conllu; T=${T%.conllu}.unkfixed.conllu
    fi
    [ -s $OUT/$C.json ] && [ $OUT/$C.json -nt $U ] && [ $OUT/$C.json -nt $T ] && continue
    python3 tools/signif.py pair --gold $G/$TB/$C-ud-test.conllu --a $U --b $T --names udmono stanza-$CFG \
      --label $C --json $OUT/$C.json > /dev/null || echo "PAIR FAILED $CFG $C"
  done
  ls $OUT/*.json >/dev/null 2>&1 || { echo "no pairs for $CFG"; continue; }
  python3 tools/signif_md.py $OUT/*.json --marks $OUT/marks.tsv > $OUT/table.md
  python3 tools/signif.py table $OUT/*.json --format html > $OUT/table.html
  python3 tools/signif.py table $OUT/*.json --format latex > $OUT/table.tex
  echo "== $CFG: $OUT/table.md"
done
python3 tools/speed_table.py $S/stanza_summary.tsv $SUF $LIST > $S/speed.md && echo "== speed: $S/speed.md"
