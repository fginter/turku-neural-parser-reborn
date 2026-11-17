#!/bin/bash
# udmono (UD 2.18 build) vs Stanza 1.15 on UD 2.18 test raw text: paired significance per treebank, per Stanza
# configuration, then markdown/html/latex tables and the speed summary. Light CPU: fine on the login node.
#   bash tools/compare_stanza.sh <stanza-job-log> [ours-suffix=r218_raw] [treebank-list=roihu/release218.txt]
# Outputs in $BASE/runs/signif/$OUT_TAG_<config>/ (OUT_TAG env, default ud218): <code>.json, table.md, table.html,
# table.tex, marks.tsv († = Stanza used no transformer for that treebank/config); $OUT_TAG.stanza_summary.tsv and
# $OUT_TAG.speed.md in $BASE/runs/signif/ (plain stanza_summary.tsv / speed.md for the default tag). SPEED_LOGS: glob of
# our raw-run logs for the GPU speed column (default logs/udmono_r218_*.out, the build logs). JOBS: pairs run in parallel (default 1).
set -uo pipefail
R=/scratch/project_2000539/filip/tnpp-reborn
LOG=$1; SUF=${2:-r218_raw}; LIST=${3:-roihu/release218.txt}
G=$R/data/ud-2.18/ud-treebanks-v2.18
S=$R/runs/signif
J=${JOBS:-1}
TAG=${OUT_TAG:-ud218}; P=$([ $TAG = ud218 ] && echo '' || echo $TAG.)
cd "$(dirname "$0")/.."
mkdir -p $S
python3 tools/stanza_log.py $LOG > $S/${P}stanza_summary.tsv
for CFG in tb default_accurate default; do
  OUT=$S/${TAG}_$CFG
  mkdir -p $OUT
  awk -F'\t' -v c=$CFG 'NR==1 {print "code\tmark"} $1==c {print $2 "\t" ($5=="none" ? "†" : "")}' \
    $S/${P}stanza_summary.tsv > $OUT/marks.tsv
  grep -v '^#' $LIST | { while read -r TB C; do
    [ -z "$TB" ] && continue
    U=$R/runs/xlm-roberta-large/${C}_$SUF/test.raw.conllu; T=$R/runs/stanza-1.15/$CFG/$C/test.conllu
    [ -s $U ] && [ -s $T ] || { echo "missing pair $CFG $C"; continue; }
    # Stanza writes '<UNK>' for overlong tokens; restore their forms so the scorer accepts the file
    if grep -q $'\t<UNK>\t' $T; then
      python3 tools/stanza_fix_unk.py $T $G/$TB/$C-ud-test.txt > ${T%.conllu}.unkfixed.conllu; T=${T%.conllu}.unkfixed.conllu
    fi
    [ -s $OUT/$C.json ] && [ $OUT/$C.json -nt $U ] && [ $OUT/$C.json -nt $T ] && continue
    while [ $(jobs -rp | wc -l) -ge $J ]; do wait -n; done
    python3 tools/signif.py pair --gold $G/$TB/$C-ud-test.conllu --a $U --b $T --names udmono stanza-$CFG \
      --label $C --json $OUT/$C.json > /dev/null || echo "PAIR FAILED $CFG $C" &
  done; wait; }  # the loop runs in the pipe's subshell: wait there for its background pairs
  ls $OUT/*.json >/dev/null 2>&1 || { echo "no pairs for $CFG"; continue; }
  python3 tools/signif_md.py $OUT/*.json --marks $OUT/marks.tsv > $OUT/table.md
  python3 tools/signif.py table $OUT/*.json --format html > $OUT/table.html
  python3 tools/signif.py table $OUT/*.json --format latex > $OUT/table.tex
  echo "== $CFG: $OUT/table.md"
done
python3 tools/speed_table.py $S/${P}stanza_summary.tsv $SUF $LIST "${SPEED_LOGS:-logs/udmono_r218_*.out}" > $S/${P}speed.md && echo "== speed: $S/${P}speed.md"
