#!/bin/bash
# UD 2.18 for our treebanks from GitHub (LINDAT is down), run on a Roihu login node from a normal shell:
#   bash roihu/setup_ud218_github.sh 2>&1 | tee $BASE/logs_setup_ud218_github.txt
# 1. UD tools repo (conllu_to_text.pl, which the release uses to make the *.txt raw text)
# 2. VALIDATION: regenerate the UD 2.5 *.txt of our 28 treebanks from the 2.5 release CoNLL-U and diff against the
#    official 2.5 release *.txt. Only if all are byte-identical is the method trustworthy for 2.18.
# 3. clone each treebank at tag r2.18 into $BASE/data/ud-2.18/ud-treebanks-v2.18/<TB> (release layout) and generate
#    its *.txt for every split
# Resumable: existing clones/files are skipped. Treebanks: roihu/final28.txt (override with TBLIST=...).
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
CODE=$BASE/turku-neural-parser-reborn
TBLIST=${TBLIST:-$CODE/roihu/final28.txt}
TAG=r2.18
UD25=$BASE/data/ud-2.5/ud-treebanks-v2.5
OUT=$BASE/data/ud-2.18/ud-treebanks-v2.18
TOOLS=$BASE/data/ud-tools
mkdir -p $OUT

# ---- 1. tools ------------------------------------------------------------------------------------------------------
[ -d $TOOLS ] || git clone -q https://github.com/UniversalDependencies/tools.git $TOOLS
echo "tools at $(git -C $TOOLS rev-parse --short HEAD) ($(git -C $TOOLS log -1 --format=%cs))"
C2T=$TOOLS/conllu_to_text.pl
perl -c $C2T 2>&1 | tail -1
c2t() {  # c2t <conllu> <lang-code>   (CJK: the script joins without spaces given --language)
  perl $C2T --language $2 < $1
}

# ---- 2. validation on UD 2.5 ---------------------------------------------------------------------------------------
echo "== validation: regenerated UD 2.5 .txt vs official release .txt"
nbad=0; nok=0
while read -r TB C; do
  [ -z "$TB" ] && continue
  for f in $UD25/$TB/*.conllu; do
    t=${f%.conllu}.txt
    [ -f $t ] || continue
    if cmp -s <(c2t $f ${C%%_*}) $t; then nok=$((nok+1)); else nbad=$((nbad+1)); echo "  DIFF $(basename $t)"; fi
  done
done < <(grep -v '^#' $TBLIST)
echo "validation: $nok identical, $nbad different"
[ $nbad -eq 0 ] && echo "VALIDATION PASS" || echo "VALIDATION FAIL (do not trust the 2.18 .txt until resolved)"

# ---- 3. UD 2.18 clones + .txt --------------------------------------------------------------------------------------
echo "== UD 2.18 clones ($TAG)"
while read -r TB C; do
  [ -z "$TB" ] && continue
  d=$OUT/$TB
  if [ ! -d $d ]; then
    git clone -q --depth 1 --branch $TAG https://github.com/UniversalDependencies/$TB.git $d 2>/dev/null \
      || { echo "  $TB: CLONE FAILED (renamed? no $TAG tag?)"; continue; }
    rm -rf $d/.git
  fi
  # split train (cs_pdtc, ru_syntagrus): the release concatenates the parts into one *-ud-train.conllu; do the same
  # and move the parts (and their .txt) to train-parts/ so nothing reads them twice
  parts=$(ls $d/*-ud-train-*.conllu 2>/dev/null | sort)
  if [ -n "$parts" ]; then
    p=$(basename $(echo "$parts" | head -1)); p=${p%%-ud-train-*}
    mkdir -p $d/train-parts
    cat $parts > $d/$p-ud-train.conllu
    for f in $parts; do mv $f ${f%.conllu}.txt $d/train-parts/ 2>/dev/null; done
    rm -f $d/$p-ud-train.txt
    echo "  $TB: merged $(echo "$parts" | wc -l) train parts into $p-ud-train.conllu"
  fi
  n=0
  for f in $d/*.conllu; do
    t=${f%.conllu}.txt
    [ -s $t ] || c2t $f ${C%%_*} > $t
    n=$((n+1))
  done
  printf "  %-28s %s files=%d test=%s\n" $TB $C $n $(ls $d/*-ud-test.conllu >/dev/null 2>&1 && echo y || echo MISSING)
done < <(grep -v '^#' $TBLIST)
du -sh $OUT
