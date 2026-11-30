#!/bin/bash
#SBATCH --job-name=udmono_testonly
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Test-only UD 2.18 treebanks (test set, no training data: fi_pud, fi_ood, the PUDs, ...), each parsed from its raw
# test.txt by every released model of the same language and scored with the official CoNLL 2018 script, as in the
# main results. 205 pairs, 97 models; each model is loaded once and parses all of its language's test-only files.
# Output: $OUT/<model>/<code>-ud-test_parsed.conllu, <code>.scores.txt; $OUT/testonly.tsv (tools/testonly_eval.py).
# Rerunnable: pairs already scored are skipped.
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
UD=$BASE/data/ud-2.18/ud-treebanks-v2.18
ROOT=$BASE/packs/r218
OUT=$BASE/runs/testonly_r218
mkdir -p $OUT
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T') out=$OUT"
python tools/testonly_eval.py pairs $UD $ROOT > $OUT/pairs.tsv || exit 1
echo "pairs: $(wc -l < $OUT/pairs.tsv), models: $(cut -f1 $OUT/pairs.tsv | sort -u | wc -l)"
fails=0
for M in $(cut -f1 $OUT/pairs.tsv | sort -u); do
  mkdir -p $OUT/$M
  todo=$(awk -F'\t' -v m=$M -v o=$OUT/$M '$1==m { if ((getline x < (o "/" $2 ".scores.txt")) <= 0) print $3 }' $OUT/pairs.tsv)
  [ -z "$todo" ] && continue
  echo "--- $M: $(echo $todo | wc -w) files"
  python -m udmono parse --models $ROOT -t $M --outdir $OUT/$M $todo 2> $OUT/$M/parse.log \
    || { echo "FAIL parse $M (see $OUT/$M/parse.log)"; fails=$((fails + 1)); continue; }
  awk -F'\t' -v m=$M '$1==m' $OUT/pairs.tsv | while IFS=$'\t' read -r _ C TXT GOLD; do
    P=$OUT/$M/$C-ud-test_parsed.conllu
    python udmono/conll18_ud_eval.py -v $GOLD $P > $OUT/$M/$C.scores.tmp 2>&1 \
      && mv $OUT/$M/$C.scores.tmp $OUT/$M/$C.scores.txt \
      || echo "FAIL score $M on $C: $(tail -1 $OUT/$M/$C.scores.tmp)"
  done
done
python tools/testonly_eval.py table $OUT > $OUT/testonly.tsv
echo "scored pairs: $(($(wc -l < $OUT/testonly.tsv) - 1)) of $(wc -l < $OUT/pairs.tsv); parse failures: $fails"
echo "best model per test-only treebank (by LAS): code model Tokens Sentences UPOS UFeats Lemmas LAS"
awk -F'\t' 'NR>1 && $3==1 {print $1, $2, $4, $5, $7, $9, $11, $13}' $OUT/testonly.tsv
echo "=== done $(date '+%F %T')"
