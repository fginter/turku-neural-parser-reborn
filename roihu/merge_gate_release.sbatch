#!/bin/bash
#SBATCH --job-name=udmono_gate_rel
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/release
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# main at the release pin (wt/release, lemma tags-after default): merge-gate checks plus tests/test_formats.py.
# Check 3 (old fixed models) also verifies that models trained before the change load with their own order. A merge is done only when this prints GATE PASS.
#  1) tests/test_mst.py  2) XLM-R-large overfit on 50 fr_gsd sentences (LAS >= 98, Words >= 99.5)
#  3) fi_tdt dev raw text through the pipeline (fixed models), byte-identical to $BASE/reference/fi_tdt_dev.raw.conllu
#     (update the reference only on purpose, when a merge is meant to change inference)  4) quick torture subset
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
RUNS=$BASE/runs/xlm-roberta-large
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
OUT=$BASE/runs/gate/$SLURM_JOB_ID
mkdir -p $OUT
ok=1
python tests/test_mst.py || ok=0
TB=$BASE/data/UD_French-GSD
python -m udmono.train --encoder FacebookAI/xlm-roberta-large --train $TB/fr_gsd-ud-train.conllu --dev x \
  --out $OUT/overfit --overfit 50 --max-steps 300 --eval-every 150 --batch-size 16 > $OUT/overfit.log 2>&1
grep "^FINAL dev" $OUT/overfit/train.log | awk '{for(i=3;i<=NF;i++){split($i,kv,"=");m[kv[1]]=kv[2]}
  ok = m["LAS"] >= 98 && m["Words"] >= 99.5; print (ok ? "OVERFIT PASS" : "OVERFIT FAIL"), $0; exit !ok}' || ok=0
R=$BASE/data/ud-2.5/ud-treebanks-v2.5/UD_Finnish-TDT
python -m udmono.pipeline --seg $RUNS/fi_tdt_seg_s1 --parser $RUNS/fi_tdt_pertoken_s1 \
  --input $R/fi_tdt-ud-dev.txt --output $OUT/fi_dev.raw.conllu --gold $R/fi_tdt-ud-dev.conllu
if cmp -s $OUT/fi_dev.raw.conllu $BASE/reference/fi_tdt_dev.raw.conllu; then echo "REGRESSION PASS: identical"
else echo "REGRESSION FAIL: differs from reference (reference RAW LAS=92.84)"; ok=0; fi
python tests/torture.py --out $OUT/torture --budget 60 --seg $RUNS/fi_tdt_seg_s1 --parser $RUNS/fi_tdt_pertoken_s1 \
  --only empty one_punct token_50k_letters emoji_token_1000 unk_sentence_tokens unk_only_document zero_width_only \
         odd_whitespace control_chars tabs_conllu_injection parser_only_10000_tokens cli_invalid_utf8_strict \
         cli_invalid_utf8_replace > $OUT/torture.log 2>&1
sed -n '/===== SUMMARY/,$p' $OUT/torture.log | cut -c1-200
tail -1 $OUT/torture.log | grep -q " 0 not passed" || ok=0
python tests/test_formats.py --seg $RUNS/fi_tdt_seg_s1 --parser $RUNS/fi_tdt_pertoken_s1 \
  --gold-conllu $BASE/data/UD_Finnish-TDT/fi_tdt-ud-dev.conllu || ok=0
[ $ok = 1 ] && echo "GATE PASS" || echo "GATE FAIL"
