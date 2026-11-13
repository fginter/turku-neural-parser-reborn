#!/bin/bash
#SBATCH --job-name=udmono_torture
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/torture
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Raw-text pipeline torture test (tests/torture.py) with the fi_tdt, en_ewt and fr_gsd segmenter + parser models.
# Outputs: runs/torture/<job>/<model>.<case>.conllu; per-case PASS/FAIL/CRASH/SLOW summary at the end of the log.
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
RUNS=$BASE/runs/xlm-roberta-large
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
OUT=$BASE/runs/torture/$SLURM_JOB_ID
mkdir -p $OUT
# 1) the guards must not change normal output: fi_tdt dev raw text vs the earlier pipeline output (job 3067477)
R=$BASE/data/ud-2.5/ud-treebanks-v2.5/UD_Finnish-TDT
python -m udmono.pipeline --seg $RUNS/fi_tdt_seg_s1 --parser $RUNS/fi_tdt_pertoken_s1 \
  --input $R/fi_tdt-ud-dev.txt --output $OUT/fi_dev.raw.conllu --gold $R/fi_tdt-ud-dev.conllu
cmp -s $OUT/fi_dev.raw.conllu $RUNS/fi_tdt_raw_s1/dev.raw.conllu && echo "REGRESSION: identical output" \
  || echo "REGRESSION: output differs from $RUNS/fi_tdt_raw_s1/dev.raw.conllu (compare RAW scores above: was LAS=92.84)"
# 2) MST test + XLM-R-large overfit (the prediction path changed)
python tests/test_mst.py
TB=$BASE/data/UD_French-GSD
python -m udmono.train --encoder FacebookAI/xlm-roberta-large --train $TB/fr_gsd-ud-train.conllu --dev x \
  --out $OUT/overfit --overfit 50 --max-steps 300 --eval-every 150 --batch-size 16
grep "^FINAL dev" $OUT/overfit/train.log | awk '{for(i=3;i<=NF;i++){split($i,kv,"=");m[kv[1]]=kv[2]}
  ok = m["LAS"] >= 98 && m["Words"] >= 99.5; print (ok ? "OVERFIT PASS" : "OVERFIT FAIL"), $0}'
# 3) torture
python tests/torture.py --out $OUT --budget 60 \
  --seg $RUNS/fi_tdt_seg_s1 --parser $RUNS/fi_tdt_pertoken_s1 \
  --seg $RUNS/en_ewt_seg_s1 --parser $RUNS/en_ewt_pertoken_s1 \
  --seg $RUNS/fr_gsd_seg_s1 --parser $RUNS/fr_gsd_pertoken_s1
