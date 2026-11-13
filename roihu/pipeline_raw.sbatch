#!/bin/bash
#SBATCH --job-name=udmono_raw
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=2-3
#SBATCH --dependency=afterok:3067025:3066857
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/segmenter
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# End-to-end raw text on UD 2.5 dev: *-ud-dev.txt -> segmenter -> per-token parser -> conll18 eval (all metrics).
# Task from SLURM_ARRAY_TASK_ID, or TASK when run with bash from roihu/pipeline_raw_fi*.sbatch; SPLIT=dev|test.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.5/ud-treebanks-v2.5
RUNS=$BASE/runs/xlm-roberta-large
case ${SLURM_ARRAY_TASK_ID:-$TASK} in
  1) TB=UD_Finnish-TDT; CODE=fi_tdt ;;
  2) TB=UD_English-EWT; CODE=en_ewt ;;
  3) TB=UD_French-GSD;  CODE=fr_gsd ;;
esac
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
SPLIT=${SPLIT:-dev}
OUT=$RUNS/${CODE}_raw_s1
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tb=$CODE node=$(hostname) start=$(date '+%F %T')"
grep "FINAL $SPLIT" $RUNS/${CODE}_pertoken_s1/train.log | sed 's/^/GOLD-TOK parser: /'
python -m udmono.pipeline --seg $RUNS/${CODE}_seg_s1 --parser $RUNS/${CODE}_pertoken_s1 \
  --input $R/$TB/$CODE-ud-$SPLIT.txt --output $OUT/$SPLIT.raw.conllu --gold $R/$TB/$CODE-ud-$SPLIT.conllu
