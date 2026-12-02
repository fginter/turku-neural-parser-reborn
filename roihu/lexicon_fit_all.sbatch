#!/bin/bash
#SBATCH --job-name=udmono_lexicon_fit_all
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=1-12
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-veto
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-veto/logs/%x_%A_%a.out
# Branch lemma-veto: fit the lemma lexicon veto on all 188 released r218 parsers (dev decides on/off). Released run
# dirs are not touched: lemma_lexicon.json (if on) and fit.json go to runs/lemma_veto/<code>_r218/. Task i takes
# treebanks i, i+12, ... of roihu/release218.txt (largest first, so the big ones are spread over tasks).
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
LIST=$BASE/turku-neural-parser-reborn/roihu/release218.txt
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) task=$SLURM_ARRAY_TASK_ID node=$(hostname) start=$(date '+%F %T')"
grep -v '^#' $LIST | awk -v i=$SLURM_ARRAY_TASK_ID 'NR % 12 == i % 12' | while read -r TB CODE; do
  D=$BASE/data/ud-2.18/prep/$TB OUT=$BASE/runs/lemma_veto/${CODE}_r218
  [ -s $OUT/fit.json ] && { echo "skip $CODE (done)"; continue; }
  mkdir -p $OUT
  python -m udmono.lexicon --parser $BASE/runs/xlm-roberta-large/${CODE}_r218_parser --train $D/$CODE-ud-train.conllu \
    --dev $D/$CODE-ud-dev.conllu --out $OUT --json $OUT/fit.json > $OUT/fit.log 2>&1 \
    && grep "^lexicon" $OUT/fit.log || { echo "FAIL $CODE"; tail -3 $OUT/fit.log; }
done
echo "=== done $(date '+%F %T')"
