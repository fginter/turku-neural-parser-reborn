#!/bin/bash
#SBATCH --job-name=udmono_veto_sim
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --array=1-24
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-topk
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-topk/logs/%x_%A_%a.out
# Lexicon-veto simulation on every UD 2.18 release treebank (released r218 parsers, dev, gold tokens, predicted
# tags): top-K beam (tools/lemma_topk.py, orig casing only) then tools/veto_sim.py. Task i takes treebanks
# i, i+24, i+48, ... of roihu/release218.txt (largest first, so the big ones are spread over tasks).
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
LIST=$BASE/turku-neural-parser-reborn/roihu/release218.txt
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) task=$SLURM_ARRAY_TASK_ID node=$(hostname) start=$(date '+%F %T')"
grep -v '^#' $LIST | awk -v i=$SLURM_ARRAY_TASK_ID 'NR % 24 == i % 24' | while read -r TB CODE; do
  D=$BASE/data/ud-2.18/prep/$TB OUT=$BASE/runs/lemma_topk/r218/$CODE
  mkdir -p $OUT
  echo "--- $CODE $(date '+%T')"
  python tools/lemma_topk.py --parser $BASE/runs/xlm-roberta-large/${CODE}_r218_parser --train $D/$CODE-ud-train.conllu \
    --dev $D/$CODE-ud-dev.conllu --out $OUT --k 10 --casings orig --no-probes > $OUT/topk.log 2>&1 \
    || { echo "FAIL topk $CODE"; tail -3 $OUT/topk.log; continue; }
  python tools/veto_sim.py --topk $OUT/orig.tsv --train $D/$CODE-ud-train.conllu --code $CODE || echo "FAIL sim $CODE"
done
echo "=== done $(date '+%F %T')"
