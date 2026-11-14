#!/bin/bash
#SBATCH --job-name=udmono_u218cpu
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=1-3
#SBATCH --dependency=aftercorr:3086743,aftercorr:3086744
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/final
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# CPU speed run for the speed table: our UD 2.18 models on fi/en/fr test raw text, 8 threads on the GH200 node's
# Grace CPU with the GPU hidden (same setting as the Stanza -cpu runs). Output not used for scores.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.18/ud-treebanks-v2.18
RUNS=$BASE/runs/xlm-roberta-large
CODE=$(echo fi_tdt en_ewt fr_gsd | cut -d' ' -f$SLURM_ARRAY_TASK_ID)
TB=$(grep -v '^#' /scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/roihu/ud218_28.txt | awk -v c=$CODE '$2==c {print $1}')
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
OUT=$RUNS/${CODE}_ud218_cpu
mkdir -p $OUT
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) tb=$CODE node=$(hostname) start=$(date '+%F %T')"
for SPLIT in test; do
  grep "FINAL $SPLIT" $RUNS/${CODE}_ud218_parser/train.log | sed "s/^/GOLD-TOK $SPLIT parser: /" || true
  grep "FINAL dev" $RUNS/${CODE}_ud218_seg/seg_train.log | sed "s/^/SEG /" || true
  python -m udmono.pipeline --seg $RUNS/${CODE}_ud218_seg --parser $RUNS/${CODE}_ud218_parser \
    --input $R/$TB/$CODE-ud-$SPLIT.txt --output $OUT/$SPLIT.raw.conllu --gold $R/$TB/$CODE-ud-$SPLIT.conllu 2>&1 \
    | sed "s/^RAW /RAW $SPLIT /"
done
