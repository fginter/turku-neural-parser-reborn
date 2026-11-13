#!/bin/bash
#SBATCH --job-name=udmono_exp
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=1-4
#SBATCH --dependency=afterok:3059656
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=logs/%x_%A_%a.out
# per-token variant (single pass) vs base and two-pass on fi_tdt, fr_gsd dev; see exp_nov13.sbatch for the rest:
# base = fi-tdt-encoders (this dir), heads = wt/parser-heads, twopass = wt/two-pass. Base fi_tdt is
# runs/xlm-roberta-large/fi_tdt_lora_s{1,2}. Each worktree must stay on its branch until the array finishes.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
ENCODER=FacebookAI/xlm-roberta-large
read -r VARIANT CODE_DIR TB CODE SEED < <(grep -v '^#' roihu/exp_nov13b.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
D=$BASE/data/$TB
OUT=$BASE/runs/$(basename $ENCODER)/${CODE}_${VARIANT}_s$SEED
mkdir -p $OUT
cd $BASE/$CODE_DIR
echo "=== variant=$VARIANT code=$PWD ($(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)) tb=$CODE seed=$SEED"
echo "=== job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) out=$OUT start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m udmono.train --encoder $ENCODER --seed $SEED \
  --train $D/$CODE-ud-train.conllu --dev $D/$CODE-ud-dev.conllu --test $D/$CODE-ud-test.conllu --out $OUT
