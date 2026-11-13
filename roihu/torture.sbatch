#!/bin/bash
#SBATCH --job-name=udmono_torture
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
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
python tests/torture.py --out $BASE/runs/torture/$SLURM_JOB_ID --budget 60 \
  --seg $RUNS/fi_tdt_seg_s1 --parser $RUNS/fi_tdt_pertoken_s1 \
  --seg $RUNS/en_ewt_seg_s1 --parser $RUNS/en_ewt_pertoken_s1 \
  --seg $RUNS/fr_gsd_seg_s1 --parser $RUNS/fr_gsd_pertoken_s1
