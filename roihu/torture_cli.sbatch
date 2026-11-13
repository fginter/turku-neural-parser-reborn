#!/bin/bash
#SBATCH --job-name=udmono_torture_cli
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/torture
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Only the CLI invalid-UTF-8 torture cases (strict must exit cleanly, replace must parse), fi_tdt models.
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
RUNS=$BASE/runs/xlm-roberta-large
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname)"
python tests/torture.py --out $BASE/runs/torture/$SLURM_JOB_ID --only cli_invalid_utf8_strict cli_invalid_utf8_replace \
  --seg $RUNS/fi_tdt_seg_s1 --parser $RUNS/fi_tdt_pertoken_s1
