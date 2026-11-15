#!/bin/bash
#SBATCH --job-name=udmono_pkgtest
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --dependency=afterok:3109687
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/api
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Package stress test over the release packs ($BASE/packs/r218, written by roihu/export_packs.sbatch = the
# dependency): switching, batch size, input formats, torture through the API, API/CLI errors. Must print PACKAGE PASS.
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname)"
python tests/test_package.py --models $BASE/packs/r218 --ud $BASE/data/ud-2.18/prep
