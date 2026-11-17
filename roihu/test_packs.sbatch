#!/bin/bash
#SBATCH --job-name=udmono_packs
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Packs + shared encoder: byte-identical to the run-directory pipeline on fi/en/fr UD 2.18 test, switching
# treebanks; CLI parse/list. Must print PACKS PASS.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname)"
python -c "import peft, transformers, safetensors, huggingface_hub; print('peft', peft.__version__, 'transformers', transformers.__version__)"
OUT=$(mktemp -d)
python tests/test_packs.py --runs $BASE/runs/xlm-roberta-large --ud $BASE/data/ud-2.18/ud-treebanks-v2.18 --out $OUT \
  fi_tdt:UD_Finnish-TDT en_ewt:UD_English-EWT fr_gsd:UD_French-GSD
du -sh $OUT/packs/*
