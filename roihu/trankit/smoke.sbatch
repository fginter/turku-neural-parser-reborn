#!/bin/bash
#SBATCH --job-name=trankit_smoke
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Validity check of the unpinned Trankit setup: Trankit-large on fi_tdt raw test text must reproduce its published
# UD 2.5 numbers (Tokens 99.71, Sentences 97.22, UPOS 98.48, UFeats 96.84, Lemmas 95.59, UAS 94.98, LAS 93.77).
set -uo pipefail
export BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv-trankit/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
python -c "import torch, transformers, adapters; print('torch', torch.__version__, transformers.__version__, adapters.__version__)"
R=$BASE/data/ud-2.5/ud-treebanks-v2.5/UD_Finnish-TDT
OUT=$BASE/runs/trankit/xlm-roberta-large/fi_tdt
mkdir -p $OUT
python tools/run_trankit.py --lang finnish --input $R/fi_tdt-ud-test.txt --output $OUT/test.conllu \
  --gold $R/fi_tdt-ud-test.conllu
echo "published:  Tokens=99.71 Sentences=97.22 Words=99.72 UPOS=98.48 XPOS=98.78 UFeats=96.84 AllTags=96.33 Lemmas=95.59 UAS=94.98 LAS=93.77 CLAS=92.92 MLAS=88.97 BLEX=88.02"
