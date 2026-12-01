#!/bin/bash
#SBATCH --job-name=udmono_lemma_errors
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --dependency=afterok:3612448
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Lemma errors of the fi_tdt_augm parser (job 3612448) on fi_tdt dev, gold tokens, orig / UPPER / Title casing
# (tools/lemma_errors.py); every error in $BASE/runs/lemma_errors/fi_tdt_augm/<casing>.errors.tsv.
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
D=$BASE/data/ud-2.18/prep/UD_Finnish-TDT
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
python tools/lemma_errors.py --parser $BASE/runs/xlm-roberta-large/fi_tdt_r218augm_parser \
  --train $D/fi_tdt-ud-train.conllu --dev $D/fi_tdt-ud-dev.conllu --out $BASE/runs/lemma_errors/fi_tdt_augm 2>&1 \
  | grep -vE "PyTorch|docs.csc|flash-attn"
