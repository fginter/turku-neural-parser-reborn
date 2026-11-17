#!/bin/bash
#SBATCH --job-name=udmono_bench
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --dependency=afterok:3109687
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# User-facing benchmark over the release packs ($BASE/packs/r218): load time, tokens/s, memory. GPU first, then the
# same on CPU (GPU hidden, 8 Grace threads; 20k chars per treebank to keep it short). Same node, same packs.
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname)"
TBS="fi_tdt:UD_Finnish-TDT en_ewt:UD_English-EWT de_gsd:UD_German-GSD ar_padt:UD_Arabic-PADT zh_gsd:UD_Chinese-GSD
ja_gsd:UD_Japanese-GSD ru_syntagrus:UD_Russian-SynTagRus hi_hdtb:UD_Hindi-HDTB tr_imst:UD_Turkish-IMST vi_vtb:UD_Vietnamese-VTB"
python tests/bench.py --models $BASE/packs/r218 --ud $BASE/data/ud-2.18/prep $TBS
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python tests/bench.py --models $BASE/packs/r218 --ud $BASE/data/ud-2.18/prep \
  --device cpu --chars 20000 $TBS
