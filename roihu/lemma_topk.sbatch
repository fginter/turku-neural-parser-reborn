#!/bin/bash
#SBATCH --job-name=udmono_lemma_topk
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-topk
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-topk/logs/%x_%j.out
# Top-K beam of the lemma-lower fi_tdt lemma decoder on dev (gold tokens, predicted tags): recall@k, score gaps,
# calibration, simulated lexicon veto (train lemmas as the lexicon), poro* words, probes. See tools/lemma_topk.py.
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
D=$BASE/data/ud-2.18/prep/UD_Finnish-TDT
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
python tools/lemma_topk.py --parser $BASE/runs/lemma_lower/fi_tdt_parser --train $D/fi_tdt-ud-train.conllu \
  --dev $D/fi_tdt-ud-dev.conllu --out $BASE/runs/lemma_topk/fi_tdt --k 10 2>&1 | grep --line-buffered -vE "flash-attn|Loading weights|UNEXPECTED|LOAD REPORT|^Key |^Notes:|^- UNEXPECTED|^lm_head"
echo "rc=${PIPESTATUS[0]}"
echo "=== done $(date '+%F %T')"
