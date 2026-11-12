#!/bin/bash
#SBATCH --job-name=udmono_tokcheck
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=logs/%x_%j.out
# Subword/UD-token alignment stats on fi_tdt for the current and candidate encoders, plus a load check of
# the candidate (also fills hf_cache).  sbatch roihu/check_tokenizer.sbatch
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
D=$BASE/data/UD_Finnish-TDT
python tests/check_alignment.py $D/fi_tdt-ud-train.conllu $D/fi_tdt-ud-dev.conllu $D/fi_tdt-ud-test.conllu \
  -- jhu-clsp/mmBERT-base FacebookAI/xlm-roberta-large
python -c "
from transformers import AutoModel
m = AutoModel.from_pretrained('FacebookAI/xlm-roberta-large')
c = m.config
print(type(m).__name__, 'params', sum(p.numel() for p in m.parameters()), 'layers', c.num_hidden_layers,
      'hidden', c.hidden_size, 'max_pos', c.max_position_embeddings, 'pad', c.pad_token_id)
"
