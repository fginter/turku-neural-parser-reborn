#!/bin/bash
#SBATCH --job-name=udmono_lexicon_fit_lower
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-veto
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-veto/logs/%x_%j.out
# Branch lemma-veto: fit the lemma lexicon veto on the 17 lemma-lower test models (runs/lemma_lower/<code>_parser);
# results next to the r218 fits: runs/lemma_veto/<code>_lower/{fit.json,lemma_lexicon.json}.
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
P=$BASE/data/ud-2.18/prep
LIST=$BASE/turku-neural-parser-reborn/roihu/release218.txt
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
for C in fi_tdt en_ewt fr_gsd de_gsd tr_imst et_edt ko_kaist nl_alpino hu_szeged tr_boun ur_udtb ar_padt el_gdt uk_iu \
         ga_idt ja_gsd kk_ktb; do
  TB=$(awk -v c=$C '$2 == c {print $1}' $LIST) D=$P/$TB OUT=$BASE/runs/lemma_veto/${C}_lower
  mkdir -p $OUT
  python -m udmono.lexicon --parser $BASE/runs/lemma_lower/${C}_parser --train $D/$C-ud-train.conllu \
    --dev $D/$C-ud-dev.conllu --out $OUT --json $OUT/fit.json > $OUT/fit.log 2>&1 \
    && grep "^lexicon" $OUT/fit.log || { echo "FAIL $C"; tail -3 $OUT/fit.log; }
done
echo "=== done $(date '+%F %T')"
