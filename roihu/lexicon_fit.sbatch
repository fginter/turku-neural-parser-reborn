#!/bin/bash
#SBATCH --job-name=udmono_lexicon_fit
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-veto
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-veto/logs/%x_%j.out
# Branch lemma-veto: fit the lemma lexicon veto (python -m udmono.lexicon) on existing models, to check the real
# implementation against the simulation (runs/lemma_topk/r218/<code>/veto.json). Released run dirs are not touched:
# lemma_lexicon.json and the dev summary go to runs/lemma_veto/<name>/.
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
P=$BASE/data/ud-2.18/prep
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
for X in fi_tdt:UD_Finnish-TDT:r218 et_edt:UD_Estonian-EDT:r218 ko_kaist:UD_Korean-Kaist:r218 \
         nl_alpino:UD_Dutch-Alpino:r218 tr_boun:UD_Turkish-BOUN:r218 de_hdt:UD_German-HDT:r218 \
         en_ewt:UD_English-EWT:r218 ar_padt:UD_Arabic-PADT:r218 fi_tdt:UD_Finnish-TDT:lower; do
  IFS=: read C TB M <<< "$X"
  RUN=$BASE/runs/xlm-roberta-large/${C}_r218_parser; [ $M = lower ] && RUN=$BASE/runs/lemma_lower/${C}_parser
  OUT=$BASE/runs/lemma_veto/${C}_$M
  T0=$(date +%s)
  python -m udmono.lexicon --parser $RUN --train $P/$TB/$C-ud-train.conllu --dev $P/$TB/$C-ud-dev.conllu \
    --out $OUT --json $OUT/fit.json 2>&1 | grep -E "^lexicon|Error|error" || echo "FAIL $C $M"
  echo "  ($M, $(( $(date +%s) - T0 ))s)"
done
echo "=== done $(date '+%F %T')"
