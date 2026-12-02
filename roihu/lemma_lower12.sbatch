#!/bin/bash
#SBATCH --job-name=udmono_lemma_lower12
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --array=1-12
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-topk
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-topk/logs/%x_%A_%a.out
# Lemma-lower parsers (UD 2.18, same recipe as roihu/lemma_lower.sbatch) on 12 more treebanks: curated-marker ones,
# veto-hurt ones, and new scripts/casing systems. Then top-K + veto simulation on dev (orig/upper/lower casing) for the
# new model, and upper/lower top-K for the released r218 model (its orig top-K is already in runs/lemma_topk/r218).
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
P=$BASE/data/ud-2.18/prep
L=(x et_edt:UD_Estonian-EDT ko_kaist:UD_Korean-Kaist nl_alpino:UD_Dutch-Alpino hu_szeged:UD_Hungarian-Szeged
   tr_boun:UD_Turkish-BOUN ur_udtb:UD_Urdu-UDTB ar_padt:UD_Arabic-PADT el_gdt:UD_Greek-GDT uk_iu:UD_Ukrainian-IU
   ga_idt:UD_Irish-IDT ja_gsd:UD_Japanese-GSD kk_ktb:UD_Kazakh-KTB)
X=${L[$SLURM_ARRAY_TASK_ID]}; C=${X%%:*} D=$P/${X#*:}
OUT=$BASE/runs/lemma_lower/${C}_parser
REL=$BASE/runs/xlm-roberta-large/${C}_r218_parser
TK=$BASE/runs/lemma_topk/lower/$C
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "=== $C $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
if [ ! -s $OUT/model.pt ] || ! grep -q '^FINAL dev' $OUT/train.log; then
  python -m udmono.train --encoder FacebookAI/xlm-roberta-large --seed 1 \
    --train $D/$C-ud-train.conllu --dev $D/$C-ud-dev.conllu --out $OUT > $OUT.stdout 2>&1 || { echo "FAIL train"; tail -30 $OUT.stdout; exit 1; }
fi
echo "trained $(date '+%F %T')"
echo "lemma-lower: $(grep '^FINAL dev' $OUT/train.log)"
echo "released:    $(grep '^FINAL dev' $REL/train.log)"
mkdir -p $TK
python tools/lemma_topk.py --parser $OUT --train $D/$C-ud-train.conllu --dev $D/$C-ud-dev.conllu --out $TK --k 10 \
  --casings orig,upper,lower --no-probes > $TK/topk.log 2>&1 || { echo "FAIL topk lower"; tail -5 $TK/topk.log; }
python tools/veto_sim.py --topk $TK/orig.tsv --train $D/$C-ud-train.conllu --code $C || echo "FAIL sim"
python tools/lemma_topk.py --parser $REL --train $D/$C-ud-train.conllu --dev $D/$C-ud-dev.conllu \
  --out $BASE/runs/lemma_topk/r218/$C --k 10 --casings upper,lower --no-probes > $BASE/runs/lemma_topk/r218/$C/topk_case.log 2>&1 \
  || echo "FAIL topk r218 casings"
grep -E "^=====|^greedy|^  all " $TK/topk.log $BASE/runs/lemma_topk/r218/$C/topk_case.log
echo "=== done $(date '+%F %T')"
