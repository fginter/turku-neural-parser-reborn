#!/bin/bash
#SBATCH --job-name=udmono_lemma_lower
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=1-5
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-lower
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-lower/logs/%x_%A_%a.out
# Branch lemma-lower: parser with the case-invariant lemma decoder (--lemma-lower 1, default here) + case-aug 0.1, on
# 5 treebanks; then lemma errors on dev with gold tokens in orig/UPPER/Title/lower casing (tools/lemma_errors.py) for
# this model and the case-aug-only model of the same treebank. Task 1 also runs the casing round trip over all
# treebanks (tools/casing_roundtrip.py) and the fi_tdt raw-text probes.
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
P=$BASE/data/ud-2.18/prep
L=(x fi_tdt:UD_Finnish-TDT en_ewt:UD_English-EWT fr_gsd:UD_French-GSD de_gsd:UD_German-GSD tr_imst:UD_Turkish-IMST)
X=${L[$SLURM_ARRAY_TASK_ID]}; C=${X%%:*} D=$P/${X#*:}
OUT=$BASE/runs/lemma_lower/${C}_parser
BASEL=$BASE/runs/caseaug/${C}_parser
[ $C = fi_tdt ] && BASEL=$BASE/runs/xlm-roberta-large/fi_tdt_r218augm_parser
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $C $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
if [ $SLURM_ARRAY_TASK_ID = 1 ]; then
  python tests/test_casing.py
  python tools/casing_roundtrip.py $P > $BASE/runs/lemma_lower/roundtrip.txt 2>&1 || echo "FAIL roundtrip"
  tail -1 $BASE/runs/lemma_lower/roundtrip.txt
fi
if [ ! -s $OUT/model.pt ] || ! grep -q '^FINAL dev' $OUT/train.log; then
  python -m udmono.train --encoder FacebookAI/xlm-roberta-large --seed 1 \
    --train $D/$C-ud-train.conllu --dev $D/$C-ud-dev.conllu --out $OUT > $OUT.stdout 2>&1 || { echo "FAIL train"; tail -30 $OUT.stdout; exit 1; }
fi
grep -E "^case-aug|^FINAL dev" $OUT/train.log
echo "case-aug only: $(grep '^FINAL dev' $BASEL/train.log)"
for M in lower:$OUT caseaug:$BASEL; do
  echo "##### $C ${M%%:*}"
  S=30; [ ${M%%:*} = caseaug ] && S=0
  python tools/lemma_errors.py --parser ${M#*:} --train $D/$C-ud-train.conllu --dev $D/$C-ud-dev.conllu \
    --out $BASE/runs/lemma_lower/errors/$C.${M%%:*} --casings orig,upper,title,lower --sample $S --top 25 2>/dev/null \
    | grep -vE "PyTorch|docs.csc|flash-attn" || echo "FAIL lemma_errors ${M%%:*}"
done
if [ $C = fi_tdt ]; then
  echo "##### probes (raw text, released fi_tdt segmenter)"
  python - $OUT $BASE/runs/xlm-roberta-large/fi_tdt_r218_seg <<'PY' 2>/dev/null
import sys
from udmono.api import Pipeline
nlp = Pipeline(parser=sys.argv[1], seg=sys.argv[2])
for t in ("Öitä.", "Öitä!", "Öitä kaikille.", "ÖITÄ.", "Hyviä öitä.", "KIELLETTY.", "PYSÄKÖINTI KIELLETTY.",
          "Helsingissä on EU:n virasto.", "Porot juoksivat tunturissa.", "POROT JUOKSIVAT TUNTURISSA.",
          "Ostin uuden iPhonen.", "NATOON LIITTYMINEN", "Monitori 2010 -tapahtuma oli tärkeä."):
    s = nlp(t)
    print(f"{t:40} " + "  ".join(f"{w.cols[1]}/{w.cols[2]}" for x in s for w in x.words))
PY
fi
echo "=== done $(date '+%F %T')"
