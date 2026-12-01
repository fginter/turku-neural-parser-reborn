#!/bin/bash
#SBATCH --job-name=udmono_fi_tdt_augm
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# fi_tdt with casing augmentation, released as the separate pack fi_tdt_augm (UD 2.18): the parser retrained with the
# current default recipe (--case-aug 0.1), the released fi_tdt segmenter reused. Then raw-text dev/test, the pack
# (exported, renamed to fi_tdt_augm, loaded back), and from the lemma-beam worktree the casing stress test and probes.
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
RUNS=$BASE/runs/xlm-roberta-large
D=$BASE/data/ud-2.18/prep/UD_Finnish-TDT
SEG=$RUNS/fi_tdt_r218_seg PAR=$RUNS/fi_tdt_r218augm_parser RAW=$RUNS/fi_tdt_r218augm_raw
ROOT=$BASE/packs/fi_tdt_augm
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
grep -q 'default=0.1' <(grep -A1 '"--case-aug"' udmono/train.py) || { echo "FAIL: main has no --case-aug 0.1 default"; exit 1; }
mkdir -p $RAW
if [ ! -s $PAR/model.pt ] || ! grep -q '^FINAL dev' $PAR/train.log; then
  python -m udmono.train --encoder FacebookAI/xlm-roberta-large --seed 1 \
    --train $D/fi_tdt-ud-train.conllu --dev $D/fi_tdt-ud-dev.conllu --out $PAR || { echo "FAIL train"; exit 1; }
fi
grep -E "^case-aug|^FINAL dev" $PAR/train.log
echo "--- raw text (released segmenter); released fi_tdt for comparison"
for SPLIT in dev test; do
  python -m udmono.pipeline --seg $SEG --parser $PAR --input $D/fi_tdt-ud-$SPLIT.txt \
    --output $RAW/$SPLIT.raw.conllu --gold $D/fi_tdt-ud-$SPLIT.conllu 2>&1 | sed "s/^RAW /RAW augm $SPLIT /"
  python udmono/conll18_ud_eval.py -v $D/fi_tdt-ud-$SPLIT.conllu $RUNS/fi_tdt_r218_raw/$SPLIT.raw.conllu \
    | awk -v s=$SPLIT '/^(Tokens|Words|UPOS|UFeats|Lemmas|LAS|MLAS|BLEX) /{printf "%s=%s ", $1, $(NF)} END{print "<- released " s}'
done
echo "--- pack fi_tdt_augm"
mkdir -p $ROOT
python -m udmono.packs export --parser $PAR --seg $SEG --ud-dir $D --ud-version 2.18 --out $ROOT/.tmp \
  && rm -rf $ROOT/fi_tdt_augm && mv $ROOT/.tmp/fi_tdt $ROOT/fi_tdt_augm && rmdir $ROOT/.tmp \
  && python - $ROOT/fi_tdt_augm/meta.json <<'PY' && python -m udmono.packs catalog $ROOT || echo "FAIL pack"
import json, sys
m = json.load(open(sys.argv[1]))
m["code"] = "fi_tdt_augm"
m["note"] = "fi_tdt parser retrained with casing augmentation (--case-aug 0.1); segmenter as released fi_tdt"
json.dump(m, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
PY
python - $ROOT <<'PY' || echo "FAIL pack load"
import sys
from udmono.api import Pipeline
nlp = Pipeline(models=sys.argv[1])
for t in ("Öitä.", "Öitä kaikille.", "PYSÄKÖINTI KIELLETTY.", "Hyvää yötä."):
    print(nlp(t, treebank="fi_tdt_augm").conllu.strip(), "\n")
PY
du -sh $ROOT
echo "--- casing stress test (gold tokens) and probes, tools from the lemma-beam worktree"
cd $BASE/wt/lemma-beam
python tools/lemma_case.py --tb fi_tdt --parser $PAR --dev $D/fi_tdt-ud-dev.conllu 2> $RAW/case.log | grep -v "^$" \
  || echo "FAIL stress (see $RAW/case.log)"
python tools/lemma_beam.py --tb fi_tdt --parser $PAR --seg $SEG --models $BASE/packs/r218 --k 5 --out $RAW --probe-only \
  --probe "Öitä." "Öitä!" "Öitä kaikille." "ÖITÄ." "KIELLETTY." "PYSÄKÖINTI KIELLETTY." "HYVÄÄ YÖTÄ." "Hyviä öitä." \
  "Helsingissä on EU:n virasto." 2>/dev/null || echo "FAIL probes"
echo "=== done $(date '+%F %T')"
