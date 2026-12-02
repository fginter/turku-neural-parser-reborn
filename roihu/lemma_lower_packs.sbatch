#!/bin/bash
#SBATCH --job-name=udmono_lemma_lower_packs
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-lower
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/lemma-lower/logs/%x_%j.out
# Packs for testing the lemma-lower branch: the 5 parsers of roihu/lemma_lower.sbatch with the released segmenters,
# under the normal treebank codes, in $BASE/packs/lemma_lower (also the upload folder for the Hub branch lemma-lower).
# Then: load test with this code, a load attempt with main's code (must fail loudly), raw-text test vs the release,
# and the fi probes through the packed pipeline.
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
RUNS=$BASE/runs/xlm-roberta-large LL=$BASE/runs/lemma_lower
ROOT=$BASE/packs/lemma_lower
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
VER=$(python -c "import udmono; print(udmono.__version__)"); echo "udmono $VER"
declare -A TB=([fi_tdt]=UD_Finnish-TDT [en_ewt]=UD_English-EWT [fr_gsd]=UD_French-GSD [de_gsd]=UD_German-GSD
               [tr_imst]=UD_Turkish-IMST)
mkdir -p $ROOT
echo "--- export"
for C in fi_tdt en_ewt fr_gsd de_gsd tr_imst; do
  D=$BASE/data/ud-2.18/prep/${TB[$C]}
  rm -rf $ROOT/$C
  python -m udmono.packs export --parser $LL/${C}_parser --seg $RUNS/${C}_r218_seg --ud-dir $D --ud-version 2.18 \
    --out $ROOT || { echo "FAIL export $C"; continue; }
  python - $ROOT/$C/meta.json "$VER" <<'PY' || echo "FAIL meta $C"
import json, sys
m = json.load(open(sys.argv[1]))
m["note"] = ("lemma-lower branch: case-invariant lemma decoder (lowercased form in, casing head restores the case) "
             "+ casing augmentation; segmenter as released; needs udmono " + sys.argv[2])
json.dump(m, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
PY
done
python -m udmono.packs catalog $ROOT || echo "FAIL catalog"
du -sh $ROOT/*/ | sed 's/^/  /'
echo "--- load with this code"
python - $ROOT <<'PY' || echo "FAIL load"
import sys
from udmono.api import Pipeline
nlp = Pipeline(models=sys.argv[1])
for tb, t in (("fi_tdt", "Öitä kaikille."), ("en_ewt", "THE CATS WERE SLEEPING IN PARIS."),
              ("fr_gsd", "LES ENFANTS SONT À PARIS."), ("de_gsd", "DIE KINDER SPIELEN IN BERLIN."),
              ("tr_imst", "İSTANBUL'DA YAŞIYORUM.")):
    d = nlp(t, treebank=tb)
    print(f"{tb:8} " + "  ".join(f"{w.cols[1]}/{w.cols[2]}" for s in d for w in s.words))
PY
echo "--- load with main's code (must refuse the pack)"
( cd $BASE/turku-neural-parser-reborn && python - $ROOT <<'PY' 2>&1 | tail -3 )
import sys
from udmono.api import Pipeline
try:
    Pipeline(models=sys.argv[1])("Öitä.", treebank="fi_tdt")
    print("NOT REFUSED: main loaded a lemma-lower pack")
except BaseException as e:
    print("refused OK:", type(e).__name__, str(e)[:300])
PY
echo "--- raw-text test: lemma-lower vs released (released segmenter in both)"
for C in fi_tdt en_ewt fr_gsd de_gsd tr_imst; do
  D=$BASE/data/ud-2.18/prep/${TB[$C]}; OUT=$LL/${C}_raw; mkdir -p $OUT
  python -m udmono.pipeline --seg $RUNS/${C}_r218_seg --parser $LL/${C}_parser --input $D/$C-ud-test.txt \
    --output $OUT/test.raw.conllu > $OUT/test.log 2>&1 || { echo "FAIL raw $C"; continue; }
  for F in $OUT/test.raw.conllu $RUNS/${C}_r218_raw/test.raw.conllu; do
    python udmono/conll18_ud_eval.py -v $D/$C-ud-test.conllu $F | awk -v c=$C -v w=$([ $F = $OUT/test.raw.conllu ] \
      && echo lemma-lower || echo released) '/^(Tokens|Words|UPOS|UFeats|Lemmas|LAS|MLAS|BLEX) /{s=s sprintf("%s=%s ", $1, $(NF))}
      END{printf "%-8s %-11s %s\n", c, w, s}'
  done
done
echo "--- fi probes (packed pipeline)"
python - $ROOT <<'PY' || echo "FAIL probes"
import sys
from udmono.api import Pipeline
nlp = Pipeline(models=sys.argv[1])
for t in ("Öitä.", "Öitä!", "Öitä kaikille.", "ÖITÄ.", "Hyviä öitä.", "KIELLETTY.", "PYSÄKÖINTI KIELLETTY.",
          "Helsingissä on EU:n virasto.", "Porot juoksivat tunturissa.", "POROT JUOKSIVAT TUNTURISSA.",
          "Ostin uuden iPhonen.", "NATOON LIITTYMINEN", "Monitori 2010 -tapahtuma oli tärkeä."):
    d = nlp(t, treebank="fi_tdt")
    print(f"{t:40} " + "  ".join(f"{w.cols[1]}/{w.cols[2]}" for s in d for w in s.words))
PY
echo "=== done $(date '+%F %T')"
