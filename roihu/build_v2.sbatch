#!/bin/bash
#SBATCH --job-name=udmono_build_v2
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/release-0.2.0
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/wt/release-0.2.0/logs/%x_%j.out
# Release ud2.18-v2 (udmono 0.2.0) pack root $BASE/packs/ud2.18-v2, all 188 treebanks of roihu/release218.txt:
#  - lemma-lower (17 treebanks with runs/lemma_lower/<code>_parser): that parser + the released r218 segmenter;
#  - the rest: the released r218 pack, hard-linked from $BASE/packs/r218 (no extra disk);
#  - lemma_lexicon.json (the lemma veto) where the dev fit switched it on: runs/lemma_veto/<code>_{lower,r218}/.
# Then raw test text through the packs (udmono parse) for every treebank whose output can change (lemma-lower or veto
# on) into $BASE/runs/ud2.18-v2/<code>_v2_raw/test.raw.conllu; unchanged treebanks link the r218 raw output (one is
# re-parsed as a check that it is byte-identical). Scores vs r218 with the official script.
set -uo pipefail
BASE=/scratch/project_2000539/filip/tnpp-reborn
RUNS=$BASE/runs/xlm-roberta-large LL=$BASE/runs/lemma_lower LV=$BASE/runs/lemma_veto
UD=$BASE/data/ud-2.18/prep R218=$BASE/packs/r218
ROOT=$BASE/packs/ud2.18-v2 SC=$BASE/runs/ud2.18-v2
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) udmono $(python -c 'import udmono; print(udmono.__version__)') node=$(hostname) start=$(date '+%F %T')"
rm -rf $ROOT; mkdir -p $ROOT $SC
LIST=$(grep -v '^#' roihu/release218.txt | awk 'NF==2')

echo "--- packs"
nl=0; nv=0; nr=0; CHANGED=""; CHECK=""
while read -r TB C; do
  if [ -s $LL/${C}_parser/model.pt ]; then
    python -m udmono.packs export --parser $LL/${C}_parser --seg $RUNS/${C}_r218_seg --ud-dir $UD/$TB --ud-version 2.18 \
      --out $ROOT > /dev/null || { echo "FAIL export $C"; continue; }
    LEX=$LV/${C}_lower/lemma_lexicon.json; nl=$((nl+1)); CH=1
  else
    cp -al $R218/$C $ROOT/$C || { echo "FAIL link $C"; continue; }
    LEX=$LV/${C}_r218/lemma_lexicon.json; nr=$((nr+1)); CH=0
  fi
  if [ -s $LEX ]; then cp $LEX $ROOT/$C/; nv=$((nv+1)); CH=1; fi
  if [ $CH = 1 ]; then CHANGED="$CHANGED $TB:$C"; elif [ -z "$CHECK" ]; then CHECK="$TB:$C"; fi
done <<< "$LIST"
python -m udmono.packs catalog $ROOT || echo "FAIL catalog"
echo "packs: $(ls -d $ROOT/*/meta.json | wc -l) (lemma-lower $nl, r218 $nr; veto on $nv)  size: $(du -sh $ROOT | cut -f1)"

echo "--- raw test through the packs ($(echo $CHANGED | wc -w) changed + 1 unchanged check: $CHECK)"
while read -r TB C; do
  mkdir -p $SC/${C}_v2_raw
  ln -sfn $RUNS/${C}_r218_raw/test.raw.conllu $SC/${C}_v2_raw/test.raw.conllu
done <<< "$LIST"
for X in $CHANGED $CHECK; do
  TB=${X%%:*} C=${X#*:} O=$SC/${C}_v2_raw
  rm -f $O/test.raw.conllu
  python -m udmono.cli parse --models $ROOT -t $C -o $O/test.raw.conllu $UD/$TB/$C-ud-test.txt > $O/test.log 2>&1 \
    || { echo "FAIL raw $C"; tail -3 $O/test.log; }
done
C=${CHECK#*:}
cmp -s $SC/${C}_v2_raw/test.raw.conllu $RUNS/${C}_r218_raw/test.raw.conllu && echo "CHECK PASS $C: unchanged pack == r218 raw" \
  || echo "FAIL check $C: unchanged pack differs from r218 raw"

echo "--- test scores v2 vs r218 (raw text; changed treebanks)"
python - $SC $RUNS $UD $ROOT $CHANGED <<'PY'
import json, os, sys
sys.path.insert(0, ".")
from udmono import conll18_ud_eval as ude
sc, runs, ud, root, *xs = sys.argv[1:]
M = ("Words", "UPOS", "UFeats", "Lemmas", "LAS", "MLAS", "BLEX")
def score(pred, gold):
    g = ude.load_conllu_file(gold); p = ude.load_conllu_file(pred)
    r = ude.evaluate(g, p)
    return {m: 100 * r[m].f1 for m in M}
rows = []
for x in xs:
    tb, c = x.split(":")
    gold = os.path.join(ud, tb, f"{c}-ud-test.conllu")
    try:
        a = score(os.path.join(runs, f"{c}_r218_raw", "test.raw.conllu"), gold)
        b = score(os.path.join(sc, f"{c}_v2_raw", "test.raw.conllu"), gold)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL score {c}: {type(e).__name__}: {e}"); continue
    kind = ("lower" if json.load(open(os.path.join(root, c, "parser_config.json"))).get("lemma_lower") else "r218") + \
        ("+veto" if os.path.exists(os.path.join(root, c, "lemma_lexicon.json")) else "")
    rows.append((c, kind, a, b))
print(f"{'code':16} {'kind':11} " + " ".join(f"{m:>13}" for m in M))
for c, k, a, b in sorted(rows, key=lambda r: r[3]["Lemmas"] - r[2]["Lemmas"]):
    print(f"{c:16} {k:11} " + " ".join(f"{b[m]:6.2f} {b[m]-a[m]:+6.2f}" for m in M))
for k in sorted({r[1] for r in rows}):
    rs = [r for r in rows if r[1] == k]
    print(f"MEAN {k:11} n={len(rs):3d} " + " ".join(f"{m} {sum(r[3][m]-r[2][m] for r in rs)/len(rs):+.3f}" for m in M))
PY
echo "=== done $(date '+%F %T')"
