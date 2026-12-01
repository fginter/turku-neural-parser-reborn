#!/bin/bash
#SBATCH --job-name=udmono_gate
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Regression gate: run before merging any change to udmono/ into main. Prints GATE PASS only if all checks pass.
#  1) unit tests: tests/test_mst.py, tests/test_conllu.py, tests/test_caseaug.py, tests/test_chunks.py (streaming cuts), tests/test_sources.py,
#     tests/test_segment.py (gold round trip)
#  2) overfit: XLM-R-large on 50 fr_gsd train sentences (LAS >= 98, Words >= 99.5); tiny-encoder tests/run_tests.sh
#  3) release regression: raw test text of 11 treebanks through the run-directory pipeline, byte-identical to the
#     release build's own output (runs/<code>_r218_raw/test.raw.conllu); a change meant to alter inference fails here
#  4) packs: tests/test_packs.py (packs == run-directory pipeline, switching, CLI) on 5 treebanks
#  5) torture subset, tests/test_formats.py (formats and streaming), tests/test_package.py over $BASE/packs/r218
#  6) all packs of $BASE/packs/r218 load into one Pipeline and parse a sentence each
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
RUNS=$BASE/runs/xlm-roberta-large
UD=$BASE/data/ud-2.18/prep
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T')"
OUT=$BASE/runs/gate/$SLURM_JOB_ID
mkdir -p $OUT
ok=1
fail() { echo "FAIL: $*"; ok=0; }

echo "--- 1. unit tests"
python tests/test_mst.py || fail test_mst
python tests/test_conllu.py || fail test_conllu
python tests/test_chunks.py | tail -1; [ ${PIPESTATUS[0]} = 0 ] || fail test_chunks
python tests/test_sources.py || fail test_sources
python tests/test_caseaug.py || fail test_caseaug
python tests/test_segment.py $UD/UD_Finnish-TDT $UD/UD_Arabic-PADT $UD/UD_Chinese-GSD || fail test_segment

echo "--- 2. overfit"
python -m udmono.train --encoder FacebookAI/xlm-roberta-large --train $UD/UD_French-GSD/fr_gsd-ud-train.conllu \
  --dev x --out $OUT/overfit --overfit 50 --max-steps 300 --eval-every 150 --batch-size 16 > $OUT/overfit.log 2>&1
grep "^FINAL dev" $OUT/overfit/train.log | awk '{for(i=3;i<=NF;i++){split($i,kv,"=");m[kv[1]]=kv[2]}
  ok = m["LAS"] >= 98 && m["Words"] >= 99.5; print (ok ? "OVERFIT PASS" : "OVERFIT FAIL"), $0; exit !ok}' \
  || fail overfit
bash tests/run_tests.sh $UD/UD_French-GSD > $OUT/run_tests.log 2>&1 || fail run_tests.sh
grep "^FINAL dev" /tmp/udmono_overfit/train.log | sed 's/^/tiny encoder: /'

echo "--- 3. release regression (byte-identical to the release build)"
for C in fi_tdt:UD_Finnish-TDT en_ewt:UD_English-EWT ar_padt:UD_Arabic-PADT zh_gsd:UD_Chinese-GSD \
         ja_gsd:UD_Japanese-GSD he_htb:UD_Hebrew-HTB vi_vtb:UD_Vietnamese-VTB ko_kaist:UD_Korean-Kaist \
         got_proiel:UD_Gothic-PROIEL cop_scriptorium:UD_Coptic-Scriptorium kpv_lattice:UD_Komi_Zyrian-Lattice; do
  CODE=${C%%:*} TB=${C#*:}
  python -m udmono.pipeline --seg $RUNS/${CODE}_r218_seg --parser $RUNS/${CODE}_r218_parser \
    --input $UD/$TB/$CODE-ud-test.txt --output $OUT/$CODE.test.raw.conllu > $OUT/$CODE.log 2>&1 || fail "pipeline $CODE"
  if cmp -s $OUT/$CODE.test.raw.conllu $RUNS/${CODE}_r218_raw/test.raw.conllu; then echo "REGRESSION PASS $CODE"
  else fail "REGRESSION $CODE differs from the release output"; fi
done

echo "--- 4. packs"
python tests/test_packs.py --runs $RUNS --ud $UD --suffix r218 --out $OUT/packs \
  fi_tdt:UD_Finnish-TDT en_ewt:UD_English-EWT ar_padt:UD_Arabic-PADT ja_gsd:UD_Japanese-GSD zh_gsd:UD_Chinese-GSD \
  > $OUT/test_packs.log 2>&1
tail -3 $OUT/test_packs.log; grep -q "^PACKS PASS" $OUT/test_packs.log || fail test_packs

echo "--- 5. torture, formats, package"
python tests/torture.py --out $OUT/torture --budget 60 --seg $RUNS/fi_tdt_r218_seg --parser $RUNS/fi_tdt_r218_parser \
  --only empty one_punct token_50k_letters emoji_token_1000 unk_sentence_tokens unk_only_document zero_width_only \
         odd_whitespace control_chars tabs_conllu_injection parser_only_10000_tokens cli_invalid_utf8_strict \
         cli_invalid_utf8_replace > $OUT/torture.log 2>&1
tail -1 $OUT/torture.log; tail -1 $OUT/torture.log | grep -q " 0 not passed" || fail torture
python tests/test_formats.py --seg $RUNS/fi_tdt_r218_seg --parser $RUNS/fi_tdt_r218_parser \
  --gold-conllu $UD/UD_Finnish-TDT/fi_tdt-ud-dev.conllu > $OUT/test_formats.log 2>&1 || fail test_formats
tail -1 $OUT/test_formats.log
python tests/test_package.py --models $BASE/packs/r218 --ud $UD > $OUT/test_package.log 2>&1 || fail test_package
grep -E "^(FAIL|WARN)" $OUT/test_package.log; tail -1 $OUT/test_package.log

echo "--- 6. all packs"
python - <<'PY' || fail "all packs"
import os, time, torch
from udmono.api import Pipeline
t = time.time()
nlp = Pipeline(models=os.path.join(os.environ.get("BASE", "/scratch/project_2000539/filip/tnpp-reborn"), "packs/r218"))
codes = sorted(nlp.available)
nlp.load(*codes)
print(f"ALL {len(codes)} packs loaded in {time.time() - t:.0f}s, GPU mem {torch.cuda.memory_allocated() / 2**30:.2f}GB")
bad = [c for c in codes if not nlp("Test.", treebank=c).conllu.strip()]
assert not bad, bad
print("ALL smoke OK")
PY

[ $ok = 1 ] && echo "GATE PASS" || echo "GATE FAIL"
