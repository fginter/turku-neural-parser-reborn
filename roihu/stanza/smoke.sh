#!/bin/bash
# Login-node smoke test of tools/run_stanza.py before any GPU job: the first 8 lines (~600 chars) of UD 2.18 test text, CPU only, for
# fi (transformer), vi (identity lemma, no mwt), grc (treebank-matched), all three configurations. A few minutes.
#   bash roihu/stanza/smoke.sh 2>&1 | tee $BASE/logs_stanza_smoke.txt
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.18/ud-treebanks-v2.18
S=$BASE/runs/stanza-smoke
mkdir -p $S
module load python-pytorch
source $BASE/venv-stanza/bin/activate
export HF_HOME=$BASE/hf_cache STANZA_RESOURCES_DIR=$BASE/stanza_resources TOKENIZERS_PARALLELISM=false
cd $(dirname $0)/../..
for x in "fi UD_Finnish-TDT fi_tdt" "vi UD_Vietnamese-VTB vi_vtb" "grc UD_Ancient_Greek-PROIEL grc_proiel"; do
  read -r L TB C <<< "$x"
  head -n 8 $R/$TB/$C-ud-test.txt > $S/$C.txt
  for CFG in "--package default" "--package default_accurate" "--treebank ${C#*_}"; do
    echo "--- $C $CFG"
    python tools/run_stanza.py --lang $L $CFG --input $S/$C.txt --output $S/$C.$(echo $CFG | tr -d ' -').conllu \
      --cpu --threads 4 < /dev/null 2>&1 | grep -E "^STANZA|Error|Traceback|line [0-9]" || true
  done
done
