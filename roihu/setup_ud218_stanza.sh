#!/bin/bash
# One-time setup for the UD 2.18 comparison, run on a GPU-side (aarch64) Roihu login node from a normal shell:
#   bash roihu/setup_ud218_stanza.sh 2>&1 | tee $BASE/logs_setup_ud218_stanza.txt
# 1. snapshots of Stanza's resources index + default_packages.py (which languages have default_accurate)
# 2. UD 2.18 release -> $BASE/data/ud-2.18/ud-treebanks-v2.18 (same layout as ud-2.5)
# 3. venv $BASE/venv-stanza with stanza 1.15.0, models for our 28 languages in $BASE/stanza_resources
# Each step is skipped if already done; a failed step does not stop the later ones (see the summary at the end).
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
CODE=$BASE/turku-neural-parser-reborn
STANZA_VER=1.15.0
declare -A STATUS

# ---- 1. Stanza snapshots ------------------------------------------------------------------------------------------
cd $CODE/baselines/sources
curl -fsSL -o stanza_resources_$STANZA_VER.json \
  https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/resources_$STANZA_VER.json \
  && STATUS[snapshot_resources]=ok || STATUS[snapshot_resources]=FAILED
curl -fsSL -o stanza_default_packages_v$STANZA_VER.py \
  https://raw.githubusercontent.com/stanfordnlp/stanza/v$STANZA_VER/stanza/resources/default_packages.py \
  && STATUS[snapshot_default_packages]=ok || STATUS[snapshot_default_packages]=FAILED


# ---- 3. Stanza venv + models --------------------------------------------------------------------------------------
module load python-pytorch
if [ ! -x $BASE/venv-stanza/bin/python ]; then
  python -m venv --system-site-packages $BASE/venv-stanza
fi
source $BASE/venv-stanza/bin/activate
pip install -q "stanza==$STANZA_VER" && STATUS[stanza_pip]=ok || STATUS[stanza_pip]=FAILED
python - <<EOF
import stanza, torch
print("stanza", stanza.__version__, "torch", torch.__version__)
EOF
# Stanza language codes for the 28 treebanks (zh_gsd in UD 2.5 is Traditional Chinese -> zh-hant)
LANGS="fi en fr ar zh-hant zh-hans ja ko de cs tr he hi vi eu ta ga it grc ru pl es et hu el fa ur ug id"
export STANZA_RESOURCES_DIR=$BASE/stanza_resources
export HF_HOME=$BASE/hf_cache  # stanza >=1.10 fetches models via the HF hub; never into the (tiny) home quota
python - $LANGS <<'EOF' && STATUS[stanza_models]="ok (see table above)" || STATUS[stanza_models]=FAILED
import sys, stanza
print("== stanza.download per language and package (default_accurate failures are expected for some languages)")
for lang in sys.argv[1:]:
    for pkg in ("default", "default_accurate"):
        # only the UD processors (no ner/sentiment/constituency/coref); model dir from STANZA_RESOURCES_DIR.
        # Languages without MWT (zh, ja, ko, ru, hu, ...) reject "mwt": retry without it.
        res = "FAILED"
        for procs in ("tokenize,mwt,pos,lemma,depparse", "tokenize,pos,lemma,depparse"):
            try:
                stanza.download(lang, package=pkg, processors=procs, verbose=False)
                res = "ok" + ("" if "mwt" in procs else " (no mwt)")
                break
            except Exception as e:
                res = f"FAILED: {type(e).__name__}: {str(e)[:120]}"
        print(f"{lang:8s} {pkg:17s} {res}", flush=True)
EOF
deactivate

echo
echo "== summary"
for k in snapshot_resources snapshot_default_packages ud218 stanza_pip stanza_models; do
  printf "%-26s %s\n" $k "${STATUS[$k]:-not run}"
done
du -sh $BASE/data/ud-2.18 $BASE/stanza_resources 2>/dev/null
