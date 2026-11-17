#!/bin/bash
#SBATCH --job-name=stanza
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Stanza 1.15 (raw text -> CoNLL-U) on UD 2.18 test for all release treebanks (roihu/release218.txt). One job, not
# an array: model downloads go to one shared STANZA_RESOURCES_DIR (~1 h per 20 treebanks x 3 configs). Configurations
# default, default_accurate (fallback to default) and tb (treebank-matched, transformer > charlm > nocharlm). Treebanks
# whose language Stanza lacks print FAILED. 240G: the Latin default pipeline (ITTB) exhausts 64G on la_proiel and
# la_circse (and still fails at 240G). Resumable: finished outputs are skipped. GPU only.
# Missing models are downloaded on the node (REUSE_RESOURCES; HF_HOME and STANZA_RESOURCES_DIR on scratch).
# Outputs: runs/stanza-1.15/<config>/<code>/test.conllu; log lines STANZA-MODEL / STANZA-TIME / STANZA-RAW.
set -uo pipefail
export BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.18/ud-treebanks-v2.18
module load python-pytorch
source $BASE/venv-stanza/bin/activate
export HF_HOME=$BASE/hf_cache STANZA_RESOURCES_DIR=$BASE/stanza_resources TOKENIZERS_PARALLELISM=false
echo "=== job=$SLURM_JOB_ID node=$(hostname) start=$(date '+%F %T') $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
lang_of() { case $1 in zh_gsd) echo zh-hant;; zh_gsdsimp) echo zh-hans;; no_bokmaal) echo nb;; no_nynorsk) echo nn;; *) echo ${1%%_*};; esac; }  # UD 2.18 zh_gsd = Traditional

run() {  # run <config: default|default_accurate|tb> <outdir-suffix> <code> <tb> [extra args]
  local PKG=$1 SUF=$2 CODE=$3 TB=$4; shift 4
  local OUT=$BASE/runs/stanza-1.15/$PKG$SUF/$CODE
  local SEL=(--package $PKG); [ $PKG = tb ] && SEL=(--treebank ${CODE#*_})
  local IN=$R/$TB/$CODE-ud-test.txt
  [ -f $IN ] || { echo "MISSING $TB $IN"; return; }
  [ -s $OUT/test.conllu ] && { echo "SKIP $PKG$SUF $CODE (done)"; return; }
  echo "--- $PKG$SUF $CODE $(date '+%T')"
  python tools/run_stanza.py --lang $(lang_of $CODE) "${SEL[@]}" --input $IN --output $OUT/test.conllu \
    --gold $R/$TB/$CODE-ud-test.conllu --tag test "$@" < /dev/null 2>&1 \
    | grep -E "^STANZA|Error|error|Traceback" || true
  [ -s $OUT/test.conllu ] || echo "FAILED $PKG$SUF $CODE"
}

for PKG in default default_accurate tb; do
  grep -v '^#' roihu/release218.txt | while read -r TB CODE; do
    [ -z "$TB" ] && continue
    run $PKG "" $CODE $TB
  done
done
echo "=== done $(date '+%F %T')"
