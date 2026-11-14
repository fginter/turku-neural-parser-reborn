#!/bin/bash
#SBATCH --job-name=stanza_ud218
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Stanza 1.15 (raw text -> CoNLL-U) on UD 2.18 test for the 28 treebanks in roihu/ud218_28.txt, three configurations,
# in ONE job on one GH200: default and default_accurate (what users get; may be a combined or a different-treebank
# model, e.g. grc=Perseus, fa=PerDT), and tb (treebank-matched: per processor the test treebank's model, preferring
# a transformer, then charlm; tools/run_stanza.py --treebank).
# Then the CPU speed runs (8 threads, same node, GPU hidden) for fi/en/fr test.
# Resumable: an existing output is skipped; a failing treebank is logged and skipped.
# Outputs: runs/stanza-1.15/<package>[-cpu]/<code>/test.conllu. Grep the log for STANZA-MODEL / STANZA-TIME / STANZA-RAW.
set -uo pipefail
export BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
R=$BASE/data/ud-2.18/ud-treebanks-v2.18
module load python-pytorch
source $BASE/venv-stanza/bin/activate
export HF_HOME=$BASE/hf_cache STANZA_RESOURCES_DIR=$BASE/stanza_resources TOKENIZERS_PARALLELISM=false
echo "=== job=$SLURM_JOB_ID node=$(hostname) start=$(date '+%F %T') $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
lang_of() { case $1 in zh_gsd) echo zh-hant;; zh_gsdsimp) echo zh-hans;; *) echo ${1%%_*};; esac; }  # UD 2.18 zh_gsd = Traditional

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
  grep -v '^#' roihu/ud218_28.txt | while read -r TB CODE; do
    [ -z "$TB" ] && continue
    run $PKG "" $CODE $TB
  done
done
for PKG in default default_accurate tb; do
  for CODE in fi_tdt en_ewt fr_gsd; do
    TB=$(grep -v '^#' roihu/ud218_28.txt | awk -v c=$CODE '$2==c {print $1}')
    CUDA_VISIBLE_DEVICES= run $PKG -cpu $CODE $TB --cpu --threads 8
  done
done
echo "=== done $(date '+%F %T')"
