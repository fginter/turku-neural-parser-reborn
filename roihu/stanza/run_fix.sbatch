#!/bin/bash
#SBATCH --job-name=stanza_fix
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Re-run of the 7 fixable Stanza failures of stanza_rest (job 3114004): Norwegian tb (Stanza language nb/nn, not no),
# en_eslspok tb (no treebank lemmatizer: tools/run_stanza.py now adds the language default), la_proiel/la_circse
# default + default_accurate (host OOM at 64G). Same settings as roihu/stanza/run_rest.sbatch otherwise.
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

# config, then UD dir and code; the rest of the 128 is done (SKIP if the output exists)
while read -r PKG TB CODE; do
  run $PKG "" $CODE $TB
done <<'LIST'
tb UD_Norwegian-Nynorsk no_nynorsk
tb UD_Norwegian-Bokmaal no_bokmaal
tb UD_English-ESLSpok en_eslspok
default UD_Latin-PROIEL la_proiel
default_accurate UD_Latin-PROIEL la_proiel
default UD_Latin-CIRCSE la_circse
default_accurate UD_Latin-CIRCSE la_circse
LIST
echo "=== done $(date '+%F %T')"
