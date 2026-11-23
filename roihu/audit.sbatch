#!/bin/bash
#SBATCH --job-name=udmono_audit
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Evaluation audit of the UD 2.18 release (tools/audit_eval.py; its docstring lists every check). CPU only: the GPU
# partition is used because CPU partitions are off limits for this project; nothing runs on the GPU.
#
# Independent inputs (recommended; the audit is stronger with them):
#  - UD_TGZ: the official UD 2.18 tarball you downloaded yourself from LINDAT (enables check A3). Either set the path
#    below or put the file at $BASE/data/ud-2.18/official/ud-treebanks-v2.18.tgz.
#  - the upstream conll18_ud_eval.py is downloaded here (compute nodes have internet; enables check E4). To use your
#    own copy instead, put it at $BASE/runs/audit/upstream_conll18_ud_eval.py before submitting.
#
# Run from another checkout: sbatch --chdir=<checkout> roihu/audit.sbatch
# Output: logs/udmono_audit_<jobid>.out (ends with AUDIT PASS / AUDIT FAIL and a summary), TSVs in
# $BASE/runs/audit/<jobid>/.
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
UD_TGZ=${UD_TGZ:-$BASE/data/ud-2.18/official/ud-treebanks-v2.18.tgz}
OUT=$BASE/runs/audit/$SLURM_JOB_ID
mkdir -p $OUT
echo "=== audit $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) dir=$PWD node=$(hostname) start=$(date '+%F %T')"
python3 --version

UP=$BASE/runs/audit/upstream_conll18_ud_eval.py
if [ ! -s $UP ]; then
  for URL in https://universaldependencies.org/conll18/conll18_ud_eval.py \
             https://raw.githubusercontent.com/ufal/conll2018/master/evaluation_script/conll18_ud_eval.py; do
    curl -sfL --max-time 60 -o $OUT/upstream_conll18_ud_eval.py $URL && { echo "upstream scorer: $URL"; break; }
  done
  [ -s $OUT/upstream_conll18_ud_eval.py ] && UP=$OUT/upstream_conll18_ud_eval.py || UP=
else
  echo "upstream scorer: your copy $UP"
fi
[ -n "$UP" ] && sha256sum $UP udmono/conll18_ud_eval.py
ARGS=()
[ -n "$UP" ] && ARGS+=(--upstream-scorer $UP)
[ -s "$UD_TGZ" ] && ARGS+=(--ud-tgz $UD_TGZ) && sha256sum $UD_TGZ

python3 tools/audit_eval.py --base $BASE --code $PWD --out $OUT --jobs ${SLURM_CPUS_PER_TASK:-8} "${ARGS[@]}"
rc=$?
echo "=== done $(date '+%F %T') exit=$rc"
exit $rc
