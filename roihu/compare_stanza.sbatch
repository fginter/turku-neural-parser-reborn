#!/bin/bash
#SBATCH --job-name=compare_stanza
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Release models vs Stanza 1.15 on all release treebanks (roihu/release218.txt): paired bootstrap per treebank and
# Stanza config, tables and speed (tools/compare_stanza.sh). CPU work, but on a GH200 node: no CPU-partition jobs.
# STANZA_LOG: the log of roihu/stanza/run.sbatch (failed runs have no rows in tools/stanza_log.py); for the release,
# logs/stanza_r188_combined.out = the logs of its stage runs concatenated. Pairs whose json is newer than both
# outputs are not recomputed. Outputs: $BASE/runs/signif/r188_{tb,default_accurate,default}/, r188.speed.md.
set -uo pipefail
module load python-pytorch
python3 -c "import numpy; print('numpy', numpy.__version__)" || exit 1
# GPU speed from the build logs: udmono_r218_* and the stage logs udmono_r40_*, udmono_r20_*, udmono_rest_*
OUT_TAG=r188 JOBS=$SLURM_CPUS_PER_TASK SPEED_LOGS='logs/udmono_r[2e4][1s0]*_*.out' \
  bash tools/compare_stanza.sh ${STANZA_LOG:-logs/stanza_r188_combined.out} r218_raw roihu/release218.txt
echo "=== done $(date)"
