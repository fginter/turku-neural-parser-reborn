#!/bin/bash
#SBATCH --job-name=compare188
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --dependency=afterany:3156524
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# udmono release build vs Stanza 1.15 on all 188 release treebanks (release60 + release_rest): paired bootstrap per
# treebank and Stanza config, tables and speed. CPU work, but on a GH200 node: no CPU-partition submissions.
# Stanza logs: r60 combined + stanza_rest 3114004 + stanza_fix 3156524 (failed runs have no rows in stanza_log.py).
# The 60 finished pairs of r60 are reused by copying.
set -uo pipefail
R=/scratch/project_2000539/filip/tnpp-reborn
module load python-pytorch
python3 -c "import numpy; print('numpy', numpy.__version__)" || exit 1
cat logs/stanza_r60_combined.out logs/stanza_rest_3114004.out logs/stanza_fix_3156524.out > logs/stanza_r188_combined.out
for CFG in tb default_accurate default; do
  mkdir -p $R/runs/signif/r188_$CFG && cp -p $R/runs/signif/r60_$CFG/*.json $R/runs/signif/r188_$CFG/ 2>/dev/null
done
# GPU speed from the build logs: udmono_r20_*, udmono_r40_*, udmono_rest_* (not udmono_reg*/udmono_raw*)
OUT_TAG=r188 JOBS=$SLURM_CPUS_PER_TASK SPEED_LOGS='logs/udmono_r[e24][s0]*_*.out' \
  bash tools/compare_stanza.sh logs/stanza_r188_combined.out r218_raw roihu/release188.txt
echo "=== done $(date)"
