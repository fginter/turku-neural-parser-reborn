#!/bin/bash
#SBATCH --job-name=compare60
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# udmono release build vs Stanza 1.15 on the 60 release treebanks (release40 + release20): paired bootstrap per
# treebank and Stanza config, tables and speed. CPU work, but on a GH200 node: no CPU-partition submissions. Pairs already computed for r40 (newer json) are reused by copying.
set -uo pipefail
R=/scratch/project_2000539/filip/tnpp-reborn
module load python-pytorch
python3 -c "import numpy; print('numpy', numpy.__version__)" || exit 1
cat logs/stanza_r40_combined.out logs/stanza_s20_3109665.out > logs/stanza_r60_combined.out
for CFG in tb default_accurate default; do  # reuse the 40 finished pairs
  mkdir -p $R/runs/signif/r60_$CFG && cp -p $R/runs/signif/r40_$CFG/*.json $R/runs/signif/r60_$CFG/ 2>/dev/null
done
OUT_TAG=r60 JOBS=$SLURM_CPUS_PER_TASK SPEED_LOGS='logs/udmono_r[24]0_*.out' \
  bash tools/compare_stanza.sh logs/stanza_r60_combined.out r218_raw roihu/release60.txt
echo "=== done $(date)"
