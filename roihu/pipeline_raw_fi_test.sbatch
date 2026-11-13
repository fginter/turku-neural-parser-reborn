#!/bin/bash
#SBATCH --job-name=udmono_raw_fi_test
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/segmenter
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# fi_tdt raw-text pipeline on TEST: final external check vs Trankit only, no decisions.
SPLIT=test TASK=1 bash roihu/pipeline_raw.sbatch
