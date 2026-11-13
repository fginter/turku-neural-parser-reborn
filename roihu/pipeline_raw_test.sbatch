#!/bin/bash
#SBATCH --job-name=udmono_raw_test
#SBATCH --account=project_2002820
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --array=2-3
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/wt/segmenter
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%A_%a.out
# en_ewt / fr_gsd raw-text pipeline on TEST: final external check vs Trankit/Stanza/UDPipe only, no decisions.
SPLIT=test bash roihu/pipeline_raw.sbatch
