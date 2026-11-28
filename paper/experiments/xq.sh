#!/bin/bash
#SBATCH --job-name=xq
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only (no GPU requested): qualitative CAM examples for the paper figure.
[ -f .tools/env.sh ] && source .tools/env.sh  # optional: cache locations
export OMP_NUM_THREADS=16
.venv/bin/python paper/experiments/xai_examples.py --pairs paper/experiments/xai_examples_pairs.json --device cpu
