#!/bin/bash
#SBATCH --job-name=ucfprep
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only: UCF-EL records, labels, boxes, leakage audit and validation split.
[ -f .tools/env.sh ] && source .tools/env.sh  # optional: cache locations
.venv/bin/python paper/experiments/ucf_prep.py
