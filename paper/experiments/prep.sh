#!/bin/bash
#SBATCH --job-name=prep
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
[ -f .tools/env.sh ] && source .tools/env.sh  # optional: cache locations
.venv/bin/python paper/experiments/prep.py
