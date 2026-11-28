#!/bin/bash
#SBATCH --job-name=agg
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
[ -f .tools/env.sh ] && source .tools/env.sh  # optional: cache locations
.venv/bin/python paper/experiments/aggregate.py
