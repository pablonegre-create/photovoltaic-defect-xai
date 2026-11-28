#!/bin/bash
#SBATCH --job-name=leak
#SBATCH --partition=medium
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# 1) inference cost alone on the GPU, 2) naive split, 3) 3 ConvNeXt seeds on it, 4) inflation table.
[ -f .tools/env.sh ] && source .tools/env.sh  # optional: cache locations
export OMP_NUM_THREADS=2
nvidia-smi -L
.venv/bin/python paper/experiments/cost.py
.venv/bin/python paper/experiments/naive_split.py
printf -- "--model convnext_tiny --seed %s --prepared data/prepared/pvel6-naive.json --out outputs/runs_naive\n" 42 43 44 \
  | xargs -P 3 -L 1 bash paper/experiments/run_one.sh
.venv/bin/python paper/experiments/leak_eval.py
