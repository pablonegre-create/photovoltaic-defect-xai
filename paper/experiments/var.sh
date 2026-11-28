#!/bin/bash
#SBATCH --job-name=var
#SBATCH --partition=medium
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=23:59:00
#SBATCH --output=logs/%x-%j.out
# Global-regional variant per seed on a single H100 (up to 3 concurrent processes).
[ -f .tools/env.sh ] && source .tools/env.sh  # optional: cache locations
export OMP_NUM_THREADS=2
nvidia-smi -L
grep -v '^#' "${QUEUE:-paper/experiments/queue_var.txt}" | grep -v '^$' | xargs -P "${PAR:-3}" -L 1 bash paper/experiments/run_py.sh
