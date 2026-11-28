#!/bin/bash
#SBATCH --job-name=ref
#SBATCH --partition=medium
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=23:59:00
#SBATCH --output=logs/%x-%j.out
# A single H100 shared by up to 3 concurrent trainings fed from a queue file.
[ -f .tools/env.sh ] && source .tools/env.sh  # optional: cache locations
export OMP_NUM_THREADS=2
nvidia-smi -L
grep -v '^#' "${QUEUE:-paper/experiments/queue_ref.txt}" | grep -v '^$' | xargs -P "${PAR:-3}" -L 1 bash paper/experiments/run_one.sh
