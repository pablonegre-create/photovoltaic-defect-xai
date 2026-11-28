#!/bin/bash
#SBATCH --job-name=xy
#SBATCH --partition=medium
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=40
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# One H100 shared by: YOLO11s detection baseline + large-scale XAI (6 processes). Then stats.
[ -f .tools/env.sh ] && source .tools/env.sh  # optional: cache locations
export OMP_NUM_THREADS=2
export YOLO_CONFIG_DIR=${YOLO_CONFIG_DIR:-$PWD/.tools/ultra}
nvidia-smi -L
.venv/bin/python paper/experiments/yolo_prep.py
( .venv-yolo/bin/python paper/experiments/yolo_train.py --seed 42 > logs/yolo_s42.log 2>&1; echo "$(date +%H:%M:%S) yolo exit=$?" ) &
printf "%s\n" "--model convnext_tiny" "--model swin_t" "--model efficientnet_b0" \
  "--model variant --shard 0 --nshards 3" "--model variant --shard 1 --nshards 3" \
  "--model variant --shard 2 --nshards 3" \
  | xargs -P 6 -L 1 bash paper/experiments/run_py.sh paper/experiments/xai_scale.py
wait
.venv/bin/python paper/experiments/xai_eval.py > logs/xai_eval.log 2>&1; echo "xai_eval exit=$?"
.venv/bin/python paper/experiments/aggregate.py > logs/aggregate2.log 2>&1; echo "aggregate exit=$?"
