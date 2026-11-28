#!/bin/bash
#SBATCH --job-name=ucf
#SBATCH --partition=medium
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=40
#SBATCH --mem=200G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
# External validation on UCF-EL with one H100: zero-shot, fine-tuning (36 runs) and XAI.
[ -f .tools/env.sh ] && source .tools/env.sh  # optional: cache locations
export OMP_NUM_THREADS=2
nvidia-smi -L
.venv/bin/python paper/experiments/ucf_zeroshot.py > logs/ucf_zeroshot.log 2>&1; echo "$(date +%H:%M:%S) zeroshot exit=$?"
# XAI on the external test set (PVEL-trained seed-42 models), in the background on the same GPU
printf "%s\n" "--model convnext_tiny" "--model swin_t" "--model efficientnet_b0" \
  "--model variant --shard 0 --nshards 2" "--model variant --shard 1 --nshards 2" \
  | sed 's|$| --prepared data/prepared/ucf.json --out outputs/xai_ucf|' \
  | xargs -P 5 -L 1 bash paper/experiments/run_py.sh paper/experiments/xai_scale.py &
# fine-tuning: 3 architectures x 2 inits x 2 fractions x 3 seeds, 3 at a time
for s in 42 43 44; do for f in 0.1 1; do for i in pvel imagenet; do for m in convnext_tiny swin_t efficientnet_b0; do
  echo "--model $m --init $i --fraction $f --seed $s"; done; done; done; done \
  | xargs -P 3 -L 1 bash paper/experiments/run_py.sh paper/experiments/ucf_finetune.py
wait
.venv/bin/python paper/experiments/ucf_eval.py > logs/ucf_eval.log 2>&1; echo "ucf_eval exit=$?"
.venv/bin/python paper/experiments/xai_eval.py outputs/xai_ucf xai_ucf > logs/xai_ucf_eval.log 2>&1; echo "xai_ucf_eval exit=$?"
