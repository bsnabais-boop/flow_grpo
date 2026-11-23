#!/bin/bash
#SBATCH --job-name=nc_judge
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=06:00:00
# 2026-11-21: (1) NoisyCLIP SD1.5 input adapter (scripts/nc_adapter.py -> logs/nc_adapter/v1, NoisyCLIP frozen; its
# selected.json is read by mixed_ratio_16_b512_1gpu when the next job starts) and (2) independent judge: VQAScore
# (Qwen2-VL-7B) on the confirmation images of the main runs (scripts/judge_eval.py -> logs/phase3_judge/<run>).
# Smoke tests of both first.
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
set -e
C=logs/phase3_confirm
echo "$(date '+%F %T') smoke tests"
python scripts/nc_adapter.py --max-rows 256 --iters 20 --out logs/nc_adapter/smoke
python scripts/judge_eval.py --from $C/mixed_ratio_16_checkpoint-75 --limit 32 --out-root logs/phase3_judge/smoke
echo "$(date '+%F %T') adapter"
python scripts/nc_adapter.py --out logs/nc_adapter/v1
echo "$(date '+%F %T') judge"
python scripts/judge_eval.py --from $C/base_10steps $C/mixed_ratio_16_checkpoint-75 $C/mixed_ratio_svm16_checkpoint-75 \
  $C/mixed_long_win23_wsched_checkpoint-500 $C/mixed_ratio_16_lr6e4_checkpoint-30 $C/base_20steps $C/base_50steps \
  $C/mixed_ratio_08_checkpoint-75 $C/mixed_ratio_32_checkpoint-75
echo "$(date '+%F %T') done"
