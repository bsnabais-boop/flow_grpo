#!/bin/bash
#SBATCH --job-name=ckpt15
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=6:00:00
# 2026-11-30: the 1,000-epoch two-phase model at 15 sampling steps for the missing checkpoints (epochs 300, 600-900;
# 0/500/1000 already exist as base_s15 / wsched500_s15 / cont1000_s15). Confirmation setting (seed 2024, 8 imgs/prompt)
# -> logs/phase3_confirm/ck15_e<epoch>, then VQAScore -> logs/phase3_judge/.
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
C=logs/phase3_confirm
declare -A L=( [300]=logs/phase3/mixed_long_win23_wsched/checkpoints/checkpoint-300/lora
               [600]=logs/phase3/mixed_wsched_cont/checkpoints/checkpoint-100/lora
               [700]=logs/phase3/mixed_wsched_cont/checkpoints/checkpoint-200/lora
               [800]=logs/phase3/mixed_wsched_cont/checkpoints/checkpoint-300/lora
               [900]=logs/phase3/mixed_wsched_cont/checkpoints/checkpoint-400/lora )
dirs=""
for e in 300 600 700 800 900; do
  out=$C/ck15_e$e; dirs="$dirs $out"
  [ -f $out/summary.json ] && continue
  echo "$(date '+%F %T') epoch $e"
  python scripts/phase3_eval.py --num-steps 15 --lora ${L[$e]} --images-per-prompt 8 --seed 2024 --batch-size 64 --out $out
done
python scripts/judge_eval.py --batch-size 32 --from $dirs
echo "$(date '+%F %T') done"
