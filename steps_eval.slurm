#!/bin/bash
#SBATCH --job-name=steps_eval
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=10:00:00
# Step reduction (2026-11-21): best NoisyCLIP models at 6/8/15 inference steps vs base at the same and at 20/50 steps.
# New-seed confirmation setting (seed 2024, 8 imgs/prompt, 1024+1024 imgs) -> logs/phase3_confirm/<name>_s<N>; then
# VQAScore on every new dir + the b512 confirmation -> logs/phase3_judge/.
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
C=logs/phase3_confirm
declare -A L=( [base]="" [wsched500]=logs/phase3/mixed_long_win23_wsched/checkpoints/checkpoint-500/lora \
               [b512_300]=logs/phase3/mixed_ratio_16_b512/checkpoints/checkpoint-300/lora )
dirs=""
for m in base wsched500 b512_300; do
  for n in 6 8 15; do
    out=$C/${m}_s$n; dirs="$dirs $out"
    [ -f $out/summary.json ] && continue
    lora=${L[$m]}; extra=""; [ -n "$lora" ] && extra="--lora $lora"
    [ -n "$lora" ] && [ ! -d "$lora" ] && { echo "missing $lora"; continue; }
    echo "$(date '+%F %T') $m $n steps"
    python scripts/phase3_eval.py --num-steps $n $extra --images-per-prompt 8 --seed 2024 --out $out
  done
done
python scripts/judge_eval.py --from $dirs $C/mixed_ratio_16_b512_checkpoint-300
echo "$(date '+%F %T') done"
