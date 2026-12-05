#!/bin/bash
#SBATCH --job-name=confirm
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=10:00:00
# New-seed confirmations (seed 2024, 8 imgs/prompt, 10 sampling steps) + VQAScore for chosen checkpoints, so runs can be
# compared at equal total epochs. Usage: sbatch confirm_ckpts.slurm <run>:<ckpt> [<run>:<ckpt> ...]
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
for rc in "$@"; do
  run=${rc%%:*}; ck=${rc##*:}
  out=logs/phase3_confirm/${run}_checkpoint-$ck
  if [ ! -f $out/summary.json ]; then
    echo "$(date '+%F %T') confirm $run checkpoint-$ck"
    python scripts/phase3_eval.py --num-steps 10 --lora logs/phase3/$run/checkpoints/checkpoint-$ck/lora \
      --images-per-prompt 8 --seed 2024 --out $out
  fi
  python scripts/judge_eval.py --from $out
done
echo done
