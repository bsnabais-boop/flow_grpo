#!/bin/bash
#SBATCH --job-name=eval_vqa
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=10:00:00
# eval_run_confirm.slurm + VQAScore (Qwen2-VL-7B, scripts/judge_eval.py) on the new-seed confirmation images.
# Usage: sbatch eval_run_confirm_vqa.slurm <run name under logs/phase3> <final step>
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
bash eval_run_confirm.slurm "$1" "$2"
python scripts/judge_eval.py --from logs/phase3_confirm/${1}_checkpoint-$2
