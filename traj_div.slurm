#!/bin/bash
#SBATCH --job-name=traj_div
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=02:00:00
# 2026-12-04 (idea from tese_final.pdf, "seed floor"): per denoising step, how far each trained model's trajectory is from
# base with the same seed, relative to the base-vs-other-seed distance. Windows 0-1 ... 4-5 (300 ep) + both 1,000-ep models.
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
L=checkpoints/checkpoint-300/lora
python scripts/trajectory_divergence.py --prompts-per-set 4 --out logs/traj_divergence/smoke \
  --model win01:logs/phase3/mixed_b512_win01/$L && \
python scripts/trajectory_divergence.py --out logs/traj_divergence/v1 --model \
  win01:logs/phase3/mixed_b512_win01/$L win12:logs/phase3/mixed_b512_win12/$L win23:logs/phase3/mixed_ratio_16_b512/$L \
  win34:logs/phase3/mixed_b512_win34/$L win45:logs/phase3/mixed_b512_win45/$L \
  two_phase1000:logs/phase3/mixed_wsched_cont/checkpoints/checkpoint-500/lora \
  win01_1000:logs/phase3/mixed_win01_cont/checkpoints/checkpoint-700/lora
