#!/bin/bash
#SBATCH --job-name=nocr2_gpu
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=4:00:00
# NoisyOCR v2 (2026-12-08), GPU part: x0_hat latents (all steps) + TAESD previews (held-out) + train the v2 judge.
# Smoke test first (128 trajectories, 1 epoch). OCR on the previews + report: noisyocr2_cpu.slurm (CPU partition).
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
python scripts/noisyocr_v2.py --stage gpu --max-traj 128 --epochs 1 --out logs/noisyocr/v2_smoke || exit 1
python scripts/noisyocr_v2.py --stage gpu --out logs/noisyocr/v2
