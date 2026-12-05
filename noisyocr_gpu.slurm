#!/bin/bash
#SBATCH --job-name=nocr_gpu
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=2:00:00
# NoisyOCR v2 (2026-12-04, v1 632433 timed out in the CPU OCR stage with the GPU idle): GPU part only = decode the final
# latents to imgs.npy + NoisyCLIP / UNet-feature / x0_hat features. OCR labels, training and report: noisyocr_cpu.slurm.
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
python scripts/noisyocr_feasibility.py --stage gpu --max-traj 128 --out logs/noisyocr/smoke2 || exit 1
python scripts/noisyocr_feasibility.py --stage gpu --out logs/noisyocr/v1
