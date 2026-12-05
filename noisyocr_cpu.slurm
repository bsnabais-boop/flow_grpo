#!/bin/bash
#SBATCH --job-name=nocr_cpu
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu_only
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=16:00:00
# NoisyOCR v2, CPU part (no GPU): PaddleOCR labels (resumable chunks: resubmit to continue), predictor training, report.
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8
python scripts/noisyocr_feasibility.py --stage cpu --max-traj 128 --epochs 1 --ocr-workers 40 --out logs/noisyocr/smoke2 || exit 1
python scripts/noisyocr_feasibility.py --stage cpu --ocr-workers 40 --out logs/noisyocr/v1
