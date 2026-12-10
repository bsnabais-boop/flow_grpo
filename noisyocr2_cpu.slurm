#!/bin/bash
#SBATCH --job-name=nocr2_cpu
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu_only
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# NoisyOCR v2, CPU part (no GPU): PaddleOCR on the TAESD previews of the held-out trajectories (resumable: resubmit to
# continue) + report -> logs/noisyocr/v2/report.txt
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8
python scripts/noisyocr_v2.py --stage cpu --max-traj 128 --ocr-workers 40 --out logs/noisyocr/v2_smoke || exit 1
python scripts/noisyocr_v2.py --stage cpu --ocr-workers 40 --out logs/noisyocr/v2
