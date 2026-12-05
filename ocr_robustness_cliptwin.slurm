#!/bin/bash
#SBATCH --job-name=ocr_rob
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=04:00:00
# 2026-12-05: does the CLIP-L twin's higher OCR (0.388 vs 0.308, but exact 6.1% vs 9.7%) come from repeated words or stray
# text? Same robustness metrics as v4_cont (strict, repetition, text lines, TrOCR, EasyOCR) for both 1,000-epoch twins
# (trained steps 0-1; NoisyCLIP vs CLIP-L on the final image), 10 sampling steps, confirmation seeds.
set -e
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/user/home/b.nabais/flow_grpo/third_party/easyocr_pkgs:$PYTHONPATH
NC=logs/phase3/mixed_win01_cont/checkpoints/checkpoint-700/lora
CL=logs/phase3/mixed_win01_orm_cont/checkpoints/checkpoint-700/lora
python scripts/ocr_robustness.py --out logs/ocr_robustness/v5_cliptwin --easyocr third_party/easyocr_models --setting \
  base_10:none:10 nc1000_10:$NC:10 clip1000_10:$CL:10 base_50:none:50
echo "$(date '+%F %T') done"
