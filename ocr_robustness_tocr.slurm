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
# 2026-12-09: process OCR (TAESD previews after denoising steps 5/7/9) raised OCR +0.082* / +0.041* over final-image OCR
# (steps 0-1, 300 epochs, seeds 1/2) but exact was n.s. Is the gain real words or partial credit / repetition?
# Same robustness metrics as v4_cont / v5_cliptwin, 10 sampling steps, confirmation seeds.
set -e
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/user/home/b.nabais/flow_grpo/third_party/easyocr_pkgs:$PYTHONPATH
W1=logs/phase3/mixed_b512_win01/checkpoints/checkpoint-300/lora
W2=logs/phase3/mixed_b512_win01_s2/checkpoints/checkpoint-300/lora
TO=logs/phase3/mixed_b512_win01_tocr/checkpoints/checkpoint-300/lora
python scripts/ocr_robustness.py --out logs/ocr_robustness/v6_tocr --easyocr third_party/easyocr_models --setting \
  base_10:none:10 win01_10:$W1:10 win01s2_10:$W2:10 tocr_10:$TO:10
echo "$(date '+%F %T') done"
