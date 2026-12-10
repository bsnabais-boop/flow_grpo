#!/bin/bash
#SBATCH --job-name=tocr
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=24:00:00
# Process OCR (2026-12-08): OCR reward on TAESD(x0_hat) after denoising steps 5/7/9 instead of the VAE-decoded final
# image (config mixed_b512_win01_tocr_1gpu). 1-epoch smoke test first (logs/phase3/smoke_tocr), then 300 epochs with the
# b512 shapes (= train_mixed_b512.slurm). Compare with mixed_b512_win01 checkpoint-300.
cd /user/home/b.nabais/flow_grpo
bash train_mixed_b512.slurm mixed_b512_win01_tocr_1gpu 29681 --config.num_epochs=1 --config.save_dir=logs/phase3/smoke_tocr \
  > logs/smoke_tocr_${SLURM_JOB_ID}.log 2>&1 || { echo "smoke failed"; tail -30 logs/smoke_tocr_${SLURM_JOB_ID}.log; exit 1; }
grep "\[TIMING\]" logs/smoke_tocr_${SLURM_JOB_ID}.log
bash train_mixed_b512.slurm mixed_b512_win01_tocr_1gpu 29681
