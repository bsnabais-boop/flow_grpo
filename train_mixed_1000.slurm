#!/bin/bash
#SBATCH --job-name=mix_cont
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=40:00:00
# 1,000-epoch run with b512 shapes: sbatch train_mixed_1000.slurm <cfg> <port>. Header below from train_mixed_b512.slurm.
# (on-policy, 1 step/epoch) with the max-memory batch shapes (sampling 256, training micro-batch 128, ~77 GB); 300
# epochs = 154k imgs, checkpoint every 60. Header below is from train_mixed_ratio.slurm.
# Max-memory settings (logs/bench_maxmem, 2026-11-19; user: always fill the H200): 2048 imgs per epoch (= 1 optimizer
# step), sampling batch 256, training micro-batches of 128 (~77 GB, 432 s/epoch), bf16 autocast, PaddleOCR on 16 workers.
# 75 epochs x 2048 = the same 154k images as 300 x 512 (4x fewer, less noisy updates). Checkpoint every 15 epochs.
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
cfg=$1; port=$2; shift 2
accelerate launch --num_processes 1 --main_process_port $port scripts/train_sd15.py \
  --config config/grpo.py:$cfg \
  --config.activation_checkpointing=True --config.train.use_8bit_adam=True \
  --config.sample.train_batch_size=256 --config.sample.num_batches_per_epoch=2 \
  --config.train.batch_size=128 --config.train.micro_batches=4 --config.train.gradient_accumulation_steps=4 \
  --config.sample.ocr_workers=16 --config.lora_autocast=True \
  --config.num_epochs=1000 --config.save_freq=100 "$@"
