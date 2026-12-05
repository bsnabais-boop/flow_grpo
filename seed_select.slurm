#!/bin/bash
#SBATCH --job-name=seed_sel
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=6:00:00
# (1) Seed-classifier experiment (supervisor 2026-11-26): 10 seeds x 256 held-out prompts, judges at every denoising step
#     vs the final image (scripts/seed_select.py -> logs/seed_select/base; analysis scripts/seed_select_analysis.py).
# (2) Equal-epoch confirmations (new seeds + VQAScore) to isolate weight schedule vs fixed ratio at 300 epochs:
#     wsched (seed 1) and seed-2 first half at checkpoint-300, vs mixed_ratio_16_b512 checkpoint-300.
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
set -x
python scripts/seed_select.py --out logs/seed_select/smoke --limit 4 --sets align ocr && \
python scripts/seed_select.py --out logs/seed_select/base
python scripts/seed_select_analysis.py logs/seed_select/base > logs/seed_select/base/analysis.txt
for r in mixed_long_win23_wsched mixed_seed2_half1; do
  out=logs/phase3_confirm/${r}_checkpoint-300
  [ -f $out/ocr.npz ] || python scripts/phase3_eval.py --num-steps 10 --lora logs/phase3/$r/checkpoints/checkpoint-300/lora \
    --images-per-prompt 8 --seed 2024 --out $out
  python scripts/judge_eval.py --from $out
done
