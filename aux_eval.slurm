#!/bin/bash
#SBATCH --job-name=aux_eval
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=06:00:00
# 2026-12-04 (user: "do all of those"), no training:
#  (a) inference cost vs sampling steps (time / energy / VRAM per image) -> logs/bench_inference/v1
#  (b) zero-shot text editing, base vs ours (blended latents) -> logs/text_edit/v1 (smoke first)
#  (c) seed pick on the TRAINED 1,000-epoch model (NoisyCLIP's early pick vs final metrics) -> logs/seed_select/cont1000
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
OURS=logs/phase3/mixed_wsched_cont/checkpoints/checkpoint-500/lora        # two-phase 1,000-epoch model (report charts)
OURS2=logs/phase3/mixed_win01_cont/checkpoints/checkpoint-700/lora        # steps 0-1 throughout, 1,000 epochs
set -x
python scripts/bench_inference.py --lora $OURS --out logs/bench_inference/v1
python scripts/text_edit_eval.py --limit 4 --setting base10:none:10 ours10:$OURS:10 --out logs/text_edit/smoke && \
python scripts/text_edit_eval.py --setting base10:none:10 ours10:$OURS:10 ours2_10:$OURS2:10 base50:none:50 --out logs/text_edit/v1
python scripts/seed_select.py --lora $OURS --out logs/seed_select/cont1000 && \
python scripts/seed_pick_hits.py --run logs/seed_select/cont1000 && \
python scripts/seed_select_analysis.py logs/seed_select/cont1000 > logs/seed_select/cont1000/analysis.txt
echo "$(date '+%F %T') aux done"
