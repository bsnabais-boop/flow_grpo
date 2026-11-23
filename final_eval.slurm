#!/bin/bash
#SBATCH --job-name=final_eval
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=12:00:00
# Final-model evaluation (2026-11-23): continuation mixed_wsched_cont ckpt-500 (= total epoch 1000, window 0-1 in its last 500).
# (1) step reduction at 6/8/15 steps, new-seed confirmation setting -> logs/phase3_confirm/cont1000_s<N> (+ VQAScore);
#     10 steps = logs/phase3_confirm/mixed_wsched_cont_checkpoint-500 (from eval_run_confirm_vqa). Base refs exist already.
# (2) OCR robustness (strict / no substring credit, TrOCR, EasyOCR, repetition) -> logs/ocr_robustness/v4_cont
#     for cont ckpt-500 at 8/10/15 steps and window 0-1 ckpt-300 at 10 steps, with paired base 10/15/50.
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
C=logs/phase3_confirm
L=logs/phase3/mixed_wsched_cont/checkpoints/checkpoint-500/lora
W=logs/phase3/mixed_b512_win01/checkpoints/checkpoint-300/lora
[ -d $L ] || { echo "missing $L"; exit 1; }
dirs=""
for n in 6 8 15; do
  out=$C/cont1000_s$n; dirs="$dirs $out"
  [ -f $out/summary.json ] && continue
  echo "$(date '+%F %T') cont $n steps"
  python scripts/phase3_eval.py --num-steps $n --lora $L --images-per-prompt 8 --seed 2024 --out $out
done
python scripts/judge_eval.py --from $dirs
echo "$(date '+%F %T') robustness"
export PYTHONPATH=/user/home/b.nabais/flow_grpo/third_party/easyocr_pkgs:$PYTHONPATH
python scripts/ocr_robustness.py --out logs/ocr_robustness/v4_cont --easyocr third_party/easyocr_models --setting \
  base_10:none:10 cont_10:$L:10 win01_10:$W:10 cont_8:$L:8 base_15:none:15 cont_15:$L:15 base_50:none:50
echo "$(date '+%F %T') done"
