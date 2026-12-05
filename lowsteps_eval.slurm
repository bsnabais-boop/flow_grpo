#!/bin/bash
#SBATCH --job-name=lowsteps
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=6:00:00
# 2026-12-03 (user): extend the section-04 sampling-steps charts below 6. Base SD1.5 and the 1,000-epoch model
# (mixed_wsched_cont ckpt-500) at 1-5 sampling steps, new-seed confirmation setting (seed 2024, 8 imgs/prompt)
# -> logs/phase3_confirm/{base,cont1000}_s<N> + VQAScore (logs/phase3_judge/).
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
C=logs/phase3_confirm
L=logs/phase3/mixed_wsched_cont/checkpoints/checkpoint-500/lora
[ -d $L ] || { echo "missing $L"; exit 1; }
dirs=""
for n in 1 2 3 4 5; do
  for m in base cont1000; do
    out=$C/${m}_s$n; dirs="$dirs $out"
    [ -f $out/summary.json ] && continue
    extra=""; [ $m = cont1000 ] && extra="--lora $L"
    echo "$(date '+%F %T') $m $n steps"
    python scripts/phase3_eval.py --num-steps $n $extra --images-per-prompt 8 --seed 2024 --out $out
  done
done
python scripts/judge_eval.py --from $dirs
echo "$(date '+%F %T') done"
