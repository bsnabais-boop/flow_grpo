#!/bin/bash
#SBATCH --job-name=branch
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=20:00:00
# Branching GRPO (2026-12-03): 1-epoch smoke test (checks siblings share z after step 0; logs/phase3/smoke_branch), then
# the 300-epoch run with the b512 shapes (= train_mixed_b512.slurm).
cd /user/home/b.nabais/flow_grpo
bash train_mixed_b512.slurm mixed_b512_win01_branch_1gpu 29671 --config.num_epochs=1 --config.save_dir=logs/phase3/smoke_branch \
  > logs/smoke_branch_${SLURM_JOB_ID}.log 2>&1 || { echo "smoke failed"; exit 1; }
grep "branch check" logs/smoke_branch_${SLURM_JOB_ID}.log
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
python - logs/smoke_branch_${SLURM_JOB_ID}.log <<'PY' || { echo "siblings do not share z1"; exit 1; }
import re, sys
m = re.search(r"siblings (\S+) .*min (\S+)", open(sys.argv[1]).read())
s, o = float(m.group(1)), float(m.group(2))
# 2026-12-04: bf16 sampling makes siblings differ by ~0.1 (run 632436: 0.118 vs 3.97 between branches), so the
# check is relative: siblings must be < 10% of the smallest gap between different branches.
print("siblings", s, "others", o); sys.exit(0 if 0 <= s < 0.1 * o and o > 0.1 else 1)
PY
bash train_mixed_b512.slurm mixed_b512_win01_branch_1gpu 29671
