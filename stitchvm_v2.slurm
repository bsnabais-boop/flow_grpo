#!/bin/bash
#SBATCH --job-name=stitchvm2
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=nsdl2
#SBATCH --time=12:00:00
# StitchVM v2 (2026-11-19, priority: NoisyCLIP + StitchVM): fix the v1 failure modes (logs/phase1_noisyclip/eval10_stitchvm)
#  - A1: NoisyCLIP tail, OpenAI CLIP teacher, old forward-noised data      -> teacher effect only (v1 A capped at 0.70)
#  - A2: NoisyCLIP tail, OpenAI CLIP teacher, on-policy trajectory data    -> MAIN (teacher + data)
#  - B2: OpenAI tail, OpenAI teacher, on-policy data                       -> does the NoisyCLIP init help?
# On-policy data: 2528 prompts (GenAI-Bench train + OCR train) x 16 = 40k trajectories, z_t at every step.
# Eval: same harness/settings as eval10_stitchvm (paired, H200), all StitchVMs incl. v1 A/B.
set -e
export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH
cd /user/home/b.nabais/flow_grpo
export TOKENIZERS_PARALLELISM=false
O=logs/stitchvm
B="python scripts/stitchvm_build.py"
OAI=openai/clip-vit-large-patch14
# smoke test of the new code paths (1-2 min)
$B traj --max-prompts 4 --images-per-prompt 2 --gen-batch 4 --traj-dir traj_smoke
$B train --data traj --traj-dir traj_smoke --clip asiimo/noisyclip --teacher $OAI --head d1 --j 3 --epochs 1 --batch 4 \
  --n-init 8 --n-val 8 --val-frac 0.5 --warmup 1 --name smoke
rm -rf $O/traj_smoke $O/smoke
# data
[ -f $O/traj/meta.json ] || $B traj
# models
$B train --data fwd  --clip asiimo/noisyclip --teacher $OAI --head d1 --j 3 --name A1_nctail_oaiteach_fwd
$B train --data traj --clip asiimo/noisyclip --teacher $OAI --head d1 --j 3 --name A2_nctail_oaiteach_traj
$B train --data traj --clip $OAI --head d1 --j 3 --name B2_oai_traj
# paired evaluation
python scripts/phase1_noisyclip.py --num-prompts 128 --images-per-prompt 4 --batch-size 8 --num-steps 10 --eta 1.0 \
  --decode-every 5 --seed 0 --noisyclip asiimo/noisyclip --phi logs/phase1_noisyclip/sd15_50steps/phi.npy \
  --stitchvm $O/A_noisyclip $O/B_openai $O/A1_nctail_oaiteach_fwd $O/A2_nctail_oaiteach_traj $O/B2_oai_traj \
  --out logs/phase1_noisyclip/eval10_stitchvm_v2
