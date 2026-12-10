# Project: cheaper text-in-image generation with Flow-GRPO (thesis project)

## Main goal (from the user, verbatim)

> **Steering the "Latent Spark" (Early Trajectory Optimization):** Focus Flow GRPO policy updates on the critical
> initial flow-matching timesteps ($t \in [1.0, 0.5]$)—where global layout, spatial composition, and character
> structures form—to generate legible text in significantly fewer total sampling steps.
>
> **Eliminating VAE Overhead via Noisy CLIP:** Build directly on your colleague's Noisy CLIP research to evaluate
> text-image semantic alignment directly on noisy latents ($z_t$), bypassing full image generation rollouts and
> eliminating $100\%$ of intermediate VAE decoding bottlenecks during RL reward evaluation.
>
> **Compute Cost & Step Reduction:** Reduce the total number of ODE denoiser steps required for high-quality
> text-in-image generation (e.g., cutting generation down from 40–50 steps to 10–15 steps), drastically lowering
> inference latency, VRAM consumption, and total energy usage.

## Project plan: "Steering the Latent Spark: Process-Oriented Alignment for Diffusion Models"

Source: supervisor's slides + proposal doc (Google Slides 1soa9_17N..., Google Doc 1Aouj6_MlxwzzRavaUyzzluFNrF2YUG6WIcFDaDONiOU).
Lab: João Magalhães (NOVA). The "colleague" is **Vasco Ramos**; NoisyCLIP = *Ramos, Cohen, Szpektor, Magalhães,
"Beyond the Noise: Aligning Prompts with Latent Representations in Diffusion Models", ECCV 2026*.
(`Thesis_Plan.pdf` in the repo root is a corrupted upload of Vasco's unrelated 2024 dissertation plan on
instructional video; ignore it.)

Idea: move from Outcome Reward Models (score only the final image) to a **Process Reward Model (PRM)** that scores
text-image alignment on intermediate noisy latents z_t, and use it inside GRPO for step-level credit assignment,
early detection of misalignment and pruning of doomed trajectories (compute savings).

- **Phase 1 - Noise-aware PRM (NoisyCLIP).** Score alignment of z_t with the prompt without a VAE decode.
  Option A (NoisyCLIP): project the 4-channel latent (via the predicted clean state x0_hat) to RGB with a fixed
  linear matrix Phi(z_t), then CLIP; reported ~90% correlation with the final score midway (t ~ 25 of 50). NoisyCLIP
  is trained on an LLM-generated dataset of aligned / subtly and majorly misaligned prompts. Option B: StitchVM
  (diffusion backbone layers stitched to a reward-model tail). Open question: start with A or B.
  Reward shape question: strict/binary step thresholds vs smooth margins (partial-credit rewards can stall GRPO).
  Evaluation: GenAI-Bench; NoisyCLIP error categories Count, Color, Background, Subject swap.
- **Phase 2 - Trajectory sampling & scoring / conformal early pruning.** Flow-GRPO-style SDE sampling, groups of
  G=4-8, train rollouts with ~10 steps. Query the PRM at intervals (e.g. every 5 steps); trajectory reward = sum of
  step rewards. Calibrated early pruning (Conformal Risk Control threshold lambda_hat with 1-alpha guarantee;
  Conf-OT for drift across noise levels): stop trajectories below lambda_hat midway (e.g. step 20/50, up to ~50%
  rollout compute saved). Open question: where is the ideal t_prune.
- **Phase 3 - Critic-free GRPO update** with group-normalised advantages of the cumulative PRM reward; KL penalty to
  the reference model against reward hacking (tuning it is an open question).
- Open question from the slides: should early steering target global layout (t ~ 20-30 of 50) or details (t < 15)?

Why SD1.5: NoisyCLIP's linear RGB projection is for **4-channel** latents (SD1.x family).
The user's own summary also targets step reduction (40-50 -> 10-15 inference steps) and mentions legible text.
**Open decision:** the slides' task is prompt alignment (GenAI-Bench, compositional prompts), while the work so far
used an OCR/text-rendering task. Confirm with the user/supervisor which task the PRM + GRPO should target.

## Constraints and context

- The supervisor asked to use **Stable Diffusion 1.5** (`runwayml/stable-diffusion-v1-5`), not SD3. SD1.5 is an
  epsilon-prediction DDPM model, not flow matching: "t in [1.0, 0.5]" maps to the high-noise first half of the DDIM
  schedule (steps 0-4 of 10, DDIM timesteps ~901-501). GRPO log-probs come from a stochastic DDIM step
  (`flow_grpo/diffusers_patch/ddim_with_logprob.py`), DDPO-style.
- Task: OCR reward (PaddleOCR, CPU) + CLIPScore, `reward = 80*ocr + clipscore`.
- The user writes in Portuguese or English; answer in the language of their message.

## Cluster / environment (important)

- SLURM cluster. `conda activate` does NOT work inside batch jobs: every `.slurm` script must contain
  `export PATH=/user/home/b.nabais/.conda/envs/flow_grpo/bin:$PATH`. From an interactive shell use
  `/user/home/b.nabais/.conda/envs/flow_grpo/bin/python` (the shell can lose the env).
- Nodes: `novasearchdl` (A100-SXM4-40GB, slow when shared), `nscluster` (A100-PCIe-40GB), `nsdl2` (H200, fast).
  **The GPU type changes the samples for the same seed** (base eval 0.113 on A100 vs 0.131 on H200). Paired
  comparisons must run on the same GPU type; the A100 reference runs need `sbatch --exclude=nsdl2`.
- W&B runs are offline (`WANDB_MODE=offline`, folders in `wandb/`); the user syncs them to
  `bs-nabais-nova-fct/flow_grpo`. `scripts/wandb_offline_metrics.py <wandb/offline-run-...>` reads them locally.
- Claude's background watchers stop when the session ends; on resume, check `squeue -u $USER` and the logs first.

## Code map (SD1.5 work)

| File | Purpose |
|---|---|
| `scripts/train_sd15.py` | GRPO training for SD1.5. `config.sample.reward_mode` = `final` (reward of finished image, used now) or `intermediate` (x0 previews, old). `config.sample.eval_sampler` = `train` (fixed-seed eval with the training sampler) or `standard` (40-step DDIM). |
| `flow_grpo/diffusers_patch/sd15_pipeline_with_logprob.py` | Sampling with an SDE window (stochastic DDIM inside, deterministic outside); optional `sde_generator` for seeded evals. |
| `config/grpo.py` | SD1.5 configs: `general_ocr_sd15_*` (see "Experiment log"). |
| `dataset/ocr_simple/` | Short 1-2 word OCR prompts (train 1088 / test 128, disjoint words); `make_prompts.py` regenerates. |
| `scripts/eval_intermediate_latents.py` | Samples N images/prompt, decodes the x0 preview at **every** step, scores it, reports per-step reward, ranking agreement with the final image and timings. Supports `--lora`, `--num-steps`, `--eta`, `--sde-window-size/range`. Launch with `sbatch [--exclude=nsdl2] eval_latents.slurm <args>`. |
| `scripts/compare_evals.py` | Paired comparison of several `eval_intermediate_latents` runs (same prompts/seeds) vs the first one. |
| `scripts/early_selection.py` | Offline simulation of early pruning / best-of-N vs compute from saved per-step rewards. |
| `scripts/eval_paired.py` | Paired comparison of the fixed-seed evals inside one training log. |
| `scripts/reward_progress.py` | Per-epoch training OCR from a training log (its "total" column is wrong when the reward tensor print is truncated, e.g. 4-step windows). |
| `flow_grpo/noisyclip_scorer.py` | **Placeholder, not usable** - see "Noisy CLIP" below. |

Evaluation rule learned the hard way: in-training evals (512 images) produced two false "gains" (z=2.5, z=1.8).
Only claim an improvement after an **independent paired check**: `eval_intermediate_latents.py` with 1024 images
(128 prompts x 8), `--seed 2024`, same sampler as the reference, same GPU type, compared with `compare_evals.py`
against `logs/intermediate_eval/win4_base` (A100, 4-step window in steps 2-7) or a matching base run.

## Status (2026-11-09)

### GRPO training on SD1.5: has not improved OCR yet
All runs: base OCR ~0.12, exact match ~2%. Independent checks vs base (OCR difference, z):

| Setup | Result |
|---|---|
| Rewards from x0 previews only (original) | nothing learned (previews before step 5 do not predict the final image) |
| Final reward, 2-step window steps 0-4 (= the "latent spark" region), 32 prompts/epoch | +0.011 (z=1.0) |
| 2-step window steps 2-7 | flat |
| 4-step window steps 2-7 | -0.002 / +0.002 |
| + clip_range 1e-3 | -0.011 (z=-1.4) |
| + 1 optimizer step/epoch | -0.021 (z=-2.9) at ep30, -0.002 at ep90 |
| + 1 step/epoch, lr 3e-4 | +0.0005 (z=0.1) |

Diagnostics (W&B): reward signal exists (no zero-variance groups, reward std ~22); policy moves very little per
update (approx_kl ~1e-7); CLIPScore rises slightly (+0.002..+0.009), so training changes the model, not towards
legible text. Likely issue: SD1.5 almost never renders the target text, so groups contain no good sample.

### Per-step findings (solid, base and trained models alike, 10-step sampler)
- Preview OCR reaches ~95% of final at step 5 and 100% at step 6; within-group ranking agreement with the final
  reward: 0.45 (step 5), 0.60 (6), 0.70 (7), 0.79 (8). Steps 1-3 carry no usable signal.
- Early exit (output the step-k x0 preview): step 6 keeps final OCR (0.127 vs 0.125), CLIP 0.947 vs 0.973.
- Scoring one preview (VAE decode + OCR on CPU) costs ~1.4 UNet steps -> the VAE/OCR overhead is real.
- Early pruning (`scripts/early_selection.py`, i.e. the Phase 2 question "where is t_prune"): with the OCR reward
  and decoded previews, pruning only pays at step 6-7 of 10 and saves <= ~20% even with free scoring, because
  previews before step 5 carry no ranking signal. To redo with the NoisyCLIP PRM and a conformal threshold.

### NoisyCLIP: the scorer in the repo is a placeholder, not NoisyCLIP
`flow_grpo/noisyclip_scorer.py` creates a **randomly initialised, untrained** `LatentCLIPAdapter` (no weights are
loaded), mean-pools the latent over space and expects 16-channel SD3 latents. Its scores are random, and it is not
the published method (linear RGB projection of 4-channel latents + CLIP). The `noisyclip_sd3_fast` config trained
against it. Needed: Vasco Ramos' NoisyCLIP code/weights (ECCV 2026).

### Phase 1 prototype results (2026-11-09, `scripts/phase1_noisyclip.py`, `logs/phase1_noisyclip/sd15_50steps`)
Base SD1.5, 128 GenAI-Bench prompts x 4 seeds, 50-step DDIM (eta 0), CLIP ViT-L/14, Phi = affine 4->3 fitted by
least squares on 32 held-out prompts (R^2 0.82-0.86). Untrained (no NoisyCLIP fine-tuning).
- Cost per image: Phi(x0_hat)+CLIP 6 ms = **0.10 UNet steps**; VAE decode+CLIP 103 ms = 1.62 UNet steps (~16x).
- Detecting a random wrong prompt (own > mismatched): Phi(x0_hat) 93% at step 6/50, 97% at 10, 100% from 14.
- Predicting the final image's CLIP score (Spearman): Phi(x0_hat) 0.16 (20%), 0.49 (40%), 0.62 (60%) and
  **plateaus at ~0.65 even at the last step**; within-prompt ranking plateaus at ~0.4. VAE(x0_hat): 0.63 (40%),
  0.83 (60%), 0.94 (80%); within-prompt 0.33 / 0.64 / 0.77.
- Phi(z_t) (no x0 prediction) is useless until late (negative correlation before ~55%).
- Interpretation: the untrained projection has a ceiling - CLIP on a 64x64 linear RGB projection is not the same
  signal as CLIP on the decoded image. The paper's ~90% at mid-trajectory presumably comes from NoisyCLIP's
  training. Next: train a noise-aware scorer (e.g. distil CLIP(VAE(x0)) / final-image CLIP into a model on
  Phi(x0_hat_t) or on latents, with aligned + misaligned prompts), compare with a tiny decoder (TAESD) baseline,
  and add subtle negatives (count/color/subject swaps). Ideally get Vasco's NoisyCLIP code/weights first.

### Phase 1: own noise-aware scorer (2026-11-09)
- Data: `scripts/phase1_make_data.py` (+ `make_phase1_data.slurm`, 4 shards): 1440 GenAI-Bench training prompts x 2
  seeds, 50-step DDIM, Phi(x0_hat_t) + x0_hat_t at 25 timesteps + CLIP embedding of the final image ->
  `logs/phase1_data/sd15_50steps/` (3.2 GB). The 32 calibration + 128 eval prompts are excluded (verified).
- Model: `scripts/phase1_train_scorer.py` (+ `train_phase1_scorer.slurm`): CLIP ViT-L/14 vision tower + LoRA r16
  (3.4M trainable) on Phi(x0_hat_t) + timestep MLP, distilled to the final image's CLIP embedding; score =
  cos(prediction, CLIP text embedding). 3 epochs = 8 min on H200; converges after 1 epoch.
- distill_v1 (`logs/phase1_scorer/distill_v1`), held-out training prompts, cos(prediction, final image embedding):
  untrained 0.53 (t=961) / 0.72 (t=601) / 0.74 (t=401); trained **0.80 / 0.91 / 0.93**.
- Evaluation on the 128 eval prompts: `phase1_noisyclip.py --scorer <dir> --phi <the scorer's Phi>`.
- **Result (`logs/phase1_noisyclip/sd15_50steps_trained_v1`, 512 images, never-seen prompts)**, Spearman with the
  final CLIP score / within-prompt Spearman, at 20% / 40% / 60% / 80% of 50 steps:
  trained 0.44/0.33, 0.77/0.48, 0.85/0.53, 0.86/0.61 | untrained Phi 0.17/0.06, 0.50/0.26, 0.62/0.34, 0.65/0.39 |
  TAESD 0.25/0.19, 0.65/0.37, 0.80/0.55, 0.91/0.74 | VAE 0.22/0.13, 0.64/0.35, 0.82/0.60, 0.94/0.75.
  Trained scorer is the best predictor up to ~60% (it predicts the outcome; decoders measure the current preview)
  and plateaus at 0.86 / 0.62 afterwards. Wrong-prompt detection: 94% at step 2, 100% from step 8 (earliest of all).
  Cost per image: trained 0.16 UNet steps, Phi 0.11, TAESD 0.31, VAE 1.78. (Paper: ~0.9 correlation at mid-run.)
- Limits: target is CLIPScore (weak for composition); negatives are random prompts only; 64x64 projection input
  caps the ceiling. Ideas: latent input (x0_lat saved in the data), higher-res projection, subtle negatives.

### Phase 1 follow-ups (2026-11-09): skills, robustness, subtle negatives, v2 scorer
- **Per-skill breakdown** (`scripts/phase1_skill_breakdown.py <run>`): the v1 scorer behaves similarly on all GenAI-Bench
  skills; weakest within-prompt ranking on spatial/action relations (0.34-0.42 at 40-60%). Random wrong-prompt test
  is 100% everywhere, so it cannot separate skills.
- **Robustness** (`logs/phase1_noisyclip/robust_*`, v1 trained on 50-step eta=0 only), Spearman / within-prompt at 40%:
  15 steps 0.72/0.46, 10 steps 0.64/0.38, 50 steps eta=1 0.80/0.40, 10 steps eta=1 (GRPO-like) 0.60/0.34; still the
  best predictor in the first half everywhere (decoders 0.45-0.66 / 0.25-0.37); ~0.05-0.1 below the 50-step result.
  Retrain on 10-step stochastic data before Phase 2/3.
- **Subtle negatives**: `scripts/phase1_make_negatives.py` (Qwen2.5-7B-Instruct, `make_negatives.slurm`) ->
  `dataset/genai_bench/negatives.json`: minimal edits per prompt for count/color/background/subject/relation (1600
  prompts; non-null 383/1004/1353/1592/1216). Some edits are near-synonyms (baker->chef): noisy labels.
  `phase1_noisyclip.py --negatives` scores them; `scripts/phase1_negatives_report.py <run>` reports per category.
- **Result (A100, paired, `logs/phase1_noisyclip/neg_eval_{v1,v2_neg,v2_lat,v2_lat_neg}`)**: CLIP on the FINAL image
  prefers the true prompt over the subtle negative only 81% of the time (count 0.76, color 0.79, background 0.88,
  subject 0.91, relation 0.66) - this is the ceiling of a CLIP-distilled PRM. The trained scorer reaches 0.77 at 20%
  and ~0.80 from 40% (agreement with CLIP's final verdict 0.85 at 20%, 0.91 at 40%); TAESD/VAE are at 0.71 at 20%.
  So the PRM already makes CLIP's final judgement early; to judge composition better the *teacher* must change
  (e.g. VQAScore / a VLM judge), not the student.
- **v2 scorers** (`scripts/phase1_train_scorer.py --latent-input` adds a conv decoder on x0_hat latents ->
  RGB residual at 256x256; `--negatives` adds a margin-distillation loss):
  `v2_lat` is the best: Spearman with final 0.82 (40%), 0.88 (60%), 0.90 (end) vs v1 0.78/0.85/0.85; within-prompt
  +0.02..+0.07 (significant at 50-60%). The negative-margin loss gives no gain (already at the CLIP ceiling) and
  slightly hurts ranking -> drop it. Default scorer from now on: `logs/phase1_scorer/v2_lat`.

### Scorer for the GRPO setting + Phase 2 pruning (2026-11-10)
- `logs/phase1_scorer/v2_lat_10steps_eta1`: v2_lat retrained on 10-step eta=1 trajectories (1440 prompts x 4 seeds,
  every step; `logs/phase1_data/sd15_10steps_eta1`). Eval at 10 steps eta=1 (H200, paired with v1 and the 50-step
  v2_lat), Spearman / within-prompt at step 4, 5, 6 of 10: **0.68/0.42, 0.80/0.50, 0.86/0.61** vs v1 0.60/0.34,
  0.70/0.41, 0.77/0.49 (within-prompt +0.07..+0.12, significant from step 5); end 0.90/0.68 vs TAESD 0.93/0.74.
  Use this scorer for Phase 2/3.
- Phase 2 offline pruning: `scripts/phase2_conformal_pruning.py <run>` (Conformal Risk Control on the gap to the
  group leader; risk = best-final trajectory pruned, or fraction of top half pruned). 10-step eta=1, G=4, new scorer:
  alpha=0.1 -> best at step 5: prunes 33%, saves **15%** of UNet compute (TAESD 7%, VAE negative: its cost exceeds the
  savings); alpha=0.2 -> step 4, prunes 41%, saves **23%** (TAESD 17%). Test risk ~= alpha (guarantee holds within
  noise). Regret is tiny (~0.001-0.003 CLIPScore), i.e. the pruned "best" is nearly tied with the kept one, so the
  "best" risk is strict. 50-step deterministic: 20-24% at step 20-25. Savings capped by G=4 and one pruning point.

### Phase 2 with G=8 and multi-point pruning (2026-11-10)
Data: `logs/phase1_noisyclip/eval10_G8_v2_lat_10steps_eta1` (128 held-out GenAI-Bench prompts x 8, 10 steps eta=1,
scorer v2_lat_10steps_eta1). `scripts/phase2_conformal_pruning.py --multi 3 4 5 6 3,5 4,6 ... --group-size G
--risk best|top|regret --delta d` (one lambda in units of the per-step within-group std, calibrated by CRC on half
the prompts, tested on the other half, 40 random splits). Within-group std of the final CLIP score: 0.021.
UNet compute saved at alpha=0.1 (test risk ~0.09-0.10 in all rows, guarantee holds):
| risk | G=4 | G=8 |
| best image of the group never lost (p<=0.1) | 14% (prune at step 6) | 17% (step 6, 47% pruned) |
| best kept within 0.005 of the best | - | **22%** (step 6, 58% pruned) |
| best kept within 0.01 of the best | - | 24% (step 6, 63% pruned) |
alpha=0.2, best: 23% (G=4) / 24% (G=8, steps 4+6). TAESD saves 10-18%, VAE <= 5% (often negative: decode cost).
Multi-point pruning (3+5, 4+6, 2+4+6) does not beat a single checkpoint at step 6 (= t_prune ~ 60% of the
trajectory) with a shared lambda. The ceiling: a trajectory pruned at step 6 of 10 saves only 40% of its steps, and
before step 4-5 the PRM is not reliable enough to prune hard. Larger G helps a little.

### What already maps onto the plan
- `eval_intermediate_latents.py` already computes x0_hat at every step and scores it -> the harness for Phase 1
  (swap the VAE decode for the linear projection, compare with decoded CLIP and with the final score per step).
- `early_selection.py` -> Phase 2 pruning analysis; the per-step ranking-agreement metrics answer "t_prune".
- `train_sd15.py` with `reward_mode="intermediate"` -> Phase 3 skeleton (currently uses deltas of step rewards; the
  plan uses the sum of step rewards).

### Step-reduction baseline (2026-11-10, OCR task, base SD1.5, DDIM eta=0, 1024 images, seed 2024, H200)
`logs/intermediate_eval/h200_eta0_{4,6,8,10,20,50}steps/`. Final OCR / CLIP / exact match:
4 steps 0.047/0.819/0.00 | 6 0.065/0.923/0.01 | 8 0.097/0.953/0.01 | 10 0.118/0.967/0.02 | 20 0.160/0.977/0.04 |
**50 0.193/0.975/0.04**. (A100 cross-check: 6 steps 0.067, 8 steps 0.095.) 10 steps keep 61% of the 50-step OCR,
20 steps 83%; CLIP saturates by ~10-20 steps. Target for the thesis: a 10-15-step model at the 50-step level.

### Phase 3: GRPO for prompt alignment + text rendering together (started 2026-11-10)
User decision (2026-11-10): focus on prompt alignment but keep great text rendering -> train both.
- Prompts `dataset/mixed_align_ocr/train.txt`: 1440 GenAI-Bench training prompts + 1088 OCR prompts (held-out
  eval prompts of both excluded). Reward (`flow_grpo/mixed_reward.py`, `reward_mode="mixed"` in train_sd15.py):
  100*alignment + 80*OCR (OCR only if the prompt has a quoted text). Per-prompt advantage normalisation.
- `mixed_sd15_prm_1gpu` (our method): alignment = noise-aware PRM v2_lat_10steps_eta1 on x0_hat at steps 4,6,8,10,
  averaged (no VAE); job 626354, `logs/phase3/mixed_prm`. `mixed_sd15_orm_1gpu` (baseline): alignment = CLIP-L on
  the final image; job 626360, `logs/phase3/mixed_orm`. Both: 10 steps, stochastic DDIM at all steps, all 9
  transitions trained, lr 3e-4, clip 1e-3, KL beta 0.04, 32 prompts x 8 images/epoch, ckpt every 10 epochs
  (checkpoint-N, N = 2 x epoch). approx_kl ~2e-4 (vs 1e-7 in the old OCR runs): the policy now moves.
  Launchers `train_phase3_{orm,prm}.slurm` (need distinct `--main_process_port`, two runs share nsdl2).
- Eval: `scripts/phase3_eval.py` (10-step deterministic DDIM, fixed per-image seeds -> paired): 128 held-out
  GenAI-Bench prompts x 4 (CLIP-L, PickScore = independent judge, subtle-negative accuracy) + 128 OCR test prompts
  x 4 (OCR, exact, CLIP). `scripts/phase3_compare.py base_10steps <runs>` -> diffs with 95% bootstrap CIs.
  `scripts/phase3_autoeval.sh` (nohup) evaluates every checkpoint automatically -> `logs/phase3_eval/<run>_checkpoint-N`.
- Base references (H200): 10 steps CLIP 0.2812, PickScore 0.812, neg-acc 0.819, OCR 0.094, exact 1.6% |
  20 steps 0.2829 / 0.822 / 0.827 / 0.142 / 2.3% | 50 steps 0.2825 / 0.826 / 0.824 / 0.138 / 2.3%.
  (OCR differs from the earlier step-reduction table: different seeds, 4 vs 8 images, 512 images.)

### Phase 3 confirmation (2026-11-10, `logs/phase3_confirm/`, seed 2024, 8 imgs/prompt, 1024+1024 images, H200)
**The PRM run's OCR gain did NOT reproduce**: prm checkpoint-120 OCR 0.107 vs base 0.103 (+0.005, CI -0.008..+0.017),
exact +0.6pp n.s.; in-training eval had said +0.026* -> selection effect (best of 12 checkpoints, 512 images), the
third false gain. orm checkpoint-120: OCR +0.004 n.s., align PickScore -0.002*. Alignment CLIP/neg-acc unchanged for both.
Base 20 / 50 steps vs 10: OCR +0.049* / +0.079*, PickScore +0.008* / +0.011*. Phase 3 has no confirmed gain yet.

### Phase 3 curricula (supervisor's suggestion, submitted 2026-11-10 ~14:00)
Two schedulers on top of `mixed_sd15_prm_1gpu` (one change each + both):
- `mixed_sd15_prm_wsched_1gpu` (job 626630): reward-weight curriculum `sample.weight_schedule=(60, 0.5)`: over 60
  epochs OCR weight 0 -> 80, alignment 100 -> 50 (alignment first, text later; never 0). Only the ratio matters
  (per-prompt normalisation), only on text prompts. `MixedReward.set_epoch`.
- `mixed_sd15_prm_ssched_1gpu` (626631): denoising-steps curriculum `sample.steps_schedule=[(0,4),(20,6),(40,8),
  (60,10)]` (supervisor said 2 -> 10; 2 steps give SD1.5 images with no usable content, base 4 steps OCR 0.047).
  PRM at `prm_fracs=(0.4,0.6,0.8,1.0)` of the current trajectory. Trainer uses manual gradient accumulation when
  steps_schedule is set (Accelerator gas=1, step when j is the last transition and (i+1) % gas == 0, loss scaled by
  1/(gas x transitions)) -> still 2 optimizer steps/epoch. `steps_at(config, epoch)` in train_sd15.py.
- `mixed_sd15_prm_both_1gpu` (626632): both.
- Scorer check at 4/6 steps (only trained on the 10-step grid): jobs 626633/626634 -> `logs/phase1_noisyclip/eval{4,6}_v2_lat_10steps_eta1`.
  Result: works. 4 steps: Spearman/within at step 2 0.67/0.35, step 3 0.83/0.63; 6 steps: step 3 0.71/0.44, 4 0.81/0.58,
  5 0.86/0.64 (similar to 10 steps at the same fraction).
- First epochs: 4-step runs have approx_kl ~0.02-0.04 after one update (10-step: ~2e-4; pre-update KL is 0, so log-probs
  match), clipfrac ~0.9 -> clip 1e-3 cuts most gradient in the 4-step phase. Not a bug.
- Checkpoints auto-evaluated at 10 steps by `scripts/phase3_autoeval_runs.sh` (nohup, log `logs/phase3_autoeval2.log`).
- Cluster full on 2026-11-10 (147 pending jobs): curriculum jobs got `nice=50` so the confirmation evals
  (626597-626601, `logs/phase3_confirm/`, seed 2024, 8 imgs/prompt, base 10/20/50 + prm/orm checkpoint-120) go first.
- Meeting report (artifact): https://claude.ai/artifact/VQq6aaQJ2tiJ3p6FbkyLCE, built by
  `scripts/report/build_report.py` + `template.html` (reads the result files, writes latent_spark_report.html next
  to itself; rebuild and republish to the same URL).

## Running experiments
- Step-reduction baseline (OCR task, base SD1.5, eta=0, 1024 images, seed 2024, A100): 4 steps done (job 626258);
  6/8/10/20/50 resubmitted 2026-11-10 (jobs 626338-626342, A100 too busy: only 6 (OCR 0.067, CLIP 0.923; 4 steps
  0.053/0.819) and 8 kept; all of 4/6/8/10/20/50 rerun on H200 in parallel, jobs 626346-626351 ->
  `logs/intermediate_eval/h200_eta0_{N}steps/`; `--score-every` 1/1/1/2/5 because OCR on CPU costs ~15 min
  per scored step) -> `logs/intermediate_eval/infer_eta0_{N}steps/`. The first 6-20 step jobs were cancelled on
  2026-11-09 when switching to Phase 1.
- 2026-11-10: v2_lat retrained for the GRPO setting: data 10-step eta=1, 4 seeds/prompt, every step
  (`logs/phase1_data/sd15_10steps_eta1`, jobs 626329-626332) -> training 626343 (`logs/phase1_scorer/v2_lat_10steps_eta1`)
  -> eval 626344 at 10 steps eta=1 on nsdl2 (`logs/phase1_noisyclip/eval10_v2_lat_10steps_eta1`), paired with the
  50-step-trained v2_lat under the same setting (626345, `eval10_v2_lat`).

## Next steps (following the 3 phases)
1. Decide the task (prompt alignment on GenAI-Bench as in the slides, or OCR/text) and get NoisyCLIP code/weights.
2. Phase 1: implement the NoisyCLIP Option-A scorer for SD1.5 (x0_hat -> linear 4->3 RGB projection -> CLIP) in
   the per-step harness; measure per timestep its correlation with the final score and its cost vs VAE decode.
3. Phase 2: per-step ranking agreement of the PRM -> t_prune; conformal threshold for early pruning.
4. Phase 3: GRPO with the cumulative PRM reward, KL penalty, window in the early "latent spark" steps.
5. Step-reduction baseline (running): quality vs number of steps for base SD1.5, plus a 40/50-step reference.

### 2026-11-10 15:07: all Phase 3 training jobs cancelled by root (admin)
626354 (prm, last ckpt checkpoint-200 = epoch 100), 626360 (orm, checkpoint-200), 626630 wsched (epoch 4, no ckpt),
626631 ssched / 626632 both (epoch 11, checkpoint-20), plus pending evals; the nohup auto-eval watchers died too.
Likely reason: 5 trainings + evals at once on the shared nsdl2. train_sd15.py has no resume (config.resume_from unused).
Ask the user before resubmitting.
Resubmitted 2026-11-10 (user: in order, prm/orm stay as they are): serial chain on nsdl2 via afterany dependencies,
wsched 626748 -> ssched 626749 -> both 626750, each 100 epochs (`--config.num_epochs=100` in the slurm files;
train_sd15.py now breaks at epoch >= num_epochs after saving the checkpoint). Old partial outputs moved to
`logs/phase3/mixed_prm_{ssched,both}_cancelled1110` and `logs/phase3_eval/cancelled1110/`.
Auto-eval: nohup `phase3_autoeval_runs.sh`, log `logs/phase3_autoeval3.log`.

### Curricula results (2026-11-11, in-training eval, 512 imgs/set, vs base 10 steps)
- wsched (626748, done 01:23, 4.5h): OCR +0.005..+0.022 at every checkpoint, significant at ep 30/40/90 (0.115 vs 0.094);
  exact n.s.; CLIP/neg-acc flat; PickScore -0.001..-0.002 mid-run (sig ep 20/30/60), ~0 at end. Most consistent run so far.
- ssched (626749, done 09:07, 3.5h): approx_kl/clipfrac per 20-epoch block 7.7e-3/0.64 (4 steps), 4.8e-4/0.26 (6),
  1.8e-4/0.17 (8), ~8e-5/0.13 (10). Its evals queued (626861-626874, temporarily held so confirmations go first;
  `logs/release_held.log` releases them).
- both (626750): running/pending. prm/orm checkpoint-200 evals: 626878/626879.
- New-seed confirmations: 626875 wsched ep30, 626876 wsched ep100 (final, pre-chosen), 626877 ssched ep100 ->
  `logs/phase3_confirm/{wsched,ssched}_checkpoint-N` (LoRAs copied to `logs/phase3/confirm_ckpts/`).
- Report: builder now has CONF_LAB, curricula chart, run-details table; free text in `scripts/report/curr_note.html`
  (confirmation interpretation) and `curr_glance.html` (glance bullet) if present.
- 2026-11-11: user wants **one job at a time** on the cluster. All pending jobs chained with afterany:
  626875 -> 626876 -> 626877 (confirmations) -> 626878/626879 (prm/orm ckpt-200 evals) -> 626861..626874 (ssched evals)
  -> 626750 (both training) -> 626880 (`eval_phase3_all.slurm mixed_prm_both`: evals all its checkpoints in one job).
  The auto-eval and release watchers were stopped. New jobs: chain after the last one, never in parallel.
- 2026-11-11 meeting material: guião (Claude Doc) https://claude.ai/artifact/1Cobu6AZ8goAMKqeFrAQkm (Portuguese, points 1-8,
  questions, glossary); visual companion https://claude.ai/artifact/UZ9m2MP3zPJr4SN9XJNdND built by
  `scripts/report/build_visual_guide.py` -> `latent_spark_visual.html` (reads results; rebuild + republish same path
  when confirmations / ssched evals arrive).

### 2026-11-11 afternoon: supervisor feedback + confirmations
- Confirmations (new seeds, 1024 imgs/set vs base 10): **wsched epoch 100 (pre-chosen final) OCR +0.0135
  [+0.0007, +0.0269]* (0.116 vs 0.103), exact +0.9pp (borderline), OCR-set PickScore +0.002*, alignment unchanged**
  = first OCR gain that passes the independent check (still far below base 20 steps +0.049). wsched ep30 +0.006 n.s.;
  ssched ep100 +0.000 n.s.; ssched in-training evals flat (one sig. checkpoint, ep70); prm/orm ep100 OCR +0.011/+0.017 n.s.
- Supervisor: liked the work; (1) investigate WHY OCR does not improve: hyperparameters, signal strength, in-group
  variance, gradients; (2) do NOT train our own CLIP scorer, use NoisyCLIP from HF; (3) curricula must not start OCR at 0.
- NoisyCLIP = HF `asiimo/noisyclip` (code github.com/novasearch/noisyclip): CLIP ViT-L/14, only the vision tower
  fine-tuned (text tower verified identical to openai/clip-vit-large-patch14; repo has no tokenizer -> fallback in
  `Clip`), trained on SDXL **noisy latents z_t** (UNet input) rendered with a fixed linear map (`nc_project` in
  phase1_noisyclip.py). Made for SDXL latents: must check it on SD1.5.
- Added: `phase1_noisyclip.py --noisyclip asiimo/noisyclip` (methods nc_zt / nc_x0 / nc_x0phi); `MixedReward(align=
  "noisyclip", noisyclip_input=zt|x0|x0phi)`; pipeline x0_callback now gets (i, t, x0, z_t); weight_schedule
  (ramp, align_end_frac, ocr_start_frac); configs `mixed_sd15_nc_1gpu`, `mixed_sd15_nc_wsched_1gpu` (OCR 40->80),
  `mixed_sd15_nc_both_1gpu`; launchers train_phase3_nc{,_wsched,_both}.slurm (100 epochs). Not submitted yet.
- `scripts/diag_ocr_signal.py` (+ diag_ocr.slurm): per-group OCR signal + per-sample policy-gradient analysis
  (SNR at batch 128, OCR vs alignment part, per-transition share, KL-gradient ratio). W&B already shows: beta*KL ~20%
  of |policy loss|; training OCR only 0.230 -> 0.243 over 100 epochs (PRM run); max_grad_norm = 1.0.
- Queue (serial): 626750 both (running) -> 626880 eval_all both -> 626995 diag (base, prm ep100, wsched ep100)
  -> 626996 phase1 NoisyCLIP eval (`logs/phase1_noisyclip/eval10_noisyclip`, paired with eval10_v2_lat_10steps_eta1).
- 2026-11-11 ~17:10: user chose to cancel 626750 (both, epoch 51; ckpts to ep50 kept) and 626880; diag 626995 now first.
- **OCR diagnostic results (2026-11-11, job 626995, A100, `logs/diag_ocr_signal/*.json`, 32 text + 16 align prompts x 8,
  training sampler; base / prm ep100 / wsched ep100):**
  - Signal is NOT missing: OCR within-group std 0.24-0.28, range 0.63-0.71; 72-78% of text groups have an image with
    OCR >= 0.5, 41-50% contain an exact match. OCR = 80-88% of within-group reward variance on text prompts; advantage
    correlates 0.97-0.99 with OCR. (The old "no good sample in the group" explanation was for the long prompts.)
  - **57% of the policy-gradient norm comes from the LAST transition (t=101->1)**, cos 0.96 with the total; every other
    transition 1.5-8% (cos ~0.1). Tiny sigma at the last DDIM step -> huge log-prob gradients; the update mostly
    tweaks the final step, not steps 3-5 where text forms.
  - Gradient SNR: the first estimate (0.58 at 128, "1.0 at 384") was WRONG - it is the pure-noise value (||mean|| is
    inflated by the noise; raw SNR at the measured N=384 was 0.99-1.02 for every model and every transition).
    Bias-corrected signal/noise: base ~0.09-0.11 at 128 samples (0.3 at 1024), trained models ~0 (not detectable).
    The policy-gradient signal per update is tiny; the per-transition "norm share" is mostly noise norm.
  - KL-penalty gradient = 0.72x (prm) / 1.16x (wsched) the policy gradient at the end of training (beta 0.04), nearly
    orthogonal to it -> KL holds the model back as much as the reward pushes it (also likely last-step dominated).
  - OCR and alignment gradient parts are orthogonal (cos 0.01-0.05) and of similar norm on the mixed batch.
  - Grad-norm clipping (1.0) never triggers (expected grad norm ~0.002-0.004).

### NoisyCLIP (HF) on SD1.5 + fixed GRPO run (2026-11-11 evening)
- **NoisyCLIP check** (626996, `logs/phase1_noisyclip/eval10_noisyclip`, 10 steps eta=1, 512 imgs). Spearman with the final
  CLIP score / within-prompt / wrong-prompt detection, at step 5 and step 10 of 10:
  nc_zt (paper's input: z_t + SDXL colour map) -0.09/-0.01/0.78 and 0.16/0.23/0.98 (useless);
  nc_x0 (x0_hat + SDXL map) 0.09/0.15/0.98 and 0.17/0.24/0.98; nc_x0phi (x0_hat + our SD1.5 Phi) 0.44/0.29/1.00 and
  0.55/0.36/1.00 (~= plain CLIP on Phi(x0), proj_x0 0.48/0.29); our trained v2_lat_10steps_eta1 0.81/0.53 and 0.91/0.69;
  TAESD 0.63/0.35. Off-the-shelf NoisyCLIP does not transfer to SD1.5 latents (made for SDXL). Cost 0.10 UNet steps.
- `train.skip_last = k` in train_sd15.py: leaves the last k transitions out of the update (forces manual accumulation).
- Config `mixed_sd15_nc_wsched_fix_1gpu` (NoisyCLIP x0phi, OCR 40->80, skip_last=1, beta 0.01, 1 optimizer step of
  256 samples/epoch), launcher `train_phase3_nc_wsched_fix.slurm`.
- diag_ocr_signal.py now also reports per-transition SNR, SNR without the last k transitions (`--skip-last`), per-
  transition KL share and the KL/policy ratio without the last transition.
- Serial chain: 627017 diag (627014 crashed on a bug in the new code, fixed) (base + wsched ep100, config nc_wsched_fix, `logs/diag_ocr_signal/v2_fix/`) -> 627015
  training (`logs/phase3/mixed_nc_wsched_fix`) -> 627016 eval of all checkpoints on nsdl2 (`logs/phase3_eval/mixed_nc_wsched_fix_checkpoint-N`).
  The config is read when 627015 starts: adjust it after the diag if needed.
- Diag v2 (627017, `logs/diag_ocr_signal/v2_fix/`, config nc_wsched_fix, beta 0.01): wsched ep100 raw SNR 0.98 (= noise);
  **92% of the KL gradient comes from the last transition**; KL/policy gradient norm 0.30 with all transitions, 0.05
  without the last one. Training 627015 started 2026-11-11 on nscluster (A100); eval 627016 follows on nsdl2.
- 627015 (nc_wsched_fix) COMPLETED 2026-11-12 (8h15 on A100 nscluster), checkpoint-N = epoch N (1 optimizer step/epoch);
  W&B wandb/offline-run-20261111_210253-fu9u7p94. approx_kl/clipfrac log as 0 (all PPO ratios computed before the single
  update - expected). Training OCR per 20 epochs 0.230/0.252/0.259/0.274/0.257 vs wsched (mwqrmaxd) 0.237/0.251/0.260/0.254/0.243
  (noisy, ~128 text images per epoch). Eval 627016 pending on nsdl2.

### English report (2026-11-12)
- `scripts/report/build_report_en.py` -> `latent_spark_report_en.html`, published to the meeting-report URL
  https://claude.ai/artifact/VQq6aaQJ2tiJ3p6FbkyLCE (version 6; replaces the old build_report.py content). In-house
  trained scorer left out on the user's request (runs that used it are labelled "earlier in-house scorer"). Points 1-10:
  SD1.5, OCR GRPO, per-step, fewer steps, NoisyCLIP on SD1.5 (views in `scripts/report/assets/`, rendered from
  `logs/phase1_data/sd15_10steps_eta1` x0_lat), pruning, Phase 3, curricula + confirmations, diagnostic, new run.
  Section 10 picks up `logs/phase3_eval/mixed_nc_wsched_fix_checkpoint-N` automatically: rebuild + republish when 627016 is done.
- Phase 2 pruning redone with NoisyCLIP (eval10_noisyclip, G=4, risk best): alpha 0.1 -> 7% saved (random pruning
  at step 1 gives ~9% at the same risk), TAESD 9% (step 6), VAE -7%; alpha 0.2 -> NC 14-16%, TAESD 17%, random ~18%.
- 627016 eval done (2026-11-12, in-training eval, 512 imgs/set vs base 10): nc_wsched_fix OCR +0.000..+0.026 (sig at ep
  10/30/70/80; ep100 +0.017 n.s.), exact n.s.; unlike every earlier run, alignment also rises steadily: align CLIP
  +0.003..+0.004* from ep40, align PickScore +0.003* at ep100, OCR-set CLIP +0.011* / PickScore +0.005* at ep100
  (CLIP at the base-20-step level, PickScore still well below it). neg-acc n.s. Needs a new-seed confirmation of ep100.
- 2026-11-13: new-seed confirmation of nc_wsched_fix ep100 submitted: job 627172 (pinned to nsdl2, LoRA copied to
  `logs/phase3/confirm_ckpts/nc_wsched_fix_checkpoint-100`) -> `logs/phase3_confirm/nc_wsched_fix_checkpoint-100`.
  Report v7 published (section 10 now has the epoch-100 table; the builder picks up the confirmation automatically:
  rebuild + republish when 627172 is done).
- 2026-11-13 "problem 2" (gradient mostly noise): hypothesis = within a group every image has its own z_T and z_T has no
  log-prob, so reward variance caused by z_T is pure noise in A*grad(logp). `diag_ocr_signal.py` now has --same-latent,
  --sde-window-size/--sde-window-start, --tag and an unbiased cross-fold signal estimate (trained_rho2_per_image,
  trained_snr_unbiased_at_256 with jackknife CI; verified unbiased on synthetic data). Job 627173 (`diag_variants.slurm`,
  after 627172) -> `logs/diag_ocr_signal/v3_variants/`: v0 indep z_T full (current), v1 shared z_T full, v2 indep window
  1-4, v3 shared window 1-4, v4 shared window 2-3 (64 text prompts x 8, base, paired seeds).
  train_sd15.py fixes: same_latent now seeds by (epoch, prompt) only (old `+ i` gave a group's copies different z_T,
  since the sampler shuffles copies across batches); manual accumulation respects a fixed SDE window.
  Next: pick the variant with the highest per-image signal (and enough OCR spread), then one training run.
- **Confirmation nc_wsched_fix ep100 (627172, new seeds, 1024+1024, H200):** alignment CLIP +0.0014*, PickScore +0.0015*;
  text-prompt CLIP +0.0069* (above base 20 steps), PickScore +0.0035*; **OCR -0.007 n.s.**, exact +1.0pp n.s.
  -> alignment/quality gain confirmed (first confirmed alignment gain), OCR not. Report v8 published.
- 627173 (diag variants) FAILED after 2.4 h: NameError (Nall used before definition in the new estimator) - nothing
  saved. Fixed; raw fold statistics now saved to `<name>_raw.npz` before the analysis. Smoke test 627187
  (`diag_smoke.slurm`, 4 prompts x 4) -> full rerun 627188 (afterok).
- **Variant diag result (627188, `logs/diag_ocr_signal/v3_variants/`, base, 64 text prompts x 8, unbiased cross-fold
  estimate):** per-image signal/noise rho2 (SNR at 256 imgs, 95% CI): v0 indep full 1.3e-4 (+0.19 [-0.12,+0.29]),
  v1 shared z_T full -1e-4, v2 indep win1-4 1.0e-4, v3 shared win1-4 0.0, v4 shared win2-3 1.6e-4 (+0.20). All within
  noise of each other and of 0 -> **z_T hypothesis refuted**: sharing z_T barely lowers within-group OCR spread (std 0.270
  -> 0.253; win2-3 still 0.175), i.e. the SDE noise, not z_T, already decides the text. Nothing raises per-image signal.
  Implication: ~6-10k images per update for SNR 1; a whole 100-epoch run (25.6k imgs) carries total SNR ~ sqrt(25.6k x
  1.3e-4) ~ 1.8 -> explains the small, non-reproducible OCR gains. Epoch time (A100, 256 imgs): sampling+reward 1:39,
  training (8 transitions) 3:21 -> a 2-step window cuts training cost per image ~4x at the same per-image signal.
  Fix = more images (volume) or a lower-variance estimator (differentiable OCR proxy / direct reward backprop). Asked user.

### Option 2: differentiable text reward (user decision 2026-11-13; fallback = option 1, long RL run)
- Report v9 published (section 9 point 5 = variant test, glance + next steps updated).
- `scripts/opt2_proxy_check.py` (+ `opt2_proxy.slurm`, job 627243 -> `logs/opt2/proxy_check/`): 128 OCR test prompts x 4,
  base 10-step DDIM; agreement of TrOCR-str (base/large, PaddleOCR box crop or full image) NLL and CLIP text-match with
  the PaddleOCR score. TrOCR-str needs decoder_start_token_id=2, labels without <s>, and reads UPPERCASE without spaces.
- `scripts/train_sd15_draft.py` (+ `train_opt2_draft.slurm`): AlignProp/DRaFT-style - deterministic 10-step DDIM, grad
  from step k0 (default 2) with per-call checkpointing, VAE decode, crop from PaddleOCR box, loss = TrOCR NLL; PaddleOCR
  score logged as hacking check; LoRA r32; ckpts `<save_dir>/checkpoints/checkpoint-N/lora` (phase3_eval-compatible).
  Smoke run 627244 (after 627243) -> `logs/opt2/smoke`.
- Proxy check results (627243 + v2 627245, `logs/opt2/proxy_check{,_v2}/`, 512 base imgs, only 8 exact matches):
  no differentiable proxy agrees with PaddleOCR within prompt (best: CLIP 0.17, TrOCR-base per-line 0.12, others ~0 or
  negative); overall Spearman <= 0.12. Among images with PaddleOCR > 0: 0.37-0.48 (TrOCR-large line + CLIP best).
  Exact-match AUROC high (TrOCR-large best line 0.94, + CLIP 0.96, CLIP 0.92) but from only 8 positives. Proxies cannot
  tell PaddleOCR's partial credit (0 < score < 0.5, often garbage text with a few matching chars) from 0 (AUROC ~0.5).
  Smoke 627244 OK: 3 s/update (4 imgs), 15 GB, H200; grad norm 175-510 before clipping. Asked user: cheap pilot vs option 1.
- User: run the pilot (2026-11-13). train_sd15_draft.py: --crop line (best single PaddleOCR line + whole image, min
  NLL) and --clip-text-weight (CLIP 'a photo with the text "X"', 50 = TrOCR scale). Pilot 627248 (nsdl2):
  `logs/opt2/pilot_v1`, TrOCR-large, line crop, clip-text 50, k0 2, 8 imgs/update, lr 1e-4, 600 steps, ckpt every 100.
  Eval 627249 (afterok, `eval_opt2.slurm pilot_v1 600`): all ckpts -> `logs/phase3_eval/opt2_pilot_v1_checkpoint-N`
  (vs phase3_eval/base_10steps), final ckpt-600 pre-chosen confirmation -> `logs/phase3_confirm/opt2_pilot_v1_checkpoint-600`.
  Stop rule: TrOCR loss falls but PaddleOCR (logged on train images) does not rise -> hacking -> option 1.
- **Pilot 627248 result (done 17:49, 1h04, 600 steps):** failed by the stop rule. Training-image means, first 100 vs last
  100 steps: PaddleOCR 0.245 -> 0.125 (z -6.5), exact 18% -> 11%, text detected 83-89% -> 43-66% mid-run, TrOCR NLL did
  not fall (3.73 -> 4.01), only CLIP text-match rose (0.221 -> 0.257, z 12) -> the model optimises the CLIP term and
  loses text; grad norms 500-3300 (clipped to 1). Eval 627249 (all ckpts + ckpt-600 confirmation) still running.
  Next per plan: option 1 (long RL run) - ask the user first.

### Option 1: long cheap-per-image RL run (user go-ahead 2026-11-13, after option 2 failed)
- Config `ocr_long_win23_1gpu` (launcher `train_ocr_long.slurm`, 60 h limit): text prompts only (dataset/ocr_simple),
  NoisyCLIP x0phi alignment + OCR (100/80, no schedule), shared z_T per group, 2-step SDE window fixed at steps 2-3
  (diag v4), 64 prompts x 8 = 512 imgs/epoch, 1 optimizer step/epoch, lr 3e-4, beta 0.01, 500 epochs = 256k images
  (10x nc_wsched_fix), ckpt every 50 epochs -> `logs/phase3/ocr_long_win23` (checkpoint-N = epoch N). No resume support.
- Chain on nsdl2: 627249 (opt2 eval) -> 627262 training (afterany) -> 627263 `eval_run_confirm.slurm ocr_long_win23 500`
  (all ckpts -> `logs/phase3_eval/ocr_long_win23_checkpoint-N`; pre-chosen final ckpt-500 new seeds ->
  `logs/phase3_confirm/ocr_long_win23_checkpoint-500`).
- Pilot eval 627249 (held-out, vs base 10): OCR falls with training (ckpt-100 -0.021 n.s., ckpt-600 -0.045*); OCR-set
  PickScore -0.03..-0.07* from ckpt-200; neg-acc ckpt-600 -0.17*. Confirmation ckpt-600 (new seeds): OCR -0.052*, OCR-set
  CLIP -0.057*, PickScore -0.073*; alignment set CLIP 0.283 -> 0.175*, PickScore 0.816 -> 0.690*, neg-acc -0.18* (image quality collapsed). Option 2 (as piloted) clearly harmful.
- 627262 started 18:09 on nsdl2 (W&B wandb/offline-run-20261113_180950-gdqg0z0m). Epoch (512 imgs) = 1:50 sampling +
  0:51 training ~ 2:45 -> 500 epochs ~23 h (ends ~2026-11-14 17:00), evals ~2 h after. Sampling+OCR is now 2/3 of the cost.
- 2026-11-14 09:30: 627262 at epoch 340/500, no errors. Training-image OCR per 50 epochs (512 imgs/epoch, train words):
  0.253, 0.300, 0.302, 0.314, 0.350, 0.356, 0.364 (Spearman with epoch 0.67) - first run with a clear, steady training
  OCR rise (earlier runs: ~0.23 -> 0.25-0.27). Held-out words not checked yet (evals after training, one job at a time).

### Article (2026-11-14)
- NeurIPS 2026 template from the supervisor (Overleaf zip) unpacked in `paper/`. Draft written in `paper/neurips_2026.tex`
  (+ `references.bib`, `figures/noisy_views.pdf`), structure as the supervisor asked: Flow-GRPO background -> what is new
  (scheduled GRPO + noise judge) -> NoisyCLIP -> pruning -> GRPO results (confirmations only) -> OCR gradient diagnosis ->
  remedies. Red `\tbd{}` placeholders for the option-1 results; checklist not filled yet; bib entries marked VERIFY.
  Upload bundle: `paper_overleaf.zip`. No LaTeX on the cluster: compile in Overleaf.
- **Option 1 RESULT (627262 done 2026-11-14 16:45, 22.6 h; eval 627263 done 17:15): FIRST REAL OCR GAIN.**
  Confirmation ckpt-500 (pre-chosen, new seeds, 1024 imgs, vs base 10): OCR 0.1025 -> 0.1875 (+0.085 [+0.064,+0.106]*),
  exact 1.3% -> 4.0% (+2.7pp*), text CLIP +0.0164*, text PickScore +0.0120* (= base 20 steps); alignment CLIP +0.0002 n.s.,
  PickScore -0.0013* (CI upper 0.0000), neg-acc n.s. **vs base 50 steps: OCR +0.006 n.s., exact +0.3pp n.s.** -> a 10-step
  model at the 50-step OCR level (the thesis target). In-training evals: OCR significant at every ckpt, rising (+0.029 ep50,
  +0.085 ep300, +0.108 ep500). Caveat: grids show bigger/cleaner letters but the word is often written several times
  (PaddleOCR substring credit may reward repetition). Paper placeholders filled (paper_overleaf.zip rebuilt).

### Next-step chain (user 2026-11-15: "queue all of those jobs in that specific order"), serial on nsdl2
1. 627451 `ocr_robustness.slurm` -> `logs/ocr_robustness/v1`: `scripts/ocr_robustness.py` regenerates the confirmation OCR
   images (seed 2024 x 8) for base 10/15/20/50 and ocr_long ckpt-500 at 10/15/20 steps; metrics paddle (training reward),
   strict (no substring credit), strict_exact, line_exact, line_score, repeat/n_occ, TrOCR-large greedy reading (trocr_exact/
   score; second recogniser, PaddleOCR detector shared). EasyOCR install was denied by the permission system (needs user OK).
2. 627452 `train_ocr_long_seed2.slurm` (config `ocr_long_win23_seed2_1gpu`, seed 43) -> 3. 627453 eval_run_confirm seed2 500.
   train_sd15.py: sampler seed now = config.seed (was hard-coded 42) and same_latent base seed offset (config.seed-42)*7919
   (seed 42 unchanged).
4. 627454 `train_ocr_long_cont.slurm` (`ocr_long_win23_cont_1gpu`: train.lora_path = ocr_long ckpt-500, +500 epochs, fresh
   optimizer, KL to base; its checkpoint-N = total epoch 500+N) -> 5. 627455 eval_run_confirm cont 500.
   ETA: robustness ~1 h, each training ~23 h, each eval ~30 min -> all done ~2026-11-17 evening.
- 2026-11-15: user installed EasyOCR to third_party/easyocr_pkgs (weights in third_party/easyocr_models). ocr_robustness.py
  --easyocr adds easy_* metrics (independent detector+recogniser). Job 627456 (ocr_robustness_easy.slurm -> logs/ocr_robustness/
  v2_easyocr) inserted after 627451; 627452 (seed2) now depends on 627456.
- 2026-11-15: user asked to use the A100s where possible. 627456 (EasyOCR robustness, has its own in-job base -> paired on
  A100), 627452 (seed2 training) and 627454 (cont training) moved to `ExcNodeList=nsdl2` (A100 nodes), time limit 4 days.
  Evals 627453/627455 stay on nsdl2 (paired with the H200 base references). Dependencies unchanged (serial chain).
  Expect ~40 h per training on A100 (vs 23 h H200).
- 2026-11-15 (later): user asked to put the long jobs back on the H200: 627452 and 627454 back to NodeList=nsdl2 (limit 60 h);
  only 627456 (EasyOCR check, ~1 h) stays on the A100. Chain still serial.
- **Robustness v1 (627451, H200, `logs/ocr_robustness/v1`):** ckpt-500 at 10 steps vs base 10: paddle +0.085*, strict (no
  substring) +0.063*, line_exact 0.7% -> 2.7%*, TrOCR exact 1.9% -> 6.7%*, repeat (>=2 occurrences) 0.0% -> 0.3% n.s., n_lines
  2.54 vs 2.46 -> repetition does NOT explain the gain. vs base 50: paddle/strict +0.006 n.s., best-line +0.067*, TrOCR score
  +0.070*. Gain transfers: at 15 steps +0.092*, at 20 steps 0.234 (> base 50 by +0.052*). Paper: new Table tab:robust.
- **Robustness v2 EasyOCR (627456, A100 nscluster, `logs/ocr_robustness/v2_easyocr`):** ours 10 vs base 10: easy substring +0.058*,
  easy_strict +0.046*, easy_line_exact 0.5% -> 1.4%*, easy_repeat 0 for both. vs base 50: ours 10 easy_strict -0.011 n.s., ours 20 +0.037*.
  15/20 steps vs same-step base: easy_strict +0.067*/+0.062*. Paper placeholder filled (2026-11-16).
- **Seed 2 (627452 done 2026-11-16 10:45, eval 627453 done 11:16):** confirmation ckpt-500 vs base 10 (new seeds, H200): OCR 0.150
  (+0.047 [+0.031,+0.064]*), exact +1.2pp (borderline), text CLIP +0.0081*, text PickScore +0.0069*, alignment unchanged (PickScore -0.0011 n.s.).
  Gain reproduces but smaller than seed 1 (+0.085; seed1 - seed2 = +0.038*) and below base 50 (0.181). In-training evals: seed 2
  +0.037/+0.059/+0.055/+0.076/+0.055 at ep100-500 (seed 1 +0.034/+0.053/+0.085/+0.059/+0.108) -> large checkpoint-to-checkpoint
  variance; report both seeds (mean ~+0.066). Paper not yet updated with seed 2. 627454 (continuation) started 11:16.
- 2026-11-16: paper updated with seed 2 (abstract, contributions, tab:main row, new "A second training seed" paragraph, limitations,
  conclusion now "20-50-step level, 2-5x fewer steps"), Appendix C filled (tab:hparams, prompts, OCR, evaluation). New figures by
  `scripts/paper_figures.py` -> paper/figures/{overview,nc_steps,grad_share,ocr_curves}.pdf (fig:overview in intro, fig:nc_steps,
  fig:grad_share, fig:ocr_curves). 6 figures total: check the 9-page limit in Overleaf. Backup of the pre-edit tex in the session scratchpad.
- 2026-11-16: seed-2 robustness queued: job 627600 (`ocr_robustness_seed2.slurm`, nsdl2, afterany 627455) -> `logs/ocr_robustness/v3_seed2`
  (settings base_* and seed2_* at 10/15/20 + base 50, with EasyOCR).
- Meeting report for 2026-11-17 (covers 10-16 Nov): https://claude.ai/artifact/HRBKV1ErYxEYYkvsu5MjrE, built by
  `scripts/report/build_meeting_1117.py` (images -> scripts/report/meeting1117/img/) + hand-written `meeting1117/index.html`;
  republish with root=scripts/report/meeting1117 and the img/* files.
- 2026-11-17: long MIXED run queued (user: text + alignment prompts with the schedulers; chose weight schedule only, 500 epochs):
  config `mixed_long_win23_wsched_1gpu` (= ocr_long_win23 recipe on dataset/mixed_align_ocr, weight_schedule (60,0.5,0.5), always
  10 steps), launcher `train_mixed_long.slurm` -> job 627705 (nsdl2, afterany 627600) -> `logs/phase3/mixed_long_win23_wsched`;
  eval 627706 (`eval_run_confirm.slurm mixed_long_win23_wsched 500`, afterany 627705). ~43% text prompts -> ~110k text images.
  Meeting script artifact: https://claude.ai/artifact/SULmuyLro8UEkarbbAfCPb (scripts/report/meeting1117_script/index.html).
- **Results 2026-11-18 (all jobs done; confirmations, new seeds, 1024 imgs, H200, vs base 10):**
  cont (627454, total epoch 1000) ckpt-500: OCR 0.229 (+0.127*), exact 5.5% (+4.2pp*); vs base 50 OCR +0.048*, exact +1.8pp*;
  text PickScore +0.012*; alignment PickScore -0.0027* (CLIP n.s.) -> small alignment cost grows with training. No robustness
  (repetition/strict/EasyOCR) check of cont yet.
  mixed_long_win23_wsched (627705) ckpt-500: OCR 0.175 (+0.072*, = base 50 n.s.), exact +2.3pp*; alignment CLIP +0.0059*,
  PickScore +0.0078* (= base 20 level, base 50 -0.003*), neg-acc +0.022* -> improves text AND alignment at 10 steps.
  Seed-2 robustness (627600, v3_seed2) at 10 steps: paddle +0.047*, strict +0.036*, TrOCR score +0.037*, EasyOCR strict
  +0.027*, repeat 0.1% (n.s.) -> seed-2 gain is real but no exact-match gain (line_exact/trocr_exact n.s.).

### 2026-11-18: efficiency, StitchVM, weight study (supervisor: this week StitchVM + schedules + OCR/CLIP weights)
- Efficiency (`logs/bench_efficiency/summary.txt`, job 628037, mixed recipe, 512 imgs + 1 opt. step/epoch): epoch 143 s
  (batch 8, serial OCR; GPU 16/141 GB) -> 134 s (OCR pool) -> 121 s (batch 16) -> 113 s (32) -> 109 s (64, 43 GB). OCR is
  only ~11 s/epoch on the mixed set; the limit is the fp32 LoRA UNet (tensor pipes ~17%). New options (defaults = old
  behaviour): `sample.ocr_workers` (flow_grpo/ocr_pool.py, identical scores), `train.micro_batches` (= gas for 1 step/epoch),
  `lora_autocast` (bf16 for sampling+training). train_sd15.py prints `[TIMING]` per epoch incl. check/ratio_dev and
  check/clipfrac (should be ~0 with 1 opt. step/epoch). bf16 test: job 628072 (`bench_bf16.slurm` -> logs/bench_bf16).
- StitchVM (paper `2605.19804v1.pdf`, user chose the NoisyCLIP tail as main, OpenAI CLIP tail as ablation):
  `flow_grpo/stitchvm.py` (UNet head candidates d0,d1pre,d1,d2pre,d2,d3,mid; stitch = lstsq-init 1x1 conv + zero-init MLP +
  per-position bias + CLS; CLIP tail blocks j..23), `scripts/stitchvm_build.py data|search|train` (clean latents = final x0 of
  logs/phase1_data/{sd15_10steps_eta1,sd15_50steps}, GenAI-Bench training prompts only), phase1_noisyclip.py `--stitchvm`.
  Pipeline job 628074 (`stitchvm_pipeline.slurm`, after 628072) -> logs/stitchvm/{data.npz,search_*.json,A_noisyclip,B_openai}
  and logs/phase1_noisyclip/eval10_stitchvm (paired with nc_x0phi/TAESD/VAE). Gate for GRPO: clearly beat nc_x0phi at steps 3-5.
  In GRPO the head must use the base UNet (LoRA disabled), else the judge drifts with the policy.
- Weight study configs `mixed_ratio_{08,16,32}_1gpu` (fixed OCR/align ratio, no schedule, 300 epochs; only the ratio on text
  prompts matters with per-prompt normalisation), launcher `train_mixed_ratio.slurm <cfg> <port>` (batch 32, OCR pool). Not
  submitted yet. Compare with mixed_long_win23_wsched checkpoint-300. Step schedule needs the SDE window as a fraction of
  the trajectory first (not implemented).
- **StitchVM pilot result (628074, 2026-11-18, H200, logs/phase1_noisyclip/eval10_stitchvm, 512 imgs, 10 steps eta 1, vs OpenAI
  CLIP on the final image; Spearman / within-prompt at step 5 / step 7):** search picked head d1 (16x16x640) -> CLIP block 3 for
  both tails. A (NoisyCLIP tail+teacher) 0.31/0.29, 0.59/0.40 (end 0.70: NoisyCLIP's own clean-image score caps it);
  B (OpenAI tail+teacher) 0.50/0.34, 0.77/0.48 (end 0.89); nc_x0phi 0.43/0.29, 0.54/0.33; TAESD 0.63/0.35, 0.84/0.54.
  Steps 1-4: both StitchVMs <= nc_x0phi (negative at steps 1-3: 8.6k images, forward-noised z_t at t=901 keeps signal the
  sampler's pure-noise z_T lacks). Cost 0.30 UNet steps standalone (= TAESD+CLIP). Training 7 min per model. Gate not met.
- **Max-memory config (2026-11-19, `logs/bench_maxmem`, user: always fill the H200 even if runs differ from old ones):**
  throughput is flat at ~4.7 imgs/s from batch 64 (GPU compute-bound), so memory buys images per optimizer step, not
  speed. Chosen: 2048 imgs/epoch, sample batch 256, train micro-batch 128 (16 micro-batches), bf16 (`lora_autocast`),
  16 OCR workers -> 76.7 GB, 432 s/epoch; ratio_dev/clipfrac 0. Train batch 256 would exceed 141 GB.
- Weight study queued 2026-11-19 with that config (75 epochs x 2048 = 154k imgs = 300 x 512; ckpt every 15 epochs,
  checkpoint-N = epoch N): 628202 train ratio 0.8 -> 628203 eval -> 628204 ratio 1.6 -> 628205 eval -> 628206 ratio 3.2
  -> 628207 eval (`eval_run_confirm.slurm mixed_ratio_XX 75`, now pinned to nsdl2). ~10 h per pair. Same lr 3e-4 with
  4x fewer updates: check movement (approx_kl, training OCR) early.
- Cleanup 2026-11-19: deleted old SD3 outputs (logs/noisyclip/sd3.5-M-fast, logs/ocr/sd3.5-M, evaluation_results_full).
  Code committed on branch `sd15-thesis` (pushed by the user; Claude cannot push: no git credentials in its shell).
- **StitchVM v2 (2026-11-19, user: priority = NoisyCLIP + StitchVM, best results):** `stitchvm_build.py` new `traj`
  subcommand (on-policy data: 2528 prompts = GenAI-Bench train + OCR train, x16 = 40k 10-step trajectories, z_t at every
  step, half eta=1 everywhere / half GRPO window sampler; `logs/stitchvm/traj/*.npy`, ~20 GB), `--data traj`
  (`--p-onpolicy 0.8`: trajectory z_t at a random step, target = that trajectory's final image), `--teacher` separate
  from the tail init `--clip` (stitch lstsq-init in the tail's own space). Job 628208 `stitchvm_v2.slurm` (smoke test
  first, then data -> A1 NoisyCLIP tail + OpenAI teacher fwd data, A2 same + traj data (MAIN), B2 OpenAI tail traj ->
  `logs/phase1_noisyclip/eval10_stitchvm_v2`, paired with v1). Inserted after 628203; 628204 now waits for it.
- **StitchVM v2 result (628208, 2026-11-19, `logs/phase1_noisyclip/eval10_stitchvm_v2`, paired with v1, 512 imgs, 10 steps
  eta 1; Spearman / within-prompt vs OpenAI CLIP on the final image):** A2 (NoisyCLIP tail + OpenAI teacher + on-policy
  traj data) step 4 0.35/0.33, 5 0.60/0.42, 6 0.74/0.49, 7 0.80/0.54, end 0.91/0.70 vs nc_x0phi 0.33/0.19, 0.43/0.29,
  0.51/0.32, 0.54/0.33 and TAESD 0.43/0.18, 0.63/0.35, 0.76/0.46, 0.84/0.54. Best within-prompt ranking of all cheap
  judges at steps 4-6 (what GRPO's group advantages use); gate met at steps 4-5, not at step 3 (steps 1-3: every judge ~0,
  incl. TAESD - z_t carries no outcome information there). Ablations: teacher change alone (A1) = v1 B (removes the 0.70
  cap); traj data adds +0.04..+0.09 Spearman / +0.04..+0.08 within at steps 4-6; NoisyCLIP vs OpenAI tail init (A2 vs B2)
  identical. Offline conformal pruning (alpha 0.2, G=4): A2 18% at step 4, TAESD 17%, nc_x0phi 15%. Traj data 1 h,
  training 25 min/model (data load from NFS 13-30 min).
- **Weight study, ratio 0.8 (628202/628203; 2048 imgs/epoch, 75 epochs):** confirmation ckpt-75 vs base 10: OCR +0.031*,
  exact +1.2pp (borderline), align CLIP +0.003*, PickScore +0.002*, text PickScore +0.009*. In-training eval at equal
  images: ratio 0.8 ckpt-75 OCR +0.051* vs wsched (512/epoch) ckpt-300 +0.075*; align PickScore +0.0045 vs +0.0058.
  Confounded (ratio 0.8 vs schedule to 1.6, and 4x fewer optimizer steps); ratio 1.6 (628204, running) isolates it.
- **Weight study, ratio 1.6 (628204, in-training evals; confirmation 628205 running 2026-11-20 07:20):** ckpt-75 OCR +0.045*,
  align PickScore +0.005*, neg-acc +0.026*, text PickScore +0.008* - same as ratio 0.8 (+0.051) within noise, both below the
  512/epoch schedule run at equal images (ckpt-300 +0.075). -> the ratio (0.8-1.6) matters little; the gap most likely
  comes from 4x fewer optimizer steps at the same lr (2048 imgs/step). Fix to test: higher lr (x2) or several optimizer
  steps per 2048-image epoch. Ratio 3.2 (628206) kept at lr 3e-4 for a clean weight comparison.
- **StitchVM in GRPO (2026-11-20):** MixedReward align="stitchvm" (+ set_unet(unet, null emb) from train_sd15.py; head
  features with the policy's LoRA disabled = base UNet, verified on CPU), config `mixed_svm_ratio_16_1gpu` (= mixed_ratio_16
  except the judge; StitchVM A2 at PRM steps 4/6/8/10) -> paired with mixed_ratio_16. Queue after 628207: 628525 train ->
  628526 eval (mixed_ratio_svm16 75) -> 628527 lr test `mixed_ratio_16_lr6e4_1gpu` (lr 6e-4, 30 epochs) -> 628528 eval (30;
  compare with mixed_ratio_16 checkpoint-30).
- **Weight study closed (2026-11-20, ratio 3.2 = 628206/628207 done):** confirmations ckpt-75 vs base 10 (new seeds), OCR /
  exact / align CLIP / align PickScore / neg-acc: ratio 0.8 +0.031* / +1.2pp / +0.003* / +0.0024* / +0.011 n.s.; ratio 1.6
  +0.043* / +1.8pp* / +0.003* / +0.0031* / +0.011 n.s.; ratio 3.2 +0.028* / +0.9pp n.s. / +0.004* / +0.0034* / +0.015*;
  wsched 512/epoch ckpt-500 +0.072* / +2.3pp* / +0.006* / +0.0078* / +0.022*. All three ratios within each other's CIs (no
  monotone trend: more OCR weight did not give more OCR) -> the OCR/align ratio in 0.8-3.2 barely matters; keep 1.6. All are
  well below the 512/epoch run -> the 2048-imgs/step recipe is the problem (4x fewer updates), tested by the lr 6e-4 run (628527).
  628525 (StitchVM GRPO) started 2026-11-20 ~16:20.
- **StitchVM in GRPO result (628525/628526 done 2026-11-21 02:22; confirmation ckpt-75, new seeds, vs base 10 | vs mixed_ratio_16
  NoisyCLIP ckpt-75):** align CLIP +0.0133* | +0.0104*; align PickScore +0.0026* | -0.0005 n.s.; neg-acc -0.001 n.s. | -0.012 n.s.;
  text CLIP +0.025* | +0.014*; text PickScore +0.0094* | +0.0021*; OCR +0.031* | -0.012 n.s.; exact +1.9pp* | +0.1pp n.s.
  -> big rise in CLIP-L (= the StitchVM's teacher AND the eval metric) without a matching rise in the independent PickScore or
  neg-acc: most of the CLIP gain is likely the policy fitting the CLIP-L judge (metric overlap / mild hacking), not better
  alignment. Need a judge outside the CLIP-L family (PickScore already; e.g. HPSv2/ImageReward/VQAScore) before claiming it.
- **lr test (628527/628528, lr 6e-4, 30 epochs = 61k imgs):** confirmation ckpt-30 vs base 10: OCR +0.043*, exact +1.7pp*, align
  PickScore +0.0047*, CLIP +0.001 n.s. = mixed_ratio_16 (lr 3e-4) at ckpt-75 (154k imgs). In-training at equal epochs (ckpt-30):
  OCR +0.034 vs +0.038, align PickScore +0.0077 vs +0.0033 -> doubling lr gives at most a modest speed-up; does not close the gap
  to the 512/epoch run (+0.072). Queue empty since 06:07 2026-11-21.
- **2026-11-21 user decision: NoisyCLIP stays the judge** (main goal: build on NoisyCLIP); StitchVM only as ablation/helper,
  can be dropped. Queued (serial, nsdl2): 628924 `nc_judge.slurm` = smoke tests, then (1) `scripts/nc_adapter.py` -> logs/nc_adapter/v1:
  re-fits only the latent->RGB map feeding the FROZEN NoisyCLIP (shared 4->3 affine, or one per DDIM step) so NoisyCLIP(Phi_t(x0_hat_t))
  matches NoisyCLIP's embedding of the final decoded image; data logs/phase1_data/sd15_10steps_eta1, 20% prompts held out;
  writes selected.json (use if within-prompt Spearman at PRM steps gains >= 0.02); MixedReward noisyclip_input="x0phit" +
  sample.nc_phi_t. (2) `scripts/judge_eval.py`: VQAScore (Qwen2-VL-7B-Instruct, P(yes)) on regenerated confirmation images
  (same seeds; checks CLIP matches the stored values) -> logs/phase3_judge/<run>; phase3_compare.py shows a VQAScore row.
  -> 628925 `train_mixed_b512.slurm mixed_ratio_16_b512_1gpu` (512 imgs/optimizer step on-policy with max-memory batch shapes,
  300 epochs, ckpt every 60; uses the adapter maps if selected) -> 628926 eval_run_confirm mixed_ratio_16_b512 300.
- **628924 results (2026-11-21 16:30):** (1) NoisyCLIP input adapter: no gain. Held-out (1152 imgs, 288 prompts), within-prompt
  Spearman at PRM steps 4/6/8/10 averaged over both targets: base Phi 0.407, shared re-fit 0.412, per-step 0.410 (loss flat
  ~0.257 from the start) -> our least-squares Phi is already ~optimal for frozen NoisyCLIP; the input map is not the
  bottleneck. Not selected: 628925 runs with x0phi (clean recipe test). (2) VQAScore (Qwen2-VL-7B, paired, confirmation images,
  vs base 10; align set / text set): base 20 -0.006/-0.001 n.s., base 50 -0.007 n.s./-0.029* (VQAScore does not reward more
  steps); ratio 0.8 +0.026*/+0.041*, 1.6 +0.018*/+0.029*, 3.2 +0.027*/+0.035*, lr6e4 +0.022*/+0.027*, **wsched 512/epoch
  ckpt-500 +0.053*/+0.030* (best on alignment)**, StitchVM +0.028*/+0.055*. StitchVM vs NoisyCLIP ratio 1.6: +0.010 n.s. /
  +0.026* -> the StitchVM gain is NOT only CLIP hacking (correcting the earlier read): it is at least as good on an
  independent judge, better on text prompts. All GRPO runs gain on VQAScore; the 512/step recipe gives the biggest alignment gain.
- **Queue 2026-11-21 evening (user: go, "improve the score as much as possible"; StitchVM may be dropped):** 628925 b512 train
  -> 628926 eval -> 628944 `steps_eval.slurm` (base / wsched ckpt-500 / b512 ckpt-300 at 6/8/15 steps, confirmation setting ->
  logs/phase3_confirm/<m>_s<N>, + VQAScore incl. b512 confirmation) -> 628945/628946 `mixed_b512_win01_1gpu` (SDE window steps
  0-1) -> 628947/628948 `mixed_b512_win45_1gpu` (steps 4-5) -> 628949/628950 `mixed_b512_orm_1gpu` (CLIP-L on the final image
  instead of NoisyCLIP). Evals via `eval_run_confirm_vqa.slurm <run> 300` (eval_run_confirm + VQAScore). ~10 h per pair,
  all done ~2026-11-23 evening. Reference for all: mixed_ratio_16_b512 (window 2-3, NoisyCLIP).
- **b512 result (628925/628926 done 2026-11-22 01:50; 512 imgs/step, max-memory shapes, NoisyCLIP, ratio 1.6, 300 ep):**
  confirmation ckpt-300 vs base 10: OCR +0.033* (exact +0.5pp n.s.), align CLIP +0.0044*, PickScore +0.0036*, neg-acc +0.018*,
  text PickScore +0.0067* -> NOT better than 2048/step (ratio16 ckpt-75 +0.043) and below wsched ckpt-500 (+0.072). But its
  in-training evals (seed 777) were +0.022/+0.052/+0.077/+0.052/+0.067 at ckpt-60..300 = wsched at equal images (ckpt-300
  +0.075). In-training vs confirmation disagree by ~0.03, checkpoint-to-checkpoint swings ~0.025, seed-to-seed ~0.04 (ocr_long
  seed1 +0.085 vs seed2 +0.047) -> single-run config comparisons cannot resolve OCR differences < ~0.04. The wsched confirmation
  was at 500 epochs (256k imgs) vs 300 here: more training remains the most reliable lever (cont run: +0.127 at 1000 ep).
  For the ablations: compare averages over the last checkpoints (in-training) + confirmation + VQAScore, not one number.
- **Step reduction (628944 done 2026-11-22 03:39; confirmation setting, logs/phase3_confirm/<m>_s<N> + logs/phase3_judge):**
  base OCR 6/8/10/15/20/50 steps = 0.074/0.092/0.103/0.128/0.151/0.181; align PickScore 0.797/0.810/0.816/0.820/0.823/0.826.
  **wsched ckpt-500 (NoisyCLIP):** 8 steps OCR 0.157 (> base 20), exact 3.7% (= base 50), align PickScore 0.818, VQAScore +0.047*;
  **15 steps OCR 0.185 (>= base 50 0.181), exact 4.3%, align PickScore 0.8285 (> base 50 0.826), text PickScore 0.790 (= base 50),
  VQAScore +0.053*** -> 15 steps >= base 50 on every metric (3.3x fewer steps); 8 steps >= base 20 on OCR. 6 steps ~ base 10.
  b512 ckpt-300: 8 steps OCR 0.124, 15 steps 0.181 (= base 50), align PickScore 0.824. VQAScore does not improve with base steps
  (base 50 = base 10) but every GRPO model gains +0.02..+0.05 at every step count.
- 2026-11-22: queued after 628950: 629010 `train_mixed_cont.slurm mixed_wsched_cont_1gpu` (wsched ckpt-500 + 500 epochs, ratio 1.6,
  b512 shapes, window 2-3 - change config.sample.sde_window_range before it starts if a window ablation wins) -> eval_run_confirm_vqa
  mixed_wsched_cont 500 (checkpoint-N = total epoch 500+N). ETA ~Tue 2026-11-24 midday.
- 2026-11-22: paper updated (backup in session scratchpad): abstract + contributions + Evaluation (VQAScore) + new subsection
  sec:res_mixed with tab:mixed (step reduction 6-15 vs base 6-50, VQAScore) and an Ablations paragraph (weights, update size,
  StitchVM, input map) + limitations + conclusion; bib: lin2024vqascore, wang2024qwen2vl, go2026stitchvm (VERIFY). paper_overleaf.zip
  rebuilt. NOTE: page count not checked (no LaTeX here). Correct claims: ours 15 = base 50 within noise on OCR/exact/PickScore,
  better on CLIP/VQAScore; ours 8 = base 20 on OCR/exact (not "above"), below on PickScore.
  Supervisor report (18-22 Nov): https://claude.ai/artifact/GVJCGnFRpqxFzA7cwQukvq from scripts/report/meeting1124/index.html
  (hand-written; republish same path when ablations / continuation arrive).
- **Window ablation, steps 0-1 (628945/628946 done 2026-11-22 13:04; b512 recipe, 300 ep; confirmation ckpt-300, new seeds):**
  vs window 2-3 (mixed_ratio_16_b512 ckpt-300, paired): OCR 0.188 vs 0.135 (+0.053 [+0.029,+0.076]*), exact 4.3% vs 1.8%
  (+2.5pp*), align CLIP +0.0025*, align PickScore +0.0021*, text PickScore +0.0054*, neg-acc n.s., VQAScore align +0.006 n.s.,
  **VQAScore text set -0.037*** (win01 text-set VQA 0.513 vs base 0.526 n.s.: readable words, but the VLM judges the whole
  text prompt slightly worse - check images). vs base 10: OCR +0.086*, exact +3.0pp*, align PickScore +0.0057*; vs base 50:
  OCR +0.007 n.s. (= base 50 at 10 steps, after 300 epochs), PickScore -0.005*. In-training OCR ckpt-120..300 +0.090/+0.076/
  +0.109/+0.099 vs window 2-3 +0.052/+0.077/+0.052/+0.067; training-image OCR last 50 ep 0.392 vs 0.300. -> training the
  first two transitions (t=901,801 = the "latent spark" layout steps) is the best window so far. Continuation config
  `mixed_wsched_cont_1gpu` switched to sde_window_range (0,2) (revisit after window 4-5, 628948).
- **Window ablation, steps 4-5 (628947/628948 done 2026-11-22 22:30):** confirmation ckpt-300 vs window 0-1: OCR 0.131 vs 0.188
  (-0.057*), exact 2.2% vs 4.3% (-2.0pp*), align PickScore -0.0042*, text PickScore -0.0081*, align VQAScore -0.019*, text-set
  VQAScore +0.036* (0.549 = window 2-3's 0.550; the text-set VQA drop is specific to window 0-1). vs base 10: OCR +0.029.
  In-training OCR +0.000..+0.025 (training-image OCR flat ~0.22-0.24). Ranking for text: 0-1 >> 2-3 ~ 4-5 (2-3 slightly
  better on alignment than 4-5). -> earlier trained steps = better; continuation keeps window 0-1. Open: why text-prompt
  VQAScore drops with window 0-1 (inspect images: scene content vs text).
- **Final-image judge (ORM) vs NoisyCLIP (628949/628950 done 2026-11-23 07:50; b512 recipe, window 2-3, 300 ep; alignment
  = CLIP-L on the final decoded image):** confirmation ckpt-300 vs NoisyCLIP run (mixed_ratio_16_b512): align CLIP +0.0056*
  (ORM optimises the eval metric itself), but **align PickScore -0.0033* (ORM = base level, 0.8159 vs 0.8156)**, neg-acc -0.010
  n.s., VQAScore align -0.001 n.s. / text +0.009 n.s., text CLIP +0.0086*, text PickScore +0.001 n.s., OCR +0.007 n.s., exact
  +0.9pp n.s. In-training align PickScore ORM +0.0025..+0.0043 vs NoisyCLIP +0.0046..+0.0076 at every ckpt. -> NoisyCLIP on
  noisy x0_hat is as good as the final-image judge on VQAScore and better on PickScore; the final-image judge gains only on
  its own metric (CLIP-L) = reward hacking. Wall time equal (8:54 vs 9:00): OCR still decodes the final image, so the VAE
  saving of NoisyCLIP is small in this mixed setup. 629010 (continuation, window 0-1) started 07:47, ETA ~23:15 + eval.
- 2026-11-23: window 0-1 VQAScore-text drop explained: only in images where the word is not read (VQA 0.48 vs 0.54); legible
  images 0.66 for all windows. Queued 629210 `final_eval.slurm` (afterany 629011): cont ckpt-500 at 6/8/15 steps ->
  logs/phase3_confirm/cont1000_s<N> + VQAScore, then OCR robustness -> logs/ocr_robustness/v4_cont (cont 8/10/15, win01 10, base
  10/15/50). Report v7 (Conclusions + "Steps & judge" sections). Paper: tab:ablate + paragraphs "Where to train: the latent
  spark" and "Process judge vs. outcome judge", abstract/contributions/limitations/conclusion (backup scratchpad
  neurips_2026.tex.bak1123); paper_overleaf.zip rebuilt. Commit 9ab08eb on sd15-thesis (user pushes).
- 2026-11-23: report (GVJCGnFRpqxFzA7cwQukvq) is now editable in place by the user (Edit/Save button, `artifact` capability,
  page republishes itself). The user's browser edits are NOT in scripts/report/meeting1124/index.html: before any republish,
  `Artifact read` the live version and build on it (merge new results into the user's text).
- 2026-11-23: report restructured (v14): Model and setup (step glossary, 10-step trajectory diagram, every component) -> This week
  in 5 points -> Main results -> Progress across runs -> Steps and judge -> Schedules (all) -> StitchVM -> GPU memory -> Conclusions
  -> Next -> Appendix (collapsed). Paired image grids built by scripts/report/build_meeting1124_imgs.py (from
  logs/phase3_confirm/<run>/grid_*.png, first 6 test prompts, seed 2024) and embedded as data URIs. Denoising steps numbered 0-9
  in the report (NoisyCLIP after steps 3,5,7,9). Supervisor asks to always state the step type.
- **Continuation result (629010/629011 done 2026-11-23 23:4x; wsched ckpt-500 + 500 epochs with trained denoising steps 0-1,
  b512 shapes, ratio 1.6; confirmation ckpt-500 = total epoch 1000, new seeds, 10 sampling steps):** vs base 10: OCR 0.340 (+0.238*),
  exact 5.9% (+4.6pp*), align CLIP +0.010*, align PickScore +0.009*, neg-acc +0.021*, text PickScore +0.027*, VQAScore align
  +0.065* / text +0.054*. vs base 50: OCR +0.159*, exact +2.2pp*, align PickScore -0.0015 n.s., text PickScore +0.011*, VQAScore
  above base 50. vs epoch-500 model: OCR +0.166*, exact +2.3pp*, text PickScore +0.018*, align PickScore/VQA n.s. In-training OCR
  rises every ckpt (+0.143 -> +0.252). CAVEAT: OCR (substring credit) jumps far more than exact; grids show repeated words
  ("SALE SALE", "KEEP...Keep...Keeping") -> wait for strict/repeat/EasyOCR in logs/ocr_robustness/v4_cont (629210) before claiming.
- **Continuation robustness + sampling steps (629210 done 2026-11-24, logs/ocr_robustness/v4_cont, logs/phase3_confirm/cont1000_s{6,8,15}):**
  repetition worry REFUTED: repeat 0.1% (base 0%), n_lines 2.0 vs 2.5 (fewer extra text lines). At 10 sampling steps vs base 50:
  strict (no substring credit) 0.312 vs 0.149 (+0.163*), TrOCR exact 8.1% vs 5.1% (+3.0pp*), EasyOCR strict 0.259 vs 0.118 (+0.141*),
  line_exact 3.9% vs 2.6% (n.s.). Window-0-1 300-ep model = base 50 on all strict metrics. Cont at 6/8/15 sampling steps: OCR
  0.264/0.325/0.372 (base 50 0.181), exact 3.7/5.8/7.6%, align PickScore 0.812/0.820/0.829 (base 50 0.826), VQAScore align
  0.634/0.638/0.640 (base same steps 0.540/0.556/0.561). -> 6 sampling steps beat base 50 on text, 15 beat it on everything.
- 2026-11-24: report v17 (1,000-epoch rows, robustness table, final_text/final_align grids, 3-line charts) and paper updated (tab:mixed Ours_500/Ours_1000 rows, paragraph "Longer training on the latent spark", abstract/conclusion/limitations; reworded "at every step count"; backup scratchpad neurips_2026.tex.bak1124); paper_overleaf.zip rebuilt. Queue empty.
- 2026-11-24 15:45 (user: "do the 3 jobs in order"), serial chain on nsdl2 (afterany), all max-memory b512 shapes, window runs
  ratio 1.6, each eval = eval_run_confirm_vqa: (1) seed 2 of the 1,000-epoch model: 630234 `mixed_seed2_half1_1gpu` (= wsched
  recipe, window 2-3, seed 43, 500 ep) -> 630235 eval -> 630236 `mixed_seed2_cont_1gpu` (+500 ep window 0-1) -> 630237 eval;
  (2) window 0-1 throughout: 630238 `mixed_win01_cont_1gpu` (mixed_b512_win01 ckpt-300 + 700 ep, `train_mixed_cont700.slurm`;
  checkpoint-N = total 300+N) -> 630239 eval (final 700); (3) 630240 `mixed_cont1500_1gpu` (1,000-ep model + 500 ep;
  checkpoint-N = total 1000+N) -> 630241 eval. ~15 h per 500 ep, ~21 h for 700 ep, ~25 min per eval -> ~68 h after the
  first job starts (nsdl2 was full of other users' jobs at submit time).
- **Seed 2 of the 1,000-epoch model (630234-630237 done 2026-11-26 04:31; confirmations, new seeds, vs base 10):** half1 (500 ep,
  window 2-3) OCR +0.059*, exact +3.7pp*, align PickScore +0.0051*, VQAScore align +0.037* / text +0.054* (seed 1: +0.072 / +2.3pp /
  +0.0078 / +0.053 / +0.030). cont (1,000 ep) OCR 0.274 (+0.172*), exact 5.2% (+3.9pp*), align PickScore +0.0074*, text PickScore
  +0.023*, VQAScore align +0.051* / text +0.072*; vs base 50: OCR +0.093*, exact +1.5pp n.s., align PickScore -0.0032*, text
  PickScore +0.006*. vs seed 1 (1,000 ep): OCR -0.066*, exact -0.7pp n.s., align PickScore -0.0018 n.s. -> gain reproduces
  (OCR still far above base 50), seed-to-seed OCR spread ~0.07 at 1,000 epochs. 630238 (window 0-1 throughout) started 04:31.
- 2026-11-26 supervisor requests for the Monday report (Phi in practice + code, verified setup tables, clear judge/reward
  tables, windows 1-2 and 3-4, seed-classifier notebook, explicit run names + isolated comparisons in Schedules,
  definitions / problem formulation / references, rename "Flow GRPO" -> "BRPO", plan of experiments, StitchVM + CLIP judge
  comparison). Queue (user OK), all after 630239: 630745 `seed_select.slurm` (scripts/seed_select.py -> logs/seed_select/base,
  analysis scripts/seed_select_analysis.py, notebook notebooks/noisyclip_seed_classifier.ipynb; + confirmations of wsched and
  seed2_half1 at checkpoint-300 for schedule-vs-fixed at equal epochs) -> 630746/630747 `mixed_b512_win12_1gpu` -> 630748/630749
  `mixed_b512_win34_1gpu` -> 630750/630751 `mixed_b512_clipphi_1gpu` (plain OpenAI CLIP-L on Phi(x0_hat)) -> 630752/630753
  `mixed_b512_svm_1gpu` (StitchVM, b512 recipe) -> 630240/630241 (1,500 epochs, moved to the end). All b512 = 300 ep, window
  2-3 unless named, ~9.5 h per train+eval. ETA ~Sat 16:00 for the ablations, ~Sun 07:30 for 1,500 ep.
- **Results 2026-11-27 (confirmations, new seeds, 10 sampling steps, H200):**
  - Window 0-1 throughout, 1,000 ep (630238/630239, mixed_win01_cont ckpt-700) vs two-phase 1,000-ep model (wsched_cont ckpt-500):
    OCR 0.308 vs 0.340 (-0.032*), **exact 9.7% vs 5.9% (+3.8pp*)**, align/text PickScore, CLIP, neg-acc, VQAScore all n.s.
    vs base 50: exact +6.0pp*, OCR +0.127*, align PickScore = base 50 (-0.0002).
  - Window 1-2 (630746/630747, b512 300 ep) vs window 2-3: OCR +0.049*, exact +0.9pp n.s., align PickScore +0.0033*, text PickScore
    +0.0075*, neg-acc -0.012*, VQAScore align -0.013 n.s. / text +0.017 n.s. (win 0-1: OCR +0.053*, text VQA -0.037*).
    -> 1-2 = 0-1 on OCR, without the text-set VQAScore drop.
  - Schedule vs fixed ratio at 300 ep (wsched seed1 / seed2_half1 ckpt-300 vs mixed_ratio_16_b512 ckpt-300): OCR +0.014 / -0.008 n.s.,
    exact +1.5pp* / +0.8pp n.s., align PickScore n.s., text VQAScore +0.040* / +0.030*, align VQAScore -0.003 n.s. / -0.020*.
    (Caveat: wsched runs used the older batch shapes.) -> schedule gives no OCR gain; small text-prompt VQAScore gain.
  - Seed classifier (630745, logs/seed_select/base/analysis.txt; base SD1.5, 10 sampling steps eta 0, 128+128 prompts x 10 seeds):
    NoisyCLIP picks better seeds from denoising step 1 for PickScore (best-of-10 gain +0.0069*, 20% of oracle; step 3 27%, step 5
    33%), CLIP-L (step 3 36%), text-set OCR (step 1 14%, step 3 28%*) and text-set VQAScore (step 3 24%, step 5 40%); align-set VQAScore
    only from step 5 (16%). Within-prompt rho small (0.1-0.35), AUROC 0.55-0.70. NoisyCLIP >= plain CLIP-Phi and >= VAE decode at
    steps 1-3; StitchVM best from step 5 (CLIP-L 59%), ~0 before step 3.
  - Window 3-4 (630748/630749) vs 2-3 at 300 ep: OCR 0.115 (-0.020*), exact n.s., align PickScore n.s., text PickScore -0.005*,
    VQAScore align -0.019*. Window curve at 300 ep (OCR): 0-1 0.188, 1-2 0.185, 2-3 0.135, 3-4 0.115, 4-5 0.131.
  - Equal-epoch confirmations (630984, confirm_ckpts.slurm): window 0-1 throughout minus two-phase (2-3 for 500 ep, then 0-1), OCR / exact:
    300 ep +0.039* / +1.1pp, 500 +0.141* / +1.6pp, 600 +0.059* / +1.9pp, 700 +0.039* / +2.8pp*, 800 +0.058* / +2.3pp*, 900 -0.031* / -0.2pp,
    1000 -0.032* / +3.8pp*. 0-1 throughout OCR plateaus ~0.29-0.34 from 500 ep, exact keeps rising (4.3 -> 9.7%); two-phase catches up
    on OCR ~400 ep after switching to 0-1. Align PickScore diffs within +-0.004.
- 2026-11-28: window 2-3 control queued (user OK): 631088 train `mixed_win23_cont_1gpu` (= mixed_wsched_cont but window 2-3 kept; checkpoint-N =
  total 500+N) -> 631089 eval_run_confirm_vqa mixed_win23_cont 500 -> 631090 confirm_ckpts 100-400 -> then 630240/630241 (1,500 epochs).
  - Plain CLIP-L on Phi(x0_hat) judge (630750/630751, mixed_b512_clipphi ckpt-300) vs NoisyCLIP (mixed_ratio_16_b512): OCR 0.115 vs 0.135
    (-0.020*), exact +0.6pp n.s., align PickScore -0.0011 n.s., VQAScore -0.015 / -0.005 n.s.; in-training align PickScore lower at all 5
    ckpts (0.815-0.816 vs 0.817-0.820). vs base 10: PickScore +0.0025*, VQAScore +0.018* / +0.019*. -> NoisyCLIP fine-tuning helps a little.
  - 2026-11-28: report v54: Schedules = S1-S4 (NoisyCLIP only; in-house-scorer runs removed on user request), controlled comparisons split
    into 6 one-change tables + conclusion (scripts/report/edit_{sched,controlled,clipphi}_1128.py); seed section filled (edit_seeds_1128.py).
  - StitchVM judge on the b512 recipe (630752/630753, mixed_b512_svm ckpt-300) vs NoisyCLIP (mixed_ratio_16_b512): OCR 0.173 vs 0.135 (+0.037*),
    exact 4.3% vs 1.8% (+2.5pp*), text PickScore +0.0054*, align CLIP +0.015* (its teacher), align PickScore -0.0005 n.s., VQAScore -0.009 / +0.019 n.s.
    vs base 10: OCR +0.070*, PickScore +0.0031*, VQAScore +0.024* / +0.043*. BUT in-training OCR below NoisyCLIP at ckpt 60-240, equal at 300
    (0.169 vs 0.160) -> text gain not solid; needs a 2nd seed. Report v55 (table 5, Judges, StitchVM decision, Conclusion 4; edit_svm_1129.py).
- 2026-11-29: Google-meeting pitch page https://claude.ai/artifact/4g17Dqchibww82YDJhUeLx (scripts/report/google_pitch/template.html ->
  build_google_pitch.py; refs auto-numbered) + speaker script https://claude.ai/artifact/6HjQFzP2hmby7bywhb7Uzz (google_pitch/script_src.html ->
  build_google_script.py). Job 631161 nc_eval.slurm (scripts/nc_eval.py -> logs/nc_eval/<name>: NoisyCLIP training-reward score on the
  confirmation images, base 6/10/15/50, cont1000 6/8/10/15, win01_1000 10) queued after 631090; 630240 (1,500 ep) now after 631161.
  - 2026-11-29 (user): nc_eval 631161 CANCELLED (not needed). Replaced by 631163 train `mixed_win01_wsched1000_1gpu` (train_mixed_1000.slurm:
    1,000 epochs from scratch, window 0-1, weight schedule v2 for 60 epochs then 50/80; base weights 100/80 so the schedule ends at 50/80)
    -> 631164 eval_run_confirm_vqa mixed_win01_wsched1000 1000 -> 630240/630241 (1,500 ep). Compare with mixed_win01_cont ckpt-700 (fixed 50/80;
    note it restarted the optimizer at epoch 300) and wsched_cont ckpt-500 (schedule, window 2-3 -> 0-1). ETA train ~Tue 03:30.
  - 2026-11-29 (user): 1,500-epoch run 630240 + eval 630241 CANCELLED "for now" (config mixed_cont1500_1gpu kept; resubmit with
    train_mixed_b512.slurm-style launcher + eval_run_confirm_vqa mixed_cont1500 500 if asked).
  - **Window 2-3 control (631088-631090 done 2026-11-29 23:25; mixed_win23_cont ckpt-N = total 500+N, confirmations, new seeds):** OCR / exact at
    total 600-1000: 0.162/3.1%, 0.163/2.8%, 0.178/2.8%, 0.221/3.5%, 0.161/3.3% (500 ep: 0.175/3.6%) -> flat. Two-phase minus 2-3 throughout:
    +0.077*, +0.142*, +0.106*, +0.096*, +0.179* OCR; exact +1.6..+3.3pp (sig from 700). Align PickScore within -0.004..+0.001. -> the gain after
    epoch 500 comes from switching to steps 0-1, not from longer training. Google report v30 + script v18 updated; supervisor report table 2 not yet.
  - 2026-11-30: Google report section 04 got "Progress during training" (two-phase 1,000-ep model per checkpoint at 10 + 15 sampling steps;
    generated by scratchpad ckpt_charts2.py + ckpt_data.json; image grids ckpt_text/ckpt_align from build_meeting1124_imgs.py). Job 631252
    `ckpt15_eval.slurm` (after 631164): 15-step confirmations + VQAScore for epochs 300/600/700/800/900 -> logs/phase3_confirm/ck15_e<epoch>;
    fill them into the charts/table when done. "Schedule" renamed "reward-weight warm-up" in the Google report/script (supervisor's wording).
  - 2026-11-30 (user: max two GPUs at a time on nsdl2): 631252 replaced by 631254 (ckpt15_eval, batch 64, runs now, parallel to 631163).
    Queued after it: 631255 train `mixed_b512_win01_orm_1gpu` (= mixed_b512_win01 but alignment = CLIP-L on the final decoded image; port
    29641) -> 631256 eval_run_confirm_vqa mixed_b512_win01_orm 300. Compare with mixed_b512_win01 checkpoint-300 (one change: the judge).
  - **631254 done 2026-11-30 09:54** (15 sampling steps, two-phase model): OCR / exact / VQAScore align at epoch 300, 600, 700, 800, 900 =
    0.175/3.5%/0.612, 0.272/5.4%/0.620, 0.316/5.2%/0.605, 0.319/6.8%/0.625, 0.336/7.3%/0.631 (1000: 0.372/7.6%/0.640). Google report v39
    (progress charts complete + 15-step grids ckpt15_text/ckpt15_align), script v29. 631255 (CLIP-L final-image judge, steps 0-1) started 09:54.
  - **631255/631256 done 2026-11-30 21:53** (mixed_b512_win01_orm ckpt-300 = CLIP-L on the final image, trained steps 0-1) vs mixed_b512_win01
    (NoisyCLIP): OCR 0.294 vs 0.188 (+0.106*), exact +0.3pp n.s., align PickScore -0.0047*, VQAScore align -0.019 n.s. / text +0.035*.
    In-training OCR level at ckpt 120-240 (0.18-0.20 both), split only at 300 (0.27 vs 0.19). Grids: no repeated words. One seed.
    -> with steps 0-1 the final-image judge helps OCR; NoisyCLIP still better on alignment. Google report v40 + script v30 (section 06 part 3).
  - **631163/631164 done 2026-12-01 06:19** (mixed_win01_wsched1000 ckpt-1000: warm-up, steps 0-1, 1,000 ep in one go) vs mixed_win01_cont ckpt-700
    (fixed 50/80): OCR 0.299 vs 0.308 (-0.010 n.s.), exact 3.0% vs 9.7% (-6.6pp*), align PickScore -0.0036*, VQAScore align -0.015 n.s. / text -0.029*.
    In-training exact 4-9% over ep 400-1000 (noisy). vs base 50: OCR +0.118*, exact -0.7 n.s. -> warm-up does not help at 1,000 ep.
    Google report v41 + script v31 (section 06 part 4). Queue empty.
  - 2026-12-01: speaker script (6HjQFzP2hmby7bywhb7Uzz) is now editable in place (Edit/Save, `artifact` capability; editor added by
    build_google_script.py). The user's browser edits are NOT in script_src.html: `Artifact read` the live version and merge before any republish.
  - 2026-12-03 (user: regular CLIP twin of the 1,000-epoch model; chose CLIP-L on the final image, only the 1,000-epoch twin): config
    `mixed_win01_orm_cont_1gpu` (= mixed_win01_cont but align_reward clip; from mixed_b512_win01_orm ckpt-300, +700 ep, trained steps 0-1;
    checkpoint-N = total 300+N) -> 632420 train (train_mixed_cont700.slurm, port 29651) -> 632421 eval_run_confirm_vqa mixed_win01_orm_cont 700.
    Compare with mixed_win01_cont (NoisyCLIP) at equal checkpoints; ~21 h.
  - 2026-12-03 seed pick without oracle (supervisor's intended test; `scripts/seed_pick_hits.py` -> logs/seed_select/base/pick_hits.txt, no GPU):
    NoisyCLIP's argmax seed after step k is its own final (step-9) favourite in 21/41/61% (align) and 16/50/69% (text) of prompts after
    steps 1/3/5 (chance 10%); top-3 94% at step 5. Same pick is the PickScore best 14-22% (align) / 20-32% (text), VQAScore best 12-20%,
    OCR best 32-37% (chance 25%). Replaced the oracle-share table in Google report section 03 (v52, two charts + table) and the script (v54).
  - 2026-12-03: job 632427 `lowsteps_eval.slurm` (base + cont1000 at 1-5 sampling steps, confirmation setting + VQAScore ->
    logs/phase3_confirm/{base,cont1000}_s{1..5}) to extend the Google report section-04 sampling-steps charts (now x axis 0-20, no value labels).
  - 2026-12-03 (user: both on the same GPU): 632420 + 632427 cancelled, replaced by ONE job 632428 `shared_clip_lowsteps.slurm` (one H200:
    CLIP continuation training + 1-5 step eval in parallel; logs logs/shared_632428_{train,lowsteps}.log). 632421 (CLIP eval) now afterany:632428.
  - 2026-12-03 (Google meeting follow-ups, user: "do these 3 by order of importance"), all chained in the 2nd nsdl2 slot:
    (1) `mixed_b512_win01_ncfinal_1gpu` (= mixed_b512_win01 + NoisyCLIP on the decoded final image as a 5th alignment term,
        MixedReward nc_final) -> 632430 train -> 632431 eval (300). Compare with mixed_b512_win01 ckpt-300.
    (2) NoisyOCR feasibility `scripts/noisyocr_feasibility.py` (noisyocr.slurm, 632433, after 632431): OCR-prompt trajectories of
        logs/stitchvm/traj (17k), PaddleOCR labels on decoded final latents, per-step NoisyCLIP / UNet-feature probe / x0_hat CNN
        predictors of final OCR, held-out within-prompt Spearman + top-1 -> logs/noisyocr/v1/report.txt (smoke first).
    (3) Branching GRPO: config.sample.branch=2 (pipeline branch_generators: siblings share step-0 noise; train_sd15.branch_advantages:
        transition 0 = branch mean vs group, transition 1 = image vs sibling) -> `mixed_b512_win01_branch_1gpu`, train_branch.slurm
        (1-epoch smoke + sibling check, then 300 ep) 632436 -> eval 632437 (afterok). Compare with mixed_b512_win01 ckpt-300.
  - **1-5 sampling-step eval done 2026-12-04 03:22** (inside 632428; logs/phase3_confirm/{base,cont1000}_s{1..5} + phase3_judge). OCR base/ours
    at 1-5 sampling steps: 0.000/0.000, 0.001/0.010, 0.030/0.123, 0.053/0.226, 0.060/0.251; VQAScore align 0.033/0.033, 0.077/0.147,
    0.302/0.500, 0.478/0.593, 0.516/0.624. 1 sampling step = identical blur for both; ours > base 50 on OCR and VQAScore from 4 sampling
    steps. Google report v56: section-04 charts now 1-20 sampling steps. CLIP-continuation training (632428) still running.
  - **(1) Final-image NoisyCLIP term (632430/632431 done 2026-12-04; mixed_b512_win01_ncfinal ckpt-300 vs mixed_b512_win01 ckpt-300,
    confirmation, new seeds, 10 sampling steps):** align PickScore +0.0027*, align CLIP +0.0016*, neg-acc +0.006 n.s., VQAScore align -0.001 n.s.,
    **text-set VQAScore +0.047*** (removes the window-0-1 text-set drop; now 0.560 vs base 0.526 n.s.), text PickScore +0.0057*, text CLIP
    +0.0039*, OCR +0.001 n.s., exact -0.4pp n.s. In-training OCR lower at ckpt 120-240 (0.125-0.150 vs 0.169-0.203), equal at 300. One seed.
    Not yet in any report. 632433 (NoisyOCR) running.
- 2026-12-04 (user: "do all of those" = next-steps plan). Two serial chains on nsdl2 (afterany; 632437 changed to afterany:632436):
  slot 1 (after 632421): 632534 `aux_eval.slurm` [(a) scripts/bench_inference.py -> logs/bench_inference/v1 (s/img, J/img, VRAM vs
  sampling steps, base + ours); (b) scripts/text_edit_eval.py (zero-shot blended-latent word replacement, base 10/50 vs ours 10 =
  cont1000 and win01_1000) -> logs/text_edit/v1, smoke first; (c) seed_select --lora cont1000 -> logs/seed_select/cont1000 + pick_hits]
  -> 632535/632536 mixed_b512_win01_s2 -> 632537/632538 mixed_b512_win01_orm_s2 -> 632539/632540 mixed_final1000 (1,000 ep).
  slot 2 (after 632437): 632541/632542 mixed_b512_win01_ncfinal_s2 -> 632543/632544 mixed_final1000_s2 -> 632545/632546
  mixed_ratio_16_b512_s2 -> 632547/632548 mixed_b512_svm_s2. Seed-2 configs = seed 43 (`_seed2` in config/grpo.py).
  Final recipe `mixed_final1000_1gpu`: NoisyCLIP + nc_final, trained steps 0-1, fixed 50/80, 1,000 ep from scratch. **If branching
  (632436/632437) wins, set config.sample.branch = 2 in mixed_final1000_1gpu before 632539/632543 start** (config read at job start).
  Paper 2026-12-04 (backup scratchpad neurips_2026.tex.bak1204): new paragraph "Does the judge pick the best seed early?" (sec:res_nc),
  1-5 sampling-step sentence in "Longer training on the latent spark", final-image term in Ablations; paper_overleaf.zip rebuilt.
  Page limit still unchecked (no LaTeX on the cluster). To add later: final recipe, seed-2 results, inference cost, editing.
- 2026-12-04 ideas from tese_final.pdf (Alzheimer MRI forecasting LDM thesis; user's supervisor suggested it): (1) equal-compute
  baseline + (5) stratified results -> `scripts/thesis_audit.py` -> logs/thesis_audit/summary.txt (no GPU). Results: ours 1 sample
  (10 sampling steps) vs base best-of-10 picked by NoisyCLIP (10x compute): OCR +0.172* (two-phase) / +0.140* (win01_1000), text
  PickScore +0.010*, align PickScore -0.002 n.s., align VQAScore -0.003 n.s., text VQAScore -0.061*. Strata: OCR gain largest on
  one-word 5-7-char targets (+0.25); 2-word / >=8-char targets OCR +0.09..+0.17 but exact gain 0; gain also on prompts where
  base never succeeds; alignment gain on every GenAI-Bench skill except negation (VQA n.s.).
  (2) "seed floor" trajectory divergence per denoising step (`scripts/trajectory_divergence.py`, traj_div.slurm) -> job 632568,
  inserted in slot 1 after aux 632534 (632535 now afterany:632568) -> logs/traj_divergence/v1.
- 2026-12-04 16:20: NoisyOCR 632433 TIMEOUT (8 h, still in the CPU PaddleOCR stage at ~1,700 imgs/h; nothing saved, OCR was
  only saved at the end). Script split: `--stage gpu` (decode -> logs/noisyocr/v1/imgs.npy memmap + features) and `--stage cpu`
  (resumable OCR chunks ocr_part.npy/ocr_done.npy, then train + report, runs without a GPU). Jobs: 632594 noisyocr_gpu.slurm
  (slot 1, after 632568; 632535 now afterany:632594) -> 632595 noisyocr_cpu.slurm (partition cpu_only, 48 CPUs, 40 OCR workers;
  resubmit to continue if it times out). Branching 632436 FAILED its sibling check (siblings 0.118 vs other branches 3.97: bf16
  numerics, noise is shared) -> check made relative (< 10% of the branch gap) in train_branch.slurm; rerun 632596 -> eval 632597
  (slot 2, after 632542); 632543 (final1000_s2) now afterany:632597. Branch result ~Sat midday, before 632539 starts.
- **2026-12-04 22:40 results (not in any report yet):**
  - CLIP twin (632428/632421, mixed_win01_orm_cont ckpt-700 = CLIP-L on the final image, 1,000 ep, steps 0-1) vs NoisyCLIP twin
    (mixed_win01_cont ckpt-700): OCR 0.388 vs 0.308 (+0.079*) BUT exact 6.1% vs 9.7% (-3.6pp*), align PickScore -0.011* (= base 10),
    neg-acc -0.017*, text PickScore -0.004*, VQAScore align 0.606 vs 0.634 / text 0.554 vs 0.587 (NoisyCLIP better), align CLIP +0.003 n.s.
    OCR-up/exact-down -> check repetition (no robustness run yet).
  - Inference cost (logs/bench_inference/v1, H200, batch 1 / 16): 10 vs 50 sampling steps 4.2x/4.3x faster, 4.6x/4.4x less energy;
    4 steps 8.0x/8.5x faster, 9.5x/8.9x less energy; peak VRAM 2.6/11.6 GB at every step count; ours (merged LoRA) = base cost.
  - Text editing (logs/text_edit/v1, only 92 legible sources of 256): strength 1, OCR ours 0.138 / win01_1000 0.143 vs base 10 0.064
    (+0.07*) and base 50 0.111; line_exact ~1-4% (weak); strength 0.8 gains small. Old word never left. Seam PSNR equal.
  - seed_select cont1000 (trained model): NoisyCLIP pick = PickScore best 15-19% (base 14-22%); best-of-10 on ours: align PickScore
    +0.007* over base best-of-10, OCR 0.411 (+0.242*), VQAScore +0.03 n.s. (logs/thesis_audit/summary.txt rerun).
  - Traj divergence 632568 pending (Priority, cluster busy).
- **2026-12-05 NoisyOCR v2 done (632594 GPU 27 min, 632595 CPU 3h13; logs/noisyocr/v1/report.txt):** held-out 109 prompts x 16 seeds,
  within-prompt Spearman with final OCR: NoisyCLIP 0.10/0.13/0.16/0.20 at steps 2/3/4/5 (plateau ~0.2 to step 8); UNet-feature probe
  0.15/0.20/0.20/0.19 (best 0.26 at step 4 on the window-2-3 sampler); x0_hat-32px CNN ~0.1. Gate (>= 0.3 by step 2-4) NOT met.
  Even at step 8 every predictor is ~0.2 -> pooled features / 32x32 x0_hat lose text detail (limit of these predictors, not proof
  that no noisy OCR judge can work).
- **Trajectory divergence done (632568, logs/traj_divergence/v1):** ratio = MSE(model, base | same seed) / seed floor. All models stay
  well below a seed change: final image 0.17 (win45) .. 0.26 (win01) at 300 ep, 0.33-0.34 at 1,000 ep; OCR prompts change more than
  align. On x0_hat the change peaks at denoising step 2-3 for EVERY window (LoRA acts at all steps at inference) and is larger the
  earlier the trained window (step-0 x0 ratio 0.107 win01 -> 0.024 win45). z_k ratio ~0 early (shared noise dominates).
- 2026-12-05: all 3-5 Dec results added to the reports. Supervisor report v59 (new section #dec "New results (3-5 December)",
  10 one-change tables; windows 1-2 / 3-4 cells filled in). Google report v57 (06 3c CLIP twin at 1,000 ep, 3d final-image term;
  07 equal compute + strata + seed floor; 08 inference cost; 09 long words; new section 10 "Follow-ups from the 3 December
  meeting", Suggestions now 11). Speaker script v55 built from the LIVE version (scripts/report/google_pitch/script_live/index.html;
  script_src.html is stale, do not rebuild from it).
- 2026-12-05 paper REWRITTEN as a standard article (user: "not a log of everything since the beginning"; Overleaf said 12 1/3
  pages, limit 9). New title "Steering the Latent Spark: Few-Step Text-to-Image Generation with RL and a Noise-Aware Process
  Judge". Main text ~3.3k words: intro, related work, method (window 0-1, NoisyCLIP on Phi(x0_hat) + final-image term, reward),
  setup, results (tab:main steps 4-50, fig steps.pdf, fig qual_text.jpg; tab:ablate window / judge / final-image term; "is it
  real": robustness, seed 2, best-of-10, strata, seed floor), limitations (NoisyOCR negative, VAE still needed for OCR),
  conclusion. Appendix: hparams, judge on SD1.5 (noisy_views, nc_steps), inference cost, strata table, editing, qual_align.
  Dropped: OCR-gradient diagnosis story, option 1/2 remedies, pruning, step-count schedule, in-house scorer. Old version:
  git history (commit 9ab08eb) + scratchpad backup. Figures by scripts/paper_figures.py. Checklist still all TODO.
- 2026-12-05 cleanup: deleted 60 obsolete files (SD3 leftovers, old SD1.5 OCR-only and phase-3 curriculum launchers, option-2
  DRaFT code, finished benchmarks, cancelled nc_eval, superseded noisyocr.slurm, one-off report edit scripts, Nov 10-12 report
  builders, unused paper figures). Speaker-script source is now scripts/report/google_pitch/script_live/index.html
  (build_google_script.py + script_src.html deleted). Queued jobs only use eval_run_confirm(_vqa), train_mixed_b512,
  train_mixed_1000, train_branch, train_mixed_cont700 - all kept.
- 2026-12-05 (user: CLIP twin check yes; final recipe AFTER branching; paper = 7 pages in Overleaf after the rewrite):
  632794 ocr_robustness_cliptwin.slurm -> logs/ocr_robustness/v5_cliptwin (base 10/50, NoisyCLIP vs CLIP-L 1,000-ep twins).
  Chains now: slot 1 632535 -> 632536 -> 632794 -> 632537/632538 (orm_s2) -> 632545/632546 (ratio16_s2, moved from slot 2)
  -> 632539/632540 (final seed 1, also afterany:632597). Slot 2: 632542 -> 632596/632597 (branching) -> 632543/632544
  (final seed 2) -> 632547/632548 (svm_s2). **632539 and 632543 are HELD (scontrol hold)**: after the branching result, set
  config.sample.branch = 2 in mixed_final1000_1gpu if it wins (user decides), then `scontrol release 632539 632543`.
- 2026-12-06 results: seed 2 of steps 0-1 300 ep (632535/6) OCR 0.229 (+0.127* vs base 10; seed 1 +0.086*), reproduces. Seed 2 of the
  final-image NoisyCLIP term (632542) does NOT reproduce seed 1 (vs seed-2 steps 0-1: OCR -0.055*, align PickScore -0.002*, text VQA
  +0.017 n.s.) -> proposed to drop it from mixed_final1000 (user to decide). CLIP twin robustness (632794, logs/ocr_robustness/v5_cliptwin):
  CLIP twin more partial-credit OCR (strict +0.099*) but fewer exact words on all readers (PaddleOCR line -3.1pp*, TrOCR -4.0pp*, EasyOCR
  -1.9pp*), fewer text lines (1.7 vs 2.5), no repetition. Branching 632596 trained (300 ep); eval 632597 waiting for a GPU.
- 2026-12-06 supervisor report (GVJCGnFRpqxFzA7cwQukvq, v60) REWRITTEN to cover only 30 Nov - 6 Dec (user request): built by
  scripts/report/dec06/{gather.py -> data.json, build_imgs.py -> img/, build.py -> index.html}; build.py takes CSS/diagram/refs/editor
  from scripts/report/dec06/live.html (= the live page; re-read the artifact into it before rebuilding, the user may edit in browser).
- **2026-12-07 results + final recipe decision:** branching (632596/632597, mixed_b512_win01_branch ckpt-300) vs steps 0-1 seed 1: OCR 0.156 vs 0.188
  (-0.032*), exact -1.3pp n.s., align PickScore -0.0043*, VQAScore align 0.583 vs 0.610 (-0.027*) -> NOT used. CLIP-L final-image judge seed 2
  (632537/632538) vs NoisyCLIP seed 2: OCR -0.005 n.s. (seed 1 was +0.106*), exact +0.8pp n.s., align PickScore -0.0050*, neg-acc -0.016* ->
  NoisyCLIP better on both seeds. Ratio 1.6 seed 2 (632545/632546) = seed 1 (OCR 0.131 vs 0.135 n.s.). User: drop nc_final + no branching.
  `mixed_final1000_1gpu` now = mixed_b512_win01_1gpu for 1,000 epochs (NoisyCLIP, steps 0-1, 50/80); 632539 (seed 1) and 632543 (seed 2)
  released 2026-12-07 ~10:00 -> evals 632540 / 632544; then 632547/632548 StitchVM seed 2. Supervisor report v67: numbered sections with
  "What I did" / "What I gathered" boxes, new section 15 Branching, 16 Status.
- 2026-12-07 (user: max ONE GPU at a time again; a second only if many nsdl2 GPUs are idle): 632543 (final seed 2) now
  afterany:632540, i.e. one serial chain. 632539 (final seed 1) started 2026-12-07 13:46, ~109 s/epoch -> done ~2026-12-08 20:00.
- 2026-12-08 (Google-meeting criticism "why OCR only on the final image?"; user: no no-OCR ablation, do the rest):
  (1) process OCR: `MixedReward(ocr_steps=...)` decodes x0_hat with TAESD after the listed denoising steps for text prompts
      and uses the mean PaddleOCR score as the OCR reward (logged `reward_ocr_reward`; `reward_ocr` = OCR of the VAE final
      image, log only). Config `mixed_b512_win01_tocr_1gpu` (steps 5/7/9, else = mixed_b512_win01), launcher
      `train_tocr.slurm` (1-epoch smoke, then 300 ep) -> eval_run_confirm_vqa mixed_b512_win01_tocr 300. Compare with
      mixed_b512_win01 ckpt-300 (and _s2).
  (2) NoisyOCR v2 `scripts/noisyocr_v2.py` (noisyocr2_gpu.slurm -> noisyocr2_cpu.slurm, logs/noisyocr/v2): CNN on the full
      64x64 x0_hat latent with a CTC reading head on the target word + BCE head for the final OCR; also PaddleOCR on
      TAESD(x0_hat) per step on the held-out trajectories. Same data/labels/held-out prompts as v1. Gate rho >= 0.3 by step 2-4.
  Final seed 2 (632543) waits behind these and is HELD until the user decides (if process OCR holds up, the final recipe
  may switch to it). StitchVM seed 2 stays last.
- **2026-12-09 results (confirmations, new seeds, 10 sampling steps, H200):**
  - Final recipe seed 1 (632539/632540, mixed_final1000 ckpt-1000) vs previous best (mixed_win01_cont ckpt-700): OCR 0.315 vs 0.308
    n.s., exact 8.7% vs 9.7% n.s., neg-acc +0.018*, text PickScore +0.0025*, align PickScore/VQAScore n.s. vs base 50: OCR +0.133*,
    exact +5.0pp*, align PickScore = base 50, VQAScore +0.072* / +0.086*. -> same level as the two-part run, in one clean run.
  - Process OCR (633538/633539, mixed_b512_win01_tocr ckpt-300) vs final-image OCR seed 1 / seed 2: OCR +0.082* / +0.041*, exact
    +0.3 / +1.2pp n.s., text PickScore +0.009* / +0.007*, text VQAScore +0.068* / +0.018 (borderline), alignment unchanged. Cost
    ~110 vs 108.5 s/epoch.
  - NoisyOCR v2 (logs/noisyocr/v2/report.txt): FAILED, rho 0.10-0.14 at steps 2-4 (CTC reading head ~0). PaddleOCR on TAESD(x0_hat)
    passes the bar: 0.22 / 0.31 / 0.49 / 0.62 at denoising steps 2/3/4/5.
  - Plan (user OK): 633655 ocr_robustness_tocr.slurm -> logs/ocr_robustness/v6_tocr (base 10, win01 s1/s2, tocr; 10 sampling steps).
    If strict/exact/EasyOCR/TrOCR hold up and no repetition: release 633656 (mixed_tocr1000_1gpu, HELD) -> 633657 eval -> 633658
    mixed_tocr1000_s2 -> 633659 eval, and cancel 632543/632544. Otherwise cancel 633656-633659 and release 632543 (final seed 2).
    StitchVM seed 2 (632547/632548) must then be re-chained after the last job (it now waits on 632544).
- **Process-OCR robustness (633655, logs/ocr_robustness/v6_tocr, 10 sampling steps) vs final-image OCR seed 1 / seed 2:** strict
  (no substring credit) +0.088* / +0.037*, TrOCR score +0.073* / +0.052*, TrOCR exact +2.1pp (borderline) / +3.1pp*, EasyOCR strict
  +0.069* / +0.035*, line-exact n.s. (+0.1 / +0.8pp), repetition 0.1% (lower), text lines 2.05 vs 2.46 / 2.22 (fewer stray lines)*.
  -> real gain, not partial credit. FINAL RECIPE SWITCHED to process OCR: 632543/632544 cancelled, 633656 released.
  Chain: 633656 mixed_tocr1000 -> 633657 eval -> 633658 mixed_tocr1000_s2 -> 633659 eval -> 632547/632548 StitchVM seed 2.
  The non-process 1,000-epoch run (mixed_final1000 seed 1) stays as the paired reference for mixed_tocr1000.
