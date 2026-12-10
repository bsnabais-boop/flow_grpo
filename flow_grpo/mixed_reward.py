"""Mixed prompt-alignment + text-rendering reward for SD1.5 GRPO (Phase 3).

reward = align_weight * alignment + ocr_weight * OCR      (OCR only for prompts with a quoted target text)

alignment, two variants:
  "clip"  ORM: cos(CLIP ViT-L/14 image embedding of the FINAL decoded image, CLIP text embedding)
  "prm"   PRM: our noise-aware scorer (scripts/phase1_train_scorer.py, e.g. v2_lat_10steps_eta1) on the predicted
          clean latent x0_hat at a few denoising steps (no VAE decode), averaged over those steps = cumulative
          process reward (the slides' Phase 2/3 formulation).

alignment "noisyclip": NoisyCLIP (Ramos et al., ECCV 2026, HF asiimo/noisyclip; CLIP ViT-L/14 with a fine-tuned vision
          tower, trained on SDXL latents) on the latent at the PRM steps, rendered to RGB with NoisyCLIP's fixed linear
          approximation. noisyclip_input: "zt" (the noisy latent, as in the paper), "x0" (the predicted clean latent) or
          "x0phi" (x0 with our SD1.5-fitted Phi). Supervisor (2026-11-11): use NoisyCLIP, do not train CLIP ourselves.

alignment "stitchvm" (2026-11-20): StitchVM value model (flow_grpo/stitchvm.py, scripts/stitchvm_build.py; default
          logs/stitchvm/A2_nctail_oaiteach_traj = NoisyCLIP tail distilled from OpenAI CLIP on on-policy trajectories) on
          the noisy latent z_t itself: features of the first UNet down blocks (BASE UNet: LoRA disabled, so the judge
          does not drift with the policy) -> stitch -> CLIP tail -> cosine with the CLIP text embedding. No x0, no VAE.
          Needs set_unet(unet, null_embedding) from the trainer.

Weight curriculum (supervisor's suggestion): weight_schedule = (ramp_epochs, align_end_frac[, ocr_start_frac]). Over the
first ramp_epochs the OCR weight rises linearly ocr_start_frac*ocr_weight -> ocr_weight (supervisor 2026-11-11: do not
start OCR at zero) and the alignment weight falls align_weight -> align_end_frac*align_weight
(alignment first, text later; alignment never goes to zero). With per-prompt normalisation only the ratio matters,
and only on prompts with a text target.

PRM query points: prm_fracs (fractions of the trajectory, e.g. 0.4, 0.6, 0.8, 1.0) are mapped to step indices for the
current number of denoising steps (needed with a steps curriculum); prm_steps (fixed indices) is used otherwise.

ocr_steps (2026-12-08, Google meeting: "why OCR only on the final image?"): process OCR. For text prompts the x0_hat
prediction after each listed denoising step is decoded with TAESD (tiny decoder, no VAE) and read by PaddleOCR; the OCR
reward is the mean over those steps. The final image (VAE) is still OCR-read, but only for logging ("ocr"), so training
curves stay comparable with older runs; the reward uses "ocr_reward". Needs the OCR pool (ocr_workers > 0).

nc_final (2026-12-03, Google meeting: "also use alignment at the end"): with align="noisyclip", NoisyCLIP also scores the
decoded FINAL image (decoded anyway for OCR) and that score joins the average as one more term:
alignment = mean(NC(Phi(x0_hat)) at the PRM steps, NC(final image)). Default False = unchanged behaviour.

Advantages must be normalised per prompt (config.sample.global_std = False): OCR rewards are ~10x larger than the
alignment spread, so a global std would mute the alignment-only prompts.
"""
import os
import sys

import numpy as np
import torch

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)


def has_text_target(prompt):
    return prompt.count('"') >= 2


class MixedReward:
    def __init__(self, device, align="prm", prm_dir=None, phi_path=None, prm_steps=(3, 5, 7, 9),
                 align_weight=100.0, ocr_weight=80.0, clip_name="openai/clip-vit-large-patch14",
                 weight_schedule=None, prm_fracs=None, noisyclip_name="asiimo/noisyclip", noisyclip_input="zt",
                 ocr_workers=0, stitchvm_dir=None, nc_phi_t=None, nc_final=False, ocr_steps=None):
        from phase1_noisyclip import Clip, project, nc_project  # noqa: E402
        import flow_grpo.rewards
        self.device, self.align = device, align
        self.align_weight, self.ocr_weight = align_weight, ocr_weight
        self.base_align, self.base_ocr = align_weight, ocr_weight
        self.weight_schedule = weight_schedule
        self.prm_fracs = prm_fracs
        self.prm_steps = set(prm_steps)
        self.nc_final = bool(nc_final)
        assert not self.nc_final or align == "noisyclip", "nc_final needs align='noisyclip'"
        self.clip = Clip(clip_name, device)
        # ocr_workers > 0: PaddleOCR in a pool of CPU processes (flow_grpo/ocr_pool.py), used through submit()
        self.ocr_pool = None
        self.ocr_steps = set(ocr_steps) if ocr_steps else set()
        assert not self.ocr_steps or ocr_workers > 0, "ocr_steps needs the OCR pool (ocr_workers > 0)"
        if self.ocr_steps:
            from diffusers import AutoencoderTiny
            self.taesd_dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32  # fp16 crawls on CPU
            self.taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=self.taesd_dtype).to(device).eval()
        if ocr_workers > 0:
            from flow_grpo.ocr_pool import ParallelOcr
            self.ocr_pool = ParallelOcr(ocr_workers)
            self.ocr = None
        else:
            self.ocr = flow_grpo.rewards.ocr_score(device)
        self.project = project
        self.nc_project, self.nc_input = nc_project, noisyclip_input
        if align == "noisyclip":
            self.nclip = Clip(noisyclip_name, device)
            if noisyclip_input == "x0phi":
                self.phi = torch.from_numpy(np.load(phi_path)).to(device)
            elif noisyclip_input == "x0phit":  # per-step maps (10,5,3) from scripts/nc_adapter.py, NoisyCLIP frozen
                self.phi_t = torch.from_numpy(np.load(nc_phi_t)).float().to(device)
        if align == "stitchvm":
            from flow_grpo.stitchvm import load_stitchvm
            self.svm, meta = load_stitchvm(stitchvm_dir, device)
            self.svm_head = meta["head"]
            self.unet, self.null = None, None
        if align == "prm":
            from phase1_train_scorer import load_scorer
            self.scorer = load_scorer(prm_dir, clip_name, device)
            self.phi = torch.from_numpy(np.load(phi_path)).to(device)
        self._scores, self._text = None, None

    def set_unet(self, unet, null_embedding):
        """StitchVM head: the (LoRA-wrapped) policy UNet; its adapter is disabled while computing the head features."""
        self.unet, self.null = unet, null_embedding

    def _head(self, zt, t):
        import contextlib
        from flow_grpo.stitchvm import unet_head_features
        off = self.unet.disable_adapter() if hasattr(self.unet, "disable_adapter") else contextlib.nullcontext()
        with off:
            return unet_head_features(self.unet, zt, t, self.null, [self.svm_head])[self.svm_head]

    def set_epoch(self, epoch):
        if not self.weight_schedule:
            return
        ramp, end_frac = self.weight_schedule[:2]
        ocr_start = self.weight_schedule[2] if len(self.weight_schedule) > 2 else 0.0
        r = min(1.0, epoch / float(ramp))
        self.ocr_weight = self.base_ocr * (ocr_start + (1.0 - ocr_start) * r)
        self.align_weight = self.base_align * (1.0 - (1.0 - end_frac) * r)

    # ---------- PRM: called by the sampling pipeline at every step ----------
    def start(self, prompts, num_steps=None):
        """Call before sampling a batch; returns the x0 callback for pipeline_with_logprob."""
        if self.prm_fracs and num_steps:
            self.prm_steps = {min(num_steps - 1, max(0, int(round(f * num_steps)) - 1)) for f in self.prm_fracs}
        self._num_steps = num_steps
        self._text = self.clip.text(list(prompts))
        self._scores = []
        self._ocr_futs = []   # process OCR: one list of futures per step in ocr_steps
        self._ocr_idx = [k for k, p in enumerate(prompts) if has_text_target(p)]
        prompts = list(prompts)
        if self.align not in ("prm", "noisyclip", "stitchvm"):
            assert not self.ocr_steps, "ocr_steps needs a process alignment judge (the x0 callback)"
            return None

        @torch.no_grad()
        def cb(i, t, x0, zt=None):
            if i in self.ocr_steps and self._ocr_idx:
                img = self.taesd.decode(x0[self._ocr_idx].to(self.taesd_dtype), return_dict=False)[0]
                img = ((img.float() + 1) / 2).clamp(0, 1)
                arr = (img * 255).round().to(torch.uint8).cpu().numpy().transpose(0, 2, 3, 1)
                self._ocr_futs.append(self.ocr_pool.submit(list(arr), [prompts[k] for k in self._ocr_idx]))
            if i not in self.prm_steps:
                return
            if self.align == "stitchvm":
                assert self.unet is not None, "MixedReward.set_unet() was not called"
                feat = self._head(zt, t)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = self.svm(feat)
                self._scores.append((e.float() * self._text).sum(-1))
                return
            if self.align == "noisyclip":
                lat = zt if self.nc_input == "zt" else x0
                if self.nc_input == "x0phit":
                    assert self._num_steps in (None, self.phi_t.shape[0]), "per-step Phi was fitted on the 10-step grid"
                    rgb = self.project(x0.float(), self.phi_t[i])
                elif self.nc_input == "x0phi":
                    rgb = self.project(x0.float(), self.phi)
                else:
                    rgb = self.nc_project(lat.float())
                e = self.nclip.image(rgb)
                self._scores.append((e.float() * self._text).sum(-1))
                return
            tt = t.to(self.device).long().reshape(-1).expand(x0.shape[0])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = self.scorer(self.project(x0.float(), self.phi), tt, x0.float() if self.scorer.latent_input else None)
            self._scores.append((e.float() * self._text).sum(-1))
        return cb

    # ---------- after sampling ----------
    @torch.no_grad()
    def submit(self, images, prompts):
        """Computes the GPU parts now and starts the OCR; returns finish() -> the dict __call__ returns.
        With the OCR pool the OCR runs on CPU workers while the caller samples the next batch; without it the OCR runs
        inside finish(). The reward weights are those of the current epoch (captured here)."""
        B = len(prompts)
        if self.align in ("prm", "noisyclip", "stitchvm"):
            assert len(self._scores) == len(self.prm_steps), "pipeline did not call the x0 callback"
            terms = list(self._scores)
            if self.nc_final:   # NoisyCLIP on the decoded final image as one more term of the average
                terms.append((self.nclip.image(images.float()) * self._text).sum(-1))
            align = torch.stack(terms, 1).mean(1)
        else:
            align = (self.clip.image(images.float()) * self._text).sum(-1)
        # CLIP ORM score of the final image is always logged (it is the alignment metric) - cheap
        clip_final = (self.clip.image(images.float()) * self._text).sum(-1) if self.align != "clip" else align
        idx = [k for k in range(B) if has_text_target(prompts[k])]
        w_align, w_ocr = self.align_weight, self.ocr_weight
        futures = None
        if idx and self.ocr_pool is not None:
            arr = (images[idx] * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy().transpose(0, 2, 3, 1)
            futures = self.ocr_pool.submit(list(arr), [prompts[k] for k in idx])
        images_text = images[idx] if (idx and futures is None) else None
        step_futs = list(self._ocr_futs) if self.ocr_steps else None
        if step_futs is not None:
            assert not idx or len(step_futs) == len(self.ocr_steps), "pipeline did not decode every OCR step"

        def finish():
            ocr = torch.full((B,), float("nan"), device=self.device)
            if idx:
                if futures is not None:
                    scores = [f.result() for f in futures]
                else:
                    scores, _ = self.ocr(images_text, [prompts[k] for k in idx], [{"target_text": prompts[k]} for k in idx])
                ocr[idx] = torch.as_tensor([float(x) for x in scores], device=self.device)
            ocr_reward = ocr
            if step_futs is not None:
                ocr_reward = torch.full((B,), float("nan"), device=self.device)
                if idx:
                    per_step = torch.tensor([[f.result() for f in futs] for futs in step_futs], device=self.device)
                    ocr_reward[idx] = per_step.mean(0)
            total = w_align * align + w_ocr * torch.nan_to_num(ocr_reward, nan=0.0)
            return {"avg": total, "align": align, "clip_final": clip_final, "ocr": ocr, "ocr_reward": ocr_reward}
        return finish

    @torch.no_grad()
    def __call__(self, images, prompts):
        """images: (B,3,H,W) in [0,1] (final decoded images; needed for OCR and for the ORM variant)."""
        return self.submit(images, prompts)()
