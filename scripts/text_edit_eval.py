"""Zero-shot text EDITING (Google meeting 2026-12-03: "editing text in an image, not just adding"). No training.

Question: does a model trained to render text (ours) also replace a word in an existing image better than base SD1.5?
Method = blended latent diffusion (Avrahami et al. 2023) with the evaluation sampler (DDIM eta 0, CFG 7.5):
  1. sources: base SD1.5, 50 sampling steps, held-out OCR prompts x 2 seeds; PaddleOCR finds the line that best
     matches the source word; keep sources whose word is legible (best-line score >= 0.5).
  2. new word = another held-out word; new prompt = the source prompt with the quoted word replaced.
  3. mask = that line's box (padded) -> latent grid. Edit: start from noise inside the mask (strength 1.0: the run
     starts at sampling step 0, so ours uses its trained denoising steps 0-1) or from the noised source (strength 0.8);
     after every DDIM update the latent outside the mask is reset to the source noised to the same level; at the end
     outside = the source latent exactly.
  4. metrics on the edited image: new-word OCR (training reward rule, substring credit), strict (no substring credit),
     line_exact (a detected line == new word), old_left (a line still reads the old word), PSNR outside the mask vs the
     VAE-reconstructed source (seams / leakage). Paired over sources, 95% bootstrap CIs.
Usage: python scripts/text_edit_eval.py --setting base10:none:10 ours10:<lora>:10 base50:none:50 --out logs/text_edit/v1
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ocr_robustness import target_of, norm, score_no_substring, score_paddle, line_box, boot_ci  # noqa: E402

_OCR = None


def _init():
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    global _OCR
    from paddleocr import PaddleOCR
    _OCR = PaddleOCR(device="cpu", use_angle_cls=False, lang="en", ocr_version="PP-OCRv3")


def _lines(img):
    r = _OCR.ocr(img, cls=False)
    if not r or r[0] is None:
        return []
    return [(np.array(l[0], float).tolist(), str(l[1][0])) for l in r[0] if l and len(l) > 1 and l[1]]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--setting", nargs="+", required=True, help="name:lora_or_none:num_steps")
    p.add_argument("--strengths", type=float, nargs="+", default=[1.0, 0.8])
    p.add_argument("--prompts", default="dataset/ocr_simple/test.txt")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--src-steps", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--ocr-workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="smoke test: number of prompts")
    p.add_argument("--out", required=True)
    return p.parse_args()


class Model:
    def __init__(self, lora, device):
        from diffusers import DDIMScheduler, StableDiffusionPipeline
        pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16,
                                                       safety_checker=None, requires_safety_checker=False)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        if lora:
            from peft import PeftModel
            pipe.unet = PeftModel.from_pretrained(pipe.unet, lora).merge_and_unload()
        self.pipe = pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.device = device

    @torch.no_grad()
    def text(self, prompts):
        e, n = self.pipe.encode_prompt(prompts, self.device, 1, True)
        return torch.cat([n, e])

    @torch.no_grad()
    def generate(self, prompts, seeds, steps):
        g = [torch.Generator(device=self.device).manual_seed(int(s)) for s in seeds]
        return self.pipe(prompts, num_inference_steps=steps, guidance_scale=7.5, eta=0.0, generator=g,
                         output_type="pt").images.float().clamp(0, 1)

    @torch.no_grad()
    def encode(self, imgs):
        vae = self.pipe.vae
        return vae.encode((imgs * 2 - 1).half()).latent_dist.mean * vae.config.scaling_factor

    @torch.no_grad()
    def decode(self, z):
        vae = self.pipe.vae
        return (vae.decode(z / vae.config.scaling_factor).sample.float() / 2 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def edit(self, z_src, mask, prompts, seeds, steps, strength):
        sch, unet = self.pipe.scheduler, self.pipe.unet
        sch.set_timesteps(steps, device=self.device)
        ts = sch.timesteps
        k0 = int(round(steps * (1 - strength)))
        noise = torch.stack([torch.randn(z_src.shape[1:], generator=torch.Generator().manual_seed(int(s) + 7))
                             for s in seeds]).to(self.device, z_src.dtype)
        emb = self.text(prompts)
        z = noise.clone() if k0 == 0 else sch.add_noise(z_src, noise, ts[k0:k0 + 1])
        for i in range(k0, len(ts)):
            t = ts[i]
            eps = unet(torch.cat([z, z]), t, encoder_hidden_states=emb).sample
            eu, ec = eps.chunk(2)
            eps = eu + 7.5 * (ec - eu)
            z = sch.step(eps, t, z, eta=0.0).prev_sample
            bg = sch.add_noise(z_src, noise, ts[i + 1:i + 2]) if i + 1 < len(ts) else z_src
            z = mask * z + (1 - mask) * bg
        return z


def psnr_out(a, b, m_img):
    w = 1 - m_img
    mse = (((a - b) ** 2) * w).sum((1, 2, 3)) / (w.sum((1, 2, 3)) * 3 + 1e-8)
    return (10 * torch.log10(1 / mse.clamp_min(1e-10))).cpu().numpy()


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=2)
    dev = torch.device("cuda")
    pool = ProcessPoolExecutor(args.ocr_workers, mp_context=mp.get_context("spawn"), initializer=_init)
    prompts = [l.strip() for l in open(args.prompts) if l.strip()]
    if args.limit:
        prompts = prompts[:args.limit]
    words = sorted({target_of(p) for p in prompts if target_of(p)})

    # 1. sources (base, 50 sampling steps) + PaddleOCR line boxes
    base = Model(None, dev)
    items = [(k, p, s) for k, p in enumerate(prompts) for s in range(args.seeds)]
    src_imgs, src_seeds = [], []
    for b0 in range(0, len(items), args.batch_size):
        batch = items[b0:b0 + args.batch_size]
        seeds = [900000 + k * 16 + s for k, _, s in batch]
        src_imgs.append(base.generate([p for _, p, _ in batch], seeds, args.src_steps).cpu())
        src_seeds += seeds
    src_imgs = torch.cat(src_imgs)
    u8 = (src_imgs * 255).round().byte().permute(0, 2, 3, 1).numpy()
    src_lines = list(pool.map(_lines, list(u8)))
    H, W = u8.shape[1:3]
    keep = []
    for i, ((k, p, s), lines) in enumerate(zip(items, src_lines)):
        tgt = norm(target_of(p))
        best = max(lines, key=lambda l: score_no_substring(norm(l[1]), tgt), default=None)
        if best is None or score_no_substring(norm(best[1]), tgt) < 0.5:
            continue
        box = line_box(best, H, W, pad=0.15)
        if box is None:
            continue
        old = target_of(p)
        cand = [w for w in words if norm(w) != norm(old)]
        new = cand[(k * 7 + s * 13) % len(cand)]
        keep.append(dict(i=i, prompt=p, old=old, new=new, new_prompt=p.replace(f'"{old}"', f'"{new}"'), box=box,
                         seed=src_seeds[i]))
    print(f"[sources] {len(keep)}/{len(items)} with a legible source word", flush=True)
    json.dump(keep, open(os.path.join(args.out, "sources.json"), "w"), indent=1)
    idx = [d["i"] for d in keep]
    S = src_imgs[idx]
    m_img = torch.zeros(len(keep), 1, H, W)
    for j, d in enumerate(keep):
        x0, y0, x1, y1 = d["box"]
        m_img[j, :, y0:y1, x0:x1] = 1
    m_lat = (torch.nn.functional.max_pool2d(m_img, 8) > 0).float()
    z_src = torch.cat([base.encode(S[b:b + args.batch_size].to(dev)) for b in range(0, len(S), args.batch_size)])
    recon = torch.cat([base.decode(z_src[b:b + args.batch_size]).cpu() for b in range(0, len(S), args.batch_size)])
    del base
    torch.cuda.empty_cache()

    # 2. edits
    res, grids = {}, {}
    for spec in args.setting:
        name, lora, steps = spec.split(":")
        model = Model(None if lora == "none" else lora, dev)
        for st in args.strengths:
            key = f"{name}_str{st:g}"
            outs = []
            for b in range(0, len(keep), args.batch_size):
                ks = keep[b:b + args.batch_size]
                z = model.edit(z_src[b:b + len(ks)], m_lat[b:b + len(ks)].to(dev, z_src.dtype),
                               [d["new_prompt"] for d in ks], [d["seed"] for d in ks], int(steps), st)
                outs.append(model.decode(z).cpu())
            E = torch.cat(outs)
            eu8 = (E * 255).round().byte().permute(0, 2, 3, 1).numpy()
            lines = list(pool.map(_lines, list(eu8)))
            M = {m: np.zeros(len(keep)) for m in ["ocr", "strict", "line_exact", "old_left"]}
            for j, (d, ls) in enumerate(zip(keep, lines)):
                txt = [norm(l[1]) for l in ls]
                rec, new, old = "".join(txt), norm(d["new"]), norm(d["old"])
                M["ocr"][j] = score_paddle(rec, new)
                M["strict"][j] = score_no_substring(rec, new)
                M["line_exact"][j] = float(any(t == new for t in txt))
                M["old_left"][j] = float(any(t == old for t in txt))
            M["psnr_out"] = psnr_out(E, recon, m_img)
            res[key] = M
            grids[key] = E[:8]
            print(f"[{key}] " + "  ".join(f"{m} {v.mean():.3f}" for m, v in M.items()), flush=True)
            np.savez(os.path.join(args.out, f"{key}.npz"), **M)
        del model
        torch.cuda.empty_cache()
    pool.shutdown()

    # 3. report (paired over the same sources)
    from torchvision.utils import save_image
    save_image(torch.cat([recon[:8]] + [grids[k] for k in res]), os.path.join(args.out, "grid.png"), nrow=8)
    lines = [f"{len(keep)} edits (sources: base SD1.5, {args.src_steps} sampling steps, legible source word). "
             f"Rows of grid.png: source, then " + ", ".join(res)]
    for k, M in res.items():
        lines.append(f"{k:22s} " + "  ".join(f"{m} {v.mean():.3f}" for m, v in M.items()))
    for st in args.strengths:
        ref = f"base10_str{st:g}"
        for k in res:
            if k == ref or not k.endswith(f"_str{st:g}") or ref not in res:
                continue
            parts = []
            for m in ["ocr", "strict", "line_exact", "old_left", "psnr_out"]:
                d = res[k][m] - res[ref][m]
                lo, hi = boot_ci(d)
                parts.append(f"{m} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}")
            lines.append(f"{k} - {ref}: " + "  ".join(parts))
    open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
