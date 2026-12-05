"""Where along the trajectory does the trained model leave the base model? ("seed floor" idea from tese_final.pdf)

For each held-out prompt and seed, run the evaluation sampler (DDIM eta 0, 10 sampling steps, CFG 7.5) with the base
model and with each trained model from the SAME initial noise. After every denoising step k = 0..9 record z_k (the
latent after the step) and x0_hat_k (the predicted clean latent). Per step:
  change(model) = MSE(model, base | same seed)
  seed floor    = MSE(base seed a, base seed b)       (how much the latent differs when only the noise changes)
  ratio         = change / seed floor                 (< 1: the model moves the latent less than a new seed does)
Also the final decoded image (pixel MSE). Models trained on different denoising-step windows (0-1, 2-3, 4-5; 300 epochs)
show whether the change starts at the trained steps.
Usage: python scripts/trajectory_divergence.py --model name:lora ... --out logs/traj_divergence/v1
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase3_eval import prompt_sets  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs="+", required=True, help="name:lora_dir")
    p.add_argument("--prompts-per-set", type=int, default=64)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", default="logs/traj_divergence/v1")
    # prompt_sets() expects the phase3_eval arguments
    p.add_argument("--sets", nargs="+", default=["align", "ocr"])
    p.add_argument("--genai-bench", default="dataset/genai_bench")
    p.add_argument("--negatives", default="dataset/genai_bench/negatives.json")
    p.add_argument("--ocr-prompts", default="dataset/ocr_simple/test.txt")
    return p.parse_args()


def load(lora, dev):
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16,
                                                   safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    if lora:
        from peft import PeftModel
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora).merge_and_unload()
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(dev)


@torch.no_grad()
def trajectory(pipe, prompts, z_T, steps):
    dev = z_T.device
    e, n = pipe.encode_prompt(prompts, dev, 1, True)
    emb = torch.cat([n, e])
    sch = pipe.scheduler
    sch.set_timesteps(steps, device=dev)
    z, zs, x0s = z_T.clone(), [], []
    for t in sch.timesteps:
        eps = pipe.unet(torch.cat([z, z]), t, encoder_hidden_states=emb).sample
        eu, ec = eps.chunk(2)
        out = sch.step(eu + 7.5 * (ec - eu), t, z, eta=0.0)
        z = out.prev_sample
        zs.append(z.float().cpu())
        x0s.append(out.pred_original_sample.float().cpu())
    vae = pipe.vae
    img = (vae.decode(z / vae.config.scaling_factor).sample.float() / 2 + 0.5).clamp(0, 1).cpu()
    return torch.stack(zs, 1), torch.stack(x0s, 1), img  # (B, T, 4, 64, 64), (B, 3, 512, 512)


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    sets = prompt_sets(args)
    items = [(name, p) for name in args.sets for _, p, _ in sets[name][:args.prompts_per_set]]
    prompts = [p for _, p in items]
    setname = np.array([n for n, _ in items])
    seeds = (11, 22)
    noise = {s: torch.stack([torch.randn(4, 64, 64, generator=torch.Generator().manual_seed(s * 100000 + i))
                             for i in range(len(prompts))]).half() for s in seeds}

    def run(pipe, seed):
        Z, X, I = [], [], []
        for b in range(0, len(prompts), args.batch_size):
            z, x, im = trajectory(pipe, prompts[b:b + args.batch_size],
                                  noise[seed][b:b + args.batch_size].to(dev), args.steps)
            Z.append(z); X.append(x); I.append(im)
        return torch.cat(Z), torch.cat(X), torch.cat(I)

    def mse(a, b):  # (B, T, ...) -> (B, T) per step; (B, C, H, W) image -> (B,)
        d = (a - b) ** 2
        return d.flatten(2).mean(-1).numpy() if a.dim() == 5 else d.flatten(1).mean(-1).numpy()
    base = load(None, dev)
    B = {s: run(base, s) for s in seeds}
    del base
    torch.cuda.empty_cache()
    floor = {k: mse(B[seeds[0]][i], B[seeds[1]][i]) for i, k in enumerate(["z", "x0", "img"])}
    res = {"floor": {k: v.tolist() for k, v in floor.items()}, "set": setname.tolist(), "models": {}}
    lines = [f"{len(prompts)} prompts ({', '.join(args.sets)}) x 2 seeds, {args.steps} sampling steps, DDIM eta 0.",
             "Ratio = MSE(model, base | same seed) / MSE(base seed a, base seed b), mean over prompts and both seeds.",
             "Per denoising step k (after the step): ratio on x0_hat | ratio on z_k.  Last column: final image (pixels)."]
    for spec in args.model:
        name, lora = spec.split(":", 1)
        pipe = load(lora, dev)
        r = {}
        outs = {s: run(pipe, s) for s in seeds}  # one run per seed, reused for all three quantities
        for k, i in (("z", 0), ("x0", 1), ("img", 2)):
            r[k] = np.mean([mse(outs[s][i], B[s][i]) for s in seeds], 0)
        del pipe
        torch.cuda.empty_cache()
        res["models"][name] = {k: v.tolist() for k, v in r.items()}
        for subset in ["all"] + list(args.sets):
            m = np.ones(len(prompts), bool) if subset == "all" else setname == subset
            rx = r["x0"][m].mean(0) / floor["x0"][m].mean(0)
            rz = r["z"][m].mean(0) / floor["z"][m].mean(0)
            ri = r["img"][m].mean() / floor["img"][m].mean()
            lines.append(f"{name:14s} {subset:5s} " + " ".join(f"{a:.3f}|{b:.3f}" for a, b in zip(rx, rz))
                         + f"   img {ri:.3f}")
        print("\n".join(lines[-3:]), flush=True)
    json.dump(res, open(os.path.join(args.out, "results.json"), "w"))
    open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
