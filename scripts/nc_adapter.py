"""NoisyCLIP input adapter for SD1.5 (2026-11-21). NoisyCLIP (asiimo/noisyclip) stays FROZEN; only the latent -> RGB
map that feeds it is learned.

NoisyCLIP was trained on SDXL latents rendered with a fixed SDXL colour map. On SD1.5 we feed it x0_hat projected with
our least-squares Phi (logs/phase1_noisyclip/sd15_50steps/phi.npy, fitted to the VAE image by colour regression), which
was never tuned for what NoisyCLIP needs. Here the affine 4->3 map (15 numbers) is re-fitted so that NoisyCLIP's
embedding of Phi_t(x0_hat_t) matches NoisyCLIP's embedding of the FINAL decoded image (its own verdict on the outcome):
  loss = 1 - cos( NC(Phi_t(x0_hat_t)), NC(final image) )
Variants: "shared" (one map for every step) and "per_t" (one map per DDIM step of the 10-step grid, 150 numbers).

Data: logs/phase1_data/sd15_10steps_eta1 (1440 GenAI-Bench training prompts x 4 seeds, 10-step DDIM eta 1, x0_hat at
every step). 20% of the prompts are held out for the evaluation (Spearman / within-prompt Spearman of the NoisyCLIP
score at each step vs the final image's OpenAI CLIP score and vs NoisyCLIP's own final score).
Writes <out>/phi_shared.npy (5,3), phi_per_t.npy (10,5,3), summary.json and selected.json (which map GRPO should use;
use=false keeps the current Phi).
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase1_noisyclip import CLIP_MEAN, CLIP_STD, Clip  # noqa: E402

PRM_STEPS = (3, 5, 7, 9)  # 0-based steps scored by the GRPO runs (= steps 4/6/8/10 of 10)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="logs/phase1_data/sd15_10steps_eta1")
    p.add_argument("--phi", default="logs/phase1_noisyclip/sd15_50steps/phi.npy")
    p.add_argument("--noisyclip", default="asiimo/noisyclip")
    p.add_argument("--model", default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--min-gain", type=float, default=0.02, help="within-prompt Spearman gain needed to select a map")
    p.add_argument("--max-rows", type=int, default=0, help="smoke test: use only this many trajectories")
    p.add_argument("--out", default="logs/nc_adapter/v1")
    return p.parse_args()


def project(lat, phi):
    """Same as phase1_noisyclip.project, batched over per-sample maps phi (B,5,3) or one map (5,3)."""
    if phi.dim() == 2:
        phi = phi.expand(lat.shape[0], -1, -1)
    rgb = torch.einsum("bchw,bcd->bdhw", lat.float(), phi[:, :4]) + phi[:, 4].view(-1, 3, 1, 1)
    return ((rgb + 1) / 2).clamp(0, 1)


def nc_embed(vision, proj, x):
    """Differentiable copy of Clip.image (bicubic resize 64 -> 224, CLIP normalisation)."""
    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
    x = (x - CLIP_MEAN.to(x.device)) / CLIP_STD.to(x.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        e = proj(vision(pixel_values=x).pooler_output)
    return F.normalize(e.float(), dim=-1)


def within_spearman(score, target, pid):
    vals = []
    for p in np.unique(pid):
        m = pid == p
        if m.sum() >= 3 and np.std(target[m]) > 0 and np.std(score[m]) > 0:
            vals.append(spearmanr(score[m], target[m])[0])
    return float(np.mean(vals))


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    t0 = time.time()
    X, fe, te, pid = [], [], [], []
    for f in sorted(glob.glob(os.path.join(args.data, "shard_*.npz"))):
        d = np.load(f)
        X.append(d["x0_lat"]); fe.append(d["final_img_emb"]); te.append(d["text_emb"]); pid.append(d["prompt_ids"])
    X = np.concatenate(X); fe = np.concatenate(fe).astype(np.float32); te = np.concatenate(te).astype(np.float32)
    pid = np.concatenate(pid)
    if args.max_rows:
        X, fe, te, pid = X[:args.max_rows], fe[:args.max_rows], te[:args.max_rows], pid[:args.max_rows]
    N, S = X.shape[:2]
    print(f"data: {N} trajectories x {S} steps, {len(np.unique(pid))} prompts ({time.time() - t0:.0f}s)", flush=True)
    clip_final = (fe * te).sum(1)  # OpenAI CLIP score of the final image (the evaluation target used everywhere)

    # NoisyCLIP's own verdict on the final image: decode the last x0 (t=1) with the VAE
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float16).to(dev).eval()
    nclip = Clip(args.noisyclip, dev)
    nc_final = np.zeros((N, 768), np.float32)
    with torch.no_grad():
        for b in range(0, N, 32):
            z = torch.from_numpy(X[b:b + 32, -1]).to(dev)
            img = vae.decode(z / vae.config.scaling_factor, return_dict=False)[0]
            nc_final[b:b + 32] = nclip.image(((img.float() + 1) / 2).clamp(0, 1)).cpu().numpy()
    del vae
    nc_final_score = (nc_final * te).sum(1)
    print(f"final NoisyCLIP embeddings done ({time.time() - t0:.0f}s); Spearman(NC final, CLIP final) = "
          f"{spearmanr(nc_final_score, clip_final)[0]:.3f}", flush=True)

    # prompt-level split
    up = sorted(np.unique(pid).tolist())
    random.Random(1).shuffle(up)
    val_p = set(up[:int(len(up) * args.val_frac)])
    is_val = np.array([p in val_p for p in pid])
    tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0]

    # frozen NoisyCLIP vision tower in fp32 (+bf16 autocast) for gradients w.r.t. the input
    from transformers import CLIPModel
    ncm = CLIPModel.from_pretrained(args.noisyclip, torch_dtype=torch.float32).to(dev).eval()
    vision, vproj = ncm.vision_model, ncm.visual_projection
    for q in ncm.parameters():
        q.requires_grad_(False)
    phi0 = torch.from_numpy(np.load(args.phi)).float().to(dev)  # (5,3)
    tgt_all = torch.from_numpy(nc_final).to(dev)

    def train(per_t):
        phi = torch.nn.Parameter(phi0.clone().unsqueeze(0).repeat(S if per_t else 1, 1, 1))
        opt = torch.optim.Adam([phi], lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
        rng = np.random.default_rng(0)
        hist = []
        for it in range(args.iters):
            rows = rng.choice(tr_idx, args.batch)
            ks = rng.integers(0, S, args.batch)
            lat = torch.from_numpy(X[rows, ks]).to(dev)
            p = phi[torch.from_numpy(ks).to(dev)] if per_t else phi[0]
            e = nc_embed(vision, vproj, project(lat, p))
            loss = (1 - (e * tgt_all[torch.from_numpy(rows).to(dev)]).sum(-1)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            hist.append(loss.item())
            if (it + 1) % 250 == 0:
                print(f"  [{'per_t' if per_t else 'shared'}] it {it + 1} loss {np.mean(hist[-250:]):.4f}", flush=True)
        return phi.detach()

    maps = {"base": phi0.unsqueeze(0).repeat(S, 1, 1)}
    print("train shared map", flush=True)
    maps["shared"] = train(False).repeat(S, 1, 1)
    print("train per-step maps", flush=True)
    maps["per_t"] = train(True)
    np.save(os.path.join(args.out, "phi_shared.npy"), maps["shared"][0].cpu().numpy())
    np.save(os.path.join(args.out, "phi_per_t.npy"), maps["per_t"].cpu().numpy())
    print(f"training done ({time.time() - t0:.0f}s)", flush=True)

    # evaluation on held-out prompts (frozen fp16 NoisyCLIP, exactly as in GRPO: Clip.image)
    te_va = torch.from_numpy(te[va_idx]).to(dev)
    res = {}
    for name, ph in maps.items():
        sc = np.zeros((len(va_idx), S), np.float32)
        cos_final = np.zeros((len(va_idx), S), np.float32)
        with torch.no_grad():
            for b in range(0, len(va_idx), 128):
                r = va_idx[b:b + 128]
                for k in range(S):
                    e = nclip.image(project(torch.from_numpy(X[r, k]).to(dev), ph[k]))
                    sc[b:b + len(r), k] = (e * te_va[b:b + len(r)]).sum(-1).cpu().numpy()
                    cos_final[b:b + len(r), k] = (e * tgt_all[torch.from_numpy(r).to(dev)]).sum(-1).cpu().numpy()
        pv = pid[va_idx]
        rows = []
        for k in range(S):
            rows.append({"step": k + 1,
                         "sp_clip": float(spearmanr(sc[:, k], clip_final[va_idx])[0]),
                         "grp_clip": within_spearman(sc[:, k], clip_final[va_idx], pv),
                         "sp_ncfinal": float(spearmanr(sc[:, k], nc_final_score[va_idx])[0]),
                         "grp_ncfinal": within_spearman(sc[:, k], nc_final_score[va_idx], pv),
                         "cos_to_final_emb": float(cos_final[:, k].mean())})
        res[name] = rows

    print(f"\nheld-out: {len(va_idx)} images, {len(val_p)} prompts. Spearman / within-prompt vs final OpenAI CLIP | vs "
          f"NoisyCLIP's final score | cos(emb, final NC emb)")
    for k in range(S):
        line = f"step {k + 1:2d}"
        for name in maps:
            r = res[name][k]
            line += f" | {name:6s} {r['sp_clip']:5.2f}/{r['grp_clip']:5.2f} {r['sp_ncfinal']:5.2f}/{r['grp_ncfinal']:5.2f} {r['cos_to_final_emb']:.3f}"
        print(line)

    def prm_quality(name):  # mean within-prompt Spearman at the PRM steps, both targets
        return float(np.mean([(res[name][k]["grp_clip"] + res[name][k]["grp_ncfinal"]) / 2 for k in PRM_STEPS]))

    q = {n: prm_quality(n) for n in maps}
    best = max(["shared", "per_t"], key=lambda n: q[n])
    use = q[best] - q["base"] >= args.min_gain
    sel = {"use": bool(use), "variant": best if use else "base",
           "file": {"shared": "phi_shared_t.npy", "per_t": "phi_per_t.npy"}[best] if use else None,
           "prm_quality": q, "min_gain": args.min_gain}
    if use and best == "shared":
        np.save(os.path.join(args.out, "phi_shared_t.npy"), maps["shared"].cpu().numpy())  # (10,5,3) for x0phit
    print(f"\nPRM-step quality (mean within-prompt Spearman, steps {[k + 1 for k in PRM_STEPS]}): {q}")
    print(f"selected: {sel}")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"args": vars(args), "n_val": int(len(va_idx)), "results": res, "selected": sel}, f, indent=1)
    if not args.max_rows:
        with open(os.path.join(args.out, "selected.json"), "w") as f:
            json.dump(sel, f, indent=1)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
