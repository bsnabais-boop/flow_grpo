"""NoisyOCR feasibility (2026-12-03, Google meeting): can a cheap judge on the noisy state predict the FINAL OCR score
early enough to be a process reward for text? Offline, no RL.

Data: the on-policy trajectories of the StitchVM work (logs/stitchvm/traj, base SD1.5, 10 sampling steps, CFG 7.5):
only the OCR-prompt trajectories (prompt ids >= 100000, 1088 training prompts x 16 seeds). z_t is stored at every step;
half the trajectories have eta = 1 at every step ("eta1"), half only at denoising steps 2-3 ("win23", deterministic after).

Stages (each cached in --out):
  decode    (GPU) decode the final latent at 512 px -> imgs.npy (uint8 memmap)
  labels    (CPU) PaddleOCR (the training reward) on imgs.npy, resumable chunks -> ocr.npy
  features  for steps k = 0..8 (z_t entering denoising step k): one CFG UNet pass -> x0_hat_k;
              NoisyCLIP(Phi(x0_hat_k)) score with the prompt (= current alignment judge, baseline)
              prompt-conditioned UNet features, mean+max pooled: mid block and up blocks 0, 1 (-> 7680 dims)
              x0_hat_k downsampled to 32x32 (for the CNN predictor)
  train     two learned predictors of the final OCR score, trained on 90% of the prompts (all steps jointly, step
            one-hot as input): "probe" = MLP on the pooled UNet features; "cnn" = small CNN on x0_hat (32x32) + CLIP
            text embedding of the prompt + step. Target: OCR score (BCE with soft labels).
  report    on the 10% held-out prompts, per step k and per sampler: within-prompt Spearman with the final OCR (16 seeds
            per prompt), top-1 hit rate (pick = the best seed, ties count), AUROC good (OCR >= 0.5) vs bad; vs NoisyCLIP
            and chance. Gate for a process reward: within-prompt Spearman clearly > 0 (>= ~0.3) by step 2-4.

Usage: python scripts/noisyocr_feasibility.py --stage all
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
STEPS = list(range(9))


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=["gpu", "cpu", "decode", "labels", "features", "train", "report", "all"])
    p.add_argument("--traj", default=os.path.join(ROOT, "logs/stitchvm/traj"))
    p.add_argument("--out", default=os.path.join(ROOT, "logs/noisyocr/v1"))
    p.add_argument("--phi", default=os.path.join(ROOT, "logs/phase1_noisyclip/sd15_50steps/phi.npy"))
    p.add_argument("--ocr-workers", type=int, default=16)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--max-traj", type=int, default=0, help="smoke test")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=15)
    return p.parse_args()


def select(a):
    pid = np.load(os.path.join(a.traj, "prompt_ids.npy"))
    idx = np.where(pid >= 100000)[0]
    if a.max_traj:
        idx = idx[:a.max_traj]
    return idx, pid[idx], np.load(os.path.join(a.traj, "sampler.npy"))[idx]


def prompts_for(pids):
    with open(os.path.join(ROOT, "dataset/ocr_simple/train.txt")) as f:
        lines = [l.strip() for l in f if l.strip()]
    return [lines[p - 100000] for p in pids]


def load_pipe(device):
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16,
                                                   safety_checker=None, requires_safety_checker=False).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler.set_timesteps(10, device=device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def encode(pipe, texts, device):
    ids = pipe.tokenizer(texts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    return pipe.text_encoder(ids.to(device))[0]


@torch.no_grad()
def stage_decode(a, device):
    """GPU: decode every final latent once to uint8 images (memmap imgs.npy) so the slow CPU OCR can run in a
    CPU-only job (2026-12-04: v1 timed out after 8 h with the GPU idle while PaddleOCR ran)."""
    f = os.path.join(a.out, "imgs.npy")
    if os.path.exists(f + ".done"):
        return
    idx, _, _ = select(a)
    z0 = np.load(os.path.join(a.traj, "z0.npy"), mmap_mode="r")
    pipe = load_pipe(device)
    out = np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8, shape=(len(idx), 512, 512, 3))
    t0 = time.time()
    for b0 in range(0, len(idx), a.batch):
        ii = idx[b0:b0 + a.batch]
        lat = torch.from_numpy(np.asarray(z0[ii])).to(device)
        im = pipe.vae.decode(lat / pipe.vae.config.scaling_factor, return_dict=False)[0]
        im = ((im.float() + 1) / 2).clamp(0, 1)
        out[b0:b0 + len(ii)] = (im * 255).round().byte().cpu().numpy().transpose(0, 2, 3, 1)
        if (b0 // a.batch) % 50 == 0:
            print(f"[decode] {b0 + len(ii)}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    out.flush(); del out
    open(f + ".done", "w").write("ok\n")


def stage_labels(a, device):
    """CPU: PaddleOCR (the training reward) on the decoded images, in chunks saved as they finish (resumable)."""
    f = os.path.join(a.out, "ocr.npy")
    if os.path.exists(f):
        return
    from flow_grpo.ocr_pool import ParallelOcr
    idx, pids, _ = select(a)
    prompts = prompts_for(pids)
    imgs = np.load(os.path.join(a.out, "imgs.npy"), mmap_mode="r")
    part, done_f = os.path.join(a.out, "ocr_part.npy"), os.path.join(a.out, "ocr_done.npy")
    ocr = np.load(part) if os.path.exists(part) else np.zeros(len(idx), np.float32)
    done = np.load(done_f) if os.path.exists(done_f) else np.zeros(len(idx), bool)
    pool = ParallelOcr(a.ocr_workers)
    t0, n0, C = time.time(), int(done.sum()), 1024
    for b0 in range(0, len(idx), C):
        if done[b0:b0 + C].all():
            continue
        ii = range(b0, min(len(idx), b0 + C))
        futs = pool.submit([np.asarray(imgs[i]) for i in ii], [prompts[i] for i in ii])
        ocr[b0:b0 + len(ii)] = [x.result() for x in futs]
        done[b0:b0 + len(ii)] = True
        np.save(part, ocr); np.save(done_f, done)
        el = time.time() - t0
        print(f"[labels] {done.sum()}/{len(idx)} {el:.0f}s ({(done.sum() - n0) / max(el, 1) * 3600:.0f} imgs/h)", flush=True)
    pool.shutdown()
    np.save(f, ocr)
    print(f"[labels] OCR mean {ocr.mean():.3f}, >=0.5: {(ocr >= 0.5).mean():.1%}, exact: {(ocr >= 1).mean():.1%}", flush=True)


@torch.no_grad()
def stage_features(a, device):
    f = os.path.join(a.out, "feats.npz")
    if os.path.exists(f):
        return
    from phase1_noisyclip import Clip, project
    idx, pids, _ = select(a)
    prompts = prompts_for(pids)
    zt_all = np.load(os.path.join(a.traj, "zt.npy"), mmap_mode="r")
    pipe = load_pipe(device)
    unet, sched = pipe.unet, pipe.scheduler
    nclip = Clip("asiimo/noisyclip", device)
    phi = torch.from_numpy(np.load(a.phi)).to(device)
    null = encode(pipe, [""], device)
    grabbed = {}
    hooks = [unet.mid_block.register_forward_hook(lambda m, i, o: grabbed.__setitem__("mid", o)),
             unet.up_blocks[0].register_forward_hook(lambda m, i, o: grabbed.__setitem__("up0", o)),
             unet.up_blocks[1].register_forward_hook(lambda m, i, o: grabbed.__setitem__("up1", o))]
    N, K = len(idx), len(STEPS)
    feat = np.zeros((N, K, 7680), np.float16)
    x0s = np.zeros((N, K, 4, 32, 32), np.float16)
    nc = np.zeros((N, K), np.float32)
    temb = np.zeros((N, 768), np.float16)
    ac = sched.alphas_cumprod.to(device)
    t0 = time.time()
    for b0 in range(0, N, a.batch):
        ii = idx[b0:b0 + a.batch]; B = len(ii)
        P = prompts[b0:b0 + B]
        cond = encode(pipe, P, device)
        ehs = torch.cat([null.expand(B, -1, -1), cond])
        te = nclip.text(P)
        temb[b0:b0 + B] = te.half().cpu().numpy()
        Z = torch.from_numpy(np.asarray(zt_all[ii][:, :K])).to(device)        # (B,K,4,64,64)
        for k in STEPS:
            t = sched.timesteps[k]
            z = Z[:, k].half()
            eps = unet(torch.cat([z, z]), t, encoder_hidden_states=ehs, return_dict=False)[0]
            eu, ec = eps.chunk(2)
            e = eu + 7.5 * (ec - eu)
            x0 = (z.float() - (1 - ac[t]).sqrt() * e.float()) / ac[t].sqrt()
            pooled = []
            for name in ("mid", "up0", "up1"):
                h = grabbed[name]
                h = h[0] if isinstance(h, tuple) else h
                h = h[B:].float()                                              # prompt-conditioned half
                pooled += [h.mean((2, 3)), h.amax((2, 3))]
            feat[b0:b0 + B, k] = torch.cat(pooled, 1).half().cpu().numpy()
            x0s[b0:b0 + B, k] = F.avg_pool2d(x0, 2).half().cpu().numpy()
            rgb = project(x0, phi)
            nc[b0:b0 + B, k] = (nclip.image(rgb) * te).sum(-1).cpu().numpy()
        if (b0 // a.batch) % 20 == 0:
            print(f"[features] {b0 + B}/{N} {time.time() - t0:.0f}s", flush=True)
    for h in hooks:
        h.remove()
    np.savez(f, feat=feat, x0=x0s, nc=nc, text=temb)


class CNN(nn.Module):
    def __init__(self, K):
        super().__init__()
        c = [4, 64, 128, 256, 256]
        self.conv = nn.Sequential(*[m for i in range(4) for m in
                                    (nn.Conv2d(c[i], c[i + 1], 3, 2 if i else 1, 1), nn.GroupNorm(8, c[i + 1]), nn.SiLU())])
        self.head = nn.Sequential(nn.Linear(256 * 2 + 768 + K, 512), nn.SiLU(), nn.Linear(512, 1))

    def forward(self, x, text, step):
        h = self.conv(x)
        return self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3)), text, step], 1)).squeeze(1)


class Probe(nn.Module):
    def __init__(self, D, K):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(D + K), nn.Linear(D + K, 512), nn.SiLU(), nn.Dropout(0.1), nn.Linear(512, 1))

    def forward(self, x, step):
        return self.net(torch.cat([x, step], 1)).squeeze(1)


def split(a, pids):
    up = np.unique(pids)
    rng = np.random.default_rng(0)
    val = set(rng.choice(up, size=int(round(len(up) * a.val_frac)), replace=False).tolist())
    return np.array([p in val for p in pids])


def stage_train(a, device):
    f = os.path.join(a.out, "pred.npz")
    if os.path.exists(f):
        return
    _, pids, _ = select(a)
    D = np.load(os.path.join(a.out, "feats.npz"))
    y = torch.from_numpy(np.load(os.path.join(a.out, "ocr.npy"))).clamp(0, 1)
    val = split(a, pids)
    tr = np.where(~val)[0]
    N, K = D["feat"].shape[:2]
    feat = torch.from_numpy(D["feat"]).float(); x0 = torch.from_numpy(D["x0"]).float(); text = torch.from_numpy(D["text"]).float()
    mu, sd = feat[tr].mean((0, 1)), feat[tr].std((0, 1)) + 1e-4
    eye = torch.eye(K)
    out = {}
    for kind in ("probe", "cnn"):
        torch.manual_seed(0)
        m = (Probe(feat.shape[-1], K) if kind == "probe" else CNN(K)).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3 if kind == "probe" else 3e-4, weight_decay=1e-2)
        pairs = np.array([(n, k) for n in tr for k in range(K)])
        for ep in range(a.epochs):
            m.train(); perm = np.random.default_rng(ep).permutation(len(pairs)); tot = 0
            for b0 in range(0, len(perm), 512):
                nb, kb = pairs[perm[b0:b0 + 512]].T
                st = eye[kb].to(device)
                if kind == "probe":
                    logit = m(((feat[nb, kb] - mu) / sd).to(device), st)
                else:
                    logit = m(x0[nb, kb].to(device), text[nb].to(device), st)
                loss = F.binary_cross_entropy_with_logits(logit, y[nb].to(device))
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(nb)
            print(f"[train {kind}] epoch {ep} loss {tot / len(pairs):.4f}", flush=True)
        m.eval(); pr = np.zeros((N, K), np.float32)
        with torch.no_grad():
            for k in range(K):
                for b0 in range(0, N, 1024):
                    nb = np.arange(b0, min(N, b0 + 1024)); st = eye[[k] * len(nb)].to(device)
                    if kind == "probe":
                        pr[nb, k] = m(((feat[nb, k] - mu) / sd).to(device), st).cpu().numpy()
                    else:
                        pr[nb, k] = m(x0[nb, k].to(device), text[nb].to(device), st).cpu().numpy()
        out[kind] = pr
    np.savez(f, val=val, **out)


def spearman(a, b):
    from scipy.stats import spearmanr   # average ranks for ties (many OCR scores are 0)
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return spearmanr(a, b).correlation


def auroc(s, lab):
    pos, neg = s[lab], s[~lab]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return ((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def stage_report(a):
    _, pids, samp = select(a)
    y = np.load(os.path.join(a.out, "ocr.npy"))
    D = np.load(os.path.join(a.out, "feats.npz")); P = np.load(os.path.join(a.out, "pred.npz"))
    val = P["val"]
    judges = {"NoisyCLIP": D["nc"], "probe (UNet feats)": P["probe"], "CNN (x0_hat)": P["cnn"]}
    lines = [f"Held-out prompts: {len(np.unique(pids[val]))}, trajectories {val.sum()}; final OCR mean {y[val].mean():.3f}, "
             f">=0.5 {(y[val] >= 0.5).mean():.1%}",
             "rho = within-prompt Spearman with final OCR (mean over prompts); top1 = pick is the OCR-best seed (ties hit);"
             " auroc = good (OCR>=0.5) vs bad, pooled", ""]
    rng = np.random.default_rng(0)
    for sname, sm in [("all", np.ones_like(samp, bool)), ("eta1 every step", samp == 0), ("SDE only at steps 2-3", samp == 1)]:
        lines.append(f"=== sampler: {sname}")
        ch = []
        for p in np.unique(pids[val]):
            g = np.where(val & sm & (pids == p))[0]
            if len(g) >= 2:
                ch.append((y[g] == y[g].max()).mean())
        lines.append(f"  chance top1 {np.mean(ch):.1%}")
        for jn, S in judges.items():
            for k in range(S.shape[1]):
                rhos, hits = [], []
                for p in np.unique(pids[val]):
                    g = np.where(val & sm & (pids == p))[0]
                    if len(g) < 2:
                        continue
                    r = spearman(S[g, k], y[g])
                    if not np.isnan(r):
                        rhos.append(r)
                    hits.append(float(y[g][S[g, k].argmax()] == y[g].max()))
                rhos = np.array(rhos)
                bs = [rng.choice(rhos, len(rhos)).mean() for _ in range(1000)]
                m = val & sm
                lines.append(f"  {jn:20s} step {k}: rho {rhos.mean():+.2f} [{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}]"
                             f"  top1 {np.mean(hits):.1%}  auroc {auroc(S[m, k], y[m] >= 0.5):.2f}")
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(a.out, "report.txt"), "w").write(txt + "\n")


def main():
    a = args_()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=2)
    # "gpu" = decode + features (GPU job); "cpu" = labels + train + report (CPU-only job)
    if a.stage in ("decode", "gpu", "all"):
        stage_decode(a, device)
    if a.stage in ("features", "gpu", "all"):
        stage_features(a, device)
    if a.stage in ("labels", "cpu", "all"):
        stage_labels(a, device)
    if a.stage in ("train", "cpu", "all"):
        stage_train(a, device)
    if a.stage in ("report", "cpu", "all"):
        stage_report(a)


if __name__ == "__main__":
    main()
