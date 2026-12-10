"""NoisyOCR v2 (2026-12-08, Google meeting follow-up): a learned text judge on the noisy state that keeps letter detail.

Why v1 failed (logs/noisyocr/v1/report.txt): its predictors saw average/max-pooled UNet features or a 32x32 x0_hat, so
they lost the letter shapes; within-prompt Spearman with the final OCR stayed at ~0.1-0.2 even after denoising step 8.

v2 changes the predictor, not the data (same OCR-prompt trajectories and PaddleOCR labels as v1, same held-out prompts):
  * input: the full-resolution x0_hat latent after denoising step k (4 x 64 x 64), no pooling until the end;
  * it learns to READ: a column-sequence head trained with CTC on the target word (only on trajectories whose final
    image PaddleOCR reads well, OCR >= 0.8), and the score = BCE head on [pooled features, CTC likelihood of the
    target word, step]. Target = the final OCR score (soft BCE), all steps 0-8 jointly.
  * also measured, no training: PaddleOCR on TAESD(x0_hat_k) (= the reward of the process-OCR run
    mixed_b512_win01_tocr), on the held-out trajectories at steps 2-8.

Stages (cached in --out):
  gpu    x0_hat latents for every trajectory and step 0-8 (CFG UNet pass, as v1) -> x0lat.npy (fp16 memmap, ~10 GB);
         TAESD previews of the held-out trajectories at steps 2-8 -> prev.npy (uint8 512 px); train the v2 model ->
         pred_v2.npz
  cpu    PaddleOCR on prev.npy (resumable chunks) -> prev_ocr.npy; report -> report.txt
Usage: python scripts/noisyocr_v2.py --stage gpu|cpu|all [--max-traj 256 --out logs/noisyocr/v2_smoke]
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
import noisyocr_feasibility as v1  # noqa: E402

K = 9                       # x0_hat after denoising steps 0..8 (the final image is step 9)
PREV_STEPS = list(range(2, 9))
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789"
NCLS = len(CHARS) + 2       # 0 = CTC blank, last = any other character


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=["gpu", "cpu", "all"])
    p.add_argument("--traj", default=os.path.join(ROOT, "logs/stitchvm/traj"))
    p.add_argument("--v1", default=os.path.join(ROOT, "logs/noisyocr/v1"))
    p.add_argument("--out", default=os.path.join(ROOT, "logs/noisyocr/v2"))
    p.add_argument("--ocr-workers", type=int, default=40)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--max-traj", type=int, default=0, help="smoke test")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--ctc-weight", type=float, default=0.5)
    return p.parse_args()


def target_word(prompt):
    w = prompt.split('"')[1] if prompt.count('"') >= 2 else ""
    return w.replace(" ", "").lower()


def encode_word(w):
    return [CHARS.index(c) + 1 if c in CHARS else NCLS - 1 for c in w][:24] or [NCLS - 1]


# ---------------------------------------------------------------- GPU: latents + previews
@torch.no_grad()
def stage_latents(a, device, idx, pids, val):
    f = os.path.join(a.out, "x0lat.npy")
    if os.path.exists(f + ".done"):
        return
    prompts = v1.prompts_for(pids)
    zt_all = np.load(os.path.join(a.traj, "zt.npy"), mmap_mode="r")
    pipe = v1.load_pipe(device)
    unet, sched = pipe.unet, pipe.scheduler
    ac = sched.alphas_cumprod.to(device)
    null = v1.encode(pipe, [""], device)
    from diffusers import AutoencoderTiny
    taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float16).to(device).eval()
    N = len(idx)
    out = np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(N, K, 4, 64, 64))
    vpos = -np.ones(N, np.int64)
    vpos[val] = np.arange(val.sum())
    prev = np.lib.format.open_memmap(os.path.join(a.out, "prev.npy"), mode="w+", dtype=np.uint8,
                                     shape=(int(val.sum()), len(PREV_STEPS), 512, 512, 3))
    t0 = time.time()
    for b0 in range(0, N, a.batch):
        ii = idx[b0:b0 + a.batch]; B = len(ii)
        cond = v1.encode(pipe, prompts[b0:b0 + B], device)
        ehs = torch.cat([null.expand(B, -1, -1), cond])
        Z = torch.from_numpy(np.asarray(zt_all[ii][:, :K])).to(device)
        vb = vpos[b0:b0 + B]
        for k in range(K):
            t = sched.timesteps[k]
            z = Z[:, k].half()
            eu, ec = unet(torch.cat([z, z]), t, encoder_hidden_states=ehs, return_dict=False)[0].chunk(2)
            e = eu + 7.5 * (ec - eu)
            x0 = (z.float() - (1 - ac[t]).sqrt() * e.float()) / ac[t].sqrt()
            out[b0:b0 + B, k] = x0.half().cpu().numpy()
            if k in PREV_STEPS and (vb >= 0).any():
                sel = np.where(vb >= 0)[0]
                im = taesd.decode(x0[sel].half(), return_dict=False)[0]
                im = ((im.float() + 1) / 2).clamp(0, 1)
                prev[vb[sel], PREV_STEPS.index(k)] = (im * 255).round().byte().cpu().numpy().transpose(0, 2, 3, 1)
        if (b0 // a.batch) % 20 == 0:
            print(f"[latents] {b0 + B}/{N} {time.time() - t0:.0f}s", flush=True)
    out.flush(); prev.flush(); del out, prev
    open(f + ".done", "w").write("ok\n")


# ---------------------------------------------------------------- model
class Res(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1); self.n1 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1); self.n2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1, stride) if (cin != cout or stride != 1) else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        return F.silu(self.n2(self.c2(h)) + self.skip(x))


class NoisyOCR(nn.Module):
    """x0_hat latent (4x64x64) + step -> (a) per-column character logits (CTC), (b) final-OCR logit for a target word."""

    def __init__(self, width=192):
        super().__init__()
        w = width
        self.step = nn.Embedding(K, 4 * 64)                        # step as 4 extra input channels (per row)
        self.net = nn.Sequential(nn.Conv2d(8, w // 2, 3, 1, 1), nn.SiLU(),
                                 Res(w // 2, w // 2, 1), Res(w // 2, w, (2, 1)),   # 32 x 64
                                 Res(w, w, 1), Res(w, w, (2, 1)),                  # 16 x 64
                                 Res(w, w, 1), Res(w, w, (2, 2)))                  # 8 x 32
        self.hq = nn.Conv2d(w, 1, 1)                               # attention over height, per column
        self.seq = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
        self.cls = nn.Linear(w, NCLS)
        self.head = nn.Sequential(nn.Linear(2 * w + 2 + K, 256), nn.SiLU(), nn.Linear(256, 1))

    def features(self, x, k):
        B = x.shape[0]
        s = self.step(k).view(B, 4, 1, 64).expand(B, 4, 64, 64)
        h = self.net(torch.cat([x, s], 1))                          # B,w,8,32
        att = self.hq(h).softmax(2)
        col = (h * att).sum(2).transpose(1, 2)                      # B,32,w
        seq, _ = self.seq(col)
        return h, seq

    def forward(self, x, k, tgt, tlen):
        h, seq = self.features(x, k)
        logp = self.cls(seq).log_softmax(-1)                        # B,T,C
        T = logp.shape[1]
        nll = F.ctc_loss(logp.transpose(0, 1).float(), tgt, torch.full_like(tlen, T), tlen,
                         reduction="none", zero_infinity=True)
        read = -nll / tlen.float()                                  # per-char log-likelihood of the target word
        feat = torch.cat([h.mean((2, 3)), h.amax((2, 3)), read[:, None].detach(), (read[:, None] > -1).float(),
                          F.one_hot(k, K).float()], 1)
        return self.head(feat).squeeze(1), nll


def batch_targets(words, device):
    enc = [encode_word(w) for w in words]
    tlen = torch.tensor([len(e) for e in enc], device=device)
    tgt = torch.tensor([c for e in enc for c in e], device=device)
    return tgt, tlen


def stage_train(a, device, idx, pids, val):
    f = os.path.join(a.out, "pred_v2.npz")
    if os.path.exists(f):
        return
    y = torch.from_numpy(np.load(os.path.join(a.v1, "ocr.npy"))[:len(idx)]).clamp(0, 1).float()
    words = [target_word(p) for p in v1.prompts_for(pids)]
    t0 = time.time()
    X = torch.from_numpy(np.load(os.path.join(a.out, "x0lat.npy"))).to(device)        # N,K,4,64,64 fp16 on GPU
    print(f"[train] latents loaded {tuple(X.shape)} in {time.time() - t0:.0f}s", flush=True)
    N = len(idx)
    tr = np.where(~val)[0]
    torch.manual_seed(0)
    m = NoisyOCR().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
    pairs = np.array([(n, k) for n in tr for k in range(K)])
    steps_total = a.epochs * ((len(pairs) + 255) // 256)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps_total, pct_start=0.05)
    yd = y.to(device)
    for ep in range(a.epochs):
        m.train(); perm = np.random.default_rng(ep).permutation(len(pairs)); tb = tc = 0.0
        for b0 in range(0, len(perm), 256):
            nb, kb = pairs[perm[b0:b0 + 256]].T
            x = X[torch.from_numpy(nb).to(device), torch.from_numpy(kb).to(device)].float()
            tgt, tlen = batch_targets([words[n] for n in nb], device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit, nll = m(x, torch.from_numpy(kb).to(device), tgt, tlen)
            yy = yd[torch.from_numpy(nb).to(device)]
            lb = F.binary_cross_entropy_with_logits(logit.float(), yy)
            good = (yy >= 0.8).float()                             # learn to read only words that are really there
            lc = (nll * good).sum() / good.sum().clamp(min=1) / 10.0
            loss = lb + a.ctc_weight * lc
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            tb += lb.item() * len(nb); tc += lc.item() * len(nb)
        print(f"[train] epoch {ep} bce {tb / len(pairs):.4f} ctc {tc / len(pairs):.3f} {time.time() - t0:.0f}s", flush=True)
    m.eval(); pr = np.zeros((N, K), np.float32); rd = np.zeros((N, K), np.float32)
    with torch.no_grad():
        for k in range(K):
            for b0 in range(0, N, 512):
                nb = np.arange(b0, min(N, b0 + 512))
                tgt, tlen = batch_targets([words[n] for n in nb], device)
                kk = torch.full((len(nb),), k, device=device, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit, nll = m(X[torch.from_numpy(nb).to(device), k].float(), kk, tgt, tlen)
                pr[nb, k] = logit.float().cpu().numpy(); rd[nb, k] = (-nll / tlen.float()).cpu().numpy()
    torch.save(m.state_dict(), os.path.join(a.out, "noisyocr_v2.pt"))
    np.savez(f, val=val, v2=pr, v2_read=rd)


# ---------------------------------------------------------------- CPU: OCR on TAESD previews + report
def stage_prev_ocr(a, idx, pids, val):
    f = os.path.join(a.out, "prev_ocr.npy")
    if os.path.exists(f):
        return
    from flow_grpo.ocr_pool import ParallelOcr
    prompts = np.array(v1.prompts_for(pids))[val]
    prev = np.load(os.path.join(a.out, "prev.npy"), mmap_mode="r")
    Nv, S = prev.shape[:2]
    part, done_f = os.path.join(a.out, "prev_ocr_part.npy"), os.path.join(a.out, "prev_ocr_done.npy")
    ocr = np.load(part) if os.path.exists(part) else np.zeros((Nv, S), np.float32)
    done = np.load(done_f) if os.path.exists(done_f) else np.zeros(Nv, bool)
    pool = ParallelOcr(a.ocr_workers)
    t0, C = time.time(), 128
    for b0 in range(0, Nv, C):
        if done[b0:b0 + C].all():
            continue
        ii = list(range(b0, min(Nv, b0 + C)))
        futs = pool.submit([np.asarray(prev[i, s]) for i in ii for s in range(S)], [prompts[i] for i in ii for s in range(S)])
        ocr[ii] = np.array([x.result() for x in futs], np.float32).reshape(len(ii), S)
        done[ii] = True
        np.save(part, ocr); np.save(done_f, done)
        print(f"[prev-ocr] {done.sum()}/{Nv} {time.time() - t0:.0f}s", flush=True)
    pool.shutdown()
    np.save(f, ocr)


def stage_report(a, idx, pids, samp, val):
    y = np.load(os.path.join(a.v1, "ocr.npy"))[:len(idx)]
    judges = {}
    if os.path.exists(os.path.join(a.v1, "feats.npz")) and not a.max_traj:
        judges["NoisyCLIP (v1)"] = np.load(os.path.join(a.v1, "feats.npz"))["nc"]
        P1 = np.load(os.path.join(a.v1, "pred.npz"))
        judges["v1 probe (pooled UNet)"] = P1["probe"]; judges["v1 CNN (x0_hat 32px)"] = P1["cnn"]
    P2 = np.load(os.path.join(a.out, "pred_v2.npz"))
    judges["v2 NoisyOCR"] = P2["v2"]; judges["v2 read-only (CTC)"] = P2["v2_read"]
    po = os.path.join(a.out, "prev_ocr.npy")
    if os.path.exists(po):
        full = np.full((len(idx), K), np.nan, np.float32)
        full[np.where(val)[0][:, None], np.array(PREV_STEPS)[None]] = np.load(po)
        judges["PaddleOCR on TAESD(x0_hat)"] = full
    lines = [f"Held-out prompts: {len(np.unique(pids[val]))}, trajectories {val.sum()}; final OCR mean {y[val].mean():.3f}",
             "rho = within-prompt Spearman with the final OCR (mean over prompts, 95% bootstrap CI); top1 = the judge's pick"
             " is the OCR-best seed (ties hit); gate: rho >= 0.3 by denoising step 2-4", ""]
    rng = np.random.default_rng(0)
    for sname, sm in [("all", np.ones_like(samp, bool)), ("eta1 every step", samp == 0), ("SDE only at steps 2-3", samp == 1)]:
        lines.append(f"=== sampler: {sname}")
        for jn, S in judges.items():
            for k in range(K):
                if np.isnan(S[val, k]).all():
                    continue
                rhos, hits = [], []
                for p in np.unique(pids[val]):
                    g = np.where(val & sm & (pids == p))[0]
                    if len(g) < 2:
                        continue
                    r = v1.spearman(S[g, k], y[g])
                    if not np.isnan(r):
                        rhos.append(r)
                    hits.append(float(y[g][S[g, k].argmax()] == y[g].max()))
                rhos = np.array(rhos)
                if len(rhos) == 0:
                    continue
                bs = [rng.choice(rhos, len(rhos)).mean() for _ in range(1000)]
                lines.append(f"  {jn:28s} step {k}: rho {rhos.mean():+.2f} [{np.percentile(bs, 2.5):+.2f},"
                             f"{np.percentile(bs, 97.5):+.2f}]  top1 {np.mean(hits):.1%}")
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(a.out, "report.txt"), "w").write(txt + "\n")


def main():
    a = args_()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=2)
    idx, pids, samp = v1.select(a)
    val = v1.split(a, pids)                       # same held-out prompts as v1 (seed 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.stage in ("gpu", "all"):
        stage_latents(a, device, idx, pids, val)
        stage_train(a, device, idx, pids, val)
    if a.stage in ("cpu", "all"):
        stage_prev_ocr(a, idx, pids, val)
        stage_report(a, idx, pids, samp, val)


if __name__ == "__main__":
    main()
