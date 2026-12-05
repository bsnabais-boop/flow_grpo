"""Analysis of scripts/seed_select.py: can a judge at denoising step i pick the good seeds of a prompt?

For each set (align / ocr), judge and step i, with 10 seeds per prompt:
  rho      mean over prompts of the within-prompt Spearman between the judge score at step i and the final metric
  gain     best-of-10 selection: final metric of the seed the judge ranks first at step i, minus the mean over the 10
           seeds (= what a random seed gets); 95% bootstrap CI over prompts
  oracle   same for the seed with the best final metric (upper bound); captured = gain / oracle
  auroc    good-seed classification (good = final metric above the prompt's median), scores centred per prompt
"""
import os

import numpy as np
from scipy.stats import spearmanr, rankdata

JUDGES = {"nc": "NoisyCLIP on Φ(x̂₀)", "clipphi": "CLIP-L on Φ(x̂₀)", "svm": "StitchVM on z_t", "vae": "CLIP-L on VAE(x̂₀)"}
TARGETS = {"align": ["vqa", "pick", "clip"], "ocr": ["ocr", "vqa", "pick"]}
NAMES = {"vqa": "VQAScore", "pick": "PickScore", "clip": "CLIP-L", "ocr": "OCR"}


def load(run, name):
    return dict(np.load(os.path.join(run, f"{name}.npz"), allow_pickle=False))


def within_rho(score, target):
    out = []
    for a, b in zip(score, target):
        if np.std(a) > 1e-12 and np.std(b) > 1e-12:
            out.append(spearmanr(a, b)[0])
    return float(np.mean(out)) if out else float("nan")


def auroc(score, target):
    s = score - score.mean(1, keepdims=True)
    med = np.median(target, 1, keepdims=True)
    keep = target != med
    y = (target > med)[keep]
    s = s[keep]
    if y.all() or (~y).all():
        return float("nan")
    r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def selection(score, target, n_boot=2000, seed=0):
    chosen = target[np.arange(len(target)), score.argmax(1)]
    g = chosen - target.mean(1)
    o = target.max(1) - target.mean(1)
    rng = np.random.default_rng(seed)
    bs = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(n_boot)]
    return float(g.mean()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), float(o.mean())


def table(run, name, target, steps=None):
    d = load(run, name)
    y = d[target]
    ok = ~np.isnan(y).any(1)
    y = y[ok]
    T = d["nc"].shape[2]
    steps = range(T) if steps is None else steps
    rows = []
    for j in JUDGES:
        for i in steps:
            s = d[j][ok, :, i]
            g, ci, o = selection(s, y)
            rows.append({"judge": j, "step": i, "rho": within_rho(s, y), "auroc": auroc(s, y), "gain": g,
                         "ci": ci, "oracle": o, "captured": g / o if o > 0 else float("nan")})
    return rows


def summary(run, steps=None):
    out = {}
    for name, targets in TARGETS.items():
        if not os.path.exists(os.path.join(run, f"{name}.npz")):
            continue
        for t in targets:
            if t not in load(run, name):
                continue
            out[(name, t)] = table(run, name, t, steps)
    return out


if __name__ == "__main__":
    import sys
    run = sys.argv[1]
    for (name, t), rows in summary(run).items():
        print(f"=== {name} set, target {NAMES[t]}  (rho = within-prompt Spearman; gain = best-of-10 pick - random)")
        for r in rows:
            print(f"  {r['judge']:8s} step {r['step']}: rho {r['rho']:+.2f}  auroc {r['auroc']:.2f}  gain {r['gain']:+.4f} "
                  f"[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}]  oracle {r['oracle']:+.4f}  captured {r['captured']:.0%}")
