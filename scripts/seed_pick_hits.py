"""Does NoisyCLIP pick the best seed early? (supervisor, 2026-12-03: no oracle, just check NoisyCLIP's own pick)

Data: logs/seed_select/base/{align,ocr}.npz from seed_select.py (base SD1.5, 10 sampling steps, eta 0, 128 prompts x
10 seeds per set). For every denoising step k = 0..9 NoisyCLIP picks the seed with its highest score at step k.
We then ask where that seed ends up:
  ref = NoisyCLIP at the last step (k = 9, its own verdict on the finished image) and the final-image eval metrics.
Reported per step: hit = picked seed is the best of the 10 (ties at the top count as a hit), top-3 rate, mean rank of
the pick (1 = best, 10 = worst) and the chance level for each (random pick). 95% CIs: bootstrap over prompts.
Usage: python scripts/seed_pick_hits.py [--run logs/seed_select/base]
"""
import argparse
import os

import numpy as np

RNG = np.random.default_rng(0)


def stats(score_k, ref):
    """score_k, ref: (P, S). Per-prompt hit / top3 / rank of argmax(score_k) under ref, and the chance values."""
    P, S = ref.shape
    pick = score_k.argmax(1)
    v = ref[np.arange(P), pick]
    better = (ref > v[:, None]).sum(1)                    # seeds strictly better than the pick
    hit = (better == 0).astype(float)
    top3 = (better < 3).astype(float)
    rank = 1 + better
    # chance: a random seed's expected hit / top3 / rank under the same tie handling
    better_all = (ref[:, None, :] > ref[:, :, None]).sum(2)  # (P, S): for each seed, how many are strictly better
    return hit, top3, rank, (better_all == 0).mean(1), (better_all < 3).mean(1), (1 + better_all).mean(1)


def ci(x, n=2000):
    m = np.array([x[RNG.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="logs/seed_select/base")
    args = ap.parse_args()
    lines = []
    out = lambda s="": (print(s), lines.append(s))
    for name in ["align", "ocr"]:
        d = np.load(os.path.join(args.run, f"{name}.npz"))
        nc = d["nc"]  # (P, S, T)
        refs = {"NoisyCLIP last step": nc[:, :, -1], "PickScore": d["pick"], "VQAScore": d["vqa"],
                "CLIP-L final": d["clip"]}
        if name == "ocr":
            refs["OCR"] = d["ocr"]
        for rname, ref in refs.items():
            ok = ~np.isnan(ref).any(1)
            out(f"=== {name} set ({ok.sum()} prompts x {ref.shape[1]} seeds): NoisyCLIP picks at step k, ref = {rname}")
            ch = None
            for k in range(nc.shape[2] - (1 if rname == "NoisyCLIP last step" else 0)):
                h, t3, r, ch_h, ch_t3, ch_r = stats(nc[ok, :, k], ref[ok])
                ch = (ch_h.mean(), ch_t3.mean(), ch_r.mean())
                hm, hl, hh = ci(h); tm, tl, th = ci(t3); rm, rl, rh = ci(r.astype(float))
                out(f"  step {k}: best {hm:5.1%} [{hl:4.0%},{hh:4.0%}]  top-3 {tm:5.1%} [{tl:4.0%},{th:4.0%}]  "
                    f"mean rank {rm:4.2f} [{rl:.2f},{rh:.2f}]")
            out(f"  chance: best {ch[0]:5.1%}  top-3 {ch[1]:5.1%}  mean rank {ch[2]:4.2f}")
            out()
    with open(os.path.join(args.run, "pick_hits.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
