"""Evaluation ideas borrowed from tese_final.pdf (2026-12-04), no GPU needed.

(1) Equal-compute baseline ("does training beat just sampling more?", the analogue of the thesis' identity baseline):
    base SD1.5 generates N seeds (10 sampling steps each) and NoisyCLIP picks one (its score on the last latent, no
    decode) vs our trained model with ONE sample. Data: logs/seed_select/base (128 + 128 held-out prompts x 10 seeds,
    same sampler and prompts as the confirmation evals) and the confirmation files of our model (seed 2024, 8 images
    per prompt -> per-prompt mean = expected value of one sample). Best-of-N for N < 10 = mean over random N-subsets.
    Also reported: the oracle best-of-N (pick by the metric itself, an unreachable ceiling for selection).
    Optional --ours-seed-select: the same selection on our model (ours + best-of-N).
(5) Stratified results (the thesis splits stable / progressive and by horizon): our model minus base, per image
    paired (same seeds), split by word length, number of words and base difficulty (text prompts) and by GenAI-Bench
    skill tag (alignment prompts). 95% bootstrap CIs over prompts.
Usage: python scripts/thesis_audit.py [--out logs/thesis_audit]
"""
import argparse
import os

import numpy as np

RNG = np.random.default_rng(0)
CONF, JUDGE = "logs/phase3_confirm", "logs/phase3_judge"


def boot(x, n=4000):
    x = np.asarray(x, float)
    m = x[RNG.integers(0, len(x), (n, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return x.mean(), lo, hi


def fmt(m, lo, hi, d=3):
    s = "*" if lo > 0 or hi < 0 else " "
    return f"{m:+.{d}f} [{lo:+.{d}f},{hi:+.{d}f}]{s}"


def per_prompt(run, name, metric, judge=False):
    d = np.load(os.path.join(JUDGE if judge else CONF, run, f"{name}.npz"), allow_pickle=True)
    pid, v = d["prompt_ids"], d[metric].astype(float)
    u = np.unique(pid)
    return {int(p): float(np.nanmean(v[pid == p])) for p in u}, d


def best_of_n(sel, met, N, draws=300):
    """sel, met: (P, S). Expected metric of the seed with the highest sel among N random seeds."""
    P, S = met.shape
    if N >= S:
        return met[np.arange(P), sel.argmax(1)]
    out = np.zeros(P)
    for _ in range(draws):
        idx = np.stack([RNG.permutation(S)[:N] for _ in range(P)])
        s = np.take_along_axis(sel, idx, 1)
        m = np.take_along_axis(met, idx, 1)
        out += m[np.arange(P), s.argmax(1)]
    return out / draws


def equal_compute(out, ours_runs, ours_ss):
    L = out
    L("=" * 100)
    L("(1) EQUAL-COMPUTE BASELINE: base + N seeds + NoisyCLIP pick  vs  ours, one sample (all at 10 sampling steps)")
    L("    cost in sampling steps per final image: base best-of-N = 10*N (+ N NoisyCLIP scores, ~0.1 step each); ours = 10")
    L("=" * 100)
    metrics = {"align": [("pick", "PickScore", False), ("vqa", "VQAScore", True)],
               "ocr": [("ocr", "OCR", False), ("pick", "PickScore", False), ("vqa", "VQAScore", True)]}
    for name, mets in metrics.items():
        ss = np.load(f"logs/seed_select/base/{name}.npz")
        pids = [int(p) for p in ss["prompt_ids"]]
        sel = ss["nc"][:, :, -1]
        ss_o = np.load(os.path.join(ours_ss, f"{name}.npz")) if ours_ss else None
        for key, lab, judge in mets:
            met = ss[key].astype(float)
            ok = ~np.isnan(met).any(1)
            L(f"\n[{name} prompts, {lab}]  ({ok.sum()} prompts)")
            rows = {}
            for N in (1, 2, 4, 10):
                rows[f"base, NoisyCLIP best of {N}"] = best_of_n(sel[ok], met[ok], N)
            rows["base, oracle best of 10 (ceiling)"] = met[ok].max(1)
            for r, rl in ours_runs:
                pp, _ = per_prompt(r, name, key, judge)
                rows[f"{rl}, 1 sample"] = np.array([pp[p] for p, k in zip(pids, ok) if k])
            if ss_o is not None:
                mo = ss_o[key].astype(float)[ok]
                rows[f"{ours_runs[0][1]}, NoisyCLIP best of 10"] = best_of_n(ss_o["nc"][ok][:, :, -1], mo, 10)
            ref = rows["base, NoisyCLIP best of 10"]
            for k, v in rows.items():
                extra = "" if k == "base, NoisyCLIP best of 10" else "   minus base best-of-10: " + fmt(*boot(v - ref))
                L(f"  {k:42s} {v.mean():.4f}{extra}")


def strata(out, ours_runs, base="base_10steps"):
    L = out
    L("\n" + "=" * 100)
    L(f"(5) STRATIFIED: ours minus {base}, paired per image (same seeds), CI over prompts")
    L("=" * 100)
    for run, lab in ours_runs:
        # text prompts
        b = np.load(f"{CONF}/{base}/ocr.npz", allow_pickle=True)
        o = np.load(f"{CONF}/{run}/ocr.npz", allow_pickle=True)
        assert (b["prompt_ids"] == o["prompt_ids"]).all() and (b["replica"] == o["replica"]).all()
        prompts = [l.strip() for l in open("dataset/ocr_simple/test.txt") if l.strip()]
        pid = b["prompt_ids"]
        u = np.unique(pid)
        word = {p: prompts[p].split('"')[1] for p in u}
        d_ocr = {p: (o["ocr"][pid == p] - b["ocr"][pid == p]).mean() for p in u}
        b_ocr = {p: b["ocr"][pid == p].mean() for p in u}
        b_ex = {p: (b["ocr"][pid == p] >= 1).any() for p in u}
        o_ex = {p: (o["ocr"][pid == p] >= 1).mean() - (b["ocr"][pid == p] >= 1).mean() for p in u}
        L(f"\n[{lab}] text prompts: OCR difference (exact-match difference in pp)")
        groups = {
            "word length <= 4 chars": [p for p in u if len(word[p].replace(" ", "")) <= 4],
            "word length 5-7 chars": [p for p in u if 5 <= len(word[p].replace(" ", "")) <= 7],
            "word length >= 8 chars": [p for p in u if len(word[p].replace(" ", "")) >= 8],
            "one word": [p for p in u if len(word[p].split()) == 1],
            "two or more words": [p for p in u if len(word[p].split()) >= 2],
            "base never exact (8 imgs)": [p for p in u if not b_ex[p]],
            "base exact at least once": [p for p in u if b_ex[p]],
            "base OCR < 0.05 (hard)": [p for p in u if b_ocr[p] < 0.05],
            "base OCR >= 0.05": [p for p in u if b_ocr[p] >= 0.05],
        }
        for g, ps in groups.items():
            if len(ps) < 5:
                L(f"  {g:28s} n={len(ps):3d}  (too few)")
                continue
            m = np.mean([b_ocr[p] for p in ps])
            L(f"  {g:28s} n={len(ps):3d}  base {m:.3f}  OCR {fmt(*boot([d_ocr[p] for p in ps]))}  "
              f"exact {fmt(*boot([100 * o_ex[p] for p in ps]), d=1)}pp")
        # alignment prompts by skill
        L(f"[{lab}] alignment prompts by GenAI-Bench skill: PickScore / VQAScore difference")
        bp = np.load(f"{CONF}/{base}/align.npz", allow_pickle=True)
        op = np.load(f"{CONF}/{run}/align.npz", allow_pickle=True)
        bv = np.load(f"{JUDGE}/{base}/align.npz", allow_pickle=True)
        ov = np.load(f"{JUDGE}/{run}/align.npz", allow_pickle=True)
        pid = bp["prompt_ids"]
        u = np.unique(pid)
        tags = {p: set(str(bp["tags"][pid == p][0]).split(";")) for p in u}
        allt = sorted({t for s in tags.values() for t in s if t})
        dp = {p: (op["pick"][pid == p] - bp["pick"][pid == p]).mean() for p in u}
        dv = {p: (ov["vqa"][pid == p] - bv["vqa"][pid == p]).mean() for p in u}
        for t in allt:
            ps = [p for p in u if t in tags[p]]
            if len(ps) < 8:
                continue
            L(f"  {t:28s} n={len(ps):3d}  PickScore {fmt(*boot([dp[p] for p in ps]), d=4)}  "
              f"VQAScore {fmt(*boot([dv[p] for p in ps]))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/thesis_audit")
    ap.add_argument("--ours-seed-select", default=None, help="seed_select run of our model (optional)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = []
    out = lambda s="": (print(s), lines.append(s))
    ours = [("mixed_wsched_cont_checkpoint-500", "ours 1000 ep (two-phase)"),
            ("mixed_win01_cont_checkpoint-700", "ours 1000 ep (steps 0-1)")]
    ss = args.ours_seed_select if args.ours_seed_select and os.path.exists(args.ours_seed_select + "/align.npz") else None
    equal_compute(out, ours, ss)
    strata(out, ours)
    strata(out, ours[:1], base="base_50steps")
    open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
