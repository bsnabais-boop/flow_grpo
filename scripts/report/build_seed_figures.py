"""Report figures for the seed-classifier experiment (CPU only, from logs/seed_select/base).
Writes scripts/report/meeting1124/img/seed_rho.jpg (within-prompt Spearman per denoising step, 4 judges x 6 targets)
and seed_grid_{align,text}.jpg (Phi(x0_hat) previews of the 10 seeds at denoising steps 0/1/3/5, sorted by NoisyCLIP at
step 1, with the final images and their score)."""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import seed_select_analysis as A
RUN, OUT = "logs/seed_select/base", "scripts/report/meeting1124/img"
S = A.summary(RUN)
SET = {"align": "alignment prompts", "ocr": "text prompts"}
fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharey=True)
for ax, ((name, t), rows) in zip(axes.flat, S.items()):
    for j, lab in A.JUDGES.items():
        r = [x for x in rows if x["judge"] == j]
        ax.plot([x["step"] for x in r], [x["rho"] for x in r], marker="o", ms=4, lw=2 if j == "nc" else 1.3,
                label=lab, zorder=3 if j == "nc" else 2)
    ax.axhline(0, color="grey", lw=.8); ax.set_title(f"{SET[name]} → final {A.NAMES[t]}", fontsize=10)
    ax.set_xticks(range(10)); ax.grid(alpha=.25)
for ax in axes[1]: ax.set_xlabel("denoising step (0 = first of 10 sampling steps)")
for ax in axes[:, 0]: ax.set_ylabel("within-prompt Spearman\n(10 seeds)")
axes[0, 0].legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig(f"{OUT}/seed_rho.jpg", dpi=110, pil_kwargs={"quality": 85}); plt.close()

for name, k, tgt, fn in [("align", 0, "vqa", "seed_grid_align"), ("ocr", 2, "ocr", "seed_grid_text")]:
    th = np.load(f"{RUN}/{name}_thumbs.npz"); d = A.load(RUN, name)
    prev, fin = th["previews"][k], th["finals"][k]
    steps = [0, 1, 3, 5]; order = np.argsort(-d["nc"][k, :, 1])
    fig, ax = plt.subplots(len(steps) + 1, 10, figsize=(13, 7))
    for c, s in enumerate(order):
        for r, i in enumerate(steps):
            ax[r, c].imshow(prev[s, i].transpose(1, 2, 0)); ax[r, c].set_title(f"NC {d['nc'][k, s, i]:.3f}", fontsize=7)
        ax[-1, c].imshow(fin[s].transpose(1, 2, 0)); ax[-1, c].set_title(f"{A.NAMES[tgt]} {d[tgt][k, s]:.2f}", fontsize=7)
    for a in ax.flat: a.axis("off")
    for r, i in enumerate(steps): ax[r, 0].text(-8, 32, f"step {i}\nΦ(x̂₀)", ha="right", va="center", fontsize=8)
    ax[-1, 0].text(-8, 64, "final\nimage", ha="right", va="center", fontsize=8)
    fig.suptitle(f'"{d["prompts"][k]}": 10 seeds, left to right = NoisyCLIP ranking at denoising step 1', fontsize=10)
    plt.tight_layout(); plt.savefig(f"{OUT}/{fn}.jpg", dpi=100, pil_kwargs={"quality": 82}); plt.close()
print("ok")
