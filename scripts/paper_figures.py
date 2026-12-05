"""Figures for paper/ (2026-11-16). Reads result files, writes PDFs to paper/figures/.
  overview.pdf      method schematic (10-step trajectory, trained steps 0-1, process judge, OCR on final image)
  nc_steps.pdf      Spearman of each judge with the final CLIP score along the trajectory
  steps.pdf         OCR and VQAScore vs number of sampling steps, base vs ours (1,000 epochs)
  qual_text.jpg / qual_align.jpg   image grids, same seed per column
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper/figures")
L = lambda *p: os.path.join(ROOT, "logs", *p)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
GRAY, INK, MUTED = "#8a8a85", "#1f1f1e", "#6b6b66"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "lines.linewidth": 1.6, "pdf.fonttype": 42,
                     "legend.frameon": False})


# ---------------------------------------------------------------- overview
def overview():
    fig, ax = plt.subplots(figsize=(5.5, 1.9))
    ax.set_xlim(0, 11.2); ax.set_ylim(0, 3.4); ax.axis("off"); ax.grid(False)
    xs = np.linspace(0.5, 9.5, 11)
    ax.add_patch(FancyBboxPatch((xs[0] - 0.25, 1.55), xs[2] - xs[0] + 0.5, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#cde2fb", ec=BLUE, lw=0.8))
    ax.text((xs[0] + xs[2]) / 2, 2.62, "stochastic, trained", ha="center", color=BLUE, fontsize=7)
    ax.plot([xs[0], xs[4]], [3.0, 3.0], color=MUTED, lw=0.8)
    ax.text(xs[0], 3.1, "latent spark: layout and text region form", ha="left", color=MUTED, fontsize=6.5)
    for i, x in enumerate(xs):
        ax.add_patch(plt.Circle((x, 2.0), 0.2, fc="white", ec=INK, lw=0.8, zorder=3))
        ax.text(x, 2.0, "$z_T$" if i == 0 else ("$x_0$" if i == 10 else str(i)), ha="center", va="center",
                fontsize=6.5, zorder=4)
        if i < 10:
            stoch = i < 2
            ax.annotate("", (xs[i + 1] - 0.21, 2.0), (x + 0.21, 2.0),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE if stoch else MUTED, lw=1.4 if stoch else 0.8,
                                        ls="-" if stoch else (0, (2, 1.5))))
    ax.text(xs[0] - 0.35, 2.0, "", ha="right")
    # noise judge
    for k in (4, 6, 8, 10):
        ax.annotate("", (xs[k], 1.05), (xs[k], 1.78), arrowprops=dict(arrowstyle="-|>", color=AQUA, lw=0.8))
    ax.add_patch(FancyBboxPatch((xs[4] - 0.5, 0.35), xs[10] - xs[4] + 0.8, 0.68, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#d4f2e6", ec=AQUA, lw=0.8))
    ax.text((xs[4] + xs[10]) / 2, 0.69, r"process judge: NoisyCLIP$(\Phi(\hat x_0))$, 0.10 UNet evals", ha="center",
            va="center", fontsize=6.5, color=INK)
    # final reward
    ax.add_patch(FancyBboxPatch((10.05, 1.55), 1.1, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#fde3d6",
                                ec=ORANGE, lw=0.8))
    ax.text(10.6, 2.0, "VAE: OCR\n+ NoisyCLIP", ha="center", va="center", fontsize=6)
    ax.annotate("", (10.03, 2.0), (xs[10] + 0.21, 2.0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
    ax.annotate("", (10.6, 1.05), (10.6, 1.53), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.8))
    ax.text(10.6, 0.69, "reward:\nalign + OCR", ha="center", va="center", fontsize=6.5)
    ax.text(10.6, 0.12, "group-normalised", ha="center", va="center", fontsize=6, color=MUTED)
    fig.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT, "overview.pdf"))


# ---------------------------------------------------------------- NoisyCLIP per step
def nc_steps():
    ps = json.load(open(L("phase1_noisyclip/eval10_noisyclip/summary.json")))["per_step"]
    steps = [r["step"] for r in ps]
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.9), sharey=True)
    series = [("nc_zt", r"NoisyCLIP ($z_t$, SDXL map)", GRAY, "--"), ("nc_x0phi", r"NoisyCLIP ($\Phi(\hat x_0)$)", BLUE, "-"),
              ("proj_x0", r"CLIP ($\Phi(\hat x_0)$)", AQUA, "-"), ("taesd", "TAESD + CLIP", ORANGE, "-")]
    for ax, key, title in [(axs[0], "spearman", "all images"), (axs[1], "grp_spearman", "within prompt")]:
        for m, lab, c, ls in series:
            ax.plot(steps, [r[f"{m}_{key}"] for r in ps], color=c, ls=ls, marker="o", ms=2.5, label=lab)
        dec = [(r["step"], r[f"dec_{key}"]) for r in ps if not np.isnan(r[f"dec_{key}"])]
        ax.plot(*zip(*dec), ls="none", marker="D", ms=4, color=INK, label="VAE + CLIP")
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(title, fontsize=8, color=INK); ax.set_xlabel("denoising step (of 10)"); ax.set_xticks(range(1, 11))
    axs[0].set_ylabel("Spearman with final CLIP")
    axs[1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT, "nc_steps.pdf"))


# ---------------------------------------------------------------- quality vs sampling steps (base vs ours 1,000 ep)
def steps_curve():
    C, J = L("phase3_confirm"), L("phase3_judge")
    def run(kind, n):
        if kind == "base":
            return f"base_{n}steps" if n in (10, 20, 50) else f"base_s{n}"
        return "mixed_wsched_cont_checkpoint-500" if n == 10 else f"cont1000_s{n}"
    def val(r, f, key, d):
        return np.load(os.path.join(d, r, f + ".npz"))[key].astype(float).mean()
    nb, no = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 50], [1, 2, 3, 4, 5, 6, 8, 10, 15]
    panels = [("ocr", "ocr", C, "OCR (text prompts)"), ("align", "vqa", J, "VQAScore (alignment prompts)")]
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.9))
    for ax, (f, key, d, title) in zip(axs, panels):
        yb = [val(run("base", n), f, key, d) for n in nb]
        yo = [val(run("ours", n), f, key, d) for n in no]
        ax.plot(nb, yb, color=GRAY, marker="o", ms=2.5, label="base SD1.5")
        ax.plot(no, yo, color=BLUE, marker="o", ms=2.5, label="ours")
        ax.axhline(yb[-1], color=GRAY, ls="--", lw=0.8)
        ax.text(1.05, yb[-1], "base, 50 steps", va="bottom", fontsize=6, color=MUTED)
        ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 6, 10, 20, 50]); ax.set_xticklabels(["1", "2", "4", "6", "10", "20", "50"])
        ax.minorticks_off(); ax.set_xlabel("sampling steps at inference"); ax.set_title(title, fontsize=8, color=INK)
    axs[0].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT, "steps.pdf"))


# ---------------------------------------------------------------- qualitative grid (same seeds per column)
def qualitative():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts", "report")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import build_meeting1124_imgs as B
    B.OUT = OUT
    prompts = B.column_prompts()
    rows = [("Base, 10 steps", "base_10steps"), ("Base, 50 steps", "base_50steps"),
            ("Ours, 4 steps", "cont1000_s4"), ("Ours, 10 steps", "mixed_wsched_cont_checkpoint-500")]
    B.build("qual_text", "ocr", rows, prompts)
    B.build("qual_align", "align", rows, prompts)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    overview(); nc_steps(); steps_curve(); qualitative()
    for f in ["overview", "nc_steps", "steps"]:
        print(os.path.join(OUT, f + ".pdf"))
