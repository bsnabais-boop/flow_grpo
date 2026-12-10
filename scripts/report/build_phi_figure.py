"""Figures for the report section "Φ in practice" (CPU only, from saved trajectories).

Reads logs/phase1_data/sd15_10steps_eta1/shard_0.npz (x0_hat latents at every denoising step of 10-step rollouts) and
writes to scripts/report/meeting1124/img/:
  phi_steps.jpg     for 2 prompts: Φ(x̂₀) (64×64, what NoisyCLIP sees) vs the VAE decode of the same x̂₀ (512×512),
                    at denoising steps 0, 1, 3, 5, 7, 9, with the NoisyCLIP score of each Φ preview
  phi_channels.jpg  the 4 latent channels of a final latent, the 3 RGB channels Φ makes from them, and the VAE image
and prints the Φ matrix.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
from phase1_noisyclip import Clip, project, load_genai_bench  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.environ.get("PHI_OUT", "scripts/report/meeting1124/img")
STEPS = [0, 1, 3, 5, 7, 9]
ROWS = [0, 8]

d = np.load("logs/phase1_data/sd15_10steps_eta1/shard_0.npz", mmap_mode="r")
phi = torch.from_numpy(np.load("logs/phase1_noisyclip/sd15_50steps/phi.npy")).float()
print("Phi (rows = latent channels c0..c3, then bias; columns = R, G, B):\n", phi.numpy().round(3))
P, _ = load_genai_bench("dataset/genai_bench")
prompts = [" ".join(P[int(d["prompt_ids"][r])].split()) for r in ROWS]
ts = d["timesteps"]

from diffusers import AutoencoderKL  # noqa: E402
vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="vae").eval()
nclip = Clip.__new__(Clip)
from transformers import CLIPModel, CLIPTokenizer  # noqa: E402
nclip.model = CLIPModel.from_pretrained("asiimo/noisyclip").eval()
nclip.tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
nclip.device = torch.device("cpu")


@torch.no_grad()
def nc_score(rgb, prompt):
    from phase1_noisyclip import CLIP_MEAN, CLIP_STD
    x = F.interpolate(rgb, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
    x = (x - CLIP_MEAN) / CLIP_STD
    e = F.normalize(nclip.model.get_image_features(pixel_values=x), dim=-1)
    t = nclip.tok([prompt], padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    te = F.normalize(nclip.model.get_text_features(**t), dim=-1)
    return float((e * te).sum())


@torch.no_grad()
def vae_decode(lat):
    img = vae.decode(lat / vae.config.scaling_factor).sample
    return ((img + 1) / 2).clamp(0, 1)


fig, ax = plt.subplots(2 * len(ROWS), len(STEPS), figsize=(2.0 * len(STEPS), 4.7 * len(ROWS)))
fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.01, wspace=0.05, hspace=0.32)
for a, r in enumerate(ROWS):
    for c, i in enumerate(STEPS):
        lat = torch.from_numpy(np.array(d["x0_lat"][r, i])).float()[None]
        rgb = project(lat, phi)
        s = nc_score(rgb, prompts[a])
        ax[2 * a, c].imshow(rgb[0].permute(1, 2, 0).numpy(), interpolation="nearest")
        ax[2 * a, c].set_title(f"denoising step {i} (t={ts[i]})\nNoisyCLIP {s:.3f}", fontsize=8)
        ax[2 * a + 1, c].imshow(vae_decode(lat)[0].permute(1, 2, 0).numpy())
    ax[2 * a, 0].set_ylabel("Φ(x̂₀)\n64×64", fontsize=9)
    ax[2 * a + 1, 0].set_ylabel("VAE(x̂₀)\n512×512", fontsize=9)
    y = ax[2 * a, 0].get_position().y1 + 0.035
    fig.text(0.07, y, f'Prompt: "{prompts[a]}"', fontsize=10, ha="left", weight="bold")
for x in ax.flat:
    x.set_xticks([]); x.set_yticks([])
plt.savefig(f"{OUT}/phi_steps.jpg", dpi=110, pil_kwargs={"quality": 85})
print("prompts:", prompts)

# channels figure: final step of the first example
lat = torch.from_numpy(np.array(d["x0_lat"][ROWS[0], 9])).float()[None]
rgb = project(lat, phi)
fig, ax = plt.subplots(1, 9, figsize=(16, 2.4))
for k in range(4):
    ax[k].imshow(lat[0, k].numpy(), cmap="gray"); ax[k].set_title(f"latent channel c{k}", fontsize=8)
for k, nm in enumerate("RGB"):
    ax[4 + k].imshow(rgb[0, k].numpy(), cmap="gray", vmin=0, vmax=1); ax[4 + k].set_title(f"Φ → {nm}", fontsize=8)
ax[7].imshow(rgb[0].permute(1, 2, 0).numpy(), interpolation="nearest"); ax[7].set_title("Φ(x̂₀), 64×64", fontsize=8)
ax[8].imshow(vae_decode(lat)[0].permute(1, 2, 0).numpy()); ax[8].set_title("VAE decode, 512×512", fontsize=8)
for x in ax:
    x.set_xticks([]); x.set_yticks([])
plt.tight_layout()
plt.savefig(f"{OUT}/phi_channels.jpg", dpi=110, pil_kwargs={"quality": 85})
# one-pixel worked example
z = lat[0, :, 32, 32]
raw = z @ phi[:4] + phi[4]
print("pixel (32,32) latent:", z.numpy().round(3), "-> raw", raw.numpy().round(3), "-> RGB in [0,1]",
      ((raw + 1) / 2).clamp(0, 1).numpy().round(3))
