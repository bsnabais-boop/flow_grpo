"""Can the noise judge tell a good seed from a bad one early in generation? (supervisor, 2026-11-26)

For every held-out prompt we generate the SAME 10 seeds with the evaluation sampler (deterministic DDIM, eta = 0,
10 sampling steps, CFG 7.5). With eta = 0 the final image is a fixed function of the seed, so "is this seed good?"
is well defined. At every denoising step i = 0..9 we score the current state with several cheap judges:

  nc      NoisyCLIP (asiimo/noisyclip) on Phi(x0_hat_i)           = our training judge
  clipphi plain OpenAI CLIP-L on Phi(x0_hat_i)                     = same input, no NoisyCLIP fine-tuning
  svm     StitchVM A2 on z_t (base-UNet head -> stitch -> CLIP tail) = no x0, no Phi
  vae     OpenAI CLIP-L on VAE(x0_hat_i)                           = expensive reference (full decode)

and after the last step we score the final image with the evaluation metrics: CLIP-L, PickScore, VQAScore
(Qwen2-VL-7B) and, on text prompts, OCR (PaddleOCR, the training reward).
Analysis (scripts/seed_select_analysis.py, notebooks/noisyclip_seed_classifier.ipynb): within-prompt rank
correlation with the final metric per step, best-of-10 selection gain, good/bad seed AUROC.

Usage: python scripts/seed_select.py --out logs/seed_select/base [--lora <dir>] [--seeds 10] [--limit 8]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase1_noisyclip import Clip, project, decode, run_trajectories, sd_text  # noqa: E402
from phase3_eval import prompt_sets  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--lora", default=None)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--guidance-scale", type=float, default=7.5)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--prompts-per-batch", type=int, default=4)
    p.add_argument("--phi", default="logs/phase1_noisyclip/sd15_50steps/phi.npy")
    p.add_argument("--stitchvm", default="logs/stitchvm/A2_nctail_oaiteach_traj")
    p.add_argument("--vlm", default="Qwen/Qwen2-VL-7B-Instruct")
    p.add_argument("--limit", type=int, default=0, help="smoke test: prompts per set")
    p.add_argument("--sets", nargs="+", default=["align", "ocr"])
    # prompt_sets() reads these
    p.add_argument("--genai-bench", default="dataset/genai_bench")
    p.add_argument("--ocr-prompts", default="dataset/ocr_simple/test.txt")
    p.add_argument("--thumb-prompts", type=int, default=6, help="prompts per set whose previews are saved as images")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=2)
    device = torch.device("cuda")
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.float16, safety_checker=None,
                                                   requires_safety_checker=False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    base_unet = pipe.unet
    if args.lora:
        from peft import PeftModel
        pipe.unet = PeftModel.from_pretrained(pipe.unet, args.lora)  # StitchVM head uses it with the adapter off
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    with torch.no_grad():
        neg = sd_text(pipe, [""], device)

    clip = Clip("openai/clip-vit-large-patch14", device)
    nclip = Clip("asiimo/noisyclip", device)
    phi = torch.from_numpy(np.load(args.phi)).to(device)
    from flow_grpo.stitchvm import load_stitchvm, unet_head_features
    svm, meta = load_stitchvm(args.stitchvm, device)
    import contextlib
    import flow_grpo.rewards
    pick_fn = flow_grpo.rewards.pickscore_score(device)
    ocr_fn = flow_grpo.rewards.ocr_score(device)

    S, T = args.seeds, args.num_steps
    judges = ["nc", "clipphi", "svm", "vae"]
    sets = prompt_sets(args)
    finals_all = {}
    for name, items in sets.items():
        if args.limit:
            items = items[:args.limit]
        P = len(items)
        res = {j: np.zeros((P, S, T), np.float32) for j in judges}
        res.update({"clip": np.zeros((P, S), np.float32), "pick": np.zeros((P, S), np.float32),
                    "ocr": np.full((P, S), np.nan, np.float32)})
        finals = np.zeros((P, S, 3, 512, 512), np.uint8)
        thumbs = {}  # (prompt k) -> (S, T, 3, 64, 64) Phi previews
        t0 = time.time()
        for b0 in range(0, P, args.prompts_per_batch):
            batch = items[b0:b0 + args.prompts_per_batch]
            prompts = [x[1] for x in batch for _ in range(S)]
            seeds = [args_seed(name, x[0], s) for x in batch for s in range(S)]
            gens = [torch.Generator(device=device).manual_seed(sd) for sd in seeds]
            te = clip.text(prompts)
            B = len(prompts)
            prev = torch.zeros(B, T, 3, 64, 64, dtype=torch.uint8)

            def cb(i, zt, x0):
                rgb = project(x0.float(), phi)
                prev[:, i] = (rgb * 255).round().byte().cpu()
                sc = {"nc": (nclip.image(rgb) * te).sum(-1), "clipphi": (clip.image(rgb) * te).sum(-1)}
                off = pipe.unet.disable_adapter() if hasattr(pipe.unet, "disable_adapter") else contextlib.nullcontext()
                with off:
                    feat = unet_head_features(pipe.unet, zt, pipe.scheduler.timesteps[i], neg, [meta["head"]])[meta["head"]]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = svm(feat)
                sc["svm"] = (e.float() * te).sum(-1)
                sc["vae"] = (clip.image(decode(pipe, x0)) * te).sum(-1)
                for j in judges:
                    res[j][b0:b0 + len(batch), :, i] = sc[j].float().view(len(batch), S).cpu().numpy()

            with torch.no_grad():
                lat, _ = run_trajectories(pipe, prompts, neg, args, gens, step_cb=cb)
                imgs = decode(pipe, lat)
                fc = (clip.image(imgs) * te).sum(-1).view(len(batch), S).cpu().numpy()
                pk, _ = pick_fn(imgs, prompts, None)
            res["clip"][b0:b0 + len(batch)] = fc
            res["pick"][b0:b0 + len(batch)] = torch.as_tensor(pk).float().view(len(batch), S).cpu().numpy()
            if name == "ocr":
                s, _ = ocr_fn(imgs, prompts, [{"target_text": p} for p in prompts])
                res["ocr"][b0:b0 + len(batch)] = np.array([float(v) for v in s]).reshape(len(batch), S)
            finals[b0:b0 + len(batch)] = (imgs * 255).round().byte().cpu().numpy().reshape(len(batch), S, 3, 512, 512)
            for k in range(len(batch)):
                if b0 + k < args.thumb_prompts:
                    thumbs[b0 + k] = prev[k * S:(k + 1) * S].numpy()
            print(f"[{name} {b0 + len(batch)}/{P}] {time.time() - t0:.0f}s nc@3 {res['nc'][:b0 + len(batch), :, 3].mean():.4f}"
                  f" clip {res['clip'][:b0 + len(batch)].mean():.4f}", flush=True)
        finals_all[name] = (items, finals)
        np.savez(os.path.join(args.out, f"{name}.npz"), prompt_ids=np.array([x[0] for x in items]),
                 prompts=np.array([x[1] for x in items]), **res)
        np.savez_compressed(os.path.join(args.out, f"{name}_thumbs.npz"),
                            previews=np.stack([thumbs[k] for k in sorted(thumbs)]),
                            finals=finals[:args.thumb_prompts, :, :, ::4, ::4])  # 128x128 finals for figures

    # VQAScore on the final images (SD models freed first)
    del pipe, base_unet, svm, nclip
    torch.cuda.empty_cache()
    from judge_eval import VQAScore
    vqa = VQAScore(args.vlm, device)
    for name, (items, finals) in finals_all.items():
        P = len(items)
        flat = torch.from_numpy(finals.reshape(P * S, 3, 512, 512))
        prompts = [x[1] for x in items for _ in range(S)]
        out = np.zeros(P * S, np.float32)
        for b0 in range(0, P * S, 16):
            out[b0:b0 + 16] = vqa(flat[b0:b0 + 16].float() / 255, prompts[b0:b0 + 16])
        d = dict(np.load(os.path.join(args.out, f"{name}.npz")))
        d["vqa"] = out.reshape(P, S)
        np.savez(os.path.join(args.out, f"{name}.npz"), **d)
        print(f"[{name}] VQAScore mean {out.mean():.4f}", flush=True)
    print("done")


def args_seed(name, pid, s):
    # depends only on (set, prompt id, seed index): identical for every model
    return 7_000_000 + (0 if name == "align" else 500_000) + int(pid) * 100 + s


if __name__ == "__main__":
    main()
