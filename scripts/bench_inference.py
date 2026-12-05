"""End-to-end inference cost per image vs number of sampling steps (thesis goal: latency / VRAM / energy).

Same sampler as the evals (SD1.5 fp16, DDIM eta 0, CFG 7.5, 512 px, VAE decode included). For each number of sampling
steps and batch size: wall time per image (cuda-synchronised), GPU energy per image (NVML total-energy counter, i.e.
the whole board, idle power included) and peak VRAM. Our trained model is a LoRA merged into the UNet, so it has the
same architecture and cost as base; it is timed at 10 sampling steps as a check.
Usage: python scripts/bench_inference.py --lora <ckpt>/lora --out logs/bench_inference/v1
"""
import argparse
import json
import os
import time

import numpy as np
import pynvml
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--steps", type=int, nargs="+", default=[4, 6, 8, 10, 15, 20, 30, 50])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--images", type=int, default=64, help="images timed per setting (after 1 warm-up batch)")
    ap.add_argument("--prompts", default="dataset/ocr_simple/test.txt")
    ap.add_argument("--out", default="logs/bench_inference/v1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prompts = [l.strip() for l in open(args.prompts) if l.strip()]
    dev = torch.device("cuda")
    pynvml.nvmlInit()
    idx = torch.cuda.current_device()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        idx = int(vis.split(",")[idx])
    h = pynvml.nvmlDeviceGetHandleByIndex(idx)
    gpu_name = pynvml.nvmlDeviceGetName(h)

    def load(lora):
        pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.float16, safety_checker=None,
                                                       requires_safety_checker=False)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        if lora:
            from peft import PeftModel
            pipe.unet = PeftModel.from_pretrained(pipe.unet, lora).merge_and_unload()
        pipe.to(dev)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    # idle power (board), for reference
    time.sleep(2)
    idle_w = np.mean([pynvml.nvmlDeviceGetPowerUsage(h) / 1000 for _ in range(20) if not time.sleep(0.1)])

    rows = []
    models = [("base", None)] + ([("ours", args.lora)] if args.lora else [])
    for mname, lora in models:
        pipe = load(lora)
        steps_list = args.steps if mname == "base" else [s for s in args.steps if s in (6, 8, 10, 15)]
        for bs in args.batches:
            for S in steps_list:
                g = [torch.Generator(device=dev).manual_seed(i) for i in range(bs)]
                pipe(prompts[:bs], num_inference_steps=S, guidance_scale=7.5, eta=0.0, generator=g)  # warm-up
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                n_b = max(1, args.images // bs)
                e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
                t0 = time.perf_counter()
                for b in range(n_b):
                    ps = [prompts[(b * bs + i) % len(prompts)] for i in range(bs)]
                    g = [torch.Generator(device=dev).manual_seed(1000 + b * bs + i) for i in range(bs)]
                    pipe(ps, num_inference_steps=S, guidance_scale=7.5, eta=0.0, generator=g)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
                n = n_b * bs
                r = dict(model=mname, batch=bs, steps=S, images=n, sec_per_img=dt / n, J_per_img=(e1 - e0) / 1000 / n,
                         avg_W=(e1 - e0) / 1000 / dt, peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30)
                rows.append(r)
                print(json.dumps(r), flush=True)
        del pipe
        torch.cuda.empty_cache()

    lines = [f"GPU {gpu_name}, idle board power {idle_w:.0f} W. SD1.5 fp16, DDIM eta 0, CFG 7.5, 512 px, VAE decode incl.",
             "model  batch  sampling steps  s/img   J/img   avg W  peak VRAM GB  | vs base 50 (same batch): time  energy"]
    for r in rows:
        ref = [x for x in rows if x["model"] == "base" and x["batch"] == r["batch"] and x["steps"] == 50]
        rel = f"{ref[0]['sec_per_img'] / r['sec_per_img']:5.1f}x  {ref[0]['J_per_img'] / r['J_per_img']:5.1f}x" if ref else ""
        lines.append(f"{r['model']:5s}  {r['batch']:5d}  {r['steps']:14d}  {r['sec_per_img']:6.3f}  {r['J_per_img']:6.1f}  "
                     f"{r['avg_W']:5.0f}  {r['peak_vram_gb']:12.2f}  | {rel}")
    open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(dict(gpu=gpu_name, idle_W=idle_w, rows=rows), open(os.path.join(args.out, "results.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
