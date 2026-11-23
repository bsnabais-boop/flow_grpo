"""Independent judge outside the CLIP family (2026-11-21): VQAScore with Qwen2-VL-7B-Instruct.

Why: the StitchVM GRPO run raised CLIP-L (its teacher = our eval metric) by +0.013 but not PickScore; NoisyCLIP is a
CLIP-L derivative too. VQAScore (Lin et al., 2024) = P("Yes" | image, 'Does this figure show "{prompt}"? Please answer
yes or no.') judges composition with a VLM that shares nothing with the training judges.

Regenerates exactly the images of an existing phase3_eval run (reads its args.json: LoRA, steps, seed, images per
prompt -> identical per-image seeds), checks that the CLIP-L scores match the stored ones (same images), and writes
<out>/{align,ocr}.npz with clip, pick (NaN), vqa -> scripts/phase3_compare.py shows a VQAScore row.
Usage: python scripts/judge_eval.py --from logs/phase3_confirm/<run> [<run> ...] --out-root logs/phase3_judge
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase1_noisyclip import Clip  # noqa: E402
from phase3_eval import generate, prompt_sets  # noqa: E402

TEMPLATE = 'Does this figure show "{}"? Please answer yes or no.'


class VQAScore:
    def __init__(self, name, device, side=448):
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(name, min_pixels=side * side, max_pixels=side * side)
        self.proc.tokenizer.padding_side = "left"
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        tok = self.proc.tokenizer
        self.yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", "yes"]})
        self.side, self.device = side, device

    @torch.no_grad()
    def __call__(self, imgs01, prompts):
        pil = [Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).resize(
            (self.side, self.side), Image.BICUBIC) for x in imgs01]
        texts = [self.proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": TEMPLATE.format(p)}]}],
            tokenize=False, add_generation_prompt=True) for p in prompts]
        inp = self.proc(text=texts, images=pil, return_tensors="pt", padding=True).to(self.device)
        logits = self.model(**inp).logits[:, -1].float()
        return logits.softmax(-1)[:, self.yes].sum(-1).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="runs", nargs="+", required=True)
    p.add_argument("--out-root", default="logs/phase3_judge")
    p.add_argument("--vlm", default="Qwen/Qwen2-VL-7B-Instruct")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="smoke test: images per set")
    a = p.parse_args()
    device = torch.device("cuda")
    vqa = VQAScore(a.vlm, device)
    clip = Clip("openai/clip-vit-large-patch14", device)
    for run in a.runs:
        src = json.load(open(os.path.join(run, "args.json")))
        args = SimpleNamespace(**src)
        out = os.path.join(a.out_root, os.path.basename(run.rstrip("/")))
        if os.path.exists(os.path.join(out, "summary.json")) and not a.limit:
            print(f"skip {out} (done)", flush=True)
            continue
        os.makedirs(out, exist_ok=True)
        pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.float16, safety_checker=None,
                                                       requires_safety_checker=False)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        if args.lora:
            from peft import PeftModel
            pipe.unet = PeftModel.from_pretrained(pipe.unet, args.lora).merge_and_unload()
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        summary = {"source": run}
        for name, items in prompt_sets(args).items():
            flat = [(pid, pr, tag, r) for pid, pr, tag in items for r in range(args.images_per_prompt)]
            if a.limit:
                flat = flat[:a.limit]
            N = len(flat)
            res = {"clip": np.zeros(N, np.float32), "pick": np.full(N, np.nan, np.float32),
                   "vqa": np.zeros(N, np.float32)}
            for b0 in range(0, N, a.batch_size):
                batch = flat[b0:b0 + a.batch_size]
                prompts = [x[1] for x in batch]
                seeds = [args.seed * 100000 + (0 if name == "align" else 50000) + int(x[0]) * 16 + x[3] for x in batch]
                imgs = generate(pipe, prompts, seeds, args, device)
                res["clip"][b0:b0 + len(batch)] = (clip.image(imgs) * clip.text(prompts)).sum(-1).cpu().numpy()
                res["vqa"][b0:b0 + len(batch)] = vqa(imgs, prompts)
            ref = np.load(os.path.join(run, f"{name}.npz"))
            assert (ref["prompt_ids"][:N] == np.array([x[0] for x in flat])).all()
            dclip = float(np.abs(ref["clip"][:N] - res["clip"]).max())
            np.savez(os.path.join(out, f"{name}.npz"), prompt_ids=np.array([x[0] for x in flat]),
                     replica=np.array([x[3] for x in flat]), tags=np.array([x[2] for x in flat]), **res)
            summary[name] = {"N": N, "vqa": float(res["vqa"].mean()), "clip": float(res["clip"].mean()),
                             "max_abs_clip_diff_vs_source": dclip}
            print(f"{out} [{name}] VQAScore {res['vqa'].mean():.4f}  CLIP {res['clip'].mean():.4f}  "
                  f"(max |CLIP - stored| = {dclip:.4f}: same images if ~0)", flush=True)
        if not a.limit:
            json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
        del pipe
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
