"""Image comparisons for the 24 Nov supervisor report (scripts/report/meeting1124/index.html).

Uses the grids saved by phase3_eval.py in logs/phase3_confirm/<run>/grid_{align,ocr}.png: the first replica of the first 8
test prompts, same seed (2024) for every run -> each column is the same prompt + same start noise across rows (paired,
not cherry-picked). Writes scripts/report/meeting1124/img/<name>.jpg (+ prompts.json with the column prompts).
"""
import json
import os
import sys
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
C = os.path.join(ROOT, "logs/phase3_confirm")
OUT = os.path.join(ROOT, "scripts/report/meeting1124/img")
NCOL, CELL, LABW, HEAD = 6, 190, 230, 34

FIGS = {
    "steps_text": ("ocr", [("Base, 10 sampling steps", "base_10steps"), ("Base, 50 sampling steps", "base_50steps"),
                           ("Ours, 8 sampling steps", "wsched500_s8"),
                           ("Ours, 10 sampling steps", "mixed_long_win23_wsched_checkpoint-500"),
                           ("Ours, 15 sampling steps", "wsched500_s15")]),
    "steps_align": ("align", [("Base, 10 sampling steps", "base_10steps"), ("Base, 50 sampling steps", "base_50steps"),
                              ("Ours, 10 sampling steps", "mixed_long_win23_wsched_checkpoint-500"),
                              ("Ours, 15 sampling steps", "wsched500_s15")]),
    "final_text": ("ocr", [("Base, 10 sampling steps", "base_10steps"), ("Base, 50 sampling steps", "base_50steps"),
                           ("1,000 ep, 6 sampling steps", "cont1000_s6"), ("1,000 ep, 8 sampling steps", "cont1000_s8"),
                           ("1,000 ep, 10 sampling steps", "mixed_wsched_cont_checkpoint-500"),
                           ("1,000 ep, 15 sampling steps", "cont1000_s15")]),
    "final_align": ("align", [("Base, 10 sampling steps", "base_10steps"), ("Base, 50 sampling steps", "base_50steps"),
                              ("1,000 ep, 6 sampling steps", "cont1000_s6"),
                              ("1,000 ep, 10 sampling steps", "mixed_wsched_cont_checkpoint-500"),
                              ("1,000 ep, 15 sampling steps", "cont1000_s15")]),
    "trained_text": ("ocr", [("Base", "base_10steps"), ("Trained steps 0–1", "mixed_b512_win01_checkpoint-300"),
                             ("Trained steps 2–3", "mixed_ratio_16_b512_checkpoint-300"),
                             ("Trained steps 4–5", "mixed_b512_win45_checkpoint-300")]),
    "judge_align": ("align", [("Base", "base_10steps"), ("NoisyCLIP judge", "mixed_ratio_16_b512_checkpoint-300"),
                              ("Final-image CLIP judge", "mixed_b512_orm_checkpoint-300")]),
    "progress_text": ("ocr", [("Base", "base_10steps"), ("Last week: NoisyCLIP, 26k imgs", "nc_wsched_fix_checkpoint-100"),
                              ("Fixed weights 1.6, 154k imgs", "mixed_ratio_16_checkpoint-75"),
                              ("Schedule v2, 256k imgs (main)", "mixed_long_win23_wsched_checkpoint-500"),
                              ("Trained steps 0–1, 154k imgs", "mixed_b512_win01_checkpoint-300"),
                              ("Main + 500 ep on steps 0–1 (1,000 ep)", "mixed_wsched_cont_checkpoint-500")]),
    "progress_align": ("align", [("Base", "base_10steps"), ("Last week: NoisyCLIP, 26k imgs", "nc_wsched_fix_checkpoint-100"),
                                 ("Fixed weights 1.6, 154k imgs", "mixed_ratio_16_checkpoint-75"),
                                 ("Schedule v2, 256k imgs (main)", "mixed_long_win23_wsched_checkpoint-500"),
                                 ("Trained steps 0–1, 154k imgs", "mixed_b512_win01_checkpoint-300"),
                                 ("Main + 500 ep on steps 0–1 (1,000 ep)", "mixed_wsched_cont_checkpoint-500")]),
    "sched_text": ("ocr", [("Base", "base_10steps"), ("S1 weights v2, 100 ep (26k)", "nc_wsched_fix_checkpoint-100"),
                           ("S2 fixed 1.6, 2,048 per update (154k)", "mixed_ratio_16_checkpoint-75"),
                           ("S3 fixed 1.6, 512 per update (154k)", "mixed_ratio_16_b512_checkpoint-300"),
                           ("S4 weights v2, 500 ep (256k, main)", "mixed_long_win23_wsched_checkpoint-500")]),
    "weights_text": ("ocr", [("Base", "base_10steps"), ("Fixed ratio 0.8", "mixed_ratio_08_checkpoint-75"),
                             ("Fixed ratio 1.6", "mixed_ratio_16_checkpoint-75"), ("Fixed ratio 3.2", "mixed_ratio_32_checkpoint-75")]),
    "stitch_align": ("align", [("Base", "base_10steps"), ("NoisyCLIP judge", "mixed_ratio_16_checkpoint-75"),
                               ("StitchVM judge", "mixed_ratio_svm16_checkpoint-75")]),
    "stitch_text": ("ocr", [("Base", "base_10steps"), ("NoisyCLIP judge", "mixed_ratio_16_checkpoint-75"),
                            ("StitchVM judge", "mixed_ratio_svm16_checkpoint-75")]),
}


_CK = [("Epoch 0 (base)", "base_10steps"),
       ("Epoch 300 (steps 2–3)", "mixed_long_win23_wsched_checkpoint-300"),
       ("Epoch 500 (steps 2–3)", "mixed_long_win23_wsched_checkpoint-500")] + \
      [(f"Epoch {500 + n} (steps 0–1)", f"mixed_wsched_cont_checkpoint-{n}") for n in (100, 200, 300, 400, 500)]
FIGS.update({"ckpt_text": ("ocr", _CK), "ckpt_align": ("align", _CK)})
_CK15 = [("Epoch 0 (base)", "base_s15"), ("Epoch 300 (steps 2–3)", "ck15_e300"), ("Epoch 500 (steps 2–3)", "wsched500_s15")] + \
       [(f"Epoch {e} (steps 0–1)", f"ck15_e{e}") for e in (600, 700, 800, 900)] + [("Epoch 1000 (steps 0–1)", "cont1000_s15")]
FIGS.update({"ckpt15_text": ("ocr", _CK15), "ckpt15_align": ("align", _CK15)})


def font(size, bold=False):
    for f in (["DejaVuSans-Bold.ttf"] if bold else ["DejaVuSans.ttf"]):
        for d in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu"):
            p = os.path.join(d, f)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def column_prompts():
    from phase3_eval import prompt_sets
    a = SimpleNamespace(**json.load(open(os.path.join(C, "base_10steps", "args.json"))))
    return {k: [x[1] for x in v[:NCOL]] for k, v in prompt_sets(a).items()}


def wrap(draw, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur); cur = w
    return lines + [cur]


def build(name, which, rows, prompts):
    W, H = LABW + NCOL * CELL, HEAD + len(rows) * CELL
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    fh, fl = font(15, True), font(16, True)
    for j in range(NCOL):
        if which == "ocr":
            p = prompts["ocr"][j]
            head = p.split('"')[1] if '"' in p else p[:18]
        else:
            head = f"Prompt {j + 1}"
        tw = d.textlength(head, font=fh)
        d.text((LABW + j * CELL + (CELL - tw) / 2, 8), head, fill="black", font=fh)
    for i, (label, run) in enumerate(rows):
        g = Image.open(os.path.join(C, run, f"grid_{which}.png")).convert("RGB")
        n = g.size[0] // g.size[1]
        s = g.size[1]
        y = HEAD + i * CELL
        for j in range(min(NCOL, n)):
            canvas.paste(g.crop((j * s, 0, (j + 1) * s, s)).resize((CELL - 4, CELL - 4), Image.LANCZOS),
                         (LABW + j * CELL + 2, y + 2))
        lines = wrap(d, label, fl, LABW - 16)
        y0 = y + CELL / 2 - len(lines) * 10
        for k, l in enumerate(lines):
            d.text((8, y0 + k * 21), l, fill="black", font=fl)
    canvas.save(os.path.join(OUT, f"{name}.jpg"), quality=80, optimize=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    prompts = column_prompts()
    json.dump(prompts, open(os.path.join(OUT, "prompts.json"), "w"), indent=1)
    only = sys.argv[1:]
    for name, (which, rows) in FIGS.items():
        if only and name not in only:
            continue
        build(name, which, rows, prompts)
        print(name, os.path.getsize(os.path.join(OUT, f"{name}.jpg")) // 1024, "KB")


if __name__ == "__main__":
    main()
