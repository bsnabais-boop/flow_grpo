"""Paired image grids for the 30 Nov - 6 Dec supervisor report (first replica of the first 6 test prompts, seed 2024)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import build_meeting1124_imgs as B
B.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
TWO, W01 = "mixed_wsched_cont_checkpoint-500", "mixed_win01_cont_checkpoint-700"
FIGS = {
 "fewsteps_text": ("ocr", [("Base, 4 sampling steps", "base_s4"), ("Ours, 4 sampling steps", "cont1000_s4"),
                           ("Base, 10 sampling steps", "base_10steps"), ("Ours, 10 sampling steps", TWO),
                           ("Base, 50 sampling steps", "base_50steps")]),
 "fewsteps_align": ("align", [("Base, 4 sampling steps", "base_s4"), ("Ours, 4 sampling steps", "cont1000_s4"),
                              ("Base, 10 sampling steps", "base_10steps"), ("Ours, 10 sampling steps", TWO),
                              ("Base, 50 sampling steps", "base_50steps")]),
 "twin_text": ("ocr", [("Base, 10 sampling steps", "base_10steps"), ("Base, 50 sampling steps", "base_50steps"),
                       ("NoisyCLIP judge, 1,000 training epochs", W01), ("CLIP-L final-image judge, 1,000 training epochs", "mixed_win01_orm_cont_checkpoint-700")]),
 "twin_align": ("align", [("Base, 10 sampling steps", "base_10steps"), ("Base, 50 sampling steps", "base_50steps"),
                          ("NoisyCLIP judge, 1,000 training epochs", W01), ("CLIP-L final-image judge, 1,000 training epochs", "mixed_win01_orm_cont_checkpoint-700")]),
 "seeds_text": ("ocr", [("Base, 10 sampling steps", "base_10steps"), ("Trained denoising steps 0–1, seed 1", "mixed_b512_win01_checkpoint-300"),
                        ("Trained denoising steps 0–1, seed 2", "mixed_b512_win01_s2_checkpoint-300"),
                        ("+ final-image term, seed 1", "mixed_b512_win01_ncfinal_checkpoint-300"),
                        ("+ final-image term, seed 2", "mixed_b512_win01_ncfinal_s2_checkpoint-300")]),
 "seeds_align": ("align", [("Base, 10 sampling steps", "base_10steps"), ("Trained denoising steps 0–1, seed 1", "mixed_b512_win01_checkpoint-300"),
                           ("Trained denoising steps 0–1, seed 2", "mixed_b512_win01_s2_checkpoint-300"),
                           ("+ final-image term, seed 1", "mixed_b512_win01_ncfinal_checkpoint-300"),
                           ("+ final-image term, seed 2", "mixed_b512_win01_ncfinal_s2_checkpoint-300")]),
 "progress_text": ("ocr", [("Training epoch 0 (base)", "base_10steps"), ("Training epoch 300", "mixed_long_win23_wsched_checkpoint-300"),
                           ("Training epoch 500", "mixed_long_win23_wsched_checkpoint-500"), ("Training epoch 700", "mixed_wsched_cont_checkpoint-200"),
                           ("Training epoch 1,000", TWO)]),
 "warmup_text": ("ocr", [("Base, 10 sampling steps", "base_10steps"), ("Fixed weights, 1,000 training epochs", W01),
                         ("Warm-up, 1,000 training epochs", "mixed_win01_wsched1000_checkpoint-1000")]),
}
if __name__ == "__main__":
    os.makedirs(B.OUT, exist_ok=True)
    pr = B.column_prompts()
    import json; json.dump(pr, open(os.path.join(B.OUT, "prompts.json"), "w"), indent=1)
    for n, (w, rows) in FIGS.items():
        B.build(n, w, rows, pr); print(n, os.path.getsize(os.path.join(B.OUT, n + ".jpg")) // 1024, "KB")
