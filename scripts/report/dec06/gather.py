"""Numbers for the 30 Nov - 6 Dec supervisor report -> scripts/report/dec06/data.json.
Means of confirmation runs (logs/phase3_confirm + VQAScore in logs/phase3_judge) and paired prompt-bootstrap diffs."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from phase3_compare import boot_ci, per_prompt, metrics
C, J = os.path.join(ROOT, "logs/phase3_confirm"), os.path.join(ROOT, "logs/phase3_judge")

def load(run):
    out = {}
    for s in ("align", "ocr"):
        p = os.path.join(C, run, f"{s}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p); m = metrics(d, s); m["pid"] = d["prompt_ids"]
        q = os.path.join(J, run, f"{s}.npz")
        if os.path.exists(q):
            m["VQAScore"] = np.load(q)["vqa"]
        out[s] = m
    return out

KEYS = [("ocr", "OCR", "ocr"), ("ocr", "exact", "exact"), ("align", "PickScore", "pick_a"), ("ocr", "PickScore", "pick_t"),
        ("align", "VQAScore", "vqa_a"), ("ocr", "VQAScore", "vqa_t"), ("align", "neg_acc", "neg"), ("align", "CLIP", "clip_a")]
cache = {}
def get(run):
    if run not in cache: cache[run] = load(run)
    return cache[run]

def means(run):
    d = get(run); r = {}
    for s, k, n in KEYS:
        if s in d and k in d[s]: r[n] = float(np.nanmean(d[s][k]))
    return r

def diff(a, b):
    A, B = get(a), get(b); r = {}
    for s, k, n in KEYS:
        if s in A and s in B and k in A[s] and k in B[s]:
            pp = per_prompt(B[s][k] - A[s][k], A[s]["pid"])
            lo, hi = boot_ci(pp)
            r[n] = [float(pp.mean()), float(lo), float(hi)]
    return r

runs = sorted(os.listdir(C))
data = {"means": {r: means(r) for r in runs if r.startswith(("base", "cont1000", "ck15", "wsched500", "mixed_b512_win01", "mixed_win", "mixed_wsched_cont", "mixed_long_win23_wsched", "mixed_ratio_16_b512"))}}
P = {
 "s2_win01": ("mixed_b512_win01_checkpoint-300", "mixed_b512_win01_s2_checkpoint-300"),
 "s2_win01_vs_base": ("base_10steps", "mixed_b512_win01_s2_checkpoint-300"),
 "s1_win01_vs_base": ("base_10steps", "mixed_b512_win01_checkpoint-300"),
 "ncf_s1": ("mixed_b512_win01_checkpoint-300", "mixed_b512_win01_ncfinal_checkpoint-300"),
 "ncf_s2": ("mixed_b512_win01_s2_checkpoint-300", "mixed_b512_win01_ncfinal_s2_checkpoint-300"),
 "orm300_s1": ("mixed_b512_win01_checkpoint-300", "mixed_b512_win01_orm_checkpoint-300"),
 "orm300_s2": ("mixed_b512_win01_s2_checkpoint-300", "mixed_b512_win01_orm_s2_checkpoint-300"),
 "branch_s1": ("mixed_b512_win01_checkpoint-300", "mixed_b512_win01_branch_checkpoint-300"),
 "twin1000": ("mixed_win01_cont_checkpoint-700", "mixed_win01_orm_cont_checkpoint-700"),
 "warmup1000": ("mixed_win01_cont_checkpoint-700", "mixed_win01_wsched1000_checkpoint-1000"),
 "twin_nc_vs_base50": ("base_50steps", "mixed_win01_cont_checkpoint-700"),
 "twin_clip_vs_base50": ("base_50steps", "mixed_win01_orm_cont_checkpoint-700"),
}
for s in (1, 2, 3, 4, 5, 6, 8, 15):
    P[f"steps{s}"] = (f"base_s{s}", f"cont1000_s{s}")
P["steps10"] = ("base_10steps", "mixed_wsched_cont_checkpoint-500")
data["pairs"] = {k: diff(*v) for k, v in P.items()}
json.dump(data, open(os.path.join(os.path.dirname(__file__), "data.json"), "w"), indent=1)
for k, v in data["pairs"].items():
    print(k, {n: f"{x[0]:+.4f}[{x[1]:+.4f},{x[2]:+.4f}]" for n, x in v.items()})
