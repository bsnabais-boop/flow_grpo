"""Supervisor report, 30 Nov - 6 Dec (published to the same URL as the old supervisor report).

Reads scripts/report/dec06/data.json (gather.py), the image grids in scripts/report/dec06/img (build_imgs.py), a few
result files, and the LIVE page (live.html, from Artifact read) for its CSS, setup diagram, references and the in-page
editor. Writes scripts/report/dec06/index.html.
"""
import base64, json, math, os, re

H = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(H)))
D = json.load(open(os.path.join(H, "data.json")))
M, PR = D["means"], D["pairs"]
LIVE = open(os.path.join(H, "live.html")).read()


def between(s, a, b, start=0):
    i = s.index(a, start); j = s.index(b, i + len(a)); return s[i:j + len(b)]


CSS = between(LIVE, '<style id="page-css">', "</style>")[len('<style id="page-css">'):-len("</style>")]
CSS = CSS.split("/* 6 Dec report */")[0].rstrip() + "\n"
CSS += """
/* 6 Dec report */
:root{--c3:#3d6fb0;--w0:#155a49;--w1:#2b7c66;--w2:#4f9e86;--w3:#86c2ad;--w4:#b7dccf}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--c3:#7fa9e3;--w0:#b8ead9;--w1:#86d0b8;--w2:#5cb399;--w3:#3f8f78;--w4:#2b6b5a}}
:root[data-theme="dark"]{--c3:#7fa9e3;--w0:#b8ead9;--w1:#86d0b8;--w2:#5cb399;--w3:#3f8f78;--w4:#2b6b5a}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font:12px/1.3 var(--body);color:var(--muted);margin:2px 0 6px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px}
.legend i.dash{background:repeating-linear-gradient(90deg,currentColor 0 4px,transparent 4px 7px)!important;height:2px}
svg .pt{stroke:var(--panel);stroke-width:2}
svg .axis{stroke:var(--muted);stroke-width:1}
.dates{font:500 11px/1 var(--mono);color:var(--muted);letter-spacing:.04em}
h2 .num{display:inline-block;min-width:1.6em;color:var(--ours)}
.did,.gathered{display:grid;gap:6px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:11px 14px}
.did{border-left:4px solid var(--c3)}
.gathered{border-left:4px solid var(--ours);margin-top:4px}
.gathered.no{border-left-color:var(--warn)}
.did .tag,.gathered .tag{font:500 11px/1 var(--mono);letter-spacing:.06em;text-transform:uppercase}
.did .tag{color:var(--c3)} .gathered .tag{color:var(--ours)} .gathered.no .tag{color:var(--warn)}
.did p,.gathered p{max-width:none}
.gathered ul{max-width:none}
"""
DIAGRAM = between(LIVE, "<figure><figcaption>One training rollout", "</figure>")
for _o, _n in [
    ("<figcaption>One training rollout: 10 sampling steps from noise to image (current setting: denoising steps 0–1 trained)</figcaption>",
     "<figcaption>One training rollout = 10 sampling steps = denoising steps 0 to 9 (the boxes). Denoising steps 0–1 are the trained denoising steps</figcaption>"),
    ("steps 0 and 1 are random and trained; NoisyCLIP scores the predicted clean latent after steps 3, 5, 7 and 9",
     "denoising steps 0 and 1 are random and trained; NoisyCLIP scores the predicted clean latent after denoising steps 3, 5, 7 and 9"),
    ("other steps: deterministic (η = 0), not trained · ablations: steps 1–2, 2–3, 3–4, 4–5",
     "other denoising steps: deterministic (η = 0), not trained · ablations: 1–2, 2–3, 3–4, 4–5"),
    ('<text x="200" y="34">other', '<text x="236" y="34">other'),
    ("Reward = 50 × alignment + 80 × OCR (OCR only on text prompts)", "Reward = 50 × alignment + 80 × OCR (text prompts only)"),
    ("NoisyCLIP on Φ(x̂₀) after steps 3, 5, 7, 9", "NoisyCLIP on Φ(x̂₀) after denoising steps 3, 5, 7, 9"),
    ("→ GRPO update of the LoRA</text>", "→ 1 training step per 512 rollouts</text>"),
    ('<text x="34" y="86" text-anchor="middle" class="lab">Noise</text>',
     '<text x="236" y="54" style="font-size:10px">↓ each box = one denoising step k (one per sampling step); t = timestep</text><text x="34" y="86" text-anchor="middle" class="lab">Noise</text>')]:
    if _n in DIAGRAM:
        continue  # already patched in the live page
    assert _o in DIAGRAM, _o
    DIAGRAM = DIAGRAM.replace(_o, _n)
REFS = between(LIVE, '<section id="refs">', "</section>")
EDITBAR = between(LIVE, '<div id="editbar" hidden>', "</div>")
EDITOR = between(LIVE, '<script id="editor">', "</script>")


def img(name, cap, alt, note=""):
    p = os.path.join(H, "img", name + ".jpg")
    b = base64.b64encode(open(p, "rb").read()).decode()
    n = f'<p class="note">{note}</p>' if note else ""
    return f'<figure class="img"><figcaption>{cap}</figcaption><img src="data:image/jpeg;base64,{b}" alt="{alt}" loading="lazy">{n}</figure>'


def f3(x): return f"{x:.3f}"
def pct(x): return f"{100 * x:.1f}%"


def sig(d, fmt="{:+.3f}", pp=False):
    m, lo, hi = d
    s = (f"{100 * m:+.1f} pp" if pp else fmt.format(m)).replace("-", "−")
    star = lo > 0 or hi < 0
    cls = ("pos" if m > 0 else "neg") if star else "muted"
    return f'<span class="{cls}">{s}{"*" if star else ""}</span>'


# ---------------------------------------------------------------- charts
def legend(items):
    out = []
    for name, col, dash in items:
        out.append(f'<span><i class="{"dash" if dash else ""}" style="background:{col};color:{col}"></i>{name}</span>')
    return '<div class="legend">' + "".join(out) + "</div>"


def line_chart(series, xs, ylo, yhi, yticks, yfmt, xlabel, aria, xlog=False, ref=None, w=440, h=250, endlab=True):
    L, R, T, B = 46, 118 if endlab else 14, 12, 38
    pw, ph = w - L - R, h - T - B
    tx = (lambda v: math.log(v)) if xlog else (lambda v: v)
    x0, x1 = tx(min(xs)), tx(max(xs))
    X = lambda v: L + (tx(v) - x0) / (x1 - x0) * pw
    Y = lambda v: T + (1 - (v - ylo) / (yhi - ylo)) * ph
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{aria}">']
    for t in yticks:
        o.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
                 f'<text x="{L - 6}" y="{Y(t) + 4:.1f}" text-anchor="end">{yfmt(t)}</text>')
    for v in xs:
        o.append(f'<text x="{X(v):.1f}" y="{T + ph + 16}" text-anchor="middle">{v:,}</text>')
    o.append(f'<text x="{L + pw / 2}" y="{h - 4}" text-anchor="middle">{xlabel}</text>')
    if ref:
        yv, lab = ref
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="2 4"/>'
                 f'<text x="{L + 4}" y="{Y(yv) - 5:.1f}">{lab}</text>')
    labs = []
    for s in series:
        pts = [(x, y) for x, y in s["pts"] if y is not None]
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f} {Y(y):.1f}" for i, (x, y) in enumerate(pts))
        da = ' stroke-dasharray="6 4"' if s.get("dash") else ""
        o.append(f'<path d="{d}" fill="none" stroke="{s["col"]}" stroke-width="2"{da} stroke-linejoin="round"/>')
        for x, y in pts:
            o.append(f'<circle class="pt" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" fill="{s["col"]}"><title>{s["name"]}, {x:,}: {s.get("tip", yfmt)(y)}</title></circle>')
        if endlab:
            labs.append([Y(pts[-1][1]), X(pts[-1][0]), s])
    labs.sort(key=lambda a: a[0])
    for i in range(1, len(labs)):
        if labs[i][0] - labs[i - 1][0] < 13:
            labs[i][0] = labs[i - 1][0] + 13
    for yy, xx, s in labs:
        o.append(f'<text x="{xx + 8:.1f}" y="{yy + 4:.1f}" class="lab" style="fill:var(--fg)">{s.get("short", s["name"])}</text>')
    o.append("</svg>")
    return "".join(o)


def forest(rows, aria, w=640):
    """rows: [(metric label, range r, fmt, [(series name, colour, (m, lo, hi))...])] -> one panel per metric."""
    L, R, rowh = 150, 48, 22
    h = 10 + sum(len(r[3]) * rowh + 26 for r in rows)
    pw = w - L - R
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{aria}">']
    y = 8
    for lab, r, fmt, items in rows:
        X = lambda v: L + (v + r) / (2 * r) * pw
        top, bot = y, y + len(items) * rowh
        o.append(f'<text x="0" y="{(top + bot) / 2 + 4:.1f}" class="lab" style="fill:var(--fg)">{lab}</text>')
        o.append(f'<line class="axis" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{top}" y2="{bot}"/>')
        for t in (-r, -r / 2, r / 2, r):
            o.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{bot}"/>')
        for t in (-r, 0, r):
            o.append(f'<text x="{X(t):.1f}" y="{bot + 14}" text-anchor="middle">{fmt(t)}</text>')
        for k, (nm, col, (m, lo, hi)) in enumerate(items):
            yy = top + k * rowh + rowh / 2
            c = lambda v: max(L, min(L + pw, X(v)))
            o.append(f'<line x1="{c(lo):.1f}" x2="{c(hi):.1f}" y1="{yy}" y2="{yy}" stroke="{col}" stroke-width="2"/>'
                     f'<circle class="pt" cx="{c(m):.1f}" cy="{yy}" r="5" fill="{col}"><title>{lab}, {nm}: {fmt(m)} [{fmt(lo)}, {fmt(hi)}]</title></circle>')
        y = bot + 26
    o.append("</svg>")
    return "".join(o)


def hbars(groups, series, xmax, fmt, aria, w=640, bh=12):
    """groups: [(label, [values per series])]; series: [(name, colour)]"""
    L, R = 210, 60
    gh = len(series) * (bh + 2) + 14
    h = len(groups) * gh + 8
    pw = w - L - R
    X = lambda v: L + v / xmax * pw
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{aria}">']
    for g, (lab, vals) in enumerate(groups):
        y0 = 4 + g * gh
        o.append(f'<text x="0" y="{y0 + len(series) * (bh + 2) / 2 + 4:.1f}" class="lab" style="fill:var(--fg)">{lab}</text>')
        for k, ((nm, col), v) in enumerate(zip(series, vals)):
            yy = y0 + k * (bh + 2)
            o.append(f'<rect x="{L}" y="{yy}" width="{max(1, X(v) - L):.1f}" height="{bh}" rx="3" fill="{col}"><title>{lab}, {nm}: {fmt(v)}</title></rect>'
                     f'<text x="{X(v) + 5:.1f}" y="{yy + bh - 2}">{fmt(v)}</text>')
    o.append("</svg>")
    return "".join(o)


def table(head, rows, small=True, cls=None):
    th = "".join(f"<th>{x}</th>" for x in head)
    body = []
    for i, r in enumerate(rows):
        c = f' class="{cls[i]}"' if cls and cls[i] else ""
        body.append(f"<tr{c}>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>")
    return f'<div class="tbl{" small" if small else ""}"><table><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


BASE, OURS, C3 = "var(--base)", "var(--ours)", "var(--c3)"
TWO, W01, CLIPT = "mixed_wsched_cont_checkpoint-500", "mixed_win01_cont_checkpoint-700", "mixed_win01_orm_cont_checkpoint-700"
S1, S2 = "mixed_b512_win01_checkpoint-300", "mixed_b512_win01_s2_checkpoint-300"
F1, F2 = "mixed_b512_win01_ncfinal_checkpoint-300", "mixed_b512_win01_ncfinal_s2_checkpoint-300"
B10, B50 = "base_10steps", "base_50steps"
g = lambda run, k: M[run].get(k)

# ---------------------------------------------------------------- section: sampling steps
ST = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 50]
brun = {s: f"base_s{s}" for s in (1, 2, 3, 4, 5, 6, 8, 15)} | {10: B10, 20: "base_20steps", 50: B50}
orun = {s: f"cont1000_s{s}" for s in (1, 2, 3, 4, 5, 6, 8, 15)} | {10: TWO}
ocr_chart = line_chart(
    [{"name": "Base SD1.5", "short": "Base", "col": BASE, "pts": [(s, g(brun[s], "ocr")) for s in ST]},
     {"name": "Ours (1,000 training epochs)", "short": "Ours", "col": OURS, "pts": [(s, g(orun[s], "ocr")) for s in ST if s in orun]}],
    ST, 0, 0.4, [0, 0.1, 0.2, 0.3, 0.4], lambda v: f"{v:.1f}", "sampling steps per image (log scale)",
    "OCR against number of sampling steps for base and our model", xlog=True, ref=(g(B50, "ocr"), "base, 50 sampling steps"))
vqa_chart = line_chart(
    [{"name": "Base SD1.5", "short": "Base", "col": BASE, "pts": [(s, g(brun[s], "vqa_a")) for s in ST]},
     {"name": "Ours (1,000 training epochs)", "short": "Ours", "col": OURS, "pts": [(s, g(orun[s], "vqa_a")) for s in ST if s in orun]}],
    ST, 0, 0.7, [0, 0.2, 0.4, 0.6], lambda v: f"{v:.1f}", "sampling steps per image (log scale)",
    "VQAScore on alignment prompts against number of sampling steps", xlog=True, ref=(g(B50, "vqa_a"), "base, 50 sampling steps"),
)
steps_rows = []
for s in (1, 2, 3, 4, 5, 6, 8, 10, 15):
    p = PR[f"steps{s}"]
    steps_rows.append([s, f3(g(brun[s], "ocr")), f'{f3(g(orun[s], "ocr"))} {sig(p["ocr"])}', pct(g(brun[s], "exact")),
                       f'{pct(g(orun[s], "exact"))} {sig(p["exact"], pp=True)}', f3(g(brun[s], "pick_a")),
                       f'{f3(g(orun[s], "pick_a"))} {sig(p["pick_a"], "{:+.4f}")}', f3(g(brun[s], "vqa_a")),
                       f'{f3(g(orun[s], "vqa_a"))} {sig(p["vqa_a"])}'])
steps_rows.append(["50 (base only)", f3(g(B50, "ocr")), "", pct(g(B50, "exact")), "", f3(g(B50, "pick_a")), "", f3(g(B50, "vqa_a")), ""])
steps_tbl = table(["Sampling steps per image", "OCR base", "OCR ours", "Exact base", "Exact ours", "Align PickScore base", "ours",
                   "VQAScore align base", "ours"], steps_rows, cls=[None] * 9 + ["sep"])

# ---------------------------------------------------------------- section: progress during training
def ck(run_by_ep, key):
    return [(e, g(r, key)) for e, r in run_by_ep]


two10 = [(300, "mixed_long_win23_wsched_checkpoint-300"), (500, "mixed_long_win23_wsched_checkpoint-500")] + \
        [(500 + n, f"mixed_wsched_cont_checkpoint-{n}") for n in (100, 200, 300, 400, 500)]
two15 = [(300, "ck15_e300"), (500, "wsched500_s15")] + [(e, f"ck15_e{e}") for e in (600, 700, 800, 900)] + [(1000, "cont1000_s15")]
w01 = [(300, S1)] + [(300 + n, f"mixed_win01_cont_checkpoint-{n}") for n in (200, 300, 400, 500, 600, 700)]
w23 = [(300, "mixed_long_win23_wsched_checkpoint-300"), (500, "mixed_long_win23_wsched_checkpoint-500")] + \
      [(500 + n, f"mixed_win23_cont_checkpoint-{n}") for n in (100, 200, 300, 400, 500)]
EP = [300, 500, 600, 700, 800, 900, 1000]
prog_series = lambda key: [
    {"name": "Trained denoising steps 0–1 throughout", "short": "trained 0–1", "col": OURS, "pts": ck(w01, key)},
    {"name": "Two-phase (trained denoising steps 2–3, then 0–1 from training epoch 500)", "short": "two-phase", "col": C3, "pts": ck(two10, key)},
    {"name": "Trained denoising steps 2–3 throughout", "short": "trained 2–3", "col": BASE, "pts": ck(w23, key)}]
prog_ocr = line_chart(prog_series("ocr"), EP, 0, 0.4, [0, 0.1, 0.2, 0.3, 0.4], lambda v: f"{v:.1f}", "training epochs (1 epoch = 512 images = 1 training step)",
                      "OCR of images made with 10 sampling steps, against training epochs, for three choices of trained denoising steps",
                      ref=(g(B50, "ocr"), "base, 50 sampling steps"))
prog_ex = line_chart(prog_series("exact"), EP, 0, 0.12, [0, 0.04, 0.08, 0.12], lambda v: f"{100 * v:.0f}%", "training epochs",
                     "Exact-match rate of images made with 10 sampling steps, against training epochs", ref=(g(B50, "exact"), "base, 50 sampling steps"))
prog15 = line_chart([{"name": "Two-phase, images with 15 sampling steps", "short": "15 sampling steps", "col": C3, "dash": True, "pts": ck(two15, "ocr")},
                     {"name": "Two-phase, images with 10 sampling steps", "short": "10 sampling steps", "col": C3, "pts": ck(two10, "ocr")}],
                    EP, 0, 0.4, [0, 0.1, 0.2, 0.3, 0.4], lambda v: f"{v:.1f}", "training epochs",
                    "Two-phase model OCR at 10 and 15 sampling steps against training epochs", ref=(g(B50, "ocr"), "base, 50 sampling steps"))

# ---------------------------------------------------------------- section: seeds + final-image term
def row_runs(label, run, ref=None, keys=("ocr", "exact", "pick_a", "pick_t", "vqa_a", "vqa_t")):
    out = [label]
    for k in keys:
        v = g(run, k)
        s = pct(v) if k == "exact" else (f"{v:.4f}" if k.startswith("pick") else f3(v))
        if ref:
            p = PR[ref][k]
            s += " " + sig(p, "{:+.4f}" if k.startswith("pick") else "{:+.3f}", pp=(k == "exact"))
        out.append(s)
    return out


HEAD6 = ["", "OCR", "Exact", "Align PickScore", "Text PickScore", "VQAScore align", "VQAScore text"]
seed_tbl = table(HEAD6, [row_runs("Base, 10 sampling steps", B10), row_runs("Seed 1 (vs base 10)", S1, "s1_win01_vs_base"),
                         row_runs("Seed 2 (vs base 10)", S2, "s2_win01_vs_base"), row_runs("Seed 2 minus seed 1", S2, "s2_win01"),
                         row_runs("Base, 50 sampling steps", B50)], cls=[None, "ours", "ours", None, "sep"])
FMT3 = lambda v: f"{v:+.3f}".replace("-", "−")
FMT4 = lambda v: f"{v:+.4f}".replace("-", "−")
FMTP = lambda v: f"{100 * v:+.1f}".replace("-", "−") + " pp"
ncf_forest = forest([
    ("OCR", 0.08, FMT3, [("seed 1", OURS, PR["ncf_s1"]["ocr"]), ("seed 2", C3, PR["ncf_s2"]["ocr"])]),
    ("Exact match", 0.04, FMTP, [("seed 1", OURS, PR["ncf_s1"]["exact"]), ("seed 2", C3, PR["ncf_s2"]["exact"])]),
    ("Align PickScore", 0.006, FMT4, [("seed 1", OURS, PR["ncf_s1"]["pick_a"]), ("seed 2", C3, PR["ncf_s2"]["pick_a"])]),
    ("Text PickScore", 0.008, FMT4, [("seed 1", OURS, PR["ncf_s1"]["pick_t"]), ("seed 2", C3, PR["ncf_s2"]["pick_t"])]),
    ("VQAScore align", 0.06, FMT3, [("seed 1", OURS, PR["ncf_s1"]["vqa_a"]), ("seed 2", C3, PR["ncf_s2"]["vqa_a"])]),
    ("VQAScore text", 0.08, FMT3, [("seed 1", OURS, PR["ncf_s1"]["vqa_t"]), ("seed 2", C3, PR["ncf_s2"]["vqa_t"])]),
], "Effect of adding the final-image NoisyCLIP term, with 95% intervals, for two training seeds")
ncf_tbl = table(HEAD6, [row_runs("Seed 1: trained denoising steps 0–1", S1), row_runs("Seed 1: + final-image term", F1, "ncf_s1"),
                        row_runs("Seed 2: trained denoising steps 0–1", S2), row_runs("Seed 2: + final-image term", F2, "ncf_s2")],
                cls=[None, None, "sep", None])

# ---------------------------------------------------------------- section: judges
orm_tbl = table(HEAD6, [row_runs("Seed 1: NoisyCLIP on Φ(x̂₀) (reference)", S1), row_runs("Seed 1: CLIP-L on the final image", "mixed_b512_win01_orm_checkpoint-300", "orm300_s1"),
                         row_runs("Seed 2: NoisyCLIP on Φ(x̂₀) (reference)", S2), row_runs("Seed 2: CLIP-L on the final image", "mixed_b512_win01_orm_s2_checkpoint-300", "orm300_s2")],
                cls=["ours", None, "ours sep", None])
BR = "mixed_b512_win01_branch_checkpoint-300"
branch_tbl = table(HEAD6, [row_runs("Base, 10 sampling steps", B10), row_runs("Trained denoising steps 0–1 (reference)", S1),
                           row_runs("Branching (vs reference)", BR, "branch_s1")], cls=[None, "ours", None])
twin_tbl = table(HEAD6 + ["Subtle-negative acc."],
                 [row_runs("Base, 10 sampling steps", B10, keys=("ocr", "exact", "pick_a", "pick_t", "vqa_a", "vqa_t", "neg")),
                  row_runs("Base, 50 sampling steps", B50, keys=("ocr", "exact", "pick_a", "pick_t", "vqa_a", "vqa_t", "neg")),
                  row_runs("NoisyCLIP twin (reference)", W01, keys=("ocr", "exact", "pick_a", "pick_t", "vqa_a", "vqa_t", "neg")),
                  row_runs("CLIP-L twin", CLIPT, "twin1000", keys=("ocr", "exact", "pick_a", "pick_t", "vqa_a", "vqa_t"))
                  + [f'{g(CLIPT, "neg"):.3f} <span class="neg">−0.017*</span>']],
                 cls=[None, "sep", "ours", None])
RB = json.load(open(os.path.join(ROOT, "logs/ocr_robustness/v5_cliptwin/summary.json")))["metrics"]
rb = lambda m, k: RB[m][k]["mean"]
RS = [("Base, 50 sampling steps", BASE), ("NoisyCLIP twin", OURS), ("CLIP-L twin", C3)]
RM = ["base_50", "nc1000_10", "clip1000_10"]
rob_exact = hbars([(lab, [rb(m, k) for m in RM]) for lab, k in [
    ("PaddleOCR: a line = the word", "line_exact"), ("TrOCR reads the word", "trocr_exact"), ("EasyOCR: a line = the word", "easy_line_exact")]],
    RS, 0.14, lambda v: f"{100 * v:.1f}%", "Exact-word rates from three readers")
rob_part = hbars([(lab, [rb(m, k) for m in RM]) for lab, k in [
    ("PaddleOCR, no partial-word credit", "strict"), ("EasyOCR, no partial-word credit", "easy_strict"), ("TrOCR reading score", "trocr_score")]],
    RS, 0.7, lambda v: f"{v:.3f}", "Partial-credit scores from three readers")

# ---------------------------------------------------------------- section: warm-up
warm_tbl = table(HEAD6, [row_runs("Fixed 50 / 80 from the start (reference)", W01),
                         row_runs("Warm-up: 100 / 40 → 50 / 80 over 60 training epochs", "mixed_win01_wsched1000_checkpoint-1000", "warmup1000")],
                 cls=["ours", None])

# ---------------------------------------------------------------- section: is the gain real
eq_ocr = hbars([("OCR (text prompts)", [0.106, 0.168, 0.340, 0.411, 0.464])],
               [("Base, 1 image", BASE), ("Base, best of 10 (NoisyCLIP picks)", "var(--w3)"), ("Ours, 1 image", OURS),
                ("Ours, best of 10", "var(--w0)"), ("Base, perfect picker of 10", C3)], 0.5, lambda v: f"{v:.3f}",
               "Equal compute: one image from our model versus base best of ten")
TD = {}
for line in open(os.path.join(ROOT, "logs/traj_divergence/v1/summary.txt")):
    p = line.split()
    if len(p) > 3 and p[1] == "all":
        TD[p[0]] = [float(x.split("|")[0]) for x in p[2:12]]
WCOL = {"win01": "var(--w0)", "win12": "var(--w1)", "win23": "var(--w2)", "win34": "var(--w3)", "win45": "var(--w4)"}
WLAB = {"win01": "trained 0–1", "win12": "trained 1–2", "win23": "trained 2–3", "win34": "trained 3–4", "win45": "trained 4–5"}
td_chart = line_chart([{"name": f"{WLAB[k]} (denoising steps), 300 training epochs", "short": WLAB[k], "col": WCOL[k], "pts": list(zip(range(10), TD[k]))} for k in WCOL],
                      list(range(10)), 0, 0.4, [0, 0.1, 0.2, 0.3, 0.4], lambda v: f"{v:.1f}", "denoising step k (x̂₀ after it; 10 sampling steps)",
                      "How much each trained model changes x̂₀ compared with changing the seed, after each denoising step")

# ---------------------------------------------------------------- section: seed picking, NoisyOCR
PA = [21.1, 28.9, 41.4, 50.0, 60.9, 70.3, 77.3, 90.6]
PT = [15.6, 27.3, 50.0, 54.7, 68.8, 77.3, 86.7, 95.3]
pick_chart = line_chart([{"name": "Alignment prompts", "short": "Alignment", "col": OURS, "pts": list(zip(range(1, 9), [v / 100 for v in PA]))},
                         {"name": "Text prompts", "short": "Text", "col": C3, "pts": list(zip(range(1, 9), [v / 100 for v in PT]))}],
                        list(range(1, 9)), 0, 1, [0, 0.25, 0.5, 0.75, 1], lambda v: f"{100 * v:.0f}%", "denoising step k (of 10 sampling steps)",
                        "How often NoisyCLIP's pick after each denoising step equals its pick after the last denoising step", ref=(0.1, "chance (10 seeds)"))
NO = {"NoisyCLIP on Φ(x̂₀)": [0.02, 0.09, 0.10, 0.13, 0.16, 0.20, 0.20, 0.21, 0.20],
      "Probe on UNet features": [0.08, 0.13, 0.15, 0.20, 0.20, 0.19, 0.18, 0.15, 0.12],
      "CNN on x̂₀ (32×32)": [0.02, 0.12, 0.10, 0.09, 0.08, 0.09, 0.11, 0.10, 0.09]}
no_chart = line_chart([{"name": k, "short": s, "col": c, "pts": list(zip(range(9), v))} for (k, v), s, c in
                       zip(NO.items(), ["NoisyCLIP", "Probe", "CNN"], [OURS, C3, BASE])],
                      list(range(9)), 0, 0.4, [0, 0.1, 0.2, 0.3, 0.4], lambda v: f"{v:.1f}", "denoising step k (of 10 sampling steps)",
                      "Within-prompt correlation of three cheap predictors with the final OCR, per denoising step",
                      ref=(0.3, "bar for a useful process reward"))


def fig(cap, body, leg=None, note=""):
    n = f'<p class="note">{note}</p>' if note else ""
    return f"<figure><figcaption>{cap}</figcaption>{legend(leg) if leg else ''}{body}{n}</figure>"


def verdict(chip, text, ok=True):
    return f'<div class="verdict{"" if ok else " no"}"><span class="chip {"ok" if ok else "no"}">{chip}</span><div>{text}</div></div>'


def did(text):
    """Short 'what I did' box at the top of a section (the presenter then walks through the figures)."""
    return f'<div class="did"><span class="tag">What I did</span><p>{text}</p></div>'


def gathered(text, ok=True):
    """'What I gathered' box closing a section."""
    return f'<div class="gathered{"" if ok else " no"}"><span class="tag">What I gathered</span><p>{text}</p></div>'


def h2(n, title):
    return f'<h2><span class="num">{n}</span>{title}</h2>'


L2 = [("Base SD1.5", BASE, False), ("Ours, 1,000 training epochs", OURS, False)]
LW = [("Trained denoising steps 0–1 throughout", OURS, False), ("Two-phase: trained 2–3, then 0–1 from training epoch 500", C3, False), ("Trained denoising steps 2–3 throughout", BASE, False)]

# ---------------------------------------------------------------- page
CONTENT = f"""<div class="wrap">
<header>
  <p class="eyebrow">30 November – 7 December 2026</p>
  <h1>BRPO · NoisyCLIP</h1>
  <nav aria-label="Sections"><a href="#defs">1 Steps, rollouts, epochs</a><a href="#glance">2 At a glance</a><a href="#setup">3 Setup</a><a href="#phi">4 Φ map</a><a href="#steps">5 Sampling steps</a><a href="#progress">6 Training progress</a><a href="#seed2">7 Second seeds</a><a href="#judge">8 Judge</a><a href="#ncfinal">9 Final-image term</a><a href="#warmup">10 Warm-up</a><a href="#real">11 Is it real?</a><a href="#pick">12 Seed picking</a><a href="#edit">13 Editing</a><a href="#noisyocr">14 NoisyOCR</a><a href="#branch">15 Branching</a><a href="#status">16 Status &amp; next</a><a href="#refs">References</a></nav>
</header>

<section id="defs">
  {h2(1, "Steps, rollouts and epochs: what each word means")}
  {did("I wrote down the vocabulary used in the rest of the report. Four numbers describe a training run and three of them are called “steps”, so from here on every step is named: <b>sampling steps</b> (how many UNet calls make one image), <b>denoising step k</b> (which of those calls) and <b>training epochs</b> (optimizer updates). I also compare each term with Flow-GRPO and explain why only denoising steps 0–1 are random.")}
  <figure><figcaption>How the numbers nest: one training epoch, one prompt's group, one rollout</figcaption>
  <svg viewBox="0 0 720 346" role="img" aria-label="One training epoch: 64 prompts, each with a group of 8 rollouts from the same start noise; each rollout is 10 sampling steps, denoising steps 0 to 9, of which 0 and 1 are random and trained">
  <rect x="1" y="1" width="718" height="342" rx="8" fill="none" stroke="var(--c3)" stroke-width="1.5"/>
  <text x="14" y="22" class="lab" style="fill:var(--c3)">1 training epoch = 1 training step (one optimizer update of the LoRA)</text>
  <text x="14" y="40">= 64 prompts × 8 rollouts = 512 rollouts (images), each made with 10 sampling steps</text>
  <rect x="14" y="54" width="692" height="232" rx="6" fill="none" stroke="var(--line)"/>
  <text x="26" y="74" class="lab" style="fill:var(--fg)">One prompt: its group of 8 rollouts, all from the same start noise z_T</text>
  <text x="150" y="88">denoising step k →</text>
  <text x="165.0" y="102" text-anchor="middle" class="lab">0</text><text x="198.0" y="102" text-anchor="middle" class="lab">1</text><text x="231.0" y="102" text-anchor="middle" class="lab">2</text><text x="264.0" y="102" text-anchor="middle" class="lab">3</text><text x="297.0" y="102" text-anchor="middle" class="lab">4</text><text x="330.0" y="102" text-anchor="middle" class="lab">5</text><text x="363.0" y="102" text-anchor="middle" class="lab">6</text><text x="396.0" y="102" text-anchor="middle" class="lab">7</text><text x="429.0" y="102" text-anchor="middle" class="lab">8</text><text x="462.0" y="102" text-anchor="middle" class="lab">9</text>
  <text x="140" y="120" text-anchor="end">rollout 1</text><rect x="150" y="108" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="183" y="108" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="216" y="108" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="249" y="108" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="282" y="108" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="315" y="108" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="348" y="108" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="381" y="108" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="414" y="108" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="447" y="108" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><path d="M482 116 h14" stroke="var(--muted)" stroke-width="1.5"/><text x="502" y="120">image 1</text><text x="140" y="141" text-anchor="end">rollout 2</text><rect x="150" y="129" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="183" y="129" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="216" y="129" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="249" y="129" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="282" y="129" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="315" y="129" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="348" y="129" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="381" y="129" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="414" y="129" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="447" y="129" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><path d="M482 137 h14" stroke="var(--muted)" stroke-width="1.5"/><text x="502" y="141">image 2</text><text x="140" y="162" text-anchor="end">rollout 3</text><rect x="150" y="150" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="183" y="150" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="216" y="150" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="249" y="150" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="282" y="150" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="315" y="150" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="348" y="150" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="381" y="150" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="414" y="150" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="447" y="150" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><path d="M482 158 h14" stroke="var(--muted)" stroke-width="1.5"/><text x="502" y="162">image 3</text><text x="140" y="183" text-anchor="end">rollout 4</text><rect x="150" y="171" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="183" y="171" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="216" y="171" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="249" y="171" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="282" y="171" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="315" y="171" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="348" y="171" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="381" y="171" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="414" y="171" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="447" y="171" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><path d="M482 179 h14" stroke="var(--muted)" stroke-width="1.5"/><text x="502" y="183">image 4</text><text x="140" y="204" text-anchor="end">rollout 5</text><rect x="150" y="192" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="183" y="192" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="216" y="192" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="249" y="192" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="282" y="192" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="315" y="192" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="348" y="192" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="381" y="192" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="414" y="192" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="447" y="192" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><path d="M482 200 h14" stroke="var(--muted)" stroke-width="1.5"/><text x="502" y="204">image 5</text><text x="140" y="225" text-anchor="end">rollout 6</text><rect x="150" y="213" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="183" y="213" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="216" y="213" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="249" y="213" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="282" y="213" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="315" y="213" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="348" y="213" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="381" y="213" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="414" y="213" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="447" y="213" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><path d="M482 221 h14" stroke="var(--muted)" stroke-width="1.5"/><text x="502" y="225">image 6</text><text x="140" y="246" text-anchor="end">rollout 7</text><rect x="150" y="234" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="183" y="234" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="216" y="234" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="249" y="234" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="282" y="234" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="315" y="234" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="348" y="234" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="381" y="234" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="414" y="234" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="447" y="234" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><path d="M482 242 h14" stroke="var(--muted)" stroke-width="1.5"/><text x="502" y="246">image 7</text><text x="140" y="267" text-anchor="end">rollout 8</text><rect x="150" y="255" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="183" y="255" width="30" height="16" rx="3" fill="var(--ours)"/><rect x="216" y="255" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="249" y="255" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="282" y="255" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="315" y="255" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="348" y="255" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="381" y="255" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="414" y="255" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><rect x="447" y="255" width="30" height="16" rx="3" fill="var(--chip)" stroke="var(--line)"/><path d="M482 263 h14" stroke="var(--muted)" stroke-width="1.5"/><text x="502" y="267">image 8</text>
  <rect x="150" y="284" width="14" height="10" rx="2" fill="var(--ours)"/><text x="170" y="293">random (η = 1): different draw in each rollout, receives the gradient</text>
  <rect x="150" y="302" width="14" height="10" rx="2" fill="var(--chip)" stroke="var(--line)"/><text x="170" y="311">deterministic (η = 0), not trained</text>
  <text x="14" y="332">Each row = 1 rollout = 1 image = 10 sampling steps (cells). GRPO compares the 8 images.</text>
</svg>
  </figure>
  {table(["Word", "What it counts", "Ours", "Flow-GRPO [11]"], [
    ["<b>Rollout</b>", "One whole generated image, from noise to picture. Not a step", "–", "–"],
    ["<b>Group size</b>", "Rollouts (images) per prompt that GRPO compares", "8", "24"],
    ["<b>Rollouts per training epoch</b>", "Images generated and scored before one update", "64 prompts × 8 = 512", "–"],
    ["<b>Sampling steps</b>", "How many UNet calls make <i>one</i> image", "10 in training; 1–50 at evaluation", "10 in training; 40 at evaluation"],
    ["<b>Denoising step k</b>", "Which of those calls (position inside one image)", "0 … 9; trained: 0–1", "all trained"],
    ["<b>Training epoch</b> (= training step)", "One optimizer update of the LoRA, after 512 rollouts", "300–1,000", "–"]])}
  <dl class="kv">
    <dt>Sampling steps = denoising steps</dt><dd>They are the <b>same UNet calls</b>, named two ways. “Sampling steps” is the <b>count</b> (“this image was made with 10 sampling steps”: how fast). “Denoising step k” is the <b>index</b> of one of them (“denoising step 0 is the first call”: which one). Like “a 10-page document” and “page 3”. The index depends on the count: with 10 sampling steps, denoising step 0 is at timestep t = 901; with 50 sampling steps it is at t = 981.</dd>
    <dt>Rollouts are not steps</dt><dd>A rollout is a whole image; sampling steps are the UNet calls inside it. They multiply: 1 training epoch = 512 rollouts × 10 sampling steps = 5,120 UNet calls. More rollouts per prompt give GRPO more images to compare; fewer sampling steps make each image faster.</dd>
    <dt>Training ≠ generation</dt><dd>Every training rollout uses 10 sampling steps (as in Flow-GRPO, which trains with 10 and evaluates with 40). The finished model can then generate with any number of sampling steps: section <a href="#steps">5</a> uses 1 to 50.</dd>
    <dt>Example</dt><dd>“Trained denoising steps 0–1 for 300 training epochs, evaluated with 4 sampling steps” = the LoRA was updated 300 times, each time from 512 rollouts of 10 sampling steps, with the gradient coming from denoising steps 0 and 1 only; the finished model then makes each test image with 4 UNet calls.</dd>
  </dl>
  <h3>Why are denoising steps 0–1 random?</h3>
  <dl class="kv">
    <dt>1 · A probability for GRPO</dt><dd>A deterministic DDIM step (η = 0) maps z<sub>t</sub> to exactly one z<sub>t−1</sub>: there is no probability, so no policy gradient. With η = 1 the step is a Gaussian, z<sub>t−1</sub> ~ 𝒩(μ<sub>θ</sub>(z<sub>t</sub>), σ<sub>t</sub>²I), with a closed-form log π<sub>θ</sub>. The update makes the draws that led to high reward more likely. Flow-GRPO does the same by turning its deterministic ODE sampler into an SDE (its Sec. 4, “From ODE to SDE”).</dd>
    <dt>2 · Differences to compare</dt><dd>The 8 rollouts of a prompt start from the <b>same</b> noise z<sub>T</sub>. If every denoising step were deterministic, all 8 images would be identical and every advantage zero. The random draws at denoising steps 0–1 make them differ, so GRPO has better and worse images of the same prompt (exploration).</dd>
    <dt>Not a new seed</dt><dd>A new seed changes z<sub>T</sub> and the whole image. Our 8 rollouts differ only in two draws, so they are variations of the same image (section <a href="#real">11</a>c: training moves the image 17–34% as much as a new seed).</dd>
    <dt>Not extra noise</dt><dd>A random denoising step still removes noise on average (its mean is the normal denoising update); η = 1 is the standard stochastic (DDPM-style) sampler. It is used only in training: every evaluation image is deterministic (η = 0).</dd>
    <dt>Why only two, and why 0–1</dt><dd>Only random denoising steps have a probability, so only they can be trained. Two keep the cost low and make clear which choices caused the differences. Flow-GRPO makes every denoising step random; restricting it to a window is closer to later work (DanceGRPO [12]). Denoising steps 0–1 are where layout and the text region form, and they gave the best OCR in the window ablation (0.188 vs 0.135 for 2–3 after 300 training epochs).</dd>
  </dl>
  {gathered("Sampling steps and denoising steps are the same UNet calls (count vs position); rollouts are whole images and training epochs are updates. The noise at denoising steps 0–1 is not something extra added to the image: it is what gives GRPO a probability to differentiate and makes the 8 rollouts of a prompt differ so they can be compared.")}
</section>

<section id="glance">
  {h2(2, "At a glance")}
  {did("This week I finished the comparisons that decide the final recipe (judge, trained denoising steps, final-image term, reward warm-up), ran second seeds, and checked whether the gain is real (equal compute, robustness, inference cost). The four numbers below are the headline; the cards say what each result changes.")}
  <div class="kpis">
    <div class="kpi"><b>4 sampling steps</b><span>per image are enough for our model to beat base SD1.5 with 50 sampling steps on OCR (0.226 vs 0.181) and VQAScore (0.593 vs 0.564)</span></div>
    <div class="kpi"><b>8.5× faster</b><span>4 instead of 50 sampling steps, 8.9× less energy per image (H200). Our LoRA costs nothing extra</span></div>
    <div class="kpi"><b>2 / 2 seeds</b><span>Trained denoising steps 0–1, 300 training epochs: OCR +0.086* and +0.127* over base, both evaluated with 10 sampling steps</span></div>
    <div class="kpi"><b>9.7% vs 6.1%</b><span>Exact words: NoisyCLIP judge vs CLIP-L-on-the-final-image judge after 1,000 training epochs (better alignment too)</span></div>
  </div>
  <h3>What we learned, and what it changes</h3>
  <div class="rows">
    {verdict("Keep", "<b>NoisyCLIP stays the judge.</b> The CLIP-L final-image twin reads more letters but writes fewer whole words and loses all its alignment gain; with a second seed its 300-epoch OCR advantage disappears and the alignment loss stays (section <a href='#judge'>8</a>).")}
    {verdict("Keep", "<b>Train denoising steps 0–1 from training epoch 0.</b> Which denoising steps are trained is the main lever; the second seed reproduces it; after training epoch 500 the gain comes from switching to denoising steps 0–1, not from more training epochs (sections <a href='#progress'>6</a>, <a href='#seed2'>7</a>).")}
    {verdict("Dropped", "<b>NoisyCLIP on the final image as a 5th term:</b> its seed-1 gain did not reproduce with seed 2 (OCR −0.055*, PickScore −0.002*). Left out of the final recipe (section <a href='#ncfinal'>9</a>).", ok=False)}
    {verdict("Dropped", "<b>Branching GRPO</b> (separate credit for denoising steps 0 and 1) is worse than plain trained denoising steps 0–1: OCR −0.032*, alignment PickScore −0.004* (section <a href='#branch'>15</a>).", ok=False)}
    {verdict("Drop", "<b>Reward-weight warm-up</b> does not help at 1,000 training epochs (exact 3.0% vs 9.7%*) (section <a href='#warmup'>10</a>).", ok=False)}
    {verdict("Negative", "<b>NoisyOCR</b>: no cheap predictor reads the final OCR from the noisy latent after early denoising steps (best 0.26 vs a 0.3 bar). OCR on the final image stays the text reward (section <a href='#noisyocr'>14</a>).", ok=False)}
  </div>
</section>

<section id="setup">
  {h2(3, "Setup (unchanged)")}
  {did("Nothing in the training setup changed this week. This is the recipe every run below starts from, the evaluation protocol, and the list of runs named in the report, so each comparison can be read as “this recipe, with one thing changed”.")}
  {DIAGRAM}
  <dl class="kv">
    <dt>Model</dt><dd>SD1.5 + LoRA rank 32 on the UNet attention (the only trained weights); DDIM; guidance 7.5</dd>
    <dt>Training</dt><dd>Every rollout uses 10 sampling steps (denoising steps 0–9); 2 of them are trained denoising steps (η = 1); 8 rollouts per prompt × 64 prompts = 512 rollouts = 1 training epoch = 1 training step (optimizer update); lr 3·10⁻⁴; KL β 0.01; one H200, ~110 s per training epoch</dd>
    <dt>Reward</dt><dd>50 × NoisyCLIP(Φ(x̂₀)) (section <a href="#phi">4</a>) averaged after denoising steps 3, 5, 7, 9 + 80 × OCR of the final image (text prompts only)</dd>
    <dt>Evaluation</dt><dd>Images made with 10 sampling steps unless a number of sampling steps is given. Held-out prompts: 128 GenAI-Bench + 128 text prompts × 8 images, seed 2024, deterministic sampler, same seeds for every model (paired). * = 95% bootstrap CI over prompts excludes 0; grey = not significant</dd>
  </dl>
  <h3>Runs named in this report</h3>
  {table(["Name", "Trained denoising steps", "Alignment judge", "Training epochs", "Status"], [
    ["Trained 0–1, 300 training epochs", "0–1", "NoisyCLIP", "300", "reference (22 Nov), seed 2 new"],
    ["Trained 0–1 throughout, 1,000 training epochs", "0–1", "NoisyCLIP", "1,000", "reference (27 Nov)"],
    ["Two-phase, 1,000 training epochs (“ours”)", "2–3 for training epochs 0–500, then 0–1", "NoisyCLIP", "1,000", "reference (24 Nov)"],
    ["Trained 2–3 throughout", "2–3", "NoisyCLIP", "1,000", "control (29 Nov)"],
    ["CLIP-L twins (300 / 1,000 training epochs)", "0–1", "CLIP-L on the final image", "300 / 1,000", "new (300: 2 seeds)"],
    ["+ final-image term (2 seeds)", "0–1", "NoisyCLIP + NoisyCLIP on the final image", "300", "new"],
    ["Warm-up, 1,000 training epochs", "0–1", "NoisyCLIP, weights 100/40 → 50/80", "1,000", "new"],
    ["Branching", "0–1, siblings share denoising step 0", "NoisyCLIP", "300", "new"]])}
  {gathered("All comparisons are paired: same held-out prompts, same seeds, same GPU type, images made with 10 sampling steps unless stated, and a difference only counts (*) when its 95% bootstrap interval over prompts excludes 0.")}
</section>

<section id="phi">
  {h2(4, "Φ: the affine map from latent to RGB")}
  {did("I built Φ, the map that lets NoisyCLIP judge an image that is still being denoised without a VAE decode. I fitted a 4→3 affine map by least squares on 32 calibration prompts, applied it to x̂₀ after denoising steps 3, 5, 7 and 9, and averaged NoisyCLIP's score into the alignment reward. Below: the matrix, one pixel worked out, how it was fitted, the code, and what NoisyCLIP actually sees.")}
  <p>NoisyCLIP is an image model and needs RGB pixels. The SD1.5 latent has 4 channels at 64×64, so every latent pixel (4 numbers) is turned into an RGB pixel (3 numbers) by one fixed affine map Φ, fitted once on SD1.5. The same Φ is used at every pixel position, after every denoising step and for every prompt, and it is applied to x̂₀ (the sampler's estimate of the final clean latent), not to the noisy z<sub>t</sub>.</p>

  <h3>The matrix: 12 weights + 3 offsets</h3>
  <div class="tbl"><table>
    <thead><tr><th>Output</th><th>× c<sub>0</sub></th><th>× c<sub>1</sub></th><th>× c<sub>2</sub></th><th>× c<sub>3</sub></th><th>+ offset</th></tr></thead>
    <tbody>
      <tr><td>R</td><td>0.314</td><td>0.167</td><td>−0.162</td><td>−0.219</td><td>−0.058</td></tr>
      <tr><td>G</td><td>0.242</td><td>0.271</td><td>0.177</td><td>−0.303</td><td>−0.117</td></tr>
      <tr><td>B</td><td>0.258</td><td>0.122</td><td>0.224</td><td>−0.542</td><td>−0.199</td></tr>
    </tbody>
  </table></div>
  <p class="math">[R, G, B] = clip<sub>[0,1]</sub>( ( W · [c<sub>0</sub>, c<sub>1</sub>, c<sub>2</sub>, c<sub>3</sub>] + offset + 1 ) / 2 )</p>
  <p class="note">Read a column as “how much this latent channel adds to each colour”: c<sub>0</sub> and c<sub>1</sub> make the pixel brighter, c<sub>3</sub> makes it darker and less blue, c<sub>2</sub> moves it from red towards blue/green.</p>
  {img("phi_channels", "From latent to Φ image: the 4 latent channels of a final latent (after denoising step 9), the 3 colour channels Φ makes from them, the 64×64 result, and the 512×512 VAE decode for comparison", "Four grey latent channels, three grey colour channels, the colour 64 by 64 Phi image and the 512 by 512 VAE image of an armoured warrior")}

  <h3>One pixel, worked out</h3>
  <dl class="kv">
    <dt>Latent pixel</dt><dd>z = (−0.855, 0.228, −0.193, 0.535): position (32, 32) of the warrior's final latent (after denoising step 9)</dd>
    <dt>W · z + offset</dt><dd>(−0.375, −0.459, −0.725)</dd>
    <dt>(· + 1) / 2</dt><dd>RGB = (0.31, 0.27, 0.14): a dark brown</dd>
  </dl>

  <h3>How Φ was obtained</h3>
  <dl class="kv">
    <dt>Data</dt><dd>32 GenAI-Bench calibration prompts (never used for evaluation), base SD1.5 with 50 sampling steps. For each image: its final latent, and its VAE decode average-pooled 8×8 down to 64×64, so every latent pixel has one RGB target</dd>
    <dt>Fit</dt><dd>Ordinary least squares over all (latent pixel, RGB pixel) pairs: [z, 1] · Φ ≈ 2·RGB − 1</dd>
    <dt>Quality</dt><dd>R² = 0.82–0.86 per colour channel</dd>
    <dt>Input: x̂<sub>0</sub>, not z<sub>t</sub></dt><dd>Φ is fitted on clean latents, so we apply it to x̂<sub>0</sub>. Applied to the noisy z<sub>t</sub> (what the NoisyCLIP paper does for SDXL) the score is useless on SD1.5 until late: its correlation with the final CLIP score is negative for the first ~55% of the denoising steps</dd>
    <dt>Alternatives tried</dt><dd>NoisyCLIP's own colour map (made for SDXL latents): Spearman with the final score halfway through a 10-sampling-step rollout 0.09, vs 0.44 with our Φ. A separate Φ re-fitted for each denoising step: no gain (within-prompt Spearman 0.407 → 0.410)</dd>
  </dl>

  <h3>The important code</h3>
<pre><span class="c"># 1 · fit (scripts/phase1_noisyclip.py): z = latent pixels (N,4), y = decoded RGB pixels in [-1, 1] (N,3)</span>
x = torch.cat([z, torch.ones(len(z), 1)], dim=1)       <span class="c"># (N,5): the 4 channels + a constant 1</span>
phi = torch.linalg.lstsq(x, y).solution               <span class="c"># (5,3): 4 rows of weights + 1 row of offsets</span>

<span class="c"># 2 · apply</span>
def project(latents, phi):                            <span class="c"># latents: (B,4,64,64)</span>
    w, b = phi[:4], phi[4]
    rgb = torch.einsum("bchw,cd-&gt;bdhw", latents, w) + b.view(1, 3, 1, 1)
    return ((rgb + 1) / 2).clamp(0, 1)                <span class="c"># (B,3,64,64) in [0,1]</span>

<span class="c"># 3 · reward (flow_grpo/mixed_reward.py): the sampler calls this after every denoising step i</span>
def cb(i, t, x0, zt):                                 <span class="c"># i = denoising step 0..9, x0 = x̂₀ after it</span>
    if i not in {{3, 5, 7, 9}}:
        return
    rgb = project(x0, phi)                            <span class="c"># what NoisyCLIP sees</span>
    e = noisyclip.image(rgb)                          <span class="c"># resize to 224, normalise, image tower, unit length</span>
    scores.append((e * text_emb).sum(-1))             <span class="c"># cosine with the prompt's CLIP-L text embedding</span>
<span class="c"># after the rollout: R_align = mean of the 4 scores (no VAE decode)</span></pre>

  {img("phi_steps", "What NoisyCLIP sees during one 10-sampling-step rollout (η = 1): Φ(x̂₀) after denoising steps 0, 1, 3, 5, 7, 9 with its NoisyCLIP score (rows 1, 3), and the VAE decode of the same x̂₀ for comparison (rows 2, 4; not used in training)", "Two prompts; for denoising steps 0, 1, 3, 5, 7, 9 the 64 by 64 Phi preview with its NoisyCLIP score above the VAE decode of the same estimate", "Prompts are GenAI-Bench training prompts.")}
  {gathered("A 15-number linear map is enough: it reproduces the decoded colours with R² 0.82–0.86, costs about 0.1 of a UNet call per image, and re-fitting it per denoising step gives nothing. The layout is already visible after denoising steps 1–3 and NoisyCLIP's score rises with it. But Φ(x̂₀) is 64×64 and loses small letters, which is why the text reward still needs OCR on the decoded final image.")}
</section>

<section id="steps">
  {h2(5, "How few sampling steps per image? (1 to 50)")}
  {did("I took our two-phase model (1,000 training epochs) and base SD1.5 and generated the same held-out prompts and seeds with 1 to 50 sampling steps (1–5 sampling steps added on 3–4 Dec, 15 on 30 Nov). Training always used 10 sampling steps; only the generation changes here. I also measured time, energy and memory per image on the H200.")}
  <div class="charts">
    {fig("Text: OCR", ocr_chart, L2)}
    {fig("Alignment: VQAScore (Qwen2-VL)", vqa_chart, L2)}
  </div>
  {steps_tbl}
  {img("fewsteps_text", "Text prompts: base vs ours with 4 and 10 sampling steps, and base with 50 sampling steps", "Grid of text-prompt images, same seeds")}
  {img("fewsteps_align", "Alignment prompts, same rows (4, 10, 50 sampling steps)", "Grid of alignment-prompt images, same seeds", "Prompts: 1 “Two joggers running along a misty riverbank at dawn.” · 2 “A chair positioned to the right of a table.” · 3 “There are two bananas in the basket, but no apples.” · 4 “’Tea Time’ painted on a quaint cafe sign.” · 5 “Petals of a blooming rose.” · 6 “An Amaryllis being carefully watered by a person in a sunny garden.”")}
  <h3>What it costs to generate one image (H200, 512 px, VAE decode included)</h3>
  {table(["Sampling steps per image", "Time / image, batch 1", "Energy / image, batch 1", "Time / image, batch 16", "vs 50 sampling steps: time / energy (batch 16)"], [
    ["4", "0.110 s", "31 J", "0.048 s", "8.5× / 8.9× less"], ["6", "0.144 s", "42 J", "0.064 s", "6.4× / 6.7× less"],
    ["10", "0.207 s", "64 J", "0.095 s", "4.3× / 4.4× less"], ["15", "0.292 s", "93 J", "0.134 s", "3.1× / 3.1× less"],
    ["50", "0.875 s", "295 J", "0.409 s", "1×"]])}
  {gathered("With 4 sampling steps our model is already above base with 50 sampling steps on OCR and VQAScore; from 8 sampling steps on, on exact words too. With 1 sampling step both give the same blur (a 1-sampling-step image is made by a single denoising step from pure noise, a jump training never makes). Cost is linear in sampling steps and peak VRAM does not change (2.6 GB at batch 1). Alignment PickScore matches base with 50 sampling steps from 10 sampling steps (0.825 vs 0.826 n.s.) and is above it with 15.")}
</section>

<section id="progress">
  {h2(6, "Progress over training epochs: which denoising steps, or how many training epochs?")}
  {did("To separate “more training” from “training the right denoising steps”, I evaluated every saved checkpoint (every 100 training epochs) of three 1,000-epoch runs: trained denoising steps 0–1 throughout, trained 2–3 throughout (control, finished 29 Nov), and the two-phase run (2–3 until training epoch 500, then 0–1). The two-phase and 2–3 runs are identical up to training epoch 500. Images made with 10 sampling steps, plus 15 sampling steps for the two-phase run.")}
  <div class="charts">
    {fig("OCR at each training epoch (images: 10 sampling steps)", prog_ocr, LW)}
    {fig("Exact matches at each training epoch (images: 10 sampling steps)", prog_ex, LW)}
  </div>
  {fig("Two-phase model at each training epoch, images made with 10 or 15 sampling steps (30 Nov)", prog15, [("Images with 15 sampling steps", C3, True), ("Images with 10 sampling steps", C3, False)])}
  {img("progress_text", "Two-phase model at five training epochs (rows); images made with 10 sampling steps", "Grid of text-prompt images at five training epochs")}
  {gathered("Training denoising steps 2–3 for all 1,000 training epochs stays flat at the level of base with 50 sampling steps (OCR 0.16–0.22). Switching to denoising steps 0–1 at training epoch 500 doubles OCR within 300 training epochs, and training denoising steps 0–1 from training epoch 0 gets there earlier and keeps more exact words (9.7% vs 5.9% at training epoch 1,000). Generating with 15 instead of 10 sampling steps makes every checkpoint a bit better (OCR 0.372 at training epoch 1,000).")}
</section>

<section id="seed2">
  {h2(7, "Second training seeds")}
  {did("I re-ran the main recipe (trained denoising steps 0–1, NoisyCLIP, 300 training epochs) with a second training seed (43 instead of 42), with and without the final-image term, to see whether the gains reproduce. Images made with 10 sampling steps; result 6 Dec. Reference from 26 Nov: two seeds of the two-phase model (1,000 training epochs) differed by 0.066 OCR (0.340 vs 0.274), both far above base with 50 sampling steps.")}
  {seed_tbl}
  {img("seeds_text", "Text prompts, 10 sampling steps: two seeds, with and without the final-image term", "Grid of text-prompt images for two seeds")}
  {gathered("The gain from training denoising steps 0–1 reproduces: OCR +0.086* (seed 1) and +0.127* (seed 2) over base with 10 sampling steps, both at or above base with 50 sampling steps; alignment PickScore +0.006* in both. Seed 1's drop in text-prompt VQAScore does not appear in seed 2 (0.563 vs 0.513), so part of it was seed noise. Seed-to-seed OCR spread is again ~0.04–0.07.")}
</section>

<section id="judge">
  {h2(8, "Process judge vs final-image judge")}
  {did("I trained “twins” that differ only in the alignment judge: NoisyCLIP on Φ(x̂₀) after denoising steps 3, 5, 7, 9 (ours) vs plain CLIP-L on the decoded final image. Both train denoising steps 0–1 with fixed weights 50 / 80 and the same OCR reward. I compared them after 300 training epochs (two seeds) and after 1,000 training epochs, and read the text of the 1,000-epoch twins with three independent OCR models to see what kind of text each one writes. Images made with 10 sampling steps.")}
  <h3>a · After 300 training epochs, two seeds (seed 1: 30 Nov, seed 2: 6 Dec)</h3>
  {orm_tbl}
  <h3>b · After 1,000 training epochs (“twins”, 4 Dec) and a robustness check of the text (6 Dec)</h3>
  {twin_tbl}
  <div class="charts">
    {fig("Whole word read correctly (higher = better)", rob_exact, [(n, c, False) for n, c in RS])}
    {fig("Partial credit: letters right, whole word or not", rob_part, [(n, c, False) for n, c in RS])}
  </div>
  <p class="note">Three independent readers on the same 1,024 text images (10 sampling steps). Paired CLIP twin minus NoisyCLIP twin: exact word PaddleOCR −3.1 pp*, TrOCR −4.0 pp*, EasyOCR −1.9 pp*; no-partial-credit score +0.099* (PaddleOCR), +0.081* (EasyOCR); TrOCR score −0.061*. Text lines per image 1.7 vs 2.5; the word repeated in 0.0% vs 0.7%.</p>
  {img("twin_text", "Text prompts, images made with 10 sampling steps: the twins after 1,000 training epochs", "Grid comparing NoisyCLIP and CLIP-L judge models on text prompts")}
  {img("twin_align", "Alignment prompts, same rows", "Grid comparing NoisyCLIP and CLIP-L judge models on alignment prompts")}
  {gathered("With a final-image judge the model draws fewer, cleaner text areas, so partial-letter scores rise, but it writes the whole word less often on all three readers, and its alignment falls back to base level (PickScore −0.011*, VQAScore −0.028*). NoisyCLIP is better on every alignment metric and on exact words, and needs no VAE decode for the alignment reward. After 300 training epochs both seeds lose alignment the same way (PickScore −0.005* in each); the OCR advantage seen with seed 1 (+0.106*) does not reproduce with seed 2 (−0.005 n.s.), and exact words are equal in both. Repetition is not the explanation.")}
</section>

<section id="ncfinal">
  {h2(9, "NoisyCLIP on the final image as a 5th term?")}
  {did("I added a 5th alignment term: NoisyCLIP on the decoded final image, averaged with the 4 scores after denoising steps 3, 5, 7, 9. Everything else fixed (trained denoising steps 0–1, 300 training epochs), two training seeds (4 and 5 Dec). In the chart, dots are the paired difference (with the term minus without) and bars the 95% CI; images made with 10 sampling steps.")}
  {fig("Effect of the final-image term, per seed", ncf_forest, [("Seed 1", OURS, False), ("Seed 2", C3, False)])}
  {ncf_tbl}
  {img("seeds_align", "Alignment prompts, 10 sampling steps: the same four runs", "Grid of alignment-prompt images")}
  {gathered("With seed 1 the term looked like a free alignment gain (text VQAScore +0.047*, PickScore +0.003*). Seed 2 does not reproduce it: alignment PickScore −0.002*, text VQAScore +0.017 n.s., and OCR −0.055*. Over two seeds there is no reliable benefit. Decision (7 Dec): left out of the final recipe (1,000 training epochs).", ok=False)}
</section>

<section id="warmup">
  {h2(10, "Reward-weight warm-up over 1,000 training epochs (1 Dec)")}
  {did("I tested the warm-up you suggested over a full 1,000-training-epoch run. Only the reward weights change: alignment 100 → 50 and OCR 40 → 80 over the first 60 training epochs, then 50 / 80, against fixed 50 / 80 from training epoch 0. Both train denoising steps 0–1; images made with 10 sampling steps.")}
  {warm_tbl}
  {img("warmup_text", "Text prompts, images made with 10 sampling steps", "Grid of text-prompt images, fixed weights vs warm-up")}
  {gathered("Same OCR, but far fewer exact words (3.0% vs 9.7%*) and slightly lower alignment. The warm-up is dropped. Caveat: the reference restarted its optimizer at training epoch 300.", ok=False)}
</section>

<section id="real">
  {h2(11, "Is the gain real? (4–5 Dec)")}
  {did("I ran three checks on the 1,000-training-epoch models. (a) Equal compute: one image from our model vs the best of 10 base images picked by NoisyCLIP. (b) Where the gain comes from: results split by prompt type (one vs several words, long words, prompts base never gets right). (c) How far training moves the image, measured against the change caused by a new seed (the “seed floor”).")}
  <h3>a · Equal compute: train once, or generate 10 and let NoisyCLIP pick?</h3>
  {fig("One image from our model vs base best-of-10 (10× the compute; every image made with 10 sampling steps)", eq_ocr, [("Base, 1 image", BASE, False), ("Base, best of 10", "var(--w3)", False), ("Ours, 1 image", OURS, False), ("Ours, best of 10", "var(--w0)", False), ("Base, perfect picker", C3, False)])}
  <p class="note">Ours = two-phase model (1,000 training epochs). NoisyCLIP picks using its score after the last denoising step. Text PickScore: 0.775 / 0.792 / 0.802* / 0.821* / 0.812 (same order). Alignment is equal (PickScore 0.825 vs 0.827 n.s., VQAScore 0.636 vs 0.639 n.s.); only text-prompt VQAScore favours base best-of-10 (0.581 vs 0.642*).</p>
  <h3>b · Where the gain comes from (models after 1,000 training epochs minus base; 10 sampling steps)</h3>
  {table(["Text prompts", "n", "OCR, two-phase", "Exact, two-phase", "OCR, trained 0–1 throughout", "Exact, trained 0–1 throughout"], [
    ["One word", "99", '<span class="pos">+0.258*</span>', '<span class="pos">+5.9 pp*</span>', '<span class="pos">+0.237*</span>', '<span class="pos">+11.2 pp*</span>'],
    ["Two or more words", "29", '<span class="pos">+0.170*</span>', "+0.0 pp", '<span class="pos">+0.099*</span>', "−1.3 pp"],
    ["Word length ≥ 8", "20", '<span class="pos">+0.163*</span>', "+0.0 pp", '<span class="pos">+0.092*</span>', "−0.6 pp"],
    ["Base never exact (8 images)", "115", '<span class="pos">+0.239*</span>', '<span class="pos">+4.9 pp*</span>', '<span class="pos">+0.203*</span>', '<span class="pos">+8.4 pp*</span>']])}
  <p class="note">Alignment improves on every GenAI-Bench skill (PickScore +0.007 to +0.015*, VQAScore +0.05 to +0.11*), except negation (VQAScore +0.018 n.s.).</p>
  <h3>c · How far training moves the image (“seed floor”)</h3>
  {fig("Change in x̂₀ after each denoising step caused by training (300 training epochs), relative to changing the seed (1 = as much as a new seed)", td_chart, [(f"Trained denoising steps {WLAB[k][8:]}", WCOL[k], False) for k in WCOL])}
  {gathered("One image from our model has twice the OCR of base best-of-10 at a tenth of the compute. The gain is broad (also on prompts base never gets right) but full words only improve for single words up to 7 letters. Training refines rather than replaces the image (final images move 17–34% as much as a new seed); the earlier the trained denoising steps, the more x̂₀ changes from denoising step 0 on, in the same order as their OCR ranking.")}
</section>

<section id="pick">
  {h2(12, "Does NoisyCLIP pick the right seed early? (3 Dec)")}
  {did("I generated 10 seeds per prompt with base SD1.5 (128 alignment + 128 text prompts, 10 sampling steps) and scored every seed with NoisyCLIP after each denoising step. Without an oracle I asked: is the seed NoisyCLIP ranks first after denoising step k still its first choice after denoising step 9? Then I checked whether that pick is also the best seed by independent metrics (PickScore, VQAScore, OCR).")}
  {fig("NoisyCLIP's pick after denoising step k = its pick after denoising step 9", pick_chart, [("Alignment prompts", OURS, False), ("Text prompts", C3, False)])}
  {table(["The pick (after denoising steps 1–9) is also the best seed by…", "Alignment prompts", "Text prompts", "Chance"], [
    ["PickScore", "14–22%", "20–32%", "10%"], ["VQAScore", "12–20%", "–", "10%"], ["OCR", "–", "32–37%", "25% (ties)"]])}
  {gathered("NoisyCLIP decides early (61–69% the same pick after denoising step 5, 94% in its top 3), but its pick is only modestly better than chance by independent metrics; the same holds on our trained model. A good training signal, a weak seed selector: early pruning would save compute without picking better images.", ok=False)}
</section>

<section id="edit">
  {h2(13, "Zero-shot text editing (4 Dec)")}
  {did("I tried replacing the word in an existing image without any editing training. Sources: 92 images made by base with 50 sampling steps that contain a legible word. Only the word's box is regenerated with the new word in the prompt (blended latent diffusion; strength 1 = the box restarts from noise at denoising step 0), with base and with our models.")}
  {table(["Model (sampling steps used for the edit)", "New-word OCR", "vs base, 10 sampling steps", "New word exact (line)", "PSNR outside the box"], [
    ["Base (10)", "0.064", "", "1.1%", "29.7 dB"], ["Base (50)", "0.111", '<span class="pos">+0.046*</span>', "0.0%", "29.8 dB"],
    ["Ours, two-phase (10)", "0.138", '<span class="pos">+0.073*</span>', "1.1%", "30.0 dB"],
    ["Ours, trained denoising steps 0–1 (10)", "0.143", '<span class="pos">+0.078*</span>', "4.3%", "29.7 dB"]])}
  {gathered("The text gain transfers to editing without training (above base with 50 sampling steps), and the rest of the image is kept equally well, but the new word is still rarely written in full.")}
</section>

<section id="noisyocr">
  {h2(14, "NoisyOCR: a cheap judge for text? (5 Dec)")}
  {did("I tested whether the text reward could also be read from the noisy latent, like NoisyCLIP does for alignment. From 17,408 base trajectories (10 sampling steps each, 16 seeds per training text prompt) I trained three cheap predictors of the final OCR score after each denoising step, on 90% of the prompts, and tested them on 109 held-out prompts (within-prompt Spearman with the final OCR).")}
  {fig("Correlation with the final OCR, from the latent after each denoising step", no_chart, [("NoisyCLIP on Φ(x̂₀)", OURS, False), ("Probe on UNet features", C3, False), ("CNN on x̂₀ (32×32)", BASE, False)])}
  {gathered("No predictor reaches 0.3 (best 0.26), and even after denoising step 8, with the image almost done, all stay at ~0.2: these designs lose the letter detail (pooled features, 32×32 input). This does not prove a noisy OCR judge is impossible, but OCR on the final image remains the text reward.", ok=False)}
</section>

<section id="branch">
  {h2(15, "Branching GRPO: separate credit for denoising steps 0 and 1 (6 Dec)")}
  {did("In the normal recipe both trained denoising steps get the same advantage (the image's reward vs its group), so GRPO cannot tell whether denoising step 0 or 1 made an image good. I split the 8 rollouts of a prompt into 4 branches of 2 that share the random draw of denoising step 0 and differ only at denoising step 1. Denoising step 0 then gets the branch's mean reward vs the group, and denoising step 1 gets the image vs its sibling. Everything else as in trained denoising steps 0–1, 300 training epochs, seed 1; images made with 10 sampling steps.")}
  {branch_tbl}
  {gathered("Branching is worse than the plain recipe on text (OCR −0.032*, exact −1.3 pp n.s.) and on alignment (PickScore −0.004*, VQAScore 0.583 vs 0.610), while still above base. Probable reason: with 4 branches of 2, each advantage is computed from fewer images, so it is noisier, and denoising step 1 is trained only on differences between two siblings. By the rule set beforehand (adopt only if it clearly beats plain denoising steps 0–1) it is not used in the final recipe. One seed.", ok=False)}
</section>

<section id="status">
  {h2(16, "Status and next")}
  {did("Both open decisions are taken (7 Dec): no final-image term, no branching. The final recipe is NoisyCLIP on Φ(x̂₀), trained denoising steps 0–1, fixed weights 50 / 80, 1,000 training epochs from the base model, two seeds; it started on 7 Dec.")}
  {table(["Job", "What", "State"], [
    ["Final recipe, seed 1", "NoisyCLIP, trained denoising steps 0–1, fixed 50 / 80, 1,000 training epochs from the base model", '<span class="chip run">started 7 Dec, ~30 h + evaluation</span>'],
    ["Final recipe, seed 2", "Same, training seed 43", '<span class="chip run">started 7 Dec, ~30 h + evaluation</span>'],
    ["StitchVM, seed 2", "Second seed of the StitchVM judge (trained denoising steps 2–3, 300 training epochs)", '<span class="chip q">queued after the final recipe</span>'],
    ["Ratio 1.6, seed 2", "Second seed of the NoisyCLIP reference with trained denoising steps 2–3: OCR 0.131 vs 0.135 for seed 1 (n.s.), reproduces", '<span class="chip ok">done 7 Dec</span>']], small=False)}
  <h3>Paper</h3>
  <p>Rewritten as a standard article (“Steering the Latent Spark: Few-Step Text-to-Image Generation with Reinforcement Learning and a Noise-Aware Process Judge”), 7 pages of the 9 allowed: method, main table (4–50 sampling steps), window / judge / final-image-term ablations, robustness, second seed, equal compute, limitations. Still to do: NeurIPS checklist, two references to verify, final-recipe numbers.</p>
</section>

{REFS}
</div>"""

TITLE = "BRPO NoisyCLIP"
RESET = re.search(r"<style>(.*?)</style>", LIVE).group(1)
FONTS = re.search(r'<link rel="stylesheet" href="([^"]+)"', LIVE).group(1)
page = ('<!doctype html><html><head><meta charset=utf8><meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover">'
        f"<style>{RESET}</style></head><body>\n<title>{TITLE}</title>\n<meta name=\"claude:viewport-fit-sides\" content=\"cover\">\n"
        f'<link rel="stylesheet" href="{FONTS}">\n<style id="page-css">{CSS}</style>\n\n{CONTENT}\n{EDITBAR}\n{EDITOR}\n</body></html>')
open(os.path.join(H, "index.html"), "w").write(page)
print("written", len(page) // 1024, "KB")
