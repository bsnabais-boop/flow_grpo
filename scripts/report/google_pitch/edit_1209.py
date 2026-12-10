"""9 Dec: Google report - seed-2 notes on judge ablations, follow-ups section rewritten (process OCR, final recipe, NoisyOCR v2, branching)."""
import re, sys
R = [
("<li><b>Text:</b> final-image CLIP ahead on OCR (+0.106) but not on exact match; level at epochs 120–240, so it needs a second seed.</li>",
 "<li><b>Text:</b> final-image CLIP ahead on OCR (+0.106) but not on exact match, and <b>not with a second seed</b>: seed 2 OCR −0.005 (n.s.), exact +0.8pp (n.s.).</li>"),
("<li><b>Alignment:</b> NoisyCLIP better on PickScore at every checkpoint, at 1/16 of the cost.</li>",
 "<li><b>Alignment:</b> NoisyCLIP better on PickScore at every checkpoint, at 1/16 of the cost; the second seed confirms it (final-image CLIP −0.0050*, subtle-negative accuracy −0.016*).</li>"),
("<li><b>Its higher OCR comes with fewer exact words</b> (6.1% vs 9.7%): more letters right, fewer whole words. Not yet checked for repeated words.</li>",
 "<li><b>Its higher OCR comes with fewer exact words</b> (6.1% vs 9.7%): more letters right, fewer whole words. Checked with other readers: no repeated words, but fewer exact words on all three (PaddleOCR best line −3.1pp*, TrOCR −4.0pp*, EasyOCR −1.9pp*).</li>"),
("<li><b>Fixes the one weakness of steps 0–1</b> (text-prompt VQAScore, now above base 0.526) and adds a little PickScore, with no OCR cost. The decode is already paid for by OCR. It is part of the final recipe now training.</li>",
 "<li><b>Seed 1:</b> fixes the one weakness of steps 0–1 (text-prompt VQAScore, now above base 0.526) and adds a little PickScore, with no OCR cost.</li>\n    <li><b>Did not reproduce with a second seed</b> (OCR −0.055*, PickScore −0.002*, text-prompt VQAScore +0.017 n.s.), so it was <b>left out of the final recipe</b>.</li>"),
]
FOLLOW = '''<section id="followups">
  <h2><span class="n">10</span>Follow-ups from the 3 December meeting</h2>
  <dl class="kv">
    <dt>OCR only on the final image?</dt><dd><b>No longer: process OCR works better.</b> For text prompts the predicted clean latent x̂₀ is decoded with TAESD (a 2.4 M-parameter decoder) after denoising steps 5, 7 and 9, each preview is read by PaddleOCR, and the mean is the OCR reward. Same recipe otherwise (trained steps 0–1, 300 epochs); ~1.5% more time per epoch. Table below.</dd>
    <dt>NoisyCLIP on the final image</dt><dd><b>Dropped.</b> Seed 1 helped text-prompt VQAScore (+0.047*), but seed 2 did not reproduce it and lost OCR (−0.055*) (06 · 3d).</dd>
    <dt>NoisyOCR</dt><dd><b>No learned judge works; real OCR on a preview does.</b> Within-prompt Spearman with the final OCR on held-out prompts after denoising steps 2 / 3 / 4 / 5: NoisyCLIP 0.10 / 0.13 / 0.16 / 0.20; pooled-UNet probe ≤ 0.20; v2, a CNN on the full 64×64 latent that reads the word (CTC head), 0.11 / 0.10 / 0.12 / 0.13. Target ≥ 0.3. PaddleOCR on the TAESD preview: 0.22 / <b>0.31 / 0.49 / 0.62</b>, which is what process OCR uses.</dd>
    <dt>Text editing</dt><dd><b>The gain transfers, weakly.</b> Replacing the word in an existing image (the word's box regenerated, the rest kept), no editing training: new-word OCR 0.14 for our model with 10 sampling steps vs 0.06 for base with 10 and 0.11 for base with 50; the rest of the image is preserved equally. The new word is rarely written in full (1–4%).</dd>
    <dt>Branching GRPO</dt><dd><b>Worse, dropped.</b> 4 pairs per prompt sharing denoising step 0, for separate credit per step: OCR −0.032*, PickScore −0.004*, VQAScore −0.027* vs plain steps 0–1 (fewer images behind each advantage).</dd>
    <dt>Final recipe</dt><dd><b>Seed 1 done</b> (NoisyCLIP on Φ(x̂₀), trained steps 0–1, fixed 50 / 80, 1,000 epochs in one run, OCR on the final image): equal to the best earlier model (OCR 0.315 vs 0.308 n.s.), subtle-negative accuracy +0.018*; vs base with 50 sampling steps OCR +0.133*, exact +5.0pp*, VQAScore +0.072* / +0.086*. <b>Now retrained with process OCR</b>, 1,000 epochs, two seeds (running).</dd>
  </dl>
  <div class="tbl"><table>
    <caption>Process OCR vs OCR on the final image. Trained steps 0–1, 300 epochs, held-out text prompts, 10 sampling steps. Brackets: process OCR minus seed 1 / seed 2; * = 95% CI excludes zero.</caption>
    <thead><tr><th>OCR reward on</th><th>OCR</th><th>Strict OCR</th><th>TrOCR exact</th><th>EasyOCR strict</th><th>Word repeated</th><th>PickScore text</th><th>VQAScore text</th><th>PickScore align</th></tr></thead>
    <tbody>
      <tr><td>Final image, seed 1</td><td>0.188</td><td>0.153</td><td>5.8%</td><td>0.122</td><td>0.3%</td><td>0.787</td><td>0.513</td><td>0.8213</td></tr>
      <tr><td>Final image, seed 2</td><td>0.229</td><td>0.205</td><td>4.7%</td><td>0.155</td><td>0.3%</td><td>0.789</td><td>0.563</td><td>0.8216</td></tr>
      <tr class="ours sep"><td>Previews after steps 5, 7, 9</td><td class="hi">0.270</td><td class="hi">0.241</td><td class="hi">7.8%</td><td class="hi">0.190</td><td>0.1%</td><td class="hi">0.796</td><td class="hi">0.581</td><td>0.8226</td></tr>
      <tr><td>&nbsp;&nbsp;difference</td><td><span class="pos">+0.082* / +0.041*</span></td><td><span class="pos">+0.088* / +0.037*</span></td><td><span class="muted">+2.1pp</span> / <span class="pos">+3.1pp*</span></td><td><span class="pos">+0.069* / +0.035*</span></td><td><span class="muted">−0.2pp</span></td><td><span class="pos">+0.009* / +0.007*</span></td><td><span class="pos">+0.068*</span> / <span class="muted">+0.018</span></td><td><span class="muted">+0.001</span></td></tr>
    </tbody>
  </table></div>
  <ul>
    <li><b>Reading the text while it forms beats reading only the result</b>, on both seeds and on three different readers, with no repeated words and fewer stray text lines (2.0 vs 2.2–2.5). Alignment is unchanged.</li>
    <li><b>Not yet better:</b> exact match on the single best text line (+0.1 / +0.8pp, n.s.). One training seed so far; the 1,000-epoch two-seed runs will tell.</li>
  </ul>
</section>
'''
for f in sys.argv[1:]:
    s = open(f).read()
    for a, b in R:
        assert s.count(a) == 1, (f, a[:60]); s = s.replace(a, b)
    i = s.find('<section id="followups">'); j = s.find('<!-- 11 NEXT -->')
    assert i > 0 and j > i
    s = s[:i] + FOLLOW + '\n' + s[j:]
    open(f, 'w').write(s); print(f, 'ok')
