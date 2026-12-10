"""9 Dec update of the live supervisor report: final recipe seed 1, process OCR (+ robustness), NoisyOCR v2, status."""
import base64, re
P = 'live.html'
s = open(P).read()
def img(n): return 'data:image/jpeg;base64,' + base64.b64encode(open(f'img/{n}.jpg', 'rb').read()).decode()
def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:80], s.count(old)); s = s.replace(old, new)
P_ = lambda v: f'<span class="pos">{v}</span>'; N_ = lambda v: f'<span class="neg">{v}</span>'; M_ = lambda v: f'<span class="muted">{v}</span>'

rep('30 November – 7 December 2026', '30 November – 9 December 2026')
rep('<a href="#status">16 Status &amp; next</a>',
    '<a href="#final">16 Final recipe</a><a href="#tocr">17 Process OCR</a><a href="#status">18 Status &amp; next</a>')

# glance verdicts
rep('''    <div class="verdict no"><span class="chip no">Dropped</span><div><b>NoisyCLIP on the final image as a 5th term:</b>''',
'''    <div class="verdict"><span class="chip ok">New</span><div><b>OCR on the previews, not only on the final image.</b> Reading the text with PaddleOCR on cheap TAESD previews after denoising steps 5, 7 and 9 beats OCR on the final image on both seeds (OCR +0.082* / +0.041*, strict OCR and two other readers agree, no repeated words). The final recipe now uses it (section <a href="#tocr">17</a>).</div></div>
    <div class="verdict"><span class="chip ok">Done</span><div><b>Final recipe, seed 1 (1,000 training epochs in one run)</b> matches the best earlier model (OCR 0.315 vs 0.308 n.s.) and is above base with 50 sampling steps on everything: OCR +0.133*, exact +5.0 pp*, VQAScore +0.072* (section <a href="#final">16</a>).</div></div>
    <div class="verdict no"><span class="chip no">Dropped</span><div><b>NoisyCLIP on the final image as a 5th term:</b>''')
rep('''<b>NoisyOCR</b>: no cheap predictor reads the final OCR from the noisy latent after early denoising steps (best 0.26 vs a 0.3 bar). OCR on the final image stays the text reward (section <a href="#noisyocr">14</a>).''',
    '''<b>NoisyOCR</b> (v1 and a v2 that reads the word from the full latent): no learned predictor reads the final OCR from the noisy latent (best 0.26 vs a 0.3 bar). Real OCR on a TAESD preview passes the bar from denoising step 3, which is what process OCR uses (sections <a href="#noisyocr">14</a>, <a href="#tocr">17</a>).''')

# setup run table
rep('<tr><td>Branching</td><td>0–1, siblings share denoising step 0</td><td>NoisyCLIP</td><td>300</td><td>new</td></tr>',
    '<tr><td>Branching</td><td>0–1, siblings share denoising step 0</td><td>NoisyCLIP</td><td>300</td><td>new</td></tr>'
    '<tr><td>Final recipe</td><td>0–1</td><td>NoisyCLIP</td><td>1,000 in one run</td><td>new (seed 1)</td></tr>'
    '<tr><td>Process OCR</td><td>0–1; OCR on TAESD previews after denoising steps 5, 7, 9</td><td>NoisyCLIP</td><td>300 (1,000 running)</td><td>new</td></tr>')

# NoisyOCR v2
rep('''<div class="gathered no"><span class="tag">What I gathered</span><p>No predictor reaches 0.3 (best 0.26), and even after denoising step 8, with the image almost done, all stay at ~0.2: these designs lose the letter detail (pooled features, 32×32 input). This does not prove a noisy OCR judge is impossible, but OCR on the final image remains the text reward.</p></div>''',
'''<div class="gathered no"><span class="tag">What I gathered</span><p>No predictor reaches 0.3 (best 0.26), and even after denoising step 8, with the image almost done, all stay at ~0.2: these designs lose the letter detail (pooled features, 32×32 input). This does not prove a noisy OCR judge is impossible, but OCR on the final image remains the text reward.</p></div>
  <div class="did"><span class="tag">What I did (8 Dec): NoisyOCR v2</span><p>To keep the letter detail, I trained a second version on the full 64×64×4 x̂₀ latent: a CNN that reads the target word column by column (CTC head, trained on images whose final OCR is ≥ 0.8) plus a head that predicts the final OCR from those features and the denoising step. Same 17,408 trajectories, labels and 109 held-out prompts. As a reference I also ran PaddleOCR on a TAESD decode of x̂₀ after each denoising step.</p></div>
  <div class="tbl small"><table><thead><tr><th>Within-prompt Spearman with the final OCR, after denoising step</th><th>2</th><th>3</th><th>4</th><th>5</th><th>8</th></tr></thead><tbody>
  <tr><td>NoisyCLIP on Φ(x̂₀)</td><td>0.10</td><td>0.13</td><td>0.16</td><td>0.20</td><td>0.20</td></tr>
  <tr><td>NoisyOCR v2</td><td>0.11</td><td>0.10</td><td>0.12</td><td>0.13</td><td>0.13</td></tr>
  <tr><td>NoisyOCR v2, word-reading head alone</td><td>0.03</td><td>0.00</td><td>0.01</td><td>0.01</td><td>−0.01</td></tr>
  <tr class="ours"><td>PaddleOCR on TAESD(x̂₀)</td><td>0.22</td><td class="hi">0.31</td><td class="hi">0.49</td><td class="hi">0.62</td><td class="hi">0.79</td></tr>
  </tbody></table></div>
  <div class="gathered no"><span class="tag">What I gathered</span><p>NoisyOCR v2 is no better than v1 (0.10–0.14 at denoising steps 2–4) and its word reader learns nothing on held-out words: with ~17k trajectories a learned OCR judge on the latent does not work. Real OCR on a cheap preview does: it passes 0.3 after denoising step 3 and reaches 0.62 after step 5. That led to process OCR (section <a href="#tocr">17</a>).</p></div>''')

# new sections + status
i = s.find('<section id="status">'); j = s.find('<section id="refs"')
def row(name, cells, cls=''):
    a = ' class="%s"' % cls if cls else ''
    return '<tr%s><td>%s</td>' % (a, name) + ''.join('<td>%s</td>' % c for c in cells) + '</tr>'
hdr6 = '<thead><tr><th></th><th>OCR</th><th>Exact</th><th>Align PickScore</th><th>Text PickScore</th><th>VQAScore align</th><th>VQAScore text</th></tr></thead>'
final = f'''<section id="final">
  <h2><span class="num">16</span>Final recipe, seed 1: 1,000 training epochs in one run</h2>
  <div class="did"><span class="tag">What I did</span><p>I trained the final recipe (NoisyCLIP on Φ(x̂₀), trained denoising steps 0–1, fixed weights 50 / 80, no final-image term, no branching) for 1,000 training epochs from the base model in one run (30 h on one H200). I compared it with the best earlier model, which also trained denoising steps 0–1 for 1,000 training epochs but as 300 + 700 with the optimizer restarted in between. Held-out prompts, new seeds, images made with 10 sampling steps.</p></div>
  <div class="tbl small"><table><thead><tr><th></th><th>OCR</th><th>Exact</th><th>Neg-acc</th><th>Align PickScore</th><th>Text PickScore</th><th>VQAScore align</th><th>VQAScore text</th></tr></thead><tbody>
  {row("Base, 10 sampling steps", ["0.103","1.3%","0.811","0.8156","0.7746","0.571","0.526"])}
  {row("Base, 50 sampling steps", ["0.181","3.7%","0.819","0.8262","0.7912","0.564","0.498"])}
  {row("Trained 0–1, 300 + 700 training epochs (reference)", ["0.308","9.7%","0.827","0.8260","0.8020","0.633","0.587"], "sep")}
  {row("Final recipe (vs reference)", ["0.315 "+M_("+0.006"),"8.7% "+M_("−1.0 pp"),"0.844 "+P_("+0.018*"),"0.8266 "+M_("+0.0006"),"0.8045 "+P_("+0.0025*"),"0.636 "+M_("+0.002"),"0.584 "+M_("−0.003")], "ours")}
  {row("Final recipe vs base 50", [P_("+0.133*"),P_("+5.0 pp*"),P_("+0.026*"),M_("+0.0004"),P_("+0.013*"),P_("+0.072*"),P_("+0.086*")])}
  </tbody></table></div>
  <figure class="img"><figcaption>Text prompts, 10 sampling steps (base also with 50)</figcaption><img src="{img('final_text')}" alt="Text-prompt images: base 10 and 50 sampling steps, the 300 + 700 reference and the final recipe"></figure>
  <figure class="img"><figcaption>GenAI-Bench prompts, same models</figcaption><img src="{img('final_align')}" alt="Alignment-prompt images for the same four models"></figure>
  <div class="gathered"><span class="tag">What I gathered</span><p>One clean run reaches the level of the best earlier model (OCR and exact n.s.), with slightly better composition (negative accuracy +0.018*) and text-image quality (text PickScore +0.0025*). With 10 sampling steps it is above base with 50 sampling steps on every text metric and VQAScore and equal on alignment PickScore. Training-image OCR rose until about training epoch 800 and then flattened. Seed 2 of this exact recipe was replaced by the process-OCR version (section <a href="#tocr">17</a>); this run stays as its paired reference.</p></div>
</section>

<section id="tocr">
  <h2><span class="num">17</span>Process OCR: reading the text while it forms</h2>
  <div class="did"><span class="tag">What I did</span><p>At the Google meeting the question was why the text reward only looks at the final image. In the normal recipe OCR reads the VAE-decoded final image. Here, for text prompts, I decode x̂₀ with TAESD (a tiny decoder, 2.4 M parameters) after denoising steps 5, 7 and 9, read each preview with PaddleOCR and use the mean as the OCR reward. Alignment is unchanged (NoisyCLIP on Φ(x̂₀) after denoising steps 3, 5, 7, 9). One change only: everything else as trained denoising steps 0–1, 300 training epochs. Denoising steps 5, 7, 9 because the TAESD preview's OCR agrees with the final OCR from step 4–5 on (section <a href="#noisyocr">14</a>). Cost: ~110 s instead of ~108 s per training epoch.</p></div>
  <div class="tbl small"><table>{hdr6}<tbody>
  {row("Base, 10 sampling steps", ["0.103","1.3%","0.8156","0.7746","0.571","0.526"])}
  {row("OCR on the final image, seed 1", ["0.188","4.3%","0.8213","0.7868","0.610","0.513"])}
  {row("OCR on the final image, seed 2", ["0.229","3.4%","0.8216","0.7887","0.613","0.563"])}
  {row("Process OCR", ["0.270","4.6%","0.8226","0.7957","0.611","0.581"], "ours sep")}
  {row("&nbsp;&nbsp;vs seed 1", [P_("+0.082*"),M_("+0.3 pp"),M_("+0.0012"),P_("+0.0089*"),M_("+0.001"),P_("+0.068*")])}
  {row("&nbsp;&nbsp;vs seed 2", [P_("+0.041*"),M_("+1.2 pp"),M_("+0.0009"),P_("+0.0070*"),M_("−0.002"),M_("+0.018")])}
  </tbody></table></div>
  <h3>Is it real words? Robustness check (same images, 10 sampling steps)</h3>
  <div class="tbl small"><table><thead><tr><th></th><th>Strict OCR</th><th>TrOCR score</th><th>TrOCR exact</th><th>EasyOCR strict</th><th>Best-line exact</th><th>Repeated word</th><th>Text lines</th></tr></thead><tbody>
  {row("OCR on the final image, seed 1", ["0.153","0.473","5.8%","0.122","3.2%","0.3%","2.46"])}
  {row("OCR on the final image, seed 2", ["0.205","0.494","4.7%","0.155","2.5%","0.3%","2.22"])}
  {row("Process OCR", ["0.241","0.546","7.8%","0.190","3.3%","0.1%","2.05"], "ours sep")}
  {row("&nbsp;&nbsp;vs seed 1", [P_("+0.088*"),P_("+0.073*"),M_("+2.1 pp"),P_("+0.069*"),M_("+0.1 pp"),M_("−0.2 pp"),P_("−0.42*")])}
  {row("&nbsp;&nbsp;vs seed 2", [P_("+0.037*"),P_("+0.052*"),P_("+3.1 pp*"),P_("+0.035*"),M_("+0.8 pp"),M_("−0.2 pp"),P_("−0.17*")])}
  </tbody></table></div>
  <p class="note">Strict OCR gives no credit for the word inside a longer string; TrOCR and EasyOCR are two other readers (EasyOCR with its own text detector). Fewer text lines = less stray text.</p>
  <figure class="img"><figcaption>Text prompts, 10 sampling steps</figcaption><img src="{img('tocr_text')}" alt="Text-prompt images: base, final-image OCR seeds 1 and 2, process OCR"></figure>
  <figure class="img"><figcaption>GenAI-Bench prompts (alignment unchanged)</figcaption><img src="{img('tocr_align')}" alt="Alignment-prompt images: base, final-image OCR seed 1, process OCR"></figure>
  <div class="gathered"><span class="tag">What I gathered</span><p>Scoring the text while it forms is better than scoring only the final image: OCR +0.082* / +0.041* against both seeds, confirmed by strict OCR and by two independent readers, with no repeated words and less stray text, and the text-prompt VQAScore drop of trained denoising steps 0–1 is gone (0.581 vs 0.513). Alignment is unchanged. The one metric that does not move is exact match on the best text line. One seed so far, so the final recipe now uses process OCR and is being trained for 1,000 training epochs with two seeds.</p></div>
</section>

<section id="status">
  <h2><span class="num">18</span>Status and next</h2>
  <div class="did"><span class="tag">What I did</span><p>The final recipe is NoisyCLIP on Φ(x̂₀) after denoising steps 3, 5, 7, 9, trained denoising steps 0–1, fixed weights 50 / 80, and now process OCR (TAESD previews after denoising steps 5, 7, 9), 1,000 training epochs from the base model, two seeds, run one after the other on one GPU.</p></div>
  <div class="tbl"><table><thead><tr><th>Job</th><th>What</th><th>State</th></tr></thead><tbody>
  <tr><td>Final recipe (final-image OCR), seed 1</td><td>Section <a href="#final">16</a>; paired reference for process OCR at 1,000 training epochs</td><td><span class="chip ok">done 8 Dec</span></td></tr>
  <tr><td>Final recipe with process OCR, seed 1</td><td>1,000 training epochs + evaluation</td><td><span class="chip run">running since 9 Dec 10:00, done ~10 Dec 17:00</span></td></tr>
  <tr><td>Final recipe with process OCR, seed 2</td><td>Same, training seed 43</td><td><span class="chip q">queued, ~12 Dec night</span></td></tr>
  <tr><td>StitchVM, seed 2</td><td>Second seed of the StitchVM judge (trained denoising steps 2–3, 300 training epochs)</td><td><span class="chip q">queued last</span></td></tr>
  <tr><td>NoisyOCR v2</td><td>Section <a href="#noisyocr">14</a></td><td><span class="chip no">done 9 Dec, negative</span></td></tr>
  <tr><td>Ratio 1.6, seed 2</td><td>Second seed of the NoisyCLIP reference with trained denoising steps 2–3: OCR 0.131 vs 0.135 for seed 1 (n.s.), reproduces</td><td><span class="chip ok">done 7 Dec</span></td></tr>
  </tbody></table></div>
</section>

'''
s = s[:i] + final + s[j:]
open(P, 'w').write(s); print('ok', len(s))
