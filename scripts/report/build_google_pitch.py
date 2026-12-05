"""Build the Google-meeting pitch page: scripts/report/google_pitch/template.html -> index.html.
{{img:name}} -> data URI of scripts/report/meeting1124/img/name.jpg; [[key]] -> citation number in order of first
appearance; {{refs}} -> the numbered reference list (only cited entries)."""
import base64, os, re
D = os.path.dirname(os.path.abspath(__file__))
REFS = {
 'sd': 'Rombach, Blattmann, Lorenz, Esser, Ommer. High-Resolution Image Synthesis with Latent Diffusion Models (Stable Diffusion). CVPR 2022. <a href="https://arxiv.org/abs/2112.10752">arXiv:2112.10752</a>',
 'ddim': 'Song, Meng, Ermon. Denoising Diffusion Implicit Models (DDIM). ICLR 2021. <a href="https://arxiv.org/abs/2010.02502">arXiv:2010.02502</a>',
 'grpo': 'Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). 2024. <a href="https://arxiv.org/abs/2402.03300">arXiv:2402.03300</a>',
 'lora': 'Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. <a href="https://arxiv.org/abs/2106.09685">arXiv:2106.09685</a>',
 'noisyclip': 'Ramos, Cohen, Szpektor, Magalhães. Beyond the Noise: Aligning Prompts with Latent Representations in Diffusion Models (NoisyCLIP). ECCV 2026. <a href="https://huggingface.co/asiimo/noisyclip">weights</a> · <a href="https://github.com/novasearch/noisyclip">code</a>',
 'genai': 'Li et al. GenAI-Bench: Evaluating and Improving Compositional Text-to-Visual Generation. 2024. <a href="https://arxiv.org/abs/2406.13743">arXiv:2406.13743</a>',
 'vqascore': 'Lin et al. Evaluating Text-to-Visual Generation with Image-to-Text Generation (VQAScore). ECCV 2024. <a href="https://arxiv.org/abs/2404.01291">arXiv:2404.01291</a>',
 'pick': 'Kirstain et al. Pick-a-Pic: An Open Dataset of User Preferences for Text-to-Image Generation (PickScore). NeurIPS 2023. <a href="https://arxiv.org/abs/2305.01569">arXiv:2305.01569</a>',
 'ddpo': 'Black, Janner, Du, Kostrikov, Levine. Training Diffusion Models with Reinforcement Learning (DDPO). ICLR 2024. <a href="https://arxiv.org/abs/2305.13301">arXiv:2305.13301</a>',
 'dpok': 'Fan et al. DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models. NeurIPS 2023. <a href="https://arxiv.org/abs/2305.16381">arXiv:2305.16381</a>',
 'flowgrpo': 'Liu et al. Flow-GRPO: Training Flow Matching Models via Online RL. 2025. <a href="https://arxiv.org/abs/2505.05470">arXiv:2505.05470</a>',
 'dancegrpo': 'Xue et al. DanceGRPO: Unleashing GRPO on Visual Generation. 2025. <a href="https://arxiv.org/abs/2505.07818">arXiv:2505.07818</a>',
 'ppo': 'Schulman, Wolski, Dhariwal, Radford, Klimov. Proximal Policy Optimization Algorithms. 2017. <a href="https://arxiv.org/abs/1707.06347">arXiv:1707.06347</a>',
 'prm': 'Lightman et al. Let\'s Verify Step by Step (process reward models). ICLR 2024. <a href="https://arxiv.org/abs/2305.20050">arXiv:2305.20050</a>',
 'paddle': 'Li et al. PP-OCRv3: More Attempts for the Improvement of Ultra Lightweight OCR System (PaddleOCR). 2022. <a href="https://arxiv.org/abs/2206.03001">arXiv:2206.03001</a>',
 'clip': 'Radford et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML 2021. <a href="https://arxiv.org/abs/2103.00020">arXiv:2103.00020</a>',
 'qwen': 'Wang et al. Qwen2-VL: Enhancing Vision-Language Model\'s Perception of the World at Any Resolution. 2024. <a href="https://arxiv.org/abs/2409.12191">arXiv:2409.12191</a>',
 'cfg': 'Ho, Salimans. Classifier-Free Diffusion Guidance. 2022. <a href="https://arxiv.org/abs/2207.12598">arXiv:2207.12598</a>',
 'stitchvm': 'Stitched Value Model for Diffusion Alignment (StitchVM). 2026. <a href="https://arxiv.org/abs/2605.19804">arXiv:2605.19804</a>',
 'trocr': 'Li et al. TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models. AAAI 2023. <a href="https://arxiv.org/abs/2109.10282">arXiv:2109.10282</a>',
 'easyocr': 'JaidedAI. EasyOCR. <a href="https://github.com/JaidedAI/EasyOCR">github.com/JaidedAI/EasyOCR</a>',
 'crc': 'Angelopoulos, Bates, Fisch, Lei, Schuster. Conformal Risk Control. ICLR 2024. <a href="https://arxiv.org/abs/2208.02814">arXiv:2208.02814</a>',
}
s = open(os.path.join(D, 'google_pitch', 'template.html')).read()
order = []
for k in re.findall(r'\[\[(\w+)\]\]', s):
    if k not in order:
        order.append(k)
missing = [k for k in order if k not in REFS]
assert not missing, missing
s = re.sub(r'\[\[(\w+)\]\]', lambda m: f'[{order.index(m.group(1)) + 1}]', s)
s = s.replace('{{refs}}', '\n'.join(f'    <li id="r-{k}">{REFS[k]}</li>' for k in order))
def img(m):
    b = open(os.path.join(D, 'meeting1124', 'img', m.group(1) + '.jpg'), 'rb').read()
    return 'data:image/jpeg;base64,' + base64.b64encode(b).decode()
s = re.sub(r'\{\{img:(\w+)\}\}', img, s)
assert '{{' not in s and '[[' not in s
open(os.path.join(D, 'google_pitch', 'index.html'), 'w').write(s)
print(len(order), 'refs', len(s) // 1024, 'KB')
