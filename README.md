# MiniTangGPT · 唐诗微 GPT

> **100% From-Scratch 5.57M-Parameter Modern Transformer (RMSNorm + RoPE + GQA + SwiGLU) Trained on Complete Tang Poems — Running Purely in Your Browser at 130+ tok/s.**
>
> **一台 100% 从纯随机权重预训练而成的 557 万参数现代架构唐诗小模型，纯 JavaScript 手写推理引擎，双击网页即可零依赖离线写诗、作藏头诗并实时透视 Top-5 神经概率。**
>
> *Co-authored by **Kilizi1** & **Gemini**.*
>
> **Live Browser Demo (GitHub Pages)**: https://kilizi1.github.io/MiniTangGPT/ *(once Pages is enabled on `main` / root)*

![MiniTangGPT From-Scratch Pre-Training Curve & Emergence](assets/fig1_from_scratch_emergence.png)

---

## Highlights / 项目亮点

- **Zero Pretrained Weights / 真正从零训练**：Every one of the `5,573,888` parameters is initialized from Gaussian noise `N(0, 0.02)` — no pretrained checkpoints, no external model wrappers, and a custom 4,096-character Simplified Chinese vocabulary built from scratch on the training split (`99.64%` coverage).
- **Modern LLM Architecture / 现代大模型同宗架构**：Hand-written in pure PyTorch (`training/train_tang_gpt.py`) with **Pre-RMSNorm**, **RoPE** (half-split rotary embeddings), **4:1 Grouped-Query Attention (GQA)**, **SwiGLU**, and tied embeddings (`6` layers, `d_model=256`, `8` Q-heads / `2` KV-heads, `d_ff=768`).
- **4.5-Minute Free-GPU Pre-Training / 单卡免费 T4 快速收敛**：Trained for 12 epochs (`22.9M` tokens seen, `271.1s`, `1.58 GB` peak VRAM) on `35,506` canonical Tang poems (`五绝` / `七绝` / `五律` / `七律`) from the public-domain [`chinese-poetry`](https://github.com/chinese-poetry/chinese-poetry) corpus.
- **Near-Lossless Per-Row INT8 Export / 几乎无损的 INT8 量化**：Validation Perplexity moves from `34.618` (FP32) to **`34.619`** (INT8, `+0.001`), packing the full model into `5.42 MB` binary (`7.23 MB` Base64 JS for zero-server `file://` & GitHub Pages use).
- **Bit-Verified Pure-JS Engine / 逐位对齐的纯 JS 推理引擎**：Hand-written KV-Cache + INT8 dequantization engine (`engine.js`) matches PyTorch INT8 reference Top-5 logits within **`4.89e-5`**, loading in **`~10 ms`** and running at **`131–143 tok/s`** on CPU.
- **Interactive Studio / 交互式离线诗笺 (`index.html`)**：
  - Controllable form (`五言绝句` / `七言绝句` / `五言律诗` / `七言律诗`), custom title, **Acrostic (藏头诗)**, prefix continuation, `Temperature` & `Top-K`.
  - **Best-of-N Multi-Path Draft Screening (多路草稿筛查擂台)** (`1 / 4 / 6 / 8` drafts with KV-prefix reuse) + clickable **Top-5 Next-Character Probability X-Ray** for every generated character.

---

## Quick Start / 快速运行

### Option 1: Open Directly Locally (Zero Install / 零安装双击即用)
Clone or download this repository and double-click **`index.html`** in any modern browser — no web server, no Python, no internet required.

### Option 2: GitHub Pages (Online Demo)
Enable **Settings → Pages → Deploy from a branch (`main`, `/ (root)`)**. Your live browser demo will work immediately out of the box.

### Option 3: Reproduce Training From Scratch (Colab Free T4 / Any CUDA GPU)
```bash
python training/train_tang_gpt.py
```
The script automatically clones the public-domain Tang poetry split, converts Traditional → Simplified Chinese, filters canonical 5/7-character regular forms, trains `MiniTangGPT` from random noise, logs emergence snapshots, exports `minitang_gpt_int8.bin` & `model_weights.js`, and plots the training curve.

---

## Emergence From Random Noise / 从随机乱码到近体诗的涌现

Prompt: `<七绝>《秋夜》` (fixed sampling seed across training milestones):

| Step | Val PPL | Meter | Generated Output |
| ---: | ---: | :---: | --- |
| **Step 0** (Random Init) | `4441.0` | ✗ | `持翰琶八术催催缓淮滟渎芙般巵巵邸邸邸舍骨宰礼舍舍舍缟缟缟缟…` |
| **Step 200** (~20s) | `112.5` | ✓ | `山城不肯为孤树，一点何多一夜吟。 / 莫在谁时不用语，莫怜君日是春风。` |
| **Step 600** | `54.2` | ✓ | `山长江上客思来，一点灯前一夜吟。 / 莫道如何不相识，不知无日是春风。` |
| **Step 1500** | `38.0` | ✓ | `露静霜凝不忍寒，露凝灯暗欲明残。 / 不知夜夜不西语，更到枕前灯影残。` |
| **Step 2904** (Best Val) | **`34.6`** | ✓ | `露冷霜华夜不移，露凝灯焰一枝垂。 / 不知夜夜无人语，况是年年是别离。` |

- **20-Poem 4-Form Benchmark (`assets/metrics.json`)**: **`20 / 20 (100.0%)`** strict 5/7-character line & clause meter compliance.
- **Selected Samples**:
  - `<五绝>《山居》`: *石室寒云白，松门晚吹黄。 / 风吹一片雨，月照九霄霜。*
  - `<五律>《登高》`: *高楼高不极，此地可淹留。 / 客梦江南远，乡心水北秋。 / 山川分野尽，川树入江流。 / 独有高楼处，孤帆未免愁。*
  - `<七绝>《夜泊》`: *月明滩上客愁生，更值孤灯又半明。 / 半夜江楼明月满，断肠无限一声声。*

---

## Honest Limitations / 能力边界说明

- **5.57M Parameter Ceiling**: While the model learns strict 5/7-character cadence and classic Tang imagery from scratch, it does not enforce explicit Pingshui rhyme tables or tonal ping-ze rules — occasional off-rhyme lines or repeated characters can still appear.
- **Best-of-N Tradeoff**: Multi-path draft screening (`Best-of-6`, ~`1.8s` vs single-path `0.32s`) reliably removes obvious stutters and heavy character repetition, but cannot surpass the underlying 5.57M model's semantic ceiling without a stronger verifier or larger model.
- **Domain-Specific**: Trained exclusively on classical Tang poetry; it is not a general-purpose chatbot.

---

## Repository Layout / 目录结构

```text
MiniTangGPT/
├── index.html                           # Offline interactive Xuan-paper poetry studio
├── engine.js                            # Hand-written pure-JS Transformer + KV-Cache + Best-of-N engine
├── model_weights.js                     # Per-row INT8 weights (7.23 MB Base64 bundle)
├── training/
│   └── train_tang_gpt.py                # Complete from-scratch PyTorch pre-training & INT8 export script
├── assets/
│   ├── fig1_from_scratch_emergence.png  # Training loss & emergence perplexity figure
│   └── metrics.json                     # Full validation curves, emergence logs & 20 benchmark poems
├── docs/
│   └── REPORT_ZH.md                     # Detailed Chinese technical report
├── .nojekyll                            # Clean GitHub Pages static serving
└── LICENSE                              # MIT License
```

## Documentation & License / 文档与开源协议

- Full Chinese technical report: [docs/REPORT_ZH.md](docs/REPORT_ZH.md)
- Corpus attribution: Public-domain Complete Tang Poems via [`chinese-poetry`](https://github.com/chinese-poetry/chinese-poetry)
- License: [MIT](LICENSE)
