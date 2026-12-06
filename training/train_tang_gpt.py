import base64
import collections
import glob
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path("/content/tang_gpt_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
t_global_start = time.time()


def ensure_pkg(import_name, pip_name=None):
    try:
        __import__(import_name)
    except ImportError:
        pkg = pip_name or import_name
        print(f"[INSTALL] {pkg}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


ensure_pkg("opencc", "opencc-python-reimplemented")

import opencc
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"[INFO] Device={device} ({gpu_name}) | PyTorch={torch.__version__}", flush=True)

# ---------------------------------------------------------------------------
# 1. Fetch Public-Domain Complete Tang Poems & Build Clean Simplified Dataset
# ---------------------------------------------------------------------------
REPO_DIR = Path("/content/chinese-poetry")
if not REPO_DIR.exists():
    print("[DATA] Cloning chinese-poetry (sparse: 全唐诗)...", flush=True)
    t_dl = time.time()
    subprocess.run(
        [
            "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
            "https://github.com/chinese-poetry/chinese-poetry.git", str(REPO_DIR),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(REPO_DIR), "sparse-checkout", "set", "全唐诗"],
        check=True,
    )
    print(f"[DATA] Cloned in {time.time() - t_dl:.1f}s", flush=True)

cc = opencc.OpenCC("t2s")
HANZI_RE = re.compile(r"^[\u4e00-\u9fff]+$")
CLEAN_TITLE_RE = re.compile(r"[^\u4e00-\u9fff]")

SPECIAL_TOKENS = [
    "<PAD>",   # 0
    "<BOS>",   # 1
    "<EOS>",   # 2
    "<UNK>",   # 3
    "<五绝>",  # 4
    "<七绝>",  # 5
    "<五律>",  # 6
    "<七律>",  # 7
    "<题>",    # 8
    "<诗>",    # 9
    "\n",      # 10
]
VOCAB_SIZE = 4096
MAX_SEQ_LEN = 128


def parse_tang_poems():
    tang_dir = REPO_DIR / "全唐诗"
    files = sorted(tang_dir.glob("poet.tang.*.json"))
    print(f"[DATA] Found {len(files)} poet.tang JSON files", flush=True)

    poems = []  # list of (form_tok, title_s, body_s)
    seen_bodies = set()
    form_counts = collections.Counter()

    for fp in files:
        try:
            items = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for item in items:
            paras = item.get("paragraphs")
            if not isinstance(paras, list) or not paras:
                continue
            raw_title = cc.convert(str(item.get("title", "")).strip())
            # Strip bracketed notes from title and keep clean Hanzi up to 10 chars
            raw_title = re.sub(r"[（(【\[].*?[）)】\]]", "", raw_title)
            title = CLEAN_TITLE_RE.sub("", raw_title)[:10]
            if not title:
                title = "无题"

            # Convert and join paragraphs, split into clauses
            joined = cc.convert("".join(str(p).strip() for p in paras))
            if any(bad in joined for bad in ("□", "（", "(", "【", "[", "一作", "○")):
                continue
            # Split by Chinese sentence punctuation
            clauses = [c.strip() for c in re.split(r"[，。？！；、]", joined) if c.strip()]
            if len(clauses) not in (4, 8):
                continue
            lens = {len(c) for c in clauses}
            if len(lens) != 1:
                continue
            clen = next(iter(lens))
            if clen not in (5, 7):
                continue
            if not all(HANZI_RE.match(c) for c in clauses):
                continue

            if len(clauses) == 4 and clen == 5:
                form = "<五绝>"
            elif len(clauses) == 4 and clen == 7:
                form = "<七绝>"
            elif len(clauses) == 8 and clen == 5:
                form = "<五律>"
            elif len(clauses) == 8 and clen == 7:
                form = "<七律>"
            else:
                continue

            # Format cleanly as couplets: c0，c1。\nc2，c3。...
            lines = []
            for i in range(0, len(clauses), 2):
                lines.append(f"{clauses[i]}，{clauses[i+1]}。")
            body = "\n".join(lines)

            if body in seen_bodies:
                continue
            seen_bodies.add(body)
            poems.append((form, title, body))
            form_counts[form] += 1

    print(f"[DATA] Clean canonical poems={len(poems)} | forms={dict(form_counts)}", flush=True)
    return poems, dict(form_counts)


poems, form_counts = parse_tang_poems()
assert len(poems) > 10000, f"Too few poems parsed: {len(poems)}"

# Deterministic shuffle and 95/5 train/val split
rng = np.random.default_rng(2026)
perm = rng.permutation(len(poems))
poems = [poems[i] for i in perm]
n_val = max(500, int(len(poems) * 0.05))
val_poems = poems[:n_val]
train_poems = poems[n_val:]

# Build character-level vocabulary strictly from training set!
char_counter = collections.Counter()
for _, title, body in train_poems:
    char_counter.update(title)
    char_counter.update(body)

# Remove any token already in SPECIAL_TOKENS
for st in SPECIAL_TOKENS:
    char_counter.pop(st, None)

most_common_chars = [ch for ch, _ in char_counter.most_common(VOCAB_SIZE - len(SPECIAL_TOKENS))]
itos = SPECIAL_TOKENS + most_common_chars
stoi = {ch: i for i, ch in enumerate(itos)}
ACTUAL_VOCAB = len(itos)

total_chars = sum(char_counter.values())
covered_chars = sum(char_counter[c] for c in most_common_chars)
vocab_cov = 100.0 * covered_chars / max(1, total_chars)
print(
    f"[VOCAB] size={ACTUAL_VOCAB} | train={len(train_poems)} val={len(val_poems)} | char_coverage={vocab_cov:.2f}%",
    flush=True,
)


def encode_poem(form: str, title: str, body: str = None):
    ids = [stoi["<BOS>"], stoi[form], stoi["<题>"]]
    for ch in title:
        ids.append(stoi.get(ch, stoi["<UNK>"]))
    ids.append(stoi["<诗>"])
    if body is not None:
        for ch in body:
            ids.append(stoi.get(ch, stoi["<UNK>"]))
        ids.append(stoi["<EOS>"])
    return ids[:MAX_SEQ_LEN]


def decode_ids(ids):
    return "".join(itos[i] for i in ids if 0 <= i < ACTUAL_VOCAB)


train_seqs = [encode_poem(f, t, b) for f, t, b in train_poems]
val_seqs = [encode_poem(f, t, b) for f, t, b in val_poems]
train_tokens_total = sum(len(s) for s in train_seqs)
print(
    f"[TOKENS] train_tokens={train_tokens_total:,} | avg_len={train_tokens_total/len(train_seqs):.1f}",
    flush=True,
)


# ---------------------------------------------------------------------------
# 2. Hand-Written Modern Transformer Architecture (Zero Pretrained Weights!)
#    RMSNorm + RoPE + GQA + SwiGLU + Tied Embeddings
# ---------------------------------------------------------------------------
CFG = {
    "arch": "MiniTangGPT-v1",
    "vocab_size": ACTUAL_VOCAB,
    "d_model": 256,
    "n_layers": 6,
    "n_heads": 8,
    "n_kv_heads": 2,
    "d_ff": 768,
    "max_seq_len": MAX_SEQ_LEN,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "dropout": 0.12,
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(pos, freqs)  # (T, head_dim/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    # x: (B, H, T, D) — half-split rotation (matches Llama/Gemma & simple JS loop)
    D = x.shape[-1]
    half = D // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[: x.shape[2], :].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[: x.shape[2], :].unsqueeze(0).unsqueeze(0).to(x.dtype)
    out1 = x1 * c - x2 * s
    out2 = x2 * c + x1 * s
    return torch.cat([out1, out2], dim=-1)


class GQA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.dropout = dropout
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        p_drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=p_drop, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.wo(out))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int, eps: float, dropout: float = 0.0):
        super().__init__()
        self.attn_norm = RMSNorm(d_model, eps)
        self.attn = GQA(d_model, n_heads, n_kv_heads, dropout)
        self.ffn_norm = RMSNorm(d_model, eps)
        self.ffn = SwiGLU(d_model, d_ff, dropout)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MiniTangGPT(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        drop = cfg.get("dropout", 0.0)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
        self.emb_drop = nn.Dropout(drop)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    cfg["d_model"],
                    cfg["n_heads"],
                    cfg["n_kv_heads"],
                    cfg["d_ff"],
                    cfg["norm_eps"],
                    drop,
                )
                for _ in range(cfg["n_layers"])
            ]
        )
        self.final_norm = RMSNorm(cfg["d_model"], cfg["norm_eps"])
        cos, sin = precompute_rope(
            cfg["d_model"] // cfg["n_heads"], cfg["max_seq_len"], cfg["rope_theta"]
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2*n_layers) (GPT-2/Llama init)
        scale = 1.0 / math.sqrt(2.0 * cfg["n_layers"])
        for layer in self.layers:
            nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=0.02 * scale)
            nn.init.normal_(layer.ffn.w_down.weight, mean=0.0, std=0.02 * scale)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, label_smoothing: float = 0.0):
        x = self.emb_drop(self.tok_emb(idx))
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)
        logits = F.linear(x, self.tok_emb.weight)  # weight-tied LM head
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=0,
                label_smoothing=label_smoothing,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=72, temperature=0.75, top_k=30, seed=42):
        self.eval()
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        eos_id = stoi["<EOS>"]
        for _ in range(max_new_tokens):
            if ids.shape[1] >= self.cfg["max_seq_len"]:
                break
            logits, _ = self.forward(ids)
            next_logits = logits[0, -1, :].float()
            # Prevent generating PAD/BOS/UNK/control tags inside body
            next_logits[0] = -1e9
            next_logits[1] = -1e9
            next_logits[3:10] = -1e9
            if temperature <= 0.0:
                nxt = int(torch.argmax(next_logits).item())
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < vals[-1]] = -1e9
                probs = F.softmax(next_logits, dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
            if nxt == eos_id:
                break
            ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        return ids[0, len(prompt_ids) :].tolist()


torch.manual_seed(2026)
model = MiniTangGPT(CFG).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"[MODEL] MiniTangGPT initialized from pure random noise | params={n_params:,} ({n_params/1e6:.2f}M)", flush=True)


# ---------------------------------------------------------------------------
# 3. Batching & Evaluation Helpers
# ---------------------------------------------------------------------------
def make_batch(seqs, batch_indices):
    batch = [seqs[i] for i in batch_indices]
    max_len = max(len(s) for s in batch)
    x = torch.zeros((len(batch), max_len - 1), dtype=torch.long)
    y = torch.zeros((len(batch), max_len - 1), dtype=torch.long)
    for row, s in enumerate(batch):
        L = len(s) - 1
        x[row, :L] = torch.tensor(s[:-1], dtype=torch.long)
        y[row, :L] = torch.tensor(s[1:], dtype=torch.long)
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def eval_val_loss(mdl, max_batches=32, batch_size=128):
    mdl.eval()
    total_loss, total_toks = 0.0, 0
    for start in range(0, min(len(val_seqs), max_batches * batch_size), batch_size):
        idxs = list(range(start, min(len(val_seqs), start + batch_size)))
        xb, yb = make_batch(val_seqs, idxs)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, _ = mdl(xb)
            loss_sum = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                yb.view(-1),
                ignore_index=0,
                reduction="sum",
            )
        cnt = int((yb != 0).sum().item())
        total_loss += float(loss_sum.item())
        total_toks += cnt
    avg_nll = total_loss / max(1, total_toks)
    return avg_nll, math.exp(min(avg_nll, 20.0))


def check_meter(form: str, text: str) -> bool:
    expected_clauses = 4 if form in ("<五绝>", "<七绝>") else 8
    expected_len = 5 if form in ("<五绝>", "<五律>") else 7
    clauses = [c.strip() for c in re.split(r"[，。？！\n]", text) if c.strip()]
    if len(clauses) != expected_clauses:
        return False
    return all(len(c) == expected_len and HANZI_RE.match(c) for c in clauses)


EMERGENCE_PROMPTS = [
    ("<七绝>", "秋夜"),
    ("<五绝>", "春晓"),
    ("<七律>", "登楼"),
]

BENCHMARK_PROMPTS = [
    ("<五绝>", "山居"), ("<五绝>", "秋月"), ("<五绝>", "听雨"), ("<五绝>", "送别"), ("<五绝>", "早春"),
    ("<七绝>", "江南"), ("<七绝>", "夜泊"), ("<七绝>", "雪夜"), ("<七绝>", "独酌"), ("<七绝>", "春风"),
    ("<五律>", "登高"), ("<五律>", "旅夜"), ("<五律>", "过故人庄"), ("<五律>", "山行"), ("<五律>", "秋思"),
    ("<七律>", "长安秋望"), ("<七律>", "江楼夜眺"), ("<七律>", "送友人归"), ("<七律>", "春日感怀"), ("<七律>", "边塞行"),
]


def snapshot_emergence(step: int, val_nll: float, val_ppl: float):
    samples = []
    for idx, (form, title) in enumerate(EMERGENCE_PROMPTS):
        pids = encode_poem(form, title)
        out_ids = model.generate(pids, max_new_tokens=76, temperature=0.75, top_k=30, seed=100 + idx)
        txt = decode_ids(out_ids).strip()
        ok = check_meter(form, txt)
        samples.append({"form": form, "title": title, "text": txt, "meter_ok": ok})
    print(f"\n[EMERGENCE Step {step:4d}] val_NLL={val_nll:.3f} val_PPL={val_ppl:.1f}", flush=True)
    for s in samples:
        preview = s["text"].replace("\n", " / ")[:60]
        print(f"  {s['form']}《{s['title']}》 meter={s['meter_ok']}: {preview}", flush=True)
    return {
        "step": step,
        "val_nll": round(val_nll, 4),
        "val_ppl": round(val_ppl, 2),
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# 4. Train From Scratch (12 Epochs with Dropout + Label Smoothing + Best CKPT)
# ---------------------------------------------------------------------------
EPOCHS = 12
BATCH_SIZE = 128
MAX_LR = 1.6e-3
MIN_LR = 1.0e-4
WARMUP_STEPS = 200
LABEL_SMOOTHING = 0.05

steps_per_epoch = (len(train_seqs) + BATCH_SIZE - 1) // BATCH_SIZE
total_steps = EPOCHS * steps_per_epoch
SNAPSHOT_STEPS = {0, 200, 600, 1500, total_steps}

optimizer = torch.optim.AdamW(
    model.parameters(), lr=MAX_LR, betas=(0.9, 0.95), weight_decay=0.1
)
scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

train_curve = []
val_curve = []
emergence_log = []
best_val_nll = 1e9
best_step = 0
best_epoch = 0
best_state_cpu = None

# Step 0 baseline (pure random weights!)
v0_nll, v0_ppl = eval_val_loss(model)
val_curve.append({"step": 0, "epoch": 0, "val_nll": round(v0_nll, 4), "val_ppl": round(v0_ppl, 2)})
emergence_log.append(snapshot_emergence(0, v0_nll, v0_ppl))

print(
    f"\n========== TRAINING FROM SCRATCH ({EPOCHS} epochs, {total_steps} steps, BS={BATCH_SIZE}, drop={CFG['dropout']}, ls={LABEL_SMOOTHING}) ==========",
    flush=True,
)
t_train_start = time.time()
global_step = 0
tokens_seen = 0
torch.cuda.reset_peak_memory_stats()

for ep in range(1, EPOCHS + 1):
    order = rng.permutation(len(train_seqs))
    model.train()
    ep_loss_sum = 0.0
    ep_steps = 0
    for start in range(0, len(order), BATCH_SIZE):
        batch_idxs = order[start : start + BATCH_SIZE]
        xb, yb = make_batch(train_seqs, batch_idxs)
        tokens_seen += int((yb != 0).sum().item())

        global_step += 1
        if global_step <= WARMUP_STEPS:
            lr = MAX_LR * (global_step / float(WARMUP_STEPS))
        else:
            prog = (global_step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
            lr = MIN_LR + (MAX_LR - MIN_LR) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _, loss = model(xb, yb, label_smoothing=LABEL_SMOOTHING)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        lval = float(loss.item())
        ep_loss_sum += lval
        ep_steps += 1
        if global_step % 40 == 0 or global_step == total_steps:
            train_curve.append({"step": global_step, "epoch": ep, "loss": round(lval, 4), "lr": round(lr, 6)})

        if global_step in SNAPSHOT_STEPS and global_step < total_steps:
            vn, vp = eval_val_loss(model)
            val_curve.append({"step": global_step, "epoch": ep, "val_nll": round(vn, 4), "val_ppl": round(vp, 2)})
            emergence_log.append(snapshot_emergence(global_step, vn, vp))
            model.train()

    vn, vp = eval_val_loss(model)
    val_curve.append({"step": global_step, "epoch": ep, "val_nll": round(vn, 4), "val_ppl": round(vp, 2)})
    is_best = ""
    if vn < best_val_nll:
        best_val_nll = vn
        best_step = global_step
        best_epoch = ep
        best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        is_best = " *BEST*"
    elapsed = time.time() - t_train_start
    tok_s = tokens_seen / max(1e-6, elapsed)
    print(
        f"  [Epoch {ep:2d}/{EPOCHS} | Step {global_step:4d}] train_loss={ep_loss_sum/ep_steps:.4f} "
        f"| val_NLL={vn:.4f} val_PPL={vp:.2f} | lr={lr:.2e} | {tok_s/1000:.1f}k tok/s{is_best}",
        flush=True,
    )

train_sec = time.time() - t_train_start
peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
# Restore best generalization checkpoint before final benchmark & INT8 export!
if best_state_cpu is not None:
    model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()})
    print(f"[RESTORE] Loaded best generalization checkpoint from Epoch {best_epoch} (Step {best_step}, val_NLL={best_val_nll:.4f})", flush=True)
final_nll, final_ppl = eval_val_loss(model)
emergence_log.append(snapshot_emergence(best_step, final_nll, final_ppl))

print(
    f"\n[TRAIN DONE] {train_sec:.1f}s | tokens_seen={tokens_seen:,} ({tokens_seen/1e6:.1f}M) "
    f"| Peak VRAM={peak_vram_gb:.2f}GB | Val PPL {v0_ppl:.1f} -> {final_ppl:.2f}",
    flush=True,
)

# ---------------------------------------------------------------------------
# 5. Formal 20-Poem Benchmark (Meter Compliance & Quality)
# ---------------------------------------------------------------------------
print("\n========== BENCHMARK: 20 GENERATED POEMS ==========", flush=True)
bench_outputs = []
meter_pass = 0
for idx, (form, title) in enumerate(BENCHMARK_PROMPTS):
    pids = encode_poem(form, title)
    out_ids = model.generate(pids, max_new_tokens=76, temperature=0.72, top_k=30, seed=500 + idx)
    txt = decode_ids(out_ids).strip()
    ok = check_meter(form, txt)
    meter_pass += int(ok)
    bench_outputs.append({"form": form, "title": title, "text": txt, "meter_ok": ok})
    print(f"  [{'OK' if ok else 'NO'}] {form}《{title}》: {txt.replace(chr(10), ' / ')}", flush=True)

meter_rate = 100.0 * meter_pass / len(BENCHMARK_PROMPTS)
print(f"[BENCHMARK] Strict 5/7-char Meter Compliance: {meter_pass}/{len(BENCHMARK_PROMPTS)} ({meter_rate:.1f}%)", flush=True)


# ---------------------------------------------------------------------------
# 6. Per-Row INT8 Quantization + Parity Check + Export Compact Binary & JS
# ---------------------------------------------------------------------------
print("\n========== EXPORT PER-ROW INT8 WEIGHTS ==========", flush=True)
model.eval()
model_cpu = model.to("cpu").float()

# Build deterministic tensor export list
tensor_specs = []  # (name, tensor, quant_mode: 'int8' | 'f32')
tensor_specs.append(("tok_emb", model_cpu.tok_emb.weight.detach(), "int8"))
for i, layer in enumerate(model_cpu.layers):
    tensor_specs.append((f"l{i}.attn_norm", layer.attn_norm.weight.detach(), "f32"))
    tensor_specs.append((f"l{i}.wq", layer.attn.wq.weight.detach(), "int8"))
    tensor_specs.append((f"l{i}.wk", layer.attn.wk.weight.detach(), "int8"))
    tensor_specs.append((f"l{i}.wv", layer.attn.wv.weight.detach(), "int8"))
    tensor_specs.append((f"l{i}.wo", layer.attn.wo.weight.detach(), "int8"))
    tensor_specs.append((f"l{i}.ffn_norm", layer.ffn_norm.weight.detach(), "f32"))
    tensor_specs.append((f"l{i}.w_gate", layer.ffn.w_gate.weight.detach(), "int8"))
    tensor_specs.append((f"l{i}.w_up", layer.ffn.w_up.weight.detach(), "int8"))
    tensor_specs.append((f"l{i}.w_down", layer.ffn.w_down.weight.detach(), "int8"))
tensor_specs.append(("final_norm", model_cpu.final_norm.weight.detach(), "f32"))

# Pack binary payload + simulate dequantized weights in PyTorch to verify INT8 quality & JS parity!
chunks = []
manifest = []
offset = 0

sim_state = model_cpu.state_dict()
name_to_sd = {
    "tok_emb": "tok_emb.weight",
    "final_norm": "final_norm.weight",
}
for i in range(CFG["n_layers"]):
    name_to_sd[f"l{i}.attn_norm"] = f"layers.{i}.attn_norm.weight"
    name_to_sd[f"l{i}.wq"] = f"layers.{i}.attn.wq.weight"
    name_to_sd[f"l{i}.wk"] = f"layers.{i}.attn.wk.weight"
    name_to_sd[f"l{i}.wv"] = f"layers.{i}.attn.wv.weight"
    name_to_sd[f"l{i}.wo"] = f"layers.{i}.attn.wo.weight"
    name_to_sd[f"l{i}.ffn_norm"] = f"layers.{i}.ffn_norm.weight"
    name_to_sd[f"l{i}.w_gate"] = f"layers.{i}.ffn.w_gate.weight"
    name_to_sd[f"l{i}.w_up"] = f"layers.{i}.ffn.w_up.weight"
    name_to_sd[f"l{i}.w_down"] = f"layers.{i}.ffn.w_down.weight"

for name, tensor, mode in tensor_specs:
    arr = tensor.numpy().astype(np.float32)
    if mode == "int8":
        assert arr.ndim == 2
        rows, cols = arr.shape
        scales = np.max(np.abs(arr), axis=1).astype(np.float32) / 127.0
        scales = np.where(scales == 0.0, 1.0, scales).astype(np.float32)
        q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
        # Dequantized tensor for exact parity check
        deq = q.astype(np.float32) * scales[:, None]
        sim_state[name_to_sd[name]] = torch.from_numpy(deq)

        # Align scales to 4 bytes
        pad_s = (4 - (offset % 4)) % 4
        if pad_s:
            chunks.append(b"\x00" * pad_s)
            offset += pad_s
        scales_bytes = scales.tobytes()
        s_off = offset
        chunks.append(scales_bytes)
        offset += len(scales_bytes)

        q_bytes = q.tobytes()
        q_off = offset
        chunks.append(q_bytes)
        offset += len(q_bytes)
        manifest.append(
            {"name": name, "mode": "int8", "shape": [rows, cols], "s_off": s_off, "q_off": q_off}
        )
    else:
        pad = (4 - (offset % 4)) % 4
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        raw = arr.tobytes()
        manifest.append({"name": name, "mode": "f32", "shape": list(arr.shape), "off": offset})
        chunks.append(raw)
        offset += len(raw)

# Verify INT8 validation perplexity & reference greedy logits for JS parity check!
model_sim = MiniTangGPT(CFG)
model_sim.load_state_dict(sim_state)
model_sim = model_sim.to(device)
int8_nll, int8_ppl = eval_val_loss(model_sim)
print(
    f"[INT8 PARITY] FP32 Val PPL={final_ppl:.3f} -> INT8 Val PPL={int8_ppl:.3f} (delta={int8_ppl - final_ppl:+.3f})",
    flush=True,
)

# Compute exact INT8 reference greedy output & top-5 logits on CPU for Node.js bit-level verification
model_sim_cpu = model_sim.to("cpu").eval()
ref_prompt = encode_poem("<七绝>", "秋夜")
with torch.no_grad():
    ref_logits, _ = model_sim_cpu(torch.tensor([ref_prompt], dtype=torch.long))
    last_l = ref_logits[0, -1, :]
    top5_v, top5_i = torch.topk(last_l, 5)
    ref_top5 = [{"id": int(i), "char": itos[int(i)], "logit": round(float(v), 4)} for v, i in zip(top5_v, top5_i)]
print(f"[REF TOP-5 for <七绝>《秋夜》] {ref_top5}", flush=True)

# Write compact binary: [4-byte magic 'TGPT'][4-byte header_len uint32 LE][UTF-8 JSON header][pad to 4B][binary weights]
header_obj = {
    "cfg": CFG,
    "itos": itos,
    "tensors": manifest,
    "ref_check": {"prompt_ids": ref_prompt, "top5": ref_top5},
}
header_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
pad_h = (4 - ((8 + len(header_bytes)) % 4)) % 4
bin_bytes = b"TGPT" + struct.pack("<I", len(header_bytes)) + header_bytes + (b"\x00" * pad_h) + b"".join(chunks)

bin_path = OUT_DIR / "minitang_gpt_int8.bin"
bin_path.write_bytes(bin_bytes)
bin_mb = len(bin_bytes) / (1024**2)

# Also write base64 JS wrapper for zero-server file:// double-click HTML app!
js_path = OUT_DIR / "model_weights.js"
b64_str = base64.b64encode(bin_bytes).decode("ascii")
js_path.write_text(f'window.TANG_GPT_B64 = "{b64_str}";\n', encoding="utf-8")
js_mb = js_path.stat().st_size / (1024**2)
print(f"[EXPORT] bin={bin_mb:.2f} MB | js_wrapper={js_mb:.2f} MB", flush=True)


# ---------------------------------------------------------------------------
# 7. Plot Training Curve, Val PPL & Emergence Meter Figure
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.alpha": 0.25,
    }
)
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(14.2, 5.2), dpi=200, gridspec_kw={"width_ratios": [1.25, 1.0]}
)
fig.suptitle(
    f"MiniTangGPT ({n_params/1e6:.2f}M Params) Trained 100% From Scratch on Complete Tang Poems ({gpu_name}, 0 CU)",
    fontsize=12.5,
    fontweight="bold",
    y=0.98,
)

tr_x = [p["step"] for p in train_curve]
tr_y = [p["loss"] for p in train_curve]
va_x = [p["step"] for p in val_curve]
va_y = [p["val_nll"] for p in val_curve]
ax1.plot(tr_x, tr_y, color="#93c5fd", lw=1.4, label="Train Loss (step-level)")
ax1.plot(va_x, va_y, "-o", color="#1d4ed8", lw=2.2, ms=3.5, label=f"Held-Out Val NLL ({v0_nll:.2f} -> {final_nll:.2f})")
ax1.axhline(int8_nll, color="#16a34a", ls="--", lw=1.5, label=f"INT8 Export Val NLL ({int8_nll:.2f}, PPL={int8_ppl:.1f})")
ax1.set_xlabel(f"Optimizer Step ({EPOCHS} Epochs, {tokens_seen/1e6:.1f}M Tokens Seen)", fontsize=9.2)
ax1.set_ylabel("Cross-Entropy Loss (NLL)", fontsize=9.5)
ax1.set_title(f"From-Scratch Pre-Training Curve ({train_sec:.0f}s, RoPE+GQA+SwiGLU)", fontsize=10, fontweight="bold")
ax1.grid(True)
ax1.legend(loc="upper right", fontsize=8.3)

# Right panel: Emergence Perplexity (log scale) across milestones + final meter compliance badge
em_steps = [f"Step {e['step']}" for e in emergence_log]
em_ppls = [e["val_ppl"] for e in emergence_log]
colors = ["#dc2626", "#f97316", "#eab308", "#3b82f6", "#0ea5e9", "#16a34a"][: len(em_steps)]
bars = ax2.bar(np.arange(len(em_steps)), em_ppls, color=colors, edgecolor="#1e293b", width=0.58)
ax2.set_yscale("log")
ax2.set_xticks(np.arange(len(em_steps)))
ax2.set_xticklabels(em_steps, fontsize=8.5, rotation=15)
ax2.set_ylabel("Validation Perplexity (Log Scale)", fontsize=9.5)
ax2.set_title(f"Emergence from Random Noise (Final Meter Accuracy: {meter_pass}/{len(BENCHMARK_PROMPTS)} = {meter_rate:.0f}%)", fontsize=9.8, fontweight="bold")
ax2.grid(axis="y", which="both")
for bar, ppl_v in zip(bars, em_ppls):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        ppl_v * 1.18,
        f"{ppl_v:.1f}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
    )
ax2.set_ylim(10, max(em_ppls) * 3.5)

plt.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT_DIR / "fig1_from_scratch_emergence.png", bbox_inches="tight")
plt.close(fig)

total_sec = time.time() - t_global_start
metrics = {
    "meta": {
        "arch": CFG,
        "params": n_params,
        "gpu": gpu_name,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "clean_poems": len(poems),
        "form_counts": form_counts,
        "train_poems": len(train_poems),
        "val_poems": len(val_poems),
        "vocab_char_coverage_pct": round(vocab_cov, 2),
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "best_step": best_step,
        "batch_size": BATCH_SIZE,
        "total_steps": global_step,
        "tokens_seen": tokens_seen,
        "train_sec": round(train_sec, 1),
        "total_runtime_sec": round(total_sec, 1),
        "val_nll_start": round(v0_nll, 4),
        "val_ppl_start": round(v0_ppl, 2),
        "val_nll_final_fp32": round(final_nll, 4),
        "val_ppl_final_fp32": round(final_ppl, 2),
        "val_nll_final_int8": round(int8_nll, 4),
        "val_ppl_final_int8": round(int8_ppl, 2),
        "meter_pass": meter_pass,
        "meter_total": len(BENCHMARK_PROMPTS),
        "meter_rate_pct": round(meter_rate, 1),
        "bin_size_mb": round(bin_mb, 2),
        "js_size_mb": round(js_mb, 2),
    },
    "ref_check": {"prompt_ids": ref_prompt, "top5": ref_top5},
    "emergence_log": emergence_log,
    "benchmark_poems": bench_outputs,
    "val_curve": val_curve,
}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

print(f"\n[DONE] Total {total_sec:.1f}s | bin={bin_mb:.2f}MB | js={js_mb:.2f}MB", flush=True)
print("[FILES]", sorted(p.name for p in OUT_DIR.iterdir()), flush=True)
