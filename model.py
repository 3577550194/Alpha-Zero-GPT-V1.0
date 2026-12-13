# -*- coding: utf-8 -*-
"""Llama-style GPT with RoPE positional encoding (also offers learned absolute PE).

Everything here is plain PyTorch: no `transformers` needed to train.
"""
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class GPTConfig:
    vocab_size: int = 7500
    n_layer: int = 12
    n_head: int = 10
    n_embd: int = 640
    n_ffn: int = 1706
    seq_len: int = 1024
    pos_emb: str = "rope"          # "rope" | "learned"
    rope_theta: float = 10000.0
    rope_scale: float = 1.0        # 线性位置插值：pos = pos * rope_scale（1.0 = 关闭）
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-5
    dropout: float = 0.0
    pad_token_id: int = 0
    init_std: float = 0.02

    @classmethod
    def from_hf_json(cls, path: str) -> "GPTConfig":
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        return cls(
            vocab_size=c["vocab_size"],
            n_layer=c["num_hidden_layers"],
            n_head=c["num_attention_heads"],
            n_embd=c["hidden_size"],
            n_ffn=c["intermediate_size"],
            seq_len=c.get("max_position_embeddings", 1024),
            rope_theta=float(c.get("rope_theta", 10000.0)),
            tie_word_embeddings=bool(c.get("tie_word_embeddings", True)),
            rms_norm_eps=float(c.get("rms_norm_eps", 1e-5)),
            pad_token_id=c.get("pad_token_id", 0),
            init_std=float(c.get("initializer_range", 0.02)),
        )

    def param_count(self) -> dict:
        d, ffn, L, V = self.n_embd, self.n_ffn, self.n_layer, self.vocab_size
        qkv = 3 * d * d
        o = d * d
        mlp = 3 * ffn * d
        per_layer = qkv + o + mlp + 2 * d
        emb = V * d
        pos = self.seq_len * d if self.pos_emb == "learned" else 0
        head = 0 if self.tie_word_embeddings else V * d
        total = L * per_layer + emb + pos + d + head
        return {"embedding": emb, "positional": pos, "lm_head": head,
                "per_layer": per_layer, "layers": L, "total": total}


# --------------------------------------------------------------------------- #
# positional encoding: RoPE
# --------------------------------------------------------------------------- #
def rope_tables(seq_len: int, head_dim: int, base: float, device, dtype=torch.float32):
    """cos/sin caches of shape [seq_len, head_dim]."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)                     # [T, hd/2]
    emb = torch.cat([freqs, freqs], dim=-1)              # [T, hd]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D]; cos/sin: [T, D] -> broadcast over batch and heads."""
    return x * cos[None, None, :, :] + rotate_half(x) * sin[None, None, :, :]


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dt)


class Attention(nn.Module):
    """Multi-head self-attention with RoPE applied to q/k."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x, cos=None, sin=None):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if cos is not None:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.n_embd, cfg.n_ffn, bias=False)
        self.up_proj = nn.Linear(cfg.n_embd, cfg.n_ffn, bias=False)
        self.down_proj = nn.Linear(cfg.n_ffn, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.n_embd, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.n_embd, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos=None, sin=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.n_embd) if cfg.pos_emb == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)
        self._rope = None
        self.rope_scale = getattr(cfg, "rope_scale", 1.0)
        self.gradient_checkpointing = False

    # -- init -------------------------------------------------------------
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)
            with torch.no_grad():
                m.weight[self.cfg.pad_token_id].zero_()

    def load_embedding(self, path: str, verbose: bool = True):
        """Warm-start the token table from an fp16/fp32 safetensors file."""
        from safetensors.torch import load_file
        sd = load_file(path)
        key = "model.embed_tokens.weight" if "model.embed_tokens.weight" in sd else list(sd)[0]
        w = sd[key].float()
        if tuple(w.shape) != tuple(self.wte.weight.shape):
            raise ValueError(f"embedding shape {tuple(w.shape)} != model {tuple(self.wte.weight.shape)}")
        with torch.no_grad():
            self.wte.weight.copy_(w)
            if not self.cfg.tie_word_embeddings:
                self.lm_head.weight.copy_(w)
        if verbose:
            print(f"[model] embedding loaded from {path} {tuple(w.shape)}")
        return self

    # -- rope cache -------------------------------------------------------
    def _get_rope(self, device, dtype):
        cfg = self.cfg
        hd = cfg.n_embd // cfg.n_head
        if cfg.pos_emb != "rope":
            return None, None
        if self._rope is None or self._rope[0].device != device or self._rope[0].shape[0] < cfg.seq_len:
            self._rope = rope_tables(cfg.seq_len, hd, cfg.rope_theta, device)
        cos, sin = self._rope
        cos, sin = cos[: cfg.seq_len], sin[: cfg.seq_len]
        if cos.dtype != dtype:
            cos, sin = cos.to(dtype), sin.to(dtype)
        return cos, sin

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # -- forward ----------------------------------------------------------
    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        B, T = idx.shape
        if T > self.cfg.seq_len:
            raise ValueError(f"sequence length {T} > model seq_len {self.cfg.seq_len}")
        cos, sin = self._get_rope(idx.device, self.wte.weight.dtype)
        if cos is not None:
            if self.rope_scale != 1.0:           # 线性位置插值：pos = pos * scale
                pos = (torch.arange(T, device=idx.device, dtype=torch.float32)
                       * self.rope_scale).long().clamp_(max=cos.shape[0] - 1)
                cos, sin = cos[pos], sin[pos]
            else:                                # 推理时 T 可能短于 seq_len
                cos, sin = cos[:T], sin[:T]
        x = self.wte(idx)
        if self.pos_emb is not None:
            pos = torch.arange(T, device=idx.device)
            x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        for blk in self.h:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=self.cfg.pad_token_id,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.seq_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


def build_model(cfg: GPTConfig, device="cuda", dtype=torch.float32) -> GPT:
    model = GPT(cfg).to(device)
    if dtype != torch.float32:
        model = model.to(dtype)
    return model


def infer_config_from_dir(path: str = ".") -> GPTConfig:
    cfg = GPTConfig.from_hf_json(os.path.join(path, "config.json"))
    return cfg


if __name__ == "__main__":
    c = infer_config_from_dir(".")
    m = GPT(c)
    print(c)
    print("params:", f"{m.num_params():,}", c.param_count())
