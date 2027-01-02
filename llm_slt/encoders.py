"""Per-stream temporal encoder and projector into the LLM embedding space.

StreamEncoder (agreed 2026-12-05): one per stream, trained from scratch.
    input Linear(in_dim -> d_model)
    6 pre-norm Transformer layers: x + Dropout(SelfAttn(LN(x))), x + Dropout(FFN(LN(x)))
        self-attention with rotary positions (RoPE) on queries and keys, 8 heads
        FFN: Linear(d_model -> ffn_dim), GELU, Linear(ffn_dim -> d_model)
    final LayerNorm
Defaults: d_model 1024, 8 heads (128 per head), ffn 2048, dropout 0.1.
Each encoder sees only its own stream. With causal=True a frame attends only to earlier
frames of its stream (the causal ablation); default bidirectional.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def rope_cos_sin(T: int, head_dim: int, device, dtype, base: float = 10000.0):
    """cos, sin of shape (T, head_dim) for rotary positions 0..T-1 (rotate-half layout, as Llama / Qwen)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D); cos/sin: (T, D)."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


class RopeSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = False):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.h, self.hd, self.causal = n_heads, d_model // n_heads, causal
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, key_ok: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d); key_ok: (B, T) True at real frames."""
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        mask = key_ok[:, None, None, :]                                  # (B, 1, 1, T): who may be attended to
        if self.causal:
            mask = mask & torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None, None]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float, causal: bool):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = RopeSelfAttention(d_model, n_heads, causal)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_ok, cos, sin):
        x = x + self.drop(self.attn(self.ln1(x), key_ok, cos, sin))
        return x + self.drop(self.ffn(self.ln2(x)))


class StreamEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 1024, n_layers: int = 6, n_heads: int = 8,
                 ffn_dim: int = 2048, dropout: float = 0.1, causal: bool = False):
        super().__init__()
        self.inp = nn.Linear(in_dim, d_model)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, ffn_dim, dropout, causal) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head_dim = d_model // n_heads

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor, return_layers: bool = False):
        """x: (B, T, in_dim); pad_mask: (B, T) True at padding -> (B, T, d_model)
        (and, with return_layers, the residual stream after the input layer and after each layer)."""
        key_ok = ~pad_mask
        h = self.drop(self.inp(x))
        cos, sin = rope_cos_sin(x.shape[1], self.head_dim, x.device, h.dtype)
        layers = [h]
        for layer in self.layers:
            h = layer(h, key_ok, cos, sin)
            layers.append(h)
        out = self.norm(h).masked_fill(pad_mask[..., None], 0.0)
        return (out, layers) if return_layers else out


class Projector(nn.Module):
    """Encoder width -> LLM hidden size. "mlp": two-layer MLP (as in LLaVA-1.5), the main model;
    "linear": one linear layer (as SHuBERT into ByT5), for the SHuBERT-feature baseline.
    "echo": ECHO's adapter (dyadic-slt-v2 model/encoder.py Adapter): LayerNorm -> Linear -> GELU -> Dropout -> Linear.
    out_norm: RMSNorm on the output with a learned scale that starts at `target_norm` / sqrt(d_llm),
    so the video tokens start at the size of the LLM's word embeddings (L2 norm ~ target_norm)
    and cannot grow without bound (without it they grew to 200-950x the word-embedding size)."""

    def __init__(self, d_in: int, d_llm: int, kind: str = "mlp", out_norm: bool = False, target_norm: float = 1.0,
                 dropout: float = 0.1):
        super().__init__()
        if kind == "mlp":
            self.net = nn.Sequential(nn.Linear(d_in, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm))
        elif kind == "linear":
            self.net = nn.Linear(d_in, d_llm)
        elif kind == "echo":
            self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_llm), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(d_llm, d_llm))
        else:
            raise ValueError(f"projector must be 'mlp', 'linear' or 'echo', not {kind!r}")
        self.norm = None
        if out_norm:
            self.norm = nn.RMSNorm(d_llm, eps=1e-6)
            with torch.no_grad():
                self.norm.weight.fill_(target_norm / d_llm ** 0.5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.net(h)
        return self.norm(h) if self.norm is not None else h
