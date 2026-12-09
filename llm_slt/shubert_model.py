"""SHuBERT's pretrained transformer in plain PyTorch (no fairseq), run once per stream.

A port of SHuBERT's model code (github.com/ShesterG/shubert,
fairseq/examples/shubert/models/shubert.py + fairseq's wav2vec2 TransformerEncoder), with the
settings their inference uses (SHubertConfig defaults): 12 post-norm layers, width 768, 12 heads,
FFN 3072, GELU, convolutional positions (kernel 32, 16 groups, weight norm). Eval only (no
dropout / layerdrop). tests/llm_slt/test_shubert_model.py checks it gives the same numbers as
their code.

How SHuBERT reads a frame: four pieces (face, left_hand, right_hand: 384-d DINO features;
body_posture: 14-d), each LayerNorm -> own Linear -> 256 numbers; the four blocks side by side
(1024) -> Linear -> 768 -> transformer. In pretraining, hidden pieces were replaced by one learned
placeholder vector (mask_emb, 256 numbers) at the 256-number stage (strategy "random": per stream
and per frame, mask_prob 0.8, span 3).

Per-stream use (our option (a)): keep one piece real and put the placeholder in the other three
slots at every frame, so the output depends only on that one stream. Outputs per layer are the
feed-forward block's output before the residual sum ("layer_result"), as their inference script
saves (layer[-1] of each layer_results entry).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

SLOTS = ("face", "left_hand", "right_hand", "body_posture")
SLOT_NORMS = {"face": "layer_norm_face", "left_hand": "layer_norm_lhand", "right_hand": "layer_norm_rhand",
              "body_posture": "layer_norm_body"}
SLOT_DIMS = {"face": 384, "left_hand": 384, "right_hand": 384, "body_posture": 14}


class _Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, key_pad):                  # x (B, T, d); key_pad (B, T) True = padding
        B, T, d = x.shape
        q, k, v = (p(x).view(B, T, self.h, d // self.h).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        mask = None if key_pad is None else ~key_pad[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)   # scale 1/sqrt(head dim), as fairseq
        return self.out_proj(y.transpose(1, 2).reshape(B, T, d))


class _Layer(nn.Module):
    """fairseq TransformerSentenceEncoderLayer, layer_norm_first=False (post-norm)."""

    def __init__(self, d: int, ffn: int, heads: int):
        super().__init__()
        self.self_attn = _Attention(d, heads)
        self.self_attn_layer_norm = nn.LayerNorm(d, eps=1e-5)
        self.fc1, self.fc2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.final_layer_norm = nn.LayerNorm(d, eps=1e-5)

    def forward(self, x, key_pad):
        x = self.self_attn_layer_norm(x + self.self_attn(x, key_pad))
        layer_result = self.fc2(F.gelu(self.fc1(x)))
        x = self.final_layer_norm(x + layer_result)
        return x, layer_result


class ShubertEncoder(nn.Module):
    def __init__(self, d: int = 768, layers: int = 12, heads: int = 12, ffn: int = 3072,
                 conv_pos: int = 32, conv_groups: int = 16, intermediate: int = 1024):
        super().__init__()
        q = intermediate // 4
        for s in SLOTS:
            setattr(self, SLOT_NORMS[s], nn.LayerNorm(SLOT_DIMS[s], eps=1e-5))
        self.face_proj = nn.Linear(384, q)
        self.left_hand_proj = nn.Linear(384, q)
        self.right_hand_proj = nn.Linear(384, q)
        self.body_posture_proj = nn.Linear(14, q)
        self.mask_emb = nn.Parameter(torch.zeros(1, 1, 1, q))
        self.post_extract_proj = nn.Linear(intermediate, d)
        self.pos_conv = nn.Conv1d(d, d, conv_pos, padding=conv_pos // 2, groups=conv_groups)  # weight norm folded in
        self.pos_remove = 1 if conv_pos % 2 == 0 else 0                                      # fairseq SamePad
        self.layer_norm = nn.LayerNorm(d, eps=1e-5)
        self.layers = nn.ModuleList(_Layer(d, ffn, heads) for _ in range(layers))
        self.num_layers = layers

    @torch.no_grad()
    def load_shubert_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        """Load SHuBERT's own state dict (keys as in their checkpoint['model'])."""
        g, v = sd["encoder.pos_conv.0.weight_g"].float(), sd["encoder.pos_conv.0.weight_v"].float()
        # torch weight_norm with dim=2: weight = g * v / ||v||, norm over every dim except 2
        weight = g * v / v.norm(dim=(0, 1), keepdim=True)
        own = {"pos_conv.weight": weight, "pos_conv.bias": sd["encoder.pos_conv.0.bias"]}
        for k, t in sd.items():
            if k.startswith("encoder.pos_conv") or k.startswith("heads.") or k.startswith("final_proj"):
                continue
            if k in ("layer_norm.weight", "layer_norm.bias"):          # defined in SHuBERT but never used
                continue
            own[k[len("encoder."):] if k.startswith("encoder.") else k] = t
        missing, unexpected = self.load_state_dict(own, strict=False)
        if missing or unexpected:
            raise KeyError(f"SHuBERT weights do not match: missing {missing}, unexpected {unexpected}")

    def forward(self, inputs: Dict[str, torch.Tensor], pad_mask: Optional[torch.Tensor] = None,
                visible: Optional[str] = None) -> torch.Tensor:
        """inputs: {slot: (B, T, dim)} for SHuBERT's four slots (a hidden slot's input may be left out);
        pad_mask (B, T) True = padding; visible: the one real slot (None = all four, as SHuBERT normally).
        Returns (layers, B, T, 768): each layer's output as SHuBERT's inference saves it."""
        ref = next(iter(inputs.values()))
        B, T = ref.shape[:2]
        blocks = []
        for s in SLOTS:
            if visible is None or s == visible:
                x = getattr(self, SLOT_NORMS[s])(inputs[s])
                blocks.append(getattr(self, s + "_proj")(x))
            else:
                blocks.append(self.mask_emb.reshape(1, 1, -1).expand(B, T, -1))
        x = self.post_extract_proj(torch.cat(blocks, dim=-1))
        if pad_mask is not None:
            x = x.masked_fill(pad_mask[..., None], 0.0)
        c = F.gelu(self.pos_conv(x.transpose(1, 2)))
        if self.pos_remove:
            c = c[:, :, :-self.pos_remove]
        x = self.layer_norm(x + c.transpose(1, 2))
        key_pad = pad_mask if pad_mask is not None and pad_mask.any() else None
        outs = []
        for layer in self.layers:
            x, lr = layer(x, key_pad)
            outs.append(lr)
        return torch.stack(outs)


def load_shubert_encoder(path: str) -> ShubertEncoder:
    """From the plain weights file written by tools/convert_shubert_weights.py."""
    sd = torch.load(path, map_location="cpu")
    enc = ShubertEncoder()
    enc.load_shubert_state_dict(sd)
    return enc.eval()
