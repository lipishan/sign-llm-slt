"""SHuBERT's own pretrained model (their code), run once per stream with the other streams hidden.

Uses SHuBERT's code directly: github.com/ShesterG/shubert, fairseq/examples/shubert/models/shubert.py,
with their fairseq copy on the path (PYTHONPATH=<SHuBERT repo>/fairseq; Python 3.10 environment).
The model is built and loaded exactly as their features/shubert_inference.py load_model() does
(SHubertConfig() defaults, state dict from checkpoint['model'], strict=False), and kept frozen.

How SHuBERT reads a frame: four pieces (face, left_hand, right_hand: 384-d DINO features;
body_posture: 14-d), each normalized and projected to 256 numbers, placed side by side, then its
12-layer transformer. In pretraining, hidden pieces were replaced by one learned placeholder vector
(mask_emb) by its apply_mask() (strategy "random": per stream and frame).

Per stream (option (a)): we call their forward() with mask=True and mask_indices that hide the
other three slots at every frame, so their own apply_mask() puts the placeholder there and the
output depends only on the one real stream. Outputs per layer are what their inference saves:
layer[-1] of each entry of layer_results (the feed-forward output before the residual sum).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

SLOTS = ("face", "left_hand", "right_hand", "body_posture")
SLOT_DIMS = {"face": 384, "left_hand": 384, "right_hand": 384, "body_posture": 14}


def load_their_model(checkpoint_path: str):
    """As their load_model(): SHubertConfig defaults, weights from checkpoint['model'], strict=False.
    Also prints what strict=False would hide (weights not found / not used)."""
    from examples.shubert.models.shubert import SHubertConfig, SHubertModel
    model = SHubertModel(SHubertConfig())
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)   # fairseq checkpoint objects
    sd = ckpt["model"] if "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"SHuBERT checkpoint {checkpoint_path}: {len(missing)} model weights not in it {list(missing)}; "
          f"{len(unexpected)} checkpoint entries not used {list(unexpected)}", flush=True)
    return model.eval()


class ShubertPerStream(nn.Module):
    """SHuBERT (their model); forward() runs it with only one slot visible.
    trainable=False: frozen, always in eval mode. trainable=True: fine-tuned with the rest of the model (as SHuBERT
    for translation, Sec. 4.2), with its own dropout in training mode (SHubertConfig defaults, as their loading)."""

    def __init__(self, checkpoint_path: str = "", model: Optional[nn.Module] = None, trainable: bool = False):
        super().__init__()
        self.model = model if model is not None else load_their_model(checkpoint_path)
        self.trainable = trainable
        for p in self.model.parameters():
            p.requires_grad_(trainable)
        self.model.eval()
        self.num_layers = len(self.model.encoder.layers)

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.trainable:                    # frozen: always eval (no dropout)
            self.model.eval()
        return self

    def forward(self, x: torch.Tensor, slot: str, pad_mask: Optional[torch.Tensor] = None,
                visible_only: bool = True) -> torch.Tensor:
        """x: (B, T, dim of `slot`) the real stream; pad_mask (B, T) True = padding.
        Returns (layers, B, T, 768)."""
        with torch.set_grad_enabled(self.trainable and torch.is_grad_enabled()):
            return self._run(x, slot, pad_mask, visible_only)

    def _run(self, x, slot, pad_mask, visible_only):
        B, T, _ = x.shape
        dev = x.device
        source = []
        for b in range(B):
            s = {k: (x[b] if k == slot else torch.zeros(T, SLOT_DIMS[k], device=dev)) for k in SLOTS}
            s.update({"label_" + k: torch.zeros(T, 1, device=dev) for k in SLOTS})
            source.append(s)
        hide = torch.ones(B, T, len(SLOTS), dtype=torch.bool, device=dev)
        if not getattr(self, "hide_all", False):  # hide_all: every slot = placeholder (all-hidden control)
            hide[:, :, SLOTS.index(slot)] = False
        pm = pad_mask if pad_mask is not None and pad_mask.any() else None
        if visible_only:
            r = self.model.forward(source, pm, mask=True, features_only=True, mask_indices=hide)
        else:                                     # all four given (used by the check against saved files)
            r = self.model.forward(source, pm, mask=False, features_only=True)
        return torch.stack([lr[-1].transpose(0, 1) for lr in r["layer_results"]])      # (L, B, T, D)


def run_all_streams(wrap: "ShubertPerStream", inputs: dict, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """SHuBERT's normal use (control A): all four slots visible, one pass, their forward(mask=False).
    inputs: {slot: (B, T, dim)}. Returns (layers, B, T, 768). Trains if wrap.trainable."""
    with torch.set_grad_enabled(wrap.trainable and torch.is_grad_enabled()):
        ref = inputs["face"]
        B, T, _ = ref.shape
        dev = ref.device
        source = []
        for b in range(B):
            s = {k: inputs[k][b] for k in SLOTS}
            s.update({"label_" + k: torch.zeros(T, 1, device=dev) for k in SLOTS})
            source.append(s)
        pm = pad_mask if pad_mask is not None and pad_mask.any() else None
        r = wrap.model.forward(source, pm, mask=False, features_only=True)
        return torch.stack([lr[-1].transpose(0, 1) for lr in r["layer_results"]])
