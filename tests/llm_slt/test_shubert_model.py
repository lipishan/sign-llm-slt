"""Our plain-PyTorch SHuBERT (llm_slt/shubert_model.py) against SHuBERT's own fairseq code.

Needs their fairseq copy importable (Python 3.10 + their fairseq on PYTHONPATH); skipped otherwise:
    PYTHONPATH=<SHuBERT repo>/fairseq python -m pytest tests/llm_slt/test_shubert_model.py
Random weights (same in both models): checks the computation, not a checkpoint.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

shubert = pytest.importorskip("examples.shubert.models.shubert")

from llm_slt.shubert_model import SLOTS, ShubertEncoder  # noqa: E402


def _theirs(seed=0):
    torch.manual_seed(seed)
    m = shubert.SHubertModel(shubert.SHubertConfig()).eval()
    with torch.no_grad():                       # make every weight non-trivial (layer norms, mask_emb, ...)
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return m


def _source(T, seed):
    g = torch.Generator().manual_seed(seed)
    d = {"face": 384, "left_hand": 384, "right_hand": 384, "body_posture": 14}
    s = {k: torch.randn(T, n, generator=g) for k, n in d.items()}
    for k in d:
        s["label_" + k] = torch.zeros(T, 1)
    return s


def _their_layers(m, src, mask_indices=None):
    with torch.no_grad():
        if mask_indices is None:
            r = m.extract_features([src], padding_mask=None, kmeans_labels=None, mask=False)
        else:
            r = m.forward([src], None, mask=True, features_only=True, mask_indices=mask_indices)
    return torch.stack([lr[-1].squeeze(1) for lr in r["layer_results"]])        # (L, T, 768)


@pytest.mark.parametrize("T", [7, 10])                   # odd T: fairseq pads to a multiple of 2
def test_same_as_shubert_all_streams(T):
    m = _theirs()
    ours = ShubertEncoder().eval()
    ours.load_shubert_state_dict(m.state_dict())
    src = _source(T, 1)
    ref = _their_layers(m, src)
    with torch.no_grad():
        got = ours({k: src[k][None] for k in SLOTS})[:, 0]
    assert got.shape == ref.shape == (12, T, 768)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4), (got - ref).abs().max()


@pytest.mark.parametrize("visible", SLOTS)
def test_same_as_shubert_masking_for_one_stream(visible):
    """Hiding the other three streams with SHuBERT's own masking code gives the same as ours."""
    m = _theirs(2)
    ours = ShubertEncoder().eval()
    ours.load_shubert_state_dict(m.state_dict())
    T = 9
    src = _source(T, 3)
    mi = torch.ones(1, T, 4, dtype=torch.bool)
    mi[:, :, SLOTS.index(visible)] = False
    ref = _their_layers(m, src, mask_indices=mi)
    with torch.no_grad():
        got = ours({visible: src[visible][None]}, visible=visible)[:, 0]
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4), (got - ref).abs().max()
    # the output depends only on the visible stream
    src2 = _source(T, 4)
    src2[visible] = src[visible]
    ref2 = _their_layers(m, src2, mask_indices=mi)
    assert torch.allclose(ref, ref2, atol=1e-6)


def test_batched_with_padding_equals_one_by_one():
    m = _theirs(5)
    ours = ShubertEncoder().eval()
    ours.load_shubert_state_dict(m.state_dict())
    lens = [6, 11]
    srcs = [_source(t, 10 + i) for i, t in enumerate(lens)]
    Tm = max(lens)
    batch = {k: torch.zeros(2, Tm, srcs[0][k].shape[1]) for k in SLOTS}
    pad = torch.ones(2, Tm, dtype=torch.bool)
    for b, (s, t) in enumerate(zip(srcs, lens)):
        for k in SLOTS:
            batch[k][b, :t] = s[k]
        pad[b, :t] = False
    with torch.no_grad():
        for vis in (None, "left_hand"):
            out = ours(batch, pad, visible=vis)
            for b, (s, t) in enumerate(zip(srcs, lens)):
                one = ours({k: s[k][None] for k in SLOTS}, visible=vis)[:, 0]
                assert torch.allclose(out[:, b, :t], one, atol=1e-4), (out[:, b, :t] - one).abs().max()
