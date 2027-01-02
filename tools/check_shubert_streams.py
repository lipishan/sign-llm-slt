"""Check SHuBERT (their code) in the training environment on real clips, before training with it.

    PYTHONPATH=$HOME/SHuBERT/fairseq python tools/check_shubert_streams.py \\
        --checkpoint shubert_weights/checkpoint_836_400000.pt --features /mnt/pub2/features/SL/ytasl \\
        --shubert-feats /mnt/pub2/features/SL/shubert_feats/ytasl --num-clips 20

1. Loads the checkpoint as their load_model() does and prints what their strict=False loading hides.
2. All four streams visible: compares with the SHuBERT feature files saved earlier by
   tools/shubert_inference.py (same model, other environment): largest absolute difference, the
   largest value (for scale), relative difference ||ours - saved|| / ||saved|| and the lowest
   per-frame cosine similarity.
3. Each stream alone (others hidden by their placeholder): output shape, and how different it is
   from the all-streams output (it should differ: the other streams are no longer seen).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_slt.shubert_streams import SLOTS, ShubertPerStream  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--shubert-feats", required=True)
    p.add_argument("--num-clips", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wrap = ShubertPerStream(args.checkpoint).to(dev)
    ids = sorted(f[:-4] for f in os.listdir(args.shubert_feats) if f.endswith(".npy") and not f.endswith(".partial.npy"))
    random.Random(args.seed).shuffle(ids)
    ids = ids[:args.num_clips]
    worst_saved, rel_alone = 0.0, {s: [] for s in SLOTS}
    rel_saved, cos_saved, max_val = [], [], 0.0
    norm_ratio = {s: [] for s in SLOTS}
    t0 = time.time()
    for n, cid in enumerate(ids, 1):
        z = np.load(os.path.join(args.features, cid + ".npz"))
        x = {k: torch.from_numpy(z[k].astype(np.float32)).to(dev)[None] for k in SLOTS}
        T = x["face"].shape[1]
        src = [{**{k: v[0] for k, v in x.items()}, **{"label_" + k: torch.zeros(T, 1, device=dev) for k in SLOTS}}]
        with torch.no_grad():
            r = wrap.model.extract_features(src, padding_mask=None, kmeans_labels=None, mask=False)
        allv = torch.stack([lr[-1].squeeze(1) for lr in r["layer_results"]])            # (L, T, D)
        saved = torch.from_numpy(np.load(os.path.join(args.shubert_feats, cid + ".npy")).astype(np.float32)).to(dev)
        worst_saved = max(worst_saved, (allv - saved).abs().max().item())
        max_val = max(max_val, saved.abs().max().item())
        rel_saved.append(((allv - saved).norm() / saved.norm()).item())
        cos_saved.append(torch.nn.functional.cosine_similarity(allv, saved, dim=-1).min().item())
        for s in SLOTS:
            alone = wrap(x[s], s)[:, 0]
            assert alone.shape == allv.shape, (alone.shape, allv.shape)
            rel_alone[s].append(((alone - allv).norm() / allv.norm()).item())
            norm_ratio[s].append((alone.norm() / allv.norm()).item())
        print(f"[check] {n}/{len(ids)} clips, {time.time() - t0:.0f} s, largest difference vs saved files so far "
              f"{worst_saved:.6f} (largest value {max_val:.1f}; relative {max(rel_saved):.2e})", flush=True)
    res = {"clips": len(ids), "largest_abs_difference_vs_saved_files": round(worst_saved, 6),
           "largest_abs_value_in_saved_files": round(max_val, 3),
           "relative_difference_vs_saved_files_max": float(f"{max(rel_saved):.3e}"),
           "relative_difference_vs_saved_files_mean": float(f"{np.mean(rel_saved):.3e}"),
           "lowest_per_frame_cosine_vs_saved_files": round(min(cos_saved), 6),
           "one_stream_alone_size_over_all_streams_size": {s: round(float(np.mean(v)), 4) for s, v in norm_ratio.items()},
           "one_stream_alone_vs_all_streams_relative_difference": {s: round(float(np.mean(v)), 4)
                                                                   for s, v in rel_alone.items()}}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
