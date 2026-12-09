"""SHuBERT checkpoint -> plain weights file for our per-stream SHuBERT, plus a check on real clips.

Run once in the feature_extraction environment (their fairseq is needed to read the checkpoint):

    conda activate feature_extraction
    PYTHONPATH=$HOME/SHuBERT/fairseq python tools/convert_shubert_weights.py \\
        --checkpoint shubert_weights/checkpoint_836_400000.pt \\
        --out shubert_weights/shubert_plain.pt \\
        --features /mnt/pub2/features/SL/ytasl --shubert-feats /mnt/pub2/features/SL/shubert_feats/ytasl \\
        --num-clips 20

1. Loads the checkpoint as their load_model() does and reports which weights their model did not
   find in it (they load with strict=False, which hides this).
2. Saves the weights as plain tensors (readable without fairseq) to --out.
3. On --num-clips random clips, compares our plain-PyTorch SHuBERT with their model:
   all four streams visible (also against the saved SHuBERT feature files), and each stream alone
   with the other three hidden by their own masking code (placeholder vector).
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

from llm_slt.shubert_model import SLOTS, ShubertEncoder  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--features", required=True, help="our .npz feature folder (SHuBERT's inputs)")
    p.add_argument("--shubert-feats", default=None, help="saved SHuBERT outputs (.npy) to compare with")
    p.add_argument("--num-clips", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    from examples.shubert.models.shubert import SHubertConfig, SHubertModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    theirs = SHubertModel(SHubertConfig())
    missing, unexpected = theirs.load_state_dict(sd, strict=False)
    print(f"their model: {len(missing)} weights not in the checkpoint {missing}; "
          f"{len(unexpected)} checkpoint entries not used {unexpected}", flush=True)
    theirs = theirs.eval().to(dev)
    plain = {k: v.detach().cpu().clone() for k, v in theirs.state_dict().items()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(plain, args.out)
    print(f"saved {len(plain)} tensors to {args.out}", flush=True)

    ours = ShubertEncoder()
    ours.load_shubert_state_dict(torch.load(args.out, map_location="cpu"))
    ours = ours.eval().to(dev)

    ids = sorted(f[:-4] for f in os.listdir(args.features) if f.endswith(".npz"))
    random.Random(args.seed).shuffle(ids)
    ids = ids[:args.num_clips]
    worst = {"all": 0.0, "saved_files": None, **{s: 0.0 for s in SLOTS}}
    t0 = time.time()
    for n, cid in enumerate(ids, 1):
        z = np.load(os.path.join(args.features, cid + ".npz"))
        x = {k: torch.from_numpy(z[k].astype(np.float32)).to(dev) for k in SLOTS}
        T = x["face"].shape[0]
        src = [{**x, **{"label_" + k: torch.zeros(T, 1, device=dev) for k in SLOTS}}]
        with torch.no_grad():
            r = theirs.extract_features(src, padding_mask=None, kmeans_labels=None, mask=False)
            ref = torch.stack([lr[-1].squeeze(1) for lr in r["layer_results"]])
            got = ours({k: v[None] for k, v in x.items()})[:, 0]
            worst["all"] = max(worst["all"], (got - ref).abs().max().item())
            if args.shubert_feats:
                f = os.path.join(args.shubert_feats, cid + ".npy")
                if os.path.exists(f):
                    saved = torch.from_numpy(np.load(f).astype(np.float32)).to(dev)
                    worst["saved_files"] = max(worst["saved_files"] or 0.0, (got - saved).abs().max().item())
            for i, s in enumerate(SLOTS):
                mi = torch.ones(1, T, 4, dtype=torch.bool, device=dev)
                mi[:, :, i] = False
                r = theirs.forward(src, None, mask=True, features_only=True, mask_indices=mi)
                ref = torch.stack([lr[-1].squeeze(1) for lr in r["layer_results"]])
                got = ours({s: x[s][None]}, visible=s)[:, 0]
                worst[s] = max(worst[s], (got - ref).abs().max().item())
        print(f"[check] {n}/{len(ids)} clips, {time.time() - t0:.0f} s, largest difference so far "
              + json.dumps({k: None if v is None else round(v, 6) for k, v in worst.items()}), flush=True)
    print("largest absolute difference, ours vs theirs (all four streams, saved files, each stream alone):")
    print(json.dumps({k: None if v is None else round(v, 6) for k, v in worst.items()}, indent=2))


if __name__ == "__main__":
    main()
