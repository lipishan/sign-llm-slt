"""Does the model use the video? Validation loss with real vs swapped videos.

Runs a trained checkpoint over every clip of a manifest twice, with teacher forcing
(the reference caption is given, as in training; nothing is generated):
    real     - each caption with its own clip's streams
    swapped  - each caption with another clip's streams (all streams together; every
               clip gets a different clip's video; fixed seed, so the same swap every run)
and reports the cross-entropy per caption token without label smoothing (nll_loss, as
fairseq) and with the training label smoothing (loss), plus perplexity.

If the swapped nll_loss is about the same as the real one, the model is not using the video.
The bigger the gap, the more the captions depend on the video.

    conda activate signllm
    python tools/check_video_use.py --ckpt-dir checkpoints/llm/qwen3_A_s1 --checkpoint checkpoint_last.pt \
        --manifest data/llm/ytasl_fixed_merged/valid.jsonl --feat-root /mnt/pub2/features/SL/ytasl \
        --out feature_checks/video_use_qwen3_A_s1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



def derangement(n: int, seed: int) -> np.ndarray:
    """donor[i] != i for every i: a random order, each clip takes the next clip's video in it."""
    order = np.random.default_rng(seed).permutation(n)
    donor = np.empty(n, dtype=np.int64)
    donor[order] = np.roll(order, -1)
    return donor


# kept under this name for the tests; the code lives in llm_slt.evaluate (also used by training validation)
from llm_slt.evaluate import _CaptionWithVideo as CaptionWithVideo  # noqa: E402,F401
from llm_slt.evaluate import valid_losses as mean_losses  # noqa: E402


def main(argv=None):
    from llm_slt.evaluate import load_weights
    from llm_slt.model import SignLLM, SignLLMConfig
    from llm_slt.train import make_dataset
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--checkpoint", default="checkpoint_last.pt")
    p.add_argument("--manifest", required=True)
    p.add_argument("--feat-root", required=True)
    p.add_argument("--smplx-root", default=None, help="default: the --smplx-root used in training")
    p.add_argument("--max-tokens", type=int, default=16384, help="token budget per batch")
    p.add_argument("--seed", type=int, default=0, help="seed of the video swap")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--progress-seconds", type=float, default=30)
    p.add_argument("--max-samples", type=int, default=0, help="first N clips only, for the short test (0 = all)")
    p.add_argument("--out", required=True, help="result JSON")
    args = p.parse_args(argv)

    with open(os.path.join(args.ckpt_dir, "train_args.json")) as f:
        targs = json.load(f)
    cfg = SignLLMConfig.load(os.path.join(args.ckpt_dir, "config.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLLM(cfg)
    model.load_trainable_state_dict(load_weights(os.path.join(args.ckpt_dir, args.checkpoint)))
    model.to(device).eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ds = make_dataset({**targs, "feat_root": args.feat_root,
                       "smplx_root": args.smplx_root or targs.get("smplx_root")}, args.manifest,
                      excluded_path=os.path.splitext(args.out)[0] + ".excluded.txt")
    if args.max_samples:
        ds.items, ds.frames = ds.items[:args.max_samples], ds.frames[:args.max_samples]
    n = len(ds)
    print(f"{n} clips", flush=True)
    ls = targs.get("label_smoothing", 0.0)
    real = mean_losses(model, ds, np.arange(n), device, args.max_tokens, ls, args.num_workers,
                       args.progress_seconds, "real")
    donor = derangement(n, args.seed)
    vid = lambda i: ds.items[int(i)]["id"][:11]                   # YouTube video id
    same_video = sum(vid(i) == vid(donor[i]) for i in range(n))
    swapped = mean_losses(model, ds, donor, device, args.max_tokens, ls, args.num_workers,
                          args.progress_seconds, "swapped")
    res = {"checkpoint": os.path.join(args.ckpt_dir, args.checkpoint), "manifest": args.manifest,
           "label_smoothing": ls, "seed": args.seed, "real": real, "swapped": swapped,
           "nll_gap_swapped_minus_real": round(swapped["nll_loss"] - real["nll_loss"], 4),
           "swapped_donor_from_same_video": int(same_video)}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
