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
import math
import os
import sys
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_slt.data import DynamicBatchSampler, collate  # noqa: E402


def derangement(n: int, seed: int) -> np.ndarray:
    """donor[i] != i for every i: a random order, each clip takes the next clip's video in it."""
    order = np.random.default_rng(seed).permutation(n)
    donor = np.empty(n, dtype=np.int64)
    donor[order] = np.roll(order, -1)
    return donor


class CaptionWithVideo(Dataset):
    """Clip i's id and caption with clip donor[i]'s streams."""

    def __init__(self, ds, donor):
        self.ds, self.donor = ds, donor

    def __len__(self):
        return len(self.donor)

    def __getitem__(self, i):
        it = self.ds.items[i]
        return {"id": it["id"], "text": it["text"], "streams": self.ds[int(self.donor[i])]["streams"]}


@torch.no_grad()
def mean_losses(model, ds, donor, device, max_tokens, label_smoothing, num_workers=0,
                progress_seconds=30.0, label="real"):
    from llm_slt.train import to_device
    S = len(model.stream_names)
    sizes = [S * ds.num_frames(int(d)) for d in donor]
    sampler = DynamicBatchSampler(sizes, max(max(sizes), max_tokens), shuffle=False)
    dl = DataLoader(CaptionWithVideo(ds, donor), batch_sampler=sampler, num_workers=num_workers,
                    collate_fn=partial(collate, stream_names=model.stream_names))
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    tot_loss = tot_nll = 0.0
    tot_tok = n_clips = 0
    t0 = t_print = time.time()
    for k, batch in enumerate(dl, 1):
        with autocast:
            out = model(to_device(batch, device), label_smoothing=label_smoothing)
        n = out["ntokens"]
        tot_loss += out["loss"].item() * n
        tot_nll += out["nll_loss"].item() * n
        tot_tok += n
        n_clips += len(batch["ids"])
        if time.time() - t_print >= progress_seconds or k == len(sampler):
            t_print = time.time()
            el = t_print - t0
            print(f"[{label}] {n_clips}/{len(donor)} clips ({k}/{len(sampler)} batches)  "
                  f"nll_loss so far {tot_nll / tot_tok:.4f}  ~{el / k * (len(sampler) - k) / 60:.1f} min left",
                  flush=True)
    nll = tot_nll / tot_tok
    return {"nll_loss": round(nll, 4), "loss": round(tot_loss / tot_tok, 4), "perplexity": round(math.exp(nll), 2),
            "clips": n_clips, "caption_tokens": tot_tok}


def main(argv=None):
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
    model.load_trainable_state_dict(torch.load(os.path.join(args.ckpt_dir, args.checkpoint), map_location="cpu"))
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
