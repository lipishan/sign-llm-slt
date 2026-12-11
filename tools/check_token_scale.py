"""How large are the video tokens compared with the LLM's own word embeddings? (read-only)

For a trained checkpoint, runs only the stream encoders + projectors (no LLM layers) over the
clips of a manifest and reports, per stream:
    - the size (L2 norm) of the video tokens given to the LLM (projector output + stream-type vector),
    - their spread per dimension (std over all numbers),
    - the size of the stream-type vector alone,
and, for comparison, the LLM's input embeddings: over the caption tokens of the same clips and over
the whole vocabulary. Nothing is changed or saved except the result JSON.

    conda activate signllm
    python tools/check_token_scale.py --ckpt-dir checkpoints/llm/qwen3_A_s1 --checkpoint checkpoint_last.pt \
        --manifest data/llm/ytasl_fixed_merged/valid.jsonl --feat-root /mnt/pub2/features/SL/ytasl \
        --out feature_checks/token_scale_qwen3_A_s1_epoch1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import partial

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_slt.data import DynamicBatchSampler, collate  # noqa: E402


class Summary:
    """Running mean / std of token norms and of all numbers (per-dimension spread)."""

    def __init__(self):
        self.n = 0
        self.norm_sum = self.norm_sq = 0.0
        self.norms = []                      # kept for the median (one float per token)
        self.num = 0
        self.val_sum = self.val_sq = 0.0

    def add(self, x: torch.Tensor):          # x: (N, H) float32
        nrm = x.norm(dim=-1)
        self.n += nrm.numel()
        self.norm_sum += nrm.sum().item()
        self.norm_sq += (nrm ** 2).sum().item()
        self.norms.append(nrm.cpu())
        self.num += x.numel()
        self.val_sum += x.sum().item()
        self.val_sq += (x ** 2).sum().item()

    def result(self) -> dict:
        if not self.n:
            return {}
        mean = self.norm_sum / self.n
        vmean = self.val_sum / self.num
        return {"tokens": self.n, "norm_mean": round(mean, 4),
                "norm_median": round(torch.cat(self.norms).median().item(), 4),
                "norm_std": round(max(0.0, self.norm_sq / self.n - mean ** 2) ** 0.5, 4),
                "value_std": round(max(0.0, self.val_sq / self.num - vmean ** 2) ** 0.5, 6)}


@torch.no_grad()
def measure(model, ds, device, max_tokens=16384, num_workers=0, progress_seconds=30.0) -> dict:
    from llm_slt.train import to_device
    model.eval()
    names = model.stream_names
    S = len(names)
    n = len(ds)
    sizes = [S * ds.num_frames(i) for i in range(n)]
    sampler = DynamicBatchSampler(sizes, max(max(sizes), max_tokens), shuffle=False)
    dl = DataLoader(Subset(ds, list(range(n))), batch_sampler=sampler, num_workers=num_workers,
                    collate_fn=partial(collate, stream_names=names))
    video = {k: Summary() for k in names}
    text = Summary()
    emb = model.llm.get_input_embeddings()
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    t0 = t_print = time.time()
    done = 0
    for k, batch in enumerate(dl, 1):
        batch = to_device(batch, device)
        with autocast:
            tokens = model.encode_streams(batch["streams"], batch["pad_mask"]).float()    # (B, S*T, H)
        B, T = batch["pad_mask"].shape
        real = ~batch["pad_mask"]
        for s, name in enumerate(names):
            video[name].add(tokens[:, s * T:(s + 1) * T][real])
        ids, valid = model.tokenize_targets(batch["texts"], device)
        text.add(emb(ids)[valid].float())
        done += B
        if time.time() - t_print >= progress_seconds or k == len(sampler):
            t_print = time.time()
            el = t_print - t0
            print(f"[token scale] {done}/{n} clips ({k}/{len(sampler)} batches), "
                  f"~{el / k * (len(sampler) - k) / 60:.1f} min left", flush=True)
    vocab = Summary()
    W = emb.weight.float()
    for i in range(0, W.shape[0], 8192):
        vocab.add(W[i:i + 8192])
    st = model.stream_type.weight.float()
    res = {"video_tokens": {k: v.result() for k, v in video.items()},
           "stream_type_vector_norm": {k: round(st[s].norm().item(), 4) for s, k in enumerate(names)},
           "llm_embeddings_caption_tokens": text.result(),
           "llm_embeddings_whole_vocabulary": vocab.result()}
    ref = res["llm_embeddings_caption_tokens"].get("norm_mean") or 1.0
    res["video_norm_over_caption_embedding_norm"] = {
        k: round(v["norm_mean"] / ref, 2) for k, v in res["video_tokens"].items() if v}
    return res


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
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--max-samples", type=int, default=0, help="first N clips only, for the short test (0 = all)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--progress-seconds", type=float, default=30)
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
    res = {"checkpoint": os.path.join(args.ckpt_dir, args.checkpoint), "manifest": args.manifest, "clips": len(ds),
           **measure(model, ds, device, args.max_tokens, args.num_workers, args.progress_seconds)}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
