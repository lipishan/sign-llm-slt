"""How much does the generation limit (max_new_tokens) change BLEU? One run gives every limit.

Greedy decoding picks one token at a time and never revisits a choice, so decoding with a limit of
L tokens gives exactly the first L tokens of decoding with a larger limit (and the same output for
every caption that ends before L). So this tool decodes once with Qwen's own limit (2048) and scores
the outputs cut at each smaller limit as well: the same numbers as separate runs, for one run's time.

Also reports how long the reference captions are in tokens (whole manifest), to see what a limit
must allow.

    conda activate signllm310
    PYTHONPATH=$HOME/SHuBERT/fairseq python tools/check_generation_limit.py \\
        --ckpt-dir checkpoints/llm/qwen3_shubert_s1 --checkpoint checkpoint_resume.pt \\
        --manifest data/llm/ytasl_fixed_merged/valid.jsonl --feat-root /mnt/pub2/features/SL/ytasl \\
        --num-clips 500 --out feature_checks/generation_limit_qwen3_shubert_s1_step18000.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_weights(path: str) -> dict:
    """A trainable-weights file, or the 'model' part of checkpoint_resume.pt."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd["model"] if isinstance(sd, dict) and "model" in sd and "opt" in sd else sd


def main(argv=None):
    from llm_slt.evaluate import length_stats, score, translate
    from llm_slt.model import SignLLM, SignLLMConfig
    from llm_slt.train import make_dataset
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--checkpoint", default="checkpoint_last.pt", help="also accepts checkpoint_resume.pt")
    p.add_argument("--manifest", required=True)
    p.add_argument("--feat-root", required=True)
    p.add_argument("--num-clips", type=int, default=500, help="random clips, fixed seed (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limits", type=int, nargs="+", default=[2048, 1024, 512, 256, 128])
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--progress-seconds", type=float, default=30)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    with open(os.path.join(args.ckpt_dir, "train_args.json")) as f:
        targs = json.load(f)
    cfg = SignLLMConfig.load(os.path.join(args.ckpt_dir, "config.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLLM(cfg)
    model.load_trainable_state_dict(load_weights(os.path.join(args.ckpt_dir, args.checkpoint)))
    model.to(device).eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ds = make_dataset({**targs, "feat_root": args.feat_root}, args.manifest,
                      excluded_path=os.path.splitext(args.out)[0] + ".excluded.txt")

    ref_tok = np.array([len(model.tokenizer(it["text"], add_special_tokens=False)["input_ids"]) for it in ds.items])
    ref_stats = {"clips": int(len(ref_tok)), "mean": round(float(ref_tok.mean()), 1),
                 "p99": int(np.percentile(ref_tok, 99)), "p99_9": int(np.percentile(ref_tok, 99.9)),
                 "max": int(ref_tok.max())}
    print("reference caption length in tokens (whole manifest):", json.dumps(ref_stats), flush=True)

    if args.num_clips and args.num_clips < len(ds):
        pick = sorted(np.random.default_rng(args.seed).choice(len(ds), args.num_clips, replace=False).tolist())
        ds.items = [ds.items[i] for i in pick]
        ds.frames = [ds.frames[i] for i in pick]
    top = max(args.limits)
    hyps, refs, ids, tok = translate(model, ds, device, max_tokens=args.max_tokens, max_new_tokens=top,
                                     progress_seconds=args.progress_seconds, label=f"decode (limit {top})",
                                     return_token_ids=True)
    res = {"checkpoint": os.path.join(args.ckpt_dir, args.checkpoint), "manifest": args.manifest,
           "clips": len(ids), "videos": len({i[:11] for i in ids}), "reference_tokens": ref_stats, "by_limit": {}}
    for L in sorted(args.limits, reverse=True):
        h = [model.tokenizer.decode(t[:L], skip_special_tokens=True).strip() for t in tok]
        n = [min(len(t), L) for t in tok]
        res["by_limit"][str(L)] = {**{k: v for k, v in score(h, refs).items() if not k.endswith("signature")},
                                   **length_stats(h, refs, n, L)}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
