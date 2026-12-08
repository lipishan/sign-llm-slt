"""Random subset of a manifest, for the overfitting check (can the model learn these captions from the video?).

Picks N clips at random (fixed seed) among the clips that have a feature file in every given folder,
and writes them as a new manifest folder with the same rows as both train.jsonl and valid.jsonl, so
training validates on the clips it trains on.

    python tools/make_subset_manifest.py --manifest data/llm/ytasl_fixed_merged/train.jsonl --n 500 \\
        --feat-root /mnt/pub2/features/SL/ytasl /mnt/pub2/features/SL/shubert_feats/ytasl \\
        --out data/llm/ytasl_overfit500
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def file_ids(folder: str) -> set:
    out = set()
    for e in os.scandir(folder):
        for ext in (".npz", ".npy"):
            if e.name.endswith(ext) and not e.name.endswith(".partial" + ext):
                out.add(e.name[: -len(ext)])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--n", type=int, required=True, help="number of clips")
    p.add_argument("--feat-root", nargs="+", required=True,
                   help="feature folders; only clips with a file in all of them are picked")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="output folder (train.jsonl, valid.jsonl)")
    args = p.parse_args(argv)

    rows = [json.loads(l) for l in open(args.manifest) if l.strip()]
    have = None
    for folder in args.feat_root:
        print(f"listing {folder} ...", flush=True)
        ids = file_ids(folder)
        have = ids if have is None else have & ids
    ok = [i for i, r in enumerate(rows) if r["id"] in have]
    print(f"{len(rows)} clips in the manifest, {len(ok)} with files in every folder", flush=True)
    if args.n > len(ok):
        raise SystemExit(f"--n {args.n} is more than the {len(ok)} clips available")
    pick = sorted(np.random.default_rng(args.seed).choice(ok, size=args.n, replace=False).tolist())
    os.makedirs(args.out, exist_ok=True)
    text = "".join(json.dumps(rows[i]) + "\n" for i in pick)
    for split in ("train", "valid"):
        with open(os.path.join(args.out, f"{split}.jsonl"), "w") as f:
            f.write(text)
    videos = len({rows[i]["id"][:11] for i in pick})
    print(f"wrote {args.n} clips from {videos} videos to {args.out}/train.jsonl and valid.jsonl (same rows)", flush=True)


if __name__ == "__main__":
    main()
