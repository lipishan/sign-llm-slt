"""Merge manifest rows that share a clip id into one row (decision 2026-12-05, option B).

Some clips appear on several rows: the same video segment paired with consecutive subtitle
lines (or exact duplicate rows). One row per clip is kept, with its distinct captions joined
in their manifest order by a space; exact duplicates collapse to one caption. The first row's
other fields (e.g. num_frames) are kept. The input manifests are not changed.

    python tools/merge_repeated_captions.py --in-dir data/llm/ytasl_final --out-dir data/llm/ytasl_final_merged
"""
from __future__ import annotations

import argparse
import json
import os


def merge_rows(rows):
    order, by_id = [], {}
    for r in rows:
        if r["id"] not in by_id:
            by_id[r["id"]] = {**r, "_texts": []}
            order.append(r["id"])
        t = r["text"].strip()
        if t not in by_id[r["id"]]["_texts"]:
            by_id[r["id"]]["_texts"].append(t)
    out = []
    for i in order:
        r = by_id[i]
        texts = r.pop("_texts")
        out.append({**r, "text": " ".join(texts)})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    for s in args.splits:
        with open(os.path.join(args.in_dir, f"{s}.jsonl")) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        merged = merge_rows(rows)
        texts = {}
        for r in rows:
            texts.setdefault(r["id"], []).append(r["text"].strip())
        rep = [i for i, t in texts.items() if len(t) > 1]
        joined = sum(len(set(texts[i])) > 1 for i in rep)
        with open(os.path.join(args.out_dir, f"{s}.jsonl"), "w") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged))
        print(f"{s}: {len(rows)} rows -> {len(merged)} rows; {len(rep)} clips had several rows"
              f" ({joined} with different captions joined, {len(rep) - joined} exact duplicates)", flush=True)


if __name__ == "__main__":
    main()
