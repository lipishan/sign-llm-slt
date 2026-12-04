"""Does MediaPipe's memory of the previous clip change the results for the next clip?

SHuBERT's MediaPipe Holistic (and ours, same setup) tracks the person from frame to frame and
is not reset between clips, so a clip's result may depend on which clip ran before it.

For each target clip, the same pipeline code and flags as the extraction run, three times:
  fresh     new MediaPipe, target clip only
  fresh2    new MediaPipe again, target clip only   (control: should equal "fresh")
  after     new MediaPipe, another clip first, then the target clip
and compares their body points, face / hand boxes, detections and DINO features (as saved, float16),
for the first 10 frames and for the rest. Also compares each run with the saved .npz.
Nothing is written except the report.

    conda activate feature_extraction
    python tools/check_mediapipe_memory.py --feat-dir /mnt/pub2/features/SL/ytasl --num-clips 1 \\
        --report mediapipe_memory.json -- <same extract_features flags as the run>
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_features as ef  # noqa: E402

FIRST = 10                                   # "first frames" = frames 0..9
BOXES = ["face", "left_hand", "right_hand"]


def run(xargs, clips, index, dino, device, dtype):
    """New MediaPipe (fresh ClipCropper), process `clips` in order; return the last clip's result + features."""
    cropper = ef.ClipCropper(xargs)
    item = None
    for cid in clips:
        with contextlib.redirect_stdout(io.StringIO()):
            item = cropper(cid, index[cid])
    feats = {s: ef.dino_embed(dino["face"] if s in ef.FACE_STREAMS else dino["hand"],
                              item["crops"][s], device, dtype, xargs.dino_batch_size) for s in ef.STREAMS}
    return {"body": item["body"], "boxes": item["boxes"], "found": item["found"], "feats": feats}


def _split(values, n):
    """mean over the first FIRST frames and over the rest (None if empty)."""
    v = np.asarray(values, dtype=np.float64)
    f, r = v[:min(FIRST, n)], v[min(FIRST, n):]
    return [None if not len(f) else float(np.nanmean(f)), None if not len(r) else float(np.nanmean(r))]


def compare(x, y):
    """Per-quantity differences between two runs of the same clip: [first 10 frames, rest]."""
    n = len(x["body"])
    out = {"frames": n}
    bx, by = x["body"].astype(np.float64), y["body"].astype(np.float64)
    valid = (bx > -9000).all(1) & (by > -9000).all(1)
    d = np.where(valid, np.abs(bx - by).mean(1), np.nan)
    out["body_points_mean_abs_diff"] = _split(d, n)
    out["body_identical_frames"] = int((bx == by).all(1).sum())
    for k in BOXES:
        a, b = x["boxes"][k].astype(np.float64), y["boxes"][k].astype(np.float64)
        ca, cb = (a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2
        shift = np.linalg.norm(ca - cb, axis=1) * 100                      # % of frame size
        out[f"{k}_box_centre_shift_pct"] = _split(shift, n)
        out[f"{k}_detected_in_one_run_only"] = int((np.isnan(a[:, 0]) != np.isnan(b[:, 0])).sum())
    out["detection_flags_agree_pct"] = float((x["found"] == y["found"]).mean() * 100)
    for s in ef.STREAMS:
        fa, fb = x["feats"][s].astype(np.float64), y["feats"][s].astype(np.float64)
        cos = (fa * fb).sum(1) / np.maximum(np.linalg.norm(fa, axis=1) * np.linalg.norm(fb, axis=1), 1e-12)
        out[f"{s}_feature_cosine"] = _split(cos, n) + [float(cos.min()) if n else None]
    return out


def saved_as_run(z):
    return {"body": z["body_posture"], "found": z["found"],
            "boxes": {k: z[f"{k}_box"] for k in BOXES}, "feats": {s: z[s] for s in ef.STREAMS}}


def fmt(v):
    if v is None:
        return "   -   "
    return f"{v:7.4f}" if abs(v) < 100 else f"{v:7.1f}"


def print_table(title, c):
    print(f"\n  {title}  ({c['frames']} frames)")
    print(f"    {'':40s} {'first 10':>9s} {'rest':>9s} {'min':>9s}")
    print(f"    {'body points, mean |diff|':40s} {fmt(c['body_points_mean_abs_diff'][0]):>9s} "
          f"{fmt(c['body_points_mean_abs_diff'][1]):>9s}   (identical frames: {c['body_identical_frames']})")
    for k in BOXES:
        v = c[f"{k}_box_centre_shift_pct"]
        print(f"    {k + ' box centre shift, % of frame':40s} {fmt(v[0]):>9s} {fmt(v[1]):>9s}   "
              f"(detected in one run only: {c[f'{k}_detected_in_one_run_only']} frames)")
    print(f"    {'detection flags agree (%)':40s} {c['detection_flags_agree_pct']:9.2f}")
    for s in ef.STREAMS:
        v = c[f"{s}_feature_cosine"]
        print(f"    {s + ' feature cosine':40s} {fmt(v[0]):>9s} {fmt(v[1]):>9s} {fmt(v[2]):>9s}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: check_mediapipe_memory.py [own options] -- [extract_features options]")
    own, extract_argv = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feat-dir", required=True, help="saved .npz features")
    p.add_argument("--num-clips", type=int, default=1, help="target clips to test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", required=True, help="JSON file for the results")
    args = p.parse_args(own)
    xargs = ef.parse_args(extract_argv)
    xargs.max_frames_per_clip = 0

    import torch
    index = ef.index_videos(xargs.video_dir)
    done = {f[:-4] for f in os.listdir(args.feat_dir) if f.endswith(".npz") and not f.endswith(".partial.npz")}
    ids = sorted(done & set(index))
    rng = random.Random(args.seed)
    picks = rng.sample(ids, 2 * args.num_clips)
    pairs = [(picks[2 * i], picks[2 * i + 1]) for i in range(args.num_clips)]   # (target, clip run before it)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, xargs.dtype)
    dino = {"face": ef.load_dino(xargs.dino_face, device), "hand": ef.load_dino(xargs.dino_hand, device)}

    report = []
    t0 = time.time()
    for k, (target, prev) in enumerate(pairs, 1):
        print(f"\n[{k}/{len(pairs)}] target {target}  (clip run before it in 'after': {prev})", flush=True)
        runs = {}
        for name, clips in [("fresh", [target]), ("fresh2", [target]), ("after", [prev, target])]:
            tr = time.time()
            runs[name] = run(xargs, clips, index, dino, device, dtype)
            print(f"  run '{name}' done in {time.time() - tr:.0f}s (elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
        saved = saved_as_run(np.load(os.path.join(args.feat_dir, target + ".npz")))
        rec = {"target": target, "previous_clip": prev,
               "fresh_vs_fresh2": compare(runs["fresh"], runs["fresh2"]),
               "fresh_vs_after": compare(runs["fresh"], runs["after"]),
               "fresh_vs_saved": compare(runs["fresh"], saved),
               "after_vs_saved": compare(runs["after"], saved)}
        report.append(rec)
        print_table("fresh vs fresh2 (control: should be identical)", rec["fresh_vs_fresh2"])
        print_table("fresh vs after another clip (effect of MediaPipe memory)", rec["fresh_vs_after"])
        print_table("fresh vs saved .npz", rec["fresh_vs_saved"])
        print_table("after vs saved .npz", rec["after_vs_saved"])

    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nreport: {args.report}")


if __name__ == "__main__":
    main()
