"""Two checks on already-extracted clips (same 50 clips as compare_dino_precision.py by default).

Check 1, frame shift: is each saved feature frame lined up with the right video frame?
    Saved frame t is compared with today's frames t-2 .. t+2 (same code and flags as the run).
    If a shift other than 0 matches clearly better, the saved features are off by that many frames.

Check 2, signer box: did the big run cut the signer out of the video in the same place as today?
    The box saved in the run's clip_stats_shard*.jsonl is compared with today's box. The crop uses
    whole pixels (int), so the crop region is the same only if the rounded box is the same.

Nothing is written except the report.

    conda activate feature_extraction
    python tools/check_shift_and_box.py --feat-dir /mnt/pub2/features/SL/ytasl --num-clips 50 \\
        --report shift_and_box.json -- <same extract_features flags as the run>
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import io
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_features as ef  # noqa: E402

SHIFTS = [-2, -1, 0, 1, 2]


def cos_rows(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def shifted_cos(saved, today, k):
    """mean cosine of saved[t] vs today[t + k] over the frames both have."""
    n = min(len(saved), len(today))
    if k >= 0:
        a, b = saved[:n - k], today[k:n]
    else:
        a, b = saved[-k:n], today[:n + k]
    return float(cos_rows(a, b).mean()) if len(a) else float("nan")


def crop_region(box, width, height):
    """The pixel region signer_crop.crop_to_box actually cuts."""
    if box is None:
        return None
    return (int(max(box[0], 0)), int(max(box[1], 0)), int(min(box[2], width)), int(min(box[3], height)))


def load_clip_stats(feat_dir):
    stats = {}
    for f in sorted(glob.glob(os.path.join(feat_dir, "clip_stats_shard*.jsonl"))):
        for line in open(f):
            if line.strip():
                d = json.loads(line)
                stats[d["id"]] = d                      # a later line (re-run) replaces an earlier one
    return stats


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: check_shift_and_box.py [own options] -- [extract_features options]")
    own, extract_argv = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feat-dir", required=True, help="saved .npz features and clip_stats_shard*.jsonl")
    p.add_argument("--num-clips", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", required=True, help="JSON file for the results")
    args = p.parse_args(own)
    xargs = ef.parse_args(extract_argv)
    xargs.max_frames_per_clip = 0

    import torch
    index = ef.index_videos(xargs.video_dir)
    done = {f[:-4] for f in os.listdir(args.feat_dir) if f.endswith(".npz") and not f.endswith(".partial.npz")}
    ids = sorted(done & set(index))
    ids = sorted(random.Random(args.seed).sample(ids, min(args.num_clips, len(ids))))   # as compare_dino_precision
    stats = load_clip_stats(args.feat_dir)
    print(f"{len(ids)} clips; clip_stats records for {sum(i in stats for i in ids)} of them", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, xargs.dtype)
    dino = {"face": ef.load_dino(xargs.dino_face, device), "hand": ef.load_dino(xargs.dino_hand, device)}
    cropper = ef.ClipCropper(xargs)

    per_clip = []
    t0 = time.time()
    for k, cid in enumerate(ids, 1):
        tc = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                item = cropper(cid, index[cid])
        except Exception as e:
            print(f"[{k}/{len(ids)}] {cid}: ERROR {e}", flush=True)
            per_clip.append({"id": cid, "error": str(e)})
            continue
        z = np.load(os.path.join(args.feat_dir, cid + ".npz"))
        rec = {"id": cid, "frames_today": len(item["frame_index"]), "frames_saved": int(len(z["face"])),
               "num_frames_total_today": int(item["num_frames_total"]),
               "num_frames_total_saved": int(z["num_frames_total"])}
        # check 1
        rec["cosine_by_shift"] = {}
        for s in ef.STREAMS:
            today = ef.dino_embed(dino["face"] if s in ef.FACE_STREAMS else dino["hand"],
                                  item["crops"][s], device, dtype, xargs.dino_batch_size)
            rec["cosine_by_shift"][s] = {str(sh): shifted_cos(z[s], today, sh) for sh in SHIFTS}
        best = {s: max(SHIFTS, key=lambda sh: rec["cosine_by_shift"][s][str(sh)]) for s in ef.STREAMS}
        rec["best_shift"] = best
        # check 2
        info, old = item.get("info", {}), stats.get(cid)
        rec["box_today"], rec["box_saved"] = info.get("box"), (old or {}).get("box")
        rec["box_source_today"], rec["box_source_saved"] = info.get("box_source"), (old or {}).get("box_source")
        rec["max_persons_today"], rec["max_persons_saved"] = info.get("max_persons"), (old or {}).get("max_persons")
        if old is None:
            rec["box_check"] = "no clip_stats record"
        elif rec["box_today"] is None or rec["box_saved"] is None:
            rec["box_check"] = "no box in one run" if rec["box_today"] != rec["box_saved"] else "no box in both"
        else:
            w, h = info.get("width", 0), info.get("height", 0)
            rec["box_max_diff_px"] = float(np.max(np.abs(np.array(rec["box_today"]) - np.array(rec["box_saved"]))))
            rec["crop_region_today"] = crop_region(rec["box_today"], w, h)
            rec["crop_region_saved"] = crop_region(rec["box_saved"], w, h)
            rec["box_check"] = "same crop region" if rec["crop_region_today"] == rec["crop_region_saved"] \
                else "different crop region"
        per_clip.append(rec)
        el = time.time() - t0
        c0 = rec["cosine_by_shift"]["face"]["0"]
        print(f"[{k}/{len(ids)}] {cid}: frames {rec['frames_saved']}/{rec['frames_today']} (saved/today) | "
              f"best shift face {best['face']:+d}, right hand {best['right_hand']:+d} | face cos at 0: {c0:.4f} | "
              f"signer box: {rec['box_check']}"
              + (f" (max {rec['box_max_diff_px']:.1f} px)" if "box_max_diff_px" in rec else "")
              + f" | {time.time() - tc:.0f}s, left ~{el / k * (len(ids) - k) / 60:.1f} min", flush=True)

    ok = [r for r in per_clip if "error" not in r]
    with open(args.report, "w") as f:
        json.dump(per_clip, f, indent=2)

    print("\nCheck 1 - frame shift: mean cosine of saved frame t vs today's frame t+shift (all clips)")
    print(f"{'stream':11s} " + " ".join(f"{('shift ' + format(sh, '+d')):>10s}" for sh in SHIFTS)
          + f" {'clips best at 0':>16s}")
    for s in ef.STREAMS:
        means = [np.nanmean([r["cosine_by_shift"][s][str(sh)] for r in ok]) for sh in SHIFTS]
        at0 = sum(r["best_shift"][s] == 0 for r in ok)
        print(f"{s:11s} " + " ".join(f"{m:10.4f}" for m in means) + f" {at0:>10d} / {len(ok)}")

    print("\nCheck 2 - signer box: saved (clip_stats) vs today")
    groups = {}
    for r in ok:
        groups.setdefault(r["box_check"], []).append(r)
    print(f"{'result':24s} {'clips':>6s} {'face cos at shift 0 (mean)':>28s} {'max box diff px (median)':>26s}")
    for g, rs in sorted(groups.items()):
        fc = np.mean([r["cosine_by_shift"]["face"]["0"] for r in rs])
        px = [r["box_max_diff_px"] for r in rs if "box_max_diff_px" in r]
        print(f"{g:24s} {len(rs):6d} {fc:28.4f} {(np.median(px) if px else float('nan')):26.2f}")
    nf = sum(r["num_frames_total_today"] != r["num_frames_total_saved"] for r in ok)
    print(f"\nclips whose total frame count differs (saved vs today): {nf} / {len(ok)}")
    print(f"report: {args.report}")


if __name__ == "__main__":
    main()
