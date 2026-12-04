"""Plan the extraction of manifest clips that have no feature file yet.

For every clip id in the manifests without <feat-dir>/<id>.npz:
  * reads the video header (frames, width, height; no decoding);
  * estimates the memory of the signer crop-out step, which holds every full-resolution frame
    in memory, as SHuBERT's crop_clip does: frames x width x height x 4 bytes (the BGR frames,
    plus the per-frame motion maps when several people are found), plus 10%;
  * sorts the clips into
        parallel   fits --ram-gb / --workers   -> run with --workers workers
        alone      fits --ram-gb               -> run with 1 worker
        too_big    does not fit --ram-gb       -> reported, not run (needs a decision)
        no_video   no video file / unreadable header
    and writes one JSONL manifest per group to --out-dir (usable with extract_features.py --manifest);
  * lists leftover half-written files (<id>.partial.npz) of these clips; --delete-leftovers deletes them.

    conda activate feature_extraction
    python tools/plan_missing_clips.py --feat-dir /mnt/pub2/features/SL/ytasl \\
        --manifest data/llm/ytasl_final/train.jsonl data/llm/ytasl_final/valid.jsonl data/llm/ytasl_final/test.jsonl \\
        --video-dir <clips> --ram-gb 100 --workers 4 --out-dir missing_ytasl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def video_header(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return {"frames": n, "width": w, "height": h, "fps": fps}


def signer_crop_gb(frames, width, height):
    return frames * width * height * 4 * 1.1 / 1e9


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feat-dir", required=True)
    p.add_argument("--manifest", nargs="+", required=True, help="JSONL manifests (field 'id')")
    p.add_argument("--video-dir", required=True)
    p.add_argument("--ram-gb", type=float, required=True, help="memory the extraction may use")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--delete-leftovers", action="store_true", help="delete <id>.partial.npz of the missing clips")
    args = p.parse_args(argv)

    from extract_features import index_videos
    ids = []
    print("reading manifests ...", flush=True)
    for m in args.manifest:
        with open(m) as f:
            ids += [json.loads(l)["id"] for l in f if l.strip()]
    ids = sorted(set(ids))
    missing = [i for i in ids if not os.path.exists(os.path.join(args.feat_dir, i + ".npz"))]
    print(f"{len(ids)} clips in the manifests, {len(missing)} without a feature file", flush=True)
    t0 = time.time()
    print(f"indexing videos in {args.video_dir} (can take a few minutes) ...", flush=True)
    index = index_videos(args.video_dir)
    print(f"indexed {len(index)} videos in {time.time() - t0:.0f}s", flush=True)

    per_worker = args.ram_gb / max(1, args.workers)
    t0 = time.time()
    groups = {"parallel": [], "alone": [], "too_big": [], "no_video": []}
    for k, cid in enumerate(missing, 1):
        hdr = video_header(index[cid]) if cid in index else None
        if hdr is None or hdr["frames"] <= 0:
            groups["no_video"].append({"id": cid})
        else:
            gb = signer_crop_gb(hdr["frames"], hdr["width"], hdr["height"])
            rec = {"id": cid, **hdr, "signer_crop_gb": round(gb, 2)}
            groups["parallel" if gb <= per_worker else "alone" if gb <= args.ram_gb else "too_big"].append(rec)
        if k % 10 == 0 or k == len(missing):
            el = time.time() - t0
            print(f"  read {k}/{len(missing)} video headers ({el:.0f}s)", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    for g, recs in groups.items():
        recs.sort(key=lambda r: -r.get("signer_crop_gb", 0))
        with open(os.path.join(args.out_dir, f"{g}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    print(f"\n{'group':10s} {'clips':>6s} {'frames':>12s} {'largest GB':>11s}   (per worker limit {per_worker:.0f} GB, "
          f"total {args.ram_gb:.0f} GB)")
    for g, recs in groups.items():
        fr = sum(r.get("frames", 0) for r in recs)
        big = max((r.get("signer_crop_gb", 0) for r in recs), default=0)
        print(f"{g:10s} {len(recs):6d} {fr:12d} {big:11.1f}")
    for r in groups["too_big"]:
        print(f"  too big: {r['id']}  {r['frames']} frames {r['width']}x{r['height']}  ~{r['signer_crop_gb']:.0f} GB")
    for r in groups["no_video"]:
        print(f"  no video / unreadable: {r['id']}")

    left = [os.path.join(args.feat_dir, i + ".partial.npz") for i in missing
            if os.path.exists(os.path.join(args.feat_dir, i + ".partial.npz"))]
    print(f"\nleftover half-written files of these clips: {len(left)}")
    for path in left:
        if args.delete_leftovers:
            os.remove(path)
            print(f"  deleted {path}")
        else:
            print(f"  {path}")
    if left and not args.delete_leftovers:
        print("  (run again with --delete-leftovers to delete them)")
    print(f"\nmanifests written to {args.out_dir}/: " + ", ".join(f"{g}.jsonl" for g in groups))


if __name__ == "__main__":
    main()
