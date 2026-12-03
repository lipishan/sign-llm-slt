"""Compare DINO features of crops kept in memory (ours) with crops saved to video and read back (SHuBERT's way).

SHuBERT writes each face / hand crop to an mp4 (dataset/crop_face.py, crop_hands.py:
OpenCV VideoWriter, 'mp4v', 224x224, the clip's fps) and its DINO script reads that video
back (features/dinov2_features.py: decord VideoReader(width=224, height=224)). We give DINO
the crops directly. This script measures what that video round trip changes.

For each sampled clip (same pipeline code and flags as the extraction run):
  A  crops from memory (ours)
  B  the same crops written to mp4 exactly as SHuBERT does, then read back as SHuBERT does
Reports per stream: pixel difference A vs B, frame counts, and DINO float32 features A vs B.
Temporary videos go to --work-dir and are deleted after each clip. The extraction script is not changed.

    conda activate feature_extraction
    python tools/compare_crop_video.py --feat-dir /mnt/pub2/features/SL/ytasl --num-clips 50 \\
        --work-dir <folder> --report crop_video_ytasl.json -- <same extract_features flags as the run>
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_features as ef  # noqa: E402
from compare_dino_precision import Stats, dino_embed_fp32  # noqa: E402


def video_round_trip(crops_rgb, fps, path):
    """Write (T, 224, 224, 3) RGB crops as SHuBERT does, read them back as SHuBERT's DINO script does.

    SHuBERT's crops are cut from cv2.cvtColor(decord frame, BGR2RGB), i.e. BGR order, and
    VideoWriter expects BGR, so the file holds normal colours; decord reads it back as RGB.
    Our crops are RGB, so they are converted to BGR before writing."""
    import cv2
    import decord
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (224, 224))
    for img in crops_rgb:
        out.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out.release()
    vr = decord.VideoReader(path, width=224, height=224)
    back = vr.get_batch(list(range(len(vr)))).asnumpy() if len(vr) else np.zeros((0, 224, 224, 3), np.uint8)
    del vr
    os.remove(path)
    return back


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: compare_crop_video.py [own options] -- [extract_features options]")
    own, extract_argv = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feat-dir", required=True, help="saved .npz features (only used to pick already-extracted clips)")
    p.add_argument("--num-clips", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--work-dir", required=True, help="folder for the temporary crop videos (deleted after each clip)")
    p.add_argument("--report", required=True, help="JSON file for the results")
    args = p.parse_args(own)
    xargs = ef.parse_args(extract_argv)
    xargs.max_frames_per_clip = 0

    import torch
    index = ef.index_videos(xargs.video_dir)
    done = {f[:-4] for f in os.listdir(args.feat_dir) if f.endswith(".npz") and not f.endswith(".partial.npz")}
    ids = sorted(done & set(index))
    ids = sorted(random.Random(args.seed).sample(ids, min(args.num_clips, len(ids))))
    print(f"{len(ids)} clips selected (seed {args.seed})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = {"face": ef.load_dino(xargs.dino_face, device), "hand": ef.load_dino(xargs.dino_hand, device)}
    cropper = ef.ClipCropper(xargs)
    work = os.path.join(args.work_dir, "crop_video_tmp")
    os.makedirs(work, exist_ok=True)

    feat = {s: Stats() for s in ef.STREAMS}
    pix = {s: {"sum_abs": 0.0, "values": 0, "max_abs": 0, "frames": 0, "count_mismatch_clips": 0} for s in ef.STREAMS}
    per_clip, problems = [], []
    t0 = time.time()
    for k, clip_id in enumerate(ids, 1):
        tc = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                item = cropper(clip_id, index[clip_id])
        except Exception as e:
            problems.append({"id": clip_id, "error": f"{type(e).__name__}: {e}"})
            print(f"[{k}/{len(ids)}] {clip_id}: ERROR {e}", flush=True)
            continue
        rec = {"id": clip_id, "frames": len(item["frame_index"])}
        for s in ef.STREAMS:
            a_img = item["crops"][s]
            b_img = video_round_trip(a_img, item["fps"], os.path.join(work, f"{clip_id}_{s}.mp4"))
            if len(b_img) != len(a_img):
                pix[s]["count_mismatch_clips"] += 1
                rec[f"{s}_frames_after_video"] = len(b_img)
            n = min(len(a_img), len(b_img))
            d = np.abs(a_img[:n].astype(np.int16) - b_img[:n].astype(np.int16))
            pix[s]["sum_abs"] += float(d.sum()); pix[s]["values"] += d.size
            pix[s]["max_abs"] = max(pix[s]["max_abs"], int(d.max()) if d.size else 0)
            pix[s]["frames"] += n
            model = dino["face"] if s in ef.FACE_STREAMS else dino["hand"]
            fa = dino_embed_fp32(model, a_img[:n], device, xargs.dino_batch_size)
            fb = dino_embed_fp32(model, b_img[:n], device, xargs.dino_batch_size)
            feat[s].add(fa, fb)
            rec[f"{s}_mean_abs_pixel"] = float(d.mean()) if d.size else 0.0
        per_clip.append(rec)
        el = time.time() - t0
        print(f"[{k}/{len(ids)}] {clip_id}: {rec['frames']} frames, {time.time() - tc:.1f}s "
              f"| elapsed {el / 60:.1f} min, left ~{el / k * (len(ids) - k) / 60:.1f} min"
              + ("  FRAME COUNT CHANGED after video" if any("after_video" in x for x in rec) else ""), flush=True)
    shutil.rmtree(work, ignore_errors=True)

    pixels = {s: {"frames": v["frames"], "mean_abs_pixel_diff": v["sum_abs"] / max(1, v["values"]),
                  "max_abs_pixel_diff": v["max_abs"], "clips_with_frame_count_change": v["count_mismatch_clips"]}
              for s, v in pix.items()}
    result = {"clips": len(per_clip), "errors": problems, "pixels_memory_vs_video": pixels,
              "features_memory_vs_video_float32": {s: feat[s].summary() for s in ef.STREAMS}, "per_clip": per_clip}
    with open(args.report, "w") as f:
        json.dump(result, f, indent=2)

    print("\nPixels: A (memory) vs B (written to video and read back), 0-255 scale")
    print(f"{'stream':11s} {'frames':>8s} {'mean |diff|':>12s} {'max |diff|':>11s} {'clips w/ frame count change':>28s}")
    for s, r in pixels.items():
        print(f"{s:11s} {r['frames']:8d} {r['mean_abs_pixel_diff']:12.2f} {r['max_abs_pixel_diff']:11d} "
              f"{r['clips_with_frame_count_change']:28d}")
    print("\nDINO features (float32): A (memory) vs B (video round trip)")
    print(f"{'stream':11s} {'frames':>8s} {'cos mean':>10s} {'cos min':>10s} {'rel err mean':>13s} "
          f"{'rel err max':>12s} {'max |diff|':>11s}")
    for s in ef.STREAMS:
        r = feat[s].summary()
        if not r["frames"]:
            print(f"{s:11s} {0:8d}"); continue
        print(f"{s:11s} {r['frames']:8d} {r['cosine_mean']:10.6f} {r['cosine_min']:10.6f} "
              f"{r['rel_error_mean']:13.2e} {r['rel_error_max']:12.2e} {r['max_abs_diff']:11.2e}")
    print(f"\n{len(per_clip)} clips compared, {len(problems)} errors; report: {args.report}")


if __name__ == "__main__":
    main()
