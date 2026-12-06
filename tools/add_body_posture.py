"""Add SHuBERT's body_posture to feature files that lack it (agreed 2026-12-05).

Some YouTube-ASL feature files were written before body_posture was added to the extraction.
For each listed clip, this repeats the steps body_posture comes from, with the same code and
flags as the extraction run:
  1. signer crop-out (YOLO + frame differencing) and MediaPipe Holistic on every frame, in order;
     body_posture with SHuBERT's normalize_pose_keypoints (extract_features.body_posture);
  2. checks that it lines up with the saved file: same number of frames and same frame indices;
     a clip that does not line up is reported and its file left unchanged;
  3. adds body_posture to the existing file; every other array stays exactly as it was; written
     to a temporary file first, then renamed, so a stopped run never leaves a broken file;
  4. no face / hand crops and no DINO (those features already exist).
The GPU is started before MediaPipe loads (the order that works on this machine), and the tool
runs as one ordinary process: start several from the shell, each with its own --shard.
Clips that already have body_posture are skipped, so a stopped run can simply be started again.

    conda activate feature_extraction
    python tools/add_body_posture.py --feat-dir /mnt/pub2/features/SL/ytasl \\
        --ids feature_checks/no_body_posture_ytasl.txt --shard 0 --num-shards 8 \\
        --report feature_checks/add_body_posture_0.jsonl -- <same extract_features flags as the run>
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def has_body_posture(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        return "body_posture.npy" in z.namelist()


def body_posture_for_clip(cropper, ef, clip_id, path, chunk=256):
    """Steps 1 of the extraction for one clip, as ClipCropper does them, without crops or DINO."""
    import decord
    from signer_crop import signer_crop
    src, signer_ok, info = path, False, {}
    if not cropper.args.no_signer_crop:
        cropped = os.path.join(cropper.tmp, clip_id + ".mp4")
        sc = signer_crop(path, cropped, cropper.yolo, cropper.bbox, cropper.args.signer_motion, cropper.args.yolo_batch)
        info = {k: sc.get(k) for k in ("width", "height", "max_persons", "motion_ran", "box")}
        if "error" in sc:
            info["signer_error"] = sc["error"]
        if os.path.exists(cropped):
            src, signer_ok = cropped, True
    vr = decord.VideoReader(src)
    n = len(vr)
    landmarks = []
    for s in range(0, n, chunk):                         # read in parts (same frames as reading it whole)
        frames = vr.get_batch(list(range(s, min(n, s + chunk)))).asnumpy()
        for fr in frames:                                # in order: MediaPipe tracks frame to frame
            try:
                lm = cropper.kpe.detect_holistic(fr)[1]
            except Exception:
                lm = None
            # only the pose is needed for body_posture
            landmarks.append(None if lm is None else {"pose_landmarks": lm.get("pose_landmarks")})
        del frames
    del vr
    if src != path:
        os.remove(src)
    keep = np.arange(0, n, cropper.args.frame_stride)
    body = ef.body_posture(landmarks, cropper.body.normalize_pose_keypoints)[keep]
    return body, keep, n, signer_ok, info


def add_to_file(path, body):
    """Rewrite the .npz with body_posture added; all other arrays unchanged."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["body_posture"] = body
    tmp = path[:-4] + ".bodytmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: add_body_posture.py [own options] -- [extract_features options]")
    own, extract_argv = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feat-dir", required=True)
    p.add_argument("--ids", required=True, help="text file, one clip id per line")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="only the first N clips of this shard (for a test)")
    p.add_argument("--report", required=True, help="JSONL: one line per clip with the result")
    args = p.parse_args(own)

    import torch
    if torch.cuda.is_available():                       # GPU first, before MediaPipe / TensorFlow load
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
    import extract_features as ef
    xargs = ef.parse_args(extract_argv)

    with open(args.ids) as f:
        ids = [l.strip() for l in f if l.strip()]
    ids = ids[args.shard::args.num_shards]
    if args.limit:
        ids = ids[: args.limit]
    print(f"shard {args.shard}/{args.num_shards}: {len(ids)} clips; indexing videos ...", flush=True)
    index = ef.index_videos(xargs.video_dir)
    print(f"  {len(index)} videos; loading models ...", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        cropper = ef.ClipCropper(xargs)

    counts = {"added": 0, "already": 0, "mismatch": 0, "error": 0, "no_video": 0}
    report = open(args.report, "a")
    t0, frames_done = time.time(), 0
    for k, cid in enumerate(ids, 1):
        path = os.path.join(args.feat_dir, cid + ".npz")
        rec = {"id": cid}
        try:
            if has_body_posture(path):
                rec["status"] = "already"
            elif cid not in index:
                rec["status"] = "no_video"
            else:
                with contextlib.redirect_stdout(io.StringIO()):         # their code prints per frame
                    body, keep, n, signer_ok, info = body_posture_for_clip(cropper, ef, cid, index[cid])
                with np.load(path) as z:
                    saved_index, saved_total = z["frame_index"], int(z["num_frames_total"])
                rec.update(frames=int(n), saved_frames=saved_total, signer_crop_ok=signer_ok, **info)
                if n != saved_total or len(keep) != len(saved_index) or not np.array_equal(keep, saved_index):
                    rec["status"] = "mismatch"
                else:
                    add_to_file(path, body.astype(np.float32))
                    rec["status"] = "added"
                    frames_done += n
        except Exception as e:
            rec.update(status="error", error=f"{type(e).__name__}: {e}")
        counts[rec["status"]] += 1
        report.write(json.dumps(rec) + "\n"); report.flush()
        el = time.time() - t0
        print(f"[{k}/{len(ids)}] {cid}: {rec['status']}"
              + (f" ({rec.get('frames')} frames)" if rec["status"] in ("added", "mismatch") else "")
              + (f" {rec.get('error', '')[:150]}" if rec["status"] == "error" else "")
              + f" | {frames_done / max(el, 1e-9):.1f} frames/s, elapsed {el / 60:.1f} min, "
              f"left ~{el / k * (len(ids) - k) / 60:.0f} min", flush=True)
    print(f"\nshard {args.shard}: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + f"; report: {args.report}")


if __name__ == "__main__":
    main()
