"""Compare DINO features computed SHuBERT's way (float32) with ours (float16), on already-extracted clips.

For each sampled clip:
  1. rebuild the face / hand / upper-face / mouth crops with the same pipeline code that
     made the saved features (extract_features.ClipCropper, same flags as that run);
  2. run DINO twice on the same crops:
       A  SHuBERT's way: float32 compute, float32 output (features/dinov2_features.py)
       B  ours: float16 compute, saved as float16 (extract_features.dino_embed, unchanged)
  3. compare A vs B per stream, and check that B reproduces the saved .npz.

The extraction script is not changed. Pass the same flags as the original extraction run
(models, --signer-motion, --signer-boxes, ...); --out is not used for writing.

    conda activate feature_extraction
    python tools/compare_dino_precision.py --feat-dir /mnt/pub2/features/SL/ytasl --num-clips 50 \\
        --report dino_precision_ytasl.json -- \\
        --shubert-repo ~/SHuBERT --video-dir <clips> --face-model face_landmarker.task \\
        --hand-model hand_landmarker.task --yolo-model yolov8n.pt --dino-face dino_faces.pt \\
        --dino-hand dino_hands.pt --signer-motion diff --out /tmp/unused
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


def dino_embed_fp32(model, images, device, batch_size):
    """SHuBERT's way: float32 throughout, float32 output (same preprocessing as ef.dino_embed)."""
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(images), batch_size):
            x = torch.from_numpy(images[s: s + batch_size]).to(device)
            x = (x.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 384), np.float32)


class Stats:
    """Per-frame comparison of a (T, 384) reference with a (T, 384) other, accumulated over clips."""

    def __init__(self):
        self.cos, self.rel, self.maxabs, self.equal, self.frames = [], [], 0.0, 0, 0

    def add(self, ref, other):
        ref, other = ref.astype(np.float64), other.astype(np.float64)
        nr, no = np.linalg.norm(ref, axis=1), np.linalg.norm(other, axis=1)
        self.cos.append((ref * other).sum(1) / np.maximum(nr * no, 1e-12))
        self.rel.append(np.linalg.norm(ref - other, axis=1) / np.maximum(nr, 1e-12))
        if len(ref):
            self.maxabs = max(self.maxabs, float(np.abs(ref - other).max()))
        self.equal += int((ref == other).all(1).sum())
        self.frames += len(ref)

    def summary(self):
        if not self.frames:
            return {"frames": 0}
        cos, rel = np.concatenate(self.cos), np.concatenate(self.rel)
        return {"frames": self.frames,
                "cosine_mean": float(cos.mean()), "cosine_min": float(cos.min()),
                "rel_error_mean": float(rel.mean()), "rel_error_max": float(rel.max()),
                "max_abs_diff": self.maxabs, "identical_frames": self.equal}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" in argv:
        own, extract_argv = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    else:
        raise SystemExit("usage: compare_dino_precision.py [own options] -- [extract_features options]")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feat-dir", required=True, help="folder with the saved .npz features")
    p.add_argument("--num-clips", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", required=True, help="JSON file for the results")
    args = p.parse_args(own)
    xargs = ef.parse_args(extract_argv)
    xargs.max_frames_per_clip = 0                      # no limit here
    xargs.frame_stride = getattr(xargs, "frame_stride", 1)

    import torch
    index = ef.index_videos(xargs.video_dir)
    done = {f[:-4] for f in os.listdir(args.feat_dir) if f.endswith(".npz") and not f.endswith(".partial.npz")}
    ids = sorted(done & set(index))
    print(f"{len(index)} videos, {len(done)} saved feature files, {len(ids)} with both", flush=True)
    ids = sorted(random.Random(args.seed).sample(ids, min(args.num_clips, len(ids))))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_ours = getattr(torch, xargs.dtype)
    print(f"device {device}; ours = {xargs.dtype} (from the extraction flags); reference = float32", flush=True)
    dino = {"face": ef.load_dino(xargs.dino_face, device), "hand": ef.load_dino(xargs.dino_hand, device)}
    cropper = ef.ClipCropper(xargs)

    ab = {s: Stats() for s in ef.STREAMS}               # A (fp32) vs B (ours)
    bs = {s: Stats() for s in ef.STREAMS}               # B (ours, recomputed) vs saved .npz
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
        saved = np.load(os.path.join(args.feat_dir, clip_id + ".npz"))
        rec = {"id": clip_id, "frames": len(item["frame_index"])}
        for s in ef.STREAMS:
            model = dino["face"] if s in ef.FACE_STREAMS else dino["hand"]
            a = dino_embed_fp32(model, item["crops"][s], device, xargs.dino_batch_size)
            b = ef.dino_embed(model, item["crops"][s], device, dtype_ours, xargs.dino_batch_size)
            ab[s].add(a, b)
            if saved[s].shape == b.shape:
                bs[s].add(saved[s], b)
            else:
                rec[f"{s}_shape_mismatch"] = [list(saved[s].shape), list(b.shape)]
        per_clip.append(rec)
        el = time.time() - t0
        print(f"[{k}/{len(ids)}] {clip_id}: {rec['frames']} frames, {time.time() - tc:.1f}s "
              f"| elapsed {el / 60:.1f} min, left ~{el / k * (len(ids) - k) / 60:.1f} min"
              + ("  SHAPE MISMATCH with saved file" if any("mismatch" in x for x in rec) else ""), flush=True)

    result = {"clips": len(per_clip), "errors": problems,
              "float32_vs_ours": {s: ab[s].summary() for s in ef.STREAMS},
              "ours_recomputed_vs_saved": {s: bs[s].summary() for s in ef.STREAMS},
              "per_clip": per_clip}
    with open(args.report, "w") as f:
        json.dump(result, f, indent=2)

    def table(title, d):
        print(f"\n{title}")
        print(f"{'stream':11s} {'frames':>8s} {'cos mean':>10s} {'cos min':>10s} {'rel err mean':>13s} "
              f"{'rel err max':>12s} {'max |diff|':>11s} {'identical':>10s}")
        for s, r in d.items():
            if not r["frames"]:
                print(f"{s:11s} {0:8d}"); continue
            print(f"{s:11s} {r['frames']:8d} {r['cosine_mean']:10.6f} {r['cosine_min']:10.6f} "
                  f"{r['rel_error_mean']:13.2e} {r['rel_error_max']:12.2e} {r['max_abs_diff']:11.2e} "
                  f"{r['identical_frames']:10d}")

    table("A (float32, SHuBERT's way) vs B (ours)", result["float32_vs_ours"])
    table("B (ours, recomputed now) vs saved .npz", result["ours_recomputed_vs_saved"])
    print(f"\n{len(per_clip)} clips compared, {len(problems)} errors; report: {args.report}")


if __name__ == "__main__":
    main()
