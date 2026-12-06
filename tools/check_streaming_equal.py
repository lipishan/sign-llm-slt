"""Check that the new way of processing a clip (read in parts, crops sent in groups of
--dino-batch-size frames, DINO on each group) gives exactly the same output as the way the existing features were made (whole clip
in memory, then DINO), on real clips. Each run uses a fresh MediaPipe, so its memory of
earlier clips does not differ between the two. Nothing is written except the report.

    conda activate feature_extraction
    python tools/check_streaming_equal.py --feat-dir /mnt/pub2/features/SL/ytasl --num-clips 20 \\
        --report streaming_equal.json -- <same extract_features flags as the run>
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import queue
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_features as ef  # noqa: E402


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: check_streaming_equal.py [own options] -- [extract_features options]")
    own, extract_argv = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feat-dir", required=True, help="saved features (only used to pick already-extracted clips)")
    p.add_argument("--num-clips", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--report", required=True)
    args = p.parse_args(own)
    xargs = ef.parse_args(extract_argv)

    import torch
    print(f"indexing videos in {xargs.video_dir} ...", flush=True)
    t_idx = time.time()
    index = ef.index_videos(xargs.video_dir)
    print(f"  {len(index)} videos ({time.time() - t_idx:.0f}s)", flush=True)
    done = {f[:-4] for f in os.listdir(args.feat_dir) if f.endswith(".npz") and not f.endswith(".partial.npz")}
    ids = sorted(random.Random(args.seed).sample(sorted(done & set(index)), args.num_clips))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, xargs.dtype)
    print(f"loading DINO models on {device} ...", flush=True)
    models = {"face": ef.load_dino(xargs.dino_face, device), "hand": ef.load_dino(xargs.dino_hand, device)}
    print(f"comparing {len(ids)} clips; each is processed twice (whole clip, then in parts)", flush=True)

    report, n_same = [], 0
    t0 = time.time()
    for k, cid in enumerate(ids, 1):
        print(f"[{k}/{len(ids)}] {cid}: whole-clip run ...", flush=True)
        tc = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            old = ef.ClipCropper(xargs)(cid, index[cid])                       # whole clip, as the run did
        old_feats = {s: ef.dino_embed(models["face"] if s in ef.FACE_STREAMS else models["hand"],
                                      old["crops"][s], device, dtype, xargs.dino_batch_size) for s in ef.STREAMS}
        print(f"[{k}/{len(ids)}] {cid}: whole-clip run done in {time.time() - tc:.0f}s; in-parts run ...", flush=True)
        tc = time.time()
        q = queue.Queue()                                                       # as in the run: crops in groups,
        with contextlib.redirect_stdout(io.StringIO()):                         # DINO on each group
            new = ef.ClipCropper(xargs)(cid, index[cid], features=ef.GroupSender(q, cid, xargs.dino_batch_size))
        col = ef.GroupCollector(models, device, dtype, xargs.dino_batch_size)
        while not q.empty():
            col.add(q.get())
        new_feats, _ = col.take(cid, new["n_groups"])
        checks = {f"features_{s}": same(old_feats[s], new_feats[s]) for s in ef.STREAMS}
        for key in ("found", "brow_eye", "body", "frame_index", "fps", "num_frames_total", "signer_crop_ok"):
            checks[key] = same(old[key], new[key])
        for key in old["boxes"]:
            checks[f"box_{key}"] = same(old["boxes"][key], new["boxes"][key])
        ok = all(checks.values())
        n_same += ok
        report.append({"id": cid, "frames": int(old["num_frames_total"]), "identical": ok,
                       "differs": [c for c, v in checks.items() if not v]})
        el = time.time() - t0
        print(f"[{k}/{len(ids)}] {cid}: {old['num_frames_total']} frames, in-parts run {time.time() - tc:.0f}s -> "
              f"{'IDENTICAL' if ok else 'DIFFERENT: ' + ', '.join(report[-1]['differs'])}"
              f"  | elapsed {el / 60:.1f} min, left ~{el / k * (len(ids) - k) / 60:.1f} min", flush=True)
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n{n_same}/{len(ids)} clips identical (features, detections, boxes, body points, frame counts); "
          f"report: {args.report}")


if __name__ == "__main__":
    main()
