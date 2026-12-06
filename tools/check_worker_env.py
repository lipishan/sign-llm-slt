"""One-time check of the feature_extraction environment: why do worker processes die?

1. Versions of the packages the extraction uses.
2. Packages installed or changed since --since (e.g. the day the big extraction ran),
   found from the dates of their install folders.
3. The worker steps, each in a fresh spawned process (as the extraction's workers are),
   with Python's crash reporter on, so a crash prints where it happened:
     a. start-up only (ClipCropper: MediaPipe, YOLO, SHuBERT modules)
     b. start-up + one real clip
     c. as b, but the parent process has first put DINO on the GPU (as the extraction's main does)
   then the same as b in this process (no spawn), for comparison.
   Exit code 0 = fine; -11 = crashed (segfault); -6 = aborted; -9 = killed (e.g. out of memory).

    conda activate feature_extraction
    python tools/check_worker_env.py --clips feature_checks/test3.jsonl --since 2026-11-19 -- <extract_features flags>
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PACKAGES = ["numpy", "torch", "torchvision", "mediapipe", "opencv-python", "opencv-python-headless",
            "opencv-contrib-python", "decord", "ultralytics", "tensorflow", "protobuf", "scipy",
            "omegaconf", "hydra-core", "fairseq", "jax", "jaxlib", "pillow"]


def child(stage, argv, clip, parent_note):
    import faulthandler
    faulthandler.enable()                        # on a crash, print the Python stack to stderr
    import extract_features as ef
    args = ef.parse_args(argv)
    if args.threads_per_worker:                  # as main() sets before starting workers
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = str(args.threads_per_worker)
    print(f"    [{stage}] start-up (ClipCropper) ... {parent_note}", flush=True)
    c = ef.ClipCropper(args)
    print(f"    [{stage}] start-up OK", flush=True)
    if stage != "a":
        print(f"    [{stage}] processing clip {clip[0]} ...", flush=True)
        with contextlib.redirect_stdout(io.StringIO()):
            out = c(clip[0], clip[1])
        print(f"    [{stage}] clip OK: {out['num_frames_total']} frames", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: check_worker_env.py [own options] -- [extract_features options]")
    own, extract_argv = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", required=True, help="JSONL with clip ids; the first one is used")
    p.add_argument("--since", required=True, help="YYYY-MM-DD: list packages installed/changed after this date")
    args = p.parse_args(own)

    import importlib.metadata as md
    print(f"python {sys.version.split()[0]} ({sys.executable})", flush=True)
    print("\n1. package versions", flush=True)
    for name in PACKAGES:
        try:
            print(f"    {name:24s} {md.version(name)}", flush=True)
        except md.PackageNotFoundError:
            pass

    print(f"\n2. packages installed or changed after {args.since}", flush=True)
    since = dt.datetime.strptime(args.since, "%Y-%m-%d").timestamp()
    changed = []
    for d in md.distributions():
        path = getattr(d, "_path", None)
        if path is not None and os.path.exists(path):
            t = os.path.getmtime(path)
            if t > since:
                changed.append((t, d.metadata["Name"], d.version))
    for t, name, ver in sorted(changed):
        print(f"    {dt.datetime.fromtimestamp(t):%Y-%m-%d %H:%M}  {name} {ver}", flush=True)
    if not changed:
        print("    none", flush=True)

    import extract_features as ef
    xargs = ef.parse_args(extract_argv)
    index = None
    with open(args.clips) as f:
        clip_id = json.loads(f.readline())["id"]
    print(f"\n3. worker steps (clip {clip_id})", flush=True)
    print("    indexing videos ...", flush=True)
    index = ef.index_videos(xargs.video_dir)
    clip = (clip_id, index[clip_id])

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    results = {}
    for stage, note in [("a", ""), ("b", "")]:
        t0 = time.time()
        proc = ctx.Process(target=child, args=(stage, extract_argv, clip, note))
        proc.start()
        proc.join()
        results[stage] = proc.exitcode
        print(f"  {stage}: exit code {proc.exitcode} ({time.time() - t0:.0f}s)", flush=True)

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"    (parent: loading DINO on {device}, as the extraction's main process does)", flush=True)
    dino = ef.load_dino(xargs.dino_face, device)  # noqa: F841  (kept alive while the child runs)
    t0 = time.time()
    proc = ctx.Process(target=child, args=("c", extract_argv, clip, "(parent has DINO on the GPU)"))
    proc.start()
    proc.join()
    results["c"] = proc.exitcode
    print(f"  c: exit code {proc.exitcode} ({time.time() - t0:.0f}s)", flush=True)

    print("    same as b in this process (no spawn) ...", flush=True)
    try:
        child("in-process", extract_argv, clip, "")
        results["in-process"] = 0
    except Exception as e:
        results["in-process"] = f"{type(e).__name__}: {e}"
    print("\nsummary (0 = fine, -11 = crash/segfault, -6 = abort, -9 = killed):")
    for k, v in results.items():
        print(f"  {k:11s} {v}")


if __name__ == "__main__":
    main()
