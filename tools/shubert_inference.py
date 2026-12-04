"""SHuBERT inference on extract_features.py output (stage 6 of SHuBERT's pipeline).

Feeds each clip's saved SHuBERT inputs (face, left_hand, right_hand: DINOv2 features;
body_posture: their 14-d body input) to the SHuBERT model exactly as their
features/shubert_inference.py does (model loading, the input dict with dummy labels,
model.extract_features(..., mask=False), one output per layer), and saves
<out>/<clip id>.npy with shape [layers, T, 768], as theirs does.

Differences from their script: reads our .npz files instead of four .npy files per clip;
loads the next clips on a background thread; skips clips already done (like theirs);
writes each file under a temporary name and renames it, so a stopped run leaves no
half-written file; optional --layers / --dtype to save less (default: all layers, float32).

Needs their fairseq copy on the path (examples.shubert): run with
    PYTHONPATH=<SHuBERT repo>/fairseq python tools/shubert_inference.py \\
        --checkpoint <SHuBERT ckpt dir>/checkpoint_836_400000.pt \\
        --features /mnt/pub2/features/SL/ytasl --num-clips all --out /path/to/shubert_feats/ytasl
"""
from __future__ import annotations

import argparse
import os
import queue
import random
import threading
import time

import numpy as np

INPUT_KEYS = {"face": "face", "left_hand": "left_hand", "right_hand": "right_hand", "body_posture": "body_posture"}


def load_inputs(npz_path):
    """Our feature file -> SHuBERT's four inputs as float32 arrays (T, D), unchanged."""
    z = np.load(npz_path)
    return {k: z[v].astype(np.float32) for k, v in INPUT_KEYS.items()}


def extract(model, inputs, device="cuda"):
    """Their process_sample() on in-memory arrays -> [L, T, D] float32."""
    import torch
    t = {k: torch.from_numpy(v).float().to(device) for k, v in inputs.items()}
    length = t["face"].shape[0]
    source = [{
        "face": t["face"], "left_hand": t["left_hand"], "right_hand": t["right_hand"],
        "body_posture": t["body_posture"],
        "label_face": torch.zeros((length, 1), device=device),
        "label_left_hand": torch.zeros((length, 1), device=device),
        "label_right_hand": torch.zeros((length, 1), device=device),
        "label_body_posture": torch.zeros((length, 1), device=device),
    }]
    with torch.no_grad():
        result = model.extract_features(source, padding_mask=None, kmeans_labels=None, mask=False)
    outs = [layer[-1].squeeze(1).cpu().numpy() for layer in result["layer_results"]]   # each [T, D]
    return np.stack(outs, axis=0)


def load_model(checkpoint_path, device="cuda"):
    """As their load_model(): SHubertConfig defaults, state dict from 'model' if present, strict=False."""
    import torch
    from examples.shubert.models.shubert import SHubertConfig, SHubertModel
    model = SHubertModel(SHubertConfig())
    # fairseq checkpoints hold config objects, so they need weights_only=False on newer PyTorch
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=False)
    return model.eval().to(device)


def save(out_dir, clip_id, feats):
    final = os.path.join(out_dir, clip_id + ".npy")
    tmp = os.path.join(out_dir, clip_id + ".partial.npy")
    np.save(tmp, feats)
    os.replace(tmp, final)


def select(feature_dir, out_dir, num_clips=None, seed=0, shard=0, num_shards=1, overwrite=False):
    ids = sorted(e.name[:-4] for e in os.scandir(feature_dir)
                 if e.name.endswith(".npz") and not e.name.endswith(".partial.npz"))
    if num_clips is not None and num_clips < len(ids):
        ids = sorted(random.Random(seed).sample(ids, num_clips))
    ids = ids[shard::num_shards]
    if not overwrite:
        done = {e.name[:-4] for e in os.scandir(out_dir) if e.name.endswith(".npy") and not e.name.endswith(".partial.npy")}
        ids = [i for i in ids if i not in done]
    return ids


def prefetch(feature_dir, ids, depth=8):
    """Yield (id, inputs or error) with loading done on a background thread."""
    q = queue.Queue(maxsize=depth)

    def work():
        for i in ids:
            try:
                q.put((i, load_inputs(os.path.join(feature_dir, i + ".npz"))))
            except Exception as e:
                q.put((i, e))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        yield item


def run(model, feature_dir, out_dir, ids, layers=None, dtype="float32", device="cuda", log_seconds=30):
    """Process clips with a live progress bar (tqdm when available) and, in any case, a plain
    progress line at least every `log_seconds` (also visible in logs and with nohup)."""
    errors = open(os.path.join(out_dir, "errors.txt"), "a")
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(ids), unit="clip", dynamic_ncols=True, smoothing=0.05)
    except ImportError:
        bar = None
    t0 = last = time.time()
    done = failed = 0
    for clip_id, inputs in prefetch(feature_dir, ids):
        try:
            if isinstance(inputs, Exception):
                raise inputs
            feats = extract(model, inputs, device)
            if layers is not None:
                feats = feats[layers]
            save(out_dir, clip_id, feats.astype(dtype))
            done += 1
        except Exception as e:
            failed += 1
            errors.write(f"{clip_id}\t{type(e).__name__}: {e}\n"); errors.flush()
        if bar is not None:
            bar.update(1)
            bar.set_postfix(errors=failed, refresh=False)
        now = time.time()
        if now - last >= log_seconds:
            last = now
            n = done + failed
            rate = n / (now - t0)
            msg = (f"[progress] {n}/{len(ids)} clips ({n / max(1, len(ids)):.1%}), {rate * 3600:.0f} clips/hour, "
                   f"{failed} errors, ETA {(len(ids) - n) / max(rate, 1e-9) / 3600:.1f} h")
            (bar.write if bar is not None else print)(msg)
    if bar is not None:
        bar.close()
    print(f"done: {done} of {len(ids)} clips saved, {failed} errors, in {(time.time() - t0) / 3600:.2f} h", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="SHuBERT checkpoint (e.g. checkpoint_836_400000.pt)")
    p.add_argument("--features", required=True, help="extract_features.py output folder")
    p.add_argument("--out", required=True)
    p.add_argument("--num-clips", default="all", help="number of random clips, or 'all'")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--layers", default="all", help="'all' (as SHuBERT) or comma-separated layer indices, e.g. '11' or '6,11'")
    p.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    n = None if args.num_clips == "all" else int(args.num_clips)
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    ids = select(args.features, args.out, n, args.seed, args.shard, args.num_shards, args.overwrite)
    print(f"[start] {len(ids)} clips to process -> {args.out}", flush=True)
    model = load_model(args.checkpoint)
    print("[start] model loaded, processing ...", flush=True)
    run(model, args.features, args.out, ids, layers, args.dtype)


if __name__ == "__main__":
    main()
