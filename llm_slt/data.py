"""Dataset, collation and length-bucketed batching for LLM-based SLT.

Manifest format: one JSON object per line,
    {"id": "<clip identifier>", "text": "<English reference>", "num_frames": 123}
`id` is the same identifier the CSI fairseq split files use ("ident"); the pose
file is <feat_root>/<id>.npz. With `face_root` (YouTube-ASL), the face landmarks
come from <face_root>/<id>.pkl (RTMPose wholebody). Build manifests with `python -m llm_slt.make_manifest`.
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset, Sampler

from .streams import face_path, feature_path, feature_stream_specs, load_features, load_pose, pose_path, stream_specs


def read_manifest(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


class SignPoseDataset(Dataset):
    def __init__(self, manifest: str, feat_root: str, split_face: bool = False,
                 face_norm: str = "none", frame_stride: int = 1, max_frames: Optional[int] = None,
                 face_root: Optional[str] = None):
        self.items = read_manifest(manifest)
        self.feat_root = feat_root
        self.face_root = face_root
        self.split_face = split_face
        self.face_norm = face_norm
        self.frame_stride = frame_stride
        self.max_frames = max_frames
        self.stream_names = [s.name for s in stream_specs(split_face)]

    def __len__(self) -> int:
        return len(self.items)

    def num_frames(self, i: int) -> int:
        n = -(-self.items[i]["num_frames"] // self.frame_stride)
        return min(n, self.max_frames) if self.max_frames else n

    def __getitem__(self, i: int) -> dict:
        item = self.items[i]
        face_file = face_path(self.face_root, item["id"]) if self.face_root else None
        streams = load_pose(pose_path(self.feat_root, item["id"]), self.split_face, self.face_norm,
                            face_file=face_file)
        streams = {k: v[:: self.frame_stride][: self.max_frames] for k, v in streams.items()}
        return {"id": item["id"], "text": item["text"], "streams": streams}


def _npz_ids(folder: str) -> set:
    return {e.name[:-4] for e in os.scandir(folder) if e.name.endswith(".npz") and not e.name.endswith(".partial.npz")}


def npz_frames(path: str) -> int:
    """Frame count of a feature file, read from the header of its frame_index array (no data loaded)."""
    import zipfile
    import numpy as np
    with zipfile.ZipFile(path) as z:
        key = "frame_index.npy" if "frame_index.npy" in z.namelist() else "face.npy"   # files without frame_index
        with z.open(key) as f:
            version = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, _, _ = read(f)
    return int(shape[0])


def feature_frame_counts(ids: List[str], feat_root: str, cache_path: Optional[str] = None,
                         path_fn=None, count_fn=None) -> Dict[str, int]:
    """Frame count of every clip's feature file (the manifest's num_frames comes from CSI and can differ).
    Cached in cache_path (JSON) so it is read once; progress is printed."""
    import time
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            d = json.load(f)
        if d.get("feat_root") == os.path.abspath(feat_root):
            cache = d["frames"]
    todo = [i for i in ids if i not in cache]
    if todo:
        print(f"reading frame counts of {len(todo)} feature files ...", flush=True)
        t0 = last = time.time()
        for k, i in enumerate(todo, 1):
            cache[i] = (count_fn or npz_frames)((path_fn or feature_path)(feat_root, i))
            if time.time() - last > 30 or k == len(todo):
                last = time.time()
                rate = k / max(last - t0, 1e-9)
                print(f"  {k}/{len(todo)} ({rate:.0f} files/s, ~{(len(todo) - k) / max(rate, 1e-9) / 60:.1f} min left)",
                      flush=True)
        if cache_path:
            with open(cache_path, "w") as f:
                json.dump({"feat_root": os.path.abspath(feat_root), "frames": cache}, f)
    return {i: cache[i] for i in ids}


class SignFeatureDataset(Dataset):
    """Frozen DINO feature streams from tools/extract_features.py (+ body). Every frame, no length cap.

    Clips without a feature file (or SMPL-X file, with body_source="smplx") are left out
    explicitly: the count is printed and their ids are written to `excluded_path` if given.
    Frame counts come from the feature files (cached next to the manifest).
    """

    def __init__(self, manifest: str, feat_root: str, body_source: str = "body_posture",
                 smplx_root: Optional[str] = None, excluded_path: Optional[str] = None,
                 frames_cache: Optional[str] = None, shubert_face: Optional[str] = None):
        items = read_manifest(manifest)
        have = _npz_ids(feat_root)
        if body_source == "smplx":
            if not smplx_root:
                raise ValueError("body_source='smplx' needs smplx_root")
            have &= _npz_ids(smplx_root)
        self.items = [it for it in items if it["id"] in have]
        self.excluded = [it["id"] for it in items if it["id"] not in have]
        print(f"{manifest}: {len(self.items)} clips with features, {len(self.excluded)} without "
              f"(left out{', ids in ' + excluded_path if excluded_path and self.excluded else ''})", flush=True)
        if excluded_path and self.excluded:
            with open(excluded_path, "w") as f:
                f.write("".join(f"{i}\tno feature file\n" for i in self.excluded))
        self.feat_root, self.body_source, self.smplx_root = feat_root, body_source, smplx_root
        self.shubert_face = shubert_face            # set: inputs for per-stream SHuBERT (option (a))
        if shubert_face:
            from .streams import shubert_per_stream_specs
            self.stream_names = [s.name for s in shubert_per_stream_specs(shubert_face)]
        else:
            self.stream_names = [s.name for s in feature_stream_specs(body_source)]
        cache = frames_cache if frames_cache is not None else manifest + ".feature_frames.json"
        counts = feature_frame_counts([it["id"] for it in self.items], feat_root, cache)
        self.frames = [counts[it["id"]] for it in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def num_frames(self, i: int) -> int:
        return self.frames[i]

    def __getitem__(self, i: int) -> dict:
        item = self.items[i]
        if self.shubert_face:
            from .streams import load_shubert_stream_inputs
            streams = load_shubert_stream_inputs(feature_path(self.feat_root, item["id"]), self.shubert_face)
        else:
            smplx = pose_path(self.smplx_root, item["id"]) if self.body_source == "smplx" else None
            streams = load_features(feature_path(self.feat_root, item["id"]), self.body_source, smplx)
        return {"id": item["id"], "text": item["text"], "streams": streams}


def collate(samples: List[dict], stream_names: List[str]) -> dict:
    """Right-pads every stream to the longest clip in the batch.

    Returns streams {name: (B, T, D)}, lengths (B,), pad_mask (B, T) with True at padding.
    """
    lengths = torch.tensor([s["streams"][stream_names[0]].shape[0] for s in samples])
    T = int(lengths.max())
    streams = {}
    for name in stream_names:
        D = samples[0]["streams"][name].shape[1]
        x = torch.zeros(len(samples), T, D)
        for b, s in enumerate(samples):
            v = s["streams"][name]
            x[b, : v.shape[0]] = v
        streams[name] = x
    pad_mask = torch.arange(T)[None, :] >= lengths[:, None]
    return {
        "ids": [s["id"] for s in samples],
        "texts": [s["text"] for s in samples],
        "streams": streams,
        "lengths": lengths,
        "pad_mask": pad_mask,
    }


class BucketBatchSampler(Sampler[List[int]]):
    """Groups clips of similar length to limit padding; shuffles batch order each epoch."""

    def __init__(self, lengths: List[int], batch_size: int, shuffle: bool = True,
                 bucket_size_multiplier: int = 50, seed: int = 0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.mult = bucket_size_multiplier
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(idx)
        chunk = self.batch_size * self.mult
        batches = []
        for start in range(0, len(idx), chunk):
            part = sorted(idx[start:start + chunk], key=lambda i: self.lengths[i])
            batches += [part[i:i + self.batch_size] for i in range(0, len(part), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return -(-len(self.lengths) // self.batch_size)


class DynamicBatchSampler(Sampler[List[int]]):
    """Batches by token budget, as fairseq's batch_by_size (--max-tokens): clips are sorted by size
    (ties in random order), filled greedily into batches while batch_size x largest size <= max_tokens,
    and the batch order is shuffled each epoch. A clip larger than max_tokens is never dropped: it is
    reported (too_large) and must be dealt with before training."""

    def __init__(self, sizes: List[int], max_tokens: int, shuffle: bool = True, seed: int = 0,
                 max_sentences: Optional[int] = None):
        self.sizes, self.max_tokens, self.shuffle, self.seed = list(sizes), max_tokens, shuffle, seed
        self.max_sentences = max_sentences
        self.too_large = [i for i, n in enumerate(self.sizes) if n > max_tokens]
        self.start = 0                                    # first batch to yield (for resuming mid-epoch)
        self.set_epoch(0)

    def _make(self, epoch: int) -> List[List[int]]:
        import numpy as np
        rng = np.random.RandomState(self.seed + epoch)
        order = rng.permutation(len(self.sizes)) if self.shuffle else np.arange(len(self.sizes))
        order = order[np.argsort(np.asarray(self.sizes)[order], kind="mergesort")]
        batches, cur, cur_max = [], [], 0
        for i in order.tolist():
            n = self.sizes[i]
            new_max = max(cur_max, n)
            full = (len(cur) + 1) * new_max > self.max_tokens or \
                (self.max_sentences is not None and len(cur) + 1 > self.max_sentences)
            if cur and full:
                batches.append(cur)
                cur, new_max = [], n
            cur.append(i)
            cur_max = new_max
        if cur:
            batches.append(cur)
        if self.shuffle:
            perm = rng.permutation(len(batches))
            batches = [batches[j] for j in perm]
        return batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.batches = self._make(epoch)

    def __iter__(self):
        return iter(self.batches[self.start:])

    def __len__(self) -> int:
        return len(self.batches) - self.start


class SignShubertDataset(Dataset):
    """SHuBERT's own output features (tools/shubert_inference.py), one stream (diagnostic baseline).
    Clips without a file are left out explicitly, as in SignFeatureDataset."""

    def __init__(self, manifest: str, feat_root: str, excluded_path: Optional[str] = None,
                 frames_cache: Optional[str] = None):
        from .streams import npy_shape, shubert_path
        items = read_manifest(manifest)
        have = {e.name[:-4] for e in os.scandir(feat_root) if e.name.endswith(".npy") and not e.name.endswith(".partial.npy")}
        self.items = [it for it in items if it["id"] in have]
        self.excluded = [it["id"] for it in items if it["id"] not in have]
        print(f"{manifest}: {len(self.items)} clips with SHuBERT features, {len(self.excluded)} without "
              f"(left out{', ids in ' + excluded_path if excluded_path and self.excluded else ''})", flush=True)
        if excluded_path and self.excluded:
            with open(excluded_path, "w") as f:
                f.write("".join(f"{i}\tno SHuBERT feature file\n" for i in self.excluded))
        self.feat_root = feat_root
        self.stream_names = ["shubert"]
        cache = frames_cache if frames_cache is not None else manifest + ".shubert_frames.json"
        counts = feature_frame_counts([it["id"] for it in self.items], feat_root, cache,
                                      path_fn=shubert_path, count_fn=lambda p: npy_shape(p)[1])
        self.frames = [counts[it["id"]] for it in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def num_frames(self, i: int) -> int:
        return self.frames[i]

    def __getitem__(self, i: int) -> dict:
        from .streams import load_shubert, shubert_path
        item = self.items[i]
        return {"id": item["id"], "text": item["text"], "streams": load_shubert(shubert_path(self.feat_root, item["id"]))}
