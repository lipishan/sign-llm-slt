"""Linear probe: do the hand streams carry eyebrow information (face leaking into hand crops)?

Many signs are made at the face, so a hand crop often contains the eyes and brows. If
hand-stream features predict eyebrow position, then ablating or steering the upper-face
stream does not remove all brow information from the model's input.

Per frame (only frames where the face AND that hand were detected in that frame):
  label   eyebrow height = (upper-lid y - mean brow y) / eye width, per side, averaged,
          then z-scored within each clip (removes the crop's aspect ratio and the
          signer's resting brow position); "raised" = z > 1
  input   left_hand or right_hand DINO features (384-d)
  split   the hand CROP (SHuBERT's: square, 1.5x the larger side of the hand's landmark
          box, centred on the hand) overlaps the face box vs not. The square is made in
          pixels of the signer-cropped frame, whose size comes from the extractor's
          clip_stats_shard*.jsonl (clips without stats assume a square frame).
Probes: ridge regression (R^2) and logistic regression (AUC for "raised"), trained and
tested on different YouTube videos (no signer/video overlap between train and test).
Baselines: the same probe on shuffled labels (floor); the upper_face stream (ceiling).

Leakage shows up as: hand-stream scores clearly above the shuffled baseline on
overlap frames, and clearly higher than on non-overlap frames (same number of frames).
Some signal on non-overlap frames can be genuine co-occurrence (e.g. question signs
with raised brows), not leakage; the overlap vs no-overlap gap is the leakage signature.

Example:
    python tools/probe_hand_face_leakage.py --features /mnt/pub2/features/SL/ytasl \\
        --num-clips 5000 --out probe_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np

STREAMS = ["left_hand", "right_hand", "face", "upper_face", "mouth"]
# order of brow_eye_landmarks (extract_features.BROW_EYE_IDX):
# 0-4 brow A (70 63 105 66 107), 5-9 brow B (336 296 334 293 300),
# 10-11 eye A corners (33 133), 12-13 eye A lids (159 upper, 145 lower),
# 14-15 eye B corners (362 263), 16-17 eye B lids (386 upper, 374 lower)
SIDES = [dict(brow=slice(0, 5), corners=(10, 11), upper_lid=12),
         dict(brow=slice(5, 10), corners=(14, 15), upper_lid=16)]


def brow_height(lm):
    """(T, 18, 3) landmarks -> (T,) eyebrow height (NaN where no face)."""
    lm = lm.astype(np.float64)
    hs = []
    for s in SIDES:
        brow_y = lm[:, s["brow"], 1].mean(1)
        lid_y = lm[:, s["upper_lid"], 1]
        width = np.linalg.norm(lm[:, s["corners"][0], :2] - lm[:, s["corners"][1], :2], axis=1)
        hs.append((lid_y - brow_y) / np.where(width > 1e-6, width, np.nan))
    import warnings
    with warnings.catch_warnings():                     # all-NaN frames (no face) stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(hs), axis=0)


def boxes_overlap(a, b):
    """(T, 4) x0 y0 x1 y1 boxes -> (T,) bool; False where either is NaN."""
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    inter = (np.minimum(a[:, 2], b[:, 2]) > np.maximum(a[:, 0], b[:, 0])) & \
            (np.minimum(a[:, 3], b[:, 3]) > np.maximum(a[:, 1], b[:, 1]))
    return ok & inter


def crop_frame_size(stat):
    """Frame size (w, h) MediaPipe saw: the signer crop (crop_to_box), rounded down to even
    sizes by the MP4V writer; the full frame when there was no signer box."""
    W, H, box = stat.get("width"), stat.get("height"), stat.get("box")
    if not W or not H:
        return None
    if box is None:
        w, h = W, H
    else:
        w = int(min(box[2], W)) - int(max(box[0], 0))
        h = int(min(box[3], H)) - int(max(box[1], 0))
    return w - w % 2, h - h % 2


def hand_crop_boxes(tight, size):
    """(T, 4) normalized landmark boxes -> (T, 4) normalized boxes of SHuBERT's hand crop
    (crop_hands.get_bounding_box with scale_factor=1.5, then adjust_bounding_box)."""
    w, h = size if size else (1.0, 1.0)
    px = tight * np.array([w, h, w, h])
    side = np.maximum(px[:, 2] - px[:, 0], px[:, 3] - px[:, 1]) * 1.5
    cx, cy = (px[:, 0] + px[:, 2]) / 2, (px[:, 1] + px[:, 3]) / 2
    x0 = np.clip(np.minimum(cx - side / 2, w - side), 0, None)     # shifted inside the frame, as theirs
    y0 = np.clip(np.minimum(cy - side / 2, h - side), 0, None)
    return np.stack([x0 / w, y0 / h, (x0 + side) / w, (y0 + side) / h], axis=1)


def clip_frames(z, frame_step=4, size=None):
    """Rows for one clip: dict of arrays over usable frames (face detected, label finite)."""
    h = brow_height(z["brow_eye_landmarks"])
    found = z["found"].astype(bool)
    face_ok = found[:, STREAMS.index("face")] & np.isfinite(h)
    if face_ok.sum() < 10:
        return None
    zs = np.full_like(h, np.nan)
    hv = h[face_ok]
    if hv.std() < 1e-8:
        return None
    zs[face_ok] = (hv - hv.mean()) / hv.std()
    keep = np.zeros(len(h), bool)
    keep[::frame_step] = True
    keep &= face_ok
    out = {"label": zs[keep], "upper_face": z["upper_face"][keep].astype(np.float32)}
    face_box = z["face_box"].astype(np.float64)
    for hand in ("left_hand", "right_hand"):
        out[hand] = z[hand][keep].astype(np.float32)
        out[hand + "_found"] = found[keep, STREAMS.index(hand)]
        crop = hand_crop_boxes(z[hand + "_box"].astype(np.float64), size)
        out[hand + "_overlap"] = boxes_overlap(crop, face_box)[keep]
    return out


def load_clip_sizes(folder):
    """{clip id: (w, h)} from the extractor's clip_stats_shard*.jsonl files."""
    sizes = {}
    for name in os.listdir(folder):
        if name.startswith("clip_stats_shard") and name.endswith(".jsonl"):
            with open(os.path.join(folder, name)) as f:
                for line in f:
                    try:
                        st = json.loads(line)
                    except ValueError:
                        continue
                    sz = crop_frame_size(st)
                    if sz:
                        sizes[st["id"]] = sz
    return sizes


def load_frames(files, frame_step, sizes=None):
    sizes = sizes or {}
    rows, groups = [], []
    for f in files:
        try:
            r = clip_frames(np.load(f), frame_step, sizes.get(os.path.basename(f)[:-4]))
        except Exception:
            continue
        if r is None or len(r["label"]) == 0:
            continue
        rows.append(r)
        groups.append(os.path.basename(f)[:11])          # YouTube video id
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    data["group"] = np.concatenate([[g] * len(r["label"]) for g, r in zip(groups, rows)])
    return data


def probe(X, y, groups, seed=0, shuffle=False):
    """Ridge R^2 and logistic AUC ('raised' = z > 1) on held-out videos."""
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    y = y.copy()
    if shuffle:
        rng.shuffle(y)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(X, y, groups))
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    ridge = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(Xtr, y[tr])
    r2 = float(r2_score(y[te], ridge.predict(Xte)))
    ytr, yte = y[tr] > 1, y[te] > 1
    auc = None
    if 0 < ytr.sum() < len(ytr) and 0 < yte.sum() < len(yte):
        clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        auc = float(roc_auc_score(yte, clf.decision_function(Xte)))
    return {"r2": r2, "auc_raised": auc, "n_train": int(len(tr)), "n_test": int(len(te))}


def run(data, seed=0, max_frames=200000):
    rng = np.random.default_rng(seed)
    res = {}

    def subset(mask, n=None):
        idx = np.flatnonzero(mask)
        n = min(len(idx), n or max_frames)
        return np.sort(rng.choice(idx, n, replace=False)) if n < len(idx) else idx

    all_idx = subset(np.ones(len(data["label"]), bool))
    res["upper_face (ceiling)"] = probe(data["upper_face"][all_idx], data["label"][all_idx], data["group"][all_idx], seed)
    for hand in ("left_hand", "right_hand"):
        found = data[hand + "_found"]
        ov, no = found & data[hand + "_overlap"], found & ~data[hand + "_overlap"]
        n = min(ov.sum(), no.sum(), max_frames)                 # same number of frames in both splits
        if n < 500:
            res[hand] = {"skipped": f"too few frames (overlap {int(ov.sum())}, no overlap {int(no.sum())})"}
            continue
        for name, mask in (("overlap", ov), ("no_overlap", no)):
            idx = subset(mask, n)
            X, y, g = data[hand][idx], data["label"][idx], data["group"][idx]
            res[f"{hand} | {name}"] = probe(X, y, g, seed)
            res[f"{hand} | {name} | shuffled labels"] = probe(X, y, g, seed, shuffle=True)
        res[f"{hand} | share of frames overlapping face"] = float(ov.sum() / max(1, found.sum()))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", required=True, help="folder of extract_features.py .npz files")
    p.add_argument("--num-clips", type=int, default=5000)
    p.add_argument("--frame-step", type=int, default=4, help="use every k-th frame (neighbouring frames are near-duplicates)")
    p.add_argument("--max-frames", type=int, default=200000, help="cap per probe")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    names = [e.name for e in os.scandir(args.features) if e.name.endswith(".npz") and not e.name.endswith(".partial.npz")]
    names.sort()
    random.Random(args.seed).shuffle(names)
    files = [os.path.join(args.features, n) for n in names[: args.num_clips]]
    sizes = load_clip_sizes(args.features)
    with_size = sum(os.path.basename(f)[:-4] in sizes for f in files)
    data = load_frames(files, args.frame_step, sizes)
    print(f"{len(files)} clips ({with_size} with frame size from clip stats), "
          f"{len(data['label'])} usable frames, {len(set(data['group']))} videos")
    res = {"clips": len(files), "clips_with_frame_size": with_size, "frames": int(len(data["label"])),
           "results": run(data, args.seed, args.max_frames)}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    for k, v in res["results"].items():
        if isinstance(v, dict) and "r2" in v:
            auc = "n/a" if v["auc_raised"] is None else f"{v['auc_raised']:.3f}"
            print(f"{k:45s} R2 {v['r2']:+.3f}   AUC(raised) {auc}   test frames {v['n_test']}")
        else:
            print(f"{k:45s} {v}")


if __name__ == "__main__":
    main()
