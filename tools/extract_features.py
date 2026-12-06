"""Extract frozen DINO features per articulator stream, following SHuBERT's pipeline.

Per clip (SHuBERT QUICKSTART order, their code imported unchanged where possible):
  1. signer crop-out   dataset/clips_bbox.py  (YOLOv8 + optical flow picks the signer)
  2. MediaPipe          dataset/kpe_mediapipe.py, their exact setup, every frame in order
  3. face / hand crops  dataset/crop_face.py, dataset/crop_hands.py control flow
                        (a missed detection reuses the last good crop, as theirs does),
                        plus our upper-face (mouth greyed) and mouth (eyes greyed) crops
  4. frozen DINOv2-S    features/dinov2_features.py model loading and preprocessing;
                        face model for face / upper_face / mouth, hand model for both hands

Differences from their scripts, all for speed or time alignment:
  * crops are not written to mp4 and decoded again, as theirs are; by default the cropped
    clip is read in parts and its crops go to the main process in groups of 512 frames as
    they are made, where DINO runs, so a clip's crops are never all in memory
    (--whole-clip-crops: mode of the first run, same features);
    the signer crop-out holds the whole clip in memory, as theirs does;
  * frames before the first detection get a black crop (theirs drops those frames,
    which would misalign the streams with the SMPL-X body stream);
  * DINO runs in half precision (--dtype float32 for exact numerics), batched across frames;
  * --frame-stride keeps every k-th frame for crops + DINO (MediaPipe and the signer
    crop still see every frame, because MediaPipe tracks frame to frame).

Output: <out>/<clip id>.npz with, for the kept frames,
    left_hand, right_hand, face, upper_face, mouth   (T, 384) float16
    found                (T, 5) bool   crop came from a detection in this frame
    brow_eye_landmarks   (T, 18, 3) float16  MediaPipe face mesh points for brows and
                                             eyes (NaN if no face); for the linear probe
    face_box, left_hand_box, right_hand_box  (T, 4) float16  normalized x0, y0, x1, y1
                                             (NaN if none); for hand-face overlap
    body_posture         (T, 14) float32  SHuBERT's body input: MediaPipe nose, shoulders,
                                          elbows, wrists in their signing-space normalization
                                          (features/body_features.py); -9999 before the first pose
    frame_index (T,), fps, num_frames_total, signer_crop_ok
Clip id = video file name without extension.

Examples:
    # time 100 random clips
    python tools/extract_features.py --shubert-repo ~/SHuBERT --video-dir /data/ytasl/clips \\
        --face-model face_landmarker.task --hand-model hand_landmarker.task --yolo-model yolov8n.pt \\
        --dino-face dino_faces.pt --dino-hand dino_hands.pt --out features/ytasl --num-clips 100
    # everything listed in a manifest, split over 2 processes
    ... --manifest data/llm/ytasl/train.no_openasl_eval.jsonl --num-clips all --shard 0 --num-shards 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STREAMS = ["left_hand", "right_hand", "face", "upper_face", "mouth"]
FACE_STREAMS = ["face", "upper_face", "mouth"]
# MediaPipe face mesh: brows (left 70 63 105 66 107, right 336 296 334 293 300) and eyes
# (corners 33 133 362 263, upper / lower lids 159 145 386 374)
BROW_EYE_IDX = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 33, 133, 159, 145, 362, 263, 386, 374]
EYE_BOX_IDX = ([69, 168, 156, 118, 54], [168, 299, 347, 336, 301])   # SHuBERT crop_face.py
MOUTH_BOX_IDX = [164, 212, 432, 18]
CROP = 224


# ------------------------------------------------------------------ clip selection
def parse_num_clips(value: str):
    """'all' -> None (every clip); otherwise a positive int."""
    if value == "all":
        return None
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("--num-clips must be a positive number or 'all'")
    return n


def index_videos(video_dir: str) -> dict:
    """{clip id: path} for every .mp4 under video_dir (recursive)."""
    index = {}
    for root, _, files in os.walk(video_dir):
        for f in files:
            if f.endswith(".mp4"):
                index[f[:-4]] = os.path.join(root, f)
    return index


def select_clips(index: dict, ids=None, num_clips=None, seed=0, shard=0, num_shards=1):
    """Sorted (id, path) list: optionally restricted to `ids`, randomly sampled, then sharded."""
    keys = sorted(index) if ids is None else sorted(i for i in set(ids) if i in index)
    if num_clips is not None and num_clips < len(keys):
        keys = sorted(random.Random(seed).sample(keys, num_clips))
    keys = keys[shard::num_shards]
    return [(k, index[k]) for k in keys]


# ------------------------------------------------------------------ steps 2-3 for one clip
def _box(landmarks, idx_groups, shape):
    """Normalized (x0, y0, x1, y1) around the given landmark index groups."""
    pts = np.array([landmarks[i][:2] for g in idx_groups for i in g], dtype=np.float32)
    return np.concatenate([pts.min(0), pts.max(0)])


def _hand_box(hand, shape):
    pts = np.array([p[:2] for p in hand], dtype=np.float32)
    return np.concatenate([pts.min(0), pts.max(0)])


def crops_for_clip(frames, landmarks, face_mod, hand_mod, face_part_crop, stride=1):
    """SHuBERT's crop_face.py / crop_hands.py control flow over one clip, kept frames only.

    frames: (N, H, W, 3) uint8 RGB; landmarks: list of N MediaPipe results (their
    detect_holistic dicts) or None. A missed detection reuses the last good crop; we keep
    the source (frame index, landmarks) and cut the crop when needed, so the result equals
    cropping every frame. Returns crops {stream: (T, 224, 224, 3) uint8}, found (T, 5),
    brow_eye (T, 18, 3), boxes {face, left_hand, right_hand: (T, 4)}, kept frame indices.
    """
    n = len(frames)
    keep = list(range(0, n, stride))
    T = len(keep)
    crops = {s: np.zeros((T, CROP, CROP, 3), np.uint8) for s in STREAMS}
    found = np.zeros((T, len(STREAMS)), bool)
    brow_eye = np.full((T, len(BROW_EYE_IDX), 3), np.nan, np.float32)
    boxes = {k: np.full((T, 4), np.nan, np.float32) for k in ("face", "left_hand", "right_hand")}
    shape = frames.shape[1:] if n else (0, 0, 3)

    def cut_face(src):
        t, lms = src
        img = frames[t]
        return {"face": face_mod.resize_frame(face_mod.cues_on_grey_background(img, lms), (CROP, CROP)),
                "upper_face": face_mod.resize_frame(face_part_crop(face_mod, img, lms, "eyes"), (CROP, CROP)),
                "mouth": face_mod.resize_frame(face_part_crop(face_mod, img, lms, "mouth"), (CROP, CROP))}

    def cut_hand(src):
        t, lms = src
        box = hand_mod.adjust_bounding_box(hand_mod.get_bounding_box(lms, shape, scale_factor=1.5), shape)
        return hand_mod.resize_frame(hand_mod.crop_frame(frames[t], box), (CROP, CROP))

    prev_result = None
    last = {"face": None, "left_hand": None, "right_hand": None}     # (frame index, landmarks)
    kept_pos = {t: j for j, t in enumerate(keep)}
    for t in range(n):
        lm = landmarks[t]
        reused = lm is None                  # theirs re-crops this frame with the previous landmarks
        if lm is None:                       # MediaPipe failed on this frame
            if prev_result is None:
                continue                     # theirs drops the frame; we leave it black
            lm = prev_result
        else:
            prev_result = lm
        now = {"face": None, "left_hand": None, "right_hand": None}
        if lm.get("pose_landmarks") is not None:
            pose = lm["pose_landmarks"][0]
            left, right = hand_mod.select_hands(pose, lm.get("hand_landmarks"), shape)
            if left is not None:
                now["left_hand"] = (t, left)
            if right is not None:
                now["right_hand"] = (t, right)
            if lm.get("face_landmarks") is not None:
                now["face"] = (t, face_mod.select_face(pose, lm["face_landmarks"]))
        for k in last:                       # missed detection -> last good crop
            if now[k] is not None:
                last[k] = now[k]
        if reused:                           # crops follow theirs, but nothing was detected here
            now = {k: None for k in now}
        if t not in kept_pos:
            continue
        j = kept_pos[t]
        if last["face"] is not None:
            for s, img in cut_face(last["face"]).items():
                crops[s][j] = img
            found[j, [STREAMS.index(s) for s in FACE_STREAMS]] = now["face"] is not None
        for k in ("left_hand", "right_hand"):
            if last[k] is not None:
                crops[k][j] = cut_hand(last[k])
                found[j, STREAMS.index(k)] = now[k] is not None
        if now["face"] is not None:
            f = now["face"][1]
            brow_eye[j] = np.array([f[i] for i in BROW_EYE_IDX], np.float32)
            boxes["face"][j] = _box(f, [*EYE_BOX_IDX, MOUTH_BOX_IDX], shape)
        for k in ("left_hand", "right_hand"):
            if now[k] is not None:
                boxes[k][j] = _hand_box(now[k][1], shape)
    return crops, found, brow_eye, boxes, np.array(keep)


class CropStream:
    """crops_for_clip() + body_posture(), one frame at a time, with the same results
    (tests/tools/test_extract_features.py checks this). The crops of each kept frame are
    handed to `sink(j, crops)` as soon as they are made, so a clip's crops are never all
    in memory. Same control flow as crops_for_clip(): a crop is cut from the frame where
    its landmarks were found and reused until the next detection."""

    def __init__(self, n, face_mod, hand_mod, face_part_crop, normalize, stride=1, sink=None):
        self.face_mod, self.hand_mod, self.part, self.normalize = face_mod, hand_mod, face_part_crop, normalize
        self.keep = list(range(0, n, stride))
        self.kept_pos = {t: j for j, t in enumerate(self.keep)}
        T = len(self.keep)
        self.found = np.zeros((T, len(STREAMS)), bool)
        self.brow_eye = np.full((T, len(BROW_EYE_IDX), 3), np.nan, np.float32)
        self.boxes = {k: np.full((T, 4), np.nan, np.float32) for k in ("face", "left_hand", "right_hand")}
        self.body = np.zeros((T, 14), np.float32)
        self.sink = sink
        self.prev_result, self.prev_body = None, None
        self.last = {"face": None, "left_hand": None, "right_hand": None}    # landmarks of the last good crop
        self.cache = {"face": None, "left_hand": None, "right_hand": None}   # that crop, cut from its frame
        self._black = np.zeros((CROP, CROP, 3), np.uint8)

    def _cut(self, k, img, lms, shape):
        f, h = self.face_mod, self.hand_mod
        if k == "face":
            return {"face": f.resize_frame(f.cues_on_grey_background(img, lms), (CROP, CROP)),
                    "upper_face": f.resize_frame(self.part(f, img, lms, "eyes"), (CROP, CROP)),
                    "mouth": f.resize_frame(self.part(f, img, lms, "mouth"), (CROP, CROP))}
        box = h.adjust_bounding_box(h.get_bounding_box(lms, shape, scale_factor=1.5), shape)
        return h.resize_frame(h.crop_frame(img, box), (CROP, CROP))

    def _emit(self, t):
        if t not in self.kept_pos or self.sink is None:
            return
        crops = {}
        face = self.cache["face"] if self.last["face"] is not None else None
        for s in FACE_STREAMS:
            crops[s] = face[s] if face is not None else self._black
        for k in ("left_hand", "right_hand"):
            crops[k] = self.cache[k] if self.last[k] is not None else self._black
        self.sink(self.kept_pos[t], crops)

    def push(self, t, frame, lm):
        """Frame t (H, W, 3) uint8 RGB and its MediaPipe result (or None), in order t = 0, 1, ..."""
        shape = frame.shape
        # body_posture(): raw result; a frame without pose reuses the previous one; -9999 before the first
        if lm is not None and lm.get("pose_landmarks") is not None:
            pts = self.normalize(lm["pose_landmarks"][0][0:25])
            self.prev_body = np.array([pts[i] for i in POSE_IDX], dtype=np.float64).flatten()
        cur_body = self.prev_body if self.prev_body is not None else np.full(14, -9999.0)
        if t in self.kept_pos:
            self.body[self.kept_pos[t]] = cur_body.astype(np.float32)

        reused = lm is None
        if lm is None:
            if self.prev_result is None:     # theirs drops the frame; we leave it black
                self._emit(t)
                return
            lm = self.prev_result
        else:
            self.prev_result = lm
        now = {"face": None, "left_hand": None, "right_hand": None}
        if lm.get("pose_landmarks") is not None:
            pose = lm["pose_landmarks"][0]
            left, right = self.hand_mod.select_hands(pose, lm.get("hand_landmarks"), shape)
            now["left_hand"], now["right_hand"] = left, right
            if lm.get("face_landmarks") is not None:
                now["face"] = self.face_mod.select_face(pose, lm["face_landmarks"])
        for k in self.last:                  # missed detection -> last good crop
            if now[k] is not None:
                self.last[k] = now[k]
                self.cache[k] = self._cut(k, frame, now[k], shape)
        if reused:                           # crops follow theirs, but nothing was detected here
            now = {k: None for k in now}
        if t not in self.kept_pos:
            return
        j = self.kept_pos[t]
        if self.last["face"] is not None:
            self.found[j, [STREAMS.index(s) for s in FACE_STREAMS]] = now["face"] is not None
        for k in ("left_hand", "right_hand"):
            if self.last[k] is not None:
                self.found[j, STREAMS.index(k)] = now[k] is not None
        if now["face"] is not None:
            self.brow_eye[j] = np.array([now["face"][i] for i in BROW_EYE_IDX], np.float32)
            self.boxes["face"][j] = _box(now["face"], [*EYE_BOX_IDX, MOUTH_BOX_IDX], shape)
        for k in ("left_hand", "right_hand"):
            if now[k] is not None:
                self.boxes[k][j] = _hand_box(now[k], shape)
        self._emit(t)


class GroupSender:
    """Worker side of reading a clip in parts: takes the crops of each kept frame (from CropStream)
    and puts them on `out`, a queue to the main process, in groups of `batch_size` frames: the same
    batches dino_embed() makes over a whole clip. DINO runs only in the main process, as in the
    first run. Only a few groups are in memory at a time (the queue has a size limit)."""

    def __init__(self, out, clip_id, batch_size):
        self.out, self.clip_id, self.bs = out, clip_id, batch_size
        self.buf = {s: [] for s in STREAMS}
        self.n_groups, self.seconds = 0, 0.0          # seconds = time spent waiting on a full queue

    def _send(self):
        if not self.buf[STREAMS[0]]:
            return
        t0 = time.time()
        self.out.put((self.clip_id, self.n_groups, {s: np.stack(self.buf[s]) for s in STREAMS}))
        self.seconds += time.time() - t0
        self.n_groups += 1
        self.buf = {s: [] for s in STREAMS}

    def __call__(self, j, crops):
        for s in STREAMS:
            self.buf[s].append(crops[s])
        if len(self.buf[STREAMS[0]]) == self.bs:
            self._send()

    def finish(self):
        self._send()
        return self.n_groups


class GroupCollector:
    """Main side: runs DINO on each group as it arrives and puts each clip's features together
    in order. The features equal dino_embed() over the whole clip (same batches)."""

    def __init__(self, models, device, dtype, batch_size):
        self.models, self.device, self.dtype, self.bs = models, device, dtype, batch_size
        self.parts, self.seconds, self.dropped = {}, {}, set()

    def add(self, msg):
        clip_id, idx, crops = msg
        if clip_id in self.dropped:
            return
        t0 = time.time()
        feats = {s: dino_embed(self.models["face"] if s in FACE_STREAMS else self.models["hand"],
                               crops[s], self.device, self.dtype, self.bs) for s in STREAMS}
        self.parts.setdefault(clip_id, {})[idx] = feats
        self.seconds[clip_id] = self.seconds.get(clip_id, 0.0) + time.time() - t0

    def count(self, clip_id):
        return len(self.parts.get(clip_id, {}))

    def take(self, clip_id, n_groups):
        parts = self.parts.pop(clip_id, {})
        if sorted(parts) != list(range(n_groups)):
            raise RuntimeError(f"{clip_id}: got crop groups {sorted(parts)}, expected 0..{n_groups - 1}")
        feats = {s: np.concatenate([parts[i][s] for i in range(n_groups)]) if n_groups
                 else np.zeros((0, 384), np.float16) for s in STREAMS}
        return feats, self.seconds.pop(clip_id, 0.0)

    def drop(self, clip_id):
        self.parts.pop(clip_id, None)
        self.seconds.pop(clip_id, None)
        self.dropped.add(clip_id)


POSE_IDX = [0, 11, 12, 13, 14, 15, 16]          # nose, shoulders, elbows, wrists (body_features.py)


def body_posture(landmarks, normalize):
    """SHuBERT's keypoints_to_numpy() control flow on in-memory landmarks -> (N, 14).

    `normalize` is their normalize_pose_keypoints. A frame without pose reuses the previous
    one; before the first pose, -9999. (Theirs stores that case as 7x2 instead of 14, which
    breaks np.array; here it is always 14.)"""
    prev, out = None, []
    for lm in landmarks:
        if lm is not None and lm.get("pose_landmarks") is not None:
            pts = normalize(lm["pose_landmarks"][0][0:25])
            cur = np.array([pts[j] for j in POSE_IDX], dtype=np.float64).flatten()
            prev = cur
        elif prev is not None:
            cur = prev
        else:
            cur = np.full(14, -9999.0)
        out.append(cur)
    return np.array(out, dtype=np.float32).reshape(len(landmarks), 14)


def video_frame_count(path):
    """Frame count from the container header (no decoding)."""
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


class ClipCropper:
    def __init__(self, args):
        import decord  # noqa: F401  (fail early if missing)
        from check_crops import face_part_crop, load_shubert
        self.args = args
        if args.threads_per_worker:
            import cv2
            import torch
            torch.set_num_threads(args.threads_per_worker)
            cv2.setNumThreads(args.threads_per_worker)
        self.face_part_crop = face_part_crop
        self.kpe, self.face, self.hands, self.bbox = load_shubert(args.shubert_repo, args.face_model, args.hand_model)
        from check_crops import _load
        self.body = _load("shubert_body_features", os.path.join(args.shubert_repo, "features", "body_features.py"))
        self.tmp = tempfile.mkdtemp(prefix="signer_crop_", dir=args.tmp_dir)
        self.boxes = {}
        if getattr(args, "signer_boxes", None):
            with open(args.signer_boxes) as f:
                self.boxes = json.load(f)
        if not args.no_signer_crop:
            from ultralytics import YOLO
            model, device = YOLO(args.yolo_model), args.yolo_device
            self.yolo = lambda x: model(x, device=device, verbose=False)

    def __call__(self, clip_id, path, features=None, chunk=256):
        """features=None: as before, all crops of the clip are returned ("crops").
        features=GroupSender(...): the cropped clip is read `chunk` frames at a time and its crops
        are sent to the main process in groups as they are made ("n_groups" is returned); memory stays small.
        Both give the same crops and features. The signer crop-out holds the whole clip, as SHuBERT's does."""
        import decord
        from signer_crop import signer_crop
        timing, info = {}, {}
        n_frames = video_frame_count(path)
        if self.args.max_frames_per_clip and n_frames > self.args.max_frames_per_clip:
            # every full-resolution frame is held in memory; a very long clip would exhaust RAM
            raise RuntimeError(f"skipped: {n_frames} frames > --max-frames-per-clip {self.args.max_frames_per_clip}")
        src, signer_ok = path, False
        if not self.args.no_signer_crop:
            cropped = os.path.join(self.tmp, clip_id + ".mp4")
            if clip_id in self.boxes:              # given signer box (e.g. OpenASL) instead of YOLO + motion
                from signer_crop import box_crop
                sc = box_crop(path, cropped, self.boxes[clip_id])
            else:
                sc = signer_crop(path, cropped, self.yolo, self.bbox, self.args.signer_motion, self.args.yolo_batch)
            for k in ("read", "yolo", "motion", "choose", "write"):
                timing["signer_" + k] = sc["t_" + k]
            info = {k: sc[k] for k in ("width", "height", "max_persons", "motion_ran", "box")}
            info["box_source"] = sc.get("box_source", "yolo")
            if "error" in sc:
                info["signer_error"] = sc["error"]
            if os.path.exists(cropped):
                src, signer_ok = cropped, True
        if features is not None:
            return self._stream(clip_id, path, src, signer_ok, features, chunk, timing, info)
        t0 = time.time()
        vr = decord.VideoReader(src)
        fps = float(vr.get_avg_fps())
        frames = vr.get_batch(list(range(len(vr)))).asnumpy()
        del vr
        if src != path:
            os.remove(src)
        timing["decode"] = time.time() - t0
        t0 = time.time()
        landmarks = []
        for fr in frames:                    # in order: MediaPipe tracks frame to frame
            try:
                landmarks.append(self.kpe.detect_holistic(fr)[1])
            except Exception:
                landmarks.append(None)
        timing["mediapipe"] = time.time() - t0
        t0 = time.time()
        crops, found, brow_eye, boxes, keep = crops_for_clip(
            frames, landmarks, self.face, self.hands, self.face_part_crop, self.args.frame_stride)
        timing["crops"] = time.time() - t0
        body = body_posture(landmarks, self.body.normalize_pose_keypoints)[keep]
        return {"id": clip_id, "crops": crops, "found": found, "brow_eye": brow_eye, "boxes": boxes, "body": body,
                "frame_index": keep, "fps": fps, "num_frames_total": len(frames),
                "signer_crop_ok": signer_ok, "timing": timing, "info": info}

    def _stream(self, clip_id, path, src, signer_ok, features, chunk, timing, info):
        import decord
        vr = decord.VideoReader(src)
        fps = float(vr.get_avg_fps())
        n = len(vr)
        stream = CropStream(n, self.face, self.hands, self.face_part_crop, self.body.normalize_pose_keypoints,
                            self.args.frame_stride, sink=features)
        t_decode = t_mp = t_rest = 0.0
        t_start = t_print = time.time()
        for s in range(0, n, chunk):
            if time.time() - t_print > 60:     # long clips: progress inside the clip (stderr: stdout is muted)
                t_print = time.time()
                rate = s / max(t_print - t_start, 1e-9)
                print(f"[clip {clip_id}] {s}/{n} frames, {rate:.1f} frames/s, "
                      f"~{(n - s) / max(rate, 1e-9) / 60:.0f} min left", file=sys.stderr, flush=True)
            t0 = time.time()
            frames = vr.get_batch(list(range(s, min(n, s + chunk)))).asnumpy()
            t_decode += time.time() - t0
            for i, fr in enumerate(frames):  # in order: MediaPipe tracks frame to frame
                t0 = time.time()
                try:
                    lm = self.kpe.detect_holistic(fr)[1]
                except Exception:
                    lm = None
                t1 = time.time()
                stream.push(s + i, fr, lm)
                t_mp += t1 - t0
                t_rest += time.time() - t1
            del frames
        del vr
        if src != path:
            os.remove(src)
        n_groups = features.finish()
        timing.update(decode=t_decode, mediapipe=t_mp, crops=t_rest - features.seconds, queue_wait=features.seconds)
        return {"id": clip_id, "n_groups": n_groups, "found": stream.found, "brow_eye": stream.brow_eye,
                "boxes": stream.boxes, "body": stream.body, "frame_index": np.array(stream.keep), "fps": fps,
                "num_frames_total": n, "signer_crop_ok": signer_ok, "timing": timing, "info": info}


_WORKER = {}


def _worker_init(args, side=None):
    """No DINO here: it runs in the main process. `side` is the queue for crop groups (reading in parts)."""
    _WORKER["cropper"] = ClipCropper(args)
    _WORKER["args"], _WORKER["side"] = args, side


def _worker_run(clip):
    import contextlib
    import io
    clip_id, path = clip
    try:
        with contextlib.redirect_stdout(io.StringIO()):     # their code prints per frame
            if _WORKER.get("side") is not None:
                sender = GroupSender(_WORKER["side"], clip_id, _WORKER["args"].dino_batch_size)
                return _WORKER["cropper"](clip_id, path, features=sender)
            return _WORKER["cropper"](clip_id, path)
    except Exception as e:                                  # log and move on, like their problem files
        return {"id": clip_id, "error": f"{type(e).__name__}: {e}"}


class RunStopped(RuntimeError):
    """The run cannot go on (workers keep dying, or nothing happens for too long)."""


def iter_clips(todo, num_workers, init_args, init=_worker_init, run=_worker_run, max_waiting=None,
               report_slow_seconds=3600, poll_seconds=30, report_every_seconds=600,
               on_side=None, ready=None, side_size=None, stall_seconds=3600, max_restarts=None):
    """Yield processed clips in the order they finish (not input order, so one long clip
    never stalls the other workers). At most `max_waiting` clips (default 2 per worker)
    are queued or in progress, which bounds memory. Every result is kept, however late;
    clips waiting longer than `report_slow_seconds` are only reported.

    on_side / ready (reading clips in parts): workers put crop groups on a queue (at most
    `side_size` groups, default 2 per worker); each group is handed to on_side(msg) in this
    process while waiting, and a clip is yielded once ready(item) says all its groups arrived.

    Stops with RunStopped (never waits forever): if worker processes die more than
    `max_restarts` times (default: the number of workers), or if no clip finishes and no
    crop group arrives for `stall_seconds`. A dying worker is reported each time; the clip it
    had never returns, so the run would otherwise wait forever."""
    import queue
    side_mode = on_side is not None
    ready = ready or (lambda item: True)
    if num_workers == 0:
        side = queue.Queue() if side_mode else None
        init(init_args, side) if side_mode else init(init_args)
        for clip in todo:
            item = run(clip)
            while side_mode and not side.empty():
                on_side(side.get())
            yield item
        return
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    done = queue.Queue()
    clips = iter(todo)
    max_waiting = max_waiting or 2 * num_workers
    max_restarts = num_workers if max_restarts is None else max_restarts
    side = ctx.Queue(maxsize=side_size or 2 * num_workers) if side_mode else None
    pending, held = {}, []                         # clip id -> submit time; results waiting for groups
    initargs = (init_args, side) if side_mode else (init_args,)

    with ctx.Pool(num_workers, initializer=init, initargs=initargs) as pool:
        def submit():
            clip = next(clips, None)
            if clip is None:
                return
            pending[clip[0]] = time.time()
            pool.apply_async(run, (clip,), callback=done.put,
                             error_callback=lambda e, c=clip: done.put({"id": c[0], "error": repr(e)}))

        def drain():
            got = 0
            while side_mode:
                try:
                    on_side(side.get_nowait())
                except queue.Empty:
                    break
                got += 1
            return got

        seen = {p.pid for p in pool._pool}
        restarts = 0
        for _ in range(max_waiting):
            submit()
        last_report = 0.0
        last_progress = time.time()
        while pending or held:
            if drain():
                last_progress = time.time()
            for item in [h for h in held if ready(h)]:
                held.remove(item)
                yield item
            try:
                item = done.get(timeout=1.0 if side_mode else poll_seconds)
            except queue.Empty:
                now = time.time()
                pids = {p.pid for p in pool._pool}
                new = pids - seen
                if new:
                    seen |= pids
                    restarts += len(new)
                    print(f"[worker died] {len(new)} worker process(es) ended unexpectedly and were restarted "
                          f"({restarts} so far); the clip a dead worker had will not return", flush=True)
                    if restarts > max_restarts:
                        raise RunStopped(f"workers died {restarts} times (limit {max_restarts}); stopping the run. "
                                         f"Clips not finished: {sorted(pending)[:10]}")
                if now - last_progress > stall_seconds:
                    raise RunStopped(f"no clip finished and no crops arrived for {stall_seconds / 60:.0f} min; "
                                     f"stopping the run. Clips not finished: {sorted(pending)[:10]}")
                slow = sorted((now - t, c) for c, t in pending.items() if now - t > report_slow_seconds)
                if slow and now - last_report >= report_every_seconds:
                    last_report = now
                    print(f"[slow] {len(slow)} clip(s) queued or running for over {report_slow_seconds / 60:.0f} min "
                          f"(results are never dropped): "
                          + ", ".join(f"{c} ({w / 60:.0f} min)" for w, c in slow[::-1][:5]), flush=True)
                continue
            last_progress = time.time()
            pending.pop(item["id"], None)
            submit()
            if "error" in item or ready(item):
                yield item
            else:
                held.append(item)


# ------------------------------------------------------------------ step 4 (GPU)
def load_dino(path, device):
    """As SHuBERT features/dinov2_features.py: DINOv2-S/14 with registers + their fine-tuned teacher."""
    import torch
    import torch.nn as nn
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", pretrained=False)
    state = torch.load(path, map_location="cpu")["teacher"]
    state = {k.replace("backbone.", ""): v for k, v in state.items() if "dino_head" not in k}
    model.pos_embed = nn.Parameter(torch.zeros(1, 257, 384))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def dino_embed(model, images, device, dtype, batch_size):
    """(N, 224, 224, 3) uint8 RGB -> (N, 384) float16; ToTensor + ImageNet Normalize, as theirs."""
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    use_amp = dtype != torch.float32 and device.type == "cuda"
    with torch.no_grad(), torch.autocast(device.type, dtype=dtype, enabled=use_amp):
        for s in range(0, len(images), batch_size):
            x = torch.from_numpy(images[s: s + batch_size]).to(device, non_blocking=True)
            x = (x.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy().astype(np.float16) if out else np.zeros((0, 384), np.float16)


def save_clip(out_dir, item, feats):
    """Write to a temporary file, then rename, so a stopped run never leaves a half-written .npz."""
    final = os.path.join(out_dir, item["id"] + ".npz")
    tmp = os.path.join(out_dir, item["id"] + ".partial.npz")
    np.savez(tmp,
             **{s: feats[s] for s in STREAMS},
             found=item["found"], brow_eye_landmarks=item["brow_eye"].astype(np.float16),
             face_box=item["boxes"]["face"].astype(np.float16),
             left_hand_box=item["boxes"]["left_hand"].astype(np.float16),
             right_hand_box=item["boxes"]["right_hand"].astype(np.float16),
             body_posture=item["body"], frame_index=item["frame_index"], fps=item["fps"],
             num_frames_total=item["num_frames_total"], signer_crop_ok=item["signer_crop_ok"])
    os.replace(tmp, final)


# ------------------------------------------------------------------ main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shubert-repo", required=True)
    p.add_argument("--video-dir", required=True, help="raw clips (.mp4, searched recursively); id = file name")
    p.add_argument("--manifest", help="only clips whose id is in this JSONL manifest")
    p.add_argument("--num-clips", type=parse_num_clips, default=parse_num_clips("100"),
                   help="number of clips to sample at random, or 'all' (default: 100)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--face-model", required=True, help="MediaPipe face_landmarker.task")
    p.add_argument("--hand-model", required=True, help="MediaPipe hand_landmarker.task")
    p.add_argument("--yolo-model", help="yolov8n.pt (SHuBERT step 1)")
    p.add_argument("--yolo-device", default="cpu", help="cpu or cuda:0 for the signer crop-out")
    p.add_argument("--no-signer-crop", action="store_true")
    p.add_argument("--signer-motion", choices=["flow", "diff"], default="flow",
                   help="choosing the signer among several people: SHuBERT's optical flow, or frame differencing")
    p.add_argument("--yolo-batch", type=int, default=1, help="frames per YOLO call (1 = as SHuBERT)")
    p.add_argument("--signer-boxes", help="JSON {clip id: [x0, y0, x1, y1] normalized}, e.g. OpenASL bbox-v1.0.json; "
                                          "used instead of YOLO + motion for listed clips, others fall back")
    p.add_argument("--threads-per-worker", type=int, default=1,
                   help="CPU threads per worker for torch / OpenCV / OpenMP (0 = library defaults)")
    p.add_argument("--dino-face", required=True, help="SHuBERT release: face DINOv2 checkpoint")
    p.add_argument("--dino-hand", required=True, help="SHuBERT release: hand DINOv2 checkpoint")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p.add_argument("--dino-batch-size", type=int, default=512)
    p.add_argument("--frame-stride", type=int, default=1, help="keep every k-th frame for crops + DINO")
    p.add_argument("--num-workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                   help="CPU processes for steps 1-3")
    p.add_argument("--tmp-dir", default=None, help="for signer-cropped clips (e.g. /dev/shm)")
    p.add_argument("--max-frames-per-clip", type=int, default=0,
                   help="skip (and log) longer clips; 0 = no limit (default). Not in SHuBERT.")
    p.add_argument("--report-slow-minutes", type=float, default=60,
                   help="report clips queued or running longer than this; results are never dropped")
    p.add_argument("--whole-clip-crops", action="store_true",
                   help="mode of the first run: a worker holds all crops of a clip and sends them at the end. "
                        "Default: the cropped clip is read in parts and crops are sent in groups of "
                        "--dino-batch-size frames as they are made (same features, small memory). "
                        "DINO runs in the main process either way")
    p.add_argument("--stall-minutes", type=float, default=60,
                   help="stop the run if no clip finishes and no crops arrive for this long")
    p.add_argument("--max-worker-restarts", type=int, default=None,
                   help="stop the run if worker processes die more often than this (default: --num-workers)")
    p.add_argument("--out", required=True)
    p.add_argument("--log-name", default=None,
                   help="name for this run's log files (errors_<name>.txt, clip_stats_<name>.jsonl, summary_<name>.json) "
                        "so earlier runs' logs in --out are kept; default: shard<shard>")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if not args.no_signer_crop and not args.yolo_model:
        p.error("give --yolo-model (SHuBERT step 1), or --no-signer-crop")
    return args


def main(argv=None):
    args = parse_args(argv)
    import torch

    os.makedirs(args.out, exist_ok=True)
    t_list = time.time()
    index = index_videos(args.video_dir)
    if not index:
        raise SystemExit(f"no .mp4 files found under --video-dir {args.video_dir}")
    ids = None
    if args.manifest:
        with open(args.manifest) as f:
            ids = [json.loads(l)["id"] for l in f if l.strip()]
        missing = len(set(ids)) - len(set(ids) & set(index))
        print(f"manifest: {len(set(ids))} clips, {missing} without a video in --video-dir")
    total_available = len(index) if ids is None else len(set(ids) & set(index))
    clips = select_clips(index, ids, args.num_clips, args.seed, args.shard, args.num_shards)
    todo = [c for c in clips if args.overwrite or not os.path.exists(os.path.join(args.out, c[0] + ".npz"))]
    print(f"found {len(index)} videos in {time.time() - t_list:.0f}s; selected {len(clips)}, "
          f"{len(clips) - len(todo)} already done, {len(todo)} to process")
    if not todo:
        return

    if args.threads_per_worker:               # inherited by the spawned workers
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = str(args.threads_per_worker)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    print(f"loading DINO models on {device} (main process) ...", flush=True)
    dino = {"face": load_dino(args.dino_face, device), "hand": load_dino(args.dino_hand, device)}
    collector = GroupCollector(dino, device, dtype, args.dino_batch_size)
    in_parts = not args.whole_clip_crops

    stats = {"clips": 0, "frames": 0, "kept_frames": 0, "errors": 0, "dino": 0.0,
             "motion_ran": 0, "signer_crop_failed": 0, "given_box": 0, "found": np.zeros(len(STREAMS)), "cpu": {}}
    log = args.log_name or f"shard{args.shard}"
    errors = open(os.path.join(args.out, f"errors_{log}.txt"), "a")
    per_clip = open(os.path.join(args.out, f"clip_stats_{log}.jsonl"), "a")
    t_start = time.time()
    stopped = None
    clip_iter = iter_clips(todo, args.num_workers, args, report_slow_seconds=args.report_slow_minutes * 60,
                           on_side=collector.add if in_parts else None,
                           ready=(lambda it: collector.count(it["id"]) >= it.get("n_groups", 0)) if in_parts else None,
                           stall_seconds=args.stall_minutes * 60, max_restarts=args.max_worker_restarts)
    while True:
        try:
            item = next(clip_iter)
        except StopIteration:
            break
        except RunStopped as e:
            stopped = str(e)
            print(f"\n[STOPPED] {stopped}\n", flush=True)
            break
        if "error" in item:
            collector.drop(item["id"])
            stats["errors"] += 1
            errors.write(f"{item['id']}\t{item['error']}\n"); errors.flush()
            print(f"[error] {item['id']}: {item['error'][:200]}", flush=True)
            continue
        if "n_groups" in item:                 # crops came in groups; DINO ran on each as it arrived
            feats, t_dino = collector.take(item["id"], item["n_groups"])
        else:
            t0 = time.time()
            feats = {}
            for s in STREAMS:
                model = dino["face"] if s in FACE_STREAMS else dino["hand"]
                feats[s] = dino_embed(model, item["crops"][s], device, dtype, args.dino_batch_size)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_dino = time.time() - t0
        stats["dino"] += t_dino
        save_clip(args.out, item, feats)
        for k, v in item["timing"].items():
            stats["cpu"][k] = stats["cpu"].get(k, 0.0) + v
        info = item.get("info", {})
        stats["motion_ran"] += bool(info.get("motion_ran"))
        stats["given_box"] += info.get("box_source") == "given"
        stats["signer_crop_failed"] += (not args.no_signer_crop) and not item["signer_crop_ok"]
        per_clip.write(json.dumps({"id": item["id"], "frames": item["num_frames_total"],
                                   "signer_crop_ok": item["signer_crop_ok"], **info,
                                   "timing": {k: round(v, 3) for k, v in item["timing"].items()},
                                   "dino": round(t_dino, 3)}) + "\n")
        per_clip.flush()
        stats["clips"] += 1
        stats["frames"] += item["num_frames_total"]
        stats["kept_frames"] += len(item["frame_index"])
        stats["found"] += item["found"].sum(0)
        if len(todo) < 1000 or stats["clips"] % 25 == 0 or stats["clips"] == len(todo):
            el = time.time() - t_start
            rate = stats["clips"] / el
            print(f"{stats['clips']}/{len(todo)} clips, {stats['frames'] / el:.0f} frames/s, "
                  f"{rate * 3600:.0f} clips/hour, ETA {(len(todo) - stats['clips']) / rate / 3600:.1f} h", flush=True)

    el = time.time() - t_start
    n = max(1, stats["clips"])
    rate = stats["clips"] / el if el > 0 else 0.0
    summary = {
        "stopped": stopped, "clips_to_process": len(todo),
        "clips": stats["clips"], "errors": stats["errors"], "frames": stats["frames"],
        "kept_frames": stats["kept_frames"], "wall_hours": el / 3600,
        "clips_per_hour": rate * 3600, "frames_per_second": stats["frames"] / max(el, 1e-9),
        "num_workers": args.num_workers, "threads_per_worker": args.threads_per_worker,
        "yolo_device": args.yolo_device, "yolo_batch": args.yolo_batch, "signer_motion": args.signer_motion,
        "mean_frames_per_clip": stats["frames"] / n,
        "seconds_per_clip_by_part": {k: v / n for k, v in sorted(stats["cpu"].items())},
        "share_of_clips_with_motion_step": stats["motion_ran"] / n,
        "signer_crop_failed": stats["signer_crop_failed"],
        "clips_with_given_signer_box": stats["given_box"],
        "gpu_seconds_per_clip_dino": stats["dino"] / n,
        "detected_share": {s: float(stats["found"][i] / max(1, stats["kept_frames"])) for i, s in enumerate(STREAMS)},
        "available_clips": total_available,
        "estimated_hours_for_all_available": (total_available / rate / 3600) if rate else None,
    }
    with open(os.path.join(args.out, f"summary_{log}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if stopped:
        sys.exit(f"run stopped: {stopped}")


if __name__ == "__main__":
    main()
