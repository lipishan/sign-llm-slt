"""Pose loading and articulator streams for LLM-based SLT.

Reuses the pose-loading logic of `fairseq/data/sign_dataset.py` (CSI codebase)
without any fairseq dependency, and adds two options:

* `split_face`: split the 68-point face landmarks (iBUG-68 layout, RTMPose)
  into an upper-face stream (brows + eyes) and a mouth stream.
* `face_norm="similarity"`: similarity normalization of face landmarks
  (translation, scale and in-plane rotation removed using the eye corners),
  so rigid head motion stays in the body stream (SMPL-X neck/head joints).
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from scipy.signal import savgol_filter

# iBUG-68 landmark index groups (0-based).
IBUG68 = {
    "jaw": list(range(0, 17)),
    "brows": list(range(17, 27)),
    "nose": list(range(27, 36)),
    "eyes": list(range(36, 48)),
    "mouth": list(range(48, 68)),
}
UPPER_FACE_IDX = IBUG68["brows"] + IBUG68["eyes"]  # 22 points
MOUTH_IDX = IBUG68["mouth"]  # 20 points
LEFT_EYE_OUTER, RIGHT_EYE_OUTER = 36, 45
# COCO-WholeBody (133 keypoints, RTMPose wholebody): the 68 face points are 23-90, in iBUG-68 order.
WHOLEBODY_FACE = slice(23, 91)


@dataclass(frozen=True)
class StreamSpec:
    name: str
    dim: int


def stream_specs(split_face: bool) -> List[StreamSpec]:
    """Stream order and input dimensions (matches CSI: body 66, hands 45, face 136)."""
    specs = [StreamSpec("body", 66), StreamSpec("left", 45), StreamSpec("right", 45)]
    if split_face:
        specs += [StreamSpec("upper_face", 2 * len(UPPER_FACE_IDX)), StreamSpec("mouth", 2 * len(MOUTH_IDX))]
    else:
        specs += [StreamSpec("face", 136)]
    return specs


def smooth_sequence(x: np.ndarray, window: int = 9, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing over time, as in the CSI loader. Skipped for clips shorter than the window."""
    if x.shape[0] < window:
        return x
    return savgol_filter(x, window_length=window, polyorder=polyorder, axis=0)


def similarity_normalize(face: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-frame similarity normalization of (T, 68, 2) landmarks.

    Centres on the midpoint of the outer eye corners, scales by the inter-ocular
    distance and rotates so the eye line is horizontal.
    """
    left, right = face[:, LEFT_EYE_OUTER], face[:, RIGHT_EYE_OUTER]
    centre = (left + right) / 2.0
    vec = right - left
    scale = np.linalg.norm(vec, axis=-1, keepdims=True) + eps
    angle = np.arctan2(vec[:, 1], vec[:, 0])
    cos, sin = np.cos(-angle), np.sin(-angle)
    rot = np.stack([np.stack([cos, -sin], -1), np.stack([sin, cos], -1)], -2)  # (T, 2, 2)
    centred = (face - centre[:, None]) / scale[:, None]
    return np.einsum("tij,tnj->tni", rot, centred)


def _get(pose, *names):
    for n in names:
        if n in pose.files:
            return pose[n]
    raise KeyError(f"none of {names} in pose file; available keys: {pose.files}")


def _frames(x: np.ndarray, T: int) -> np.ndarray:
    """(T0, ...) -> (T, D): flatten per frame and keep the first T frames."""
    return x.reshape(x.shape[0], -1)[:T]


def load_face_pkl(path: str) -> np.ndarray:
    """Read 68 face landmarks (T, 68, 2) from an RTMPose wholebody .pkl file.

    The file holds {"keypoints": [T x (P, 133, 2)], "scores": [T x (P, 133)]}. The first
    person is used. Frames with no detection are filled from the nearest detected frame
    (zeros if the clip has no detection at all).
    """
    with open(path, "rb") as f:
        d = pickle.load(f)
    frames = []
    for kp in d["keypoints"]:
        kp = np.asarray(kp, dtype=np.float64).reshape(-1, 133, 2)
        frames.append(kp[0, WHOLEBODY_FACE] if kp.shape[0] else None)
    found = [t for t, x in enumerate(frames) if x is not None]
    if not found:
        return np.zeros((len(frames), 68, 2))
    for t in range(len(frames)):
        if frames[t] is None:
            frames[t] = frames[min(found, key=lambda u: abs(u - t))]
    return np.stack(frames)


def face_path(face_root: str, ident: str) -> str:
    return os.path.join(face_root, ident + ".pkl")


def load_pose(path: str, split_face: bool = False, face_norm: str = "none",
              smooth: bool = True, face_file: str | None = None) -> Dict[str, torch.Tensor]:
    """Load one clip's .npz pose file into {stream_name: FloatTensor (T, D)}.

    Key names cover both CSI formats (OpenASL with RTMPose face, YouTube-ASL OSX).
    If `face_file` is given (an RTMPose .pkl, as for YouTube-ASL), the face landmarks
    come from it instead of the "face_pose" key. If its frame count differs from the
    .npz, both are cut to the shorter one.
    """
    pose = np.load(path, allow_pickle=True)
    root = _get(pose, "root_pose", "global_orient")
    T = root.shape[0]
    face = load_face_pkl(face_file) if face_file else _get(pose, "face_pose").reshape(T, 68, 2)
    T = min(T, face.shape[0])
    root = _frames(root, T)
    body, left, right = (_frames(_get(pose, *names), T) for names in
                         (("body_pose",), ("left_hand_pose", "lhand_pose"), ("right_hand_pose", "rhand_pose")))
    face = face[:T]

    if face_norm == "similarity":
        face = similarity_normalize(face)
    elif face_norm != "none":
        raise ValueError(f"unknown face_norm={face_norm}")

    streams = {
        "body": np.concatenate([root, body], axis=-1),
        "left": left,
        "right": right,
    }
    if split_face:
        streams["upper_face"] = face[:, UPPER_FACE_IDX].reshape(T, -1)
        streams["mouth"] = face[:, MOUTH_IDX].reshape(T, -1)
    else:
        streams["face"] = face.reshape(T, -1)

    out = {}
    for name, x in streams.items():
        x = x.astype(np.float32)
        if smooth:
            x = smooth_sequence(x)
        out[name] = torch.from_numpy(np.ascontiguousarray(x)).float()
    return out


def pose_path(feat_root: str, ident: str) -> str:
    return os.path.join(feat_root, ident + ".npz")


# ---------------------------------------------------------------- frozen DINO feature streams
# Files written by tools/extract_features.py: <feat_root>/<id>.npz with left_hand, right_hand,
# upper_face, mouth (T, 384) from SHuBERT's frozen DINOv2 models, body_posture (T, 14),
# frame_index (T,) and num_frames_total.
DINO_DIM = 384
BODY_DIMS = {"smplx": 66, "body_posture": 14}
FEATURE_KEYS = {"left": "left_hand", "right": "right_hand", "upper_face": "upper_face", "mouth": "mouth"}


def feature_stream_specs(body_source: str = "body_posture") -> List[StreamSpec]:
    """body (SMPL-X 66 or SHuBERT body_posture 14) + four 384-d DINO streams."""
    if body_source not in BODY_DIMS:
        raise ValueError(f"body_source must be one of {list(BODY_DIMS)}")
    return [StreamSpec("body", BODY_DIMS[body_source])] + [StreamSpec(n, DINO_DIM) for n in FEATURE_KEYS]


def load_smplx_body(path: str, smooth: bool = True) -> np.ndarray:
    """(T, 66) root + body pose from an SMPL-X .npz (OSX / OpenASL key names), smoothed as in CSI."""
    pose = np.load(path, allow_pickle=True)
    root = _get(pose, "root_pose", "global_orient")
    T = root.shape[0]
    body = np.concatenate([_frames(root, T), _frames(_get(pose, "body_pose"), T)], axis=-1).astype(np.float32)
    return smooth_sequence(body) if smooth else body


def align_to_frames(x: np.ndarray, frame_index: np.ndarray, num_frames_total: int) -> np.ndarray:
    """Pick rows of x (one per frame of some extraction of the same clip) at the times of the
    feature frames. Equal frame counts -> the same frames; different counts (e.g. another
    frame rate) -> the row at the same relative time in the clip."""
    n = len(x)
    if n == num_frames_total:
        idx = np.asarray(frame_index)
    else:
        idx = np.rint(np.asarray(frame_index) * (n - 1) / max(1, num_frames_total - 1)).astype(int)
    return x[np.clip(idx, 0, n - 1)]


def feature_path(feat_root: str, ident: str) -> str:
    return os.path.join(feat_root, ident + ".npz")


def load_features(feat_file: str, body_source: str = "body_posture", smplx_file: str | None = None,
                  smooth_body: bool = True) -> Dict[str, torch.Tensor]:
    """One clip -> {body, left, right, upper_face, mouth: FloatTensor (T, D)}."""
    z = np.load(feat_file)
    out = {name: torch.from_numpy(z[key].astype(np.float32)) for name, key in FEATURE_KEYS.items()}
    if body_source == "body_posture":
        body = z["body_posture"].astype(np.float32)
        body[body <= -9000] = 0.0                       # SHuBERT's -9999 = no pose detected yet
    elif body_source == "smplx":
        if smplx_file is None:
            raise ValueError("body_source='smplx' needs smplx_file")
        body = align_to_frames(load_smplx_body(smplx_file, smooth_body), z["frame_index"], int(z["num_frames_total"]))
    else:
        raise ValueError(f"unknown body_source={body_source}")
    out["body"] = torch.from_numpy(np.ascontiguousarray(body, dtype=np.float32))
    return {k: out[k] for k in ["body", *FEATURE_KEYS]}


# ---------------------------------------------------------------- SHuBERT outputs (diagnostic baseline)
# Files written by tools/shubert_inference.py: <root>/<id>.npy, (layers, T, 768) float32/16, all layers.
# One input stream; the model takes a learned weighted sum over the layers, as SHuBERT does for translation
# ("a learned weighted sum of features from all SHuBERT layers", Gueuwou et al., Sec. 4.2).
SHUBERT_DIM = 768


def shubert_stream_specs() -> List[StreamSpec]:
    return [StreamSpec("shubert", SHUBERT_DIM)]


def shubert_path(root: str, ident: str) -> str:
    return os.path.join(root, ident + ".npy")


def npy_shape(path: str) -> tuple:
    """Shape of a .npy file from its header (no data loaded)."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, _ = read(f)
    return tuple(shape)


def load_shubert(path: str) -> Dict[str, torch.Tensor]:
    """One clip -> {"shubert": FloatTensor (T, layers * 768)}: frames first, layers flattened per frame,
    so the usual padding code applies; the model unflattens them."""
    x = np.load(path).astype(np.float32)               # (L, T, D)
    L, T, D = x.shape
    return {"shubert": torch.from_numpy(np.ascontiguousarray(x.transpose(1, 0, 2).reshape(T, L * D)))}


# ---------------------------------------------------------------- per-stream SHuBERT (option (a), 2026-12-09)
# Each stream goes through SHuBERT's pretrained transformer alone, with the other three SHuBERT slots
# hidden by SHuBERT's own placeholder vector (llm_slt/shubert_streams.py, their code). Stream name -> (SHuBERT slot,
# key in our .npz). "split": upper face and mouth crops each in the face slot (our 5 streams);
# "full": SHuBERT's full-face features (4 streams). Inputs are passed exactly as SHuBERT's inference
# gets them (body_posture unchanged, including its -9999 values).
SHUBERT_STREAM_SLOTS = {
    "split": {"body": ("body_posture", "body_posture"), "left": ("left_hand", "left_hand"),
              "right": ("right_hand", "right_hand"), "upper_face": ("face", "upper_face"),
              "mouth": ("face", "mouth")},
    "full": {"body": ("body_posture", "body_posture"), "left": ("left_hand", "left_hand"),
             "right": ("right_hand", "right_hand"), "face": ("face", "face")},
}


# "joint" (control A, 2027-01-01): SHuBERT's normal use, all four slots in ONE pass (full face); one LLM stream
# "video". The four inputs are placed side by side per frame (face, left_hand, right_hand, body_posture).
SHUBERT_JOINT_ORDER = (("face", "face", 384), ("left_hand", "left_hand", 384), ("right_hand", "right_hand", 384),
                       ("body_posture", "body_posture", 14))          # (SHuBERT slot, npz key, width)


def shubert_per_stream_specs(face_mode: str = "split") -> List[StreamSpec]:
    if face_mode == "joint":
        return [StreamSpec("video", SHUBERT_DIM)]
    return [StreamSpec(name, SHUBERT_DIM) for name in SHUBERT_STREAM_SLOTS[face_mode]]


def load_shubert_stream_inputs(feat_file: str, face_mode: str = "split") -> Dict[str, torch.Tensor]:
    """One clip -> {stream: FloatTensor (T, input dim of its SHuBERT slot)}, values unchanged."""
    z = np.load(feat_file)
    if face_mode == "joint":
        parts = [np.asarray(z[key], dtype=np.float32) for _, key, _ in SHUBERT_JOINT_ORDER]
        return {"video": torch.from_numpy(np.ascontiguousarray(np.concatenate(parts, axis=1)))}
    return {name: torch.from_numpy(np.ascontiguousarray(z[key], dtype=np.float32))
            for name, (_, key) in SHUBERT_STREAM_SLOTS[face_mode].items()}
