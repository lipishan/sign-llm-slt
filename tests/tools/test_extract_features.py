"""Tests for tools/extract_features.py that need no MediaPipe, YOLO or DINO weights.

Fake crop functions return the frame itself, and frame t is filled with the value t,
so each crop shows which frame it was cut from.
"""
import argparse
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import extract_features as ef  # noqa: E402


def fake_mods():
    face = types.SimpleNamespace(
        resize_frame=lambda img, size: img,
        cues_on_grey_background=lambda img, lms: img.copy(),
        select_face=lambda pose, faces: faces[0])
    hands = types.SimpleNamespace(
        select_hands=lambda pose, hl, shape: (None, None) if hl is None else (hl[0], hl[1]),
        get_bounding_box=lambda lms, shape, scale_factor: (0, 0, 224, 224),
        adjust_bounding_box=lambda box, shape: box,
        crop_frame=lambda img, box: img,
        resize_frame=lambda img, size: img)
    part = lambda mod, img, lms, keep: img.copy()  # noqa: E731
    return face, hands, part


FACE = [[0.4 + 0.0001 * i, 0.3, 0.0] for i in range(478)]
HAND = [[0.2, 0.6, 0.0]] * 21


def lm(face=True, left=True, right=True, pose=True):
    if not pose:
        return {"pose_landmarks": None, "face_landmarks": None, "hand_landmarks": None}
    return {"pose_landmarks": [[[0.5, 0.3, 0]] * 33],
            "face_landmarks": [FACE] if face else None,
            "hand_landmarks": [HAND if left else None, HAND if right else None] if (left or right) else None}


def test_crop_fallbacks_follow_shubert():
    face, hands, part = fake_mods()
    frames = np.stack([np.full((224, 224, 3), t, np.uint8) for t in range(5)])
    landmarks = [None,                            # t0: nothing yet -> black, not found
                 lm(),                            # t1: everything detected
                 lm(face=False, right=False),     # t2: only the left hand
                 None,                            # t3: MediaPipe failed -> t2's landmarks on frame 3
                 lm(pose=False)]                  # t4: no body -> last good crops
    crops, found, brow, boxes, keep = ef.crops_for_clip(frames, landmarks, face, hands, part, stride=1)
    val = {s: [int(crops[s][t, 0, 0, 0]) for t in range(5)] for s in ef.STREAMS}
    assert val["face"] == [0, 1, 1, 1, 1] and val["mouth"] == val["face"] == val["upper_face"]
    assert val["left_hand"] == [0, 1, 2, 3, 3]
    assert val["right_hand"] == [0, 1, 1, 1, 1]
    fi, li, ri = ef.STREAMS.index("face"), ef.STREAMS.index("left_hand"), ef.STREAMS.index("right_hand")
    assert found[:, fi].tolist() == [False, True, False, False, False]
    assert found[:, li].tolist() == [False, True, True, False, False]   # t3 reused landmarks: not a detection
    assert found[:, ri].tolist() == [False, True, False, False, False]
    assert np.isfinite(brow[1]).all() and np.isnan(brow[[0, 2, 3, 4]]).all()
    assert np.isfinite(boxes["left_hand"][[1, 2]]).all() and np.isnan(boxes["left_hand"][[0, 3, 4]]).all()


def test_frame_stride_matches_full_run():
    face, hands, part = fake_mods()
    frames = np.stack([np.full((224, 224, 3), t, np.uint8) for t in range(5)])
    landmarks = [None, lm(), lm(face=False, right=False), None, lm(pose=False)]
    full = ef.crops_for_clip(frames, landmarks, face, hands, part, stride=1)
    half = ef.crops_for_clip(frames, landmarks, face, hands, part, stride=2)
    assert half[4].tolist() == [0, 2, 4]
    for s in ef.STREAMS:
        assert np.array_equal(half[0][s], full[0][s][[0, 2, 4]])
    assert np.array_equal(half[1], full[1][[0, 2, 4]])


def test_num_clips_all_sample_and_shards():
    assert ef.parse_num_clips("all") is None and ef.parse_num_clips("100") == 100
    with pytest.raises(argparse.ArgumentTypeError):
        ef.parse_num_clips("0")
    index = {f"c{i:03d}": f"/v/c{i:03d}.mp4" for i in range(50)}
    assert len(ef.select_clips(index, num_clips=None)) == 50
    a = ef.select_clips(index, num_clips=10, seed=1)
    assert len(a) == 10 and a == ef.select_clips(index, num_clips=10, seed=1)
    shards = [ef.select_clips(index, num_clips=None, shard=k, num_shards=3) for k in range(3)]
    assert sorted(c for s in shards for c in s) == sorted(index.items())
    only = ef.select_clips(index, ids=["c001", "c002", "missing"], num_clips=None)
    assert [c[0] for c in only] == ["c001", "c002"]


def test_index_videos_recursive(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x1.mp4").write_bytes(b"")
    (tmp_path / "y2.mp4").write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")
    assert set(ef.index_videos(str(tmp_path))) == {"x1", "y2"}


def test_saved_file_layout(tmp_path):
    T = 3
    item = {"id": "clip", "found": np.ones((T, 5), bool), "brow_eye": np.zeros((T, 18, 3), np.float32),
            "boxes": {k: np.zeros((T, 4), np.float32) for k in ("face", "left_hand", "right_hand")},
            "frame_index": np.arange(T), "fps": 30.0, "num_frames_total": T, "signer_crop_ok": True,
            "body": np.zeros((T, 14), np.float32)}
    feats = {s: np.zeros((T, 384), np.float16) for s in ef.STREAMS}
    ef.save_clip(str(tmp_path), item, feats)
    z = np.load(tmp_path / "clip.npz")
    assert {s: z[s].shape for s in ef.STREAMS} == {s: (T, 384) for s in ef.STREAMS}
    assert z["brow_eye_landmarks"].shape == (T, 18, 3) and z["found"].shape == (T, 5)
    assert z["body_posture"].shape == (T, 14)


def test_dino_embed_preprocessing_matches_shubert():
    """ToTensor + Normalize on uint8 RGB, then the model; output float16 (N, 384)."""
    import torch
    seen = {}

    class Fake(torch.nn.Module):
        def forward(self, x):
            seen["x"] = x
            return x.mean(dim=(2, 3)).repeat(1, 128)
    imgs = np.random.default_rng(0).integers(0, 256, (5, 224, 224, 3), dtype=np.uint8)
    out = ef.dino_embed(Fake(), imgs, torch.device("cpu"), torch.float32, batch_size=2)
    from torchvision import transforms
    ref = torch.stack([transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(
        transforms.ToTensor()(im)) for im in imgs[4:]])
    assert out.shape == (5, 384) and out.dtype == np.float16
    assert torch.allclose(seen["x"], ref, atol=1e-6)


def test_main_end_to_end_with_fakes(tmp_path, monkeypatch):
    import json
    import torch
    vids = tmp_path / "videos"
    vids.mkdir()
    for i in range(6):
        (vids / f"clip{i}.mp4").write_bytes(b"")
    face, hands, part = fake_mods()

    class FakeCropper:
        def __init__(self, args):
            pass

        def __call__(self, clip_id, path):
            if clip_id == "clip5":
                raise RuntimeError("broken video")
            frames = np.stack([np.full((224, 224, 3), t, np.uint8) for t in range(4)])
            out = ef.crops_for_clip(frames, [lm()] * 4, face, hands, part, stride=2)
            crops, found, brow, boxes, keep = out
            return {"id": clip_id, "crops": crops, "found": found, "brow_eye": brow, "boxes": boxes,
                    "body": np.zeros((len(keep), 14), np.float32),
                    "frame_index": keep, "fps": 30.0, "num_frames_total": 4, "signer_crop_ok": True,
                    "timing": {"signer_crop": 0.0, "mediapipe": 0.0, "crops": 0.0}}

    class FakeDino(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=(2, 3)).repeat(1, 128)

    monkeypatch.setattr(ef, "ClipCropper", FakeCropper)
    monkeypatch.setattr(ef, "load_dino", lambda path, device: FakeDino())
    common = ["--shubert-repo", "x", "--video-dir", str(vids), "--face-model", "f", "--hand-model", "h",
              "--no-signer-crop", "--dino-face", "df", "--dino-hand", "dh", "--num-workers", "0",
              "--dtype", "float32", "--whole-clip-crops", "--out", str(tmp_path / "feats")]
    ef.main(common + ["--num-clips", "all"])
    done = sorted(os.listdir(tmp_path / "feats"))
    assert [d for d in done if d.endswith(".npz")] == [f"clip{i}.npz" for i in range(5)]
    assert "clip5" in (tmp_path / "feats" / "errors_shard0.txt").read_text()
    summary = json.loads((tmp_path / "feats" / "summary_shard0.json").read_text())
    assert summary["clips"] == 5 and summary["errors"] == 1 and summary["kept_frames"] == 10
    z = np.load(tmp_path / "feats" / "clip0.npz")
    assert z["left_hand"].shape == (2, 384) and z["frame_index"].tolist() == [0, 2]
    ef.main(common + ["--num-clips", "all"])          # rerun: finished clips are skipped


def test_iter_clips_returns_in_finish_order_and_survives_errors():
    import _fake_pool_workers as fw
    todo = [("slow", ""), ("bad", "")] + [(f"c{i}", "") for i in range(10)]
    delay = {"slow": 3.0}
    out = list(ef.iter_clips(todo, num_workers=3, init_args={"delay": delay},
                             init=fw.init, run=fw.run, max_waiting=4))
    ids = [o["id"] for o in out]
    assert sorted(ids) == sorted(c[0] for c in todo)            # every clip comes back once
    assert ids.index("slow") > ids.index("c5")                  # the slow clip did not hold the rest back
    assert [o for o in out if o["id"] == "bad"][0]["error"]     # a crash is reported, not fatal


def test_iter_clips_in_process():
    import _fake_pool_workers as fw
    out = list(ef.iter_clips([("a", ""), ("b", "")], 0, {"delay": {}}, init=fw.init, run=fw.run))
    assert [o["id"] for o in out] == ["a", "b"]


def test_iter_clips_keeps_late_results(capsys):
    import _fake_pool_workers as fw
    todo = [("slow", "")] + [(f"c{i}", "") for i in range(6)]
    out = list(ef.iter_clips(todo, num_workers=2, init_args={"delay": {"slow": 3.0}}, init=fw.init, run=fw.run,
                             report_slow_seconds=1, poll_seconds=0.3, report_every_seconds=0.3))
    assert sorted(o["id"] for o in out) == sorted(c[0] for c in todo)
    assert all("error" not in o for o in out)                    # the slow clip's result is kept, not dropped
    assert "[slow]" in capsys.readouterr().out                   # but it was reported while waiting


def test_save_is_atomic(tmp_path):
    T = 2
    item = {"id": "clip", "found": np.ones((T, 5), bool), "brow_eye": np.zeros((T, 18, 3), np.float32),
            "boxes": {k: np.zeros((T, 4), np.float32) for k in ("face", "left_hand", "right_hand")},
            "frame_index": np.arange(T), "fps": 30.0, "num_frames_total": T, "signer_crop_ok": True,
            "body": np.zeros((T, 14), np.float32)}
    ef.save_clip(str(tmp_path), item, {s: np.zeros((T, 384), np.float16) for s in ef.STREAMS})
    assert sorted(os.listdir(tmp_path)) == ["clip.npz"]


def test_video_frame_count(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = str(tmp_path / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MP4V"), 25, (64, 48))
    for _ in range(17):
        out.write(np.zeros((48, 64, 3), np.uint8))
    out.release()
    assert ef.video_frame_count(path) == 17


def test_too_long_clip_is_skipped_before_loading(tmp_path, monkeypatch):
    args = argparse.Namespace(max_frames_per_clip=100, no_signer_crop=True)
    cropper = ef.ClipCropper.__new__(ef.ClipCropper)        # skip __init__ (needs MediaPipe)
    cropper.args = args
    monkeypatch.setattr(ef, "video_frame_count", lambda p: 5000)
    with pytest.raises(RuntimeError, match="skipped: 5000 frames"):
        cropper("clip", "unused.mp4")


def _pose(seed):
    rng = np.random.default_rng(seed)
    return [[float(x), float(y), 0.0] for x, y in rng.uniform(0.2, 0.8, (33, 2))]


def test_body_posture_fallbacks():
    norm = lambda pts: [p[:2] for p in pts]  # noqa: E731
    lms = [None, {"pose_landmarks": [_pose(1)]}, {"pose_landmarks": None}, None, {"pose_landmarks": [_pose(2)]}]
    b = ef.body_posture(lms, norm)
    assert b.shape == (5, 14) and (b[0] == -9999).all()
    expect1 = np.array([_pose(1)[j][:2] for j in ef.POSE_IDX]).flatten()
    assert np.allclose(b[1], expect1) and np.allclose(b[2], expect1) and np.allclose(b[3], expect1)
    assert np.allclose(b[4], np.array([_pose(2)[j][:2] for j in ef.POSE_IDX]).flatten())


@pytest.mark.skipif(not os.environ.get("SHUBERT_REPO"), reason="set SHUBERT_REPO to a SHuBERT clone")
def test_body_posture_matches_shubert(tmp_path):
    import json
    from check_crops import _load
    bf = _load("bf", os.path.join(os.environ["SHUBERT_REPO"], "features", "body_features.py"))
    lms = [{"pose_landmarks": [_pose(1)]}, {"pose_landmarks": None}, None, {"pose_landmarks": [_pose(3)]}]
    (tmp_path / "clip.json").write_text(json.dumps({str(i): lm for i, lm in enumerate(lms)}))
    bf.keypoints_to_numpy(str(tmp_path / "clip.json"), str(tmp_path / "out"))
    theirs = np.load(tmp_path / "out" / "clip.npy")
    ours = ef.body_posture(lms, bf.normalize_pose_keypoints)
    assert theirs.shape == ours.shape == (4, 14)
    assert np.allclose(theirs, ours, atol=1e-6)


def test_given_signer_box_is_used_when_listed(monkeypatch):
    import signer_crop
    cropper = ef.ClipCropper.__new__(ef.ClipCropper)
    cropper.args = argparse.Namespace(max_frames_per_clip=0, no_signer_crop=False, signer_motion="diff", yolo_batch=1)
    cropper.boxes = {"listed": [0.1, 0.1, 0.9, 0.9]}
    cropper.tmp, cropper.yolo, cropper.bbox = "/tmp", None, None
    monkeypatch.setattr(ef, "video_frame_count", lambda p: 10)

    def given(*a):
        raise RuntimeError("given box used")

    def yolo(*a):
        raise RuntimeError("yolo used")
    monkeypatch.setattr(signer_crop, "box_crop", given)
    monkeypatch.setattr(signer_crop, "signer_crop", yolo)
    with pytest.raises(RuntimeError, match="given box used"):
        cropper("listed", "x.mp4")
    with pytest.raises(RuntimeError, match="yolo used"):
        cropper("not_listed", "x.mp4")


# ------------------------------------------------------------------ reading clips in parts (same results)
def _random_landmarks(rng, n):
    choices = [None, lm(), lm(face=False), lm(left=False), lm(right=False), lm(left=False, right=False),
               lm(pose=False), lm(face=False, left=False, right=False)]
    return [choices[i] for i in rng.integers(0, len(choices), n)]


def _value_mods():
    """Fake crop functions whose output depends on the frame and on the landmarks."""
    face, hands, _ = fake_mods()
    face.cues_on_grey_background = lambda img, lms: img + np.uint8(1)
    part = lambda mod, img, lms, keep: img + np.uint8(2 if keep == "eyes" else 3)  # noqa: E731
    hands.crop_frame = lambda img, box: img + np.uint8(4)
    return face, hands, part


def _norm(pts):
    return [p[:2] for p in pts]


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_crop_stream_matches_crops_for_clip(seed, stride):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    face, hands, part = _value_mods()
    frames = np.stack([np.full((224, 224, 3), (7 * t) % 200, np.uint8) for t in range(n)])
    landmarks = _random_landmarks(rng, n)
    for t in range(n):                                  # give some frames a pose of their own for body_posture
        if landmarks[t] is not None and landmarks[t]["pose_landmarks"] is not None:
            landmarks[t] = dict(landmarks[t], pose_landmarks=[_pose(seed * 100 + t)])
    crops, found, brow, boxes, keep = ef.crops_for_clip(frames, landmarks, face, hands, part, stride=stride)
    body = ef.body_posture(landmarks, _norm)[keep]

    got = {s: [] for s in ef.STREAMS}
    st = ef.CropStream(n, face, hands, part, _norm, stride, sink=lambda j, c: [got[s].append(c[s]) for s in ef.STREAMS])
    for t in range(n):
        st.push(t, frames[t], landmarks[t])
    assert st.keep == keep.tolist()
    for s in ef.STREAMS:
        assert np.array_equal(np.stack(got[s]), crops[s])
    assert np.array_equal(st.found, found)
    assert np.array_equal(st.brow_eye, brow, equal_nan=True)
    for k in boxes:
        assert np.array_equal(st.boxes[k], boxes[k], equal_nan=True)
    assert np.array_equal(st.body, body)


class _FakeDino:
    def __init__(self):
        import torch
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(3, 384)

    def __call__(self, x):
        return self.lin(x.mean(dim=(2, 3)))


def _send_and_collect(T, crops, model, bs):
    import queue
    import torch
    q = queue.Queue()
    sender = ef.GroupSender(q, "clip", bs)
    for j in range(T):
        sender(j, {s: crops[s][j] for s in ef.STREAMS})
    n = sender.finish()
    col = ef.GroupCollector({"face": model, "hand": model}, torch.device("cpu"), torch.float16, bs)
    while not q.empty():
        col.add(q.get())
    return col.take("clip", n)[0], n


@pytest.mark.parametrize("T", [1, 4, 11, 12])
def test_groups_match_dino_embed_over_whole_clip(T):
    import torch
    rng = np.random.default_rng(T)
    crops = {s: rng.integers(0, 255, (T, 224, 224, 3), dtype=np.uint8) for s in ef.STREAMS}
    model = _FakeDino()
    whole = {s: ef.dino_embed(model, crops[s], torch.device("cpu"), torch.float16, 4) for s in ef.STREAMS}
    got, n = _send_and_collect(T, crops, model, 4)
    assert n == -(-T // 4)
    for s in ef.STREAMS:
        assert got[s].dtype == np.float16 and np.array_equal(got[s], whole[s])


def test_group_collector_rejects_missing_groups():
    import torch
    col = ef.GroupCollector({"face": _FakeDino(), "hand": _FakeDino()}, torch.device("cpu"), torch.float16, 4)
    col.add(("c", 1, {s: np.zeros((4, 224, 224, 3), np.uint8) for s in ef.STREAMS}))
    with pytest.raises(RuntimeError, match="expected 0..1"):
        col.take("c", 2)


def test_clip_cropper_streaming_matches_whole_clip(monkeypatch):
    """ClipCropper read in parts with DINO on the fly == whole clip in memory, then DINO."""
    import torch
    n = 23
    frames = np.stack([np.full((224, 224, 3), (5 * t) % 250, np.uint8) for t in range(n)])
    rng = np.random.default_rng(1)
    landmarks = _random_landmarks(rng, n)

    class FakeVR:
        def __init__(self, path):
            pass

        def __len__(self):
            return n

        def get_avg_fps(self):
            return 30.0

        def get_batch(self, idx):
            return types.SimpleNamespace(asnumpy=lambda: frames[idx])

    monkeypatch.setitem(sys.modules, "decord", types.SimpleNamespace(VideoReader=FakeVR))
    face, hands, part = _value_mods()

    def make():
        c = ef.ClipCropper.__new__(ef.ClipCropper)
        c.args = argparse.Namespace(max_frames_per_clip=0, no_signer_crop=True, frame_stride=1)
        c.face, c.hands, c.face_part_crop = face, hands, part
        lookup = {int(f[0, 0, 0]): landmarks[t] for t, f in enumerate(frames)}
        c.kpe = types.SimpleNamespace(detect_holistic=lambda fr: (None, lookup[int(fr[0, 0, 0])]))
        c.body = types.SimpleNamespace(normalize_pose_keypoints=_norm)
        return c

    model = _FakeDino()
    old = make()("clip", "x.mp4")
    old_feats = {s: ef.dino_embed(model, old["crops"][s], torch.device("cpu"), torch.float16, 4) for s in ef.STREAMS}
    import queue
    q = queue.Queue()
    new = make()("clip", "x.mp4", features=ef.GroupSender(q, "clip", 4), chunk=5)
    col = ef.GroupCollector({"face": model, "hand": model}, torch.device("cpu"), torch.float16, 4)
    while not q.empty():
        col.add(q.get())
    new_feats, _ = col.take("clip", new["n_groups"])
    for s in ef.STREAMS:
        assert np.array_equal(new_feats[s], old_feats[s])
    for k in ("found", "body", "frame_index"):
        assert np.array_equal(new[k], old[k])
    assert np.array_equal(new["brow_eye"], old["brow_eye"], equal_nan=True)
    for k in old["boxes"]:
        assert np.array_equal(new["boxes"][k], old["boxes"][k], equal_nan=True)
    assert new["fps"] == old["fps"] and new["num_frames_total"] == old["num_frames_total"] == n


def test_main_end_to_end_in_parts(tmp_path, monkeypatch):
    """Default mode (crops sent in groups, DINO in the main process) saves the same features as the
    first run's mode."""
    import torch
    vids = tmp_path / "videos"
    vids.mkdir()
    for i in range(3):
        (vids / f"clip{i}.mp4").write_bytes(b"")
    face, hands, part = _value_mods()
    frames = np.stack([np.full((224, 224, 3), (9 * t) % 250, np.uint8) for t in range(9)])
    landmarks = _random_landmarks(np.random.default_rng(3), 9)

    class FakeCropper:
        def __init__(self, args):
            pass

        def __call__(self, clip_id, path, features=None):
            if features is None:
                crops, found, brow, boxes, keep = ef.crops_for_clip(frames, landmarks, face, hands, part)
                out = {"crops": crops}
            else:
                st = ef.CropStream(len(frames), face, hands, part, _norm, 1, sink=features)
                for t in range(len(frames)):
                    st.push(t, frames[t], landmarks[t])
                found, brow, boxes, keep = st.found, st.brow_eye, st.boxes, np.array(st.keep)
                out = {"n_groups": features.finish()}
            return {"id": clip_id, **out, "found": found, "brow_eye": brow, "boxes": boxes,
                    "body": np.zeros((len(keep), 14), np.float32), "frame_index": keep, "fps": 30.0,
                    "num_frames_total": len(frames), "signer_crop_ok": True, "timing": {}}

    model = _FakeDino()
    monkeypatch.setattr(ef, "ClipCropper", FakeCropper)
    monkeypatch.setattr(ef, "load_dino", lambda path, device: model)
    common = ["--shubert-repo", "x", "--video-dir", str(vids), "--face-model", "f", "--hand-model", "h",
              "--no-signer-crop", "--dino-face", "df", "--dino-hand", "dh", "--num-workers", "0",
              "--dino-batch-size", "4", "--num-clips", "all"]
    ef.main(common + ["--out", str(tmp_path / "new")])
    ef.main(common + ["--whole-clip-crops", "--out", str(tmp_path / "old")])
    for i in range(3):
        a, b = np.load(tmp_path / "new" / f"clip{i}.npz"), np.load(tmp_path / "old" / f"clip{i}.npz")
        for s in ef.STREAMS:
            assert a[s].shape == (9, 384) and np.array_equal(a[s], b[s])


# ------------------------------------------------------------------ pool with real worker processes
def _with_alarm(seconds, fn):
    import signal

    def boom(*a):
        raise TimeoutError("iter_clips did not stop by itself")
    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(seconds)
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def test_iter_clips_crop_groups_with_real_workers():
    import _fake_pool_workers as fw
    todo = [(f"c{i}", "") for i in range(8)]
    got = {}

    def on_side(msg):
        got.setdefault(msg[0], []).append(msg[1])
    out = _with_alarm(120, lambda: list(ef.iter_clips(
        todo, num_workers=3, init_args={"delay": {}}, init=fw.init, run=fw.run, on_side=on_side,
        ready=lambda it: len(got.get(it["id"], [])) >= it.get("n_groups", 0), side_size=2)))
    assert sorted(o["id"] for o in out) == sorted(c[0] for c in todo)
    for o in out:                                   # a clip is only yielded once all its groups arrived
        assert sorted(got[o["id"]]) == [0, 1, 2]


def test_iter_clips_stops_when_workers_keep_dying(capsys):
    import _fake_pool_workers as fw
    with pytest.raises(ef.RunStopped, match="workers died"):
        _with_alarm(120, lambda: list(ef.iter_clips(
            [(f"c{i}", "") for i in range(4)], num_workers=2, init_args={"delay": {}, "die_at_start": True},
            init=fw.init, run=fw.run, poll_seconds=0.2)))
    assert "[worker died]" in capsys.readouterr().out


def test_iter_clips_stops_when_a_dead_workers_clip_never_returns(capsys):
    import _fake_pool_workers as fw
    with pytest.raises(ef.RunStopped, match="crash"):
        _with_alarm(120, lambda: list(ef.iter_clips(
            [("crash", "")] + [(f"c{i}", "") for i in range(4)], num_workers=2, init_args={"delay": {}},
            init=fw.init, run=fw.run, poll_seconds=0.2, stall_seconds=3, max_restarts=5)))
    assert "[worker died]" in capsys.readouterr().out


def test_iter_clips_stops_when_nothing_happens():
    import _fake_pool_workers as fw
    with pytest.raises(ef.RunStopped, match="no clip finished"):
        _with_alarm(120, lambda: list(ef.iter_clips(
            [("slow", "")], num_workers=1, init_args={"delay": {"slow": 30}}, init=fw.init, run=fw.run,
            poll_seconds=0.2, stall_seconds=2)))
