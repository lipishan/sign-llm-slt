"""tools/probe_hand_face_leakage.py on synthetic clips with known leakage."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
pytest.importorskip("sklearn")
import probe_hand_face_leakage as pr  # noqa: E402


def landmarks(h):
    """Brow height h (in eye widths) -> (T, 18, 3) landmarks in the extractor's order."""
    T = len(h)
    lm = np.zeros((T, 18, 3))
    for side, x0 in ((0, 0.40), (1, 0.56)):
        s = pr.SIDES[side]
        lm[:, s["corners"][0], :2] = [x0, 0.40]
        lm[:, s["corners"][1], :2] = [x0 + 0.08, 0.40]
        lm[:, s["upper_lid"], 1] = 0.38
        lm[:, s["brow"], 1] = (0.38 - h * 0.08)[:, None]
    return lm


def write_clips(folder, n_videos=40, clips_per_video=3, T=120, seed=0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=384)
    for v in range(n_videos):
        vid = f"vid{v:08d}"                                 # 11 characters, like a YouTube id
        for c in range(clips_per_video):
            h = 0.4 + 0.1 * np.sin(np.linspace(0, 6, T) + rng.uniform(0, 6)) + 0.02 * rng.normal(size=T)
            zh = (h - h.mean()) / h.std()
            overlap = rng.random(T) < 0.5
            face_box = np.tile([0.35, 0.25, 0.65, 0.55], (T, 1))
            far, near = [0.0, 0.7, 0.2, 0.95], [0.4, 0.3, 0.6, 0.5]
            hand_box = np.where(overlap[:, None], near, far)
            leak = np.where(overlap, zh, 0.0)[:, None] * direction[None] * 0.5
            np.savez(os.path.join(folder, f"{vid}-00:00:{c:02d}.000-00:00:{c + 1:02d}.000.npz"),
                     brow_eye_landmarks=landmarks(h).astype(np.float16),
                     found=np.ones((T, 5), bool),
                     face_box=face_box.astype(np.float16),
                     left_hand_box=hand_box.astype(np.float16), right_hand_box=hand_box.astype(np.float16),
                     left_hand=(rng.normal(size=(T, 384)) + leak).astype(np.float16),
                     right_hand=rng.normal(size=(T, 384)).astype(np.float16),       # no leak at all
                     upper_face=(rng.normal(size=(T, 384)) * 0.3 + zh[:, None] * direction).astype(np.float16))


def test_brow_height_recovers_known_values():
    h = np.array([0.3, 0.5])
    assert np.allclose(pr.brow_height(landmarks(h)), h, atol=1e-6)
    lm = landmarks(h)
    lm[1] = np.nan
    out = pr.brow_height(lm)
    assert np.isclose(out[0], 0.3) and np.isnan(out[1])


def test_boxes_overlap():
    a = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [np.nan] * 4])
    b = np.array([[0.5, 0.5, 2, 2], [2, 2, 3, 3], [0, 0, 1, 1]])
    assert pr.boxes_overlap(a, b).tolist() == [True, False, False]


def test_probe_finds_leak_only_where_it_is(tmp_path):
    write_clips(str(tmp_path))
    out = str(tmp_path / "res.json")
    pr.main(["--features", str(tmp_path), "--num-clips", "1000", "--frame-step", "1", "--out", out])
    import json
    r = json.load(open(out))["results"]
    assert r["upper_face (ceiling)"]["r2"] > 0.8
    assert r["left_hand | overlap"]["r2"] > 0.5                     # leak detected
    assert r["left_hand | no_overlap"]["r2"] < 0.05                 # no leak there
    assert r["left_hand | overlap | shuffled labels"]["r2"] < 0.05
    assert r["right_hand | overlap"]["r2"] < 0.05                   # this hand never leaks
    assert 0.4 < r["left_hand | share of frames overlapping face"] < 0.6


def test_hand_crop_box_matches_shubert_square():
    # 200 x 100 frame; hand landmarks span 20 x 10 px around (100, 50)
    tight = np.array([[0.45, 0.45, 0.55, 0.55]])
    box = pr.hand_crop_boxes(tight, (200, 100))[0]
    px = box * np.array([200, 100, 200, 100])
    assert np.allclose(px, [85, 35, 115, 65])               # square 30 px = 1.5 x 20, centred
    edge = pr.hand_crop_boxes(np.array([[0.95, 0.9, 1.0, 1.0]]), (200, 100))[0] * np.array([200, 100, 200, 100])
    assert np.isclose(edge[2], 200) and np.isclose(edge[3], 100)   # shifted inside, like adjust_bounding_box


def test_crop_frame_size():
    assert pr.crop_frame_size({"width": 1280, "height": 720, "box": None}) == (1280, 720)
    assert pr.crop_frame_size({"width": 1280, "height": 720, "box": [-10.5, 3.2, 401.7, 900.0]}) == (400, 716)
    assert pr.crop_frame_size({"width": 0, "height": 0, "box": None}) is None


def test_probe_uses_clip_stats(tmp_path):
    import json
    write_clips(str(tmp_path), n_videos=20, clips_per_video=2)
    ids = [f[:-4] for f in os.listdir(tmp_path) if f.endswith(".npz")]
    with open(tmp_path / "clip_stats_shard0.jsonl", "w") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "width": 640, "height": 480, "box": None}) + "\n")
    assert len(pr.load_clip_sizes(str(tmp_path))) == len(ids)
