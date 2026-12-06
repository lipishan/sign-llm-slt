import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import add_body_posture as abp  # noqa: E402
import extract_features as ef  # noqa: E402


def _pose(v):
    return [types.SimpleNamespace(x=v + i, y=v - i, z=0.0, visibility=1.0) for i in range(33)]


def _write(path, T, total=None):
    np.savez(path, face=np.ones((T, 384), np.float16), frame_index=np.arange(T), num_frames_total=total or T,
             fps=30.0, found=np.ones((T, 5), bool))


def test_adds_body_posture_and_checks_alignment(tmp_path, monkeypatch, capsys):
    feat, vids = tmp_path / "feat", tmp_path / "vids"
    feat.mkdir(); vids.mkdir()
    T = 7
    for cid, total in [("ok", None), ("bad", T + 2)]:
        (vids / f"{cid}.mp4").write_bytes(b"")
        _write(str(feat / f"{cid}.npz"), T, total)
    np.savez(feat / "done.npz", body_posture=np.zeros((T, 14), np.float32), frame_index=np.arange(T))
    (vids / "done.mp4").write_bytes(b"")
    frames = np.stack([np.full((20, 20, 3), t, np.uint8) for t in range(T)])

    class FakeVR:
        def __init__(self, p): pass
        def __len__(self): return T
        def get_batch(self, idx): return types.SimpleNamespace(asnumpy=lambda: frames[idx])
    monkeypatch.setitem(sys.modules, "decord", types.SimpleNamespace(VideoReader=FakeVR))

    def detect(fr):
        t = int(fr[0, 0, 0])
        return None, (None if t == 0 else {"pose_landmarks": [_pose(float(t))], "face_landmarks": None})

    class FakeCropper:
        def __init__(self, args):
            self.args = args
            self.kpe = types.SimpleNamespace(detect_holistic=detect)
            self.body = types.SimpleNamespace(normalize_pose_keypoints=lambda pts: [(p.x, p.y) for p in pts])
            self.tmp = str(tmp_path)
    monkeypatch.setattr(ef, "ClipCropper", FakeCropper)
    (tmp_path / "ids.txt").write_text("ok\nbad\ndone\n")
    abp.main(["--feat-dir", str(feat), "--ids", str(tmp_path / "ids.txt"), "--report", str(tmp_path / "r.jsonl"), "--",
              "--shubert-repo", "x", "--video-dir", str(vids), "--face-model", "f", "--hand-model", "h",
              "--no-signer-crop", "--dino-face", "d", "--dino-hand", "d", "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    assert "1 added, 1 already, 1 mismatch" in out
    z = np.load(feat / "ok.npz")
    assert set(z.files) == {"face", "frame_index", "num_frames_total", "fps", "found", "body_posture"}
    assert z["body_posture"].shape == (T, 14) and (z["body_posture"][0] == -9999).all()
    assert np.array_equal(z["face"], np.ones((T, 384), np.float16))          # other arrays unchanged
    assert "body_posture" not in np.load(feat / "bad.npz").files            # mismatch: file left unchanged
    assert not list(feat.glob("*.bodytmp.npz"))
