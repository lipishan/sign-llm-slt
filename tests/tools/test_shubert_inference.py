"""tools/shubert_inference.py with a stand-in model (the real one needs SHuBERT's fairseq copy)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import shubert_inference as si  # noqa: E402


class FakeSHuBERT:
    """Mimics SHubertModel.extract_features: layer_results is a list of tuples whose last item is [T, B, D]."""

    def __init__(self, layers=3, dim=8):
        self.layers, self.dim, self.seen = layers, dim, None

    def extract_features(self, source, padding_mask=None, kmeans_labels=None, mask=False):
        self.seen = (source, mask)
        s = source[0]
        x = torch.cat([s["face"][:, :2], s["left_hand"][:, :2], s["right_hand"][:, :2], s["body_posture"][:, :2]], 1)
        return {"layer_results": [(None, (x * (l + 1))[:, None, :]) for l in range(self.layers)]}


def write_clip(folder, cid, T=10, seed=0):
    rng = np.random.default_rng(seed)
    body = rng.normal(size=(T, 14)).astype(np.float32)
    body[0] = -9999.0
    np.savez(os.path.join(folder, cid + ".npz"), face=rng.normal(size=(T, 384)).astype(np.float16),
             left_hand=rng.normal(size=(T, 384)).astype(np.float16),
             right_hand=rng.normal(size=(T, 384)).astype(np.float16),
             upper_face=np.zeros((T, 384), np.float16), mouth=np.zeros((T, 384), np.float16), body_posture=body)


def test_inputs_and_output_like_theirs(tmp_path):
    write_clip(str(tmp_path), "c")
    inputs = si.load_inputs(str(tmp_path / "c.npz"))
    assert {k: v.shape for k, v in inputs.items()} == {"face": (10, 384), "left_hand": (10, 384),
                                                       "right_hand": (10, 384), "body_posture": (10, 14)}
    assert inputs["body_posture"][0, 0] == -9999.0                       # passed as SHuBERT's body input, unchanged
    model = FakeSHuBERT()
    out = si.extract(model, inputs, device="cpu")
    src, mask = model.seen
    assert out.shape == (3, 10, 8) and mask is False
    assert set(src[0]) == {"face", "left_hand", "right_hand", "body_posture", "label_face", "label_left_hand",
                           "label_right_hand", "label_body_posture"}
    assert np.allclose(out[1], 2 * out[0])


def test_run_resume_layers_dtype(tmp_path):
    feats, out = tmp_path / "f", tmp_path / "o"
    feats.mkdir(); out.mkdir()
    for i in range(5):
        write_clip(str(feats), f"clip{i}", seed=i)
    (feats / "x.partial.npz").write_bytes(b"")
    ids = si.select(str(feats), str(out))
    assert ids == [f"clip{i}" for i in range(5)]
    si.run(FakeSHuBERT(), str(feats), str(out), ids[:2], layers=[2], dtype="float16", device="cpu")
    z = np.load(out / "clip0.npy")
    assert z.shape == (1, 10, 8) and z.dtype == np.float16
    assert si.select(str(feats), str(out)) == ["clip2", "clip3", "clip4"]    # finished clips skipped
    assert not any(n.endswith(".partial.npy") for n in os.listdir(out))
    assert len(si.select(str(feats), str(out), num_clips=2)) <= 2


def test_bad_file_is_logged(tmp_path):
    feats, out = tmp_path / "f", tmp_path / "o"
    feats.mkdir(); out.mkdir()
    write_clip(str(feats), "good")
    (feats / "bad.npz").write_bytes(b"not a zip")
    si.run(FakeSHuBERT(), str(feats), str(out), ["bad", "good"], device="cpu")
    assert (out / "good.npy").exists() and "bad" in (out / "errors.txt").read_text()


def test_progress_is_printed(tmp_path, capsys, monkeypatch):
    import builtins
    feats, out = tmp_path / "f", tmp_path / "o"
    feats.mkdir(); out.mkdir()
    for i in range(3):
        write_clip(str(feats), f"c{i}", seed=i)
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__",                       # pretend tqdm is missing: plain lines
                        lambda name, *a, **k: (_ for _ in ()).throw(ImportError()) if name == "tqdm" else real_import(name, *a, **k))
    si.run(FakeSHuBERT(), str(feats), str(out), ["c0", "c1", "c2"], device="cpu", log_seconds=0)
    printed = capsys.readouterr().out
    assert printed.count("[progress]") == 3 and "3/3 clips (100.0%)" in printed and "done: 3 of 3" in printed
