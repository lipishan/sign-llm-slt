"""Frozen DINO feature streams (tools/extract_features.py output) in the LLM pipeline."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_llm_slt import CharTokenizer, make_batch, tiny_llm  # noqa: E402

from llm_slt.data import SignFeatureDataset, collate  # noqa: E402
from llm_slt.masks import TEXT  # noqa: E402
from llm_slt.model import SignLLM, SignLLMConfig  # noqa: E402
from llm_slt.streams import align_to_frames, feature_stream_specs, load_features  # noqa: E402


def write_feature_clip(folder, ident, T=30, total=None, seed=0):
    rng = np.random.default_rng(seed)
    body = rng.normal(size=(T, 14)).astype(np.float32)
    body[:3] = -9999.0                                   # before the first pose
    np.savez(os.path.join(folder, ident + ".npz"),
             left_hand=rng.normal(size=(T, 384)).astype(np.float16),
             right_hand=rng.normal(size=(T, 384)).astype(np.float16),
             upper_face=rng.normal(size=(T, 384)).astype(np.float16),
             mouth=rng.normal(size=(T, 384)).astype(np.float16),
             face=rng.normal(size=(T, 384)).astype(np.float16),
             body_posture=body, frame_index=np.arange(T), num_frames_total=total or T, fps=30.0)


def write_smplx(folder, ident, T, seed=1):
    rng = np.random.default_rng(seed)
    np.savez(os.path.join(folder, ident + ".npz"), root_pose=rng.normal(size=(T, 3)),
             body_pose=rng.normal(size=(T, 63)), lhand_pose=rng.normal(size=(T, 45)),
             rhand_pose=rng.normal(size=(T, 45)))


def test_specs():
    assert [(s.name, s.dim) for s in feature_stream_specs("body_posture")] == [
        ("body", 14), ("left", 384), ("right", 384), ("upper_face", 384), ("mouth", 384)]
    assert feature_stream_specs("smplx")[0].dim == 66


def test_load_features_body_posture(tmp_path):
    write_feature_clip(str(tmp_path), "c")
    s = load_features(str(tmp_path / "c.npz"))
    assert list(s) == ["body", "left", "right", "upper_face", "mouth"]
    assert {k: tuple(v.shape) for k, v in s.items()} == {"body": (30, 14), "left": (30, 384), "right": (30, 384),
                                                          "upper_face": (30, 384), "mouth": (30, 384)}
    assert (s["body"][:3] == 0).all() and (s["body"][3:] != 0).any()      # -9999 -> 0


def test_align_to_frames():
    x = np.arange(50)[:, None]
    assert align_to_frames(x, np.arange(50), 50)[:, 0].tolist() == list(range(50))       # same frames
    y = align_to_frames(x, np.arange(60), 60)[:, 0]                                     # other frame rate
    assert y[0] == 0 and y[-1] == 49 and (np.diff(y) >= 0).all()
    assert align_to_frames(x, np.array([0, 30, 59]), 60)[:, 0].tolist() == [0, 25, 49]  # same relative time


def test_load_features_smplx_aligned(tmp_path):
    (tmp_path / "f").mkdir(); (tmp_path / "s").mkdir()
    write_feature_clip(str(tmp_path / "f"), "c", T=30, total=30)
    write_smplx(str(tmp_path / "s"), "c", T=25)                          # e.g. 25 fps vs 30 fps
    s = load_features(str(tmp_path / "f" / "c.npz"), "smplx", str(tmp_path / "s" / "c.npz"))
    assert tuple(s["body"].shape) == (30, 66)


def test_dataset_leaves_out_missing_explicitly_and_keeps_every_frame(tmp_path):
    import json
    (tmp_path / "f").mkdir()
    write_feature_clip(str(tmp_path / "f"), "a", T=30)
    write_feature_clip(str(tmp_path / "f"), "b", T=20)
    (tmp_path / "f" / "x.partial.npz").write_bytes(b"")
    man = tmp_path / "m.jsonl"
    man.write_text("".join(json.dumps({"id": i, "text": "hi", "num_frames": 30}) + "\n" for i in ["a", "b", "missing", "x"]))
    ds = SignFeatureDataset(str(man), str(tmp_path / "f"), excluded_path=str(tmp_path / "excluded.txt"))
    assert [it["id"] for it in ds.items] == ["a", "b"]
    assert (tmp_path / "excluded.txt").read_text() == "missing\tno feature file\nx\tno feature file\n"
    assert [ds.num_frames(0), ds.num_frames(1)] == [30, 20]          # from the feature files, not the manifest
    batch = collate([ds[0], ds[1]], ds.stream_names)
    assert batch["streams"]["left"].shape == (2, 30, 384) and batch["lengths"].tolist() == [30, 20]
    with pytest.raises(ValueError):
        SignFeatureDataset(str(man), str(tmp_path / "f"), body_source="smplx")


def feature_model(kind="qwen2", fusion="block_diagonal", use_lora=False):
    cfg = SignLLMConfig(llm_name="tiny", fusion=fusion, input_type="features", body_source="body_posture",
                        enc_dim=32, enc_layers=1, enc_heads=2, enc_ffn=64, dropout=0.0, prompt="ASL:",
                        use_lora=use_lora, lora_r=8, lora_alpha=16)
    torch.manual_seed(0)
    return SignLLM(cfg, llm=tiny_llm(kind), tokenizer=CharTokenizer()).eval()


@pytest.mark.parametrize("kind", ["qwen2", "qwen3", "llama"])
def test_option_a_separability_with_feature_streams(kind):
    model = feature_model(kind)
    b1 = make_batch(model)
    b2 = {**b1, "streams": {**b1["streams"], "mouth": torch.randn_like(b1["streams"]["mouth"])}}
    with torch.no_grad():
        h1 = model(b1, output_hidden_states=True)
        h2 = model(b2, output_hidden_states=True)
    lay = h1["layout"]
    others = (lay.segment >= 0) & (lay.segment != model.stream_names.index("mouth"))
    for x1, x2 in zip(h1["hidden_states"], h2["hidden_states"]):
        assert torch.allclose(x1[:, others], x2[:, others], atol=1e-5)
    assert not torch.allclose(h1["hidden_states"][-1][:, lay.segment == TEXT], h2["hidden_states"][-1][:, lay.segment == TEXT])


def test_feature_model_trains_and_init_from(tmp_path):
    from llm_slt.train import load_init
    model = feature_model(use_lora=True).train()
    batch = make_batch(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    first = None
    for _ in range(30):
        loss = model(batch)["loss"]
        first = first if first is not None else loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.95 * first
    path = tmp_path / "stage1.pt"
    torch.save(model.trainable_state_dict(), path)
    stage2 = feature_model(use_lora=True)
    load_init(stage2, str(path))
    for k, v in stage2.trainable_state_dict().items():
        assert torch.equal(v, model.trainable_state_dict()[k])


def test_make_dataset_from_train_args(tmp_path):
    import json
    from llm_slt.data import SignFeatureDataset as F
    from llm_slt.train import make_dataset
    (tmp_path / "f").mkdir()
    write_feature_clip(str(tmp_path / "f"), "a")
    man = tmp_path / "m.jsonl"
    man.write_text(json.dumps({"id": "a", "text": "hi", "num_frames": 30}) + "\n")
    ds = make_dataset({"input_type": "features", "feat_root": str(tmp_path / "f"),
                       "body_source": "body_posture"}, str(man))
    assert isinstance(ds, F) and len(ds) == 1


def test_config_load_ignores_unknown_and_defaults_missing(tmp_path):
    import json
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"llm_name": "x", "some_future_field": 1}))
    cfg = SignLLMConfig.load(str(p))
    assert cfg.llm_name == "x" and cfg.input_type == "pose"            # old configs keep working
