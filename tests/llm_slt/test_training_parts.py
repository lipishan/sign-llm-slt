"""Tests for the agreed training setup (2026-12-05): RoPE stream encoders, dynamic batching,
Hugging Face generate() with our stream prefix, our own decoding loop, the training script."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_features import write_feature_clip  # noqa: E402
from test_llm_slt import CharTokenizer, make_batch, tiny_llm  # noqa: E402

from llm_slt.data import DynamicBatchSampler  # noqa: E402
from llm_slt.encoders import StreamEncoder, apply_rope, rope_cos_sin  # noqa: E402
from llm_slt.model import SignLLM, SignLLMConfig  # noqa: E402


# ------------------------------------------------------------------ encoder
def test_default_encoder_size():
    enc = StreamEncoder(384)
    n = sum(p.numel() for p in enc.parameters())
    assert len(enc.layers) == 6 and enc.layers[0].attn.h == 8 and enc.head_dim == 128
    assert 45e6 < n < 55e6                                  # ~50M per stream, as agreed


def test_rope_scores_depend_only_on_relative_position():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    cos, sin = rope_cos_sin(40, 16, "cpu", torch.float32)

    def score(i, j):
        return (apply_rope(q, cos[i:i + 1], sin[i:i + 1]) * apply_rope(k, cos[j:j + 1], sin[j:j + 1])).sum()
    assert torch.allclose(score(3, 1), score(30, 28), atol=1e-5)
    assert not torch.allclose(score(3, 1), score(3, 2), atol=1e-3)


def test_encoder_padding_and_causal():
    torch.manual_seed(0)
    enc = StreamEncoder(10, d_model=32, n_layers=2, n_heads=4, ffn_dim=64, dropout=0.0).eval()
    x = torch.randn(1, 7, 10)
    out = enc(x, torch.zeros(1, 7, dtype=torch.bool))
    xp = torch.cat([x, torch.randn(1, 5, 10)], 1)                 # extra padding frames
    outp = enc(xp, torch.arange(12)[None] >= 7)
    assert torch.allclose(out, outp[:, :7], atol=1e-5) and outp[:, 7:].abs().sum() == 0
    cenc = StreamEncoder(10, d_model=32, n_layers=2, n_heads=4, ffn_dim=64, dropout=0.0, causal=True).eval()
    x2 = x.clone(); x2[:, 5:] = torch.randn(1, 2, 10)             # change only the future of frame 4
    m = torch.zeros(1, 7, dtype=torch.bool)
    assert torch.allclose(cenc(x, m)[:, :5], cenc(x2, m)[:, :5], atol=1e-5)
    assert not torch.allclose(enc(x, m)[:, :5], enc(x2, m)[:, :5], atol=1e-3)   # bidirectional sees it


# ------------------------------------------------------------------ dynamic batching
def test_dynamic_batches_cover_everything_within_budget():
    rng = np.random.default_rng(0)
    sizes = rng.integers(10, 400, 500).tolist() + [1000]
    s = DynamicBatchSampler(sizes, max_tokens=1000, seed=3)
    seen = sorted(i for b in s for i in b)
    assert seen == list(range(len(sizes)))
    assert all(len(b) * max(sizes[i] for i in b) <= 1000 for b in s)
    assert s.too_large == []
    first = [list(b) for b in s]
    s.set_epoch(1)
    assert [list(b) for b in s] != first                          # reshuffled each epoch
    assert DynamicBatchSampler(sizes, max_tokens=999).too_large == [500]   # reported, never dropped


# ------------------------------------------------------------------ decoding
def model_for(kind, fusion="block_diagonal", stream_attn="bidirectional", bos=False, seed=0):
    cfg = SignLLMConfig(llm_name="tiny", fusion=fusion, stream_attn=stream_attn, input_type="features",
                        enc_dim=32, enc_layers=1, enc_heads=2, enc_ffn=64, dropout=0.0, prompt="ASL:", use_lora=False)
    torch.manual_seed(seed)
    llm = tiny_llm(kind)
    llm.generation_config.eos_token_id = 2
    llm.generation_config.pad_token_id = 2
    return SignLLM(cfg, llm=llm, tokenizer=CharTokenizer(bos)).eval()


@pytest.mark.parametrize("kind,bos", [("qwen3", False), ("llama", True)])
@pytest.mark.parametrize("fusion,attn", [("block_diagonal", "bidirectional"), ("full", "bidirectional"),
                                         ("block_diagonal", "causal")])
@pytest.mark.parametrize("beams", [1, 4])
def test_hf_generate_equals_our_loop(kind, bos, fusion, attn, beams):
    """Hugging Face generate() (from our stream prefix) and our own loop give the same tokens."""
    diffs = 0
    for seed in range(4):
        model = model_for(kind, fusion, attn, bos, seed)
        batch = make_batch(model, lengths=(9, 5, 7), seed=seed)
        hf = model.generate(batch, num_beams=beams, max_new_tokens=12, return_ids=True)
        own = model.generate_own(batch, num_beams=beams, max_new_tokens=12, return_ids=True)
        diffs += hf != own
    assert diffs == 0


def test_hf_generate_uses_frame_positions():
    """generate() must continue the text at our positions (after the last frame), not at the cache length."""
    model = model_for("qwen3")
    batch = make_batch(model, lengths=(9, 5))
    seen = []
    h = model.llm.model.register_forward_pre_hook(lambda m, a, kw: seen.append(kw.get("position_ids")), with_kwargs=True)
    try:
        model.generate(batch, num_beams=1, max_new_tokens=3)
    finally:
        h.remove()
    P = len(model.prompt_ids)
    first_gen = [p for p in seen if p is not None and p.shape[-1] == 1][0]
    assert first_gen[:, 0].tolist() == [9 + P - 1, 5 + P - 1]      # last prompt token, after each clip's frames


def test_full_finetune_switch():
    cfg = SignLLMConfig(llm_name="tiny", input_type="features", enc_dim=32, enc_layers=1, enc_heads=2, enc_ffn=64,
                        prompt="ASL:", full_finetune=True)
    model = SignLLM(cfg, llm=tiny_llm("qwen3"), tokenizer=CharTokenizer(False))
    assert all(p.requires_grad for p in model.llm.parameters())
    assert not any("lora" in n for n, _ in model.named_parameters())


# ------------------------------------------------------------------ training script
def _setup(tmp_path, monkeypatch, n=6):
    import llm_slt.model as M
    feat = tmp_path / "feat"
    feat.mkdir(parents=True)
    rows = []
    for i in range(n):
        write_feature_clip(str(feat), f"c{i}", T=8 + 3 * i, seed=i)
        rows.append({"id": f"c{i}", "text": "hello there", "num_frames": 999})
    rows.append({"id": "missing", "text": "x", "num_frames": 5})
    for split in ("train", "valid"):
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def fake_load(cfg):
        llm = tiny_llm("qwen3")
        llm.generation_config.eos_token_id = 2
        llm.generation_config.max_new_tokens = 6
        return llm, CharTokenizer(False)
    monkeypatch.setattr(M, "load_llm", fake_load)
    return ["--train-manifest", str(tmp_path / "train.jsonl"), "--valid-manifest", str(tmp_path / "valid.jsonl"),
            "--input-type", "features", "--feat-root", str(feat), "--enc-dim", "32", "--enc-layers", "1",
            "--enc-heads", "2", "--enc-ffn", "64", "--torch-dtype", "float32", "--num-workers", "0",
            "--prompt", "ASL:", "--warmup-steps", "2", "--save-dir", str(tmp_path / "run")]


def test_train_end_to_end(tmp_path, monkeypatch, capsys):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    main(args + ["--max-tokens", "400", "--epochs", "1", "--eval-max-samples", "3", "--progress-seconds", "0"])
    run = tmp_path / "run"
    assert (run / "checkpoint_best.pt").exists() and (run / "config.json").exists()
    assert (run / "excluded_train.txt").read_text() == "missing\tno feature file\n"
    out = capsys.readouterr().out
    assert "[train] epoch 1/1" in out and "tokens/s" in out and "[validation epoch0]" in out
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["enc_layers"] == 1 and "max_frames" not in cfg


def test_train_stops_if_a_clip_does_not_fit(tmp_path, monkeypatch):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="larger than --max-tokens"):
        main(args + ["--max-tokens", "60"])
    assert (tmp_path / "run" / "too_large_for_max_tokens.txt").exists()


def test_timing_run(tmp_path, monkeypatch, capsys):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    main(args + ["--max-tokens", "400", "--timing-run", "3"])
    out = capsys.readouterr().out
    assert "[timing] batch 1/" in out and "tokens/s" in out and "nothing saved" in out
    assert not (tmp_path / "run" / "checkpoint_best.pt").exists()


def test_merge_repeated_captions():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    from merge_repeated_captions import merge_rows
    rows = [{"id": "a", "text": "one.", "num_frames": 5}, {"id": "b", "text": "hi", "num_frames": 3},
            {"id": "a", "text": "two.", "num_frames": 5}, {"id": "c", "text": "x"}, {"id": "c", "text": "x"}]
    out = merge_rows(rows)
    assert out == [{"id": "a", "text": "one. two.", "num_frames": 5}, {"id": "b", "text": "hi", "num_frames": 3},
                   {"id": "c", "text": "x"}]


@pytest.mark.parametrize("stop_at,workers", [(1, 0), (3, 0), (4, 0), (2, 2)])
def test_resume_gives_the_same_weights(tmp_path, monkeypatch, stop_at, workers, capsys):
    """A run stopped mid-epoch (or at an epoch end) and resumed ends with exactly the same weights
    as a run that never stopped (dropout on, so the random state matters too)."""
    from llm_slt.train import main
    common = ["--max-tokens", "200", "--epochs", "2", "--eval-max-samples", "2", "--dropout", "0.1",
              "--save-every-steps", "1"]
    a = _setup(tmp_path / "a", monkeypatch)
    main(a + common)
    n_batches = int(capsys.readouterr().out.split(" batches with --max-tokens")[0].rsplit(" ", 1)[1])
    assert n_batches >= 3                                   # so stop_at 1 and 2 are mid-epoch
    b = _setup(tmp_path / "b", monkeypatch)
    main(b + common + ["--stop-after-steps", str(stop_at)])
    assert (tmp_path / "b" / "run" / "checkpoint_resume.pt").exists()
    main(b + common + ["--resume", "--num-workers", str(workers)])
    wa = torch.load(tmp_path / "a" / "run" / "checkpoint_last.pt")
    wb = torch.load(tmp_path / "b" / "run" / "checkpoint_last.pt")
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)


def test_resume_refuses_different_settings(tmp_path, monkeypatch):
    from llm_slt.train import main
    b = _setup(tmp_path, monkeypatch)
    main(b + ["--max-tokens", "200", "--epochs", "1", "--eval-max-samples", "2", "--stop-after-steps", "1"])
    with pytest.raises(SystemExit, match="max_tokens"):
        main(b + ["--max-tokens", "300", "--epochs", "1", "--eval-max-samples", "2", "--resume"])


def test_fix_captions_rules():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    from fix_captions import LETTER_RE, restore, strip_tags
    assert strip_tags("this is called the <u> immune system</u> .") == "this is called the immune system ."
    assert strip_tags("<shaking head> feel good today") == "feel good today"
    cap = "got it down to $00 per person... about 1⁄4 or 0/0!"
    srt = ["We got it down to $25 per person… about ¼ or 1/6!"]
    assert restore(cap, srt) == ("got it down to $25 per person... about 1⁄4 or 1/6!", "restored")
    assert restore("in 0000", ["In 2019 and in 2020"])[1] == "ambiguous"     # two different spans: unchanged
    assert restore("in 2019", ["In 2019"])[1] == "not_found"                  # already restored: left alone
    assert not LETTER_RE.search("0.") and not LETTER_RE.search("???") and LETTER_RE.search("ok!")


def test_nll_loss_is_cross_entropy_without_smoothing():
    import torch.nn.functional as F  # noqa: F401
    model = model_for("qwen3")
    batch = make_batch(model)
    with torch.no_grad():
        a = model(batch, label_smoothing=0.1)
        b = model(batch, label_smoothing=0.0)
    assert torch.allclose(a["nll_loss"], b["loss"]) and torch.allclose(b["nll_loss"], b["loss"])
    assert not torch.allclose(a["loss"], a["nll_loss"])


def test_video_swap_never_keeps_own_video():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    from check_video_use import derangement
    for n in (2, 3, 10, 1001):
        d = derangement(n, seed=0)
        assert sorted(d.tolist()) == list(range(n)) and (d != np.arange(n)).all()
    assert (derangement(50, 1) == derangement(50, 1)).all()


def test_check_video_use_end_to_end(tmp_path, monkeypatch, capsys):
    from llm_slt.train import main
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    import check_video_use
    args = _setup(tmp_path, monkeypatch)
    main(args + ["--max-tokens", "400", "--epochs", "1", "--progress-seconds", "0"])
    log = [json.loads(l) for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    assert all("nll_loss" in r for r in log if "loss" in r)
    out = tmp_path / "video_use.json"
    check_video_use.main(["--ckpt-dir", str(tmp_path / "run"), "--checkpoint", "checkpoint_last.pt",
                          "--manifest", str(tmp_path / "valid.jsonl"), "--feat-root", str(tmp_path / "feat"),
                          "--max-tokens", "400", "--num-workers", "0", "--progress-seconds", "0",
                          "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["real"]["clips"] == res["swapped"]["clips"] == 6
    assert res["real"]["caption_tokens"] == res["swapped"]["caption_tokens"]
    # the swapped dataset gives each caption another clip's streams (the tiny model's losses can round equal)
    from llm_slt.data import SignFeatureDataset
    ds = SignFeatureDataset(str(tmp_path / "valid.jsonl"), str(tmp_path / "feat"))
    donor = check_video_use.derangement(len(ds), 0)
    sw = check_video_use.CaptionWithVideo(ds, donor)
    for i in range(len(ds)):
        assert sw[i]["id"] == ds.items[i]["id"] and sw[i]["text"] == ds.items[i]["text"]
        for k, v in sw[i]["streams"].items():
            assert torch.equal(v, ds[int(donor[i])]["streams"][k])
            assert v.shape != ds[i]["streams"][k].shape            # clips have different lengths here
    printed = capsys.readouterr().out
    assert "[real]" in printed and "[swapped]" in printed and "min left" in printed


def _write_shubert(folder, ident, T, L=3, D=768, seed=0):
    x = np.random.default_rng(seed).standard_normal((L, T, D)).astype(np.float32)
    np.save(os.path.join(folder, ident + ".npy"), x)
    return x


def test_shubert_loading_and_layer_sum(tmp_path):
    from llm_slt.streams import load_shubert, npy_shape
    x = _write_shubert(str(tmp_path), "a", T=5)
    assert npy_shape(str(tmp_path / "a.npy")) == (3, 5, 768)
    s = load_shubert(str(tmp_path / "a.npy"))["shubert"]
    assert s.shape == (5, 3 * 768)
    assert torch.equal(s.view(5, 3, 768)[2, 1], torch.from_numpy(x[1, 2]))   # frame 2, layer 1
    cfg = SignLLMConfig(llm_name="tiny", input_type="shubert", shubert_layers=3, enc_layers=0, dropout=0.0,
                        prompt="ASL:", use_lora=False)
    model = SignLLM(cfg, llm=tiny_llm("qwen3"), tokenizer=CharTokenizer(False)).eval()
    assert model.stream_names == ["shubert"] and model.layer_weights.requires_grad
    batch = {"ids": ["a"], "texts": ["hi"], "streams": {"shubert": s[None]}, "lengths": torch.tensor([5]),
             "pad_mask": torch.zeros(1, 5, dtype=torch.bool)}
    with torch.no_grad():
        model.layer_weights.copy_(torch.tensor([0.0, 50.0, 0.0]))            # ~all weight on layer 1
        h = model.encode_streams(batch["streams"], batch["pad_mask"])
        ref = model.projectors["shubert"](torch.from_numpy(x[1])[None]) + model.stream_type.weight[0]
    assert torch.allclose(h, ref.to(h.dtype), atol=1e-4)


def test_train_with_shubert_input_and_bleu_every(tmp_path, monkeypatch, capsys):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    sh = tmp_path / "shubert"
    sh.mkdir()
    for i in range(6):
        _write_shubert(str(sh), f"c{i}", T=8 + 3 * i, seed=i)
    args[args.index("--feat-root") + 1] = str(sh)
    args[args.index("--input-type") + 1] = "shubert"
    args[args.index("--enc-layers") + 1] = "0"
    main(args + ["--shubert-layers", "3", "--projector", "linear", "--max-tokens", "400", "--epochs", "3", "--eval-bleu-every", "2",
                 "--progress-seconds", "0"])
    recs = [json.loads(l) for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    val = [r for r in recs if "tag" in r]
    assert [r["tag"] for r in val] == ["epoch0", "epoch1", "epoch2"]
    assert all("nll_loss" in r and "perplexity" in r for r in val)
    assert ["bleu" in r for r in val] == [False, True, True]        # every 2nd validation + the last
    assert (tmp_path / "run" / "excluded_train.txt").read_text() == "missing\tno SHuBERT feature file\n"
    assert "[validation loss epoch0]" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "config.json").read_text())["projector"] == "linear"
    sd = torch.load(tmp_path / "run" / "checkpoint_last.pt")
    assert [k for k in sd if k.startswith("projectors.")] == ["projectors.shubert.net.weight",
                                                               "projectors.shubert.net.bias"]


def test_make_subset_manifest(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    import make_subset_manifest
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    rows = [{"id": f"vid{i:08d}-x", "text": f"t{i}"} for i in range(20)]
    (tmp_path / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for i in range(20):
        (a / f"vid{i:08d}-x.npz").write_bytes(b"")
        if i % 2 == 0:
            (b / f"vid{i:08d}-x.npy").write_bytes(b"")
    make_subset_manifest.main(["--manifest", str(tmp_path / "m.jsonl"), "--n", "5", "--feat-root", str(a), str(b),
                               "--out", str(tmp_path / "sub")])
    tr = (tmp_path / "sub" / "train.jsonl").read_text()
    assert tr == (tmp_path / "sub" / "valid.jsonl").read_text()
    ids = [json.loads(l)["id"] for l in tr.splitlines()]
    assert len(ids) == 5 and all(int(i[3:11]) % 2 == 0 for i in ids)
    with pytest.raises(SystemExit):
        make_subset_manifest.main(["--manifest", str(tmp_path / "m.jsonl"), "--n", "11", "--feat-root", str(a), str(b),
                                   "--out", str(tmp_path / "sub2")])


def test_length_stats_and_token_scale(tmp_path, monkeypatch, capsys):
    from llm_slt.evaluate import length_stats
    st = length_stats(["a b c", "a"], ["a b", "x y z w"], [3, 6], limit=6)
    assert st == {"hit_length_limit": 0.5, "mean_output_words": 2.0, "mean_reference_words": 3.0, "max_new_tokens": 6}
    from llm_slt.train import main
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    import check_token_scale
    args = _setup(tmp_path, monkeypatch)
    main(args + ["--max-tokens", "400", "--epochs", "1", "--progress-seconds", "0"])
    val = [json.loads(l) for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines() if '"tag"' in l][0]
    for k in ("length_ratio", "brevity_penalty", "hit_length_limit", "mean_output_words", "max_new_tokens"):
        assert k in val
    assert val["max_new_tokens"] == 6
    out = tmp_path / "scale.json"
    check_token_scale.main(["--ckpt-dir", str(tmp_path / "run"), "--manifest", str(tmp_path / "valid.jsonl"),
                            "--feat-root", str(tmp_path / "feat"), "--num-workers", "0", "--progress-seconds", "0",
                            "--out", str(out)])
    res = json.loads(out.read_text())
    assert set(res["video_tokens"]) == {"body", "left", "right", "upper_face", "mouth"}
    assert res["video_tokens"]["body"]["tokens"] == sum(8 + 3 * i for i in range(6))
    assert res["llm_embeddings_whole_vocabulary"]["tokens"] == 100
    assert "[token scale]" in capsys.readouterr().out


def test_alignment_stage_then_lora(tmp_path, monkeypatch):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    a = [x if x != str(tmp_path / "run") else str(tmp_path / "align") for x in args]
    main(a + ["--align-stage", "--max-tokens", "400", "--epochs", "1", "--progress-seconds", "0"])
    sd = torch.load(tmp_path / "align" / "checkpoint_last.pt")
    assert sd and not any(k.startswith("llm.") for k in sd)            # LLM frozen, no LoRA
    assert json.loads((tmp_path / "align" / "config.json").read_text())["use_lora"] is False
    b = [x if x != str(tmp_path / "run") else str(tmp_path / "lora") for x in args]
    main(b + ["--init-from", str(tmp_path / "align" / "checkpoint_last.pt"), "--max-tokens", "400",
              "--epochs", "1", "--progress-seconds", "0"])
    sd2 = torch.load(tmp_path / "lora" / "checkpoint_last.pt")
    assert any(".lora_" in k for k in sd2) and set(sd) <= set(sd2)


def test_projector_norm_starts_at_word_embedding_size():
    cfg = SignLLMConfig(llm_name="tiny", input_type="features", enc_dim=32, enc_layers=1, enc_heads=2, enc_ffn=32,
                        dropout=0.0, prompt="ASL:", use_lora=False, projector_norm=True)
    model = SignLLM(cfg, llm=tiny_llm("qwen3"), tokenizer=CharTokenizer(False)).eval()
    target = model.llm.get_input_embeddings().weight.float().norm(dim=-1).mean()
    batch = make_batch(model)
    with torch.no_grad():
        for name in model.stream_names:            # projector output alone (before the stream-type vector)
            x = batch["streams"][name] * 1000.0     # large inputs: the output size must not follow them
            h = model.projectors[name](model.encoders[name](x, batch["pad_mask"]))
            n = h.float().norm(dim=-1)[~batch["pad_mask"]]
            assert torch.allclose(n, target.expand_as(n), rtol=1e-3)
    cfg.projector_norm = False
    plain = SignLLM(cfg, llm=tiny_llm("qwen3"), tokenizer=CharTokenizer(False))
    assert all(p.norm is None for p in plain.projectors.values())


def _their_shubert_checkpoint(path, seed=0):
    """A SHuBERT checkpoint in their format ({'model': state dict}) with random weights (their code)."""
    shubert = pytest.importorskip("examples.shubert.models.shubert")
    torch.manual_seed(seed)
    m = shubert.SHubertModel(shubert.SHubertConfig())
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    torch.save({"model": m.state_dict()}, path)
    return m.eval()


def test_shubert_per_stream_uses_their_masking(tmp_path):
    from llm_slt.shubert_streams import SLOTS, ShubertPerStream
    theirs = _their_shubert_checkpoint(tmp_path / "ck.pt")
    wrap = ShubertPerStream(str(tmp_path / "ck.pt"))
    assert not any(p.requires_grad for p in wrap.parameters())
    T = 9
    g = torch.Generator().manual_seed(1)
    full = {"face": torch.randn(T, 384, generator=g), "left_hand": torch.randn(T, 384, generator=g),
            "right_hand": torch.randn(T, 384, generator=g), "body_posture": torch.randn(T, 14, generator=g)}
    for i, slot in enumerate(SLOTS):
        src = [{**full, **{"label_" + k: torch.zeros(T, 1) for k in SLOTS}}]
        hide = torch.ones(1, T, 4, dtype=torch.bool)
        hide[:, :, i] = False
        with torch.no_grad():
            r = theirs.forward(src, None, mask=True, features_only=True, mask_indices=hide)
        ref = torch.stack([lr[-1].squeeze(1) for lr in r["layer_results"]])
        got = wrap(full[slot][None], slot)[:, 0]
        assert got.shape == (12, T, 768)
        assert torch.allclose(got, ref, atol=1e-5)            # the other streams' real values do not matter
    # all four visible: same as their extract_features (as their inference script)
    src = [{**full, **{"label_" + k: torch.zeros(T, 1) for k in SLOTS}}]
    with torch.no_grad():
        r = theirs.extract_features(src, padding_mask=None, kmeans_labels=None, mask=False)
    ref = torch.stack([lr[-1].squeeze(1) for lr in r["layer_results"]])
    assert ref.shape == (12, T, 768)


def test_shubert_per_stream_batched_with_padding(tmp_path):
    from llm_slt.shubert_streams import ShubertPerStream
    _their_shubert_checkpoint(tmp_path / "ck.pt", seed=3)
    wrap = ShubertPerStream(str(tmp_path / "ck.pt"))
    lens = [6, 11]
    xs = [torch.randn(t, 384) for t in lens]
    batch = torch.zeros(2, 11, 384)
    pad = torch.ones(2, 11, dtype=torch.bool)
    for b, (x, t) in enumerate(zip(xs, lens)):
        batch[b, :t] = x
        pad[b, :t] = False
    out = wrap(batch, "left_hand", pad)
    for b, (x, t) in enumerate(zip(xs, lens)):
        one = wrap(x[None], "left_hand")[:, 0]
        assert torch.allclose(out[:, b, :t], one, atol=1e-4), (out[:, b, :t] - one).abs().max()


def _write_shubert_inputs(folder, ident, T, seed):
    rng = np.random.default_rng(seed)
    f = lambda d: rng.standard_normal((T, d)).astype(np.float16)
    bp = rng.standard_normal((T, 14)).astype(np.float32)
    bp[0] = -9999.0
    np.savez(os.path.join(folder, ident + ".npz"), face=f(384), upper_face=f(384), mouth=f(384), left_hand=f(384),
             right_hand=f(384), body_posture=bp, frame_index=np.arange(T))


def test_shubert_streams_inputs_and_separation(tmp_path):
    from llm_slt.data import SignFeatureDataset, collate
    from llm_slt.shubert_streams import ShubertPerStream
    feat = tmp_path / "feat"
    feat.mkdir()
    _write_shubert_inputs(str(feat), "a", 6, 0)
    (tmp_path / "m.jsonl").write_text(json.dumps({"id": "a", "text": "hi"}) + "\n")
    ds = SignFeatureDataset(str(tmp_path / "m.jsonl"), str(feat), shubert_face="split")
    assert ds.stream_names == ["body", "left", "right", "upper_face", "mouth"]
    st = ds[0]["streams"]
    z = np.load(feat / "a.npz")
    assert st["body"][0, 0].item() == -9999.0                      # unchanged, as SHuBERT's inference gets it
    assert torch.equal(st["mouth"], torch.from_numpy(z["mouth"].astype(np.float32)))
    full = SignFeatureDataset(str(tmp_path / "m.jsonl"), str(feat), shubert_face="full")
    assert full.stream_names == ["body", "left", "right", "face"]
    _their_shubert_checkpoint(tmp_path / "ck.pt")
    cfg = SignLLMConfig(llm_name="tiny", input_type="shubert_streams", shubert_checkpoint=str(tmp_path / "ck.pt"),
                        enc_layers=0, dropout=0.0, prompt="ASL:", use_lora=False, projector="linear",
                        projector_norm=True)
    model = SignLLM(cfg, llm=tiny_llm("qwen3"), tokenizer=CharTokenizer(False)).eval()
    assert not any(p.requires_grad for p in model.shubert.parameters())
    assert model.layer_weights.shape == (5, 12) and model.layer_weights.requires_grad
    assert not any(k.startswith("shubert.") for k in model.trainable_state_dict())
    b = collate([ds[0]], ds.stream_names)
    with torch.no_grad():
        h = model.encode_streams(b["streams"], b["pad_mask"])
        b2 = {**b, "streams": {**b["streams"], "left": torch.randn_like(b["streams"]["left"])}}
        h2 = model.encode_streams(b2["streams"], b2["pad_mask"])
    T = 6
    changed = [(h[:, s * T:(s + 1) * T] - h2[:, s * T:(s + 1) * T]).abs().max().item() > 1e-6 for s in range(5)]
    assert changed == [False, True, False, False, False]         # only the left-hand stream's tokens change
    # each stream is SHuBERT with only its slot visible
    enc = ShubertPerStream(str(tmp_path / "ck.pt"))
    ref = enc(b["streams"]["mouth"], "face", b["pad_mask"])
    w = torch.softmax(model.layer_weights[4].float(), 0)
    mouth_in = torch.einsum("lbtd,l->btd", ref, w)
    expect = model.projectors["mouth"](mouth_in) + model.stream_type.weight[4]
    assert torch.allclose(h[:, 4 * T:5 * T].float(), expect.float(), atol=1e-4)


def test_train_with_shubert_streams(tmp_path, monkeypatch):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    feat = tmp_path / "feat"
    for f in feat.glob("*.npz"):
        f.unlink()
    for i in range(6):
        _write_shubert_inputs(str(feat), f"c{i}", 8 + 3 * i, i)
    for m in ("train.jsonl", "valid.jsonl"):
        cache = tmp_path / (m + ".feature_frames.json")
        if cache.exists():
            cache.unlink()
    _their_shubert_checkpoint(tmp_path / "ck.pt")
    args[args.index("--input-type") + 1] = "shubert_streams"
    args[args.index("--enc-layers") + 1] = "0"
    main(args + ["--shubert-checkpoint", str(tmp_path / "ck.pt"), "--projector", "linear", "--projector-norm",
                 "--max-tokens", "400",
                 "--epochs", "1", "--progress-seconds", "0"])
    sd = torch.load(tmp_path / "run" / "checkpoint_last.pt")
    assert "layer_weights" in sd and not any(k.startswith("shubert.") for k in sd)
    cfg = json.loads((tmp_path / "run" / "config.json").read_text())
    assert cfg["input_type"] == "shubert_streams" and cfg["shubert_face"] == "split"


def test_generation_limit_cut_equals_separate_run(tmp_path, monkeypatch, capsys):
    """Greedy outputs cut at L tokens = decoding with limit L (what the limit check relies on)."""
    from llm_slt.evaluate import translate
    from llm_slt.model import SignLLM as _M  # noqa: F401
    from llm_slt.train import main, make_dataset
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    import check_generation_limit
    args = _setup(tmp_path, monkeypatch)
    main(args + ["--max-tokens", "400", "--epochs", "1", "--progress-seconds", "0"])
    out = tmp_path / "lim.json"
    check_generation_limit.main(["--ckpt-dir", str(tmp_path / "run"), "--checkpoint", "checkpoint_resume.pt",
                                 "--manifest", str(tmp_path / "valid.jsonl"), "--feat-root", str(tmp_path / "feat"),
                                 "--num-clips", "0", "--limits", "6", "3", "--max-tokens", "400",
                                 "--progress-seconds", "0", "--out", str(out)])
    res = json.loads(out.read_text())
    assert set(res["by_limit"]) == {"6", "3"} and res["reference_tokens"]["clips"] == 6
    # the same numbers as a separate run with limit 3
    cfg = SignLLMConfig.load(str(tmp_path / "run" / "config.json"))
    model = SignLLM(cfg)
    model.load_trainable_state_dict(__import__("llm_slt.evaluate", fromlist=["load_weights"]).load_weights(str(tmp_path / "run" / "checkpoint_resume.pt")))
    model.eval()
    targs = json.loads((tmp_path / "run" / "train_args.json").read_text())
    ds = make_dataset(targs, str(tmp_path / "valid.jsonl"))
    h3, r3, _, n3, _ = translate(model, ds, torch.device("cpu"), max_tokens=400, max_new_tokens=3, return_lengths=True)
    from llm_slt.evaluate import score
    assert res["by_limit"]["3"]["bleu"] == score(h3, r3)["bleu"]
    assert res["by_limit"]["3"]["hit_length_limit"] == round(sum(n >= 3 for n in n3) / len(n3), 4)


def test_best_by_loss_bleu_epochs_and_resume_with_new_validation(tmp_path, monkeypatch, capsys):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    main(args + ["--max-tokens", "400", "--epochs", "3", "--stop-after-steps", "2", "--progress-seconds", "0"])
    # resume with other validation settings: allowed (they do not change training)
    main(args + ["--max-tokens", "400", "--epochs", "3", "--resume", "--best-metric", "loss",
                 "--eval-bleu-epochs", "2", "3", "--eval-max-new-tokens", "4", "--progress-seconds", "0"])
    val = [json.loads(l) for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines() if '"tag"' in l]
    assert [("bleu" in r) for r in val] == [False, True, True]
    assert all("nll_loss" in r for r in val)
    assert [r["max_new_tokens"] for r in val if "bleu" in r] == [4, 4]
    out = capsys.readouterr().out
    best = [l for l in out.splitlines() if l.startswith("checkpoint_best.pt <-")]
    losses = [r["nll_loss"] for r in val]
    expect = [i for i, x in enumerate(losses) if x < min(losses[:i], default=float("inf"))]
    assert len(best) == len(expect) and (tmp_path / "run" / "checkpoint_best.pt").exists()
    assert (tmp_path / "run" / "valid_hyps_epoch2.txt").exists()


def test_inverse_sqrt_schedule_and_patience(tmp_path, monkeypatch, capsys):
    import math as _m
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    # learning rate: linear warmup, then lr * sqrt(warmup / n) (fairseq inverse_sqrt), no planned end
    main(args + ["--max-tokens", "400", "--epochs", "6", "--warmup-steps", "2", "--lr-scheduler", "inverse_sqrt",
                 "--best-metric", "loss", "--patience", "1", "--lr", "0.0", "--lora-lr", "0.0",
                 "--progress-seconds", "0", "--log-every", "1"])
    out = capsys.readouterr().out
    recs = [json.loads(l) for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    val = [r for r in recs if "tag" in r]
    # lr 0: the loss cannot improve, so patience 1 stops after the 2nd validation
    assert len(val) == 2 and "early stop after epoch 2" in out
    # schedule values, from a run with a real lr
    tmp2 = tmp_path / "b"
    tmp2.mkdir()
    a2 = [x if x != str(tmp_path / "run") else str(tmp2 / "run") for x in args]
    main(a2 + ["--max-tokens", "400", "--epochs", "2", "--warmup-steps", "2", "--lr-scheduler", "inverse_sqrt",
               "--lr", "1.0", "--lora-lr", "1.0", "--progress-seconds", "0", "--log-every", "1"])
    lrs = [r["lr"] for r in (json.loads(l) for l in (tmp2 / "run" / "train_log.jsonl").read_text().splitlines()) if "lr" in r]
    for k, lr in enumerate(lrs, start=1):          # lr after update k is the multiplier for step k
        n = k + 1
        expect = n / 2 if k < 2 else _m.sqrt(2 / n)
        assert abs(lr - expect) < 1e-9, (k, lr, expect)


def test_resume_of_run_saved_before_new_settings(tmp_path, monkeypatch):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    main(args + ["--max-tokens", "400", "--epochs", "2", "--stop-after-steps", "2", "--progress-seconds", "0"])
    ta = tmp_path / "run" / "train_args.json"
    d = json.loads(ta.read_text())
    del d["lr_scheduler"], d["patience"]                       # as written by the current stage 1 run
    ta.write_text(json.dumps(d))
    main(args + ["--max-tokens", "400", "--epochs", "2", "--resume", "--progress-seconds", "0"])


def test_shubert_fine_tuning_gradients_and_checkpointing(tmp_path):
    """Trainable per-stream SHuBERT: gradients reach SHuBERT; recomputing in backward gives the same gradients;
    each stream's tokens still depend only on that stream."""
    _their_shubert_checkpoint(tmp_path / "ck.pt")
    T = 7
    g = torch.Generator().manual_seed(0)
    streams = {"body": torch.randn(1, T, 14, generator=g), "left": torch.randn(1, T, 384, generator=g),
               "right": torch.randn(1, T, 384, generator=g), "upper_face": torch.randn(1, T, 384, generator=g),
               "mouth": torch.randn(1, T, 384, generator=g)}
    pad = torch.zeros(1, T, dtype=torch.bool)
    grads = []
    for ckpt in (False, True):
        cfg = SignLLMConfig(llm_name="tiny", input_type="shubert_streams", shubert_checkpoint=str(tmp_path / "ck.pt"),
                            shubert_trainable=True, shubert_grad_ckpt=ckpt, enc_layers=0, dropout=0.0,
                            prompt="ASL:", use_lora=False, projector="linear", projector_norm=True)
        torch.manual_seed(1)
        model = SignLLM(cfg, llm=tiny_llm("qwen3"), tokenizer=CharTokenizer(False))
        model.eval()                                     # no dropout: the two runs must match exactly
        assert all(p.requires_grad for p in model.shubert.parameters())
        assert any(k.startswith("shubert.") for k in model.trainable_state_dict())
        h = model.encode_streams(streams, pad)
        h.float().pow(2).mean().backward()
        grads.append({n: p.grad.clone() for n, p in model.shubert.named_parameters() if p.grad is not None})
        # separation: changing the left hand changes only the left-hand tokens
        with torch.no_grad():
            h2 = model.encode_streams({**streams, "left": torch.randn(1, T, 384)}, pad)
        changed = [(h[:, s * T:(s + 1) * T] - h2[:, s * T:(s + 1) * T]).abs().max().item() > 1e-6 for s in range(5)]
        assert changed == [False, True, False, False, False]
    assert grads[0] and set(grads[0]) == set(grads[1])
    for n in grads[0]:
        assert torch.allclose(grads[0][n], grads[1][n], atol=1e-6, rtol=1e-5), n
    # trainable SHuBERT follows train / eval mode (its dropout); frozen SHuBERT always stays in eval mode
    model.train()
    assert model.shubert.model.training
    cfg.shubert_trainable = False
    frozen = SignLLM(cfg, llm=tiny_llm("qwen3"), tokenizer=CharTokenizer(False)).train()
    assert not frozen.shubert.model.training and not any(p.requires_grad for p in frozen.shubert.parameters())


def test_train_with_shubert_fine_tuning(tmp_path, monkeypatch, capsys):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    feat = tmp_path / "feat"
    for f in feat.glob("*.npz"):
        f.unlink()
    for i in range(6):
        _write_shubert_inputs(str(feat), f"c{i}", 8 + 3 * i, i)
    for m in ("train.jsonl", "valid.jsonl"):
        cache = tmp_path / (m + ".feature_frames.json")
        if cache.exists():
            cache.unlink()
    m0 = _their_shubert_checkpoint(tmp_path / "ck.pt")
    args[args.index("--input-type") + 1] = "shubert_streams"
    args[args.index("--enc-layers") + 1] = "0"
    main(args + ["--shubert-checkpoint", str(tmp_path / "ck.pt"), "--shubert-trainable", "--shubert-lr", "1e-3",
                 "--projector", "linear", "--projector-norm", "--max-tokens", "400", "--epochs", "1",
                 "--progress-seconds", "0", "--gradient-checkpointing"])
    out = capsys.readouterr().out
    assert "SHuBERT" in out and "at lr 0.001" in out
    sd = torch.load(tmp_path / "run" / "checkpoint_last.pt")
    sh = {k[len("shubert.model."):]: v for k, v in sd.items() if k.startswith("shubert.model.")}
    assert sh, "SHuBERT weights are saved with the run"
    before = m0.state_dict()
    assert any(not torch.equal(v, before[k]) for k, v in sh.items()), "SHuBERT was updated"


def test_patience_with_validation_every_n_steps(tmp_path, monkeypatch, capsys):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    main(args + ["--max-tokens", "400", "--epochs", "10", "--eval-every", "1", "--best-metric", "loss",
                 "--patience", "2", "--lr", "0.0", "--lora-lr", "0.0", "--progress-seconds", "0"])
    out = capsys.readouterr().out
    val = [json.loads(l) for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines() if '"tag"' in l]
    assert [r["tag"] for r in val] == ["step1", "step2", "step3"]      # lr 0: no improvement after the first
    assert "early stop at step 3" in out and (tmp_path / "run" / "checkpoint_resume.pt").exists()


def test_no_bleu_during_training(tmp_path, monkeypatch):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    main(args + ["--max-tokens", "400", "--epochs", "2", "--eval-every", "2", "--eval-bleu-every", "0",
                 "--best-metric", "loss", "--progress-seconds", "0"])
    val = [json.loads(l) for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines() if '"tag"' in l]
    assert val and all("bleu" not in r and "nll_loss" in r for r in val)
    assert (tmp_path / "run" / "checkpoint_best.pt").exists()


def test_shubert_joint_control_is_shuberts_normal_use(tmp_path):
    """Control A: all four slots in one SHuBERT pass = their extract_features (mask=False); one LLM stream."""
    from llm_slt.data import SignFeatureDataset, collate
    theirs = _their_shubert_checkpoint(tmp_path / "ck.pt")
    feat = tmp_path / "feat"
    feat.mkdir()
    _write_shubert_inputs(str(feat), "a", 9, 0)
    (tmp_path / "m.jsonl").write_text(json.dumps({"id": "a", "text": "hi"}) + "\n")
    ds = SignFeatureDataset(str(tmp_path / "m.jsonl"), str(feat), shubert_face="joint")
    assert ds.stream_names == ["video"] and ds[0]["streams"]["video"].shape == (9, 384 * 3 + 14)
    cfg = SignLLMConfig(llm_name="tiny", input_type="shubert_streams", shubert_checkpoint=str(tmp_path / "ck.pt"),
                        shubert_face="joint", shubert_trainable=True, enc_layers=0, dropout=0.0, prompt="ASL:",
                        use_lora=False, projector="linear", projector_norm=True)
    model = SignLLM(cfg, llm=tiny_llm("qwen3"), tokenizer=CharTokenizer(False)).eval()
    assert model.stream_names == ["video"] and model.layer_weights.shape == (1, 12)
    b = collate([ds[0]], ds.stream_names)
    z = np.load(feat / "a.npz")
    src = [{"face": torch.from_numpy(z["face"].astype(np.float32)),
            "left_hand": torch.from_numpy(z["left_hand"].astype(np.float32)),
            "right_hand": torch.from_numpy(z["right_hand"].astype(np.float32)),
            "body_posture": torch.from_numpy(z["body_posture"].astype(np.float32)),
            **{"label_" + k: torch.zeros(9, 1) for k in ("face", "left_hand", "right_hand", "body_posture")}}]
    with torch.no_grad():
        r = theirs.extract_features(src, padding_mask=None, kmeans_labels=None, mask=False)
        ref_layers = torch.stack([lr[-1].squeeze(1) for lr in r["layer_results"]])     # (12, T, 768)
        w = torch.softmax(model.layer_weights[0].float(), 0)
        expect = model.projectors["video"](torch.einsum("ltd,l->td", ref_layers, w)[None]) + model.stream_type.weight[0]
        h = model.encode_streams(b["streams"], b["pad_mask"])
    assert h.shape == (1, 9, model.llm.config.hidden_size)
    assert torch.allclose(h.float(), expect.float(), atol=1e-4)
    # gradients reach SHuBERT
    model.encode_streams(b["streams"], b["pad_mask"]).float().pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.shubert.parameters())


def test_train_shubert_joint_control(tmp_path, monkeypatch):
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    feat = tmp_path / "feat"
    for f in feat.glob("*.npz"):
        f.unlink()
    for i in range(6):
        _write_shubert_inputs(str(feat), f"c{i}", 8 + 3 * i, i)
    for m in ("train.jsonl", "valid.jsonl"):
        cache = tmp_path / (m + ".feature_frames.json")
        if cache.exists():
            cache.unlink()
    _their_shubert_checkpoint(tmp_path / "ck.pt")
    args[args.index("--input-type") + 1] = "shubert_streams"
    args[args.index("--enc-layers") + 1] = "0"
    main(args + ["--shubert-checkpoint", str(tmp_path / "ck.pt"), "--shubert-face", "joint", "--shubert-trainable",
                 "--projector", "linear", "--projector-norm", "--max-tokens", "400", "--epochs", "1",
                 "--gradient-checkpointing", "--progress-seconds", "0"])
    cfg = json.loads((tmp_path / "run" / "config.json").read_text())
    assert cfg["shubert_face"] == "joint"
    assert any(k.startswith("shubert.") for k in torch.load(tmp_path / "run" / "checkpoint_last.pt"))


def _shubert_streams_run(tmp_path, monkeypatch, captions=None):
    """Train a tiny shubert_streams model; captions (id -> text) rewrite the manifests first."""
    from llm_slt.train import main
    args = _setup(tmp_path, monkeypatch)
    feat = tmp_path / "feat"
    for f in feat.glob("*.npz"):
        f.unlink()
    for i in range(6):
        _write_shubert_inputs(str(feat), f"vid{i:08d}-c{i}", 8 + 3 * i, i)
    rows = [{"id": f"vid{i:08d}-c{i}", "text": (captions or {}).get(i, "hello there")} for i in range(6)]
    for split in ("train", "valid"):
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        cache = tmp_path / (split + ".jsonl.feature_frames.json")
        if cache.exists():
            cache.unlink()
    _their_shubert_checkpoint(tmp_path / "ck.pt")
    args[args.index("--input-type") + 1] = "shubert_streams"
    args[args.index("--enc-layers") + 1] = "0"
    main(args + ["--shubert-checkpoint", str(tmp_path / "ck.pt"), "--shubert-trainable", "--projector", "linear",
                 "--projector-norm", "--max-tokens", "400", "--epochs", "1", "--progress-seconds", "0"])
    return tmp_path / "run"


def test_stream_ablation_kinds(tmp_path, monkeypatch):
    from llm_slt.data import collate
    from llm_slt.evaluate import load_weights
    from llm_slt.train import make_dataset
    run = _shubert_streams_run(tmp_path, monkeypatch)
    cfg = SignLLMConfig.load(str(run / "config.json"))
    model = SignLLM(cfg)
    model.load_trainable_state_dict(load_weights(str(run / "checkpoint_last.pt")))
    model.eval()
    ds = make_dataset(json.loads((run / "train_args.json").read_text()), str(tmp_path / "valid.jsonl"))
    b = collate([ds[2]], ds.stream_names)
    T = int(b["lengths"][0])
    with torch.no_grad():
        base = model.encode_streams(b["streams"], b["pad_mask"])
        for kind in ("zero", "mean", "hidden"):
            mean = torch.randn(base.shape[-1])
            model.stream_override = {"stream": "upper_face", "kind": kind, "mean": mean}
            h = model.encode_streams(b["streams"], b["pad_mask"])
            other = {**b["streams"], "upper_face": torch.randn_like(b["streams"]["upper_face"])}
            h_other = model.encode_streams(other, b["pad_mask"])
            model.stream_override = None
            s = model.stream_names.index("upper_face")
            for k in range(5):
                blk = slice(k * T, (k + 1) * T)
                if k != s:
                    assert torch.equal(h[:, blk], base[:, blk]), (kind, k)      # other streams untouched
            ab = h[:, s * T:(s + 1) * T].float()
            if kind == "zero":
                assert ab.abs().max() == 0
            elif kind == "mean":
                assert torch.allclose(ab, mean.to(ab.dtype).expand_as(ab), atol=1e-3)
            else:                      # hidden: placeholder only, independent of the stream's own input
                assert torch.allclose(ab, h_other[:, s * T:(s + 1) * T].float(), atol=1e-5)
                assert not torch.allclose(ab, base[:, s * T:(s + 1) * T].float(), atol=1e-5)


def test_stream_ablation_tool(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    import stream_ablation
    caps = {0: "is it ok?", 1: "i do not know", 2: "yes", 3: "where is it?", 4: "no way", 5: "hello there"}
    run = _shubert_streams_run(tmp_path, monkeypatch, caps)
    out = tmp_path / "i1"
    stream_ablation.main(["--ckpt-dir", str(run), "--checkpoint", "checkpoint_last.pt",
                          "--test-manifest", str(tmp_path / "valid.jsonl"),
                          "--train-manifest", str(tmp_path / "train.jsonl"), "--feat-root", str(tmp_path / "feat"),
                          "--streams", "upper_face", "mouth", "--max-tokens", "400", "--progress-seconds", "0",
                          "--out-dir", str(out)])
    summ = json.loads((out / "summary.json").read_text())
    assert summ["subsets"] == {"all": 6, "question": 2, "negation": 2}
    conds = [r["condition"] for r in summ["results"]]
    assert conds == ["baseline"] + [f"{s}_{k}" for s in ("upper_face", "mouth") for k in ("zero", "mean", "resample", "hidden")]
    assert all("d_nll" in r["all"] for r in summ["results"][1:])
    # resumable: a second run reuses every condition
    stream_ablation.main(["--ckpt-dir", str(run), "--checkpoint", "checkpoint_last.pt",
                          "--test-manifest", str(tmp_path / "valid.jsonl"),
                          "--train-manifest", str(tmp_path / "train.jsonl"), "--feat-root", str(tmp_path / "feat"),
                          "--streams", "upper_face", "mouth", "--max-tokens", "400", "--progress-seconds", "0",
                          "--out-dir", str(out)])
    assert capsys.readouterr().out.count("done before, skipped") == 9
    # resample: the stream comes from a clip of another video, at this clip's length
    from llm_slt.train import make_dataset
    ds = make_dataset(json.loads((run / "train_args.json").read_text()), str(tmp_path / "valid.jsonl"))
    d = stream_ablation.donors(ds, 0)
    assert all(ds.items[i]["id"][:11] != ds.items[int(d[i])]["id"][:11] for i in range(len(ds)))
    rs = stream_ablation.ResampledStream(ds, "mouth", d)
    for i in range(len(ds)):
        assert rs[i]["streams"]["mouth"].shape == ds[i]["streams"]["mouth"].shape
        assert torch.equal(rs[i]["streams"]["left"], ds[i]["streams"]["left"])


def test_echo_reproduction_options(tmp_path, monkeypatch):
    import math as _m
    import torch.nn as nn
    from llm_slt.encoders import Projector
    from llm_slt.train import main
    p = Projector(32, 16, "echo", dropout=0.1)
    assert [type(m) for m in p.net] == [nn.LayerNorm, nn.Linear, nn.GELU, nn.Dropout, nn.Linear]
    assert p.net[3].p == 0.1 and p.norm is None
    args = _setup(tmp_path, monkeypatch)
    seen = {}
    real_adamw = torch.optim.AdamW

    def spy(groups, **kw):
        seen["groups"] = groups
        return real_adamw(groups, **kw)
    monkeypatch.setattr(torch.optim, "AdamW", spy)
    main(args + ["--max-tokens", "400", "--epochs", "2", "--warmup-steps", "2", "--lr", "1.0", "--lora-lr", "1.0",
                 "--projector", "echo", "--lora-targets", "q_proj", "v_proj", "--weight-decay", "0.1",
                 "--no-decay-1d", "--total-steps", "40", "--max-sentences", "2",
                 "--progress-seconds", "0", "--log-every", "1"])
    run = tmp_path / "run"
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["projector"] == "echo" and cfg["lora_targets"] == ["q_proj", "v_proj"]
    sd = torch.load(run / "checkpoint_last.pt")
    lora = {k.split(".lora_")[0].rsplit(".", 1)[-1] for k in sd if ".lora_" in k}
    assert lora == {"q_proj", "v_proj"}
    # weight decay only on weight matrices (not biases, norm weights)
    for g in seen["groups"]:
        assert all(p.ndim >= 2 for p in g["params"]) if g.get("weight_decay", 0.1) else all(p.ndim < 2 for p in g["params"])
    assert any(g.get("weight_decay") == 0.0 for g in seen["groups"])
    # batches: at most 2 clips (6 clips -> at least 3 batches per epoch); cosine ends at step 40, not at --epochs
    recs = [json.loads(l) for l in (run / "train_log.jsonl").read_text().splitlines() if '"lr"' in l]
    assert len(recs) >= 6
    for k, r in enumerate(recs, start=1):
        expect = (k + 1) / 2 if k < 2 else 0.5 * (1 + _m.cos(_m.pi * (k - 2) / 38))
        assert abs(r["lr"] - expect) < 1e-9, (k, r["lr"], expect)
