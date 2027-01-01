"""I1: stream ablations. How much does each articulator stream contribute to the translation?

For a trained separate-streams model (input_type shubert_streams), one stream at a time is replaced at the
LLM input (the stream's tokens after its projector; the other four streams stay real), and the test set is
translated and scored again:
    zero      the stream's tokens set to 0
    mean      the stream's mean LLM-input token over the training set (one vector for all frames)
    resample  the stream taken from another test clip (another video), resampled to this clip's frame count
              (nearest frame, so raw body_posture values are never mixed); the other streams stay this clip's
    hidden    control: the stream's SHuBERT pass with ALL four SHuBERT slots hidden by its placeholder, i.e.
              what SHuBERT outputs from the placeholder alone (separates what the real stream adds from
              what SHuBERT fills in by itself)
Measured on all clips and on two subsets labelled from the reference captions: questions ("?") and negation
(negation words). Per condition: BLEU and chrF (decoding as given: default greedy with the LLM's own limit) and
the teacher-forced nll_loss per caption token. Differences are against the unablated model on the same clips.

    conda activate signllm310
    PYTHONPATH=$HOME/SHuBERT/fairseq python tools/stream_ablation.py \\
        --ckpt-dir checkpoints/llm/qwen3_shubertft_s2 --checkpoint checkpoint_best.pt \\
        --test-manifest data/llm/openasl_official/test.jsonl --train-manifest data/llm/openasl_official/train.jsonl \\
        --feat-root /mnt/pub2/features/SL/openasl --out-dir checkpoints/llm/qwen3_shubertft_s2/i1_stream_ablation

Resumable: a condition whose result file exists is skipped (delete it to redo).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NEGATION = re.compile(r"\b(not|no|never|nobody|nothing|none|neither|nor|cannot|n't|can't|won't|don't|doesn't|"
                      r"didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|shouldn't|wouldn't|couldn't)\b")


def subsets(refs):
    q = [i for i, r in enumerate(refs) if "?" in r]
    n = [i for i, r in enumerate(refs) if NEGATION.search(r.lower())]
    return {"all": list(range(len(refs))), "question": q, "negation": n}


def donors(ds, seed):
    """For each clip, another clip from a different video (deterministic)."""
    rng = np.random.default_rng(seed)
    vid = [it["id"][:11] for it in ds.items]
    n = len(vid)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        for _ in range(1000):
            j = int(rng.integers(n))
            if j != i and vid[j] != vid[i]:
                break
        out[i] = j
    return out


class ResampledStream:
    """The dataset with one stream taken from donor[i], resampled (nearest frame) to clip i's frame count."""

    def __init__(self, ds, stream, donor):
        self.ds, self.stream, self.donor = ds, stream, donor
        self.items, self.frames = ds.items, ds.frames

    def __len__(self):
        return len(self.ds)

    def num_frames(self, i):
        return self.ds.num_frames(i)

    def __getitem__(self, i):
        x = self.ds[i]
        d = self.ds[int(self.donor[i])]["streams"][self.stream]
        T = x["streams"][self.stream].shape[0]
        idx = torch.from_numpy(np.rint(np.linspace(0, d.shape[0] - 1, T)).astype(np.int64))
        return {**x, "streams": {**x["streams"], self.stream: d[idx]}}


class View:
    """Clips idx of a dataset, as a dataset (captions and streams stay together)."""

    def __init__(self, ds, idx):
        self.ds, self.idx = ds, list(idx)
        self.items = [ds.items[j] for j in self.idx]
        self.frames = [ds.num_frames(j) for j in self.idx]

    def __len__(self):
        return len(self.idx)

    def num_frames(self, i):
        return self.frames[i]

    def __getitem__(self, i):
        return self.ds[self.idx[i]]


@torch.no_grad()
def stream_means(model, ds, device, max_tokens, progress_seconds=30.0):
    """Mean LLM-input token per stream over all frames of ds (no ablation)."""
    from llm_slt.data import DynamicBatchSampler, collate
    from llm_slt.train import to_device
    names = model.stream_names
    S = len(names)
    sizes = [S * ds.num_frames(i) for i in range(len(ds))]
    sampler = DynamicBatchSampler(sizes, max(max(sizes), max_tokens), shuffle=False)
    dl = DataLoader(Subset(ds, list(range(len(ds)))), batch_sampler=sampler, num_workers=4,
                    collate_fn=partial(collate, stream_names=names))
    sums = {n: None for n in names}
    count = 0
    t0 = t_print = time.time()
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    for k, batch in enumerate(dl, 1):
        batch = to_device(batch, device)
        with autocast:
            h = model.encode_streams(batch["streams"], batch["pad_mask"]).float()
        B, T = batch["pad_mask"].shape
        real = ~batch["pad_mask"]
        for s, n in enumerate(names):
            v = h[:, s * T:(s + 1) * T][real].sum(0)
            sums[n] = v if sums[n] is None else sums[n] + v
        count += int(real.sum())
        if time.time() - t_print >= progress_seconds or k == len(sampler):
            t_print = time.time()
            print(f"[means] {k}/{len(sampler)} batches, ~{(t_print - t0) / k * (len(sampler) - k) / 60:.1f} min left",
                  flush=True)
    return {n: (sums[n] / count).cpu() for n in names}


def main(argv=None):
    from llm_slt.evaluate import load_weights, score, translate, valid_losses
    from llm_slt.model import SignLLM, SignLLMConfig
    from llm_slt.train import make_dataset
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--checkpoint", default="checkpoint_best.pt")
    p.add_argument("--test-manifest", required=True)
    p.add_argument("--train-manifest", required=True, help="for the mean ablation (all its clips)")
    p.add_argument("--feat-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--streams", nargs="*", default=None, help="default: all streams")
    p.add_argument("--kinds", nargs="*", default=["zero", "mean", "resample", "hidden"])
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=None, help="default: the LLM's own setting")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--seed", type=int, default=0, help="donor choice for resample")
    p.add_argument("--progress-seconds", type=float, default=30)
    args = p.parse_args(argv)

    with open(os.path.join(args.ckpt_dir, "train_args.json")) as f:
        targs = json.load(f)
    cfg = SignLLMConfig.load(os.path.join(args.ckpt_dir, "config.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLLM(cfg)
    model.load_trainable_state_dict(load_weights(os.path.join(args.ckpt_dir, args.checkpoint)))
    model.to(device).eval()
    os.makedirs(args.out_dir, exist_ok=True)
    mk = lambda m, tag: make_dataset({**targs, "feat_root": args.feat_root}, m,
                                     excluded_path=os.path.join(args.out_dir, f"excluded_{tag}.txt"))
    test = mk(args.test_manifest, "test")
    refs = [it["text"] for it in test.items]
    sub = subsets(refs)
    print("subsets:", {k: len(v) for k, v in sub.items()}, flush=True)
    streams = args.streams or list(model.stream_names)
    ls = targs.get("label_smoothing", 0.0)
    donor = donors(test, args.seed)

    means_path = os.path.join(args.out_dir, "stream_means.pt")
    if "mean" in args.kinds:
        if os.path.exists(means_path):
            means = torch.load(means_path)
        else:
            means = stream_means(model, mk(args.train_manifest, "train"), device, args.max_tokens, args.progress_seconds)
            torch.save(means, means_path)

    def run(tag, ds):
        path = os.path.join(args.out_dir, f"{tag}.json")
        if os.path.exists(path):
            print(f"[{tag}] done before, skipped", flush=True)
            return json.load(open(path))
        hyps, r, _ = translate(model, ds, device, max_tokens=args.max_tokens, num_beams=args.beam,
                               max_new_tokens=args.max_new_tokens, progress_seconds=args.progress_seconds,
                               label=f"decode {tag}")
        res = {"condition": tag}
        for name, idx in sub.items():
            if not idx:
                continue
            m = score([hyps[i] for i in idx], [r[i] for i in idx])
            losses = valid_losses(model, View(ds, idx), np.arange(len(idx)), device, args.max_tokens, ls,
                                  progress_seconds=args.progress_seconds, label=f"loss {tag} {name}")
            res[name] = {"clips": len(idx), "bleu": m["bleu"], "chrf": m["chrf"], "nll_loss": losses["nll_loss"]}
        with open(os.path.join(args.out_dir, f"{tag}.hyp.txt"), "w") as f:
            f.write("\n".join(hyps) + "\n")
        json.dump(res, open(path, "w"), indent=2)
        print(json.dumps(res), flush=True)
        return res

    model.stream_override = None
    base = run("baseline", test)
    results = [base]
    for stream in streams:
        for kind in args.kinds:
            if kind == "resample":
                model.stream_override = None
                results.append(run(f"{stream}_resample", ResampledStream(test, stream, donor)))
            else:
                model.stream_override = {"stream": stream, "kind": kind,
                                         **({"mean": means[stream]} if kind == "mean" else {})}
                results.append(run(f"{stream}_{kind}", test))
            model.stream_override = None

    table = []
    for r in results:
        row = {"condition": r["condition"]}
        for name in sub:
            if name in r:
                row[name] = {k: r[name][k] for k in ("bleu", "chrf", "nll_loss")}
                if r is not base:
                    row[name].update({"d_bleu": round(r[name]["bleu"] - base[name]["bleu"], 2),
                                      "d_chrf": round(r[name]["chrf"] - base[name]["chrf"], 2),
                                      "d_nll": round(r[name]["nll_loss"] - base[name]["nll_loss"], 4)})
        table.append(row)
    summary = {"checkpoint": os.path.join(args.ckpt_dir, args.checkpoint), "test_manifest": args.test_manifest,
               "beam": args.beam, "max_new_tokens": args.max_new_tokens or model.default_max_new_tokens(),
               "subsets": {k: len(v) for k, v in sub.items()}, "results": table}
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
