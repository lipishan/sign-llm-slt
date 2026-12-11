"""Translate a manifest with a trained SignLLM and score it (BLEU-4, chrF via sacrebleu).

Also supports single-stream ablations at the input:
    --ablate-stream face --ablation zero       (zero ablation)
    --ablate-stream face --ablation resample   (resample ablation: the stream is
                                                taken from another clip in the batch)

Example:
    python -m llm_slt.evaluate --ckpt-dir checkpoints/qwen_A --manifest data/llm/openasl/test.jsonl \
        --feat-root /path/to/npz --beam 5 --out checkpoints/qwen_A/test
"""
from __future__ import annotations

import argparse
import json
import os
from functools import partial
from typing import List, Optional

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .data import DynamicBatchSampler, collate


def score(hyps: List[str], refs: List[str]) -> dict:
    """sacreBLEU BLEU-4 (13a tokenizer, case-sensitive: as SHuBERT) and chrF, with their signatures."""
    import sacrebleu
    bleu, chrf = sacrebleu.metrics.BLEU(), sacrebleu.metrics.CHRF()
    b, c = bleu.corpus_score(hyps, [refs]), chrf.corpus_score(hyps, [refs])
    return {"bleu": round(b.score, 2), "chrf": round(c.score, 2),
            "length_ratio": round(b.sys_len / max(1, b.ref_len), 3), "brevity_penalty": round(b.bp, 3),
            "bleu_signature": str(bleu.get_signature()), "chrf_signature": str(chrf.get_signature())}


class _CaptionWithVideo(Dataset):
    """Clip i's id and caption with clip donor[i]'s streams (donor[i] = i: the real pairing)."""

    def __init__(self, ds, donor):
        self.ds, self.donor = ds, donor

    def __len__(self):
        return len(self.donor)

    def __getitem__(self, i):
        it = self.ds.items[i]
        return {"id": it["id"], "text": it["text"], "streams": self.ds[int(self.donor[i])]["streams"]}


@torch.no_grad()
def valid_losses(model, ds, donor, device, max_tokens, label_smoothing, num_workers=0,
                 progress_seconds=30.0, label="validation loss"):
    """Teacher-forced loss per caption token over clips 0..len(donor)-1, each caption with the streams of
    clip donor[i] (np.arange(n) = real videos). Returns nll_loss (no smoothing, as fairseq), loss (with
    the training label smoothing) and perplexity."""
    import math
    import time
    from .train import to_device
    was_training = model.training
    model.eval()
    S = len(model.stream_names)
    sizes = [S * ds.num_frames(int(d)) for d in donor]
    sampler = DynamicBatchSampler(sizes, max(max(sizes), max_tokens), shuffle=False)
    dl = DataLoader(_CaptionWithVideo(ds, donor), batch_sampler=sampler, num_workers=num_workers,
                    collate_fn=partial(collate, stream_names=model.stream_names))
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    tot_loss = tot_nll = 0.0
    tot_tok = n_clips = 0
    t0 = t_print = time.time()
    for k, batch in enumerate(dl, 1):
        with autocast:
            out = model(to_device(batch, device), label_smoothing=label_smoothing)
        n = out["ntokens"]
        tot_loss += out["loss"].item() * n
        tot_nll += out["nll_loss"].item() * n
        tot_tok += n
        n_clips += len(batch["ids"])
        if time.time() - t_print >= progress_seconds or k == len(sampler):
            t_print = time.time()
            el = t_print - t0
            print(f"[{label}] {n_clips}/{len(donor)} clips ({k}/{len(sampler)} batches)  "
                  f"nll_loss so far {tot_nll / tot_tok:.4f}  ~{el / k * (len(sampler) - k) / 60:.1f} min left",
                  flush=True)
    model.train(was_training)
    nll = tot_nll / tot_tok
    return {"nll_loss": round(nll, 4), "loss": round(tot_loss / tot_tok, 4), "perplexity": round(math.exp(nll), 2),
            "clips": n_clips, "caption_tokens": tot_tok}


def ablate(batch: dict, stream: Optional[str], mode: str, generator: torch.Generator) -> dict:
    if stream is None:
        return batch
    x = batch["streams"][stream]
    if mode == "zero":
        new = torch.zeros_like(x)
    elif mode == "resample":
        B = x.shape[0]
        perm = torch.randperm(B, generator=generator) if B > 1 else torch.arange(B)
        if B > 1:  # derangement: no clip keeps its own stream
            while (perm == torch.arange(B)).any():
                perm = torch.randperm(B, generator=generator)
        new = x[perm]
        # Keep each clip's own length: donor frames beyond the donor's length are zero.
        new = new.masked_fill(batch["pad_mask"][perm][..., None], 0.0)
    else:
        raise ValueError(mode)
    return {**batch, "streams": {**batch["streams"], stream: new}}


@torch.no_grad()
def translate(model, dataset, device, max_tokens=16384, num_beams=1, max_new_tokens=None,
              max_samples=0, ablate_stream=None, ablation="zero", seed=0, decoder="hf",
              progress_seconds=30, label="translate", return_lengths=False, return_token_ids=False):
    """Returns hypotheses, references and ids in manifest order (and, with return_lengths, the
    number of generated tokens per clip and the length limit used). decoder="hf": Hugging Face
    generate() (default); "own": our decoding loop (same rules). Batches by token budget;
    beam search uses max_tokens / num_beams."""
    import time
    from .train import to_device
    n = min(len(dataset), max_samples) if max_samples else len(dataset)
    indices = list(range(n))
    S = len(model.stream_names)
    sizes = [S * dataset.num_frames(i) for i in indices]
    budget = max(max(sizes), max_tokens // max(1, num_beams))      # a clip always fits alone
    sampler = DynamicBatchSampler(sizes, budget, shuffle=False)
    dl = DataLoader(Subset(dataset, indices), batch_sampler=sampler,
                    collate_fn=partial(collate, stream_names=model.stream_names))
    g = torch.Generator().manual_seed(seed)
    out = {}
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    gen = model.generate if decoder == "hf" else model.generate_own
    t0 = t_print = time.time()
    for k, batch in enumerate(dl, 1):
        batch = ablate(batch, ablate_stream, ablation, g)
        with autocast:
            tok = gen(to_device(batch, device), num_beams=num_beams, max_new_tokens=max_new_tokens, return_ids=True)
        for i, t, r in zip(batch["ids"], tok, batch["texts"]):
            out[i] = (model.tokenizer.decode(t, skip_special_tokens=True).strip(), r, len(t), list(t))
        if time.time() - t_print >= progress_seconds or k == len(sampler):
            t_print = time.time()
            el = t_print - t0
            print(f"[{label}] {len(out)}/{n} clips ({k}/{len(sampler)} batches), "
                  f"~{el / k * (len(sampler) - k) / 60:.1f} min left", flush=True)
    ids = [dataset.items[i]["id"] for i in indices]
    hyps, refs = [out[i][0] for i in ids], [out[i][1] for i in ids]
    if return_token_ids:                                   # generated tokens per clip (end token cut off)
        return hyps, refs, ids, [out[i][3] for i in ids]
    if return_lengths:
        limit = max_new_tokens if max_new_tokens is not None else model.default_max_new_tokens()
        return hyps, refs, ids, [out[i][2] for i in ids], limit
    return hyps, refs, ids


def load_weights(path: str) -> dict:
    """A trainable-weights file (checkpoint_last/best.pt), or the 'model' part of checkpoint_resume.pt."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd["model"] if isinstance(sd, dict) and "model" in sd and "opt" in sd else sd


def length_stats(hyps: List[str], refs: List[str], n_tokens: List[int], limit: int) -> dict:
    """Did the model learn to stop? Share of outputs that reached the length limit without the end
    token, and mean output / reference length in words."""
    return {"hit_length_limit": round(sum(n >= limit for n in n_tokens) / max(1, len(n_tokens)), 4),
            "mean_output_words": round(sum(len(h.split()) for h in hyps) / max(1, len(hyps)), 2),
            "mean_reference_words": round(sum(len(r.split()) for r in refs) / max(1, len(refs)), 2),
            "max_new_tokens": limit}


def main(argv=None):
    from .model import SignLLM, SignLLMConfig
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--checkpoint", default="checkpoint_best.pt")
    p.add_argument("--manifest", required=True)
    p.add_argument("--feat-root", required=True)
    p.add_argument("--face-root", default=None, help="default: the --face-root used in training")
    p.add_argument("--smplx-root", default=None, help="default: the --smplx-root used in training")
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=16384, help="token budget per batch (divided by --beam)")
    p.add_argument("--max-new-tokens", type=int, default=None, help="default: the LLM's own generation setting")
    p.add_argument("--decoder", choices=["hf", "own"], default="hf",
                   help="hf: Hugging Face generate() (default); own: our decoding loop (same rules)")
    p.add_argument("--ablate-stream", default=None)
    p.add_argument("--ablation", choices=["zero", "resample"], default="zero")
    p.add_argument("--out", required=True, help="output prefix: writes <out>.hyp.txt and <out>.metrics.json")
    args = p.parse_args(argv)

    with open(os.path.join(args.ckpt_dir, "train_args.json")) as f:
        targs = json.load(f)
    cfg = SignLLMConfig.load(os.path.join(args.ckpt_dir, "config.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLLM(cfg)
    model.load_trainable_state_dict(torch.load(os.path.join(args.ckpt_dir, args.checkpoint), map_location="cpu"))
    model.to(device).eval()
    from .train import make_dataset
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ds = make_dataset({**targs, "feat_root": args.feat_root,
                       "face_root": args.face_root or targs.get("face_root"),
                       "smplx_root": args.smplx_root or targs.get("smplx_root")}, args.manifest,
                      excluded_path=args.out + ".excluded.txt")
    hyps, refs, ids, ntok, limit = translate(model, ds, device, max_tokens=args.max_tokens, num_beams=args.beam,
                                             max_new_tokens=args.max_new_tokens, ablate_stream=args.ablate_stream,
                                             ablation=args.ablation, decoder=args.decoder, return_lengths=True)
    metrics = {**score(hyps, refs), **length_stats(hyps, refs, ntok, limit), "beam": args.beam, "decoder": args.decoder, "ablate_stream": args.ablate_stream,
               "ablation": args.ablation if args.ablate_stream else None, "n": len(hyps)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".hyp.txt", "w") as f:
        f.write("\n".join(f"{i}\t{h}" for i, h in zip(ids, hyps)) + "\n")
    with open(args.out + ".metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
