"""Train SignLLM (Option A: --fusion block_diagonal, Option C: --fusion full).

Example:
    python -m llm_slt.train --train-manifest data/llm/openasl/train.jsonl \
        --valid-manifest data/llm/openasl/valid.jsonl --feat-root /path/to/npz \
        --llm Qwen/Qwen3-1.7B-Base --fusion block_diagonal --save-dir checkpoints/qwen_A
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import DynamicBatchSampler, SignFeatureDataset, SignPoseDataset, SignShubertDataset, collate
from .evaluate import length_stats, score, translate, valid_losses
from .model import SignLLM, SignLLMConfig


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--train-manifest", required=True)
    d.add_argument("--valid-manifest", required=True)
    d.add_argument("--feat-root", required=True, help="pose .npz folder, or extract_features.py output with --input-type features")
    d.add_argument("--input-type", choices=["pose", "features", "shubert", "shubert_streams"], default="pose",
                   help="pose: SMPL-X + landmarks; features: frozen DINO streams from tools/extract_features.py; "
                        "shubert: SHuBERT's output features from tools/shubert_inference.py (diagnostic baseline); "
                        "shubert_streams: our feature files through SHuBERT's pretrained transformer, one stream "
                        "at a time (the others hidden by its placeholder), frozen")
    d.add_argument("--body-source", choices=["body_posture", "smplx"], default="body_posture",
                   help="body stream with --input-type features: SHuBERT body_posture (in the feature files) or SMPL-X")
    d.add_argument("--smplx-root", default=None, help="SMPL-X .npz folder for --body-source smplx")
    d.add_argument("--face-root", default=None,
                   help="folder of RTMPose .pkl face landmarks (YouTube-ASL); default: face_pose in the .npz")
    d.add_argument("--split-face", action=argparse.BooleanOptionalAction, default=True)
    d.add_argument("--face-norm", choices=["none", "similarity"], default="similarity")
    d.add_argument("--frame-stride", type=int, default=1, help="--input-type pose only; features use every frame")
    d.add_argument("--num-workers", type=int, default=4)
    m = p.add_argument_group("model")
    m.add_argument("--llm", default="Qwen/Qwen3-1.7B-Base")
    m.add_argument("--fusion", choices=["block_diagonal", "full"], default="block_diagonal")
    m.add_argument("--stream-attn", choices=["bidirectional", "causal"], default="bidirectional")
    m.add_argument("--enc-dim", type=int, default=1024)
    m.add_argument("--enc-layers", type=int, default=6, help="0 = no temporal encoder (input -> projector)")
    m.add_argument("--projector", choices=["mlp", "linear", "echo"], default="mlp",
                   help="mlp: two-layer MLP (main model); linear: one linear layer, as SHuBERT (SHuBERT baseline); "
                        "echo: ECHO's adapter, LayerNorm -> Linear -> GELU -> Dropout(--dropout) -> Linear")
    m.add_argument("--projector-norm", action="store_true",
                   help="RMSNorm on the projector output, scale starting at the LLM's mean word-embedding norm")
    m.add_argument("--shubert-checkpoint", default="",
                   help="--input-type shubert_streams: SHuBERT's checkpoint (needs their fairseq on PYTHONPATH)")
    m.add_argument("--shubert-trainable", action="store_true",
                   help="shubert_streams: fine-tune SHuBERT (one shared model, run once per stream) at --shubert-lr")
    m.add_argument("--shubert-lr", type=float, default=5e-5, help="SHuBERT's learning rate (paper: 5e-5)")
    m.add_argument("--shubert-face", choices=["split", "full", "joint"], default="split",
                   help="shubert_streams: split = upper face and mouth each in SHuBERT's face slot (5 streams); "
                        "full = SHuBERT's full-face features (4 streams); joint = control A: all four in ONE SHuBERT "
                        "pass (its normal use), one LLM stream")
    m.add_argument("--shubert-layers", type=int, default=12, help="--input-type shubert: layers in the files")
    m.add_argument("--enc-heads", type=int, default=8)
    m.add_argument("--enc-ffn", type=int, default=2048)
    m.add_argument("--dropout", type=float, default=0.1)
    m.add_argument("--full-finetune", action="store_true", help="ablation: train all LLM weights instead of LoRA")
    m.add_argument("--align-stage", action="store_true",
                   help="alignment stage: LLM frozen, no LoRA; trains only encoders, projectors and stream-type "
                        "embeddings (as LLaVA's first stage). Continue with LoRA via --init-from this run's checkpoint")
    m.add_argument("--lora-r", type=int, default=16)
    m.add_argument("--lora-alpha", type=int, default=32)
    m.add_argument("--lora-targets", nargs="+", default=None,
                   help="LLM modules with LoRA (default: attention and feed-forward, q k v o gate up down); "
                        "ECHO: q_proj k_proj v_proj o_proj")
    m.add_argument("--prompt", default=SignLLMConfig.prompt)
    m.add_argument("--torch-dtype", choices=["bfloat16", "float32"], default="bfloat16",
                   help="LLM weight dtype (bfloat16 on GPU; float32 for CPU smoke tests)")
    o = p.add_argument_group("optimization")
    o.add_argument("--max-tokens", type=int, required=True,
                   help="token budget per batch (fairseq-style dynamic batching): batch size x largest clip size, "
                        "size = streams x frames + prompt + caption tokens. Set it from --timing-run")
    o.add_argument("--max-sentences", type=int, default=None, help="optional cap on clips per batch")
    o.add_argument("--grad-accum", type=int, default=1)
    o.add_argument("--epochs", type=int, default=10)
    o.add_argument("--lr", type=float, default=3e-4, help="encoders, projectors, stream-type embeddings")
    o.add_argument("--lora-lr", type=float, default=2e-4)
    o.add_argument("--weight-decay", type=float, default=0.01)
    o.add_argument("--no-decay-1d", action="store_true",
                   help="no weight decay on 1-D parameters (biases, norm weights) and the layer-mix weights, "
                        "as Hugging Face's trainer and ECHO; default: weight decay on every parameter")
    o.add_argument("--total-steps", type=int, default=0,
                   help="cosine: decay to 0 at this step (SHuBERT paper / ECHO: 250000); 0 = at the end of --epochs. "
                        "Training still stops at --epochs or by --patience")
    o.add_argument("--warmup-steps", type=int, default=1000)
    o.add_argument("--lr-scheduler", choices=["cosine", "inverse_sqrt"], default="cosine",
                   help="cosine: linear warmup, then cosine decay to 0 over --epochs; inverse_sqrt: fairseq's "
                        "translation recipe, linear warmup, then lr * sqrt(warmup / step) (no planned end)")
    o.add_argument("--patience", type=int, default=0,
                   help="as fairseq --patience: stop if the --best-metric has not improved for this many "
                        "consecutive validations (0 = off); --epochs is then the upper limit")
    o.add_argument("--label-smoothing", type=float, default=0.1)
    o.add_argument("--clip-norm", type=float, default=1.0)
    o.add_argument("--gradient-checkpointing", action="store_true")
    o.add_argument("--seed", type=int, default=1)
    e = p.add_argument_group("evaluation and saving")
    e.add_argument("--save-dir", required=True)
    e.add_argument("--resume", action="store_true",
                   help="continue the run in --save-dir exactly where its last full checkpoint stopped (weights, "
                        "optimizer, learning-rate schedule, position in the epoch, random state)")
    e.add_argument("--save-every-steps", type=int, default=2000,
                   help="save a full checkpoint for --resume every this many optimizer steps (and at each epoch end)")
    e.add_argument("--stop-after-steps", type=int, default=0, help="stop after this many steps (testing resume)")
    e.add_argument("--init-from", default=None,
                   help="trainable weights to start from (e.g. stage 1 checkpoint_best.pt); same model settings needed")
    e.add_argument("--eval-every", type=int, default=0, help="steps between evaluations (0 = once per epoch)")
    e.add_argument("--eval-beam", type=int, default=1)
    e.add_argument("--eval-bleu-epochs", type=int, nargs="*", default=[],
                   help="BLEU only after these epochs (1-based, e.g. 3 5); overrides --eval-bleu-every. "
                        "The validation loss is computed after every epoch")
    e.add_argument("--best-metric", choices=["bleu", "loss"], default="bleu",
                   help="checkpoint_best.pt: highest validation BLEU, or lowest validation nll_loss (fairseq default)")
    e.add_argument("--eval-bleu-every", type=int, default=1,
                   help="BLEU (generation) at every Nth validation and the last (0 = never during training); "
                        "validation loss is computed every time")
    e.add_argument("--eval-max-samples", type=int, default=0, help="0 = the whole validation set")
    e.add_argument("--eval-max-new-tokens", type=int, default=None,
                   help="default: the LLM's own generation setting (Qwen3: 2048)")
    e.add_argument("--log-every", type=int, default=50)
    e.add_argument("--progress-seconds", type=float, default=30, help="print a progress line at least this often")
    e.add_argument("--timing-run", type=int, default=0,
                   help="run this many optimizer steps on the largest batches first (longest clips), print speed "
                        "and peak GPU memory, then stop; no checkpoint is saved")
    return p.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clip_sizes(model, ds) -> list:
    """Tokens each clip puts in the LLM: streams x frames + prompt + caption (+ end token)."""
    texts = [" " + it["text"].strip() for it in ds.items]
    n_text = [len(x) for x in model.tokenizer(texts, add_special_tokens=False)["input_ids"]]
    S, P = len(model.stream_names), len(model.prompt_ids) + (model.bos_id is not None)
    return [S * ds.num_frames(i) + P + n_text[i] + 1 for i in range(len(ds))]


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = SignLLMConfig(llm_name=args.llm, fusion=args.fusion, stream_attn=args.stream_attn,
                        split_face=args.split_face, input_type=args.input_type, body_source=args.body_source,
                        shubert_layers=args.shubert_layers, projector=args.projector,
                        projector_norm=args.projector_norm,
                        shubert_checkpoint=args.shubert_checkpoint,
                        shubert_trainable=args.shubert_trainable,
                        shubert_grad_ckpt=bool(args.gradient_checkpointing), shubert_face=args.shubert_face,
                        enc_dim=args.enc_dim, enc_layers=args.enc_layers, enc_heads=args.enc_heads,
                        enc_ffn=args.enc_ffn, dropout=args.dropout, prompt=args.prompt,
                        lora_r=args.lora_r, lora_alpha=args.lora_alpha, full_finetune=args.full_finetune,
                        **({"lora_targets": list(args.lora_targets)} if args.lora_targets else {}),
                        use_lora=not args.align_stage,
                        torch_dtype=args.torch_dtype)
    if args.resume:
        check_resume_args(args)
    elif not args.timing_run:
        cfg.save(os.path.join(args.save_dir, "config.json"))
        with open(os.path.join(args.save_dir, "train_args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    print(f"loading {args.llm} ...", flush=True)
    model = SignLLM(cfg)
    if args.init_from:
        load_init(model, args.init_from)
    model = model.to(device)
    if args.gradient_checkpointing:
        model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_ds = make_dataset(args, args.train_manifest, os.path.join(args.save_dir, "excluded_train.txt"))
    valid_ds = make_dataset(args, args.valid_manifest, os.path.join(args.save_dir, "excluded_valid.txt"))
    sizes = clip_sizes(model, train_ds)
    sampler = DynamicBatchSampler(sizes, args.max_tokens, shuffle=True, seed=args.seed,
                                  max_sentences=args.max_sentences)
    print(f"train: {len(train_ds)} clips, {sum(sizes) / 1e6:.1f}M tokens per epoch, largest clip {max(sizes)} tokens; "
          f"{len(sampler)} batches with --max-tokens {args.max_tokens}", flush=True)
    if sampler.too_large:
        big = sorted(sampler.too_large, key=lambda i: -sizes[i])
        with open(os.path.join(args.save_dir, "too_large_for_max_tokens.txt"), "w") as f:
            f.write("".join(f"{train_ds.items[i]['id']}\t{sizes[i]}\n" for i in big))
        raise SystemExit(f"{len(big)} clips are larger than --max-tokens {args.max_tokens} (largest {sizes[big[0]]} "
                         f"tokens: {train_ds.items[big[0]]['id']}); list in {args.save_dir}/too_large_for_max_tokens.txt. "
                         "No clip is skipped: raise --max-tokens or decide what to do with them.")
    col = partial(collate, stream_names=model.stream_names)
    train_dl = DataLoader(train_ds, batch_sampler=sampler, collate_fn=col, num_workers=args.num_workers)

    llm_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("llm.")]
    shub_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("shubert.")]
    other = [p for n, p in model.named_parameters()
             if p.requires_grad and not n.startswith("llm.") and not n.startswith("shubert.")]
    groups = ([{"params": other, "lr": args.lr}] + ([{"params": llm_params, "lr": args.lora_lr}] if llm_params else [])
              + ([{"params": shub_params, "lr": args.shubert_lr}] if shub_params else []))
    if args.no_decay_1d:                              # split each group: decay on weight matrices only
        nd = {id(p) for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "layer_weights" in n)}
        split = []
        for g in groups:
            dec = [p for p in g["params"] if id(p) not in nd]
            no = [p for p in g["params"] if id(p) in nd]
            split += ([{**g, "params": dec}] if dec else []) + ([{**g, "params": no, "weight_decay": 0.0}] if no else [])
        groups = split
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    total = args.total_steps or math.ceil(len(sampler) / args.grad_accum) * args.epochs

    def lr_lambda(step):
        n = step + 1                                   # updates done after this step (fairseq num_updates)
        if step < args.warmup_steps:
            return n / args.warmup_steps
        if args.lr_scheduler == "inverse_sqrt":         # fairseq: decay_factor * n ** -0.5, continuous at warmup
            return (args.warmup_steps / n) ** 0.5
        frac = (step - args.warmup_steps) / max(1, total - args.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    n_llm = sum(p.numel() for p in llm_params)
    n_shub = sum(p.numel() for p in shub_params)
    print(f"trainable parameters: {(n_llm + n_shub + sum(p.numel() for p in other)) / 1e6:.1f}M "
          f"({'full LLM' if args.full_finetune else 'LLM frozen, no LoRA (alignment stage)' if args.align_stage else 'LoRA'} {n_llm / 1e6:.1f}M, encoders/projectors/stream types "
          f"{sum(p.numel() for p in other) / 1e6:.1f}M"
          + (f", SHuBERT {n_shub / 1e6:.1f}M at lr {args.shubert_lr:g}" if n_shub else "") + ")", flush=True)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    if args.timing_run:
        return timing_run(args, model, train_ds, sampler, sizes, col, opt, autocast, device, llm_params + other + shub_params)

    log = open(os.path.join(args.save_dir, "train_log.jsonl"), "a")
    best_bleu, best_loss, step, t0 = -1.0, float("inf"), 0, time.time()
    no_improve = [0]                                    # consecutive validations without improvement (--patience)
    start_epoch, start_batch, rng_state = 0, 0, None
    resume_path = os.path.join(args.save_dir, "checkpoint_resume.pt")
    if args.resume:
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(st["model"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        best_loss = st.get("best_loss", float("inf"))
        no_improve[0] = st.get("no_improve", 0)
        step, best_bleu, start_epoch, start_batch, rng_state = (st["step"], st["best_bleu"], st["epoch"],
                                                                st["batch_in_epoch"], st["rng"])
        print(f"resumed from {resume_path}: epoch {start_epoch + 1}, batch {start_batch}, step {step}, "
              f"best valid BLEU so far {best_bleu:.2f}", flush=True)

    def save_resume(epoch, batch_in_epoch):
        state = {"model": model.trainable_state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "step": step, "best_bleu": best_bleu, "best_loss": best_loss, "no_improve": no_improve[0], "epoch": epoch,
                 "batch_in_epoch": batch_in_epoch,
                 "rng": get_rng_state(), "args": vars(args)}
        torch.save(state, resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)          # never a half-written checkpoint

    n_valid = [0]

    def evaluate_and_save(tag, last=False, epoch_no=None):
        nonlocal best_bleu, best_loss
        model.eval()
        n_valid[0] += 1
        n = min(len(valid_ds), args.eval_max_samples) if args.eval_max_samples else len(valid_ds)
        metrics = valid_losses(model, valid_ds, np.arange(n), device, args.max_tokens, args.label_smoothing,
                               progress_seconds=args.progress_seconds, label=f"validation loss {tag}")
        if args.eval_bleu_epochs:
            do_bleu = epoch_no in args.eval_bleu_epochs
        elif args.eval_bleu_every == 0:                  # no BLEU during training (final evaluation separately)
            do_bleu = False
        else:
            do_bleu = last or args.eval_bleu_every <= 1 or n_valid[0] % args.eval_bleu_every == 0
        if do_bleu:
            hyps, refs, _, ntok, limit = translate(
                model, valid_ds, device, max_tokens=args.max_tokens, num_beams=args.eval_beam,
                max_new_tokens=args.eval_max_new_tokens, max_samples=args.eval_max_samples,
                progress_seconds=args.progress_seconds, label=f"validation {tag}", return_lengths=True)
            metrics = {**metrics, **score(hyps, refs), **length_stats(hyps, refs, ntok, limit)}
        model.train()
        rec = {"tag": tag, "step": step, **metrics}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        torch.save(model.trainable_state_dict(), os.path.join(args.save_dir, "checkpoint_last.pt"))
        if do_bleu:
            best_bleu = max(best_bleu, metrics["bleu"])
        better = (metrics["nll_loss"] < best_loss) if args.best_metric == "loss" else (do_bleu and metrics["bleu"] >= best_bleu)
        best_loss = min(best_loss, metrics["nll_loss"])
        if args.best_metric == "loss" or do_bleu:       # a validation that measured the metric
            no_improve[0] = 0 if better else no_improve[0] + 1
            if args.patience:
                print(f"[patience] {no_improve[0]}/{args.patience} validations without a better {args.best_metric}",
                      flush=True)
        if better:
            torch.save(model.trainable_state_dict(), os.path.join(args.save_dir, "checkpoint_best.pt"))
            print(f"checkpoint_best.pt <- {tag} (best validation {args.best_metric})", flush=True)
            if do_bleu:
                with open(os.path.join(args.save_dir, "valid_best_hyps.txt"), "w") as f:
                    f.write("\n".join(hyps) + "\n")
        if do_bleu:
            with open(os.path.join(args.save_dir, f"valid_hyps_{tag}.txt"), "w") as f:
                f.write("\n".join(hyps) + "\n")

    model.train()
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        first = start_batch if epoch == start_epoch else 0
        sampler.start = first                                   # skip the batches done before the resume
        n_batches, ep_tokens, t_ep, t_print = len(sampler.batches), 0, time.time(), time.time()
        it = iter(train_dl)
        if rng_state is not None:                               # after the loader is set up, as in the first run
            set_rng_state(rng_state)
            rng_state = None
        for i, batch in enumerate(it, start=first):
            batch = to_device(batch, device)
            with autocast:
                out = model(batch, label_smoothing=args.label_smoothing)
            (out["loss"] / args.grad_accum).backward()
            ep_tokens += int(batch["lengths"].sum()) * len(model.stream_names) + out["ntokens"]
            if (i + 1) % args.grad_accum == 0 or i + 1 == n_batches:
                torch.nn.utils.clip_grad_norm_(llm_params + other + shub_params, args.clip_norm)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    rec = {"epoch": epoch, "step": step, "loss": round(out["loss"].item(), 4),
                           "nll_loss": round(out["nll_loss"].item(), 4),
                           "lr": sched.get_last_lr()[0], "elapsed_min": round((time.time() - t0) / 60, 1)}
                    log.write(json.dumps(rec) + "\n"); log.flush()
                if args.eval_every and step % args.eval_every == 0:
                    evaluate_and_save(f"step{step}")
                    if args.patience and no_improve[0] >= args.patience:
                        save_resume(epoch, i + 1)
                        print(f"early stop at step {step}: no better validation {args.best_metric} for "
                              f"{args.patience} validations (--patience); best: checkpoint_best.pt", flush=True)
                        return
                if args.save_every_steps and step % args.save_every_steps == 0 and i + 1 < n_batches:
                    save_resume(epoch, i + 1)
                if args.stop_after_steps and step >= args.stop_after_steps:
                    save_resume(epoch, i + 1)
                    print(f"stopped after {step} steps (--stop-after-steps); continue with --resume", flush=True)
                    return
            if time.time() - t_print >= args.progress_seconds or i + 1 == n_batches:
                t_print = time.time()
                el = t_print - t_ep
                left = el / (i + 1 - first) * (n_batches - i - 1)
                print(f"[train] epoch {epoch + 1}/{args.epochs}  batch {i + 1}/{n_batches} ({100 * (i + 1) / n_batches:.1f}%)  "
                      f"step {step}  loss {out['loss'].item():.4f}  nll_loss {out['nll_loss'].item():.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                      f"{ep_tokens / max(el, 1e-9):.0f} tokens/s  epoch time left ~{left / 3600:.2f} h", flush=True)
        if not args.eval_every:
            evaluate_and_save(f"epoch{epoch}", last=epoch + 1 == args.epochs, epoch_no=epoch + 1)
        save_resume(epoch + 1, 0)
        if args.patience and no_improve[0] >= args.patience:
            print(f"early stop after epoch {epoch + 1}: no better validation {args.best_metric} for "
                  f"{args.patience} validations (--patience); best: checkpoint_best.pt", flush=True)
            break
    print(f"best valid BLEU: {best_bleu:.2f}; best valid nll_loss: {best_loss:.4f}")


def timing_run(args, model, ds, sampler, sizes, col, opt, autocast, device, params):
    """Largest batches first (they hold the longest clips): does the token budget fit, and how fast is it?"""
    batches = sorted(sampler.batches, key=lambda b: -max(sizes[i] for i in b))[: args.timing_run]
    longest = max(range(len(sizes)), key=lambda i: sizes[i])
    print(f"timing run: {len(batches)} batches, largest first; longest clip {ds.items[longest]['id']} "
          f"({ds.num_frames(longest)} frames, {sizes[longest]} tokens)", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    tok, t0 = 0, None
    for k, b in enumerate(batches, 1):
        batch = to_device(col([ds[i] for i in b]), device)
        ts = time.time()
        with autocast:
            out = model(batch, label_smoothing=args.label_smoothing)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(params, args.clip_norm)
        opt.step(); opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        n = int(batch["lengths"].sum()) * len(model.stream_names) + out["ntokens"]
        if k > 1:                                   # first step includes start-up costs
            t0 = t0 or ts
            tok += n
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0
        print(f"[timing] batch {k}/{len(batches)}: {len(b)} clips, largest {max(sizes[i] for i in b)} tokens, "
              f"{time.time() - ts:.2f}s, peak GPU memory {mem:.1f} GiB", flush=True)
    if t0:
        rate = tok / (time.time() - t0)
        print(f"[timing] {rate:.0f} tokens/s; one epoch ({sum(sizes) / 1e6:.1f}M tokens) ~{sum(sizes) / rate / 3600:.1f} h "
              f"(estimate from the largest batches)", flush=True)
    print("[timing] done; nothing saved", flush=True)


# arguments that may differ between a run and its --resume (paths, workers, printing); all others must match
RESUME_MAY_DIFFER = {"resume", "num_workers", "progress_seconds", "log_every", "stop_after_steps", "feat_root",
                     "smplx_root", "face_root", "train_manifest", "valid_manifest", "save_dir", "init_from",
                     "timing_run", "save_every_steps", "eval_max_samples", "eval_bleu_every",
                     "eval_bleu_epochs", "best_metric", "eval_max_new_tokens", "patience"}
# settings added after some runs started: a run saved without them used these values
ADDED_LATER = {"lr_scheduler": "cosine", "patience": 0, "shubert_trainable": False, "shubert_lr": 5e-5,
               "lora_targets": None, "no_decay_1d": False, "total_steps": 0}   # validation size: no effect on training


def check_resume_args(args):
    with open(os.path.join(args.save_dir, "train_args.json")) as f:
        old = json.load(f)
    diff = {k: (old.get(k, ADDED_LATER.get(k)), v) for k, v in vars(args).items()
            if k not in RESUME_MAY_DIFFER and old.get(k, ADDED_LATER.get(k)) != v}
    if diff:
        raise SystemExit("--resume needs the same training settings as the run being continued; different: "
                         + ", ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in diff.items()))


def get_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(st):
    random.setstate(st["python"]); np.random.set_state(st["numpy"]); torch.set_rng_state(st["torch"])
    if st["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def make_dataset(args, manifest, excluded_path=None):
    """Dataset for --input-type pose or features (also used by evaluate.py with train_args)."""
    get = (lambda k, d=None: args.get(k, d)) if isinstance(args, dict) else (lambda k, d=None: getattr(args, k, d))
    if get("input_type", "pose") == "shubert":
        return SignShubertDataset(manifest, get("feat_root"), excluded_path=excluded_path)
    if get("input_type", "pose") == "shubert_streams":
        return SignFeatureDataset(manifest, get("feat_root"), excluded_path=excluded_path,
                                  shubert_face=get("shubert_face", "split"))
    if get("input_type", "pose") == "features":
        return SignFeatureDataset(manifest, get("feat_root"), body_source=get("body_source", "body_posture"),
                                  smplx_root=get("smplx_root"), excluded_path=excluded_path)
    return SignPoseDataset(manifest, get("feat_root"), face_root=get("face_root"), split_face=get("split_face", True),
                           face_norm=get("face_norm", "none"), frame_stride=get("frame_stride", 1))


def load_init(model, path: str) -> None:
    """Start from another run's trainable weights (stage 1 -> stage 2; alignment stage -> LoRA training).
    LoRA weights missing from an alignment-stage checkpoint start fresh (LoRA starts as a no-op)."""
    sd = torch.load(path, map_location="cpu")
    model.load_trainable_state_dict(sd, allow_missing_lora=True)
    print(f"initialized {len(sd)} trainable tensors from {path}")


def to_device(batch: dict, device) -> dict:
    return {**batch,
            "streams": {k: v.to(device, non_blocking=True) for k, v in batch["streams"].items()},
            "lengths": batch["lengths"].to(device),
            "pad_mask": batch["pad_mask"].to(device)}


if __name__ == "__main__":
    main()
