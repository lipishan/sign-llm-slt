"""Check our decoding code before training (no training, no data needed).

Test 1 - our greedy / beam-search loops vs Hugging Face generate().
    Text prompts only (no sign streams), so both use plain left-to-right attention.
    The generated token ids must be identical.

Test 2 - our cached step-by-step decoding vs one full forward pass with our masks.
    Random sign streams (untrained encoders) of different lengths in one batch, for
    Option A / Option C and bidirectional / causal attention within a stream.
    The scores (logits) of every generated position must match.

Test 3 - Hugging Face generate() from our stream prefix (what evaluation uses) vs our own
    loop, on random sign streams with untrained encoders, greedy and beam 5.
    The generated token ids must be identical (a rare exact tie in scores may break differently).

Runs in float32 so small numeric differences don't hide real bugs.

    conda activate signllm
    python tools/check_generation.py --llm Qwen/Qwen3-1.7B-Base
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_slt.generation import beam_search, greedy  # noqa: E402
from llm_slt.model import SignLLM, SignLLMConfig  # noqa: E402

PROMPTS = [
    "Translate the American Sign Language video into English: the weather",
    "The capital of France is",
    "Once upon a time, there was a small dog who",
    "In 2019, the city council voted to",
    "my name is",
]


class TextOnly:
    """Gives the plain LLM the interface our decoding loops use (prefix_forward + step).
    step is SignLLM.step itself, so the code under test is the real one."""

    def __init__(self, llm, eos_id):
        self.llm, self.eos_id = llm, eos_id

    def embed_tokens(self, ids):
        return self.llm.get_input_embeddings()(ids)

    step = SignLLM.step

    @torch.no_grad()
    def prefix_forward(self, ids, lengths=None, pad_mask=None):
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)[None].expand(B, -1)
        kv = torch.ones(B, L, dtype=torch.long, device=ids.device)
        out = self.llm(input_ids=ids, attention_mask=kv, position_ids=pos, use_cache=True)
        return out.logits[:, -1].float(), out.past_key_values, kv, pos[:, -1] + 1


def test_hf_generate(llm, tok, device, max_new_tokens, beams):
    print("\n=== Test 1: our decoding vs Hugging Face generate() (text only) ===", flush=True)
    m = TextOnly(llm, tok.eos_token_id)
    n_fail = 0
    for k, prompt in enumerate(PROMPTS, 1):
        ids = torch.tensor([tok(prompt, add_special_tokens=False)["input_ids"]], device=device)
        for K in [1, beams]:
            t0 = time.time()
            batch = {"streams": {"ids": ids}, "lengths": torch.tensor([ids.shape[1]], device=device),
                     "pad_mask": torch.zeros_like(ids, dtype=torch.bool)}
            if K == 1:
                ours = greedy(_Shim(m, ids), batch, max_new_tokens)[0]
            else:
                ours = beam_search(_Shim(m, ids), batch, K, max_new_tokens, length_penalty=1.0)[0]
            hf = llm.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                              do_sample=False, num_beams=K,
                              length_penalty=1.0, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
            hf = [t for t in hf[0, ids.shape[1]:].tolist()]
            if tok.eos_token_id in hf:
                hf = hf[:hf.index(tok.eos_token_id)]
            same = ours == hf
            n_fail += not same
            name = "greedy" if K == 1 else f"beam {K}"
            print(f"[{k}/{len(PROMPTS)}] {name:7s} {'SAME' if same else 'DIFFERENT'} "
                  f"({len(ours)} vs {len(hf)} tokens, {time.time() - t0:.1f}s)", flush=True)
            if not same:
                print("   ours:", repr(tok.decode(ours)))
                print("   HF  :", repr(tok.decode(hf)))
    return n_fail


class _Shim:
    """Lets greedy()/beam_search() pass text ids through their 'streams' argument (as {"ids": ids})."""

    def __init__(self, m, ids):
        self.m, self.eos_id = m, m.eos_id

    def prefix_forward(self, streams, lengths, pad_mask):
        return self.m.prefix_forward(streams["ids"])

    def step(self, *a):
        return self.m.step(*a)


@torch.no_grad()
def test_cache_vs_full(llm, tok, device, n_tokens, lengths):
    print("\n=== Test 2: cached step-by-step decoding vs one full pass, with our masks ===", flush=True)
    n_fail = 0
    configs = [(f, a) for f in ["block_diagonal", "full"] for a in ["bidirectional", "causal"]]
    for k, (fusion, attn) in enumerate(configs, 1):
        t0 = time.time()
        torch.manual_seed(0)
        cfg = SignLLMConfig(llm_name=getattr(llm.config, "_name_or_path", "llm"), fusion=fusion,
                            stream_attn=attn, input_type="features", torch_dtype="float32")
        model = SignLLM(cfg, llm=llm, tokenizer=tok).to(device).eval()
        B, T = len(lengths), max(lengths)
        lens = torch.tensor(lengths, device=device)
        pad_mask = torch.arange(T, device=device)[None] >= lens[:, None]          # True = padding
        streams = {s.name: torch.randn(B, T, s.dim, device=device).masked_fill(pad_mask[..., None], 0)
                   for s in model.specs}

        logits, cache, kv, pos = model.prefix_forward(streams, lens, pad_mask)
        rec, toks = [logits], []
        for _ in range(n_tokens):
            t = logits.argmax(-1)
            toks.append(t)
            logits, cache, kv, pos = model.step(t, cache, kv, pos)
            rec.append(logits)

        P = len(model.prompt_ids)
        text_ids = torch.cat([torch.tensor(model.prompt_ids, device=device)[None].expand(B, -1),
                              torch.stack(toks, 1)], 1)
        text_valid = torch.ones_like(text_ids, dtype=torch.bool)
        embeds, mask, fpos, _ = model.build_inputs(model.encode_streams(streams, pad_mask), lens, T,
                                                   text_ids, text_valid)
        full = model.llm(inputs_embeds=embeds, attention_mask=mask, position_ids=fpos,
                         logits_to_keep=text_ids.shape[1], use_cache=False).logits.float()
        full = full[:, P - 1:P + n_tokens]                                          # positions that predict each new token
        cached = torch.stack(rec, 1)
        diff = (full - cached).abs().max().item()
        scale = full.abs().max().item()
        ok = diff <= 1e-3 * max(1.0, scale)
        n_fail += not ok
        print(f"[{k}/{len(configs)}] {fusion:14s} {attn:13s} max |difference| {diff:.2e} "
              f"(largest score {scale:.1f}) {'OK' if ok else 'MISMATCH'} ({time.time() - t0:.1f}s)", flush=True)
        if hasattr(model.llm, "unload"):
            model.llm = model.llm.unload()                                          # remove LoRA wrapper for the next config
        llm = model.llm
    return n_fail


@torch.no_grad()
def test_signllm_generate(llm, tok, device, lengths, max_new_tokens, beams):
    print("\n=== Test 3: generate() from our stream prefix vs our own loop ===", flush=True)
    n_fail, n = 0, 0
    for k, fusion in enumerate(["block_diagonal", "full"], 1):
        torch.manual_seed(k)
        cfg = SignLLMConfig(llm_name=getattr(llm.config, "_name_or_path", "llm"), fusion=fusion,
                            input_type="features", torch_dtype="float32", use_lora=False)
        model = SignLLM(cfg, llm=llm, tokenizer=tok).to(device).eval()
        B, T = len(lengths), max(lengths)
        lens = torch.tensor(lengths, device=device)
        pad = torch.arange(T, device=device)[None] >= lens[:, None]
        batch = {"streams": {s.name: torch.randn(B, T, s.dim, device=device).masked_fill(pad[..., None], 0)
                             for s in model.specs}, "lengths": lens, "pad_mask": pad}
        for K in [1, beams]:
            t0 = time.time()
            hf = model.generate(batch, num_beams=K, max_new_tokens=max_new_tokens, return_ids=True)
            own = model.generate_own(batch, num_beams=K, max_new_tokens=max_new_tokens, return_ids=True)
            same = sum(a == b for a, b in zip(hf, own))
            n += len(hf); n_fail += len(hf) - same
            print(f"[{fusion}] {'greedy' if K == 1 else f'beam {K}'}: {same}/{len(hf)} identical "
                  f"({time.time() - t0:.1f}s)", flush=True)
    return n_fail, n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llm", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--max-new-tokens", type=int, default=64,
                   help="test 1 only: tokens to generate per prompt in this check (not an evaluation setting)")
    p.add_argument("--beams", type=int, default=5)
    p.add_argument("--n-tokens", type=int, default=16, help="test 2: tokens decoded per clip")
    p.add_argument("--lengths", type=int, nargs="+", default=[40, 25, 60],
                   help="test 2: frame counts of the random clips in one batch")
    args = p.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"loading {args.llm} (float32) on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.llm)
    llm = AutoModelForCausalLM.from_pretrained(args.llm, torch_dtype=torch.float32,
                                               attn_implementation="sdpa").to(device).eval()
    print(f"tokenizer: bos_token={tok.bos_token!r} (id {tok.bos_token_id}), eos_token={tok.eos_token!r} "
          f"(id {tok.eos_token_id})", flush=True)

    f1 = test_hf_generate(llm, tok, device, args.max_new_tokens, args.beams)
    f2 = test_cache_vs_full(llm, tok, device, args.n_tokens, args.lengths)
    f3, n3 = test_signllm_generate(llm, tok, device, args.lengths, args.max_new_tokens, args.beams)
    print(f"\nTest 1: {2 * len(PROMPTS) - f1}/{2 * len(PROMPTS)} identical to Hugging Face generate()")
    print(f"Test 2: {4 - f2}/4 mask settings match")
    print(f"Test 3: {n3 - f3}/{n3} clips identical (generate() from our prefix vs our loop)")
    sys.exit(1 if f1 or f2 or f3 else 0)


if __name__ == "__main__":
    main()
