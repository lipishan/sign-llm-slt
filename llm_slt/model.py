"""SignLLM: per-stream pose encoders + projectors + a decoder-only LLM (LoRA).

Option A = fusion "block_diagonal", Option C = fusion "full" (see masks.py).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from .encoders import Projector, StreamEncoder
from .masks import (build_allowed, build_layout, key_valid_mask, position_ids,
                    to_additive)
from .streams import feature_stream_specs, shubert_per_stream_specs, shubert_stream_specs, stream_specs


@dataclass
class SignLLMConfig:
    llm_name: str = "Qwen/Qwen3-1.7B-Base"
    fusion: str = "block_diagonal"          # "block_diagonal" (Option A) | "full" (Option C)
    stream_attn: str = "bidirectional"      # attention among a stream's own frames
    split_face: bool = True
    input_type: str = "pose"                # "pose" (SMPL-X + landmarks) | "features" (frozen DINO streams)
                                            # | "shubert" (SHuBERT's output, all layers; diagnostic baseline)
    shubert_layers: int = 12                # input_type="shubert": layers in the files (learned weighted sum)
    shubert_checkpoint: str = ""            # input_type="shubert_streams": SHuBERT's own checkpoint (their code loads it)
    shubert_face: str = "split"             # shubert_streams: "split" (upper face, mouth) | "full" (face)
    shubert_trainable: bool = False         # shubert_streams: fine-tune SHuBERT (one shared model, run per stream)
    shubert_grad_ckpt: bool = False         # recompute each stream's SHuBERT pass in the backward pass (memory)
    body_source: str = "body_posture"       # with input_type="features": "body_posture" | "smplx"
    enc_dim: int = 1024                     # per-stream encoders (agreed 2026-12-05): 6 x 1024, 8 heads,
    enc_layers: int = 6                     # FFN 2048, pre-norm, dropout 0.1, GELU, RoPE; 0 = no encoder
    enc_heads: int = 8
    enc_ffn: int = 2048
    dropout: float = 0.1
    projector: str = "mlp"                  # "mlp" (main) | "linear" (as SHuBERT, for the SHuBERT baseline)
    projector_norm: bool = False            # RMSNorm on the projector output, scale starting at the LLM's mean
                                            # word-embedding norm (option C, 2026-12-08)
    prompt: str = "Translate the American Sign Language video into English:"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    use_lora: bool = True
    full_finetune: bool = False             # ablation: train all LLM weights instead of LoRA
    torch_dtype: str = "bfloat16"

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "SignLLMConfig":
        with open(path) as f:
            d = json.load(f)
        known = {k for k in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def load_llm(cfg: SignLLMConfig):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = getattr(torch, cfg.torch_dtype)
    tok = AutoTokenizer.from_pretrained(cfg.llm_name)
    llm = AutoModelForCausalLM.from_pretrained(cfg.llm_name, torch_dtype=dtype, attn_implementation="sdpa")
    return llm, tok


class PassThrough(nn.Module):
    """Stand-in for a stream encoder when enc_layers = 0."""

    def forward(self, x, pad_mask=None, return_layers=False):
        return x


class SignLLM(nn.Module):
    def __init__(self, cfg: SignLLMConfig, llm=None, tokenizer=None):
        super().__init__()
        self.cfg = cfg
        if llm is None:
            llm, tokenizer = load_llm(cfg)
        self.tokenizer = tokenizer
        for p in llm.parameters():
            p.requires_grad_(cfg.full_finetune)
        if cfg.use_lora and not cfg.full_finetune:
            from peft import LoraConfig, get_peft_model
            llm = get_peft_model(llm, LoraConfig(
                r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                target_modules=cfg.lora_targets, task_type="CAUSAL_LM"))
        self.llm = llm
        H = self.llm.get_input_embeddings().weight.shape[1]
        if cfg.input_type == "features":
            self.specs = feature_stream_specs(cfg.body_source)
        elif cfg.input_type == "shubert_streams":
            from .shubert_streams import ShubertPerStream
            from .streams import SHUBERT_STREAM_SLOTS
            self.specs = shubert_per_stream_specs(cfg.shubert_face)
            self.shubert_slots = ({} if cfg.shubert_face == "joint"
                                  else {k: v[0] for k, v in SHUBERT_STREAM_SLOTS[cfg.shubert_face].items()})
            self.shubert = ShubertPerStream(cfg.shubert_checkpoint, trainable=cfg.shubert_trainable)
            # per stream, a learned weighted sum over SHuBERT's layers (as SHuBERT for translation)
            self.layer_weights = nn.Parameter(torch.zeros(len(self.specs), self.shubert.num_layers))
        elif cfg.input_type == "shubert":
            self.specs = shubert_stream_specs()
            # SHuBERT for translation: learned weighted sum of all layers (softmax weights, as HuBERT / SUPERB)
            self.layer_weights = nn.Parameter(torch.zeros(cfg.shubert_layers))
        else:
            self.specs = stream_specs(cfg.split_face)
        self.stream_names = [s.name for s in self.specs]
        if cfg.enc_layers > 0:
            self.encoders = nn.ModuleDict({
                s.name: StreamEncoder(s.dim, cfg.enc_dim, cfg.enc_layers, cfg.enc_heads, cfg.enc_ffn,
                                      cfg.dropout, causal=cfg.stream_attn == "causal") for s in self.specs})
        else:                                   # no temporal encoder: input -> projector directly
            self.encoders = nn.ModuleDict({s.name: PassThrough() for s in self.specs})
        enc_out = (lambda s: cfg.enc_dim) if cfg.enc_layers > 0 else (lambda s: s.dim)
        target = self.llm.get_input_embeddings().weight.detach().float().norm(dim=-1).mean().item()
        self.projectors = nn.ModuleDict({s.name: Projector(enc_out(s), H, cfg.projector, cfg.projector_norm, target,
                                                             dropout=cfg.dropout)
                                         for s in self.specs})
        self.stream_type = nn.Embedding(len(self.specs), H)
        nn.init.normal_(self.stream_type.weight, std=0.02)

        self.bos_id = getattr(tokenizer, "bos_token_id", None)
        self.eos_id = tokenizer.eos_token_id
        self.prompt_ids = tokenizer(cfg.prompt, add_special_tokens=False)["input_ids"]
        assert len(self.prompt_ids) > 0, "prompt must be non-empty"

    # ------------------------------------------------------------------ helpers
    @property
    def llm_dtype(self) -> torch.dtype:
        return self.llm.get_input_embeddings().weight.dtype

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, sd: Dict[str, torch.Tensor], allow_missing_lora: bool = False) -> None:
        missing = [k for k, v in self.named_parameters() if v.requires_grad and k not in sd]
        if allow_missing_lora:
            lora = [k for k in missing if ".lora_" in k]
            if lora:
                print(f"{len(lora)} LoRA tensors not in the checkpoint: they start fresh (LoRA starts as a no-op)")
            missing = [k for k in missing if ".lora_" not in k]
        if missing:
            raise KeyError(f"checkpoint is missing {len(missing)} trainable tensors, e.g. {missing[:3]}")
        self.load_state_dict(sd, strict=False)

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self.llm.get_input_embeddings()(ids)

    def encode_streams(self, streams: Dict[str, torch.Tensor], pad_mask: torch.Tensor) -> torch.Tensor:
        """-> (B, S*T, H): stream tokens concatenated stream by stream."""
        out = []
        if self.cfg.input_type == "shubert":
            x = streams["shubert"]
            B, T, _ = x.shape
            x = x.view(B, T, self.cfg.shubert_layers, -1)
            w = torch.softmax(self.layer_weights.float(), 0).to(x.dtype)
            streams = {"shubert": torch.einsum("btld,l->btd", x, w)}
        elif self.cfg.input_type == "shubert_streams":
            def one_stream(x, w, slot):                  # SHuBERT on one stream, then the learned layer mix
                with torch.autocast(pad_mask.device.type, enabled=False):          # float32, as SHuBERT
                    layers = self.shubert(x.float(), slot, pad_mask)                # (L, B, T, 768)
                    return torch.einsum("lbtd,l->btd", layers, torch.softmax(w.float(), 0))
            new = {}
            if self.cfg.shubert_face == "joint":            # control A: one pass, all four slots
                from .shubert_streams import run_all_streams
                from .streams import SHUBERT_JOINT_ORDER

                def all_streams(x, w):
                    with torch.autocast(pad_mask.device.type, enabled=False):
                        inputs, c = {}, 0
                        for slot, _, width in SHUBERT_JOINT_ORDER:
                            inputs[slot] = x[..., c:c + width].float()
                            c += width
                        layers = run_all_streams(self.shubert, inputs, pad_mask)
                        return torch.einsum("lbtd,l->btd", layers, torch.softmax(w.float(), 0))
                x = streams["video"]
                if self.cfg.shubert_trainable and self.cfg.shubert_grad_ckpt and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    new["video"] = checkpoint(all_streams, x, self.layer_weights[0], use_reentrant=False)
                else:
                    new["video"] = all_streams(x, self.layer_weights[0])
            ov = getattr(self, "stream_override", None)
            for s, name in enumerate(self.stream_names if self.cfg.shubert_face != "joint" else []):
                slot = self.shubert_slots[name]
                if ov and ov["stream"] == name and ov["kind"] == "hidden":     # I1 control: placeholder only
                    self.shubert.hide_all = True
                    try:
                        new[name] = one_stream(streams[name], self.layer_weights[s], slot)
                    finally:
                        self.shubert.hide_all = False
                    continue
                if self.cfg.shubert_trainable and self.cfg.shubert_grad_ckpt and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    new[name] = checkpoint(one_stream, streams[name], self.layer_weights[s], slot,
                                           use_reentrant=False)       # same dropout on recompute (RNG preserved)
                else:
                    new[name] = one_stream(streams[name], self.layer_weights[s], slot)
            streams = new
        ov = getattr(self, "stream_override", None)   # I1 stream ablation at the LLM input (site c)
        for s, name in enumerate(self.stream_names):
            h = self.encoders[name](streams[name], pad_mask)
            h = self.projectors[name](h) + self.stream_type.weight[s]
            if ov and ov["stream"] == name:
                if ov["kind"] == "zero":
                    h = torch.zeros_like(h)
                elif ov["kind"] == "mean":                 # the stream's mean LLM-input token (training set)
                    h = ov["mean"].to(h.device, h.dtype).expand_as(h).clone()
            out.append(h)
        return torch.cat(out, dim=1).to(self.llm_dtype)

    def tokenize_targets(self, texts: List[str], device) -> (torch.Tensor, torch.Tensor):
        """Target ids (with EOS), right-padded; returns ids (B, Lt) and valid mask (B, Lt)."""
        seqs = [self.tokenizer(" " + t.strip(), add_special_tokens=False)["input_ids"] + [self.eos_id] for t in texts]
        Lt = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), Lt), self.eos_id, dtype=torch.long)
        valid = torch.zeros(len(seqs), Lt, dtype=torch.bool)
        for b, s in enumerate(seqs):
            ids[b, : len(s)] = torch.tensor(s)
            valid[b, : len(s)] = True
        return ids.to(device), valid.to(device)

    def build_inputs(self, stream_embeds: torch.Tensor, lengths: torch.Tensor, T: int,
                     text_ids: torch.Tensor, text_valid: torch.Tensor):
        """Assemble inputs_embeds, 4D additive mask and position ids for [BOS][streams][text]."""
        B = stream_embeds.shape[0]
        layout = build_layout(len(self.stream_names), T, text_ids.shape[1], use_bos=self.bos_id is not None)
        parts = []
        if self.bos_id is not None:
            parts.append(self.embed_tokens(torch.full((B, 1), self.bos_id, device=text_ids.device)))
        parts += [stream_embeds, self.embed_tokens(text_ids)]
        embeds = torch.cat(parts, dim=1)
        allowed = build_allowed(layout, lengths, text_valid, self.cfg.fusion, self.cfg.stream_attn)
        mask = to_additive(allowed, embeds.dtype)
        pos = position_ids(layout, lengths)
        return embeds, mask, pos, layout

    # ------------------------------------------------------------------ training
    def forward(self, batch: dict, label_smoothing: float = 0.0,
                output_hidden_states: bool = False) -> dict:
        dev = batch["lengths"].device
        streams, lengths, pad_mask = batch["streams"], batch["lengths"], batch["pad_mask"]
        T = pad_mask.shape[1]
        B = lengths.shape[0]
        tgt_ids, tgt_valid = self.tokenize_targets(batch["texts"], dev)
        P = len(self.prompt_ids)
        prompt = torch.tensor(self.prompt_ids, device=dev)[None].expand(B, -1)
        text_ids = torch.cat([prompt, tgt_ids], dim=1)
        text_valid = torch.cat([torch.ones(B, P, dtype=torch.bool, device=dev), tgt_valid], dim=1)

        stream_embeds = self.encode_streams(streams, pad_mask)
        embeds, mask, pos, layout = self.build_inputs(stream_embeds, lengths, T, text_ids, text_valid)
        L = text_ids.shape[1]
        out = self.llm(inputs_embeds=embeds, attention_mask=mask, position_ids=pos,
                       logits_to_keep=L, output_hidden_states=output_hidden_states, use_cache=False)
        logits = out.logits.float()                         # (B, L, V): logits at the text positions
        is_target = torch.cat([torch.zeros(B, P, dtype=torch.bool, device=dev), tgt_valid], dim=1)
        shift_logits, shift_labels = logits[:, :-1], text_ids[:, 1:]
        shift_mask = is_target[:, 1:]
        sel_logits, sel_labels = shift_logits[shift_mask], shift_labels[shift_mask]
        loss = F.cross_entropy(sel_logits, sel_labels, label_smoothing=label_smoothing)
        with torch.no_grad():                                # as fairseq's nll_loss: cross-entropy without smoothing
            nll = F.cross_entropy(sel_logits, sel_labels) if label_smoothing else loss.detach()
        res = {"loss": loss, "nll_loss": nll, "ntokens": int(shift_mask.sum())}
        if output_hidden_states:
            res["hidden_states"] = out.hidden_states
            res["layout"] = layout
        return res

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def prefix_forward(self, streams, lengths, pad_mask):
        """Run [BOS][streams][prompt] once; returns logits of the last position, cache and bookkeeping."""
        dev = lengths.device
        B, T = pad_mask.shape
        P = len(self.prompt_ids)
        text_ids = torch.tensor(self.prompt_ids, device=dev)[None].expand(B, -1)
        text_valid = torch.ones(B, P, dtype=torch.bool, device=dev)
        stream_embeds = self.encode_streams(streams, pad_mask)
        embeds, mask, pos, layout = self.build_inputs(stream_embeds, lengths, T, text_ids, text_valid)
        out = self.llm(inputs_embeds=embeds, attention_mask=mask, position_ids=pos, use_cache=True)
        key_valid = key_valid_mask(layout, lengths, text_valid).long()
        next_pos = pos[:, -1] + 1
        return out.logits[:, -1].float(), out.past_key_values, key_valid, next_pos

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor, cache, key_valid: torch.Tensor, next_pos: torch.Tensor):
        """Feed one new token per row using the cache. A new text token may attend to every valid key."""
        key_valid = torch.cat([key_valid, torch.ones_like(key_valid[:, :1])], dim=1)
        embeds = self.embed_tokens(token_ids[:, None])
        out = self.llm(inputs_embeds=embeds, attention_mask=key_valid, position_ids=next_pos[:, None],
                       past_key_values=cache, use_cache=True)
        return out.logits[:, -1].float(), out.past_key_values, key_valid, next_pos + 1

    @torch.no_grad()
    def prefix_cache(self, streams, lengths, pad_mask, num_beams: int = 1, drop_last_prompt: bool = True):
        """Run [BOS][streams][prompt] once with the stream masks and keep the KV cache.

        With drop_last_prompt (for Hugging Face generate()), the last prompt token is left out:
        generate() feeds it as its first uncached token. Rows are repeated num_beams times
        (the order generate() uses). Returns cache, key_valid (B*K, N) and positions (B*K, N + 1)
        including the position of the next token to feed."""
        dev = lengths.device
        if num_beams > 1:
            streams = {n: x.repeat_interleave(num_beams, 0) for n, x in streams.items()}
            lengths, pad_mask = lengths.repeat_interleave(num_beams, 0), pad_mask.repeat_interleave(num_beams, 0)
        B, T = pad_mask.shape
        prompt = self.prompt_ids[:-1] if drop_last_prompt else self.prompt_ids
        text_ids = torch.tensor(prompt, dtype=torch.long, device=dev)[None].expand(B, -1)
        text_valid = torch.ones(B, len(prompt), dtype=torch.bool, device=dev)
        stream_embeds = self.encode_streams(streams, pad_mask)
        embeds, mask, pos, layout = self.build_inputs(stream_embeds, lengths, T, text_ids, text_valid)
        out = self.llm(inputs_embeds=embeds, attention_mask=mask, position_ids=pos, use_cache=True)
        key_valid = key_valid_mask(layout, lengths, text_valid).long()
        nxt = lengths + layout.n_special + len(prompt)                # position of the next text token
        return out, key_valid, torch.cat([pos, nxt[:, None]], dim=1)

    def default_max_new_tokens(self) -> int:
        n = getattr(self.llm.generation_config, "max_new_tokens", None)
        if n is None:
            raise ValueError(f"{self.cfg.llm_name}: its generation config sets no max_new_tokens; "
                             "give max_new_tokens explicitly")
        return n

    @torch.no_grad()
    def generate(self, batch: dict, num_beams: int = 1, max_new_tokens: Optional[int] = None,
                 return_ids: bool = False, **generate_kwargs) -> List[str]:
        """Hugging Face generate() with the LLM's own generation settings (do_sample, length
        penalty, early stopping, max_new_tokens, end token) unless given. Our code runs the
        stream prefix with the stream masks and frame positions; generate() continues from its
        cache and picks every word with its own rules."""
        streams, lengths, pad_mask = batch["streams"], batch["lengths"], batch["pad_mask"]
        B, K = lengths.shape[0], num_beams
        out, key_valid, pos = self.prefix_cache(streams, lengths, pad_mask, num_beams=K)
        N = key_valid.shape[1]
        dev = lengths.device
        ids = torch.full((B, N + 1), self.eos_id, dtype=torch.long, device=dev)  # cached part: placeholders
        ids[:, -1] = self.prompt_ids[-1]
        attn = torch.cat([key_valid[::K], torch.ones(B, 1, dtype=torch.long, device=dev)], dim=1)
        kwargs = dict(input_ids=ids, attention_mask=attn, position_ids=pos[::K], past_key_values=out.past_key_values,
                      num_beams=K, pad_token_id=self.eos_id)
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = max_new_tokens
        seqs = self.llm.generate(**kwargs, **generate_kwargs)[:, N + 1:].tolist()
        eos = self.llm.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos if eos is not None else self.eos_id])
        res = []
        for row in seqs:
            cut = next((j for j, t in enumerate(row) if t in eos), len(row))
            res.append(row[:cut])
        if return_ids:
            return res
        return [self.tokenizer.decode(x, skip_special_tokens=True).strip() for x in res]

    @torch.no_grad()
    def generate_own(self, batch: dict, num_beams: int = 1, max_new_tokens: Optional[int] = None,
                     return_ids: bool = False) -> List[str]:
        """Our own decoding loop (for step-by-step evidence and interventions), following
        Hugging Face's default rules; tests check it gives the same tokens as generate()."""
        from .generation import beam_search, greedy
        gc = self.llm.generation_config
        n = max_new_tokens if max_new_tokens is not None else self.default_max_new_tokens()
        if num_beams == 1:
            ids = greedy(self, batch, n)
        else:
            ids = beam_search(self, batch, num_beams, n, length_penalty=getattr(gc, "length_penalty", 1.0) or 1.0,
                              early_stopping=getattr(gc, "early_stopping", False))
        if return_ids:
            return ids
        return [self.tokenizer.decode(x, skip_special_tokens=True).strip() for x in ids]
