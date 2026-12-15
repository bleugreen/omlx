# SPDX-License-Identifier: Apache-2.0
"""4-bit InklingSegmentStore prefix loader, micro-batched differentiable_tail()
training helpers, and atomic HF PEFT export for Inkling 2 aLoRA adapters."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import ArraysCache, BatchKVCache, KVCache

from ...cache.inkling_segments import (
    DEFAULT_SEGMENT_FRAME,
    InklingSegmentStore,
    _lm_head_rows,
    _prefill_tokens,
    _unwrap_inkling,
    active_inkling_adapter,
    clone_inkling_cache,
)
from . import cache as inkling_cache
from .kernels import differentiable_tail

_PEFT_TARGET_TEMPLATE = "base_model.model.model.layers.{layer}.self_attn.{proj}.linear"


def init_inkling_alora(
    model: Any,
    *,
    global_rank: int = 32,
    swa_rank: int = 16,
    targets: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    seed: int = 0,
    init_std: float = 0.01,
    dtype: mx.Dtype = mx.bfloat16,
) -> dict[int, dict[str, tuple[mx.array, mx.array]]]:
    """Initialize a trainable asymmetric-rank Inkling 2 QKVO aLoRA pytree."""
    inner = _unwrap_inkling(model)
    mx.random.seed(seed)
    params: dict[int, dict[str, tuple[mx.array, mx.array]]] = {}
    for idx, layer in enumerate(inner.model.layers):
        attn = layer.attn
        rank = swa_rank if attn.sliding else global_rank
        if rank <= 0:
            continue
        hidden = int(inner.args.text.hidden_size)
        dq = int(attn.n_heads * attn.head_dim)
        dkv = int(attn.dkv)
        dims = {
            "q_proj": (hidden, dq),
            "k_proj": (hidden, dkv),
            "v_proj": (hidden, dkv),
            "o_proj": (dq, hidden),
        }
        layer_map: dict[str, tuple[mx.array, mx.array]] = {}
        for name in targets:
            in_d, out_d = dims[name]
            a = (mx.random.normal((rank, in_d)) * init_std).astype(dtype)
            b = mx.zeros((rank, out_d), dtype=dtype)
            layer_map[name] = (a, b)
        params[idx] = layer_map
    mx.eval(params)
    return params


def stop_gradient_cache(cache: list) -> list:
    """Shallow-clone an Inkling 2 cache with mx.stop_gradient on all prefix tensors."""
    out = []
    for entry in cache:
        if isinstance(entry, BatchKVCache):
            c = BatchKVCache([0])
            c.keys = None if entry.keys is None else mx.stop_gradient(entry.keys)
            c.values = None if entry.values is None else mx.stop_gradient(entry.values)
            c.offset = entry.offset
            c.left_padding = entry.left_padding
            c._idx = entry._idx
            out.append(c)
        elif hasattr(entry, "keys") and hasattr(entry, "offset"):
            c = type(entry)()
            c.keys = (
                None
                if entry.keys is None
                else mx.stop_gradient(entry.keys[..., : entry.offset, :])
            )
            c.values = (
                None
                if entry.values is None
                else mx.stop_gradient(entry.values[..., : entry.offset, :])
            )
            c.offset = entry.offset
            out.append(c)
        else:
            c = (
                inkling_cache.ArraysCache(len(entry.cache), window=entry.window)
                if isinstance(entry, inkling_cache.ArraysCache)
                else type(entry)(len(entry.cache))
            )
            c.cache = [
                None if arr is None else mx.stop_gradient(arr) for arr in entry.cache
            ]
            out.append(c)
    return out


def collate_inkling_caches(caches: Sequence[list], *, stop_grad: bool = True) -> list:
    """Merge B >= 1 heterogeneous-length Inkling 2 caches into one left-padded batch cache."""
    if not caches:
        raise ValueError("caches must be non-empty")
    if len(caches) == 1:
        return stop_gradient_cache(caches[0]) if stop_grad else clone_inkling_cache(caches[0])
    merged = []
    for slot_idx in range(len(caches[0])):
        entries = [c[slot_idx] for c in caches]
        first = entries[0]
        if isinstance(first, KVCache):
            # Invariant: trim each single-row KVCache to its live offset before
            # BatchKVCache.merge so left_padding reflects exact prefix lengths.
            trimmed = []
            for e in entries:
                tc = KVCache()
                tc.keys = None if e.keys is None else e.keys[..., : e.offset, :]
                tc.values = None if e.values is None else e.values[..., : e.offset, :]
                tc.offset = e.offset
                trimmed.append(tc)
            joined = BatchKVCache.merge(trimmed)
        elif isinstance(first, inkling_cache.ArraysCache):
            joined = inkling_cache.ArraysCache.merge(entries)
        elif isinstance(first, ArraysCache):
            joined = ArraysCache(len(first.cache))
            joined.cache = [
                None
                if all(e.cache[s] is None for e in entries)
                else mx.concatenate([e.cache[s] for e in entries], axis=0)
                for s in range(len(first.cache))
            ]
        else:
            raise TypeError(f"Unsupported Inkling cache entry: {type(first)!r}")
        merged.append(joined)
    return stop_gradient_cache(merged) if stop_grad else merged


class InklingSegmentPrefixLoader:
    """Builds and mounts 4-bit InklingSegmentStore prefixes matching live /v1/systemone serving."""

    def __init__(self, store: InklingSegmentStore):
        self.store = store

    def prepare_prefix(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        files: Sequence[tuple[str, str]],
        *,
        frame: str = DEFAULT_SEGMENT_FRAME,
        trailing_tokens: int = 0,
    ) -> tuple[list, int]:
        """Build/reuse 4-bit global NoPE segments for ``files`` and return ``(mounted_cache, prefix_tokens)``."""
        inner = _unwrap_inkling(model)
        seg_ids = []
        for path, content in files:
            seg, _ = self.store.build_segment(
                inner, tokenizer, model_key, path, content, frame=frame
            )
            seg_ids.append(seg.segment_id)
        cache, reprefill_ids, prefix_tokens, _ = self.store.assemble_cache(
            inner,
            tokenizer,
            model_key,
            seg_ids,
            frame=frame,
            trailing_tokens=trailing_tokens,
        )
        if reprefill_ids:
            _prefill_tokens(inner, reprefill_ids, cache)
        return cache, prefix_tokens


def batched_tail_option_logits(
    model: Any,
    prefix_caches: Sequence[list],
    tail_token_lists: Sequence[Sequence[int]],
    option_ids: mx.array,
    lora_params: dict[int, dict[str, tuple[mx.array, mx.array]]] | None = None,
    *,
    differentiable: bool = True,
) -> mx.array:
    """Run one micro-batched B >= 1 right-padded tail forward over frozen 4-bit Inkling caches."""
    if len(prefix_caches) != len(tail_token_lists) or not tail_token_lists:
        raise ValueError("prefix_caches and tail_token_lists must have matching non-zero length")
    inner = _unwrap_inkling(model)
    batch_size = len(tail_token_lists)
    lengths = [len(t) for t in tail_token_lists]
    max_len = max(lengths)
    padded = np.zeros((batch_size, max_len), dtype=np.int32)
    for row, toks in enumerate(tail_token_lists):
        padded[row, : len(toks)] = toks
    tokens = mx.array(padded)
    target_pos = mx.array([n - 1 for n in lengths], dtype=mx.int32)

    batch_cache = collate_inkling_caches(prefix_caches, stop_grad=differentiable)
    if differentiable:
        with differentiable_tail(), active_inkling_adapter(inner, lora_params):
            h = inner.model(tokens, batch_cache, None, capture={})
    else:
        with active_inkling_adapter(inner, lora_params):
            h = inner.model(tokens, batch_cache, None, capture={})

    final_h = h[mx.arange(batch_size), target_pos].astype(mx.float32)
    rows = mx.stop_gradient(_lm_head_rows(inner.lm_head, option_ids).astype(mx.float32))
    logits = final_h @ rows.T
    bias = getattr(inner.lm_head, "bias", None)
    if bias is not None:
        logits = logits + mx.stop_gradient(bias[option_ids].astype(mx.float32))
    softcap = float(getattr(inner, "_softcap", 0.0) or 0.0)
    if softcap > 0.0:
        logits = softcap * mx.tanh(logits / softcap)
    return logits


def export_inkling_peft_adapter(
    lora_params: dict[int, dict[str, tuple[mx.array, mx.array]]],
    output_dir: str | Path,
    *,
    base_model: str | None = None,
    alora_invocation_tokens: Sequence[int] | None = None,
) -> Path:
    """Atomically export a trained Inkling aLoRA pytree as a standard HF PEFT adapter folder."""
    folder = Path(output_dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    ranks_by_layer: dict[int, int] = {}
    tensors: dict[str, mx.array] = {}
    target_modules: set[str] = set()
    for layer_idx, projs in sorted(lora_params.items()):
        for name, (a, b) in projs.items():
            rank = int(a.shape[0])
            ranks_by_layer[layer_idx] = rank
            target_modules.add(f"self_attn.{name}.linear")
            prefix = _PEFT_TARGET_TEMPLATE.format(layer=layer_idx, proj=name)
            tensors[f"{prefix}.lora_A.weight"] = mx.contiguous(a)
            # Invariant: PEFT stores lora_B as [out, rank], transpose of resident [rank, out].
            tensors[f"{prefix}.lora_B.weight"] = mx.contiguous(b.T)
    if not tensors:
        raise ValueError("lora_params has no tensors to export")
    mx.eval(list(tensors.values()))

    min_rank = min(ranks_by_layer.values())
    # Invariant: setting alpha == rank per layer keeps scale == 1.0 so resident
    # loading recovers bit-exact (A, B) tensors with zero rescale rounding.
    alpha_pattern = {
        rf"layers\.{idx}\..*": rank
        for idx, rank in sorted(ranks_by_layer.items())
        if rank != min_rank
    }
    config: dict[str, Any] = {
        "peft_type": "LORA",
        "r": min_rank,
        "lora_alpha": min_rank,
        "bias": "none",
        "target_modules": sorted(target_modules),
    }
    if alpha_pattern:
        config["alpha_pattern"] = alpha_pattern
    if base_model:
        config["base_model_name_or_path"] = base_model
    if alora_invocation_tokens is not None:
        config["alora_invocation_tokens"] = [int(t) for t in alora_invocation_tokens]

    tmp_weights = folder / ".adapter_model.tmp.safetensors"
    mx.save_safetensors(str(tmp_weights), tensors)
    os.replace(tmp_weights, folder / "adapter_model.safetensors")

    tmp_cfg = folder / ".adapter_config.json.tmp"
    tmp_cfg.write_text(json.dumps(config, indent=2), encoding="utf-8")
    os.replace(tmp_cfg, folder / "adapter_config.json")
    return folder
