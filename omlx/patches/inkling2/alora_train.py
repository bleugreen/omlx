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
    CODEC_AFFINE4_G64,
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
        hidden = int(getattr(inner.args, "text", inner.args).hidden_size)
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


def init_inkling_bridge_embeds(
    model: Any,
    num_tokens: int,
    *,
    seed: int = 0,
    init_std: float = 0.02,
    dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Initialize trainable post-diff bridge embeddings ``[num_tokens, hidden]``."""
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    inner = _unwrap_inkling(model)
    hidden = int(getattr(inner.args, "text", inner.args).hidden_size)
    mx.random.seed(seed)
    embeds = (mx.random.normal((num_tokens, hidden)) * init_std).astype(dtype)
    mx.eval(embeds)
    return embeds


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


def _next_bucket(value: int, step: int) -> int:
    if value <= 0:
        return 0
    return ((value + step - 1) // step) * step


def _pad_batch_kv(cache: BatchKVCache, target_len: int) -> BatchKVCache:
    if cache.keys is None or cache._idx >= target_len:
        return cache
    pad = target_len - cache._idx
    # Invariant: left-pad keys/values and bump _idx + left_padding while keeping
    # offset equal to each row's exact unpadded token count for global log_tau.
    cache.keys = mx.pad(cache.keys[..., : cache._idx, :], [(0, 0), (0, 0), (pad, 0), (0, 0)])
    cache.values = mx.pad(cache.values[..., : cache._idx, :], [(0, 0), (0, 0), (pad, 0), (0, 0)])
    cache.left_padding = cache.left_padding + pad
    cache._idx = target_len
    return cache


def _pad_swa_cache(cache: inkling_cache.ArraysCache, target_len: int) -> inkling_cache.ArraysCache:
    keys = cache.cache[inkling_cache.KEYS]
    values = cache.cache[inkling_cache.VALUES]
    if keys is None or values is None:
        return cache
    cap = min(target_len, int(cache.window)) if cache.window else target_len
    cur = int(keys.shape[2])
    if cur >= cap:
        return cache
    pad = cap - cur
    cache.cache[inkling_cache.KEYS] = mx.pad(keys, [(0, 0), (0, 0), (pad, 0), (0, 0)])
    cache.cache[inkling_cache.VALUES] = mx.pad(values, [(0, 0), (0, 0), (pad, 0), (0, 0)])
    prev_pad = cache.cache[inkling_cache.PADDING]
    if prev_pad is None:
        cache.cache[inkling_cache.PADDING] = mx.full((keys.shape[0],), pad, dtype=mx.int32)
    else:
        cache.cache[inkling_cache.PADDING] = prev_pad + pad
    return cache


def collate_inkling_caches(
    caches: Sequence[list],
    *,
    stop_grad: bool = True,
    pad_prefix_to: int | None = None,
    pad_swa_to: int | None = None,
) -> list:
    """Merge B >= 1 heterogeneous-length Inkling 2 caches into one left-padded batch cache."""
    if not caches:
        raise ValueError("caches must be non-empty")
    if len(caches) == 1 and pad_prefix_to is None and pad_swa_to is None:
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
            if pad_prefix_to is not None:
                joined = _pad_batch_kv(joined, pad_prefix_to)
        elif isinstance(first, inkling_cache.ArraysCache):
            joined = inkling_cache.ArraysCache.merge(entries)
            if pad_swa_to is not None:
                joined = _pad_swa_cache(joined, pad_swa_to)
        elif isinstance(first, ArraysCache):
            joined = ArraysCache(len(first.cache))
            slots = []
            for s in range(len(first.cache)):
                parts = [e.cache[s] for e in entries]
                template = next((p for p in parts if p is not None), None)
                if template is None:
                    slots.append(None)
                else:
                    rows = [
                        mx.zeros((1, *template.shape[1:]), dtype=template.dtype)
                        if p is None
                        else p
                        for p in parts
                    ]
                    slots.append(mx.concatenate(rows, axis=0))
            joined.cache = slots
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
        separators: bool = False,
        replay_tokens: int = 0,
        codec: str | None = CODEC_AFFINE4_G64,
    ) -> tuple[list, int]:
        """Build/reuse 4-bit global NoPE segments for ``files`` and return ``(mounted_cache, prefix_tokens)``."""
        inner = _unwrap_inkling(model)
        seg_ids = []
        for path, content in files:
            seg, _ = self.store.build_segment(
                inner, tokenizer, model_key, path, content, frame=frame, codec=codec
            )
            seg_ids.append(seg.segment_id)
        cache, reprefill_ids, prefix_tokens, _ = self.store.assemble_cache(
            inner,
            tokenizer,
            model_key,
            seg_ids,
            frame=frame,
            trailing_tokens=trailing_tokens,
            separators=separators,
            replay_tokens=replay_tokens,
        )
        if reprefill_ids:
            _prefill_tokens(inner, reprefill_ids, cache)
        return cache, prefix_tokens


def _pack_tail_tokens_for_bridge(
    tail_token_lists: Sequence[Sequence[int]],
    seq_len: int,
    k_bridge: int,
    insert_positions: Sequence[int] | None,
) -> tuple[mx.array, mx.array, mx.array]:
    batch_size = len(tail_token_lists)
    padded = np.zeros((batch_size, seq_len), dtype=np.int32)
    insert_at = np.zeros((batch_size,), dtype=np.int32)
    target_pos = np.zeros((batch_size,), dtype=np.int32)
    for row, toks in enumerate(tail_token_lists):
        n = len(toks)
        ins = n if insert_positions is None else int(insert_positions[row])
        if ins < 0 or ins > n:
            raise ValueError(f"bridge_insert_positions[{row}]={ins} out of [0, {n}]")
        if ins > 0:
            padded[row, :ins] = toks[:ins]
        if ins < n:
            padded[row, ins + k_bridge : n + k_bridge] = toks[ins:]
        insert_at[row] = ins
        target_pos[row] = n + k_bridge - 1
    return mx.array(padded), mx.array(insert_at), mx.array(target_pos)


def _embed_with_bridge(
    inner: Any,
    tokens: mx.array,
    bridge_embeds: mx.array,
    insert_at: mx.array,
) -> mx.array:
    h_tok = mx.stop_gradient(inner.model.embed_norm(inner.model.embed(tokens)))
    k_bridge = int(bridge_embeds.shape[0])
    seq_len = int(tokens.shape[1])
    pos_idx = mx.arange(seq_len, dtype=mx.int32)[None, :] - insert_at[:, None]
    is_bridge = ((pos_idx >= 0) & (pos_idx < k_bridge))[:, :, None]
    safe_idx = mx.clip(pos_idx, 0, k_bridge - 1)
    b_norm = inner.model.embed_norm(bridge_embeds.astype(h_tok.dtype))
    return mx.where(is_bridge, b_norm[safe_idx], h_tok)


def batched_tail_option_logits(
    model: Any,
    prefix_caches: Sequence[list],
    tail_token_lists: Sequence[Sequence[int]],
    option_ids: mx.array,
    lora_params: dict[int, dict[str, tuple[mx.array, mx.array]]] | None = None,
    *,
    differentiable: bool = True,
    pad_prefix_to: int | None = None,
    pad_tail_to: int | None = None,
    pad_swa_to: int | None = None,
    bridge_embeds: mx.array | None = None,
    bridge_insert_positions: Sequence[int] | None = None,
) -> mx.array:
    """Run one micro-batched B >= 1 right-padded tail forward over frozen 4-bit Inkling caches."""
    if len(prefix_caches) != len(tail_token_lists) or not tail_token_lists:
        raise ValueError("prefix_caches and tail_token_lists must have matching non-zero length")
    inner = _unwrap_inkling(model)
    batch_size = len(tail_token_lists)
    k_bridge = int(bridge_embeds.shape[0]) if bridge_embeds is not None else 0
    lengths = [len(t) for t in tail_token_lists]
    max_len = max(lengths) + k_bridge
    if pad_tail_to is not None and pad_tail_to > max_len:
        max_len = pad_tail_to
    tokens, insert_at, target_pos = _pack_tail_tokens_for_bridge(
        tail_token_lists, max_len, k_bridge, bridge_insert_positions
    )

    batch_cache = collate_inkling_caches(
        prefix_caches,
        stop_grad=differentiable,
        pad_prefix_to=pad_prefix_to,
        pad_swa_to=pad_swa_to,
    )
    if differentiable:
        with differentiable_tail(), active_inkling_adapter(inner, lora_params):
            if bridge_embeds is not None:
                h_in = _embed_with_bridge(inner, tokens, bridge_embeds, insert_at)
                h = inner.model(None, batch_cache, h_in, capture={})
            else:
                h = inner.model(tokens, batch_cache, None, capture={})
    else:
        with active_inkling_adapter(inner, lora_params):
            if bridge_embeds is not None:
                h_in = _embed_with_bridge(inner, tokens, bridge_embeds, insert_at)
                h = inner.model(None, batch_cache, h_in, capture={})
            else:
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


def _pack_batch_cache(batch_cache: list) -> tuple[tuple, list[mx.array]]:
    spec: list[tuple] = []
    arrays: list[mx.array] = []
    for entry in batch_cache:
        if isinstance(entry, BatchKVCache):
            has_kv = entry.keys is not None
            spec.append(("bkv", has_kv, int(entry._idx)))
            if has_kv:
                arrays.append(entry.keys)
                arrays.append(entry.values)
            arrays.append(entry.offset)
            arrays.append(entry.left_padding)
        elif isinstance(entry, inkling_cache.ArraysCache):
            mask = tuple(arr is not None for arr in entry.cache)
            spec.append(("swa", len(entry.cache), int(entry.window or 0), mask))
            for arr in entry.cache:
                if arr is not None:
                    arrays.append(arr)
        elif isinstance(entry, ArraysCache):
            mask = tuple(arr is not None for arr in entry.cache)
            spec.append(("arr", len(entry.cache), mask))
            for arr in entry.cache:
                if arr is not None:
                    arrays.append(arr)
        else:
            raise TypeError(f"Unsupported collated cache entry: {type(entry)!r}")
    return tuple(spec), arrays


def _unpack_batch_cache(spec: tuple, arrays: Sequence[mx.array]) -> list:
    out: list = []
    pos = 0
    for item in spec:
        kind = item[0]
        if kind == "bkv":
            _, has_kv, idx = item
            c = BatchKVCache([0])
            if has_kv:
                c.keys = mx.stop_gradient(arrays[pos])
                c.values = mx.stop_gradient(arrays[pos + 1])
                pos += 2
            c.offset = mx.stop_gradient(arrays[pos])
            c.left_padding = mx.stop_gradient(arrays[pos + 1])
            c._idx = idx
            pos += 2
            out.append(c)
        elif kind == "swa":
            _, n_slots, window, mask = item
            c = inkling_cache.ArraysCache(n_slots, window=window)
            slots = []
            for present in mask:
                if present:
                    slots.append(mx.stop_gradient(arrays[pos]))
                    pos += 1
                else:
                    slots.append(None)
            c.cache = slots
            out.append(c)
        else:
            _, n_slots, mask = item
            c = ArraysCache(n_slots)
            slots = []
            for present in mask:
                if present:
                    slots.append(mx.stop_gradient(arrays[pos]))
                    pos += 1
                else:
                    slots.append(None)
            c.cache = slots
            out.append(c)
    return out


class CompiledInklingTailStep:
    """Shape-bucketed mx.compile(value_and_grad) runner for Inkling aLoRA tail training."""

    def __init__(
        self,
        model: Any,
        option_ids: mx.array,
        loss_fn: Any,
        *,
        prefix_bucket_step: int = 1024,
        tail_bucket_step: int = 128,
        swa_bucket_step: int = 256,
    ):
        self.inner = _unwrap_inkling(model)
        self.option_ids = option_ids
        self.loss_fn = loss_fn
        self.prefix_bucket_step = int(prefix_bucket_step)
        self.tail_bucket_step = int(tail_bucket_step)
        self.swa_bucket_step = int(swa_bucket_step)
        self._compiled: dict[tuple, Any] = {}

    def _get_compiled(self, key: tuple, spec: tuple, batch_size: int, has_bridge: bool):
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        inner = self.inner
        option_ids = self.option_ids
        loss_fn = self.loss_fn

        if has_bridge:
            def _forward_loss(
                lora_params,
                bridge_embeds,
                cache_arrays,
                tokens,
                insert_at,
                target_pos,
                targets,
            ):
                batch_cache = _unpack_batch_cache(spec, cache_arrays)
                h_in = _embed_with_bridge(inner, tokens, bridge_embeds, insert_at)
                with differentiable_tail(), active_inkling_adapter(inner, lora_params):
                    h = inner.model(None, batch_cache, h_in, capture={})
                final_h = h[mx.arange(batch_size), target_pos].astype(mx.float32)
                rows = mx.stop_gradient(
                    _lm_head_rows(inner.lm_head, option_ids).astype(mx.float32)
                )
                logits = final_h @ rows.T
                bias = getattr(inner.lm_head, "bias", None)
                if bias is not None:
                    logits = logits + mx.stop_gradient(bias[option_ids].astype(mx.float32))
                softcap = float(getattr(inner, "_softcap", 0.0) or 0.0)
                if softcap > 0.0:
                    logits = softcap * mx.tanh(logits / softcap)
                return loss_fn(logits, targets)

            fn = mx.compile(mx.value_and_grad(_forward_loss, argnums=(0, 1)))
        else:
            def _forward_loss(lora_params, cache_arrays, tokens, target_pos, targets):
                batch_cache = _unpack_batch_cache(spec, cache_arrays)
                with differentiable_tail(), active_inkling_adapter(inner, lora_params):
                    h = inner.model(tokens, batch_cache, None, capture={})
                final_h = h[mx.arange(batch_size), target_pos].astype(mx.float32)
                rows = mx.stop_gradient(
                    _lm_head_rows(inner.lm_head, option_ids).astype(mx.float32)
                )
                logits = final_h @ rows.T
                bias = getattr(inner.lm_head, "bias", None)
                if bias is not None:
                    logits = logits + mx.stop_gradient(bias[option_ids].astype(mx.float32))
                softcap = float(getattr(inner, "_softcap", 0.0) or 0.0)
                if softcap > 0.0:
                    logits = softcap * mx.tanh(logits / softcap)
                return loss_fn(logits, targets)

            fn = mx.compile(mx.value_and_grad(_forward_loss))
        self._compiled[key] = fn
        return fn

    def __call__(
        self,
        lora_params: dict[int, dict[str, tuple[mx.array, mx.array]]],
        prefix_caches: Sequence[list],
        tail_token_lists: Sequence[Sequence[int]],
        targets: Any,
        *,
        bridge_embeds: mx.array | None = None,
        bridge_insert_positions: Sequence[int] | None = None,
    ):
        if len(prefix_caches) != len(tail_token_lists) or not tail_token_lists:
            raise ValueError("prefix_caches and tail_token_lists must have matching non-zero length")
        batch_size = len(tail_token_lists)
        k_bridge = int(bridge_embeds.shape[0]) if bridge_embeds is not None else 0
        if bridge_embeds is not None and (bridge_embeds.ndim != 2 or k_bridge <= 0):
            raise ValueError("bridge_embeds must have shape [K_bridge, hidden] with K_bridge > 0")
        lengths = [len(t) for t in tail_token_lists]
        tail_bucket = _next_bucket(max(lengths) + k_bridge, self.tail_bucket_step)
        max_pref = max(
            (int(e.offset) for c in prefix_caches for e in c if isinstance(e, KVCache)),
            default=0,
        )
        prefix_bucket = _next_bucket(max_pref, self.prefix_bucket_step) if max_pref > 0 else None
        max_swa = max(
            (
                int(e.cache[inkling_cache.KEYS].shape[2])
                for c in prefix_caches
                for e in c
                if isinstance(e, inkling_cache.ArraysCache)
                and e.cache[inkling_cache.KEYS] is not None
            ),
            default=0,
        )
        swa_bucket = _next_bucket(max_swa, self.swa_bucket_step) if max_swa > 0 else None

        batch_cache = collate_inkling_caches(
            prefix_caches,
            stop_grad=True,
            pad_prefix_to=prefix_bucket,
            pad_swa_to=swa_bucket,
        )
        spec, cache_arrays = _pack_batch_cache(batch_cache)
        tokens, insert_at, target_pos = _pack_tail_tokens_for_bridge(
            tail_token_lists, tail_bucket, k_bridge, bridge_insert_positions
        )

        key = (batch_size, prefix_bucket, tail_bucket, swa_bucket, k_bridge, spec)
        fn = self._get_compiled(key, spec, batch_size, has_bridge=k_bridge > 0)
        if k_bridge > 0:
            return fn(lora_params, bridge_embeds, cache_arrays, tokens, insert_at, target_pos, targets)
        return fn(lora_params, cache_arrays, tokens, target_pos, targets)
