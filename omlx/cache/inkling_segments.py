# SPDX-License-Identifier: Apache-2.0
"""Content-addressed NoPE KV segment cache and stitching for Inkling 2 models."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import logging
import os
import posixpath
import re
import struct
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from ..api.decisions import (
    ANSWER_PREFIX,
    build_answer,
    letter_token_ids,
    option_groups,
    question_options,
    render_question,
)
from ..lora_adapters import (
    ResidentInklingAdapter,
    fingerprint as adapter_fingerprint,
    load_inkling_resident_adapter,
)
from ..models.openjev import compose_groups
from ..patches.inkling2 import cache as inkling_cache
from ..patches.inkling2.processing import Inkling2ImageProcessor
from .inkling_rht_codec import (
    CODEC_CHAINLOOP_K322_V2,
    CODEC_MIDLOOP_K322_V2,
    CODEC_RHT_LM_K3V2,
    RHT_CODECS,
    _pack_rht_tensor,
    loop_chain_parents,
    mount_rht_segments,
    pack_global_kv_rht,
    unpack_segment_rht,
)
from .sparse_nope import (
    CODEC_SPARSE_NOPE_K3V2,
    SPARSE_NOPE_DEFAULT_TOP_K,
    SPARSE_NOPE_SKIP_EARLY,
    BatchSparseNoPEKVCache,
    SparseNoPEKVCache,
    active_sparse_nope_indices,
    build_sparse_nope_layer_banks,
    compute_page_mean_int8,
)

DEFAULT_SEGMENT_FRAME = "inkling-file-v1"
FRAME_CHAT_DIRECT = "frame/2.4"
CODEC_AFFINE4_G64 = "affine4_g64"
CODEC_KIVI2_G64_SINK16 = "kivi2_g64_sink16"
DEFAULT_SEGMENT_CODEC = CODEC_AFFINE4_G64
_MAX_UPSTREAM_HINTS = 65536
_MAX_UPSTREAM_FETCH_WORKERS = 8
_UPSTREAM_CHECK_TIMEOUT = httpx.Timeout(5.0, connect=2.0)
logger = logging.getLogger(__name__)


def _parse_upstream_urls(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    if not raw:
        return ()
    items = [raw] if isinstance(raw, str) else list(raw)
    urls: list[str] = []
    seen: set[str] = set()
    for item in items:
        for part in str(item).split(","):
            url = part.strip().rstrip("/")
            if url and url not in seen:
                seen.add(url)
                urls.append(url)
    return tuple(urls)
_SUPPORTED_CODECS = frozenset(
    {
        CODEC_AFFINE4_G64,
        CODEC_KIVI2_G64_SINK16,
        CODEC_RHT_LM_K3V2,
        CODEC_CHAINLOOP_K322_V2,
        CODEC_MIDLOOP_K322_V2,
        CODEC_SPARSE_NOPE_K3V2,
    }
)
_CODEC_VERSIONS = {
    CODEC_AFFINE4_G64: 1,
    CODEC_KIVI2_G64_SINK16: 2,
    CODEC_RHT_LM_K3V2: 3,
    CODEC_CHAINLOOP_K322_V2: 4,
    CODEC_MIDLOOP_K322_V2: 5,
    CODEC_SPARSE_NOPE_K3V2: 6,
}
_PREFILL_STEP = 2048
_QUANT_BITS = 4
_QUANT_GROUP_SIZE = 64
_KIVI2_BITS = 2
_KIVI2_GROUP_SIZE = 64
_KIVI2_SINK_TOKENS = 16
_MAX_TAIL_BATCH = 8
_MAX_SHARED_TAIL_BATCH = 64
_SHARED_TAIL_TOKEN_BUDGET = 4096
_MAX_PACK_BATCH = 32
_PACK_TOKEN_BUDGET = 3072
_MAX_MOUNTED_PREFIXES = 2
_MAX_CUSTOM_SINKS = 16
_TAIL_BATCH_MEMORY_LIMIT = 2 * 1024**3
_MIN_STORE_BYTES = 1024**3
_MAX_AUTO_STORE_BYTES = 16 * 1024**3
_DEFAULT_ADAPTER_BYTES = 2 * 1024**3
_SENTINEL = "<<OMLX_SEGMENT_BODY>>"
_DEFAULT_IMAGE_TOKEN = "<|unused_200054|>"


class SegmentMissingError(KeyError):
    """One or more requested segment IDs are not present in the store."""

    def __init__(self, missing: list[str]):
        self.missing = list(missing)
        super().__init__(f"missing segments: {', '.join(self.missing)}")


def _is_muse_glimmer_model(inner: Any) -> bool:
    model_type = getattr(inner, "model_type", None) or getattr(
        getattr(inner, "args", None), "model_type", None
    )
    return (
        model_type in ("muse_glimmer", "muse_glimmer_text")
        and hasattr(inner, "layers")
        and hasattr(inner, "make_cache")
    )


def _unwrap_inkling(model: Any) -> Any:
    if hasattr(model, "_vlm_model") and model._vlm_model is not None:
        model = model._vlm_model
    if hasattr(model, "restore_cache") and hasattr(
        getattr(model, "model", None), "cache_layout"
    ):
        return model
    if _is_muse_glimmer_model(model):
        return model
    lm = getattr(model, "language_model", None)
    if lm is not None:
        if hasattr(lm, "restore_cache") or _is_muse_glimmer_model(lm):
            return lm
    return model


def is_segment_model(model: Any) -> bool:
    """Return True when ``model`` exposes NoPE global KV layers (Inkling 2 or Muse Glimmer)."""
    inner = _unwrap_inkling(model)
    if _is_muse_glimmer_model(inner):
        return bool(_global_kv_indices(inner))
    body = getattr(inner, "model", None)
    return (
        body is not None
        and hasattr(body, "cache_layout")
        and hasattr(inner, "restore_cache")
        and hasattr(inner, "make_cache")
    )


is_inkling_model = is_segment_model


def _default_store_bytes() -> int:
    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return _MIN_STORE_BYTES
    return max(_MIN_STORE_BYTES, min(_MAX_AUTO_STORE_BYTES, total_ram // 16))


def _sliding_window_size(inner: Any) -> int:
    args = getattr(inner, "args", None)
    text_args = getattr(args, "text", args)
    size = getattr(text_args, "sliding_window_size", None)
    if size is None:
        size = getattr(text_args, "sliding_window", 1024)
    return int(size)


def _global_kv_indices(inner: Any) -> list[int]:
    body = getattr(inner, "model", None)
    if body is not None and hasattr(body, "cache_layout"):
        return [kv_idx for kv_idx, _ in body.cache_layout() if kv_idx is not None]
    if _is_muse_glimmer_model(inner):
        return [
            idx
            for idx, layer in enumerate(inner.layers)
            if not getattr(layer, "is_sliding", False)
            and not getattr(getattr(layer, "self_attn", None), "use_rope", False)
        ]
    return []


def _restore_cache(inner: Any, cache: list) -> None:
    if hasattr(inner, "restore_cache"):
        inner.restore_cache(cache)


def _is_rotating_cache(entry: Any) -> bool:
    return (
        hasattr(entry, "max_size")
        and hasattr(entry, "keys")
        and hasattr(entry, "offset")
    )


def _extract_logits(out: Any) -> mx.array:
    return out.logits if hasattr(out, "logits") else out


def _stitch_separator_ids(tokenizer: Any, index: int, seg: KVSegment) -> list[int]:
    label = seg.path or seg.segment_id[:12]
    return list(
        tokenizer.encode(
            f"\n// [END FILE {index + 1}: {label}]\n", add_special_tokens=False
        )
    )


def _reset_conv_states(cache: list, global_set: set[int]) -> None:
    # Invariant: reset width-4 conv states across discontiguous cartridge jumps
    # while preserving sliding-window KEYS/VALUES/PADDING so link headers stay visible.
    for idx, entry in enumerate(cache):
        if idx in global_set or not hasattr(entry, "cache"):
            continue
        base = inkling_cache.CONV if isinstance(entry, inkling_cache.ArraysCache) else 0
        end = min(len(entry.cache), base + 4)
        entry.cache[base:end] = [None] * (end - base)


def _pack_kv(
    k: mx.array, v: mx.array, codec: str
) -> tuple[tuple[mx.array, ...], tuple[mx.array, ...]]:
    if codec == CODEC_AFFINE4_G64:
        return (
            mx.quantize(k, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS),
            mx.quantize(v, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS),
        )
    if codec == CODEC_KIVI2_G64_SINK16:
        tokens = int(k.shape[2])
        sink = min(_KIVI2_SINK_TOKENS, tokens)
        k_head = mx.contiguous(k[:, :, :sink, :])
        v_head = mx.contiguous(v[:, :, :sink, :])
        if tokens <= sink:
            return (k_head,), (v_head,)
        # Invariant: KIVI quantizes Keys per-channel along T and Values per-token
        # along D while keeping the leading sink/header tokens in BF16.
        kt = k[:, :, sink:, :].transpose(0, 1, 3, 2)
        pad = (-int(kt.shape[-1])) % _KIVI2_GROUP_SIZE
        if pad:
            kt = mx.pad(kt, [(0, 0), (0, 0), (0, 0), (0, pad)])
        kq, ks, kb = mx.quantize(kt, group_size=_KIVI2_GROUP_SIZE, bits=_KIVI2_BITS)
        vq, vs, vb = mx.quantize(
            v[:, :, sink:, :], group_size=_KIVI2_GROUP_SIZE, bits=_KIVI2_BITS
        )
        return (k_head, kq, ks, kb), (v_head, vq, vs, vb)
    raise ValueError(f"Unsupported Inkling segment codec: {codec!r}")


def _unpack_kv(
    qk: tuple[mx.array, ...], qv: tuple[mx.array, ...], tokens: int, codec: str
) -> tuple[mx.array, mx.array]:
    if codec == CODEC_AFFINE4_G64:
        return (
            mx.dequantize(*qk, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS),
            mx.dequantize(*qv, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS),
        )
    if codec == CODEC_KIVI2_G64_SINK16:
        if len(qk) == 1:
            return qk[0], qv[0]
        k_head, kq, ks, kb = qk
        v_head, vq, vs, vb = qv
        body_len = tokens - int(k_head.shape[2])
        kt = mx.dequantize(
            kq, ks, kb, group_size=_KIVI2_GROUP_SIZE, bits=_KIVI2_BITS
        )[..., :body_len]
        k_body = kt.transpose(0, 1, 3, 2).astype(k_head.dtype)
        v_body = mx.dequantize(
            vq, vs, vb, group_size=_KIVI2_GROUP_SIZE, bits=_KIVI2_BITS
        ).astype(v_head.dtype)
        return (
            mx.concatenate([k_head, k_body], axis=-2),
            mx.concatenate([v_head, v_body], axis=-2),
        )
    raise ValueError(f"Unsupported Inkling segment codec: {codec!r}")


def _append_global_kv(
    inner: Any,
    cache: list,
    global_indices: list[int],
    seg: KVSegment,
    trim: int,
) -> int:
    mount_len = seg.tokens - trim
    if mount_len <= 0:
        return 0
    to_eval: list[mx.array] = []
    unpacked_rht = (
        unpack_segment_rht(
            seg,
            global_indices,
            loop_chain_parents(inner, global_indices, codec=seg.codec),
            trim=trim,
            out_dtype=(
                cache[global_indices[0]].keys.dtype
                if cache[global_indices[0]].keys is not None
                else mx.bfloat16
            ),
        )
        if seg.codec in RHT_CODECS
        else None
    )
    for kv_idx in global_indices:
        if unpacked_rht is not None:
            k_part, v_part = unpacked_rht[kv_idx]
        else:
            qk, qv = seg.global_kv[kv_idx]
            k_part, v_part = _unpack_kv(qk, qv, seg.tokens, seg.codec)
            if trim > 0:
                k_part = k_part[..., :-trim, :]
                v_part = v_part[..., :-trim, :]
        c = cache[kv_idx]
        if c.keys is None or c.offset == 0:
            k, v = k_part, v_part
        else:
            k = mx.concatenate([c.keys[..., : c.offset, :], k_part], axis=-2)
            v = mx.concatenate([c.values[..., : c.offset, :], v_part], axis=-2)
        c.keys, c.values, c.offset = k, v, c.offset + mount_len
        to_eval.extend((k, v))
    mx.eval(to_eval)
    _restore_cache(inner, cache)
    return mount_len


def _frame_text(path: str, content: str) -> str:
    return f"\n// === FILE: {path} ===\n{content}\n" if path else f"\n{content}\n"


def _has_chat_template(tokenizer: Any) -> bool:
    if not callable(getattr(tokenizer, "apply_chat_template", None)):
        return False
    if hasattr(tokenizer, "chat_template"):
        return bool(tokenizer.chat_template)
    return True


def inject_segment_sentinel(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a shallow copy of ``messages`` with ``Reference files:\\n{_SENTINEL}\\n\\n`` in the first user turn."""
    rendered_messages: list[dict[str, Any]] = []
    injected = False
    prefix = f"Reference files:\n{_SENTINEL}\n\n"
    for msg in messages:
        role = msg.get("role", "user")
        if not injected and role == "user":
            content = msg.get("content", "")
            new_msg = dict(msg)
            if isinstance(content, str):
                new_msg["content"] = f"{prefix}{content}"
            elif isinstance(content, list):
                new_msg["content"] = [{"type": "text", "text": prefix}, *content]
            else:
                new_msg["content"] = prefix
            rendered_messages.append(new_msg)
            injected = True
        else:
            rendered_messages.append(dict(msg))
    if not injected:
        rendered_messages.insert(
            0, {"role": "user", "content": f"Reference files:\n{_SENTINEL}"}
        )
    return rendered_messages


def _apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    continue_final_message: bool = False,
    tools: list[dict[str, Any]] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if continue_final_message:
        kwargs["continue_final_message"] = True
    if tools:
        kwargs["tools"] = tools
    if chat_template_kwargs:
        kwargs.update(chat_template_kwargs)
    if "reasoning_effort" in kwargs:
        return tokenizer.apply_chat_template(messages, **kwargs)
    for effort in ("none", "low", None):
        try:
            if effort is not None:
                return tokenizer.apply_chat_template(
                    messages, reasoning_effort=effort, **kwargs
                )
            return tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:
            if effort is None:
                raise
    raise RuntimeError("unreachable")


def _sink_prefix_ids(tokenizer: Any) -> list[int]:
    if not _has_chat_template(tokenizer):
        return list(tokenizer.encode("Reference files:\n", add_special_tokens=False))
    rendered = _apply_chat_template(
        tokenizer,
        [{"role": "user", "content": f"Reference files:\n{_SENTINEL}"}],
        add_generation_prompt=False,
    )
    return list(
        tokenizer.encode(rendered.split(_SENTINEL, 1)[0], add_special_tokens=False)
    )


def _chat_direct_option_words(options: list[tuple[Any, str]]) -> list[str]:
    words: list[str] = []
    for value, _ in options:
        if value is True:
            words.append("YES")
        elif value is False:
            words.append("NO")
        else:
            words.append(str(value).strip().upper())
    return words


def _word_option_token_ids(tokenizer: Any, words: list[str]) -> list[list[int]]:
    """Resolve each chat_direct option word (e.g. YES/NO/UNKNOWN) to its token ID."""
    result: list[list[int]] = []
    seen: set[int] = set()
    for word in words:
        ids = list(tokenizer.encode(word, add_special_tokens=False))
        if not ids:
            raise ValueError(f"Option word {word!r} produced zero tokens")
        tid = int(ids[0])
        if tid in seen:
            raise ValueError(
                f"Option word {word!r} collides on token id {tid} with another option"
            )
        seen.add(tid)
        result.append([tid])
    return result


def _chat_direct_tail_ids(
    tokenizer: Any, instructions: str, options: list[tuple[Any, str]]
) -> list[int]:
    """Render frame/2.4 chat_direct readout tail (no Options: A/B/C, no Answer:)."""
    words = _chat_direct_option_words(options)
    if len(words) >= 3:
        word_spec = ", ".join(words[:-1]) + f", or {words[-1]}"
    elif len(words) == 2:
        word_spec = f"{words[0]} or {words[1]}"
    else:
        word_spec = words[0] if words else "YES, NO, or UNKNOWN"
    q_line = (
        instructions
        if instructions.lstrip().startswith("Question:")
        else f"Question: {instructions}"
    )
    body = (
        q_line
        if "Answer with exactly one word:" in q_line
        else f"{q_line}\nAnswer with exactly one word: {word_spec}."
    )
    if not _has_chat_template(tokenizer):
        return list(tokenizer.encode(f"\n{body}\n", add_special_tokens=False))
    template_str = getattr(tokenizer, "chat_template", "") or ""
    if "<|message_model|>" in template_str:
        return list(
            tokenizer.encode(
                f"\n{body}<|end_message|><|message_model|><|content_text|>",
                add_special_tokens=False,
            )
        )
    rendered = _apply_chat_template(
        tokenizer,
        [{"role": "user", "content": f"Reference files:\n{_SENTINEL}\n\n{body}"}],
        add_generation_prompt=True,
    )
    return list(
        tokenizer.encode(rendered.split(_SENTINEL, 1)[1], add_special_tokens=False)
    )


def _question_tail_ids(tokenizer: Any, question_text: str) -> list[int]:
    if not _has_chat_template(tokenizer):
        # Invariant: end right at ANSWER_PREFIX ("Answer:") with no trailing space
        # so base-model BPE leading-space option tokens (" A", " B") align naturally.
        return list(
            tokenizer.encode(
                f"\n\n{question_text}\n{ANSWER_PREFIX}", add_special_tokens=False
            )
        )
    rendered = _apply_chat_template(
        tokenizer,
        [
            {
                "role": "user",
                "content": f"Reference files:\n{_SENTINEL}\n\n{question_text}",
            },
            {"role": "assistant", "content": ANSWER_PREFIX},
        ],
        add_generation_prompt=False,
        continue_final_message=True,
    )
    return list(
        tokenizer.encode(rendered.split(_SENTINEL, 1)[1], add_special_tokens=False)
    )


def _render_chat_with_sentinel(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> tuple[str, str]:
    rendered_messages = inject_segment_sentinel(messages)
    if not _has_chat_template(tokenizer):
        parts = [f"{m['role']}: {m.get('content', '')}" for m in rendered_messages]
        rendered = "\n".join(parts)
        if rendered_messages[-1].get("role") != "assistant":
            rendered += "\nassistant:"
    else:
        needs_gen = rendered_messages[-1].get("role") != "assistant"
        template_str = getattr(tokenizer, "chat_template", "") or ""
        is_inkling_tmpl = "<|message_model|>" in template_str
        rendered = _apply_chat_template(
            tokenizer,
            rendered_messages,
            add_generation_prompt=needs_gen and not is_inkling_tmpl,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
        )
        if needs_gen and is_inkling_tmpl:
            rendered += "<|message_model|><|content_text|>"
    prefix_text, tail_text = rendered.split(_SENTINEL, 1)
    return prefix_text, tail_text


def _chat_prefix_and_tail_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> tuple[list[int], list[int]]:
    prefix_text, tail_text = _render_chat_with_sentinel(
        tokenizer,
        messages,
        tools=tools,
        chat_template_kwargs=chat_template_kwargs,
    )
    return (
        list(tokenizer.encode(prefix_text, add_special_tokens=False)),
        list(tokenizer.encode(tail_text, add_special_tokens=False)),
    )


def _chat_tail_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> list[int]:
    _, tail_text = _render_chat_with_sentinel(
        tokenizer,
        messages,
        tools=tools,
        chat_template_kwargs=chat_template_kwargs,
    )
    return list(tokenizer.encode(tail_text, add_special_tokens=False))


def _stop_token_ids(tokenizer: Any) -> set[int]:
    stops: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        stops.add(eos)
    elif isinstance(eos, (list, tuple, set)):
        stops.update(int(x) for x in eos)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        for tok in ("<|end_message|>", "<|content_model_end_sampling|>", "<|eot|>"):
            tid = convert(tok)
            if isinstance(tid, int) and tid >= 0:
                stops.add(tid)
    return stops


def _sample_next_token(logits: mx.array, temperature: float, top_p: float) -> int:
    row = logits.reshape(-1).astype(mx.float32)
    if temperature <= 0.0:
        return int(mx.argmax(row).item())
    probs = mx.softmax(row / temperature)
    if 0.0 < top_p < 1.0:
        sorted_idx = mx.argsort(-probs)
        sorted_probs = probs[sorted_idx]
        keep = (mx.cumsum(sorted_probs) - sorted_probs) < top_p
        filtered = mx.where(keep, sorted_probs, mx.zeros_like(sorted_probs))
        filtered = filtered / mx.maximum(mx.sum(filtered), 1e-12)
        pick = int(mx.random.categorical(mx.log(mx.maximum(filtered, 1e-12))).item())
        return int(sorted_idx[pick].item())
    return int(mx.random.categorical(mx.log(mx.maximum(probs, 1e-12))).item())


_CHECKPOINT_FP_LOCK = threading.Lock()
_CHECKPOINT_FP_CACHE: dict[tuple[Any, ...], str] = {}
_WEIGHT_SAMPLE_BYTES = 65536
_TOKENIZER_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
)


def _canonical_segment_path(path: str) -> str:
    if not path:
        return ""
    norm = posixpath.normpath(path.replace("\\", "/"))
    if norm.startswith("./"):
        norm = norm[2:]
    return norm


def _extract_quant_spec(cfg: dict[str, Any], *, fp16_activations: bool) -> str:
    keys = (
        "model_type",
        "quantization",
        "quantization_config",
        "trellis",
        "torch_dtype",
        "dtype",
    )
    spec: dict[str, Any] = {
        k: cfg[k] for k in keys if k in cfg and cfg[k] is not None
    }
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        text_spec = {
            k: text_cfg[k] for k in keys if k in text_cfg and text_cfg[k] is not None
        }
        if text_spec:
            spec["text_config"] = text_spec
    if fp16_activations:
        spec["fp16_activations"] = True
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def compute_checkpoint_fingerprint(
    model_dir: str | Path | None,
    *,
    fp16_activations: bool = False,
) -> str:
    """Compute a fast, deterministic checkpoint fingerprint from a model directory.

    Folds ``weights_hash`` (weight manifest + safetensors headers + start/mid/end
    payload samples so fine-tunes/LoRA merges with identical tensor shapes always
    differ), ``quant_spec`` (quantization/trellis/dtype config + activation recast),
    and ``tokenizer_hash`` (tokenizer & chat-template files) into one SHA-256 hex ID.
    Returns ``""`` if ``model_dir`` is not an existing directory on disk.
    """
    if not model_dir:
        return ""
    root = Path(model_dir).expanduser()
    if not root.is_dir():
        return ""
    try:
        resolved = root.resolve()
    except OSError:
        resolved = root

    cfg_path = resolved / "config.json"
    cfg_stat = cfg_path.stat() if cfg_path.is_file() else None
    weight_files = sorted(
        p
        for p in resolved.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix == ".safetensors"
    )
    if not weight_files:
        weight_files = sorted(
            p
            for p in resolved.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix in {".npz", ".bin", ".gguf"}
        )
    index_path = resolved / "model.safetensors.index.json"
    index_stat = index_path.stat() if index_path.is_file() else None
    tok_files = [
        resolved / name
        for name in _TOKENIZER_FILES
        if (resolved / name).is_file()
    ]

    cache_key = (
        str(resolved),
        bool(fp16_activations),
        None if cfg_stat is None else (cfg_stat.st_size, cfg_stat.st_mtime_ns),
        None if index_stat is None else (index_stat.st_size, index_stat.st_mtime_ns),
        tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in weight_files),
        tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in tok_files),
    )
    with _CHECKPOINT_FP_LOCK:
        cached = _CHECKPOINT_FP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # 1. quant_spec
    cfg_obj: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg_obj = loaded
        except (OSError, ValueError):
            cfg_obj = {}
    quant_spec = _extract_quant_spec(cfg_obj, fp16_activations=fp16_activations)

    # 2. weights_hash
    wh = hashlib.sha256()
    if index_path.is_file():
        try:
            idx_bytes = index_path.read_bytes()
            wh.update(b"index:")
            wh.update(len(idx_bytes).to_bytes(8, "little"))
            wh.update(idx_bytes)
        except OSError:
            pass
    for wf in weight_files:
        try:
            size = wf.stat().st_size
            name_b = wf.name.encode("utf-8")
            wh.update(len(name_b).to_bytes(8, "little"))
            wh.update(name_b)
            wh.update(size.to_bytes(8, "little"))
            with wf.open("rb") as f:
                data_start = 0
                if wf.suffix == ".safetensors" and size >= 8:
                    hdr_len = struct.unpack("<Q", f.read(8))[0]
                    if hdr_len <= min(size - 8, 64 * 1024 * 1024):
                        wh.update(hdr_len.to_bytes(8, "little"))
                        wh.update(f.read(hdr_len))
                        data_start = 8 + hdr_len
                payload_len = max(0, size - data_start)
                if payload_len > 0:
                    sample_offsets = [data_start]
                    if payload_len > _WEIGHT_SAMPLE_BYTES:
                        mid = data_start + max(0, (payload_len - _WEIGHT_SAMPLE_BYTES) // 2)
                        end = data_start + max(0, payload_len - _WEIGHT_SAMPLE_BYTES)
                        sample_offsets.extend((mid, end))
                    for off in sample_offsets:
                        f.seek(off)
                        chunk = f.read(_WEIGHT_SAMPLE_BYTES)
                        wh.update(off.to_bytes(8, "little"))
                        wh.update(len(chunk).to_bytes(8, "little"))
                        wh.update(chunk)
        except OSError:
            continue
    weights_hash = wh.hexdigest()

    # 3. tokenizer_hash
    th = hashlib.sha256()
    for tf in tok_files:
        try:
            raw = tf.read_bytes()
            name_b = tf.name.encode("utf-8")
            th.update(len(name_b).to_bytes(8, "little"))
            th.update(name_b)
            th.update(len(raw).to_bytes(8, "little"))
            th.update(raw)
        except OSError:
            continue
    tokenizer_hash = th.hexdigest()

    fp = hashlib.sha256()
    for part in ("ckpt-v1", weights_hash, quant_spec, tokenizer_hash):
        encoded = part.encode("utf-8")
        fp.update(len(encoded).to_bytes(8, "little"))
        fp.update(encoded)
    digest = fp.hexdigest()
    with _CHECKPOINT_FP_LOCK:
        _CHECKPOINT_FP_CACHE[cache_key] = digest
    return digest


def _segment_digest(
    model_key: str,
    frame: str,
    path: str,
    content: str,
    codec: str = DEFAULT_SEGMENT_CODEC,
    checkpoint_fingerprint: str = "",
) -> str:
    digest = hashlib.sha256()
    codec_parts = (
        (str(_QUANT_BITS), str(_QUANT_GROUP_SIZE))
        if codec == CODEC_AFFINE4_G64
        else (codec,)
    )
    canonical_path = _canonical_segment_path(path)
    parts = [model_key, frame, *codec_parts, canonical_path, content]
    if checkpoint_fingerprint:
        parts.insert(1, checkpoint_fingerprint)
    for part in parts:
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _repeat_or_keep(arr: mx.array | None, batch_size: int) -> mx.array | None:
    if arr is None or batch_size == 1:
        return arr
    return mx.repeat(arr, batch_size, axis=0)


def clone_inkling_cache(cache: list, batch_size: int = 1) -> list:
    """Return a mutable shallow copy of a segment-model cache, optionally batched."""
    cloned = []
    for entry in cache:
        if isinstance(entry, SparseNoPEKVCache):
            if batch_size == 1:
                cloned.append(entry.clone())
            else:
                cloned.append(BatchSparseNoPEKVCache([entry.clone() for _ in range(batch_size)]))
        elif isinstance(entry, BatchSparseNoPEKVCache):
            cloned.append(BatchSparseNoPEKVCache([lane.clone() for lane in entry.lanes]))
        elif _is_rotating_cache(entry):
            c = type(entry)(max_size=entry.max_size, keep=getattr(entry, "keep", 0))
            c.keys = _repeat_or_keep(entry.keys, batch_size)
            c.values = _repeat_or_keep(entry.values, batch_size)
            c.offset = entry.offset
            c._idx = entry._idx
            cloned.append(c)
        elif hasattr(entry, "keys") and hasattr(entry, "offset"):
            c = type(entry)()
            c.keys = _repeat_or_keep(
                None if entry.keys is None else entry.keys[..., : entry.offset, :],
                batch_size,
            )
            c.values = _repeat_or_keep(
                None if entry.values is None else entry.values[..., : entry.offset, :],
                batch_size,
            )
            c.offset = entry.offset
            cloned.append(c)
        else:
            c = (
                inkling_cache.ArraysCache(len(entry.cache), window=entry.window)
                if isinstance(entry, inkling_cache.ArraysCache)
                else type(entry)(len(entry.cache))
            )
            c.cache = [_repeat_or_keep(arr, batch_size) for arr in entry.cache]
            cloned.append(c)
    return cloned


def make_shared_prefix_cache(base_cache: list, batch_size: int) -> list:
    """Build a zero-copy read-only view of a single-row Inkling 2 cache for one-shot tail scoring."""
    shared = []
    for entry in base_cache:
        if isinstance(entry, SparseNoPEKVCache):
            shared.append(
                entry.clone()
                if batch_size == 1
                else BatchSparseNoPEKVCache([entry.clone() for _ in range(batch_size)])
            )
        elif hasattr(entry, "keys") and hasattr(entry, "offset"):
            if entry.keys is None or entry.offset <= 0:
                shared.append(type(entry)())
            else:
                shared.append(
                    inkling_cache.SharedPrefixKVCache(
                        entry.keys[..., : entry.offset, :],
                        entry.values[..., : entry.offset, :],
                        getattr(entry, "left_padding", None),
                    )
                )
        elif isinstance(entry, inkling_cache.ArraysCache):
            shared.append(
                inkling_cache.EphemeralSlidingCache(
                    entry.cache, entry.window, batch_size
                )
            )
        else:
            shared.append(inkling_cache.EphemeralConvCache(entry.cache, batch_size))
    return shared


def _cache_batch_size(cache: list) -> int:
    for entry in cache:
        if hasattr(entry, "keys") and entry.keys is not None:
            return int(entry.keys.shape[0])
        if hasattr(entry, "cache"):
            for arr in entry.cache:
                if arr is not None:
                    return int(arr.shape[0])
    return 1


def _is_shared_prefix_cache(cache: list) -> bool:
    return any(isinstance(c, inkling_cache.SharedPrefixKVCache) for c in cache)


def _pack_tail_batches(
    tails: list[list[int]],
    order: list[int],
    max_batch: int,
    token_budget: int,
) -> list[list[int]]:
    batches: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        tail_len = len(tails[idx])
        if cur and (
            len(cur) >= max_batch or (len(cur) + 1) * tail_len > token_budget
        ):
            batches.append(cur)
            cur = []
        cur.append(idx)
    if cur:
        batches.append(cur)
    return batches


def _cache_nbytes(cache: list) -> int:
    total = 0
    for entry in cache:
        if isinstance(entry, (SparseNoPEKVCache, BatchSparseNoPEKVCache)):
            total += entry.nbytes()
        elif _is_rotating_cache(entry):
            if entry.keys is not None:
                total += entry.keys.nbytes + entry.values.nbytes
        elif hasattr(entry, "keys") and hasattr(entry, "offset"):
            if entry.keys is not None:
                total += entry.keys[..., : entry.offset, :].nbytes
                total += entry.values[..., : entry.offset, :].nbytes
        else:
            total += sum(arr.nbytes for arr in entry.cache if arr is not None)
    return total


def make_pack_cache(sink_cache: list, batch_size: int) -> list:
    """Mutable global KVCache + ephemeral sliding/conv views for segment packing without tail snapshots."""
    out = []
    for entry in sink_cache:
        if _is_rotating_cache(entry):
            c = type(entry)(max_size=entry.max_size, keep=getattr(entry, "keep", 0))
            c.keys = _repeat_or_keep(entry.keys, batch_size)
            c.values = _repeat_or_keep(entry.values, batch_size)
            c.offset = entry.offset
            c._idx = entry._idx
            out.append(c)
        elif hasattr(entry, "keys") and hasattr(entry, "offset"):
            c = type(entry)()
            c.keys = _repeat_or_keep(entry.keys[..., : entry.offset, :], batch_size)
            c.values = _repeat_or_keep(entry.values[..., : entry.offset, :], batch_size)
            c.offset = entry.offset
            out.append(c)
        elif isinstance(entry, inkling_cache.ArraysCache):
            out.append(
                inkling_cache.EphemeralSlidingCache(entry.cache, entry.window, batch_size)
            )
        else:
            out.append(inkling_cache.EphemeralConvCache(entry.cache, batch_size))
    return out


def _call_hidden(inner: Any, chunk: mx.array, cache: list) -> mx.array:
    if _is_muse_glimmer_model(inner):
        return inner.model(chunk, cache=cache)
    return inner.model(chunk, cache, None, capture={})


def _prefill_hidden_only(inner: Any, tokens: mx.array, cache: list, eval_kv: list[int] | None = None) -> None:
    use_body = callable(getattr(inner, "model", None)) and not getattr(
        inner.model, "_reference_visits", None
    )
    total = int(tokens.shape[1])
    pos = 0
    while pos < total:
        end = min(total, pos + _PREFILL_STEP)
        chunk = tokens[:, pos:end]
        if use_body:
            _call_hidden(inner, chunk, cache)
        else:
            inner(chunk, cache=cache)
        if eval_kv is not None:
            mx.eval([cache[idx].state for idx in eval_kv])
        else:
            mx.eval([c.state for c in cache])
        pos = end


def _prefill_tokens(inner: Any, token_ids: list[int], cache: list) -> mx.array:
    arr = mx.array(token_ids, dtype=mx.int32)[None]
    pos = 0
    logits = None
    while pos < len(token_ids):
        end = min(len(token_ids), pos + _PREFILL_STEP)
        logits = _extract_logits(inner(arr[:, pos:end], cache=cache))
        mx.eval(logits[:, -1:], [c.state for c in cache])
        pos = end
    return logits[:, -1, :]


def _prefill_embeds(inner: Any, embeds: mx.array, cache: list) -> None:
    total = int(embeds.shape[1])
    pos = 0
    is_glimmer = _is_muse_glimmer_model(inner)
    while pos < total:
        end = min(total, pos + _PREFILL_STEP)
        chunk = embeds[:, pos:end, :]
        if is_glimmer:
            inner(None, cache=cache, inputs_embeds=chunk)
        else:
            inner(None, cache=cache, input_embeddings=chunk)
        mx.eval([c.state for c in cache])
        pos = end


def _decode_data_uri_image(uri: str, max_side: int | None = None) -> Image.Image:
    if not uri.startswith("data:image/") or ";base64," not in uri:
        raise ValueError("images must be base64 data URLs (data:image/...;base64,...)")
    raw = base64.b64decode(uri.split(";base64,", 1)[1], validate=True)
    img = Image.open(io.BytesIO(raw))
    img.load()
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize(
            (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))),
            Image.Resampling.BICUBIC,
        )
    return img


def _special_id(tokenizer: Any, token: str, fallback: int) -> int:
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        tid = convert(token)
        if isinstance(tid, int) and tid >= 0:
            return tid
    encoded = tokenizer.encode(token, add_special_tokens=False)
    return int(encoded[0]) if encoded else fallback


def _build_tail_inputs(
    inner: Any,
    tokenizer: Any,
    trailing_text: str,
    images: list[str] | None,
    max_image_side: int | None = None,
    *,
    frame: str = DEFAULT_SEGMENT_FRAME,
) -> tuple[list[int], mx.array | None]:
    if trailing_text:
        if frame == FRAME_CHAT_DIRECT and trailing_text.startswith("<|"):
            tail_text = (
                trailing_text if trailing_text.endswith("\n") else f"{trailing_text}\n"
            )
        else:
            tail_text = f"\n{trailing_text}\n"
        text_ids = list(tokenizer.encode(tail_text, add_special_tokens=False))
    else:
        text_ids = []
    if not images:
        return text_ids, None
    pil_images = [_decode_data_uri_image(uri, max_side=max_image_side) for uri in images]
    processed = Inkling2ImageProcessor().preprocess(pil_images)
    pixel_values = mx.array(processed["pixel_values"])
    grid_thw = mx.array(processed["image_grid_thw"])
    features = inner.encode_image(pixel_values, grid_thw)
    counts = [int(r * c) for _, r, c in processed["image_grid_thw"].tolist()]

    image_tok_id = int(
        getattr(getattr(inner, "args", None), "image_token_id", 200054)
    )
    end_msg = _special_id(tokenizer, "<|end_message|>", 200010)
    msg_user = _special_id(tokenizer, "<|message_user|>", 200000)
    content_img = _special_id(tokenizer, "<|content_image|>", 200005)
    content_txt = _special_id(tokenizer, "<|content_text|>", 200004)

    # Invariant: wrap each image in Inkling 2's native <|content_image|> message
    # block and reopen <|content_text|> so question tails continue seamlessly.
    tail_ids = list(text_ids)
    for count in counts:
        tail_ids.extend((end_msg, msg_user, content_img))
        tail_ids.extend([image_tok_id] * count)
        tail_ids.append(end_msg)
    tail_ids.extend((msg_user, content_txt))

    embeds = inner.embed_inputs(mx.array(tail_ids, dtype=mx.int32)[None], features=features)
    mx.eval(embeds)
    return tail_ids, embeds


def _gather_inkling_cache(cache: list, row_indices: list[int]) -> list:
    idx_arr = mx.array(row_indices, dtype=mx.int32)
    gathered = []
    for entry in cache:
        if _is_rotating_cache(entry):
            c = type(entry)(max_size=entry.max_size, keep=getattr(entry, "keep", 0))
            c.keys = None if entry.keys is None else entry.keys[idx_arr]
            c.values = None if entry.values is None else entry.values[idx_arr]
            c.offset = entry.offset
            c._idx = entry._idx
            gathered.append(c)
        elif hasattr(entry, "keys") and hasattr(entry, "offset"):
            c = type(entry)()
            c.keys = (
                None
                if entry.keys is None
                else entry.keys[..., : entry.offset, :][idx_arr]
            )
            c.values = (
                None
                if entry.values is None
                else entry.values[..., : entry.offset, :][idx_arr]
            )
            c.offset = entry.offset
            gathered.append(c)
        else:
            c = (
                inkling_cache.ArraysCache(len(entry.cache), window=entry.window)
                if isinstance(entry, inkling_cache.ArraysCache)
                else type(entry)(len(entry.cache))
            )
            c.cache = [
                None if arr is None else arr[idx_arr] for arr in entry.cache
            ]
            gathered.append(c)
    return gathered


def _stack_adapters_for_slots(
    slot_adapters: list[ResidentInklingAdapter | None],
) -> dict[int, dict[str, tuple[mx.array, mx.array]]] | None:
    if not slot_adapters or all(a is None for a in slot_adapters):
        return None
    first = slot_adapters[0]
    if all(a is first for a in slot_adapters):
        return first.layers
    # Collect all (layer_idx, target) touched by any active slot and pad to r_max.
    targets: dict[tuple[int, str], tuple[int, int, int, mx.Dtype]] = {}
    for adapter in slot_adapters:
        if adapter is None:
            continue
        for layer_idx, deltas in adapter.layers.items():
            for name, (a, b) in deltas.items():
                key = (layer_idx, name)
                rank, in_d = int(a.shape[0]), int(a.shape[1])
                out_d = int(b.shape[1])
                prev = targets.get(key)
                if prev is None or rank > prev[0]:
                    targets[key] = (rank, in_d, out_d, a.dtype)
    stacked: dict[int, dict[str, tuple[mx.array, mx.array]]] = {}
    for (layer_idx, name), (r_max, in_d, out_d, dtype) in targets.items():
        a_slots: list[mx.array] = []
        b_slots: list[mx.array] = []
        for adapter in slot_adapters:
            pair = (
                None
                if adapter is None
                else adapter.layers.get(layer_idx, {}).get(name)
            )
            if pair is None:
                a_slots.append(mx.zeros((r_max, in_d), dtype=dtype))
                b_slots.append(mx.zeros((r_max, out_d), dtype=dtype))
            else:
                a, b = pair
                pad = r_max - int(a.shape[0])
                if pad > 0:
                    a = mx.pad(a, [(0, pad), (0, 0)])
                    b = mx.pad(b, [(0, pad), (0, 0)])
                a_slots.append(a)
                b_slots.append(b)
        stacked.setdefault(layer_idx, {})[name] = (
            mx.stack(a_slots, axis=0),
            mx.stack(b_slots, axis=0),
        )
    return stacked


def _prefill_tokens_batched(inner: Any, token_ids: list[int], cache: list, batch_size: int) -> None:
    arr = mx.broadcast_to(mx.array(token_ids, dtype=mx.int32)[None], (batch_size, len(token_ids)))
    pos = 0
    while pos < len(token_ids):
        end = min(len(token_ids), pos + _PREFILL_STEP)
        inner(arr[:, pos:end], cache=cache)
        mx.eval([c.state for c in cache])
        pos = end


def _prefill_embeds_batched(inner: Any, embeds: mx.array, cache: list, batch_size: int) -> None:
    batched = embeds if batch_size == 1 else mx.repeat(embeds, batch_size, axis=0)
    _prefill_embeds(inner, batched, cache)


@contextmanager
def active_inkling_adapter(
    inner: Any,
    adapter: ResidentInklingAdapter | dict[int, dict[str, tuple[mx.array, mx.array]]] | None,
):
    """Temporarily activate an unmerged resident or stacked 3D aLoRA on Inkling 2 attention layers."""
    if adapter is None:
        yield
        return
    layer_map = adapter.layers if hasattr(adapter, "layers") else adapter
    if not layer_map:
        yield
        return
    layers = inner.model.layers
    touched = []
    try:
        for idx, deltas in layer_map.items():
            attn = layers[idx].attn
            object.__setattr__(attn, "_omlx_alora", deltas)
            touched.append(attn)
        yield
    finally:
        for attn in touched:
            object.__setattr__(attn, "_omlx_alora", None)


class InklingAdapterRegistry:
    """Thread-safe LRU cache of resident unmerged Inkling 2 aLoRA adapters."""

    def __init__(self, max_bytes: int = _DEFAULT_ADAPTER_BYTES):
        self.max_bytes = max(0, int(max_bytes))
        self.nbytes = 0
        self._entries: OrderedDict[tuple[str, str], ResidentInklingAdapter] = OrderedDict()
        self._lock = threading.Lock()

    def get(
        self, model: Any, model_key: str, adapter_name: str, path: str | Path
    ) -> ResidentInklingAdapter:
        """Return a resident adapter, hot-reloading from disk whenever its fingerprint changes."""
        fp = adapter_fingerprint(path, allow_alora=True)
        key = (model_key, adapter_name)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None and cached.fingerprint == fp:
                self._entries.move_to_end(key)
                return cached
        inner = _unwrap_inkling(model)
        loaded = load_inkling_resident_adapter(inner, path)
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self.nbytes -= old.nbytes
            if loaded.nbytes <= self.max_bytes:
                while self._entries and self.nbytes + loaded.nbytes > self.max_bytes:
                    _, evicted = self._entries.popitem(last=False)
                    self.nbytes -= evicted.nbytes
                self._entries[key] = loaded
                self.nbytes += loaded.nbytes
        return loaded

    def invalidate(self, adapter_name: str | None = None) -> int:
        """Evict one named adapter or all resident adapters from unified RAM."""
        with self._lock:
            keys = [
                k for k in self._entries if adapter_name is None or k[1] == adapter_name
            ]
            for key in keys:
                evicted = self._entries.pop(key)
                self.nbytes -= evicted.nbytes
            return len(keys)

    def list_entries(self) -> list[dict[str, Any]]:
        """Describe resident adapters currently loaded in unified RAM."""
        with self._lock:
            return [
                {
                    "model": model_key,
                    "name": name,
                    "path": adapter.path,
                    "fingerprint": adapter.fingerprint,
                    "ranks": list(adapter.ranks),
                    "layers": sorted(adapter.layers),
                    "nbytes": adapter.nbytes,
                }
                for (model_key, name), adapter in self._entries.items()
            ]


def _lm_head_rows(head: Any, ids: mx.array) -> mx.array:
    if isinstance(head, nn.QuantizedLinear | nn.QuantizedEmbedding):
        biases = head.get("biases")
        return mx.dequantize(
            head.weight[ids],
            head.scales[ids],
            None if biases is None else biases[ids],
            group_size=head.group_size,
            bits=head.bits,
            mode=getattr(head, "mode", "affine"),
        )
    return head.weight[ids]


def _prefill_batched_option_logits(
    inner: Any,
    tails: list[list[int]],
    cache: list,
    option_ids: mx.array,
    *,
    lm_head_rows: mx.array | None = None,
    return_logsumexp: bool = False,
) -> mx.array | tuple[mx.array, mx.array]:
    batch_size = len(tails)
    lengths = [len(t) for t in tails]
    total = max(lengths)
    padded = np.zeros((batch_size, total), dtype=np.int32)
    for row, tail in enumerate(tails):
        padded[row, : len(tail)] = tail
    tokens = mx.array(padded)
    use_hidden = (
        hasattr(inner, "lm_head")
        and callable(getattr(inner, "model", None))
        and not getattr(inner.model, "_reference_visits", None)
    )
    if use_hidden and total <= _PREFILL_STEP and _is_shared_prefix_cache(cache):
        out = _call_hidden(inner, tokens, cache)
        last_idx = mx.array([length - 1 for length in lengths], dtype=mx.int32)
        stacked = out[mx.arange(batch_size, dtype=mx.int32), last_idx]
    else:
        final_rows: list[mx.array | None] = [None] * batch_size
        start = 0
        while start < total:
            end = min(total, start + _PREFILL_STEP)
            chunk = tokens[:, start:end]
            out = (
                _call_hidden(inner, chunk, cache)
                if use_hidden
                else _extract_logits(inner(chunk, cache=cache))
            )
            to_eval: list[Any] = [[c.state for c in cache]]
            for row, length in enumerate(lengths):
                target = length - 1
                if start <= target < end:
                    final_rows[row] = out[row, target - start]
                    to_eval.append(final_rows[row])
            mx.eval(*to_eval)
            start = end
        stacked = mx.stack(final_rows, axis=0)
    if not use_hidden:
        full_f32 = stacked.astype(mx.float32)
        opt_logits = full_f32[:, option_ids]
        if return_logsumexp:
            log_z = mx.logsumexp(full_f32, axis=-1)
            mx.eval(opt_logits, log_z)
            return opt_logits, log_z
        return opt_logits
    # Invariant: accumulate option logits and softcap in fp32 so bf16 ULP steps
    # (0.125 in [16, 32)) do not quantize decision probabilities into ties.
    rows = (
        _lm_head_rows(inner.lm_head, option_ids).astype(mx.float32)
        if lm_head_rows is None
        else lm_head_rows
    )
    logits = stacked.astype(mx.float32) @ rows.T
    bias = getattr(inner.lm_head, "bias", None)
    if bias is not None:
        logits = logits + bias[option_ids].astype(mx.float32)
    output_multiplier = float(getattr(inner, "output_multiplier", 1.0) or 1.0)
    if output_multiplier != 1.0:
        logits = logits * output_multiplier
    softcap = float(
        getattr(inner, "_softcap", 0.0)
        or getattr(inner, "final_logit_softcapping", 0.0)
        or 0.0
    )
    if softcap > 0.0:
        logits = softcap * mx.tanh(logits / softcap)
    vocab_bias = getattr(inner, "_vocab_bias", None)
    if vocab_bias is not None:
        logits = logits + vocab_bias[option_ids].astype(mx.float32)
    if return_logsumexp:
        logits_from_hidden = getattr(inner, "logits_from_hidden", None)
        if callable(logits_from_hidden):
            full_logits = logits_from_hidden(stacked).astype(mx.float32)
        else:
            head = inner.lm_head
            full_logits = (
                head.as_linear(stacked)
                if isinstance(head, (nn.Embedding, nn.QuantizedEmbedding))
                else head(stacked)
            ).astype(mx.float32)
            if output_multiplier != 1.0:
                full_logits = full_logits * output_multiplier
            if softcap > 0.0:
                full_logits = softcap * mx.tanh(full_logits / softcap)
            if vocab_bias is not None:
                full_logits = full_logits + vocab_bias.astype(mx.float32)
        log_z = mx.logsumexp(full_logits, axis=-1)
        mx.eval(logits, log_z)
        return logits, log_z
    mx.eval(logits)
    return logits


def score_shared_prefix_tails(
    model: Any,
    base_cache: list,
    tails: list[list[int]],
    option_ids: mx.array | list[int],
    *,
    max_batch: int = _MAX_SHARED_TAIL_BATCH,
    token_budget: int = _SHARED_TAIL_TOKEN_BUDGET,
) -> mx.array:
    """Score arbitrary variable-length query tails over a shared mounted Inkling 2 prefix."""
    inner = _unwrap_inkling(model)
    opt = (
        option_ids
        if isinstance(option_ids, mx.array)
        else mx.array(option_ids, dtype=mx.int32)
    )
    if not tails:
        return mx.zeros((0, int(opt.shape[0])), dtype=mx.float32)
    use_hidden = (
        hasattr(inner, "lm_head")
        and callable(getattr(inner, "model", None))
        and not getattr(inner.model, "_reference_visits", None)
    )
    lm_rows = (
        _lm_head_rows(inner.lm_head, opt).astype(mx.float32) if use_hidden else None
    )
    can_share = (
        use_hidden
        and not _is_muse_glimmer_model(inner)
        and _cache_batch_size(base_cache) == 1
    )
    order = sorted(range(len(tails)), key=lambda i: len(tails[i]))
    batches = (
        _pack_tail_batches(tails, order, max_batch, token_budget)
        if can_share
        else [order[s : s + _MAX_TAIL_BATCH] for s in range(0, len(order), _MAX_TAIL_BATCH)]
    )
    out_rows: list[mx.array | None] = [None] * len(tails)
    for indices in batches:
        batch_tails = [tails[i] for i in indices]
        # Invariant: shared read-only caches handle single-chunk tails (<= _PREFILL_STEP);
        # multi-chunk tails fall back to a mutable cloned cache.
        if can_share and max(len(t) for t in batch_tails) <= _PREFILL_STEP:
            work_cache = make_shared_prefix_cache(base_cache, len(batch_tails))
        else:
            work_cache = clone_inkling_cache(base_cache, batch_size=len(batch_tails))
        logits = _prefill_batched_option_logits(
            inner, batch_tails, work_cache, opt, lm_head_rows=lm_rows
        )
        for row, idx in enumerate(indices):
            out_rows[idx] = logits[row]
    return mx.stack(out_rows, axis=0)


def _snapshot_tail(cache: list, global_indices: set[int]) -> tuple[dict, int]:
    tail: dict[int, tuple[str, Any, tuple]] = {}
    nbytes = 0
    to_eval: list[mx.array] = []
    for idx, entry in enumerate(cache):
        if idx in global_indices:
            continue
        if _is_rotating_cache(entry):
            snap = (
                None if entry.keys is None else mx.contiguous(entry.keys),
                None if entry.values is None else mx.contiguous(entry.values),
            )
            tail[idx] = (
                "rotating",
                (entry.max_size, getattr(entry, "keep", 0), entry.offset, entry._idx),
                snap,
            )
        elif isinstance(entry, inkling_cache.ArraysCache):
            snap = entry.snapshot_state()
            tail[idx] = ("sliding", entry.window, snap)
        else:
            snap = tuple(
                None if arr is None else mx.contiguous(arr) for arr in entry.cache
            )
            tail[idx] = ("arrays", len(entry.cache), snap)
        for arr in snap:
            if arr is not None:
                to_eval.append(arr)
                nbytes += arr.nbytes
    if to_eval:
        mx.eval(to_eval)
    return tail, nbytes


_SAFE_SEGMENT_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


@dataclass
class KVSegment:
    """Compact quantized global NoPE KV slice for one framed document."""

    segment_id: str
    model_key: str
    frame: str
    path: str
    tokens: int
    global_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]]
    tail_ids: np.ndarray
    kv_bytes: int
    codec: str = DEFAULT_SEGMENT_CODEC
    checkpoint_fingerprint: str = ""
    tail: dict[int, tuple[str, Any, tuple]] | None = None
    tail_bytes: int = 0

    @property
    def nbytes(self) -> int:
        return self.kv_bytes + self.tail_bytes + self.tail_ids.nbytes


InklingSegment = KVSegment


def _segment_meta_dict(seg: KVSegment) -> dict[str, Any]:
    meta = {
        "segment_id": seg.segment_id,
        "model_key": seg.model_key,
        "frame": seg.frame,
        "path": seg.path,
        "tokens": seg.tokens,
        "codec": seg.codec,
        "codec_version": _CODEC_VERSIONS[seg.codec],
        "kv_indices": sorted(seg.global_kv),
        "quant_parts": len(next(iter(seg.global_kv.values()))[0]),
        "k_parts": {str(idx): len(qk) for idx, (qk, _) in seg.global_kv.items()},
        "v_parts": {str(idx): len(qv) for idx, (_, qv) in seg.global_kv.items()},
    }
    if seg.checkpoint_fingerprint:
        meta["checkpoint_fingerprint"] = seg.checkpoint_fingerprint
    return meta


def _segment_arrays_dict(seg: KVSegment) -> dict[str, mx.array]:
    arrays: dict[str, mx.array] = {
        "tail_ids": mx.array(seg.tail_ids, dtype=mx.int32)
    }
    for kv_idx, (qk, qv) in seg.global_kv.items():
        for part_idx, arr in enumerate(qk):
            arrays[f"k.{kv_idx}.{part_idx}"] = arr
        for part_idx, arr in enumerate(qv):
            arrays[f"v.{kv_idx}.{part_idx}"] = arr
    return arrays


def _deserialize_segment(meta: dict[str, Any], weights_path: Path) -> KVSegment:
    seg_id = str(meta.get("segment_id", ""))
    if not _SAFE_SEGMENT_ID.match(seg_id):
        raise ValueError(f"Invalid segment_id: {seg_id!r}")
    codec = str(meta.get("codec", CODEC_AFFINE4_G64))
    if codec not in _SUPPORTED_CODECS:
        raise ValueError(f"Unsupported segment codec: {codec!r}")
    version = meta.get("codec_version")
    if version is not None and int(version) != _CODEC_VERSIONS[codec]:
        raise ValueError(
            f"Unsupported codec_version {version!r} for codec {codec!r}"
        )
    default_parts = int(meta["quant_parts"])
    k_parts_map = meta.get("k_parts")
    v_parts_map = meta.get("v_parts")
    if codec == CODEC_AFFINE4_G64 and default_parts != 3:
        raise ValueError("affine4_g64 requires 3 quant parts")
    if codec == CODEC_KIVI2_G64_SINK16 and default_parts not in (1, 4):
        raise ValueError("kivi2_g64_sink16 requires 1 or 4 quant parts")
    if codec in RHT_CODECS and (k_parts_map is None or v_parts_map is None):
        raise ValueError(f"{codec} requires k_parts and v_parts metadata")
    if codec == CODEC_SPARSE_NOPE_K3V2 and (k_parts_map is None or v_parts_map is None):
        raise ValueError(f"{codec} requires k_parts and v_parts metadata")
    arrays = mx.load(str(weights_path))
    # Invariant: materialize on the loading thread so lazy graphs never
    # capture a CPU stream belonging to another thread.
    mx.eval(list(arrays.values()))
    global_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = {}
    kv_bytes = 0
    for kv_idx in meta["kv_indices"]:
        nk = int(k_parts_map[str(kv_idx)]) if k_parts_map is not None else default_parts
        nv = int(v_parts_map[str(kv_idx)]) if v_parts_map is not None else default_parts
        qk = tuple(arrays[f"k.{kv_idx}.{p}"] for p in range(nk))
        qv = tuple(arrays[f"v.{kv_idx}.{p}"] for p in range(nv))
        global_kv[int(kv_idx)] = (qk, qv)
        kv_bytes += sum(a.nbytes for a in qk) + sum(a.nbytes for a in qv)
    tail_ids = np.asarray(arrays["tail_ids"].tolist(), dtype=np.int32)
    return KVSegment(
        segment_id=seg_id,
        model_key=str(meta["model_key"]),
        frame=str(meta["frame"]),
        path=str(meta.get("path", "")),
        tokens=int(meta["tokens"]),
        global_kv=global_kv,
        tail_ids=tail_ids,
        kv_bytes=kv_bytes,
        codec=codec,
        checkpoint_fingerprint=str(meta.get("checkpoint_fingerprint") or ""),
    )


class KVSegmentStore:
    """Thread-safe LRU store of NoPE KV segments with optional SSD backing and remote upstream."""

    def __init__(
        self,
        max_bytes: int | None = None,
        disk_dir: str | Path | None = None,
        codec: str = DEFAULT_SEGMENT_CODEC,
        max_disk_bytes: int | None = None,
        upstream_url: str | Sequence[str] | None = None,
        sparse_top_k: int = SPARSE_NOPE_DEFAULT_TOP_K,
    ):
        if codec not in _SUPPORTED_CODECS:
            raise ValueError(f"Unsupported KV segment codec: {codec!r}")
        self.codec = codec
        self.sparse_top_k = max(1, int(sparse_top_k))
        self.max_bytes = (
            _default_store_bytes() if max_bytes is None else max(0, int(max_bytes))
        )
        self.max_disk_bytes = (
            None if max_disk_bytes is None else max(0, int(max_disk_bytes))
        )
        self.upstream_urls: tuple[str, ...] = _parse_upstream_urls(upstream_url)
        self.upstream_url: str | None = (
            ",".join(self.upstream_urls) if self.upstream_urls else None
        )
        self.disk_dir = Path(disk_dir) if disk_dir else None
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self.nbytes = 0
        self.disk_bytes = 0
        self.disk_evictions = 0
        self.hits = 0
        self.misses = 0
        self.upstream_fetches = 0
        self._segments: OrderedDict[str, KVSegment] = OrderedDict()
        self._disk_entries: OrderedDict[str, int] = OrderedDict()
        self._upstream_hints: OrderedDict[str, str] = OrderedDict()
        self._upstream_rr = 0
        self._sinks: dict[tuple[str, str], tuple[int, list]] = {}
        self._custom_sinks: OrderedDict[tuple[str, str], tuple[int, list]] = (
            OrderedDict()
        )
        self._mounted_prefixes: OrderedDict[
            tuple[str, tuple[str, ...], str, int], tuple[list, int, int]
        ] = OrderedDict()
        self._lock = threading.Lock()
        self._http: httpx.Client | None = None
        if self.disk_dir is not None:
            self._scan_disk_entries()

    def __len__(self) -> int:
        with self._lock:
            return len(self._segments)

    def _get_or_build_sink(
        self, inner: Any, tokenizer: Any, model_key: str, frame: str
    ) -> tuple[int, list, bool]:
        sink_key = (model_key, frame)
        with self._lock:
            cached = self._sinks.get(sink_key)
        if cached is not None:
            return (*cached, False)
        sink_ids = _sink_prefix_ids(tokenizer)
        sink_cache = inner.make_cache()
        _prefill_tokens(inner, sink_ids, sink_cache)
        result = (len(sink_ids), sink_cache)
        with self._lock:
            self._sinks[sink_key] = result
        return (*result, True)

    def _get_or_build_custom_sink(
        self,
        inner: Any,
        tokenizer: Any,
        model_key: str,
        frame: str,
        custom_sink_ids: list[int],
    ) -> tuple[int, list, bool]:
        if not custom_sink_ids:
            return self._get_or_build_sink(inner, tokenizer, model_key, frame)
        default_ids = _sink_prefix_ids(tokenizer)
        if custom_sink_ids == default_ids:
            return self._get_or_build_sink(inner, tokenizer, model_key, frame)
        digest = hashlib.sha256(
            np.asarray(custom_sink_ids, dtype=np.int32).tobytes()
        ).hexdigest()
        key = (model_key, digest)
        with self._lock:
            cached = self._custom_sinks.get(key)
            if cached is not None:
                self._custom_sinks.move_to_end(key)
                return (*cached, False)
        sink_cache = inner.make_cache()
        _prefill_tokens(inner, custom_sink_ids, sink_cache)
        result = (len(custom_sink_ids), sink_cache)
        with self._lock:
            self._custom_sinks[key] = result
            self._custom_sinks.move_to_end(key)
            while len(self._custom_sinks) > _MAX_CUSTOM_SINKS:
                self._custom_sinks.popitem(last=False)
        return (*result, True)

    def _disk_paths(self, disk_dir: Path, segment_id: str) -> tuple[Path, Path]:
        return (
            disk_dir / f"{segment_id}.safetensors",
            disk_dir / f"{segment_id}.json",
        )

    def _scan_disk_entries(self) -> None:
        if self.disk_dir is None:
            return
        found: list[tuple[float, str, int]] = []
        for meta_path in self.disk_dir.glob("*.json"):
            if meta_path.name.startswith("."):
                continue
            seg_id = meta_path.stem
            weights_path = self.disk_dir / f"{seg_id}.safetensors"
            if not weights_path.is_file():
                continue
            try:
                w_st = weights_path.stat()
                m_st = meta_path.stat()
            except OSError:
                continue
            found.append((max(w_st.st_mtime, m_st.st_mtime), seg_id, w_st.st_size + m_st.st_size))
        found.sort(key=lambda item: item[0])
        to_unlink: list[tuple[Path, Path]] = []
        with self._lock:
            self._disk_entries.clear()
            self.disk_bytes = 0
            for _, seg_id, size in found:
                self._disk_entries[seg_id] = size
                self.disk_bytes += size
            to_unlink = self._evict_disk_locked(0)
        for w_path, m_path in to_unlink:
            w_path.unlink(missing_ok=True)
            m_path.unlink(missing_ok=True)

    def _evict_disk_locked(
        self, incoming_bytes: int, protected: str | None = None
    ) -> list[tuple[Path, Path]]:
        if self.disk_dir is None or self.max_disk_bytes is None:
            return []
        to_unlink: list[tuple[Path, Path]] = []
        while (
            self._disk_entries
            and self.disk_bytes + incoming_bytes > self.max_disk_bytes
        ):
            victim_id = None
            for candidate_id in self._disk_entries:
                if candidate_id != protected:
                    victim_id = candidate_id
                    break
            if victim_id is None:
                break
            victim_bytes = self._disk_entries.pop(victim_id)
            self.disk_bytes -= victim_bytes
            self.disk_evictions += 1
            to_unlink.append(self._disk_paths(self.disk_dir, victim_id))
        return to_unlink

    def _touch_disk_entry(self, segment_id: str, *, update_mtime: bool = False) -> None:
        if self.disk_dir is None:
            return
        with self._lock:
            if segment_id in self._disk_entries:
                self._disk_entries.move_to_end(segment_id)
        if update_mtime:
            _, meta_path = self._disk_paths(self.disk_dir, segment_id)
            try:
                os.utime(meta_path, None)
            except OSError:
                pass

    def _persist_raw_to_disk(
        self, segment_id: str, meta_bytes: bytes, weights_bytes: bytes
    ) -> None:
        if self.disk_dir is None or self.max_disk_bytes == 0:
            return
        weights_path, meta_path = self._disk_paths(self.disk_dir, segment_id)
        entry_bytes = len(weights_bytes) + len(meta_bytes)
        if self.max_disk_bytes is not None and entry_bytes > self.max_disk_bytes:
            return
        tmp_weights = weights_path.with_name(f".{segment_id}.tmp.safetensors")
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_weights.write_bytes(weights_bytes)
        tmp_meta.write_bytes(meta_bytes)
        with self._lock:
            old_bytes = self._disk_entries.pop(segment_id, 0)
            if old_bytes:
                self.disk_bytes -= old_bytes
            to_unlink = self._evict_disk_locked(entry_bytes, protected=segment_id)
        for w_path, m_path in to_unlink:
            w_path.unlink(missing_ok=True)
            m_path.unlink(missing_ok=True)
        os.replace(tmp_weights, weights_path)
        os.replace(tmp_meta, meta_path)
        with self._lock:
            prev = self._disk_entries.pop(segment_id, 0)
            if prev:
                self.disk_bytes -= prev
            self._disk_entries[segment_id] = entry_bytes
            self.disk_bytes += entry_bytes

    def _save_to_disk(self, seg: KVSegment) -> None:
        if self.disk_dir is None or self.max_disk_bytes == 0:
            return
        weights_path, meta_path = self._disk_paths(self.disk_dir, seg.segment_id)
        if weights_path.is_file() and meta_path.is_file():
            self._touch_disk_entry(seg.segment_id, update_mtime=True)
            return
        arrays = _segment_arrays_dict(seg)
        tmp_weights = weights_path.with_name(f".{seg.segment_id}.tmp.safetensors")
        mx.save_safetensors(str(tmp_weights), arrays)
        meta = _segment_meta_dict(seg)
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        entry_bytes = tmp_weights.stat().st_size + tmp_meta.stat().st_size
        if self.max_disk_bytes is not None and entry_bytes > self.max_disk_bytes:
            tmp_weights.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
            return
        with self._lock:
            old_bytes = self._disk_entries.pop(seg.segment_id, 0)
            if old_bytes:
                self.disk_bytes -= old_bytes
            to_unlink = self._evict_disk_locked(entry_bytes, protected=seg.segment_id)
        for w_path, m_path in to_unlink:
            w_path.unlink(missing_ok=True)
            m_path.unlink(missing_ok=True)
        os.replace(tmp_weights, weights_path)
        os.replace(tmp_meta, meta_path)
        with self._lock:
            prev = self._disk_entries.pop(seg.segment_id, 0)
            if prev:
                self.disk_bytes -= prev
            self._disk_entries[seg.segment_id] = entry_bytes
            self.disk_bytes += entry_bytes

    def _load_from_disk(self, segment_id: str) -> KVSegment | None:
        if self.disk_dir is None or not _SAFE_SEGMENT_ID.match(segment_id):
            return None
        weights_path, meta_path = self._disk_paths(self.disk_dir, segment_id)
        if not (weights_path.is_file() and meta_path.is_file()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            seg = _deserialize_segment(meta, weights_path)
        except (OSError, ValueError, KeyError):
            return None
        self._touch_disk_entry(segment_id, update_mtime=True)
        return seg

    def get_segment_meta(self, segment_id: str) -> dict[str, Any] | None:
        """Return metadata JSON dict for ``segment_id`` without reading tensor weights."""
        if not _SAFE_SEGMENT_ID.match(segment_id):
            return None
        with self._lock:
            seg = self._segments.get(segment_id)
        if seg is not None:
            return _segment_meta_dict(seg)
        if self.disk_dir is not None:
            weights_path, meta_path = self._disk_paths(self.disk_dir, segment_id)
            if weights_path.is_file() and meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    self._touch_disk_entry(segment_id, update_mtime=False)
                    return meta
                except (OSError, ValueError):
                    return None
        return None

    def export_segment_bytes(
        self, segment_id: str
    ) -> tuple[dict[str, Any], bytes] | None:
        """Return ``(meta_dict, safetensors_bytes)`` for ``segment_id`` from disk or RAM."""
        if not _SAFE_SEGMENT_ID.match(segment_id):
            return None
        if self.disk_dir is not None:
            weights_path, meta_path = self._disk_paths(self.disk_dir, segment_id)
            if weights_path.is_file() and meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    weights = weights_path.read_bytes()
                    self._touch_disk_entry(segment_id, update_mtime=False)
                    return meta, weights
                except (OSError, ValueError):
                    pass
        with self._lock:
            seg = self._segments.get(segment_id)
        if seg is None:
            return None
        meta = _segment_meta_dict(seg)
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            mx.save_safetensors(tmp.name, _segment_arrays_dict(seg))
            weights = Path(tmp.name).read_bytes()
        return meta, weights

    def import_segment_bytes(
        self,
        meta: dict[str, Any],
        weights_bytes: bytes,
        *,
        expected_model_key: str | None = None,
        expected_kv_indices: list[int] | None = None,
    ) -> tuple[KVSegment, bool]:
        """Validate and ingest a pre-packed segment directly into the store without prefill."""
        seg_id = str(meta.get("segment_id", ""))
        if not _SAFE_SEGMENT_ID.match(seg_id):
            raise ValueError(f"Invalid segment_id: {seg_id!r}")
        if expected_model_key is not None and meta.get("model_key") != expected_model_key:
            raise ValueError(
                f"Segment model_key {meta.get('model_key')!r} does not match {expected_model_key!r}"
            )
        if expected_kv_indices is not None and sorted(
            int(i) for i in meta.get("kv_indices", [])
        ) != sorted(expected_kv_indices):
            raise ValueError("Segment kv_indices do not match target model global layers")
        with self._lock:
            existing = self._segments.get(seg_id)
        if (
            existing is not None
            and existing.model_key == meta.get("model_key")
            and existing.frame == meta.get("frame")
        ):
            return existing, False
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            Path(tmp.name).write_bytes(weights_bytes)
            seg = _deserialize_segment(meta, Path(tmp.name))
        meta_bytes = json.dumps(meta).encode("utf-8")
        self._persist_raw_to_disk(seg.segment_id, meta_bytes, weights_bytes)
        self._insert(seg)
        return seg, True

    def _upstream_client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(
                timeout=httpx.Timeout(30.0, connect=3.0),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        return self._http

    def _record_upstream_hint(self, segment_id: str, url: str) -> None:
        with self._lock:
            self._upstream_hints[segment_id] = url
            self._upstream_hints.move_to_end(segment_id)
            while len(self._upstream_hints) > _MAX_UPSTREAM_HINTS:
                self._upstream_hints.popitem(last=False)

    def _get_upstream_hint(self, segment_id: str) -> str | None:
        with self._lock:
            url = self._upstream_hints.get(segment_id)
            if url is not None:
                self._upstream_hints.move_to_end(segment_id)
            return url

    def _drop_upstream_hint(self, segment_id: str, url: str) -> None:
        with self._lock:
            if self._upstream_hints.get(segment_id) == url:
                self._upstream_hints.pop(segment_id, None)

    def _check_upstreams(
        self,
        model_key: str,
        segment_ids: list[str],
        frame: str,
        *,
        urls: Sequence[str] | None = None,
    ) -> dict[str, list[str]]:
        target_urls = tuple(urls) if urls is not None else self.upstream_urls
        if not segment_ids or not target_urls:
            return {}
        client = self._upstream_client()
        requested = list(dict.fromkeys(segment_ids))
        requested_set = set(requested)
        payload = {"model": model_key, "segments": requested, "frame": frame}

        def _check_one(url: str) -> tuple[str, list[str]]:
            try:
                resp = client.post(
                    f"{url}/v1/segments/check",
                    json=payload,
                    timeout=_UPSTREAM_CHECK_TIMEOUT,
                )
                if resp.status_code != 200:
                    logger.warning(
                        "Upstream segment check failed for %s: HTTP %s",
                        url,
                        resp.status_code,
                    )
                    return url, []
                data = resp.json()
                if isinstance(data, dict) and isinstance(data.get("present"), list):
                    present = [
                        str(s) for s in data["present"] if str(s) in requested_set
                    ]
                elif isinstance(data, dict) and isinstance(data.get("missing"), list):
                    miss_set = {str(s) for s in data["missing"]}
                    present = [s for s in requested if s not in miss_set]
                else:
                    present = []
                return url, present
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("Upstream segment check failed for %s: %s", url, exc)
                return url, []

        if len(target_urls) == 1:
            checked = [_check_one(target_urls[0])]
        else:
            with ThreadPoolExecutor(max_workers=len(target_urls)) as pool:
                checked = list(pool.map(_check_one, target_urls))

        owners: dict[str, list[str]] = {}
        for url, present in checked:
            for sid in present:
                owners.setdefault(sid, []).append(url)
                self._record_upstream_hint(sid, url)
        return owners

    def _download_from_url(
        self, url: str, segment_id: str
    ) -> tuple[dict[str, Any], bytes] | None:
        client = self._upstream_client()
        try:
            r_meta = client.get(f"{url}/v1/segments/{segment_id}/meta")
            if r_meta.status_code != 200:
                if r_meta.status_code != 404:
                    logger.warning(
                        "Upstream segment meta failed for %s (%s): HTTP %s",
                        url,
                        segment_id,
                        r_meta.status_code,
                    )
                return None
            meta = r_meta.json()
            r_weights = client.get(f"{url}/v1/segments/{segment_id}/weights")
            if r_weights.status_code != 200:
                if r_weights.status_code != 404:
                    logger.warning(
                        "Upstream segment weights failed for %s (%s): HTTP %s",
                        url,
                        segment_id,
                        r_weights.status_code,
                    )
                return None
            return meta, r_weights.content
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "Upstream segment fetch failed for %s (%s): %s", url, segment_id, exc
            )
            return None

    def _download_from_candidates(
        self, segment_id: str, candidate_urls: Sequence[str]
    ) -> tuple[str, dict[str, Any], bytes] | None:
        for url in candidate_urls:
            downloaded = self._download_from_url(url, segment_id)
            if downloaded is not None:
                meta, weights_bytes = downloaded
                return url, meta, weights_bytes
        return None

    def _rotate_candidates(self, urls: list[str]) -> list[str]:
        if len(urls) <= 1:
            return list(urls)
        with self._lock:
            start = self._upstream_rr % len(urls)
            self._upstream_rr += 1
        return urls[start:] + urls[:start]

    def _fetch_from_upstream(self, segment_id: str) -> KVSegment | None:
        if not self.upstream_urls or not _SAFE_SEGMENT_ID.match(segment_id):
            return None
        hint = self._get_upstream_hint(segment_id)
        if hint is not None and hint in self.upstream_urls:
            downloaded = self._download_from_url(hint, segment_id)
            if downloaded is not None:
                meta, weights_bytes = downloaded
                try:
                    seg, _ = self.import_segment_bytes(meta, weights_bytes)
                except (ValueError, KeyError):
                    return None
                with self._lock:
                    self.upstream_fetches += 1
                return seg
            self._drop_upstream_hint(segment_id, hint)
            remaining = [u for u in self.upstream_urls if u != hint]
        else:
            remaining = list(self.upstream_urls)

        if not remaining:
            return None
        if len(remaining) == 1:
            res = self._download_from_candidates(segment_id, remaining)
        else:
            client = self._upstream_client()

            def _probe_meta(url: str) -> tuple[str, dict[str, Any] | None]:
                try:
                    r_meta = client.get(
                        f"{url}/v1/segments/{segment_id}/meta",
                        timeout=_UPSTREAM_CHECK_TIMEOUT,
                    )
                    if r_meta.status_code == 200:
                        return url, r_meta.json()
                except (httpx.HTTPError, ValueError) as exc:
                    logger.warning(
                        "Upstream segment meta probe failed for %s (%s): %s",
                        url,
                        segment_id,
                        exc,
                    )
                return url, None

            with ThreadPoolExecutor(max_workers=len(remaining)) as pool:
                probed = list(pool.map(_probe_meta, remaining))
            res = None
            for url, meta in probed:
                if meta is None:
                    continue
                try:
                    r_weights = client.get(f"{url}/v1/segments/{segment_id}/weights")
                    if r_weights.status_code == 200:
                        res = (url, meta, r_weights.content)
                        break
                except (httpx.HTTPError, ValueError) as exc:
                    logger.warning(
                        "Upstream segment weights failed for %s (%s): %s",
                        url,
                        segment_id,
                        exc,
                    )

        if res is None:
            return None
        url, meta, weights_bytes = res
        try:
            seg, _ = self.import_segment_bytes(meta, weights_bytes)
        except (ValueError, KeyError):
            return None
        self._record_upstream_hint(segment_id, url)
        with self._lock:
            self.upstream_fetches += 1
        return seg

    def _resolve_segments(
        self,
        segment_ids: list[str],
        *,
        model_key: str,
        frame: str = DEFAULT_SEGMENT_FRAME,
    ) -> dict[str, KVSegment]:
        resolved: dict[str, KVSegment] = {}
        local_missing: list[str] = []
        unique_ids = list(dict.fromkeys(segment_ids))

        for seg_id in unique_ids:
            with self._lock:
                seg = self._segments.get(seg_id)
                if seg is not None:
                    self._segments.move_to_end(seg_id)
                    if seg_id in self._disk_entries:
                        self._disk_entries.move_to_end(seg_id)
                    self.hits += 1
                    resolved[seg_id] = seg
                    continue
            loaded = self._load_from_disk(seg_id)
            if loaded is not None:
                self._insert(loaded)
                with self._lock:
                    self.hits += 1
                resolved[seg_id] = loaded
                continue
            if _SAFE_SEGMENT_ID.match(seg_id):
                local_missing.append(seg_id)

        if local_missing and self.upstream_urls:
            plan: dict[str, list[str]] = {}
            hinted_urls: dict[str, str] = {}
            if len(self.upstream_urls) == 1:
                only = self.upstream_urls[0]
                for sid in local_missing:
                    plan[sid] = [only]
            else:
                unhinted: list[str] = []
                for sid in local_missing:
                    hint = self._get_upstream_hint(sid)
                    if hint is not None and hint in self.upstream_urls:
                        plan[sid] = [hint]
                        hinted_urls[sid] = hint
                    else:
                        unhinted.append(sid)
                if unhinted:
                    owners = self._check_upstreams(model_key, unhinted, frame)
                    for sid, urls in owners.items():
                        plan[sid] = self._rotate_candidates(urls)

            # Invariant: keep HTTP downloads in worker threads and run MLX
            # import_segment_bytes on the caller thread so Metal streams stay bound.
            def _fetch_batch(
                batch_plan: dict[str, list[str]]
            ) -> list[tuple[str, tuple[str, dict[str, Any], bytes] | None]]:
                if not batch_plan:
                    return []
                items = list(batch_plan.items())
                if len(items) == 1:
                    sid, urls = items[0]
                    return [(sid, self._download_from_candidates(sid, urls))]
                workers = min(_MAX_UPSTREAM_FETCH_WORKERS, len(items))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    return list(
                        pool.map(
                            lambda item: (
                                item[0],
                                self._download_from_candidates(item[0], item[1]),
                            ),
                            items,
                        )
                    )

            fetched_rows = _fetch_batch(plan)
            stale_hinted: list[str] = []
            for sid, res in fetched_rows:
                if res is None:
                    if sid in hinted_urls:
                        self._drop_upstream_hint(sid, hinted_urls[sid])
                        stale_hinted.append(sid)
                    continue
                url, meta, weights_bytes = res
                try:
                    seg, _ = self.import_segment_bytes(meta, weights_bytes)
                except (ValueError, KeyError):
                    continue
                self._record_upstream_hint(sid, url)
                with self._lock:
                    self.upstream_fetches += 1
                    self.hits += 1
                resolved[sid] = seg

            if stale_hinted and len(self.upstream_urls) > 1:
                owners = self._check_upstreams(model_key, stale_hinted, frame)
                retry_plan = {
                    sid: self._rotate_candidates(
                        [u for u in urls if u != hinted_urls.get(sid)]
                    )
                    for sid, urls in owners.items()
                }
                retry_plan = {sid: urls for sid, urls in retry_plan.items() if urls}
                for sid, res in _fetch_batch(retry_plan):
                    if res is None:
                        continue
                    url, meta, weights_bytes = res
                    try:
                        seg, _ = self.import_segment_bytes(meta, weights_bytes)
                    except (ValueError, KeyError):
                        continue
                    self._record_upstream_hint(sid, url)
                    with self._lock:
                        self.upstream_fetches += 1
                        self.hits += 1
                    resolved[sid] = seg

        unresolved_count = sum(1 for sid in unique_ids if sid not in resolved)
        if unresolved_count:
            with self._lock:
                self.misses += unresolved_count
        return resolved

    def _insert(self, seg: KVSegment) -> None:
        with self._lock:
            existing = self._segments.pop(seg.segment_id, None)
            if existing is not None:
                self.nbytes -= existing.nbytes
                self._mounted_prefixes.clear()
            base_bytes = seg.kv_bytes + seg.tail_ids.nbytes
            if base_bytes > self.max_bytes:
                return
            if self.nbytes + seg.nbytes > self.max_bytes:
                for candidate in self._segments.values():
                    if candidate.tail is not None:
                        self.nbytes -= candidate.tail_bytes
                        candidate.tail = None
                        candidate.tail_bytes = 0
                        if self.nbytes + seg.nbytes <= self.max_bytes:
                            break
            if (
                seg.tail is not None
                and self.nbytes + seg.nbytes > self.max_bytes
                and self.nbytes + base_bytes <= self.max_bytes
            ):
                seg.tail = None
                seg.tail_bytes = 0
            while self._segments and self.nbytes + seg.nbytes > self.max_bytes:
                _, evicted = self._segments.popitem(last=False)
                self.nbytes -= evicted.nbytes
            if self.nbytes + seg.nbytes <= self.max_bytes:
                self._segments[seg.segment_id] = seg
                self.nbytes += seg.nbytes

    def has_segment(
        self, segment_id: str, model_key: str, frame: str = DEFAULT_SEGMENT_FRAME
    ) -> bool:
        """Check whether ``segment_id`` exists in RAM or on disk without loading tensors."""
        with self._lock:
            seg = self._segments.get(segment_id)
            if seg is not None:
                return seg.model_key == model_key and seg.frame == frame
        if self.disk_dir is None:
            return False
        weights_path, meta_path = self._disk_paths(self.disk_dir, segment_id)
        if not (weights_path.is_file() and meta_path.is_file()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        codec = str(meta.get("codec", CODEC_AFFINE4_G64))
        return (
            codec in _SUPPORTED_CODECS
            and meta.get("model_key") == model_key
            and meta.get("frame") == frame
        )

    def missing_segments(
        self,
        model_key: str,
        segment_ids: list[str],
        frame: str = DEFAULT_SEGMENT_FRAME,
    ) -> list[str]:
        """Return IDs from ``segment_ids`` not present locally or on any reachable upstream store."""
        local_missing = [
            sid for sid in segment_ids if not self.has_segment(sid, model_key, frame)
        ]
        if not local_missing or not self.upstream_urls:
            return local_missing
        owners = self._check_upstreams(model_key, local_missing, frame)
        return [sid for sid in local_missing if sid not in owners]

    def get(self, segment_id: str) -> KVSegment | None:
        """Fetch a segment by ID from RAM, local SSD, or remote upstream store."""
        with self._lock:
            seg = self._segments.get(segment_id)
            if seg is not None:
                self._segments.move_to_end(segment_id)
                if segment_id in self._disk_entries:
                    self._disk_entries.move_to_end(segment_id)
                self.hits += 1
                return seg
        loaded = self._load_from_disk(segment_id)
        if loaded is not None:
            self._insert(loaded)
            with self._lock:
                self.hits += 1
            return loaded
        fetched = self._fetch_from_upstream(segment_id)
        if fetched is not None:
            with self._lock:
                self.hits += 1
            return fetched
        with self._lock:
            self.misses += 1
        return None

    def build_segment(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        path: str,
        content: str,
        *,
        frame: str = DEFAULT_SEGMENT_FRAME,
        keep_tail: bool = False,
        codec: str | None = None,
        checkpoint_fingerprint: str | None = None,
    ) -> tuple[KVSegment, bool]:
        """Build or reuse a content-addressed global NoPE KV segment."""
        inner = _unwrap_inkling(model)
        active_codec = self.codec if codec is None else codec
        if active_codec not in _SUPPORTED_CODECS:
            raise ValueError(f"Unsupported Inkling segment codec: {active_codec!r}")
        ckpt_fp = (
            str(checkpoint_fingerprint)
            if checkpoint_fingerprint is not None
            else str(
                getattr(model, "_omlx_checkpoint_fingerprint", "")
                or getattr(inner, "_omlx_checkpoint_fingerprint", "")
            )
        )
        seg_id = _segment_digest(
            model_key,
            frame,
            path,
            content,
            active_codec,
            checkpoint_fingerprint=ckpt_fp,
        )
        existing = self.get(seg_id)
        if existing is not None and (not keep_tail or existing.tail is not None):
            return existing, False

        sink_len, sink_cache, _ = self._get_or_build_sink(
            inner, tokenizer, model_key, frame
        )
        file_ids = list(
            tokenizer.encode(_frame_text(path, content), add_special_tokens=False)
        )
        if not file_ids:
            raise ValueError("segment content produced zero tokens")

        global_indices = _global_kv_indices(inner)
        active_indices = (
            active_sparse_nope_indices(global_indices, SPARSE_NOPE_SKIP_EARLY)
            if active_codec == CODEC_SPARSE_NOPE_K3V2
            else global_indices
        )
        try:
            if not keep_tail and len(file_ids) <= _PREFILL_STEP:
                work_cache = make_pack_cache(sink_cache, batch_size=1)
                _prefill_hidden_only(
                    inner, mx.array(file_ids, dtype=mx.int32)[None], work_cache, active_indices
                )
            else:
                work_cache = clone_inkling_cache(sink_cache)
                _prefill_hidden_only(inner, mx.array(file_ids, dtype=mx.int32)[None], work_cache)
            global_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = {}
            to_eval: list[Any] = []
            if active_codec == CODEC_SPARSE_NOPE_K3V2:
                for kv_idx in active_indices:
                    c = work_cache[kv_idx]
                    k_raw = mx.contiguous(c.keys[..., sink_len : c.offset, :])
                    v_raw = mx.contiguous(c.values[..., sink_len : c.offset, :])
                    k_packed, k_norms = _pack_rht_tensor(k_raw, 3, unit_rms=False)
                    (v_packed,) = _pack_rht_tensor(v_raw, 2, unit_rms=True)
                    k_mean_q, k_mean_s = compute_page_mean_int8(k_raw)
                    qk = (k_packed, k_norms, k_mean_q, k_mean_s)
                    qv = (v_packed,)
                    global_kv[kv_idx] = (qk, qv)
                    to_eval.extend(qk)
                    to_eval.extend(qv)
            elif active_codec in RHT_CODECS:
                raw_kv: dict[int, tuple[mx.array, mx.array]] = {}
                for kv_idx in global_indices:
                    c = work_cache[kv_idx]
                    raw_kv[kv_idx] = (
                        mx.contiguous(c.keys[..., sink_len : c.offset, :]),
                        mx.contiguous(c.values[..., sink_len : c.offset, :]),
                    )
                global_kv = pack_global_kv_rht(
                    raw_kv,
                    global_indices,
                    active_codec,
                    loop_chain_parents(inner, global_indices, codec=active_codec),
                )
                for qk, qv in global_kv.values():
                    to_eval.extend(qk)
                    to_eval.extend(qv)
            else:
                for kv_idx in global_indices:
                    c = work_cache[kv_idx]
                    # Invariant: mx.contiguous detaches the post-sink slice before
                    # quantization so the prefill buffer can be released.
                    k = mx.contiguous(c.keys[..., sink_len : c.offset, :])
                    v = mx.contiguous(c.values[..., sink_len : c.offset, :])
                    qk, qv = _pack_kv(k, v, active_codec)
                    global_kv[kv_idx] = (qk, qv)
                    to_eval.extend(qk)
                    to_eval.extend(qv)
            mx.eval(to_eval)
            kv_bytes = sum(
                sum(a.nbytes for a in qk) + sum(a.nbytes for a in qv)
                for qk, qv in global_kv.values()
            )

            tail, tail_bytes = (
                _snapshot_tail(work_cache, set(global_indices))
                if keep_tail
                else (None, 0)
            )
            window = _sliding_window_size(inner)
            seg = KVSegment(
                segment_id=seg_id,
                model_key=model_key,
                frame=frame,
                path=path,
                tokens=len(file_ids),
                global_kv=global_kv,
                tail_ids=np.asarray(file_ids[-window:], dtype=np.int32),
                kv_bytes=kv_bytes,
                codec=active_codec,
                checkpoint_fingerprint=ckpt_fp,
                tail=tail,
                tail_bytes=tail_bytes,
            )
            self._save_to_disk(seg)
            self._insert(seg)
            return seg, True
        finally:
            mx.clear_cache()

    def build_segments(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        items: list[tuple[str, str]],
        *,
        frame: str = DEFAULT_SEGMENT_FRAME,
        keep_tail: bool = False,
        codec: str | None = None,
        checkpoint_fingerprint: str | None = None,
        max_batch: int = _MAX_PACK_BATCH,
        token_budget: int = _PACK_TOKEN_BUDGET,
    ) -> list[tuple[KVSegment, bool]]:
        """Build or reuse multiple framed segments using token-budgeted batched prefill and fused packing."""
        if not items:
            return []
        inner = _unwrap_inkling(model)
        active_codec = self.codec if codec is None else codec
        if active_codec not in _SUPPORTED_CODECS:
            raise ValueError(f"Unsupported KV segment codec: {active_codec!r}")
        ckpt_fp = (
            str(checkpoint_fingerprint)
            if checkpoint_fingerprint is not None
            else str(
                getattr(model, "_omlx_checkpoint_fingerprint", "")
                or getattr(inner, "_omlx_checkpoint_fingerprint", "")
            )
        )
        if keep_tail or len(items) == 1:
            return [
                self.build_segment(
                    inner,
                    tokenizer,
                    model_key,
                    path,
                    content,
                    frame=frame,
                    keep_tail=keep_tail,
                    codec=active_codec,
                    checkpoint_fingerprint=ckpt_fp,
                )
                for path, content in items
            ]

        results: list[tuple[KVSegment, bool] | None] = [None] * len(items)
        pending: list[tuple[int, str, str, str, list[int]]] = []
        seen_pending: dict[str, int] = {}
        dup_of: list[tuple[int, int]] = []
        seg_ids = [
            _segment_digest(
                model_key,
                frame,
                path,
                content,
                active_codec,
                checkpoint_fingerprint=ckpt_fp,
            )
            for path, content in items
        ]
        existing_map = self._resolve_segments(
            seg_ids, model_key=model_key, frame=frame
        )
        for idx, ((path, content), seg_id) in enumerate(zip(items, seg_ids, strict=True)):
            existing = existing_map.get(seg_id)
            if existing is not None:
                results[idx] = (existing, False)
                continue
            if seg_id in seen_pending:
                dup_of.append((idx, seen_pending[seg_id]))
                continue
            file_ids = list(
                tokenizer.encode(_frame_text(path, content), add_special_tokens=False)
            )
            if not file_ids:
                raise ValueError(f"segment content produced zero tokens: {path!r}")
            seen_pending[seg_id] = idx
            pending.append((idx, seg_id, path, content, file_ids))

        if not pending:
            return [r for r in results if r is not None]

        sink_len, sink_cache, _ = self._get_or_build_sink(
            inner, tokenizer, model_key, frame
        )
        global_indices = _global_kv_indices(inner)
        active_indices = (
            active_sparse_nope_indices(global_indices, SPARSE_NOPE_SKIP_EARLY)
            if active_codec == CODEC_SPARSE_NOPE_K3V2
            else global_indices
        )
        chain_parents = (
            loop_chain_parents(inner, global_indices, codec=active_codec)
            if active_codec in RHT_CODECS
            else {}
        )
        window = _sliding_window_size(inner)

        # Invariant: files > _PREFILL_STEP need multi-chunk sliding/conv state,
        # so they run via build_segment while <= _PREFILL_STEP files batch together.
        short_pending = [p for p in pending if len(p[4]) <= _PREFILL_STEP]
        long_pending = [p for p in pending if len(p[4]) > _PREFILL_STEP]
        for idx, _, path, content, _ in long_pending:
            results[idx] = self.build_segment(
                inner,
                tokenizer,
                model_key,
                path,
                content,
                frame=frame,
                keep_tail=False,
                codec=active_codec,
            )

        if short_pending:
            short_ids = [p[4] for p in short_pending]
            order = sorted(range(len(short_pending)), key=lambda i: len(short_ids[i]))
            batches = _pack_tail_batches(short_ids, order, max_batch, token_budget)
            for batch_indices in batches:
                batch_items = [short_pending[i] for i in batch_indices]
                b = len(batch_items)
                lengths = [len(p[4]) for p in batch_items]
                max_len = max(lengths)
                padded = np.zeros((b, max_len), dtype=np.int32)
                for row, p in enumerate(batch_items):
                    padded[row, : len(p[4])] = p[4]
                work_cache = make_pack_cache(sink_cache, batch_size=b)
                _prefill_hidden_only(
                    inner, mx.array(padded), work_cache, active_indices
                )
                raw_kv = {
                    kv_idx: (
                        mx.contiguous(work_cache[kv_idx].keys[..., sink_len : sink_len + max_len, :]),
                        mx.contiguous(work_cache[kv_idx].values[..., sink_len : sink_len + max_len, :]),
                    )
                    for kv_idx in active_indices
                }
                if active_codec == CODEC_SPARSE_NOPE_K3V2:
                    packed_batch = {
                        kv_idx: (
                            _pack_rht_tensor(k, 3, unit_rms=False),
                            _pack_rht_tensor(v, 2, unit_rms=True),
                        )
                        for kv_idx, (k, v) in raw_kv.items()
                    }
                    per_file_kvs: list[dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]]] = []
                    to_eval: list[mx.array] = []
                    for row, length in enumerate(lengths):
                        f_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = {}
                        for kv_idx in active_indices:
                            (kp_b, kn_b), (vp_b,) = packed_batch[kv_idx]
                            k_raw_row = mx.contiguous(raw_kv[kv_idx][0][row : row + 1, :, :length, :])
                            kmq, kms = compute_page_mean_int8(k_raw_row)
                            fk = (
                                mx.contiguous(kp_b[row : row + 1, :, :length, :]),
                                mx.contiguous(kn_b[row : row + 1, :, :length, :]),
                                kmq,
                                kms,
                            )
                            fv = (mx.contiguous(vp_b[row : row + 1, :, :length, :]),)
                            f_kv[kv_idx] = (fk, fv)
                            to_eval.extend(fk)
                            to_eval.extend(fv)
                        per_file_kvs.append(f_kv)
                else:
                    if active_codec in RHT_CODECS:
                        packed_batch = pack_global_kv_rht(
                            raw_kv, global_indices, active_codec, chain_parents
                        )
                    else:
                        packed_batch = {
                            kv_idx: _pack_kv(k, v, active_codec)
                            for kv_idx, (k, v) in raw_kv.items()
                        }
                    per_file_kvs = []
                    to_eval = []
                    for row, length in enumerate(lengths):
                        f_kv = {}
                        for kv_idx, (qk, qv) in packed_batch.items():
                            fk = tuple(mx.contiguous(a[row : row + 1, :, :length, :]) for a in qk)
                            fv = tuple(mx.contiguous(a[row : row + 1, :, :length, :]) for a in qv)
                            f_kv[kv_idx] = (fk, fv)
                            to_eval.extend(fk)
                            to_eval.extend(fv)
                        per_file_kvs.append(f_kv)
                mx.eval(to_eval)
                for (orig_idx, seg_id, path, _, file_ids), f_kv in zip(
                    batch_items, per_file_kvs, strict=True
                ):
                    kv_bytes = sum(
                        sum(a.nbytes for a in qk) + sum(a.nbytes for a in qv)
                        for qk, qv in f_kv.values()
                    )
                    seg = KVSegment(
                        segment_id=seg_id,
                        model_key=model_key,
                        frame=frame,
                        path=path,
                        tokens=len(file_ids),
                        global_kv=f_kv,
                        tail_ids=np.asarray(file_ids[-window:], dtype=np.int32),
                        kv_bytes=kv_bytes,
                        codec=active_codec,
                        checkpoint_fingerprint=ckpt_fp,
                    )
                    self._save_to_disk(seg)
                    self._insert(seg)
                    results[orig_idx] = (seg, True)
                del work_cache, raw_kv, packed_batch, per_file_kvs
                mx.clear_cache()

        for dup_idx, first_idx in dup_of:
            first_res = results[first_idx]
            assert first_res is not None
            results[dup_idx] = (first_res[0], False)
        return [r for r in results if r is not None]

    def assemble_cache(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        segment_ids: list[str],
        *,
        frame: str = DEFAULT_SEGMENT_FRAME,
        trailing_tokens: int = 0,
        separators: bool = False,
        replay_tokens: int = 0,
        custom_sink_ids: list[int] | None = None,
        sparse_top_k: int | None = None,
    ) -> tuple[list, list[int], int, int, bool, int]:
        """Stitch segments into a NoPE KV cache.

        Returns ``(cache, reprefill_ids, total_tokens, reused_tokens, used_tail,
        cold_tokens)``. ``used_tail`` tells whether a retained sliding-window tail
        was installed. ``cold_tokens`` counts the sink tokens within
        ``reused_tokens`` that this call prefilled.
        """
        if not segment_ids:
            raise ValueError("segments must be a non-empty list")
        resolved = self._resolve_segments(
            segment_ids, model_key=model_key, frame=frame
        )
        segments: list[KVSegment] = []
        missing: list[str] = []
        for seg_id in segment_ids:
            seg = resolved.get(seg_id)
            if seg is None or seg.model_key != model_key or seg.frame != frame:
                missing.append(seg_id)
            else:
                segments.append(seg)
        if missing:
            raise SegmentMissingError(missing)

        inner = _unwrap_inkling(model)
        if custom_sink_ids is not None:
            sink_len, sink_cache, sink_built = self._get_or_build_custom_sink(
                inner, tokenizer, model_key, frame, custom_sink_ids
            )
        else:
            sink_len, sink_cache, sink_built = self._get_or_build_sink(
                inner, tokenizer, model_key, frame
            )
        cold_tokens = sink_len if sink_built else 0
        global_indices = _global_kv_indices(inner)
        global_set = set(global_indices)
        window = _sliding_window_size(inner)
        last_seg = segments[-1]
        multi = len(segments) > 1
        # Another thread can drop the segment tail under memory pressure.
        tail = None if multi else last_seg.tail

        if not separators:
            use_tail = tail is not None and replay_tokens <= 0
            trim = (
                0
                if use_tail
                else min(max(0, int(replay_tokens)), last_seg.tokens, len(last_seg.tail_ids))
            )
            cache = clone_inkling_cache(sink_cache)
            to_eval: list[mx.array] = []
            reused_seg_tokens = sum(seg.tokens for seg in segments) - trim
            first_codec = segments[0].codec
            uniform_sparse_nope = (
                first_codec == CODEC_SPARSE_NOPE_K3V2
                and all(seg.codec == CODEC_SPARSE_NOPE_K3V2 for seg in segments)
            )
            uniform_rht = first_codec in RHT_CODECS and all(
                seg.codec == first_codec for seg in segments
            )
            if uniform_sparse_nope:
                active_indices = active_sparse_nope_indices(
                    global_indices, SPARSE_NOPE_SKIP_EARLY
                )
                active_set = set(active_indices)
                banks = build_sparse_nope_layer_banks(
                    segments, active_indices, trim_last=trim
                )
                for kv_idx in global_indices:
                    if kv_idx not in active_set:
                        if cache[kv_idx].keys is not None:
                            to_eval.append(cache[kv_idx].keys)
                        if cache[kv_idx].values is not None:
                            to_eval.append(cache[kv_idx].values)
                top_k_eff = (
                    self.sparse_top_k
                    if sparse_top_k is None
                    else max(1, int(sparse_top_k))
                )
                for kv_idx in active_indices:
                    bank = banks[kv_idx]
                    sink_k = sink_cache[kv_idx].keys[..., :sink_len, :]
                    sink_v = sink_cache[kv_idx].values[..., :sink_len, :]
                    cache[kv_idx] = SparseNoPEKVCache(
                        bank, sink_k, sink_v, top_k=top_k_eff
                    )
                    to_eval.extend(
                        (
                            cache[kv_idx].keys,
                            cache[kv_idx].values,
                            bank.k_packed,
                            bank.k_norms,
                            bank.v_packed,
                            bank.k_mean_q,
                            bank.k_mean_s,
                            bank.page_base,
                            bank.page_len,
                        )
                    )
            elif uniform_rht:
                mounted_rht, to_eval = mount_rht_segments(
                    sink_cache,
                    sink_len,
                    global_indices,
                    segments,
                    trim,
                    first_codec,
                    loop_chain_parents(inner, global_indices, codec=first_codec),
                )
                for kv_idx in global_indices:
                    k_cat, v_cat = mounted_rht[kv_idx]
                    cache[kv_idx].keys = k_cat
                    cache[kv_idx].values = v_cat
                    cache[kv_idx].offset = int(k_cat.shape[-2])
            else:
                parents_by_codec: dict[str, dict[int, int]] = {}
                per_seg_rht = []
                for idx, seg in enumerate(segments):
                    if seg.codec in RHT_CODECS:
                        if seg.codec not in parents_by_codec:
                            parents_by_codec[seg.codec] = loop_chain_parents(
                                inner, global_indices, codec=seg.codec
                            )
                        per_seg_rht.append(
                            unpack_segment_rht(
                                seg,
                                global_indices,
                                parents_by_codec[seg.codec],
                                trim=trim if idx == len(segments) - 1 else 0,
                                out_dtype=sink_cache[global_indices[0]].keys.dtype,
                            )
                        )
                    else:
                        per_seg_rht.append(None)
                for kv_idx in global_indices:
                    k_parts = [sink_cache[kv_idx].keys[..., :sink_len, :]]
                    v_parts = [sink_cache[kv_idx].values[..., :sink_len, :]]
                    total_len = sink_len
                    for idx, seg in enumerate(segments):
                        rht_map = per_seg_rht[idx]
                        if rht_map is not None:
                            kp, vp = rht_map[kv_idx]
                        else:
                            qk, qv = seg.global_kv[kv_idx]
                            kp, vp = _unpack_kv(qk, qv, seg.tokens, seg.codec)
                            if idx == len(segments) - 1 and trim > 0:
                                kp = kp[..., :-trim, :]
                                vp = vp[..., :-trim, :]
                        if int(kp.shape[-2]) > 0:
                            k_parts.append(kp)
                            v_parts.append(vp)
                            total_len += int(kp.shape[-2])
                    k_cat = mx.concatenate(k_parts, axis=-2) if len(k_parts) > 1 else k_parts[0]
                    v_cat = mx.concatenate(v_parts, axis=-2) if len(v_parts) > 1 else v_parts[0]
                    cache[kv_idx].keys = k_cat
                    cache[kv_idx].values = v_cat
                    cache[kv_idx].offset = total_len
                    to_eval.extend((k_cat, v_cat))
            if use_tail:
                for idx, entry in enumerate(cache):
                    if idx in global_set:
                        continue
                    kind, meta, snap = tail[idx]
                    if kind == "rotating":
                        max_size, keep, offset, r_idx = meta
                        c = type(entry)(max_size=max_size, keep=keep)
                        c.keys, c.values = snap
                        c.offset, c._idx = offset, r_idx
                        cache[idx] = c
                    elif kind == "sliding":
                        c = inkling_cache.ArraysCache(len(snap), window=meta)
                        c.cache = list(snap)
                        cache[idx] = c
                    else:
                        entry.cache = list(snap)
            elif reused_seg_tokens > 0:
                _reset_conv_states(cache, global_set)
            mx.eval(to_eval)
            _restore_cache(inner, cache)
            reprefill_ids = [] if trim == 0 else last_seg.tail_ids[-trim:].tolist()
            reused_tokens = sink_len + reused_seg_tokens
            total_tokens = reused_tokens + len(reprefill_ids)
            return (
                cache,
                reprefill_ids,
                total_tokens,
                reused_tokens,
                use_tail,
                cold_tokens,
            )

        if any(seg.codec == CODEC_SPARSE_NOPE_K3V2 for seg in segments):
            raise ValueError(
                "sparse_nope_k3v2 segments do not support separators=True"
            )

        if not multi:
            use_tail = tail is not None
            needed = max(
                0,
                min(window, last_seg.tokens, len(last_seg.tail_ids))
                - max(0, trailing_tokens),
            )
            trim = 0 if use_tail else needed
            reprefill_ids = [] if trim == 0 else last_seg.tail_ids[-trim:].tolist()
            cache = inner.make_cache()
            sink_to_eval: list[mx.array] = []
            for kv_idx in global_indices:
                cache[kv_idx].keys = sink_cache[kv_idx].keys[..., :sink_len, :]
                cache[kv_idx].values = sink_cache[kv_idx].values[..., :sink_len, :]
                cache[kv_idx].offset = sink_len
                sink_to_eval.extend((cache[kv_idx].keys, cache[kv_idx].values))
            mounted = sink_len + _append_global_kv(
                inner, cache, global_indices, last_seg, trim
            )
            if mounted == sink_len and sink_to_eval:
                mx.eval(sink_to_eval)
            if use_tail:
                for idx, entry in enumerate(cache):
                    if idx in global_set:
                        continue
                    kind, meta, snap = tail[idx]
                    if kind == "rotating":
                        max_size, keep, offset, r_idx = meta
                        c = type(entry)(max_size=max_size, keep=keep)
                        c.keys, c.values = snap
                        c.offset, c._idx = offset, r_idx
                        cache[idx] = c
                    elif kind == "sliding":
                        c = inkling_cache.ArraysCache(len(snap), window=meta)
                        c.cache = list(snap)
                        cache[idx] = c
                    else:
                        entry.cache = list(snap)
                _restore_cache(inner, cache)
            elif mounted == sink_len:
                sink_cloned = clone_inkling_cache(sink_cache)
                for idx in range(len(cache)):
                    if idx not in global_set:
                        cache[idx] = sink_cloned[idx]
                _restore_cache(inner, cache)
            total_tokens = sink_len + last_seg.tokens
            return cache, reprefill_ids, total_tokens, mounted, use_tail, cold_tokens

        # Invariant: multi-file mounts with separators=True prefill short BF16 KVLink
        # separators between frozen segments so boundary tokens attend causally.
        cache = clone_inkling_cache(sink_cache)
        init_eval = [
            arr
            for kv_idx in global_indices
            for arr in (cache[kv_idx].keys, cache[kv_idx].values)
            if arr is not None
        ]
        if init_eval:
            mx.eval(init_eval)
        reused_tokens = sink_len
        total_tokens = sink_len
        for idx, seg in enumerate(segments):
            is_last = idx == len(segments) - 1
            sep_ids = _stitch_separator_ids(tokenizer, idx, seg)
            if is_last:
                needed = max(
                    0,
                    min(window, seg.tokens, len(seg.tail_ids))
                    - max(0, trailing_tokens + len(sep_ids)),
                )
                mounted_seg = _append_global_kv(
                    inner, cache, global_indices, seg, needed
                )
                reused_tokens += mounted_seg
                _reset_conv_states(cache, global_set)
                reprefill_ids = (
                    [] if needed == 0 else seg.tail_ids[-needed:].tolist()
                ) + sep_ids
                total_tokens += mounted_seg + len(reprefill_ids)
                return (
                    cache,
                    reprefill_ids,
                    total_tokens,
                    reused_tokens,
                    False,
                    cold_tokens,
                )
            mounted_seg = _append_global_kv(inner, cache, global_indices, seg, 0)
            reused_tokens += mounted_seg
            _reset_conv_states(cache, global_set)
            _prefill_tokens(inner, sep_ids, cache)
            total_tokens += mounted_seg + len(sep_ids)
        raise RuntimeError("unreachable")

    def decide_segments(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        segment_ids: list[str],
        questions: list[Any],
        *,
        trailing_text: str = "",
        images: list[str] | None = None,
        max_image_side: int | None = None,
        adapters: dict[str | None, ResidentInklingAdapter | None] | None = None,
        question_adapters: list[str | None] | None = None,
        frame: str = DEFAULT_SEGMENT_FRAME,
        separators: bool = False,
        replay_tokens: int = 0,
    ) -> dict[str, Any]:
        """Score typed decision questions over stitched segments with optional images and suffix aLoRA."""
        try:
            return self._decide_segments_impl(
                model,
                tokenizer,
                model_key,
                segment_ids,
                questions,
                trailing_text=trailing_text,
                images=images,
                max_image_side=max_image_side,
                adapters=adapters,
                question_adapters=question_adapters,
                frame=frame,
                separators=separators,
                replay_tokens=replay_tokens,
            )
        finally:
            # Invariant: KVSegmentStore runs on get_mlx_executor() outside
            # Scheduler, so release transient Metal pool buffers after each
            # scoring call to prevent unbounded allocator growth under a high
            # mx.set_cache_limit().
            mx.clear_cache()

    def _decide_segments_impl(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        segment_ids: list[str],
        questions: list[Any],
        *,
        trailing_text: str = "",
        images: list[str] | None = None,
        max_image_side: int | None = None,
        adapters: dict[str | None, ResidentInklingAdapter | None] | None = None,
        question_adapters: list[str | None] | None = None,
        frame: str = DEFAULT_SEGMENT_FRAME,
        separators: bool = False,
        replay_tokens: int = 0,
    ) -> dict[str, Any]:
        inner = _unwrap_inkling(model)
        chat_direct = frame == FRAME_CHAT_DIRECT
        tail_ids, tail_embeds = _build_tail_inputs(
            inner,
            tokenizer,
            trailing_text,
            images,
            max_image_side=max_image_side,
            frame=frame,
        )
        # Invariant: mounted segments, optional separators, and sliding-window
        # reprefill always run under unadapted base weights W_0 (delta_W = 0).
        # Reuse unpacked mounted prefixes across repeated decide_segments calls
        # even when tail_ids/tail_embeds is non-empty; callers clone before
        # mutating so the cached mount remains immutable.
        reuse_mount_ok = bool(segment_ids and not separators and replay_tokens <= 0)
        from_mounted_cache = False
        if reuse_mount_ok:
            mount_key = (model_key, tuple(segment_ids), frame, 0)
            with self._lock:
                cached_mount = self._mounted_prefixes.get(mount_key)
                if cached_mount is not None:
                    self._mounted_prefixes.move_to_end(mount_key)
            if cached_mount is not None:
                mounted_cache, prefix_tokens, reused_prefix = cached_mount
                from_mounted_cache = True
            else:
                mounted_cache, reprefill_ids, prefix_tokens, reused_prefix, _, _ = (
                    self.assemble_cache(
                        inner,
                        tokenizer,
                        model_key,
                        segment_ids,
                        frame=frame,
                        trailing_tokens=0,
                        separators=False,
                        replay_tokens=0,
                    )
                )
                if reprefill_ids:
                    _prefill_tokens(inner, reprefill_ids, mounted_cache)
                with self._lock:
                    self._mounted_prefixes[mount_key] = (
                        mounted_cache,
                        prefix_tokens,
                        reused_prefix,
                    )
                    while len(self._mounted_prefixes) > _MAX_MOUNTED_PREFIXES:
                        self._mounted_prefixes.popitem(last=False)
                from_mounted_cache = True
        elif segment_ids:
            mounted_cache, reprefill_ids, prefix_tokens, reused_prefix, _, _ = (
                self.assemble_cache(
                    inner,
                    tokenizer,
                    model_key,
                    segment_ids,
                    frame=frame,
                    trailing_tokens=len(tail_ids),
                    separators=separators,
                    replay_tokens=replay_tokens,
                )
            )
            if reprefill_ids:
                _prefill_tokens(inner, reprefill_ids, mounted_cache)
        else:
            sink_len, sink_cache, _ = self._get_or_build_sink(
                inner, tokenizer, model_key, frame
            )
            mounted_cache = clone_inkling_cache(sink_cache)
            prefix_tokens = sink_len
            reused_prefix = sink_len

        letter_ids = None if chat_direct else letter_token_ids(tokenizer)
        full_prefix = prefix_tokens + len(tail_ids)
        q_adapters = (
            list(question_adapters)
            if question_adapters is not None
            else [None] * len(questions)
        )
        grouped: OrderedDict[str | None, list[int]] = OrderedDict()
        for q_idx, adapter_key in enumerate(q_adapters):
            grouped.setdefault(adapter_key, []).append(q_idx)

        max_batch = min(
            _MAX_TAIL_BATCH,
            max(1, _TAIL_BATCH_MEMORY_LIMIT // max(1, _cache_nbytes(mounted_cache))),
        )
        group_keys = list(grouped)
        group_of_key = {key: i for i, key in enumerate(group_keys)}
        group_adapter_objs = [
            None if adapters is None else adapters.get(key) for key in group_keys
        ]
        # Invariant: when distinct adapters fit in one memory-bounded batch,
        # stack their LoRA weights as 3D [B, r_max, dim] so all adapters + base
        # slots run in a single dense batched forward pass over shared cartridges.
        use_stacked = (
            len(group_keys) > 1
            and len(group_keys) <= max_batch
            and all(
                a is None or isinstance(a, ResidentInklingAdapter)
                for a in group_adapter_objs
            )
        )

        def _build_subset_tail(
            instructions: str, subset: list[tuple[Any, str]]
        ) -> tuple[list[int], list[list[int]]]:
            if chat_direct:
                words = _chat_direct_option_words(subset)
                return (
                    _chat_direct_tail_ids(tokenizer, instructions, subset),
                    _word_option_token_ids(tokenizer, words),
                )
            assert letter_ids is not None
            return (
                _question_tail_ids(tokenizer, render_question(instructions, subset)),
                letter_ids[: len(subset)],
            )

        if use_stacked:
            if tail_embeds is not None or tail_ids:
                stem_cache = clone_inkling_cache(mounted_cache, batch_size=len(group_keys))
                stacked_stem = _stack_adapters_for_slots(group_adapter_objs)
                with active_inkling_adapter(inner, stacked_stem):
                    if tail_embeds is not None:
                        _prefill_embeds_batched(inner, tail_embeds, stem_cache, len(group_keys))
                    else:
                        _prefill_tokens_batched(inner, tail_ids, stem_cache, len(group_keys))
            else:
                stem_cache = mounted_cache

            plan_items = []
            first_tails: list[list[int]] = []
            first_counts: list[int] = []
            first_option_ids: list[list[list[int]]] = []
            first_slot_groups: list[int] = []
            first_slot_adapters: list[ResidentInklingAdapter | None] = []
            for q_idx, question in enumerate(questions):
                instructions, options = question_options(question)
                groups = [range(len(options))] if chat_direct else option_groups(len(options))
                g_idx = group_of_key[q_adapters[q_idx]]
                a_obj = group_adapter_objs[g_idx]
                for group in groups:
                    subset = [options[i] for i in group]
                    q_tail, q_opt_ids = _build_subset_tail(instructions, subset)
                    first_tails.append(q_tail)
                    first_counts.append(len(subset))
                    first_option_ids.append(q_opt_ids)
                    first_slot_groups.append(g_idx if (tail_embeds is not None or tail_ids) else 0)
                    first_slot_adapters.append(a_obj)
                plan_items.append((q_idx, question, instructions, options, groups, g_idx, a_obj))

            first_readouts = self._score_tails(
                inner,
                stem_cache,
                first_tails,
                first_counts,
                letter_ids,
                tail_option_ids=first_option_ids,
                slot_cache_rows=first_slot_groups,
                slot_adapters=first_slot_adapters,
            )
            answers: list[dict[str, Any] | None] = [None] * len(questions)
            total_input_tokens = sum(full_prefix + len(t) for t in first_tails)
            group_readouts = [0] * len(group_keys)
            for g_idx in first_slot_groups:
                group_readouts[g_idx if (tail_embeds is not None or tail_ids) else 0] += 1

            offset = 0
            for q_idx, question, instructions, options, groups, g_idx, a_obj in plan_items:
                num_groups = len(groups)
                part_readouts = first_readouts[offset : offset + num_groups]
                offset += num_groups
                parts = [p for p, _ in part_readouts]
                legal_mass = part_readouts[-1][1] if part_readouts else None
                if any(p is None for p in parts):
                    probs = None
                elif num_groups == 1:
                    probs = parts[0]
                else:
                    winners = [
                        options[group[int(np.argmax(p))]]
                        for group, p in zip(groups, parts, strict=True)
                    ]
                    final_tail, final_opt_ids = _build_subset_tail(instructions, winners)
                    ((final_probs, legal_mass),) = self._score_tails(
                        inner,
                        stem_cache,
                        [final_tail],
                        [len(winners)],
                        letter_ids,
                        tail_option_ids=[final_opt_ids],
                        slot_cache_rows=[g_idx if (tail_embeds is not None or tail_ids) else 0],
                        slot_adapters=[a_obj],
                    )
                    total_input_tokens += full_prefix + len(final_tail)
                    group_readouts[g_idx] += 1
                    probs = (
                        None
                        if final_probs is None
                        else compose_groups(parts, final_probs)
                    )
                answers[q_idx] = (
                    {"type": "refusal", "name": question.name}
                    if probs is None
                    else build_answer(question, probs, legal_mass=legal_mass)
                )

            total_cached_tokens = reused_prefix + (len(group_keys) - 1) * prefix_tokens
            total_cached_tokens += sum(max(0, r - 1) for r in group_readouts) * full_prefix
            return {
                "answers": answers,
                "input_tokens": total_input_tokens,
                "cached_tokens": total_cached_tokens,
            }

        answers = [None] * len(questions)
        total_input_tokens = 0
        total_cached_tokens = reused_prefix
        multi_group = len(grouped) > 1
        needs_clone = multi_group or (
            from_mounted_cache and (tail_embeds is not None or bool(tail_ids))
        )

        for group_idx, (adapter_key, q_indices) in enumerate(grouped.items()):
            group_cache = (
                clone_inkling_cache(mounted_cache) if needs_clone else mounted_cache
            )
            adapter_obj = None if adapters is None else adapters.get(adapter_key)
            with active_inkling_adapter(inner, adapter_obj):
                if tail_embeds is not None:
                    _prefill_embeds(inner, tail_embeds, group_cache)
                elif tail_ids:
                    _prefill_tokens(inner, tail_ids, group_cache)

                plan_items = []
                first_tails = []
                first_counts = []
                first_option_ids = []
                for q_idx in q_indices:
                    question = questions[q_idx]
                    instructions, options = question_options(question)
                    groups = (
                        [range(len(options))]
                        if chat_direct
                        else option_groups(len(options))
                    )
                    for group in groups:
                        subset = [options[i] for i in group]
                        q_tail, q_opt_ids = _build_subset_tail(instructions, subset)
                        first_tails.append(q_tail)
                        first_counts.append(len(subset))
                        first_option_ids.append(q_opt_ids)
                    plan_items.append((q_idx, question, instructions, options, groups))

                first_readouts = self._score_tails(
                    inner,
                    group_cache,
                    first_tails,
                    first_counts,
                    letter_ids,
                    tail_option_ids=first_option_ids,
                )
                group_readouts = len(first_tails)
                total_input_tokens += sum(full_prefix + len(t) for t in first_tails)

                offset = 0
                for q_idx, question, instructions, options, groups in plan_items:
                    num_groups = len(groups)
                    part_readouts = first_readouts[offset : offset + num_groups]
                    offset += num_groups
                    parts = [p for p, _ in part_readouts]
                    legal_mass = part_readouts[-1][1] if part_readouts else None
                    if any(p is None for p in parts):
                        probs = None
                    elif num_groups == 1:
                        probs = parts[0]
                    else:
                        winners = [
                            options[group[int(np.argmax(p))]]
                            for group, p in zip(groups, parts, strict=True)
                        ]
                        final_tail, final_opt_ids = _build_subset_tail(
                            instructions, winners
                        )
                        ((final_probs, legal_mass),) = self._score_tails(
                            inner,
                            group_cache,
                            [final_tail],
                            [len(winners)],
                            letter_ids,
                            tail_option_ids=[final_opt_ids],
                        )
                        total_input_tokens += full_prefix + len(final_tail)
                        group_readouts += 1
                        probs = (
                            None
                            if final_probs is None
                            else compose_groups(parts, final_probs)
                        )
                    answers[q_idx] = (
                        {"type": "refusal", "name": question.name}
                        if probs is None
                        else build_answer(question, probs, legal_mass=legal_mass)
                    )
            if group_idx > 0:
                total_cached_tokens += prefix_tokens
            total_cached_tokens += max(0, group_readouts - 1) * full_prefix

        return {
            "answers": answers,
            "input_tokens": total_input_tokens,
            "cached_tokens": total_cached_tokens,
        }

    def _score_tails(
        self,
        inner: Any,
        base_cache: list,
        tails: list[list[int]],
        counts: list[int],
        letter_ids: list[list[int]] | None,
        *,
        tail_option_ids: list[list[list[int]]] | None = None,
        slot_cache_rows: list[int] | None = None,
        slot_adapters: list[ResidentInklingAdapter | None] | None = None,
    ) -> list[tuple[list[float] | None, float | None]]:
        order = sorted(range(len(tails)), key=lambda i: len(tails[i]))
        if tail_option_ids is None:
            assert letter_ids is not None
            per_tail_opts = [letter_ids[:c] for c in counts]
        else:
            per_tail_opts = tail_option_ids

        # Build deduplicated union of option token IDs across all tails in the batch.
        flat_list: list[int] = []
        id_to_col: dict[int, int] = {}
        tail_col_slices: list[list[list[int]]] = []
        for opt_groups in per_tail_opts:
            slices_for_tail: list[list[int]] = []
            for ids in opt_groups:
                cols: list[int] = []
                for tid in ids:
                    col = id_to_col.get(tid)
                    if col is None:
                        col = len(flat_list)
                        id_to_col[tid] = col
                        flat_list.append(tid)
                    cols.append(col)
                slices_for_tail.append(cols)
            tail_col_slices.append(slices_for_tail)

        option_ids = mx.array(flat_list, dtype=mx.int32)
        use_hidden = (
            hasattr(inner, "lm_head")
            and callable(getattr(inner, "model", None))
            and not getattr(inner.model, "_reference_visits", None)
        )
        lm_rows = (
            _lm_head_rows(inner.lm_head, option_ids).astype(mx.float32)
            if use_hidden
            else None
        )

        can_share = (
            use_hidden
            and not _is_muse_glimmer_model(inner)
            and (slot_cache_rows is None or len(set(slot_cache_rows)) == 1)
            and _cache_batch_size(base_cache) == 1
        )
        if can_share:
            batches = _pack_tail_batches(
                tails, order, _MAX_SHARED_TAIL_BATCH, _SHARED_TAIL_TOKEN_BUDGET
            )
        else:
            row_bytes = max(1, _cache_nbytes(base_cache))
            if slot_cache_rows is not None:
                n_rows = max(1, len(set(slot_cache_rows)))
                row_bytes = max(1, row_bytes // n_rows)
            max_batch = min(
                _MAX_TAIL_BATCH,
                max(1, _TAIL_BATCH_MEMORY_LIMIT // row_bytes),
            )
            batches = [
                order[start : start + max_batch]
                for start in range(0, len(order), max_batch)
            ]

        results: list[tuple[list[float] | None, float | None]] = [
            (None, None)
        ] * len(tails)
        for indices in batches:
            batch_tails = [tails[i] for i in indices]
            if can_share and max(len(t) for t in batch_tails) <= _PREFILL_STEP:
                work_cache = make_shared_prefix_cache(base_cache, len(batch_tails))
            elif slot_cache_rows is not None:
                work_cache = _gather_inkling_cache(
                    base_cache, [slot_cache_rows[i] for i in indices]
                )
            else:
                work_cache = clone_inkling_cache(base_cache, batch_size=len(batch_tails))
            if slot_adapters is not None:
                stacked = _stack_adapters_for_slots([slot_adapters[i] for i in indices])
                with active_inkling_adapter(inner, stacked):
                    option_logits, log_z = _prefill_batched_option_logits(
                        inner,
                        batch_tails,
                        work_cache,
                        option_ids,
                        lm_head_rows=lm_rows,
                        return_logsumexp=True,
                    )
            else:
                option_logits, log_z = _prefill_batched_option_logits(
                    inner,
                    batch_tails,
                    work_cache,
                    option_ids,
                    lm_head_rows=lm_rows,
                    return_logsumexp=True,
                )
            table = np.asarray(option_logits.tolist(), dtype=np.float64)
            log_z_arr = np.asarray(log_z.tolist(), dtype=np.float64)
            for row, idx in enumerate(indices):
                slices = tail_col_slices[idx]
                count = len(slices)
                merged = np.full(count, -np.inf, dtype=np.float64)
                for owner in range(count):
                    for col in slices[owner]:
                        merged[owner] = np.logaddexp(merged[owner], table[row, col])
                if not np.isfinite(merged).any():
                    results[idx] = (None, 0.0)
                    continue
                top = merged[np.isfinite(merged)].max()
                weights = np.exp(merged - top)
                row_lse = float(log_z_arr[row])
                opt_lse = float(top + np.log(weights.sum()))
                legal_mass = (
                    float(np.clip(np.exp(opt_lse - row_lse), 0.0, 1.0))
                    if np.isfinite(row_lse)
                    else 0.0
                )
                results[idx] = ((weights / weights.sum()).tolist(), legal_mass)
        return results

    def generate_segments(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        segment_ids: list[str],
        messages: list[dict[str, Any]],
        *,
        frame: str = DEFAULT_SEGMENT_FRAME,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        adapter: ResidentInklingAdapter | None = None,
        separators: bool = False,
        replay_tokens: int = 0,
        tools: list[dict[str, Any]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        sparse_top_k: int | None = None,
    ) -> dict[str, Any]:
        """Generate a chat completion over stitched NoPE KV segments."""
        try:
            inner = _unwrap_inkling(model)
            prefix_ids, tail_ids = _chat_prefix_and_tail_ids(
                tokenizer,
                messages,
                tools=tools,
                chat_template_kwargs=chat_template_kwargs,
            )
            cache, reprefill_ids, prefix_tokens, reused_prefix, _, cold_tokens = (
                self.assemble_cache(
                    inner,
                    tokenizer,
                    model_key,
                    segment_ids,
                    frame=frame,
                    trailing_tokens=len(tail_ids),
                    separators=separators,
                    replay_tokens=replay_tokens,
                    custom_sink_ids=prefix_ids,
                    sparse_top_k=sparse_top_k,
                )
            )
            # Invariant: mounted segments and sliding-window reprefill run under W_0;
            # optional suffix aLoRA activates only on the chat tail and decode tokens.
            if reprefill_ids:
                _prefill_tokens(inner, reprefill_ids, cache)

            stops = _stop_token_ids(tokenizer)
            stop_strings = [s for s in (stop or []) if s]
            generated: list[int] = []
            finish_reason = "length"
            with active_inkling_adapter(inner, adapter):
                logits = _prefill_tokens(inner, tail_ids, cache)
                for _ in range(max(1, int(max_tokens))):
                    token_id = _sample_next_token(logits, temperature, top_p)
                    if token_id in stops:
                        finish_reason = "stop"
                        break
                    generated.append(token_id)
                    if stop_strings and any(
                        s in tokenizer.decode(generated, skip_special_tokens=True)
                        for s in stop_strings
                    ):
                        finish_reason = "stop"
                        break
                    logits = _extract_logits(
                        inner(mx.array([[token_id]], dtype=mx.int32), cache=cache)
                    )[:, -1, :]
                    mx.eval(logits, [c.state for c in cache])

            text = tokenizer.decode(generated, skip_special_tokens=True) if generated else ""
            for s in stop_strings:
                idx = text.find(s)
                if idx >= 0:
                    text = text[:idx]
                    finish_reason = "stop"
            return {
                "text": text,
                "prompt_tokens": prefix_tokens + len(tail_ids),
                "completion_tokens": len(generated),
                "cached_tokens": reused_prefix - cold_tokens,
                "finish_reason": finish_reason,
            }
        finally:
            mx.clear_cache()

    def stats(self) -> dict[str, int | None]:
        with self._lock:
            return {
                "segments": len(self._segments),
                "bytes": self.nbytes,
                "max_bytes": self.max_bytes,
                "disk_segments": len(self._disk_entries),
                "disk_bytes": self.disk_bytes,
                "max_disk_bytes": self.max_disk_bytes,
                "disk_evictions": self.disk_evictions,
                "hits": self.hits,
                "misses": self.misses,
                "upstream_fetches": self.upstream_fetches,
            }


InklingSegmentStore = KVSegmentStore
