# SPDX-License-Identifier: Apache-2.0
"""Content-addressed NoPE KV segment cache and stitching for Inkling 2 models."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..api.decisions import (
    ANSWER_PREFIX,
    build_answer,
    letter_token_ids,
    option_groups,
    question_options,
    render_question,
)
from ..models.openjev import compose_groups
from ..patches.inkling2 import cache as inkling_cache

DEFAULT_SEGMENT_FRAME = "inkling-file-v1"
_PREFILL_STEP = 2048
_QUANT_BITS = 4
_QUANT_GROUP_SIZE = 64
_MAX_TAIL_BATCH = 8
_TAIL_BATCH_MEMORY_LIMIT = 2 * 1024**3
_MIN_STORE_BYTES = 1024**3
_MAX_AUTO_STORE_BYTES = 16 * 1024**3
_SENTINEL = "<<OMLX_SEGMENT_BODY>>"


class SegmentMissingError(KeyError):
    """One or more requested segment IDs are not present in the store."""

    def __init__(self, missing: list[str]):
        self.missing = list(missing)
        super().__init__(f"missing segments: {', '.join(self.missing)}")


def _unwrap_inkling(model: Any) -> Any:
    if hasattr(model, "restore_cache") and hasattr(
        getattr(model, "model", None), "cache_layout"
    ):
        return model
    if hasattr(model, "language_model") and hasattr(
        model.language_model, "restore_cache"
    ):
        return model.language_model
    return model


def is_inkling_model(model: Any) -> bool:
    """Return True when ``model`` exposes Inkling 2's NoPE cache layout."""
    inner = _unwrap_inkling(model)
    body = getattr(inner, "model", None)
    return (
        body is not None
        and hasattr(body, "cache_layout")
        and hasattr(inner, "restore_cache")
        and hasattr(inner, "make_cache")
    )


def _default_store_bytes() -> int:
    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return _MIN_STORE_BYTES
    return max(_MIN_STORE_BYTES, min(_MAX_AUTO_STORE_BYTES, total_ram // 16))


def _sliding_window_size(inner: Any) -> int:
    args = getattr(inner, "args", None)
    text_args = getattr(args, "text", args)
    return int(getattr(text_args, "sliding_window_size", 1024))


def _global_kv_indices(inner: Any) -> list[int]:
    return [kv_idx for kv_idx, _ in inner.model.cache_layout() if kv_idx is not None]


def _stitch_separator_ids(tokenizer: Any, index: int, seg: InklingSegment) -> list[int]:
    label = seg.path or seg.segment_id[:12]
    return list(
        tokenizer.encode(
            f"\n// [END FILE {index + 1}: {label}]\n", add_special_tokens=False
        )
    )


def _append_global_kv(
    inner: Any,
    cache: list,
    global_indices: list[int],
    seg: InklingSegment,
    trim: int,
) -> int:
    mount_len = seg.tokens - trim
    if mount_len <= 0:
        return 0
    to_eval: list[mx.array] = []
    for kv_idx in global_indices:
        qk, qv = seg.global_kv[kv_idx]
        k_part = mx.dequantize(*qk, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS)
        v_part = mx.dequantize(*qv, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS)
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
    inner.restore_cache(cache)
    return mount_len


def _frame_text(path: str, content: str) -> str:
    return f"\n// === FILE: {path} ===\n{content}\n" if path else f"\n{content}\n"


def _sink_prefix_ids(tokenizer: Any) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Reference files:\n{_SENTINEL}"}],
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort="none",
    )
    return list(
        tokenizer.encode(rendered.split(_SENTINEL, 1)[0], add_special_tokens=False)
    )


def _question_tail_ids(tokenizer: Any, question_text: str) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": f"Reference files:\n{_SENTINEL}\n\n{question_text}",
            },
            {"role": "assistant", "content": ANSWER_PREFIX},
        ],
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=True,
        reasoning_effort="none",
    )
    return list(
        tokenizer.encode(rendered.split(_SENTINEL, 1)[1], add_special_tokens=False)
    )


def _chat_tail_ids(tokenizer: Any, messages: list[dict[str, Any]]) -> list[int]:
    rendered_messages: list[dict[str, Any]] = []
    injected = False
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") in ("text", "input_text")
            )
        if not injected and role == "user":
            rendered_messages.append(
                {
                    "role": "user",
                    "content": f"Reference files:\n{_SENTINEL}\n\n{content}",
                }
            )
            injected = True
        else:
            rendered_messages.append({"role": role, "content": content})
    if not injected:
        rendered_messages.insert(
            0, {"role": "user", "content": f"Reference files:\n{_SENTINEL}"}
        )
    rendered = tokenizer.apply_chat_template(
        rendered_messages,
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort="none",
    )
    if rendered_messages[-1].get("role") != "assistant":
        rendered += "<|message_model|><|content_text|>"
    return list(
        tokenizer.encode(rendered.split(_SENTINEL, 1)[1], add_special_tokens=False)
    )


def _stop_token_ids(tokenizer: Any) -> set[int]:
    stops: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        stops.add(eos)
    elif isinstance(eos, (list, tuple, set)):
        stops.update(int(x) for x in eos)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        for tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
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


def _segment_digest(model_key: str, frame: str, path: str, content: str) -> str:
    digest = hashlib.sha256()
    for part in (
        model_key,
        frame,
        str(_QUANT_BITS),
        str(_QUANT_GROUP_SIZE),
        path,
        content,
    ):
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _repeat_or_keep(arr: mx.array | None, batch_size: int) -> mx.array | None:
    if arr is None or batch_size == 1:
        return arr
    return mx.repeat(arr, batch_size, axis=0)


def clone_inkling_cache(cache: list, batch_size: int = 1) -> list:
    """Return a mutable shallow copy of an Inkling 2 cache, optionally batched."""
    cloned = []
    for entry in cache:
        if hasattr(entry, "keys") and hasattr(entry, "offset"):
            c = type(entry)()
            c.keys = _repeat_or_keep(entry.keys[..., : entry.offset, :], batch_size)
            c.values = _repeat_or_keep(entry.values[..., : entry.offset, :], batch_size)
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


def _cache_nbytes(cache: list) -> int:
    total = 0
    for entry in cache:
        if hasattr(entry, "keys") and hasattr(entry, "offset"):
            if entry.keys is not None:
                total += entry.keys[..., : entry.offset, :].nbytes
                total += entry.values[..., : entry.offset, :].nbytes
        else:
            total += sum(arr.nbytes for arr in entry.cache if arr is not None)
    return total


def _prefill_tokens(inner: Any, token_ids: list[int], cache: list) -> mx.array:
    arr = mx.array(token_ids, dtype=mx.int32)[None]
    pos = 0
    logits = None
    while pos < len(token_ids):
        end = min(len(token_ids), pos + _PREFILL_STEP)
        logits = inner(arr[:, pos:end], cache=cache)
        mx.eval(logits[:, -1:], [c.state for c in cache])
        pos = end
    return logits[:, -1, :]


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
    inner: Any, tails: list[list[int]], cache: list, option_ids: mx.array
) -> mx.array:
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
    final_rows: list[mx.array | None] = [None] * batch_size
    start = 0
    while start < total:
        end = min(total, start + _PREFILL_STEP)
        chunk = tokens[:, start:end]
        out = (
            inner.model(chunk, cache, None, capture={})
            if use_hidden
            else inner(chunk, cache=cache)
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
        return stacked[:, option_ids].astype(mx.float32)
    # Invariant: accumulate option logits and softcap in fp32 so bf16 ULP steps
    # (0.125 in [16, 32)) do not quantize decision probabilities into ties.
    rows = _lm_head_rows(inner.lm_head, option_ids).astype(mx.float32)
    logits = stacked.astype(mx.float32) @ rows.T
    bias = getattr(inner.lm_head, "bias", None)
    if bias is not None:
        logits = logits + bias[option_ids].astype(mx.float32)
    softcap = float(getattr(inner, "_softcap", 0.0) or 0.0)
    if softcap > 0.0:
        logits = softcap * mx.tanh(logits / softcap)
    return logits


def _snapshot_tail(cache: list, global_indices: set[int]) -> tuple[dict, int]:
    tail: dict[int, tuple[str, int, tuple]] = {}
    nbytes = 0
    to_eval: list[mx.array] = []
    for idx, entry in enumerate(cache):
        if idx in global_indices:
            continue
        if isinstance(entry, inkling_cache.ArraysCache):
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


@dataclass
class InklingSegment:
    """Compact 4-bit global NoPE KV slice for one framed document."""

    segment_id: str
    model_key: str
    frame: str
    path: str
    tokens: int
    global_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]]
    tail_ids: np.ndarray
    kv_bytes: int
    tail: dict[int, tuple[str, int, tuple]] | None = None
    tail_bytes: int = 0

    @property
    def nbytes(self) -> int:
        return self.kv_bytes + self.tail_bytes + self.tail_ids.nbytes


class InklingSegmentStore:
    """Thread-safe LRU store of Inkling 2 NoPE KV segments with optional SSD backing."""

    def __init__(
        self,
        max_bytes: int | None = None,
        disk_dir: str | Path | None = None,
    ):
        self.max_bytes = (
            _default_store_bytes() if max_bytes is None else max(0, int(max_bytes))
        )
        self.disk_dir = Path(disk_dir) if disk_dir else None
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self.nbytes = 0
        self.hits = 0
        self.misses = 0
        self._segments: OrderedDict[str, InklingSegment] = OrderedDict()
        self._sinks: dict[tuple[str, str], tuple[int, list]] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._segments)

    def _get_or_build_sink(
        self, inner: Any, tokenizer: Any, model_key: str, frame: str
    ) -> tuple[int, list]:
        sink_key = (model_key, frame)
        with self._lock:
            cached = self._sinks.get(sink_key)
        if cached is not None:
            return cached
        sink_ids = _sink_prefix_ids(tokenizer)
        sink_cache = inner.make_cache()
        _prefill_tokens(inner, sink_ids, sink_cache)
        result = (len(sink_ids), sink_cache)
        with self._lock:
            self._sinks[sink_key] = result
        return result

    def _disk_paths(self, disk_dir: Path, segment_id: str) -> tuple[Path, Path]:
        return (
            disk_dir / f"{segment_id}.safetensors",
            disk_dir / f"{segment_id}.json",
        )

    def _save_to_disk(self, seg: InklingSegment) -> None:
        if self.disk_dir is None:
            return
        weights_path, meta_path = self._disk_paths(self.disk_dir, seg.segment_id)
        if weights_path.is_file() and meta_path.is_file():
            return
        arrays: dict[str, mx.array] = {
            "tail_ids": mx.array(seg.tail_ids, dtype=mx.int32)
        }
        for kv_idx, (qk, qv) in seg.global_kv.items():
            for part_idx, arr in enumerate(qk):
                arrays[f"k.{kv_idx}.{part_idx}"] = arr
            for part_idx, arr in enumerate(qv):
                arrays[f"v.{kv_idx}.{part_idx}"] = arr
        tmp_weights = weights_path.with_name(f".{seg.segment_id}.tmp.safetensors")
        mx.save_safetensors(str(tmp_weights), arrays)
        os.replace(tmp_weights, weights_path)
        meta = {
            "segment_id": seg.segment_id,
            "model_key": seg.model_key,
            "frame": seg.frame,
            "path": seg.path,
            "tokens": seg.tokens,
            "kv_indices": sorted(seg.global_kv),
            "quant_parts": len(next(iter(seg.global_kv.values()))[0]),
        }
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

    def _load_from_disk(self, segment_id: str) -> InklingSegment | None:
        if self.disk_dir is None:
            return None
        weights_path, meta_path = self._disk_paths(self.disk_dir, segment_id)
        if not (weights_path.is_file() and meta_path.is_file()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arrays = mx.load(str(weights_path))
        # Invariant: materialize on the loading thread so lazy graphs never
        # capture a CPU stream belonging to another thread.
        mx.eval(list(arrays.values()))
        parts = int(meta["quant_parts"])
        global_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = {}
        kv_bytes = 0
        for kv_idx in meta["kv_indices"]:
            qk = tuple(arrays[f"k.{kv_idx}.{p}"] for p in range(parts))
            qv = tuple(arrays[f"v.{kv_idx}.{p}"] for p in range(parts))
            global_kv[int(kv_idx)] = (qk, qv)
            kv_bytes += sum(a.nbytes for a in qk) + sum(a.nbytes for a in qv)
        tail_ids = np.asarray(arrays["tail_ids"].tolist(), dtype=np.int32)
        return InklingSegment(
            segment_id=meta["segment_id"],
            model_key=meta["model_key"],
            frame=meta["frame"],
            path=meta["path"],
            tokens=int(meta["tokens"]),
            global_kv=global_kv,
            tail_ids=tail_ids,
            kv_bytes=kv_bytes,
        )

    def _insert(self, seg: InklingSegment) -> None:
        with self._lock:
            existing = self._segments.pop(seg.segment_id, None)
            if existing is not None:
                self.nbytes -= existing.nbytes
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
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("model_key") == model_key and meta.get("frame") == frame

    def missing_segments(
        self,
        model_key: str,
        segment_ids: list[str],
        frame: str = DEFAULT_SEGMENT_FRAME,
    ) -> list[str]:
        """Return IDs from ``segment_ids`` not present for ``model_key`` and ``frame``."""
        return [
            sid for sid in segment_ids if not self.has_segment(sid, model_key, frame)
        ]

    def get(self, segment_id: str) -> InklingSegment | None:
        """Fetch a segment by ID from RAM or SSD backing."""
        with self._lock:
            seg = self._segments.get(segment_id)
            if seg is not None:
                self._segments.move_to_end(segment_id)
                self.hits += 1
                return seg
        loaded = self._load_from_disk(segment_id)
        if loaded is not None:
            self._insert(loaded)
            with self._lock:
                self.hits += 1
            return loaded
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
    ) -> tuple[InklingSegment, bool]:
        """Build or reuse a content-addressed 4-bit global NoPE KV segment."""
        inner = _unwrap_inkling(model)
        seg_id = _segment_digest(model_key, frame, path, content)
        existing = self.get(seg_id)
        if existing is not None and (not keep_tail or existing.tail is not None):
            return existing, False

        sink_len, sink_cache = self._get_or_build_sink(inner, tokenizer, model_key, frame)
        file_ids = list(
            tokenizer.encode(_frame_text(path, content), add_special_tokens=False)
        )
        if not file_ids:
            raise ValueError("segment content produced zero tokens")

        work_cache = clone_inkling_cache(sink_cache)
        _prefill_tokens(inner, file_ids, work_cache)

        global_indices = _global_kv_indices(inner)
        global_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = {}
        to_eval: list[Any] = []
        for kv_idx in global_indices:
            c = work_cache[kv_idx]
            # Invariant: mx.contiguous detaches the post-sink slice before 4-bit
            # quantization so the prefill buffer can be released.
            k = mx.contiguous(c.keys[..., sink_len : c.offset, :])
            v = mx.contiguous(c.values[..., sink_len : c.offset, :])
            qk = mx.quantize(k, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS)
            qv = mx.quantize(v, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS)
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
        seg = InklingSegment(
            segment_id=seg_id,
            model_key=model_key,
            frame=frame,
            path=path,
            tokens=len(file_ids),
            global_kv=global_kv,
            tail_ids=np.asarray(file_ids[-window:], dtype=np.int32),
            kv_bytes=kv_bytes,
            tail=tail,
            tail_bytes=tail_bytes,
        )
        self._save_to_disk(seg)
        self._insert(seg)
        return seg, True

    def assemble_cache(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        segment_ids: list[str],
        *,
        frame: str = DEFAULT_SEGMENT_FRAME,
        trailing_tokens: int = 0,
    ) -> tuple[list, list[int], int, int]:
        """Stitch segments into an Inkling 2 cache; returns ``(cache, reprefill_ids, total_tokens, reused_tokens)``."""
        if not segment_ids:
            raise ValueError("segments must be a non-empty list")
        segments: list[InklingSegment] = []
        missing: list[str] = []
        for seg_id in segment_ids:
            seg = self.get(seg_id)
            if seg is None or seg.model_key != model_key or seg.frame != frame:
                missing.append(seg_id)
            else:
                segments.append(seg)
        if missing:
            raise SegmentMissingError(missing)

        inner = _unwrap_inkling(model)
        sink_len, sink_cache = self._get_or_build_sink(inner, tokenizer, model_key, frame)
        global_indices = _global_kv_indices(inner)
        global_set = set(global_indices)
        window = _sliding_window_size(inner)
        last_seg = segments[-1]
        multi = len(segments) > 1

        if not multi:
            use_tail = last_seg.tail is not None
            needed = max(
                0,
                min(window, last_seg.tokens, len(last_seg.tail_ids))
                - max(0, trailing_tokens),
            )
            trim = 0 if use_tail else needed
            reprefill_ids = [] if trim == 0 else last_seg.tail_ids[-trim:].tolist()
            cache = inner.make_cache()
            for kv_idx in global_indices:
                cache[kv_idx].keys = sink_cache[kv_idx].keys[..., :sink_len, :]
                cache[kv_idx].values = sink_cache[kv_idx].values[..., :sink_len, :]
                cache[kv_idx].offset = sink_len
            mounted = sink_len + _append_global_kv(
                inner, cache, global_indices, last_seg, trim
            )
            if use_tail and last_seg.tail is not None:
                for idx, entry in enumerate(cache):
                    if idx in global_set:
                        continue
                    kind, meta, snap = last_seg.tail[idx]
                    if kind == "sliding":
                        c = inkling_cache.ArraysCache(len(snap), window=meta)
                        c.cache = list(snap)
                        cache[idx] = c
                    else:
                        entry.cache = list(snap)
                inner.restore_cache(cache)
            elif mounted == sink_len:
                sink_cloned = clone_inkling_cache(sink_cache)
                for idx in range(len(cache)):
                    if idx not in global_set:
                        cache[idx] = sink_cloned[idx]
                inner.restore_cache(cache)
            total_tokens = sink_len + last_seg.tokens
            return cache, reprefill_ids, total_tokens, mounted

        # Invariant: multi-file mounts prefill short BF16 KVLink separators
        # between frozen 4-bit segments so boundary tokens attend causally
        # across preceding files and preserve file attribution.
        cache = clone_inkling_cache(sink_cache)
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
                reprefill_ids = (
                    [] if needed == 0 else seg.tail_ids[-needed:].tolist()
                ) + sep_ids
                total_tokens += mounted_seg + len(reprefill_ids)
                return cache, reprefill_ids, total_tokens, reused_tokens
            mounted_seg = _append_global_kv(inner, cache, global_indices, seg, 0)
            reused_tokens += mounted_seg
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
        frame: str = DEFAULT_SEGMENT_FRAME,
    ) -> dict[str, Any]:
        """Score typed decision questions over stitched segments in batched tail passes."""
        inner = _unwrap_inkling(model)
        trailing_ids = (
            list(tokenizer.encode(f"\n{trailing_text}\n", add_special_tokens=False))
            if trailing_text
            else []
        )
        base_cache, reprefill_ids, prefix_tokens, reused_prefix = self.assemble_cache(
            inner,
            tokenizer,
            model_key,
            segment_ids,
            frame=frame,
            trailing_tokens=len(trailing_ids),
        )
        extra_ids = reprefill_ids + trailing_ids
        if extra_ids:
            _prefill_tokens(inner, extra_ids, base_cache)

        letter_ids = letter_token_ids(tokenizer)
        full_prefix = prefix_tokens + len(trailing_ids)

        plan_items = []
        first_tails: list[list[int]] = []
        first_counts: list[int] = []
        for question in questions:
            instructions, options = question_options(question)
            groups = option_groups(len(options))
            for group in groups:
                q_text = render_question(instructions, [options[i] for i in group])
                first_tails.append(_question_tail_ids(tokenizer, q_text))
                first_counts.append(len(group))
            plan_items.append((question, instructions, options, groups))

        first_probs = self._score_tails(
            inner, base_cache, first_tails, first_counts, letter_ids
        )

        answers = []
        total_input_tokens = sum(full_prefix + len(t) for t in first_tails)
        total_readouts = len(first_tails)
        offset = 0
        for question, instructions, options, groups in plan_items:
            num_groups = len(groups)
            parts = first_probs[offset : offset + num_groups]
            offset += num_groups
            if any(p is None for p in parts):
                probs = None
            elif num_groups == 1:
                probs = parts[0]
            else:
                winners = [
                    options[group[int(np.argmax(p))]]
                    for group, p in zip(groups, parts, strict=True)
                ]
                final_tail = _question_tail_ids(
                    tokenizer, render_question(instructions, winners)
                )
                (final_probs,) = self._score_tails(
                    inner, base_cache, [final_tail], [len(winners)], letter_ids
                )
                total_input_tokens += full_prefix + len(final_tail)
                total_readouts += 1
                probs = (
                    None
                    if final_probs is None
                    else compose_groups(parts, final_probs)
                )
            answers.append(
                {"type": "refusal", "name": question.name}
                if probs is None
                else build_answer(question, probs)
            )

        return {
            "answers": answers,
            "input_tokens": total_input_tokens,
            "cached_tokens": reused_prefix + max(0, total_readouts - 1) * full_prefix,
        }

    def _score_tails(
        self,
        inner: Any,
        base_cache: list,
        tails: list[list[int]],
        counts: list[int],
        letter_ids: list[list[int]],
    ) -> list[list[float] | None]:
        order = sorted(range(len(tails)), key=lambda i: len(tails[i]))
        max_batch = min(
            _MAX_TAIL_BATCH,
            max(1, _TAIL_BATCH_MEMORY_LIMIT // max(1, _cache_nbytes(base_cache))),
        )
        max_count = max(counts)
        flat_list = [t for ids in letter_ids[:max_count] for t in ids]
        option_ids = mx.array(flat_list)
        col_slices: list[tuple[list[int], int]] = []
        pos = 0
        for ids in letter_ids[:max_count]:
            col_slices.append((list(range(pos, pos + len(ids))), len(ids)))
            pos += len(ids)
        results: list[list[float] | None] = [None] * len(tails)
        for start in range(0, len(order), max_batch):
            indices = order[start : start + max_batch]
            batch_tails = [tails[i] for i in indices]
            work_cache = clone_inkling_cache(base_cache, batch_size=len(batch_tails))
            option_logits = _prefill_batched_option_logits(
                inner, batch_tails, work_cache, option_ids
            )
            table = np.asarray(option_logits.tolist(), dtype=np.float64)
            for row, idx in enumerate(indices):
                count = counts[idx]
                merged = np.full(count, -np.inf, dtype=np.float64)
                for owner in range(count):
                    for col in col_slices[owner][0]:
                        merged[owner] = np.logaddexp(merged[owner], table[row, col])
                if not np.isfinite(merged).any():
                    results[idx] = None
                    continue
                weights = np.exp(merged - merged[np.isfinite(merged)].max())
                results[idx] = (weights / weights.sum()).tolist()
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
    ) -> dict[str, Any]:
        """Generate a chat completion over stitched Inkling 2 segments."""
        inner = _unwrap_inkling(model)
        tail_ids = _chat_tail_ids(tokenizer, messages)
        cache, reprefill_ids, prefix_tokens, reused_prefix = self.assemble_cache(
            inner,
            tokenizer,
            model_key,
            segment_ids,
            frame=frame,
            trailing_tokens=len(tail_ids),
        )
        logits = _prefill_tokens(inner, reprefill_ids + tail_ids, cache)

        stops = _stop_token_ids(tokenizer)
        stop_strings = [s for s in (stop or []) if s]
        generated: list[int] = []
        finish_reason = "length"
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
            logits = inner(mx.array([[token_id]], dtype=mx.int32), cache=cache)[:, -1, :]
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
            "cached_tokens": reused_prefix,
            "finish_reason": finish_reason,
        }

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "segments": len(self._segments),
                "bytes": self.nbytes,
                "max_bytes": self.max_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }
