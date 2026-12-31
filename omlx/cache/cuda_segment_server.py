# SPDX-License-Identifier: Apache-2.0
"""Standalone CUDA NoPE KV cartridge packer & store HTTP server.

Runs directly inside ``jundot/omlx-cuda-helper:latest`` (MLX-CUDA on NVIDIA
DGX Spark / GB10 or any CUDA GPU) with zero extra dependencies beyond Python
stdlib, ``mlx``, ``numpy``, ``tokenizers``, and ``omlx_cuda_helper``.

Exposes the exact wire protocol consumed by ``KVSegmentStore(upstream_url=...)``
on Apple Silicon oMLX servers:

- ``GET  /health``
- ``GET  /v1/segments/stats``
- ``POST /v1/segments``
- ``POST /v1/segments/batch``
- ``POST /v1/segments/check``
- ``GET  /v1/segments/{segment_id}/meta``
- ``GET  /v1/segments/{segment_id}/weights``

Example (inside ``jundot/omlx-cuda-helper:latest``):

    docker run -d --init --name kv-packer --gpus all --restart unless-stopped \\
      -p 8010:8010 \\
      -v /home/dev/models:/models:ro \\
      -v /home/dev/kv_segments:/store \\
      -v /home/dev/cuda_segment_server.py:/app/cuda_segment_server.py:ro \\
      --entrypoint python3 \\
      jundot/omlx-cuda-helper:latest /app/cuda_segment_server.py \\
      --model-dir /models/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit \\
      --store-dir /store --port 8010
"""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import posixpath
import re
import signal
import socket
import struct
import threading
import time
from typing import Any
import urllib.error
import urllib.request

import mlx.core as mx
import numpy as np
import tokenizers

logger = logging.getLogger("omlx.cuda_segment_server")

DEFAULT_SEGMENT_FRAME = "inkling-file-v1"
CODEC_AFFINE4_G64 = "affine4_g64"
CODEC_KIVI2_G64_SINK16 = "kivi2_g64_sink16"
CODEC_RHT_LM_K3V2 = "rht_lm_k3v2"
CODEC_SPARSE_NOPE_K3V2 = "sparse_nope_k3v2"
SPARSE_NOPE_PAGE_SIZE = 64
SPARSE_NOPE_SKIP_EARLY = 4

_SUPPORTED_CODECS = frozenset(
    {
        CODEC_AFFINE4_G64,
        CODEC_KIVI2_G64_SINK16,
        CODEC_RHT_LM_K3V2,
        CODEC_SPARSE_NOPE_K3V2,
    }
)
_CODEC_VERSIONS = {
    CODEC_AFFINE4_G64: 1,
    CODEC_KIVI2_G64_SINK16: 2,
    CODEC_RHT_LM_K3V2: 3,
    CODEC_SPARSE_NOPE_K3V2: 6,
}
_QUANT_BITS = 4
_QUANT_GROUP_SIZE = 64
_KIVI2_BITS = 2
_KIVI2_GROUP_SIZE = 64
_KIVI2_SINK_TOKENS = 16
DEFAULT_MAX_TOKENS = 32768
_INTERIM_REPLY = b"HTTP/1.1 100 Continue\r\n\r\n"
_CLIENT_CHECK_SECONDS = 1.0
_SAFE_SEGMENT_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

_LM_2_VALS = (-1.510418, -0.452780, 0.452780, 1.510418)
_LM_3_VALS = (
    -2.151946,
    -1.343909,
    -0.756005,
    -0.245094,
    0.245094,
    0.756005,
    1.343909,
    2.151946,
)
_LM_MAP = {
    2: mx.array(_LM_2_VALS, dtype=mx.float32),
    3: mx.array(_LM_3_VALS, dtype=mx.float32),
}
_SIGN_CACHE: dict[int, mx.array] = {}


class SegmentTooLargeError(ValueError):
    """A segment has more tokens than the server packs."""


class ClientGoneError(Exception):
    """The client closed its connection before its pack started."""


def _sign_f32(dim: int) -> mx.array:
    arr = _SIGN_CACHE.get(dim)
    if arr is None:
        rng = np.random.default_rng(12345)
        arr = mx.array(rng.choice([-1.0, 1.0], size=(dim,)).astype(np.float32))
        mx.eval(arr)
        _SIGN_CACHE[dim] = arr
    return arr


def _pack_indices_bytes(idx: mx.array, bits: int) -> mx.array:
    b, h, t, d = idx.shape
    if bits == 2:
        r = idx.reshape(b, h, t, d // 4, 4).astype(mx.uint8)
        return r[..., 0] | (r[..., 1] << 2) | (r[..., 2] << 4) | (r[..., 3] << 6)
    if bits == 3:
        r = idx.reshape(b, h, t, d // 8, 8).astype(mx.uint32)
        w = r[..., 0]
        for j in range(1, 8):
            w = w | (r[..., j] << (3 * j))
        return mx.stack(
            [
                (w & 0xFF).astype(mx.uint8),
                ((w >> 8) & 0xFF).astype(mx.uint8),
                ((w >> 16) & 0xFF).astype(mx.uint8),
            ],
            axis=-1,
        ).reshape(b, h, t, (d // 8) * 3)
    raise ValueError(f"Unsupported RHT bit width: {bits}")


def _pack_rht_tensor(x: mx.array, bits: int, *, unit_rms: bool) -> tuple[mx.array, ...]:
    dim = int(x.shape[-1])
    xf = x.astype(mx.float32)
    if unit_rms:
        norm = None
        u = xf
    else:
        norm = mx.sqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-8).astype(
            mx.float16
        )
        u = xf / norm.astype(mx.float32)
    rot = mx.hadamard_transform(u * _sign_f32(dim))
    lut = _LM_MAP[bits]
    th = 0.5 * (lut[:-1] + lut[1:])
    idx = mx.sum(rot[..., None] > th, axis=-1).astype(mx.uint8)
    packed = _pack_indices_bytes(idx, bits)
    return (packed,) if norm is None else (packed, norm)


def _active_sparse_nope_indices(
    global_indices: list[int], skip_early: int = SPARSE_NOPE_SKIP_EARLY
) -> list[int]:
    if skip_early > 0 and len(global_indices) > skip_early:
        return list(global_indices[skip_early:])
    return list(global_indices)


def _compute_page_mean_int8(
    k_raw: mx.array, page_size: int = SPARSE_NOPE_PAGE_SIZE
) -> tuple[mx.array, mx.array]:
    """Compute pre-RHT symmetric INT8 page means matching omlx/cache/sparse_nope.py."""
    b, h_kv, seq_len, dim = (int(s) for s in k_raw.shape)
    if seq_len <= 0:
        raise ValueError("_compute_page_mean_int8 requires seq_len > 0")
    n_pages = (seq_len + page_size - 1) // page_size
    pad = n_pages * page_size - seq_len
    kf = k_raw.astype(mx.float32)
    if pad > 0:
        kf = mx.concatenate(
            [kf, mx.zeros((b, h_kv, pad, dim), dtype=mx.float32)], axis=2
        )
    pages = kf.reshape(b, h_kv, n_pages, page_size, dim)
    counts = np.full((n_pages,), page_size, dtype=np.float32)
    if pad > 0:
        counts[-1] = float(seq_len - (n_pages - 1) * page_size)
    k_mean = mx.sum(pages, axis=3) / mx.array(counts)[None, None, :, None]
    amax = mx.max(mx.abs(k_mean), axis=-1, keepdims=True)
    scale = mx.maximum(amax * (1.0 / 127.0), 1e-7).astype(mx.float16)
    q = mx.clip(mx.round(k_mean / scale.astype(mx.float32)), -127.0, 127.0).astype(
        mx.int8
    )
    return q, scale


def _pack_kv(
    k: mx.array, v: mx.array, codec: str
) -> tuple[tuple[mx.array, ...], tuple[mx.array, ...]]:
    if codec == CODEC_SPARSE_NOPE_K3V2:
        k_packed, k_norms = _pack_rht_tensor(k, 3, unit_rms=False)
        k_mean_q, k_mean_s = _compute_page_mean_int8(k)
        (v_packed,) = _pack_rht_tensor(v, 2, unit_rms=True)
        return (k_packed, k_norms, k_mean_q, k_mean_s), (v_packed,)
    if codec == CODEC_RHT_LM_K3V2:
        return (
            _pack_rht_tensor(k, 3, unit_rms=False),
            _pack_rht_tensor(v, 2, unit_rms=True),
        )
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
        kt = k[:, :, sink:, :].transpose(0, 1, 3, 2)
        pad = (-int(kt.shape[-1])) % _KIVI2_GROUP_SIZE
        if pad:
            kt = mx.pad(kt, [(0, 0), (0, 0), (0, 0), (0, pad)])
        kq, ks, kb = mx.quantize(kt, group_size=_KIVI2_GROUP_SIZE, bits=_KIVI2_BITS)
        vq, vs, vb = mx.quantize(
            v[:, :, sink:, :], group_size=_KIVI2_GROUP_SIZE, bits=_KIVI2_BITS
        )
        return (k_head, kq, ks, kb), (v_head, vq, vs, vb)
    raise ValueError(f"Unsupported codec: {codec!r}")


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


def _extract_quant_spec(cfg: dict[str, Any], *, fp16_activations: bool = False) -> str:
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
    """Compute a fast, deterministic checkpoint fingerprint matching omlx/cache/inkling_segments.py."""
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
    cfg_obj: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg_obj = loaded
        except (OSError, ValueError):
            cfg_obj = {}
    quant_spec = _extract_quant_spec(cfg_obj, fp16_activations=fp16_activations)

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
    wh = hashlib.sha256()
    index_path = resolved / "model.safetensors.index.json"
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

    th = hashlib.sha256()
    for name in _TOKENIZER_FILES:
        tf = resolved / name
        if not tf.is_file():
            continue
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
    return fp.hexdigest()


def segment_digest(
    model_key: str,
    frame: str,
    path: str,
    content: str,
    codec: str,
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


def frame_text(path: str, content: str) -> str:
    return f"\n// === FILE: {path} ===\n{content}\n" if path else f"\n{content}\n"


def _glimmer_sink_prefix(today: str) -> str:
    return (
        "<|begin_of_text|><|start|>system<|message|>"
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        f"Current date: {today}.\n\n"
        "Reasoning strength: 8.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        '- "self": private reasoning and tool planning.\n'
        '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n'
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        '# Valid recipients: "self", "commentary", "user".'
        "<|eot|><|start|>user<|message|>Reference files:\n"
    )


def _inkling_sink_prefix() -> str:
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0"
        "<|end_message|><|message_user|><|content_text|>Reference files:\n"
    )


class CudaSegmentPacker:
    """Loads a NoPE-capable model on MLX-CUDA and packs content-addressed KV segments."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        model_key: str | None = None,
        aliases: list[str] | None = None,
        store_dir: str | Path,
        max_disk_bytes: int | None = 256 * 1024**3,
        default_codec: str = CODEC_RHT_LM_K3V2,
        chunk_size: int = 2048,
        push_url: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        if default_codec not in _SUPPORTED_CODECS:
            raise ValueError(f"Unsupported default codec: {default_codec!r}")
        self.model_dir = Path(model_dir)
        self.checkpoint_fingerprint = compute_checkpoint_fingerprint(self.model_dir)
        self.model_key = model_key or self.model_dir.name
        self.aliases = set(aliases or []) | {self.model_key}
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.max_disk_bytes = max_disk_bytes
        self.default_codec = default_codec
        self.chunk_size = max(128, int(chunk_size))
        self.push_url = push_url.rstrip("/") if push_url else None
        self.max_tokens = max_tokens

        self._gpu_lock = threading.Lock()
        self._disk_lock = threading.Lock()
        self._disk_entries: OrderedDict[str, int] = OrderedDict()
        self.disk_bytes = 0
        self.disk_evictions = 0
        self.hits = 0
        self.misses = 0
        self.packed_count = 0
        self.pushed_count = 0
        self.total_packed_tokens = 0
        self.total_pack_seconds = 0.0

        self._scan_disk_entries()

        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config", cfg)
        model_type = str(cfg.get("model_type") or text_cfg.get("model_type") or "")
        self.tokenizer = tokenizers.Tokenizer.from_file(
            str(self.model_dir / "tokenizer.json")
        )

        t0 = time.perf_counter()
        if "muse_glimmer" in model_type:
            from omlx_cuda_helper.families.muse_glimmer.stage import load_stage

            self.family = "muse_glimmer"
            self.num_layers = int(text_cfg["num_hidden_layers"])
            self.stage = load_stage(self.model_dir, 0, self.num_layers)
            self.stage.enable_kernels()
            self.global_indices = [
                i
                for i, layer in enumerate(self.stage.layers)
                if layer.attention.window is None
            ]
            self.window_size = int(text_cfg.get("sliding_window", 2048))
        elif "inkling" in model_type:
            from omlx_cuda_helper.families.inkling2.stage import load_stage

            self.family = "inkling2"
            self.num_layers = int(text_cfg.get("num_hidden_layers", 48))
            self.stage = load_stage(self.model_dir, 0, self.num_layers)
            self.stage.enable_kernels()
            self.global_indices = [
                i for i, is_sliding in enumerate(self.stage.cfg.sliding) if not is_sliding
            ]
            self.window_size = int(self.stage.cfg.window)
        else:
            raise ValueError(
                f"Unsupported model_type {model_type!r} for CUDA KV cartridging"
            )

        self.device = self.stage.device
        self._sink_tag: str | None = None
        self._sink_len: int = 0
        self._sink_job: list | None = None
        self._sink_entered: dict[int, mx.array] = {}
        self._ensure_sink_locked()
        logger.info(
            "Loaded %s (%s, %d layers, %d global NoPE layers) on %s in %.2fs (active=%.2f GB)",
            self.model_key,
            self.family,
            self.num_layers,
            len(self.global_indices),
            self.device,
            time.perf_counter() - t0,
            mx.get_active_memory() / 1e9,
        )

    def _disk_paths(self, segment_id: str) -> tuple[Path, Path]:
        return (
            self.store_dir / f"{segment_id}.safetensors",
            self.store_dir / f"{segment_id}.json",
        )

    def _scan_disk_entries(self) -> None:
        found: list[tuple[float, str, int]] = []
        for meta_path in self.store_dir.glob("*.json"):
            if meta_path.name.startswith("."):
                continue
            seg_id = meta_path.stem
            if not _SAFE_SEGMENT_ID.match(seg_id):
                continue
            weights_path = self.store_dir / f"{seg_id}.safetensors"
            if not weights_path.is_file():
                continue
            try:
                w_st = weights_path.stat()
                m_st = meta_path.stat()
            except OSError:
                continue
            found.append(
                (max(w_st.st_mtime, m_st.st_mtime), seg_id, w_st.st_size + m_st.st_size)
            )
        found.sort(key=lambda item: item[0])
        to_unlink: list[tuple[Path, Path]] = []
        with self._disk_lock:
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
        if self.max_disk_bytes is None:
            return []
        to_unlink: list[tuple[Path, Path]] = []
        while (
            self._disk_entries
            and self.disk_bytes + incoming_bytes > self.max_disk_bytes
        ):
            victim = None
            for cand in self._disk_entries:
                if cand != protected:
                    victim = cand
                    break
            if victim is None:
                break
            self.disk_bytes -= self._disk_entries.pop(victim)
            self.disk_evictions += 1
            to_unlink.append(self._disk_paths(victim))
        return to_unlink

    def _touch_disk(self, segment_id: str) -> None:
        with self._disk_lock:
            if segment_id in self._disk_entries:
                self._disk_entries.move_to_end(segment_id)

    def _prefill_glimmer(self, job: list, token_ids: list[int]) -> None:
        for start in range(0, len(token_ids), self.chunk_size):
            chunk_ids = mx.array(
                token_ids[start : start + self.chunk_size], dtype=mx.int32
            )
            h = self.stage.embed(chunk_ids)
            for j, cache in enumerate(job):
                h = self.stage.layers[j](h, cache, self.stage.frequencies)
            mx.eval(h, [a for c in job for a in c.arrays()])
            mx.clear_cache()

    def _prefill_glimmer_batched(self, job: list, token_rows: list[list[int]]) -> None:
        batch = len(token_rows)
        max_len = max(len(r) for r in token_rows)
        padded = np.zeros((batch, max_len), dtype=np.int32)
        for row_idx, row in enumerate(token_rows):
            padded[row_idx, : len(row)] = row
        eps = self.stage.layers[0].eps
        for start in range(0, max_len, self.chunk_size):
            chunk_ids = mx.array(padded[:, start : start + self.chunk_size], dtype=mx.int32)
            h = mx.fast.rms_norm(self.stage.embedding(chunk_ids), None, eps)
            for j, cache in enumerate(job):
                h = self.stage.layers[j](h, cache, self.stage.frequencies)
            mx.eval(h, [a for c in job for a in c.arrays()])
            mx.clear_cache()

    def _prefill_inkling(
        self, job: list, token_ids: list[int], entered: dict[int, mx.array]
    ) -> dict[int, mx.array]:
        cur_entered = dict(entered)
        for start in range(0, len(token_ids), self.chunk_size):
            chunk_ids = mx.array(
                token_ids[start : start + self.chunk_size], dtype=mx.int32
            )
            h = self.stage._embed(chunk_ids)[None]
            h, _, _ = self.stage._forward(job, h, cur_entered, None)
            mx.eval(h, [a for c in job for a in c.arrays()])
            mx.clear_cache()
        return cur_entered

    def _ensure_sink_locked(self) -> tuple[int, list, dict[int, mx.array]]:
        tag = datetime.now().strftime("%Y-%m-%d") if self.family == "muse_glimmer" else "static"
        if self._sink_job is not None and self._sink_tag == tag:
            return self._sink_len, self._sink_job, self._sink_entered
        prefix = (
            _glimmer_sink_prefix(tag)
            if self.family == "muse_glimmer"
            else _inkling_sink_prefix()
        )
        sink_ids = list(self.tokenizer.encode(prefix, add_special_tokens=False).ids)
        job = self.stage.new_job(self.num_layers)
        entered: dict[int, mx.array] = {}
        if self.family == "muse_glimmer":
            self._prefill_glimmer(job, sink_ids)
        else:
            entered = self._prefill_inkling(job, sink_ids, {})
        mx.synchronize()
        self._sink_tag = tag
        self._sink_len = len(sink_ids)
        self._sink_job = job
        self._sink_entered = entered
        return self._sink_len, job, entered

    def _clone_job(self, job: list, batch_size: int = 1) -> list:
        out = []
        if self.family == "muse_glimmer":
            for c in job:
                nc = type(c)(c.window)
                if c.keys is not None:
                    nc.keys = (
                        mx.repeat(c.keys, batch_size, axis=0)
                        if batch_size > 1
                        else mx.contiguous(c.keys)
                    )
                    nc.values = (
                        mx.repeat(c.values, batch_size, axis=0)
                        if batch_size > 1
                        else mx.contiguous(c.values)
                    )
                    nc.offset = c.offset
                out.append(nc)
        else:
            for c in job:
                nc = type(c)()
                if c.keys is not None:
                    nc.keys = mx.contiguous(c.keys)
                    nc.values = mx.contiguous(c.values)
                nc.conv = [
                    None if a is None else mx.contiguous(a) for a in c.conv
                ]
                out.append(nc)
        return out

    def canonical_model_key(self, requested: str | None) -> str:
        if not requested or requested in self.aliases:
            return self.model_key
        return requested

    def has_segment(
        self, segment_id: str, model_key: str, frame: str = DEFAULT_SEGMENT_FRAME
    ) -> bool:
        if not _SAFE_SEGMENT_ID.match(segment_id):
            return False
        weights_path, meta_path = self._disk_paths(segment_id)
        if not (weights_path.is_file() and meta_path.is_file()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            meta.get("codec") in _SUPPORTED_CODECS
            and meta.get("model_key") == self.canonical_model_key(model_key)
            and meta.get("frame") == frame
        )

    def get_meta(self, segment_id: str) -> dict[str, Any] | None:
        if not _SAFE_SEGMENT_ID.match(segment_id):
            return None
        weights_path, meta_path = self._disk_paths(segment_id)
        if not (weights_path.is_file() and meta_path.is_file()):
            with self._disk_lock:
                self.misses += 1
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        self._touch_disk(segment_id)
        with self._disk_lock:
            self.hits += 1
        return meta

    def get_weights(self, segment_id: str) -> bytes | None:
        if not _SAFE_SEGMENT_ID.match(segment_id):
            return None
        weights_path, meta_path = self._disk_paths(segment_id)
        if not (weights_path.is_file() and meta_path.is_file()):
            return None
        try:
            data = weights_path.read_bytes()
        except OSError:
            return None
        self._touch_disk(segment_id)
        return data

    def _push_to_downstream(
        self, target_url: str, meta: dict[str, Any], weights_path: Path
    ) -> bool:
        try:
            weights = weights_path.read_bytes()
            meta_b64 = base64.b64encode(json.dumps(meta).encode("utf-8")).decode("ascii")
            req = urllib.request.Request(
                f"{target_url.rstrip('/')}/v1/segments/import",
                data=weights,
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-Segment-Meta-B64": meta_b64,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                if resp.status == 200:
                    with self._disk_lock:
                        self.pushed_count += 1
                    return True
        except (urllib.error.URLError, OSError) as exc:
            logger.warning("Push to %s failed for %s: %s", target_url, meta["segment_id"], exc)
        return False

    @contextmanager
    def _gpu_turn(self, client_gone: Callable[[], bool]) -> Iterator[None]:
        while not self._gpu_lock.acquire(timeout=_CLIENT_CHECK_SECONDS):
            if client_gone():
                raise ClientGoneError
        try:
            yield
        finally:
            self._gpu_lock.release()

    def _encode(self, path: str, content: str) -> list[int]:
        fids = list(
            self.tokenizer.encode(frame_text(path, content), add_special_tokens=False).ids
        )
        if not fids:
            raise ValueError("segment content produced zero tokens")
        if 0 < self.max_tokens < len(fids):
            raise SegmentTooLargeError(
                f"segment {path!r} has {len(fids)} tokens, "
                f"more than the limit of {self.max_tokens}"
            )
        return fids

    def _pack_row(
        self,
        job: list,
        row: int,
        sink_len: int,
        fids: list[int],
        codec: str,
        arrays: dict[str, mx.array],
    ) -> tuple[dict[str, int], dict[str, int], int]:
        """Pack one batch row of ``job`` into ``arrays``, one evaluated layer at a time."""
        tail_window = min(len(fids), self.window_size)
        arrays["tail_ids"] = mx.array(np.asarray(fids[-tail_window:], dtype=np.int32))
        rows = slice(row, row + 1)
        span = slice(sink_len, sink_len + len(fids))
        k_parts: dict[str, int] = {}
        v_parts: dict[str, int] = {}
        kv_bytes = 0
        target_indices = (
            _active_sparse_nope_indices(self.global_indices)
            if codec == CODEC_SPARSE_NOPE_K3V2
            else self.global_indices
        )
        for idx in target_indices:
            c = job[idx]
            k = mx.contiguous(c.keys[rows, :, span, :])
            v = mx.contiguous(c.values[rows, :, span, :])
            qk, qv = _pack_kv(k, v, codec)
            mx.eval(qk, qv)
            for p, arr in enumerate(qk):
                arrays[f"k.{idx}.{p}"] = arr
                kv_bytes += arr.nbytes
            for p, arr in enumerate(qv):
                arrays[f"v.{idx}.{p}"] = arr
                kv_bytes += arr.nbytes
            k_parts[str(idx)] = len(qk)
            v_parts[str(idx)] = len(qv)
        mx.eval(arrays["tail_ids"])
        mx.synchronize()
        return k_parts, v_parts, kv_bytes

    def pack_segment(
        self,
        path: str,
        content: str,
        *,
        model_key: str | None = None,
        frame: str = DEFAULT_SEGMENT_FRAME,
        codec: str | None = None,
        push_url: str | None = None,
        client_gone: Callable[[], bool] = lambda: False,
    ) -> dict[str, Any]:
        active_codec = self.default_codec if not codec else str(codec)
        if active_codec not in _SUPPORTED_CODECS:
            raise ValueError(f"Unsupported codec: {active_codec!r}")
        mkey = self.canonical_model_key(model_key)
        seg_id = segment_digest(
            mkey,
            frame,
            path,
            content,
            active_codec,
            checkpoint_fingerprint=self.checkpoint_fingerprint,
        )

        weights_path, meta_path = self._disk_paths(seg_id)
        if weights_path.is_file() and meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self._touch_disk(seg_id)
                with self._disk_lock:
                    self.hits += 1
                return {
                    "segment": seg_id,
                    "tokens": int(meta["tokens"]),
                    "bytes": int(meta.get("kv_bytes") or weights_path.stat().st_size),
                    "built": False,
                    "codec": meta["codec"],
                    "frame": meta["frame"],
                }
            except (OSError, ValueError, KeyError):
                pass

        fids = self._encode(path, content)

        with self._gpu_turn(client_gone):
            # Double-check after acquiring lock in case another request just packed it.
            if weights_path.is_file() and meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                return {
                    "segment": seg_id,
                    "tokens": int(meta["tokens"]),
                    "bytes": int(meta.get("kv_bytes") or weights_path.stat().st_size),
                    "built": False,
                    "codec": meta["codec"],
                    "frame": meta["frame"],
                }

            job: list = []
            arrays: dict[str, mx.array] = {}
            try:
                t0 = time.perf_counter()
                sink_len, sink_job, sink_entered = self._ensure_sink_locked()
                job = self._clone_job(sink_job)
                if self.family == "muse_glimmer":
                    self._prefill_glimmer(job, fids)
                else:
                    self._prefill_inkling(job, fids, sink_entered)
                k_parts, v_parts, kv_bytes = self._pack_row(
                    job, 0, sink_len, fids, active_codec, arrays
                )
                dt = time.perf_counter() - t0
                meta, weights_path = self._persist_packed_segment(
                    seg_id,
                    mkey,
                    frame,
                    path,
                    fids,
                    active_codec,
                    arrays,
                    k_parts,
                    v_parts,
                    kv_bytes,
                    dt,
                )
            finally:
                # A propagating traceback still references both containers, and
                # unfinished GPU work returns its buffers only when it ends.
                job.clear()
                arrays.clear()
                mx.synchronize()
                mx.clear_cache()

        target = push_url or self.push_url
        pushed = self._push_to_downstream(target, meta, weights_path) if target else False
        return {
            "segment": seg_id,
            "tokens": len(fids),
            "bytes": kv_bytes,
            "built": True,
            "codec": active_codec,
            "frame": frame,
            "pack_ms": round(dt * 1000.0, 2),
            "tok_per_s": round(len(fids) / max(dt, 1e-6), 1),
            "pushed": pushed,
        }

    def _persist_packed_segment(
        self,
        seg_id: str,
        mkey: str,
        frame: str,
        path: str,
        fids: list[int],
        active_codec: str,
        arrays: dict[str, mx.array],
        k_parts: dict[str, int],
        v_parts: dict[str, int],
        kv_bytes: int,
        dt: float,
    ) -> tuple[dict[str, Any], Path]:
        weights_path, meta_path = self._disk_paths(seg_id)
        meta = {
            "segment_id": seg_id,
            "model_key": mkey,
            "frame": frame,
            "path": path,
            "tokens": len(fids),
            "kv_bytes": kv_bytes,
            "codec": active_codec,
            "codec_version": _CODEC_VERSIONS[active_codec],
            "kv_indices": sorted(int(k) for k in k_parts),
            "quant_parts": next(iter(k_parts.values())),
            "k_parts": k_parts,
            "v_parts": v_parts,
        }
        if self.checkpoint_fingerprint:
            meta["checkpoint_fingerprint"] = self.checkpoint_fingerprint
        tmp_weights = weights_path.with_name(f".{seg_id}.tmp.safetensors")
        tmp_meta = meta_path.with_suffix(".json.tmp")
        mx.save_safetensors(str(tmp_weights), arrays)
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        entry_bytes = tmp_weights.stat().st_size + tmp_meta.stat().st_size

        with self._disk_lock:
            old = self._disk_entries.pop(seg_id, 0)
            if old:
                self.disk_bytes -= old
            to_unlink = self._evict_disk_locked(entry_bytes, protected=seg_id)
        for w_path, m_path in to_unlink:
            w_path.unlink(missing_ok=True)
            m_path.unlink(missing_ok=True)

        os.replace(tmp_weights, weights_path)
        os.replace(tmp_meta, meta_path)
        with self._disk_lock:
            prev = self._disk_entries.pop(seg_id, 0)
            if prev:
                self.disk_bytes -= prev
            self._disk_entries[seg_id] = entry_bytes
            self.disk_bytes += entry_bytes
            self.packed_count += 1
            self.total_packed_tokens += len(fids)
            self.total_pack_seconds += dt
        return meta, weights_path

    def pack_batch(
        self,
        items: list[tuple[str, str]],
        *,
        model_key: str | None = None,
        frame: str = DEFAULT_SEGMENT_FRAME,
        codec: str | None = None,
        push_url: str | None = None,
        max_batch: int = 16,
        token_budget: int = 6144,
        client_gone: Callable[[], bool] = lambda: False,
    ) -> list[dict[str, Any]]:
        """Pack multiple files using length-bucketed batched prefill on CUDA."""
        active_codec = self.default_codec if not codec else str(codec)
        if active_codec not in _SUPPORTED_CODECS:
            raise ValueError(f"Unsupported codec: {active_codec!r}")
        mkey = self.canonical_model_key(model_key)

        results: list[dict[str, Any] | None] = [None] * len(items)
        # Deduplicate identical segments within the same batch and fast-path warm disk hits.
        pending: list[tuple[str, str, list[int], list[int]]] = []
        pending_by_id: dict[str, int] = {}
        for idx, (path, content) in enumerate(items):
            seg_id = segment_digest(
                mkey,
                frame,
                path,
                content,
                active_codec,
                checkpoint_fingerprint=self.checkpoint_fingerprint,
            )
            weights_path, meta_path = self._disk_paths(seg_id)
            if weights_path.is_file() and meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    self._touch_disk(seg_id)
                    with self._disk_lock:
                        self.hits += 1
                    results[idx] = {
                        "segment": seg_id,
                        "tokens": int(meta["tokens"]),
                        "bytes": int(meta.get("kv_bytes") or weights_path.stat().st_size),
                        "built": False,
                        "codec": meta["codec"],
                        "frame": meta["frame"],
                    }
                    continue
                except (OSError, ValueError, KeyError):
                    pass
            if seg_id in pending_by_id:
                pending[pending_by_id[seg_id]][3].append(idx)
                continue
            fids = self._encode(path, content)
            pending_by_id[seg_id] = len(pending)
            pending.append((seg_id, path, fids, [idx]))

        if not pending:
            return [r for r in results if r is not None]

        # Non-glimmer families fall back to serial packing.
        if self.family != "muse_glimmer":
            for seg_id, path, fids, orig_indices in pending:
                first_i = orig_indices[0]
                res = self.pack_segment(
                    items[first_i][0],
                    items[first_i][1],
                    model_key=mkey,
                    frame=frame,
                    codec=active_codec,
                    push_url=push_url,
                    client_gone=client_gone,
                )
                for oi in orig_indices:
                    results[oi] = dict(res) if oi == first_i else {**res, "built": False}
            return [r for r in results if r is not None]

        # Length-bucketed grouping: only batch items that fit inside the sliding
        # window together with the sink (<= 1024 tokens) so fused SDPA runs bit-exact
        # with low padding overhead. Longer files already saturate GB10 at B=1.
        pending.sort(key=lambda entry: len(entry[2]))
        max_batch_len = max(128, min(1024, self.window_size - 256))
        buckets: list[list[tuple[str, str, list[int], list[int]]]] = []
        cur: list[tuple[str, str, list[int], list[int]]] = []
        for entry in pending:
            elen = len(entry[2])
            if elen > max_batch_len:
                if cur:
                    buckets.append(cur)
                    cur = []
                buckets.append([entry])
                continue
            if cur:
                cand_n = len(cur) + 1
                min_len = len(cur[0][2])
                if (
                    cand_n > max_batch
                    or cand_n * elen > token_budget
                    or (min_len > 0 and elen * 100 > min_len * 135)
                ):
                    buckets.append(cur)
                    cur = [entry]
                else:
                    cur.append(entry)
            else:
                cur.append(entry)
        if cur:
            buckets.append(cur)

        target = push_url or self.push_url

        for bucket in buckets:
            if len(bucket) == 1:
                seg_id, path, fids, orig_indices = bucket[0]
                first_i = orig_indices[0]
                res = self.pack_segment(
                    items[first_i][0],
                    items[first_i][1],
                    model_key=mkey,
                    frame=frame,
                    codec=active_codec,
                    push_url=push_url,
                    client_gone=client_gone,
                )
                for oi in orig_indices:
                    results[oi] = dict(res) if oi == first_i else {**res, "built": False}
                continue

            to_push: list[tuple[dict[str, Any], Path, list[int]]] = []
            with self._gpu_turn(client_gone):
                job: list = []
                arrays: dict[str, mx.array] = {}
                try:
                    t0 = time.perf_counter()
                    sink_len, sink_job, _ = self._ensure_sink_locked()
                    bsz = len(bucket)
                    job = self._clone_job(sink_job, batch_size=bsz)
                    self._prefill_glimmer_batched(job, [entry[2] for entry in bucket])
                    mx.synchronize()
                    prefill_dt = time.perf_counter() - t0
                    tot_bucket_tokens = sum(len(entry[2]) for entry in bucket)

                    for row_idx, (seg_id, path, fids, orig_indices) in enumerate(bucket):
                        t_pack0 = time.perf_counter()
                        k_parts, v_parts, kv_bytes = self._pack_row(
                            job, row_idx, sink_len, fids, active_codec, arrays
                        )
                        share_dt = prefill_dt * (len(fids) / max(tot_bucket_tokens, 1)) + (
                            time.perf_counter() - t_pack0
                        )
                        meta, wpath = self._persist_packed_segment(
                            seg_id,
                            mkey,
                            frame,
                            path,
                            fids,
                            active_codec,
                            arrays,
                            k_parts,
                            v_parts,
                            kv_bytes,
                            share_dt,
                        )
                        res_obj = {
                            "segment": seg_id,
                            "tokens": len(fids),
                            "bytes": kv_bytes,
                            "built": True,
                            "codec": active_codec,
                            "frame": frame,
                            "pack_ms": round(share_dt * 1000.0, 2),
                            "tok_per_s": round(len(fids) / max(share_dt, 1e-6), 1),
                            "batch_size": bsz,
                            "pushed": False,
                        }
                        for j, oi in enumerate(orig_indices):
                            results[oi] = dict(res_obj) if j == 0 else {**res_obj, "built": False}
                        if target:
                            to_push.append((meta, wpath, orig_indices))
                        arrays.clear()
                finally:
                    # A propagating traceback still references both containers, and
                    # unfinished GPU work returns its buffers only when it ends.
                    job.clear()
                    arrays.clear()
                    mx.synchronize()
                    mx.clear_cache()

            for meta, wpath, orig_indices in to_push:
                pushed = self._push_to_downstream(target, meta, wpath)
                for oi in orig_indices:
                    if results[oi] is not None:
                        results[oi]["pushed"] = pushed

        return [r for r in results if r is not None]

    def stats(self) -> dict[str, Any]:
        with self._disk_lock:
            avg_tps = (
                round(self.total_packed_tokens / self.total_pack_seconds, 1)
                if self.total_pack_seconds > 0
                else 0.0
            )
            return {
                "model_key": self.model_key,
                "family": self.family,
                "device": self.device,
                "global_layers": len(self.global_indices),
                "default_codec": self.default_codec,
                "disk_segments": len(self._disk_entries),
                "disk_bytes": self.disk_bytes,
                "max_disk_bytes": self.max_disk_bytes,
                "disk_evictions": self.disk_evictions,
                "hits": self.hits,
                "misses": self.misses,
                "packed_count": self.packed_count,
                "pushed_count": self.pushed_count,
                "total_packed_tokens": self.total_packed_tokens,
                "avg_pack_tps": avg_tps,
                "push_url": self.push_url,
                "checkpoint_fingerprint": self.checkpoint_fingerprint,
            }


def make_handler(packer: CudaSegmentPacker):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.info("%s - " + fmt, self.address_string(), *args)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _client_gone(self) -> bool:
            """Whether the client closed its connection, known from the second call on."""
            try:
                if self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT):
                    return False
                if self.request_version != "HTTP/1.1":
                    return False
                # EOF can also come from a client that only finished sending. A closed
                # one answers this write with a reset, which fails the next call's.
                self.connection.sendall(_INTERIM_REPLY)
            except BlockingIOError:
                return False
            except ConnectionError:
                return True
            return False

        def _drop_connection(self) -> None:
            logger.info("Client left before its pack started")
            self.close_connection = True

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("Request body must be a JSON object")
            return obj

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "healthy", **packer.stats()},
                )
                return
            if path == "/v1/segments/stats":
                self._send_json(HTTPStatus.OK, packer.stats())
                return
            if path.startswith("/v1/segments/") and path.endswith("/meta"):
                seg_id = path[len("/v1/segments/") : -len("/meta")]
                meta = packer.get_meta(seg_id)
                if meta is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"error": f"Segment not found: {seg_id}"}
                    )
                    return
                self._send_json(HTTPStatus.OK, meta)
                return
            if path.startswith("/v1/segments/") and path.endswith("/weights"):
                seg_id = path[len("/v1/segments/") : -len("/weights")]
                weights = packer.get_weights(seg_id)
                if weights is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"error": f"Segment not found: {seg_id}"}
                    )
                    return
                self._send_bytes(HTTPStatus.OK, weights, "application/octet-stream")
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/v1/segments":
                try:
                    result = packer.pack_segment(
                        str(body.get("path") or ""),
                        str(body.get("content") or ""),
                        model_key=body.get("model"),
                        frame=str(body.get("frame") or DEFAULT_SEGMENT_FRAME),
                        codec=body.get("codec"),
                        push_url=body.get("push_url"),
                        client_gone=self._client_gone,
                    )
                except ClientGoneError:
                    self._drop_connection()
                    return
                except SegmentTooLargeError as exc:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)}
                    )
                    return
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Pack failed")
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/v1/segments/batch":
                items = body.get("items")
                if not isinstance(items, list) or not items:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST, {"error": "items must be a non-empty list"}
                    )
                    return
                frame = str(body.get("frame") or DEFAULT_SEGMENT_FRAME)
                codec = body.get("codec")
                model_key = body.get("model")
                push_url = body.get("push_url")
                try:
                    pairs = [
                        (str(item.get("path") or ""), str(item.get("content") or ""))
                        for item in items
                    ]
                    results = packer.pack_batch(
                        pairs,
                        model_key=model_key,
                        frame=frame,
                        codec=codec,
                        push_url=push_url,
                        client_gone=self._client_gone,
                    )
                except ClientGoneError:
                    self._drop_connection()
                    return
                except SegmentTooLargeError as exc:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)}
                    )
                    return
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Batch pack failed")
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"results": results, "count": len(results)})
                return

            if path == "/v1/segments/check":
                model_key = str(body.get("model") or packer.model_key)
                frame = str(body.get("frame") or DEFAULT_SEGMENT_FRAME)
                seg_ids = [str(s) for s in (body.get("segments") or [])]
                missing = [
                    sid for sid in seg_ids if not packer.has_segment(sid, model_key, frame)
                ]
                missing_set = set(missing)
                present = [sid for sid in seg_ids if sid not in missing_set]
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "present": present,
                        "missing": missing,
                        "hits": len(present),
                        "total": len(seg_ids),
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    return Handler


def _exit_on_signal(signum: int, _frame: Any) -> None:
    # A normal interpreter exit can wait on unfinished GPU work.
    os._exit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CUDA NoPE KV cartridge packer & store HTTP server"
    )
    parser.add_argument("--model-dir", required=True, help="Path to MLX model directory")
    parser.add_argument(
        "--model-key",
        default=None,
        help="Canonical model_key for segment hashing (defaults to model dir basename)",
    )
    parser.add_argument(
        "--model-alias",
        default="",
        help="Comma-separated aliases mapped to --model-key",
    )
    parser.add_argument(
        "--store-dir",
        required=True,
        help="Persistent NVMe directory for packed KV segments",
    )
    parser.add_argument(
        "--max-disk-gb",
        type=float,
        default=256.0,
        help="Maximum NVMe LRU cache size in GiB (0 = unlimited)",
    )
    parser.add_argument(
        "--default-codec",
        default=CODEC_RHT_LM_K3V2,
        choices=sorted(_SUPPORTED_CODECS),
    )
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument(
        "--push-url",
        default=None,
        help="Optional downstream oMLX base URL to push newly packed segments to",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Reject segments with more tokens than this (0 = unlimited)",
    )
    parser.add_argument(
        "--cache-limit-gb",
        type=float,
        default=4.0,
        help="Freed GPU memory MLX may keep for reuse, in GiB (0 = none)",
    )
    parser.add_argument(
        "--memory-limit-gb",
        type=float,
        default=0.0,
        help="MLX memory guideline in GiB, not a hard cap (0 = MLX default)",
    )
    args = parser.parse_args()
    if min(args.max_tokens, args.cache_limit_gb, args.memory_limit_gb) < 0:
        parser.error("limits must not be negative")
    signal.signal(signal.SIGTERM, _exit_on_signal)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    mx.set_cache_limit(int(args.cache_limit_gb * 1024**3))
    if args.memory_limit_gb > 0:
        mx.set_memory_limit(int(args.memory_limit_gb * 1024**3))
    aliases = [a.strip() for a in args.model_alias.split(",") if a.strip()]
    max_disk_bytes = (
        None if args.max_disk_gb <= 0 else int(args.max_disk_gb * (1024**3))
    )
    packer = CudaSegmentPacker(
        args.model_dir,
        model_key=args.model_key,
        aliases=aliases,
        store_dir=args.store_dir,
        max_disk_bytes=max_disk_bytes,
        default_codec=args.default_codec,
        chunk_size=args.chunk_size,
        push_url=args.push_url,
        max_tokens=args.max_tokens,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(packer))
    logger.info("Listening on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
