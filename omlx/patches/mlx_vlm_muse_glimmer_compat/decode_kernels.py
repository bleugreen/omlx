# SPDX-License-Identifier: Apache-2.0
"""Fused decode and verify kernels for Muse Glimmer."""

from __future__ import annotations

import functools
import math
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from omlx.oqh import trellis

_MAX_HEAD_DIM = 256

_PREP_QKV_SRC = """
    constexpr uint HALF = D / 2;
    constexpr uint GROUPS = D / 32;
    const uint d = thread_position_in_threadgroup.x;
    const uint bl = threadgroup_position_in_grid.y;
    const uint head_idx = threadgroup_position_in_grid.z;
    const uint b = bl / L;
    const uint l = bl % L;
    const uint total_cols = (2 * NQ + 2 * NKV) * D;
    const device T* row = qkvg + long(bl) * total_cols;

    const bool is_q = head_idx < NQ;
    const bool is_k = !is_q && head_idx < (NQ + NKV);

    if (!is_q && !is_k) {
        const uint h = head_idx - NQ - NKV;
        v_out[((long(b) * NKV + h) * L + l) * D + d] = row[(NQ + NKV + h) * D + d];
        return;
    }

    const float x = float(row[head_idx * D + d]);
    const float sq = simd_sum(x * x);
    threadgroup float sbuf[8];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (lane == 0) sbuf[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(lane < GROUPS ? sbuf[lane] : 0.0f);
        if (lane == 0) sbuf[0] = metal::precise::rsqrt(total / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T val = T(x * sbuf[0]);
    if (is_q) {
        val = T(float(val) * q_scale[0]);
    }

    if (USE_ROPE) {
        threadgroup T buf[D];
        buf[d] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pair = d < HALF ? d : (d - HALF);
        const float inv_freq = metal::exp2(-(float(pair) / float(HALF)) * base_log2[0]);
        // Invariant: uint + int matches MLX rope.metal (pos.y + batch_offset).
        const float pos = rope_scale[0] * float(l + offsets[b * OFF_STRIDE]);
        const float angle = pos * inv_freq;
        const float c = metal::fast::cos(angle);
        const float s = metal::fast::sin(angle);
        if (d < HALF) {
            val = T(float(buf[d]) * c - float(buf[d + HALF]) * s);
        } else {
            val = T(float(buf[d - HALF]) * s + float(buf[d]) * c);
        }
    }

    if (is_q) {
        q_out[((long(b) * NQ + head_idx) * L + l) * D + d] = val;
    } else {
        k_out[((long(b) * NKV + (head_idx - NQ)) * L + l) * D + d] = val;
    }
"""


@functools.cache
def _prep_qkv_kernel():
    return mx.fast.metal_kernel(
        name="omlx_muse_prep_qkv",
        input_names=["qkvg", "offsets", "base_log2", "rope_scale", "eps", "q_scale"],
        output_names=["q_out", "k_out", "v_out"],
        source=_PREP_QKV_SRC,
    )


@functools.lru_cache(maxsize=32)
def _f32_scalar(value: float) -> mx.array:
    arr = mx.array([value], dtype=mx.float32)
    mx.eval(arr)
    return arr


def _views_match(linears: Sequence[nn.Module], views: tuple[mx.array, ...]) -> bool:
    for m, v in zip(linears, views):
        if m.get("weight", m.get("tq_words")) is not v:
            return False
    return True


def stacked_linear(
    linears: Sequence[nn.Module], slot: str
) -> Optional[nn.Module]:
    """Row-stacked linear whose source projections become views into its buffers."""
    first = linears[0]
    entry = first.__dict__.get(slot)
    if entry is not None and _views_match(linears, entry[0]):
        return entry[1]

    kind = type(first)
    if kind is nn.QuantizedLinear:
        if any(
            type(m) is not nn.QuantizedLinear
            or "bias" in m
            or m.bits != first.bits
            or m.group_size != first.group_size
            or m.mode != first.mode
            or ("biases" in m) != ("biases" in first)
            for m in linears
        ):
            return None
        rows = [int(m.weight.shape[0]) for m in linears]
        weight = mx.concatenate([m.weight for m in linears], axis=0)
        scales = mx.concatenate([m.scales for m in linears], axis=0)
        has_biases = "biases" in first
        biases = (
            mx.concatenate([m.biases for m in linears], axis=0)
            if has_biases
            else None
        )
        mx.eval(weight, scales, *([biases] if has_biases else []))
        offset = 0
        to_eval = []
        for m, n in zip(linears, rows):
            m.weight = weight[offset : offset + n]
            m.scales = scales[offset : offset + n]
            to_eval.extend((m.weight, m.scales))
            if has_biases:
                m.biases = biases[offset : offset + n]
                to_eval.append(m.biases)
            offset += n
        mx.eval(to_eval)
        mx.clear_cache()
        fused = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
        nn.Module.__init__(fused)
        fused.group_size = first.group_size
        fused.bits = first.bits
        fused.mode = first.mode
        fused.weight = weight
        fused.scales = scales
        if has_biases:
            fused.biases = biases
        views = tuple(m.weight for m in linears)
        first.__dict__[slot] = (views, fused)
        return fused

    if kind is nn.Linear:
        if any(type(m) is not nn.Linear or "bias" in m for m in linears):
            return None
        rows = [int(m.weight.shape[0]) for m in linears]
        weight = mx.concatenate([m.weight for m in linears], axis=0)
        mx.eval(weight)
        offset = 0
        for m, n in zip(linears, rows):
            m.weight = weight[offset : offset + n]
            offset += n
        views = tuple(m.weight for m in linears)
        mx.eval(views)
        mx.clear_cache()
        fused = nn.Linear.__new__(nn.Linear)
        nn.Module.__init__(fused)
        fused.weight = weight
        first.__dict__[slot] = (views, fused)
        return fused

    if kind is trellis.TrellisLinear:
        if any(type(m) is not trellis.TrellisLinear for m in linears):
            return None
        fused = trellis.bank(list(linears), slot)
        views = tuple(m.tq_words for m in linears)
        first.__dict__[slot] = (views, fused)
        return fused

    return None


@functools.lru_cache(maxsize=32)
def _i32_scalar(value: int) -> mx.array:
    arr = mx.array([value], dtype=mx.int32)
    mx.eval(arr)
    return arr


def offsets_pair(offset: Any) -> tuple[mx.array, int]:
    if isinstance(offset, mx.array):
        flat = offset.reshape((-1,)).astype(mx.int32)
        return (flat, 0) if flat.size == 1 else (flat, 1)
    return _i32_scalar(int(offset)), 0


def fits_prep_qkv(qkvg: mx.array, head_dim: int, rope: Any, use_rope: bool) -> bool:
    if (
        qkvg.dtype not in (mx.bfloat16, mx.float16)
        or head_dim % 32 != 0
        or head_dim > _MAX_HEAD_DIM
        or mx.default_device() != mx.gpu
    ):
        return False
    if not use_rope:
        return True
    return (
        type(rope) is nn.RoPE
        and not rope.traditional
        and rope.dims == head_dim
        and rope._freqs is None
    )


def prep_qkv(
    qkvg: mx.array,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
    use_rope: bool,
    rope: nn.RoPE,
    offset: Any,
) -> tuple[mx.array, mx.array, mx.array]:
    """Split stacked QKVG, apply scaleless QK-norm, Q scale, and optional RoPE."""
    batch, length, _ = qkvg.shape
    offsets, off_stride = (
        offset if isinstance(offset, tuple) else offsets_pair(offset)
    )
    base_log2 = (
        _f32_scalar(math.log2(float(rope.base))) if use_rope else _f32_scalar(1.0)
    )
    rope_scale = _f32_scalar(float(rope.scale)) if use_rope else _f32_scalar(1.0)
    q_out, k_out, v_out = _prep_qkv_kernel()(
        inputs=[
            qkvg,
            offsets,
            base_log2,
            rope_scale,
            _f32_scalar(float(eps)),
            _f32_scalar(float(q_scale)),
        ],
        template=[
            ("T", qkvg.dtype),
            ("D", head_dim),
            ("L", length),
            ("NQ", n_heads),
            ("NKV", n_kv_heads),
            ("USE_ROPE", use_rope),
            ("OFF_STRIDE", off_stride),
        ],
        grid=(head_dim, batch * length, n_heads + 2 * n_kv_heads),
        threadgroup=(head_dim, 1, 1),
        output_shapes=[
            (batch, n_heads, length, head_dim),
            (batch, n_kv_heads, length, head_dim),
            (batch, n_kv_heads, length, head_dim),
        ],
        output_dtypes=[qkvg.dtype, qkvg.dtype, qkvg.dtype],
    )
    return q_out, k_out, v_out
