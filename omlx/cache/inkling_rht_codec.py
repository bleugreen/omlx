# SPDX-License-Identifier: Apache-2.0
"""Fused Metal RHT Lloyd-Max and Cross-Loop Delta KV codecs for Inkling 2 segments."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

import mlx.core as mx
import numpy as np

CODEC_RHT_LM_K3V2 = "rht_lm_k3v2"
CODEC_CHAINLOOP_K322_V2 = "chainloop_k322_v2"
CODEC_MIDLOOP_K322_V2 = "midloop_k322_v2"
RHT_CODECS = frozenset({CODEC_RHT_LM_K3V2, CODEC_CHAINLOOP_K322_V2, CODEC_MIDLOOP_K322_V2})
LOOP_CHAIN_CODECS = frozenset({CODEC_CHAINLOOP_K322_V2, CODEC_MIDLOOP_K322_V2})

# Optimal N(0, 1) Lloyd-Max centroids (Max 1960) and zero-bit debiasing scales:
#   D_2 = 0.11748 -> 1/(1 - D_2) = 1.13312 (K dot-product unbiased),
#                    1/sqrt(1 - D_2) = 1.06448 (unit-RMS V unbiased)
#   D_3 = 0.03454 -> 1/(1 - D_3) = 1.03578 (K dot-product unbiased)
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
_DEBIAS_K3 = 1.0 / (1.0 - 0.03454)
_DEBIAS_K2 = 1.0 / (1.0 - 0.11748)
_DEBIAS_V2_RMS = 1.0 / math.sqrt(1.0 - 0.11748)
# Invariant: build all module-level LUTs as leaf host arrays (never lazy MLX ops)
# so ThreadPoolExecutor workers evaluating them never touch a main-thread stream.
_LM_2_F32 = mx.array(_LM_2_VALS, dtype=mx.float32)
_LM_3_F32 = mx.array(_LM_3_VALS, dtype=mx.float32)
_LM_MAP = {2: _LM_2_F32, 3: _LM_3_F32}
_LM_3_K_DEBIAS = mx.array([x * _DEBIAS_K3 for x in _LM_3_VALS], dtype=mx.float32)
_LM_2_K_DEBIAS = mx.array([x * _DEBIAS_K2 for x in _LM_2_VALS], dtype=mx.float32)
_LM_2_V_RMS = mx.array([x * _DEBIAS_V2_RMS for x in _LM_2_VALS], dtype=mx.float32)

_SHIFTS_2 = mx.array([0, 2, 4, 6], dtype=mx.uint8)
_SHIFTS_3 = mx.array([0, 3, 6, 9, 12, 15, 18, 21], dtype=mx.uint32)

_FWHT128_HEADER = r"""
inline void fwht128_simd(thread float (&z)[4], uint lane) {
    float a = z[0] + z[1], b = z[0] - z[1];
    float c = z[2] + z[3], d = z[2] - z[3];
    z[0] = a + c; z[1] = b + d; z[2] = a - c; z[3] = b - d;
    #pragma unroll
    for (uint dl = 1u; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float t = simd_shuffle_xor(z[j], dl);
            z[j] = up ? (t - z[j]) : (z[j] + t);
        }
    }
}
"""

_UNPACK_SINK_SOURCE = r"""
    const uint t_body = dims[0];
    const uint s_sink = dims[1];
    const uint n_heads = dims[2];
    const uint t_tot = s_sink + t_body;
    const uint row = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (row >= n_heads * t_tot) return;

    const uint h = row / t_tot;
    const uint t = row - h * t_tot;
    device T* op = out + size_t(row) * 128u + lane * 4u;

    if (t < s_sink) {
        const size_t sb = (size_t(h) * s_sink + t) * 128u + lane * 4u;
        op[0] = sink[sb];
        op[1] = sink[sb + 1u];
        op[2] = sink[sb + 2u];
        op[3] = sink[sb + 3u];
        return;
    }

    const uint brow = h * t_body + (t - s_sink);
    float z[4];
    if (BITS == 2) {
        const uint b = uint(packed[size_t(brow) * 32u + lane]);
        z[0] = lut[b & 3u];
        z[1] = lut[(b >> 2) & 3u];
        z[2] = lut[(b >> 4) & 3u];
        z[3] = lut[(b >> 6) & 3u];
    } else {
        const size_t bo = size_t(brow) * 48u + (lane >> 1) * 3u + (lane & 1u);
        const uint raw = uint(packed[bo]) | (uint(packed[bo + 1u]) << 8);
        const uint w = (lane & 1u) ? (raw >> 4) : raw;
        z[0] = lut[w & 7u];
        z[1] = lut[(w >> 3) & 7u];
        z[2] = lut[(w >> 6) & 7u];
        z[3] = lut[(w >> 9) & 7u];
    }

    fwht128_simd(z, lane);

    const float sc = HAS_NORM ? (0.08838834764831845f * float(norms[brow])) : 0.08838834764831845f;
    const uint sm = (sign_mask[lane >> 3] >> ((lane & 7u) * 4u)) & 15u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = z[j] * sc;
        z[j] = ((sm >> j) & 1u) ? -v : v;
    }

    if (HAS_PREV) {
        const float a = float(alphas[brow]);
        const size_t pbase = size_t(row) * 128u + lane * 4u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            z[j] = metal::fma(a, float(prev[pbase + j]), z[j]);
        }
    }

    op[0] = T(z[0]);
    op[1] = T(z[1]);
    op[2] = T(z[2]);
    op[3] = T(z[3]);
"""

_DIRECT8_UNPACK_SINK_SOURCE = r"""
    const uint t_body = dims[0];
    const uint s_sink = dims[1];
    const uint n_heads = dims[2];
    const uint n_segs = dims[3];
    const uint t_tot = s_sink + t_body;
    const uint row = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (row >= n_heads * t_tot) return;

    const uint h = row / t_tot;
    const uint t = row - h * t_tot;
    device T* op = out + size_t(row) * 128u + lane * 4u;

    if (t < s_sink) {
        const size_t sb = (size_t(h) * s_sink + t) * 128u + lane * 4u;
        op[0] = sink[sb];
        op[1] = sink[sb + 1u];
        op[2] = sink[sb + 2u];
        op[3] = sink[sb + 3u];
        return;
    }

    const uint bt = t - s_sink;
    uint seg = 0u;
    uint local_t = bt;
    uint seg_len = dims[4];
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (s < n_segs) {
            const uint off = dims[12u + s];
            const uint sl = dims[4u + s];
            if (bt >= off && bt < off + sl) {
                seg = s;
                local_t = bt - off;
                seg_len = sl;
            }
        }
    }

    const device uint8_t* kp =
        (seg == 0u) ? p0 : (seg == 1u ? p1 : (seg == 2u ? p2 : (seg == 3u ? p3 :
        (seg == 4u ? p4 : (seg == 5u ? p5 : (seg == 6u ? p6 : p7))))));

    const size_t srow = size_t(h) * seg_len + local_t;
    float z[4];
    if (BITS == 2) {
        const uint b = uint(kp[srow * 32u + lane]);
        z[0] = lut[b & 3u];
        z[1] = lut[(b >> 2) & 3u];
        z[2] = lut[(b >> 4) & 3u];
        z[3] = lut[(b >> 6) & 3u];
    } else {
        const size_t bo = srow * 48u + (lane >> 1) * 3u + (lane & 1u);
        const uint raw = uint(kp[bo]) | (uint(kp[bo + 1u]) << 8);
        const uint w = (lane & 1u) ? (raw >> 4) : raw;
        z[0] = lut[w & 7u];
        z[1] = lut[(w >> 3) & 7u];
        z[2] = lut[(w >> 6) & 7u];
        z[3] = lut[(w >> 9) & 7u];
    }

    fwht128_simd(z, lane);

    float sc = 0.08838834764831845f;
    if (HAS_NORM) {
        const float nv =
            (seg == 0u) ? float(n0[srow]) : (seg == 1u ? float(n1[srow]) : (seg == 2u ? float(n2[srow]) : (seg == 3u ? float(n3[srow]) :
            (seg == 4u ? float(n4[srow]) : (seg == 5u ? float(n5[srow]) : (seg == 6u ? float(n6[srow]) : float(n7[srow])))))));
        sc *= nv;
    }
    const uint sm = (sign_mask[lane >> 3] >> ((lane & 7u) * 4u)) & 15u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = z[j] * sc;
        z[j] = ((sm >> j) & 1u) ? -v : v;
    }

    if (HAS_PREV) {
        const float a =
            (seg == 0u) ? float(a0[srow]) : (seg == 1u ? float(a1[srow]) : (seg == 2u ? float(a2[srow]) : (seg == 3u ? float(a3[srow]) :
            (seg == 4u ? float(a4[srow]) : (seg == 5u ? float(a5[srow]) : (seg == 6u ? float(a6[srow]) : float(a7[srow])))))));
        const size_t pbase = size_t(row) * 128u + lane * 4u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            z[j] = metal::fma(a, float(prev[pbase + j]), z[j]);
        }
    }

    op[0] = T(z[0]);
    op[1] = T(z[1]);
    op[2] = T(z[2]);
    op[3] = T(z[3]);
"""

_PACK_SOURCE = r"""
    const uint nrows = dims[0];
    const uint row = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (row >= nrows) return;

    const size_t base = size_t(row) * 128u + lane * 4u;
    float z[4];
    z[0] = float(x[base]);
    z[1] = float(x[base + 1u]);
    z[2] = float(x[base + 2u]);
    z[3] = float(x[base + 3u]);

    if (HAS_PREV) {
        float p[4];
        p[0] = float(prev[base]);
        p[1] = float(prev[base + 1u]);
        p[2] = float(prev[base + 2u]);
        p[3] = float(prev[base + 3u]);
        float dot_xp = z[0] * p[0] + z[1] * p[1] + z[2] * p[2] + z[3] * p[3];
        float dot_pp = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3];
        dot_xp = simd_sum(dot_xp);
        dot_pp = simd_sum(dot_pp);
        const half a_h = half(dot_xp / (dot_pp + 1e-8f));
        const float a = float(a_h);
        if (lane == 0u) alphas[row] = a_h;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            z[j] = float(T(z[j] - a * p[j]));
        }
    }

    if (!UNIT_RMS) {
        float sq = z[0] * z[0] + z[1] * z[1] + z[2] * z[2] + z[3] * z[3];
        sq = simd_sum(sq);
        const half nh = half(metal::sqrt(sq * (1.0f / 128.0f) + 1e-8f));
        const float inv = 1.0f / float(nh);
        if (lane == 0u) norms[row] = nh;
        #pragma unroll
        for (int j = 0; j < 4; ++j) z[j] *= inv;
    }

    const uint sm = (sign_mask[lane >> 3] >> ((lane & 7u) * 4u)) & 15u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if ((sm >> j) & 1u) z[j] = -z[j];
    }

    fwht128_simd(z, lane);
    #pragma unroll
    for (int j = 0; j < 4; ++j) z[j] *= 0.08838834764831845f;

    uint q[4];
    if (BITS == 2) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = z[j];
            q[j] = uint(v > -0.981599f) + uint(v > 0.0f) + uint(v > 0.981599f);
        }
        packed[size_t(row) * 32u + lane] = uint8_t(q[0] | (q[1] << 2) | (q[2] << 4) | (q[3] << 6));
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = z[j];
            q[j] = uint(v > -1.7479275f) + uint(v > -1.049957f) + uint(v > -0.5005495f)
                 + uint(v > 0.0f) + uint(v > 0.5005495f) + uint(v > 1.049957f) + uint(v > 1.7479275f);
        }
        const uint w = q[0] | (q[1] << 3) | (q[2] << 6) | (q[3] << 9);
        const uint mate = simd_shuffle_xor(w, 1u);
        if ((lane & 1u) == 0u) {
            const uint comb = w | (mate << 12);
            const size_t bo = size_t(row) * 48u + (lane >> 1) * 3u;
            packed[bo] = uint8_t(comb & 0xFFu);
            packed[bo + 1u] = uint8_t((comb >> 8) & 0xFFu);
            packed[bo + 2u] = uint8_t((comb >> 16) & 0xFFu);
        }
    }
"""

_KERNEL: Any = None
_DIRECT8_KERNEL: Any = None
_PACK_KERNEL: Any = None
_DUMMY_F16: mx.array | None = None
_DUMMY_BF16: mx.array | None = None


@lru_cache(maxsize=8)
def _sign_vectors(dim: int) -> tuple[mx.array, mx.array]:
    # Invariant: fixed deterministic Rademacher sign vector per head_dim so
    # pack and unpack match across runs and disk reloads with zero stored state.
    rng = np.random.default_rng(12345)
    sign_np = rng.choice([-1.0, 1.0], size=(dim,)).astype(np.float32)
    sign_f32 = mx.array(sign_np)
    words = np.zeros(max(1, (dim + 31) // 32), dtype=np.uint32)
    for i in range(dim):
        if sign_np[i] < 0:
            words[i >> 5] |= np.uint32(1 << (i & 31))
    return sign_f32, mx.array(words, dtype=mx.uint32)


def _get_kernel():
    global _KERNEL, _DIRECT8_KERNEL, _PACK_KERNEL, _DUMMY_F16, _DUMMY_BF16
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="omlx_inkling_rht_lm_unpack_sink",
            input_names=["sink", "packed", "lut", "sign_mask", "norms", "prev", "alphas", "dims"],
            output_names=["out"],
            header=_FWHT128_HEADER,
            source=_UNPACK_SINK_SOURCE,
        )
        _DIRECT8_KERNEL = mx.fast.metal_kernel(
            name="omlx_inkling_rht_unpack_direct8",
            input_names=[
                "sink", "lut", "sign_mask", "prev", "dims",
                "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7",
                "n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7",
                "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
            ],
            output_names=["out"],
            header=_FWHT128_HEADER,
            source=_DIRECT8_UNPACK_SINK_SOURCE,
        )
        _PACK_KERNEL = mx.fast.metal_kernel(
            name="omlx_inkling_rht_pack128",
            input_names=["x", "prev", "sign_mask", "dims"],
            output_names=["packed", "norms", "alphas"],
            header=_FWHT128_HEADER,
            source=_PACK_SOURCE,
        )
        _DUMMY_F16 = mx.array([0.0], dtype=mx.float16)
        _DUMMY_BF16 = mx.array([0.0], dtype=mx.bfloat16)
    return _KERNEL, _DUMMY_F16, _DUMMY_BF16


_METAL_RHT_DTYPES = (mx.bfloat16, mx.float16)


def _get_pack_kernel():
    if _PACK_KERNEL is None:
        _get_kernel()
    return _PACK_KERNEL, _DUMMY_F16, _DUMMY_BF16


def _get_direct8_kernel():
    if _DIRECT8_KERNEL is None:
        _get_kernel()
    return _DIRECT8_KERNEL, _DUMMY_F16, _DUMMY_BF16


def _codec_luts(codec: str) -> tuple[mx.array, mx.array, mx.array]:
    """Return ``(k3_lut, k2_lut, v2_lut)`` for unpacking under ``codec``."""
    if codec == CODEC_RHT_LM_K3V2:
        return _LM_3_K_DEBIAS, _LM_2_F32, _LM_2_V_RMS
    if codec == CODEC_MIDLOOP_K322_V2:
        return _LM_3_K_DEBIAS, _LM_2_K_DEBIAS, _LM_2_V_RMS
    return _LM_3_F32, _LM_2_F32, _LM_2_F32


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
    raise ValueError(f"Unsupported RHT Lloyd-Max bit width: {bits}")


def _unpack_indices_mlx(packed: mx.array, bits: int, dim: int) -> mx.array:
    b, h, t, _ = packed.shape
    if bits == 2:
        idx = (packed[..., None] >> _SHIFTS_2) & 3
        return idx.reshape(b, h, t, dim).astype(mx.int32)
    if bits == 3:
        p = packed.reshape(b, h, t, dim // 8, 3).astype(mx.uint32)
        w = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
        idx = (w[..., None] >> _SHIFTS_3) & 7
        return idx.reshape(b, h, t, dim).astype(mx.int32)
    raise ValueError(f"Unsupported RHT Lloyd-Max bit width: {bits}")


def _is_metal_gpu() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _pack_rht_tensor(
    x: mx.array,
    bits: int,
    *,
    unit_rms: bool,
    prev: mx.array | None = None,
) -> tuple[mx.array, ...]:
    dim = int(x.shape[-1])
    if dim < 8 or (dim & (dim - 1)) != 0:
        raise ValueError(f"RHT codec requires power-of-two head_dim >= 8, got {dim}")
    sign_f32, sign_mask = _sign_vectors(dim)
    if (
        dim == 128
        and x.dtype in _METAL_RHT_DTYPES
        and _is_metal_gpu()
        and (prev is None or prev.dtype == x.dtype)
    ):
        kern, dummy_f16, dummy_bf16 = _get_pack_kernel()
        dummy_t = dummy_f16 if x.dtype == mx.float16 else dummy_bf16
        b, h, t, _ = x.shape
        nrows = b * h * t
        pcols = 32 if bits == 2 else 48
        has_prev = 1 if prev is not None else 0
        grid_tgs = (nrows + 3) // 4
        packed, norms, alphas = kern(
            inputs=[
                mx.contiguous(x).reshape(-1),
                mx.contiguous(prev).reshape(-1) if has_prev else dummy_t,
                sign_mask,
                mx.array([nrows], dtype=mx.uint32),
            ],
            template=[
                ("T", x.dtype),
                ("BITS", bits),
                ("UNIT_RMS", 1 if unit_rms else 0),
                ("HAS_PREV", has_prev),
            ],
            grid=(grid_tgs * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (b, h, t, pcols),
                (1,) if unit_rms else (b, h, t, 1),
                (b, h, t, 1) if has_prev else (1,),
            ],
            output_dtypes=[mx.uint8, mx.float16, mx.float16],
        )
        if unit_rms:
            return (packed,)
        return (packed, norms, alphas) if has_prev else (packed, norms)

    xf = x.astype(mx.float32)
    alpha = None
    if prev is not None:
        kp = prev.astype(mx.float32)
        alpha = (
            mx.sum(xf * kp, axis=-1, keepdims=True)
            / (mx.sum(kp * kp, axis=-1, keepdims=True) + 1e-8)
        ).astype(mx.float16)
        xf = (xf - alpha.astype(mx.float32) * kp).astype(x.dtype).astype(mx.float32)
    if unit_rms:
        norm = None
        u = xf
    else:
        norm = mx.sqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-8).astype(mx.float16)
        u = xf / norm.astype(mx.float32)
    rot = mx.hadamard_transform(u * sign_f32)
    lut = _LM_MAP[bits]
    th = 0.5 * (lut[:-1] + lut[1:])
    idx = mx.sum(rot[..., None] > th, axis=-1).astype(mx.uint8)
    packed = _pack_indices_bytes(idx, bits)
    if norm is None:
        return (packed,)
    return (packed, norm, alpha) if alpha is not None else (packed, norm)


def _unpack_rht_tensor(
    packed: mx.array,
    bits: int,
    *,
    sink: mx.array | None = None,
    norms: mx.array | None = None,
    prev: mx.array | None = None,
    alphas: mx.array | None = None,
    lut: mx.array | None = None,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    b, h, t_body, packed_cols = packed.shape
    dim = packed_cols * 4 if bits == 2 else (packed_cols // 3) * 8
    lut_arr = _LM_MAP[bits] if lut is None else lut
    sign_f32, sign_mask = _sign_vectors(dim)
    s_sink = 0 if sink is None else int(sink.shape[2])

    if (
        dim == 128
        and out_dtype in _METAL_RHT_DTYPES
        and _is_metal_gpu()
        and (sink is None or sink.dtype == out_dtype)
        and (prev is None or prev.dtype == out_dtype)
    ):
        kernel, dummy_f16, dummy_bf16 = _get_kernel()
        dummy_t = dummy_f16 if out_dtype == mx.float16 else dummy_bf16
        t_tot = s_sink + t_body
        nrows = b * h * t_tot
        has_norm = 1 if norms is not None else 0
        has_prev = 1 if prev is not None else 0
        grid_tgs = (nrows + 3) // 4
        (out,) = kernel(
            inputs=[
                sink.reshape(-1) if s_sink > 0 else dummy_t,
                packed.reshape(-1),
                lut_arr,
                sign_mask,
                norms.reshape(-1) if has_norm else dummy_f16,
                prev.reshape(-1) if has_prev else dummy_t,
                alphas.reshape(-1) if has_prev else dummy_f16,
                mx.array([t_body, s_sink, h], dtype=mx.uint32),
            ],
            template=[
                ("T", out_dtype),
                ("BITS", bits),
                ("HAS_NORM", has_norm),
                ("HAS_PREV", has_prev),
            ],
            grid=(grid_tgs * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b, h, t_tot, 128)],
            output_dtypes=[out_dtype],
        )
        return out

    idx = _unpack_indices_mlx(packed, bits, dim)
    rec = mx.hadamard_transform(lut_arr[idx]) * sign_f32
    if norms is not None:
        rec = rec * norms.astype(mx.float32)
    if prev is not None and alphas is not None:
        prev_body = prev[:, :, s_sink:, :].astype(mx.float32) if s_sink > 0 else prev.astype(mx.float32)
        rec = alphas.astype(mx.float32) * prev_body + rec
    body = rec.astype(out_dtype)
    if sink is None or s_sink == 0:
        return body
    return mx.concatenate([sink.astype(out_dtype), body], axis=2)


def _unpack_rht_direct_parts(
    p_parts: list[mx.array],
    bits: int,
    *,
    sink: mx.array,
    lut: mx.array,
    n_parts: list[mx.array] | None = None,
    prev: mx.array | None = None,
    a_parts: list[mx.array] | None = None,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Direct-to-destination multi-segment unpack (skips packed mx.concatenate)."""
    n_segs = len(p_parts)
    b, h, _, packed_cols = p_parts[0].shape
    dim = packed_cols * 4 if bits == 2 else (packed_cols // 3) * 8
    s_sink = int(sink.shape[2])

    if (
        b == 1
        and 2 <= n_segs <= 8
        and dim == 128
        and out_dtype in _METAL_RHT_DTYPES
        and sink.dtype == out_dtype
        and (prev is None or prev.dtype == out_dtype)
        and _is_metal_gpu()
    ):
        kern, dummy_f16, dummy_bf16 = _get_direct8_kernel()
        dummy_t = dummy_f16 if out_dtype == mx.float16 else dummy_bf16
        _, sign_mask = _sign_vectors(dim)
        slens = [int(p.shape[2]) for p in p_parts]
        offs = []
        acc = 0
        for sl in slens:
            offs.append(acc)
            acc += sl
        dims_list = (
            [acc, s_sink, h, n_segs]
            + slens
            + [0] * (8 - n_segs)
            + offs
            + [0] * (8 - n_segs)
        )
        p_flat = [p.reshape(-1) for p in p_parts]
        ps = p_flat + [p_flat[0]] * (8 - n_segs)
        if n_parts is not None:
            n_flat = [n.reshape(-1) for n in n_parts]
            ns = n_flat + [n_flat[0]] * (8 - n_segs)
        else:
            ns = [dummy_f16] * 8
        if prev is not None and a_parts is not None:
            a_flat = [a.reshape(-1) for a in a_parts]
            als = a_flat + [a_flat[0]] * (8 - n_segs)
        else:
            als = [dummy_f16] * 8
        nrows = h * (s_sink + acc)
        grid_tgs = (nrows + 3) // 4
        (out,) = kern(
            inputs=[
                sink.reshape(-1),
                lut,
                sign_mask,
                prev.reshape(-1) if prev is not None else dummy_t,
                mx.array(dims_list, dtype=mx.uint32),
                *ps,
                *ns,
                *als,
            ],
            template=[
                ("T", out_dtype),
                ("BITS", bits),
                ("HAS_NORM", 1 if n_parts is not None else 0),
                ("HAS_PREV", 1 if prev is not None else 0),
            ],
            grid=(grid_tgs * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, h, s_sink + acc, 128)],
            output_dtypes=[out_dtype],
        )
        return out

    packed = mx.concatenate(p_parts, axis=2) if n_segs > 1 else p_parts[0]
    norms = (
        (mx.concatenate(n_parts, axis=2) if n_segs > 1 else n_parts[0])
        if n_parts is not None
        else None
    )
    alphas = (
        (mx.concatenate(a_parts, axis=2) if n_segs > 1 else a_parts[0])
        if (prev is not None and a_parts is not None)
        else None
    )
    return _unpack_rht_tensor(
        packed,
        bits,
        sink=sink,
        norms=norms,
        prev=prev,
        alphas=alphas,
        lut=lut,
        out_dtype=out_dtype,
    )


def loop_chain_parents(
    inner: Any,
    global_indices: list[int],
    *,
    codec: str = CODEC_CHAINLOOP_K322_V2,
) -> dict[int, int]:
    """Map chained global visits to their anchor visit for looped Inkling 2 models.

    - ``chainloop_k322_v2``: causal chain ``pass 0 -> pass 1 -> pass 2``.
    - ``midloop_k322_v2``: non-causal middle-pass star ``pass 1 -> {pass 0, pass 2}``
      (depth-2 parallel unpack, zero compounding across passes).
    """
    if codec == CODEC_RHT_LM_K3V2:
        return {}
    body = getattr(inner, "model", None)
    visit_order_fn = getattr(body, "_visit_order", None)
    cache_layout_fn = getattr(body, "cache_layout", None)
    if not callable(visit_order_fn) or not callable(cache_layout_fn):
        return {}
    order = visit_order_fn()
    layout = cache_layout_fn()
    if len(order) != len(layout):
        return {}
    by_layer: dict[int, list[tuple[int, int]]] = {}
    global_set = set(global_indices)
    for (layer_idx, loop_pass), (kv_idx, _) in zip(order, layout):
        if kv_idx is not None and kv_idx in global_set:
            by_layer.setdefault(int(layer_idx), []).append((int(loop_pass), int(kv_idx)))
    parents: dict[int, int] = {}
    for entries in by_layer.values():
        if len(entries) < 2:
            continue
        entries.sort(key=lambda pair: pair[0])
        if codec == CODEC_MIDLOOP_K322_V2:
            anchor_kv = entries[len(entries) // 2][1]
            for _, cur_kv in entries:
                if cur_kv != anchor_kv:
                    parents[cur_kv] = anchor_kv
        else:
            for (_, prev_kv), (_, cur_kv) in zip(entries, entries[1:]):
                parents[cur_kv] = prev_kv
    return parents


def _topological_visits(global_indices: list[int], chain_parents: dict[int, int]) -> list[int]:
    ordered: list[int] = []
    seen: set[int] = set()

    def _visit(kv_idx: int) -> None:
        if kv_idx in seen:
            return
        parent = chain_parents.get(kv_idx)
        if parent is not None and parent in global_indices:
            _visit(parent)
        seen.add(kv_idx)
        ordered.append(kv_idx)

    for kv_idx in global_indices:
        _visit(kv_idx)
    return ordered


def pack_global_kv_rht(
    raw_kv: dict[int, tuple[mx.array, mx.array]],
    global_indices: list[int],
    codec: str,
    chain_parents: dict[int, int],
) -> dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]]:
    """Pack all global visits of one segment under an RHT / LoopDelta codec."""
    out: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = {}
    if codec == CODEC_RHT_LM_K3V2:
        for kv_idx in global_indices:
            k, v = raw_kv[kv_idx]
            qk = _pack_rht_tensor(k, 3, unit_rms=False)
            qv = _pack_rht_tensor(v, 2, unit_rms=True)
            out[kv_idx] = (qk, qv)
        return out
    if codec not in LOOP_CHAIN_CODECS:
        raise ValueError(f"Unsupported RHT codec: {codec!r}")

    k3_lut, k2_lut, _ = _codec_luts(codec)
    # Invariant: chain residuals off the reconstructed anchor Key (using the exact
    # unpack LUT for this codec) so anchor quantization error is absorbed cleanly.
    reconstructed: dict[int, mx.array] = {}
    for kv_idx in _topological_visits(global_indices, chain_parents):
        k, v = raw_kv[kv_idx]
        qv = _pack_rht_tensor(v, 2, unit_rms=True)
        parent = chain_parents.get(kv_idx)
        if parent is None or parent not in reconstructed:
            qk = _pack_rht_tensor(k, 3, unit_rms=False)
            out[kv_idx] = (qk, qv)
            reconstructed[kv_idx] = _unpack_rht_tensor(
                qk[0], 3, norms=qk[1], lut=k3_lut, out_dtype=k.dtype
            )
        else:
            res_packed, res_norm, alpha = _pack_rht_tensor(
                k, 2, unit_rms=False, prev=reconstructed[parent]
            )
            out[kv_idx] = ((res_packed, res_norm, alpha), qv)
            reconstructed[kv_idx] = _unpack_rht_tensor(
                res_packed,
                2,
                norms=res_norm,
                prev=reconstructed[parent],
                alphas=alpha,
                lut=k2_lut,
                out_dtype=k.dtype,
            )
    return out


def mount_rht_segments(
    sink_cache: list,
    sink_len: int,
    global_indices: list[int],
    segments: list[Any],
    trim: int,
    codec: str,
    chain_parents: dict[int, int],
) -> tuple[dict[int, tuple[mx.array, mx.array]], list[mx.array]]:
    """Direct-to-destination fused Metal unpack+sink across segments (no packed concat for 2..8 segs)."""
    mounted: dict[int, tuple[mx.array, mx.array]] = {}
    to_eval: list[mx.array] = []
    is_loop_codec = codec in LOOP_CHAIN_CODECS
    ordered = (
        _topological_visits(global_indices, chain_parents)
        if is_loop_codec
        else list(global_indices)
    )
    k3_lut, k2_lut, v2_lut = _codec_luts(codec)
    last_idx = len(segments) - 1

    def _slice_last(arr: mx.array, seg_idx: int) -> mx.array:
        if seg_idx == last_idx and trim > 0:
            return arr[:, :, :-trim, :]
        return arr

    for kv_idx in ordered:
        sink_k = sink_cache[kv_idx].keys[..., :sink_len, :]
        sink_v = sink_cache[kv_idx].values[..., :sink_len, :]
        out_dtype = sink_k.dtype

        vp_parts = [
            _slice_last(seg.global_kv[kv_idx][1][0], i)
            for i, seg in enumerate(segments)
        ]
        vp_parts = [p for p in vp_parts if int(p.shape[2]) > 0]
        if not vp_parts:
            mounted[kv_idx] = (sink_k, sink_v)
            to_eval.extend((sink_k, sink_v))
            continue

        v_full = _unpack_rht_direct_parts(
            vp_parts, 2, sink=sink_v, lut=v2_lut, out_dtype=out_dtype
        )

        kp_parts = [
            _slice_last(seg.global_kv[kv_idx][0][0], i)
            for i, seg in enumerate(segments)
        ]
        kn_parts = [
            _slice_last(seg.global_kv[kv_idx][0][1], i)
            for i, seg in enumerate(segments)
        ]
        kp_parts = [p for p in kp_parts if int(p.shape[2]) > 0]
        kn_parts = [p for p in kn_parts if int(p.shape[2]) > 0]

        parent = chain_parents.get(kv_idx) if is_loop_codec else None
        is_chained = (
            parent is not None
            and parent in mounted
            and all(len(seg.global_kv[kv_idx][0]) == 3 for seg in segments)
        )
        if is_chained:
            al_parts = [
                _slice_last(seg.global_kv[kv_idx][0][2], i)
                for i, seg in enumerate(segments)
            ]
            al_parts = [p for p in al_parts if int(p.shape[2]) > 0]
            k_full = _unpack_rht_direct_parts(
                kp_parts,
                2,
                sink=sink_k,
                lut=k2_lut,
                n_parts=kn_parts,
                prev=mounted[parent][0],
                a_parts=al_parts,
                out_dtype=out_dtype,
            )
        else:
            k_full = _unpack_rht_direct_parts(
                kp_parts,
                3,
                sink=sink_k,
                lut=k3_lut,
                n_parts=kn_parts,
                out_dtype=out_dtype,
            )
        mounted[kv_idx] = (k_full, v_full)
        to_eval.extend((k_full, v_full))
    return mounted, to_eval


def unpack_segment_rht(
    seg: Any,
    global_indices: list[int],
    chain_parents: dict[int, int],
    *,
    trim: int = 0,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> dict[int, tuple[mx.array, mx.array]]:
    """Unpack one segment's global KVs (used for mixed-codec or separators=True mounts)."""
    out: dict[int, tuple[mx.array, mx.array]] = {}
    is_loop_codec = seg.codec in LOOP_CHAIN_CODECS
    ordered = (
        _topological_visits(global_indices, chain_parents)
        if is_loop_codec
        else list(global_indices)
    )
    k3_lut, k2_lut, v2_lut = _codec_luts(seg.codec)
    for kv_idx in ordered:
        qk, qv = seg.global_kv[kv_idx]
        vp = qv[0][:, :, :-trim, :] if trim > 0 else qv[0]
        kp = qk[0][:, :, :-trim, :] if trim > 0 else qk[0]
        kn = qk[1][:, :, :-trim, :] if trim > 0 else qk[1]
        v_part = _unpack_rht_tensor(vp, 2, lut=v2_lut, out_dtype=out_dtype)
        parent = chain_parents.get(kv_idx) if is_loop_codec else None
        if parent is not None and parent in out and len(qk) == 3:
            al = qk[2][:, :, :-trim, :] if trim > 0 else qk[2]
            k_part = _unpack_rht_tensor(
                kp,
                2,
                norms=kn,
                prev=out[parent][0],
                alphas=al,
                lut=k2_lut,
                out_dtype=out_dtype,
            )
        else:
            k_part = _unpack_rht_tensor(
                kp, 3, norms=kn, lut=k3_lut, out_dtype=out_dtype
            )
        out[kv_idx] = (k_part, v_part)
    return out
