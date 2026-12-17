# SPDX-License-Identifier: Apache-2.0
"""Fused Metal RHT Lloyd-Max and Cross-Loop Delta KV codecs for Inkling 2 segments."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

CODEC_RHT_LM_K3V2 = "rht_lm_k3v2"
CODEC_CHAINLOOP_K322_V2 = "chainloop_k322_v2"
RHT_CODECS = frozenset({CODEC_RHT_LM_K3V2, CODEC_CHAINLOOP_K322_V2})

# Optimal N(0, 1) Lloyd-Max centroids (Max 1960)
_LM_2_F32 = mx.array([-1.510418, -0.452780, 0.452780, 1.510418], dtype=mx.float32)
_LM_3_F32 = mx.array(
    [
        -2.151946,
        -1.343909,
        -0.756005,
        -0.245094,
        0.245094,
        0.756005,
        1.343909,
        2.151946,
    ],
    dtype=mx.float32,
)
_LM_MAP = {2: _LM_2_F32, 3: _LM_3_F32}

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
    device bfloat* op = out + size_t(row) * 128u + lane * 4u;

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

    op[0] = bfloat(z[0]);
    op[1] = bfloat(z[1]);
    op[2] = bfloat(z[2]);
    op[3] = bfloat(z[3]);
"""

_KERNEL: Any = None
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
    global _KERNEL, _DUMMY_F16, _DUMMY_BF16
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="omlx_inkling_rht_lm_unpack_sink",
            input_names=["sink", "packed", "lut", "sign_mask", "norms", "prev", "alphas", "dims"],
            output_names=["out"],
            header=_FWHT128_HEADER,
            source=_UNPACK_SINK_SOURCE,
        )
        _DUMMY_F16 = mx.zeros((1,), dtype=mx.float16)
        _DUMMY_BF16 = mx.zeros((1,), dtype=mx.bfloat16)
    return _KERNEL, _DUMMY_F16, _DUMMY_BF16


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


def _pack_rht_tensor(x: mx.array, bits: int, *, unit_rms: bool) -> tuple[mx.array, ...]:
    dim = int(x.shape[-1])
    if dim < 8 or (dim & (dim - 1)) != 0:
        raise ValueError(f"RHT codec requires power-of-two head_dim >= 8, got {dim}")
    sign_f32, _ = _sign_vectors(dim)
    xf = x.astype(mx.float32)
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
    return (packed,) if norm is None else (packed, norm)


def _unpack_rht_tensor(
    packed: mx.array,
    bits: int,
    *,
    sink: mx.array | None = None,
    norms: mx.array | None = None,
    prev: mx.array | None = None,
    alphas: mx.array | None = None,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    b, h, t_body, packed_cols = packed.shape
    dim = packed_cols * 4 if bits == 2 else (packed_cols // 3) * 8
    lut = _LM_MAP[bits]
    sign_f32, sign_mask = _sign_vectors(dim)
    s_sink = 0 if sink is None else int(sink.shape[2])

    if (
        dim == 128
        and out_dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
        and (sink is None or sink.dtype == mx.bfloat16)
    ):
        kernel, dummy_f16, dummy_bf16 = _get_kernel()
        t_tot = s_sink + t_body
        nrows = b * h * t_tot
        has_norm = 1 if norms is not None else 0
        has_prev = 1 if prev is not None else 0
        grid_tgs = (nrows + 3) // 4
        (out,) = kernel(
            inputs=[
                sink.reshape(-1) if s_sink > 0 else dummy_bf16,
                packed.reshape(-1),
                lut,
                sign_mask,
                norms.reshape(-1) if has_norm else dummy_f16,
                prev.reshape(-1) if has_prev else dummy_bf16,
                alphas.reshape(-1) if has_prev else dummy_f16,
                mx.array([t_body, s_sink, h], dtype=mx.uint32),
            ],
            template=[("BITS", bits), ("HAS_NORM", has_norm), ("HAS_PREV", has_prev)],
            grid=(grid_tgs * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b, h, t_tot, 128)],
            output_dtypes=[mx.bfloat16],
        )
        return out

    idx = _unpack_indices_mlx(packed, bits, dim)
    rec = mx.hadamard_transform(lut[idx]) * sign_f32
    if norms is not None:
        rec = rec * norms.astype(mx.float32)
    if prev is not None and alphas is not None:
        prev_body = prev[:, :, s_sink:, :].astype(mx.float32) if s_sink > 0 else prev.astype(mx.float32)
        rec = alphas.astype(mx.float32) * prev_body + rec
    body = rec.astype(out_dtype)
    if sink is None or s_sink == 0:
        return body
    return mx.concatenate([sink.astype(out_dtype), body], axis=2)


def loop_chain_parents(inner: Any, global_indices: list[int]) -> dict[int, int]:
    """Map each looped global kv_idx (pass > 0) to its preceding pass's kv_idx."""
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
    """Pack all global visits of one segment under ``rht_lm_k3v2`` or ``chainloop_k322_v2``."""
    out: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = {}
    if codec == CODEC_RHT_LM_K3V2:
        for kv_idx in global_indices:
            k, v = raw_kv[kv_idx]
            qk = _pack_rht_tensor(k, 3, unit_rms=False)
            qv = _pack_rht_tensor(v, 2, unit_rms=True)
            out[kv_idx] = (qk, qv)
        return out
    if codec != CODEC_CHAINLOOP_K322_V2:
        raise ValueError(f"Unsupported RHT codec: {codec!r}")

    # Invariant: chain pass p > 0 residuals off the reconstructed pass p - 1 Key
    # so pass p - 1 quantization error is absorbed instead of compounding.
    reconstructed: dict[int, mx.array] = {}
    for kv_idx in _topological_visits(global_indices, chain_parents):
        k, v = raw_kv[kv_idx]
        qv = _pack_rht_tensor(v, 2, unit_rms=True)
        parent = chain_parents.get(kv_idx)
        if parent is None or parent not in reconstructed:
            qk = _pack_rht_tensor(k, 3, unit_rms=False)
            out[kv_idx] = (qk, qv)
            reconstructed[kv_idx] = _unpack_rht_tensor(
                qk[0], 3, norms=qk[1], out_dtype=k.dtype
            )
        else:
            kp = reconstructed[parent].astype(mx.float32)
            kc = k.astype(mx.float32)
            alpha = (
                mx.sum(kc * kp, axis=-1, keepdims=True)
                / (mx.sum(kp * kp, axis=-1, keepdims=True) + 1e-8)
            ).astype(mx.float16)
            res = (kc - alpha.astype(mx.float32) * kp).astype(k.dtype)
            res_packed, res_norm = _pack_rht_tensor(res, 2, unit_rms=False)
            out[kv_idx] = ((res_packed, res_norm, alpha), qv)
            reconstructed[kv_idx] = _unpack_rht_tensor(
                res_packed,
                2,
                norms=res_norm,
                prev=reconstructed[parent],
                alphas=alpha,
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
    """Concatenate packed RHT/ChainLoop bytes and run one fused Metal unpack+sink kernel per visit."""
    mounted: dict[int, tuple[mx.array, mx.array]] = {}
    to_eval: list[mx.array] = []
    ordered = (
        _topological_visits(global_indices, chain_parents)
        if codec == CODEC_CHAINLOOP_K322_V2
        else list(global_indices)
    )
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

        vp = mx.concatenate(vp_parts, axis=2) if len(vp_parts) > 1 else vp_parts[0]
        v_full = _unpack_rht_tensor(vp, 2, sink=sink_v, out_dtype=out_dtype)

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
        kp = mx.concatenate(kp_parts, axis=2) if len(kp_parts) > 1 else kp_parts[0]
        kn = mx.concatenate(kn_parts, axis=2) if len(kn_parts) > 1 else kn_parts[0]

        parent = chain_parents.get(kv_idx) if codec == CODEC_CHAINLOOP_K322_V2 else None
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
            al = mx.concatenate(al_parts, axis=2) if len(al_parts) > 1 else al_parts[0]
            k_full = _unpack_rht_tensor(
                kp,
                2,
                sink=sink_k,
                norms=kn,
                prev=mounted[parent][0],
                alphas=al,
                out_dtype=out_dtype,
            )
        else:
            k_full = _unpack_rht_tensor(
                kp,
                3,
                sink=sink_k,
                norms=kn,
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
    ordered = (
        _topological_visits(global_indices, chain_parents)
        if seg.codec == CODEC_CHAINLOOP_K322_V2
        else list(global_indices)
    )
    for kv_idx in ordered:
        qk, qv = seg.global_kv[kv_idx]
        vp = qv[0][:, :, :-trim, :] if trim > 0 else qv[0]
        kp = qk[0][:, :, :-trim, :] if trim > 0 else qk[0]
        kn = qk[1][:, :, :-trim, :] if trim > 0 else qk[1]
        v_part = _unpack_rht_tensor(vp, 2, out_dtype=out_dtype)
        parent = chain_parents.get(kv_idx) if seg.codec == CODEC_CHAINLOOP_K322_V2 else None
        if parent is not None and parent in out and len(qk) == 3:
            al = qk[2][:, :, :-trim, :] if trim > 0 else qk[2]
            k_part = _unpack_rht_tensor(
                kp, 2, norms=kn, prev=out[parent][0], alphas=al, out_dtype=out_dtype
            )
        else:
            k_part = _unpack_rht_tensor(kp, 3, norms=kn, out_dtype=out_dtype)
        out[kv_idx] = (k_part, v_part)
    return out
