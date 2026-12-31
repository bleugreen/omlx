# SPDX-License-Identifier: Apache-2.0
"""Fused Metal sparse NoPE retrieval attention for Muse Glimmer / Instinct-1 segments.

Serving contract (1:1 parity target for ``bench/instinct-1-train/``):
- Active external bank layers: ``L19..L51`` (``SPARSE_NOPE_SKIP_EARLY = 4``, skipping
  early global layers ``L3, L7, L11, L15`` which attend only to ``sink + local``).
- Per-file 64-token pages (``SPARSE_NOPE_PAGE_SIZE = 64``): each content-addressed file
  owns ``P = ceil(L / 64)`` pages; partial tail pages track exact ``page_len`` in
  ``1..64`` so padded slots never enter ``k_mean`` or Stage-2 attention.
- Pre-RHT symmetric INT8 ``k_mean`` summary (per file, layer, KV head, page):
  computed in float32 from raw post-``qk_norm``, unrotated keys over valid page tokens::
      k_mean = sum(k_raw_f32[valid]) / valid_count        # [1, H_kv, P, 128] f32
      scale  = max(max(|k_mean|) / 127.0, 1e-7).float16() # [1, H_kv, P, 1]   f16
      q_int8 = clamp(rint(k_mean / scale.f32), -127, 127) # [1, H_kv, P, 128] i8
- Stage-1 scoring (``hdr = 0``, ``head_reduce = "mean"``):
  average queries across each GQA group (``q_mean = mean(q_gqa, axis=gqa_group)``),
  score ``dot(q_mean, q_int8 * scale) * head_dim**-0.5`` directly in Metal INT8.
- Page selection (configurable ``top_k``, default ``128``):
  - Decode (``T_q == 1``): top-``K`` pages per KV head.
  - DFlash-2 verify (``1 < T_q <= 16``): deduplicated union of per-token top-``K`` pages
    per KV head (sorted on GPU, adjacent duplicates marked ``-1`` with zero CPU sync).
  - Long tail prefill (``T_q > 16``): max score over ``T_q`` per page, then top-``K``.
- Stage-2 attention: fused Split-K Metal RHT-K3V2 gather + FWHT128 unpack + online FP32
  GQA softmax over ``sink + local (causal) + selected pages``, templated for ``bfloat16``
  and ``float16``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import mlx.core as mx
import numpy as np

from .inkling_rht_codec import (
    _FWHT128_HEADER,
    _LM_2_V_RMS,
    _LM_3_K_DEBIAS,
    _is_metal_gpu,
    _sign_vectors,
    _unpack_rht_tensor,
)

CODEC_SPARSE_NOPE_K3V2 = "sparse_nope_k3v2"
SPARSE_NOPE_PAGE_SIZE = 64
SPARSE_NOPE_SKIP_EARLY = 4
SPARSE_NOPE_DEFAULT_TOP_K = 128
SPARSE_NOPE_PIN_HEADERS = False
SPARSE_NOPE_HEAD_REDUCE = "mean"
SPARSE_NOPE_VERIFY_UNION_MAX_TQ = 16

_METAL_DTYPES = (mx.bfloat16, mx.float16)

_PAGE_MEAN_INT8_SOURCE = r"""
    const uint bh_tot = dims[0];
    const uint seq_len = dims[1];
    const uint n_pages = dims[2];
    const uint row = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (row >= bh_tot * n_pages) return;

    const uint bh = row / n_pages;
    const uint p = row - bh * n_pages;
    const uint t0 = p * 64u;
    const uint t1 = metal::min(t0 + 64u, seq_len);
    const float inv_n = 1.0f / float(t1 - t0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t head_base = size_t(bh) * size_t(seq_len) * 128u + lane * 4u;
    for (uint t = t0; t < t1; ++t) {
        const size_t off = head_base + size_t(t) * 128u;
        acc[0] += float(k_raw[off]);
        acc[1] += float(k_raw[off + 1u]);
        acc[2] += float(k_raw[off + 2u]);
        acc[3] += float(k_raw[off + 3u]);
    }
    acc[0] *= inv_n;
    acc[1] *= inv_n;
    acc[2] *= inv_n;
    acc[3] *= inv_n;

    float local_max = metal::max(
        metal::max(metal::fabs(acc[0]), metal::fabs(acc[1])),
        metal::max(metal::fabs(acc[2]), metal::fabs(acc[3]))
    );
    const float amax = simd_max(local_max);
    const half sc_h = half(metal::max(amax * (1.0f / 127.0f), 1e-7f));
    const float inv_sc = 1.0f / float(sc_h);
    if (lane == 0u) k_mean_s[row] = sc_h;

    const size_t out_off = size_t(row) * 128u + lane * 4u;
    k_mean_q[out_off]      = int8_t(metal::clamp(metal::rint(acc[0] * inv_sc), -127.0f, 127.0f));
    k_mean_q[out_off + 1u] = int8_t(metal::clamp(metal::rint(acc[1] * inv_sc), -127.0f, 127.0f));
    k_mean_q[out_off + 2u] = int8_t(metal::clamp(metal::rint(acc[2] * inv_sc), -127.0f, 127.0f));
    k_mean_q[out_off + 3u] = int8_t(metal::clamp(metal::rint(acc[3] * inv_sc), -127.0f, 127.0f));
"""

_STAGE1_INT8_SCORE_SOURCE = r"""
    const uint n_kv = dims[0];
    const uint t_q = dims[1];
    const uint n_pages = dims[2];
    const uint p = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint h = threadgroup_position_in_grid.y;
    const uint t_base = threadgroup_position_in_grid.z * 8u;
    const uint lane = thread_index_in_simdgroup;
    if (h >= n_kv || p >= n_pages || t_base >= t_q) return;

    const size_t page_idx = size_t(h) * size_t(n_pages) + size_t(p);
    const float sc = float(k_mean_s[page_idx]);
    const char4 kv = *((const device char4*)(k_mean_q + page_idx * 128u + lane * 4u));
    const float k0 = float(kv.x) * sc;
    const float k1 = float(kv.y) * sc;
    const float k2 = float(kv.z) * sc;
    const float k3 = float(kv.w) * sc;

    const uint t_end = metal::min(t_base + 8u, t_q);
    for (uint t = t_base; t < t_end; ++t) {
        const size_t q_off = (size_t(h) * size_t(t_q) + size_t(t)) * 128u + lane * 4u;
        float dot = q_mean[q_off] * k0
                  + q_mean[q_off + 1u] * k1
                  + q_mean[q_off + 2u] * k2
                  + q_mean[q_off + 3u] * k3;
        dot = simd_sum(dot);
        if (lane == 0u) {
            scores[(size_t(h) * size_t(t_q) + size_t(t)) * size_t(n_pages) + size_t(p)] = dot;
        }
    }
"""

_STAGE2_SPLIT_SOURCE = r"""
    const uint n_q = dims[0];
    const uint n_kv = dims[1];
    const uint t_q = dims[2];
    const uint u_slots = dims[3];
    const uint m_tot = dims[4];
    const uint l_loc = dims[5];
    const uint n_splits = dims[6];
    const uint q_causal_start = dims[7];
    const float log2_scale = scale_arr[0];

    const uint split_id = threadgroup_position_in_grid.x;
    const uint q_pos = threadgroup_position_in_grid.y;
    const uint h = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (split_id >= n_splits || q_pos >= t_q || h >= n_kv) return;

    const uint qh_base = h * uint(GQA) + sg * uint(Q_PER_SG);
    float q_reg[Q_PER_SG][4];
    float o_reg[Q_PER_SG][4];
    float m_val[Q_PER_SG];
    float l_val[Q_PER_SG];

    #pragma unroll
    for (int r = 0; r < Q_PER_SG; ++r) {
        const uint qh = qh_base + uint(r);
        m_val[r] = -INFINITY;
        l_val[r] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) o_reg[r][j] = 0.0f;
        if (qh < (h + 1u) * uint(GQA)) {
            const size_t qb = (size_t(qh) * size_t(t_q) + size_t(q_pos)) * 128u + lane * 4u;
            q_reg[r][0] = float(Q[qb]);
            q_reg[r][1] = float(Q[qb + 1u]);
            q_reg[r][2] = float(Q[qb + 2u]);
            q_reg[r][3] = float(Q[qb + 3u]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) q_reg[r][j] = 0.0f;
        }
    }

    threadgroup float Ks[4][128];
    threadgroup float Vs[4][128];

    // Split 0 attends unquantized sink + causal local tokens.
    if (split_id == 0u) {
        const uint loc_end = metal::min(q_causal_start + q_pos + 1u, l_loc);
        const size_t loc_head = size_t(h) * size_t(l_loc) * 128u;
        for (uint t0 = 0u; t0 < loc_end; t0 += 4u) {
            const uint n_valid = metal::min(4u, loc_end - t0);
            if (sg < n_valid) {
                const size_t tb = loc_head + size_t(t0 + sg) * 128u + lane * 4u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    Ks[sg][lane * 4u + uint(j)] = float(local_k[tb + uint(j)]);
                    Vs[sg][lane * 4u + uint(j)] = float(local_v[tb + uint(j)]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0u; c < n_valid; ++c) {
                const float k0 = Ks[c][lane * 4u];
                const float k1 = Ks[c][lane * 4u + 1u];
                const float k2 = Ks[c][lane * 4u + 2u];
                const float k3 = Ks[c][lane * 4u + 3u];
                const float v0 = Vs[c][lane * 4u];
                const float v1 = Vs[c][lane * 4u + 1u];
                const float v2 = Vs[c][lane * 4u + 2u];
                const float v3 = Vs[c][lane * 4u + 3u];
                #pragma unroll
                for (int r = 0; r < Q_PER_SG; ++r) {
                    float dot = q_reg[r][0] * k0 + q_reg[r][1] * k1
                              + q_reg[r][2] * k2 + q_reg[r][3] * k3;
                    const float s = simd_sum(dot) * log2_scale;
                    const float m_new = metal::max(m_val[r], s);
                    const float alpha = (m_val[r] == -INFINITY) ? 0.0f : fast::exp2(m_val[r] - m_new);
                    const float p_w = fast::exp2(s - m_new);
                    l_val[r] = l_val[r] * alpha + p_w;
                    o_reg[r][0] = o_reg[r][0] * alpha + p_w * v0;
                    o_reg[r][1] = o_reg[r][1] * alpha + p_w * v1;
                    o_reg[r][2] = o_reg[r][2] * alpha + p_w * v2;
                    o_reg[r][3] = o_reg[r][3] * alpha + p_w * v3;
                    m_val[r] = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Splits 1..n_splits-1 (or split 0 when n_splits == 1) attend selected RHT-K3V2 pages.
    uint s_start = 0u;
    uint s_end = 0u;
    if (n_splits == 1u) {
        s_start = 0u;
        s_end = u_slots;
    } else if (split_id > 0u) {
        const uint p_splits = n_splits - 1u;
        s_start = ((split_id - 1u) * u_slots) / p_splits;
        s_end = (split_id * u_slots) / p_splits;
    }

    if (s_start < s_end) {
        const uint sm = (sign_mask[lane >> 3] >> ((lane & 7u) * 4u)) & 15u;
        const size_t head_tok_off = size_t(h) * size_t(m_tot);
        for (uint slot = s_start; slot < s_end; ++slot) {
            const int page_id = sel_pages[size_t(h) * size_t(u_slots) + size_t(slot)];
            if (page_id < 0) continue;
            const uint p_base = page_base[page_id];
            const uint p_len = uint(page_len[page_id]);
            for (uint off = 0u; off < p_len; off += 4u) {
                const uint n_valid = metal::min(4u, p_len - off);
                if (sg < n_valid) {
                    const size_t brow = head_tok_off + size_t(p_base + off + sg);
                    // Unpack 3-bit RHT Lloyd-Max K
                    float zk[4];
                    const size_t bo = brow * 48u + (lane >> 1) * 3u + (lane & 1u);
                    const uint raw = uint(k_packed[bo]) | (uint(k_packed[bo + 1u]) << 8);
                    const uint w = (lane & 1u) ? (raw >> 4) : raw;
                    zk[0] = k_lut[w & 7u];
                    zk[1] = k_lut[(w >> 3) & 7u];
                    zk[2] = k_lut[(w >> 6) & 7u];
                    zk[3] = k_lut[(w >> 9) & 7u];
                    fwht128_simd(zk, lane);
                    const float sc_k = 0.08838834764831845f * float(k_norms[brow]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float v = zk[j] * sc_k;
                        Ks[sg][lane * 4u + uint(j)] = ((sm >> j) & 1u) ? -v : v;
                    }
                    // Unpack 2-bit RHT Lloyd-Max V
                    float zv[4];
                    const uint vb = uint(v_packed[brow * 32u + lane]);
                    zv[0] = v_lut[vb & 3u];
                    zv[1] = v_lut[(vb >> 2) & 3u];
                    zv[2] = v_lut[(vb >> 4) & 3u];
                    zv[3] = v_lut[(vb >> 6) & 3u];
                    fwht128_simd(zv, lane);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float v = zv[j] * 0.08838834764831845f;
                        Vs[sg][lane * 4u + uint(j)] = ((sm >> j) & 1u) ? -v : v;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint c = 0u; c < n_valid; ++c) {
                    const float k0 = Ks[c][lane * 4u];
                    const float k1 = Ks[c][lane * 4u + 1u];
                    const float k2 = Ks[c][lane * 4u + 2u];
                    const float k3 = Ks[c][lane * 4u + 3u];
                    const float v0 = Vs[c][lane * 4u];
                    const float v1 = Vs[c][lane * 4u + 1u];
                    const float v2 = Vs[c][lane * 4u + 2u];
                    const float v3 = Vs[c][lane * 4u + 3u];
                    #pragma unroll
                    for (int r = 0; r < Q_PER_SG; ++r) {
                        float dot = q_reg[r][0] * k0 + q_reg[r][1] * k1
                                  + q_reg[r][2] * k2 + q_reg[r][3] * k3;
                        const float s = simd_sum(dot) * log2_scale;
                        const float m_new = metal::max(m_val[r], s);
                        const float alpha = (m_val[r] == -INFINITY) ? 0.0f : fast::exp2(m_val[r] - m_new);
                        const float p_w = fast::exp2(s - m_new);
                        l_val[r] = l_val[r] * alpha + p_w;
                        o_reg[r][0] = o_reg[r][0] * alpha + p_w * v0;
                        o_reg[r][1] = o_reg[r][1] * alpha + p_w * v1;
                        o_reg[r][2] = o_reg[r][2] * alpha + p_w * v2;
                        o_reg[r][3] = o_reg[r][3] * alpha + p_w * v3;
                        m_val[r] = m_new;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < Q_PER_SG; ++r) {
        const uint qh = qh_base + uint(r);
        if (qh >= (h + 1u) * uint(GQA)) continue;
        const size_t ml_idx = (size_t(split_id) * size_t(n_q) + size_t(qh)) * size_t(t_q) + size_t(q_pos);
        if (lane == 0u) {
            M_part[ml_idx] = m_val[r];
            L_part[ml_idx] = l_val[r];
        }
        const size_t ob = ml_idx * 128u + lane * 4u;
        O_part[ob]      = o_reg[r][0];
        O_part[ob + 1u] = o_reg[r][1];
        O_part[ob + 2u] = o_reg[r][2];
        O_part[ob + 3u] = o_reg[r][3];
    }
"""

_STAGE2_REDUCE_SOURCE = r"""
    const uint n_q = dims[0];
    const uint t_q = dims[1];
    const uint n_splits = dims[2];
    const uint row = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (row >= n_q * t_q) return;

    const size_t stride = size_t(n_q) * size_t(t_q);
    float m_max = -INFINITY;
    for (uint s = 0u; s < n_splits; ++s) {
        m_max = metal::max(m_max, M_part[size_t(s) * stride + size_t(row)]);
    }

    float l_tot = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < n_splits; ++s) {
        const size_t idx = size_t(s) * stride + size_t(row);
        const float ls = L_part[idx];
        if (ls <= 0.0f) continue;
        const float w = fast::exp2(M_part[idx] - m_max);
        l_tot += ls * w;
        const size_t ob = idx * 128u + lane * 4u;
        acc[0] += O_part[ob] * w;
        acc[1] += O_part[ob + 1u] * w;
        acc[2] += O_part[ob + 2u] * w;
        acc[3] += O_part[ob + 3u] * w;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const size_t out_b = size_t(row) * 128u + lane * 4u;
    out[out_b]      = T(acc[0] * inv_l);
    out[out_b + 1u] = T(acc[1] * inv_l);
    out[out_b + 2u] = T(acc[2] * inv_l);
    out[out_b + 3u] = T(acc[3] * inv_l);
"""

_STAGE2_GATHER_UNPACK_SOURCE = r"""
    const uint n_kv = dims[0];
    const uint u_slots = dims[1];
    const uint m_tot = dims[2];
    const uint row = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tok_per_head = u_slots * 64u;
    if (row >= n_kv * tok_per_head) return;

    const uint h = row / tok_per_head;
    const uint rem = row - h * tok_per_head;
    const uint slot = rem >> 6;
    const uint off = rem & 63u;
    const int page_id = sel_pages[size_t(h) * size_t(u_slots) + size_t(slot)];
    const size_t out_base = size_t(row) * 128u + lane * 4u;

    if (page_id < 0 || off >= uint(page_len[page_id])) {
        if (lane == 0u) valid_out[row] = false;
        k_out[out_base]      = T(0.0f);
        k_out[out_base + 1u] = T(0.0f);
        k_out[out_base + 2u] = T(0.0f);
        k_out[out_base + 3u] = T(0.0f);
        v_out[out_base]      = T(0.0f);
        v_out[out_base + 1u] = T(0.0f);
        v_out[out_base + 2u] = T(0.0f);
        v_out[out_base + 3u] = T(0.0f);
        return;
    }

    if (lane == 0u) valid_out[row] = true;
    const size_t brow = size_t(h) * size_t(m_tot) + size_t(page_base[page_id] + off);
    const uint sm = (sign_mask[lane >> 3] >> ((lane & 7u) * 4u)) & 15u;

    float zk[4];
    const size_t bo = brow * 48u + (lane >> 1) * 3u + (lane & 1u);
    const uint raw = uint(k_packed[bo]) | (uint(k_packed[bo + 1u]) << 8);
    const uint w = (lane & 1u) ? (raw >> 4) : raw;
    zk[0] = k_lut[w & 7u];
    zk[1] = k_lut[(w >> 3) & 7u];
    zk[2] = k_lut[(w >> 6) & 7u];
    zk[3] = k_lut[(w >> 9) & 7u];
    fwht128_simd(zk, lane);
    const float sc_k = 0.08838834764831845f * float(k_norms[brow]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = zk[j] * sc_k;
        k_out[out_base + uint(j)] = T(((sm >> j) & 1u) ? -v : v);
    }

    float zv[4];
    const uint vb = uint(v_packed[brow * 32u + lane]);
    zv[0] = v_lut[vb & 3u];
    zv[1] = v_lut[(vb >> 2) & 3u];
    zv[2] = v_lut[(vb >> 4) & 3u];
    zv[3] = v_lut[(vb >> 6) & 3u];
    fwht128_simd(zv, lane);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = zv[j] * 0.08838834764831845f;
        v_out[out_base + uint(j)] = T(((sm >> j) & 1u) ? -v : v);
    }
"""

_PAGE_MEAN_KERNEL: Any = None
_STAGE1_KERNEL: Any = None
_STAGE2_SPLIT_KERNEL: Any = None
_STAGE2_REDUCE_KERNEL: Any = None
_STAGE2_GATHER_UNPACK_KERNEL: Any = None


def _get_kernels():
    global _PAGE_MEAN_KERNEL, _STAGE1_KERNEL, _STAGE2_SPLIT_KERNEL, _STAGE2_REDUCE_KERNEL, _STAGE2_GATHER_UNPACK_KERNEL
    if _PAGE_MEAN_KERNEL is None:
        _PAGE_MEAN_KERNEL = mx.fast.metal_kernel(
            name="omlx_sparse_nope_page_mean_int8",
            input_names=["k_raw", "dims"],
            output_names=["k_mean_q", "k_mean_s"],
            source=_PAGE_MEAN_INT8_SOURCE,
        )
        _STAGE1_KERNEL = mx.fast.metal_kernel(
            name="omlx_sparse_nope_stage1_int8_score",
            input_names=["q_mean", "k_mean_q", "k_mean_s", "dims"],
            output_names=["scores"],
            source=_STAGE1_INT8_SCORE_SOURCE,
        )
        _STAGE2_SPLIT_KERNEL = mx.fast.metal_kernel(
            name="omlx_sparse_nope_rht_gqa_split",
            input_names=[
                "Q",
                "k_packed",
                "k_norms",
                "v_packed",
                "k_lut",
                "v_lut",
                "sign_mask",
                "page_base",
                "page_len",
                "sel_pages",
                "local_k",
                "local_v",
                "dims",
                "scale_arr",
            ],
            output_names=["O_part", "M_part", "L_part"],
            header=_FWHT128_HEADER,
            source=_STAGE2_SPLIT_SOURCE,
        )
        _STAGE2_REDUCE_KERNEL = mx.fast.metal_kernel(
            name="omlx_sparse_nope_split_reduce",
            input_names=["O_part", "M_part", "L_part", "dims"],
            output_names=["out"],
            source=_STAGE2_REDUCE_SOURCE,
        )
        _STAGE2_GATHER_UNPACK_KERNEL = mx.fast.metal_kernel(
            name="omlx_sparse_nope_gather_unpack",
            input_names=[
                "k_packed",
                "k_norms",
                "v_packed",
                "k_lut",
                "v_lut",
                "sign_mask",
                "page_base",
                "page_len",
                "sel_pages",
                "dims",
            ],
            output_names=["k_out", "v_out", "valid_out"],
            header=_FWHT128_HEADER,
            source=_STAGE2_GATHER_UNPACK_SOURCE,
        )
    return (
        _PAGE_MEAN_KERNEL,
        _STAGE1_KERNEL,
        _STAGE2_SPLIT_KERNEL,
        _STAGE2_REDUCE_KERNEL,
        _STAGE2_GATHER_UNPACK_KERNEL,
    )


def active_sparse_nope_indices(
    global_indices: list[int], skip_early: int = SPARSE_NOPE_SKIP_EARLY
) -> list[int]:
    """Return active external-bank global layer indices (``L19..L51`` for Muse Glimmer)."""
    if skip_early > 0 and len(global_indices) > skip_early:
        return list(global_indices[skip_early:])
    return list(global_indices)


def compute_page_mean_int8(
    k_raw: mx.array, page_size: int = SPARSE_NOPE_PAGE_SIZE
) -> tuple[mx.array, mx.array]:
    """Compute pre-RHT symmetric INT8 page means ``(k_mean_q, k_mean_s)``.

    ``k_raw`` has shape ``[B, H_kv, L, D]``. Returns ``k_mean_q [B, H_kv, P, D]``
    (``int8``) and ``k_mean_s [B, H_kv, P, 1]`` (``float16``) where ``P = ceil(L / page_size)``.
    """
    b, h_kv, seq_len, dim = (int(s) for s in k_raw.shape)
    if seq_len <= 0:
        raise ValueError("compute_page_mean_int8 requires seq_len > 0")
    n_pages = (seq_len + page_size - 1) // page_size
    if (
        dim == 128
        and page_size == SPARSE_NOPE_PAGE_SIZE
        and k_raw.dtype in _METAL_DTYPES
        and _is_metal_gpu()
    ):
        kern, _, _, _, _ = _get_kernels()
        bh_tot = b * h_kv
        nrows = bh_tot * n_pages
        grid_tgs = (nrows + 3) // 4
        q, s = kern(
            inputs=[
                mx.contiguous(k_raw).reshape(-1),
                mx.array([bh_tot, seq_len, n_pages], dtype=mx.uint32),
            ],
            grid=(grid_tgs * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b, h_kv, n_pages, 128), (b, h_kv, n_pages, 1)],
            output_dtypes=[mx.int8, mx.float16],
        )
        return q, s

    # Portable fallback matching the exact Metal contract.
    pad = n_pages * page_size - seq_len
    kf = k_raw.astype(mx.float32)
    if pad > 0:
        kf = mx.concatenate([kf, mx.zeros((b, h_kv, pad, dim), dtype=mx.float32)], axis=2)
    pages = kf.reshape(b, h_kv, n_pages, page_size, dim)
    counts = np.full((n_pages,), page_size, dtype=np.float32)
    if pad > 0:
        counts[-1] = float(seq_len - (n_pages - 1) * page_size)
    k_mean = mx.sum(pages, axis=3) / mx.array(counts)[None, None, :, None]
    amax = mx.max(mx.abs(k_mean), axis=-1, keepdims=True)
    scale = mx.maximum(amax * (1.0 / 127.0), 1e-7).astype(mx.float16)
    q = mx.clip(mx.round(k_mean / scale.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
    return q, scale


def stage1_int8_page_scores(
    queries: mx.array,
    k_mean_q: mx.array,
    k_mean_s: mx.array,
    *,
    scale: float,
) -> mx.array:
    """Compute Stage-1 INT8 ``mean_key`` page logits ``[H_kv, T_q, P_tot]`` (float32).

    ``queries`` has shape ``[1, H_q, T_q, D]``; ``k_mean_q`` has ``[H_kv, P_tot, D]``
    (``int8``); ``k_mean_s`` has ``[H_kv, P_tot]`` or ``[H_kv, P_tot, 1]`` (``float16``).
    """
    _, h_q, t_q, dim = (int(s) for s in queries.shape)
    h_kv, n_pages, _ = (int(s) for s in k_mean_q.shape)
    gqa = h_q // h_kv
    q_mean = mx.mean(queries.reshape(h_kv, gqa, t_q, dim).astype(mx.float32), axis=1) * float(scale)

    if dim == 128 and _is_metal_gpu():
        _, kern, _, _, _ = _get_kernels()
        grid_x = ((n_pages + 3) // 4) * 128
        grid_z = (t_q + 7) // 8
        (scores,) = kern(
            inputs=[
                mx.contiguous(q_mean).reshape(-1),
                mx.contiguous(k_mean_q).reshape(-1),
                mx.contiguous(k_mean_s).reshape(-1),
                mx.array([h_kv, t_q, n_pages], dtype=mx.uint32),
            ],
            grid=(grid_x, h_kv, grid_z),
            threadgroup=(128, 1, 1),
            output_shapes=[(h_kv, t_q, n_pages)],
            output_dtypes=[mx.float32],
        )
        return scores

    ks = k_mean_s.reshape(h_kv, n_pages, 1).astype(mx.float32)
    km = k_mean_q.astype(mx.float32) * ks
    return mx.matmul(q_mean, km.swapaxes(-1, -2))


def select_sparse_pages(
    scores: mx.array,
    *,
    top_k: int = SPARSE_NOPE_DEFAULT_TOP_K,
    verify_union_max_tq: int = SPARSE_NOPE_VERIFY_UNION_MAX_TQ,
) -> mx.array:
    """Select winning page indices ``[H_kv, U]`` (int32; ``-1`` = deduplicated pad).

    - ``T_q == 1``: exact top-``K`` pages per KV head.
    - ``1 < T_q <= verify_union_max_tq`` (DFlash-2 verify): deduplicated union of
      per-token top-``K`` pages per KV head, sorted on GPU with duplicates set to ``-1``.
    - ``T_q > verify_union_max_tq`` (tail prefill): max score across ``T_q``, then top-``K``.
    """
    h_kv, t_q, n_pages = (int(s) for s in scores.shape)
    k_eff = min(max(1, int(top_k)), n_pages)
    if k_eff >= n_pages:
        return mx.broadcast_to(mx.arange(n_pages, dtype=mx.int32)[None, :], (h_kv, n_pages))

    if t_q == 1:
        return mx.argpartition(-scores[:, 0, :], kth=k_eff - 1, axis=-1)[:, :k_eff].astype(mx.int32)

    if t_q <= verify_union_max_tq:
        if t_q * k_eff >= n_pages:
            return mx.broadcast_to(mx.arange(n_pages, dtype=mx.int32)[None, :], (h_kv, n_pages))
        per_tok = mx.argpartition(-scores, kth=k_eff - 1, axis=-1)[:, :, :k_eff].astype(mx.int32)
        flat = mx.sort(per_tok.reshape(h_kv, t_q * k_eff), axis=-1)
        is_dup = flat[:, 1:] == flat[:, :-1]
        dedup_tail = mx.where(is_dup, mx.array(-1, dtype=mx.int32), flat[:, 1:])
        return mx.concatenate([flat[:, :1], dedup_tail], axis=-1)

    s_max = mx.max(scores, axis=1)
    return mx.argpartition(-s_max, kth=k_eff - 1, axis=-1)[:, :k_eff].astype(mx.int32)


def _choose_num_splits(t_q: int, u_slots: int) -> int:
    if u_slots <= 0:
        return 1
    if t_q == 1:
        page_splits = min(32, max(1, (u_slots + 3) // 4))
    elif t_q <= 16:
        page_splits = min(16, max(1, (u_slots + 7) // 8))
    else:
        page_splits = min(4, max(1, (u_slots + 31) // 32))
    return 1 + page_splits


def stage2_sparse_rht_gqa_attention(
    queries: mx.array,
    k_packed: mx.array,
    k_norms: mx.array,
    v_packed: mx.array,
    page_base: mx.array,
    page_len: mx.array,
    sel_pages: mx.array,
    local_k: mx.array,
    local_v: mx.array,
    *,
    scale: float,
) -> mx.array:
    """Fused Split-K Metal RHT-K3V2 sparse GQA attention over ``sink + local + sel_pages``.

    ``queries``: ``[1, H_q, T_q, 128]`` (``bfloat16`` or ``float16``).
    ``local_k`` / ``local_v``: ``[1, H_kv, L_loc, 128]`` holding ``sink + local`` tokens.
    """
    _, h_q, t_q, dim = (int(s) for s in queries.shape)
    h_kv, m_tot, _ = (int(s) for s in k_packed.shape)
    u_slots = int(sel_pages.shape[1])
    l_loc = int(local_k.shape[2])
    gqa = h_q // h_kv
    out_dtype = queries.dtype

    if (
        dim == 128
        and out_dtype in _METAL_DTYPES
        and local_k.dtype == out_dtype
        and local_v.dtype == out_dtype
        and _is_metal_gpu()
    ):
        _, _, split_kern, reduce_kern, gather_kern = _get_kernels()
        _, sign_mask = _sign_vectors(128)
        if t_q > SPARSE_NOPE_VERIFY_UNION_MAX_TQ and u_slots > 0:
            # Long tail prefill (u_slots == top_k): unpack winning pages ONCE and run hardware MMA SDPA.
            nrows = h_kv * u_slots * SPARSE_NOPE_PAGE_SIZE
            grid_g = ((nrows + 3) // 4) * 128
            k_win, v_win, val_win = gather_kern(
                inputs=[
                    mx.contiguous(k_packed).reshape(-1),
                    mx.contiguous(k_norms).reshape(-1),
                    mx.contiguous(v_packed).reshape(-1),
                    _LM_3_K_DEBIAS,
                    _LM_2_V_RMS,
                    sign_mask,
                    mx.contiguous(page_base).reshape(-1),
                    mx.contiguous(page_len).reshape(-1),
                    mx.contiguous(sel_pages).reshape(-1),
                    mx.array([h_kv, u_slots, m_tot], dtype=mx.uint32),
                ],
                template=[("T", out_dtype)],
                grid=(grid_g, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[
                    (1, h_kv, u_slots * SPARSE_NOPE_PAGE_SIZE, 128),
                    (1, h_kv, u_slots * SPARSE_NOPE_PAGE_SIZE, 128),
                    (1, h_kv, 1, u_slots * SPARSE_NOPE_PAGE_SIZE),
                ],
                output_dtypes=[out_dtype, out_dtype, mx.bool_],
            )
            k_vis = mx.concatenate([k_win, local_k], axis=2)
            v_vis = mx.concatenate([v_win, local_v], axis=2)
            q_causal_start = max(0, l_loc - t_q)
            m_win = mx.broadcast_to(val_win, (1, h_kv, t_q, u_slots * SPARSE_NOPE_PAGE_SIZE))
            q_i = mx.arange(q_causal_start, q_causal_start + t_q, dtype=mx.int32)[:, None]
            k_i = mx.arange(l_loc, dtype=mx.int32)[None, :]
            m_loc = mx.broadcast_to((k_i <= q_i)[None, None], (1, h_kv, t_q, l_loc))
            m_q = mx.repeat(mx.concatenate([m_win, m_loc], axis=-1), gqa, axis=1)
            return mx.fast.scaled_dot_product_attention(
                queries, k_vis, v_vis, scale=scale, mask=m_q
            )

        n_splits = _choose_num_splits(t_q, u_slots)
        q_per_sg = (gqa + 3) // 4
        q_causal_start = max(0, l_loc - t_q)
        dims_split = mx.array(
            [h_q, h_kv, t_q, u_slots, m_tot, l_loc, n_splits, q_causal_start],
            dtype=mx.uint32,
        )
        scale_arr = mx.array([float(scale) * math.log2(math.e)], dtype=mx.float32)
        o_part, m_part, l_part = split_kern(
            inputs=[
                mx.contiguous(queries).reshape(-1),
                mx.contiguous(k_packed).reshape(-1),
                mx.contiguous(k_norms).reshape(-1),
                mx.contiguous(v_packed).reshape(-1),
                _LM_3_K_DEBIAS,
                _LM_2_V_RMS,
                sign_mask,
                mx.contiguous(page_base).reshape(-1),
                mx.contiguous(page_len).reshape(-1),
                mx.contiguous(sel_pages).reshape(-1),
                mx.contiguous(local_k).reshape(-1),
                mx.contiguous(local_v).reshape(-1),
                dims_split,
                scale_arr,
            ],
            template=[("GQA", gqa), ("Q_PER_SG", q_per_sg)],
            grid=(n_splits * 128, t_q, h_kv),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (n_splits, h_q, t_q, 128),
                (n_splits, h_q, t_q),
                (n_splits, h_q, t_q),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        n_rows = h_q * t_q
        grid_red = ((n_rows + 3) // 4) * 128
        (out,) = reduce_kern(
            inputs=[
                o_part.reshape(-1),
                m_part.reshape(-1),
                l_part.reshape(-1),
                mx.array([h_q, t_q, n_splits], dtype=mx.uint32),
            ],
            template=[("T", out_dtype)],
            grid=(grid_red, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, h_q, t_q, 128)],
            output_dtypes=[out_dtype],
        )
        return out

    # Portable MLX reference fallback (used on CPU or non-128 head dims).
    k_all = _unpack_rht_tensor(
        k_packed[None], 3, norms=k_norms[None, :, :, None], lut=_LM_3_K_DEBIAS, out_dtype=out_dtype
    )[0]
    v_all = _unpack_rht_tensor(
        v_packed[None], 2, lut=_LM_2_V_RMS, out_dtype=out_dtype
    )[0]
    sel_np = np.asarray(sel_pages.tolist(), dtype=np.int32)
    pb_np = np.asarray(page_base.tolist(), dtype=np.int64)
    pl_np = np.asarray(page_len.tolist(), dtype=np.int64)
    per_head_outs = []
    q_causal_start = max(0, l_loc - t_q)
    for h in range(h_kv):
        tok_ids = []
        for pid in sel_np[h]:
            if pid >= 0:
                b0 = int(pb_np[pid])
                tok_ids.extend(range(b0, b0 + int(pl_np[pid])))
        if tok_ids:
            idx_mx = mx.array(tok_ids, dtype=mx.int32)
            kh = mx.concatenate([k_all[h : h + 1, idx_mx], local_k[0, h : h + 1]], axis=1)[None]
            vh = mx.concatenate([v_all[h : h + 1, idx_mx], local_v[0, h : h + 1]], axis=1)[None]
        else:
            kh = local_k[:, h : h + 1]
            vh = local_v[:, h : h + 1]
        qh = queries[:, h * gqa : (h + 1) * gqa]
        m_pre = mx.ones((1, 1, t_q, len(tok_ids) + q_causal_start), dtype=mx.bool_)
        q_i = mx.arange(t_q, dtype=mx.int32)[:, None]
        k_i = mx.arange(t_q, dtype=mx.int32)[None, :]
        m_loc = (k_i <= q_i)[None, None]
        mask = mx.concatenate([m_pre, m_loc], axis=-1) if t_q > 1 else None
        per_head_outs.append(
            mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=scale, mask=mask)
        )
    return mx.concatenate(per_head_outs, axis=1)


@dataclass
class SparseNoPELayerBank:
    """Read-only mounted sparse page bank for one active NoPE layer."""

    k_packed: mx.array   # [H_kv, M_tot, 48] uint8
    k_norms: mx.array    # [H_kv, M_tot] float16
    v_packed: mx.array   # [H_kv, M_tot, 32] uint8
    k_mean_q: mx.array   # [H_kv, P_tot, 128] int8
    k_mean_s: mx.array   # [H_kv, P_tot] float16
    page_base: mx.array  # [P_tot] uint32
    page_len: mx.array   # [P_tot] uint16
    total_tokens: int
    total_pages: int

    def __deepcopy__(self, memo: dict[int, Any]) -> SparseNoPELayerBank:
        return self


class SparseNoPEKVCache:
    """Per-layer KV cache combining a read-only sparse NoPE bank with local sink+tail KV.

    Supports ``update_and_fetch``, ``trim`` (for DFlash-2 draft rollback), ``state``,
    and ``attend_sparse`` (called automatically by ``muse_glimmer.language._attention_sdpa``).
    """

    step = 256

    def __init__(
        self,
        bank: SparseNoPELayerBank,
        sink_k: mx.array,
        sink_v: mx.array,
        *,
        top_k: int = SPARSE_NOPE_DEFAULT_TOP_K,
        verify_union_max_tq: int = SPARSE_NOPE_VERIFY_UNION_MAX_TQ,
    ):
        self.bank = bank
        self.top_k = int(top_k)
        self.verify_union_max_tq = int(verify_union_max_tq)
        self.keys: mx.array | None = mx.contiguous(sink_k)
        self.values: mx.array | None = mx.contiguous(sink_v)
        self.offset: int = int(sink_k.shape[2])

    @property
    def state(self):
        if self.keys is None or self.values is None:
            return None, None
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    @state.setter
    def state(self, v):
        self.keys, self.values = v
        self.offset = 0 if self.keys is None else int(self.keys.shape[2])

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        prev = self.offset
        n_new = int(keys.shape[2])
        if self.keys is None or (prev + n_new) > int(self.keys.shape[2]):
            b, h_kv, _, d = keys.shape
            n_steps = (self.step + n_new - 1) // self.step
            alloc = max(prev + n_steps * self.step, prev + n_new)
            new_k = mx.zeros((b, h_kv, alloc, d), dtype=keys.dtype)
            new_v = mx.zeros((b, h_kv, alloc, d), dtype=values.dtype)
            if self.keys is not None and prev > 0:
                new_k[..., :prev, :] = self.keys[..., :prev, :]
                new_v[..., :prev, :] = self.values[..., :prev, :]
            self.keys, self.values = new_k, new_v
        self.keys[..., prev : prev + n_new, :] = keys
        self.values[..., prev : prev + n_new, :] = values
        self.offset = prev + n_new
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def trim(self, n: int) -> int:
        trimmed = min(max(0, int(n)), self.offset)
        self.offset -= trimmed
        return trimmed

    def trim_rows(self, counts: Sequence[int]) -> int:
        drops = [int(n) for n in counts]
        if len(drops) != 1:
            return 0
        return self.trim(drops[0])

    def is_trimmable(self) -> bool:
        return True

    def filter(self, keep: mx.array | list[int]) -> None:
        return None

    def extract(self, idx: int) -> SparseNoPEKVCache:
        if idx != 0:
            raise IndexError(idx)
        return self

    def to_singleton(self) -> SparseNoPEKVCache:
        return self

    def to_batch(self, left_padding: Any = None) -> BatchSparseNoPEKVCache:
        return BatchSparseNoPEKVCache([self])

    def clone(self) -> SparseNoPEKVCache:
        k, v = self.state
        return SparseNoPEKVCache(
            self.bank,
            k,
            v,
            top_k=self.top_k,
            verify_union_max_tq=self.verify_union_max_tq,
        )

    @classmethod
    def merge(cls, caches: list[Any]) -> SparseNoPEKVCache | BatchSparseNoPEKVCache:
        lanes: list[Any] = []
        for c in caches:
            lanes.extend(_as_singleton_lanes(c))
        if len(lanes) == 1 and isinstance(lanes[0], SparseNoPEKVCache):
            return lanes[0]
        return BatchSparseNoPEKVCache(lanes)

    def extend(self, other: Any) -> BatchSparseNoPEKVCache:
        return BatchSparseNoPEKVCache([self, *_as_singleton_lanes(other)])

    @property
    def nbytes(self) -> int:
        local = 0 if self.keys is None else (
            self.keys[..., : self.offset, :].nbytes + self.values[..., : self.offset, :].nbytes
        )
        bank = (
            self.bank.k_packed.nbytes
            + self.bank.k_norms.nbytes
            + self.bank.v_packed.nbytes
            + self.bank.k_mean_q.nbytes
            + self.bank.k_mean_s.nbytes
            + self.bank.page_base.nbytes
            + self.bank.page_len.nbytes
        )
        return local + bank

    def attend_sparse(
        self,
        queries: mx.array,
        local_k: mx.array,
        local_v: mx.array,
        *,
        scale: float,
    ) -> mx.array:
        if self.bank.total_pages == 0:
            mask = "causal" if int(queries.shape[2]) > 1 else None
            return mx.fast.scaled_dot_product_attention(
                queries, local_k, local_v, scale=scale, mask=mask
            )
        scores = stage1_int8_page_scores(
            queries, self.bank.k_mean_q, self.bank.k_mean_s, scale=scale
        )
        sel_pages = select_sparse_pages(
            scores,
            top_k=self.top_k,
            verify_union_max_tq=self.verify_union_max_tq,
        )
        return stage2_sparse_rht_gqa_attention(
            queries,
            self.bank.k_packed,
            self.bank.k_norms,
            self.bank.v_packed,
            self.bank.page_base,
            self.bank.page_len,
            sel_pages,
            local_k,
            local_v,
            scale=scale,
        )


def _as_singleton_lanes(cache_obj: Any) -> list[Any]:
    """Flatten a singleton or batched KV cache layer into per-lane singleton caches."""
    if isinstance(cache_obj, BatchSparseNoPEKVCache):
        return list(cache_obj.lanes)
    if isinstance(cache_obj, SparseNoPEKVCache):
        return [cache_obj]
    offset = getattr(cache_obj, "offset", None)
    if isinstance(offset, mx.array) and hasattr(cache_obj, "extract"):
        return [cache_obj.extract(i) for i in range(int(offset.shape[0]))]
    return [cache_obj]


def _lane_nbytes(lane: Any) -> int:
    if isinstance(lane, SparseNoPEKVCache):
        return lane.nbytes
    nb = getattr(lane, "nbytes", None)
    if isinstance(nb, int):
        return nb
    if callable(nb):
        return int(nb())
    keys = getattr(lane, "keys", None)
    values = getattr(lane, "values", None)
    if keys is None or values is None:
        return 0
    off = getattr(lane, "offset", None)
    if isinstance(off, int):
        return int(keys[..., :off, :].nbytes + values[..., :off, :].nbytes)
    return int(keys.nbytes + values.nbytes)


def _collect_lane_arrays(lane: Any, out: list[mx.array]) -> None:
    st = getattr(lane, "state", None)
    if st is None:
        return
    if isinstance(st, mx.array):
        out.append(st)
        return
    if isinstance(st, (list, tuple)):
        for item in st:
            if isinstance(item, mx.array):
                out.append(item)


class BatchSparseNoPEKVCache:
    """Batched wrapper over per-lane ``SparseNoPEKVCache`` (and plain ``KVCache``) lanes."""

    def __init__(self, lanes: list[Any]):
        self.lanes: list[Any] = []
        self._pending_lengths: list[int] | None = None
        for lane in lanes:
            self.lanes.extend(_as_singleton_lanes(lane))

    @classmethod
    def merge(cls, caches: list[Any]) -> BatchSparseNoPEKVCache:
        return cls(list(caches))

    @property
    def offset(self) -> mx.array:
        return mx.array([int(lane.offset) for lane in self.lanes], dtype=mx.int32)

    @property
    def left_padding(self) -> mx.array:
        return mx.zeros((len(self.lanes),), dtype=mx.int32)

    @property
    def state(self) -> list[mx.array]:
        out: list[mx.array] = []
        for lane in self.lanes:
            _collect_lane_arrays(lane, out)
        return out

    def prepare(self, *, lengths: Sequence[int], right_padding: Sequence[int]) -> None:
        """Start a right-padded prefill of ``lengths[i]`` real tokens in lane ``i``.

        Lanes skip padding instead of trimming it in ``finalize``: page selection
        reduces over every query in a chunk, so padding would change real outputs.
        """
        self._pending_lengths = [int(n) for n in lengths]

    def finalize(self) -> None:
        """End the right-padded prefill started by ``prepare``."""
        self._pending_lengths = None

    def _real_widths(self, width: int) -> list[int]:
        if self._pending_lengths is None:
            return [width] * len(self.lanes)
        return [min(n, width) for n in self._pending_lengths]

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        for i, n in enumerate(self._real_widths(int(keys.shape[2]))):
            if n > 0:
                self.lanes[i].update_and_fetch(
                    keys[i : i + 1, :, :n], values[i : i + 1, :, :n]
                )
        return keys, values

    def attend_sparse(
        self,
        queries: mx.array,
        local_k: mx.array,
        local_v: mx.array,
        *,
        scale: float,
    ) -> mx.array:
        outs = []
        width = int(queries.shape[2])
        for i, n in enumerate(self._real_widths(width)):
            if n == 0:
                outs.append(mx.zeros_like(queries[i : i + 1]))
                continue
            lane = self.lanes[i]
            lk, lv = lane.state
            lane_queries = queries[i : i + 1, :, :n]
            if isinstance(lane, SparseNoPEKVCache):
                out = lane.attend_sparse(lane_queries, lk, lv, scale=scale)
            else:
                out = mx.fast.scaled_dot_product_attention(
                    lane_queries, lk, lv, scale=scale, mask="causal" if n > 1 else None
                )
            if n < width:
                out = mx.pad(out, [(0, 0), (0, 0), (0, width - n), (0, 0)])
            outs.append(out)
        if self._pending_lengths is not None:
            self._pending_lengths = [max(0, n - width) for n in self._pending_lengths]
        return mx.concatenate(outs, axis=0)

    def trim(self, n: int) -> int:
        return min((lane.trim(n) for lane in self.lanes), default=0)

    def trim_rows(self, counts: Sequence[int]) -> int:
        drops = [int(n) for n in counts]
        if not drops or len(drops) != len(self.lanes):
            return 0
        for lane, n in zip(self.lanes, drops):
            want = max(0, n)
            if lane.trim(want) != want:
                return 0
        return max(drops)

    def is_trimmable(self) -> bool:
        return all(
            (not hasattr(lane, "is_trimmable")) or lane.is_trimmable()
            for lane in self.lanes
        )

    def filter(self, keep: mx.array | list[int]) -> None:
        idxs = keep.tolist() if hasattr(keep, "tolist") else list(keep)
        self.lanes = [self.lanes[int(i)] for i in idxs]
        if self._pending_lengths is not None:
            self._pending_lengths = [self._pending_lengths[int(i)] for i in idxs]

    def extract(self, idx: int) -> Any:
        return self.lanes[int(idx)]

    def to_singleton(self) -> Any:
        if len(self.lanes) != 1:
            raise ValueError(f"Expected 1 lane for to_singleton, got {len(self.lanes)}")
        return self.lanes[0]

    def extend(self, other: Any) -> None:
        self.lanes.extend(_as_singleton_lanes(other))

    @property
    def nbytes(self) -> int:
        return sum(_lane_nbytes(lane) for lane in self.lanes)


def build_sparse_nope_layer_banks(
    segments: list[Any],
    active_indices: list[int],
    *,
    trim_last: int = 0,
    page_size: int = SPARSE_NOPE_PAGE_SIZE,
) -> dict[int, SparseNoPELayerBank]:
    """Assemble read-only per-layer sparse banks from content-addressed ``KVSegment``s."""
    last_idx = len(segments) - 1
    page_bases: list[int] = []
    page_lens: list[int] = []
    tok_cursor = 0
    seg_slices: list[tuple[Any, int, int]] = []
    for i, seg in enumerate(segments):
        trim = trim_last if i == last_idx else 0
        kept = max(0, int(seg.tokens) - trim)
        if kept <= 0:
            continue
        n_pages = (kept + page_size - 1) // page_size
        for p in range(n_pages):
            plen = min(page_size, kept - p * page_size)
            page_bases.append(tok_cursor + p * page_size)
            page_lens.append(plen)
        tok_cursor += kept
        seg_slices.append((seg, kept, n_pages))

    page_base_mx = mx.array(page_bases, dtype=mx.uint32)
    page_len_mx = mx.array(page_lens, dtype=mx.uint16)
    banks: dict[int, SparseNoPELayerBank] = {}

    for kv_idx in active_indices:
        kp_parts, kn_parts, vp_parts, kmq_parts, kms_parts = [], [], [], [], []
        for seg, kept, n_pages in seg_slices:
            qk, qv = seg.global_kv[kv_idx]
            kp, kn, kmq, kms = qk
            (vp,) = qv
            kp_parts.append(kp[0, :, :kept, :])
            kn_parts.append(kn[0, :, :kept, 0])
            vp_parts.append(vp[0, :, :kept, :])
            # If the final segment was trimmed mid-page, recompute its last page mean
            # is not needed for trim==0; for trim>0 slice valid pages cleanly.
            kmq_parts.append(kmq[0, :, :n_pages, :])
            kms_parts.append(kms[0, :, :n_pages, 0])
        if not kp_parts:
            banks[kv_idx] = SparseNoPELayerBank(
                k_packed=mx.zeros((2, 0, 48), dtype=mx.uint8),
                k_norms=mx.zeros((2, 0), dtype=mx.float16),
                v_packed=mx.zeros((2, 0, 32), dtype=mx.uint8),
                k_mean_q=mx.zeros((2, 0, 128), dtype=mx.int8),
                k_mean_s=mx.zeros((2, 0), dtype=mx.float16),
                page_base=page_base_mx,
                page_len=page_len_mx,
                total_tokens=0,
                total_pages=0,
            )
            continue
        k_packed = mx.concatenate(kp_parts, axis=1) if len(kp_parts) > 1 else kp_parts[0]
        k_norms = mx.concatenate(kn_parts, axis=1) if len(kn_parts) > 1 else kn_parts[0]
        v_packed = mx.concatenate(vp_parts, axis=1) if len(vp_parts) > 1 else vp_parts[0]
        k_mean_q = mx.concatenate(kmq_parts, axis=1) if len(kmq_parts) > 1 else kmq_parts[0]
        k_mean_s = mx.concatenate(kms_parts, axis=1) if len(kms_parts) > 1 else kms_parts[0]
        banks[kv_idx] = SparseNoPELayerBank(
            k_packed=k_packed,
            k_norms=k_norms,
            v_packed=v_packed,
            k_mean_q=k_mean_q,
            k_mean_s=k_mean_s,
            page_base=page_base_mx,
            page_len=page_len_mx,
            total_tokens=tok_cursor,
            total_pages=len(page_bases),
        )
    return banks
