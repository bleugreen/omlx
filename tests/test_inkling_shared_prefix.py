# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import mlx.core as mx
import pytest

from omlx.cache import inkling_rht_codec
from omlx.cache.inkling_segments import (
    _pack_tail_batches,
    clone_inkling_cache,
    make_pack_cache,
    make_shared_prefix_cache,
)
from omlx.custom_kernels.nax import is_nax_available
from omlx.patches import m5_gather_qmm_nax
from omlx.patches.inkling2 import cache as inkling_cache
from omlx.utils import nax_attention


@pytest.mark.parametrize("s_pre,q_len", [(17, 16), (256, 37), (271, 64), (1037, 19)])
def test_nax_banded_split_prefix_bit_exact(s_pre: int, q_len: int):
    if not nax_attention.banded_check_passed(mx.bfloat16):
        pytest.skip("NAX banded attention unavailable")
    b, h, hk, d, r = 4, 8, 4, 128, 128
    keys = mx.random.split(mx.random.key(s_pre * 100 + q_len), 7)
    q = (0.4 * mx.random.normal((b, h, q_len, d), key=keys[0])).astype(mx.bfloat16)
    k_pre = (0.4 * mx.random.normal((1, hk, s_pre, d), key=keys[1])).astype(mx.bfloat16)
    v_pre = (0.4 * mx.random.normal((1, hk, s_pre, d), key=keys[2])).astype(mx.bfloat16)
    k_tail = (0.4 * mx.random.normal((b, hk, q_len, d), key=keys[3])).astype(mx.bfloat16)
    v_tail = (0.4 * mx.random.normal((b, hk, q_len, d), key=keys[4])).astype(mx.bfloat16)
    rel = (0.3 * mx.random.normal((b, q_len, h, r), key=keys[5])).astype(mx.bfloat16)
    sink = (0.3 * mx.random.normal((b, q_len, h), key=keys[6])).astype(mx.bfloat16)
    scale = d**-0.5

    k_cat = mx.concatenate([mx.repeat(k_pre, b, axis=0), k_tail], axis=2)
    v_cat = mx.concatenate([mx.repeat(v_pre, b, axis=0), v_tail], axis=2)
    ref = nax_attention.nax_banded_sink_attention(q, k_cat, v_cat, rel, sink, scale=scale)
    got = nax_attention.nax_banded_sink_attention_split_prefix(
        q, k_pre, v_pre, k_tail, v_tail, rel, sink, scale=scale
    )
    mx.eval(ref, got)
    assert got is not None
    assert bool(mx.array_equal(ref, got).item())


@pytest.mark.parametrize("bits", [2, 3])
def test_low_bit_affine_sorted_gather_qmm_bit_exact(bits: int):
    if not is_nax_available():
        pytest.skip("NAX unavailable")
    e, n, k, n_toks = 16, 256, 256, 64
    m = n_toks * 4
    wx = (mx.random.normal((e, n, k), key=mx.random.key(bits)) * 0.02).astype(mx.bfloat16)
    wq, scales, biases = mx.quantize(wx, group_size=64, bits=bits, mode="affine")
    x = (mx.random.normal((n_toks, 1, k), key=mx.random.key(11)) * 0.2).astype(mx.bfloat16)
    inds = mx.sort(mx.random.randint(0, e, (m,), key=mx.random.key(13)).astype(mx.uint32))
    row_map = (mx.arange(m, dtype=mx.uint32) % n_toks).astype(mx.uint32)
    stock = m5_gather_qmm_nax._stock_gather_qmm()
    ref = stock(
        x[row_map],
        wq,
        scales,
        biases,
        rhs_indices=inds,
        transpose=True,
        group_size=64,
        bits=bits,
        mode="affine",
        sorted_indices=True,
    )
    got = m5_gather_qmm_nax.sorted_gather_qmm(
        x,
        wq,
        scales,
        biases,
        inds,
        group_size=64,
        bits=bits,
        mode="affine",
        row_map=row_map,
    )
    mx.eval(ref, got)
    assert got is not None
    assert bool(mx.array_equal(ref, got).item())


def test_pack_tail_batches_and_shared_prefix_cache():
    tails = [[0] * length for length in (64, 64, 192, 200, 5000)]
    order = sorted(range(len(tails)), key=lambda i: len(tails[i]))
    batches = _pack_tail_batches(tails, order, max_batch=64, token_budget=400)
    assert batches == [[0, 1], [2, 3], [4]]

    class _DummyKV:
        def __init__(self):
            self.keys = mx.zeros((1, 4, 64, 128), dtype=mx.bfloat16)
            self.values = mx.zeros((1, 4, 64, 128), dtype=mx.bfloat16)
            self.offset = 64

    sl = inkling_cache.ArraysCache(inkling_cache.SLOTS, window=1024)
    sl.cache[inkling_cache.KEYS] = mx.zeros((1, 4, 16, 128), dtype=mx.bfloat16)
    sl.cache[inkling_cache.VALUES] = mx.zeros((1, 4, 16, 128), dtype=mx.bfloat16)
    base = [_DummyKV(), sl]
    shared = make_shared_prefix_cache(base, batch_size=16)
    assert isinstance(shared[0], inkling_cache.SharedPrefixKVCache)
    assert shared[0].keys.shape[0] == 1
    assert isinstance(shared[1], inkling_cache.EphemeralSlidingCache)
    shared[1][inkling_cache.CONV] = mx.ones((16, 3, 128), dtype=mx.float32)
    assert shared[1].cache[inkling_cache.CONV] is None
    pack = make_pack_cache(base, batch_size=4)
    assert pack[0].keys.shape[0] == 4
    assert isinstance(pack[1], inkling_cache.EphemeralSlidingCache)
    assert clone_inkling_cache(base, batch_size=2)[0].keys.shape[0] == 2


@pytest.mark.parametrize("bits,unit_rms,chained", [(3, False, False), (2, True, False), (2, False, True)])
def test_fused_rht_pack_matches_reference(bits: int, unit_rms: bool, chained: bool):
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU unavailable")
    k0, k1 = mx.random.split(mx.random.key(bits * 10 + int(chained)), 2)
    x = (0.5 * mx.random.normal((2, 4, 37, 128), key=k0)).astype(mx.bfloat16)
    prev = (0.5 * mx.random.normal((2, 4, 37, 128), key=k1)).astype(mx.bfloat16) if chained else None
    got = inkling_rht_codec._pack_rht_tensor(x, bits, unit_rms=unit_rms, prev=prev)

    # Exact MLX reference on bfloat16 inputs (matching bf16 residual cast)
    xf = x.astype(mx.float32)
    alpha = None
    if prev is not None:
        kp = prev.astype(mx.float32)
        alpha = (
            mx.sum(xf * kp, axis=-1, keepdims=True)
            / (mx.sum(kp * kp, axis=-1, keepdims=True) + 1e-8)
        ).astype(mx.float16)
        xf = (xf - alpha.astype(mx.float32) * kp).astype(mx.bfloat16).astype(mx.float32)
    if unit_rms:
        norm = None
        u = xf
    else:
        norm = mx.sqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-8).astype(mx.float16)
        u = xf / norm.astype(mx.float32)
    sign_f32, _ = inkling_rht_codec._sign_vectors(128)
    rot = mx.hadamard_transform(u * sign_f32)
    lut = inkling_rht_codec._LM_MAP[bits]
    th = 0.5 * (lut[:-1] + lut[1:])
    idx = mx.sum(rot[..., None] > th, axis=-1).astype(mx.uint8)
    ref_packed = inkling_rht_codec._pack_indices_bytes(idx, bits)
    ref = (ref_packed,) if unit_rms else ((ref_packed, norm, alpha) if chained else (ref_packed, norm))

    mx.eval(got, ref)
    assert len(got) == len(ref)
    for g, r in zip(got, ref, strict=True):
        if g.dtype == mx.uint8:
            assert float(mx.mean(g == r).item()) > 0.999
        else:
            assert float(mx.abs(g.astype(mx.float32) - r.astype(mx.float32)).max().item()) <= 2e-3
    rec = inkling_rht_codec._unpack_rht_tensor(
        got[0],
        bits,
        norms=None if unit_rms else got[1],
        prev=prev,
        alphas=got[2] if chained else None,
        out_dtype=mx.bfloat16,
    )
    mx.eval(rec)
    assert rec.shape == x.shape

