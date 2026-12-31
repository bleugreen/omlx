# SPDX-License-Identifier: Apache-2.0
"""Tests for float16 RHT Metal kernels and 9-layer L19-L51 sparse NoPE segments."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.generate import BatchGenerator, PromptProcessingBatch
from mlx_vlm.models.cache import KVCache, RotatingKVCache

from omlx.cache import inkling_rht_codec as rc
from omlx.cache import sparse_nope as sn
from omlx.cache.kv_segments import (
    CODEC_RHT_LM_K3V2,
    CODEC_SPARSE_NOPE_K3V2,
    KVSegmentStore,
    SPARSE_NOPE_DEFAULT_TOP_K,
    SPARSE_NOPE_SKIP_EARLY,
    BatchSparseNoPEKVCache,
    SparseNoPEKVCache,
)
from omlx.scheduler import _patched_extend_cache, _patched_merge_caches


def _reference_page_mean_int8(k_raw: mx.array) -> tuple[np.ndarray, np.ndarray]:
    knp = np.asarray(k_raw.astype(mx.float32).tolist(), dtype=np.float32)
    b, h_kv, seq_len, dim = knp.shape
    n_pages = (seq_len + 63) // 64
    q_ref = np.zeros((b, h_kv, n_pages, dim), dtype=np.int8)
    s_ref = np.zeros((b, h_kv, n_pages, 1), dtype=np.float16)
    for p in range(n_pages):
        seg = knp[:, :, p * 64 : min((p + 1) * 64, seq_len), :]
        mean = seg.mean(axis=2)
        sc = np.maximum(np.max(np.abs(mean), axis=-1, keepdims=True) / 127.0, 1e-7).astype(np.float16)
        s_ref[:, :, p, :] = sc
        q_ref[:, :, p, :] = np.clip(np.rint(mean / sc.astype(np.float32)), -127, 127).astype(np.int8)
    return q_ref, s_ref


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits,unit_rms", [(3, False), (2, True), (2, False)])
def test_rht_metal_pack_unpack_direct8_bf16_and_fp16(dtype, bits, unit_rms, monkeypatch):
    mx.random.seed(123)
    x = mx.random.normal((1, 2, 130, 128)).astype(dtype)
    sink = mx.random.normal((1, 2, 16, 128)).astype(dtype)
    prev = mx.random.normal((1, 2, 130, 128)).astype(dtype) if (bits == 2 and not unit_rms) else None
    prev_full = mx.concatenate([sink, prev], axis=2) if prev is not None else None

    p_metal = rc._pack_rht_tensor(x, bits, unit_rms=unit_rms, prev=prev)
    u_metal = rc._unpack_rht_tensor(
        p_metal[0],
        bits,
        sink=sink,
        norms=p_metal[1] if not unit_rms else None,
        prev=prev_full,
        alphas=p_metal[2] if len(p_metal) == 3 else None,
        out_dtype=dtype,
    )
    p1 = [a[:, :, :64, :] for a in p_metal]
    p2 = [a[:, :, 64:, :] for a in p_metal]
    d8 = rc._unpack_rht_direct_parts(
        [p1[0], p2[0]],
        bits,
        sink=sink,
        lut=rc._LM_MAP[bits],
        n_parts=[p1[1], p2[1]] if not unit_rms else None,
        prev=prev_full,
        a_parts=[p1[2], p2[2]] if len(p_metal) == 3 else None,
        out_dtype=dtype,
    )

    monkeypatch.setattr(rc, "_is_metal_gpu", lambda: False)
    p_mlx = rc._pack_rht_tensor(x, bits, unit_rms=unit_rms, prev=prev)
    u_mlx = rc._unpack_rht_tensor(
        p_metal[0],
        bits,
        sink=sink,
        norms=p_metal[1] if not unit_rms else None,
        prev=prev_full,
        alphas=p_metal[2] if len(p_metal) == 3 else None,
        out_dtype=dtype,
    )
    mx.eval(u_metal, d8, u_mlx, p_metal[0], p_mlx[0])

    assert u_metal.dtype == dtype and d8.dtype == dtype
    assert float(mx.max(mx.abs(u_metal.astype(mx.float32) - d8.astype(mx.float32)))) == 0.0
    tol = 0.02 if dtype == mx.bfloat16 else 0.005
    assert float(mx.max(mx.abs(u_metal.astype(mx.float32) - u_mlx.astype(mx.float32)))) < tol
    # Packed byte match rate between Metal and pure-MLX fallback (>99.9% identical)
    same = float(mx.mean((p_metal[0] == p_mlx[0]).astype(mx.float32)))
    assert same > 0.999


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("seq_len", [1, 17, 63, 64, 65, 195])
def test_page_mean_int8_matches_reference_contract(dtype, seq_len):
    mx.random.seed(seq_len)
    k_raw = mx.random.normal((1, 2, seq_len, 128)).astype(dtype)
    q_m, s_m = sn.compute_page_mean_int8(k_raw)
    mx.eval(q_m, s_m)
    q_ref, s_ref = _reference_page_mean_int8(k_raw)
    assert q_m.dtype == mx.int8 and s_m.dtype == mx.float16
    assert np.max(np.abs(np.asarray(s_m.tolist(), dtype=np.float32) - s_ref.astype(np.float32))) == 0.0
    assert np.max(np.abs(np.asarray(q_m.tolist(), dtype=np.int32) - q_ref.astype(np.int32))) <= 1


@pytest.mark.parametrize("t_q", [1, 8, 23])
def test_stage1_int8_page_scores_and_dflash_union(t_q):
    mx.random.seed(t_q)
    q = mx.random.normal((1, 32, t_q, 128)).astype(mx.float16)
    kmq = mx.random.randint(-127, 128, (2, 311, 128)).astype(mx.int8)
    kms = (mx.abs(mx.random.normal((2, 311))) * 0.05 + 1e-4).astype(mx.float16)
    scale = 128**-0.5
    sc = sn.stage1_int8_page_scores(q, kmq, kms, scale=scale)
    q_mean = mx.mean(q.reshape(2, 16, t_q, 128).astype(mx.float32), axis=1) * scale
    ref = mx.matmul(q_mean, (kmq.astype(mx.float32) * kms[:, :, None].astype(mx.float32)).swapaxes(-1, -2))
    mx.eval(sc, ref)
    assert float(mx.max(mx.abs(sc - ref))) < 1e-4

    sel = sn.select_sparse_pages(sc, top_k=32)
    mx.eval(sel)
    sel_np = np.asarray(sel.tolist(), dtype=np.int32)
    sc_np = np.asarray(ref.tolist(), dtype=np.float32)
    if t_q == 1:
        assert sel_np.shape == (2, 32)
        for h in range(2):
            assert set(sel_np[h].tolist()) == set(np.argsort(-sc_np[h, 0])[:32].tolist())
    elif t_q <= sn.SPARSE_NOPE_VERIFY_UNION_MAX_TQ:
        assert sel_np.shape == (2, t_q * 32)
        for h in range(2):
            valid = sel_np[h][sel_np[h] >= 0]
            assert len(valid) == len(set(valid.tolist()))
            expected = set()
            for t in range(t_q):
                expected.update(np.argsort(-sc_np[h, t])[:32].tolist())
            assert set(valid.tolist()) == expected
    else:
        assert sel_np.shape == (2, 32)
        for h in range(2):
            assert set(sel_np[h].tolist()) == set(np.argsort(-sc_np[h].max(axis=0))[:32].tolist())


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("t_q", [1, 8, 25])
def test_stage2_sparse_rht_gqa_attention_parity(dtype, t_q):
    file_lens = [130, 17, 64, 95]
    page_bases, page_lens = [], []
    cur = 0
    for fl in file_lens:
        for p in range((fl + 63) // 64):
            page_bases.append(cur + p * 64)
            page_lens.append(min(64, fl - p * 64))
        cur += fl
    pb = mx.array(page_bases, dtype=mx.uint32)
    pl = mx.array(page_lens, dtype=mx.uint16)

    mx.random.seed(99 + t_q)
    k_raw = mx.random.normal((1, 2, cur, 128)).astype(dtype)
    v_raw = mx.random.normal((1, 2, cur, 128)).astype(dtype)
    kp, kn = rc._pack_rht_tensor(k_raw, 3, unit_rms=False)
    (vp,) = rc._pack_rht_tensor(v_raw, 2, unit_rms=True)
    k_unp = rc._unpack_rht_tensor(kp, 3, norms=kn, lut=rc._LM_3_K_DEBIAS, out_dtype=dtype)[0]
    v_unp = rc._unpack_rht_tensor(vp, 2, lut=rc._LM_2_V_RMS, out_dtype=dtype)[0]

    l_loc = 19 + t_q
    q = mx.random.normal((1, 32, t_q, 128)).astype(dtype)
    loc_k = mx.random.normal((1, 2, l_loc, 128)).astype(dtype)
    loc_v = mx.random.normal((1, 2, l_loc, 128)).astype(dtype)
    sel = mx.array([[0, 2, -1, 4, 6, -1], [1, -1, 3, 5, -1, 2]], dtype=mx.int32)

    out_m = sn.stage2_sparse_rht_gqa_attention(
        q, kp[0], kn[0, :, :, 0], vp[0], pb, pl, sel, loc_k, loc_v, scale=128**-0.5
    )
    outs_ref = []
    sel_np = np.asarray(sel.tolist())
    q_causal_start = l_loc - t_q
    for h in range(2):
        tids = []
        for pid in sel_np[h]:
            if pid >= 0:
                tids.extend(range(page_bases[pid], page_bases[pid] + page_lens[pid]))
        kh = mx.concatenate([k_unp[h : h + 1, mx.array(tids)], loc_k[0, h : h + 1]], axis=1)[None].astype(mx.float32)
        vh = mx.concatenate([v_unp[h : h + 1, mx.array(tids)], loc_v[0, h : h + 1]], axis=1)[None].astype(mx.float32)
        qh = q[:, h * 16 : (h + 1) * 16].astype(mx.float32)
        m_pre = mx.ones((1, 1, t_q, len(tids) + q_causal_start), dtype=mx.bool_)
        m_loc = (mx.arange(t_q)[None, :] <= mx.arange(t_q)[:, None])[None, None]
        mask = mx.concatenate([m_pre, m_loc], axis=-1) if t_q > 1 else None
        outs_ref.append(mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=128**-0.5, mask=mask))
    out_ref = mx.concatenate(outs_ref, axis=1).astype(dtype)
    mx.eval(out_m, out_ref)

    tol = 0.02 if dtype == mx.bfloat16 else 0.005
    assert out_m.dtype == dtype
    assert float(mx.max(mx.abs(out_m.astype(mx.float32) - out_ref.astype(mx.float32)))) < tol


class _FakeTokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [3 + (ord(c) % 60) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids)


class _FakeGlimmerLayer(nn.Module):
    def __init__(self, layer_idx: int, is_sliding: bool, dtype: mx.Dtype):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = is_sliding
        self.self_attn = SimpleNamespace(use_rope=is_sliding)
        self.dtype = dtype

    def __call__(self, x: mx.array, cache: object) -> mx.array:
        b, t, _ = x.shape
        # Deterministic Q, K, V projections of shape [b, 32/2, t, 128]
        q = mx.broadcast_to(x[:, None, :, :], (b, 32, t, 128)).astype(self.dtype)
        k = mx.broadcast_to(x[:, None, :, :] * (0.5 + 0.01 * self.layer_idx), (b, 2, t, 128)).astype(self.dtype)
        v = mx.broadcast_to(x[:, None, :, :] * (0.25 + 0.01 * self.layer_idx), (b, 2, t, 128)).astype(self.dtype)
        k, v = cache.update_and_fetch(k, v)
        if hasattr(cache, "attend_sparse"):
            out = cache.attend_sparse(q, k, v, scale=128**-0.5)
        else:
            mask = "causal" if t > 1 else None
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask=mask)
        return mx.mean(out, axis=1)


class _FakeGlimmerModel(nn.Module):
    model_type = "muse_glimmer"

    def __init__(self, num_layers: int = 52, dtype: mx.Dtype = mx.float16):
        super().__init__()
        self.dtype = dtype
        self.args = SimpleNamespace(model_type="muse_glimmer", sliding_window=2048)
        self.embed = nn.Embedding(64, 128)
        self.layers = [
            _FakeGlimmerLayer(i, is_sliding=((num_layers - 1 - i) % 4 != 0), dtype=dtype)
            for i in range(num_layers)
        ]
        self.lm_head = nn.Linear(128, 64, bias=False)
        self.model = self._run_body

    def _run_body(self, tokens: mx.array, cache: list) -> mx.array:
        x = self.embed(tokens).astype(self.dtype)
        for layer, c in zip(self.layers, cache):
            x = layer(x, c)
        return x

    def __call__(self, tokens: mx.array, cache: list) -> mx.array:
        return self.lm_head(self._run_body(tokens, cache))

    def make_cache(self) -> list:
        return [
            RotatingKVCache(max_size=2048) if l.is_sliding else KVCache()
            for l in self.layers
        ]


def test_kv_segment_store_sparse_nope_9layer_l19_l51_and_disk_roundtrip(tmp_path: Path):
    mx.random.seed(0)
    model = _FakeGlimmerModel(num_layers=52, dtype=mx.float16)
    tok = _FakeTokenizer()
    store = KVSegmentStore(
        max_bytes=256 * 1024**2,
        disk_dir=tmp_path / "segs",
        codec=CODEC_SPARSE_NOPE_K3V2,
        sparse_top_k=4,
    )

    items = [
        ("src/a.py", "def alpha():\n    return 1\n" * 8),
        ("src/b.py", "def beta():\n    return 2\n" * 3),
        ("src/c.py", "def gamma():\n    return 3\n" * 6),
    ]
    built = store.build_segments(model, tok, "glimmer-test", items, codec=CODEC_SPARSE_NOPE_K3V2)
    assert all(created for _, created in built)
    expected_layers = [19, 23, 27, 31, 35, 39, 43, 47, 51]
    for seg, _ in built:
        assert sorted(seg.global_kv.keys()) == expected_layers
        expected_pages = (seg.tokens + 63) // 64
        for kv_idx in expected_layers:
            qk, qv = seg.global_kv[kv_idx]
            assert len(qk) == 4 and len(qv) == 1
            kp, kn, kmq, kms = qk
            assert kp.shape == (1, 2, seg.tokens, 48)
            assert kn.shape == (1, 2, seg.tokens, 1)
            assert kmq.shape == (1, 2, expected_pages, 128) and kmq.dtype == mx.int8
            assert kms.shape == (1, 2, expected_pages, 1) and kms.dtype == mx.float16
            assert qv[0].shape == (1, 2, seg.tokens, 32)

    # Single build_segment matches batched build_segments bit-for-bit on a fresh store
    store_single = KVSegmentStore(max_bytes=256 * 1024**2, codec=CODEC_SPARSE_NOPE_K3V2)
    seg_a_single, _ = store_single.build_segment(
        model, tok, "glimmer-test", items[0][0], items[0][1], codec=CODEC_SPARSE_NOPE_K3V2
    )
    seg_a_batch = built[0][0]
    assert seg_a_single.segment_id == seg_a_batch.segment_id
    for kv_idx in expected_layers:
        for a, b in zip(seg_a_single.global_kv[kv_idx][0], seg_a_batch.global_kv[kv_idx][0]):
            assert bool(mx.all(a == b))

    # Reload from SSD disk store (O(1) per-file content-addressed reload)
    store2 = KVSegmentStore(
        max_bytes=256 * 1024**2,
        disk_dir=tmp_path / "segs",
        codec=CODEC_SPARSE_NOPE_K3V2,
        sparse_top_k=4,
    )
    seg_ids = [seg.segment_id for seg, _ in built]
    assert store2.missing_segments("glimmer-test", seg_ids) == []

    # Assemble cache: L3..L15 stay plain local KVCache, L19..L51 are SparseNoPEKVCache
    cache, reprefill, total_toks, reused_toks, _, _ = store2.assemble_cache(
        model, tok, "glimmer-test", seg_ids, sparse_top_k=3
    )
    assert reprefill == []
    assert reused_toks == total_toks
    for early_idx in (3, 7, 11, 15):
        assert isinstance(cache[early_idx], KVCache)
        assert not isinstance(cache[early_idx], SparseNoPEKVCache)
    for active_idx in expected_layers:
        assert isinstance(cache[active_idx], SparseNoPEKVCache)
        assert cache[active_idx].top_k == 3
        assert cache[active_idx].bank.total_tokens == sum(seg.tokens for seg, _ in built)

    # Verify DFlash-2 8-token verify + trim(5) rollback + decode step
    init_offset = cache[19].offset
    logits8 = model(mx.array([[5, 6, 7, 8, 9, 10, 11, 12]], dtype=mx.int32), cache=cache)
    mx.eval(logits8)
    assert logits8.shape == (1, 8, 64)
    assert cache[19].offset == init_offset + 8
    for c in cache:
        if hasattr(c, "trim"):
            c.trim(5)
    assert cache[19].offset == init_offset + 3
    logits1 = model(mx.array([[13]], dtype=mx.int32), cache=cache)
    mx.eval(logits1)
    assert logits1.shape == (1, 1, 64) and cache[19].offset == init_offset + 4

    # Verify Scheduler batch merge/filter/extract/to_singleton on SparseNoPEKVCache
    c_a = cache[19].clone()
    c_b = cache[19].clone()
    batched = SparseNoPEKVCache.merge([c_a, c_b])
    assert isinstance(batched, BatchSparseNoPEKVCache)
    assert batched.offset.tolist() == [init_offset + 4, init_offset + 4]
    batched.filter([1])
    single = batched.to_singleton()
    assert isinstance(single, SparseNoPEKVCache)


def test_batch_sparse_nope_trim_rows_ragged():
    """Verify BatchSparseNoPEKVCache.trim_rows handles concurrent ragged DFlash rollbacks."""
    mx.random.seed(99)
    k = mx.random.normal((1, 2, 128, 128)).astype(mx.float16)
    v = mx.random.normal((1, 2, 128, 128)).astype(mx.float16)
    kp, kn = rc._pack_rht_tensor(k, 3, unit_rms=False)
    (vp,) = rc._pack_rht_tensor(v, 2, unit_rms=True)
    kmq, kms = sn.compute_page_mean_int8(k)
    mx.eval(kp, kn, vp, kmq, kms)
    bank = sn.SparseNoPELayerBank(
        k_packed=kp[0],
        k_norms=kn[0, :, :, 0],
        v_packed=vp[0],
        k_mean_q=kmq[0],
        k_mean_s=kms[0, :, :, 0],
        page_base=mx.array([0, 64], dtype=mx.uint32),
        page_len=mx.array([64, 64], dtype=mx.uint16),
        total_tokens=128,
        total_pages=2,
    )
    sink_k = mx.random.normal((1, 2, 10, 128)).astype(mx.float16)
    sink_v = mx.random.normal((1, 2, 10, 128)).astype(mx.float16)
    mx.eval(sink_k, sink_v)

    lanes = [SparseNoPEKVCache(bank, sink_k, sink_v, top_k=2) for _ in range(3)]
    batched = BatchSparseNoPEKVCache(lanes)
    upd_k = mx.random.normal((3, 2, 8, 128)).astype(mx.float16)
    upd_v = mx.random.normal((3, 2, 8, 128)).astype(mx.float16)
    batched.update_and_fetch(upd_k, upd_v)
    assert batched.offset.tolist() == [18, 18, 18]

    # Ragged rollback: lane 0 drops 5, lane 1 drops 0, lane 2 drops 2 -> returns max(drops) == 5
    assert batched.trim_rows([5, 0, 2]) == 5
    assert batched.offset.tolist() == [13, 18, 16]

    # Mismatched count length or over-trim fails cleanly (returns 0 != max(drops))
    assert batched.trim_rows([1, 1]) == 0
    assert batched.trim_rows([999, 0, 0]) == 0

    # Singleton SparseNoPEKVCache.trim_rows
    solo = SparseNoPEKVCache(bank, sink_k, sink_v, top_k=2)
    assert solo.trim_rows([3]) == 3
    assert solo.offset == 7
    assert solo.trim_rows([1, 2]) == 0


def test_assemble_cache_sparse_nope_cross_thread_eval(tmp_path):
    """Ensure assemble_cache leaves zero unevaluated arrays across executor->scheduler threads."""
    from concurrent.futures import ThreadPoolExecutor

    mx.random.seed(123)
    model = _FakeGlimmerModel(num_layers=52, dtype=mx.float16)
    mx.eval(model.parameters())
    tok = _FakeTokenizer()
    store = KVSegmentStore(
        max_bytes=256 * 1024**2,
        disk_dir=tmp_path / "segs",
        codec=CODEC_SPARSE_NOPE_K3V2,
        sparse_top_k=3,
    )

    def _pack_and_mount():
        seg, _ = store.build_segment(
            model,
            tok,
            "glimmer-thread",
            "src/mod.rs",
            "fn thread_safe() -> usize { 42 }\n" * 6,
            codec=CODEC_SPARSE_NOPE_K3V2,
        )
        return store.assemble_cache(
            model, tok, "glimmer-thread", [seg.segment_id], sparse_top_k=2
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        cache, _, _, _, _, _ = pool.submit(_pack_and_mount).result()

    # Running model forward on a different thread (main thread) must succeed without
    # `There is no Stream(gpu, N) in current thread` on either L3..L15 or L19..L51.
    out = model(mx.array([[5, 6, 7]], dtype=mx.int32), cache=cache)
    mx.eval(out)
    assert out.shape == (1, 3, 64)

    # Also verify separators=True rejects sparse_nope_k3v2 cleanly instead of KeyError
    seg_id = next(iter(store._segments))
    with pytest.raises(ValueError, match="separators=True"):
        store.assemble_cache(
            model, tok, "glimmer-thread", [seg_id], separators=True
        )


def test_checkpoint_fingerprint_and_canonical_digest_parity(tmp_path):
    """Verify checkpoint_fingerprint and canonical path hashing match across Studio & Spark."""
    import json
    from omlx.cache import cuda_segment_server as css
    from omlx.cache.inkling_segments import (
        _segment_digest,
        compute_checkpoint_fingerprint,
    )

    ckpt_dir = tmp_path / "model"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "muse_glimmer",
                "quantization": {"bits": 4, "group_size": 64},
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (ckpt_dir / "tokenizer.json").write_text('{"version":"1.0","vocab":{}}', encoding="utf-8")
    mx.save_safetensors(
        str(ckpt_dir / "model-00001-of-00001.safetensors"),
        {"w": mx.zeros((64, 64), dtype=mx.float16)},
    )

    fp_studio = compute_checkpoint_fingerprint(ckpt_dir)
    fp_spark = css.compute_checkpoint_fingerprint(ckpt_dir)
    assert len(fp_studio) == 64
    assert fp_studio == fp_spark

    # Canonical path normalization + parity with cuda_segment_server.segment_digest
    d1 = _segment_digest(
        "glimmer",
        "inkling-file-v1",
        "./src//sub/../main.rs",
        "fn main() {}",
        CODEC_SPARSE_NOPE_K3V2,
        checkpoint_fingerprint=fp_studio,
    )
    d2 = css.segment_digest(
        "glimmer",
        "inkling-file-v1",
        "src/main.rs",
        "fn main() {}",
        css.CODEC_SPARSE_NOPE_K3V2,
        checkpoint_fingerprint=fp_spark,
    )
    assert d1 == d2

    # Changing fp16_activations changes fingerprint
    fp_fp16 = compute_checkpoint_fingerprint(ckpt_dir, fp16_activations=True)
    assert fp_fp16 != fp_studio

    # Changing weight values with IDENTICAL shape/size/header (e.g. LoRA merge) changes fingerprint
    mx.save_safetensors(
        str(ckpt_dir / "model-00001-of-00001.safetensors"),
        {"w": mx.ones((64, 64), dtype=mx.float16)},
    )
    fp_lora = compute_checkpoint_fingerprint(ckpt_dir)
    assert fp_lora != fp_studio

    # Changing tokenizer changes fingerprint
    (ckpt_dir / "tokenizer.json").write_text('{"version":"1.1","vocab":{}}', encoding="utf-8")
    fp_tok = compute_checkpoint_fingerprint(ckpt_dir)
    assert fp_tok != fp_lora

    # Changing quant_spec changes fingerprint
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "muse_glimmer",
                "quantization": {"bits": 3, "group_size": 64},
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    fp_quant = compute_checkpoint_fingerprint(ckpt_dir)
    assert fp_quant != fp_tok


def test_cuda_segment_server_sparse_nope_codec_parity():
    """Verify Spark cuda_segment_server packs sparse_nope_k3v2 bit-identically to oMLX."""
    from omlx.cache import cuda_segment_server as css

    assert css.CODEC_SPARSE_NOPE_K3V2 in css._SUPPORTED_CODECS
    assert css._CODEC_VERSIONS[css.CODEC_SPARSE_NOPE_K3V2] == 6

    global_indices = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]
    assert css._active_sparse_nope_indices(global_indices) == [
        19, 23, 27, 31, 35, 39, 43, 47, 51
    ]

    mx.random.seed(2026)
    k = mx.random.normal((1, 2, 137, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 137, 128)).astype(mx.bfloat16)
    mx.eval(k, v)

    qk_cuda, qv_cuda = css._pack_kv(k, v, css.CODEC_SPARSE_NOPE_K3V2)
    kp_ref, kn_ref = rc._pack_rht_tensor(k, 3, unit_rms=False)
    kmq_ref, kms_ref = sn.compute_page_mean_int8(k)
    (vp_ref,) = rc._pack_rht_tensor(v, 2, unit_rms=True)
    mx.eval(*qk_cuda, *qv_cuda, kp_ref, kn_ref, kmq_ref, kms_ref, vp_ref)

    assert len(qk_cuda) == 4 and len(qv_cuda) == 1
    assert bool(mx.all(qk_cuda[0] == kp_ref))
    assert bool(mx.all(qk_cuda[1] == kn_ref))
    assert bool(mx.all(qk_cuda[2] == kmq_ref))
    assert bool(mx.all(qk_cuda[3] == kms_ref))
    assert bool(mx.all(qv_cuda[0] == vp_ref))


def test_scheduler_concurrent_sparse_plus_sparse_and_mixed_rht_batches(tmp_path):
    """Regression test for concurrent sparse+sparse, sparse+rht_lm, and rht_lm+sparse batches."""
    mx.random.seed(77)
    model = _FakeGlimmerModel(num_layers=52, dtype=mx.float16)
    mx.eval(model.parameters())
    tok = _FakeTokenizer()
    store = KVSegmentStore(
        max_bytes=256 * 1024**2,
        disk_dir=tmp_path / "segs",
        codec=CODEC_SPARSE_NOPE_K3V2,
        sparse_top_k=3,
    )

    seg_sp1, _ = store.build_segment(
        model, tok, "glimmer", "src/a.rs", "fn alpha() -> i32 { 1 }\n" * 6, codec=CODEC_SPARSE_NOPE_K3V2
    )
    seg_sp2, _ = store.build_segment(
        model, tok, "glimmer", "src/b.rs", "fn beta() -> i32 { 2 }\n" * 6, codec=CODEC_SPARSE_NOPE_K3V2
    )
    seg_rht, _ = store.build_segment(
        model, tok, "glimmer", "src/c.rs", "fn gamma() -> i32 { 3 }\n" * 6, codec=CODEC_RHT_LM_K3V2
    )

    # 1. Concurrent sparse + sparse via real scheduler _patched_extend_cache (exercises layer.nbytes property!)
    c_sp1, *_ = store.assemble_cache(model, tok, "glimmer", [seg_sp1.segment_id], sparse_top_k=2)
    c_sp2, *_ = store.assemble_cache(model, tok, "glimmer", [seg_sp2.segment_id], sparse_top_k=2)
    assert isinstance(c_sp1[19].nbytes, int) and c_sp1[19].nbytes > 0

    c_sp1_ref = [c.clone() if hasattr(c, "clone") else c for c in c_sp1]
    # Fresh references for solo logit parity
    solo_sp1, *_ = store.assemble_cache(model, tok, "glimmer", [seg_sp1.segment_id], sparse_top_k=2)
    solo_sp2, *_ = store.assemble_cache(model, tok, "glimmer", [seg_sp2.segment_id], sparse_top_k=2)

    ext_ss = _patched_extend_cache(c_sp1, c_sp2)
    assert isinstance(ext_ss[19], BatchSparseNoPEKVCache)
    assert isinstance(ext_ss[19].nbytes, int) and ext_ss[19].nbytes > 0

    step_toks = mx.array([[5, 6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18, 19, 20]], dtype=mx.int32)
    out_ss = model(step_toks, cache=ext_ss)
    out_s1 = model(step_toks[0:1], cache=solo_sp1)
    out_s2 = model(step_toks[1:2], cache=solo_sp2)
    mx.eval(out_ss, out_s1, out_s2)
    assert float(mx.max(mx.abs(out_ss[0:1].astype(mx.float32) - out_s1.astype(mx.float32))).item()) < 1e-2
    assert float(mx.max(mx.abs(out_ss[1:2].astype(mx.float32) - out_s2.astype(mx.float32))).item()) < 1e-2

    # Ragged DFlash rollback on active BatchSparseNoPEKVCache
    assert ext_ss[19].trim_rows([5, 2]) == 5

    # 2. Concurrent sparse + rht_lm (both extend orders + merge!)
    for order in ("sparse_first", "rht_first", "merge_rht_first"):
        ca, *_ = store.assemble_cache(model, tok, "glimmer", [seg_sp1.segment_id], sparse_top_k=2)
        cb, *_ = store.assemble_cache(model, tok, "glimmer", [seg_rht.segment_id])
        solo_a, *_ = store.assemble_cache(model, tok, "glimmer", [seg_sp1.segment_id], sparse_top_k=2)
        solo_b, *_ = store.assemble_cache(model, tok, "glimmer", [seg_rht.segment_id])

        if order == "sparse_first":
            batched = _patched_extend_cache(ca, cb)
            t_in = mx.array([[5, 6, 7], [8, 9, 10]], dtype=mx.int32)
            out_b = model(t_in, cache=batched)
            out_0 = model(t_in[0:1], cache=solo_a)
            out_1 = model(t_in[1:2], cache=solo_b)
            assert isinstance(batched[19].extract(0), SparseNoPEKVCache)
            assert isinstance(batched[19].extract(1), KVCache)
        elif order == "rht_first":
            batched = _patched_extend_cache(cb, ca)
            t_in = mx.array([[8, 9, 10], [5, 6, 7]], dtype=mx.int32)
            out_b = model(t_in, cache=batched)
            out_0 = model(t_in[0:1], cache=solo_b)
            out_1 = model(t_in[1:2], cache=solo_a)
            assert isinstance(batched[19].extract(0), KVCache)
            assert isinstance(batched[19].extract(1), SparseNoPEKVCache)
        else:
            batched = _patched_merge_caches([cb, ca])
            t_in = mx.array([[8, 9, 10], [5, 6, 7]], dtype=mx.int32)
            out_b = model(t_in, cache=batched)
            out_0 = model(t_in[0:1], cache=solo_b)
            out_1 = model(t_in[1:2], cache=solo_a)
            assert isinstance(batched[19].extract(0), KVCache)
            assert isinstance(batched[19].extract(1), SparseNoPEKVCache)

        assert isinstance(batched[19], BatchSparseNoPEKVCache)
        assert isinstance(batched[19].nbytes, int)
        mx.eval(out_b, out_0, out_1)
        assert float(mx.max(mx.abs(out_b[0:1].astype(mx.float32) - out_0.astype(mx.float32))).item()) < 1e-2
        assert float(mx.max(mx.abs(out_b[1:2].astype(mx.float32) - out_1.astype(mx.float32))).item()) < 1e-2
        assert batched[19].trim_rows([2, 1]) == 2
        batched[19].filter([1])
        solo_extracted = batched[19].to_singleton()
        assert solo_extracted is not None


_SHORT_PROMPT = [5, 9, 3, 7, 11, 2, 8, 4, 6, 10, 12, 13]
_LONG_PROMPT = [(i * 7) % 60 + 1 for i in range(45)]


@pytest.fixture(scope="module")
def many_page_mounts():
    """Mount factory whose banks hold far more pages than ``top_k`` can select."""
    mx.random.seed(77)
    model = _FakeGlimmerModel(num_layers=52, dtype=mx.float16)
    mx.eval(model.parameters())
    tok = _FakeTokenizer()
    store = KVSegmentStore(max_bytes=256 * 1024**2, codec=CODEC_SPARSE_NOPE_K3V2)
    segment_ids = {}
    for name, codec in (
        ("sparse_a", CODEC_SPARSE_NOPE_K3V2),
        ("sparse_b", CODEC_SPARSE_NOPE_K3V2),
        ("rht", CODEC_RHT_LM_K3V2),
    ):
        text = f"def {name}(): return 1\n" * 60
        seg, _ = store.build_segment(model, tok, "glimmer", f"{name}.py", text, codec=codec)
        segment_ids[name] = seg.segment_id

    def mount(name):
        return store.assemble_cache(
            model, tok, "glimmer", [segment_ids[name]], sparse_top_k=2
        )[0]

    assert mount("sparse_a")[19].bank.total_pages > 16
    return model, mount


def _prompt_batch(model, caches, step):
    n = len(caches)
    return PromptProcessingBatch(
        model=model,
        uids=list(range(n)),
        caches=caches,
        prefill_step_size=step,
        samplers=[None] * n,
        logits_processors=[None] * n,
    )


def _global_kv(cache):
    return [cache[i].state for i in range(3, 52, 4)]


def _assert_kv_close(actual, expected):
    for got, want in zip(_global_kv(actual), _global_kv(expected), strict=True):
        for g, w in zip(got, want, strict=True):
            assert g.shape == w.shape
            assert mx.allclose(g, w, rtol=0, atol=1e-3).item()


@pytest.mark.parametrize("step", [8, 16, 32, 64])
@pytest.mark.parametrize(
    "names", [("sparse_a", "sparse_b"), ("sparse_a", "rht"), ("rht", "sparse_a")]
)
def test_mismatched_length_prefill_matches_solo(many_page_mounts, names, step):
    model, mount = many_page_mounts
    prompts = [_SHORT_PROMPT, _LONG_PROMPT]
    batch = _prompt_batch(model, [mount(n) for n in names], step)
    batch.prompt([list(p) for p in prompts])
    rows = [batch.extract_cache(0), batch.extract_cache(1)]
    batch.filter([1])
    assert batch.prompt_cache[19].offset.tolist() == [rows[1][19].offset]

    next_token = mx.array([[17]], dtype=mx.int32)
    for name, prompt, row in zip(names, prompts, rows, strict=True):
        solo = _prompt_batch(model, [mount(name)], step)
        solo.prompt([list(prompt)])
        solo_cache = solo.extract_cache(0)
        assert type(row[19]) is type(solo_cache[19])
        _assert_kv_close(row, solo_cache)
        logits = model(next_token, cache=row)
        solo_logits = model(next_token, cache=solo_cache)
        assert mx.allclose(logits, solo_logits, rtol=0, atol=1e-2).item()


def test_filter_during_mismatched_prefill_keeps_lane_lengths(many_page_mounts):
    _, mount = many_page_mounts
    batched = BatchSparseNoPEKVCache.merge(
        [mount("sparse_a")[19], mount("sparse_b")[19]]
    )
    start = batched.offset.tolist()[1]
    batched.prepare(lengths=[6, 2], right_padding=[0, 4])
    batched.filter([1])
    x = mx.zeros((1, 2, 6, 128), dtype=mx.float16)
    batched.update_and_fetch(x, x)
    assert batched.offset.tolist() == [start + 2]


@pytest.mark.parametrize(
    "names", [("sparse_a", "sparse_b"), ("sparse_a", "rht"), ("rht", "sparse_a")]
)
def test_batch_generator_mismatched_lengths_match_solo(many_page_mounts, names):
    model, mount = many_page_mounts

    def generate(prompts, caches):
        generator = BatchGenerator(model=model, stop_tokens=[], prefill_step_size=32)
        uids = generator.insert(
            prompts=[list(p) for p in prompts],
            max_tokens=[4] * len(prompts),
            caches=caches,
        )
        tokens = {uid: [] for uid in uids}
        while responses := generator.next_generated():
            for r in responses:
                tokens[r.uid].append(r.token)
        generator.close()
        return [tokens[uid] for uid in uids]

    prompts = [_SHORT_PROMPT, _LONG_PROMPT]
    together = generate(prompts, [mount(n) for n in names])
    alone = [generate([p], [mount(n)])[0] for p, n in zip(prompts, names, strict=True)]
    assert [len(t) for t in together] == [4, 4]
    assert together == alone


def test_prompt_batch_split_shares_banks_and_isolates_local_kv(many_page_mounts):
    model, mount = many_page_mounts
    batch = _prompt_batch(model, [mount("sparse_a"), mount("sparse_b")], 32)
    batch.prompt([_SHORT_PROMPT[:], _LONG_PROMPT[: len(_SHORT_PROMPT)]])
    original = batch.extract_cache(0)
    keys, values = (mx.array(a) for a in original[19].state)
    offset = original[19].offset
    mx.eval(keys, values)

    sub = batch.split([0])
    split_lane = sub.extract_cache(0)[19]
    assert split_lane.bank is original[19].bank
    assert split_lane.bank.k_packed is original[19].bank.k_packed

    sub.prompt([[21, 22, 23]])
    assert split_lane.offset == offset + 3
    assert original[19].offset == offset
    assert mx.array_equal(original[19].state[0], keys).item()
    assert mx.array_equal(original[19].state[1], values).item()
