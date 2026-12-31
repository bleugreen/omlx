# SPDX-License-Identifier: Apache-2.0
"""Tests for Inkling 2 NoPE KV segment storage, stitching, and endpoints."""

import asyncio
import base64
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

mx = pytest.importorskip("mlx.core")

from fastapi.testclient import TestClient  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx_lm.models.cache import ArraysCache, KVCache  # noqa: E402

import omlx.server as server  # noqa: E402
from omlx.api.decisions_models import (  # noqa: E402
    ChoiceQuestion,
    DecisionChoiceOption,
    PredicateQuestion,
)
from omlx.cache.inkling_segments import (  # noqa: E402
    InklingAdapterRegistry,
    CODEC_AFFINE4_G64,
    CODEC_CHAINLOOP_K322_V2,
    CODEC_KIVI2_G64_SINK16,
    CODEC_MIDLOOP_K322_V2,
    CODEC_RHT_LM_K3V2,
    InklingSegmentStore,
    SegmentMissingError,
    _chat_tail_ids,
    _prefill_batched_option_logits,
    _question_tail_ids,
    _sink_prefix_ids,
    _stack_adapters_for_slots,
    active_inkling_adapter,
    is_inkling_model,
)
from omlx.cache.inkling_rht_codec import loop_chain_parents  # noqa: E402
from omlx.cache.sparse_nope import (  # noqa: E402
    CODEC_SPARSE_NOPE_K3V2,
    SparseNoPEKVCache,
)
from omlx.engine.base import BaseEngine  # noqa: E402
from omlx.engine.batched import BatchedEngine  # noqa: E402
from omlx.engine_core import AsyncEngineCore, EngineConfig  # noqa: E402
from omlx.lora_adapters import AdapterError, load_inkling_resident_adapter  # noqa: E402
from omlx.models.vlm import VLMModelAdapter  # noqa: E402
from omlx.patches.inkling2 import cache as inkling_cache  # noqa: E402
from omlx.patches.inkling2.alora_train import (  # noqa: E402
    CompiledInklingTailStep,
    InklingSegmentPrefixLoader,
    batched_tail_option_logits,
    collate_inkling_caches,
    export_inkling_peft_adapter,
    init_inkling_alora,
    init_inkling_bridge_embeds,
)
from omlx.patches.inkling2 import differentiable_tail  # noqa: E402
from omlx.patches.inkling2.model import Inkling2Attention, Inkling2TextModel, TextArgs  # noqa: E402
from omlx.patches.mlx_vlm_muse_glimmer_compat import (  # noqa: E402
    apply_mlx_vlm_muse_glimmer_compat_patch,
)
from omlx.request import SamplingParams  # noqa: E402
from omlx.scheduler import Scheduler, SchedulerConfig  # noqa: E402
from tests.test_inkling_vlm_mtp import _TINY_PLAIN, _inkling2_tiny  # noqa: E402


class _TinyInklingTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(c) % 127 + 1 for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(chr((i - 1) % 95 + 32) for i in ids)

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
        reasoning_effort: str = "none",
    ) -> str:
        del tokenize, add_generation_prompt, reasoning_effort
        parts = ["<sys>"]
        for msg in messages:
            parts.append(f"<{msg['role']}>{msg['content']}")
            if not (continue_final_message and msg is messages[-1]):
                parts.append("</msg>")
        return "".join(parts)


class _TinyInklingBody:
    def __init__(self, window: int = 8):
        self.window = window

    def cache_layout(self) -> list[tuple[int | None, int]]:
        return [(0, 1), (None, 2)]


class _TinyInklingModel:
    def __init__(self, vocab: int = 128, head_dim: int = 64, window: int = 8):
        self.args = SimpleNamespace(text=SimpleNamespace(sliding_window_size=window))
        self.model = _TinyInklingBody(window=window)
        self.vocab = vocab
        self.head_dim = head_dim
        self.window = window
        mx.random.seed(11)
        self.embed = mx.random.normal((vocab, head_dim)).astype(mx.bfloat16) * 0.25
        self.proj = mx.random.normal((head_dim, vocab)).astype(mx.bfloat16) * 0.25
        mx.eval(self.embed, self.proj)

    def make_cache(self) -> list:
        return [
            KVCache(),
            ArraysCache(4),
            inkling_cache.ArraysCache(window=self.window),
        ]

    def restore_cache(self, cache: list) -> list:
        inkling_cache.ArraysCache.adopt(cache[2], self.window)
        return cache

    def __call__(self, inputs: mx.array, cache: list | None = None) -> mx.array:
        x = self.embed[inputs]  # (B, L, D)
        batch, length, dim = x.shape
        k_in = x[:, None, :, :]
        v_in = x[:, None, :, :]
        if cache is not None:
            k_all, v_all = cache[0].update_and_fetch(k_in, v_in)
            cache[1].cache[0] = x[:, -1:, :]
            prev_k = cache[2].cache[inkling_cache.KEYS]
            if prev_k is None:
                win_k = k_in[:, :, -self.window :, :]
            else:
                win_k = mx.concatenate([prev_k, k_in], axis=2)[:, :, -self.window :, :]
            cache[2].cache[inkling_cache.KEYS] = win_k
            cache[2].cache[inkling_cache.VALUES] = win_k
            cache[2].cache[inkling_cache.CONV] = x[:, -1:, :]
            cache[2].cache[inkling_cache.PADDING] = mx.zeros((batch,), dtype=mx.int32)
            # Global NoPE attention summary + local sliding mean
            ctx_global = mx.mean(v_all, axis=2)  # (B, 1, D)
            ctx_local = mx.mean(win_k, axis=2)  # (B, 1, D)
            h = x + 0.5 * ctx_global + 0.5 * ctx_local
        else:
            h = x
        return h @ self.proj


def test_segment_build_idempotency_disk_roundtrip_and_tail_eviction(tmp_path):
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    assert is_inkling_model(model)
    assert not is_inkling_model(object())

    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    seg_a, built_a = store.build_segment(
        model, tok, "inkling-test", "a.rs", "fn alpha() -> i32 { 1 }", keep_tail=True
    )
    assert built_a is True
    assert seg_a.tail is not None
    assert seg_a.kv_bytes > 0

    seg_a2, built_a2 = store.build_segment(
        model, tok, "inkling-test", "a.rs", "fn alpha() -> i32 { 1 }", keep_tail=True
    )
    assert built_a2 is False
    assert seg_a2.segment_id == seg_a.segment_id

    # Reload from SSD into a fresh store: global KV survives, sliding tail is not on disk.
    cold_store = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    reloaded = cold_store.get(seg_a.segment_id)
    assert reloaded is not None
    assert reloaded.tokens == seg_a.tokens
    assert reloaded.tail is None

    # Tight RAM cap drops optional tails before evicting compact global KV.
    budget = seg_a.kv_bytes * 2 + seg_a.tail_ids.nbytes * 2 + 1024
    tight = InklingSegmentStore(max_bytes=budget)
    s1, _ = tight.build_segment(
        model, tok, "inkling-test", "a.rs", "fn alpha() -> i32 { 1 }", keep_tail=True
    )
    s2, _ = tight.build_segment(
        model, tok, "inkling-test", "b.rs", "fn beta() -> i32 { 2 }", keep_tail=True
    )
    assert tight.get(s1.segment_id) is not None
    assert tight.get(s2.segment_id) is not None
    assert tight.nbytes <= tight.max_bytes


def test_segment_stitch_assembly_and_batched_decisions():
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024)

    s1, _ = store.build_segment(
        model, tok, "inkling-test", "a.rs", "pub fn alpha_one() { /* file a */ }", keep_tail=False
    )
    s2, _ = store.build_segment(
        model, tok, "inkling-test", "b.rs", "pub fn beta_two() { /* file b */ }", keep_tail=False
    )
    s2_tail, _ = store.build_segment(
        model, tok, "inkling-test", "c.rs", "pub fn gamma_three() { /* file c */ }", keep_tail=True
    )

    with pytest.raises(SegmentMissingError) as exc:
        store.assemble_cache(model, tok, "inkling-test", [s1.segment_id, "deadbeef"])
    assert exc.value.missing == ["deadbeef"]

    # Default one-pass zero-separator mount with replay_tokens=0 mounts all segment KVs directly.
    cache_notail, reprefill, total_tok, reused_tok, used_notail, _ = store.assemble_cache(
        model, tok, "inkling-test", [s1.segment_id, s2.segment_id]
    )
    assert reprefill == []
    assert reused_tok == total_tok and total_tok > 0
    assert cache_notail[0].offset == total_tok
    assert all(slot is None for slot in cache_notail[1].cache)
    assert all(
        slot is None
        for slot in cache_notail[2].cache[inkling_cache.CONV : inkling_cache.CONV + 4]
    )
    assert cache_notail[2].cache[inkling_cache.KEYS] is not None
    assert cache_notail[2].cache[inkling_cache.VALUES] is not None

    # One-pass mount with explicit replay_tokens trims and returns exact replay ids.
    cache_rep, reprefill_rep, total_rep, reused_rep, _, _ = store.assemble_cache(
        model, tok, "inkling-test", [s1.segment_id, s2.segment_id], replay_tokens=4
    )
    assert len(reprefill_rep) == 4
    assert cache_rep[0].offset == total_rep - 4 == reused_rep

    # Single-file mount with keep_tail=True skips re-prefill.
    cache_tail1, reprefill_tail1, total_tok_tail1, reused_tail1, used_tail1, _ = store.assemble_cache(
        model, tok, "inkling-test", [s2_tail.segment_id]
    )
    assert (used_notail, used_tail1) == (False, True)
    assert reprefill_tail1 == []
    assert cache_tail1[0].offset == total_tok_tail1 == reused_tail1

    # Opt-in legacy serial-separator path still preserves KVLink separators and trailing_tokens trim.
    _, reprefill_trimmed, _, _, _, _ = store.assemble_cache(
        model,
        tok,
        "inkling-test",
        [s1.segment_id],
        trailing_tokens=model.window,
        separators=True,
    )
    assert reprefill_trimmed == []

    cache_tail2, reprefill_tail2, total_tok_tail2, reused_tail2, _, _ = store.assemble_cache(
        model, tok, "inkling-test", [s1.segment_id, s2_tail.segment_id], separators=True
    )
    assert len(reprefill_tail2) > 0
    assert cache_tail2[0].offset == total_tok_tail2 - len(reprefill_tail2)
    assert reused_tail2 < total_tok_tail2

    questions = [
        PredicateQuestion(type="predicate", name="q1", instructions="Has alpha?"),
        ChoiceQuestion(
            type="choice",
            name="q2",
            instructions="Which file?",
            choices=[
                DecisionChoiceOption(value="a"),
                DecisionChoiceOption(value="b"),
            ],
        ),
    ]
    res = store.decide_segments(
        model,
        tok,
        "inkling-test",
        [s1.segment_id, s2.segment_id],
        questions,
    )
    assert len(res["answers"]) == 2
    assert res["answers"][0]["type"] == "predicate"
    assert res["answers"][1]["type"] == "choice"
    assert res["cached_tokens"] > 0
    assert res["cached_tokens"] < res["input_tokens"]

    # Batched multi-question probabilities match single-question calls.
    res_q1 = store.decide_segments(
        model,
        tok,
        "inkling-test",
        [s1.segment_id, s2.segment_id],
        [questions[0]],
    )
    assert res["answers"][0]["probability"] == pytest.approx(
        res_q1["answers"][0]["probability"], abs=1e-3
    )


def test_inkling_option_logits_avoid_bf16_ulp_ties():
    head = nn.Linear(64, 4, bias=False)
    row0 = mx.concatenate([mx.full((32,), 0.75), mx.full((32,), 0.000625)])
    head.weight = mx.stack([row0, mx.zeros((64,)), mx.zeros((64,)), mx.zeros((64,))]).astype(
        mx.bfloat16
    )

    h_a = mx.ones((1, 1, 64), dtype=mx.bfloat16)
    h_b = mx.concatenate(
        [mx.ones((1, 1, 32), dtype=mx.bfloat16), mx.full((1, 1, 32), 2.0, dtype=mx.bfloat16)],
        axis=2,
    )
    assert float(head(h_a)[0, 0, 0]) == float(head(h_b)[0, 0, 0])

    class _StubBody:
        _reference_visits = None

        def __call__(self, chunk, cache, embeds, capture=None):
            del chunk, cache, embeds, capture
            return mx.concatenate([h_a, h_b], axis=0)

    stub = SimpleNamespace(model=_StubBody(), lm_head=head, _softcap=30.0)
    out = _prefill_batched_option_logits(stub, [[1], [1]], [], mx.array([0, 1]))
    assert float(out[1, 0]) > float(out[0, 0])


def test_segments_and_systemone_http_endpoints(monkeypatch, tmp_path):
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()

    class _FakeEngine(BaseEngine):
        def __init__(self, m, t):
            self.model = m
            self._model = m
            self._tokenizer = t

        @property
        def model_name(self) -> str:
            return "inkling-test"

        @property
        def tokenizer(self):
            return self._tokenizer

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        async def generate(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_generate(self, *args, **kwargs):
            raise NotImplementedError

        async def chat(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_chat(self, *args, **kwargs):
            raise NotImplementedError

        @property
        def model_type(self) -> str:
            return "inkling2_loop"

        def get_stats(self):
            return {}

        def get_cache_stats(self):
            return {}

        def get_model_info(self):
            return {}

    engine = _FakeEngine(model, tok)

    class _FakePool:
        _entries = {}
        _scheduler_config = None

        def resolve_model_id(self, model_id, settings_manager=None):
            del settings_manager
            return model_id

        def get_entry(self, model_id):
            del model_id
            return SimpleNamespace(engine_type="llm")

        async def get_engine(self, model_id, _lease=False):
            del model_id, _lease
            return engine

        async def release_engine(self, model_id):
            del model_id

    monkeypatch.setattr(server._server_state, "engine_pool", _FakePool())
    monkeypatch.setattr(
        server._server_state,
        "inkling_segment_store",
        InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path),
    )
    monkeypatch.setattr(server._server_state, "api_key", None)

    client = TestClient(server.app)

    r1 = client.post(
        "/v1/segments",
        json={
            "model": "inkling-test",
            "path": "src/alpha.rs",
            "content": "pub fn alpha() -> u32 { 42 }",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["built"] is True
    assert d1["tokens"] > 0 and d1["bytes"] > 0

    r1_dup = client.post(
        "/v1/segments",
        json={
            "model": "inkling-test",
            "path": "src/alpha.rs",
            "content": "pub fn alpha() -> u32 { 42 }",
        },
    )
    assert r1_dup.status_code == 200
    assert r1_dup.json()["built"] is False
    assert r1_dup.json()["segment"] == d1["segment"]

    r_sys = client.post(
        "/v1/systemone",
        json={
            "model": "inkling-test",
            "state": {"segments": [d1["segment"]], "text": "Focus on return types."},
            "questions": {
                "has_fn": {"type": "noul", "instructions": "Does it define alpha?"},
                "kind": {
                    "type": "choice",
                    "instructions": "Language?",
                    "criteria": {"rust": None, "python": None},
                },
            },
        },
    )
    assert r_sys.status_code == 200
    body = r_sys.json()
    assert set(body["answers"]) == {"has_fn", "kind"}
    assert body["answers"]["has_fn"]["type"] == "noul"
    assert body["answers"]["kind"]["type"] == "choice"

    r_miss = client.post(
        "/v1/systemone",
        json={
            "model": "inkling-test",
            "state": {"segments": ["nonexistent_segment_id"]},
            "questions": {
                "has_fn": {"type": "noul", "instructions": "Does it define alpha?"},
            },
        },
    )
    assert r_miss.status_code == 409
    assert r_miss.json() == {"missing": ["nonexistent_segment_id"]}

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "inkling-test",
            "segments": [d1["segment"]],
            "messages": [{"role": "user", "content": "What does alpha return?"}],
            "max_tokens": 4,
            "temperature": 0.0,
        },
    )
    assert r_chat.status_code == 200
    chat_body = r_chat.json()
    assert chat_body["object"] == "chat.completion"
    assert chat_body["usage"]["completion_tokens"] == 4
    assert chat_body["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

    r_chat_stream = client.post(
        "/v1/chat/completions",
        json={
            "model": "inkling-test",
            "segments": [d1["segment"]],
            "messages": [{"role": "user", "content": "What does alpha return?"}],
            "max_tokens": 2,
            "stream": True,
        },
    )
    assert r_chat_stream.status_code == 200
    assert "data: [DONE]" in r_chat_stream.text

    r_chat_miss = client.post(
        "/v1/chat/completions",
        json={
            "model": "inkling-test",
            "segments": ["missing_chat_seg"],
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 2,
        },
    )
    assert r_chat_miss.status_code == 409
    assert r_chat_miss.json() == {"missing": ["missing_chat_seg"]}

    # Non-Inkling model rejected with 400.
    engine.model = object()
    engine._model = engine.model
    r_bad = client.post(
        "/v1/segments",
        json={"model": "not-inkling", "content": "hello world"},
    )
    assert r_bad.status_code == 400


def _make_png_data_uri(color: tuple[int, int, int], size: tuple[int, int] = (80, 40)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _tiny_inkling_attn_model():
    text_args = TextArgs(
        hidden_size=32,
        num_hidden_layers=2,
        vocab_size=256,
        unpadded_vocab_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=2,
        num_experts_per_tok=1,
        intermediate_size=16,
    )
    layers = [
        SimpleNamespace(attn=Inkling2Attention(text_args, 0)),
        SimpleNamespace(attn=Inkling2Attention(text_args, 1)),
    ]
    return SimpleNamespace(layers=layers, model=SimpleNamespace(layers=layers))


def _write_peft_inkling_adapter(
    folder: Path,
    *,
    swa_rank: int = 2,
    global_rank: int = 4,
    fill: float = 0.25,
    alora: bool = True,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": swa_rank,
        "lora_alpha": swa_rank * 2,
        "alpha_pattern": {"layers\\.1\\..*": global_rank * 2},
        "bias": "none",
    }
    if alora:
        cfg["alora_invocation_tokens"] = [1, 2, 3]
    (folder / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {}
    for layer_idx, rank in ((0, swa_rank), (1, global_rank)):
        for name, in_d, out_d in (
            ("q_proj", 32, 32),
            ("k_proj", 32, 16),
            ("v_proj", 32, 16),
            ("o_proj", 32, 32),
        ):
            base = f"base_model.model.model.layers.{layer_idx}.self_attn.{name}.linear"
            tensors[f"{base}.lora_A.weight"] = mx.full((rank, in_d), fill, dtype=mx.bfloat16)
            tensors[f"{base}.lora_B.weight"] = mx.full((out_d, rank), fill, dtype=mx.bfloat16)
    mx.save_safetensors(str(folder / "adapter_model.safetensors"), tensors)
    return folder


def test_resident_inkling_alora_load_hot_reload_and_unmerged_base(tmp_path):
    model = _tiny_inkling_attn_model()
    adapter_dir = _write_peft_inkling_adapter(tmp_path / "rust-v1", fill=0.25)

    in_proj_before = np.asarray(model.layers[0].attn.in_proj.weight.tolist())
    o_proj_before = np.asarray(model.layers[1].attn.o_proj.weight.tolist())

    registry = InklingAdapterRegistry(max_bytes=16 * 1024 * 1024)
    a1 = registry.get(model, "inkling-test", "rust-v1", adapter_dir)
    assert a1.ranks == (2, 4)
    assert sorted(a1.layers) == [0, 1]
    assert set(a1.layers[0]) == {"q_proj", "k_proj", "v_proj", "o_proj"}

    assert np.array_equal(in_proj_before, np.asarray(model.layers[0].attn.in_proj.weight.tolist()))
    assert np.array_equal(o_proj_before, np.asarray(model.layers[1].attn.o_proj.weight.tolist()))

    x = mx.ones((2, 3, 32), dtype=mx.bfloat16)
    base_q = mx.zeros((2, 3, 32), dtype=mx.bfloat16)
    assert float(mx.max(mx.abs(model.layers[1].attn._lora("q_proj", x, base_q))).item()) == 0.0
    with active_inkling_adapter(model, a1):
        assert float(mx.max(mx.abs(model.layers[1].attn._lora("q_proj", x, base_q))).item()) > 0.0
    assert float(mx.max(mx.abs(model.layers[1].attn._lora("q_proj", x, base_q))).item()) == 0.0

    _write_peft_inkling_adapter(tmp_path / "rust-v1", fill=0.5)
    a2 = registry.get(model, "inkling-test", "rust-v1", adapter_dir)
    assert a2.fingerprint != a1.fingerprint
    assert len(registry.list_entries()) == 1

    bad_dir = tmp_path / "bad-moe"
    bad_dir.mkdir()
    (bad_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none"}),
        encoding="utf-8",
    )
    mx.save_safetensors(
        str(bad_dir / "adapter_model.safetensors"),
        {
            "model.layers.0.mlp.gate.lora_A.weight": mx.ones((2, 32), dtype=mx.bfloat16),
            "model.layers.0.mlp.gate.lora_B.weight": mx.ones((32, 2), dtype=mx.bfloat16),
        },
    )
    with pytest.raises(AdapterError):
        load_inkling_resident_adapter(model, bad_dir)


def test_decide_segments_suffix_alora_domain_grouping_and_multimodal(tmp_path):
    class _AloraMultimodalTinyModel(_TinyInklingModel):
        def __init__(self, vocab: int = 128, head_dim: int = 64, window: int = 8):
            super().__init__(vocab=vocab, head_dim=head_dim, window=window)
            self.args = SimpleNamespace(
                text=SimpleNamespace(sliding_window_size=window),
                image_token_id=127,
            )
            self.model.layers = [SimpleNamespace(attn=SimpleNamespace())]
            self.encoded_image_calls = 0
            self.batch_calls: list[tuple[int, Any]] = []

        def encode_image(self, pixel_values: mx.array, image_grid_thw) -> mx.array:
            self.encoded_image_calls += 1
            mean_rgb = float(mx.mean(pixel_values).item())
            return mx.full((pixel_values.shape[0], self.head_dim), mean_rgb, dtype=mx.bfloat16)

        def embed_inputs(self, inputs, pixel_values=None, image_grid_thw=None, features=None):
            base = self.embed[inputs % self.vocab]
            if features is None:
                return base
            mask = inputs == self.args.image_token_id
            rows = mx.cumsum(mask.flatten()).reshape(mask.shape) - 1
            rows = features[mx.maximum(rows, 0)].astype(base.dtype)
            return mx.where(mask[..., None], rows, base)

        def __call__(self, inputs, cache=None, input_embeddings=None, **kwargs):
            alora = getattr(self.model.layers[0].attn, "_omlx_alora", None)
            x = input_embeddings if input_embeddings is not None else self.embed[inputs % self.vocab]
            batch, length, _ = x.shape
            tag = None if alora is None else float(alora["q_proj"][1][0, 0].item())
            self.batch_calls.append((batch, tag))
            if alora is not None:
                x = x + tag
            k_in = x[:, None, :, :]
            v_in = x[:, None, :, :]
            if cache is not None:
                _, v_all = cache[0].update_and_fetch(k_in, v_in)
                cache[1].cache[0] = x[:, -1:, :]
                prev_k = cache[2].cache[inkling_cache.KEYS]
                win_k = (
                    k_in[:, :, -self.window :, :]
                    if prev_k is None
                    else mx.concatenate([prev_k, k_in], axis=2)[:, :, -self.window :, :]
                )
                cache[2].cache[inkling_cache.KEYS] = win_k
                cache[2].cache[inkling_cache.VALUES] = win_k
                cache[2].cache[inkling_cache.PADDING] = mx.zeros((batch,), dtype=mx.int32)
                h = x + 0.5 * mx.mean(v_all, axis=2) + 0.5 * mx.mean(win_k, axis=2)
            else:
                h = x
            return h @ self.proj

    model = _AloraMultimodalTinyModel(window=8)
    tok = _TinyInklingTokenizer()
    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    seg, _ = store.build_segment(
        model, tok, "inkling-test", "src/ui.tsx", "export const Banner = () => <div/>;"
    )

    a1 = SimpleNamespace(layers={0: {"q_proj": (mx.ones((1, 1)), mx.full((1, 1), 0.7))}})
    a2 = SimpleNamespace(layers={0: {"q_proj": (mx.ones((1, 1)), mx.full((1, 1), -0.7))}})
    questions = [
        PredicateQuestion(type="predicate", name="q1", instructions="Passes rust check?"),
        PredicateQuestion(type="predicate", name="q2", instructions="Looks clean?"),
        PredicateQuestion(type="predicate", name="q3", instructions="No missing imports?"),
        PredicateQuestion(type="predicate", name="q4", instructions="Base check?"),
    ]
    png_uri = _make_png_data_uri((240, 20, 20), size=(80, 40))

    model.batch_calls.clear()
    res = store.decide_segments(
        model,
        tok,
        "inkling-test",
        [seg.segment_id],
        questions,
        trailing_text="diff: updated Banner",
        images=[png_uri],
        adapters={"rust": a1, "taste": a2},
        question_adapters=["rust", "taste", "rust", None],
    )
    assert [a["name"] for a in res["answers"]] == ["q1", "q2", "q3", "q4"]
    assert model.encoded_image_calls == 1
    assert getattr(model.model.layers[0].attn, "_omlx_alora", None) is None
    assert (2, pytest.approx(0.7, abs=1e-4)) in model.batch_calls


def test_server_systemone_alora_and_adapters_endpoint(monkeypatch, tmp_path):
    tiny_real = _tiny_inkling_attn_model()
    adapter_dir = _write_peft_inkling_adapter(tmp_path / "adapters" / "rust-v1")

    model = _TinyInklingModel(window=8)
    model.model.layers = tiny_real.layers
    model.layers = tiny_real.layers
    tok = _TinyInklingTokenizer()

    class _FakeEngine(BaseEngine):
        def __init__(self, m, t):
            self.model = m
            self._model = m
            self._tok = t

        @property
        def model_name(self) -> str:
            return "inkling-test"

        @property
        def tokenizer(self):
            return self._tok

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def generate(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_generate(self, *args, **kwargs):
            raise NotImplementedError

        async def chat(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_chat(self, *args, **kwargs):
            raise NotImplementedError

        @property
        def model_type(self) -> str:
            return "llm"

        def get_stats(self):
            return {}

        def get_cache_stats(self):
            return {}

        def get_model_info(self):
            return {}

    engine = _FakeEngine(model, tok)

    class _FakePool:
        _entries = {}
        _scheduler_config = None

        def resolve_model_id(self, model_id, settings_manager=None):
            del settings_manager
            return model_id

        def get_entry(self, model_id):
            del model_id
            return SimpleNamespace(engine_type="llm")

        async def get_engine(self, model_id, **kwargs):
            return engine

        async def release_engine(self, model_id):
            del model_id

        def lora_adapters(self):
            return {"rust-v1": str(adapter_dir)}

        def discover_models(self):
            return None

    monkeypatch.setattr(server._server_state, "engine_pool", _FakePool())
    monkeypatch.setattr(
        server._server_state,
        "inkling_segment_store",
        InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path / "segs"),
    )
    monkeypatch.setattr(
        server._server_state,
        "inkling_adapter_registry",
        InklingAdapterRegistry(max_bytes=16 * 1024 * 1024),
    )
    monkeypatch.setattr(server._server_state, "api_key", None)

    client = TestClient(server.app)
    r_seg = client.post(
        "/v1/segments",
        json={"model": "inkling-test", "path": "a.rs", "content": "fn main() {}"},
    )
    assert r_seg.status_code == 200
    seg_id = r_seg.json()["segment"]

    r_ok = client.post(
        "/v1/systemone",
        json={
            "model": "inkling-test",
            "adapter": "rust-v1",
            "state": {"segments": [seg_id], "text": "fn main() { println!(); }"},
            "questions": {"ok": {"type": "noul", "instructions": "Compiles?"}},
        },
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["usage"]["cached_tokens"] > 0

    r_list = client.get("/v1/adapters")
    assert r_list.status_code == 200
    listed = r_list.json()
    assert listed["discovered"] == [{"name": "rust-v1", "path": str(adapter_dir)}]
    assert len(listed["resident"]) == 1
    assert listed["resident"][0]["ranks"] == [2, 4]

    r_missing = client.post(
        "/v1/systemone",
        json={
            "model": "inkling-test",
            "adapter": "no-such-adapter",
            "state": {"segments": [seg_id]},
            "questions": {"ok": {"type": "noul", "instructions": "Compiles?"}},
        },
    )
    assert r_missing.status_code == 404


def test_inkling_differentiable_tail_and_stacked_3d_alora(tmp_path):
    mx.random.seed(19)
    text_args = TextArgs(
        hidden_size=32,
        num_hidden_layers=2,
        vocab_size=64,
        unpadded_vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        expert_formats=["nvfp4", "nvfp4"],
    )
    body = Inkling2TextModel(text_args)
    wrapper = SimpleNamespace(model=body, layers=body.layers)
    mx.eval(body.parameters())

    # 1. Verify stacked 3D per-slot matmul matches individual 2D adapter calls.
    a1 = load_inkling_resident_adapter(
        wrapper, _write_peft_inkling_adapter(tmp_path / "a1", swa_rank=2, global_rank=4, fill=0.1)
    )
    a2 = load_inkling_resident_adapter(
        wrapper, _write_peft_inkling_adapter(tmp_path / "a2", swa_rank=2, global_rank=2, fill=-0.15)
    )

    x = mx.ones((3, 4, 32), dtype=mx.bfloat16)
    base = mx.zeros((3, 4, 32), dtype=mx.bfloat16)
    stacked = _stack_adapters_for_slots([a1, a2, None])
    with active_inkling_adapter(wrapper, stacked):
        got_3d = body.layers[1].attn._lora("q_proj", x, base)
    refs = []
    for slot, adapter in enumerate((a1, a2, None)):
        with active_inkling_adapter(wrapper, adapter):
            refs.append(body.layers[1].attn._lora("q_proj", x[slot : slot + 1], base[slot : slot + 1]))
    ref_3d = mx.concatenate(refs, axis=0)
    mx.eval(got_3d, ref_3d)
    assert np.allclose(np.asarray(got_3d.tolist()), np.asarray(ref_3d.tolist()), atol=1e-3)

    # 2. Verify differentiable_tail() computes finite non-zero gradients across all LoRA targets.
    lora_params = {
        idx: {
            name: (mx.full((2, in_d), 0.05, dtype=mx.bfloat16), mx.full((2, out_d), 0.05, dtype=mx.bfloat16))
            for name, in_d, out_d in (
                ("q_proj", 32, 32),
                ("k_proj", 32, 16),
                ("v_proj", 32, 16),
                ("o_proj", 32, 32),
            )
        }
        for idx in (0, 1)
    }
    toks = mx.array([[1, 2, 3, 4]], dtype=mx.int32)

    def loss_fn(params):
        with differentiable_tail(), active_inkling_adapter(wrapper, params):
            h = body(toks, None, None, capture={})
        return mx.mean(h.astype(mx.float32) ** 2)

    loss, grads = mx.value_and_grad(loss_fn)(lora_params)
    mx.eval(loss, grads)
    assert np.isfinite(float(loss.item()))
    for layer_g in grads.values():
        for ga, gb in layer_g.values():
            for g in (ga, gb):
                assert not bool(mx.any(mx.isnan(g)).item())
                assert float(mx.max(mx.abs(g)).item()) > 0.0


def test_alora_train_b4_collate_peft_export_and_reload(monkeypatch, tmp_path):
    mx.random.seed(29)
    text_args = TextArgs(
        hidden_size=32,
        num_hidden_layers=2,
        vocab_size=64,
        unpadded_vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        expert_formats=["nvfp4", "nvfp4"],
    )
    body = Inkling2TextModel(text_args)
    wrapper = SimpleNamespace(
        args=SimpleNamespace(text=text_args), model=body, layers=body.layers
    )
    mx.eval(body.parameters())

    params = init_inkling_alora(wrapper, global_rank=4, swa_rank=2, seed=5)
    for idx in params:
        for name, (a, b) in params[idx].items():
            params[idx][name] = (a, mx.full(b.shape, 0.05, dtype=b.dtype))
    mx.eval(params)

    export_dir = export_inkling_peft_adapter(
        params, tmp_path / "rust-exported", base_model="Inkling-2-Mini"
    )
    reg = InklingAdapterRegistry(max_bytes=16 * 1024 * 1024)
    loaded = reg.get(wrapper, "inkling-test", "rust-exported", export_dir)
    assert loaded.ranks == (2, 4)
    for idx, projs in params.items():
        for name, (a, b) in projs.items():
            la, lb = loaded.layers[idx][name]
            assert float(mx.max(mx.abs(a - la)).item()) == 0.0
            assert float(mx.max(mx.abs(b - lb)).item()) == 0.0

    # Verify heterogeneous-length cache collation sets exact left_padding.
    c1 = [KVCache(), ArraysCache(4), inkling_cache.ArraysCache(window=8)]
    c2 = [KVCache(), ArraysCache(4), inkling_cache.ArraysCache(window=8)]
    c1[0].update_and_fetch(mx.ones((1, 1, 3, 16)), mx.ones((1, 1, 3, 16)))
    c2[0].update_and_fetch(mx.ones((1, 1, 5, 16)), mx.ones((1, 1, 5, 16)))
    c1[1].cache[0] = mx.ones((1, 1, 16))
    c2[1].cache[0] = mx.ones((1, 1, 16))
    c1[2].cache[inkling_cache.KEYS] = mx.ones((1, 1, 3, 16))
    c1[2].cache[inkling_cache.VALUES] = mx.ones((1, 1, 3, 16))
    c2[2].cache[inkling_cache.KEYS] = mx.ones((1, 1, 5, 16))
    c2[2].cache[inkling_cache.VALUES] = mx.ones((1, 1, 5, 16))
    batched = collate_inkling_caches([c1, c2], stop_grad=True)
    assert batched[0].left_padding.tolist() == [2, 0]
    assert batched[2].cache[inkling_cache.PADDING].tolist() == [2, 0]
    batched_pad = collate_inkling_caches([c1, c2], stop_grad=True, pad_prefix_to=8, pad_swa_to=8)
    assert batched_pad[0].left_padding.tolist() == [5, 3]
    assert batched_pad[0].offset.tolist() == [3, 5]
    assert batched_pad[0].keys.shape[2] == 8
    assert batched_pad[2].cache[inkling_cache.PADDING].tolist() == [5, 3]
    assert batched_pad[2].cache[inkling_cache.KEYS].shape[2] == 8

    # Verify POST /v1/adapters/reload evicts and rescans cleanly.
    class _Pool:
        def discover_models(self):
            return None

        def lora_adapters(self):
            return {"rust-exported": str(export_dir)}

    monkeypatch.setattr(server._server_state, "engine_pool", _Pool())
    monkeypatch.setattr(server._server_state, "inkling_adapter_registry", reg)
    monkeypatch.setattr(server._server_state, "api_key", None)
    client = TestClient(server.app)
    r_reload = client.post("/v1/adapters/reload", json={"name": "rust-exported"})
    assert r_reload.status_code == 200
    assert r_reload.json()["evicted"] == 1
    assert r_reload.json()["resident"] == []


def test_inkling_segment_codec_versioning_and_kivi2_roundtrip(tmp_path):
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    body = "pub fn compute(x: u64) -> u64 { x.wrapping_mul(31) + 7 }\n" * 6

    store_a4 = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    seg_a4, built_a4 = store_a4.build_segment(
        model, tok, "inkling-test", "src/math.rs", body, keep_tail=False
    )
    assert built_a4 is True
    assert seg_a4.codec == CODEC_AFFINE4_G64

    # Explicit 2-bit KIVI codec produces a distinct segment_id (zero collision)
    # and uses fewer KV bytes than the default affine4_g64 codec.
    store_k2 = InklingSegmentStore(
        max_bytes=16 * 1024 * 1024, disk_dir=tmp_path, codec=CODEC_KIVI2_G64_SINK16
    )
    seg_k2, built_k2 = store_k2.build_segment(
        model, tok, "inkling-test", "src/math.rs", body, keep_tail=False
    )
    assert built_k2 is True
    assert seg_k2.codec == CODEC_KIVI2_G64_SINK16
    meta_k2 = json.loads((tmp_path / f"{seg_k2.segment_id}.json").read_text(encoding="utf-8"))
    assert meta_k2["codec"] == CODEC_KIVI2_G64_SINK16
    assert meta_k2["codec_version"] == 2
    assert seg_a4.segment_id != seg_k2.segment_id
    assert seg_k2.kv_bytes < seg_a4.kv_bytes

    # Strip codec field on the affine4 header to verify legacy v1 disk compatibility.
    a4_meta_path = tmp_path / f"{seg_a4.segment_id}.json"
    a4_meta = json.loads(a4_meta_path.read_text(encoding="utf-8"))
    a4_meta.pop("codec", None)
    a4_meta.pop("codec_version", None)
    a4_meta_path.write_text(json.dumps(a4_meta), encoding="utf-8")

    reloaded = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    got_k2 = reloaded.get(seg_k2.segment_id)
    got_a4 = reloaded.get(seg_a4.segment_id)
    assert got_k2 is not None and got_k2.codec == CODEC_KIVI2_G64_SINK16
    assert got_a4 is not None and got_a4.codec == CODEC_AFFINE4_G64
    c_k2, _, _, _, _, _ = reloaded.assemble_cache(model, tok, "inkling-test", [seg_k2.segment_id])
    c_a4, _, _, _, _, _ = reloaded.assemble_cache(model, tok, "inkling-test", [seg_a4.segment_id])
    assert c_k2[0].offset == c_a4[0].offset

    # Unknown future codec headers are rejected safely as misses.
    bad_meta = dict(meta_k2, codec="kivi1_unknown", codec_version=99)
    (tmp_path / "future_bad.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    (tmp_path / "future_bad.safetensors").write_bytes(b"")
    assert reloaded.has_segment("future_bad", "inkling-test") is False
    assert reloaded.get("future_bad") is None


def test_base_model_plain_text_fallback_without_chat_template():
    class _BaseTokenizer(_TinyInklingTokenizer):
        chat_template = None

        def __init__(self):
            self.seen: list[str] = []

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            self.seen.append(text)
            return super().encode(text, add_special_tokens=add_special_tokens)

        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("Cannot use chat template functions because tokenizer.chat_template is not set")

    tok = _BaseTokenizer()
    _sink_prefix_ids(tok)
    _question_tail_ids(tok, "Question: Compiles?\nOptions:\nA. Yes\nB. No")
    _chat_tail_ids(tok, [{"role": "user", "content": "Explain."}])
    assert tok.seen[0] == "Reference files:\n"
    assert tok.seen[1].endswith("\nAnswer:") and not tok.seen[1].endswith(" ")
    assert tok.seen[2].endswith("\nassistant:") and not tok.seen[2].endswith(" ")

    # Non-segment BatchedEngine._apply_chat_template also ends cleanly at Answer: with no trailing space.
    engine = object.__new__(BatchedEngine)
    engine._tokenizer = tok
    engine._enable_thinking = None
    rendered = engine._apply_chat_template(
        [
            {"role": "user", "content": "fn main() {}\n\nQuestion: Compiles?"},
            {"role": "assistant", "content": "Answer:"},
        ],
        is_partial=True,
    )
    assert rendered.endswith("\nAnswer:") and not rendered.endswith(" ")

    # Full segment build + decide_segments works cleanly on Base tokenizer.
    model = _TinyInklingModel(window=8)
    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024)
    seg, _ = store.build_segment(model, tok, "inkling-base", "src/lib.rs", "pub fn f() -> u32 { 1 }")
    res = store.decide_segments(
        model,
        tok,
        "inkling-base",
        [seg.segment_id],
        [PredicateQuestion(type="predicate", name="ok", instructions="Compiles?")],
    )
    assert res["answers"][0]["type"] == "predicate"


def test_alora_train_mixed_none_conv_and_bridge_embeds():
    mx.random.seed(31)
    text_args = TextArgs(
        hidden_size=32,
        num_hidden_layers=2,
        vocab_size=64,
        unpadded_vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        expert_formats=["nvfp4", "nvfp4"],
    )
    body = Inkling2TextModel(text_args)
    lm_head = nn.Linear(32, 64, bias=False)
    wrapper = SimpleNamespace(
        args=SimpleNamespace(text=text_args),
        model=body,
        layers=body.layers,
        lm_head=lm_head,
        _softcap=30.0,
    )
    mx.eval(body.parameters(), lm_head.parameters())

    # 1. Mixed None / non-None conv states on global ArraysCache zero-fill without crashing.
    def _make_cache(prefix_len: int, with_conv: bool) -> list:
        swa = inkling_cache.ArraysCache(window=8)
        swa.cache[inkling_cache.KEYS] = mx.ones((1, 1, min(prefix_len, 4), 16), dtype=mx.bfloat16)
        swa.cache[inkling_cache.VALUES] = mx.ones((1, 1, min(prefix_len, 4), 16), dtype=mx.bfloat16)
        kv = KVCache()
        kv.update_and_fetch(
            mx.ones((1, 1, prefix_len, 16), dtype=mx.bfloat16),
            mx.ones((1, 1, prefix_len, 16), dtype=mx.bfloat16),
        )
        conv = ArraysCache(4)
        if with_conv:
            conv.cache[0] = mx.ones((1, 1, 16), dtype=mx.bfloat16)
        return [swa, kv, conv]

    c_zero = _make_cache(4, with_conv=False)
    c_live = _make_cache(6, with_conv=True)
    collated = collate_inkling_caches([c_zero, c_live], stop_grad=True)
    assert collated[2].cache[0].shape == (2, 1, 16)
    assert float(mx.max(mx.abs(collated[2].cache[0][0])).item()) == 0.0
    assert float(mx.min(collated[2].cache[0][1]).item()) == 1.0

    # 2. CompiledInklingTailStep differentiates both lora_params and bridge_embeds
    #    and matches batched_tail_option_logits on both post-tail and mid-tail insertion.
    lora_params = init_inkling_alora(wrapper, global_rank=2, swa_rank=2, seed=7)
    for idx in lora_params:
        for name, (a, b) in lora_params[idx].items():
            lora_params[idx][name] = (a, mx.full(b.shape, 0.05, dtype=b.dtype))
    bridge = init_inkling_bridge_embeds(wrapper, num_tokens=4, seed=11)
    mx.eval(lora_params, bridge)

    option_ids = mx.array([5, 6], dtype=mx.int32)
    targets = mx.array([0, 1], dtype=mx.int32)
    tails = [[1, 2, 3, 4, 5], [7, 8, 9, 10, 11, 12, 13]]

    def _xent(logits, y):
        lse = mx.logsumexp(logits, axis=-1)
        return mx.mean(lse - logits[mx.arange(logits.shape[0]), y])

    step = CompiledInklingTailStep(
        wrapper, option_ids, _xent, prefix_bucket_step=8, tail_bucket_step=8, swa_bucket_step=8
    )

    for insert_pos in (None, [3, 5]):
        loss, (lora_grads, bridge_grads) = step(
            lora_params,
            [c_zero, c_live],
            tails,
            targets,
            bridge_embeds=bridge,
            bridge_insert_positions=insert_pos,
        )
        mx.eval(loss, lora_grads, bridge_grads)
        assert np.isfinite(float(loss.item()))
        assert bridge_grads.shape == (4, 32)
        assert not bool(mx.any(mx.isnan(bridge_grads)).item())
        assert float(mx.max(mx.abs(bridge_grads)).item()) > 0.0
        for layer_g in lora_grads.values():
            for ga, gb in layer_g.values():
                assert float(mx.max(mx.abs(ga)).item()) > 0.0
                assert float(mx.max(mx.abs(gb)).item()) > 0.0

        ref_logits_padded = batched_tail_option_logits(
            wrapper,
            [c_zero, c_live],
            tails,
            option_ids,
            lora_params,
            differentiable=True,
            pad_prefix_to=8,
            pad_tail_to=16,
            pad_swa_to=8,
            bridge_embeds=bridge,
            bridge_insert_positions=insert_pos,
        )
        ref_loss_padded = _xent(ref_logits_padded, targets)
        ref_logits = batched_tail_option_logits(
            wrapper,
            [c_zero, c_live],
            tails,
            option_ids,
            lora_params,
            differentiable=True,
            bridge_embeds=bridge,
            bridge_insert_positions=insert_pos,
        )
        ref_loss = _xent(ref_logits, targets)
        mx.eval(ref_loss_padded, ref_loss)
        assert abs(float(loss.item()) - float(ref_loss_padded.item())) < 1e-5
        assert abs(float(loss.item()) - float(ref_loss.item())) < 1e-3


def test_rht_lm_k3v2_and_chainloop_codecs_metal_roundtrip_and_trainer(tmp_path):
    mx.random.seed(41)
    # Looped Inkling2 model with real head_dim=128 to exercise the fused Metal
    # fwht128_simd unpack+sink kernel and 3-pass cross-loop Key chaining.
    text_args = TextArgs(
        hidden_size=128,
        num_hidden_layers=6,
        vocab_size=128,
        unpadded_vocab_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=128,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0, 2, 4],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=64,
        expert_formats=["nvfp4"] * 6,
        loop_config={"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8},
    )
    body = Inkling2TextModel(text_args)
    lm_head = nn.Linear(128, 128, bias=False)
    mx.eval(body.parameters(), lm_head.parameters())

    class _LoopedWrapper:
        def __init__(self):
            self.args = SimpleNamespace(text=text_args)
            self.model = body
            self.layers = body.layers
            self.lm_head = lm_head
            self._softcap = 30.0

        def make_cache(self):
            cache = []
            for kv_idx, _ in body.cache_layout():
                if kv_idx is None:
                    cache.append(inkling_cache.ArraysCache(window=8))
                else:
                    cache.append(KVCache())
                    cache.append(ArraysCache(4))
            return cache

        def restore_cache(self, cache):
            return cache

        def __call__(self, inputs, cache=None):
            h = body(inputs, cache, None, capture={})
            return lm_head(h)

    model = _LoopedWrapper()
    tok = _TinyInklingTokenizer()
    global_indices = [kv for kv, _ in body.cache_layout() if kv is not None]
    parents = loop_chain_parents(model, global_indices)
    # Physical global layer 3 runs 3 passes -> 2 chained child visits!
    assert len(parents) == 2
    mid_parents = loop_chain_parents(model, global_indices, codec=CODEC_MIDLOOP_K322_V2)
    # Middle pass (pass 1) is the star anchor for both pass 0 and pass 2!
    assert len(mid_parents) == 2 and len(set(mid_parents.values())) == 1

    f1 = ("a.rs", "pub fn alpha(x: u32) -> u32 { x + 1 }\n" * 3)
    f2 = ("b.rs", "pub fn beta(y: u32) -> u32 { y * 2 }\n" * 3)

    store_a4 = InklingSegmentStore(max_bytes=32 * 1024 * 1024, disk_dir=tmp_path, codec=CODEC_AFFINE4_G64)
    store_rht = InklingSegmentStore(max_bytes=32 * 1024 * 1024, disk_dir=tmp_path, codec=CODEC_RHT_LM_K3V2)
    store_ch = InklingSegmentStore(max_bytes=32 * 1024 * 1024, disk_dir=tmp_path, codec=CODEC_CHAINLOOP_K322_V2)
    store_mid = InklingSegmentStore(max_bytes=32 * 1024 * 1024, disk_dir=tmp_path, codec=CODEC_MIDLOOP_K322_V2)

    s1_a4, _ = store_a4.build_segment(model, tok, "inkling-loop", *f1)
    s1_rht, _ = store_rht.build_segment(model, tok, "inkling-loop", *f1)
    s2_rht, _ = store_rht.build_segment(model, tok, "inkling-loop", *f2)
    s1_ch, _ = store_ch.build_segment(model, tok, "inkling-loop", *f1)
    s2_ch, _ = store_ch.build_segment(model, tok, "inkling-loop", *f2)
    s1_mid, _ = store_mid.build_segment(model, tok, "inkling-loop", *f1)
    s2_mid, _ = store_mid.build_segment(model, tok, "inkling-loop", *f2)

    assert len({s1_a4.segment_id, s1_rht.segment_id, s1_ch.segment_id, s1_mid.segment_id}) == 4
    assert s1_mid.kv_bytes == s1_ch.kv_bytes < s1_rht.kv_bytes < s1_a4.kv_bytes

    # Disk reload preserves all versioned codecs and exact part layouts.
    reloaded = InklingSegmentStore(max_bytes=32 * 1024 * 1024, disk_dir=tmp_path)
    assert reloaded.get(s1_rht.segment_id).codec == CODEC_RHT_LM_K3V2
    assert reloaded.get(s1_ch.segment_id).codec == CODEC_CHAINLOOP_K322_V2
    assert reloaded.get(s1_mid.segment_id).codec == CODEC_MIDLOOP_K322_V2
    meta_rht = json.loads((tmp_path / f"{s1_rht.segment_id}.json").read_text(encoding="utf-8"))
    meta_ch = json.loads((tmp_path / f"{s1_ch.segment_id}.json").read_text(encoding="utf-8"))
    meta_mid = json.loads((tmp_path / f"{s1_mid.segment_id}.json").read_text(encoding="utf-8"))
    assert meta_rht["codec_version"] == 3
    assert meta_ch["codec_version"] == 4
    assert meta_mid["codec_version"] == 5

    # Fast fused Metal direct-to-dest zero-sep mount (replay=0 and replay=4), mixed-codec, separators=True.
    sink_len, sink_cache, _ = reloaded._get_or_build_sink(model, tok, "inkling-loop", "inkling-file-v1")
    for sids in (
        [s1_rht.segment_id, s2_rht.segment_id],
        [s1_ch.segment_id, s2_ch.segment_id],
        [s1_mid.segment_id, s2_mid.segment_id],
    ):
        c0, rep0, tot0, reused0, _, _ = reloaded.assemble_cache(model, tok, "inkling-loop", sids)
        assert rep0 == [] and tot0 == reused0 == sink_len + s1_rht.tokens + s2_rht.tokens
        assert c0[global_indices[0]].keys.shape == (1, 1, tot0, 128)
        assert mx.array_equal(c0[global_indices[0]].keys[:, :, :sink_len, :], sink_cache[global_indices[0]].keys[:, :, :sink_len, :]).item()

        c4, rep4, tot4, reused4, _, _ = reloaded.assemble_cache(model, tok, "inkling-loop", sids, replay_tokens=4)
        assert len(rep4) == 4 and reused4 == tot4 - 4

        cs, reps, _, _, _, _ = reloaded.assemble_cache(model, tok, "inkling-loop", sids, separators=True)
        assert len(reps) > 0 and cs[global_indices[0]].offset > sink_len

    # Verify direct-to-dest multi-segment unpack is bit-exact against single-segment unpack + concat!
    from omlx.cache.inkling_rht_codec import mount_rht_segments, pack_global_kv_rht, unpack_segment_rht
    cache_dtype = sink_cache[global_indices[0]].keys.dtype
    for seg_pair, codec_name in (
        ([reloaded.get(s1_rht.segment_id), reloaded.get(s2_rht.segment_id)], CODEC_RHT_LM_K3V2),
        ([reloaded.get(s1_mid.segment_id), reloaded.get(s2_mid.segment_id)], CODEC_MIDLOOP_K322_V2),
    ):
        c_dir, _, _, _, _, _ = reloaded.assemble_cache(
            model, tok, "inkling-loop", [seg_pair[0].segment_id, seg_pair[1].segment_id], replay_tokens=4
        )
        p_map = loop_chain_parents(model, global_indices, codec=codec_name)
        u0 = unpack_segment_rht(seg_pair[0], global_indices, p_map, trim=0, out_dtype=cache_dtype)
        u1 = unpack_segment_rht(seg_pair[1], global_indices, p_map, trim=4, out_dtype=cache_dtype)
        for gi in global_indices:
            k_ref = mx.concatenate([sink_cache[gi].keys[:, :, :sink_len, :], u0[gi][0], u1[gi][0]], axis=2)
            v_ref = mx.concatenate([sink_cache[gi].values[:, :, :sink_len, :], u0[gi][1], u1[gi][1]], axis=2)
            assert mx.array_equal(c_dir[gi].keys, k_ref).item()
            assert mx.array_equal(c_dir[gi].values, v_ref).item()

    # Explicitly verify fused Metal direct8 BF16 GPU path (h=2, dim=128, 3 segs, trim=4) is bit-exact!
    bf_sink = [
        SimpleNamespace(
            keys=mx.random.normal((1, 2, 8, 128)).astype(mx.bfloat16),
            values=mx.random.normal((1, 2, 8, 128)).astype(mx.bfloat16),
        )
        if i in global_indices
        else None
        for i in range(max(global_indices) + 1)
    ]
    bf_raw = [
        {
            gi: (
                mx.random.normal((1, 2, seg_t, 128)).astype(mx.bfloat16),
                mx.random.normal((1, 2, seg_t, 128)).astype(mx.bfloat16),
            )
            for gi in global_indices
        }
        for seg_t in (19, 13, 17)
    ]
    for codec_name in (CODEC_RHT_LM_K3V2, CODEC_CHAINLOOP_K322_V2, CODEC_MIDLOOP_K322_V2):
        p_map = loop_chain_parents(model, global_indices, codec=codec_name)
        bf_segs = [
            SimpleNamespace(
                global_kv=pack_global_kv_rht(r, global_indices, codec_name, p_map),
                codec=codec_name,
            )
            for r in bf_raw
        ]
        mounted_dir, ev_dir = mount_rht_segments(bf_sink, 8, global_indices, bf_segs, 4, codec_name, p_map)
        mx.eval(ev_dir)
        u_parts = [
            unpack_segment_rht(s, global_indices, p_map, trim=4 if idx == 2 else 0, out_dtype=mx.bfloat16)
            for idx, s in enumerate(bf_segs)
        ]
        for gi in global_indices:
            k_ref = mx.concatenate([bf_sink[gi].keys] + [u[gi][0] for u in u_parts], axis=2)
            v_ref = mx.concatenate([bf_sink[gi].values] + [u[gi][1] for u in u_parts], axis=2)
            assert mx.array_equal(mounted_dir[gi][0], k_ref).item()
            assert mx.array_equal(mounted_dir[gi][1], v_ref).item()

    # Mixed-codec mount (affine4 + midloop_k322_v2) falls back cleanly.
    c_mix, rep_mix, tot_mix, _, _, _ = reloaded.assemble_cache(
        model, tok, "inkling-loop", [s1_a4.segment_id, s2_mid.segment_id]
    )
    assert rep_mix == [] and c_mix[global_indices[0]].offset == tot_mix

    # InklingSegmentPrefixLoader + CompiledInklingTailStep work directly over midloop_k322_v2.
    loader = InklingSegmentPrefixLoader(store_mid)
    pref_cache, pref_toks = loader.prepare_prefix(model, tok, "inkling-loop", [f1, f2])
    assert pref_toks == sink_len + s1_ch.tokens + s2_ch.tokens
    lora_params = init_inkling_alora(model, global_rank=2, swa_rank=2, seed=3)
    for idx in lora_params:
        for name, (a, b) in lora_params[idx].items():
            lora_params[idx][name] = (a, mx.full(b.shape, 0.05, dtype=b.dtype))
    option_ids = mx.array([5, 6], dtype=mx.int32)
    step = CompiledInklingTailStep(
        model,
        option_ids,
        lambda lg, y: mx.mean(mx.logsumexp(lg, axis=-1) - lg[mx.arange(lg.shape[0]), y]),
        prefix_bucket_step=16,
        tail_bucket_step=8,
        swa_bucket_step=8,
    )
    loss, grads = step(lora_params, [pref_cache], [[1, 2, 3, 4]], mx.array([0], dtype=mx.int32))
    mx.eval(loss, grads)
    assert np.isfinite(float(loss.item()))
    assert all(float(mx.max(mx.abs(gb)).item()) > 0.0 for lg in grads.values() for _, gb in lg.values())


def test_segment_disk_lru_eviction_and_restart_trim(tmp_path):
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()

    probe_dir = tmp_path / "probe"
    probe = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=probe_dir)
    s_probe, _ = probe.build_segment(
        model, tok, "inkling-test", "p.rs", "pub fn probe() -> i32 { 1 }"
    )
    one_entry_bytes = probe.stats()["disk_bytes"]
    assert one_entry_bytes > 0

    lru_dir = tmp_path / "lru"
    store = InklingSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=lru_dir,
        max_disk_bytes=int(one_entry_bytes * 2.5),
    )
    sa, _ = store.build_segment(
        model, tok, "inkling-test", "a.rs", "pub fn alpha() -> i32 { 1 }"
    )
    sb, _ = store.build_segment(
        model, tok, "inkling-test", "b.rs", "pub fn beta_() -> i32 { 2 }"
    )
    assert store.stats()["disk_segments"] == 2
    assert store.stats()["disk_evictions"] == 0

    # Touch A so B is the LRU victim on disk when C arrives.
    assert store.get(sa.segment_id) is not None
    sc, _ = store.build_segment(
        model, tok, "inkling-test", "c.rs", "pub fn gamma() -> i32 { 3 }"
    )
    st = store.stats()
    assert st["disk_segments"] == 2
    assert st["disk_evictions"] == 1
    assert st["disk_bytes"] <= st["max_disk_bytes"]
    assert (lru_dir / f"{sa.segment_id}.safetensors").is_file()
    assert (lru_dir / f"{sc.segment_id}.safetensors").is_file()
    assert not (lru_dir / f"{sb.segment_id}.safetensors").exists()
    assert not (lru_dir / f"{sb.segment_id}.json").exists()

    # Re-opening with a tighter cap trims oldest on-disk entries at startup.
    tight = InklingSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=lru_dir,
        max_disk_bytes=int(one_entry_bytes * 1.4),
    )
    assert tight.stats()["disk_segments"] == 1
    assert tight.stats()["disk_bytes"] <= tight.stats()["max_disk_bytes"]
    assert tight.stats()["disk_evictions"] == 1

    # max_disk_bytes=0 disables disk writes cleanly.
    zero_dir = tmp_path / "zero"
    zero_store = InklingSegmentStore(
        max_bytes=16 * 1024 * 1024, disk_dir=zero_dir, max_disk_bytes=0
    )
    zero_store.build_segment(
        model, tok, "inkling-test", "z.rs", "pub fn zero() -> i32 { 0 }"
    )
    assert list(zero_dir.iterdir()) == []
    assert zero_store.stats()["disk_segments"] == 0


def test_segments_check_endpoint_and_chat_adapter(monkeypatch, tmp_path):
    mx.random.seed(7)
    text_args = TextArgs(
        hidden_size=128,
        num_hidden_layers=4,
        vocab_size=128,
        unpadded_vocab_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=128,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0, 2],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=64,
        expert_formats=["nvfp4"] * 4,
    )
    body = Inkling2TextModel(text_args)
    lm_head = nn.Linear(128, 128, bias=False)
    mx.eval(body.parameters(), lm_head.parameters())

    class _InklingWrapper:
        def __init__(self):
            self.args = SimpleNamespace(text=text_args)
            self.model = body
            self.layers = body.layers
            self.lm_head = lm_head
            self._softcap = 30.0

        def make_cache(self):
            cache = []
            for kv_idx, _ in body.cache_layout():
                if kv_idx is None:
                    cache.append(inkling_cache.ArraysCache(window=8))
                else:
                    cache.append(KVCache())
                    cache.append(ArraysCache(4))
            return cache

        def restore_cache(self, cache):
            return cache

        def __call__(self, inputs, cache=None):
            return lm_head(body(inputs, cache, None, capture={}))

    model = _InklingWrapper()
    tok = _TinyInklingTokenizer()

    adapter_dir = tmp_path / "test-alora"
    lora_params = init_inkling_alora(model, global_rank=2, swa_rank=2, seed=5)
    for idx in lora_params:
        for name, (a, b) in lora_params[idx].items():
            lora_params[idx][name] = (a, mx.full(b.shape, 0.5, dtype=b.dtype))
    export_inkling_peft_adapter(lora_params, adapter_dir)

    class _FakeEngine(BaseEngine):
        def __init__(self, m, t):
            self.model = m
            self._model = m
            self._tokenizer = t

        @property
        def model_name(self) -> str:
            return "inkling-loop"

        @property
        def tokenizer(self):
            return self._tokenizer

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        async def generate(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_generate(self, *args, **kwargs):
            raise NotImplementedError

        async def chat(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_chat(self, *args, **kwargs):
            raise NotImplementedError

        @property
        def model_type(self) -> str:
            return "inkling2_loop"

        def get_stats(self):
            return {}

        def get_cache_stats(self):
            return {}

        def get_model_info(self):
            return {}

    engine = _FakeEngine(model, tok)

    class _FakePool:
        _entries = {}
        _scheduler_config = None

        def resolve_model_id(self, model_id, settings_manager=None):
            del settings_manager
            return model_id

        def get_entry(self, model_id):
            del model_id
            return SimpleNamespace(engine_type="llm")

        async def get_engine(self, model_id, _lease=False):
            del model_id, _lease
            return engine

        async def release_engine(self, model_id):
            del model_id

        def lora_adapters(self):
            return {"test-alora": str(adapter_dir)}

        def discover_models(self):
            return None

    disk_dir = tmp_path / "segs"
    store = InklingSegmentStore(
        max_bytes=16 * 1024 * 1024, disk_dir=disk_dir, max_disk_bytes=32 * 1024 * 1024
    )
    monkeypatch.setattr(server._server_state, "engine_pool", _FakePool())
    monkeypatch.setattr(server._server_state, "inkling_segment_store", store)
    monkeypatch.setattr(
        server._server_state, "inkling_adapter_registry", InklingAdapterRegistry()
    )
    monkeypatch.setattr(server._server_state, "api_key", None)

    client = TestClient(server.app)

    r_seg = client.post(
        "/v1/segments",
        json={
            "model": "inkling-loop",
            "path": "src/lib.rs",
            "content": "pub fn answer() -> i32 { 42 }",
            "frame": "custom-frame-v1",
            "codec": CODEC_AFFINE4_G64,
        },
    )
    assert r_seg.status_code == 200
    seg_data = r_seg.json()
    seg_id = seg_data["segment"]
    assert seg_data["codec"] == CODEC_AFFINE4_G64
    assert seg_data["frame"] == "custom-frame-v1"

    # Simulate restart with cold RAM store backed by same SSD directory.
    cold_store = InklingSegmentStore(
        max_bytes=16 * 1024 * 1024, disk_dir=disk_dir, max_disk_bytes=32 * 1024 * 1024
    )
    monkeypatch.setattr(server._server_state, "inkling_segment_store", cold_store)

    r_chk = client.post(
        "/v1/segments/check",
        json={
            "model": "inkling-loop",
            "segments": [seg_id, "missing-seg"],
            "frame": "custom-frame-v1",
        },
    )
    assert r_chk.status_code == 200
    chk = r_chk.json()
    assert chk == {
        "present": [seg_id],
        "missing": ["missing-seg"],
        "hits": 1,
        "total": 2,
    }
    # Check must not fault SSD tensors into RAM.
    assert len(cold_store) == 0

    # Wrong frame reports missing.
    r_wrong = client.post(
        "/v1/segments/check",
        json={"model": "inkling-loop", "segments": [seg_id], "frame": "other-frame"},
    )
    assert r_wrong.status_code == 200
    assert r_wrong.json()["missing"] == [seg_id]

    # Chat completions with segments + optional adapter activates the resident aLoRA.
    r_base = client.post(
        "/v1/chat/completions",
        json={
            "model": "inkling-loop",
            "segments": [seg_id],
            "segment_frame": "custom-frame-v1",
            "messages": [{"role": "user", "content": "What does answer return?"}],
            "max_tokens": 6,
            "temperature": 0.0,
        },
    )
    assert r_base.status_code == 200
    r_adapted = client.post(
        "/v1/chat/completions",
        json={
            "model": "inkling-loop",
            "segments": [seg_id],
            "segment_frame": "custom-frame-v1",
            "adapter": "test-alora",
            "messages": [{"role": "user", "content": "What does answer return?"}],
            "max_tokens": 6,
            "temperature": 0.0,
        },
    )
    assert r_adapted.status_code == 200
    assert r_adapted.json()["choices"][0]["message"]["content"] != (
        r_base.json()["choices"][0]["message"]["content"]
    )

    r_bad_adapter = client.post(
        "/v1/chat/completions",
        json={
            "model": "inkling-loop",
            "segments": [seg_id],
            "segment_frame": "custom-frame-v1",
            "adapter": "does-not-exist",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 4,
        },
    )
    assert r_bad_adapter.status_code == 404


def test_muse_glimmer_nope_segment_store_rht_decide_and_chat(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from mlx.utils import tree_map

    from omlx import server
    from omlx.cache.inkling_segments import (
        CODEC_RHT_LM_K3V2,
        InklingAdapterRegistry,
        InklingSegmentStore,
        _global_kv_indices,
        is_inkling_model,
    )
    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )

    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models.muse_glimmer.config import TextConfig
    from mlx_vlm.models.muse_glimmer.language import LanguageModel

    mx.random.seed(31)
    cfg = TextConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=256,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0],
    )
    lm = LanguageModel(cfg)
    lm.update(tree_map(lambda a: a.astype(mx.bfloat16), lm.parameters()))
    mx.eval(lm.parameters())
    vlm_wrap = SimpleNamespace(language_model=lm)
    assert is_inkling_model(lm)
    assert is_inkling_model(vlm_wrap)
    assert _global_kv_indices(lm) == [1]

    class _GlimmerTok(_TinyInklingTokenizer):
        chat_template = "glimmer"

        def apply_chat_template(
            self,
            messages,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=False,
            reasoning_effort="xhigh",
        ):
            if reasoning_effort == "none":
                raise ValueError("Unsupported reasoning_effort: none")
            out = ""
            for m in messages:
                out += f"<|start|>{m['role']}<|message|>{m['content']}<|eot|>"
            if continue_final_message and out.endswith("<|eot|>"):
                out = out[: -len("<|eot|>")]
            if add_generation_prompt:
                out += "<|start|>assistant"
            return out

    tok = _GlimmerTok()
    disk_dir = tmp_path / "glimmer_segs"
    store = InklingSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=disk_dir,
        codec=CODEC_RHT_LM_K3V2,
        max_disk_bytes=32 * 1024 * 1024,
    )

    seg_a, built_a = store.build_segment(
        vlm_wrap, tok, "glimmer-30b", "src/auth.rs", "pub const SALT: u32 = 7;", keep_tail=True
    )
    assert built_a and seg_a.codec == CODEC_RHT_LM_K3V2 and list(seg_a.global_kv) == [1]
    assert seg_a.tail is not None and seg_a.tail[0][0] == "rotating"

    batch_out = store.build_segments(
        vlm_wrap,
        tok,
        "glimmer-30b",
        [
            ("src/auth.rs", "pub const SALT: u32 = 7;"),
            ("src/router.rs", "pub const RETRY: u32 = 375;"),
        ],
    )
    assert [b for _, b in batch_out] == [False, True]
    seg_b = batch_out[1][0]

    # Cold store reloads from disk and passes /v1/segments/check + /v1/systemone + /v1/chat/completions.
    cold_store = InklingSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=disk_dir,
        codec=CODEC_RHT_LM_K3V2,
        max_disk_bytes=32 * 1024 * 1024,
    )
    from omlx.engine.base import BaseEngine

    class _FakeGlimmerEngine(BaseEngine):
        def __init__(self, vlm_model, tokenizer):
            self._vlm_model = vlm_model
            self._tok = tokenizer

        @property
        def model_name(self) -> str:
            return "glimmer-30b"

        @property
        def model_type(self) -> str:
            return "vlm"

        @property
        def tokenizer(self):
            return self._tok

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def generate(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_generate(self, *args, **kwargs):
            raise NotImplementedError

        async def chat(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_chat(self, *args, **kwargs):
            raise NotImplementedError

        def get_stats(self):
            return {}

        def get_cache_stats(self):
            return {}

        def get_model_info(self):
            return {}

    engine = _FakeGlimmerEngine(vlm_wrap, tok)

    class _Pool:
        _entries = {}
        _scheduler_config = None

        def resolve_model_id(self, model_id, settings_manager=None):
            del settings_manager
            return model_id

        def get_entry(self, model_id):
            del model_id
            return SimpleNamespace(engine_type="vlm")

        async def get_engine(self, model_id, **kwargs):
            del model_id, kwargs
            return engine

        async def release_engine(self, model_id):
            del model_id

    monkeypatch.setattr(server._server_state, "engine_pool", _Pool())
    monkeypatch.setattr(server._server_state, "inkling_segment_store", cold_store)
    monkeypatch.setattr(
        server._server_state, "inkling_adapter_registry", InklingAdapterRegistry()
    )
    monkeypatch.setattr(server._server_state, "api_key", None)

    client = TestClient(server.app)
    r_chk = client.post(
        "/v1/segments/check",
        json={"model": "glimmer-30b", "segments": [seg_a.segment_id, seg_b.segment_id]},
    )
    assert r_chk.status_code == 200 and r_chk.json()["hits"] == 2

    r_dec = client.post(
        "/v1/systemone",
        json={
            "model": "glimmer-30b",
            "state": {"segments": [seg_a.segment_id, seg_b.segment_id]},
            "questions": {"ok": {"type": "noul", "instructions": "Valid?"}},
        },
    )
    assert r_dec.status_code == 200
    assert r_dec.json()["usage"]["cached_tokens"] > 0

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "glimmer-30b",
            "segments": [seg_a.segment_id, seg_b.segment_id],
            "messages": [{"role": "user", "content": "Summarize."}],
            "max_tokens": 5,
            "temperature": 0.0,
        },
    )
    assert r_chat.status_code == 200
    assert r_chat.json()["usage"]["prompt_tokens"] > 0


def test_rht_codec_luts_and_pack_unpack_safe_on_worker_thread():
    from concurrent.futures import ThreadPoolExecutor

    from omlx.cache.inkling_rht_codec import (
        CODEC_MIDLOOP_K322_V2,
        CODEC_RHT_LM_K3V2,
        _codec_luts,
        mount_rht_segments,
        pack_global_kv_rht,
    )

    def _run_in_worker():
        mx.random.seed(41)
        for codec in (CODEC_RHT_LM_K3V2, CODEC_MIDLOOP_K322_V2):
            luts = _codec_luts(codec)
            mx.eval(*luts)
            raw = {
                0: (
                    mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16),
                    mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16),
                ),
                1: (
                    mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16),
                    mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16),
                ),
            }
            parents = {1: 0} if codec == CODEC_MIDLOOP_K322_V2 else {}
            packed = pack_global_kv_rht(raw, [0, 1], codec, parents)
            mx.eval([a for pair in packed.values() for part in pair for a in part])
            sink = [
                SimpleNamespace(
                    keys=mx.zeros((1, 2, 4, 128), dtype=mx.bfloat16),
                    values=mx.zeros((1, 2, 4, 128), dtype=mx.bfloat16),
                ),
                SimpleNamespace(
                    keys=mx.zeros((1, 2, 4, 128), dtype=mx.bfloat16),
                    values=mx.zeros((1, 2, 4, 128), dtype=mx.bfloat16),
                ),
            ]
            seg = SimpleNamespace(global_kv=packed, codec=codec, tokens=16)
            mounted, to_eval = mount_rht_segments(sink, 4, [0, 1], [seg], 0, codec, parents)
            mx.eval(to_eval)
            assert mounted[0][0].shape == (1, 2, 20, 128)
            assert mounted[1][1].shape == (1, 2, 20, 128)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(_run_in_worker).result()


def test_kv_segment_store_rename_aliases_and_remote_sync_endpoints(tmp_path, monkeypatch):
    import httpx
    from omlx.cache.kv_segments import (
        InklingSegment,
        InklingSegmentStore,
        KVSegment,
        KVSegmentStore,
        is_inkling_model,
        is_segment_model,
    )

    assert KVSegment is InklingSegment
    assert KVSegmentStore is InklingSegmentStore
    assert is_segment_model is is_inkling_model
    assert server.get_segment_store is server.get_inkling_segment_store

    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    assert is_segment_model(model)

    upstream_dir = tmp_path / "upstream"
    downstream_dir = tmp_path / "downstream"
    upstream = KVSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=upstream_dir,
        codec=CODEC_RHT_LM_K3V2,
    )
    seg, built = upstream.build_segment(
        model, tok, "tiny-model", "src/lib.rs", "pub const MAGIC: u32 = 42;"
    )
    assert built is True

    exported = upstream.export_segment_bytes(seg.segment_id)
    assert exported is not None
    meta, weights = exported
    assert meta["segment_id"] == seg.segment_id
    assert meta["model_key"] == "tiny-model"
    assert len(weights) > 0
    assert upstream.get_segment_meta(seg.segment_id) == meta

    # Direct import_segment_bytes + idempotency + validation checks.
    direct = KVSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path / "direct")
    with pytest.raises(ValueError, match="model_key"):
        direct.import_segment_bytes(meta, weights, expected_model_key="other-model")
    with pytest.raises(ValueError, match="kv_indices"):
        direct.import_segment_bytes(meta, weights, expected_kv_indices=[99])
    imp_seg, imported = direct.import_segment_bytes(
        meta, weights, expected_model_key="tiny-model", expected_kv_indices=[0]
    )
    assert imported is True and imp_seg.segment_id == seg.segment_id
    _, imported_again = direct.import_segment_bytes(meta, weights)
    assert imported_again is False

    # HTTP endpoints: GET /meta, GET /weights, POST /import, GET /stats.
    monkeypatch.setattr(server._server_state, "inkling_segment_store", upstream)
    assert server._server_state.segment_store is upstream
    monkeypatch.setattr(server._server_state, "api_key", None)
    client = TestClient(server.app)

    r_meta = client.get(f"/v1/segments/{seg.segment_id}/meta")
    assert r_meta.status_code == 200
    assert r_meta.json()["segment_id"] == seg.segment_id

    r_weights = client.get(f"/v1/segments/{seg.segment_id}/weights")
    assert r_weights.status_code == 200
    assert r_weights.content == weights

    assert client.get("/v1/segments/doesnotexist/meta").status_code == 404
    assert client.get("/v1/segments/doesnotexist/weights").status_code == 404

    # Switch server to fresh downstream store and push via POST /v1/segments/import.
    pushed_store = KVSegmentStore(
        max_bytes=16 * 1024 * 1024, disk_dir=tmp_path / "pushed"
    )
    monkeypatch.setattr(server._server_state, "inkling_segment_store", pushed_store)
    meta_b64 = base64.b64encode(json.dumps(meta).encode("utf-8")).decode("ascii")
    r_imp = client.post(
        "/v1/segments/import",
        content=weights,
        headers={
            "Content-Type": "application/octet-stream",
            "X-Segment-Meta-B64": meta_b64,
        },
    )
    assert r_imp.status_code == 200
    assert r_imp.json()["imported"] is True
    assert r_imp.json()["segment"] == seg.segment_id
    assert pushed_store.has_segment(seg.segment_id, "tiny-model")

    # Missing header or empty body -> 400.
    assert client.post("/v1/segments/import", content=weights).status_code == 400
    assert (
        client.post(
            "/v1/segments/import",
            content=b"",
            headers={"X-Segment-Meta": json.dumps(meta)},
        ).status_code
        == 400
    )

    r_stats = client.get("/v1/segments/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["segments"] == 1
    assert r_stats.json()["upstream_fetches"] == 0

    # Pull-on-miss via upstream_url: downstream store starts completely empty,
    # resolves missing_segments against upstream, pulls weights over HTTP, and
    # scores + generates with zero local prefill.
    def _mock_upstream(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/segments/check":
            body = json.loads(request.content)
            miss = upstream.missing_segments(
                body["model"], body["segments"], body.get("frame", "file_v1")
            )
            return httpx.Response(200, json={"missing": miss})
        if path.endswith("/meta"):
            sid = path.split("/")[-2]
            m = upstream.get_segment_meta(sid)
            return httpx.Response(200, json=m) if m else httpx.Response(404)
        if path.endswith("/weights"):
            sid = path.split("/")[-2]
            exp = upstream.export_segment_bytes(sid)
            return httpx.Response(200, content=exp[1]) if exp else httpx.Response(404)
        return httpx.Response(404)

    downstream = KVSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=downstream_dir,
        codec=CODEC_RHT_LM_K3V2,
        upstream_url="http://packer.test:8010",
    )
    downstream._http = httpx.Client(transport=httpx.MockTransport(_mock_upstream))

    assert downstream.missing_segments("tiny-model", [seg.segment_id, "absent"]) == [
        "absent"
    ]
    assert downstream.stats()["segments"] == 0

    out = downstream.decide_segments(
        model,
        tok,
        "tiny-model",
        [seg.segment_id],
        [
            PredicateQuestion(
                type="predicate", name="has_magic", instructions="Does MAGIC equal 42?"
            )
        ],
    )
    assert out["cached_tokens"] > 0
    assert downstream.stats()["upstream_fetches"] == 1
    assert downstream.has_segment(seg.segment_id, "tiny-model")
    assert (downstream_dir / f"{seg.segment_id}.safetensors").is_file()

    # Second call hits local RAM without another upstream fetch.
    out2 = downstream.generate_segments(
        model,
        tok,
        "tiny-model",
        [seg.segment_id],
        [{"role": "user", "content": "What is MAGIC?"}],
        max_tokens=4,
    )
    assert out2["cached_tokens"] > 0
    assert downstream.stats()["upstream_fetches"] == 1


def test_mounted_chat_routes_through_scheduler_with_tools_and_custom_system(
    tmp_path, monkeypatch
):
    from omlx.cache.kv_segments import KVSegmentStore, _SENTINEL
    from omlx.engine.base import GenerationOutput
    from omlx.request import Request, SamplingParams
    from omlx.scheduler import Scheduler

    class _ToolAwareTokenizer(_TinyInklingTokenizer):
        chat_template = "tool-aware"

        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=False,
            reasoning_effort="none",
        ):
            del tokenize, reasoning_effort
            parts = ["<sys>"]
            if tools:
                names = ",".join(t["function"]["name"] for t in tools)
                parts.append(f"<tools:{names}>")
            for msg in messages:
                parts.append(f"<{msg['role']}>{msg.get('content', '')}")
                if not (continue_final_message and msg is messages[-1]):
                    parts.append("</msg>")
            if add_generation_prompt:
                parts.append("<assistant>")
            return "".join(parts)

    model = _TinyInklingModel(window=8)
    tok = _ToolAwareTokenizer()
    store = KVSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    seg, built = store.build_segment(
        model, tok, "tiny-seg", "src/auth.rs", "pub const SALT: u32 = 7;"
    )
    assert built is True

    # Verify custom_sink_ids mounts system+tools prefix ahead of pre-packed segments
    # and caches the custom sink across turns without re-packing seg.
    custom_ids = tok.encode("<sys><tools:read_file><user>Reference files:\n")
    cache1, _, total1, reused1, _, cold1 = store.assemble_cache(
        model, tok, "tiny-seg", [seg.segment_id], custom_sink_ids=custom_ids
    )
    assert reused1 == len(custom_ids) + seg.tokens == total1
    assert cache1[0].offset == reused1
    assert len(store._custom_sinks) == 1
    cache2, _, _, reused2, _, cold2 = store.assemble_cache(
        model, tok, "tiny-seg", [seg.segment_id], custom_sink_ids=custom_ids
    )
    assert reused2 == reused1 and len(store._custom_sinks) == 1
    assert (cold1, cold2) == (len(custom_ids), 0)

    chat_messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Inspect src/auth.rs"},
    ]
    chat_sink = len(tok.encode("<sys><system>Be brief.</msg><user>Reference files:\n"))
    cold_out, warm_out = (
        store.generate_segments(
            model, tok, "tiny-seg", [seg.segment_id], chat_messages, max_tokens=1
        )
        for _ in range(2)
    )
    assert cold_out["cached_tokens"] == seg.tokens
    assert warm_out["cached_tokens"] == seg.tokens + chat_sink
    assert cold_out["prompt_tokens"] == warm_out["prompt_tokens"]

    # Verify Scheduler._prepare_prefix_cache_for_request preserves prebuilt prompt_cache
    # without running prefix-cache lookup.
    sched = Scheduler.__new__(Scheduler)
    sched._prefix_cache_prepared = set()
    req_obj = Request(
        request_id="req-prebuilt",
        prompt=[1, 2, 3, 4],
        sampling_params=SamplingParams(max_tokens=4),
        skip_cache_store=True,
        bypass_prefix_cache=True,
    )
    req_obj.prompt_cache = cache2
    req_obj.cached_tokens = reused2
    req_obj.remaining_tokens = [3, 4]
    sched._prepare_prefix_cache_for_request(req_obj)
    assert "req-prebuilt" in sched._prefix_cache_prepared
    assert req_obj.prompt_cache is cache2
    assert req_obj.cached_tokens == reused2
    assert req_obj.remaining_tokens == [3, 4]

    # Verify POST /v1/chat/completions on BatchedEngine routes through the real
    # create_chat_completion path, forwarding tools + prebuilt_prompt_cache +
    # prebuilt_cached_tokens + prebuilt_remaining_tokens and returning tool_calls.
    captured: dict[str, Any] = {}
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._model_name = "tiny-seg"
    engine._model = model
    engine._tokenizer = tok
    engine._loaded = True
    engine._engine = None
    engine.lora_adapters = None
    engine._lora_default = None
    engine.specprefill_draft_path = None
    engine._grammar_compiler = None

    def _prepare_chat_prompt(messages, tools=None, chat_template_kwargs=None, is_partial=None):
        del chat_template_kwargs, is_partial
        rendered = tok.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True
        )
        return rendered, tok.encode(rendered)

    async def _preflight_chat(messages, tools=None, request_id=None, **kwargs):
        del messages, tools, request_id
        captured["preflight_remaining"] = kwargs.get("prebuilt_remaining_tokens")

    async def _chat(messages, **kwargs):
        captured["chat_messages"] = messages
        captured["chat_kwargs"] = dict(kwargs)
        return GenerationOutput(
            text="",
            prompt_tokens=len(kwargs["_prepared_prompt"][1]),
            completion_tokens=6,
            finish_reason="tool_calls",
            cached_tokens=kwargs["prebuilt_cached_tokens"],
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "read_file",
                    "arguments": '{"path":"src/auth.rs"}',
                }
            ],
        )

    async def _stream_chat(messages, **kwargs):
        captured["stream_kwargs"] = dict(kwargs)
        yield GenerationOutput(
            text="SALT is 7",
            new_text="SALT is 7",
            prompt_tokens=len(kwargs["_prepared_prompt"][1]),
            completion_tokens=3,
            finished=True,
            finish_reason="stop",
            cached_tokens=kwargs["prebuilt_cached_tokens"],
        )

    engine.prepare_chat_prompt = _prepare_chat_prompt
    engine.preflight_chat = _preflight_chat
    engine.chat = _chat
    engine.stream_chat = _stream_chat

    class _Pool:
        _entries = {}
        _scheduler_config = None

        def resolve_model_id(self, model_id, settings_manager=None):
            del settings_manager
            return model_id

        def get_entry(self, model_id):
            del model_id
            return SimpleNamespace(
                engine_type="llm",
                model_context_length=32768,
                preserve_thinking_default=False,
                config_model_type="inkling2",
            )

        async def get_engine(self, model_id, **kwargs):
            del model_id, kwargs
            return engine

        async def release_engine(self, model_id):
            del model_id

    monkeypatch.setattr(server._server_state, "engine_pool", _Pool())
    monkeypatch.setattr(server._server_state, "inkling_segment_store", store)
    monkeypatch.setattr(server._server_state, "api_key", None)
    monkeypatch.setattr(server._server_state, "settings_manager", None)

    client = TestClient(server.app)
    tools_payload = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "tiny-seg",
            "segments": [seg.segment_id],
            "tools": tools_payload,
            "tool_choice": "auto",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Inspect src/auth.rs"},
            ],
            "max_tokens": 32,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"
    assert body["usage"]["prompt_tokens_details"]["cached_tokens"] > seg.tokens

    ck = captured["chat_kwargs"]
    assert ck["prebuilt_prompt_cache"] is not None
    assert ck["prebuilt_cached_tokens"] > seg.tokens
    assert not ck.get("skip_cache_store")
    assert not ck.get("bypass_prefix_cache")
    prefix_text = (
        "<sys><tools:read_file><system>Be concise.</msg><user>Reference files:\n"
    )
    assert ck["mounted_cache_key"] == (
        "tiny-seg",
        (seg.segment_id,),
        "inkling-file-v1",
        tuple(tok.encode(prefix_text)),
        False,
    )
    assert ck["tools"] is not None and ck["tools"][0]["function"]["name"] == "read_file"
    assert _SENTINEL not in ck["_prepared_prompt"][0]
    assert captured["preflight_remaining"] == ck["prebuilt_remaining_tokens"]

    # tool_choice="none" keeps tools uncallable and suppresses tool calling.
    resp_none = client.post(
        "/v1/chat/completions",
        json={
            "model": "tiny-seg",
            "segments": [seg.segment_id],
            "tools": tools_payload,
            "tool_choice": "none",
            "messages": [{"role": "user", "content": "What is SALT?"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert resp_none.status_code == 200
    assert "SALT is 7" in resp_none.text
    sk = captured["stream_kwargs"]
    assert "tools" not in sk
    assert sk["prebuilt_prompt_cache"] is not None

    # An explicit cache opt-out still reaches the engine on the mounted path.
    resp_off = client.post(
        "/v1/chat/completions",
        headers={"X-oMLX-Cache": "off"},
        json={
            "model": "tiny-seg",
            "segments": [seg.segment_id],
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert resp_off.status_code == 200
    assert captured["chat_kwargs"]["bypass_prefix_cache"] is True

    # Missing segment returns 409 before scheduling.
    resp_409 = client.post(
        "/v1/chat/completions",
        json={
            "model": "tiny-seg",
            "segments": ["missing-seg"],
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert resp_409.status_code == 409
    assert resp_409.json() == {"missing": ["missing-seg"]}


def test_frame24_chat_direct_legal_mass_prefix_reuse_and_clear_cache(
    tmp_path, monkeypatch
):
    from omlx.api.decisions import decisions_request, systemone_answers
    from omlx.api.systemone_models import SystemOneRequest
    from omlx.cache.inkling_segments import (
        FRAME_CHAT_DIRECT,
        _build_tail_inputs,
        _chat_direct_tail_ids,
    )
    from omlx.cache.kv_segments import KVSegmentStore

    class _InklingFrame24Tokenizer:
        chat_template = "<|message_user|><|content_text|><|end_message|><|message_model|><|content_text|>"
        _SPECIAL = {
            "<|unused_200053|>": 120,
            "<|end_message|>": 121,
            "<|message_model|>": 122,
            "<|content_text|>": 123,
            "YES": 124,
            "NO": 125,
            "UNKNOWN": 126,
        }

        def __init__(self):
            self.encoded_texts: list[str] = []

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            self.encoded_texts.append(text)
            if text in self._SPECIAL:
                return [self._SPECIAL[text]]
            ids: list[int] = []
            i = 0
            while i < len(text):
                matched = False
                for tok_s, tid in self._SPECIAL.items():
                    if text.startswith(tok_s, i):
                        ids.append(tid)
                        i += len(tok_s)
                        matched = True
                        break
                if not matched:
                    ids.append(ord(text[i]) % 110 + 1)
                    i += 1
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return "".join(chr((i - 1) % 95 + 32) for i in ids)

        def apply_chat_template(
            self,
            messages,
            *,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=False,
            reasoning_effort="none",
        ):
            del tokenize, add_generation_prompt, continue_final_message, reasoning_effort
            out = []
            for m in messages:
                out.append(f"<|message_{m['role']}|><|content_text|>{m['content']}<|end_message|>")
            return "".join(out)

    class _TinyHiddenModel(_TinyInklingModel):
        """Model exposing .model() + .lm_head + ._softcap + ._vocab_bias like Inkling 2."""

        def __init__(self):
            super().__init__(vocab=128, head_dim=64, window=8)
            self.lm_head = nn.Linear(64, 128, bias=False)
            self._softcap = 30.0
            self._vocab_bias = mx.where(mx.arange(128) < 127, 0.0, -mx.inf).astype(
                mx.float32
            )
            # Bias YES/NO/UNKNOWN rows strongly so legal_mass is well-defined & testable.
            w = mx.zeros((128, 64), dtype=mx.bfloat16)
            w[124] = mx.ones((64,), dtype=mx.bfloat16) * 0.5  # YES
            w[125] = mx.ones((64,), dtype=mx.bfloat16) * 0.2  # NO
            w[126] = mx.ones((64,), dtype=mx.bfloat16) * 0.1  # UNKNOWN
            self.lm_head.weight = w
            mx.eval(self.lm_head.weight, self._vocab_bias)

            owner = self

            class _CallableBody(_TinyInklingBody):
                def __call__(self, inputs, cache=None, *args, **kwargs):
                    del args, kwargs
                    x = owner.embed[inputs]
                    k_in = x[:, None, :, :]
                    if cache is not None:
                        c0 = cache[0]
                        if hasattr(c0, "update_and_fetch"):
                            _, v_all = c0.update_and_fetch(k_in, k_in)
                        else:
                            pv = mx.broadcast_to(
                                c0.values,
                                (x.shape[0], *c0.values.shape[1:]),
                            )
                            v_all = mx.concatenate([pv, k_in], axis=2)
                        ctx = mx.mean(v_all, axis=2)
                        return x + 0.2 * ctx
                    return x

            self.model = _CallableBody(window=8)

        def logits_from_hidden(self, h):
            logits = self.lm_head(h).astype(mx.float32)
            logits = self._softcap * mx.tanh(logits / self._softcap)
            return logits + self._vocab_bias

    model = _TinyHiddenModel()
    tok = _InklingFrame24Tokenizer()

    # 1. _build_tail_inputs omits leading '\n' before <|unused_200053|> in frame/2.4.
    tail_24, _ = _build_tail_inputs(
        model, tok, "<|unused_200053|>\ndiff +1", None, frame=FRAME_CHAT_DIRECT
    )
    assert tail_24[0] == 120, f"Expected bridge token first without leading newline, got {tail_24[:3]}"
    tail_default, _ = _build_tail_inputs(
        model, tok, "<|unused_200053|>\ndiff +1", None
    )
    assert tail_default[0] != 120

    # 2. _chat_direct_tail_ids emits exact chat_direct prompt with no Options: A/B/C and no Answer:.
    tok.encoded_texts.clear()
    q_ids = _chat_direct_tail_ids(
        tok,
        "Does this diff break tests?",
        [("YES", "breaks"), ("NO", "safe"), ("UNKNOWN", "unclear")],
    )
    rendered_q = tok.encoded_texts[-1]
    assert "Question: Does this diff break tests?" in rendered_q
    assert "Answer with exactly one word: YES, NO, or UNKNOWN.<|end_message|><|message_model|><|content_text|>" in rendered_q
    assert "Options:" not in rendered_q
    assert "Answer:" not in rendered_q
    assert q_ids[-3:] == [121, 122, 123]

    # 3. Clear-cache tracking + mounted prefix reuse across non-empty trailing_text calls.
    clear_calls = []
    real_clear = mx.clear_cache

    def _counting_clear():
        clear_calls.append(1)
        real_clear()

    monkeypatch.setattr(mx, "clear_cache", _counting_clear)

    store = KVSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    seg, _ = store.build_segment(
        model, tok, "instinct-test", "src/lib.rs", "pub fn f() {}", frame=FRAME_CHAT_DIRECT
    )
    assert len(clear_calls) >= 1

    assemble_calls = []
    orig_assemble = store.assemble_cache

    def _counting_assemble(*args, **kwargs):
        assemble_calls.append(1)
        return orig_assemble(*args, **kwargs)

    monkeypatch.setattr(store, "assemble_cache", _counting_assemble)

    s1_req = SystemOneRequest.model_validate(
        {
            "model": "instinct-test",
            "state": {
                "segments": [seg.segment_id],
                "frame": FRAME_CHAT_DIRECT,
                "text": "<|unused_200053|>\n--- a/src/lib.rs\n+pub fn g() {}",
            },
            "questions": {
                "verdict": {
                    "type": "choice",
                    "instructions": "Does this change break tests?",
                    "criteria": {"YES": "break", "NO": "safe", "UNKNOWN": "unk"},
                }
            },
        }
    )
    d_req = decisions_request(s1_req)
    clear_before = len(clear_calls)
    out1 = store.decide_segments(
        model,
        tok,
        "instinct-test",
        [seg.segment_id],
        d_req.questions,
        trailing_text="<|unused_200053|>\n+ unit 1 diff",
        frame=FRAME_CHAT_DIRECT,
    )
    assert len(clear_calls) > clear_before
    assert len(assemble_calls) == 1

    # Second call with a DIFFERENT diff over the same segments reuses _mounted_prefixes!
    out2 = store.decide_segments(
        model,
        tok,
        "instinct-test",
        [seg.segment_id],
        d_req.questions,
        trailing_text="<|unused_200053|>\n+ unit 2 diff",
        frame=FRAME_CHAT_DIRECT,
    )
    assert len(assemble_calls) == 1, "Expected _mounted_prefixes reuse with non-empty tail_ids"

    # 4. Verify legal_mass & exact sum-to-1.0 in SystemOne choice output.
    s1_ans = systemone_answers(s1_req, out1["answers"])["verdict"]
    assert "legal_mass" in s1_ans
    assert 0.0 < s1_ans["legal_mass"] <= 1.0
    assert abs(sum(s1_ans["probabilities"].values()) - 1.0) < 1e-6
    assert out2["answers"][0]["legal_mass"] > 0.0


def test_multi_upstream_parallel_check_fetch_hints_and_failover(tmp_path, monkeypatch):
    import sys
    import threading
    import httpx
    import pytest
    from omlx import cli
    from omlx.api.decisions import PredicateQuestion
    from omlx.cache.inkling_rht_codec import CODEC_RHT_LM_K3V2
    from omlx.cache.inkling_segments import (
        KVSegmentStore,
        SegmentMissingError,
        _parse_upstream_urls,
    )

    # CLI accepts both comma-separated and repeated --segment-upstream-url flags.
    captured = []
    monkeypatch.setattr(cli, "serve_command", lambda args: captured.append(args))
    for argv in (
        [
            "omlx",
            "serve",
            "--model-dir",
            "/tmp/m",
            "--segment-upstream-url",
            "http://sp1.test:8010/,http://sp2.test:8010",
        ],
        [
            "omlx",
            "serve",
            "--model-dir",
            "/tmp/m",
            "--segment-upstream-url",
            "http://sp1.test:8010",
            "--segment-upstream-url",
            "http://sp2.test:8010/",
        ],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()
    assert len(captured) == 2
    for parsed in captured:
        assert _parse_upstream_urls(parsed.segment_upstream_url) == (
            "http://sp1.test:8010",
            "http://sp2.test:8010",
        )

    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    sp1 = KVSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=tmp_path / "sp1",
        codec=CODEC_RHT_LM_K3V2,
    )
    sp2 = KVSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=tmp_path / "sp2",
        codec=CODEC_RHT_LM_K3V2,
    )

    seg_a, _ = sp1.build_segment(model, tok, "tiny-model", "a.py", "A = 111\n")
    seg_b, _ = sp2.build_segment(model, tok, "tiny-model", "b.py", "B = 222\n")
    seg_s1, _ = sp1.build_segment(model, tok, "tiny-model", "s1.py", "S1 = 333\n")
    sp2.build_segment(model, tok, "tiny-model", "s1.py", "S1 = 333\n")
    seg_s2, _ = sp1.build_segment(model, tok, "tiny-model", "s2.py", "S2 = 444\n")
    sp2.build_segment(model, tok, "tiny-model", "s2.py", "S2 = 444\n")

    stores_by_host = {"sp1.test": sp1, "sp2.test": sp2}
    down_hosts: set[str] = set()
    log_lock = threading.Lock()
    calls: list[tuple[str, str]] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path
        with log_lock:
            calls.append((host, path))
        if host in down_hosts:
            raise httpx.ConnectError(f"{host} unreachable")
        up = stores_by_host[host]
        if path == "/v1/segments/check":
            body = json.loads(request.content)
            miss = up.missing_segments(
                body["model"], body["segments"], body.get("frame", "file_v1")
            )
            miss_set = set(miss)
            present = [s for s in body["segments"] if s not in miss_set]
            return httpx.Response(200, json={"present": present, "missing": miss})
        if path.endswith("/meta"):
            sid = path.split("/")[-2]
            m = up.get_segment_meta(sid)
            return httpx.Response(200, json=m) if m else httpx.Response(404)
        if path.endswith("/weights"):
            sid = path.split("/")[-2]
            exp = up.export_segment_bytes(sid)
            return httpx.Response(200, content=exp[1]) if exp else httpx.Response(404)
        return httpx.Response(404)

    # 1. Cold multi-upstream mount resolves across both Sparks in parallel,
    # and raises SegmentMissingError only for IDs absent from all upstreams.
    cold = KVSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=tmp_path / "cold",
        codec=CODEC_RHT_LM_K3V2,
        upstream_url="http://sp1.test:8010, http://sp2.test:8010/",
    )
    assert cold.upstream_urls == ("http://sp1.test:8010", "http://sp2.test:8010")
    assert cold.upstream_url == "http://sp1.test:8010,http://sp2.test:8010"
    cold._http = httpx.Client(transport=httpx.MockTransport(_mock_transport))

    with pytest.raises(SegmentMissingError) as exc_info:
        cold.assemble_cache(
            model,
            tok,
            "tiny-model",
            [seg_a.segment_id, seg_b.segment_id, "absent_id"],
        )
    assert exc_info.value.missing == ["absent_id"]
    assert cold.has_segment(seg_a.segment_id, "tiny-model")
    assert cold.has_segment(seg_b.segment_id, "tiny-model")
    assert cold.stats()["upstream_fetches"] == 2
    assert not any("absent_id" in p for _, p in calls)
    assert {h for h, p in calls if p == "/v1/segments/check"} == {
        "sp1.test",
        "sp2.test",
    }

    # 2. Shared segments round-robin across both Sparks, and hints from
    # missing_segments skip redundant /v1/segments/check on mount.
    calls.clear()
    rr_store = KVSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=tmp_path / "rr",
        codec=CODEC_RHT_LM_K3V2,
        upstream_url=["http://sp1.test:8010", "http://sp2.test:8010"],
    )
    rr_store._http = httpx.Client(transport=httpx.MockTransport(_mock_transport))
    out_rr = rr_store.decide_segments(
        model,
        tok,
        "tiny-model",
        [seg_s1.segment_id, seg_s2.segment_id],
        [PredicateQuestion(type="predicate", name="ok", instructions="S1 and S2 set?")],
    )
    assert out_rr["cached_tokens"] > 0
    weight_hosts = {h for h, p in calls if p.endswith("/weights")}
    assert weight_hosts == {"sp1.test", "sp2.test"}

    # Warm hints via missing_segments -> mount skips /v1/segments/check.
    calls.clear()
    hinted = KVSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=tmp_path / "hinted",
        codec=CODEC_RHT_LM_K3V2,
        upstream_url="http://sp1.test:8010,http://sp2.test:8010",
    )
    hinted._http = httpx.Client(transport=httpx.MockTransport(_mock_transport))
    assert hinted.missing_segments(
        "tiny-model", [seg_a.segment_id, seg_b.segment_id, "missing_x"]
    ) == ["missing_x"]
    calls.clear()
    hinted.assemble_cache(model, tok, "tiny-model", [seg_a.segment_id, seg_b.segment_id])
    assert not any(p == "/v1/segments/check" for _, p in calls)
    assert hinted.stats()["upstream_fetches"] == 2

    # 3. Unreachable Spark is ignored/logged; reachable Spark still serves,
    # and stale hints fail over cleanly to the healthy Spark.
    failover = KVSegmentStore(
        max_bytes=16 * 1024 * 1024,
        disk_dir=tmp_path / "failover",
        codec=CODEC_RHT_LM_K3V2,
        upstream_url="http://sp1.test:8010,http://sp2.test:8010",
    )
    failover._http = httpx.Client(transport=httpx.MockTransport(_mock_transport))
    # Seed a hint pointing seg_s1 -> sp2.test, then take sp2.test offline!
    failover._record_upstream_hint(seg_s1.segment_id, "http://sp2.test:8010")
    down_hosts.add("sp2.test")
    assert failover.missing_segments(
        "tiny-model", [seg_a.segment_id, seg_b.segment_id]
    ) == [seg_b.segment_id]
    out_fo = failover.decide_segments(
        model,
        tok,
        "tiny-model",
        [seg_a.segment_id, seg_s1.segment_id],
        [PredicateQuestion(type="predicate", name="ok", instructions="A and S1 set?")],
    )
    assert out_fo["cached_tokens"] > 0
    assert failover.has_segment(seg_s1.segment_id, "tiny-model")
    assert failover._get_upstream_hint(seg_s1.segment_id) == "http://sp1.test:8010"


class _MountedChatTokenizer(_TinyInklingTokenizer):
    chat_template = "tiny"
    eos_token_id = 0

    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        del kwargs
        out = "<sys>" + "".join(f"<{m['role']}>{m['content']}</msg>" for m in messages)
        return out + ("<assistant>" if add_generation_prompt else "")


def _mounted_muse_chat(monkeypatch, tmp_path, head_dim=64):
    """Serve a tiny sliding + NoPE Muse Glimmer through the real chat route and Scheduler."""
    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models.muse_glimmer.config import TextConfig
    from mlx_vlm.models.muse_glimmer.language import LanguageModel

    mx.random.seed(31)
    config = TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=4096,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0],
    )
    lm = LanguageModel(config)
    mx.eval(lm.parameters())
    adapter = VLMModelAdapter(SimpleNamespace(language_model=lm, config=config))
    return _mounted_chat(monkeypatch, tmp_path, lm, adapter, "muse_glimmer")


_INKLING_BLOCK = 64


def _mounted_inkling_chat(monkeypatch, tmp_path):
    """Serve a tiny Inkling 2, whose sliding ArraysCache state lives in sidecars."""
    monkeypatch.setattr(Scheduler, "_ARRAYS_CACHE_BLOCK_SIZE", _INKLING_BLOCK)
    model = _inkling2_tiny(**_TINY_PLAIN, head_dim=64, swa_head_dim=64)
    mx.eval(model.parameters())
    return _mounted_chat(
        monkeypatch,
        tmp_path,
        model,
        model,
        "inkling2",
        paged_cache_block_size=_INKLING_BLOCK,
        prefill_step_size=_INKLING_BLOCK,
        gdn_ssd_split_enabled=True,
    )


@contextlib.asynccontextmanager
async def _mounted_chat(
    monkeypatch, tmp_path, lm, served_model, config_model_type, **scheduler_options
):
    tok = _MountedChatTokenizer()
    engine = BatchedEngine("tiny-mounted")
    engine._model = lm
    engine._tokenizer = tok
    engine._engine = AsyncEngineCore(
        served_model,
        tok,
        EngineConfig(
            model_name="tiny-mounted",
            scheduler_config=SchedulerConfig(
                model_name="tiny-mounted",
                paged_ssd_cache_dir=str(tmp_path / "kv"),
                **scheduler_options,
            ),
        ),
    )
    engine._loaded = True
    scheduler = engine._engine.engine.scheduler

    class _Pool:
        _entries = {}
        _scheduler_config = None

        def resolve_model_id(self, model_id, settings_manager=None):
            del settings_manager
            return model_id

        def get_entry(self, model_id):
            del model_id
            return SimpleNamespace(
                engine_type="llm",
                model_context_length=4096,
                preserve_thinking_default=False,
                config_model_type=config_model_type,
            )

        async def get_engine(self, model_id, **kwargs):
            del model_id, kwargs
            return engine

        async def release_engine(self, model_id):
            del model_id

    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024)
    monkeypatch.setattr(server._server_state, "engine_pool", _Pool())
    monkeypatch.setattr(server._server_state, "inkling_segment_store", store)
    monkeypatch.setattr(server._server_state, "api_key", None)
    monkeypatch.setattr(server._server_state, "settings_manager", None)

    forwarded: list[int] = []
    forward = type(lm).__call__

    def _counting_forward(self, inputs, *args, **kwargs):
        forwarded.append(inputs.shape[1])
        return forward(self, inputs, *args, **kwargs)

    monkeypatch.setattr(type(lm), "__call__", _counting_forward)

    admitted = []
    add_request = scheduler.add_request

    def _recording_add_request(request):
        admitted.append(request)
        add_request(request)

    monkeypatch.setattr(scheduler, "add_request", _recording_add_request)

    async def settle():
        for future in list(scheduler._inflight_store_futures.values()):
            await asyncio.wrap_future(future)

    async def post(
        segments, messages, *, stream=False, cache=True, frame=None, max_tokens=4
    ):
        body = {
            "model": "tiny-mounted",
            "segments": segments,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": True,
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        if frame is not None:
            body["segment_frame"] = frame
        return await client.post(
            "/v1/chat/completions",
            json=body,
            headers={} if cache else {"X-oMLX-Cache": "off"},
        )

    async def chat(segments, messages, **kwargs):
        forwarded.clear()
        response = await post(segments, messages, **kwargs)
        assert response.status_code == 200, response.text
        await settle()
        if kwargs.get("stream"):
            chunks = [
                json.loads(line[len("data: ") :])
                for line in response.text.splitlines()
                if line.startswith("data: {")
            ]
        else:
            chunks = [response.json()]
        usage = next(c["usage"] for c in chunks if c.get("usage"))
        entries = [
            entry
            for c in chunks
            for choice in c["choices"]
            if choice.get("logprobs")
            for entry in choice["logprobs"]["content"]
        ]
        return SimpleNamespace(
            prompt_tokens=usage["prompt_tokens"],
            cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
            tokens=[entry["token"] for entry in entries],
            logprobs=[entry["logprob"] for entry in entries],
            forwarded=sum(forwarded),
            prompt_ids=list(admitted[-1].prompt_token_ids),
        )

    def segment(path, content, frame="inkling-file-v1", keep_tail=False, codec=None):
        built, _ = store.build_segment(
            lm,
            tok,
            "tiny-mounted",
            path,
            content,
            frame=frame,
            keep_tail=keep_tail,
            codec=codec,
        )
        return built.segment_id

    await engine._engine.engine.start()
    transport = httpx.ASGITransport(app=server.app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield SimpleNamespace(
                post=post,
                chat=chat,
                segment=segment,
                store=store,
                settle=settle,
                engine=engine._engine,
                scheduler=scheduler,
            )
    finally:
        await engine._engine.stop()
        engine._engine.engine.close()


_MOUNTED_TURN_1 = [{"role": "user", "content": "Explain SALT in detail. " * 50 + "Now."}]
_MOUNTED_TURN_2 = _MOUNTED_TURN_1 + [
    {"role": "assistant", "content": "SALT is 7."},
    {"role": "user", "content": "And who reads it?"},
]


def _assert_same_generation(actual, expected):
    assert len(actual.tokens) == 4
    assert actual.tokens == expected.tokens
    assert actual.logprobs == pytest.approx(expected.logprobs, abs=1e-4)


@pytest.mark.parametrize("first_stream", [False, True])
async def test_mounted_chat_second_turn_prefills_only_the_new_tokens(
    monkeypatch, tmp_path, first_stream
):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        segments = [
            rig.segment("a.rs", "pub const SALT: u32 = 7;"),
            rig.segment("b.rs", "pub fn salt() -> u32 { SALT }"),
        ]
        first = await rig.chat(segments, _MOUNTED_TURN_1, stream=first_stream)
        warm = await rig.chat(segments, _MOUNTED_TURN_2, stream=not first_stream)
        cold = await rig.chat(segments, _MOUNTED_TURN_2, cache=False)

        # Both misses start from the stitched segments.
        mounted = first.cached_tokens
        assert 0 < mounted == cold.cached_tokens
        assert first.prompt_tokens - mounted > 1024

        shared = first.prompt_tokens - len("<assistant>")
        assert warm.prompt_ids[:shared] == first.prompt_ids[:shared]
        assert warm.prompt_tokens == cold.prompt_tokens == len(warm.prompt_ids)
        assert warm.cached_tokens == shared
        assert cold.forwarded - warm.forwarded == shared - mounted
        _assert_same_generation(warm, cold)


@pytest.mark.parametrize("requeue", [False, True])
async def test_mounted_sparse_nope_chat_keeps_its_bank_on_later_turns(
    monkeypatch, tmp_path, requeue
):
    async with _mounted_muse_chat(monkeypatch, tmp_path, head_dim=128) as rig:
        from mlx_vlm.models.muse_glimmer.language import LanguageModel

        segments = [
            rig.segment(
                "a.rs",
                "pub fn salt() -> u32 { SALT } " * 10,
                codec=CODEC_SPARSE_NOPE_K3V2,
            )
        ]
        extracted = []
        extract = rig.scheduler._extract_cache_states

        def _recording_extract(raw_cache):
            extracted.append(extract(raw_cache))
            return extracted[-1]

        monkeypatch.setattr(rig.scheduler, "_extract_cache_states", _recording_extract)

        first = await rig.chat(segments, _MOUNTED_TURN_1)
        assert extracted
        assert all(result == ([], None) for result in extracted)

        forward = LanguageModel.__call__
        bank_tokens = []
        pending = [RuntimeError("Memory limit exceeded during prefill")] * requeue

        def _recording_forward(self, inputs, *args, **kwargs):
            layer = kwargs["cache"][1]
            assert isinstance(layer, SparseNoPEKVCache)
            bank_tokens.append(layer.bank.total_tokens)
            output = forward(self, inputs, *args, **kwargs)
            if pending:
                raise pending.pop()
            return output

        monkeypatch.setattr(LanguageModel, "__call__", _recording_forward)
        second = await rig.chat(segments, _MOUNTED_TURN_2)
        assert not pending
        cold = await rig.chat(segments, _MOUNTED_TURN_2, cache=False)

        assert set(bank_tokens) == {rig.store.get(segments[0]).tokens}
        assert second.cached_tokens == cold.cached_tokens == first.cached_tokens
        _assert_same_generation(second, cold)


def _drop_sinks(store):
    store._sinks.clear()
    store._custom_sinks.clear()


_MOUNTED_SYSTEM = [{"role": "system", "content": "Be concise."}]
_DEFAULT_SINK = "<sys><user>Reference files:\n"
_CUSTOM_SINK = "<sys><system>Be concise.</msg><user>Reference files:\n"


@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize(
    "system, sink", [([], _DEFAULT_SINK), (_MOUNTED_SYSTEM, _CUSTOM_SINK)]
)
async def test_mounted_chat_reports_only_a_warm_sink_as_cached(
    monkeypatch, tmp_path, system, sink, cache
):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        segments = [
            rig.segment("a.rs", "pub const SALT: u32 = 7;"),
            rig.segment("b.rs", "pub fn salt() -> u32 { SALT }"),
        ]
        segment_tokens = sum(rig.store.get(s).tokens for s in segments)
        _drop_sinks(rig.store)

        cold = await rig.chat(segments, system + _MOUNTED_TURN_1, cache=cache)
        warm = await rig.chat(segments, system + _MOUNTED_TURN_1, cache=False)

        assert cold.cached_tokens == segment_tokens
        assert warm.cached_tokens == segment_tokens + len(sink)
        assert cold.forwarded - warm.forwarded == len(sink)
        assert cold.prompt_ids == warm.prompt_ids
        assert cold.prompt_tokens == warm.prompt_tokens == len(cold.prompt_ids)
        _assert_same_generation(cold, warm)


async def test_mounted_chat_reports_a_restored_sink_as_cached(monkeypatch, tmp_path):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        segments = [rig.segment("a.rs", "pub const SALT: u32 = 7;")]
        first = await rig.chat(segments, _MOUNTED_SYSTEM + _MOUNTED_TURN_1)
        assert first.cached_tokens == rig.store.get(segments[0]).tokens

        shared = first.prompt_tokens - len("<assistant>")
        second = await rig.chat(segments, _MOUNTED_SYSTEM + _MOUNTED_TURN_2)
        assert second.cached_tokens == shared

        # The conversation KV holds the sink even after the store has dropped it.
        _drop_sinks(rig.store)
        again = await rig.chat(segments, _MOUNTED_SYSTEM + _MOUNTED_TURN_2)
        assert again.cached_tokens == second.prompt_tokens - len("<assistant>")
        _assert_same_generation(again, second)


@pytest.mark.parametrize("cache", [True, False])
async def test_mounted_chat_recovery_keeps_a_cold_sink_uncached(
    monkeypatch, tmp_path, cache
):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        from mlx_vlm.models.muse_glimmer.language import LanguageModel

        segments = [rig.segment("a.rs", "pub const SALT: u32 = 7;")]
        forward = LanguageModel.__call__
        pending = [OverflowError("__next_prime overflow")]
        prefilled = 0

        def _fail_first_decode(self, inputs, *args, **kwargs):
            nonlocal prefilled
            if pending and inputs.shape[1] == 1 and prefilled > 1024:
                raise pending.pop()
            prefilled += inputs.shape[1]
            return forward(self, inputs, *args, **kwargs)

        monkeypatch.setattr(LanguageModel, "__call__", _fail_first_decode)
        messages = _MOUNTED_SYSTEM + _MOUNTED_TURN_1
        recovered = await rig.chat(segments, messages, cache=cache)
        assert not pending
        assert recovered.cached_tokens == rig.store.get(segments[0]).tokens
        _assert_same_generation(
            recovered, await rig.chat(segments, messages, cache=False)
        )


async def test_mounted_chat_memory_requeue_reports_a_rebuilt_sink_as_computed(
    monkeypatch, tmp_path
):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        from mlx_vlm.models.muse_glimmer.language import LanguageModel

        segments = [rig.segment("a.rs", "pub const SALT: u32 = 7;")]
        segment_tokens = rig.store.get(segments[0]).tokens
        await rig.chat(segments, _MOUNTED_SYSTEM + _MOUNTED_TURN_1)
        chats = [
            _MOUNTED_SYSTEM + [{"role": "user", "content": text * 50}]
            for text in ("Who reads SALT? ", "Who sets SALT? ")
        ]

        forward = LanguageModel.__call__
        requeued = 0

        def _requeue_once_both_run(self, inputs, *args, **kwargs):
            nonlocal requeued
            if not requeued and len(rig.scheduler.running) == 2:
                requeued = rig.scheduler.request_memory_requeue()
            return forward(self, inputs, *args, **kwargs)

        monkeypatch.setattr(LanguageModel, "__call__", _requeue_once_both_run)

        detach = rig.scheduler._detach_for_memory_requeue
        detached = []

        def _detach_and_evict(request):
            detached.append((request.cached_tokens, request.prefill_resumed_tokens))
            detach(request)
            _drop_sinks(rig.store)
            rig.scheduler.block_aware_cache.clear()
            rig.scheduler.paged_ssd_cache_manager.clear()

        monkeypatch.setattr(
            rig.scheduler, "_detach_for_memory_requeue", _detach_and_evict
        )
        outputs = await asyncio.gather(
            *(rig.chat(segments, messages, max_tokens=64) for messages in chats)
        )

        warm = segment_tokens + len(_CUSTOM_SINK)
        assert detached == [(warm, 0), (warm, 0)]
        # The first rebuild prefills the sink; the second finds it cached.
        assert sorted(o.cached_tokens for o in outputs) == [segment_tokens, warm]


@pytest.mark.parametrize("keep_tail", [False, True])
async def test_mounted_chat_reuses_kv_past_a_multi_block_inkling_mount(
    monkeypatch, tmp_path, keep_tail
):
    async with _mounted_inkling_chat(monkeypatch, tmp_path) as rig:
        source = "pub fn salt() -> u32 { SALT } " * 40
        segments = [rig.segment("a.rs", source, keep_tail=keep_tail)]
        first = await rig.chat(segments, _MOUNTED_TURN_1)
        warm = await rig.chat(segments, _MOUNTED_TURN_2)
        cold = await rig.chat(segments, _MOUNTED_TURN_2, cache=False)

        # The mount covers the checkpoints due at the first and sixteenth block.
        mounted = first.cached_tokens
        assert 16 * _INKLING_BLOCK < mounted == cold.cached_tokens
        assert mounted % _INKLING_BLOCK != 0

        shared = first.prompt_tokens - len("<assistant>")
        assert warm.prompt_ids[:shared] == first.prompt_ids[:shared]
        assert warm.prompt_tokens == cold.prompt_tokens == len(warm.prompt_ids)
        assert warm.cached_tokens == shared
        assert cold.forwarded - warm.forwarded == shared - mounted
        _assert_same_generation(warm, cold)


async def test_mounted_inkling_chat_restitches_without_a_suffix_checkpoint(
    monkeypatch, tmp_path
):
    async with _mounted_inkling_chat(monkeypatch, tmp_path) as rig:
        segments = [rig.segment("a.rs", "pub fn salt() -> u32 { SALT } " * 40)]
        first = await rig.chat(segments, _MOUNTED_TURN_1)
        sidecars = list((tmp_path / "kv").glob("**/_gdn_sidecars/**/*.safetensors"))
        assert sidecars
        for sidecar in sidecars:
            sidecar.unlink()

        fallback = await rig.chat(segments, _MOUNTED_TURN_2)
        cold = await rig.chat(segments, _MOUNTED_TURN_2, cache=False)
        assert fallback.cached_tokens == cold.cached_tokens == first.cached_tokens
        assert fallback.forwarded == cold.forwarded
        _assert_same_generation(fallback, cold)


async def test_mounted_chat_never_reuses_another_mounts_or_plain_kv(monkeypatch, tmp_path):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        a = rig.segment("a.rs", "pub const SALT: u32 = 7;")
        b = rig.segment("b.rs", "pub const SALT: u32 = 8;")
        c = rig.segment("c.rs", "pub fn main() { run() } ")
        framed = [
            rig.segment("a.rs", "pub const SALT: u32 = 7;", frame="other-frame"),
            rig.segment("b.rs", "pub const SALT: u32 = 8;", frame="other-frame"),
        ]
        seeded = await rig.chat([a, b], _MOUNTED_TURN_1)

        async def plain():
            output = await rig.engine.generate(
                prompt=seeded.prompt_ids,
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
            )
            await rig.settle()
            return output.cached_tokens

        # Plain text with the mounted prompt's exact token IDs, placeholders included.
        assert await plain() == 0
        assert await plain() > seeded.cached_tokens

        for segments, frame in (([b, a], None), (framed, "other-frame"), ([a, c], None)):
            other = await rig.chat(segments, _MOUNTED_TURN_1, frame=frame)
            assert other.prompt_ids == seeded.prompt_ids
            assert other.cached_tokens == seeded.cached_tokens
            reference = await rig.chat(segments, _MOUNTED_TURN_1, frame=frame, cache=False)
            _assert_same_generation(other, reference)
        # Only the last mount holds different content, so the comparison can see wrong KV.
        assert other.logprobs != pytest.approx(seeded.logprobs, abs=1e-3)

        repeated = await rig.chat([a, b], _MOUNTED_TURN_1)
        assert repeated.cached_tokens > seeded.cached_tokens
        _assert_same_generation(repeated, seeded)


@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize(
    "error, during_decode",
    [
        (TypeError("'NoneType' object is not subscriptable"), True),
        (OverflowError("__next_prime overflow"), True),
        (RuntimeError("Memory limit exceeded during prefill"), False),
    ],
    ids=["cache_corruption", "generation_overflow", "prefill_memory"],
)
async def test_mounted_chat_remounts_segments_after_scheduler_recovery(
    monkeypatch, tmp_path, error, during_decode, cache
):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        from mlx_vlm.models.muse_glimmer.language import LanguageModel

        segments = [
            rig.segment("a.rs", "pub const SALT: u32 = 7;"),
            rig.segment("b.rs", "pub fn salt() -> u32 { SALT }"),
        ]
        forward = LanguageModel.__call__
        forwarded: list[int] = []
        pending: list[Exception] = []

        def _failing_forward(self, inputs, *args, **kwargs):
            decoding = inputs.shape[1] == 1 and len(forwarded) > 1024
            forwarded.extend(inputs[0].tolist())
            output = forward(self, inputs, *args, **kwargs)
            if pending and decoding == during_decode:
                forwarded.clear()
                raise pending.pop()
            return output

        monkeypatch.setattr(LanguageModel, "__call__", _failing_forward)

        expected = await rig.chat(segments, _MOUNTED_TURN_1, cache=False)
        expected_forwarded = list(forwarded)
        mounted = expected.cached_tokens
        placeholder = 0
        assert placeholder in expected.prompt_ids[:mounted]
        assert placeholder not in expected_forwarded

        forwarded.clear()
        pending.append(error)
        recovered = await rig.chat(segments, _MOUNTED_TURN_1, cache=cache)

        assert not pending
        assert forwarded == expected_forwarded
        assert recovered.cached_tokens == mounted
        _assert_same_generation(recovered, expected)


async def test_mounted_chat_never_reuses_kv_from_before_a_tail_upgrade(
    monkeypatch, tmp_path
):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        source = ("a.rs", "pub const SALT: u32 = 7;")
        segments = [rig.segment(*source)]
        tailless = await rig.chat(segments, _MOUNTED_TURN_1)
        tailless_cold = await rig.chat(segments, _MOUNTED_TURN_2, cache=False)

        assert [rig.segment(*source, keep_tail=True)] == segments
        upgraded = await rig.chat(segments, _MOUNTED_TURN_2)
        cold = await rig.chat(segments, _MOUNTED_TURN_2, cache=False)
        assert upgraded.prompt_ids == cold.prompt_ids == tailless_cold.prompt_ids
        assert upgraded.cached_tokens == cold.cached_tokens == tailless.cached_tokens
        _assert_same_generation(upgraded, cold)
        # The two stitches generate differently, so the comparison can see wrong KV.
        assert cold.logprobs != pytest.approx(tailless_cold.logprobs, abs=1e-4)

        warm = await rig.chat(segments, _MOUNTED_TURN_2)
        assert warm.cached_tokens > tailless.prompt_tokens
        _assert_same_generation(warm, cold)


async def test_mounted_chat_recovery_rekeys_a_segment_that_gained_its_tail(
    monkeypatch, tmp_path
):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        from mlx_vlm.models.muse_glimmer.language import LanguageModel

        source = ("a.rs", "pub const SALT: u32 = 7;")
        segments = [rig.segment(*source)]
        tailless = await rig.chat(segments, _MOUNTED_TURN_1)

        forward = LanguageModel.__call__
        pending = [RuntimeError("Memory limit exceeded during prefill")]

        def _upgrade_then_fail(self, inputs, *args, **kwargs):
            if pending:
                error = pending.pop()
                assert [rig.segment(*source, keep_tail=True)] == segments
                raise error
            return forward(self, inputs, *args, **kwargs)

        monkeypatch.setattr(LanguageModel, "__call__", _upgrade_then_fail)
        recovered = await rig.chat(segments, _MOUNTED_TURN_2)
        assert not pending
        cold = await rig.chat(segments, _MOUNTED_TURN_2, cache=False)
        assert recovered.cached_tokens == cold.cached_tokens == tailless.cached_tokens
        _assert_same_generation(recovered, cold)

        warm = await rig.chat(segments, _MOUNTED_TURN_2)
        assert warm.cached_tokens > tailless.prompt_tokens
        _assert_same_generation(warm, cold)


@pytest.mark.parametrize("lost", ["index", "payload"])
async def test_mounted_chat_restitches_after_its_conversation_kv_is_lost(
    monkeypatch, tmp_path, lost
):
    async with _mounted_muse_chat(monkeypatch, tmp_path) as rig:
        segments = [rig.segment("a.rs", "pub const SALT: u32 = 7;")]
        first = await rig.chat(segments, _MOUNTED_TURN_1)
        reused = await rig.chat(segments, _MOUNTED_TURN_1)
        assert reused.cached_tokens > first.cached_tokens

        if lost == "index":
            rig.scheduler.block_aware_cache.clear()
        rig.scheduler.paged_ssd_cache_manager.clear()

        fallback = await rig.chat(segments, _MOUNTED_TURN_2)
        cold = await rig.chat(segments, _MOUNTED_TURN_2, cache=False)
        assert fallback.cached_tokens == cold.cached_tokens == first.cached_tokens
        assert fallback.forwarded == cold.forwarded
        _assert_same_generation(fallback, cold)

        # The fallback turn repopulates the conversation.
        again = await rig.chat(segments, _MOUNTED_TURN_2)
        assert again.cached_tokens > first.prompt_tokens
        _assert_same_generation(again, cold)

        # A warm conversation does not hide a segment the store no longer has.
        monkeypatch.setattr(
            server._server_state,
            "inkling_segment_store",
            InklingSegmentStore(max_bytes=16 * 1024 * 1024),
        )
        response = await rig.post(segments, _MOUNTED_TURN_2)
        assert response.status_code == 409
        assert response.json() == {"missing": segments}
