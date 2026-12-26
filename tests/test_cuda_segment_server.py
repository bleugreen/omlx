# SPDX-License-Identifier: Apache-2.0
"""Tests for the standalone CUDA segment packer, on a tiny Muse Glimmer checkpoint."""

import http.client
import json
import select
import signal
import socket
import subprocess
import sys
import threading

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

mx = pytest.importorskip("mlx.core")

from omlx.cache import cuda_segment_server as css  # noqa: E402

CODECS = [css.CODEC_RHT_LM_K3V2, css.CODEC_AFFINE4_G64, css.CODEC_KIVI2_G64_SINK16]
VOCAB, HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 64, 32, 4, 2, 64
LAYER_TYPES = ["sliding_attention"] + ["full_attention"] * 6


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("model")
    text = {
        "model_type": "muse_glimmer_text",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": len(LAYER_TYPES),
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "sliding_window": 16,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "layer_types": LAYER_TYPES,
        "layer_rope_theta": [10000.0] + [0] * 6,
        "qk_scale_factor": 3.87,
    }
    (root / "config.json").write_text(
        json.dumps({"model_type": "muse_glimmer", "text_config": text})
    )
    shapes = {
        "self_attn.q_proj": (HEADS * HEAD_DIM, HIDDEN),
        "self_attn.k_proj": (KV_HEADS * HEAD_DIM, HIDDEN),
        "self_attn.v_proj": (KV_HEADS * HEAD_DIM, HIDDEN),
        "self_attn.gate_proj": (HEADS * HEAD_DIM, HIDDEN),
        "self_attn.o_proj": (HIDDEN, HEADS * HEAD_DIM),
        "mlp.gate_proj": (64, HIDDEN),
        "mlp.up_proj": (64, HIDDEN),
        "mlp.down_proj": (HIDDEN, 64),
        "input_layernorm": (HIDDEN,),
        "post_attention_layernorm": (HIDDEN,),
        "pre_feedforward_layernorm": (HIDDEN,),
        "post_feedforward_layernorm": (HIDDEN,),
    }
    rng = np.random.default_rng(7)

    def weight(shape):
        return mx.array(rng.normal(0, 0.2, shape).astype(np.float32)).astype(
            mx.bfloat16
        )

    weights = {"language_model.model.embed_tokens.weight": weight((VOCAB, HIDDEN))}
    for i in range(len(LAYER_TYPES)):
        for name, shape in shapes.items():
            weights[f"language_model.model.layers.{i}.{name}.weight"] = weight(shape)
    mx.save_safetensors(str(root / "model.safetensors"), weights)
    vocab = {"[UNK]": 0, **{f"w{i}": i for i in range(1, VOCAB)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(root / "tokenizer.json"))
    return root


@pytest.fixture
def packer(model_dir, tmp_path):
    packer = css.CudaSegmentPacker(
        model_dir, store_dir=tmp_path / "store", chunk_size=128
    )
    # The stage takes fused attention, which batches need, by itself only on CUDA.
    for layer in packer.stage.layers:
        layer.attention.fused = True
    return packer


@pytest.fixture
def server(packer):
    httpd = css.ThreadingHTTPServer(("127.0.0.1", 0), css.make_handler(packer))
    httpd.daemon_threads = False
    thread = threading.Thread(target=httpd.serve_forever)
    thread.start()
    yield httpd
    httpd.shutdown()
    thread.join()
    httpd.server_close()


def _text(words: int, seed: int = 0) -> str:
    ids = np.random.default_rng(seed).integers(1, VOCAB, words)
    return " ".join(f"w{i}" for i in ids)


def _post(httpd, route: str, body: dict) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(*httpd.server_address, timeout=30)
    try:
        conn.request("POST", route, json.dumps(body))
        reply = conn.getresponse()
        return reply.status, json.loads(reply.read())
    finally:
        conn.close()


def _single_eval_file(packer, job, row, fids, codec, path) -> bytes:
    """The stored file when every layer is packed in one lazy graph."""
    start = packer._sink_len
    end = start + len(fids)
    tail = np.asarray(fids[-packer.window_size :], dtype=np.int32)
    arrays = {"tail_ids": mx.array(tail)}
    for idx in packer.global_indices:
        k = mx.contiguous(job[idx].keys[row : row + 1, :, start:end, :])
        v = mx.contiguous(job[idx].values[row : row + 1, :, start:end, :])
        for name, parts in zip("kv", css._pack_kv(k, v, codec)):
            arrays.update({f"{name}.{idx}.{p}": a for p, a in enumerate(parts)})
    mx.eval(list(arrays.values()))
    mx.save_safetensors(str(path), arrays)
    return path.read_bytes()


@pytest.mark.parametrize("codec", CODECS)
def test_layerwise_packing_stores_the_single_eval_bytes(packer, tmp_path, codec):
    single = ("long.py", _text(300))
    batch = [("a.py", _text(60, 1)), ("b.py", _text(70, 2))]
    reply = packer.pack_segment(*single, codec=codec)
    replies = packer.pack_batch(batch, codec=codec)
    assert [r["batch_size"] for r in replies] == [2, 2]

    fids = packer._encode(*single)
    job = packer._clone_job(packer._sink_job)
    packer._prefill_glimmer(job, fids)
    expected = _single_eval_file(packer, job, 0, fids, codec, tmp_path / "x.safetensors")
    assert packer.get_weights(reply["segment"]) == expected

    rows = [packer._encode(*item) for item in batch]
    job = packer._clone_job(packer._sink_job, batch_size=2)
    packer._prefill_glimmer_batched(job, rows)
    for row, (fids, reply) in enumerate(zip(rows, replies)):
        expected = _single_eval_file(
            packer, job, row, fids, codec, tmp_path / "x.safetensors"
        )
        assert packer.get_weights(reply["segment"]) == expected


def test_oversized_segments_get_413_before_the_gpu_lock(packer, server):
    stored = {"path": "stored.py", "content": _text(200)}
    assert _post(server, "/v1/segments", stored)[0] == 200
    small = {"path": "small.py", "content": _text(20)}
    large = {"path": "large.py", "content": _text(100)}
    tokens = len(packer._encode("large.py", large["content"]))
    packer.max_tokens = tokens - 1
    with packer._gpu_lock:
        for route, body in (
            ("/v1/segments", large),
            ("/v1/segments/batch", {"items": [small, large]}),
        ):
            status, reply = _post(server, route, body)
            assert status == 413
            assert reply["error"] == (
                f"segment 'large.py' has {tokens} tokens, "
                f"more than the limit of {tokens - 1}"
            )
        status, reply = _post(server, "/v1/segments", stored)
        assert (status, reply["built"]) == (200, False)
    packer.max_tokens = tokens
    assert _post(server, "/v1/segments", large)[0] == 200
    packer.max_tokens = 0
    assert _post(server, "/v1/segments", {"content": _text(400)})[0] == 200


@pytest.mark.parametrize("files", [1, 2])
def test_failed_pack_releases_its_kv(packer, monkeypatch, files):
    items = [(f"{i}.py", _text(100, i)) for i in range(files)]
    packer.pack_segment("warm.py", _text(100, 9))
    pack_kv = css._pack_kv
    held = []

    def fail_on_second_layer(k, v, codec):
        if held:
            raise RuntimeError("out of memory")
        held.append(mx.get_active_memory() - before)
        return pack_kv(k, v, codec)

    monkeypatch.setattr(css, "_pack_kv", fail_on_second_layer)
    before = mx.get_active_memory()
    with pytest.raises(RuntimeError, match="out of memory") as failure:
        packer.pack_batch(items)
    # The live traceback still holds the layer that failed, but not the others.
    assert failure.traceback
    assert mx.get_active_memory() - before < held[0] / 2
    assert mx.get_cache_memory() < held[0] / 2

    monkeypatch.setattr(css, "_pack_kv", pack_kv)
    assert [r["built"] for r in packer.pack_batch(items)] == [True] * files


@pytest.mark.parametrize("half_closed", [False, True])
@pytest.mark.parametrize("route", ["/v1/segments", "/v1/segments/batch"])
def test_only_a_client_that_left_while_waiting_is_not_packed(
    packer, server, monkeypatch, route, half_closed
):
    items = [{"path": f"{i}.py", "content": _text(50, i)} for i in range(2)]
    body = json.dumps({**items[0], "items": items}).encode()
    encode, received = packer._encode, threading.Event()

    def signal_encode(path, content):
        received.set()
        return encode(path, content)

    finish_request, accepted = server.finish_request, []

    def record_request(request, address):
        accepted.append(request)
        finish_request(request, address)

    monkeypatch.setattr(packer, "_encode", signal_encode)
    monkeypatch.setattr(server, "finish_request", record_request)
    head = f"POST {route} HTTP/1.1\r\nContent-Length: {len(body)}\r\n\r\n"
    with socket.create_connection(server.server_address, timeout=30) as client:
        with packer._gpu_lock:
            client.sendall(head.encode() + body)
            assert received.wait(30)
            if half_closed:
                client.shutdown(socket.SHUT_WR)
            else:
                client.close()
            # The request is read, so only the client's EOF makes this readable.
            assert select.select(accepted, [], [], 30)[0]
        if half_closed:
            reply = http.client.HTTPResponse(client)
            reply.begin()
            assert reply.status == 200
            assert json.loads(reply.read())
    server.shutdown()
    server.server_close()
    packed = (2 if route.endswith("batch") else 1) if half_closed else 0
    assert packer.stats()["packed_count"] == packed


@pytest.mark.parametrize(
    "flags, max_tokens, cache_limit, memory_limits",
    [
        ([], 32768, 4 * 1024**3, []),
        (
            ["--max-tokens=0", "--cache-limit-gb=0.5", "--memory-limit-gb=64"],
            0,
            512 * 1024**2,
            [64 * 1024**3],
        ),
    ],
)
def test_cli_limits_are_applied_before_the_model_loads(
    monkeypatch, tmp_path, flags, max_tokens, cache_limit, memory_limits
):
    cache_calls, memory_calls, loads = [], [], []

    class LoadedError(Exception):
        pass

    def load(*_args, **kwargs):
        loads.append((kwargs["max_tokens"], list(cache_calls), list(memory_calls)))
        raise LoadedError

    monkeypatch.setattr(css.mx, "set_cache_limit", cache_calls.append)
    monkeypatch.setattr(css.mx, "set_memory_limit", memory_calls.append)
    monkeypatch.setattr(css, "CudaSegmentPacker", load)
    argv = ["packer", "--model-dir=m", f"--store-dir={tmp_path}", *flags]
    monkeypatch.setattr(sys, "argv", argv)
    previous = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(LoadedError):
            css.main()
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert loads == [(max_tokens, [cache_limit], memory_limits)]


@pytest.mark.parametrize(
    "flag", ["--max-tokens=-1", "--cache-limit-gb=-1", "--memory-limit-gb=-1"]
)
def test_cli_refuses_negative_limits(monkeypatch, capsys, flag):
    argv = ["packer", "--model-dir=m", "--store-dir=s", flag]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stopped:
        css.main()
    assert stopped.value.code == 2
    assert "limits must not be negative" in capsys.readouterr().err


_STUCK_SERVER = """
import sys, threading
from omlx.cache import cuda_segment_server as css

class StuckPacker:
    def __init__(self, *args, **kwargs):
        pass

    def pack_segment(self, *args, **kwargs):
        print("packing", flush=True)
        threading.Event().wait()

class Server(css.ThreadingHTTPServer):
    def server_activate(self):
        super().server_activate()
        print(self.server_address[1], flush=True)

css.CudaSegmentPacker = StuckPacker
css.ThreadingHTTPServer = Server
sys.argv = ["packer", "--model-dir=m", "--store-dir=s", "--host=127.0.0.1", "--port=0"]
css.main()
"""


def test_sigterm_ends_the_server_while_a_pack_is_stuck():
    with subprocess.Popen(
        [sys.executable, "-c", _STUCK_SERVER], stdout=subprocess.PIPE, text=True
    ) as process:
        try:
            port = int(process.stdout.readline())
            with socket.create_connection(("127.0.0.1", port)) as client:
                client.sendall(
                    b"POST /v1/segments HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}"
                )
                assert process.stdout.readline() == "packing\n"
                process.terminate()
                assert process.wait(timeout=30) == 128 + signal.SIGTERM
        finally:
            process.kill()
