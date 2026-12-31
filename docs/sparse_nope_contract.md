# Sparse NoPE Serving Contract (`sparse_nope_k3v2`)

Canonical serving specification for Muse Glimmer / Instinct-1 sparse NoPE KV segments in `omlx/cache/sparse_nope.py` and `omlx/cache/inkling_segments.py`, pinned 1:1 for `bench/instinct-1-train/`.

## 1. Constants & Layer Layout

| Parameter | Value | Notes |
|---|---|---|
| Codec name | `sparse_nope_k3v2` (`codec_version = 6`) | Content-addressed per-file in `KVSegmentStore` |
| Page size | `64` tokens (`SPARSE_NOPE_PAGE_SIZE = 64`) | Per-file boundaries; files never share a page |
| Active external bank layers | `L19, L23, L27, L31, L35, L39, L43, L47, L51` (`9` layers) | `SPARSE_NOPE_SKIP_EARLY = 4`; early global layers `L3, L7, L11, L15` attend only to `sink + local` |
| Pinned file headers | `False` (`hdr = 0`) | Only global `sink` + local causal window + winning pages |
| GQA query head reduction | `mean` (`head_reduce = "mean"`) | `q_mean = mean(q_gqa, axis=gqa_group)` (`16q -> 1kv`) |
| Default `top_k` | `128` pages (`8,192` tokens/head) | Configurable via `KVSegmentStore(sparse_top_k=...)` or `ChatCompletionRequest.segment_top_k` |
| DFlash-2 verify union cap | `T_q <= 16` (`SPARSE_NOPE_VERIFY_UNION_MAX_TQ = 16`) | Deduplicated union of per-token top-`K` pages per KV head |

## 2. Per-File Storage Layout (Content-Addressed)

Each file segment (`segment_id = sha256(model_key, checkpoint_fingerprint, frame, "sparse_nope_k3v2", canonical_path, content)`) — where `checkpoint_fingerprint` hashes `(weights_hash, quant_spec, tokenizer_hash)` and `canonical_path` normalizes separators/`./` — stores, for each of the 9 active global layers (`L19..L51`), identically in both `KVSegmentStore` (Apple Silicon) and `cuda_segment_server.py` (Spark `:8010`):

- `k.{layer}.0` — `k_packed`: `uint8 [1, 2, L, 48]` (3-bit RHT Lloyd-Max K, `SIGN_SEED = 12345`)
- `k.{layer}.1` — `k_norms`: `float16 [1, 2, L, 1]` (per-token RMS scale)
- `k.{layer}.2` — `k_mean_q`: `int8 [1, 2, P, 128]` (pre-RHT **raw** symmetric INT8 page mean — do **not** L2-normalize `k_mean`, `P = ceil(L / 64)`)
- `k.{layer}.3` — `k_mean_s`: `float16 [1, 2, P, 1]` (per-page symmetric scale)
- `v.{layer}.0` — `v_packed`: `uint8 [1, 2, L, 32]` (2-bit RHT Lloyd-Max V, unit-RMS)

All 5 tensors live in the file's single safetensors artifact and RAM LRU entry, keeping branch switches and single-file edits **O(1) incremental**.

## 3. Exact 1:1 PyTorch Reference (for `bench/instinct-1-train/`)

```python
import math
import torch

PAGE_SIZE = 64
SKIP_EARLY = 4          # Muse Glimmer global layers [3,7,11,15] skip external bank -> active = L19..L51 (9 layers)
DEFAULT_TOP_K = 128
VERIFY_UNION_MAX_TQ = 16


def compute_page_mean_int8(k_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-RHT symmetric INT8 page means matching omlx_sparse_nope_page_mean_int8 bit-for-bit.

    Args:
        k_raw: [B, H_kv, L, 128] post-qk_norm, unrotated (pre-RHT) keys (bf16/fp16/fp32).
    Returns:
        k_mean_q: int8    [B, H_kv, P, 128], P = ceil(L / 64)
        k_mean_s: float16 [B, H_kv, P, 1]
    """
    b, h_kv, seq_len, dim = k_raw.shape
    n_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pad = n_pages * PAGE_SIZE - seq_len
    kf = k_raw.float()
    if pad > 0:
        kf = torch.cat([kf, kf.new_zeros((b, h_kv, pad, dim))], dim=2)
    pages = kf.view(b, h_kv, n_pages, PAGE_SIZE, dim)
    counts = torch.full((n_pages,), float(PAGE_SIZE), device=kf.device, dtype=torch.float32)
    if pad > 0:
        counts[-1] = float(seq_len - (n_pages - 1) * PAGE_SIZE)
    k_mean = pages.sum(dim=3) / counts.view(1, 1, n_pages, 1)
    amax = k_mean.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax / 127.0, min=1e-7).to(torch.float16)
    # IEEE-754 round-to-nearest-even (matches Metal metal::rint)
    q = torch.round(k_mean / scale.float()).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def stage1_page_logits(
    queries: torch.Tensor,
    k_mean_q: torch.Tensor,
    k_mean_s: torch.Tensor,
    scale: float = 128 ** -0.5,
) -> torch.Tensor:
    """Exact Stage-1 page logits [H_kv, T_q, P_tot] (float32) for top-K and L_access.

    Args:
        queries:  [1, H_q, T_q, 128] post-qk_norm * qk_scale_factor queries.
        k_mean_q: [H_kv, P_tot, 128] int8 concatenated across mounted files.
        k_mean_s: [H_kv, P_tot]      float16.
    """
    _, h_q, t_q, dim = queries.shape
    h_kv = k_mean_q.shape[0]
    gqa = h_q // h_kv
    q_mean = queries.view(h_kv, gqa, t_q, dim).float().mean(dim=1) * scale
    k_mean_hat = k_mean_q.float() * k_mean_s.float().unsqueeze(-1)
    return torch.matmul(q_mean, k_mean_hat.transpose(-1, -2))  # [H_kv, T_q, P_tot]
```

## 4. Partial Tail-Page & Multi-Token Selection Rules

1. **Partial tail pages:** Each file `f` of length `L_f` owns `P_f = ceil(L_f / 64)` pages with exact `page_len = [64, ..., 64, L_f - 64*(P_f - 1)]`. Trailing slots `off >= page_len[p]` are never averaged into `k_mean` and are skipped (masked to `-inf`) in Stage-2 attention.
2. **Decode (`T_q == 1`):** Top-`K` pages per KV head via `argpartition(-logits[:, 0, :], K - 1)`.
3. **DFlash-2 verify (`1 < T_q <= 16`):** Per-token top-`K` across all `T_q` draft tokens, flattened & sorted per KV head with adjacent duplicates replaced by `-1` (zero CPU sync, deduplicated exact union); Stage-2 Split-K kernel skips `page_id < 0` in 1 cycle. Draft rejections call `SparseNoPEKVCache.trim(n)` which trims only local tail KV while leaving the read-only mounted bank untouched.
4. **Long tail prefill (`T_q > 16`):** `max` over `T_q` per page → top-`K` (`u_slots == K`), unpacked once via `omlx_sparse_nope_gather_unpack` and fed into hardware MMA SDPA.
