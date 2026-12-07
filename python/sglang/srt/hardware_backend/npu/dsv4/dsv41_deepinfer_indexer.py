"""DeepInfer DeepGEMM MQA logits + TileLang load_paged_kv_cache for DSV4.1 index layers.

Gated by ``SGLANG_OPT_USE_DEEPINFER_INDEX_K``. Consumes the block-wide combined
index-K pool ``[pages, page_size, 1, 68]``:

* prefill loads compact token-major ``(k_fp4, k_sf)`` in one
  ``load_paged_kv_cache`` kernel per KV-source layer and reuses it across
  consumer index layers sharing the same ``compress_layer_id``;
* decode/verify scores the paged combined cache directly;
* a candidate source layer publishes ``candidate_topk_blocks`` block ids via
  ``candidate_block_max`` + ``deep_select.topk``, and consumer layers rescore
  only those blocks with the sparse MQA logits kernels.

Both ``prefill_topk`` and ``decode_topk`` return sequence-local logical
compressed indices ``[0, klen)`` (with ``-1`` at invalid/OOB columns), matching
MQSMLA and QLI/QSLI's contract so downstream attention paths need no changes.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch

from .dsv41_flashmla_kv import align_mqa_weights

# Query rows scored per prefill chunk (multiple of 8 for candidate_block_max 32B alignment).
_PREFILL_CHUNK_ROWS = 8192
_TOPK_ROW_ALIGNMENT_BYTES = 1024

# Static per-(device, page_size) segment template [cap, 3] = (0, page_size, p * page_size).
_SEG_COLS123_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
# Reusable read-only zero int32 buffer and scratch dummy int32 buffer per device.
_ZERO_I32_CACHE: dict[torch.device, torch.Tensor] = {}
_DUMMY_I32_CACHE: dict[torch.device, torch.Tensor] = {}


@functools.cache
def _dg():
    import deep_gemm

    return deep_gemm


@functools.cache
def _topk():
    from deep_select.interface import topk

    return topk


@functools.cache
def _deepinfer_ops():
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import (
        FP4_INDEX_KV_FORMAT,
    )
    from deepinfer.model_executor.layers.tilelang_ops.candidate_blocks import (
        candidate_block_max,
        get_candidate_compact_lens,
        restore_candidate_indices_inplace,
    )
    from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import (
        load_paged_kv_cache,
    )

    return (
        FP4_INDEX_KV_FORMAT,
        load_paged_kv_cache,
        candidate_block_max,
        get_candidate_compact_lens,
        restore_candidate_indices_inplace,
    )


@functools.lru_cache(maxsize=16)
def _cached_load_index_kv_kernel(block_size: int, index_batch_size: int):
    try:
        from deepinfer import PLATFORM

        if not getattr(PLATFORM, "is_npu", False):
            return None
        from deepinfer.model_executor.layers.tilelang_ops import ops
        from deepinfer.model_executor.layers.tilelang_ops.cache_common import (
            FP4_INDEX_KV_FORMAT,
        )

        return ops.load_paged_kv_cache_tl(
            FP4_INDEX_KV_FORMAT,
            block_size,
            index_batch_size=index_batch_size,
        )
    except Exception:
        return None


@functools.lru_cache(maxsize=32)
def _cached_candidate_block_max_kernel(max_model_len: int, block_size: int):
    try:
        from deepinfer.model_executor.layers.tilelang_ops import ops

        return ops.candidate_block_max_tl(max_model_len, block_size)
    except Exception:
        return None


@functools.lru_cache(maxsize=16)
def _cached_compact_lens_kernel(topk_blocks: int, block_size: int):
    try:
        from deepinfer.model_executor.layers.tilelang_ops import ops

        return ops.get_candidate_compact_lens_tl(topk_blocks, block_size)
    except Exception:
        return None


@functools.lru_cache(maxsize=16)
def _cached_restore_candidates_kernel(
    topk_tokens: int, topk_blocks: int, block_size: int
):
    try:
        from deepinfer.model_executor.layers.tilelang_ops import ops

        return ops.restore_candidate_indices_inplace_tl(
            topk_tokens, topk_blocks, block_size, False
        )
    except Exception:
        return None


def _get_zero_i32(device: torch.device, n: int) -> torch.Tensor:
    buf = _ZERO_I32_CACHE.get(device)
    if buf is None or buf.numel() < n:
        cap = max(8192, 1 << (max(1, n) - 1).bit_length())
        buf = torch.zeros(cap, dtype=torch.int32, device=device)
        _ZERO_I32_CACHE[device] = buf
    return buf[:n]


def _get_dummy_i32(device: torch.device, n: int) -> torch.Tensor:
    buf = _DUMMY_I32_CACHE.get(device)
    if buf is None or buf.numel() < n:
        cap = max(8192, 1 << (max(1, n) - 1).bit_length())
        buf = torch.empty(cap, dtype=torch.int32, device=device)
        _DUMMY_I32_CACHE[device] = buf
    return buf[:n]


def _get_seg_cols123_template(
    device: torch.device, page_size: int, total_segs: int
) -> torch.Tensor:
    key = (device, page_size)
    buf = _SEG_COLS123_CACHE.get(key)
    if buf is None or buf.shape[0] < total_segs:
        cap = max(4096, 1 << (max(1, total_segs) - 1).bit_length())
        cpu_tmpl = torch.empty((cap, 3), dtype=torch.int32)
        cpu_tmpl[:, 0] = 0
        cpu_tmpl[:, 1] = page_size
        cpu_tmpl[:, 2] = torch.arange(cap, dtype=torch.int32) * page_size
        buf = cpu_tmpl.to(device=device, non_blocking=True)
        _SEG_COLS123_CACHE[key] = buf
    return buf[:total_segs]


def _run_compact_lens(
    candidate_blocks: torch.Tensor, valid_lens: torch.Tensor, block_size: int
) -> torch.Tensor:
    if candidate_blocks.device.type == "npu":
        kernel = _cached_compact_lens_kernel(int(candidate_blocks.shape[1]), block_size)
        if kernel is not None:
            valid_1d = (
                valid_lens if valid_lens.is_contiguous() else valid_lens.contiguous()
            )
            compact_lens = torch.empty_like(valid_1d)
            kernel(candidate_blocks, valid_1d, compact_lens)
            return compact_lens
    _, _, _, get_candidate_compact_lens, _ = _deepinfer_ops()
    return get_candidate_compact_lens(candidate_blocks, valid_lens, block_size)


def _run_restore_candidates_inplace(
    compact_indices: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
) -> None:
    if (
        compact_indices.device.type == "npu"
        and compact_indices.stride(1) == 1
        and candidate_blocks.stride(1) == 1
        and compact_indices.stride(0) % 8 == 0
        and candidate_blocks.stride(0) % 8 == 0
    ):
        kernel = _cached_restore_candidates_kernel(
            int(compact_indices.shape[1]),
            int(candidate_blocks.shape[1]),
            block_size,
        )
        if kernel is not None:
            dummy_offset = _get_dummy_i32(
                compact_indices.device, int(compact_indices.shape[0])
            )
            kernel(compact_indices, candidate_blocks, dummy_offset)
            return
    _, _, _, _, restore_candidate_indices_inplace = _deepinfer_ops()
    restore_candidate_indices_inplace(
        compact_indices, candidate_blocks, block_size, output_idx_offset=None
    )


def _q_pair(indexer, q_packed: torch.Tensor, descale_q: torch.Tensor, rows: int):
    """View ``(q_packed uint8 [T, H, 64], descale_q uint8 [T, H, 2, 2])`` as ``(int8, int16)``."""
    packed_dim = indexer.index_head_dim // 2
    q_fp4 = q_packed.view(torch.int8).view(rows, indexer.n_heads, packed_dim)
    q_sf = descale_q.reshape(rows, indexer.n_heads, 4).view(torch.int16)
    return q_fp4, q_sf


def _bucket_max_seqlen_k(raw_max_k: int) -> int:
    """Round ``max_seqlen_k`` to a power-of-two >= 64 to cap TileLang JIT specializations."""
    if raw_max_k <= 64:
        return 64
    return 1 << (raw_max_k - 1).bit_length()


def _prefill_kv(
    pool,
    forward_batch,
    layer_id: int,
    ratio: int,
    load_segments: torch.Tensor,
    total_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load token-major ``(k_fp4 int8 [N, 64], k_sf int16 [N, 2])`` once per KV source."""
    item = pool.layer_mapping[layer_id]
    cache_key = (int(ratio), int(item.compress_layer_id))
    loaded_cache = getattr(forward_batch, "_dsv41_deepinfer_loaded_kv", None)
    if loaded_cache is None:
        loaded_cache = {}
        forward_batch._dsv41_deepinfer_loaded_kv = loaded_cache
    cached = loaded_cache.get(cache_key)
    if cached is not None and int(cached[0].shape[0]) == total_k:
        return cached

    kv_cache = pool.get_index_k_combined(layer_id)
    device = load_segments.device
    num_segs = int(load_segments.shape[0])
    if (
        device.type == "npu"
        and num_segs > 0
        and kv_cache.ndim == 4
        and kv_cache.dtype == torch.uint8
        and int(kv_cache.shape[3]) == 68
    ):
        num_blocks, block_size = int(kv_cache.shape[0]), int(kv_cache.shape[1])
        mostly_full = total_k * 4 >= num_segs * block_size * 3
        batch_sz = (
            4
            if (block_size in (32, 64) and total_k >= 16384 and mostly_full)
            else 1
        )
        load_kernel = _cached_load_index_kv_kernel(block_size, batch_sz)
        if load_kernel is not None:
            k_fp4 = torch.empty((total_k, 64), dtype=torch.int8, device=device)
            k_sf = torch.empty((total_k, 2), dtype=torch.int16, device=device)
            block_data = kv_cache.view(num_blocks, block_size * 68)
            cache_value = (
                block_data[:, : block_size * 64]
                .view(num_blocks, block_size, 64)
                .view(torch.int8)
            )
            # The combined block is ``block_size * 64`` bytes of fp4 data
            # followed by ``block_size * 4`` bytes of scale, so the scale slice
            # holds four bytes -- two int16 -- per token, not one. Group them
            # into the single int32 the kernel reads (``k_sf`` above is
            # ``[total_k, 2]`` int16 for the same reason).
            cache_sf = (
                block_data[:, block_size * 64 :]
                .view(num_blocks, block_size, 4)
                .view(torch.int32)
            )
            load_kernel(
                load_segments,
                k_fp4,
                k_sf.view(torch.int32).view(total_k),
                cache_value,
                cache_sf,
            )
            pair = (k_fp4, k_sf)
            loaded_cache[cache_key] = pair
            return pair

    fp4_index_fmt, load_paged_kv_cache, _, _, _ = _deepinfer_ops()
    loaded = load_paged_kv_cache(
        kv_cache,
        load_segments,
        total_k,
        layout=fp4_index_fmt,
    )
    pair = (loaded.quantized_data, loaded.sf_data)
    loaded_cache[cache_key] = pair
    return pair


def _extract_host_seq_list(val, bs: int) -> Optional[list[int]]:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val[:bs]] if len(val) >= bs else None
    if isinstance(val, torch.Tensor) and val.device.type == "cpu":
        return [int(x) for x in val[:bs].tolist()] if val.numel() >= bs else None
    return None


def _index_page_size_for_ratio(pool, ratio: int, layer=None) -> int:
    if layer is not None:
        return int(pool.get_index_k_page_size(layer.layer_id))
    indexer_pool = pool._indexer_pool(ratio)
    return int(indexer_pool.index_k_page_size)


def _prefill_plan(
    backend,
    layer,
    pos: torch.Tensor,
    forward_batch,
    q_rows: int,
    *,
    fm=None,
    ratio_override: Optional[int] = None,
) -> Tuple[torch.Tensor, int, torch.Tensor, list[int], torch.Tensor, torch.Tensor, bool]:
    """Build ``(load_segments, total_k, request_starts, lens_per_request, compress_lens, ke, zero_ks)``."""
    ratio = int(layer.compress_ratio) if ratio_override is None else int(ratio_override)
    if fm is None:
        fm = backend.forward_metadata
    plans = getattr(fm, "_dsv41_deepinfer_prefill_plans", None)
    if plans is None:
        plans = {}
        setattr(fm, "_dsv41_deepinfer_prefill_plans", plans)
    plan_key = (ratio, q_rows, int(pos.data_ptr()))
    if plan_key in plans:
        return plans[plan_key]

    bs = int(forward_batch.batch_size)
    device = pos.device
    seq_lens_list = _extract_host_seq_list(
        getattr(forward_batch, "seq_lens_cpu", None), bs
    )
    if seq_lens_list is None:
        pre_seq = getattr(fm, "_prepacked_prefill_seq", None)
        if pre_seq is not None and pre_seq.get("prefix_list") is not None:
            seq_lens_list = [
                int(sp) + int(sq)
                for sp, sq in zip(pre_seq["prefix_list"], pre_seq["seq_q_list"])
            ]
    if seq_lens_list is None:
        ext_list = _extract_host_seq_list(
            getattr(forward_batch, "extend_seq_lens_cpu", None), bs
        )
        pref_list = _extract_host_seq_list(
            getattr(forward_batch, "extend_prefix_lens_cpu", None), bs
        )
        if ext_list is not None and pref_list is not None:
            seq_lens_list = [int(sp) + int(sq) for sp, sq in zip(pref_list, ext_list)]
    if seq_lens_list is None:
        raw_seq = forward_batch.seq_lens[:bs]
        if isinstance(raw_seq, torch.Tensor):
            seq_lens_list = [int(x) for x in raw_seq.tolist()]
        else:
            seq_lens_list = [int(x) for x in raw_seq]

    lens_per_request = [s // ratio for s in seq_lens_list]
    total_k = sum(lens_per_request)
    if total_k == 0 or q_rows == 0:
        z = _get_zero_i32(device, q_rows)
        plan = (
            torch.empty((0, 4), dtype=torch.int32, device=device),
            0,
            z,
            lens_per_request,
            z,
            z,
            True,
        )
        plans[plan_key] = plan
        return plan

    starts_cpu = [0] * bs
    acc = 0
    for i in range(bs):
        starts_cpu[i] = acc
        acc += lens_per_request[i]

    seg_cache = getattr(fm, "_dsv41_deepinfer_load_segs", None)
    if seg_cache is None:
        seg_cache = {}
        setattr(fm, "_dsv41_deepinfer_load_segs", seg_cache)
    if ratio in seg_cache:
        load_segments = seg_cache[ratio]
    else:
        page_size = _index_page_size_for_ratio(backend.token_to_kv_pool, ratio, layer)
        index_page_table = getattr(fm, f"c{ratio}_index_page_table", None)
        if index_page_table is None:
            lid = getattr(layer, "layer_id", -1)
            raise RuntimeError(
                f"DeepSeek-V4.1 DeepInfer prefill for layer {lid} is "
                f"missing the c{ratio} index page table."
            )
        total_segs = sum(
            (length + page_size - 1) // page_size for length in lens_per_request
        )
        load_segments = torch.empty((total_segs, 4), dtype=torch.int32, device=device)
        if bs == 1:
            tmpl = _get_seg_cols123_template(device, page_size, total_segs)
            load_segments[:, 0].copy_(index_page_table[0, :total_segs])
            load_segments[:, 1:].copy_(tmpl)
            rem = total_k % page_size
            if rem != 0:
                load_segments[-1, 2] = rem
        else:
            req_idx_list: list[int] = []
            page_idx_list: list[int] = []
            cols123_list: list[list[int]] = []
            for req_i, (length, dst_base) in enumerate(
                zip(lens_per_request, starts_cpu)
            ):
                n_pages = (length + page_size - 1) // page_size
                for p in range(n_pages):
                    req_idx_list.append(req_i)
                    page_idx_list.append(p)
                    off = p * page_size
                    cols123_list.append(
                        [0, min(page_size, length - off), dst_base + off]
                    )
            idx_pair = torch.tensor(
                [req_idx_list, page_idx_list], dtype=torch.int64
            ).to(device=device, non_blocking=True)
            cols123_dev = torch.tensor(cols123_list, dtype=torch.int32).to(
                device=device, non_blocking=True
            )
            load_segments[:, 0].copy_(index_page_table[idx_pair[0], idx_pair[1]])
            load_segments[:, 1:].copy_(cols123_dev)
        seg_cache[ratio] = load_segments

    pre_unclamped = getattr(fm, "_dsv41_unclamped_cmp_lens", None)
    pre_cmp = pre_unclamped.get(ratio) if pre_unclamped is not None else None
    if pre_cmp is not None and int(pre_cmp.numel()) >= q_rows:
        compress_lens = pre_cmp[:q_rows]
        if not compress_lens.is_contiguous():
            compress_lens = compress_lens.contiguous()
    else:
        pos_slice = pos.reshape(-1)[:q_rows]
        pos_i32 = (
            pos_slice if pos_slice.dtype == torch.int32 else pos_slice.to(torch.int32)
        )
        if ratio == 1:
            compress_lens = pos_i32 + 1
        elif ratio == 2:
            compress_lens = (pos_i32 + 1) >> 1
        else:
            compress_lens = (pos_i32 + 1) // ratio
        if not compress_lens.is_contiguous():
            compress_lens = compress_lens.contiguous()

    zero_ks = bs <= 1 or all(s == 0 for s in starts_cpu)
    if zero_ks:
        request_starts = _get_zero_i32(device, q_rows)
        ke = compress_lens
    else:
        extend_list = _extract_host_seq_list(
            getattr(forward_batch, "extend_seq_lens_cpu", None), bs
        )
        if extend_list is not None and sum(extend_list) == q_rows:
            rs_cpu: list[int] = []
            for s_val, cnt in zip(starts_cpu, extend_list):
                if cnt > 0:
                    rs_cpu.extend([s_val] * cnt)
            request_starts = torch.tensor(rs_cpu, dtype=torch.int32).to(
                device=device, non_blocking=True
            )
        else:
            cu = fm.actual_seq_lengths_q_pa
            rows_per_request = (cu[1 : 1 + bs] - cu[:bs]).to(torch.int64)
            starts_dev = torch.tensor(starts_cpu, dtype=torch.int32).to(
                device=device, non_blocking=True
            )
            request_starts = torch.repeat_interleave(
                starts_dev,
                rows_per_request,
                output_size=q_rows,
            )
        ke = request_starts + compress_lens

    plan = (
        load_segments,
        total_k,
        request_starts,
        lens_per_request,
        compress_lens,
        ke,
        zero_ks,
    )
    plans[plan_key] = plan
    return plan


def prebuild_prefill_index_plans(
    backend,
    pos: torch.Tensor,
    forward_batch,
    q_rows: int,
    ratios: list[int] | tuple[int, ...],
    *,
    fm=None,
) -> None:
    """Prebuild ``_prefill_plan`` on an auxiliary stream before the layer loop."""
    target_fm = backend.forward_metadata if fm is None else fm
    for ratio in ratios:
        if getattr(target_fm, f"c{ratio}_index_page_table", None) is None:
            continue
        _prefill_plan(
            backend,
            None,
            pos,
            forward_batch,
            q_rows,
            fm=target_fm,
            ratio_override=int(ratio),
        )


def _decode_meta(backend, layer, forward_batch, rows: int):
    """Build ``(klen [bs] int32, block_table [bs, pages], query_indices [T])``."""
    ratio = layer.compress_ratio
    fm = backend.forward_metadata
    klen = (backend._dsv41_qli_kv_lens(forward_batch) // ratio).to(torch.int32)
    block_table = getattr(fm, f"c{ratio}_index_page_table")
    if block_table is None:
        raise RuntimeError(
            f"DeepSeek-V4.1 DeepInfer decode for layer {layer.layer_id} is "
            f"missing the c{ratio} index page table."
        )
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)
    batch = int(forward_batch.batch_size)
    if batch == rows:
        query_indices = torch.arange(rows, device=klen.device, dtype=torch.int32)
    else:
        cu = fm.actual_seq_lengths_q_pa
        counts = (cu[1 : 1 + batch] - cu[:batch]).to(torch.int64)
        query_indices = torch.repeat_interleave(
            torch.arange(batch, device=klen.device, dtype=torch.int32),
            counts,
            output_size=rows,
        )
    return klen, block_table, query_indices


def _candidate_cfg(indexer):
    if not getattr(indexer, "is_candidate_source", False):
        return None
    topk_blocks = int(getattr(indexer, "candidate_topk_blocks", 0) or 0)
    block_size = int(getattr(indexer, "candidate_block_size", 0) or 0)
    if topk_blocks <= 0 or block_size <= 0:
        return None
    return topk_blocks, block_size


def _publish_candidates(
    p_sum: torch.Tensor,
    klen: torch.Tensor,
    block_size: int,
    topk_blocks: int,
    out: torch.Tensor,
) -> None:
    block_scores = None
    valid_blocks = None
    if p_sum.device.type == "npu":
        num_rows, max_model_len = int(p_sum.shape[0]), int(p_sum.shape[1])
        kernel = _cached_candidate_block_max_kernel(max_model_len, block_size)
        if kernel is not None:
            num_blocks = (max_model_len + block_size - 1) // block_size
            score_row_items = _TOPK_ROW_ALIGNMENT_BYTES // p_sum.element_size()
            score_stride = (
                (num_blocks + score_row_items - 1)
                // score_row_items
                * score_row_items
            )
            score_storage = torch.empty(
                (num_rows, score_stride),
                dtype=torch.bfloat16,
                device=p_sum.device,
            )
            valid_blocks_size = (num_rows + 3) // 4 * 4
            klen_1d = klen if klen.is_contiguous() else klen.contiguous()
            valid_full = torch.empty(
                (valid_blocks_size,), dtype=klen_1d.dtype, device=klen_1d.device
            )
            kernel(p_sum, klen_1d, score_storage[:, :num_blocks], valid_full)
            block_scores = score_storage
            valid_blocks = valid_full[:num_rows]
    if block_scores is None:
        _, _, candidate_block_max, _, _ = _deepinfer_ops()
        block_scores, valid_blocks = candidate_block_max(p_sum, klen, block_size)
    _topk()(
        block_scores,
        topk_blocks,
        sorted=False,
        end=valid_blocks,
        indices_type=torch.int32,
        sorted_index=True,
        output_idx=out,
        idx_oob_fill_value=-1,
        return_value=False,
    )


def _consumer_blocks(backend, layer, rows: int):
    blocks = getattr(backend.forward_metadata, "dsv41_candidate_blocks", None)
    if blocks is None:
        raise RuntimeError(
            f"DeepSeek-V4.1 DeepInfer consumer for layer {layer.layer_id} has no "
            "published candidate blocks; the source layer must run first."
        )
    block_ids, block_lens = blocks
    if block_ids.shape[0] != rows:
        raise RuntimeError(
            "DeepSeek-V4.1 DeepInfer candidate blocks are stale: "
            f"{block_ids.shape[0]} rows published, {rows} needed."
        )
    return block_ids, block_lens


def prefill_topk(
    backend,
    layer,
    x,
    q_lora,
    pos,
    forward_batch,
    *,
    candidate: bool = False,
    use_candidates: bool = False,
    index_q_b=None,
    index_weights=None,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Prefill index top-k: dense, candidate source, or sparse consumer."""
    del candidate
    indexer = layer.indexer
    ratio = layer.compress_ratio
    pool = backend.token_to_kv_pool
    rows = int((index_q_b if index_q_b is not None else q_lora).shape[0])
    topk = int(backend._dsv4_index_topk)

    q_packed, descale_q, weights = backend._dsv41_index_q(
        layer,
        x,
        q_lora,
        pos,
        index_q_b=index_q_b,
        forward_batch=forward_batch,
        index_weights=index_weights,
    )
    q_fp4, q_sf = _q_pair(indexer, q_packed, descale_q, rows)
    weights = align_mqa_weights(weights)

    cfg = _candidate_cfg(indexer)
    if use_candidates:
        block_ids, block_lens = _consumer_blocks(backend, layer, rows)
        block_size = int(indexer.candidate_block_size)
    else:
        block_ids = block_lens = None
        block_size = cfg[1] if cfg is not None else 0

    (
        load_segments,
        total_k,
        request_starts,
        lens_per_request,
        compress_lens,
        ke,
        zero_ks,
    ) = _prefill_plan(backend, layer, pos, forward_batch, rows)
    if total_k == 0:
        empty = torch.full((rows, topk), -1, dtype=torch.int32, device=q_fp4.device)
        return empty, None

    k_fp4, k_sf = _prefill_kv(
        pool, forward_batch, layer.layer_id, ratio, load_segments, total_k
    )
    kv = (k_fp4, k_sf)
    dg = _dg()
    topk_fn = _topk()

    published = None
    if cfg is not None:
        topk_blocks = cfg[0]
        phys_blocks = (topk_blocks + 7) // 8 * 8
        out_blocks_storage = torch.empty(
            (rows, phys_blocks), dtype=torch.int32, device=q_fp4.device
        )
        out_blocks = out_blocks_storage[:, :topk_blocks]
        published = (out_blocks, None)

    max_k = _bucket_max_seqlen_k(max(lens_per_request, default=0))
    # Bound chunk size so intermediate [chunk_rows, max_k] bf16 logits stay <= 1 GB.
    chunk_rows = min(_PREFILL_CHUNK_ROWS, max(8, (1 << 30) // max(1, max_k * 2) // 8 * 8))
    out = torch.empty((rows, topk), dtype=torch.int32, device=q_fp4.device)
    for start in range(0, rows, chunk_rows):
        chunk = slice(start, min(start + chunk_rows, rows))
        q_chunk = (q_fp4[chunk], q_sf[chunk])
        lens_chunk = compress_lens[chunk]
        if block_ids is None:
            p_sum = dg.fp8_fp4_mqa_logits(
                q_chunk,
                kv,
                weights[chunk],
                request_starts[chunk],
                ke[chunk],
                max_seqlen_k=max_k,
            )
            topk_end = lens_chunk
        else:
            meta_cache = getattr(forward_batch, "_dsv41_deepinfer_sparse_meta", None)
            if meta_cache is None:
                meta_cache = {}
                forward_batch._dsv41_deepinfer_sparse_meta = meta_cache
            meta_key = (
                ratio,
                rows,
                int(pos.data_ptr()),
                int(block_ids.data_ptr()),
                id(backend.forward_metadata),
                chunk.start,
                chunk.stop,
                block_size,
                int(block_ids.shape[1]),
                q_fp4.dtype,
            )
            schedule = meta_cache.get(meta_key)
            if schedule is None:
                ks = request_starts[chunk]
                ke_chunk = ke[chunk]
                if zero_ks:
                    absolute = block_ids[chunk]
                else:
                    base = torch.div(ks, block_size, rounding_mode="floor")
                    absolute = block_ids[chunk] + base.unsqueeze(1)
                schedule = dg.get_sparse_mqa_logits_metadata(
                    ks,
                    ke_chunk,
                    k_fp4.shape[0],
                    absolute,
                    q_fp4.dtype,
                    block_size,
                )
                meta_cache[meta_key] = schedule
            p_sum = dg.fp8_fp4_sparse_mqa_logits(
                q_chunk,
                kv,
                weights[chunk],
                schedule,
                block_ids.shape[1],
                block_size,
            )
            topk_end = block_lens[chunk]
        if cfg is not None:
            _publish_candidates(
                p_sum,
                lens_chunk,
                block_size,
                cfg[0],
                published[0][chunk],
            )
        topk_fn(
            p_sum,
            topk,
            sorted=False,
            end=topk_end,
            indices_type=torch.int32,
            sorted_index=True,
            output_idx=out[chunk],
            output_idx_offset=None,
            idx_oob_fill_value=-1,
            return_value=False,
        )
        if block_ids is not None:
            _run_restore_candidates_inplace(
                out[chunk], block_ids[chunk], block_size
            )
        del p_sum

    if published is not None:
        published = (
            published[0],
            _run_compact_lens(published[0], compress_lens, block_size),
        )
    return out, published


def decode_topk(
    backend,
    layer,
    x,
    q_lora,
    pos,
    forward_batch,
    *,
    candidate: bool = False,
    use_candidates: bool = False,
    index_q_b=None,
    index_weights=None,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Decode / verify index top-k returning sequence-local logical indices."""
    del candidate
    indexer = layer.indexer
    ratio = layer.compress_ratio
    pool = backend.token_to_kv_pool
    rows = int((index_q_b if index_q_b is not None else q_lora).shape[0])
    topk = int(backend._dsv4_index_topk)

    q_packed, descale_q, weights = backend._dsv41_index_q(
        layer,
        x,
        q_lora,
        pos,
        index_q_b=index_q_b,
        forward_batch=forward_batch,
        index_weights=index_weights,
    )
    q_fp4, q_sf = _q_pair(indexer, q_packed, descale_q, rows)
    weights = align_mqa_weights(weights)

    klen, block_table, query_indices = _decode_meta(
        backend, layer, forward_batch, rows
    )
    if block_table.shape[0] == rows:
        klen_rows = klen
        block_table_rows = block_table
    else:
        klen_rows = klen[query_indices]
        block_table_rows = block_table[query_indices]
    klen_col = klen_rows.unsqueeze(1)
    kv_cache = pool.get_index_k_combined(layer.layer_id)
    compressed_block_size = int(kv_cache.shape[1])

    if use_candidates:
        block_ids, block_lens = _consumer_blocks(backend, layer, rows)
        block_size = int(indexer.candidate_block_size)
        topk_lens = block_lens
    else:
        block_ids = block_lens = None
        block_size = 0
        topk_lens = klen_rows

    dg = _dg()
    topk_fn = _topk()

    cfg = _candidate_cfg(indexer)
    out_blocks = None
    if cfg is not None:
        topk_blocks = cfg[0]
        phys_blocks = (topk_blocks + 7) // 8 * 8
        out_blocks_storage = torch.empty(
            (rows, phys_blocks), dtype=torch.int32, device=q_fp4.device
        )
        out_blocks = out_blocks_storage[:, :topk_blocks]

    q_paged = (q_fp4.unsqueeze(1), q_sf.unsqueeze(1))
    context_len = int(getattr(backend, "_dsv4_context_len", 0) or 0)
    max_context = (
        context_len // ratio
        if context_len
        else (int(klen.max().item()) if klen.numel() else 0)
    )
    if block_ids is None:
        schedule_cache = getattr(forward_batch, "_dsv41_deepinfer_decode_meta", None)
        if schedule_cache is None:
            schedule_cache = {}
            forward_batch._dsv41_deepinfer_decode_meta = schedule_cache
        dense_key = ("dense", ratio, rows)
        schedule = schedule_cache.get(dense_key)
        if schedule is None:
            schedule = dg.get_paged_mqa_logits_metadata(
                klen_col,
                int(backend._dsv4_index_n_heads),
                query_indices,
            )
            schedule_cache[dense_key] = schedule
        p_sum = dg.fp8_fp4_paged_mqa_logits(
            q_paged,
            kv_cache,
            weights,
            klen_col,
            block_table_rows,
            schedule,
            max_context,
            indices=query_indices,
            use_ascend_kv_layout=False,
        )
    else:
        schedule_cache = getattr(forward_batch, "_dsv41_deepinfer_decode_meta", None)
        if schedule_cache is None:
            schedule_cache = {}
            forward_batch._dsv41_deepinfer_decode_meta = schedule_cache
        sparse_key = (
            "sparse",
            ratio,
            rows,
            compressed_block_size,
            int(block_ids.shape[1]),
            block_size,
            q_fp4.dtype,
        )
        schedule = schedule_cache.get(sparse_key)
        if schedule is None:
            schedule = dg.get_paged_sparse_mqa_logits_metadata(
                klen_rows,
                block_table_rows,
                query_indices,
                compressed_block_size,
                block_ids,
                q_fp4.dtype,
                block_size,
            )
            schedule_cache[sparse_key] = schedule
        p_sum = dg.fp8_fp4_paged_sparse_mqa_logits(
            q_paged,
            kv_cache,
            weights,
            schedule,
            block_ids.shape[1],
            block_size,
        )

    if out_blocks is not None:
        _publish_candidates(p_sum, klen_rows, cfg[1], cfg[0], out_blocks)

    topk_index = topk_fn(
        p_sum,
        topk,
        sorted=False,
        end=topk_lens,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
    )[1]
    if block_ids is not None:
        _run_restore_candidates_inplace(topk_index, block_ids, block_size)
    del p_sum
    published = None
    if out_blocks is not None:
        published = (
            out_blocks,
            _run_compact_lens(out_blocks, klen_rows, cfg[1]),
        )
    return topk_index, published
