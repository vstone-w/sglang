"""Fused RMSNorm + RoPE + MXFP8 quantize + paged scatter for the prefill SWA KV row.

Wraps the DeepInfer store-fusion TileLang kernel vendored as
``flashmla_kv_ops/asc/fused_transform.py``.  One kernel replaces the
``npu_rms_norm`` -> ``apply_rotary_mul_inplace`` -> ``kv_compress_epilog_v2`` chain that the
unfused prefill path runs per layer.

Measured on Ascend 950DT, chunk 2k, req40/warm40/meas20:
    off : 23,590.8 tok/s @ 86.813 ms
    on  : 24,070.7 tok/s @ 85.083 ms   (+2.0 %, two runs within 0.03 %)
At 32k rows/step the same kernel is 13 % slower, so it is gated by row count.

Enable with ``SGLANG_EXPERIMENT_FUSED_KV_ROW=1``.  Any mismatch or error falls back to the
original path (returns False).
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.asc.fused_transform import (
    fused_norm_rope_cast_store_kvcache_tl,
)
from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.cache_common import KVCacheFormat

logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("SGLANG_EXPERIMENT_FUSED_KV_ROW") == "1"
_MAX_ROWS = int(os.environ.get("SGLANG_FUSED_KV_ROW_MAX_ROWS", "4096"))

_FNS: dict = {}
_TABLE: dict = {}
_LOGGED = False
_REJECTED: set = set()

# 544 B MQSMLA SWA row: 512 fp8 values + 16 bf16 scale words
_MQSMLA_FMT = KVCacheFormat(
    quantized_dtype="e4m3",
    quantized_elements=512,
    elements_per_sf=32,
    do_cast=True,
    sf_format="bf16",
    note="mqsmla swa kv",
    token_interleaved=True,
)


def enabled() -> bool:
    return _ENABLED


def _reject(tag) -> None:
    if tag in _REJECTED:
        return
    _REJECTED.add(tag)
    logger.info("fused KV row rejected: %s", tag)


def _fn(head_dim: int, rotary: int, offset: int, eps: float, block_size: int, pos_dtype: str):
    key = (head_dim, rotary, offset, eps, block_size, pos_dtype)
    fn = _FNS.get(key)
    if fn is None:
        fn = fused_norm_rope_cast_store_kvcache_tl(
            1,
            head_dim,
            do_norm=True,
            norm_eps=eps,
            do_rope=True,
            rotary_dim=rotary,
            rope_offset=offset,
            positions_dtype=pos_dtype,
            is_neox=False,
            conjugate=False,
            cast_fmt="e4m3",
            num_per_channels=32,
            round_sf=True,
            sf_format="bf16",
            return_bf16=False,
            bf16_stage="",
            return_quant=False,
            cache_layout=_MQSMLA_FMT,
            block_size=block_size,
        )
        _FNS[key] = fn
    return fn


def _cos_sin_table(cos4: torch.Tensor, sin4: torch.Tensor) -> torch.Tensor:
    """[T,1,1,rotary] pair-repeated bf16 COS/SIN -> the kernel's [T, rotary] fp32 table."""
    key = (id(cos4), id(sin4))
    hit = _TABLE.get(key)
    if hit is not None and hit[0] is cos4 and hit[1] is sin4:
        return hit[2]
    cos = cos4[..., 0::2].reshape(cos4.shape[0], -1)
    sin = sin4[..., 0::2].reshape(sin4.shape[0], -1)
    table = torch.cat((cos, sin), dim=-1).float().contiguous()
    _TABLE[key] = (cos4, sin4, table)
    return table


def try_fused_row(
    pool,
    layer_id: int,
    loc: torch.Tensor,
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    cos4: torch.Tensor,
    sin4: torch.Tensor,
    qk_nope_dim: int,
) -> bool:
    """Norm + RoPE + MXFP8 (bf16 scales) + paged scatter in one kernel.

    Returns True when the row was written; False means the caller must run the original path.
    """
    global _LOGGED
    if not _ENABLED:
        return False
    try:
        if kv.ndim != 2 or kv.dtype != torch.bfloat16:
            _reject("kv shape/dtype %s %s" % (tuple(kv.shape), kv.dtype))
            return False
        head_dim = kv.shape[-1]
        rotary = int(cos4.shape[-1])
        if head_dim != 512 or rotary != 64 or qk_nope_dim != head_dim - rotary:
            _reject("dims %s %s %s" % (head_dim, rotary, qk_nope_dim))
            return False
        if positions.dtype not in (torch.int32, torch.int64):
            _reject("pos dtype %s" % positions.dtype)
            return False
        rows = kv.shape[0]
        if rows > _MAX_ROWS:
            # measured: +2 % at 2048 rows/step, -13 % at 32768 rows/step
            _reject("rows %d > %d" % (rows, _MAX_ROWS))
            return False

        window = pool.request_window
        if window is not None:
            buf = window.buffer(pool._swa_local_layer_id(layer_id))
        else:
            swa_pool = getattr(pool, "swa_kv_pool", None)
            if swa_pool is None:
                _reject("no swa_kv_pool")
                return False
            buf = swa_pool.kv_buffer[pool._swa_local_layer_id(layer_id)]
        if buf.shape[-1] != 544:
            _reject("row bytes %s" % (tuple(buf.shape),))
            return False
        # the kernel wants a 3-D uint8 [pages, block, 544]; the pool stores fp8 (pages, block, 1, 544)
        buf3 = buf.view(torch.uint8).reshape(buf.shape[0], buf.shape[1], 544)

        idx = loc.reshape(-1)
        if idx.numel() < rows:
            idx = torch.cat(
                [idx, torch.full((rows - idx.numel(),), -1, dtype=idx.dtype, device=idx.device)]
            )
        elif idx.numel() > rows:
            _reject("loc longer than rows %d > %d" % (idx.numel(), rows))
            return False
        sink = buf3.shape[0] * buf3.shape[1] - 1
        kv_rows, idx = pool._dead_rows_to_sink(kv, idx, sink)

        pos_dtype = "int32" if positions.dtype == torch.int32 else "int64"
        fn = _fn(head_dim, rotary, qk_nope_dim, float(eps), int(buf3.shape[1]), pos_dtype)
        fn(
            kv_rows.contiguous(),
            kv_weight,
            positions.reshape(-1),
            _cos_sin_table(cos4, sin4),
            None,
            None,
            None,
            None,
            buf3,
            idx.reshape(-1).to(torch.int32),
        )
        if not _LOGGED:
            _LOGGED = True
            logger.info(
                "fused KV row active: rows=%d block=%d window=%s",
                rows,
                buf3.shape[1],
                window is not None,
            )
        return True
    except Exception as exc:  # an opt-in experiment must never break the model
        logger.warning("fused KV row fell back: %s", exc)
        return False
