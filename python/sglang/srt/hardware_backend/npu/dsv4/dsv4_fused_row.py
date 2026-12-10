"""Fused RMSNorm + RoPE + MXFP8 quantize + paged scatter for 544B MQSMLA SWA KV rows.

Routes DeepSeek-V4.1 MQSMLA SWA KV writes through the dedicated single-pass
register-resident TileLang kernel ``flashmla_kv_ops/asc/swa_kv_fused_row.py``,
replacing the per-layer ``npu_rms_norm`` -> ``apply_rotary_mul_inplace`` ->
``kv_compress_epilog_v2`` chain with one vector kernel launch and zero pre/post
activation copies:

* Reads ``kv = qkv_a[..., q_lora_rank:]`` directly in place via 32B-aligned row
  strides without materializing ``kv.contiguous()``;
* Indexes a load-time cached ``[max_pos, 64]`` BF16-rounded FP32 ``cossin`` table
  from ``freqs_cis`` (safe for arbitrary prefix offsets, multi-request batches,
  chunked prefill, late-layer tails, and decode);
* Supports both 4-D paged ``swa_kv_pool`` buffers ``(pages, block, 1, 544)`` and
  2-D ``request_window`` workspaces ``(workspace_rows, 544)``;
* Adapts ``tokens_per_tile`` (``2`` for ``rows <= 256``, ``16`` for ``rows > 256``)
  and pre-JITs kernels before BCG / ACLGraph stream capture.

Enable with ``SGLANG_EXPERIMENT_FUSED_KV_ROW=1``. Any mismatch or error falls back
to the original path (returns False).
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("SGLANG_EXPERIMENT_FUSED_KV_ROW") == "1"
_MAX_ROWS = int(os.environ.get("SGLANG_FUSED_KV_ROW_MAX_ROWS", "0")) or None

_TILE_TIERS = (2, 16)
_SMALL_TILE_MAX_ROWS = 256

# (eps, block_size, pos_dtype, tokens_per_tile) -> compiled TileLang kernel
_KERNELS: dict[tuple[float, int, str, int], object] = {}
# (id(freqs_cis), device) -> (freqs_cis_ref, [max_pos, 64] bf16-rounded fp32 table)
_FREQ_COS_SIN_CACHE: dict[
    tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]
] = {}
# Single-slot fallback only for legacy callers that omit freqs_cis at pos < T.
_LEGACY_TABLE: list = []

_LOGGED = False
_REJECTED: set[str] = set()


@lru_cache(maxsize=1)
def _tilelang_ascend_installed() -> bool:
    return (
        importlib.util.find_spec("tilelang") is not None
        and importlib.util.find_spec("tilelang.ascend") is not None
        and importlib.util.find_spec("tile_kernels") is not None
    )


def enabled() -> bool:
    return _ENABLED


def _is_stream_capturing() -> bool:
    return bool(
        hasattr(torch, "npu")
        and hasattr(torch.npu, "is_current_stream_capturing")
        and torch.npu.is_current_stream_capturing()
    )


def _reject(tag: str) -> None:
    if tag in _REJECTED:
        return
    _REJECTED.add(tag)
    logger.info("fused KV row rejected: %s", tag)


def _select_tokens_per_tile(rows: int) -> int:
    return 2 if rows <= _SMALL_TILE_MAX_ROWS else 16


def _get_kernel(
    eps: float,
    block_size: int,
    pos_dtype: str,
    tokens_per_tile: int,
    *,
    capturing: bool = False,
):
    key = (float(eps), int(block_size), pos_dtype, int(tokens_per_tile))
    kernel = _KERNELS.get(key)
    if kernel is not None or capturing:
        return kernel
    from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops import ops

    kernel = ops.swa_kv_norm_rope_store_tl(
        norm_eps=float(eps),
        block_size=int(block_size),
        positions_dtype=pos_dtype,
        tokens_per_tile=int(tokens_per_tile),
    )
    _KERNELS[key] = kernel
    return kernel


def get_swa_cos_sin_table(
    freqs_cis: torch.Tensor, *, capturing: bool = False
) -> Optional[torch.Tensor]:
    """Return static ``[max_pos, 64]`` BF16-rounded FP32 ``[cos, sin]`` for ``freqs_cis``."""
    key = (id(freqs_cis), freqs_cis.device)
    cached = _FREQ_COS_SIN_CACHE.get(key)
    if cached is not None and cached[0] is freqs_cis:
        return cached[1]
    if capturing:
        return None
    table = (
        torch.cat((freqs_cis.real.contiguous(), freqs_cis.imag.contiguous()), dim=-1)
        .to(dtype=torch.bfloat16)
        .to(dtype=torch.float32)
        .contiguous()
    )
    _FREQ_COS_SIN_CACHE[key] = (freqs_cis, table)
    return table


def _legacy_cos_sin_table(cos4: torch.Tensor, sin4: torch.Tensor) -> torch.Tensor:
    """Fallback ``[T, 64]`` table only when ``freqs_cis`` was not supplied."""
    if _LEGACY_TABLE and _LEGACY_TABLE[0] is cos4 and _LEGACY_TABLE[1] is sin4:
        return _LEGACY_TABLE[2]
    cos = cos4[..., 0::2].reshape(cos4.shape[0], -1)
    sin = sin4[..., 0::2].reshape(sin4.shape[0], -1)
    table = torch.cat((cos, sin), dim=-1).float().contiguous()
    _LEGACY_TABLE[:] = [cos4, sin4, table]
    return table


def prime_fused_row(
    freqs_cis: Optional[torch.Tensor],
    *,
    eps: float,
    block_sizes: tuple[int, ...] = (128,),
) -> None:
    """Pre-materialize static ``cossin`` in HBM and pre-JIT tile tiers before graph capture."""
    if (
        not _ENABLED
        or freqs_cis is None
        or freqs_cis.device.type != "npu"
        or freqs_cis.ndim != 2
        or freqs_cis.shape[1] != 32
        or not freqs_cis.is_complex()
        or not _tilelang_ascend_installed()
        or _is_stream_capturing()
    ):
        return
    try:
        get_swa_cos_sin_table(freqs_cis, capturing=False)
        for bs in dict.fromkeys(int(b) for b in block_sizes if b and int(b) > 0):
            for pos_dtype in ("int64", "int32"):
                for tile in _TILE_TIERS:
                    _get_kernel(eps, bs, pos_dtype, tile, capturing=False)
    except Exception as exc:
        logger.warning("fused KV row warmup skipped: %s", exc)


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
    *,
    freqs_cis: Optional[torch.Tensor] = None,
) -> bool:
    """Norm + RoPE + MXFP8 (bf16 scales) + paged scatter in one single-pass kernel.

    Returns True when the row was written; False means the caller must run the original path.
    """
    global _LOGGED
    if not _ENABLED:
        return False
    try:
        if kv.device.type != "npu" or not _tilelang_ascend_installed():
            return False
        if kv.ndim != 2 or kv.dtype != torch.bfloat16:
            _reject(f"kv shape/dtype {tuple(kv.shape)} {kv.dtype}")
            return False
        if kv_weight.dtype != torch.bfloat16 or kv_weight.numel() != 512:
            _reject(f"kv_weight {tuple(kv_weight.shape)} {kv_weight.dtype}")
            return False
        head_dim = int(kv.shape[1])
        rotary = (
            int(freqs_cis.shape[1]) * 2
            if freqs_cis is not None and freqs_cis.ndim == 2
            else int(cos4.shape[-1])
        )
        if head_dim != 512 or rotary != 64 or qk_nope_dim != 448:
            _reject(f"dims {head_dim} {rotary} {qk_nope_dim}")
            return False
        if positions.dtype not in (torch.int32, torch.int64):
            _reject(f"pos dtype {positions.dtype}")
            return False
        rows = int(kv.shape[0])
        if rows == 0:
            return True
        if _MAX_ROWS is not None and rows > _MAX_ROWS:
            _reject(f"rows {rows} > {_MAX_ROWS}")
            return False
        pos_1d = positions.reshape(-1)
        if pos_1d.numel() != rows:
            _reject(f"pos rows {pos_1d.numel()} != {rows}")
            return False

        capturing = _is_stream_capturing()
        if freqs_cis is not None:
            if (
                freqs_cis.device != kv.device
                or freqs_cis.ndim != 2
                or freqs_cis.shape[1] != 32
                or not freqs_cis.is_complex()
            ):
                _reject("freqs_cis geometry/device mismatch")
                return False
            cossin_table = get_swa_cos_sin_table(freqs_cis, capturing=capturing)
            if cossin_table is None:
                _reject("freqs_cis table not primed before stream capture")
                return False
        else:
            if capturing:
                _reject("legacy cos4/sin4 table disallowed during stream capture")
                return False
            cossin_table = _legacy_cos_sin_table(cos4, sin4)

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
            _reject(f"row bytes {tuple(buf.shape)}")
            return False
        if buf.ndim == 2:
            # request_window workspace is 2-D (workspace_rows, 544): view as 1 virtual block.
            buf3 = buf.view(torch.uint8).reshape(1, buf.shape[0], 544)
        elif buf.ndim == 4 and buf.shape[2] == 1:
            # PA_ND pool stores (pages, block, 1, 544).
            buf3 = buf.view(torch.uint8).reshape(buf.shape[0], buf.shape[1], 544)
        elif buf.ndim == 3:
            buf3 = buf.view(torch.uint8)
        else:
            _reject(f"unexpected cache shape {tuple(buf.shape)}")
            return False
        if buf3.stride(-1) != 1 or (buf3.stride(1) % 32) != 0 or (buf3.stride(0) % 32) != 0:
            _reject(f"unaligned cache strides {buf3.stride()}")
            return False

        idx = loc.reshape(-1)
        if idx.numel() < rows:
            idx = torch.cat(
                [
                    idx,
                    torch.full(
                        (rows - idx.numel(),), -1, dtype=idx.dtype, device=idx.device
                    ),
                ]
            )
        elif idx.numel() > rows:
            _reject(f"loc longer than rows {idx.numel()} > {rows}")
            return False

        if getattr(pool, "swa_req_ring_size", None) is not None:
            sink = int(buf3.shape[0] * buf3.shape[1] - 1)
            kv_rows, idx = pool._dead_rows_to_sink(kv, idx, sink)
        else:
            kv_rows = kv

        # Direct zero-copy strided DMA when row pitch & base offset are 32B-aligned
        # (16 BF16 elements = 32B), e.g. kv = qkv_a[..., 1536:] with stride (2048, 1).
        if (
            kv_rows.stride(1) != 1
            or kv_rows.stride(0) < head_dim
            or (kv_rows.stride(0) % 16) != 0
            or (kv_rows.storage_offset() % 16) != 0
        ):
            kv_rows = kv_rows.contiguous()
        if not kv_weight.is_contiguous():
            kv_weight = kv_weight.contiguous()
        if not pos_1d.is_contiguous():
            pos_1d = pos_1d.contiguous()
        if idx.dtype != torch.int32 or not idx.is_contiguous():
            idx = idx.to(torch.int32).contiguous()

        pos_dtype = "int32" if pos_1d.dtype == torch.int32 else "int64"
        tile = _select_tokens_per_tile(rows)
        block_size = int(buf3.shape[1])
        kernel = _get_kernel(
            float(eps), block_size, pos_dtype, tile, capturing=capturing
        )
        if kernel is None:
            _reject(
                f"kernel not primed before capture (block={block_size}, pos={pos_dtype}, tile={tile})"
            )
            return False

        kernel(
            kv_rows,
            kv_weight,
            pos_1d,
            cossin_table,
            buf3,
            idx,
        )
        if not _LOGGED:
            _LOGGED = True
            logger.info(
                "fused KV row active (1-pass register kernel): rows=%d tile=%d block=%d window=%s strided=%s",
                rows,
                tile,
                block_size,
                window is not None,
                not kv_rows.is_contiguous(),
            )
        return True
    except Exception as exc:  # an opt-in experiment must never break the model
        logger.warning("fused KV row fell back: %s", exc)
        return False
