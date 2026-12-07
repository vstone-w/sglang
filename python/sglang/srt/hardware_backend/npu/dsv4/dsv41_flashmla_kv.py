"""Ascend 950 (arch35) DeepInfer operator adapter for DeepSeek-V4.1 MQSMLA Prefill.

All ``deepinfer`` imports for Group 1 (``fused_norm_rope_cast_store_kvcache``)
and Group 2 (fused ``[wgate, wkv, scaled_weights_proj]`` +
``compress_and_update_state_prefill``) are isolated in this single module so the
model, memory pool, and attention backend remain decoupled from ``deepinfer``
internals. Targets MQSMLA Eager Prefill (``544B`` SWA KV, ``320B`` C1/C2 KV,
``68B`` ``FP4_INDEX_KV_FORMAT`` Indexer K).
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    use_dsv41_mqsmla_kv_layout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import (
    Dsv4NpuRoPE,
    rope_cos_sin,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

_OUTPUT_ALIGNMENT_BYTES = 32
# Keyed by (id(freqs_cis), device) -> (freqs_cis_ref, fp32_concat_table).
_COS_SIN_CONCAT_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=1)
def _deepinfer_tilelang_installed() -> bool:
    return (
        importlib.util.find_spec("deepinfer") is not None
        and importlib.util.find_spec("tilelang") is not None
        and importlib.util.find_spec("tile_kernels") is not None
    )


def use_dsv41_tilelang_ops(device: torch.device | str | None = None) -> bool:
    """Return True when DeepInfer's Ascend 950 TileLang ops are importable."""
    if device is not None:
        dev_type = device if isinstance(device, str) else str(device).split(":")[0]
        if dev_type != "npu":
            return False
    return is_npu_arch35() and _deepinfer_tilelang_installed()


def is_dsv41_eager_prefill(forward_batch, device: torch.device | str | None = None) -> bool:
    """Return True on MQSMLA eager (non-capturing) extend/prefill steps on Ascend 950."""
    if (
        forward_batch is None
        or not use_dsv41_mqsmla_kv_layout()
        or not use_dsv41_tilelang_ops(device)
    ):
        return False
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is None or not mode.is_extend_without_speculative():
        return False
    if (
        hasattr(torch, "npu")
        and hasattr(torch.npu, "is_current_stream_capturing")
        and torch.npu.is_current_stream_capturing()
    ):
        return False
    return True


@lru_cache(maxsize=1)
def _fused_transform_ops():
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import (
        FP4_INDEX_KV_FORMAT,
    )
    from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
        CastArgs,
        KVCacheOutArgs,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    )

    return (
        FP4_INDEX_KV_FORMAT,
        CastArgs,
        KVCacheOutArgs,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    )


@lru_cache(maxsize=1)
def _asc_fused_kernel_factory():
    """Import DeepInfer's Ascend TileLang kernel factory after activating lazy JIT."""
    try:
        from deepinfer import PLATFORM

        if not getattr(PLATFORM, "is_npu", False):
            return None
        from deepinfer.model_executor.layers.tilelang_ops import ops as _  # noqa: F401
        from deepinfer.model_executor.layers.tilelang_ops.asc.fused_transform import (
            _fused_norm_rope_cast_store_kvcache_kernel,
        )

        return _fused_norm_rope_cast_store_kvcache_kernel
    except Exception:
        return None


def _rows_bucket(rows: int) -> int:
    if rows <= 64:
        return 0
    if rows < 512:
        return 1
    if rows < 2048:
        return 2
    if rows < 8192:
        return 3
    return 4


@lru_cache(maxsize=64)
def _cached_asc_fused_kernel(
    mode: str,
    num_heads: int,
    head_dim: int,
    do_norm: bool,
    norm_eps: float,
    do_rope: bool,
    rotary_dim: int,
    rope_offset: int,
    positions_dtype: str,
    block_size: int,
    bucket: int,
    input_is_flat: bool,
    input_head_burst: bool,
):
    """Resolve & memoize compiled TileLang ``JITKernel`` to avoid per-call Python binding."""
    factory = _asc_fused_kernel_factory()
    if factory is None:
        return None

    do_cast = mode in ("fp4_index_q", "fp4_index_k_store")
    store_cache = mode == "fp4_index_k_store"
    return_bf16 = mode == "bf16"
    return_quant = mode == "fp4_index_q"

    if not do_cast:
        heads_per_simd, pipeline_stages = (1, 3) if bucket == 0 else (8, 4)
    elif bucket <= 1:
        heads_per_simd, pipeline_stages = (1, 3)
    elif store_cache and do_norm and head_dim == 128:
        heads_per_simd, pipeline_stages = (8, 4) if bucket == 4 else (4, 4)
    elif store_cache:
        heads_per_simd, pipeline_stages = (4, 4) if bucket == 4 else (1, 3)
    else:
        heads_per_simd, pipeline_stages = (
            (32 if bucket == 4 else 4, 4) if head_dim == 128 else (2, 3)
        )

    while num_heads % heads_per_simd != 0 and heads_per_simd % num_heads != 0:
        heads_per_simd //= 2
    post_rows = (
        min(heads_per_simd, 4 if head_dim == 128 else 2)
        if do_norm and not do_cast
        else 1
    )
    rstd_rows = post_rows

    return factory(
        num_heads,
        head_dim,
        do_norm=do_norm,
        norm_eps=float(norm_eps) if do_norm else 0.0,
        do_rope=do_rope,
        rotary_dim=rotary_dim if do_rope else 0,
        rope_offset=rope_offset if do_rope else 0,
        positions_dtype=positions_dtype if do_rope else "int32",
        is_neox=False,
        conjugate=False,
        cast_fmt="e2m1" if do_cast else "",
        num_per_channels=32 if do_cast else 0,
        round_sf=do_cast,
        sf_format="ue8m0" if do_cast else "",
        return_bf16=return_bf16,
        bf16_stage="transform",
        return_quant=return_quant,
        do_cast=do_cast,
        is_fp4=do_cast,
        quantized_elements=head_dim,
        elements_per_sf=32 if do_cast else 0,
        num_scales=(head_dim // 32) if do_cast else 0,
        sf_storage=(head_dim // 32) if do_cast else 0,
        cache_sf_format="ue8m0" if do_cast else "",
        store_cache=store_cache,
        token_interleaved=False,
        block_size=block_size if store_cache else 1,
        small_batch=False,
        heads_per_simd=heads_per_simd,
        pipeline_stages=pipeline_stages,
        post_rows=post_rows,
        rstd_rows=rstd_rows,
        retain_input=True,
        input_is_flat=input_is_flat,
        input_head_burst=input_head_burst,
    )


def _prepare_kernel_x(
    x: torch.Tensor, num_heads: int, head_dim: int
) -> Tuple[torch.Tensor, int, bool, bool]:
    """Match ``asc/fused_transform.py:_launch`` view/flattening rules without allocations."""
    if x.ndim == 2:
        n = int(x.shape[0])
        rows = n * num_heads
        if num_heads == 1:
            input_is_flat = x.stride(0) >= head_dim or rows <= 1
            kernel_x = x if input_is_flat else x.as_strided((n, 1, head_dim), (x.stride(0), x.stride(0), 1))
        else:
            x3 = x.view(n, num_heads, head_dim)
            input_is_flat = True
            kernel_x = x3.view(-1, head_dim)
    else:
        n = int(x.shape[0])
        rows = n * num_heads
        can_flatten = n <= 1 or num_heads == 1 or x.stride(0) == num_heads * x.stride(1)
        flat = x.view(-1, head_dim) if can_flatten else None
        input_is_flat = flat is not None and (flat.stride(0) >= head_dim or rows <= 1)
        kernel_x = flat if input_is_flat else x
    input_head_burst = input_is_flat or kernel_x.stride(1) >= head_dim
    return kernel_x, rows, input_is_flat, input_head_burst


def _contig_pos_1d(positions: torch.Tensor, owner=None) -> torch.Tensor:
    """Return contiguous 1D ``positions`` tensor, memoized on ``owner`` when supplied."""
    if owner is not None:
        memo = getattr(owner, "_dsv41_pos_1d_memo", None)
        pos_id = id(positions)
        if memo is not None:
            hit = memo.get(pos_id)
            if hit is not None and hit[0] is positions:
                return hit[1]
        else:
            memo = {}
            setattr(owner, "_dsv41_pos_1d_memo", memo)
        pos_1d = positions.reshape(-1)
        if not pos_1d.is_contiguous():
            pos_1d = pos_1d.contiguous()
        memo[pos_id] = (positions, pos_1d)
        return pos_1d
    pos_1d = positions.reshape(-1)
    return pos_1d if pos_1d.is_contiguous() else pos_1d.contiguous()


def _run_bf16_transform_single_head(
    x_2d: torch.Tensor,
    *,
    norm_weight: Optional[torch.Tensor],
    norm_eps: float,
    freqs_cis: Optional[torch.Tensor],
    pos_1d: Optional[torch.Tensor],
    rope_dim: int,
    rope_offset: int,
) -> torch.Tensor:
    """Fast single-head BF16 norm/RoPE returning 2D ``[n, head_dim]``."""
    n, head_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    out = torch.empty((n, head_dim), dtype=torch.bfloat16, device=x_2d.device)
    if n == 0:
        return out
    do_norm = norm_weight is not None
    do_rope = pos_1d is not None and freqs_cis is not None
    pos_dtype = (
        ("int32" if pos_1d.dtype == torch.int32 else "int64")
        if do_rope
        else "int32"
    )
    if x_2d.device.type == "npu" and x_2d.stride(-1) == 1 and x_2d.stride(0) % 16 == 0:
        kernel_x, rows, is_flat, head_burst = _prepare_kernel_x(x_2d, 1, head_dim)
        kernel = _cached_asc_fused_kernel(
            "bf16",
            1,
            head_dim,
            do_norm,
            float(norm_eps) if do_norm else 0.0,
            do_rope,
            rope_dim if do_rope else 0,
            rope_offset if do_rope else 0,
            pos_dtype,
            1,
            _rows_bucket(rows),
            is_flat,
            head_burst,
        )
        if kernel is not None:
            cossin = get_cos_sin_concat(freqs_cis) if do_rope else None
            kernel(
                kernel_x,
                norm_weight,
                pos_1d if do_rope else None,
                cossin,
                out,
                None,
                None,
                None,
                None,
            )
            return out

    _, _, _, NormArgs, RopeArgs, fused_norm_rope_cast_store_kvcache = _fused_transform_ops()
    x_in = x_2d if (x_2d.stride(-1) == 1 and x_2d.stride(0) % 16 == 0) else x_2d.contiguous()
    return fused_norm_rope_cast_store_kvcache(
        as_3d_single_head(x_in),
        norm_args=NormArgs(norm_weight, norm_eps) if do_norm else None,
        rope_args=(
            RopeArgs(
                positions=pos_1d,
                cos_sin_cache=get_cos_sin_concat(freqs_cis),
                rotary_dim=rope_dim,
                is_neox=False,
                offset=rope_offset,
            )
            if do_rope
            else None
        ),
        out_args=out.unsqueeze(1),
    )[:, 0]


@lru_cache(maxsize=16)
def _cached_compress_prefill_kernel(dim: int, ratio: int):
    """Resolve & memoize compiled ``compress_and_update_state_prefill`` TileLang kernel."""
    try:
        from deepinfer import PLATFORM

        if not getattr(PLATFORM, "is_npu", False):
            return None
        from deepinfer.model_executor.layers.tilelang_ops import ops

        return ops.compress_and_update_state_prefill_tl(
            DIM=dim,
            COMPRESS_RATIO=ratio,
            HAS_INDEX=False,
            CP_LOCAL=False,
            STAGE="both",
        )
    except Exception:
        return None


@lru_cache(maxsize=1)
def _compress_prefill_op():
    from deepinfer.model_executor.layers.tilelang_ops.compress import (
        compress_and_update_state_prefill,
    )

    return compress_and_update_state_prefill


def align_mqa_weights(weights: torch.Tensor) -> torch.Tensor:
    """Ensure 16-byte row alignment required by ``deep_gemm.fp8_fp4_*_mqa_logits``.

    Local copy of DeepInfer's ``_align_mqa_weights``. Importing it from
    ``deepinfer.model_executor.models.v4_modules.index_attn`` drags in
    ``input_metadata`` -> ``copy_streams`` -> the compiled ``deepinfer._C`` and
    ``deep_ep``, none of which the fused V4.1 KV path uses.
    """
    if weights.dtype != torch.bfloat16:
        weights = weights.to(torch.bfloat16)
    if weights.stride(-1) != 1:
        weights = weights.contiguous()
    if weights.device.type != "npu":
        return weights
    assert weights.ndim == 2, f"{weights.shape=}"
    itemsize = weights.element_size()
    assert 16 % itemsize == 0, f"{weights.dtype=}"
    elements_per_alignment = 16 // itemsize
    if weights.stride(0) % elements_per_alignment == 0:
        return weights
    row_stride = (
        weights.size(1) + elements_per_alignment - 1
    ) // elements_per_alignment * elements_per_alignment
    storage = torch.zeros(
        (weights.size(0), row_stride), dtype=weights.dtype, device=weights.device
    )
    aligned = storage[:, : weights.size(1)]
    return aligned.copy_(weights)


def get_cos_sin_concat(freqs_cis: torch.Tensor) -> torch.Tensor:
    """Return cached ``[max_pos, rope_dim]`` FP32 ``cat(real, imag)`` RoPE table."""
    key = (id(freqs_cis), freqs_cis.device)
    cached = _COS_SIN_CONCAT_CACHE.get(key)
    if cached is not None and cached[0] is freqs_cis:
        return cached[1]
    table = (
        torch.cat((freqs_cis.real.contiguous(), freqs_cis.imag.contiguous()), dim=-1)
        .to(dtype=torch.float32)
        .contiguous()
    )
    _COS_SIN_CONCAT_CACHE[key] = (freqs_cis, table)
    return table


def as_3d_single_head(x: torch.Tensor) -> torch.Tensor:
    """View a 2D/3D single-head ``[n, d]`` slice as 3D ``[n, 1, d]`` with ``stride(1) == stride(0)``."""
    if x.ndim == 2:
        return x.as_strided((x.shape[0], 1, x.shape[1]), (x.stride(0), x.stride(0), 1))
    if x.ndim == 3 and x.shape[1] == 1 and x.stride(1) != x.stride(0):
        return x.as_strided((x.shape[0], 1, x.shape[2]), (x.stride(0), x.stride(0), 1))
    return x


def as_4d_uint8_kv_cache(cache: torch.Tensor) -> torch.Tensor:
    """View a 2D/3D/4D paged or workspace KV buffer as ``(blocks, block_size, 1, bytes)`` uint8."""
    raw = cache.view(torch.uint8)
    if raw.ndim == 2:
        return raw.view(1, raw.shape[0], 1, raw.shape[1])
    if raw.ndim == 3:
        if raw.shape[1] == 1 and raw.is_contiguous():
            return raw.view(1, raw.shape[0], 1, raw.shape[2])
        return raw.view(raw.shape[0], raw.shape[1], 1, raw.shape[2])
    if raw.ndim == 4:
        if raw.shape[1] == 1 and raw.shape[2] == 1 and raw.is_contiguous():
            return raw.view(1, raw.shape[0], 1, raw.shape[3])
        return raw
    raise ValueError(f"Unsupported KV cache tensor shape: {tuple(cache.shape)}")


def store_flashmla_kv(values: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor) -> None:
    """Quantize bf16 rows [n, 512] into 288B (FP4+E4M3) or 528B (FP8+UE8M0) pool rows."""
    from .flashmla_kv_ops.store_kv_cache import store_kv_cache

    store_kv_cache(values, as_4d_uint8_kv_cache(cache), slots.to(torch.int32).contiguous())


def bf16_gemm_nt_aligned(
    x_2d: torch.Tensor, weight: torch.Tensor, *, fp32_out: bool
) -> torch.Tensor:
    """Run ``deep_gemm.bf16_gemm_nt`` with DeepInfer's 32-byte row stride alignment."""
    m = int(x_2d.shape[0])
    n = int(weight.shape[0])
    out_dtype = torch.float32 if fp32_out else torch.bfloat16
    align_elems = _OUTPUT_ALIGNMENT_BYTES // out_dtype.itemsize
    phys_n = (n + align_elems - 1) // align_elems * align_elems
    storage = torch.empty((m, phys_n), dtype=out_dtype, device=x_2d.device)
    out = storage[:, :n]
    if m == 0:
        return out
    if x_2d.device.type == "npu":
        import deep_gemm

        x_in = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        deep_gemm.bf16_gemm_nt(x_in, weight, out, None)
        return out
    out.copy_(F.linear(x_2d, weight).to(out_dtype))
    return out


def ensure_layer_fused_compress_proj(layer) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Build fused ``[wgate, wkv, scaled_weights_proj]`` BF16 weight once with zero HBM duplication."""
    if getattr(layer, "_dsv41_npu_compress_proj_ready", False):
        return (
            getattr(layer, "_dsv41_npu_fused_compress_w", None),
            getattr(layer, "_dsv41_npu_scaled_index_w", None),
        )
    layer._dsv41_npu_fused_compress_w = None
    layer._dsv41_npu_scaled_index_w = None
    if not getattr(layer, "is_dsv41", False) or not is_npu_arch35():
        layer._dsv41_npu_compress_proj_ready = True
        return None, None

    scaled_idx_w = None
    if getattr(layer, "indexer", None) is not None:
        scaled_idx_w = (
            layer.indexer.weights_proj.weight.detach().to(torch.float32)
            * float(layer.indexer.head_weight_scale)
        ).to(torch.bfloat16).contiguous()

    compressor = getattr(layer, "compressor", None)
    if compressor is not None:
        use_fused_gate = bool(getattr(compressor, "use_fused_gate", False))
        if use_fused_gate:
            full_w = compressor.wkv_gate.weight.detach()
            half = full_w.shape[0] // 2
            wkv_w = full_w[:half]
            wgate_w = full_w[half:]
        else:
            wkv_w = compressor.wkv.weight.detach()
            wgate_w = (
                compressor.wgate.weight.detach() if layer.compress_ratio > 1 else None
            )
        parts = [wkv_w] if wgate_w is None else [wgate_w, wkv_w]
        base_rows = sum(int(p.shape[0]) for p in parts)
        if scaled_idx_w is not None:
            parts.append(scaled_idx_w)
        fused_w = torch.cat(parts, dim=0).to(torch.bfloat16).contiguous()
        if not use_fused_gate:
            if wgate_w is None:
                compressor.wkv.weight.data = fused_w[: wkv_w.shape[0]]
            else:
                g_rows = int(wgate_w.shape[0])
                k_rows = int(wkv_w.shape[0])
                compressor.wgate.weight.data = fused_w[:g_rows]
                compressor.wkv.weight.data = fused_w[g_rows : g_rows + k_rows]
        if scaled_idx_w is not None:
            scaled_idx_w = fused_w[base_rows:]
        layer._dsv41_npu_fused_compress_w = fused_w

    layer._dsv41_npu_scaled_index_w = scaled_idx_w
    layer._dsv41_npu_compress_proj_ready = True
    return layer._dsv41_npu_fused_compress_w, layer._dsv41_npu_scaled_index_w


def prefill_fused_q_swa_kv(
    *,
    q: torch.Tensor,
    kv: torch.Tensor,
    q_norm_weight: Optional[torch.Tensor],
    q_eps: float,
    kv_norm_weight: torch.Tensor,
    kv_eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    nope_dim: int,
    rope_dim: int,
    q_out: Optional[torch.Tensor],
    attn_backend,
    layer_id: int,
    forward_batch,
    rotary_emb=None,
) -> torch.Tensor:
    """Apply in-place RoPE on 64-head Q (when ``q_norm_weight`` is None) and fuse SWA KV ``norm + RoPE``."""
    pos_1d = _contig_pos_1d(positions, forward_batch)
    head_dim = nope_dim + rope_dim

    if q_norm_weight is None and q.device.type == "npu":
        # V4.1 has no per-head Q norm: rotating the 64-dim tail in-place moves
        # 8x less HBM than an out-of-place 512-dim full-tensor copy (87us vs 202us).
        cos4, sin4 = rope_cos_sin(
            freqs_cis,
            rotary_emb,
            forward_batch,
            pos_1d if pos_1d is positions else positions,
            q.dtype,
            inverse=False,
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            q,
            None,
            cos4,
            sin4,
            qk_nope_dim=nope_dim,
        )
        if q_out is not None and q_out.data_ptr() != q.data_ptr():
            q_out.copy_(q)
    else:
        _, _, _, NormArgs, RopeArgs, fused_norm_rope_cast_store_kvcache = (
            _fused_transform_ops()
        )
        direct_q_out = (
            q_out
            if q_out is not None
            and q_out.shape == q.shape
            and q_out.dtype == q.dtype
            and q_out.is_contiguous()
            else None
        )
        q = fused_norm_rope_cast_store_kvcache(
            q,
            norm_args=(
                NormArgs(q_norm_weight, q_eps) if q_norm_weight is not None else None
            ),
            rope_args=RopeArgs(
                positions=pos_1d,
                cos_sin_cache=get_cos_sin_concat(freqs_cis),
                rotary_dim=rope_dim,
                is_neox=False,
                offset=nope_dim,
            ),
            out_args=direct_q_out,
        )
        if q_out is not None and direct_q_out is None:
            q_out.copy_(q)

    kv_2d = kv.reshape(-1, head_dim) if kv.ndim > 2 else kv
    kv_roped = _run_bf16_transform_single_head(
        kv_2d,
        norm_weight=kv_norm_weight,
        norm_eps=kv_eps,
        freqs_cis=freqs_cis,
        pos_1d=pos_1d,
        rope_dim=rope_dim,
        rope_offset=nope_dim,
    )
    attn_backend.store_cache(
        layer_id=layer_id,
        swa_k=kv_roped,
        forward_batch=forward_batch,
    )
    return q


def _as_host_ints(val, n: int) -> Optional[list[int]]:
    """Extract ``n`` host ints from a Python sequence or CPU tensor without device sync."""
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        if len(val) >= n:
            return [int(v) for v in val[:n]]
        return None
    if isinstance(val, torch.Tensor) and val.device.type == "cpu":
        if val.numel() >= n:
            return [int(v) for v in val[:n].tolist()]
        return None
    return None


def _host_prefill_seq_pairs(
    forward_batch, bs_seq: int
) -> Tuple[Optional[list[int]], Optional[list[int]]]:
    """Return ``(prefix_lens, extend_lens)`` on CPU for ``bs_seq`` rows when available."""
    if forward_batch is None:
        return None, None
    bs = int(getattr(forward_batch, "batch_size", bs_seq) or bs_seq)
    eff = min(bs, bs_seq)
    prefix = _as_host_ints(getattr(forward_batch, "extend_prefix_lens_cpu", None), eff)
    extend = _as_host_ints(getattr(forward_batch, "extend_seq_lens_cpu", None), eff)
    if extend is None:
        return None, None
    if prefix is None:
        seq_total = _as_host_ints(getattr(forward_batch, "seq_lens_cpu", None), eff)
        if seq_total is not None:
            prefix = [int(t) - int(q) for t, q in zip(seq_total, extend)]
    if prefix is None:
        return None, None
    if eff < bs_seq:
        pad_n = bs_seq - eff
        prefix = prefix + [0] * pad_n
        extend = extend + [0] * pad_n
    return prefix, extend


def _c2_prefill_compress_meta(
    fm,
    pad: int,
    bs_seq: int,
    device: torch.device,
    host_prefix: Optional[list[int]],
    host_extend: Optional[list[int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memoize ``(cu_q, cu_k, cu_compressed_q, compressed_batch_mapping)`` per step."""
    cached = getattr(fm, "_dsv41_c2_prefill_meta", None)
    if cached is not None and cached[0] == (pad, bs_seq):
        return cached[1]

    if host_prefix is not None and host_extend is not None:
        cu_q_list = [0] * (bs_seq + 1)
        cu_k_list = [0] * (bs_seq + 1)
        cu_c_list = [0] * (bs_seq + 1)
        acc_q = 0
        acc_k = 0
        acc_c = 0
        for i in range(bs_seq):
            sp = host_prefix[i]
            sq = host_extend[i]
            ep = sp + sq
            nb = max(0, (ep // 2) - (sp // 2))
            acc_q += sq
            acc_k += ep
            acc_c += nb
            cu_q_list[i + 1] = acc_q
            cu_k_list[i + 1] = acc_k
            cu_c_list[i + 1] = acc_c
        packed_cu = torch.tensor(
            [cu_q_list, cu_k_list, cu_c_list], dtype=torch.int32
        ).to(device=device, non_blocking=True)
        cu_q = packed_cu[0]
        cu_k = packed_cu[1]
        cu_comp = packed_cu[2]
        if bs_seq <= 1 or pad == 0:
            batch_map = torch.zeros(pad, dtype=torch.int32, device=device)
        else:
            bmap_list = [0] * pad
            for i in range(bs_seq):
                c0 = min(cu_c_list[i], pad)
                c1 = min(cu_c_list[i + 1] if i + 1 < bs_seq else pad, pad)
                if i > 0 and c0 < c1:
                    bmap_list[c0:c1] = [i] * (c1 - c0)
            batch_map = torch.tensor(bmap_list, dtype=torch.int32).to(
                device=device, non_blocking=True
            )
        meta = (cu_q, cu_k, cu_comp, batch_map)
        setattr(fm, "_dsv41_c2_prefill_meta", ((pad, bs_seq), meta))
        return meta

    seq_q = fm.seqused[:bs_seq].to(torch.int32)
    start_p = fm.start_pos[:bs_seq].to(torch.int32)
    end_p = start_p + seq_q

    cu_q = F.pad(torch.cumsum(seq_q, dim=0, dtype=torch.int32), (1, 0))
    cu_k = F.pad(torch.cumsum(end_p, dim=0, dtype=torch.int32), (1, 0))
    new_blocks = (end_p // 2 - start_p // 2).clamp_min(0).to(torch.int32)
    cu_comp = F.pad(torch.cumsum(new_blocks, dim=0, dtype=torch.int32), (1, 0))

    if bs_seq <= 1 or pad == 0:
        batch_map = torch.zeros(pad, dtype=torch.int32, device=device)
    else:
        marks = torch.zeros(pad + 1, dtype=torch.int32, device=device)
        marks.scatter_add_(
            0,
            cu_comp[1:-1].to(torch.int64).clamp(0, pad),
            torch.ones(bs_seq - 1, dtype=torch.int32, device=device),
        )
        batch_map = marks.cumsum_(0)[:pad].contiguous()

    meta = (cu_q, cu_k, cu_comp, batch_map)
    setattr(fm, "_dsv41_c2_prefill_meta", ((pad, bs_seq), meta))
    return meta


def _pre_flip_odd_state_slots(
    state_4d: torch.Tensor,
    state_block_idx: torch.Tensor,
    fm,
    bs_seq: int,
    host_prefix_lens: Optional[list[int]],
    host_seq_q: Optional[list[int]],
) -> Optional[torch.Tensor]:
    """Convert ``(0=kv, 1=score) -> (0=score, 1=latent)`` on odd prefix slots read by prefill."""
    if host_prefix_lens is not None:
        if host_seq_q is not None:
            has_odd = any(
                int(sq) > 0 and (int(sp) & 1) == 1
                for sp, sq in zip(host_prefix_lens, host_seq_q)
            )
        else:
            has_odd = any((int(v) & 1) == 1 for v in host_prefix_lens)
        if not has_odd:
            return None

    ring_size = int(state_4d.shape[1])
    start_p = fm.start_pos[:bs_seq].to(torch.int32)
    seq_q = fm.seqused[:bs_seq].to(torch.int32)
    b_idx = state_block_idx.to(torch.int64)
    s_arange = torch.arange(ring_size, dtype=torch.int32, device=state_4d.device)
    target_slot = (start_p - 1).clamp_min(0) % ring_size
    odd_req = ((start_p & 1) == 1) & (seq_q > 0)
    pre_mask = odd_req[:, None] & (s_arange[None, :] == target_slot[:, None])
    cur = state_4d[b_idx]
    state_4d.index_copy_(0, b_idx, torch.where(pre_mask[:, :, None, None], cur.flip(2), cur))
    return pre_mask


def _post_flip_written_state_slots(
    state_4d: torch.Tensor,
    state_block_idx: torch.Tensor,
    fm,
    bs_seq: int,
    pre_mask: Optional[torch.Tensor],
    host_prefix_lens: Optional[list[int]],
    host_seq_q: Optional[list[int]],
) -> None:
    """Restore ``(0=score, 1=latent) -> (0=kv, 1=score)`` on pending odd pair slots.

    Ratio-2 compression is non-overlapping (pair state only): when a request ends
    at an even total sequence length ``(start_p + seq_q) % 2 == 0``, its final
    pair is already emitted into ``c2_kv_pool`` and neither subsequent prefill
    chunks nor decode ``CompressorV2`` ever read ``state_cache``.
    """
    if pre_mask is None and host_prefix_lens is not None and host_seq_q is not None:
        has_dangling_odd = any(
            int(sq) > 0 and ((int(sp) + int(sq)) & 1) == 1
            for sp, sq in zip(host_prefix_lens, host_seq_q)
        )
        if not has_dangling_odd:
            return

    ring_size = int(state_4d.shape[1])
    b_idx = state_block_idx.to(torch.int64)
    if host_seq_q is not None and all(int(v) >= ring_size for v in host_seq_q):
        state_4d.index_copy_(0, b_idx, state_4d.index_select(0, b_idx).flip(2))
        return
    start_p = fm.start_pos[:bs_seq].to(torch.int32)
    seq_q = fm.seqused[:bs_seq].to(torch.int32)
    end_p = start_p + seq_q
    s_arange = torch.arange(ring_size, dtype=torch.int32, device=state_4d.device)
    num_written = seq_q.clamp(min=0, max=ring_size)
    dist = torch.remainder(end_p[:, None] - 1 - s_arange[None, :], ring_size)
    post_mask = dist < num_written[:, None]
    if pre_mask is not None:
        post_mask = post_mask | pre_mask
    cur = state_4d.index_select(0, b_idx)
    state_4d.index_copy_(0, b_idx, torch.where(post_mask[:, :, None, None], cur.flip(2), cur))


def prefill_compress_and_project(
    *,
    layer,
    x: torch.Tensor,
    fm,
    pool,
    forward_batch,
    compute_index_weights: bool,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run fused ``[wgate, wkv, (scaled_weights_proj)]`` GEMM + ``compress_and_update_state_prefill``."""
    fused_w, _ = ensure_layer_fused_compress_proj(layer)
    if fused_w is None:
        return None, None

    ratio = int(layer.compress_ratio)
    head_dim = int(layer.compressor.norm.weight.shape[0])
    x_2d = x.view(-1, x.shape[-1])
    base_cols = head_dim if ratio == 1 else 2 * head_dim
    use_idx_cols = compute_index_weights and fused_w.shape[0] > base_cols
    proj_w = fused_w if use_idx_cols else fused_w[:base_cols]
    proj_out = bf16_gemm_nt_aligned(x_2d, proj_w, fp32_out=(ratio == 2))

    index_weights = None
    if ratio == 1:
        kv = proj_out[:, :head_dim]
        if use_idx_cols:
            index_weights = align_mqa_weights(proj_out[:, head_dim:])
        return kv, index_weights

    score = proj_out[:, :head_dim]
    latent_in = proj_out[:, head_dim : 2 * head_dim]
    if use_idx_cols:
        index_weights = align_mqa_weights(proj_out[:, 2 * head_dim :].to(torch.bfloat16))

    pad = int(getattr(fm, "c2_loc").numel())
    if pad == 0 or x_2d.shape[0] == 0:
        return torch.empty((pad, head_dim), dtype=torch.bfloat16, device=x.device), index_weights

    state_pool = pool._get_state_pool(layer.layer_id, False)
    state_3d = state_pool.state_cache_3d
    state_4d = state_3d.view(state_3d.shape[0], state_3d.shape[1], 2, head_dim)

    bs_seq = int(fm.seqused.numel())
    state_block_idx = getattr(fm, "_dsv41_c2_state_block_i32", None)
    if state_block_idx is None or state_block_idx.numel() != bs_seq:
        raw_blk = fm.dsv4_cycle_state_block_table[:bs_seq]
        state_block_idx = (
            raw_blk
            if raw_blk.dtype == torch.int32 and raw_blk.is_contiguous()
            else raw_blk.to(torch.int32).contiguous()
        )
        setattr(fm, "_dsv41_c2_state_block_i32", state_block_idx)

    in_tail = getattr(fm, "late_layer_tail", None) is not None
    pre_pairs = None if in_tail else getattr(fm, "_dsv41_host_seq_pairs", None)
    if (
        pre_pairs is not None
        and len(pre_pairs[0]) == bs_seq
        and len(pre_pairs[1]) == bs_seq
    ):
        host_prefix, host_extend = pre_pairs
    else:
        host_prefix, host_extend = (
            (None, None) if in_tail else _host_prefill_seq_pairs(forward_batch, bs_seq)
        )
    cu_q, cu_k, cu_comp, batch_map = _c2_prefill_compress_meta(
        fm, pad, bs_seq, x.device, host_prefix, host_extend
    )

    pre_mask = _pre_flip_odd_state_slots(
        state_4d,
        state_block_idx,
        fm,
        bs_seq,
        host_prefix,
        host_extend,
    )
    direct_kernel = (
        _cached_compress_prefill_kernel(head_dim, ratio)
        if x.device.type == "npu"
        else None
    )
    if direct_kernel is not None:
        kv = torch.empty((pad, head_dim), dtype=torch.bfloat16, device=x.device)
        direct_kernel(
            score,
            latent_in,
            state_4d,
            state_block_idx,
            batch_map,
            cu_q,
            cu_k,
            cu_comp,
            None,
            kv,
        )
    else:
        compress_and_update_state_prefill = _compress_prefill_op()
        kv = compress_and_update_state_prefill(
            score,
            latent_in,
            state_4d,
            state_block_idx,
            batch_map,
            cu_q,
            cu_k,
            cu_comp,
            ratio,
        )
    _post_flip_written_state_slots(
        state_4d,
        state_block_idx,
        fm,
        bs_seq,
        pre_mask,
        host_prefix,
        host_extend,
    )
    return kv, index_weights


def prefill_compute_index_weights(layer, x: torch.Tensor) -> Optional[torch.Tensor]:
    """Compute ``indexer.head_weights(x)`` in BF16 via ``deep_gemm.bf16_gemm_nt``."""
    _, scaled_idx_w = ensure_layer_fused_compress_proj(layer)
    if scaled_idx_w is None:
        return None
    x_2d = x.view(-1, x.shape[-1])
    return align_mqa_weights(bf16_gemm_nt_aligned(x_2d, scaled_idx_w, fp32_out=False))


def prefill_fused_compress_epilogue(
    *,
    pool,
    layer_id: int,
    slot: torch.Tensor,
    kv: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    need_latent: bool,
) -> Optional[torch.Tensor]:
    """Fuse MQSMLA compressed KV ``RMSNorm + RoPE`` + 320B store and return ``latent``."""
    out_dim = int(kv.shape[-1])
    kv_2d = kv.reshape(-1, out_dim) if kv.ndim != 2 else kv
    pos_1d = _contig_pos_1d(positions)
    nope_dim = out_dim - rope_dim

    if not need_latent:
        kv_roped = _run_bf16_transform_single_head(
            kv_2d,
            norm_weight=norm_weight,
            norm_eps=eps,
            freqs_cis=freqs_cis,
            pos_1d=pos_1d,
            rope_dim=rope_dim,
            rope_offset=nope_dim,
        )
        pool.set_compress_buffer(layer_id, slot, kv_roped, None, False)
        return None

    latent = _run_bf16_transform_single_head(
        kv_2d,
        norm_weight=norm_weight,
        norm_eps=eps,
        freqs_cis=None,
        pos_1d=None,
        rope_dim=0,
        rope_offset=0,
    )
    kv_roped = _run_bf16_transform_single_head(
        latent,
        norm_weight=None,
        norm_eps=0.0,
        freqs_cis=freqs_cis,
        pos_1d=pos_1d,
        rope_dim=rope_dim,
        rope_offset=nope_dim,
    )
    pool.set_compress_buffer(layer_id, slot, kv_roped, None, False)
    return latent


def prefill_fused_index_k_store(
    *,
    pool,
    layer,
    latent: torch.Tensor,
    cache_index: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Project ``latent`` with ``wk`` and fuse ``k_norm + RoPE + FP4 cast + 68B store``."""
    indexer = layer.indexer
    index_k = bf16_gemm_nt_aligned(
        latent.reshape(-1, latent.shape[-1]), indexer.wk.weight, fp32_out=False
    )
    n = int(index_k.shape[0])
    if n == 0:
        return
    pos_1d = _contig_pos_1d(positions)
    slot_i32 = (
        cache_index
        if cache_index.dtype == torch.int32 and cache_index.is_contiguous()
        else cache_index.to(torch.int32).contiguous()
    )
    kv_cache = pool.get_index_k_combined(layer.layer_id)
    head_dim = int(indexer.index_head_dim)
    rope_dim = int(indexer.rope_head_dim)
    rope_offset = head_dim - rope_dim
    pos_dtype = "int32" if pos_1d.dtype == torch.int32 else "int64"

    if index_k.device.type == "npu" and index_k.stride(-1) == 1 and index_k.stride(0) % 16 == 0:
        kernel_x, rows, is_flat, head_burst = _prepare_kernel_x(index_k, 1, head_dim)
        block_size = int(kv_cache.shape[1])
        kernel = _cached_asc_fused_kernel(
            "fp4_index_k_store",
            1,
            head_dim,
            True,
            float(indexer.k_norm.eps),
            True,
            rope_dim,
            rope_offset,
            pos_dtype,
            block_size,
            _rows_bucket(rows),
            is_flat,
            head_burst,
        )
        if kernel is not None:
            kernel(
                kernel_x,
                indexer.k_norm.weight,
                pos_1d,
                get_cos_sin_concat(layer.freqs_cis),
                None,
                None,
                None,
                kv_cache[:, :, 0, :],
                slot_i32,
            )
            return

    (
        FP4_INDEX_KV_FORMAT,
        CastArgs,
        KVCacheOutArgs,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    ) = _fused_transform_ops()
    fused_norm_rope_cast_store_kvcache(
        as_3d_single_head(index_k),
        norm_args=NormArgs(indexer.k_norm.weight, indexer.k_norm.eps),
        rope_args=RopeArgs(
            positions=pos_1d,
            cos_sin_cache=get_cos_sin_concat(layer.freqs_cis),
            rotary_dim=rope_dim,
            is_neox=False,
            offset=rope_offset,
        ),
        cast_args=CastArgs.from_cache_format(FP4_INDEX_KV_FORMAT),
        out_args=KVCacheOutArgs(
            kv_cache=kv_cache,
            slot_mapping=slot_i32,
            layout=FP4_INDEX_KV_FORMAT,
        ),
    )


def prefill_fused_index_q(
    *,
    indexer,
    freqs_cis: torch.Tensor,
    q_lora: Optional[torch.Tensor],
    index_q_b: Optional[torch.Tensor],
    positions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse index Q ``RoPE + FP4+UE8M0 quant`` directly on strided/dense ``index_q_b``."""
    n_heads = int(indexer.n_heads)
    head_dim = int(indexer.index_head_dim)
    rope_dim = int(indexer.rope_head_dim)
    rope_offset = head_dim - rope_dim
    packed_dim = head_dim // 2

    if index_q_b is not None:
        t = int(index_q_b.shape[0])
        if (
            index_q_b.ndim == 2
            and index_q_b.stride(1) == 1
            and index_q_b.stride(0) % 16 == 0
        ):
            if index_q_b.stride(0) == n_heads * head_dim:
                q = index_q_b.view(t, n_heads, head_dim)
            else:
                q = index_q_b.as_strided(
                    (t, n_heads, head_dim),
                    (index_q_b.stride(0), head_dim, 1),
                )
        else:
            q = index_q_b.contiguous().view(t, n_heads, head_dim)
    else:
        assert q_lora is not None
        t = int(q_lora.shape[0])
        q, _ = indexer.wq_b(q_lora)
        q = q.view(t, n_heads, head_dim)

    pos_1d = _contig_pos_1d(positions)
    pos_dtype = "int32" if pos_1d.dtype == torch.int32 else "int64"

    if t > 0 and q.device.type == "npu":
        kernel_x, rows, is_flat, head_burst = _prepare_kernel_x(q, n_heads, head_dim)
        kernel = _cached_asc_fused_kernel(
            "fp4_index_q",
            n_heads,
            head_dim,
            False,
            0.0,
            True,
            rope_dim,
            rope_offset,
            pos_dtype,
            1,
            _rows_bucket(rows),
            is_flat,
            head_burst,
        )
        if kernel is not None:
            out_quant = torch.empty(
                (rows, packed_dim), dtype=torch.int8, device=q.device
            )
            out_sf = torch.empty((rows, 4), dtype=torch.uint8, device=q.device)
            kernel(
                kernel_x,
                None,
                pos_1d,
                get_cos_sin_concat(freqs_cis),
                None,
                out_quant,
                out_sf,
                None,
                None,
            )
            return (
                out_quant.view(torch.uint8).view(t, n_heads, packed_dim),
                out_sf.view(t, n_heads, 2, 2),
            )

    (
        FP4_INDEX_KV_FORMAT,
        CastArgs,
        _,
        _,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    ) = _fused_transform_ops()
    q_fp4, q_sf = fused_norm_rope_cast_store_kvcache(
        q,
        rope_args=RopeArgs(
            positions=pos_1d,
            cos_sin_cache=get_cos_sin_concat(freqs_cis),
            rotary_dim=rope_dim,
            is_neox=False,
            offset=rope_offset,
        ),
        cast_args=CastArgs.from_cache_format(FP4_INDEX_KV_FORMAT),
    )
    q_packed = q_fp4.view(torch.uint8).view(t, n_heads, packed_dim)
    descale_q = q_sf.view(torch.uint8).view(t, n_heads, 2, 2)
    return q_packed, descale_q
