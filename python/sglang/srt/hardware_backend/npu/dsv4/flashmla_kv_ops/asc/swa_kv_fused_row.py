"""Single-pass register-resident Ascend kernel for 544B MQSMLA SWA KV rows.

Fuses the four per-layer SWA KV preparation steps on DeepSeek-V4.1 MQSMLA:
1. FP32 4-chain RMSNorm over ``head_dim=512`` with BF16 output rounding;
2. Interleaved forward RoPE on the trailing ``rotary_dim=64`` slice (``[448:512]``)
   using static ``[max_pos, 64]`` BF16-rounded FP32 coefficients;
3. Per-32-element MXFP8 (``float8_e4m3fn``) quantization with exact CANN-matching
   ``native_mx_ceil`` UE8M0 exponents packed as 16 ``bfloat16`` words (``e << 7``);
4. Paged scatter into ``[num_blocks, block_size, 544]`` ``uint8`` SWA KV cache with
   dead-tile early-out and 2-run page-crossing ``MTE3`` burst transfers.

Compared to routing through the general multi-pass ``fused_transform`` kernel:
* Keeps all 8 FP32 registers of each 512-dim row register-resident inside one
  ``SimdVF`` pass (1x ``x_ub`` read instead of 3x; zero ``amax_ub`` / ``inverse_ub`` /
  ``scale_ub`` UB buffers; zero ``mem_bar("VST_VLD")``);
* Coalesces contiguous ``positions`` runs into a single ``cossin`` ``MTE2`` burst;
* Splits page-straddling contiguous ``slot_mapping`` runs into two page-local
  ``MTE3`` bursts instead of falling back to per-row 544B transfers;
* Adapts ``tokens_per_tile`` to saturate all 64 AIVector cores on small batches /
  128-row late-layer tails while using 3-stage 16-row bursts on 2K..32K chunks.
"""

from typing import Any

import tilelang
from tile_kernels import get_max_ub_per_vector_core, get_num_vec_cores
from tile_kernels.quant.rstd import make_rstd_impl
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from .kv_quant import make_kv_quant_impl


@tilelang.jit
def swa_kv_norm_rope_store_tl(
    norm_eps: float,
    block_size: int,
    positions_dtype: str = "int64",
    tokens_per_tile: int = 16,
) -> Any:
    """Compile a 1-pass ``[T, 512]`` BF16 -> ``[pages, block_size, 544]`` writer."""
    head_dim = 512
    rotary_dim = 64
    group_size = 32
    vl_b16 = 128
    num_chunks = head_dim // vl_b16  # 4
    rope_chunk = num_chunks - 1      # 3 ([384:512], trailing 64 is [448:512])
    payload_bytes = 544              # 512B FP8 + 16 * 2B BF16 scale = 544B (17 * 32B)
    sf_offset = 512
    sf_bytes = 32
    sf_chunk_shift = (vl_b16 // group_size).bit_length() - 1  # 2

    assert norm_eps > 0.0
    assert block_size > 0
    assert positions_dtype in ("int32", "int64")
    assert tokens_per_tile in (1, 2, 4, 8, 16, 32)

    rstd_impl = make_rstd_impl(head_dim, norm_eps)
    _, compute_scales, quantize_value = make_kv_quant_impl(
        is_fp4=False,
        group_size=group_size,
        sf_format="ue8m0",
        use_reciprocal_lut=False,
        round_sf=True,
        group32_layout="sparse",
        native_mx_ceil=True,
    )

    num_vec_cores = get_num_vec_cores()
    # Per-stage UB footprint:
    #   x_ub      : tokens_per_tile * 512 * 2B = 1024B / row
    #   cossin_ub : tokens_per_tile *  64 * 4B =  256B / row
    #   q_ub      : tokens_per_tile * 544 * 1B =  544B / row
    versioned_bytes = tokens_per_tile * (head_dim * 2 + rotary_dim * 4 + payload_bytes)
    fixed_bytes = head_dim * 2  # weight_ub: 1024B
    ub_limit = get_max_ub_per_vector_core(use_simt=False)
    max_ub_stages = (ub_limit - fixed_bytes) // versioned_bytes
    num_stages = min(3, max_ub_stages)
    assert num_stages >= 1, "swa_kv_norm_rope_store_tl exceeds vector UB budget"

    batch = T.dynamic("batch")
    x_stride_row = T.dynamic("x_stride_row", dtype="int64")
    seqlen_ro = T.dynamic("seqlen_ro")
    cos_sin_stride = T.dynamic("cos_sin_stride")
    num_blocks = T.dynamic("num_blocks")
    cache_block_stride = T.dynamic("cache_block_stride", dtype="int64")
    cache_token_stride = T.dynamic("cache_token_stride", dtype="int64")

    @T.macro
    def square_sum_lane0(
        r0: Any, r1: Any, r2: Any, r3: Any, r4: Any, r5: Any, r6: Any, r7: Any
    ) -> Any:
        acc0 = S.alloc_var(T.float32)
        acc1 = S.alloc_var(T.float32)
        acc2 = S.alloc_var(T.float32)
        acc3 = S.alloc_var(T.float32)
        acc0 = S.vmul(r0, r0)
        acc1 = S.vmul(r1, r1)
        acc2 = S.vmul(r2, r2)
        acc3 = S.vmul(r3, r3)
        S.vmula(acc0, r4, r4)
        S.vmula(acc1, r5, r5)
        S.vmula(acc2, r6, r6)
        S.vmula(acc3, r7, r7)
        sum01 = S.vadd(acc0, acc1)
        sum23 = S.vadd(acc2, acc3)
        return S.vcadd(S.vadd(sum01, sum23))

    @T.prim_func
    def _swa_kv_norm_rope_store(
        x: T.StridedTensor((batch, head_dim), (x_stride_row, 1), T.bfloat16),
        weight: T.Tensor((head_dim,), T.bfloat16),
        positions: T.Tensor((batch,), positions_dtype),
        cossin: T.StridedTensor(
            (seqlen_ro, rotary_dim), (cos_sin_stride, 1), T.float32
        ),
        kv_cache: T.StridedTensor(
            (num_blocks, block_size, payload_bytes),
            (cache_block_stride, cache_token_stride, 1),
            T.uint8,
        ),
        slot_mapping: T.Tensor((batch,), T.int32),
    ) -> None:
        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((tokens_per_tile, head_dim), T.bfloat16)
            weight_ub = T.alloc_shared((head_dim,), T.bfloat16)
            cossin_ub = T.alloc_shared((tokens_per_tile, rotary_dim), T.float32)
            q_ub = T.alloc_shared(
                (tokens_per_tile, payload_bytes), T.float8_e4m3fn
            )
            packed_ub = T.view(
                q_ub, (tokens_per_tile, payload_bytes), T.uint8
            )
            T.annotate_buffer_versions(
                {
                    x_ub: num_stages,
                    weight_ub: 1,
                    cossin_ub: num_stages,
                    q_ub: num_stages,
                }
            )
            T.copy(weight, weight_ub)

            num_tiles = T.ceildiv(batch, tokens_per_tile)
            total_slots = num_blocks * block_size
            pos_zero = T.cast(0, positions_dtype)
            pos_hi = T.cast(seqlen_ro - 1, positions_dtype)

            for tile_idx in T.Persistent(
                [num_tiles],
                num_vec_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
            ):
                t_start = tile_idx * tokens_per_tile
                act_rows = T.min(tokens_per_tile, batch - t_start)

                any_valid = T.alloc_var(T.int32, 0)
                s0 = slot_mapping[t_start]
                s0_valid = (s0 >= 0) & (s0 < total_slots)
                off0 = T.if_then_else(s0_valid, s0 % block_size, 0)
                run1 = T.min(act_rows, block_size - off0)
                rem_rows = act_rows - run1
                s1 = T.alloc_var(T.int32, 0)
                if rem_rows > 0:
                    s1 = slot_mapping[t_start + run1]
                can_burst = T.alloc_var(T.int32, 0)
                can_burst = T.cast(
                    s0_valid
                    & (
                        (rem_rows == 0)
                        | (
                            (rem_rows <= block_size)
                            & (s1 >= 0)
                            & (s1 + rem_rows <= total_slots)
                            & (s1 % block_size == 0)
                        )
                    ),
                    "int32",
                )
                for r in T.serial(act_rows):
                    sl = slot_mapping[t_start + r]
                    if (sl >= 0) & (sl < total_slots):
                        any_valid = 1
                    expected_sl = T.if_then_else(
                        r < run1, s0 + r, s1 + (r - run1)
                    )
                    if sl != expected_sl:
                        can_burst = 0

                if any_valid != 0:
                    T.copy(
                        x[t_start : t_start + act_rows, :],
                        x_ub[0:act_rows, :],
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )

                    p0_raw = positions[t_start]
                    p0_i64 = T.cast(p0_raw, "int64")
                    seqlen_i64 = T.cast(seqlen_ro, "int64")
                    act_i64 = T.cast(act_rows, "int64")
                    pos_contig = T.alloc_var(T.int32, 0)
                    pos_contig = T.cast(
                        (act_rows > 1)
                        & (p0_i64 >= 0)
                        & (p0_i64 + act_i64 <= seqlen_i64),
                        "int32",
                    )
                    if pos_contig != 0:
                        for r in T.serial(1, act_rows):
                            pr_i64 = T.cast(positions[t_start + r], "int64")
                            if pr_i64 != p0_i64 + T.cast(r, "int64"):
                                pos_contig = 0
                    if pos_contig != 0:
                        T.copy(
                            cossin[p0_raw : p0_raw + act_rows, :rotary_dim],
                            cossin_ub[0:act_rows, :rotary_dim],
                        )
                    else:
                        for r in T.serial(act_rows):
                            raw_pos = positions[t_start + r]
                            p_idx = T.max(pos_zero, T.min(raw_pos, pos_hi))
                            T.copy(
                                cossin[p_idx, :rotary_dim],
                                cossin_ub[r, :rotary_dim],
                            )

                    with T.SimdVF():
                        w_even = S.alloc_local((num_chunks,), T.float32)
                        w_odd = S.alloc_local((num_chunks,), T.float32)
                        for p in T.unroll(num_chunks, explicit=True):
                            w_raw = S.vld(weight_ub[p * vl_b16])
                            w_even[p] = S.vcvt(w_raw, T.float32, part=0)
                            w_odd[p] = S.vcvt(w_raw, T.float32, part=1)

                        lane_i32 = S.vci(0, T.int32)
                        lane_u32 = T.reinterpret(lane_i32, "uint32x64")
                        full_b32 = S.pset(32)
                        low32_mask = S.pset(32, "PAT_VL32")

                        angle = S.vand(lane_i32, S.vdup(31, T.int32))
                        angle_sin = S.vadds(angle, 32)

                        sf_dense_idx = S.vand(
                            lane_u32, S.vdup(vl_b16 // group_size - 1, T.uint32)
                        )
                        sf_scale_idx = S.vshls(sf_dense_idx, 1)
                        sf_chunk_ids = S.vshrs(lane_u32, sf_chunk_shift)

                        fpos = S.vsub(
                            S.vshls(lane_i32, 1),
                            S.vand(lane_i32, S.vdup(1, T.int32)),
                        )
                        bf16_pack_idx8 = T.reinterpret(fpos, "uint8x256")

                        for r in T.serial(act_rows):
                            ev_regs = S.alloc_local((num_chunks,), T.float32)
                            od_regs = S.alloc_local((num_chunks,), T.float32)
                            for p in T.unroll(num_chunks, explicit=True):
                                raw = S.vld(x_ub[r, p * vl_b16])
                                ev_regs[p] = S.vcvt(raw, T.float32, part=0)
                                od_regs[p] = S.vcvt(raw, T.float32, part=1)

                            sum0 = square_sum_lane0(
                                ev_regs[0],
                                od_regs[0],
                                ev_regs[1],
                                od_regs[1],
                                ev_regs[2],
                                od_regs[2],
                                ev_regs[3],
                                od_regs[3],
                            )
                            rstd = rstd_impl(S.vdupv(sum0))

                            sf_row = S.alloc_var(T.uint32)
                            sf_row = S.vdup(0, T.uint32)

                            for p in T.unroll(num_chunks, explicit=True):
                                n0_bf16 = S.vcvt(
                                    S.vmul(S.vmul(ev_regs[p], rstd), w_even[p]),
                                    T.bfloat16,
                                    part=0,
                                )
                                n1_bf16 = S.vcvt(
                                    S.vmul(S.vmul(od_regs[p], rstd), w_odd[p]),
                                    T.bfloat16,
                                    part=1,
                                )
                                ev = S.alloc_var(T.float32)
                                od = S.alloc_var(T.float32)
                                ev = S.vcvt(n0_bf16, T.float32, part=0)
                                od = S.vcvt(n1_bf16, T.float32, part=1)

                                if p == rope_chunk:
                                    cossin_vec = S.vld(cossin_ub[r, 0])
                                    cosv = S.vselr(cossin_vec, angle)
                                    sinv = S.vselr(cossin_vec, angle_sin)
                                    rot0 = S.alloc_var(T.float32)
                                    rot1 = S.alloc_var(T.float32)
                                    rot0 = S.vmul(od, S.vneg(sinv))
                                    S.vmula(rot0, ev, cosv)
                                    rot1 = S.vmul(od, cosv)
                                    S.vmula(rot1, ev, sinv)
                                    rot0_bf16 = S.vcvt(
                                        S.vcvt(rot0, T.bfloat16, part=0),
                                        T.float32,
                                        part=0,
                                    )
                                    rot1_bf16 = S.vcvt(
                                        S.vcvt(rot1, T.bfloat16, part=1),
                                        T.float32,
                                        part=1,
                                    )
                                    ev = S.vsel(ev, rot0_bf16, low32_mask)
                                    od = S.vsel(od, rot1_bf16, low32_mask)

                                inverse, chunk_scale = compute_scales(ev, od)
                                packed_fp8 = quantize_value(ev, od, inverse)
                                S.vsts(
                                    q_ub[r, p * vl_b16],
                                    T.reinterpret(
                                        packed_fp8, "float8_e4m3fnx256"
                                    ),
                                    full_b32,
                                    dist="PK_B32",
                                    extent=vl_b16,
                                )
                                sf_row = S.vsel(
                                    S.vselr(chunk_scale, sf_scale_idx),
                                    sf_row,
                                    S.vcmps(sf_chunk_ids, p, op="eq"),
                                )

                            w32 = S.vshls(sf_row, 7)
                            packed_sf = S.vselr(
                                T.reinterpret(w32, "uint8x256"), bf16_pack_idx8
                            )
                            S.vsts(
                                packed_ub[r, sf_offset],
                                T.reinterpret(packed_sf, "uint8x256"),
                                low32_mask,
                                dist="PK4_B32",
                                extent=sf_bytes,
                            )

                    if can_burst != 0:
                        blk0 = s0 // block_size
                        T.copy(
                            packed_ub[0:run1, :payload_bytes],
                            kv_cache[blk0, off0 : off0 + run1, :payload_bytes],
                        )
                        if rem_rows > 0:
                            blk1 = s1 // block_size
                            T.copy(
                                packed_ub[run1:act_rows, :payload_bytes],
                                kv_cache[blk1, 0:rem_rows, :payload_bytes],
                            )
                    else:
                        for r in T.serial(act_rows):
                            sl = slot_mapping[t_start + r]
                            if (sl >= 0) & (sl < total_slots):
                                blk = sl // block_size
                                off = sl % block_size
                                T.copy(
                                    packed_ub[r : r + 1, :payload_bytes],
                                    kv_cache[blk, off : off + 1, :payload_bytes],
                                )

    return _swa_kv_norm_rope_store
