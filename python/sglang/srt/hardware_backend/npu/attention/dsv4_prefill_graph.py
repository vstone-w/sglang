# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Fixed-capacity metadata for DSV4 prefill and standalone decoder tail graphs.

A captured segment records kernels that read attention / compressor metadata
by tensor address.  Capture therefore allocates one capacity-sized metadata
object per token bucket and replay refreshes its contents in place.  Nothing
in this module may replace a tensor object after capture.

The two model generations have different storage protocols and therefore get
separate metadata classes over one shared lifecycle:

* ``Dsv4PrefillGraphMetadata`` -- ratio 4 / 128: c4/c128 slots, explicit
  per-token state tables, the four compressor/indexer dispatch tables.
* ``Dsv41PrefillGraphMetadata`` -- ratio 1 / 2: per-token ratio-1 rows,
  compacted ratio-2 rows, the cycle request-bank table, explicit window /
  compressed top-k lengths and the QLI / QSLI / candidate dispatch tables.
  The fused compressor does not use the V4 explicit state table.

``_Dsv4PrefillGraphMetadataBase`` owns only operations whose semantics are
identical for both generations: capacity allocation of the shared sequence
scalars, the capture/replay fill entry point, per-layer top-k staging,
in-place kernel metadata copying and the common bindings.  Protocol-specific
layout, sentinels and lifecycle stay in the concrete class.

Full prefill graphs admit one request. Standalone decoder tails bucket by
total query rows and reserve separate slots for the requests in each batch.
"""

from __future__ import annotations

import abc
from contextlib import contextmanager
from copy import copy
from functools import cached_property
from typing import TYPE_CHECKING, Dict, Optional, Self

import msgspec
import torch
from typing_extensions import override

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.deepseek_v4_backend import SWA_WINDOW
from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_ascend_ops_config
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_is_capture_mode,
    model_capture_mode,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.models.deepseek_v4_replay_tail import (
    DecoderReplayTail,
    _unpadded_batch,
    scattered_dp_counts,
)
from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
    get_schedule,
)

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        ForwardMetadata,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Full prefill graphs also capture the compressor.
MAX_PREFILL_GRAPH_REQS = 1


def compress_capacity(num_tokens: int, ratio: int, max_reqs: int) -> int:
    """Output rows the fused compressor reserves for one token bucket."""
    return min(num_tokens, num_tokens // ratio + max_reqs)


def _page_count(context_len: int, page_size: int) -> int:
    return max(1, (context_len + page_size - 1) // page_size)


def _copy_1d(dst: torch.Tensor, src: Optional[torch.Tensor], *, pad: int = 0) -> None:
    n = 0
    if src is not None:
        flat = src.reshape(-1)[: dst.numel()]
        n = flat.numel()
        dst[:n].copy_(flat.to(dtype=dst.dtype))
    if n < dst.numel():
        dst[n:].fill_(pad)


def _copy_cu(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Copy a non-decreasing cu and repeat its tail for spare request slots."""
    flat = src.reshape(-1)
    n = min(flat.numel(), dst.numel())
    dst[:n].copy_(flat[:n].to(dtype=dst.dtype))
    if n < dst.numel():
        # Spare slots are zero-length requests, not a second copy of request 0.
        dst[n:].copy_(flat[n - 1].expand(dst.numel() - n))


def _copy_table(dst: torch.Tensor, src: torch.Tensor, name: str) -> None:
    dst.zero_()
    if src.shape[0] > dst.shape[0] or src.shape[1] > dst.shape[1]:
        raise RuntimeError(
            f"DSV4 prefill graph {name} overflow: live={tuple(src.shape)} "
            f"captured={tuple(dst.shape)}"
        )
    rows, cols = src.shape
    dst[:rows, :cols].copy_(src[:rows, :cols].to(dtype=dst.dtype))


class _Dsv4PrefillGraphMetadataBase(abc.ABC):
    """Lifecycle shared by the generation-specific prefill metadata.

    Subclasses own their protocol's tensors and provide allocation, row fill,
    idle neutralization and binding.  The template methods here only run the
    steps that are identical for V4 and V4.1.
    """

    metadata: ForwardMetadata
    num_tokens: int
    max_reqs: int
    actual_q: torch.Tensor
    actual_q_pa: torch.Tensor
    actual_kv: torch.Tensor
    seqused: torch.Tensor
    start_pos: torch.Tensor
    kernel_metadata: Dict[str, torch.Tensor]
    topk_by_layer: Dict[int, torch.Tensor]

    def __init__(self) -> None:
        self.metadata = None
        self.num_tokens = 0
        self.max_reqs = 0
        self.topk_by_layer = {}

    @classmethod
    def _allocate_base(
        cls,
        backend,
        metadata: ForwardMetadata,
        num_tokens: int,
        max_reqs: int = MAX_PREFILL_GRAPH_REQS,
    ) -> Self:
        state = cls()
        state.metadata = metadata
        state.num_tokens = num_tokens
        state.max_reqs = max_reqs
        state._allocate_sequence_scalars(backend)
        return state

    @classmethod
    def allocate(
        cls,
        *,
        backend,
        seed: ForwardMetadata,
        num_tokens: int,
        max_context_len: Optional[int] = None,
    ) -> Self:
        """Allocate one capacity-sized metadata object for a capture bucket.

        The caller selects the concrete class from the model generation; this
        template only fixes the shared lifecycle and returns the container the
        runner stashes per shape key.
        """
        state = cls._allocate_base(backend, seed, num_tokens)
        # Page tables cover cached prefixes as well as the current token bucket.
        context_len = (
            backend.req_to_token_pool.row_width
            if max_context_len is None
            else max_context_len
        )
        state._allocate_fields(backend=backend, seed=seed, context_len=context_len)
        state.fill(backend=backend, live=seed, forward_batch=None)
        state._bind(seed)
        return state

    def refresh(
        self,
        *,
        backend,
        live: ForwardMetadata,
        forward_batch: ForwardBatch,
    ) -> None:
        self.fill(backend=backend, live=live, forward_batch=forward_batch)

    def stage_topk(self, layer_id: int, topk_indices: torch.Tensor) -> torch.Tensor:
        """Keep the capture-time output object so replay writes into it.

        The indexer allocates its output inside the captured region, so the
        storage already belongs to the graph pool.  Per-source outputs cannot
        share the single ``forward_metadata.c*_topk_indices`` attribute: it
        only remembers the last layer assigned during capture.
        """
        self.topk_by_layer[layer_id] = topk_indices
        return topk_indices

    def fill(
        self,
        *,
        backend,
        live: ForwardMetadata,
        forward_batch: Optional[ForwardBatch],
    ) -> None:
        if forward_batch is not None:
            real_tokens = forward_batch.global_num_token_non_padded_cpu
            if forward_batch.forward_mode.is_idle() or real_tokens == 0:
                self._fill_idle(backend)
                return
        self._copy_sequence_scalars(live)
        self._fill_rows(backend=backend, live=live, forward_batch=forward_batch)

    def _allocate_sequence_scalars(self, backend) -> None:
        max_reqs = self.max_reqs
        int32 = {"dtype": torch.int32, "device": backend.device}
        self.actual_q = torch.zeros(max_reqs, **int32)
        self.actual_q_pa = torch.zeros(max_reqs + 1, **int32)
        self.actual_kv = torch.zeros(max_reqs, **int32)
        self.seqused = torch.zeros(max_reqs, **int32)
        self.start_pos = torch.zeros(max_reqs, **int32)

    def _copy_sequence_scalars(self, live: ForwardMetadata) -> None:
        _copy_cu(self.actual_q_pa, live.actual_seq_lengths_q_pa)
        _copy_cu(self.actual_q, live.actual_seq_lengths_q)
        _copy_1d(self.actual_kv, live.actual_seq_lengths_kv)
        self._copy_sequence_state(live)

    def _copy_sequence_state(self, live: ForwardMetadata) -> None:
        _copy_1d(self.seqused, live.seqused)
        _copy_1d(self.start_pos, live.start_pos)

    def _allocate_kernel_metadata(self, backend, *, seed: ForwardMetadata) -> None:
        # Capture must preserve each producer's ABI width independently.
        self.kernel_metadata = {
            key: torch.zeros(tensor.numel(), dtype=torch.int32, device=backend.device)
            for key, tensor in seed.kernel_metadata.items()
        }

    def _neutralize_sequence_scalars(self) -> None:
        # One dummy query, zero valid tokens: captured kernels stay legal on an
        # idle DP rank without touching request state.
        self.actual_q.fill_(1)
        self.actual_q_pa[0].zero_()
        self.actual_q_pa[1:].fill_(1)
        self.actual_kv[:1].fill_(1)
        self.actual_kv[1:].zero_()
        self.seqused.zero_()
        self.start_pos.zero_()

    def _copy_kernel_metadata(self, source, *, strict: bool = False) -> None:
        if strict and set(source) != set(self.kernel_metadata):
            raise RuntimeError(
                "DSV4 prefill graph kernel metadata keys changed: "
                f"captured={sorted(self.kernel_metadata)} "
                f"replay={sorted(source)}"
            )
        for key, dst in self.kernel_metadata.items():
            src = source.get(key)
            if src is None:
                if strict:
                    raise RuntimeError(
                        f"DSV4 prefill graph is missing kernel metadata {key}"
                    )
                dst.zero_()
                continue
            if src.numel() > dst.numel():
                raise RuntimeError(
                    f"DSV4 prefill graph {key} overflow: "
                    f"live={src.numel()} captured={dst.numel()}"
                )
            dst[: src.numel()].copy_(src.to(dtype=dst.dtype))
            if src.numel() < dst.numel():
                dst[src.numel() :].zero_()

    def _bind_common(self, metadata: ForwardMetadata) -> None:
        metadata.actual_seq_lengths_q = self.actual_q
        metadata.actual_seq_lengths_q_pa = self.actual_q_pa
        metadata.actual_seq_lengths_kv = self.actual_kv
        metadata.seqused = self.seqused
        metadata.start_pos = self.start_pos
        metadata.kernel_metadata = self.kernel_metadata
        metadata.dsv4_prefill_graph_state = self

    @abc.abstractmethod
    def _allocate_fields(
        self, *, backend, seed: ForwardMetadata, context_len: int
    ) -> None:
        """Allocate this generation's tensors after the shared scalars."""

    @abc.abstractmethod
    def _fill_rows(
        self,
        *,
        backend,
        live: ForwardMetadata,
        forward_batch: Optional[ForwardBatch],
    ) -> None:
        """Refresh this generation's rows, tables and dispatch metadata."""

    @abc.abstractmethod
    def _fill_idle(self, backend) -> None:
        """Neutralize this generation's state for an idle replay."""

    @abc.abstractmethod
    def _bind(self, metadata: ForwardMetadata) -> None:
        """Bind this generation's fixed tensors on the capture metadata."""


class Dsv4PrefillGraphMetadata(_Dsv4PrefillGraphMetadataBase):
    """V4 (ratio 4 / 128) fixed metadata read by one captured prefill bucket."""

    ratios: list[int]
    positions: Dict[int, torch.Tensor]
    locs: Dict[int, torch.Tensor]
    state_tables: Dict[int, torch.Tensor]
    dummy_state: Dict[int, int]
    swa_page_table: torch.Tensor
    c4_page_table: Optional[torch.Tensor]
    c128_page_table: Optional[torch.Tensor]

    def __init__(self) -> None:
        super().__init__()
        self.ratios = []
        self.positions = {}
        self.locs = {}
        self.state_tables = {}
        self.dummy_state = {}

    def _allocate_fields(
        self, *, backend, seed: ForwardMetadata, context_len: int
    ) -> None:
        self.ratios = [
            ratio for ratio in backend._dsv4_unique_compress_ratios if ratio in (4, 128)
        ]

        device = backend.device
        max_reqs = self.max_reqs
        int32 = {"dtype": torch.int32, "device": device}

        for ratio in self.ratios:
            capacity = compress_capacity(self.num_tokens, ratio, max_reqs)
            self.positions[ratio] = torch.zeros(
                capacity, dtype=torch.int64, device=device
            )
            # Capture writes compressed KV / state into reserved slots. Replay
            # fills the live prefix; the zero tail keeps its writes isolated.
            self.locs[ratio] = torch.zeros(capacity, dtype=torch.int64, device=device)

        swa_cols = _page_count(context_len, backend.page_size)
        self.swa_page_table = torch.zeros((max_reqs, swa_cols), **int32)
        self.c4_page_table = None
        self.c128_page_table = None
        if backend._dsv4_has_c4:
            # The c4 builder steps the original token axis by page_size, so its
            # column count matches the SWA page table, not the block count.
            self.c4_page_table = torch.zeros((max_reqs, swa_cols), **int32)
        if backend._dsv4_has_c128:
            c128_page_size = backend.req_to_token_pool.c128_page_size
            groups = _page_count(context_len // 128, c128_page_size)
            self.c128_page_table = torch.zeros((max_reqs, groups), **int32)

        self._allocate_kernel_metadata(backend, seed=seed)

        for ratio in self.ratios:
            pool = backend._dsv4_state_pools_by_ratio[ratio]
            history = (2 if ratio == 4 else 1) * ratio
            self.dummy_state[ratio] = int(pool.dummy_state_loc)
            self.state_tables[ratio] = torch.full(
                (max_reqs, history + self.num_tokens),
                self.dummy_state[ratio],
                **int32,
            )

    def _fill_rows(
        self,
        *,
        backend,
        live: ForwardMetadata,
        forward_batch: Optional[ForwardBatch],
    ) -> None:
        capture = forward_batch is None
        for ratio in self.ratios:
            _copy_1d(
                self.positions[ratio],
                getattr(live, f"positions_cmp_padding_c{ratio}"),
            )
            _copy_1d(
                self.locs[ratio],
                None if capture else getattr(live, f"c{ratio}_loc"),
            )

        _copy_table(self.swa_page_table, live.swa_page_table, "swa_page_table")
        if self.c4_page_table is not None:
            _copy_table(self.c4_page_table, live.c4_page_table, "c4_page_table")
        if self.c128_page_table is not None:
            _copy_table(self.c128_page_table, live.c128_page_table, "c128_page_table")

        self._copy_kernel_metadata(live.kernel_metadata)
        if not capture:
            self._refresh_state_tables(backend, forward_batch)

    def _fill_idle(self, backend) -> None:
        self._neutralize_sequence_scalars()
        for ratio in self.ratios:
            self.positions[ratio].zero_()
            self.locs[ratio].zero_()
        self.swa_page_table.zero_()
        if self.c4_page_table is not None:
            self.c4_page_table.zero_()
        if self.c128_page_table is not None:
            self.c128_page_table.zero_()
        for ratio, table in self.state_tables.items():
            table.fill_(self.dummy_state[ratio])
        rebuilt = backend._kernel_metadata_from_parts(
            bs=self.max_reqs,
            actual_seq_lengths_q_pa=self.actual_q_pa,
            actual_seq_lengths_kv=self.actual_kv,
        )
        self._copy_kernel_metadata(rebuilt)

    def _refresh_state_tables(self, backend, forward_batch: ForwardBatch) -> None:
        batch_size = forward_batch.batch_size
        if batch_size > self.max_reqs:
            raise RuntimeError(
                "DSV4 prefill graph state table got "
                f"{batch_size} requests, captured capacity is {self.max_reqs}"
            )
        for ratio, dst in self.state_tables.items():
            table = backend._build_dsv4_prefill_graph_state_table(
                ratio=ratio,
                req_pool_indices=forward_batch.req_pool_indices,
                start_pos=self.start_pos[:batch_size],
                cu_seqlens=self.actual_q_pa[: batch_size + 1],
                seqused=self.seqused[:batch_size],
                max_input_capacity=self.num_tokens,
            )
            dst.fill_(self.dummy_state[ratio])
            rows, cols = table.shape
            if cols > dst.shape[1]:
                raise RuntimeError(
                    "DSV4 prefill graph state table overflow: "
                    f"live={cols} captured={dst.shape[1]} ratio={ratio}"
                )
            dst[:rows, :cols].copy_(table.to(dtype=dst.dtype))

    def _bind(self, metadata: ForwardMetadata) -> None:
        self._bind_common(metadata)

        for ratio in self.ratios:
            setattr(metadata, f"positions_cmp_padding_c{ratio}", self.positions[ratio])
            setattr(metadata, f"c{ratio}_loc", self.locs[ratio])

        metadata.swa_page_table = self.swa_page_table
        if self.c4_page_table is not None:
            metadata.c4_page_table = self.c4_page_table
        if self.c128_page_table is not None:
            metadata.c128_page_table = self.c128_page_table

        # stage_topk binds the captured indexer output for every c4 layer.
        metadata.c4_topk_indices = None
        metadata.dsv4_explicit_state_block_tables = self.state_tables
        # The eager builder reads this as the largest per-request chunk; with
        # one request per graph it equals the bucket size.
        metadata.dsv4_max_input_capacity = self.num_tokens


class Dsv41PrefillGraphMetadata(_Dsv4PrefillGraphMetadataBase):
    """V4.1 (ratio 1 / 2) fixed metadata read by one captured prefill bucket."""

    ratios: list[int]
    positions: Dict[int, torch.Tensor]
    locs: Dict[int, torch.Tensor]
    cmp_topk_length: Dict[int, torch.Tensor]
    index_page_tables: Dict[int, torch.Tensor]
    live_mask: torch.Tensor
    positions_token: torch.Tensor
    out_loc_scratch: torch.Tensor
    swa_loc: torch.Tensor
    win_sparse_indices: torch.Tensor
    win_topk_length: torch.Tensor
    full_block_table: torch.Tensor
    swa_page_table: torch.Tensor
    swa_shared_with_full: bool
    cycle_state_block_table: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.ratios = []
        self.positions = {}
        self.locs = {}
        self.cmp_topk_length = {}
        self.index_page_tables = {}
        self.swa_shared_with_full = False

    _owns_pages = True
    _standalone_tail = False

    def _allocate_rows(self, backend, seed: Optional[ForwardMetadata]) -> None:
        if seed is None:
            self.kernel_metadata = {}
        elif seed.kernel_metadata:
            self._allocate_kernel_metadata(backend, seed=seed)
        else:
            raise RuntimeError(
                "DSV4.1 prefill graph capture has no kernel metadata; the eager "
                "V4.1 metadata builder must run before allocation"
            )
        self.ratios = list(backend._dsv41_low_ratios())
        if not self.ratios:
            raise RuntimeError(
                "DSV4.1 prefill graph requires at least one ratio-1/2 layer"
            )

        device = backend.device
        max_reqs = self.max_reqs
        num_tokens = self.num_tokens
        int32 = {"dtype": torch.int32, "device": device}
        int64 = {"dtype": torch.int64, "device": device}

        self.live_mask = torch.zeros(num_tokens, dtype=torch.bool, device=device)
        self.positions_token = torch.zeros(num_tokens, **int64)
        self.out_loc_scratch = torch.zeros(num_tokens, **int64)
        self.swa_loc = torch.zeros(num_tokens, **int64)

        window = max(1, int(backend._dsv4_sliding_window_size))
        self.win_sparse_indices = torch.zeros((num_tokens, 1, window), **int32)
        self.win_topk_length = torch.zeros((num_tokens, 1), **int32)
        for ratio in self.ratios:
            capacity = compress_capacity(num_tokens, ratio, max_reqs)
            self.positions[ratio] = torch.zeros(capacity, **int64)
            self.locs[ratio] = torch.full(
                (capacity,), backend._DSV41_SLOT_SKIP, **int32
            )
            self.cmp_topk_length[ratio] = torch.zeros((num_tokens, 1), **int32)

        self.cycle_state_block_table = torch.zeros(max_reqs, **int32)

    @override
    def _allocate_fields(
        self, *, backend, seed: Optional[ForwardMetadata], context_len: int
    ) -> None:
        self._allocate_rows(backend, seed)
        max_reqs = self.max_reqs
        int32 = {"dtype": torch.int32, "device": backend.device}
        page_size = int(backend.page_size)
        page_cols = _page_count(context_len, page_size)
        self.full_block_table = torch.zeros((max_reqs, page_cols), **int32)
        if seed is not None and seed.swa_page_table is seed.block_tables:
            self.swa_page_table = self.full_block_table
            self.swa_shared_with_full = True
        else:
            self.swa_page_table = torch.zeros((max_reqs, page_cols), **int32)

        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DSV41_INDEX_PAGE_SIZE,
        )

        for ratio in self.ratios:
            stride = (page_size // ratio) // DSV41_INDEX_PAGE_SIZE
            if stride < 1 or (page_size // ratio) % DSV41_INDEX_PAGE_SIZE:
                raise RuntimeError(
                    "DSV4.1 index page expansion needs page_size // ratio to be "
                    f"a positive multiple of {DSV41_INDEX_PAGE_SIZE}; got "
                    f"page_size={page_size} ratio={ratio}"
                )
            self.index_page_tables[ratio] = torch.zeros(
                (max_reqs, page_cols * stride), **int32
            )

    @override
    def _fill_rows(
        self,
        *,
        backend,
        live: ForwardMetadata,
        forward_batch: Optional[ForwardBatch],
    ) -> None:
        capture = forward_batch is None
        if capture:
            self.positions_token.zero_()
            self.out_loc_scratch.zero_()
        else:
            positions = forward_batch.positions.reshape(-1)
            if positions.numel() > self.num_tokens:
                raise RuntimeError(
                    "DSV4.1 prefill graph token overflow: live positions "
                    f"{positions.numel()} > captured bucket {self.num_tokens}"
                )
            n = min(int(positions.numel()), self.num_tokens)
            self.positions_token.zero_()
            if n:
                self.positions_token[:n].copy_(positions[:n].to(torch.int64))
            out_loc = forward_batch.out_cache_loc.reshape(-1)
            m = min(int(out_loc.numel()), self.num_tokens)
            self.out_loc_scratch.zero_()
            if m:
                self.out_loc_scratch[:m].copy_(out_loc[:m].to(torch.int64))

        # One live row per real token. Padding rows sit after cu[-1] and are
        # neutralized by every per-row length below.
        self.live_mask.copy_(
            torch.arange(self.num_tokens, device=self.live_mask.device)
            < self.actual_q_pa[-1].to(torch.int64)
        )

        self.swa_loc.copy_(
            backend.token_to_kv_pool.translate_loc_from_full_to_swa(
                self.out_loc_scratch
            ).to(torch.int64)
        )

        for ratio in self.ratios:
            backend._dsv41_fill_ratio_rows(
                ratio=ratio,
                positions=self.positions_token,
                out_loc=self.out_loc_scratch,
                live_mask=self.live_mask,
                pos_dst=self.positions[ratio],
                loc_dst=self.locs[ratio],
            )
        backend._dsv41_fill_window_buffers(
            positions=self.positions_token,
            live_mask=self.live_mask,
            indices=self.win_sparse_indices,
            lengths=self.win_topk_length,
        )
        for ratio in self.ratios:
            backend._dsv41_fill_cmp_lengths(
                positions=self.positions_token,
                live_mask=self.live_mask,
                dst=self.cmp_topk_length[ratio],
                ratio=ratio,
            )

        _copy_table(self.full_block_table, live.block_tables, "full_block_table")
        if not self.swa_shared_with_full:
            _copy_table(self.swa_page_table, live.swa_page_table, "swa_page_table")
        self._refresh_index_page_tables(backend)

        _copy_1d(
            self.cycle_state_block_table,
            live.dsv4_cycle_state_block_table[: self.max_reqs],
        )

        self._refresh_dispatch_metadata(backend)

    def _refresh_dispatch_metadata(self, backend, *, positions=None) -> None:
        win_lengths = self.win_topk_length
        cmp_lengths = self.cmp_topk_length
        if self._standalone_tail:
            # MQSMLA schedules by length tensor size, even when padded lengths are zero.
            # Idle ranks have one dummy query.
            rows = 1 if positions is None else positions.numel()
            win_lengths = win_lengths[:rows]
            cmp_lengths = {r: lengths[:rows] for r, lengths in cmp_lengths.items()}
        dispatch = backend._dsv41_attention_dispatch_metadata(
            cu_seqlens_q=self.actual_q_pa,
            win_lengths=win_lengths,
            cmp_lengths_by_ratio=cmp_lengths,
        ) | backend._dsv41_index_dispatch_metadata(
            cu_seqlens_q=self.actual_q_pa,
            kv_lens=self.actual_kv,
            positions=self.positions_token if positions is None else positions,
            batch_size=self.max_reqs,
        )
        if self.kernel_metadata:
            self._copy_kernel_metadata(dispatch, strict=True)
        else:
            # A standalone tail starting idle has no live dispatch tables to size from.
            self.kernel_metadata.update(dispatch)

    def _refresh_index_page_tables(self, backend) -> None:
        from sglang.srt.layers.attention.dsv4.metadata import (
            expand_index_page_table,
        )
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DSV41_INDEX_PAGE_SIZE,
        )

        for ratio, dst in self.index_page_tables.items():
            expanded = expand_index_page_table(
                self.full_block_table,
                full_page_size=int(backend.page_size),
                compress_ratio=ratio,
                index_page_size=DSV41_INDEX_PAGE_SIZE,
            )
            _copy_table(dst, expanded, f"c{ratio}_index_page_table")

    @override
    def _fill_idle(self, backend) -> None:
        # Defensive only: the first delivery sends an all-idle DP group eager.
        # Keep every row legal without touching a real request bank or page.
        self._neutralize_sequence_scalars()
        self.live_mask.zero_()
        self.positions_token.zero_()
        self.out_loc_scratch.zero_()
        self.swa_loc.zero_()
        for ratio in self.ratios:
            self.positions[ratio].zero_()
            self.locs[ratio].fill_(backend._DSV41_SLOT_SKIP)
            self.cmp_topk_length[ratio].zero_()
        self.win_sparse_indices.fill_(-1)
        self.win_sparse_indices[:, :, 0] = 0
        self.win_topk_length.zero_()
        if self._owns_pages:
            self.full_block_table.zero_()
            if not self.swa_shared_with_full:
                self.swa_page_table.zero_()
            for dst in self.index_page_tables.values():
                dst.zero_()
        self.cycle_state_block_table.zero_()

        self._refresh_dispatch_metadata(backend)

    @override
    def _bind(self, metadata: ForwardMetadata) -> None:
        self._bind_common(metadata)
        metadata.swa_loc = self.swa_loc

        metadata.block_tables = self.full_block_table
        metadata.swa_page_table = self.swa_page_table
        for ratio in self.ratios:
            setattr(metadata, f"positions_cmp_padding_c{ratio}", self.positions[ratio])
            setattr(metadata, f"c{ratio}_loc", self.locs[ratio])
            # Compressed page j is full page j: the full page table doubles as
            # the compressed page table.
            setattr(metadata, f"c{ratio}_page_table", self.full_block_table)
            setattr(
                metadata,
                f"c{ratio}_index_page_table",
                self.index_page_tables[ratio],
            )
            setattr(
                metadata,
                f"dsv41_cmp_topk_length_c{ratio}",
                self.cmp_topk_length[ratio],
            )

        metadata.dsv41_win_sparse_indices = self.win_sparse_indices
        metadata.dsv41_win_topk_length = self.win_topk_length
        metadata.dsv41_live_mask_buf = self.live_mask
        metadata.dsv4_cycle_state_block_table = self.cycle_state_block_table
        metadata.dsv4_explicit_state_block_tables = {}
        metadata.dsv4_max_input_capacity = self.num_tokens
        # The per-layer source outputs are graph-pool tensors bound through
        # topk_by_layer; the shared attributes must not masquerade as current.
        metadata.c1_topk_indices = None
        metadata.c2_topk_indices = None
        metadata.dsv41_candidate_blocks = None


class Dsv41BoundedPrefillGraphMetadata(Dsv41PrefillGraphMetadata):
    """Capture full and late-layer attention against separate replay windows."""

    tail: Optional[Self] = None

    @classmethod
    def standalone(
        cls, backend, seed: Optional[ForwardMetadata], *, num_tokens: int, max_reqs: int
    ) -> Self:
        """A standalone tail owns its pages and may first capture on an idle rank."""
        state = cls._allocate_base(
            backend, backend._create_forward_metadata(), num_tokens, max_reqs
        )
        state._allocate_fields(
            backend=backend, seed=seed, context_len=backend.req_to_token_pool.row_width
        )
        if backend.enable_encoder_swa_bounded_replay:
            backend.request_window.build_extend_layout(
                state.positions_token[:max_reqs],
                torch.arange(num_tokens, device=backend.device),
                counts=[num_tokens] + [0] * (max_reqs - 1),
                window=backend._dsv4_sliding_window_size,
            ).bind(state.metadata)
        state._standalone_tail = True
        state._bind(state.metadata)
        return state

    def bucket_metadata(self, rows: int, *, encoder_replay: bool) -> ForwardMetadata:
        # One refresh serves every bucket captured by the runner in this step.
        fm = copy(self.metadata)
        if encoder_replay:
            fm.request_window_layout.leading_rows(rows).bind(fm)
        else:
            fm.swa_loc = self.swa_loc[:rows]
            fm.dsv41_win_sparse_indices = self.win_sparse_indices[:rows]
            fm.dsv41_win_topk_length = self.win_topk_length[:rows]
        for ratio, lengths in self.cmp_topk_length.items():
            setattr(fm, f"dsv41_cmp_topk_length_c{ratio}", lengths[:rows])
        return fm

    @staticmethod
    def _init_live(backend, batch: ForwardBatch) -> None:
        with prefill_graph_scope(full_graph=False):
            backend.init_forward_metadata(_unpadded_batch(batch))

    @classmethod
    def capture(cls, backend, batch: ForwardBatch) -> Self:
        cls._init_live(backend, batch)
        state = cls.allocate(
            backend=backend,
            seed=backend.forward_metadata,
            num_tokens=batch.out_cache_loc.shape[0],
            max_context_len=batch.max_seq_len_override,
        )
        seed = backend.tail_forward_metadata
        if seed is None:
            return state

        # The source pass refreshes the shared pages once for both parts of the graph.
        cap = backend._prefill_graph_tail_block_rows(batch)
        buffers = backend._prefill_graph_tail_buffers(
            batch.positions.device, batch.positions.dtype, batch.out_cache_loc.dtype
        )
        state._tail_buffers = tuple(buf[:cap] for buf in buffers[:3])
        state._stage_tail(seed)
        tail = cls._allocate_base(backend, seed, cap)
        tail._allocate_rows(backend, seed)
        tail._owns_pages = False
        tail.full_block_table = state.full_block_table
        tail.index_page_tables = state.index_page_tables
        tail.swa_page_table = state.swa_page_table
        tail.swa_shared_with_full = state.swa_shared_with_full
        tail.fill(backend=backend, live=seed, forward_batch=None)
        tail._bind(seed)
        state.tail = tail
        return state

    def _stage_tail(self, metadata: ForwardMetadata) -> None:
        tail = metadata.late_layer_tail
        idx, pos, scatter = self._tail_buffers
        rows = None if tail is None else tail.token_indices
        n = 0 if rows is None else rows.numel()
        if n > idx.numel():
            raise ValueError("NPU prefill graph tail exceeds its captured capacity")
        _copy_1d(idx, rows)
        _copy_1d(pos, None if tail is None else tail.positions)
        _copy_1d(scatter, rows, pad=self.num_tokens)
        if tail is not None:
            metadata.late_layer_tail = msgspec.structs.replace(
                tail,
                token_indices=idx,
                positions=pos,
                contiguous_start=None,
                scatter_indices=scatter,
                real_rows_count=n,
            )

    def replay(self, backend, batch: ForwardBatch) -> None:
        if batch.forward_mode.is_idle() or batch.global_num_token_non_padded_cpu == 0:
            if self.tail is not None:
                backend.tail_forward_metadata = backend._create_forward_metadata()
                backend.tail_forward_metadata.late_layer_tail = None
                if backend._bcg_tail_num_token_non_padded is not None:
                    backend._bcg_tail_num_token_non_padded.zero_()
        else:
            self._init_live(backend, batch)
        self.refresh(
            backend=backend, live=backend.forward_metadata, forward_batch=batch
        )
        if self.tail is not None:
            tail = backend.tail_forward_metadata
            self._stage_tail(tail)
            self.tail.refresh(backend=backend, live=tail, forward_batch=batch)

    @override
    def _fill_idle(self, backend) -> None:
        super()._fill_idle(backend)
        if backend.enable_encoder_swa_bounded_replay:
            window = self.metadata.request_window_layout
            window.history_src.fill_(backend.request_window.zero_row)
            window.commit_mask.zero_()

    @override
    def _copy_sequence_state(self, live: ForwardMetadata) -> None:
        # The tail reads the compressed KV produced by the full pass.
        if getattr(live, "late_layer_tail", None) is None:
            super()._copy_sequence_state(live)
            _copy_1d(self.cycle_state_block_table, live.dsv4_cycle_state_block_table)

    @override
    def _fill_rows(self, *, backend, live, forward_batch) -> None:
        tail = getattr(live, "late_layer_tail", None)
        if self._owns_pages:
            _copy_table(self.full_block_table, live.block_tables, "full_block_table")
            for ratio, table in self.index_page_tables.items():
                field = f"c{ratio}_index_page_table"
                _copy_table(table, getattr(live, field), field)
        for ratio in self.ratios:
            _copy_1d(
                self.cmp_topk_length[ratio].view(-1),
                getattr(live, f"dsv41_cmp_topk_length_c{ratio}"),
            )
            if tail is None:
                # Preserve the folded encoder replay mask, including skipped C2 slots.
                _copy_1d(
                    self.positions[ratio],
                    getattr(live, f"positions_cmp_padding_c{ratio}"),
                )
                slots = getattr(live, f"c{ratio}_loc")
                _copy_1d(self.locs[ratio], slots, pad=backend._DSV41_SLOT_SKIP)

        indices = live.dsv41_win_sparse_indices
        n = indices.shape[0]
        if backend.enable_encoder_swa_bounded_replay:
            if forward_batch is not None:
                window = self.metadata.request_window_layout
                src = live.request_window_layout
                history = src.history_src.numel()
                window.history_src[:history].copy_(src.history_src)
                gap = window.history_src.numel() - history
                if gap:
                    # Only current rows move past the reserved history of empty slots.
                    window.history_src[history:].fill_(backend.request_window.zero_row)
                    indices = torch.where(indices >= history, indices + gap, indices)
                _copy_1d(window.req, src.req)
                _copy_1d(window.pos, src.pos)
                _copy_1d(window.commit_mask, src.commit_mask)
        else:
            if self._owns_pages and not self.swa_shared_with_full:
                _copy_table(self.swa_page_table, live.swa_page_table, "swa_page_table")
            if tail is not None:
                _copy_1d(self.swa_loc, tail.swa_out_cache_loc)
            elif forward_batch is not None:
                loc = backend.token_to_kv_pool.translate_loc_from_full_to_swa(
                    forward_batch.out_cache_loc[:n]
                )
                _copy_1d(self.swa_loc, loc)

        self.win_sparse_indices[:n].copy_(indices)
        self.win_sparse_indices[n:].fill_(-1)
        _copy_1d(self.win_topk_length.view(-1), live.dsv41_win_topk_length)
        if tail is not None and len(tail.extend_seq_lens_cpu) < self.max_reqs:
            # Dispatch tables must describe the same zero-length slots as the graph.
            self._refresh_dispatch_metadata(backend, positions=tail.positions)
        else:
            self._copy_kernel_metadata(live.kernel_metadata, strict=True)

    @override
    def _bind(self, metadata: ForwardMetadata) -> None:
        super()._bind(metadata)
        window = getattr(metadata, "request_window_layout", None)
        if window is not None:
            # Tail positions may be a slice of the full pass. Keep distinct commit inputs.
            msgspec.structs.replace(
                window,
                pos=self.positions_token.copy_(window.pos),
                indices=self.win_sparse_indices.squeeze(1),
                lengths=self.win_topk_length.squeeze(1),
                commit_rows=(),
            ).bind(metadata)
        elif getattr(metadata, "late_layer_tail", None) is not None:
            metadata.late_layer_tail = msgspec.structs.replace(
                metadata.late_layer_tail, swa_out_cache_loc=self.swa_loc
            )


class NPUDecoderReplayTail(DecoderReplayTail):
    """Standalone A5 tail buckets share the prefill metadata refresh path."""

    _state: Dsv41BoundedPrefillGraphMetadata | None = None

    @classmethod
    @override
    def maybe_create(cls, model: torch.nn.Module) -> Optional[Self]:
        # A full prefill graph already captures its own tail.
        limit = envs.SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS
        if not model.tail_writes_source_kv or not limit.is_set():
            return None
        max_rows = limit.get()
        parallel = get_parallel()
        if (
            max_rows < SWA_WINDOW
            or not is_npu_arch35()
            or envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.get()
            or not check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)
            or get_flags().capture.enable_torch_compile
            or parallel.attn_cp_size != 1
            or parallel.attn_dcp_size != 1
            or (
                get_moe_a2a_backend().is_ascend_ops()
                and get_moe_ascend_ops_config().prefill not in ("allgather", "fused_op")
            )
        ):
            return None
        return cls(
            model=model,
            layer_ids=range(model.late_layer_start, model.end_layer),
            row_step=SWA_WINDOW,
            max_rows=max_rows,
        )

    @cached_property
    def _max_reqs(self) -> int:
        backend = get_attn_backend()
        rows = self.runner.max_rows
        slots = min(
            rows,
            backend.req_to_token_pool.size,
            get_schedule().prefill_max_requests or rows,
        )
        if backend.enable_encoder_swa_bounded_replay:
            workspace = backend.request_window.workspace.size
            slots = min(slots, max(0, workspace - rows) // SWA_WINDOW)
        return slots

    @override
    def plan(self, tail, *, forward_batch, **kwargs):
        if tail is not None and (
            forward_batch.batch_size > self._max_reqs
            or forward_batch.logical_forward_mode != ForwardMode.EXTEND
        ):
            tail = None
        return super().plan(tail, forward_batch=forward_batch, **kwargs)

    @override
    def _scattered_dp(self, tail, *, tail_in_graph, forward_batch, num_tokens):
        parallel = get_parallel()
        if (
            parallel.attn_dp_size == 1
            or not forward_batch.is_extend_in_batch
            or tail_in_graph
            or get_is_capture_mode()
        ):
            return None
        # A rank can exceed its request capacity even when its rows fit.
        compatible = forward_batch.forward_mode.is_idle() or (
            tail is not None and tail.cp_metadata is None
        )
        tokens, rows, can_replay = scattered_dp_counts(
            num_tokens,
            0 if tail is None else tail.positions.shape[0],
            compatible
            and self._max_reqs > 0
            and self._can_capture_moe_bound(forward_batch),
        )
        # The TP group reports each DP rank once per attention TP shard.
        return tokens, rows[:: parallel.attn_tp_size], can_replay

    @override
    @contextmanager
    def _break_context(self, tail_batch):
        backend = get_attn_backend()
        live = backend.forward_metadata
        if self._state is None:
            self._state = Dsv41BoundedPrefillGraphMetadata.standalone(
                backend,
                live if tail_batch.global_num_token_non_padded_cpu else None,
                num_tokens=self.runner.max_rows,
                max_reqs=self._max_reqs,
            )
        self._state.refresh(backend=backend, live=live, forward_batch=tail_batch)
        # An idle rank skips the source pass but must capture the same read-only tail.
        source = backend.tail_source_kv_layer_id
        backend.tail_source_kv_layer_id = self._layer_ids.start
        backend.forward_metadata = self._state.metadata
        try:
            yield
        finally:
            backend.forward_metadata = live
            backend.tail_source_kv_layer_id = source
            backend._activate_request_window()

    @override
    def _layer_stack(self, state, *, positions, forward_batch, **kwargs):
        backend = get_attn_backend()
        rows = positions.shape[0]
        fm = self._state.bucket_metadata(
            rows, encoder_replay=backend.enable_encoder_swa_bounded_replay
        )
        backend.forward_metadata = fm
        # The indexer reads the final KV length from the batch on every replay.
        forward_batch.batch_size = self._state.max_reqs
        forward_batch.seq_lens = self._state.actual_kv
        forward_batch.positions = positions
        forward_batch.out_cache_loc = self._state.out_loc_scratch[:rows]
        if get_parallel().attn_dp_size == 1:
            forward_batch.global_num_tokens_padded_cpu = [rows]
        with (
            model_capture_mode(),
            prefill_graph_scope(full_graph=False),
            get_forward().scoped(forward_batch=forward_batch),
        ):
            try:
                return self._layer_stack_with_hc_state(
                    state, positions=positions, forward_batch=forward_batch, **kwargs
                )
            finally:
                # Release transient indexer outputs before cache clear or next bucket.
                self._state.topk_by_layer.clear()
                fm.dsv41_candidate_blocks = None
                for ratio in self._state.ratios:
                    setattr(fm, f"c{ratio}_topk_indices", None)
