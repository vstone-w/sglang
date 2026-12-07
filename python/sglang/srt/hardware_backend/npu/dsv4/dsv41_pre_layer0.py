"""Side streams for the DeepSeek-V4.1 pre-layer-0 data preparation stage.

``model_runner`` calls ``attn_backend.init_forward_metadata(forward_batch)`` and
then ``model.forward(...)``, both on the compute stream.  Everything the backend
builds in that window is therefore serialized in front of Layer 0's first
operator, and host time there is NPU idle time: on the target shape the stage
takes ~17 ms, of which ~15 ms is host gaps, implicit ``.cpu()``/``item()`` syncs
and AICPU serialization rather than NPU math.

Two of the stages are not read by Layer 0 at all:

* the late-layer (YOCO) tail metadata, first read from ``late_layer_start``
  (Layer 40+), and
* the Engram n-gram hashes, first read by the first Engram layer.

This module owns one persistent side stream per stage plus the event that hands
the result back to the compute stream.  A stage is joined with ``wait_event``,
never with ``synchronize``/``wait_stream`` on the host side, so the compute
stream keeps making progress until the consumer's own kernels are enqueued.

Lifetime rule for the tensors a stage allocates: they are allocated on the
stage's stream, so the caching allocator already waits for that stream before
reusing them. What a stage must not do is outlive its consumer: the tail stage
is joined when the late layers start, the Engram stage at the first Engram
layer. A stage whose build produces nothing to consume (a full-extend fallback)
is not joined, and its pending event is simply replaced by the next launch.
"""

from typing import Dict, Optional, Tuple

import torch

from sglang.srt.utils import is_npu

# Stage names. One persistent stream each, so the stages do not serialize each
# other; compressed metadata is not needed until the first ratio>0 layer (L02),
# the late-layer tail not until Layer 20+, and Engram hashes not until L01+.
PRE_LAYER0_COMPRESS_STAGE = "dsv41_compress_metadata"
PRE_LAYER0_TAIL_STAGE = "dsv41_tail_metadata"
PRE_LAYER0_ENGRAM_STAGE = "dsv41_engram_hash"

# (stage name, device index) -> persistent stream, and the completion event of
# the most recent launch. One stream per stage so the stages do not serialize
# each other, and one per device for PP/DP ranks that share a process.
_STREAMS: Dict[Tuple[str, int], "torch.npu.Stream"] = {}
_PENDING: Dict[Tuple[str, int], "torch.npu.Event"] = {}


def _capturing() -> bool:
    """Whether a graph is being captured right now, so a stage must not fork.

    ``get_is_capture_mode()`` covers the decode/speculative runners, but the
    breakable prefill runner captures outside it; its recorder is the only
    signal there. The stream query is the belt-and-braces check for any other
    capture path.
    """
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        get_is_capture_mode,
    )

    if get_is_capture_mode():
        return True
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        get_breakable_capture_recorder,
    )

    if get_breakable_capture_recorder() is not None:
        return True
    is_capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    return bool(is_capturing()) if is_capturing is not None else False


def pre_layer0_aux_streams_available(device: torch.device) -> bool:
    """Whether the side-stream helpers can run on ``device`` right now."""
    return is_npu() and device.type == "npu" and not _capturing()


def _key(name: str, device: torch.device) -> Tuple[str, int]:
    index = device.index
    return name, -1 if index is None else int(index)


def _aux_stream(name: str, device: torch.device) -> "torch.npu.Stream":
    """The persistent side stream of ``name`` on ``device`` (created on demand)."""
    key = _key(name, device)
    stream = _STREAMS.get(key)
    if stream is None:
        # Bind the stream to the device the key names: a stream created on the
        # ambient device would break the (name, device) identity the join uses.
        stream = torch.npu.Stream(device=device)
        _STREAMS[key] = stream
    return stream


class AuxStage:
    """Run a metadata stage on a side stream, join it at its consumer.

    ``with AuxStage("tail", device):`` runs the body on the side stream, ordered
    after everything already enqueued on the compute stream.  On exit the stage
    records its completion event and leaves it pending; the consumer calls
    ``join_pending_stage`` at the point it first needs the result.  Nothing here
    synchronizes the host.
    """

    __slots__ = ("name", "device", "_stream", "_ctx")

    def __init__(self, name: str, device: torch.device):
        self.name = name
        self.device = device
        self._stream = None
        self._ctx = None

    def __enter__(self) -> "AuxStage":
        self._stream = _aux_stream(self.name, self.device)
        # The stage reads tensors the compute stream produced (positions,
        # out_cache_loc, the page tables); order it after them.
        self._stream.wait_stream(torch.npu.current_stream())
        self._ctx = torch.npu.stream(self._stream)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self._ctx.__exit__(exc_type, exc, tb)
        finally:
            self._ctx = None
            key = _key(self.name, self.device)
            if exc_type is not None:
                # A failed build leaves no result to consume; do not hand a
                # stale event to the next consumer.
                _PENDING.pop(key, None)
            else:
                event = torch.npu.Event()
                event.record(self._stream)
                _PENDING[key] = event


def join_pending_stage(name: str, device: torch.device) -> bool:
    """Make the compute stream wait for ``name``'s stage; True if it waited.

    ``init_forward_metadata`` launches a stage and ``model.forward`` joins it, so
    the stage object does not travel between them; the pending event is kept per
    (stage, device) instead.  Joining an already-joined or never-launched stage
    is a dictionary miss, which is what makes this safe to call at every
    candidate consumer.
    """
    event = _PENDING.pop(_key(name, device), None)
    if event is None:
        return False
    torch.npu.current_stream().wait_event(event)
    return True


def peek_wait_pending_stage(name: str, device: torch.device) -> bool:
    """Order the current (typically another side) stream after ``name`` without popping its event."""
    event = _PENDING.get(_key(name, device))
    if event is None:
        return False
    torch.npu.current_stream().wait_event(event)
    return True


def optional_aux_stage(
    enabled: bool, name: str, device: torch.device
) -> Optional[AuxStage]:
    """The stage when ``enabled`` and ``device`` supports side streams, else None."""
    if not enabled or not pre_layer0_aux_streams_available(device):
        return None
    return AuxStage(name, device)
