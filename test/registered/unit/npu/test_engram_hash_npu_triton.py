"""Bit-exactness of the Ascend Engram hash kernel against the torch path.

``dsv41_engram_triton`` re-derives the n-gram window and the prime/XOR hash with
a different reduction shape than the CUDA kernel (static unroll instead of
axis-1 ``cumsum``/``xor_sum``), so the contract is integer equality, not a
tolerance: ``hash_ids`` are rows of an embedding table, and one off-by-one reads
a different row.

The oracle is ``EngramHasher._torch_hash_ids`` -- the code path the kernel
replaces -- driven through the same per-mode adapters ``EngramHasher.forward``
builds, so a case only passes if both agree on the request row, the offset
inside the run, the history column and the blocked prefix.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-a-test-npu")

from sglang.kernels.ops.embeddings.engram_hash import (
    MODE_DECODE,
    MODE_EXTEND,
    MODE_VERIFY,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv41_engram_triton import (
    engram_hash_ids_npu,
)
from sglang.srt.layers.engram import MM_PAD_SHIFT_VALUE, EngramHasher


class EngramHashNpuTritonTest(unittest.TestCase):
    def setUp(self):
        torch.npu.set_device(0)
        self._dev = torch.device("npu:0")

    # -- fixtures ---------------------------------------------------------
    def _hasher(self, *, n=4, layers=2, heads=4, vocab=4096, slots=6, image=False):
        hasher = EngramHasher.__new__(EngramHasher)
        # The hasher is used as a value holder here: run the real nn.Module
        # initializer so attribute assignment goes through the normal path.
        torch.nn.Module.__init__(hasher)
        hasher.max_ngram_size = n
        hasher.pad_id = 0
        hasher.image_token_id = 3 if image else None
        hasher._cpu_hash_params = None
        generator = torch.Generator().manual_seed(0)
        hasher.token_map = torch.randint(
            0, 1 << 20, (vocab,), generator=generator, dtype=torch.int64
        ).to(self._dev)
        # Multipliers are odd and small enough that token_id * mult stays exact.
        odd = torch.randint(0, 1 << 20, (layers, n), generator=generator)
        hasher.multipliers = (odd * 2 + 1).to(self._dev)
        primes = torch.tensor(
            [1000003, 1000033, 1000037, 1000039, 1000081, 1000099, 1000117, 1000121],
            dtype=torch.int64,
        )
        pick = torch.randint(0, primes.numel(), (layers, n - 1, heads), generator=generator)
        hasher.primes = primes[pick].to(self._dev)
        hasher.offsets = torch.randint(
            0, 4096, (layers, (n - 1) * heads), generator=generator, dtype=torch.int64
        ).to(self._dev)
        hasher.history = torch.randint(
            0, vocab, (slots, n - 1), generator=generator, dtype=torch.int32
        ).to(self._dev)
        hasher.pad_row = slots - 1
        return hasher

    def _compare(self, hasher, *, input_ids, positions, kmode, history_ref, kwargs):
        """Run both paths and require identical hash ids and windows."""
        ref_ids, ref_tokens = hasher._torch_hash_ids(
            input_ids,
            positions,
            kmode,
            history_ref,
            kwargs["num_real"],
            kwargs["block"],
            kwargs["row"],
            kwargs["starts"],
        )
        got_ids, got_tokens = engram_hash_ids_npu(
            input_ids,
            positions,
            mode=kmode,
            history=kwargs["history"],
            token_map=hasher.token_map,
            multipliers=hasher.multipliers,
            primes=hasher.primes,
            offsets=hasher.offsets,
            pad_id=hasher.pad_id,
            num_real=kwargs["num_real"],
            req_slots=kwargs["req_slots"],
            block=kwargs["block"],
            row=kwargs["row"],
            starts=kwargs["starts"],
            image_token_id=hasher.image_token_id,
            mm_pad_shift=MM_PAD_SHIFT_VALUE,
            extend_bs=kwargs.get("extend_bs", 0),
        )
        self.assertEqual(got_ids.shape, ref_ids.shape)
        self.assertTrue(
            torch.equal(got_ids, ref_ids),
            "hash ids differ from the torch reference",
        )
        self.assertTrue(
            torch.equal(got_tokens, ref_tokens.to(torch.int32)),
            "predecessor windows differ from the torch reference",
        )
        return got_ids

    # -- cases ------------------------------------------------------------
    def test_decode_two_requests(self):
        hasher = self._hasher()
        req_slots = torch.tensor([2, 5], dtype=torch.int64, device=self._dev)
        input_ids = torch.tensor([11, 12, 13, 14], dtype=torch.int64, device=self._dev)
        positions = torch.tensor([40, 41, 7, 8], dtype=torch.int64, device=self._dev)
        self._compare(
            hasher,
            input_ids=input_ids,
            positions=positions,
            kmode=MODE_DECODE,
            history_ref=hasher.history[req_slots],
            kwargs=dict(
                history=hasher.history,
                req_slots=req_slots,
                num_real=4,
                block=1,
                row=None,
                starts=None,
            ),
        )

    def test_extend_with_prefix_history(self):
        # Two requests, the second starting from a non-zero prefix so its first
        # tokens read the request's history instead of an earlier batch token.
        hasher = self._hasher()
        req_slots = torch.tensor([0, 4], dtype=torch.int64, device=self._dev)
        lens = [3, 5]
        input_ids = torch.arange(100, 108, dtype=torch.int64, device=self._dev)
        positions = torch.cat(
            [
                torch.arange(20, 23, device=self._dev),
                torch.arange(60, 65, device=self._dev),
            ]
        ).to(torch.int64)
        starts = torch.tensor([0, 3], dtype=torch.int64, device=self._dev)
        row = torch.repeat_interleave(
            torch.arange(2, device=self._dev),
            torch.tensor(lens, device=self._dev),
            output_size=sum(lens),
        )
        self._compare(
            hasher,
            input_ids=input_ids,
            positions=positions,
            kmode=MODE_EXTEND,
            history_ref=hasher.history[req_slots],
            kwargs=dict(
                history=hasher.history,
                req_slots=req_slots,
                num_real=sum(lens),
                block=1,
                row=row,
                starts=starts,
            ),
        )

    def test_extend_with_scheduler_history(self):
        # ``forward_batch.engram_history`` replaces the slot-indirect rows: the
        # kernel must read `history[row]`, not `history[req_slots[row]]`.
        hasher = self._hasher()
        req_slots = torch.tensor([1, 3], dtype=torch.int64, device=self._dev)
        supplied = torch.randint(
            0,
            hasher.token_map.numel(),
            (2, hasher.max_ngram_size - 1),
            dtype=torch.int32,
            device=self._dev,
        )
        input_ids = torch.arange(200, 206, dtype=torch.int64, device=self._dev)
        positions = torch.tensor([5, 6, 7, 90, 91, 92], dtype=torch.int64, device=self._dev)
        starts = torch.tensor([0, 3], dtype=torch.int64, device=self._dev)
        row = torch.repeat_interleave(
            torch.tensor([0, 1], device=self._dev),
            torch.tensor([3, 3], device=self._dev),
            output_size=6,
        )
        self._compare(
            hasher,
            input_ids=input_ids,
            positions=positions,
            kmode=MODE_EXTEND,
            history_ref=supplied,
            kwargs=dict(
                history=supplied,
                req_slots=None,
                num_real=6,
                block=1,
                row=row,
                starts=starts,
            ),
        )

    def test_target_verify_equal_blocks(self):
        hasher = self._hasher()
        req_slots = torch.tensor([0, 3, 5], dtype=torch.int64, device=self._dev)
        input_ids = torch.arange(300, 312, dtype=torch.int64, device=self._dev)
        positions = torch.tensor(
            [10, 11, 12, 13, 50, 51, 52, 53, 7, 8, 9, 10],
            dtype=torch.int64,
            device=self._dev,
        )
        self._compare(
            hasher,
            input_ids=input_ids,
            positions=positions,
            kmode=MODE_VERIFY,
            history_ref=hasher.history[req_slots],
            kwargs=dict(
                history=hasher.history,
                req_slots=req_slots,
                num_real=12,
                block=4,
                row=None,
                starts=None,
            ),
        )

    def test_packed_verify_resolves_rows_by_search(self):
        # Packed (compact) verify has no per-token request tensor: the kernel
        # resolves the row with an upper-bound search over the query offsets,
        # which is also what makes adjacent starts from zero-length requests
        # land on the right row. Exercise a zero-length request at both ends
        # and one in the middle.
        hasher = self._hasher()
        req_slots = torch.tensor([4, 1, 3, 5], dtype=torch.int64, device=self._dev)
        lens = [0, 3, 0, 4]
        # `qo_indptr_device[:-1]`: one start per request, adjacent for the
        # zero-length ones.
        qo_indptr = torch.tensor([0, 0, 3, 3], dtype=torch.int64, device=self._dev)
        num_real = sum(lens)
        input_ids = torch.arange(400, 400 + num_real, dtype=torch.int64, device=self._dev)
        positions = torch.tensor(
            [50, 51, 52, 90, 91, 92, 93], dtype=torch.int64, device=self._dev
        )
        self._compare(
            hasher,
            input_ids=input_ids,
            positions=positions,
            kmode=MODE_EXTEND,
            history_ref=hasher.history[req_slots],
            kwargs=dict(
                history=hasher.history,
                req_slots=req_slots,
                num_real=num_real,
                block=1,
                row=None,
                starts=qo_indptr,
                extend_bs=len(lens),
            ),
        )

    def test_image_token_blocks_older_shifts(self):
        # Once a shift is the multimodal image token, every older shift of that
        # token becomes PAD -- the propagation the CUDA kernel gets from cumsum
        # along the n-gram axis and this kernel from the carried prefix.
        #
        # The image token here is ``hasher.image_token_id`` itself rather than a
        # MM_PAD_SHIFT_VALUE-shifted id: ``compute_engram_hash_ids`` gathers
        # ``token_map[tokens]`` before masking, and a shifted id is not a row of
        # the compressed map (the kernel clamps that index; the torch oracle
        # would read past it, which makes it unusable as a comparison target).
        hasher = self._hasher(image=True)
        image = int(hasher.image_token_id)
        req_slots = torch.tensor([2], dtype=torch.int64, device=self._dev)
        input_ids = torch.tensor(
            [7, image, 9, 10, 11], dtype=torch.int64, device=self._dev
        )
        positions = torch.arange(30, 35, dtype=torch.int64, device=self._dev)
        starts = torch.tensor([0], dtype=torch.int64, device=self._dev)
        row = torch.zeros(5, dtype=torch.int64, device=self._dev)
        self._compare(
            hasher,
            input_ids=input_ids,
            positions=positions,
            kmode=MODE_EXTEND,
            history_ref=hasher.history[req_slots],
            kwargs=dict(
                history=hasher.history,
                req_slots=req_slots,
                num_real=5,
                block=1,
                row=row,
                starts=starts,
            ),
        )

    def test_graph_padding_rows_are_blocked(self):
        # Rows past num_real are CUDA-graph padding: they must hash as fully
        # blocked windows (pad_id everywhere) and never leak a live token.
        hasher = self._hasher()
        req_slots = torch.tensor([1], dtype=torch.int64, device=self._dev)
        input_ids = torch.tensor([21, 22, 23, 24], dtype=torch.int64, device=self._dev)
        positions = torch.tensor([100, 101, 0, 0], dtype=torch.int64, device=self._dev)
        starts = torch.tensor([0], dtype=torch.int64, device=self._dev)
        row = torch.zeros(2, dtype=torch.int64, device=self._dev)
        self._compare(
            hasher,
            input_ids=input_ids,
            positions=positions,
            kmode=MODE_EXTEND,
            history_ref=hasher.history[req_slots],
            kwargs=dict(
                history=hasher.history,
                req_slots=req_slots,
                num_real=2,
                block=1,
                row=row,
                starts=starts,
            ),
        )

    def test_history_commit_stays_bit_exact(self):
        # The kernel returns the windows and the caller commits them, so a
        # commit driven from the kernel's windows must land the same rows the
        # torch path wrote.
        hasher = self._hasher()
        req_slots = torch.tensor([0, 2], dtype=torch.int64, device=self._dev)
        input_ids = torch.tensor([31, 32, 33, 34], dtype=torch.int64, device=self._dev)
        positions = torch.tensor([70, 71, 5, 6], dtype=torch.int64, device=self._dev)
        ref_ids, ref_tokens = hasher._torch_hash_ids(
            input_ids,
            positions,
            MODE_DECODE,
            hasher.history[req_slots],
            4,
            1,
            None,
            None,
        )
        got_ids, got_tokens = engram_hash_ids_npu(
            input_ids,
            positions,
            mode=MODE_DECODE,
            history=hasher.history,
            token_map=hasher.token_map,
            multipliers=hasher.multipliers,
            primes=hasher.primes,
            offsets=hasher.offsets,
            pad_id=hasher.pad_id,
            num_real=4,
            req_slots=req_slots,
            block=1,
            row=None,
            starts=None,
            image_token_id=hasher.image_token_id,
            mm_pad_shift=MM_PAD_SHIFT_VALUE,
        )
        n = hasher.max_ngram_size
        want = hasher.history.clone()
        want.index_copy_(
            0, req_slots, ref_tokens[:, : n - 1].flip(-1).to(want.dtype)
        )
        got = hasher.history.clone()
        got.index_copy_(0, req_slots, got_tokens[:, : n - 1].flip(-1).to(got.dtype))
        self.assertTrue(torch.equal(got, want), "committed history differs")
        self.assertTrue(torch.equal(got_ids, ref_ids))


if __name__ == "__main__":
    unittest.main()
