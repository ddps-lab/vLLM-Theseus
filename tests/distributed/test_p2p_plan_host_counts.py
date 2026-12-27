# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_P2P_PLAN_HOST_COUNTS: ``finish_plan_local`` with the send counts copied
behind the plan gives the plan it gives with a synchronous copy."""

import pytest
import torch

from vllm.distributed.device_communicators import p2p_nccl_all2all as p2p

WORLD, TOP_K, NUM_EXPERTS, MAX_TOKENS = 5, 6, 64, 128


def _engine(device: str) -> p2p.P2pAll2AllEngine:
    return p2p.P2pAll2AllEngine(
        group=None,
        rank=WORLD - 1,
        world_size=WORLD,
        num_local_experts=NUM_EXPERTS // (WORLD - 1),
        max_tokens_per_rank=MAX_TOKENS,
        device=device,
    )


def _batches(device: str) -> list[tuple[int, torch.Tensor]]:
    """(slot, ids): slots take turns, some ids are padding, slot 1 goes from
    tokens to none and back."""
    gen = torch.Generator().manual_seed(0)
    return [
        (slot, torch.randint(-1, NUM_EXPERTS, (rows, TOP_K), generator=gen).to(device))
        for slot, rows in [(0, 66), (1, 67), (2, 1), (0, 128), (1, 0), (2, 40), (1, 9)]
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("fused", [False, True])
def test_same_plans_as_the_synchronous_copy(monkeypatch, fused: bool):
    monkeypatch.setattr(p2p, "_PLAN_FUSED", fused)
    batches = _batches("cuda")
    plans: dict[bool, list] = {}
    for on in (False, True):
        monkeypatch.setattr(p2p, "_PLAN_HOST_COUNTS", on)
        engine = _engine("cuda")
        plans[on] = []
        # Two slots' plans are begun before the first one is finished.
        for first, second in zip(batches, batches[1:]):
            pending = [engine.begin_plan(ids, slot) for slot, ids in (first, second)]
            for (_, ids), p in zip((first, second), pending):
                assert (p.counts_landed is not None) == (on and len(ids) > 0)
                plans[on].append(engine.finish_plan_local(p))
    assert len(plans[True]) == 2 * (len(batches) - 1)
    for a, b in zip(plans[False], plans[True]):
        assert (a.slot, a.num_tokens, a.seq) == (b.slot, b.num_tokens, b.seq)
        assert (a.send_counts, a.num_send) == (b.send_counts, b.num_send)
        assert all(type(n) is int for n in b.send_counts)
        assert b.recv_counts is None and b.num_recv is None
        assert torch.equal(a.perm, b.perm)


def test_nothing_changes_on_cpu(monkeypatch):
    monkeypatch.setattr(p2p, "_PLAN_HOST_COUNTS", True)
    engine = _engine("cpu")
    (slot, ids), *_ = _batches("cpu")
    pending = engine.begin_plan(ids, slot)
    assert pending.counts_landed is None
    plan = engine.finish_plan_local(pending)
    ranks = torch.div(ids, engine.num_local_experts, rounding_mode="floor")
    assert plan.send_counts == [
        int((ranks == r).any(dim=1).sum()) for r in range(WORLD)
    ]
