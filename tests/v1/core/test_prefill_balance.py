# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill balancing across DP ranks: VLLM_PREFILL_THROTTLE (prompt token cap
per step) and VLLM_DP_PREFILL_WAIT (defer prompt tokens until every DP rank can
run them)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.core.sched import scheduler as sched_mod
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler


def _advance(scheduler, output):
    """Feed back an output: a sampled token for every request whose prompt is
    done, none for a request still in its prompt."""
    req_ids = list(output.num_scheduled_tokens)
    sampled = []
    for rid in req_ids:
        r = scheduler.requests[rid]
        sampled.append([] if r.num_computed_tokens < r.num_tokens else [0])
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


@pytest.fixture
def throttle(monkeypatch):
    def set_(on=True, t=8.0, min_p=32, max_p=0, kv=0.05):
        monkeypatch.setattr(sched_mod, "_PREFILL_THROTTLE", on)
        monkeypatch.setattr(sched_mod, "_THROTTLE_T", t)
        monkeypatch.setattr(sched_mod, "_THROTTLE_MIN", min_p)
        monkeypatch.setattr(sched_mod, "_THROTTLE_MAX", max_p)
        monkeypatch.setattr(sched_mod, "_THROTTLE_KV", kv)

    return set_


def test_off_is_unchanged(throttle):
    throttle(on=False)
    scheduler = create_scheduler(max_num_batched_tokens=256, num_blocks=1000)
    (req,) = create_requests(1, num_tokens=600, req_ids=["a"])
    scheduler.add_request(req)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"a": 256}


def test_cap_follows_pending_prompt_tokens(throttle):
    throttle(t=8.0, min_p=32)
    scheduler = create_scheduler(max_num_batched_tokens=256, num_blocks=1000)
    (req,) = create_requests(1, num_tokens=600, req_ids=["a"])
    scheduler.add_request(req)
    # WP 600 / T 8 = 75, below the KV term (free cache) and above MinP.
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"a": 75}
    _advance(scheduler, out)
    # The partially prefilled rest (525) is still pending: ceil(525 / 8) = 66.
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"a": 66}


def test_cap_floor_and_split_across_requests(throttle):
    throttle(t=8.0, min_p=32)
    scheduler = create_scheduler(max_num_batched_tokens=256, num_blocks=1000)
    reqs = create_requests(3, num_tokens=40, req_ids=["a", "b", "c"])
    for r in reqs:
        scheduler.add_request(r)
    # WP 120 / 8 = 15 < MinP 32: 32 prompt tokens, first request then 0 left.
    out = scheduler.schedule()
    assert sum(out.num_scheduled_tokens.values()) == 32
    assert out.num_scheduled_tokens == {"a": 32}


def test_decodes_are_not_capped(throttle):
    throttle(on=False)
    scheduler = create_scheduler(max_num_batched_tokens=256, num_blocks=1000)
    decodes = create_requests(4, num_tokens=8, req_ids=["d0", "d1", "d2", "d3"])
    for r in decodes:
        scheduler.add_request(r)
    _advance(scheduler, scheduler.schedule())
    throttle(t=8.0, min_p=32)
    (big,) = create_requests(1, num_tokens=800, req_ids=["p"])
    scheduler.add_request(big)
    out = scheduler.schedule()
    assert all(out.num_scheduled_tokens[f"d{i}"] == 1 for i in range(4))
    assert out.num_scheduled_tokens["p"] == 100  # 800 / 8


def test_no_new_request_while_kv_is_short(throttle):
    throttle(t=8.0, min_p=32, kv=0.5)
    # 16 usable blocks of 16 tokens; a 200-token prompt takes 13 of them.
    scheduler = create_scheduler(
        max_num_batched_tokens=256, num_blocks=17, block_size=16
    )
    (a,) = create_requests(1, num_tokens=200, req_ids=["a"])
    scheduler.add_request(a)
    out = scheduler.schedule()
    assert "a" in out.num_scheduled_tokens
    _advance(scheduler, out)
    (b,) = create_requests(1, num_tokens=40, req_ids=["b"])
    scheduler.add_request(b)
    out = scheduler.schedule()
    # Free fraction is below 0.5: "b" waits, "a" keeps prefilling.
    assert "b" not in out.num_scheduled_tokens
    assert b.status == RequestStatus.WAITING
    assert "a" in out.num_scheduled_tokens


def test_dp_prefill_wait_defers_prompt_tokens_only(throttle):
    throttle(on=False)
    scheduler = create_scheduler(max_num_batched_tokens=256, num_blocks=1000)
    (d,) = create_requests(1, num_tokens=8, req_ids=["d"])
    (c,) = create_requests(1, num_tokens=600, req_ids=["c"])
    scheduler.add_request(d)
    scheduler.add_request(c)
    out = scheduler.schedule()  # d whole, c's first chunk
    assert out.num_scheduled_tokens == {"d": 8, "c": 248}
    _advance(scheduler, out)
    (w,) = create_requests(1, num_tokens=40, req_ids=["w"])
    scheduler.add_request(w)
    scheduler.dp_prefill_wait = True
    out = scheduler.schedule()
    # The decode runs; c's next chunk and the new request wait.
    assert out.num_scheduled_tokens == {"d": 1}
    assert w.status == RequestStatus.WAITING
    _advance(scheduler, out)
    scheduler.dp_prefill_wait = False
    out = scheduler.schedule()
    assert out.num_scheduled_tokens["c"] == 255
    assert "w" not in out.num_scheduled_tokens  # budget used up by d and c


def test_prefill_ready(throttle):
    throttle(on=False)
    scheduler = create_scheduler(
        max_num_seqs=2, max_num_batched_tokens=256, num_blocks=40, block_size=16
    )
    assert not scheduler.prefill_ready()
    (a,) = create_requests(1, num_tokens=600, req_ids=["a"])
    scheduler.add_request(a)
    assert scheduler.prefill_ready()  # waiting, fits (38 blocks needed, 39 free)
    out = scheduler.schedule()
    _advance(scheduler, out)
    assert a.is_prefill_chunk and scheduler.prefill_ready()  # chunk in progress
    for _ in range(2):
        _advance(scheduler, scheduler.schedule())
    assert not a.is_prefill_chunk
    (b,) = create_requests(1, num_tokens=100, req_ids=["b"])
    scheduler.add_request(b)
    # 100 tokens need 7 blocks; "a" holds 38 or 39 of the 39.
    assert not scheduler.prefill_ready()


def test_prefill_ready_respects_max_num_seqs(throttle):
    throttle(on=False)
    scheduler = create_scheduler(
        max_num_seqs=1, max_num_batched_tokens=256, num_blocks=1000
    )
    (a,) = create_requests(1, num_tokens=8, req_ids=["a"])
    scheduler.add_request(a)
    _advance(scheduler, scheduler.schedule())
    (b,) = create_requests(1, num_tokens=8, req_ids=["b"])
    scheduler.add_request(b)
    assert not scheduler.prefill_ready()


def _engine(wait_steps, all_ready, local_ready):
    from vllm.v1.engine.core import DPEngineCoreProc

    sched = SimpleNamespace(prefill_ready=lambda: local_ready, dp_prefill_wait=False)
    fake = SimpleNamespace(
        prefill_wait_steps=wait_steps,
        prefill_all_ready=all_ready,
        prefill_waited=0,
        scheduler=sched,
        prefill_schedule_interval=1,
        step_counter=0,
    )
    return DPEngineCoreProc, fake


def test_engine_wait_counts_and_times_out():
    cls, fake = _engine(wait_steps=3, all_ready=False, local_ready=True)
    seen = []
    for _ in range(9):
        assert cls._should_throttle_prefills(fake) is False
        seen.append(fake.scheduler.dp_prefill_wait)
    # Waits 3 steps, runs prompt tokens on the 4th, then waits again.
    assert seen == [True, True, True, False] * 2 + [True]


@pytest.mark.parametrize(
    "all_ready,local_ready", [(True, True), (False, False), (True, False)]
)
def test_engine_no_wait(all_ready, local_ready):
    cls, fake = _engine(wait_steps=50, all_ready=all_ready, local_ready=local_ready)
    cls._should_throttle_prefills(fake)
    assert fake.scheduler.dp_prefill_wait is False and fake.prefill_waited == 0


def test_engine_off_leaves_scheduler_alone():
    cls, fake = _engine(wait_steps=0, all_ready=False, local_ready=True)
    cls._should_throttle_prefills(fake)
    assert fake.scheduler.dp_prefill_wait is False


@pytest.mark.parametrize("total,size,expect", [(2, 2, True), (1, 2, False)])
def test_sync_prefill_ready(monkeypatch, total, size, expect):
    from vllm.v1.engine.core import DPEngineCoreProc

    def fake_all_reduce(t, group=None):
        t.fill_(total)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    fake = SimpleNamespace(
        scheduler=SimpleNamespace(prefill_ready=lambda: True),
        dp_group=SimpleNamespace(size=lambda: size),
        prefill_all_ready=None,
    )
    DPEngineCoreProc._sync_prefill_ready(fake)
    assert fake.prefill_all_ready is expect
