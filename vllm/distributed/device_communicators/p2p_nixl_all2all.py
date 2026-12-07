# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[theseus p2p_nixl] Point-to-point MoE all2all with the rows carried by NIXL.

``P2pNixlAll2AllEngine`` keeps the plan of ``P2pAll2AllEngine`` (which ranks
every token visits, in destination order), the fixed-size launch bookkeeping
and the fp32 accumulation of the returned partials, and replaces the two data
movements, ``dispatch`` and ``combine_send``, and the count exchange: instead of
``all_to_all_single`` (NCCL kernels that hold the GPU until the peer's kernel
has moved its share) the rows travel as one-sided NIXL WRITEs into the
peer's pre-registered receive regions, followed by a notification. The GPU
runs no kernel while the rows are in flight; the wait is a host-side poll.

Layout: every rank registers, per received tensor (hidden, ids, weights,
...), one region of ``num_slots * world_size * R`` rows (``R =
max_tokens_per_rank``, one slot per micro-batch) for dispatch and one for
the partial sums coming back (combine), plus a send buffer of the same size
(NIXL moves data only between registered memory, so the packed rows are
staged there before the WRITE). Both are pinned host memory (host staging,
below). Rank ``s`` writes its share of slot ``u``
for rank ``d`` into rows ``[(u * world_size + s) * R, +R)`` of ``d``'s
regions; a token visits a rank at most once, so a share never exceeds ``R``
rows. The receive is then gathered (source-major, like the NCCL engine)
into the slot's gather buffer, so the prepare / finalize code and the
fixed-size launch are unchanged.

Posting and waiting are separate, so a micro-batch can hand the CPU away
while its rows are in flight (``deferred_receive``): ``dispatch`` and
``combine_send`` stage, WRITE and return at once; ``dispatch_wait`` and
``combine_accumulate`` poll for the notifications and gather. Every host
wait also drives the posted WRITEs to completion, because NIXL sends the
notification of a WRITE only when its state is checked after it finished.

The regions are registered at construction, before the agent metadata is
exchanged: NIXL's agent metadata carries the registered memory, and a peer
can only WRITE into memory it learnt about that way (registering later would
leave the peers with no backend able to reach the region). The tensor shapes
are therefore given to the constructor (hidden size, top-k, dtypes) and an
unexpected shape at dispatch is an error.

No count exchange: every dispatch notification carries its row count,
``d<seq>:<rows>``, and a rank sends one to every peer on every dispatch (a
bare notification, without a WRITE, when it has no rows for that peer). The
receiver learns what each peer sent when its rows have arrived, so no rank
waits for the others before sending. The plan sequence number advances
identically on every rank (one plan per layer and micro-batch). A combine
notification is ``c<seq>``: each rank knows how many partial sums come back
(the rows it sent).

A slot's region is safe to rewrite without a barrier: a rank sends the next
rows of a slot to a peer only after the partial sums of the previous rows it
sent that peer have come back, which the peer posts after its gather of those
rows has run (``_post`` waits for the stream first). Where a rank sent a peer
no rows, that peer had nothing to gather from its region.

Host staging: the regions and send buffers are pinned host memory, and the
engine itself moves the rows between them and the GPU with asynchronous
copies on the current stream (packed rows and partial sums GPU -> host
before the WRITE, received rows host -> GPU in the gather), so UCX only
sends host memory over TCP and makes no CUDA calls. With GPU memory
registered instead, UCX copies between the GPU and its TCP buffers itself,
with a synchronous CUDA copy inside ``transfer()``; in the AFD connector,
which has the same layout, one of those copies was seen never to return.

The NIXL agent runs NIXL's progress thread (NIXL's default).

Combine posting (``VLLM_P2P_NIXL_DEFER_COMBINE``, on by default, as the AFD
connector's FFN does): ``combine_send`` copies the partial sums into the
pinned send buffer and returns at once; the WRITEs are posted from the polling
loops as soon as that copy (so the experts) has run, so the micro-batch
thread does not wait for the experts before it moves on. Off: it waits and
posts in ``combine_send``. ``VLLM_P2P_NIXL_SERIAL_WRITES=1`` keeps at most one
WRITE in flight per peer, like the AFD connector's ``AFD_NIXL_SERIAL_WRITES``
(see the setting). ``VLLM_P2P_NIXL_EAGER_NOTIF=1`` sends a WRITE's
notification right after the WRITE is posted (see the setting).
``VLLM_P2P_NIXL_SEND_THREAD=1`` posts the dispatch and combine WRITEs from a
send thread instead (see the setting).

[theseus p2p_delta] Delta dispatch (``delta_row_bytes`` > 0, driven by
``prepare_finalize/p2p_delta.py``): the hidden region is replaced by a byte
region of ``delta_row_bytes`` per row (the widest row format of
``p2p_delta.py``) and a word region (one int32 per row). A rank packs its
rows for a peer back to back at their own sizes, WRITEs them to the start of
its share and notifies ``d<seq>:<rows>:<bytes>``. The rows a rank sends
itself never leave the GPU: the prepare/finalize puts them after the
received rows, and their partial sums are copied into their dispatch place
before the peers' ones are gathered around them. With combine compression
(``combine_row_bytes`` > 0) the peers' partial sums travel as byte rows (a
``cbytes`` region) that the prepare/finalize rebuilds.

Same principle as afd-plugin's ``NixlRoutedAFDConnector`` (the AFD one-hop
NIXL connector), written here because the EP all2all lives in vLLM and
cannot import the plugin. Limitation: unquantized rows only (no fp8 wire).
"""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import struct
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.distributed as dist

from . import link_pacer
from .p2p_nccl_all2all import (
    P2pAll2AllEngine,
    P2pAll2AllPendingPlan,
    P2pAll2AllPlan,
    _current_stream,
)

logger = logging.getLogger(__name__)

NIXL_BACKEND = "UCX"
# A stalled peer surfaces as an error instead of a hang (same as the AFD
# connector's NCCL groups).
TRANSFER_TIMEOUT_S = 120.0
# NIXL memory type of the regions and send buffers: pinned host memory, device
# id 0 (see "Host staging" in the module docstring).
NIXL_MEM_TYPE = "DRAM"
# VLLM_P2P_NIXL_SERIAL_WRITES=1: keep at most one WRITE in flight per peer
# (the AFD connector's AFD_NIXL_SERIAL_WRITES). NIXL sends the notification of
# a WRITE only after a flush of the endpoint that follows its rows, so with
# several WRITEs to one peer in flight (the micro-batches' dispatch and
# combine) the notification of the first waits behind the rows of the later
# ones. With this on, a WRITE to a peer that still has one in flight is queued
# and posted from the polling loops once that one is seen complete. Unset or
# 0: every WRITE is posted at once.
_SERIAL_WRITES = os.environ.get("VLLM_P2P_NIXL_SERIAL_WRITES", "0") == "1"
# VLLM_P2P_NIXL_EAGER_NOTIF=1: post a WRITE without a notification and send
# the notification with send_notif right after it (the AFD connector's
# AFD_NIXL_EAGER_NOTIF). A notification that goes with the WRITE leaves only
# after the flush that follows the rows has completed; over UCX's TCP
# transport that flush waits for the peer to acknowledge every row, the
# acknowledgement queues behind what the peer is sending to this rank, and
# the notification also waits until this rank checks the WRITE's state. The
# rows and the notification travel on the one UCX endpoint to the peer in the
# order they were posted (checked over loopback with NIXL 1.3.1 and UCX 1.21;
# UCX does not document it, so check it again on a new transport). The WRITE
# is still checked until complete before its send buffer is reused. Unset or
# 0: the notification goes with the WRITE.
_EAGER_NOTIF = os.environ.get("VLLM_P2P_NIXL_EAGER_NOTIF", "0") == "1"

# VLLM_P2P_NIXL_WAITLOG=<path prefix>: every _wait_until call appends (start, duration,
# kind) to <prefix>.<pid>.bin as three little-endian int64 (wall-clock ns, ns,
# index into <prefix>.<pid>.kinds), one os.write per wait. It gives the time
# spent waiting on the peers for every step without a profiler.
_WAITLOG_PATH = os.environ.get("VLLM_P2P_NIXL_WAITLOG", "")


class _WaitLog:
    def __init__(self, prefix: str) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        self._fd = os.open(f"{prefix}.{os.getpid()}.bin", flags, 0o644)
        self._kinds_fd = os.open(f"{prefix}.{os.getpid()}.kinds", flags, 0o644)
        self._kinds: dict[str, int] = {}
        self._lock = threading.Lock()
        self._offset = time.time_ns() - time.monotonic_ns()

    def add(self, start_ns: int, what: str) -> None:
        duration = time.monotonic_ns() - start_ns
        name = what.split(" ", 1)[0]
        kind = self._kinds.get(name)
        if kind is None:
            with self._lock:
                kind = self._kinds.get(name)
                if kind is None:
                    kind = self._kinds[name] = len(self._kinds)
                    os.write(self._kinds_fd, f"{kind}\t{name}\n".encode())
        os.write(self._fd, struct.pack("<qqq", start_ns + self._offset, duration, kind))


_waitlog: _WaitLog | None = None


def _waitlog_add(start_ns: int, what: str) -> None:
    global _waitlog
    if _waitlog is None:
        _waitlog = _WaitLog(_WAITLOG_PATH)
    _waitlog.add(start_ns, what)


# VLLM_P2P_NIXL_DEFER_COMBINE (default 1): post the combine WRITEs from the
# polling loops once the partial sums are staged (see the module docstring);
# 0: wait for them and post in combine_send.
_DEFER_COMBINE = os.environ.get("VLLM_P2P_NIXL_DEFER_COMBINE", "1") != "0"
# VLLM_P2P_NIXL_SEND_THREAD=1: post the dispatch and combine WRITEs from a send
# thread. The micro-batch thread records an event after the rows are copied
# into the pinned send buffers and hands the WRITEs over; the thread waits for
# the event (blocking sync, so it sleeps) and posts them at once. Over TCP,
# transfer() copies the rows into the socket on the calling thread and
# releases the GIL meanwhile, so the micro-batch thread goes on with its
# kernels instead of waiting for the packing and doing the copy. The agent
# and the WRITE bookkeeping are guarded by one lock. While a job is pending,
# the polling loops let go of the GIL on every pass: they never release it
# otherwise, so the thread would wait the switch interval (5 ms) to get it
# back after the event and after transfer(). Unset or 0: the micro-batch
# thread posts (VLLM_P2P_NIXL_DEFER_COMBINE for the combines).
_SEND_THREAD = os.environ.get("VLLM_P2P_NIXL_SEND_THREAD", "0") == "1"
# VLLM_P2P_NIXL_HOST_GATHER=0: every rank's share of a receive region goes to
# the GPU with a copy of its own (the behaviour before this setting: regions x
# ranks copies per receive). Unset or 1: when the shares of a region are
# small, they are joined in a pinned host block first and go to the GPU in
# one copy. What a copy call costs on the host does not depend on its size,
# so joining pays as long as the host copy of the bytes is cheaper than the
# calls it saves. A join costs about what _HOST_GATHER_JOIN_COPIES copy calls
# cost, plus the host copy of the bytes: shares are joined when there are
# more of them than that and they hold at most _HOST_GATHER_BYTES_PER_COPY
# bytes per call saved beyond it (decided per region and receive from the
# sizes that came with the notifications, so the same code serves any number
# of ranks and any row size; few or large shares keep their direct copies).
# Same bytes on the GPU either way. The AFD connector's AFD_NIXL_HOST_GATHER
# does the same.
_HOST_GATHER = os.environ.get("VLLM_P2P_NIXL_HOST_GATHER", "1") != "0"
_HOST_GATHER_BYTES_PER_COPY = 64 * 1024
_HOST_GATHER_JOIN_COPIES = 3
# Send thread: pause between looks at a region's previous gather.
SEND_POLL_S = 50e-6
# States of a NIXL transfer, and the one reported for a queued WRITE.
XFER_IN_FLIGHT = "PROC"
XFER_DONE = "DONE"
XFER_FAILED = "ERR"
XFER_QUEUED = "QUEUED"


# [theseus p2p_nixl] Prefix of the software link limit's settings (link_pacer).
PACE_ENV_PREFIX = "VLLM_P2P_NIXL"


def _agent_name(rank: int) -> str:
    return f"p2p-nixl-{rank}"


def _profiling() -> bool:
    """Whether a profiler is recording. A ``record_function`` range costs
    several microseconds of host time even when none is, so the ranges of
    this module are opened only while one records."""
    return torch.autograd.profiler._is_profiler_enabled


def _profile_range(name: str) -> contextlib.AbstractContextManager:
    """``record_function(name)`` while a profiler records, else nothing."""
    if _profiling():
        return torch.profiler.record_function(name)
    return contextlib.nullcontext()


def _mark(name: str) -> None:
    """A point in time in profiler traces: a range of zero length."""
    if _profiling():
        with torch.profiler.record_function(name):
            pass


@dataclass(frozen=True)
class _PendingReceive:
    """Rows WRITTEN to this rank, not yet waited for, and the region keys to
    gather them from. Dispatch: ``notif`` is the prefix ``d<seq>:`` of the
    peers' notifications (they carry the counts) and ``plan`` gets the counts
    once they are in. Combine: the exact ``c<seq>`` and the counts are
    known (``recv_counts``, the rows this rank sent)."""

    notif: bytes
    keys: list[tuple]
    recv_counts: list[int] | None = None
    plan: P2pAll2AllPlan | None = None
    # [theseus p2p_delta] bytes of a compressed combine row (0: plain rows)
    row_bytes: int = 0


@dataclass(frozen=True)
class _QueuedWrite:
    """A WRITE held back while another one to the same peer is in flight
    (``VLLM_P2P_NIXL_SERIAL_WRITES``): the NIXL descriptors of its source and
    destination and the notification the peer gets with it."""

    slot: int
    peer: int
    src: list[tuple[int, int, int]]
    dst: list[tuple[int, int, int]]
    notif: bytes


@dataclass(frozen=True)
class _PendingPost:
    """Combine WRITEs of ``slot`` staged but not yet posted
    (``VLLM_P2P_NIXL_DEFER_COMBINE``): ``post`` runs once ``ready`` holds."""

    slot: int
    ready: Callable[[], bool]
    post: Callable[[], None]


class _HostStaging:
    """A pinned host block in which the shares of several ranks are joined
    before one copy to the GPU. ``unit`` is the size in bytes of one entry
    of the block's first dimension (a row, or a byte of a flat block), and
    ``copied`` the event recorded after the last copy out of the block: the
    block is not written again before that copy has run."""

    __slots__ = ("block", "unit", "copied")

    def __init__(self, block: torch.Tensor) -> None:
        self.block = block
        self.unit = block[0].numel() * block.element_size()
        self.copied: torch.cuda.Event | None = None

    def free(self) -> bool:
        return self.copied is None or self.copied.query()


def _host_staging(share: torch.Tensor, ranks: int, pin: bool) -> _HostStaging | None:
    """The host block for the shares shaped like ``share`` of ``ranks``
    ranks: as many entries as joining can ever pay for (None if none)."""
    unit = share[0].numel() * share.element_size()
    entries = min(
        share.shape[0] * ranks,
        _HOST_GATHER_BYTES_PER_COPY * (ranks - _HOST_GATHER_JOIN_COPIES) // unit,
    )
    if entries <= 0:
        return None
    block = torch.empty(
        (entries, *share.shape[1:]), dtype=share.dtype, device="cpu", pin_memory=pin
    )
    return _HostStaging(block)


def _gather_shares(
    shares: list[torch.Tensor],
    sizes: list[int],
    out: torch.Tensor,
    staging: _HostStaging | None,
) -> int:
    """Copy the first ``sizes[p]`` entries (rows, or bytes of a flat share)
    of every rank's share one after another into the head of ``out`` on the
    current stream, asynchronously like a kernel; returns their sum.

    With ``staging``, more than ``_HOST_GATHER_JOIN_COPIES`` shares that are
    small enough (``_HOST_GATHER_BYTES_PER_COPY`` per copy call saved beyond
    those) are joined in the host block first and take one copy; a block whose
    previous copy has not run yet is left alone and the shares go one by one,
    as without ``staging``."""
    live = [(share, n) for share, n in zip(shares, sizes, strict=True) if n]
    if not live:
        return 0
    total = sum(n for _, n in live)
    saved = len(live) - _HOST_GATHER_JOIN_COPIES
    if (
        staging is not None
        and saved > 0
        and total * staging.unit <= _HOST_GATHER_BYTES_PER_COPY * saved
        and total <= staging.block.shape[0]
        and staging.free()
    ):
        host = staging.block.narrow(0, 0, total)
        torch.cat([share.narrow(0, 0, n) for share, n in live], out=host)
        out.narrow(0, 0, total).copy_(host, non_blocking=True)
        if out.is_cuda:
            if staging.copied is None:
                staging.copied = torch.cuda.Event()
            staging.copied.record(torch.cuda.current_stream(out.device))
        return total
    offset = 0
    for share, n in live:
        out.narrow(0, offset, n).copy_(share.narrow(0, 0, n), non_blocking=True)
        offset += n
    return total


class _SendThread:
    """``VLLM_P2P_NIXL_SEND_THREAD``: posts the WRITEs handed over by
    ``P2pNixlAll2AllEngine._hand_over`` in the order they came."""

    def __init__(self, engine: P2pNixlAll2AllEngine) -> None:
        self.engine = engine
        self.jobs: queue.SimpleQueue = queue.SimpleQueue()
        self.thread = threading.Thread(
            target=self._run, name=f"p2p-nixl-send-{engine.rank}", daemon=True
        )
        self.thread.start()

    def _run(self) -> None:
        engine = self.engine
        if engine.device.type == "cuda":
            torch.cuda.set_device(engine.device)
        while True:
            slot, event, gathered, post = self.jobs.get()
            try:
                with _profile_range(f"p2p_nixl.send_wait[{slot}]"):
                    if event is not None:
                        event.synchronize()
                    if gathered is not None:
                        while not gathered():
                            time.sleep(SEND_POLL_S)
                with _profile_range(f"p2p_nixl.send_post[{slot}]"), engine._lock:
                    post()
            except BaseException as e:  # noqa: BLE001 - re-raised by the waits
                engine._send_error = e
            finally:
                with engine._lock:
                    engine._sending[slot] -= 1
                    if not engine._sending[slot]:
                        del engine._sending[slot]


class P2pNixlAll2AllEngine(P2pAll2AllEngine):
    """``P2pAll2AllEngine`` whose dispatch/combine rows travel as NIXL WRITEs."""

    deferred_receive = True

    def __init__(
        self,
        *args: Any,
        hidden_dim: int,
        top_k: int,
        act_dtype: torch.dtype,
        ids_dtype: torch.dtype = torch.int32,
        weights_dtype: torch.dtype = torch.float32,
        num_slots: int = 1,
        delta_row_bytes: int = 0,  # [theseus p2p_delta]
        combine_row_bytes: int = 0,  # [theseus p2p_delta]
        settings: str = "",  # [theseus p2p_delta]
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        from nixl import nixl_agent, nixl_agent_config  # noqa: PLC0415

        if num_slots < 1:
            raise ValueError("num_slots must be positive")
        self.num_slots = num_slots
        self.agent = nixl_agent(
            _agent_name(self.rank),
            nixl_agent_config(backends=[NIXL_BACKEND], enable_prog_thread=True),
        )
        # (kind, tail, dtype) -> local region of num_slots * world_size * R
        # rows, and the gather buffer of the same size that dispatch returns
        # (fixed-size launch wants one contiguous buffer per slot; the
        # region's shares are R apart).
        self._regions: dict[tuple, torch.Tensor] = {}
        self._gathers: dict[tuple, torch.Tensor] = {}
        # key -> per slot, every rank's share of the region (cut once) as
        # rows and as flat bytes, and the host blocks small shares are joined
        # in (None without VLLM_P2P_NIXL_HOST_GATHER or when joining cannot
        # pay).
        self._shares: dict[tuple, list[list[torch.Tensor]]] = {}
        self._flat_shares: dict[tuple, list[list[torch.Tensor]]] = {}
        self._stagings: dict[tuple, list[_HostStaging | None]] = {}
        self._flat_stagings: dict[tuple, list[_HostStaging | None]] = {}
        # Registered send buffers (same size): the WRITE source must be
        # registered memory as well.
        self._sends: dict[tuple, torch.Tensor] = {}
        # Per dispatch key: the GPU buffer the rows are packed into before
        # they are copied into the pinned send buffer.
        self._packs: dict[tuple, torch.Tensor] = {}
        # (slot, "d" | "c") -> "the last gather out of that slot's regions
        # has run", so the host may overwrite this rank's own share in them.
        self._gathered: dict[tuple[int, str], Callable[[], bool]] = {}
        # Per region key: rank -> (base address, row bytes) of the peers'
        # regions, exchanged over the NCCL group.
        self._peer_regions: dict[tuple, list[tuple[int, int]]] = {}
        self._peer_agents: dict[int, str] = {}
        # slot -> WRITEs not yet seen complete: the NIXL handle of a posted
        # one, a _QueuedWrite for one waiting for its peer.
        self._writes: dict[int, list[Any]] = {}
        # VLLM_P2P_NIXL_SERIAL_WRITES: peer -> handle of its WRITE in flight,
        # and peer -> the WRITEs waiting behind it, in the order issued.
        self._active_write: dict[int, Any] = {}
        self._queued_writes: dict[int, deque[_QueuedWrite]] = {}
        # VLLM_P2P_NIXL_DEFER_COMBINE: combines staged, not yet posted.
        self._pending_posts: list[_PendingPost] = []
        # VLLM_P2P_NIXL_SEND_THREAD: the thread (started on first use), slot ->
        # posts handed to it and not yet done, and an error it hit. The lock
        # guards the agent and the WRITE bookkeeping above.
        self._lock = threading.RLock()
        self._sender: _SendThread | None = None
        self._sending: dict[int, int] = {}
        self._send_error: BaseException | None = None
        self._notifs: dict[str, list[bytes]] = {}
        # (slot, "d" | "c") -> rows in flight towards this rank.
        self._pending: dict[tuple[int, str], _PendingReceive] = {}
        # dispatch: hidden, ids, weights (the prepare sends them in this
        # order, unquantized); combine: the partial sums, hidden-sized.
        # [theseus p2p_delta] delta dispatch: byte rows of at most
        # delta_row_bytes and one int32 word per row instead of the hidden
        # rows; compressed combine rows of at most combine_row_bytes;
        # settings: the delta settings every rank must share.
        self.delta_row_bytes = delta_row_bytes
        self.combine_row_bytes = combine_row_bytes
        self.settings = settings
        hidden_keys = (
            [("dbytes", (delta_row_bytes,), torch.uint8), ("dwords", (1,), torch.int32)]
            if delta_row_bytes
            else [("recv0", (hidden_dim,), act_dtype)]
        )
        routing_keys = [
            ("recv1", (top_k,), ids_dtype),
            ("recv2", (top_k,), weights_dtype),
        ]
        combine_keys = [("back", (hidden_dim,), act_dtype)]
        if combine_row_bytes:
            combine_keys.append(("cbytes", (combine_row_bytes,), torch.uint8))
        # [theseus p2p_nixl adaptive] the combine regions by row format, for a
        # receiver whose format differs from the rows it returned itself.
        self._combine_keys = {"plain": combine_keys[0], "packed": combine_keys[-1]}
        # slot -> the level each peer sent its rows of the last delta
        # dispatch with (from its notification; None: not given).
        self._recv_levels: dict[int, list[int | None]] = {}
        for key in (*hidden_keys, *routing_keys, *combine_keys):
            self._alloc(key)
        # Delta dispatch keys in packing order: bytes, words, ids, weights.
        self._delta_keys = [*hidden_keys, *routing_keys] if delta_row_bytes else []
        # slot -> its views of the delta pack buffers (delta_packs).
        self._delta_pack_views: dict[int, tuple[torch.Tensor, ...]] = {}
        # [theseus p2p_nixl] Software link limit and transfer log
        # (link_pacer; VLLM_P2P_NIXL_PACE_MBIT / _PACE_BURST / _XFERLOG, set
        # on every rank), off unless their settings are given. With the limit
        # on: stamped notifications that are not due yet, as (arrival ns, peer
        # agent name, notification).
        self._pacer = link_pacer.pacer_from_env(PACE_ENV_PREFIX)
        self._xferlog = link_pacer.log_from_env(PACE_ENV_PREFIX, f"rank{self.rank}")
        self._held_notifs: list[tuple[int, str, bytes]] | None = (
            [] if self._pacer is not None else None
        )
        self._register_agents()
        logger.info(
            "p2p_nixl engine rank %d: defer_combine=%s serial_writes=%s "
            "eager_notif=%s send_thread=%s host_gather=%s",
            self.rank,
            _DEFER_COMBINE,
            _SERIAL_WRITES,
            _EAGER_NOTIF,
            _SEND_THREAD,
            _HOST_GATHER,
        )

    # ---------------------------------------------------------------- setup
    def _alloc(self, key: tuple) -> None:
        """Allocate and register the receive region and the send buffer of
        ``key`` (``(kind, tail, dtype)``), plus the gather buffer."""
        kind, tail, dtype = key
        rows = self.num_slots * self.world_size * self.max_tokens_per_rank
        # Pinned host memory (plain host memory when the engine runs on CPU
        # tensors in tests).
        pin = self.device.type == "cuda"
        region = torch.empty((rows, *tail), dtype=dtype, device="cpu", pin_memory=pin)
        send = torch.empty((rows, *tail), dtype=dtype, device="cpu", pin_memory=pin)
        self.agent.register_memory([region, send])
        self._regions[key] = region
        self._sends[key] = send
        R, world = self.max_tokens_per_rank, self.world_size
        self._shares[key] = [
            [region[(slot * world + p) * R :][:R] for p in range(world)]
            for slot in range(self.num_slots)
        ]
        self._flat_shares[key] = [
            [share.view(-1) for share in shares] for shares in self._shares[key]
        ]
        for stagings, per_slot in (
            (self._stagings, self._shares[key]),
            (self._flat_stagings, self._flat_shares[key]),
        ):
            stagings[key] = [
                _host_staging(shares[0], world, pin) if _HOST_GATHER else None
                for shares in per_slot
            ]
        self._gathers[key] = torch.empty((rows, *tail), dtype=dtype, device=self.device)
        if kind not in ("back", "cbytes"):
            # combine_send copies the partial sums straight from the GPU
            # ([theseus p2p_delta] compressed ones too).
            self._packs[key] = torch.empty(
                (rows, *tail), dtype=dtype, device=self.device
            )

    def _register_agents(self) -> None:
        """Exchange agent metadata (which carries the registered regions) and
        the region addresses; collective on the NCCL group."""
        mine = (
            self.agent.get_agent_metadata(),
            {
                key: (region.data_ptr(), region[0].numel() * region.element_size())
                for key, region in self._regions.items()
            },
            self.num_slots,
            self.settings,  # [theseus p2p_delta]
        )
        everyone: list[Any] = [None] * self.world_size
        dist.all_gather_object(everyone, mine, group=self.group)
        if {info[2] for info in everyone} != {self.num_slots}:
            raise RuntimeError(
                "p2p_nixl: every rank needs the same micro-batch count, got "
                f"{[info[2] for info in everyone]}"
            )
        # [theseus p2p_delta] the byte rows and words only line up when every
        # rank runs the same delta dispatch settings.
        if {info[3] for info in everyone} != {self.settings}:
            raise RuntimeError(
                "p2p_nixl: ranks differ in their delta dispatch settings: "
                f"{[info[3] for info in everyone]}"
            )
        for key in self._regions:
            self._peer_regions[key] = [info[1][key] for info in everyone]
        for peer, (metadata, _, _, _) in enumerate(everyone):
            if peer == self.rank:
                continue
            # add_remote_agent returns the name as bytes while notifications
            # are keyed by str, so peers are addressed by the known name.
            self.agent.add_remote_agent(metadata)
            self._peer_agents[peer] = _agent_name(peer)

    def _region(self, kind: str, tail: tuple[int, ...], dtype: torch.dtype) -> tuple:
        """Key of the registered region for one tensor shape (registered at
        construction; an unexpected shape cannot be added later, see the
        module docstring)."""
        key = (kind, tuple(tail), dtype)
        if key not in self._regions:
            raise RuntimeError(
                f"p2p_nixl: no registered region for {key}; registered: "
                f"{sorted(self._regions)}"
            )
        return key

    def _slot_rows(self, slot: int) -> slice:
        """Rows of ``slot`` in a region / send / gather buffer."""
        size = self.world_size * self.max_tokens_per_rank
        return slice(slot * size, (slot + 1) * size)

    # ------------------------------------------------------------- transfer
    def _stream_done(self) -> Callable[[], bool]:
        """Predicate for "the work queued so far on the current stream has
        run" (always true on CPU, where the ops are synchronous)."""
        if self.device.type != "cuda":
            return lambda: True
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        return event.query

    def exchange_counts(self, pending: P2pAll2AllPendingPlan) -> None:
        """Nothing to exchange: the notifications carry the counts (see the
        module docstring)."""
        return None

    def finish_plan(self, pending: P2pAll2AllPendingPlan) -> P2pAll2AllPlan:
        # The host copy of this rank's send counts would block in the stream
        # sync; poll for the plan kernels instead so the posted WRITEs are
        # serviced (their notifications only go out when their state is
        # checked) meanwhile. The receive counts arrive with the rows.
        with _profile_range("p2p_nixl.plan_wait"):
            self._wait_until(self._stream_done(), "plan")
        return self.finish_plan_local(pending)

    def _write(
        self,
        slot: int,
        peer: int,
        local: list[tuple[tuple, int, int]],
        count: int,
        notif: bytes,
    ) -> None:
        """One WRITE of ``count`` rows from every ``(key, address, row bytes)``
        of ``local`` (rows of this rank's registered send buffers) into this
        rank's share of ``slot`` in ``peer``'s regions, followed by one
        ``notif``. The descriptors are built from addresses, which costs less
        host time than slicing the tensors for NIXL to read back."""
        first_row = (slot * self.world_size + self.rank) * self.max_tokens_per_rank
        src: list[tuple[int, int, int]] = []
        dst: list[tuple[int, int, int]] = []
        for key, addr, row_bytes in local:
            peer_addr, peer_row_bytes = self._peer_regions[key][peer]
            src.append((addr, count * row_bytes, 0))
            dst.append(
                (peer_addr + first_row * peer_row_bytes, count * peer_row_bytes, 0)
            )
        self._post_write(_QueuedWrite(slot, peer, src, dst, notif))

    def _post_write(self, write: _QueuedWrite) -> str:
        """Post ``write`` now, or queue it behind the WRITE in flight to its
        peer when ``VLLM_P2P_NIXL_SERIAL_WRITES`` is on. Either way it stays
        in ``_writes`` of its slot until it is seen complete, so the waits on
        a slot cover a queued WRITE as well. [theseus p2p_nixl] The link limit
        counts the WRITE's bytes when it is issued here, queued or not."""
        stamped = self._stamp(
            write.peer, sum(size for _, size, _ in write.src), write.notif
        )
        if stamped is not write.notif:
            write = replace(write, notif=stamped)
        if _SERIAL_WRITES and write.peer in self._active_write:
            self._queued_writes.setdefault(write.peer, deque()).append(write)
            self._writes.setdefault(write.slot, []).append(write)
            _mark(f"p2p_nixl.write_queued[{write.slot}:{write.peer}]")
            return XFER_QUEUED
        return self._start_write(write)

    def _start_write(self, write: _QueuedWrite) -> str:
        handle = self.agent.initialize_xfer(
            "WRITE",
            self.agent.get_xfer_descs(write.src, NIXL_MEM_TYPE),
            self.agent.get_xfer_descs(write.dst, NIXL_MEM_TYPE),
            self._peer_agents[write.peer],
            b"" if _EAGER_NOTIF else write.notif,
        )
        state = self.agent.transfer(handle)
        if _EAGER_NOTIF and state != XFER_FAILED:
            self.agent.send_notif(self._peer_agents[write.peer], write.notif)
        _mark(f"p2p_nixl.write_post[{write.slot}:{write.notif.decode()}:{write.peer}]")
        if state == XFER_FAILED:
            raise RuntimeError(f"p2p_nixl: WRITE to rank {write.peer} failed to post")
        self._writes.setdefault(write.slot, []).append(handle)
        # A WRITE that completed at the post has sent its notification
        # already, so it holds nothing back.
        if _SERIAL_WRITES and state != XFER_DONE:
            self._active_write[write.peer] = handle
        return state

    def _start_queued_writes(self, done: list[Any]) -> None:
        """``VLLM_P2P_NIXL_SERIAL_WRITES``: the WRITEs of ``done`` have
        completed; post the queued WRITEs of each of their peers, in the order
        they were issued, up to the first that stays in flight."""
        for peer, handle in list(self._active_write.items()):
            if not any(handle is finished for finished in done):
                continue
            del self._active_write[peer]
            queue = self._queued_writes.get(peer)
            while queue and peer not in self._active_write:
                write = queue.popleft()
                waiting = self._writes[write.slot]
                waiting.remove(write)
                if not waiting:
                    del self._writes[write.slot]
                self._start_write(write)

    def _post_ready_combines(self) -> None:
        """``VLLM_P2P_NIXL_DEFER_COMBINE``: post the staged combines whose
        partial sums are in host memory, keeping each slot's order."""
        blocked: set[int] = set()
        kept: list[_PendingPost] = []
        for pending in self._pending_posts:
            if pending.slot in blocked or not pending.ready():
                blocked.add(pending.slot)
                kept.append(pending)
                continue
            pending.post()
        self._pending_posts = kept

    def _service_writes(self) -> None:
        """Make progress without blocking: post the staged combines that are
        ready and release the WRITEs that have completed.

        NIXL sends the notification of a WRITE that was still in flight when
        it was posted only once its state is checked, so every host wait
        calls this in its loop and the peers see the rows promptly.
        """
        with self._lock:
            self._service_writes_locked()

    def _service_writes_locked(self) -> None:
        if self._pending_posts:
            self._post_ready_combines()
        done: list[Any] = []
        for slot, handles in list(self._writes.items()):
            remaining: list[Any] = []
            for handle in handles:
                if isinstance(handle, _QueuedWrite):
                    remaining.append(handle)
                    continue
                state = self.agent.check_xfer_state(handle)
                if state == XFER_IN_FLIGHT:
                    remaining.append(handle)
                elif state == XFER_DONE:
                    self.agent.release_xfer_handle(handle)
                    done.append(handle)
                    _mark(f"p2p_nixl.write_done[{slot}]")
                else:
                    raise RuntimeError(f"p2p_nixl: WRITE ended in state {state}")
            if remaining:
                self._writes[slot] = remaining
            else:
                del self._writes[slot]
        if _SERIAL_WRITES and done:
            self._start_queued_writes(done)

    def _wait_until(self, done: Callable[[], bool], what: str) -> None:
        """Poll ``done`` (servicing the WRITEs meanwhile) until it holds."""
        deadline = time.monotonic() + TRANSFER_TIMEOUT_S
        start_ns = time.monotonic_ns() if _WAITLOG_PATH else 0
        while True:
            self._service_writes()
            finished = done()
            # After done(): a send thread job it saw finish has recorded its
            # error by then.
            if self._send_error is not None:
                raise RuntimeError("p2p_nixl: the send thread failed") from (
                    self._send_error
                )
            if finished:
                if _WAITLOG_PATH:
                    _waitlog_add(start_ns, what)
                return
            if self._sending:
                # Let a send thread job take the GIL (see the setting).
                time.sleep(0)
            if time.monotonic() > deadline:
                raise RuntimeError(f"p2p_nixl: {what} did not finish in time")

    def _finish_writes(self, slot: int) -> None:
        """Wait until the WRITEs of ``slot`` (staged, queued or posted) have
        completed."""

        def done() -> bool:
            with self._lock:
                if slot in self._writes or slot in self._sending:
                    return False
                return not any(p.slot == slot for p in self._pending_posts)

        self._wait_until(done, "WRITE")

    def _hand_over(
        self,
        slot: int,
        post: Callable[[], None],
        gathered: Callable[[], bool] | None = None,
    ) -> None:
        """``VLLM_P2P_NIXL_SEND_THREAD``: have the send thread run ``post``
        once the work queued so far on the current stream has run (and
        ``gathered`` holds, if given)."""
        event = None
        if self.device.type == "cuda":
            event = torch.cuda.Event(blocking=True)
            event.record(torch.cuda.current_stream(self.device))
        if self._sender is None:
            self._sender = _SendThread(self)
        with self._lock:
            self._sending[slot] = self._sending.get(slot, 0) + 1
        self._sender.jobs.put((slot, event, gathered, post))

    def _defer(
        self, slot: int, ready: Callable[[], bool], post: Callable[[], None]
    ) -> None:
        """Post now if ``ready`` already holds and nothing of ``slot`` is
        staged before it, else stage it for the polling loops."""
        if ready() and not any(p.slot == slot for p in self._pending_posts):
            post()
        else:
            self._pending_posts.append(_PendingPost(slot, ready, post))

    def _stamp(self, peer: int, nbytes: int, notif: bytes) -> bytes:
        """[theseus p2p_nixl] ``notif`` as sent with ``nbytes`` to ``peer``:
        with the link limit on, stamped with its arrival time over the limited
        link. Logs the transfer when the transfer log is on."""
        pacer = self.__dict__.get("_pacer")
        xferlog = self.__dict__.get("_xferlog")
        if pacer is None and xferlog is None:
            return notif
        now = time.monotonic_ns()
        arrival = now if pacer is None else pacer.arrival_ns(nbytes, now)
        if xferlog is not None:
            xferlog.add("S", now, arrival, peer, nbytes, notif)
        return notif if pacer is None else link_pacer.stamp(notif, arrival)

    def _collect_notifs(self) -> None:
        """Move the new notifications into ``_notifs``. [theseus p2p_nixl]
        With the link limit on, a stamped notification goes in only once its
        arrival time has come (until then its rows count as still on the
        link)."""
        held = self.__dict__.get("_held_notifs")
        xferlog = self.__dict__.get("_xferlog")
        with self._lock:
            new = self.agent.get_new_notifs()
        for name, notifs in new.items():
            for notif in notifs:
                _mark(f"p2p_nixl.notif_in[{notif.decode()}:{name}]")
            if held is None and xferlog is None:
                self._notifs.setdefault(name, []).extend(notifs)
                continue
            for notif in notifs:
                body, arrival = link_pacer.split(notif)
                if held is not None and arrival is not None:
                    held.append((arrival, name, body))
                    continue
                if xferlog is not None:
                    now = time.monotonic_ns()
                    xferlog.add("R", now, now, name, 0, body)
                self._notifs.setdefault(name, []).append(body)
        if held:
            now = time.monotonic_ns()
            due = [item for item in held if item[0] <= now]
            if due:
                held[:] = [item for item in held if item[0] > now]
                for arrival, name, body in due:
                    if xferlog is not None:
                        xferlog.add("R", now, arrival, name, 0, body)
                    self._notifs.setdefault(name, []).append(body)

    def _wait_notifs(self, expected: dict[int, bytes]) -> None:
        """Wait for ``expected[peer]`` from every listed peer."""
        missing = {self._peer_agents[p]: n for p, n in expected.items()}

        def done() -> bool:
            self._collect_notifs()
            for name in [n for n in missing if missing[n] in self._notifs.get(n, [])]:
                self._notifs[name].remove(missing.pop(name))
            return not missing

        self._wait_until(done, f"notification from {sorted(missing)}")

    def _wait_counts(self, prefix: bytes, peers: list[int]) -> dict[int, int]:
        """Wait for the notification ``<prefix><rows>`` from every peer of
        ``peers`` and return the row count each one announced."""
        missing = {self._peer_agents[p]: p for p in peers}
        counts: dict[int, int] = {}

        def done() -> bool:
            self._collect_notifs()
            for name in list(missing):
                notifs = self._notifs.get(name, [])
                for notif in notifs:
                    if notif.startswith(prefix):
                        notifs.remove(notif)
                        counts[missing.pop(name)] = int(notif[len(prefix) :])
                        break
            return not missing

        self._wait_until(done, f"notification {prefix!r} from {sorted(missing)}")
        return counts

    def _post(
        self,
        slot: int,
        kind: str,
        packed: list[tuple[tuple, torch.Tensor]],
        send_counts: list[int],
        notif: bytes,
    ) -> None:
        """Move every ``(key, rows)`` of ``packed`` (destination-major,
        ``send_counts``, views of the slot's registered send buffers) to its
        owners once the current stream has produced the rows: the local share
        is copied into this rank's own region of ``kind`` (by the host, after
        the region's previous gather has run), the others get one WRITE per
        peer (all keys in it, one notification). A dispatch notifies every
        peer with its row count (``<notif>:<rows>``, a bare notification for
        zero rows); a combine notifies only the peers it WRITES to."""
        gathered = self._gathered.get((slot, kind)) if send_counts[self.rank] else None
        if _SEND_THREAD:
            self._hand_over(
                slot,
                lambda: self._post_now(slot, kind, packed, send_counts, notif),
                gathered,
            )
            return
        self._wait_until(self._stream_done(), "packing")
        if gathered is not None:
            self._wait_until(gathered, "previous gather")
        self._post_now(slot, kind, packed, send_counts, notif)

    def _post_now(
        self,
        slot: int,
        kind: str,
        packed: list[tuple[tuple, torch.Tensor]],
        send_counts: list[int],
        notif: bytes,
    ) -> None:
        """``_post`` once the rows are in host memory and the local share's
        region is free (its previous gather has run)."""
        R = self.max_tokens_per_rank
        # (key, address of the first row, row bytes) of every packed tensor.
        sources = [
            (key, rows.data_ptr(), rows.stride(0) * rows.element_size())
            for key, rows in packed
        ]
        offset = 0
        for peer, count in enumerate(send_counts):
            if peer == self.rank:
                if count:
                    for key, rows in packed:
                        region = self._regions[key][self._slot_rows(slot)]
                        region[self.rank * R : self.rank * R + count].copy_(
                            rows[offset : offset + count]
                        )
            elif count:
                local = [(key, addr + offset * rb, rb) for key, addr, rb in sources]
                tagged = notif + f":{count}".encode() if kind == "d" else notif
                self._write(slot, peer, local, count, tagged)
            elif kind == "d":
                tagged = notif + b":0"
                self.agent.send_notif(
                    self._peer_agents[peer], self._stamp(peer, 0, tagged)
                )
                _mark(f"p2p_nixl.write_post[{slot}:{tagged.decode()}:{peer}]")
            offset += count

    def _receive(self, slot: int, kind: str) -> None:
        """Wait for the rows of (``slot``, ``kind``) and gather each key's
        region source-major into the head of the slot's gather buffer on the
        current stream. The shares are at most R rows each so the head
        always fits."""
        pending = self._pending.pop((slot, kind))
        self._finish_writes(slot)
        if pending.plan is not None:
            # Dispatch: every peer announces its rows (zero included).
            plan = pending.plan
            counts = self._wait_counts(
                pending.notif, [p for p in range(self.world_size) if p != self.rank]
            )
            counts[self.rank] = plan.send_counts[self.rank]
            recv_counts = [counts[p] for p in range(self.world_size)]
            self.set_recv_counts(plan, recv_counts)
        else:
            recv_counts = pending.recv_counts
            self._wait_notifs(
                {
                    p: pending.notif
                    for p, c in enumerate(recv_counts)
                    if c and p != self.rank
                }
            )
        num_in = sum(recv_counts)
        for key in pending.keys:
            gather = self._gathers[key][self._slot_rows(slot)]
            if pending.plan is not None:
                # The rows past num_in may still hold ids of an earlier
                # dispatch (see mask_rows_past), now that num_in is known.
                dirty = (slot, gather.data_ptr())
                if dirty in self._dirty_rows:
                    self._dirty_rows[dirty] = max(self._dirty_rows[dirty], num_in)
            # Pinned host -> GPU, asynchronous like a kernel.
            _gather_shares(
                self._shares[key][slot], recv_counts, gather, self._stagings[key][slot]
            )
        self._gathered[(slot, kind)] = self._stream_done()

    def dispatch(
        self,
        plan: P2pAll2AllPlan,
        tensors: tuple[torch.Tensor, ...],
        min_rows: int = 0,
    ) -> list[torch.Tensor]:
        """Same contract as the NCCL engine's ``dispatch`` (see there); the
        rows travel as NIXL WRITEs and are only valid after ``dispatch_wait``,
        which also fills in the plan's receive counts. The views cover
        ``min_rows`` rows (fixed-size launch) or the slot's whole share of the
        gather buffer (the caller trims them to ``num_recv`` after the wait);
        the rows past ``num_recv`` are handled by ``mask_rows_past`` exactly as
        for the NCCL receive buffers."""
        slot = plan.slot
        if slot >= self.num_slots:
            raise RuntimeError(
                f"p2p_nixl: slot {slot} but the engine has {self.num_slots} "
                "micro-batch slots"
            )
        if (slot, "d") in self._pending:
            raise RuntimeError(
                f"p2p_nixl: slot {slot} already has a dispatch in flight"
            )
        outputs: list[torch.Tensor] = []
        stream = _current_stream(self.device)
        num_send = plan.num_send
        if stream is not None and num_send > 0:
            plan.perm.record_stream(stream)
        notif = f"d{plan.seq}".encode()
        keys: list[tuple] = []
        packed: list[tuple[tuple, torch.Tensor]] = []
        # The receive counts are only known once the rows arrive.
        rows = min_rows or self.world_size * self.max_tokens_per_rank
        for i, x in enumerate(tensors):
            if x.shape[0] != plan.num_tokens:
                raise ValueError(
                    f"tensor {i} has {x.shape[0]} rows, plan has {plan.num_tokens}"
                )
            if x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise RuntimeError("p2p_nixl carries unquantized rows only")
            key = self._region(f"recv{i}", tuple(x.shape[1:]), x.dtype)
            rows_out = self._sends[key][self._slot_rows(slot)][:num_send]
            if num_send > 0:
                # Pack on the GPU, then into the pinned send buffer on the
                # same stream (_post waits for the stream before the WRITE).
                packed_rows = self._packs[key][self._slot_rows(slot)][:num_send]
                torch.index_select(x, 0, plan.perm, out=packed_rows)
                rows_out.copy_(packed_rows, non_blocking=True)
            packed.append((key, rows_out))
            keys.append(key)
            outputs.append(self._gathers[key][self._slot_rows(slot)][:rows])
        # One WRITE per peer carrying hidden, ids and weights, so one
        # notification per peer announces the whole share.
        with _profile_range(f"p2p_nixl.dispatch_post[{slot}]"):
            self._post(slot, "d", packed, plan.send_counts, notif)
        self._pending[(slot, "d")] = _PendingReceive(
            notif=notif + b":", keys=keys, plan=plan
        )
        return outputs

    def dispatch_wait(self, plan: P2pAll2AllPlan) -> None:
        """Wait for the rows of ``plan``'s dispatch; the views ``dispatch``
        returned hold them afterwards (gathered on the current stream)."""
        with _profile_range(f"p2p_nixl.dispatch_wait[{plan.slot}]"):
            self._receive(plan.slot, "d")

    def combine_send(self, plan: P2pAll2AllPlan, partial: torch.Tensor) -> torch.Tensor:
        """Return ``partial`` (``[num_recv, ...]``) to the owners as NIXL WRITEs;
        same contract as the NCCL engine's ``combine_send``, the returned rows
        being valid once ``combine_accumulate`` has waited for them."""
        if plan.num_recv is None:
            raise RuntimeError("p2p_nixl: combine_send before dispatch_wait")
        if partial.shape[0] != plan.num_recv:
            raise ValueError(
                f"partial has {partial.shape[0]} rows, plan expects {plan.num_recv}"
            )
        slot = plan.slot
        if (slot, "c") in self._pending:
            raise RuntimeError(f"p2p_nixl: slot {slot} already has a combine in flight")
        # Stage into the slot's registered send buffer. Going back: this rank
        # sends recv_counts (source-major rows it holds) and receives
        # send_counts (its own tokens' partials, perm order).
        key = self._region("back", tuple(partial.shape[1:]), partial.dtype)
        staged = self._sends[key][self._slot_rows(slot)][: plan.num_recv]
        # GPU -> pinned host, asynchronous; _post waits for the stream before
        # the WRITE.
        staged.copy_(partial, non_blocking=True)
        notif = f"c{plan.seq}".encode()
        packed = [(key, staged)]
        counts = list(plan.recv_counts)
        with _profile_range(f"p2p_nixl.combine_post[{slot}]"):
            if _SEND_THREAD:
                self._post(slot, "c", packed, counts, notif)
            elif _DEFER_COMBINE:
                staged_done = self._stream_done()
                gathered = (
                    self._gathered.get((slot, "c")) if counts[self.rank] else None
                )

                def ready() -> bool:
                    return staged_done() and (gathered is None or gathered())

                def post() -> None:
                    self._post_now(slot, "c", packed, counts, notif)
                    _mark(f"p2p_nixl.combine_posted[{slot}]")

                self._defer(slot, ready, post)
            else:
                self._post(slot, "c", packed, counts, notif)
        self._pending[(slot, "c")] = _PendingReceive(
            notif=notif, keys=[key], recv_counts=plan.send_counts
        )
        return self._gathers[key][self._slot_rows(slot)][: plan.num_send]

    def combine_accumulate(
        self, plan: P2pAll2AllPlan, back: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        """Wait for the partial sums of ``plan``'s combine, then sum them into
        ``out`` as the NCCL engine does."""
        with _profile_range(f"p2p_nixl.combine_wait[{plan.slot}]"):
            self._receive(plan.slot, "c")
        return super().combine_accumulate(plan, back, out)

    # ------------------------------------------- [theseus p2p_delta] delta
    def wait_stream(self, what: str) -> None:
        """Wait (servicing the WRITEs) until the current stream has run the
        work queued so far, e.g. a copy into host memory about to be read."""
        self._wait_until(self._stream_done(), what)

    def delta_packs(self, slot: int) -> tuple[torch.Tensor, ...]:
        """The GPU buffers a delta dispatch of ``slot`` is packed into, peer
        major: bytes and words (flat), expert ids and weights (rows)."""
        packs = self._delta_pack_views.get(slot)
        if packs is None:
            if not self.delta_row_bytes:
                raise RuntimeError("p2p_nixl: delta dispatch is off")
            rows = self._slot_rows(slot)
            by_key = [self._packs[key][rows] for key in self._delta_keys]
            packs = (by_key[0].view(-1), by_key[1].view(-1), by_key[2], by_key[3])
            self._delta_pack_views[slot] = packs
        return packs

    def _write_spans(
        self,
        slot: int,
        peer: int,
        spans: list[tuple[tuple, int, int]],
        notif: bytes,
    ) -> None:
        """``_write`` for spans that are not whole rows: one WRITE of every
        ``(key, address, bytes)`` of ``spans`` (this rank's registered send
        memory) to the start of this rank's share of ``slot`` in ``peer``'s
        region of ``key``, followed by ``notif``."""
        R = self.max_tokens_per_rank
        first_row = (slot * self.world_size + self.rank) * R
        src: list[tuple[int, int, int]] = []
        dst: list[tuple[int, int, int]] = []
        for key, addr, size in spans:
            peer_addr, peer_row_bytes = self._peer_regions[key][peer]
            if size > R * peer_row_bytes:
                raise RuntimeError(
                    f"p2p_nixl: {size} bytes exceed the {key[0]} share of "
                    f"{R * peer_row_bytes}"
                )
            src.append((addr, size, 0))
            dst.append((peer_addr + first_row * peer_row_bytes, size, 0))
        self._post_write(_QueuedWrite(slot, peer, src, dst, notif))

    def _wait_rows_bytes(
        self, prefix: bytes, peers: list[int]
    ) -> dict[int, tuple[int, int, int | None]]:
        """``_wait_counts`` for the delta notifications
        ``<prefix><rows>:<bytes>[:<level>]``: (rows, bytes, level or None)
        per peer."""
        missing = {self._peer_agents[p]: p for p in peers}
        got: dict[int, tuple[int, int, int | None]] = {}

        def done() -> bool:
            self._collect_notifs()
            for name in list(missing):
                notifs = self._notifs.get(name, [])
                for notif in notifs:
                    if notif.startswith(prefix):
                        notifs.remove(notif)
                        fields = notif[len(prefix) :].split(b":")
                        level = int(fields[2]) if len(fields) > 2 else None
                        got[missing.pop(name)] = (int(fields[0]), int(fields[1]), level)
                        break
            return not missing

        self._wait_until(done, f"notification {prefix!r} from {sorted(missing)}")
        return got

    def dispatch_delta(
        self,
        plan: P2pAll2AllPlan,
        counts: list[int],
        nbytes: list[int],
        min_rows: int = 0,
        level: int | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Send the rows packed in ``delta_packs(plan.slot)``: ``counts[p]``
        rows of ``nbytes[p]`` bytes to every peer ``p``, in peer order (zero
        for this rank, whose own rows stay on the GPU). Every peer gets one
        WRITE and ``d<seq>:<rows>:<bytes>`` (a bare notification for no
        rows), followed by ``:<level>`` when the rows' format ``level`` is
        given ([theseus p2p_nixl adaptive]). Returns the views
        ``delta_dispatch_wait`` fills: bytes and words (flat), expert ids and
        weights (``min_rows`` rows, or the slot's whole share)."""
        slot = plan.slot
        if not self.delta_row_bytes:
            raise RuntimeError("p2p_nixl: delta dispatch is off")
        if slot >= self.num_slots:
            raise RuntimeError(
                f"p2p_nixl: slot {slot} but the engine has {self.num_slots} "
                "micro-batch slots"
            )
        if (slot, "d") in self._pending:
            raise RuntimeError(
                f"p2p_nixl: slot {slot} already has a dispatch in flight"
            )
        if counts[self.rank] or nbytes[self.rank]:
            raise ValueError("p2p_nixl: a rank's own rows stay out of a delta dispatch")
        keys = self._delta_keys
        rows = self._slot_rows(slot)
        packs = self.delta_packs(slot)
        sends = [self._sends[key][rows] for key in keys]
        num, total = sum(counts), sum(nbytes)
        if num:
            # GPU -> pinned host on the current stream; the WRITEs wait for it.
            sends[0].view(-1)[:total].copy_(packs[0][:total], non_blocking=True)
            sends[1].view(-1)[:num].copy_(packs[1][:num], non_blocking=True)
            for send, pack in zip(sends[2:], packs[2:]):
                send[:num].copy_(pack[:num], non_blocking=True)
        seq = plan.seq

        def post() -> None:
            row = offset = 0
            for peer, (count, size) in enumerate(zip(counts, nbytes)):
                if peer == self.rank:
                    continue
                notif = f"d{seq}:{count}:{size}".encode()
                if level is not None:
                    notif += f":{level}".encode()
                if count:
                    spans = [(keys[0], sends[0].data_ptr() + offset, size)]
                    for key, send in zip(keys[1:], sends[1:]):
                        row_bytes = send.stride(0) * send.element_size()
                        spans.append(
                            (key, send.data_ptr() + row * row_bytes, count * row_bytes)
                        )
                    self._write_spans(slot, peer, spans, notif)
                else:
                    self.agent.send_notif(
                        self._peer_agents[peer], self._stamp(peer, 0, notif)
                    )
                    _mark(f"p2p_nixl.write_post[{slot}:{notif.decode()}:{peer}]")
                row += count
                offset += size

        with _profile_range(f"p2p_nixl.dispatch_post[{slot}]"):
            if _SEND_THREAD:
                self._hand_over(slot, post)
            else:
                self._wait_until(self._stream_done(), "packing")
                with self._lock:
                    post()
        self._pending[(slot, "d")] = _PendingReceive(
            notif=f"d{plan.seq}:".encode(), keys=list(keys), plan=plan
        )
        gathers = [self._gathers[key][rows] for key in keys]
        out_rows = min_rows or self.world_size * self.max_tokens_per_rank
        return (
            gathers[0].view(-1),
            gathers[1].view(-1),
            gathers[2][:out_rows],
            gathers[3][:out_rows],
        )

    def delta_dispatch_wait(
        self, plan: P2pAll2AllPlan, own: int
    ) -> list[tuple[int, int]]:
        """Wait for the rows of ``plan``'s delta dispatch and gather the
        peers' bytes, words, ids and weights source-major into the heads of
        the views ``dispatch_delta`` returned (the caller puts this rank's
        ``own`` rows after them). Fills in the plan's receive counts and
        returns (rows, bytes) per rank, ``(own, 0)`` for this one."""
        slot = plan.slot
        with _profile_range(f"p2p_nixl.dispatch_wait[{slot}]"):
            pending = self._pending.pop((slot, "d"))
            self._finish_writes(slot)
            got = self._wait_rows_bytes(
                pending.notif, [p for p in range(self.world_size) if p != self.rank]
            )
            got[self.rank] = (own, 0, None)
            self._recv_levels[slot] = [got[p][2] for p in range(self.world_size)]
            info = [got[p][:2] for p in range(self.world_size)]
            self.set_recv_counts(plan, [count for count, _ in info])
            assert plan.num_recv is not None
            rows = self._slot_rows(slot)
            # This rank's own rows do not come through its region.
            peer_rows = [
                count if p != self.rank else 0 for p, (count, _) in enumerate(info)
            ]
            peer_bytes = [
                size if p != self.rank and count else 0
                for p, (count, size) in enumerate(info)
            ]
            # Bytes: each peer's rows at the head of its share, at their sizes.
            key = pending.keys[0]
            _gather_shares(
                self._flat_shares[key][slot],
                peer_bytes,
                self._gathers[key][rows].view(-1),
                self._flat_stagings[key][slot],
            )
            for key in pending.keys[1:]:
                gather = self._gathers[key][rows]
                # The rows past num_recv may still hold ids of an earlier
                # dispatch (see mask_rows_past).
                dirty = (slot, gather.data_ptr())
                if dirty in self._dirty_rows:
                    self._dirty_rows[dirty] = max(
                        self._dirty_rows[dirty], plan.num_recv
                    )
                _gather_shares(
                    self._shares[key][slot],
                    peer_rows,
                    gather,
                    self._stagings[key][slot],
                )
        return info

    def delta_received_levels(self, slot: int) -> list[int | None]:
        """[theseus p2p_nixl adaptive] Per rank, the level its rows of the
        last delta dispatch of ``slot`` were sent with (None for this rank
        and for a sender that gave none)."""
        return self._recv_levels.get(slot, [None] * self.world_size)

    def delta_combine_send(
        self,
        plan: P2pAll2AllPlan,
        partial: torch.Tensor,
        own: int,
        compressed: torch.Tensor | None = None,
        row_bytes: int = 0,
    ) -> torch.Tensor:
        """Return the partial sums of a delta dispatch: ``partial``
        (``[num_recv, ...]``) holds the peers' rows source-major, then this
        rank's ``own`` rows. The peers' rows go back as WRITEs (``c<seq>``),
        as they are or ``compressed`` (uint8, flat: the same rows at
        ``row_bytes`` each); the own rows are copied on the GPU into their
        dispatch place of the returned ``[num_send, ...]`` view, which
        ``delta_combine_wait`` completes (plain rows) or leaves to the
        caller (compressed rows)."""
        if plan.num_recv is None or plan.recv_counts is None:
            raise RuntimeError("p2p_nixl: combine before delta_dispatch_wait")
        if partial.shape[0] != plan.num_recv:
            raise ValueError(
                f"partial has {partial.shape[0]} rows, plan expects {plan.num_recv}"
            )
        if own != plan.send_counts[self.rank] or own != plan.recv_counts[self.rank]:
            raise ValueError(f"p2p_nixl: {own} own rows do not match the plan")
        slot = plan.slot
        if (slot, "c") in self._pending:
            raise RuntimeError(f"p2p_nixl: slot {slot} already has a combine in flight")
        key = self._region("back", tuple(partial.shape[1:]), partial.dtype)
        rows = self._slot_rows(slot)
        num_in = plan.num_recv - own
        # GPU -> pinned host, asynchronous; the WRITEs wait for the stream.
        if compressed is None:
            wire, size = key, partial.shape[1] * partial.element_size()
            staged = self._sends[key][rows][:num_in]
            staged.copy_(partial[:num_in], non_blocking=True)
        else:
            wire = self._region("cbytes", (self.combine_row_bytes,), torch.uint8)
            size = row_bytes
            staged = self._sends[wire][rows].view(-1)[: num_in * size]
            staged.copy_(compressed[: num_in * size], non_blocking=True)
        back = self._gathers[key][rows][: plan.num_send]
        if own:
            start = sum(plan.send_counts[: self.rank])
            back[start : start + own].copy_(partial[num_in:])
        notif = f"c{plan.seq}".encode()
        counts = list(plan.recv_counts)
        base = staged.data_ptr()

        def post() -> None:
            row = 0
            for peer, count in enumerate(counts):
                if peer == self.rank:
                    continue
                if count:
                    span = (wire, base + row * size, count * size)
                    self._write_spans(slot, peer, [span], notif)
                row += count
            _mark(f"p2p_nixl.combine_posted[{slot}]")

        with _profile_range(f"p2p_nixl.combine_post[{slot}]"):
            if _SEND_THREAD:
                self._hand_over(slot, post)
            elif _DEFER_COMBINE:
                self._defer(slot, self._stream_done(), post)
            else:
                self._wait_until(self._stream_done(), "packing")
                with self._lock:
                    post()
        self._pending[(slot, "c")] = _PendingReceive(
            notif=notif,
            keys=[wire],
            recv_counts=plan.send_counts,
            row_bytes=0 if compressed is None else size,
        )
        return back

    def delta_combine_wait(
        self, plan: P2pAll2AllPlan, row_bytes: int | None = None
    ) -> torch.Tensor | None:
        """Wait for the peers' partial sums of ``plan``'s delta combine.
        Plain rows go around this rank's own rows in the view
        ``delta_combine_send`` returned (returns None); compressed rows are
        gathered into one GPU byte buffer in dispatch order, the own block
        left out, which is returned for the caller to rebuild. ``row_bytes``:
        the bytes of a returned row (0: plain), by default those of the rows
        this rank returned itself ([theseus p2p_nixl adaptive]: the peers
        return this rank's rows in the format of its dispatch)."""
        slot = plan.slot
        with _profile_range(f"p2p_nixl.combine_wait[{slot}]"):
            pending = self._pending.pop((slot, "c"))
            self._finish_writes(slot)
            counts = pending.recv_counts
            assert counts is not None
            self._wait_notifs(
                {p: pending.notif for p, c in enumerate(counts) if c and p != self.rank}
            )
            R = self.max_tokens_per_rank
            rows = self._slot_rows(slot)
            size = pending.row_bytes if row_bytes is None else row_bytes
            key = self._combine_keys["packed" if size else "plain"]
            if size and key[0] != "cbytes":
                raise RuntimeError("p2p_nixl: compressed combine rows but no region")
            region = self._regions[key][rows]
            gather = self._gathers[key][rows]
            if size:
                flat = gather.view(-1)
                peer_bytes = [
                    count * size if p != self.rank else 0
                    for p, count in enumerate(counts)
                ]
                offset = _gather_shares(
                    self._flat_shares[key][slot],
                    peer_bytes,
                    flat,
                    self._flat_stagings[key][slot],
                )
                return flat[:offset]
            row = 0
            for p, count in enumerate(counts):
                if count and p != self.rank:
                    gather[row : row + count].copy_(
                        region[p * R : p * R + count], non_blocking=True
                    )
                row += count
        return None

    def delta_accumulate(
        self, plan: P2pAll2AllPlan, back: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        """``combine_accumulate`` once ``delta_combine_wait`` has run (and
        the caller has put the rebuilt compressed rows into ``back``)."""
        return super().combine_accumulate(plan, back, out)


__all__ = ["P2pNixlAll2AllEngine"]
