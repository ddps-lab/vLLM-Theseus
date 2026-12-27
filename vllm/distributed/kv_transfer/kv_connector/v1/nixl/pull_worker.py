# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific (READ) worker-side logic for the NIXL connector."""

import collections
import contextlib
import functools
import os
import queue
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vllm.distributed.device_communicators import link_pacer
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_pacer
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    _KV_HASHLOG_PATH,
    _KV_READLOG_PATH,
    _KV_STEPLOG,
    _KV_WAITMARK,
    NixlBaseConnectorWorker,
    kv_readlog,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Prefix of the inbound link limit's settings (link_pacer): _PACE_MBIT and
# _PACE_BURST.
_RECV_PREFIX = "VLLM_NIXL_KV_RECV"

# Slack (seconds) subtracted from D's exported block-expiry deadline on the turn-2
# readback, absorbing clock-offset error and read latency.
_KV_BLOCKS_EXPIRY_SAFETY_MARGIN = 5.0


# VLLM_NIXL_KV_RUNLOG=1 (with VLLM_NIXL_KV_READLOG; a measurement, unset:
# nothing changes): kind 64 per paced READ, a = its descriptors, b = the runs
# of them whose local and remote descriptor ids both go up by one (what one
# larger descriptor per run would leave), c = the runs on the local side
# alone. A run crossing from a region's last block to the next region's first
# counts as one (rare; not told apart here). Kind 69 counts the same with
# runs going down by one as well (blocks freed and taken again come in
# reverse order): b = the runs whose local and remote ids both go up, or both
# go down, by one, c = such runs on the local side alone.
_KV_RUNLOG = bool(_KV_READLOG_PATH) and (
    os.environ.get("VLLM_NIXL_KV_RUNLOG", "0") != "0"
)


def _id_runs(ids: np.ndarray) -> np.ndarray:
    """Where a run of ids going up by one breaks (after each element)."""
    return np.diff(ids.astype(np.int64)) != 1


def _id_runs_either(ids: np.ndarray, other: np.ndarray | None = None) -> np.ndarray:
    """Where a run of ids going up or down by one (``other``'s by the same
    step) breaks (after each element)."""
    step = np.diff(ids.astype(np.int64))
    ok = np.abs(step) == 1
    if other is not None:
        ok &= np.diff(other.astype(np.int64)) == step
    return ~ok


class _PacedRead:
    """A READ handed to the pacer, posted a run of descriptors at a time.

    No run carries the producer's release notification: NIXL sends a READ's
    notification once that READ is complete, and READs on different UCX
    workers (a READ of 1024 descriptors or more is split over the backend's
    threads) complete in any order, so the producer could free blocks an
    earlier run still reads. The worker sends the release once every run of
    the request is done (``_send_paced_release``).
    """

    def __init__(
        self,
        worker: "NixlPullConnectorWorker",
        request_id: str,
        nbytes: np.ndarray,
        post_args: dict[str, Any],
        ttft_start: float | None = None,
    ) -> None:
        self.request_id = request_id
        self.ttft_start = ttft_start
        self._worker = worker
        self._ends = np.cumsum(nbytes, dtype=np.int64)
        self._next = 0
        self._post_args = post_args
        self.total_bytes = int(self._ends[-1]) if len(nbytes) else 0
        self.remaining_bytes = self.total_bytes

    def post(self, max_bytes: int) -> tuple[Any | None, int]:
        start = self._next
        done = int(self._ends[start - 1]) if start else 0
        end = int(np.searchsorted(self._ends, done + max_bytes, side="right"))
        if end <= start:
            return None, 0
        args = self._post_args
        posted = int(self._ends[end - 1]) - done
        handle = self._worker._post_read(
            self.request_id,
            local_block_descs_ids=args["local_ids"][start:end],
            remote_block_descs_ids=args["remote_ids"][start:end],
            notif_id=b"",
            nbytes=posted,
            **args["fixed"],
        )
        if handle is None:
            # The request was failed and dropped; nothing more to post.
            self.remaining_bytes = 0
            return None, 0
        if _KV_RUNLOG and (log := kv_readlog()) is not None:
            local_breaks = _id_runs(args["local_ids"][start:end])
            joint = local_breaks | _id_runs(args["remote_ids"][start:end])
            log.read_note(
                64,
                handle,
                end - start,
                1 + int(np.count_nonzero(joint)),
                1 + int(np.count_nonzero(local_breaks)),
            )
            local_ids = args["local_ids"][start:end]
            log.read_note(
                69,
                handle,
                end - start,
                1
                + int(
                    np.count_nonzero(
                        _id_runs_either(local_ids, args["remote_ids"][start:end])
                    )
                ),
                1 + int(np.count_nonzero(_id_runs_either(local_ids))),
            )
        self._next = end
        self.remaining_bytes -= posted
        # The pacer asks about the piece with its request (_read_in_flight).
        return (self.request_id, handle), posted


def _model_bytes(
    vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
) -> tuple[int | None, int | None, int]:
    """two_slo: the bytes this rank reads for a MoE layer's Attention-side
    weights (attention, router, shared experts) and an FFN rank for an
    expert's, from the model's config (None: not known, as with MLA), and the
    KV bytes of a context token in a layer."""
    model_config = vllm_config.model_config
    config = model_config.hf_text_config
    width = cast("torch.dtype", model_config.dtype).itemsize
    tp = vllm_config.parallel_config.tensor_parallel_size
    spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
    kv_token = spec.page_size_bytes // spec.block_size
    hidden = config.hidden_size
    inter = getattr(config, "moe_intermediate_size", None)
    expert = 3 * hidden * inter * width if inter else None
    experts = next(
        (
            getattr(config, name)
            for name in ("n_routed_experts", "num_experts", "num_local_experts")
            if getattr(config, name, None)
        ),
        None,
    )
    if model_config.use_mla or not experts or not inter:
        return None, expert, kv_token
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    head_dim = getattr(config, "head_dim", None) or hidden // heads
    attention = hidden * head_dim * (2 * heads + 2 * kv_heads)
    shared_inter = inter * int(getattr(config, "n_shared_experts", 0) or 0)
    shared_inter += int(getattr(config, "shared_expert_intermediate_size", 0) or 0)
    shared = 3 * hidden * shared_inter
    attn_layer = ((attention + shared) // tp + hidden * experts) * width
    return attn_layer, expert, kv_token


def _note_two_slo(
    log: Any,
    d: pull_pacer.TwoSloDecision,
    fix: bool = False,
    cost: bool = False,
    time_lower: bool = False,
    cost_posted: bool = False,
    cost_fixed: bool = False,
) -> None:
    """two_slo: a step's decision as kinds 30 to 39 (and 46 with FIX, 55 with
    COST, 67 with TIME_LOWER, 68 with COST_FIXED)."""
    t_attn, t_ffn, t_dispatch, t_combine = (int(v * 1e9) for v in d.terms)
    a_0, a_tok, a_ctx = d.coef_attn
    f_0, f_exp, f_tok = d.coef_ffn
    log.note(30, int(d.t_rest * 1e6), int(d.t_plan * 1e6), int(d.last_step * 1e6))
    log.note(31, d.d, d.d_min, int(d.b))
    log.note(32, d.need, d.k, d.waiting)
    log.note(33, d.rule, d.position, d.want)
    log.note(34, d.over, d.short, d.extra)
    log.note(35, d.m, d.layers, d.tokens)
    log.note(36, t_attn, t_ffn, t_dispatch)
    log.note(37, t_combine, int(d.round * 1e9), int(d.ratio * 1e6))
    log.note(38, int(a_0 * 1e9), int(a_tok * 1e12), int(a_ctx * 1e12))
    log.note(39, int(f_0 * 1e9), int(f_exp * 1e9), int(f_tok * 1e12))
    if fix or cost:
        log.note(46, d.fix_free, d.fix_cap, int(d.fix_between * 1e6))
    if cost:
        # c_post (ns), c_rx (ps per byte), correlation x 1e6 (+ 1e7: merged);
        # COST_POSTED: the step before's Attention samples in place of c_post
        # (0), the correlation of the stages' time and KV bytes, + 1e8 x the
        # window's stages that posted KV (below COST_MIN_STAGES: c_rx kept).
        c_post, c_rx, corr, merged = d.cost
        mark = int(corr * 1e6) + (10_000_000 if merged else 0)
        if cost_posted:
            mark += 100_000_000 * d.cost_kv_stages
        first = d.cost_clean if cost_posted else int(c_post * 1e9)
        log.note(55, first, int(c_rx * 1e12), mark)
    if time_lower:
        log.note(67, d.time_bytes_want, d.time_position, int(d.time_rest * 1e6))
    if cost_fixed:
        log.note(68, int(d.fixed_gamma0 * 1e9), d.fixed_samples, d.fixed_ns)


# VLLM_NIXL_KV_POST_THREAD=1 (with the paced pull; unset: unchanged): a READ
# of the paced pull is made (make_prepped_xfer) where it is decided and posted
# (transfer) by a thread of its own. Over TCP, transfer() sends a request per
# descriptor on the calling thread (about 13 us each) and lets go of the GIL
# meanwhile, so the model thread goes on with its turn. Until the thread has
# posted it, the READ counts as in flight and its request as pending (its
# KV is not reported received). The interpreter's switch interval is set to
# at most VLLM_NIXL_KV_POST_THREAD_SWITCH_US (100), so that the thread gets
# the interpreter soon after a READ is handed over.
_POST_THREAD = os.environ.get("VLLM_NIXL_KV_POST_THREAD", "0") != "0"
# VLLM_NIXL_KV_RELEASE_IN_WAIT=1 (with the paced pull's FILL; unset:
# unchanged): a READ the pacer sees complete inside the step (it has read its
# telemetry then) is released in a later wait for partial sums, one a poll,
# instead of being checked again and released in get_finished; get_finished
# releases those still left without checking them.
_RELEASE_IN_WAIT = os.environ.get("VLLM_NIXL_KV_RELEASE_IN_WAIT", "0") != "0"
_POST_SWITCH_S = (
    float(os.environ.get("VLLM_NIXL_KV_POST_THREAD_SWITCH_US", "100")) * 1e-6
)


class NixlPullConnectorWorker(NixlBaseConnectorWorker):
    """Pull-specific (READ) worker logic."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # Software inbound link limit (srv3 tests, loopback only): a READ
        # counts as in flight until its bytes would have come in over it,
        # after what the link carries before (partial sums included).
        self._recv_link = link_pacer.pacer_from_env(_RECV_PREFIX)
        self._arrivals: dict[Any, tuple[int, int]] = {}
        pull_pacer.set_recv_link(self._recv_link)
        if self._recv_link is not None:
            logger.info(
                "KV pull inbound link limit: %.0f Mbit/s burst=%d B share=%s "
                "queue_ms=%s",
                self._recv_link.mbit,
                self._recv_link.burst,
                self._recv_link.share,
                self._recv_link.queue_ns / 1e6,
            )
        # Paced pull (pull_pacer.py): off unless VLLM_NIXL_KV_PULL_PACE is set.
        self._pacer: pull_pacer.PullPacer | None = None
        # Paced pull: the release notifications (engine, PP rank, rank,
        # message) each request sends once all its pieces are done.
        self._paced_release: dict[str, list[tuple[str, int, int, bytes]]] = {}
        if (pace := pull_pacer.PacerConfig.from_env()) is not None:
            self._pacer = pull_pacer.PullPacer(pace, self._read_in_flight)
            pull_pacer.set_active(self._pacer)
            if _KV_WAITMARK and (log := kv_readlog()) is not None:
                pull_pacer.set_wait_mark(functools.partial(log.note, 61))
            logger.info(
                "Paced KV pull: policy=%s start=%.2f Gbps fixed=%d B ratio=%.3f/%d "
                "margin=%.0f us wait_share=%.2f small=%d B late_steps=%d max_steps=%d "
                "ttft=%.0f ms tpot=%.1f ms on_conflict=%s act=%s",
                pace.policy,
                pace.rate * 8 / 1e9,
                pace.fixed_bytes,
                pace.ratio,
                pace.every,
                pace.margin_s * 1e6,
                pace.wait_share,
                pace.small_bytes,
                pace.late_steps,
                pace.max_steps,
                pace.ttft_s * 1e3,
                pace.tpot_s * 1e3,
                pace.on_conflict,
                pace.act,
            )
            if pace.policy == "two_slo":
                self._pacer.set_model_bytes(*_model_bytes(vllm_config, kv_cache_config))
                attn, ffn = self._pacer.coef_attn, self._pacer.coef_ffn
                logger.info(
                    "Paced KV pull two_slo: start a=%s us f=%s us (mem=%.0f GB/s) "
                    "fit=%s fit_window=%d ratio_window=%d stretch=%s late=%s "
                    "b_fixed=%s skip=%s fill=%s thread=%s switch_us=%g ahead=%s "
                    "end_wait=%s fix=%s recv_ms_per_mb=%g postlog=%s gap_after=%s "
                    "cost=%s post_every=%d deadline_tpots=%g",
                    ",".join(f"{v * 1e6:g}" for v in attn),
                    ",".join(f"{v * 1e6:g}" for v in ffn),
                    pace.mem_rate / 1e9,
                    pace.fit,
                    pace.fit_window,
                    pace.ratio_window,
                    pace.stretch,
                    pace.late_back and "back",
                    pace.b_fixed,
                    pace.skip,
                    pace.fill,
                    pace.thread,
                    sys.getswitchinterval() * 1e6,
                    pace.ahead,
                    pace.end_wait,
                    pace.fix,
                    pace.recv_s_per_byte * 1e9,
                    pace.postlog,
                    pace.gap_after or "off",
                    pace.cost,
                    pace.post_every,
                    pace.deadline_tpots,
                )
                # The receive cost fixes, on a line of their own so that the
                # start line above keeps its end (the launcher anchors it).
                logger.info(
                    "Paced KV pull two_slo fixes: b_cap=%s quiet=%d check_due=%s "
                    "post_thread=%s release_in_wait=%s steplog=%s waitmark=%s "
                    "runlog=%s combine_est=%s tpot_margin=%s ffn_gbps=%s "
                    "time_lower=%s cost_posted=%s cost_window=%d link_margin=%s "
                    "cost_form=%s cost_min_stages=%d cost_fixed=%s fill_cap=%s "
                    "waiting_sum=%s done_skip=%s fit_level_window=%s",
                    pace.b_cap,
                    pace.quiet,
                    pace.check_due,
                    _POST_THREAD,
                    _RELEASE_IN_WAIT,
                    _KV_STEPLOG,
                    _KV_WAITMARK,
                    _KV_RUNLOG,
                    pace.combine_est,
                    pace.tpot_margin,
                    pace.ffn_rate * 8 / 1e9,
                    pace.time_lower,
                    pace.cost_posted,
                    pace.cost_window,
                    pace.link_margin,
                    "outside_ratio" if pace.cost_posted else "-",
                    pace.cost_min_stages,
                    pace.cost_fixed,
                    pace.fill_cap,
                    pace.waiting_sum,
                    pace.done_skip,
                    pace.fit_level_window,
                )
        # RELEASE_IN_WAIT: the READs seen complete (request, handle,
        # telemetry), not released yet, and the step's counts for kind 63.
        self._done_seen: collections.deque | None = None
        if _RELEASE_IN_WAIT:
            if self._pacer is None or not self._pacer._fill:
                raise ValueError(
                    "VLLM_NIXL_KV_RELEASE_IN_WAIT=1 needs VLLM_NIXL_KV_PULL_PACE "
                    "with VLLM_NIXL_KV_PULL_PACE_FILL=1"
                )
            self._done_seen = collections.deque()
            self._waits_released = self._waits_release_ns = 0
            pull_pacer.set_poll_hook(self._release_one_seen)
        # POST_THREAD: the READs handed over (request, handle, ...), those
        # not posted yet, per request how many, and the failed posts for the
        # model thread to handle; the lock also guards _recving_transfers.
        self._post_q: queue.SimpleQueue | None = None
        if _POST_THREAD:
            if self._pacer is None or _POST_SWITCH_S <= 0:
                raise ValueError(
                    "VLLM_NIXL_KV_POST_THREAD=1 needs VLLM_NIXL_KV_PULL_PACE and "
                    "VLLM_NIXL_KV_POST_THREAD_SWITCH_US > 0"
                )
            self._post_lock = threading.Lock()
            self._post_queued: set[Any] = set()
            self._post_pending: dict[str, int] = {}
            self._post_failed: list[tuple[str, Any, Exception, str, int]] = []
            self._post_q = queue.SimpleQueue()
            sys.setswitchinterval(min(sys.getswitchinterval(), _POST_SWITCH_S))
            self._post_thread = threading.Thread(
                target=self._post_main, name="nixl-kv-post", daemon=True
            )
            self._post_thread.start()
            logger.info(
                "Paced KV pull: READs posted by a thread of their own, "
                "switch interval %.0f us",
                sys.getswitchinterval() * 1e6,
            )

    def _read_in_flight(self, piece: tuple[str, int]) -> bool:
        """For the pacer: asked until it answers no, once, for every piece.

        get_finished releases a READ it sees complete, possibly before the
        pacer has seen it: a handle no longer listed for its request has been
        released (complete or failed) and is not asked about again, since NIXL
        would read freed memory (seen as a segfault in getXferStatus).
        """
        request_id, handle = piece
        if self._post_q is not None and handle in self._post_queued:
            # POST_THREAD: handed over, not posted yet.
            return True
        if handle not in self._recving_transfers.get(request_id, ()):
            return False
        try:
            state = self.nixl_wrapper.check_xfer_state(handle)
            held = self._arrivals.get(handle)
            link = self._recv_link
            if held is not None and link is not None and link.share:
                held = (held[0], held[1] + link.shift_ns(*held))
            if state == "DONE" and held is not None and time.monotonic_ns() < held[1]:
                return True
            if state == "DONE" and self._pacer is not None:
                res = self.nixl_wrapper.get_xfer_telemetry(handle)
                seconds = res.xferDuration * 1e-6
                if held is not None:
                    seconds = max(seconds, (held[1] - held[0]) * 1e-9)
                self._pacer.note_done(res.totalBytes, seconds)
                if self._done_seen is not None:
                    self._done_seen.append((request_id, handle, res))
            return state == "PROC"
        except Exception:
            # get_finished reports the failure when it checks the handle.
            return False

    def _nixl_strict_sync(self) -> bool:
        # THREAD: the pacer's thread posts and checks READs too; POST_THREAD:
        # a thread posts them.
        return (
            os.environ.get("VLLM_NIXL_KV_PULL_PACE_THREAD", "0") != "0" or _POST_THREAD
        )

    def _pop_done_transfers(self, transfers: dict[str, list[int]]) -> set[str]:
        # THREAD: the pacer's thread must not ask about a handle released here.
        pacer = getattr(self, "_pacer", None)
        if pacer is None:
            return super()._pop_done_transfers(transfers)
        # POST_THREAD: the thread adds the READs it posts to ``transfers``.
        posts = (
            self._post_lock
            if getattr(self, "_post_q", None) is not None
            else contextlib.nullcontext()
        )
        with pacer.lock, posts:
            if self._done_seen is not None and transfers is self._recving_transfers:
                # RELEASE_IN_WAIT: those seen complete, without checking them.
                left = 0
                while self._release_seen(transfers):
                    left += 1
                if (log := kv_readlog()) is not None:
                    log.note(63, self._waits_released, self._waits_release_ns, left)
                self._waits_released = self._waits_release_ns = 0
            done = super()._pop_done_transfers(transfers)
            if transfers is self._recving_transfers:
                for req_id in done:
                    self._send_paced_release(req_id)
            return done

    def _release_seen(self, transfers: dict[str, list[int]]) -> bool:
        """RELEASE_IN_WAIT: release the oldest READ seen complete, as
        _pop_done_transfers does a complete one, if still listed (False: none
        left)."""
        assert self._done_seen is not None
        while self._done_seen:
            request_id, handle, res = self._done_seen.popleft()
            handles = transfers.get(request_id)
            if handles is None or handle not in handles:
                continue
            self.xfer_stats.record_transfer(res)
            if (log := kv_readlog()) is not None:
                log.finished(
                    1, handle, res.totalBytes, res.xferDuration, res.postDuration
                )
            self.nixl_wrapper.release_xfer_handle(handle)
            handles.remove(handle)
            self._arrivals.pop(handle, None)
            return True
        return False

    def _release_one_seen(self) -> None:
        """RELEASE_IN_WAIT: one READ seen complete, in a wait (poll)."""
        pacer = self._pacer
        if not self._done_seen or pacer is None:
            return
        posts = (
            self._post_lock if self._post_q is not None else contextlib.nullcontext()
        )
        w0 = time.perf_counter_ns()
        with pacer.lock, posts:
            released = self._release_seen(self._recving_transfers)
        if released:
            self._waits_released += 1
            self._waits_release_ns += time.perf_counter_ns() - w0

    def _has_pending_reads(self, req_id: str) -> bool:
        if self._pacer is not None and self._pacer.pending(req_id):
            return True
        # POST_THREAD: READs handed over and not posted (or failed) yet.
        return self._post_q is not None and self._post_pending.get(req_id, 0) > 0

    def _held_on_link(self, handle: Any) -> bool:
        held = self._arrivals.get(handle)
        if held is None:
            return False
        due = held[1]
        link = self._recv_link
        if link is not None and link.share:
            due += link.shift_ns(*held)
        if time.monotonic_ns() < due:
            return True
        del self._arrivals[handle]
        return False

    def _kv_step_end(self) -> None:
        pacer = self._pacer
        if pacer is None:
            return
        if self._post_q is not None and self._post_failed:
            self._post_failures()
        # GAP_AFTER: a receive not handled yet belongs to this step.
        pacer.flush_gap(every=True)
        before = pacer.pieces
        waiting = pacer.waiting_bytes
        if pacer.cfg.end_wait:
            pacer.wait_step()
        pacer.on_step_end()
        if (waiting or pacer.pieces != before) and (log := kv_readlog()) is not None:
            log.note(4, pacer.pieces, pacer.posted_bytes, pacer.waiting_bytes)
            log.note(5, int(pacer.rate), pacer.late, pacer.flushes)
            if pacer.cfg.by_deadline:
                log.note(6, pacer.step_need, pacer.step_posted, pacer.conflicts)
                log.note(7, int(pacer.step_time * 1e6), pacer.step_extra, pacer.missed)
        if pacer.cfg.policy == "two_slo" and (log := kv_readlog()) is not None:
            d = pacer.decision2
            log.note(40, d.end_combine, d.end_kv, int(d.end_length * 1e6))
            log.note(41, d.end_room, d.end_extra, d.late)
            if pacer.cfg.postlog:
                pt = pacer.post_times
                log.note(47, pt[0], pt[1], pt[2])
                log.note(48, pt[3], pt[4], pt[5])
                log.note(49, pt[6], pt[7], pt[10])
                log.note(50, pt[8], pt[9], pt[11])
                log.note(51, pt[12], pt[13], pt[14])
                log.note(53, pt[15], pt[16], pt[17])
                log.note(54, pt[18], pt[19], pt[20])
            if pacer.cfg.gap_after and pacer.gap_delays:
                delays = sorted(pacer.gap_delays)
                n = len(delays)
                log.note(
                    52,
                    int(delays[n // 2] * 1e9),
                    int(delays[min(n * 9 // 10, n - 1)] * 1e9),
                    n,
                )
            log.note(
                42,
                *(
                    -1 if t < 0 else int(t * 1e6)
                    for t in (d.end_first_wait, d.end_first_gap, d.end_last_gap)
                ),
            )
            if pacer.cfg.fill:
                log.note(
                    43,
                    int(pacer.alpha * 1e6),
                    pacer.b_sample_count,
                    pacer.on_time_step,
                )
                log.note(
                    45,
                    pacer.alpha_sample_count,
                    int(pacer.b_measured),
                    pacer.b_sample_step,
                )
                log.note(
                    60,
                    pacer.windows_step,
                    pacer.window_fallback_step,
                    pacer.quiet_skip_step,
                )
                if pacer.cfg.combine_est:
                    log.note(
                        65,
                        pacer.ce_cut_step,
                        int(pacer.ce_cut_bytes_step),
                        pacer.ce_held_step,
                    )
                    for error in pacer.ce_errors:
                        log.note(66, int(error * 1e9), 0, 0)
                    pacer.ce_errors.clear()
            if pacer.cfg.thread or pacer.cfg.ahead or pacer.cfg.end_wait:
                log.note(
                    44,
                    pacer.step_looks,
                    int(pacer.step_held * 1e6),
                    pacer.step_ahead,
                )

    def _handle_failed_transfer(self, req_id: str, handle: int | None):
        self._arrivals.pop(handle, None)
        if self._pacer is not None:
            self._pacer.drop(req_id)
            # A failed READ sends no release (NIXL does not send a failed
            # READ's notification either): the producer frees the blocks when
            # their lease ends.
            self._paced_release.pop(req_id, None)
        super()._handle_failed_transfer(req_id, handle)

    def _send_paced_release(self, req_id: str) -> None:
        """Paced pull: the producer's release notifications of ``req_id``,
        every piece of which is done."""
        for engine_id, pp_rank, rank, notif_id in self._paced_release.pop(req_id, ()):
            agent_name = None
            try:
                agent_name = self._remote_agents[engine_id][(pp_rank, rank)]
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=req_id,
                    error=e,
                    dst_engine_id=engine_id,
                    remote_rank=rank,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()

    def shutdown(self):
        done_seen = getattr(self, "_done_seen", None)
        if done_seen is not None:
            pull_pacer.set_poll_hook(None)
            done_seen.clear()
        post_q = getattr(self, "_post_q", None)
        if post_q is not None:
            post_q.put(None)
            self._post_thread.join(timeout=2.0)
            for handle in list(self._post_queued):
                self.nixl_wrapper.release_xfer_handle(handle)
            self._post_queued.clear()
        pacer = getattr(self, "_pacer", None)
        if pacer is not None:
            pacer.clear()
            pull_pacer.set_active(None)
            pull_pacer.set_wait_mark(None)
        super().shutdown()

    def _desc_nbytes(self, desc_ids: np.ndarray, block_size_ratio: float) -> np.ndarray:
        """Bytes behind each local descriptor (the block length of its region)."""
        lens = np.asarray(self.block_len_per_layer, dtype=np.int64)
        if len(lens) == 0:
            return np.full(len(desc_ids), 1 << 15, dtype=np.int64)
        num_blocks = max(int(self.dst_num_blocks[self.engine_id] * block_size_ratio), 1)
        regions = np.minimum(np.asarray(desc_ids) // num_blocks, len(lens) - 1)
        return lens[regions] // max(int(block_size_ratio), 1)

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """
        Start loading by triggering non-blocking nixl_xfer.
        We check for these trnxs to complete in each step().
        """
        if _KV_STEPLOG:
            w0, c0 = time.perf_counter_ns(), time.thread_time_ns()
            begin_ns = 0
        if metadata.kvhash_send:
            self._kvhash_send.update(metadata.kvhash_send)
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_logical_kv_block
            )
            assert meta.remote is not None
            # Remote block IDs are kept logical here; expanded in
            # _read_blocks_for_req using the remote engine's phys ratio.
            remote_engine_id = meta.remote.engine_id
            logger.debug(
                "start_load_kv for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            # always store metadata for failure recovery
            self._recving_metadata[req_id] = meta
            if remote_engine_id not in self._remote_agents:
                # Initiate handshake with remote engine to exchange metadata.
                with self._handshake_lock:
                    if remote_engine_id not in self._remote_agents:
                        self._background_nixl_handshake(req_id, remote_engine_id, meta)
                        continue

            # Handshake already completed, start async read xfer.
            self._read_blocks_for_req(req_id, meta)

        # Start transfers for requests whose handshakes have now finished.
        while not self._ready_requests.empty():
            self._read_blocks_for_req(*self._ready_requests.get_nowait())

        # Keep around the requests that have been part of a batch. This is
        # needed because async scheduling pushes the misalignment between the
        # moment in which requests expiration is set (P side) and the moment in
        # which blocks are read from D. As P can now more easily lag behind D
        # while processing the next batch, we make sure to only set an
        # expiration for requests that have not been read from D yet.
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)

        # Remove all requests that are not to be processed (eg aborted).
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            # We should never get an abort after setting an expiry timer
            assert req_id not in self._reqs_to_send

        # Add to requests that are waiting to be read and track expiration.
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                self._reqs_to_send[req_id] = expiration_time

        # Send heartbeats to P-side engines to keep KV blocks alive while
        # requests sit in the D scheduler WAITING queue.
        self._send_heartbeats(metadata)

        if self._pacer is not None:
            if _KV_STEPLOG:
                b0 = time.perf_counter_ns()
            mb_tokens = None
            if self._pacer.cfg.policy == "two_slo":
                # The step's micro-batches (padded), as the forward splits it.
                forward = (
                    get_forward_context() if is_forward_context_available() else None
                )
                if forward is not None and forward.ubatch_slices:
                    mb_tokens = [u.num_tokens for u in forward.ubatch_slices]
                elif forward is not None and forward.batch_descriptor is not None:
                    mb_tokens = [forward.batch_descriptor.num_tokens]
                elif metadata.step_tokens:
                    mb_tokens = [metadata.step_tokens]
            self._pacer.on_step_begin(
                metadata.step_tokens, mb_tokens, metadata.step_context
            )
            if self._pacer.cfg.policy == "two_slo" and (log := kv_readlog()):
                cfg = self._pacer.cfg
                _note_two_slo(
                    log,
                    self._pacer.decision2,
                    cfg.fix,
                    cfg.cost,
                    cfg.time_lower,
                    cfg.cost_posted,
                    cfg.cost_fixed,
                )
            if _KV_STEPLOG:
                begin_ns = time.perf_counter_ns() - b0
        if _KV_STEPLOG and (log := kv_readlog()) is not None:
            log.note(
                56,
                time.perf_counter_ns() - w0,
                begin_ns,
                time.thread_time_ns() - c0,
            )

    def _is_turn2_read_expired(self, meta: ReqMeta) -> bool:
        """Whether D's cached blocks for this turn-2 readback have (nearly) expired."""
        assert meta.remote is not None
        blocks_expiry_time = meta.remote.blocks_expiry_time
        # Deadline may be absent (router may not forward it) -> read as usual.
        if blocks_expiry_time is None or not meta.local_physical_block_ids:
            return False
        clock_offset = self._engine_clock_offset[meta.remote.engine_id]
        deadline = blocks_expiry_time - clock_offset
        return time.perf_counter() + _KV_BLOCKS_EXPIRY_SAFETY_MARGIN >= deadline

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        # Update last activity from this remote. Mind that cleanup is done on main
        # thread (this one), so we don't race on this structure.
        self._engine_last_active[engine_id] = time.perf_counter()

        if self._bidirectional_kv_xfer_enabled and self._is_turn2_read_expired(meta):
            logger.warning(
                "Declining expired remote read for %s from engine %s.",
                req_id,
                engine_id,
            )
            self.xfer_stats.record_kv_expired_req()
            self._handle_failed_transfer(req_id, None)
            return

        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        meta.remote.block_ids = self._logical_to_kernel_block_ids(
            meta.remote.block_ids,
            remote_info.remote_physical_blocks_per_logical,
        )
        remote_block_ids = meta.remote.block_ids
        local_block_ids = meta.local_physical_block_ids
        num_groups = len(local_block_ids)
        read_specs = [
            ReadSpec(
                remote_rank=rank,
                local_block_ids=[
                    list(local_block_ids[g])
                    if rank in plan.source_ranks_per_group[g]
                    else []
                    for g in range(num_groups)
                ],
                remote_block_ids=[
                    list(remote_block_ids[g])
                    if rank in plan.source_ranks_per_group[g]
                    else []
                    for g in range(num_groups)
                ],
            )
            for rank in plan.all_source_ranks
        ]

        pp_slices = self._pp_region_slices.get(engine_id)
        if pp_slices:
            # PP-sharded producer: one READ per PP rank, each into the local
            # regions of the layers that rank holds. Every PP rank gets its
            # own completion notification, so it frees the blocks it holds.
            local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                remote_info.remote_block_size
            ]
            for pp_rank, (region_start, num_regions) in sorted(pp_slices.items()):
                for spec in read_specs:
                    self._read_blocks(
                        read_spec=spec,
                        request_id=req_id,
                        dst_engine_id=engine_id,
                        remote_request_id=meta.remote.request_id,
                        local_xfer_side_handle=local_xfer_side_handle,
                        remote_xfer_side_handle=self._pp_dst_xfer_side_handles[
                            engine_id
                        ][(pp_rank, spec.remote_rank)],
                        remote_pp_rank=pp_rank,
                        region_start=region_start,
                        num_regions=num_regions,
                    )
            return

        # D may have to perform multiple reads from different remote ranks.
        # MLA opt: when P TP > D TP, only a single read is executed for
        # the first remote rank (cache is duplicated)..
        if self.use_mla and tp_ratio < 0:
            assert len(read_specs) == 1

        for i, spec in enumerate(read_specs):
            remote_block_size = remote_info.remote_block_size
            logger.debug(
                "Remote agent %s available, calling _read_blocks"
                " on remote rank %s with remote block size %s for req %s",
                meta.remote.engine_id,
                spec.remote_rank,
                remote_block_size,
                req_id,
            )
            # Get side handles.
            if tp_ratio < 0 and not self.use_mla:
                assert remote_block_size == self.block_size
                # Remote tp_size > local tp_size: we must perform multiple
                # reads. Get the memory chunk onto which we will write to.
                local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[tp_ratio][i]
            else:
                # Single read from remote, we write to the whole memory region.
                # Also handle remote block size different from local block size.
                local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                    remote_block_size
                ]

            # Destination handle: remote_engine_id -> remote_rank -> handle.
            remote_xfer_side_handle = self.dst_xfer_side_handles[meta.remote.engine_id][
                spec.remote_rank
            ]

            self._read_blocks(
                read_spec=spec,
                request_id=req_id,
                dst_engine_id=meta.remote.engine_id,
                remote_request_id=meta.remote.request_id,
                local_xfer_side_handle=local_xfer_side_handle,
                remote_xfer_side_handle=remote_xfer_side_handle,
            )

        if self.use_mla and tp_ratio < 0 and read_specs:
            # ..but we still need to notify the other remote ranks that we
            # have the blocks we need so they can update the request state.
            notif_id = f"{meta.remote.request_id}:{self.world_size}".encode()
            remote_agents = self._remote_agents[meta.remote.engine_id]
            for rank_to_notify, agent in remote_agents.items():
                if rank_to_notify != (0, read_specs[0].remote_rank):
                    self.nixl_wrapper.send_notif(agent, notif_msg=notif_id)

    def _read_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        remote_xfer_side_handle: int,
        remote_pp_rank: int = 0,
        region_start: int = 0,
        num_regions: int | None = None,
    ):
        """
        Post a READ point-to-point xfer request from a single local worker to
        a single remote worker.

        For one rank of a PP-sharded producer, ``num_regions`` is the number of
        regions that rank holds and ``region_start`` their first local region.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        if block_size_ratio > 1:
            # TODO (NickLucche) assume HMA is off. Change to handle multiple KV groups.
            assert not self._is_hma_required
            local_block_ids0 = local_block_ids[0] if local_block_ids else []
            remote_block_ids0 = remote_block_ids[0]
            local_block_ids_mapped = self.get_mapped_blocks(
                np.asarray(local_block_ids0), block_size_ratio
            ).tolist()
            if len(local_block_ids_mapped) > len(remote_block_ids0):
                # NOTE:
                # get_mapped_blocks will always expand block_ids for n times.
                # ex:
                # prefill block_ids with block_size as 4:
                # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
                # Local decode block_ids with block_size as 16: [1, 2, 3]
                # expanded decode block_ids with get_mapped_blocks from [1, 2, 3] to
                # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
                # Then we clip local to align with prefill
                # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] to
                # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
                local_block_ids_mapped = local_block_ids_mapped[
                    : len(remote_block_ids0)
                ]
            local_block_ids = [local_block_ids_mapped] if local_block_ids_mapped else []
            remote_block_ids = [remote_block_ids0]
        # NOTE(rob): having the staging blocks be on the READER side is
        # not going to work well (since we will have to call rearrange tensors).
        # after we detect the txn is complete (which means we cannot make the
        # read trxn async easily). If we want to make "READ" happen cleanly,
        # then we will need to have the staging blocks on the remote side.

        # NOTE(rob): according to nvidia the staging blocks are used to
        # saturate IB with heterogeneous TP sizes.

        # Number of D TP workers that will read from dst P. Propagate info
        # on notification so that dst worker can wait before freeing blocks.
        notif_id = f"{remote_request_id}:{self.world_size}".encode()

        # Full prefix cache hit: do not need to read remote blocks,
        # just notify P worker that we have the blocks we need.
        if len(local_block_ids) == 0:
            # A full prefix cache hit is indicated with an empty list.
            agent_name = self._remote_agents[dst_engine_id][
                (remote_pp_rank, remote_rank)
            ]
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=request_id,
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()
            return

        assert (
            len(remote_block_ids)
            == len(local_block_ids)
            == len(self.kv_cache_config.kv_cache_groups)
        )
        remote_physical_per_logical = remote_info.remote_physical_blocks_per_logical
        local_block_ids, remote_block_ids = self._apply_prefix_caching(
            local_block_ids, remote_block_ids, remote_physical_per_logical
        )
        if _KV_HASHLOG_PATH:
            pairs = self._kvhash_recv.setdefault(request_id, (remote_request_id, []))[1]
            for local_group, remote_group in zip(local_block_ids, remote_block_ids):
                pairs.extend(zip(local_group, remote_group))

        # NOTE (nicolo) With homogeneous TP, each TP worker loads KV from
        # corresponding rank. With heterogeneous TP, fixing D>P, the D tp
        # workers will issue xfers to parts of the P worker remote kv caches.

        # Get descs ids.
        remote_block_descs_ids = self._compute_desc_ids(
            block_ids=remote_block_ids,
            dst_num_blocks=self.dst_num_blocks[dst_engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
            num_regions=num_regions,
        )
        local_block_descs_ids = self._compute_desc_ids(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=block_size_ratio,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            region_start=region_start,
            num_regions=num_regions,
        )

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)

        fixed: dict[str, Any] = dict(
            dst_engine_id=dst_engine_id,
            remote_rank=remote_rank,
            local_xfer_side_handle=local_xfer_side_handle,
            remote_xfer_side_handle=remote_xfer_side_handle,
            remote_pp_rank=remote_pp_rank,
        )
        if self._pacer is not None:
            # Listed for get_finished even before its first piece is posted.
            self._recving_transfers.setdefault(request_id, [])
            self._paced_release.setdefault(request_id, []).append(
                (dst_engine_id, remote_pp_rank, remote_rank, notif_id)
            )
            meta = self._recving_metadata.get(request_id)
            self._pacer.add(
                _PacedRead(
                    self,
                    request_id,
                    self._desc_nbytes(local_block_descs_ids, block_size_ratio),
                    dict(
                        local_ids=local_block_descs_ids,
                        remote_ids=remote_block_descs_ids,
                        fixed=fixed,
                    ),
                    ttft_start=(
                        meta.remote.ttft_start
                        if meta is not None and meta.remote is not None
                        else None
                    ),
                )
            )
            return
        nbytes = 0
        if self._recv_link is not None:
            nbytes = int(
                self._desc_nbytes(local_block_descs_ids, block_size_ratio).sum()
            )
        self._post_read(
            request_id,
            local_block_descs_ids=local_block_descs_ids,
            remote_block_descs_ids=remote_block_descs_ids,
            notif_id=notif_id,
            nbytes=nbytes,
            **fixed,
        )

    def _post_read(
        self,
        request_id: str,
        dst_engine_id: str,
        remote_rank: int,
        local_xfer_side_handle: int,
        local_block_descs_ids: np.ndarray,
        remote_xfer_side_handle: int,
        remote_block_descs_ids: np.ndarray,
        notif_id: bytes,
        remote_pp_rank: int = 0,
        nbytes: int = 0,
    ) -> Any | None:
        """Post one READ of ``nbytes``; returns its handle, or None if it could
        not be posted."""
        # Prepare transfer with Nixl.
        handle = None
        pt = self._pacer.postlog_in_gap() if self._pacer is not None else None
        post_start_ns = time.monotonic_ns()
        try:
            handle = self.nixl_wrapper.make_prepped_xfer(
                "READ",
                local_xfer_side_handle,
                local_block_descs_ids,
                remote_xfer_side_handle,
                remote_block_descs_ids,
                notif_msg=notif_id,
            )
            if self._post_q is not None:
                # POST_THREAD: the thread posts it (_post_main).
                made_ns = time.monotonic_ns()
                with self._post_lock:
                    self._post_queued.add(handle)
                    pending = self._post_pending.get(request_id, 0)
                    self._post_pending[request_id] = pending + 1
                self._post_q.put(
                    (
                        request_id,
                        handle,
                        nbytes,
                        made_ns,
                        made_ns - post_start_ns,
                        len(local_block_descs_ids),
                        remote_pp_rank,
                        dst_engine_id,
                        remote_rank,
                    )
                )
                if pt is not None:
                    pt[15] += made_ns - post_start_ns
                    pt[17] += time.monotonic_ns() - made_ns
                    pt[18] += 1
                return handle

            # Begin async xfer.
            if pt is None:
                self.nixl_wrapper.transfer(handle)
            else:
                made_ns, cpu0 = time.monotonic_ns(), time.thread_time_ns()
                self.nixl_wrapper.transfer(handle)
                sent_ns = time.monotonic_ns()
                pt[20] += time.thread_time_ns() - cpu0
            if (log := kv_readlog()) is not None:
                log.posted(
                    handle,
                    len(local_block_descs_ids),
                    time.monotonic_ns() - post_start_ns,
                    remote_pp_rank,
                )
            if pt is not None:
                pt[15] += made_ns - post_start_ns
                pt[16] += sent_ns - made_ns
                pt[17] += time.monotonic_ns() - sent_ns
                pt[18] += 1

            if self._recv_link is not None:
                now = time.monotonic_ns()
                self._arrivals[handle] = (now, self._recv_link.arrival_ns(nbytes, now))
            # Use handle to check completion in future step().
            self._recving_transfers[request_id].append(handle)
            return handle
        except Exception as e:
            # mark all (logical) blocks for this request as invalid
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Marking blocks as invalid",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            self._handle_failed_transfer(request_id, handle)
            return None

    def _post_main(self) -> None:
        """POST_THREAD: post the READs handed over, in order."""
        assert self._post_q is not None
        while (item := self._post_q.get()) is not None:
            (
                request_id,
                handle,
                nbytes,
                queued_ns,
                make_ns,
                descs,
                pp_rank,
                dst_engine_id,
                remote_rank,
            ) = item
            t0, c0 = time.monotonic_ns(), time.thread_time_ns()
            error: Exception | None = None
            try:
                self.nixl_wrapper.transfer(handle)
            except Exception as e:
                error = e
            t1, c1 = time.monotonic_ns(), time.thread_time_ns()
            if error is None:
                if (log := kv_readlog()) is not None:
                    log.posted(handle, descs, make_ns + t1 - t0, pp_rank)
                    log.read_note(62, handle, t0 - queued_ns, t1 - t0, c1 - c0)
                if self._recv_link is not None:
                    arrival = self._recv_link.arrival_ns(nbytes, t1)
                    self._arrivals[handle] = (t1, arrival)
            with self._post_lock:
                if error is None:
                    # Listed before it leaves the hand-over set, so that a
                    # look without the lock always finds it in one of them.
                    self._recving_transfers[request_id].append(handle)
                    self._post_pending[request_id] -= 1
                    if not self._post_pending[request_id]:
                        del self._post_pending[request_id]
                else:
                    # Handled (and no longer pending) on the model thread.
                    self._post_failed.append(
                        (request_id, handle, error, dst_engine_id, remote_rank)
                    )
                self._post_queued.discard(handle)

    def _post_failures(self) -> None:
        """POST_THREAD: the posts that failed, as _post_read handles them."""
        with self._post_lock:
            failed, self._post_failed = self._post_failed, []
        for request_id, handle, error, dst_engine_id, remote_rank in failed:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Marking blocks as invalid",
                error=error,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            self._handle_failed_transfer(request_id, handle)
            with self._post_lock:
                self._post_pending[request_id] -= 1
                if not self._post_pending[request_id]:
                    del self._post_pending[request_id]

    def _get_new_notifs(self) -> set[str]:
        """
        Get req_ids which got a remote xfer message. When multiple consumers
        are reading from the same producer (heterogeneous TP scenario), wait
        for all consumers to be done pulling.

        Also handles heartbeat notifications ("HB:req1,req2,...") by
        extending the lease on the referenced requests.
        """
        assert self.transfer_topo is not None
        notified_req_ids: set[str] = set()
        for notifs in self.nixl_wrapper.get_new_notifs().values():
            for notif in notifs:
                msg = notif.decode("utf-8")

                # Handle heartbeat messages from D-side.
                if msg.startswith("HB:"):
                    self._handle_heartbeat(msg[3:])
                    continue

                req_id, tp_size = msg.rsplit(":", 1)
                if (
                    req_id not in self._reqs_to_send
                    and req_id not in self._reqs_to_process
                ):
                    logger.error(
                        "Potentially invalid KV blocks for "
                        "unrecognized request %s were retrieved by "
                        "a decode worker. They may have expired.",
                        req_id,
                    )
                    continue

                # NOTE: `tp_ratio` is the opposite when swapping local<>remote
                n_consumers = int(tp_size)
                tp_ratio = self.transfer_topo.tp_ratio(n_consumers)

                # Number of reads *per producer* to wait for.
                # When remote D TP > local P TP we expect `tp_ratio` reads.
                consumers_per_producer = (
                    -tp_ratio if n_consumers > self.world_size else 1
                )

                self.consumer_notification_counts_by_req[req_id] += 1
                # Wait all consumers (D) to be done reading before freeing.
                if (
                    self.consumer_notification_counts_by_req[req_id]
                    == consumers_per_producer
                ):
                    notified_req_ids.add(req_id)
                    del self.consumer_notification_counts_by_req[req_id]
                    self._reqs_to_process.remove(req_id)
                    self._reqs_to_send.pop(req_id, None)
        return notified_req_ids
