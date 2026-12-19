# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[theseus plan18] Paced pull: READ a request's KV in pieces placed where the
decode engine cannot use its own inbound communication anyway.

A pull consumer posts the whole KV of a request at once, at the start of a
step. On a link shared with the engine's per-layer communication (the partial
sums coming back to an AFD Attention rank), that fills the inbound link for
the length of the transfer and every receive of the step queues behind it.

With ``VLLM_NIXL_KV_PULL_PACE`` set, the worker hands its READs to a
``PullPacer`` instead of posting them, and the communication code reports
three moments of each of its receives:

* ``on_inbound_gap(nbytes)``: it has just received the ``nbytes`` it was
  waiting for and goes on to compute. Until that computation is over it will
  not look at the next receive, so a receive that arrives meanwhile loses
  nothing by queueing behind KV, as long as it is in by then. The pacer posts
  one piece that fits: own computation time, plus the part of the wait that
  has almost always been there (``WAIT_SHARE`` of its recent low value),
  minus the time to take in the next receive (taken as ``nbytes``).
* ``on_inbound_wait()``: the computation is over and it starts waiting for
  the next receive. The time since ``on_inbound_gap`` is its own computation
  time, the only thing the piece above is sized from.
* ``on_inbound_poll()``: called while it waits. The pacer posts small pieces
  one after another until the gap has taken its share (below), so the receive
  it waits for is held up by one small piece at most.

At most one piece is in flight, so KV never queues up on the link, and a
piece that turns out too long delays one receive by less than its own length.

The step gives two more places and a deadline:

* The last receive of a step: nothing arrives until the first receive of the
  next step, so the piece is sized for that window; ``on_step_begin`` does the
  same with what is left of it for requests that have just come.
* A request only joins at a step boundary, so its KV is spread evenly over
  the receives left in the step rather than taken as fast as it fits; what
  does not fit goes on in the next step. A request that has waited
  ``late_steps`` steps takes its even share whether it fits or not: the
  receives are held up a little each instead of the request waiting on.
* ``on_step_end``: a step without receives has no communication to protect
  (no forward, or an engine that does not report), so everything is posted. A
  request that has waited ``max_steps`` steps is posted in full as well (a
  bound for a deployment that left too little room, not the way it works).

The rate at which KV arrives is measured from the finished pieces
(``note_done``), starting from ``VLLM_NIXL_KV_PULL_PACE_GBPS``.

[theseus plan21] ``slo``: the pieces of ``gap`` (the same receives, the same
small pieces while waiting, the same quiet windows), with the amount of a step
set by the SLOs instead of by the age of a request:

* At least what the TTFT deadlines need. A request's deadline is the start of
  its TTFT (``ttft_start``: the decode's arrival time less the time the router
  reports it spent before) plus ``VLLM_NIXL_KV_PULL_PACE_TTFT_MS``, less one
  step for the first token. Requests are served earliest deadline first, and
  the step takes the largest of (KV of the requests up to a deadline) / (steps
  left before it).
* What fits in the idle time anyway (the ``gap`` pieces) is always taken.
* Beyond that, a step may take what the TPOT slack carries: the measured step
  time below ``VLLM_NIXL_KV_PULL_PACE_TPOT_MS``, at the arrival rate. A
  deadline that needs more is a conflict: by default the deadline wins
  (``VLLM_NIXL_KV_PULL_PACE_ON_CONFLICT=ttft``), with ``tpot`` the slack caps
  it and the request may miss its deadline.

So with room in the TTFT the KV only takes the idle time, and a request close
to its deadline takes the TPOT slack. Nothing is fixed in advance: the step
time, the idle time and the rate are the measured ones. ``late_steps`` and
``max_steps`` do not apply.

[theseus plan22] ``two_slo``: the pieces of ``slo``, with the KV ``K`` a step
takes and the position of the format rule ``two_slo`` decided at the step's
start from the step's own inputs (``_decide_two``). With ``B`` the inbound
rate, ``D`` the partial sums of the step in the position it uses (the
previous step's per position, times this step's tokens over its tokens),
``D_min`` those in the least accurate position allowed and ``T_P`` =
``TPOT_MS``:

* ``T_rest`` = MoE layers x the largest of four terms of a layer, the
  Attention computation of the step's micro-batches, their FFN computation,
  their dispatches (the larger of this rank's port and an FFN rank's) and
  their partial sums on an FFN rank's port (both at ``B``, or with
  ``FFN_GBPS=<Gbit/s>`` at the FFN ranks' link rate when it differs from the
  Attention's), times the mean of (measured step
  time - the KV taken past the room at ``B``) / max(computed ``T_rest``,
  ``D / B``) over the last ``RATIO_WINDOW`` steps (before four: the last
  measured step time). A micro-batch's Attention takes ``a_0 + a_tok x tokens
  + a_ctx x context`` and its FFN computation ``f_0 + f_exp x active experts
  + f_tok x received tokens`` (``T_ATTN_US``, ``T_FFN_US``; without them the
  bytes read over ``MEM_GBS``). With ``FIT`` the coefficients are fitted at
  every step's start to samples: an Attention micro-batch's tokens, context
  and time from its partial sums to its next wait, measured here, and an FFN
  rank's active experts, rows and GPU time per micro-batch, which come with
  the partial sums (``on_ffn_sample``). While the samples since the last fit
  have the inputs of those before (within 1%), the batch has not changed:
  the slopes stay and ``a_0``, ``f_0`` are fitted to the new samples; else
  least squares over the last ``FIT_WINDOW`` samples.
* ``K_need``: the most that the KV of the requests up to a deadline needs per
  step left before it (earliest deadline first), the steps left being
  ``floor(time left / max(T_rest, D / B)) - 1``, at least 1. The deadline is
  the start of the request's TTFT plus ``TTFT_MS``, less ``DEADLINE_TPOTS``
  (0) times ``TPOT_MS``: once the KV is in, the step that notices it and the
  first decode step still come before the first token.
* Rule 1, ``D + K_need <= T_rest x B``: the room of the step, up to
  ``T_rest x B - D``. Rule 2, ``<= T_P x B``: ``K_need``. Rule 3, ``D_min +
  K_need <= T_P x B``, and rule 4, beyond: ``T_P x B - D``. What a step takes
  past ``T_rest x B - D`` goes in even shares to its receives, and it takes
  no more than ``K`` in all. Rule 0: the step is not decided by these
  (nothing measured yet, or ``T_rest > T_P``): the room only.
* The position it wants: the most accurate one with ``D(p) + K_need <= T_P x
  B`` (else the least accurate allowed), whatever the rule; the format rule
  sends it with the dispatches and every rank uses what the FFN ranks return
  from its next step on. ``TPOT_MARGIN=<f>`` (0 < f <= 1, default 1) puts
  ``f x T_P x B`` in that place (lowering and raising alike), so that the
  step's own costs outside the layers (its start and end) fit in what is
  left; the rules and ``K`` stay as they are. ``TIME_LOWER=1``: it is also
  at least the most accurate position whose ``T_rest(p)`` (the dispatch and
  partial-sum terms at ``D(p)``, times the ratio) is at most ``f x T_P``, or
  when none is, the most accurate one within 1% of the least ``T_rest(p)``
  (it lowers only as far as that makes the step shorter); the rules and
  ``K`` stay as they are, and raising is left to the bytes as before.

``FIX=1`` (Plan 22, measured on a small host): the Attention host spends time
on the KV it receives, about ``RECV_MS_PER_MB`` (default 1.0) per MB, so a
step that receives ``K`` takes ``ratio x layers x max(t_attn + c x K / layers,
t_ffn, t_dispatch, t_combine)``; the free room is the KV that leaves it at
``T_rest`` (none when Attention decides the step), and the stretch rules take
at most the KV that keeps it within the target. The ratio is the measured
step over the step computed with the KV it posted, the Attention samples of
the fit come only from stages without KV in flight, and the target is ``T_P``
less the median time between steps (TPOT is the time from a token to the
next).

``COST_POSTED=1`` (with ``COST=1`` and ``B_FIXED=1``, Plan 22): the Attention
host's time for the KV is one cost per byte posted, ``gamma``: the slope of a
stage's time less the Attention model against the KV bytes posted in the
stage, by least squares over the last ``COST_WINDOW`` (1024) stages, held
toward the start value (``COST_RX_MS_PER_MB`` + ``COST_POST_US`` over a post's
bytes) by ``_COST_PRIOR`` stages' weight, at least 0; while fewer than
``COST_MIN_STAGES`` (64; 0: none) of the window's stages posted KV, ``gamma``
keeps its value (the start value until then). The Attention model is fitted
only from stages that posted no KV. The Attention host's time for ``K`` adds
to the step once, outside the ratio: a step that takes ``K`` takes
``max(r x layers x t_attn + gamma x K, r x layers x max(t_ffn, t_dispatch,
t_combine), (D + K) / B)``, ``r`` the ratio; so the ratio is the most ``r``
with that within the measured step, for the ``K`` the step posted (``min((last
- gamma x K) / (layers x t_attn), last / max(layers x other, (D + K) / B))``),
nothing taken off. The rules take ``K`` within ``TPOT_MARGIN x T_P`` (rule 0
when ``T_rest`` is beyond it).

Why the ``gamma x K`` term exists: it corrects for a setup short on CPU
resources. Our GPU budget did not allow batches large enough to make the GPU
the bottleneck, and the hosts we ran on had limited CPU resources. In that
setup, receiving KV made a step longer even without network contention
between the KV and the partial sums, because the software that handles them
competes for the host CPU. This term accounts for that time. CPU resources
are usually sufficient, and then this is not expected to be an issue.

``COST_FIXED=1`` (with ``COST_POSTED=1``, Plan 22): a step that takes KV costs
the Attention host a fixed time ``gamma_0`` besides ``gamma`` per byte (the
READs planned and posted at its start, their receives in its stages), both
fitted per step. A step that posted no KV and had none arriving is a baseline
of its cell (micro-batches, format position, tokens // 8): the last
``_FIXED_CELL`` (16) of a cell, those of the last ``_FIXED_AGE`` (2048) steps
counted. A step that posted ``K`` > 0 has ``extra``, its measured time less the
median of its cell's baselines (with the cells a token bin on either side
when fewer than ``_FIXED_NEAR`` (3)); ``gamma_0`` and ``gamma``, at least 0,
come from least squares of ``extra`` against ``K`` over the last
``_FIXED_WINDOW`` (256) such steps, every ``_FIXED_EVERY`` (4) steps. With
fewer than ``_FIXED_MIN`` (32), both keep their values (``gamma_0`` 0 and
COST_POSTED's ``gamma`` until the first fit). A step that takes ``K`` > 0
takes ``max(r x layers x t_attn + gamma_0 + gamma x K, ...)``: the ratio's
candidate leaves ``gamma_0`` out as well, and the rules' CPU side counts it
for any ``K`` > 0.

``FILL_CAP=1`` (two_slo, Plan 22): rule 2 takes what waits up to the cap (the
most ``K`` within the target step, what rules 3 and 4 take), at least
``K_need``, in place of ``K_need``. A step that takes KV pays its fixed time
once, so the KV comes in fewer steps; no step goes past the target.

``WAITING_SUM=1`` (Plan 22): the bytes waiting (``waiting_bytes``, read at
every receive with FILL) come from a running sum, kept as reads are queued,
posted and dropped, in place of a sum over the queue at every read; the
same bytes, in a time that does not grow with the queue.

``DONE_SKIP=1`` (two_slo, Plan 22): once a post finds that no piece of the
first read fits in what is left of the step's ``K``, FILL's windows up to
the step's last receive are not worked out (the room, the share, the pieces):
every post of the step is capped by that ``K``, so they would post nothing
until the step ends or the queue changes (``add``, ``drop``). Such a window
keeps its estimate of the time to the next receive and its counts.

``FIT_LEVEL_WINDOW=1`` (two_slo with ``FIT``, Plan 22): while the batch has
not changed (the slopes stay), ``a_0`` and ``f_0`` are fitted to the samples
of the whole ``FIT_WINDOW`` with the slopes in use, in place of the new
samples only: a step's few Attention samples move ``a_0``, and with it
``T_rest``, by more than the step time moves.

``LINK_MARGIN=<f_link>`` (0 < f_link <= 1, default 1; below 1 with ``two_slo``
and ``COST=1`` or ``FIX=1``): the rules' link side counts ``f_link x B``, so a
step takes ``K`` with ``D + K <= f_link x T(K) x B``: the room ``T_rest x
f_link x B - D`` (rule 1 and 0), rule 1's and rule 3's checks, the cap and
the planned step's link term ``(D + K) / (f_link x B)``. What FILL places
outside the gaps (past ``T_rest x B - D``), the format position, the ratio and
``B`` itself stay as they are.

``POSTLOG=1`` times, per step, the receives with and without a post (wall
and thread CPU), the time after them up to the next wait, the posts and the
in-flight checks, and within the receives the posts' make_prepped_xfer,
transfer and READ log line and the post calls as a whole; no decision
changes.

``STRETCH=0`` puts ``T_rest`` in the place of ``T_P``; ``LATE=back`` takes the
requests that cannot make their deadline any more out of ``K_need`` and puts
them last; ``B_FIXED=1`` keeps ``B`` at ``GBPS``. With
``VLLM_NIXL_KV_PULL_PACE_ACT=0`` the values are only computed and logged: the
pieces are those of ``slo`` and the format rule keeps its position. With
``VLLM_NIXL_KV_PULL_PACE_REPORT`` every decision of a rank that has received
partial sums also goes to the request router as one UDP datagram
(``<REPORT_ID> <pid> <step> <rule> <bytes of KV waiting>``), which keeps new
requests from a node while its last rule is 4.

``VLLM_NIXL_KV_PULL_PACE_SKIP`` (``two_slo``, acting; for comparison): what a
receive does in a step that takes past the room while the piece before it is
still coming in. ``1`` (default): it skips its turn, as everywhere else.
``0``: it posts its piece anyway (a small piece posted while waiting keeps its
own handling). ``even``: as ``0``, every receive of such a step takes an even
share of the ``K`` still left, whatever its room, and the next step's
``T_rest`` sample takes off the KV the step received past its planned room
(rather than piece by piece).

``VLLM_NIXL_KV_PULL_PACE_FILL=1`` (``two_slo``, acting; ``SKIP`` stays 1):
the same ``K`` and excess per step, placed so that the link stays busy with KV
up to the end of each window between two partial sums. The engine only looks
at its pieces when partial sums arrive and while it waits, so:

* A completion counts as seen on time when the look before it, which saw the
  piece still coming in, is at most ``_ON_TIME_S`` earlier. Only those time
  the link (NIXL's own transfer time ends when it is looked at). ``B`` is the
  median of the recent (bytes of the pieces that completed) / (time since the
  previous on-time completion), both within one window (no partial sums in
  between) and with the link kept busy by them (posted at least ``alpha``
  before it). ``alpha``, the time from posting a READ to its first bytes, is
  the median of (time taken - bytes / ``B``) of the pieces posted while no
  other KV was in flight and done before the next receive. Until four
  ``alpha`` samples are in, no ``B`` sample is taken (it would count the
  READ's start in and could hold ``B`` low): ``B`` stays ``GBPS``.
  ``B_CAP=1`` keeps the median at most ``GBPS`` (a measured ``B`` above the
  link counts pieces that partly came in before the time they are timed
  from).
* A window opens at a receive. It is expected to last the median of the
  recent times from the same receive of the step (layer and micro-batch) to
  the next one; the link is idle for that less the next partial sums'
  transfer, and the window ends ``MARGIN_US`` before that (at the step's
  first and last receives, as without FILL). Its amount is that room plus the
  receive's share of the step's excess; only what goes past the idle time
  counts as taken past the room (for the next ``T_rest``). A time seen right
  after the window's KV ended may have been pushed back by it: its sample is
  then no more than the window's expected time, so that the estimate settles
  on the median. ``QUIET=<steps>`` takes a time only from a window with no
  KV on the link: no piece posted in it (the next window's first piece
  included) and none in flight or predicted to be at its start (the KV
  pushes partial sums back in ways the cap above does not see, and the
  median then climbs with the KV the windows carry); a time is kept that
  many steps, so that while KV comes in at every step the window falls back
  to the Attention's own time rather than to old times.
* ``CHECK_DUE=1``: a look checks a piece in flight (``check_xfer_state``)
  only from shortly before its predicted end (the end of the KV ahead of it
  plus its bytes at ``B``, less the larger of ``_ON_TIME_S`` and a quarter of
  its own time), so that the receives and the polls do not check pieces that
  cannot have come in yet; until then it counts as in flight. A piece that
  ends near its predicted end is still seen on time (it is looked at before
  and after), so the ``B`` and ``alpha`` samples stay as they are; NIXL's
  telemetry would not do (its transfer time ends when a check first sees
  the piece complete).
* ``COMBINE_EST=1`` (``two_slo``): the windows end before the next partial
  sums go on the link rather than before they are handled. The dispatches of
  the step not received yet (in order: a receive is that of the oldest)
  give, with the median FFN time ``t_ffn`` of the recent FFN samples (they
  come with the format switch; without any, the median of the recent times
  between two partial sums of a step leaving, both seen by receives waited
  for, when the later one's dispatch was in at the FFN rank before the
  earlier left: its bytes at the FFN rank's port, ``FFN_GBPS`` or ``B``,
  times the Attention ranks per FFN rank, plus ``alpha``; the FFN term's
  micro-batch until 4 such times are seen) and the
  delay ``d`` from a dispatch to its FFN computation, the time each one's
  partial sums leave: ``e_k = max(max(dispatch_k + d, e_(k-1)) + t_ffn,
  e_(k-1) + transfer)`` (the partial sums before them pass the same port
  first; the transfer as below), from the time the partial sums just received
  left. That time is the receive less
  their transfer and ``alpha`` when the engine was waiting for them (the
  transfer at the slower of ``B`` and, with ``FFN_GBPS``, this rank's share
  of the FFN rank's port: ``FFN_GBPS`` over the Attention ranks per FFN
  rank, as the dispatches), and their own prediction when it was not
  (handled later than they came in, or waited for less than 50 us); ``d`` is
  the 10th percentile of the recent samples (time left - ``t_ffn`` -
  dispatch) at the receives waited for. A window ends
  ``MARGIN_US`` before the first ``e_k`` whose partial sums are not in yet
  (none while some are predicted on the link), and a small piece goes out
  while waiting only if it is in before the awaited partial sums are
  predicted to leave.
* At every look it posts what still fits before the window ends: (end -
  max(now + ``alpha``, the predicted end of the KV in flight)) x ``B``, within
  the window's amount, the quota and the step's ``K``; a piece in flight is
  no reason to skip. While waiting, ``alpha`` before the next receive is
  expected, it posts ``alpha`` x ``B`` of the next window, so that the link
  does not wait for that READ after the partial sums. Past the expected
  receive, while the partial sums are late, it posts one small piece at a
  time as before.

THREAD (with FILL): a thread of the pacer's own looks every 100 us while the
engine computes (its polls look while it waits), so that a completion is seen
on time and the next window's first piece goes out before the receive even
when the engine never waits for the partial sums. The interpreter's switch
interval is set to ``THREAD_SWITCH_US`` so that the thread gets the
interpreter while the engine runs Python. A lock guards the pacer, pull_worker
takes it where it releases the handles of finished READs, and the NIXL agent
synchronizes its calls.

AHEAD (with FILL): at a receive whose window ended in the recent steps with
no wait long enough for a poll to post the next window's first piece (the
engine computes past the partial sums), that piece (``alpha`` x ``B``) goes
out at the receive, after the window's own pieces; the next window counts it.

END_WAIT (with FILL): a step that planned to stretch (rules 2 to 4) and whose
planned ``K`` has not all come in when its computation ends waits for it, up
to its planned time (``TPOT_MS`` at most), posting what is left of ``K``
meanwhile.

A step whose end is more than ``TPOT_MS`` before the next step's start was
followed by an idle engine: its time is its own length plus the low value of
the recent times between steps.

Policies for comparison: ``fixed:<bytes>`` posts that many bytes at every
receive; ``ratio:<fraction>[:<every>]`` posts that fraction of the request's
KV at every ``<every>``-th receive (a fixed share per layer). Neither looks at
the computation time or posts while waiting.
"""

import contextlib
import dataclasses
import functools
import operator
import os
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol


class PendingRead(Protocol):
    """One READ of a request that is not fully posted yet."""

    request_id: str
    total_bytes: int
    remaining_bytes: int
    # ``slo``: wall-clock time (time.time) at which the request's TTFT started,
    # None when unknown (taken as the time it is handed to the pacer).
    ttft_start: float | None

    def post(self, max_bytes: int) -> tuple[Any | None, int]:
        """Post up to ``max_bytes``; returns (handle in flight, bytes posted)."""
        ...


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_floats(name: str) -> tuple[float, ...]:
    """Comma-separated floats (empty: none)."""
    spec = os.environ.get(name, "")
    return tuple(float(v) for v in spec.split(",")) if spec else ()


class PacerConfig:
    """``VLLM_NIXL_KV_PULL_PACE`` and its companions.

    * ``VLLM_NIXL_KV_PULL_PACE``: unset (off), ``gap``, ``slo``, ``two_slo``,
      ``fixed:<bytes>`` or ``ratio:<fraction>[:<every>]``.
    * ``VLLM_NIXL_KV_PULL_PACE_TTFT_MS``, ``VLLM_NIXL_KV_PULL_PACE_TPOT_MS``
      (``slo``, ``two_slo``, required): the SLOs.
    * ``two_slo``: ``..._T_ATTN_US`` (``a_0,a_tok,a_ctx``) and ``..._T_FFN_US``
      (``f_0,f_exp,f_tok``), the coefficients to start from, microseconds;
      without them ``..._MEM_GBS``, the GPU memory rate the bytes read are
      divided by. ``..._FIT`` (1), ``..._FIT_WINDOW`` (256),
      ``..._RATIO_WINDOW`` (8), ``..._STRETCH`` (1), ``..._LATE`` (unset or
      ``back``), ``..._B_FIXED`` (0): see the module docstring.
    * ``VLLM_NIXL_KV_PULL_PACE_ACT`` (1, ``two_slo``): 0 computes and logs the
      decisions but posts as ``slo`` and leaves the format as it is.
    * ``VLLM_NIXL_KV_PULL_PACE_ON_CONFLICT`` (``ttft``, ``slo``): which SLO
      wins when a deadline needs more than the TPOT slack carries (``ttft`` or
      ``tpot``).
    * ``VLLM_NIXL_KV_PULL_PACE_GBPS`` (1.0): inbound rate assumed until pieces
      have been measured.
    * ``VLLM_NIXL_KV_PULL_PACE_MARGIN_US`` (200): left free at the end of the
      computation, besides the next receive.
    * ``VLLM_NIXL_KV_PULL_PACE_WAIT_SHARE`` (1.0): how much of the low value
      of the recent waits the piece posted at a receive may use (0: only the
      computation time).
    * ``VLLM_NIXL_KV_PULL_PACE_SMALL_KB`` (96): size of the pieces posted while
      waiting (0: none).
    * ``VLLM_NIXL_KV_PULL_PACE_LATE_STEPS`` (2): steps after which a request
      takes its even share regardless of the room.
    * ``VLLM_NIXL_KV_PULL_PACE_MAX_STEPS`` (8): steps a request may wait.
    * ``VLLM_NIXL_KV_PULL_PACE_REPORT`` (``two_slo`` with ``ACT=1``):
      ``<host>:<port>`` of the request router's UDP port that gets every
      decision, and ``VLLM_NIXL_KV_PULL_PACE_REPORT_ID``: the name it knows
      this node by.
    * ``VLLM_NIXL_KV_PULL_PACE_SKIP`` (``1``, ``two_slo``): ``1``, ``0`` or
      ``even``; see the module docstring.
    * ``VLLM_NIXL_KV_PULL_PACE_FILL`` (0, ``two_slo``): 1 places the pieces as
      the module docstring's FILL.
    * ``VLLM_NIXL_KV_PULL_PACE_THREAD``, ``_AHEAD``, ``_END_WAIT`` (0, with
      ``FILL``): 1 turns on the module docstring's THREAD, AHEAD, END_WAIT;
      ``VLLM_NIXL_KV_PULL_PACE_THREAD_SWITCH_US`` (100): the switch interval
      THREAD sets.
    * ``VLLM_NIXL_KV_PULL_PACE_GAP_AFTER`` ("", "combine", "attention" or
      "yield"): where a receive is handled (see ``gap_after`` below).
    * ``VLLM_NIXL_KV_PULL_PACE_SWITCH_US`` (0: unchanged): the interpreter's
      switch interval (us) to set in this process, so that the Python of a
      receive handled after its thread's turn ("yield") holds the interpreter
      from the micro-batch thread now running for at most that long.
    * ``VLLM_NIXL_KV_PULL_PACE_DEADLINE_TPOTS`` (0, ``two_slo``): the
      deadlines ``K_need`` plans for come that many TPOTs before the TTFT
      ends (see the module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_B_CAP`` (0, with ``FILL``): 1 keeps the
      measured ``B`` at most ``GBPS`` (see the module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_QUIET`` (0, with ``FILL``): > 0 times a
      window only when it had no KV on the link, and keeps a time that many
      steps (see the module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_CHECK_DUE`` (0, with ``FILL``): 1 checks a
      piece in flight only from shortly before its predicted end (see the
      module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_COMBINE_EST`` (0, with ``two_slo`` and
      ``FILL``): 1 ends the windows before the next partial sums are
      predicted to go on the link (see the module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_TPOT_MARGIN`` (1.0, with ``two_slo``): the
      share ``f`` of ``T_P`` that the position wanted fits in (see the
      module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_TIME_LOWER`` (0, with ``two_slo``): 1 also
      lowers the position wanted until ``T_rest(p)`` fits in ``f x T_P``
      (see the module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_FFN_GBPS`` (0, with ``two_slo``): the FFN
      ranks' link rate; > 0 computes the dispatch and partial-sum terms (an
      FFN rank's port) at it instead of ``B`` (see the module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_COST_POSTED`` (0, with ``COST`` and
      ``B_FIXED``): 1 fits one cost per KV byte posted in a stage over the
      last ``..._COST_WINDOW`` (1024) stages, kept while fewer than
      ``..._COST_MIN_STAGES`` (64) of them posted KV, and adds it to the step
      outside the ratio (see the module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_COST_FIXED`` (0, with ``COST_POSTED``): 1 fits
      a fixed cost of a step that takes KV with the cost per byte, per step
      against the steps without KV (see the module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_FILL_CAP`` (0, two_slo): 1 has rule 2 take
      what waits up to the cap, at least ``K_need`` (see the module
      docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_WAITING_SUM`` (0): 1 reads the bytes waiting
      from a running sum (see the module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_DONE_SKIP`` (0, two_slo): 1 skips FILL's
      windows once nothing more fits in the step's ``K`` (see the module
      docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_FIT_LEVEL_WINDOW`` (0, two_slo): 1 fits
      ``a_0``, ``f_0`` over the fit window while the slopes stay (see the
      module docstring).
    * ``VLLM_NIXL_KV_PULL_PACE_LINK_MARGIN`` (1.0; below 1 with ``two_slo``
      and ``COST`` or ``FIX``): the share ``f_link`` of ``B`` the rules'
      link side counts (see the module docstring).
    """

    def __init__(
        self,
        policy: str = "gap",
        link_gbps: float = 1.0,
        fixed_bytes: int = 0,
        ratio: float = 0.0,
        every: int = 1,
        margin_s: float = 200e-6,
        wait_share: float = 1.0,
        small_bytes: int = 96 * 1024,
        late_steps: int = 2,
        max_steps: int = 8,
        ttft_s: float = 0.0,
        tpot_s: float = 0.0,
        on_conflict: str = "ttft",
        act: bool = True,
        report: str = "",
        report_id: str = "",
        t_attn: tuple[float, ...] = (),
        t_ffn: tuple[float, ...] = (),
        mem_gbs: float = 0.0,
        fit: bool = True,
        fit_window: int = 256,
        ratio_window: int = 8,
        stretch: bool = True,
        late: str = "",
        b_fixed: bool = False,
        skip: str = "1",
        fill: bool = False,
        thread: bool = False,
        thread_switch_us: float = 100.0,
        ahead: bool = False,
        end_wait: bool = False,
        fix: bool = False,
        recv_ms_per_mb: float = 1.0,
        cost: bool = False,
        cost_post_us: float = 250.0,
        cost_rx_ms_per_mb: float = 0.6,
        cost_posted: bool = False,
        cost_window: int = 1024,
        cost_min_stages: int = 64,
        cost_fixed: bool = False,
        fill_cap: bool = False,
        waiting_sum: bool = False,
        done_skip: bool = False,
        fit_level_window: bool = False,
        link_margin: float = 1.0,
        post_every: int = 1,
        postlog: bool = False,
        gap_after: str = "",
        switch_us: float = 0.0,
        deadline_tpots: float = 0.0,
        b_cap: bool = False,
        quiet: int = 0,
        check_due: bool = False,
        combine_est: bool = False,
        tpot_margin: float = 1.0,
        ffn_gbps: float = 0.0,
        time_lower: bool = False,
    ) -> None:
        if policy not in ("gap", "slo", "two_slo", "fixed", "ratio"):
            raise ValueError(f"unknown pull pace policy {policy!r}")
        if policy in ("slo", "two_slo") and (ttft_s <= 0 or tpot_s <= 0):
            raise ValueError(
                f"VLLM_NIXL_KV_PULL_PACE={policy} needs "
                "VLLM_NIXL_KV_PULL_PACE_TTFT_MS and VLLM_NIXL_KV_PULL_PACE_TPOT_MS > 0"
            )
        if on_conflict not in ("ttft", "tpot"):
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_ON_CONFLICT must be ttft or tpot")
        if policy == "fixed" and fixed_bytes <= 0:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE=fixed:<bytes> needs bytes > 0")
        if policy == "ratio" and not 0 < ratio <= 1:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE=ratio:<fraction> needs 0 < f <= 1")
        if link_gbps <= 0:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_GBPS must be positive")
        if policy == "two_slo":
            for name, values in (("T_ATTN_US", t_attn), ("T_FFN_US", t_ffn)):
                if values and len(values) != 3:
                    raise ValueError(f"VLLM_NIXL_KV_PULL_PACE_{name} needs 3 values")
            if (not t_attn or not t_ffn) and mem_gbs <= 0:
                raise ValueError(
                    "VLLM_NIXL_KV_PULL_PACE=two_slo needs VLLM_NIXL_KV_PULL_PACE_"
                    "T_ATTN_US and _T_FFN_US, or VLLM_NIXL_KV_PULL_PACE_MEM_GBS"
                )
            if fit_window < 4 or ratio_window < 1:
                raise ValueError(
                    "VLLM_NIXL_KV_PULL_PACE_FIT_WINDOW must be >= 4 and "
                    "VLLM_NIXL_KV_PULL_PACE_RATIO_WINDOW >= 1"
                )
            if late not in ("", "back"):
                raise ValueError("VLLM_NIXL_KV_PULL_PACE_LATE must be unset or back")
        if skip not in ("1", "0", "even") or (skip != "1" and policy != "two_slo"):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_SKIP must be 1, 0 or even (0 and even "
                "need the two_slo policy)"
            )
        if fill and (policy != "two_slo" or skip != "1"):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_FILL=1 needs the two_slo policy and SKIP=1"
            )
        if (thread or ahead or end_wait) and not fill:
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_THREAD, _AHEAD and _END_WAIT need FILL=1"
            )
        if thread and thread_switch_us <= 0:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_THREAD_SWITCH_US must be > 0")
        if fix and policy != "two_slo":
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_FIX=1 needs the two_slo policy")
        if recv_ms_per_mb < 0:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_RECV_MS_PER_MB must be >= 0")
        if cost and (policy != "two_slo" or not fill or fix):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_COST=1 needs the two_slo policy and FILL=1, "
                "and not FIX=1"
            )
        if cost_post_us < 0 or cost_rx_ms_per_mb < 0:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_COST_* must be >= 0")
        if cost_posted and not (cost and b_fixed):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_COST_POSTED=1 needs COST=1 and B_FIXED=1"
            )
        if cost_fixed and not cost_posted:
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_COST_FIXED=1 needs COST_POSTED=1"
            )
        if fill_cap and policy != "two_slo":
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_FILL_CAP=1 needs the two_slo policy"
            )
        if done_skip and policy != "two_slo":
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_DONE_SKIP=1 needs the two_slo policy"
            )
        if fit_level_window and policy != "two_slo":
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_FIT_LEVEL_WINDOW=1 needs the two_slo policy"
            )
        if cost_window < _FIT_SAMPLES_MIN:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_COST_WINDOW must be >= 8")
        if cost_min_stages < 0:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_COST_MIN_STAGES must be >= 0")
        if not 0 < link_margin <= 1 or (
            link_margin != 1 and not (policy == "two_slo" and (cost or fix))
        ):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_LINK_MARGIN needs 0 < f <= 1, and below 1 "
                "two_slo with COST=1 or FIX=1"
            )
        if post_every < 1 or (post_every > 1 and not fill):
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_POST_EVERY > 1 needs FILL=1")
        if deadline_tpots < 0 or (deadline_tpots > 0 and policy != "two_slo"):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_DEADLINE_TPOTS must be >= 0, and > 0 "
                "needs the two_slo policy"
            )
        if b_cap and not fill:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_B_CAP=1 needs FILL=1")
        if check_due and not fill:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_CHECK_DUE=1 needs FILL=1")
        if combine_est and not (fill and policy == "two_slo"):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_COMBINE_EST=1 needs FILL=1 and two_slo"
            )
        if not 0 < tpot_margin <= 1 or (tpot_margin != 1 and policy != "two_slo"):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_TPOT_MARGIN needs 0 < f <= 1 and two_slo"
            )
        if ffn_gbps < 0 or (ffn_gbps and policy != "two_slo"):
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_FFN_GBPS needs >= 0 and two_slo")
        if time_lower and policy != "two_slo":
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_TIME_LOWER=1 needs two_slo")
        if quiet < 0 or (quiet and not fill):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_QUIET must be >= 0, and > 0 needs FILL=1"
            )
        self.report: tuple[str, int] | None = None
        if report:
            host, _, port = report.rpartition(":")
            if policy != "two_slo" or not host or not port.isdigit() or not report_id:
                raise ValueError(
                    "VLLM_NIXL_KV_PULL_PACE_REPORT=<host>:<port> needs the two_slo "
                    "policy and VLLM_NIXL_KV_PULL_PACE_REPORT_ID"
                )
            self.report = (host, int(port))
        self.report_id = report_id
        self.policy = policy
        self.rate = link_gbps * 1e9 / 8
        self.fixed_bytes = fixed_bytes
        self.ratio = ratio
        self.every = max(every, 1)
        self.margin_s = margin_s
        self.wait_share = wait_share
        self.small_bytes = small_bytes
        self.late_steps = late_steps
        self.max_steps = max_steps
        self.ttft_s = ttft_s
        self.tpot_s = tpot_s
        self.on_conflict = on_conflict
        self.act = act
        self.t_attn = tuple(v * 1e-6 for v in t_attn)
        self.t_ffn = tuple(v * 1e-6 for v in t_ffn)
        self.mem_rate = mem_gbs * 1e9
        self.fit = fit
        self.fit_window = fit_window
        self.ratio_window = ratio_window
        self.stretch = stretch
        self.late_back = late == "back"
        self.b_fixed = b_fixed
        self.skip = skip
        self.fill = fill
        self.thread = thread
        self.thread_switch_s = thread_switch_us * 1e-6
        self.ahead = ahead
        self.end_wait = end_wait
        self.fix = fix
        # FIX: Attention host time per received byte (s/B).
        self.recv_s_per_byte = recv_ms_per_mb * 1e-9
        # COST: the Attention host's time for a post and per received byte
        # in the stage (start values; fitted while running).
        self.cost = cost
        self.cost_post_s = cost_post_us * 1e-6
        self.cost_rx_s_per_byte = cost_rx_ms_per_mb * 1e-9
        # COST_POSTED: one cost per KV byte posted in a stage, fitted over
        # this many stages.
        self.cost_posted = cost_posted
        self.cost_window = cost_window
        # ... kept while fewer of the window's stages than this posted KV.
        self.cost_min_stages = cost_min_stages
        # COST_FIXED: a fixed cost of a step that takes KV, fitted per step.
        self.cost_fixed = cost_fixed
        # FILL_CAP: rule 2 takes what waits up to the cap (at least K_need).
        self.fill_cap = fill_cap
        # WAITING_SUM: the bytes waiting from a running sum.
        self.waiting_sum = waiting_sum
        # DONE_SKIP: no FILL window once nothing more fits in the step's K.
        self.done_skip = done_skip
        # FIT_LEVEL_WINDOW: a_0, f_0 over the fit window while the slopes stay.
        self.fit_level_window = fit_level_window
        # LINK_MARGIN: the share of B the rules' link side counts.
        self.link_margin = link_margin
        # POST_EVERY: FILL posts at every that many receives of a step (and
        # at its last) the windows up to the next such receive, in fewer and
        # larger pieces (1: at every receive its window).
        self.post_every = post_every
        # DEADLINE_TPOTS: two_slo plans for deadlines that many TPOTs early.
        self.deadline_s = deadline_tpots * tpot_s
        self.deadline_tpots = deadline_tpots
        # B_CAP: FILL's measured B is at most GBPS.
        self.b_cap = b_cap
        # QUIET: FILL times a window only when it had no KV on the link, and
        # keeps a time that many steps (0: off).
        self.quiet = quiet
        # CHECK_DUE: FILL checks a piece only from shortly before its
        # predicted end.
        self.check_due = check_due
        # COMBINE_EST: FILL's windows end before the next partial sums are
        # predicted to go on the link.
        self.combine_est = combine_est
        # TPOT_MARGIN: the position wanted fits in this share of T_P.
        self.tpot_margin = tpot_margin
        # FFN_GBPS: the FFN ports' rate (bytes/s; 0: B) for their terms.
        self.ffn_rate = ffn_gbps * 1e9 / 8
        # TIME_LOWER: the position wanted is lowered until T_rest(p) fits.
        self.time_lower = time_lower
        self.postlog = postlog
        # GAP_AFTER: a receive is handled (decided and posted) once the
        # Attention rank has launched the GPU work after it ("combine": the
        # partial sums' gather and sum, "attention": the next attention;
        # "yield": once its micro-batch thread has handed the CPU to the next
        # one, outside its turn), as of the time it came in; "" handles it
        # where it comes in.
        if gap_after not in ("", "combine", "attention", "yield"):
            raise ValueError(f"unknown GAP_AFTER {gap_after!r}")
        self.gap_after = gap_after
        if switch_us < 0:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_SWITCH_US must be >= 0")
        self.switch_s = switch_us * 1e-6

    @property
    def paced_in_gaps(self) -> bool:
        """Whether pieces follow the receives and the waits (``gap``, ``slo``,
        ``two_slo``)."""
        return self.policy in ("gap", "slo", "two_slo")

    @property
    def by_deadline(self) -> bool:
        """Whether the TTFT deadlines set the amount (``slo``, ``two_slo``)."""
        return self.policy in ("slo", "two_slo")

    @classmethod
    def from_env(cls) -> "PacerConfig | None":
        spec = os.environ.get("VLLM_NIXL_KV_PULL_PACE", "")
        if not spec or spec == "0":
            return None
        policy, *args = spec.split(":")
        prefix = "VLLM_NIXL_KV_PULL_PACE_"
        return cls(
            policy=policy,
            link_gbps=_env_float(prefix + "GBPS", 1.0),
            fixed_bytes=int(args[0]) if policy == "fixed" and args else 0,
            ratio=float(args[0]) if policy == "ratio" and args else 0.0,
            every=int(args[1]) if policy == "ratio" and len(args) > 1 else 1,
            margin_s=_env_float(prefix + "MARGIN_US", 200) * 1e-6,
            wait_share=_env_float(prefix + "WAIT_SHARE", 1.0),
            small_bytes=int(_env_float(prefix + "SMALL_KB", 96) * 1024),
            late_steps=int(_env_float(prefix + "LATE_STEPS", 2)),
            max_steps=int(_env_float(prefix + "MAX_STEPS", 8)),
            ttft_s=_env_float(prefix + "TTFT_MS", 0) * 1e-3,
            tpot_s=_env_float(prefix + "TPOT_MS", 0) * 1e-3,
            on_conflict=os.environ.get(prefix + "ON_CONFLICT", "ttft"),
            act=os.environ.get(prefix + "ACT", "1") != "0",
            report=os.environ.get(prefix + "REPORT", ""),
            report_id=os.environ.get(prefix + "REPORT_ID", ""),
            t_attn=_env_floats(prefix + "T_ATTN_US"),
            t_ffn=_env_floats(prefix + "T_FFN_US"),
            mem_gbs=_env_float(prefix + "MEM_GBS", 0),
            fit=os.environ.get(prefix + "FIT", "1") != "0",
            fit_window=int(_env_float(prefix + "FIT_WINDOW", 256)),
            ratio_window=int(_env_float(prefix + "RATIO_WINDOW", 8)),
            stretch=os.environ.get(prefix + "STRETCH", "1") != "0",
            late=os.environ.get(prefix + "LATE", ""),
            b_fixed=os.environ.get(prefix + "B_FIXED", "0") != "0",
            skip=os.environ.get(prefix + "SKIP", "1"),
            fill=os.environ.get(prefix + "FILL", "0") != "0",
            thread=os.environ.get(prefix + "THREAD", "0") != "0",
            thread_switch_us=_env_float(prefix + "THREAD_SWITCH_US", 100.0),
            ahead=os.environ.get(prefix + "AHEAD", "0") != "0",
            end_wait=os.environ.get(prefix + "END_WAIT", "0") != "0",
            fix=os.environ.get(prefix + "FIX", "0") != "0",
            recv_ms_per_mb=_env_float(prefix + "RECV_MS_PER_MB", 1.0),
            cost=os.environ.get(prefix + "COST", "0") != "0",
            cost_post_us=_env_float(prefix + "COST_POST_US", 250.0),
            cost_rx_ms_per_mb=_env_float(prefix + "COST_RX_MS_PER_MB", 0.6),
            cost_posted=os.environ.get(prefix + "COST_POSTED", "0") != "0",
            cost_window=int(_env_float(prefix + "COST_WINDOW", 1024)),
            cost_min_stages=int(_env_float(prefix + "COST_MIN_STAGES", 64)),
            cost_fixed=os.environ.get(prefix + "COST_FIXED", "0") != "0",
            fill_cap=os.environ.get(prefix + "FILL_CAP", "0") != "0",
            waiting_sum=os.environ.get(prefix + "WAITING_SUM", "0") != "0",
            done_skip=os.environ.get(prefix + "DONE_SKIP", "0") != "0",
            fit_level_window=os.environ.get(prefix + "FIT_LEVEL_WINDOW", "0") != "0",
            link_margin=_env_float(prefix + "LINK_MARGIN", 1.0),
            post_every=int(_env_float(prefix + "POST_EVERY", 1)),
            postlog=os.environ.get(prefix + "POSTLOG", "0") != "0",
            gap_after=os.environ.get(prefix + "GAP_AFTER", "").replace("0", ""),
            switch_us=_env_float(prefix + "SWITCH_US", 0.0),
            deadline_tpots=_env_float(prefix + "DEADLINE_TPOTS", 0.0),
            b_cap=os.environ.get(prefix + "B_CAP", "0") != "0",
            quiet=int(_env_float(prefix + "QUIET", 0.0)),
            check_due=os.environ.get(prefix + "CHECK_DUE", "0") != "0",
            combine_est=os.environ.get(prefix + "COMBINE_EST", "0") != "0",
            tpot_margin=_env_float(prefix + "TPOT_MARGIN", 1.0),
            ffn_gbps=_env_float(prefix + "FFN_GBPS", 0.0),
            time_lower=os.environ.get(prefix + "TIME_LOWER", "0") != "0",
        )


# COMBINE_EST: a receive was waited for (its partial sums came in during the
# wait, not before it) if the wait before it lasted at least this long.
_CE_WAITED_S = 50e-6
# COMBINE_EST: FFN times seen by the receives needed (without GPU samples)
# before their median replaces the FFN term's micro-batch.
_CE_SEEN_MIN = 4
# A finished piece of at least this size is a sample of the arrival rate.
_RATE_MIN_BYTES = 256 * 1024
# slo: step times needed before the measured one replaces the TPOT SLO.
_STEP_SAMPLES_MIN = 4
# Seconds between two looks at the piece in flight while waiting.
_POLL_EVERY_S = 50e-6
# FILL: a completion seen within this of the look that last saw the piece in
# flight is on time; pieces smaller than this are not posted; at every
# _FILL_SPLIT_EVERY-th receive the window's end that the engine is expected to
# wait through goes out as a piece of its own (of at least _FILL_TAIL_MIN),
# and a poll's amount of at least _FILL_HALVES in two halves, so that two
# completions are seen one after the other; the times between two on-time
# completions shorter than _FILL_GAP_MIN_S are no rate sample.
_ON_TIME_S = 200e-6
# CHECK_DUE: a piece is checked from this share of its own time (or
# _ON_TIME_S, if more) before its predicted end.
_DUE_SHARE = 0.25
_FILL_MIN_BYTES = 32 * 1024
_FILL_TAIL_MIN = 64 * 1024
_FILL_SPLIT_EVERY = 4
_FILL_HALVES = 512 * 1024
_FILL_GAP_MIN_S = 200e-6
# THREAD: how often the pacer's thread looks; END_WAIT: how often a step that
# waits for its KV looks.
_THREAD_TICK_S = 100e-6
_HOLD_POLL_S = 50e-6


# two_slo: a coefficient fit needs this many new samples; an input varies, or
# has changed, when it is off its mean by more than this share; two inputs
# move together when their correlation is above this.
_FIT_SAMPLES_MIN = 8
_FIT_SPREAD = 0.01
# COST: the start values weigh as many stages; above this correlation of
# the posts and the bytes of a stage, one cost per byte.
_COST_PRIOR = 32.0
_COST_MERGE = 0.9
_FIT_TOGETHER = 0.999
# COST_FIXED: the baselines kept per cell and the steps they count for, the
# baselines a step's extra needs, the steps fitted, how often, and how many
# the fit needs.
_FIXED_CELL = 16
_FIXED_AGE = 2048
_FIXED_NEAR = 3
_FIXED_WINDOW = 256
_FIXED_EVERY = 4
_FIXED_MIN = 32


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= _FIT_SPREAD * max(abs(a), abs(b))


class _CostFit:
    """two_slo with COST: an Attention stage's receive costs, ``y = d +
    c_post n + c_rx x`` (``y``: the stage's time less the Attention model,
    ``n``: the posts in it, ``x``: the KV bytes that came in during it), by
    least squares over the last ``window`` stages, held toward the start
    values by ``_COST_PRIOR`` stages' weight. When ``n`` and ``x`` move
    together (correlation above ``_COST_MERGE``) the two cannot be told
    apart: one cost per byte, a post counted as its bytes. Costs are at
    least 0."""

    def __init__(self, window: int, c_post: float, c_rx: float) -> None:
        self.samples: deque[tuple[float, float, float]] = deque(maxlen=window)
        self._start = (c_post, c_rx)
        self.coef = (c_post, c_rx)
        self.corr = 0.0
        self.merged = False

    def solve(self, post_bytes: float) -> tuple[float, float]:
        """The costs (s per post, s per byte); ``post_bytes``: a post's
        bytes, for one cost per byte."""
        samples = self.samples
        n = len(samples)
        if n < _FIT_SAMPLES_MIN:
            return self.coef
        m_n = sum(s[0] for s in samples) / n
        m_x = sum(s[1] for s in samples) / n
        m_y = sum(s[2] for s in samples) / n
        v_nn = v_xx = v_nx = v_ny = v_xy = 0.0
        for s_n, s_x, s_y in samples:
            d_n, d_x, d_y = s_n - m_n, s_x - m_x, s_y - m_y
            v_nn += d_n * d_n
            v_xx += d_x * d_x
            v_nx += d_n * d_x
            v_ny += d_n * d_y
            v_xy += d_x * d_y
        p_post, p_rx = self._start
        k = _COST_PRIOR / n
        self.corr = v_nx / (v_nn * v_xx) ** 0.5 if v_nn > 0 and v_xx > 0 else 1.0
        if self.corr > _COST_MERGE or v_nn <= 0 or v_xx <= 0:
            self.merged = True
            p = p_rx + p_post / max(post_bytes, 1.0)
            c = (v_xy + k * v_xx * p) / ((1 + k) * v_xx) if v_xx > 0 else p
            self.coef = (0.0, max(c, 0.0))
            return self.coef
        self.merged = False
        a_nn, a_xx = (1 + k) * v_nn, (1 + k) * v_xx
        b_n, b_x = v_ny + k * v_nn * p_post, v_xy + k * v_xx * p_rx
        det = a_nn * a_xx - v_nx * v_nx
        c_post = (b_n * a_xx - b_x * v_nx) / det
        c_rx = (a_nn * b_x - v_nx * b_n) / det
        if c_post < 0:
            c_post, c_rx = 0.0, max(b_x / a_xx, 0.0)
        elif c_rx < 0:
            c_post, c_rx = max(b_n / a_nn, 0.0), 0.0
        self.coef = (c_post, c_rx)
        return self.coef


class _CostSlope:
    """two_slo with COST_POSTED: the Attention host's time per KV byte posted,
    the slope of ``y`` (a stage's time less the Attention model) against ``x``
    (the KV bytes posted in the stage) by least squares over the last
    ``window`` stages, held toward the start value (``c_rx + c_post / a
    post's bytes``) by ``_COST_PRIOR`` stages' weight; at least 0. While
    fewer than ``min_stages`` of the samples posted KV (``x > 0``), the slope
    keeps its value. Running sums, summed anew every ``window`` stages."""

    merged = True

    def __init__(
        self, window: int, c_post: float, c_rx: float, min_stages: int = 0
    ) -> None:
        self.samples: deque[tuple[float, float]] = deque()
        self._window = window
        self._start = (c_post, c_rx)
        self._min_stages = min_stages
        # The sums of x, y, x x, x y, y y over the samples, and how many of
        # them posted KV.
        self._sums = [0.0] * 5
        self.kv_stages = 0
        self._added = 0
        self.coef = (0.0, c_rx + c_post / (512.0 * 1024))
        self.corr = 0.0

    def add(self, x: float, y: float) -> None:
        samples, sums = self.samples, self._sums
        samples.append((x, y))
        sums[0] += x
        sums[1] += y
        sums[2] += x * x
        sums[3] += x * y
        sums[4] += y * y
        self.kv_stages += x > 0
        if len(samples) > self._window:
            o_x, o_y = samples.popleft()
            sums[0] -= o_x
            sums[1] -= o_y
            sums[2] -= o_x * o_x
            sums[3] -= o_x * o_y
            sums[4] -= o_y * o_y
            self.kv_stages -= o_x > 0
        self._added += 1
        if self._added >= self._window:
            self._added = 0
            self._sums = [
                sum(s_x for s_x, _ in samples),
                sum(s_y for _, s_y in samples),
                sum(s_x * s_x for s_x, _ in samples),
                sum(s_x * s_y for s_x, s_y in samples),
                sum(s_y * s_y for _, s_y in samples),
            ]

    def solve(self, post_bytes: float) -> tuple[float, float]:
        """The costs (0 per post, s per byte); ``post_bytes``: a post's bytes,
        for the start value."""
        c_post, c_rx = self._start
        start = c_rx + c_post / max(post_bytes, 1.0)
        n = len(self.samples)
        if n < _FIT_SAMPLES_MIN:
            self.coef = (0.0, start)
            return self.coef
        if self.kv_stages < self._min_stages:
            return self.coef
        s_x, s_y, s_xx, s_xy, s_yy = self._sums
        v_xx = s_xx - s_x * s_x / n
        v_xy = s_xy - s_x * s_y / n
        v_yy = s_yy - s_y * s_y / n
        self.corr = v_xy / (v_xx * v_yy) ** 0.5 if v_xx > 0 and v_yy > 0 else 0.0
        if v_xx <= 0:
            self.coef = (0.0, start)
            return self.coef
        k = _COST_PRIOR / n
        c = (v_xy + k * v_xx * start) / ((1 + k) * v_xx)
        self.coef = (0.0, max(c, 0.0))
        return self.coef


class _FixedCost:
    """two_slo with COST_FIXED: ``gamma_0`` (s) and ``gamma`` (s per byte) of
    ``extra = gamma_0 + gamma x K`` over the steps that posted ``K`` > 0, the
    extra against the baselines of the step's cell (see the module
    docstring). Running sums, summed anew every ``_FIXED_WINDOW`` samples."""

    def __init__(self) -> None:
        self._cells: dict[tuple[int, int, int], deque[tuple[int, float]]] = {}
        self.samples: deque[tuple[float, float]] = deque()
        # The sums of x, y, x x, x y over the samples.
        self._sums = [0.0] * 4
        self._added = 0
        # (gamma_0, gamma) since the first fit (None: none yet).
        self.coef: tuple[float, float] | None = None

    def add_free(self, cell: tuple[int, int, int], step: int, t: float) -> None:
        """A step without KV of ``cell`` took ``t``."""
        kept = self._cells.get(cell)
        if kept is None:
            kept = self._cells[cell] = deque(maxlen=_FIXED_CELL)
        kept.append((step, t))

    def baseline(self, cell: tuple[int, int, int], step: int) -> float | None:
        """The median baseline of ``cell`` at ``step`` (None: too few)."""
        oldest = step - _FIXED_AGE
        cells = self._cells
        times = [t for s, t in cells.get(cell, ()) if s > oldest]
        if len(times) < _FIXED_NEAR:
            m, position, tokens = cell
            for near in ((m, position, tokens - 1), (m, position, tokens + 1)):
                times += [t for s, t in cells.get(near, ()) if s > oldest]
            if len(times) < _FIXED_NEAR:
                return None
        times.sort()
        mid = len(times) // 2
        return times[mid] if len(times) % 2 else 0.5 * (times[mid - 1] + times[mid])

    def add_kv(
        self, cell: tuple[int, int, int], step: int, kv: float, t: float
    ) -> bool:
        """A step of ``cell`` that posted ``kv`` bytes took ``t``; whether it
        became a sample."""
        base = self.baseline(cell, step)
        if base is None:
            return False
        x, y = kv, t - base
        samples, sums = self.samples, self._sums
        samples.append((x, y))
        sums[0] += x
        sums[1] += y
        sums[2] += x * x
        sums[3] += x * y
        if len(samples) > _FIXED_WINDOW:
            o_x, o_y = samples.popleft()
            sums[0] -= o_x
            sums[1] -= o_y
            sums[2] -= o_x * o_x
            sums[3] -= o_x * o_y
        self._added += 1
        if self._added >= _FIXED_WINDOW:
            self._added = 0
            self._sums = [
                sum(s_x for s_x, _ in samples),
                sum(s_y for _, s_y in samples),
                sum(s_x * s_x for s_x, _ in samples),
                sum(s_x * s_y for s_x, s_y in samples),
            ]
        return True

    def solve(self) -> tuple[float, float] | None:
        """``(gamma_0, gamma)``, at least 0; kept with fewer than
        ``_FIXED_MIN`` samples or with ``K`` all the same."""
        n = len(self.samples)
        if n < _FIXED_MIN:
            return self.coef
        s_x, s_y, s_xx, s_xy = self._sums
        v_xx = s_xx - s_x * s_x / n
        if v_xx <= 0:
            return self.coef
        gamma = (s_xy - s_x * s_y / n) / v_xx
        gamma_0 = (s_y - gamma * s_x) / n
        if gamma < 0:
            gamma_0, gamma = max(s_y / n, 0.0), 0.0
        elif gamma_0 < 0:
            gamma_0, gamma = 0.0, max(s_xy / s_xx, 0.0) if s_xx > 0 else 0.0
        self.coef = (gamma_0, gamma)
        return self.coef


class _Fit:
    """two_slo: the coefficients of ``y = c_0 + c_1 x_1 + c_2 x_2``. While the
    batch does not change (the inputs of the samples since the last fit
    average within ``_FIT_SPREAD`` of those of the fit before), the slopes
    stay and ``c_0`` is fitted to the new samples. Otherwise least squares
    over the last ``window`` samples or more (whole fits' samples), where a
    slope whose input does not vary in them, or that moves with the other
    input (``x_2`` then), keeps its value. Slopes are at least 0. With
    ``level_window`` ``c_0`` is fitted to the window's samples while the
    slopes stay."""

    def __init__(self, window: int, level_window: bool = False) -> None:
        self._window = window
        self._level_window = level_window
        # The samples (x_1, x_2, y) since the last fit.
        self.samples: list[tuple[float, float, float]] = []
        # The sums of every fit's samples in the window (n and the sums of
        # x_1, x_2, y, x_1 x_1, x_2 x_2, x_1 x_2, x_1 y, x_2 y), and their
        # total; the means of x_1, x_2 of the samples of the last fit.
        self._groups: deque[tuple[float, ...]] = deque()
        self._sums = [0.0] * 9
        self._prev: tuple[float, float] | None = None

    def _take_new(self) -> tuple[float, ...]:
        """The new samples' sums, into the window."""
        x_1, x_2, y = zip(*self.samples)
        group = (
            float(len(y)),
            sum(x_1),
            sum(x_2),
            sum(y),
            sum(map(operator.mul, x_1, x_1)),
            sum(map(operator.mul, x_2, x_2)),
            sum(map(operator.mul, x_1, x_2)),
            sum(map(operator.mul, x_1, y)),
            sum(map(operator.mul, x_2, y)),
        )
        self.samples = []
        self._groups.append(group)
        self._sums = [a + b for a, b in zip(self._sums, group)]
        while self._sums[0] - self._groups[0][0] >= self._window:
            old = self._groups.popleft()
            self._sums = [a - b for a, b in zip(self._sums, old)]
        if len(self._groups) == 1:
            # Sums kept by adding and taking away drift: start them again.
            self._sums = list(group)
        return group

    def solve(self, coef: tuple[float, float, float]) -> tuple[float, float, float]:
        """The coefficients from the samples, ``coef`` the ones in use."""
        if len(self.samples) < _FIT_SAMPLES_MIN:
            return coef
        n_new, s_1, s_2, s_y = self._take_new()[:4]
        m_1, m_2 = s_1 / n_new, s_2 / n_new
        prev, self._prev = self._prev, (m_1, m_2)
        _, k_1, k_2 = coef
        if prev is not None and _close(m_1, prev[0]) and _close(m_2, prev[1]):
            if self._level_window:
                n, s_1, s_2, s_y = self._sums[:4]
                return ((s_y - k_1 * s_1 - k_2 * s_2) / n, k_1, k_2)
            return (s_y / n_new - k_1 * m_1 - k_2 * m_2, k_1, k_2)
        n, s_1, s_2, s_y, s_11, s_22, s_12, s_1y, s_2y = self._sums
        m_1, m_2, m_y = s_1 / n, s_2 / n, s_y / n
        v_11, v_22 = s_11 / n - m_1 * m_1, s_22 / n - m_2 * m_2
        v_12 = s_12 / n - m_1 * m_2
        c_1y, c_2y = s_1y / n - m_1 * m_y, s_2y / n - m_2 * m_y
        moves_1 = v_11 > 0 and v_11 > (_FIT_SPREAD * m_1) ** 2
        moves_2 = v_22 > 0 and v_22 > (_FIT_SPREAD * m_2) ** 2
        if moves_1 and moves_2 and v_12 * v_12 < _FIT_TOGETHER**2 * v_11 * v_22:
            det = v_11 * v_22 - v_12 * v_12
            k_1 = (c_1y * v_22 - c_2y * v_12) / det
            k_2 = (c_2y * v_11 - c_1y * v_12) / det
        elif moves_1:
            k_1 = (c_1y - k_2 * v_12) / v_11
        elif moves_2:
            k_2 = (c_2y - k_1 * v_12) / v_22
        k_1, k_2 = max(k_1, 0.0), max(k_2, 0.0)
        return (m_y - k_1 * m_1 - k_2 * m_2, k_1, k_2)


@dataclasses.dataclass
class FormatView:
    """``two_slo``: what the format rule ``two_slo`` tells the pacer at a
    step's start (``set_format_view``). Positions as the rule's: 0 the most
    accurate."""

    # The previous step's partial-sum bytes at every position (None: none yet).
    position_bytes: list[int] | None
    # The position this step uses, and the least accurate one allowed.
    position: int
    lowest: int
    # Raise only after this many steps in a row want it; raise within
    # ``T_rest x B`` instead of ``T_P x B``; lower to a multiple of this.
    raise_steps: int = 1
    raise_rest: bool = False
    lower_chunk: int = 1


@dataclasses.dataclass
class TwoSloDecision:
    """``two_slo``: what a step decided at its start (times in seconds,
    amounts in bytes), and at its end what it measured."""

    steps: int = 0
    rule: int = 0  # 1..4, 0: not decided by the rules
    t_rest: float = 0.0  # with the ratio
    t_calc: float = 0.0  # computed, before the ratio
    t_plan: float = 0.0  # max(T_rest, (D + K) / B)
    last_step: float = 0.0  # the previous step, measured (idle engine left out)
    d: int = 0
    d_min: int = 0
    b: float = 0.0  # bytes per second
    need: int = 0  # K_need
    k: int = 0
    waiting: int = 0  # KV bytes waiting
    position: int = 0
    want: int = 0
    over: int = 0  # D + K_need - T_P x B, at least 0
    tpot_room: int = 0  # T_P x B - K_need
    short: int = 0  # K_need - K, at least 0
    extra: int = 0  # past the room, planned
    m: int = 0
    layers: int = 0
    tokens: int = 0
    # A layer's four terms (m x t_attn, m x t_ffn, m x t_dispatch,
    # m x t_combine,ffn) and a micro-batch's round (logged only).
    terms: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    round: float = 0.0
    ratio: float = 0.0
    coef_attn: tuple[float, float, float] = (0.0, 0.0, 0.0)
    coef_ffn: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # At the step's end: partial sums and KV received, its length (start to
    # end), the room of its receives, what it took past the room, and the
    # requests that cannot make their deadline any more.
    end_combine: int = 0
    end_kv: int = 0
    end_length: float = 0.0
    end_room: int = 0
    end_extra: int = 0
    late: int = 0
    # Seconds from the step's start to its first wait for partial sums, its
    # first receive and its last receive (-1: none in the step).
    end_first_wait: float = -1.0
    end_first_gap: float = -1.0
    end_last_gap: float = -1.0
    # FIX: the KV the step takes without making T_rest longer, the most it
    # takes within the step target, and the time between steps (median).
    fix_free: int = 0
    fix_cap: int = 0
    fix_between: float = 0.0
    # COST: the receive costs in use (s per post, s per byte), the
    # correlation of the two inputs, and whether one cost per byte is used.
    cost: tuple[float, float, float, bool] = (0.0, 0.0, 0.0, False)
    # COST_POSTED: the stages of the step before whose time went to the
    # Attention fit (those that posted no KV), and the stages of the window
    # that posted KV (below COST_MIN_STAGES the cost kept its value).
    cost_clean: int = 0
    cost_kv_stages: int = 0
    # COST_FIXED: gamma_0 in use (s), the fit's samples, and the pacer's time
    # for the step before's sample and the fit (ns).
    fixed_gamma0: float = 0.0
    fixed_samples: int = 0
    fixed_ns: int = 0
    # TIME_LOWER: the position the bytes wanted, the one T_rest(p) wants and
    # its T_rest(p).
    time_bytes_want: int = 0
    time_position: int = 0
    time_rest: float = 0.0


def _locked(method: Callable) -> Callable:
    """Run ``method`` under the pacer's lock (a no-op without THREAD)."""

    @functools.wraps(method)
    def locked(self: "PullPacer", *args: Any, **kwargs: Any) -> Any:
        with self.lock:
            return method(self, *args, **kwargs)

    return locked


class _TurnLock:
    """GAP_AFTER=yield: the pacer's lock. A micro-batch thread handles its
    receive under it outside its CPU turn while the thread holding the turn
    calls the pacer too; that thread never waits for it (see ``_turn``): the
    calls it cannot make at once are queued, and whoever lets go of the lock
    makes them first, in order. Reentrant."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: int | None = None
        self._depth = 0
        self.deferred: deque[tuple[Callable, tuple, dict]] = deque()

    def acquire(self, blocking: bool = True) -> bool:
        me = threading.get_ident()
        if self._owner == me:
            self._depth += 1
            return True
        if not self._lock.acquire(blocking):
            return False
        self._owner = me
        self._depth = 1
        return True

    def release(self) -> None:
        if self._depth > 1:
            self._depth -= 1
            return
        try:
            while self.deferred:
                method, args, kwargs = self.deferred.popleft()
                method(*args, **kwargs)
        finally:
            self._depth = 0
            self._owner = None
            self._lock.release()
        # A call queued after the last look: make it now if nobody else will.
        if self.deferred and self.acquire(blocking=False):
            self.release()

    def __enter__(self) -> "_TurnLock":
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def _turn(kind: str) -> Callable[[Callable], Callable]:
    """Like ``_locked``; with GAP_AFTER=yield the method is called by the
    micro-batch thread holding the CPU turn, which must not wait for the lock:
    "free" runs it without the lock (bookkeeping only that thread writes),
    "skip" drops the call if the lock is taken (a poll), "defer" queues it
    for the lock's holder, as of now (``now``)."""

    def wrap(method: Callable) -> Callable:
        @functools.wraps(method)
        def call(self: "PullPacer", *args: Any, **kwargs: Any) -> Any:
            if not self._yield:
                with self.lock:
                    return method(self, *args, **kwargs)
            if kind == "free":
                return method(self, *args, **kwargs)
            if kind == "defer":
                kwargs.setdefault("now", self._clock())
            if self.lock.acquire(blocking=False):
                try:
                    return method(self, *args, **kwargs)
                finally:
                    self.lock.release()
            if kind == "defer":
                self.lock.deferred.append((method, (self, *args), kwargs))
                if self.lock.acquire(blocking=False):
                    self.lock.release()
            return None

        return call

    return wrap


class PullPacer:
    """Posts the READs it is given piece by piece (see the module docstring).

    Args:
        config: Policy and limits.
        in_flight: Whether a handle returned by ``PendingRead.post`` is still
            being transferred.
        clock: Monotonic seconds (replaced in tests).
        wall_clock: Wall-clock seconds, the clock of ``PendingRead.ttft_start``
            (replaced in tests).
    """

    def __init__(
        self,
        config: PacerConfig,
        in_flight: Callable[[Any], bool],
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = config
        self._in_flight = in_flight
        # POSTLOG: per step, the wall and thread CPU ns of the receives with
        # and without a post, of the time after them up to the next wait,
        # of the posts and of the in-flight checks, and within the receives
        # (15..20) the posts' make_prepped_xfer, transfer and READ log line
        # walls, their number, the post calls' wall (with their bookkeeping)
        # and transfer's thread CPU (see post_times).
        self.post_times = [0] * 21
        self._pl_mark: tuple[int, int, bool] | None = None
        # GAP_AFTER: the receives not handled yet (bytes, time it came in),
        # one per micro-batch thread with "yield" (key: the thread), else one
        # (key 0), and the step's delays from a receive to its handling (s).
        self._pending_gap: dict[int, tuple[int, float]] = {}
        self.gap_delays: list[float] = []
        self._pl_in_gap = False
        if config.postlog:

            def timed_in_flight(h: Any) -> bool:
                t0 = time.monotonic_ns()
                try:
                    return in_flight(h)
                finally:
                    if self._pl_in_gap:
                        self.post_times[12] += time.monotonic_ns() - t0
                        self.post_times[13] += 1
                    else:
                        self.post_times[14] += time.monotonic_ns() - t0

            self._in_flight = timed_in_flight
        self._clock = clock
        self._wall = wall_clock
        self._reads: deque[PendingRead] = deque()
        # WAITING_SUM: the remaining bytes of the reads in the queue.
        self._waiting_sum = 0
        # DONE_SKIP: no piece of the first read fits in the step's K left.
        self._k_stuck = False
        self._age: dict[str, int] = {}
        self._flying: list[Any] = []
        self._flying_small = False
        self._late_counted = False
        # Position in the step.
        self._step_t0: float | None = None
        self._gap_t: float | None = None
        self._gap_i = 0
        self._gaps_per_step = 0
        self._inbound = 0.0
        # What the current gap may still take (None: all it is offered), and
        # whether the engine is waiting in it.
        self._quota: float | None = None
        self._totals: dict[str, int] = {}
        self._waiting = False
        self._next_poll = 0.0
        # Measured: own computation time, the quiet windows around a step
        # boundary (from on_step_begin, and from the last receive of the
        # previous step, to the first receive), and the arrival rate.
        self._own: deque[float] = deque(maxlen=64)
        self._waits: deque[float] = deque(maxlen=64)
        self._wait_t: float | None = None
        self._first_gaps: deque[float] = deque(maxlen=16)
        self._boundaries: deque[float] = deque(maxlen=16)
        self._rates: deque[float] = deque(maxlen=32)
        self._prev_last_gap_t: float | None = None
        self._boundary_quiet = False
        # slo: when each request's KV is due (clock seconds), the measured
        # times between two steps with receives, and what the current step
        # needs, has posted and may still take beyond the idle time.
        self._deadline: dict[str, float] = {}
        self._steps: deque[float] = deque(maxlen=32)
        self._last_begin: float | None = None
        self._last_had_gaps = False
        self._need = 0.0
        self._step_posted = 0
        self._extra_left = 0.0
        self._extra_at_begin = 0.0
        self._conflict_counted = False
        # two_slo: decided at the start of a step from its own inputs. The
        # deadlines themselves (clock seconds, no step taken off); the tokens
        # of the current step and of the previous step with receives; the
        # step's end, the times between steps; what the current step has
        # received (partial-sum bytes), taken beyond the room and may still
        # take beyond it, and the room of the piece being posted; the step's
        # micro-batch tokens (padded) and context, its dispatches and rows,
        # the ranks (Attention, FFN) and MoE layers, and those of the
        # previous step with receives.
        self._two = config.policy == "two_slo"
        self._acting = self._two and config.act
        # SKIP (two_slo, acting): 0 or even posts past a piece in flight in a
        # step that takes past the room; even also shares K evenly.
        self._no_skip = self._acting and config.skip != "1"
        self._even = self._acting and config.skip == "even"
        # FILL (two_slo, acting): per piece in flight [posted, bytes, last
        # look that saw it in flight, posted with no other KV in flight]; the
        # predicted end of the KV in flight; the current window's end, what it
        # may still post and how much of that is room; the rate and alpha
        # samples; the last on-time completion while the link stayed busy;
        # per receive of the step, the recent times to the next receive; the
        # on-time completions of the step.
        self._fill = self._acting and config.fill
        self._fly: dict[Any, list[Any]] = {}
        # CHECK_DUE: per piece in flight, when a look starts checking it.
        self._fly_due: dict[Any, float] = {}
        self._q_end = 0.0
        self._fill_until = 0.0
        self._gap_left = 0.0
        self._gap_room_left = 0.0
        self._b_samples: deque[float] = deque(maxlen=32)
        self._alpha_samples: deque[float] = deque(maxlen=16)
        self._chain_t: float | None = None
        self._pre_bytes = 0
        self._pre_handle: Any = None
        self._pre_q: float | None = None
        self._window_est: float | None = None
        # When the receive being waited for is expected (None: not known),
        # and whether it is computed for the current window.
        self._due: float | None = None
        self._due_set = False
        self._b_now = config.rate
        self._alpha_now = 0.0
        self._intervals: dict[int, deque[float]] = {}
        self._window_extra: float = 0
        # QUIET: at the window's start, the pieces posted so far and the
        # predicted end of the KV in flight; the last look that saw a piece
        # in flight; the steps (FILL's count) the times were taken in. Per
        # step: the windows opened inside the step, those without two times
        # of their receive, the times QUIET left out.
        self._step_no = 0
        self._interval_steps: dict[int, deque[int]] = {}
        self._win_pieces = 0
        self._win_q_end = 0.0
        self._kv_seen = 0.0
        self.windows_step = 0
        self.window_fallback_step = 0
        self.quiet_skip_step = 0
        # COMBINE_EST: when the step's dispatches not received yet went out
        # and were in at an FFN rank, when their partial sums are predicted
        # to leave, the recent FFN times (GPU samples, else the times between
        # two partial sums leaving that the receives saw) and dispatch-to-FFN
        # delays; per step the windows cut, the bytes they lost and the waits
        # a small piece was held back in, and per receive waited for, the
        # prediction less the time seen (seconds).
        self._ce = self._acting and self._fill and config.combine_est
        self._ce_disp: deque[float] = deque()
        self._ce_disp_in: deque[float] = deque()
        self._ce_pred: deque[float] = deque()
        self._ce_ffn: deque[float] = deque(maxlen=32)
        self._ce_ffn_seen: deque[float] = deque(maxlen=32)
        self._ce_left: float | None = None
        self._ce_ffn_terms: float | None = None
        self._ce_delay: deque[float] = deque(maxlen=64)
        self._ce_held_at = -1
        self.ce_cut_step = 0
        self.ce_cut_bytes_step = 0.0
        self.ce_held_step = 0
        self.ce_errors: list[float] = []
        self.b_sample_count = 0
        self.b_sample_step = 0
        self.alpha_sample_count = 0
        self.on_time_step = 0
        # THREAD: the lock (a no-op without it), the thread and whether it
        # stops; AHEAD: per receive of the step, the recent waits after it.
        # Per step: the thread's looks, END_WAIT's wait (seconds) and the
        # pieces AHEAD posted.
        self._thread_on = self._fill and config.thread
        # GAP_AFTER=yield calls the pacer from two threads at once too (the
        # one that handed the CPU over and the one holding the turn now).
        self._yield = config.gap_after == "yield"
        self.lock: Any = (
            _TurnLock()
            if self._yield
            else threading.RLock()
            if self._thread_on
            else contextlib.nullcontext()
        )
        self._thread: threading.Thread | None = None
        self._thread_stop = False
        if self._thread_on:
            sys.setswitchinterval(config.thread_switch_s)
        elif config.switch_s > 0:
            sys.setswitchinterval(config.switch_s)
        self._slot_wait: dict[int, deque[float]] = {}
        self.step_looks = 0
        self.step_held = 0.0
        self.step_ahead = 0
        self._deadline_raw: dict[str, float] = {}
        self._step_tokens: int | None = None
        self._prev_tokens: int | None = None
        self._last_end: float | None = None
        self._betweens: deque[float] = deque(maxlen=64)
        self._step_combine = 0.0
        self._step_extra_posted: float = 0
        self._extra_plan_left = 0.0
        self._piece_room: float | None = None
        # two_slo: the step's first wait, first and last receive (clock).
        self._mark_wait: float | None = None
        self._mark_first: float | None = None
        self._mark_last: float | None = None
        self._prev_combine = 0.0
        self._mb_tokens: list[int] | None = None
        self._step_context: int | None = None
        self._step_dispatch = 0.0
        self._step_rows = 0
        self._prev_dispatch = 0.0
        self._prev_rows = 0
        self._ranks = (1, 1)
        self._layers = 0
        # two_slo: the decision, the coefficients (s), the experts (an FFN
        # rank's, all, a token's), the ratios, the computed step time of the
        # last decision (max(T_rest computed, D / B)) for the next ratio, the
        # last measured step less its KV past the room, the step length K_need
        # used, what the step may still post, and the steps in a row that
        # wanted a more accurate position.
        self.decision2 = TwoSloDecision()
        self._coef_attn: tuple[float, float, float] | None = (
            config.t_attn if self._two and len(config.t_attn) == 3 else None
        )
        self._coef_ffn: tuple[float, float, float] | None = (
            config.t_ffn if self._two and len(config.t_ffn) == 3 else None
        )
        self._experts = (0, 0, 0)
        self._ratios2: deque[float] = deque(maxlen=config.ratio_window)
        # FIX: the KV the step that ended posted and its computed terms
        # (L x m x t_attn, L x the largest other term, D), for its ratio.
        self._fix = self._two and config.fix
        self._fix_prev_posted = 0
        self._fix_prev: tuple[float, float, float] | None = None
        self._two_calc_prev: float | None = None
        self._last_adjusted: float | None = None
        self._two_step = config.tpot_s
        self._k_left = float("inf")
        self._raise_streak = 0
        self._view: FormatView | None = None
        self._step_room = 0.0
        # two_slo (FIT): the samples of a micro-batch's Attention (its tokens,
        # its context, its own computation measured here) and of an FFN rank's
        # (active experts, rows received, its GPU time, from the partial sums'
        # notifications); the real tokens and context of each micro-batch.
        fit, level = self._two and config.fit, config.fit_level_window
        self._fit_attn = _Fit(config.fit_window, level) if fit else None
        self._fit_ffn = _Fit(config.fit_window, level) if fit else None
        # COST: the receive costs of an Attention stage, fitted from its time
        # (posts made in it, KV bytes that came in during it); the KV's
        # arrival on the link (FILL's queue: start, end, bytes); the posts of
        # the stage and of the step; the bytes of the last posts; the terms
        # of the step that ended (L x m x t_attn, L x the largest other term,
        # D / B) and its posts, for its ratio.
        self._cost = self._two and config.cost
        self._cost_posted = self._cost and config.cost_posted
        self._cost_fit: _CostFit | _CostSlope | None = None
        if self._cost_posted:
            self._cost_fit = _CostSlope(
                config.cost_window,
                config.cost_post_s,
                config.cost_rx_s_per_byte,
                config.cost_min_stages,
            )
        elif self._cost:
            self._cost_fit = _CostFit(
                config.fit_window, config.cost_post_s, config.cost_rx_s_per_byte
            )
        self._cost_coef = (config.cost_post_s, config.cost_rx_s_per_byte)
        if isinstance(self._cost_fit, _CostSlope):
            self._cost_coef = self._cost_fit.coef
        # COST_FIXED: the fit, gamma_0 in use (0 without), the cell of the
        # step in progress and the steps counted.
        self._fixed = _FixedCost() if self._cost_posted and config.cost_fixed else None
        self._gamma0 = 0.0
        self._fixed_cell: tuple[int, int, int] | None = None
        self._fixed_steps = 0
        self._arrivals: deque[tuple[float, float, int]] = deque()
        self._stage_posts = 0
        self._step_posts = 0
        # COST_POSTED: the KV bytes posted in the stage; the Attention samples
        # of the step.
        self._stage_bytes = 0
        self._step_clean = 0
        self._post_sizes: deque[int] = deque(maxlen=64)
        self._cost_prev: tuple[float, float, float] | None = None
        self._cost_prev_posts = 0
        self._mb_real: list[int] = []
        self._mb_context: list[float] = []
        # two_slo: the request router's UDP port for every decision (None: off).
        self._report_sock: socket.socket | None = None
        if config.report is not None:
            self._report_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._report_sock.setblocking(False)
            self._report_addr: tuple[str, int] = config.report
            self._report_head = f"{config.report_id} {os.getpid()}"
        self.reports_failed = 0
        # Counters for the log.
        self.pieces = 0
        self.posted_bytes = 0
        self.late = 0
        self.flushes = 0
        self.conflicts = 0
        self.missed = 0

    # -- queue -------------------------------------------------------------

    @_locked
    def add(self, read: PendingRead) -> None:
        if self.cfg.by_deadline:
            self._add_by_deadline(read)
        else:
            self._reads.append(read)
        self._waiting_sum += read.remaining_bytes
        self._k_stuck = False
        self._age.setdefault(read.request_id, 0)
        total = self._totals.get(read.request_id, 0) + read.total_bytes
        self._totals[read.request_id] = total

    def _add_by_deadline(self, read: PendingRead) -> None:
        """slo, two_slo: queue ``read`` after every read due no later than it."""
        request_id = read.request_id
        if request_id not in self._deadline:
            start = getattr(read, "ttft_start", None)
            left = self.cfg.ttft_s
            if start is not None:
                left += start - self._wall()
            now = self._clock()
            # The first token needs one more step once the KV is in.
            self._deadline[request_id] = now + left - self.step_time
            if self._two:
                self._deadline_raw[request_id] = now + left - self.cfg.deadline_s
        order = self._deadline_raw if self._acting else self._deadline
        due = order[request_id]
        at = len(self._reads)
        while at and order.get(self._reads[at - 1].request_id, due) > due:
            at -= 1
        self._reads.insert(at, read)

    @_locked
    def pending(self, request_id: str) -> bool:
        return any(r.request_id == request_id for r in self._reads)

    @_locked
    def drop(self, request_id: str) -> None:
        self._waiting_sum -= sum(
            r.remaining_bytes for r in self._reads if r.request_id == request_id
        )
        self._reads = deque(r for r in self._reads if r.request_id != request_id)
        self._k_stuck = False
        self._age.pop(request_id, None)
        self._totals.pop(request_id, None)
        self._deadline.pop(request_id, None)
        self._deadline_raw.pop(request_id, None)

    @_locked
    def clear(self) -> None:
        self._thread_stop = True
        self._reads.clear()
        self._waiting_sum = 0
        self._k_stuck = False
        self._age.clear()
        self._totals.clear()
        self._flying.clear()
        self._fly.clear()
        self._fly_due.clear()
        self._deadline.clear()
        self._deadline_raw.clear()

    @property
    def step_time(self) -> float:
        """Seconds between two steps with receives (median of the recent
        ones; the TPOT SLO until there are a few)."""
        if len(self._steps) < _STEP_SAMPLES_MIN:
            return self.cfg.tpot_s
        ordered = sorted(self._steps)
        return ordered[len(ordered) // 2]

    @property
    def step_need(self) -> int:
        """slo: bytes the current step needs for the deadlines (two_slo
        acting: ``K_need``)."""
        return int(self._need)

    @property
    def step_posted(self) -> int:
        """Bytes posted since the current step began."""
        return self._step_posted

    @property
    def step_extra(self) -> int:
        """slo: bytes the current step began with beyond the idle time
        (two_slo acting: the KV planned past the room)."""
        return int(self._extra_at_begin)

    @property
    def waiting_bytes(self) -> int:
        if self.cfg.waiting_sum:
            return self._waiting_sum
        return sum(r.remaining_bytes for r in self._reads)

    @property
    def rate(self) -> float:
        """Bytes per second at which KV arrives (largest recent measurement;
        ``GBPS`` with ``B_FIXED``)."""
        if self._fill and not self.cfg.b_fixed:
            return self._b_now
        if self.cfg.b_fixed or len(self._rates) < 4:
            return self.cfg.rate
        return max(self._rates)

    @property
    def b_measured(self) -> bool:
        """FILL: whether ``rate`` is measured (else ``GBPS``)."""
        return self._fill and not self.cfg.b_fixed and len(self._b_samples) >= 4

    @property
    def alpha(self) -> float:
        """FILL: seconds from posting a READ to its first bytes (0 until
        measured)."""
        return self._alpha_now

    @property
    def coef_attn(self) -> tuple[float, float, float]:
        """two_slo: ``a_0``, ``a_tok``, ``a_ctx`` in use (s)."""
        return self._coef_attn or (0.0, 0.0, 0.0)

    @property
    def coef_ffn(self) -> tuple[float, float, float]:
        """two_slo: ``f_0``, ``f_exp``, ``f_tok`` in use (s)."""
        return self._coef_ffn or (0.0, 0.0, 0.0)

    @_locked
    def set_model_bytes(
        self, attn_layer: int | None, expert: int | None, kv_token_layer: int
    ) -> None:
        """``two_slo``: the bytes an Attention rank reads for a layer's weights
        and an FFN rank for an expert's (None: not known), and the KV bytes of
        a context token in a layer; the coefficients not given start from them
        over ``MEM_GBS``."""
        if not self._two:
            return
        mem = self.cfg.mem_rate
        if self._coef_attn is None:
            if attn_layer is None:
                raise ValueError(
                    "two_slo: the Attention weights of this model are not known; "
                    "set VLLM_NIXL_KV_PULL_PACE_T_ATTN_US"
                )
            self._coef_attn = (attn_layer / mem, 0.0, kv_token_layer / mem)
        if self._coef_ffn is None:
            if expert is None:
                raise ValueError(
                    "two_slo: the expert weights of this model are not known; "
                    "set VLLM_NIXL_KV_PULL_PACE_T_FFN_US"
                )
            self._coef_ffn = (0.0, expert / mem, 0.0)

    @_locked
    def note_done(self, nbytes: int, seconds: float) -> None:
        """A piece of ``nbytes`` took ``seconds`` from post to completion
        (FILL times the pieces itself)."""
        if self._fill:
            return
        if nbytes >= _RATE_MIN_BYTES and seconds > 0:
            self._rates.append(nbytes / seconds)

    # -- step structure ----------------------------------------------------

    @_locked
    def on_step_begin(
        self,
        tokens: int | None = None,
        mb_tokens: list[int] | None = None,
        context: int | None = None,
    ) -> None:
        """A step begins; ``tokens``: what it schedules (None: not known);
        ``mb_tokens``: the tokens (padded) of each of its micro-batches;
        ``context``: the context tokens of its requests (None: not known)."""
        now = self._clock()
        if self._thread_on and self._thread is None:
            self._thread = threading.Thread(
                target=self._thread_main, name="kv-pull-pacer", daemon=True
            )
            self._thread.start()
        self.step_looks, self.step_held, self.step_ahead = 0, 0.0, 0
        if self.cfg.postlog:
            self.post_times = [0] * 21
            self._pl_mark = None
        self.gap_delays = []
        self._step_tokens = tokens
        self._step_posted = 0
        if self._last_begin is not None and self._last_had_gaps:
            self._steps.append(now - self._last_begin)
            if self._two:
                last, _ = self._measured_step(now)
                self.decision2.last_step = last
                # The KV taken past the room made the step longer.
                adjusted = max(last - self._step_extra_posted / self.rate, 1e-6)
                if self._cost_posted:
                    # COST_POSTED: the most r with max(r attn + c K, r
                    # other, (D + K) / B) within the measured step, K the KV
                    # it posted (the Attention host's time for it adds once,
                    # outside the ratio), nothing taken off.
                    posted = self._fix_prev_posted
                    c = self._cost_coef[1]
                    # COST_FIXED: and gamma_0 once for a step that posted.
                    g_0 = self._gamma0 if posted else 0.0
                    self._last_adjusted = max(last - c * posted - g_0, 1e-6)
                    if self._cost_prev is not None:
                        attn, other, link = self._cost_prev
                        rest = max(other, link + posted / self.rate)
                        cands = []
                        if attn > 0:
                            cands.append(max(last - c * posted - g_0, 1e-6) / attn)
                        if rest > 0:
                            cands.append(last / rest)
                        if cands:
                            self._ratios2.append(min(cands))
                    if self._fixed is not None:
                        self._fixed_sample(now, last, posted)
                elif self._cost:
                    # COST: the step computed with the posts and the KV it
                    # took (the Attention host's time for them).
                    self._last_adjusted = adjusted
                    if self._cost_prev is not None:
                        attn, other, link = self._cost_prev
                        c_post, c_rx = self._cost_coef
                        recv = c_post * self._cost_prev_posts
                        recv += c_rx * self._fix_prev_posted
                        den = max(attn + recv, other, link)
                        if den > 0:
                            self._ratios2.append(adjusted / den)
                elif not self._fix:
                    self._last_adjusted = adjusted
                    if self._two_calc_prev:
                        self._ratios2.append(adjusted / self._two_calc_prev)
                else:
                    # FIX: the step (its start to its end, the time between
                    # steps apart) computed with the KV it posted (the
                    # Attention host's time for it in the Attention term).
                    if self._last_end is not None:
                        last = self._last_end - self._last_begin
                    posted = self._fix_prev_posted
                    c = self.cfg.recv_s_per_byte
                    self._last_adjusted = max(last - c * posted, 1e-6)
                    if self._fix_prev is not None:
                        attn, other, d_prev = self._fix_prev
                        den = max(
                            attn + c * posted, other, (d_prev + posted) / self.rate
                        )
                        if den > 0:
                            self._ratios2.append(last / den)
        self._fix_prev = None
        self._two_calc_prev = None
        if self._cost_fit is not None:
            self._cost_prev = None
            self._step_posts = 0
            arrivals = self._arrivals
            while arrivals and arrivals[0][1] <= now:
                arrivals.popleft()
            self._cost_coef = self._cost_fit.solve(self._post_bytes())
            if self._fixed is not None and self._fixed.coef is not None:
                # COST_FIXED: the per-step fit in place of the stages' slope.
                self._gamma0, gamma = self._fixed.coef
                self._cost_coef = (0.0, gamma)
            self.decision2.cost_clean = self._step_clean
            if isinstance(self._cost_fit, _CostSlope):
                self.decision2.cost_kv_stages = self._cost_fit.kv_stages
            self._step_clean = 0
        if self._two:
            self._mb_tokens = mb_tokens
            self._step_context = context
            self._split_micro_batches()
            if self._fit_attn is not None:
                self._coef_attn = self._fit_attn.solve(self.coef_attn)
            if self._fit_ffn is not None:
                self._coef_ffn = self._fit_ffn.solve(self.coef_ffn)
        self._step_extra_posted = 0
        self._window_extra = 0
        self._step_room = 0.0
        self._last_begin = now
        self._last_end = None
        self._step_t0 = now
        self._mark_wait = self._mark_first = self._mark_last = None
        self._gap_t = None
        self._gap_i = 0
        self._waiting = False
        self._quota = None
        if self.cfg.by_deadline:
            self._plan_step(now)
        if self._two:
            self._view = _format_view() if _format_view is not None else None
            self._decide_two(now)
        if self._fill:
            self.on_time_step = 0
            self.b_sample_step = 0
            self.windows_step = 0
            self.window_fallback_step = 0
            self.quiet_skip_step = 0
            if self._ce:
                self._ce_disp.clear()
                self._ce_disp_in.clear()
                self._ce_pred.clear()
                self._ce_left = None
                self._ce_held_at = -1
                self.ce_cut_step = self.ce_held_step = 0
                self.ce_cut_bytes_step = 0.0
            self._step_no += 1
            if self.cfg.quiet:
                oldest = self._step_no - self.cfg.quiet
                for i, steps in self._interval_steps.items():
                    times = self._intervals[i]
                    while steps and steps[0] <= oldest:
                        steps.popleft()
                        times.popleft()
            self._gap_left = 0.0
            self._due_set = False
            if self._reads:
                self._scan(now)
                window = _low(self._first_gaps)
                room = 0.0
                if window is not None:
                    room = window - 2 * self.cfg.margin_s - self._inbound / self.rate
                self._fill_window(now, room, self._gaps_per_step + 1, share=False)
        elif self._reads and self.cfg.paced_in_gaps and not self._busy(late=False):
            # Every receive of the step is still ahead of this piece; with
            # two_slo it takes nothing past the room (the receives share it).
            self._boundary_piece(
                _low(self._first_gaps), self._gaps_per_step + 1, share=not self._two
            )

    def _measured_step(self, now: float) -> tuple[float, float]:
        """The step that ended last, from its start to ``now``, less the time
        the engine was idle after it; and that idle time."""
        assert self._last_begin is not None
        last = now - self._last_begin
        idle = 0.0
        if self._last_end is not None:
            between = now - self._last_end
            if between > self.cfg.tpot_s:
                # No requests: the engine was idle, not slow.
                idle = between - (_low(self._betweens) or 0.0)
                last -= idle
            else:
                self._betweens.append(between)
        return last, idle

    def _plan_step(self, now: float) -> None:
        """slo: what this step needs for the deadlines (requests in deadline
        order: the most that the KV up to a deadline needs per step left
        before it) and what it may take beyond the idle time."""
        step = self.step_time
        self._step_posted = 0
        self._conflict_counted = False
        self._extra_left = max(self.cfg.tpot_s - step, 0.0) * self.rate
        self._extra_at_begin = self._extra_left
        need = 0.0
        upto = 0
        for read in self._reads:
            upto += read.remaining_bytes
            due = self._deadline.get(read.request_id, now)
            need = max(need, upto / max(int((due - now) / step), 1))
        self._need = need

    def _decide_two(self, now: float) -> None:
        """two_slo: the step's values, its rule, ``K`` and the position it
        wants (see the module docstring); with ``act`` they replace the plan
        of ``slo``."""
        cfg = self.cfg
        b = self.rate
        d = self.decision2
        d.steps += 1
        tokens, prev_tokens = self._step_tokens, self._prev_tokens
        scale = tokens / prev_tokens if tokens and prev_tokens else 1.0
        view = self._view
        position = view.position if view is not None else 0
        lowest = view.lowest if view is not None else 0
        sizes = None
        if view is not None and view.position_bytes:
            sizes = [nbytes * scale for nbytes in view.position_bytes]
            d_now, d_min = sizes[position], sizes[lowest]
        else:
            d_now = d_min = self._prev_combine * scale
        # T_rest: computed from the step's inputs times the ratio; before
        # enough ratios, the last measured step (None: none yet).
        inputs = self._two_inputs()
        terms, round_term, calc = (0.0, 0.0, 0.0, 0.0), 0.0, 0.0
        if inputs is not None:
            terms, round_term, calc = self._two_terms(inputs, d_now, scale)
        enough = len(self._ratios2) >= min(_STEP_SAMPLES_MIN, cfg.ratio_window)
        ratio = sum(self._ratios2) / len(self._ratios2) if enough else 0.0
        t_rest: float | None = self._last_adjusted
        if calc > 0 and enough:
            t_rest = calc * ratio
        if calc > 0:
            self._two_calc_prev = max(calc, d_now / b)
            if self._fix:
                layers = max(self._layers, 1)
                self._fix_prev = (layers * terms[0], layers * max(terms[1:]), d_now)
            if self._cost:
                layers = max(self._layers, 1)
                other = layers * max(terms[1:])
                self._cost_prev = (layers * terms[0], other, d_now / b)
        # FIX: T_rest is the step alone; a token waits for it and the time
        # between steps.
        between = 0.0
        if self._fix and self._betweens:
            between = _quantile(self._betweens, 0.5)
        # K_need: requests in deadline order, the most that the KV up to a
        # deadline needs per step left before it.
        step = max(cfg.tpot_s if t_rest is None else t_rest + between, d_now / b)
        left_bytes: dict[str, int] = {}
        for read in self._reads:
            rid = read.request_id
            left_bytes[rid] = left_bytes.get(rid, 0) + read.remaining_bytes
        order = sorted(left_bytes, key=lambda r: self._deadline_raw.get(r, now))
        need = 0.0
        upto = 0
        late: set[str] = set()
        for rid in order:
            left = self._deadline_raw.get(rid, now) - now
            if (left - step) * b < left_bytes[rid]:
                # It cannot make its deadline any more.
                late.add(rid)
                if cfg.late_back:
                    continue
            upto += left_bytes[rid]
            need = max(need, upto / max(int(left / step) - 1, 1))
        waiting = sum(left_bytes.values())
        # The rule, K and what the step takes past its room.
        tpot = cfg.tpot_s
        if self._fix and self._betweens:
            # FIX: TPOT is the time from a token to the next, the step and
            # the time between steps.
            d.fix_between = between
            tpot = max(tpot - between, 0.5 * tpot)
        bound = tpot if cfg.stretch or t_rest is None else t_rest
        # cap: the most the step's pieces take (the room for rule 1 and 0).
        rule, k, extra, cap = 0, 0.0, 0.0, float("inf")
        if t_rest is not None and (self._fix or self._cost):
            rule_tpot, rule_bound = tpot, bound
            if self._cost_posted:
                # COST_POSTED: the rules' target is f x T_P as well.
                rule_tpot = cfg.tpot_margin * tpot
                rule_bound = rule_tpot if cfg.stretch else bound
            rule, k, extra, cap, t_plan = self._fix_rules(
                d,
                t_rest,
                calc,
                terms,
                d_now,
                d_min,
                need,
                waiting,
                rule_tpot,
                rule_bound,
                self._cost_per_byte() if self._cost else None,
            )
        elif t_rest is not None:
            room = max(t_rest * b - d_now, 0.0)
            cap = room
            if t_rest > tpot:
                k = min(room, waiting)
            elif d_now + need <= t_rest * b:
                rule, k = 1, min(room, waiting)
            else:
                if d_now + need <= bound * b:
                    rule, k = 2, need
                    if cfg.fill_cap:
                        k = max(need, min(bound * b - d_now, waiting))
                else:
                    rule = 3 if d_min + need <= bound * b else 4
                    k = max(bound * b - d_now, 0.0)
                extra = max(k - room, 0.0)
                cap = k
        want = position
        if rule and sizes is not None and t_rest is not None:
            fit = cfg.tpot_margin * bound * b
            want = self._two_want(sizes, need, position, lowest, fit, t_rest * b)
        if cfg.time_lower and sizes is not None and t_rest is not None and calc > 0:
            timed, d.time_rest = self._two_time_position(
                sizes, position, lowest, terms, calc, t_rest, cfg.tpot_margin * tpot
            )
            d.time_bytes_want, d.time_position = want, timed
            if timed > want:
                if timed > position:
                    self._raise_streak = 0
                    chunk = view.lower_chunk if view is not None else 1
                    timed = min(-(-timed // chunk) * chunk, lowest)
                want = timed
        if t_rest is None:
            t_plan = 0.0
        elif not (self._fix or self._cost):
            t_plan = max(t_rest, (d_now + k) / b)
        d.rule, d.t_rest, d.t_calc, d.t_plan = rule, t_rest or 0.0, calc, t_plan
        d.d, d.d_min, d.b = int(d_now), int(d_min), b
        d.need, d.k, d.waiting = int(need), int(k), waiting
        d.position, d.want = position, want
        d.over = int(max(d_now + need - (bound or tpot) * b, 0.0))
        d.tpot_room = int(tpot * b - need)
        d.short, d.extra = int(max(need - k, 0.0)) if rule else 0, int(extra)
        d.m = len(inputs[0]) if inputs is not None else 0
        d.layers = self._layers
        d.tokens = -1 if tokens is None else tokens
        if self._fixed is not None:
            self._fixed_cell = (d.m, position, d.tokens // 8)
            d.fixed_gamma0 = self._gamma0
            d.fixed_samples = len(self._fixed.samples)
        d.terms, d.round, d.ratio = terms, round_term, ratio
        if self._ce and d.m and terms[1] > 0:
            # COMBINE_EST: without FFN samples, the FFN term's micro-batch.
            self._ce_ffn_terms = terms[1] / d.m
        d.coef_attn, d.coef_ffn = self.coef_attn, self.coef_ffn
        if self._cost_fit is not None:
            fit = self._cost_fit
            d.cost = (*self._cost_coef, fit.corr, fit.merged)
        d.late = len(late)
        self._two_step = t_plan if rule else tpot
        # Only a rank that receives partial sums (an AFD Attention rank) and
        # acts: the request router holds new requests while it reports rule 4.
        if self._report_sock is not None and self._acting and self._gaps_per_step:
            message = f"{self._report_head} {d.steps} {rule} {waiting}"
            try:
                self._report_sock.sendto(message.encode(), self._report_addr)
            except OSError:
                self.reports_failed += 1
        if self._acting:
            self._need = need
            self._extra_left = self._extra_at_begin = extra
            self._extra_plan_left = extra
            self._k_left = cap
            self._k_stuck = False
            if rule == 4:
                self.conflicts += 1
            if cfg.late_back and late and len(late) < len(left_bytes):
                # The requests that can still make their deadline go first.
                self._reads = deque(
                    [r for r in self._reads if r.request_id not in late]
                    + [r for r in self._reads if r.request_id in late]
                )

    def _fixed_sample(self, now: float, last: float, posted: int) -> None:
        """COST_FIXED: the step that ended (``last`` long, ``posted`` KV
        bytes) as a baseline of its cell or a sample, and the fit every
        ``_FIXED_EVERY`` steps."""
        t0 = time.perf_counter_ns()
        fixed, cell = self._fixed, self._fixed_cell
        assert fixed is not None
        self._fixed_steps += 1
        step = self._fixed_steps
        if cell is not None:
            if posted:
                fixed.add_kv(cell, step, float(posted), last)
            elif self._last_begin is not None and not self._arrived(
                self._last_begin, now
            ):
                fixed.add_free(cell, step, last)
        if step % _FIXED_EVERY == 0:
            fixed.solve()
        self.decision2.fixed_ns = time.perf_counter_ns() - t0

    def _post_bytes(self) -> float:
        """COST: a post's bytes, the mean of the last posts (before any:
        512 KiB)."""
        sizes = self._post_sizes
        return sum(sizes) / len(sizes) if sizes else 512.0 * 1024

    def _cost_per_byte(self) -> float:
        """COST: the Attention host's time per KV byte taken, with a post's
        share (``c_rx + c_post / post bytes``)."""
        c_post, c_rx = self._cost_coef
        return c_rx + c_post / self._post_bytes()

    def _arrived(self, t_0: float, t_1: float) -> float:
        """COST: the KV bytes that came in during ``[t_0, t_1]`` (FILL's
        queue, pro rata)."""
        arrivals = self._arrivals
        while arrivals and arrivals[0][1] <= t_0:
            arrivals.popleft()
        total = 0.0
        for start, end, nbytes in arrivals:
            if start >= t_1:
                break
            if end > start:
                total += nbytes * (min(end, t_1) - max(start, t_0)) / (end - start)
        return total

    def _fix_rules(
        self,
        d: TwoSloDecision,
        t_rest: float,
        calc: float,
        terms: tuple[float, ...],
        d_now: float,
        d_min: float,
        need: float,
        waiting: float,
        tpot: float,
        bound: float,
        c: float | None = None,
    ) -> tuple[int, float, float, float, float]:
        """two_slo with FIX: the rules with the Attention host's time for the
        KV it receives. A step that receives ``K`` takes ``ratio x layers x
        max(t_attn + c x K / layers, t_ffn, t_dispatch, t_combine)``
        (COST_POSTED: ``max(ratio x layers x t_attn + c x K, ratio x layers x
        max(t_ffn, t_dispatch, t_combine))``; ``c``: ``RECV_MS_PER_MB``, or
        with COST the fitted cost per byte) and at
        least ``(D + K) / B`` on the link (``B`` times LINK_MARGIN's
        ``f_link`` here). Returns the rule, ``K``, what it takes past the free
        room (with COST: past the link's room at ``B``, which is what FILL
        places outside the gaps and takes off the measured step), the cap and
        the planned step time."""
        b = self.rate * self.cfg.link_margin
        link_extra = c is not None
        if c is None:
            c = self.cfg.recv_s_per_byte
        layers = max(self._layers, 1)
        # The ratio in use (before enough ratios: the measured step / calc).
        r = t_rest / calc if calc > 0 else 1.0
        attn = layers * terms[0]
        other = layers * max(terms[1:]) if len(terms) > 1 else 0.0

        outside = self._cost_posted
        # COST_FIXED: once for any K > 0 (0 without).
        g_0 = self._gamma0

        def cpu_cap(t: float) -> float:
            # The most KV with ratio x max(attn + c K, other) <= t
            # (COST_POSTED: max(ratio x attn + c K, ratio x other) <= t;
            # COST_FIXED: with gamma_0 in the Attention side).
            # Why the c K term: see COST_POSTED in the module docstring.
            if calc <= 0 or c <= 0:
                return float("inf")
            if outside:
                return max((t - r * attn - g_0) / c, 0.0)
            return max((t / r - attn) / c, 0.0)

        def k_cap(t: float) -> float:
            return max(min(t * b - d_now, cpu_cap(t)), 0.0)

        room = max(t_rest * b - d_now, 0.0)
        free = min(room, cpu_cap(t_rest))
        link_room = max(t_rest * self.rate - d_now, 0.0)
        rule, extra, cap = 0, 0.0, free
        if t_rest > tpot:
            k = min(free, waiting)
        elif d_now + need <= t_rest * b and need <= free:
            rule, k = 1, min(free, waiting)
        else:
            top = k_cap(bound)
            if need <= top:
                rule, k = 2, need
                if self.cfg.fill_cap:
                    k = max(need, min(top, waiting))
            else:
                fits = d_min + need <= bound * b and need <= cpu_cap(bound)
                rule, k = (3 if fits else 4), top
            extra = max(k - (link_room if link_extra else free), 0.0)
            cap = k
        d.fix_free = int(min(free, 2**62))
        d.fix_cap = int(min(k_cap(bound), 2**62))
        if calc <= 0:
            t_cpu = t_rest
        elif outside:
            t_cpu = max(r * attn + c * k + (g_0 if k > 0 else 0.0), r * other)
        else:
            t_cpu = r * max(attn + c * k, other)
        return rule, k, extra, cap, max(t_cpu, t_rest, (d_now + k) / b)

    def _two_time_position(
        self,
        sizes: list[float],
        position: int,
        lowest: int,
        terms: tuple[float, float, float, float],
        calc: float,
        t_rest: float,
        limit: float,
    ) -> tuple[int, float]:
        """TIME_LOWER: the most accurate position whose ``T_rest(p)`` is at
        most ``limit`` (else the most accurate one within 1% of the least)
        and its ``T_rest(p)``: ``T_rest`` with the dispatch and partial-sum
        terms at ``D(p)`` instead of ``D``."""
        if not sizes[position]:
            return position, t_rest
        layers = max(self._layers, 1)
        t_attn, t_ffn, t_dispatch, t_combine = terms
        rests = []
        for p in range(lowest + 1):
            share = sizes[p] / sizes[position]
            calc_p = layers * max(t_attn, t_ffn, t_dispatch * share, t_combine * share)
            rests.append(t_rest * calc_p / calc)
        fit = next((p for p, rest in enumerate(rests) if rest <= limit), None)
        if fit is None:
            least = min(rests) * 1.01
            fit = next(p for p, rest in enumerate(rests) if rest <= least)
        return fit, rests[fit]

    def _two_want(
        self,
        sizes: list[float],
        need: float,
        position: int,
        lowest: int,
        bound: float,
        rest: float,
    ) -> int:
        """two_slo: the position a step wants, the most accurate one whose
        partial sums and ``need`` fit in ``bound`` bytes (the least accurate
        allowed when none does), with the format rule's settings: lowered to
        a multiple of ``lower_chunk``, raised only after ``raise_steps``
        steps in a row and, with ``raise_rest``, only within ``rest``."""
        view = self._view
        assert view is not None
        fit = next((p for p in range(lowest + 1) if sizes[p] + need <= bound), lowest)
        if fit > position:
            self._raise_streak = 0
            chunk = view.lower_chunk
            return min(-(-fit // chunk) * chunk, lowest)
        if fit < position and view.raise_rest:
            fit = next(
                (p for p in range(position) if sizes[p] + need <= rest), position
            )
        if fit >= position:
            self._raise_streak = 0
            return position
        self._raise_streak += 1
        return fit if self._raise_streak >= view.raise_steps else position

    def _split_micro_batches(self) -> None:
        """two_slo: the real tokens of the step's micro-batches (the padding
        is at the end) and their share of its context."""
        mb_tokens, tokens = self._mb_tokens or [], self._step_tokens
        real, start = [], 0
        for padded in mb_tokens:
            real.append(min(max(tokens - start, 0), padded) if tokens else padded)
            start += padded
        total = sum(real) or 1
        context = self._step_context or 0
        self._mb_real = real
        self._mb_context = [context * tok / total for tok in real]

    def _two_inputs(self) -> tuple | None:
        """two_slo: the step's micro-batch tokens (padded), tokens and context
        (None: the micro-batches or the MoE layers are not known yet)."""
        if not self._mb_tokens or not self._layers:
            return None
        return (self._mb_tokens, self._step_tokens, self._step_context)

    def _two_terms(
        self, inputs: tuple, d_now: float, scale: float
    ) -> tuple[tuple[float, float, float, float], float, float]:
        """two_slo: a MoE layer's four terms (s) for the step's micro-batches
        (Attention, FFN, dispatches, partial sums on an FFN rank's port), a
        micro-batch's round (logged only) and ``T_rest`` before the ratio."""
        layers = self._layers
        b = self.rate
        # FFN_GBPS: the transfers through an FFN rank's port at its rate.
        port = self.cfg.ffn_rate or b
        real = self._mb_real
        total = sum(real) or 1
        a_0, a_tok, a_ctx = self.coef_attn
        f_0, f_exp, f_tok = self.coef_ffn
        attn_ranks, ffn_ranks = self._ranks
        node_experts, experts, top_k = self._experts
        prev_tokens = self._prev_tokens
        visits = self._prev_rows / layers / prev_tokens if prev_tokens else 0.0
        dispatch = self._prev_dispatch * scale / layers
        t_attn = t_ffn = round_term = 0.0
        for tok, ctx in zip(real, self._mb_context):
            share = tok / total
            attn = a_0 + a_tok * tok + a_ctx * ctx
            sent = attn_ranks * tok
            ffn = (
                f_0
                + f_exp * active_experts(node_experts, experts, top_k, sent)
                + f_tok * sent * visits / ffn_ranks
            )
            t_attn += attn
            t_ffn += ffn
            round_term = max(
                round_term,
                attn + ffn + (dispatch + d_now / layers) * share / min(b, port),
            )
        t_dispatch = dispatch * max(1.0, attn_ranks / ffn_ranks) / port
        t_combine = d_now / layers * attn_ranks / ffn_ranks / port
        terms = (t_attn, t_ffn, t_dispatch, t_combine)
        return terms, round_term, layers * max(terms)

    def _finish_two_step(self) -> None:
        """two_slo: what the step that ends measured, and the inputs of the
        next decision (its partial sums, tokens, MoE layers and dispatches)."""
        d = self.decision2
        d.end_combine = int(self._step_combine)
        d.end_kv = self._step_posted
        self._fix_prev_posted = self._step_posted
        self._cost_prev_posts = self._step_posts
        d.end_extra = int(self._step_extra_posted)
        d.end_room = int(self._step_room)
        t0 = self._step_t0 or 0.0
        d.end_first_wait, d.end_first_gap, d.end_last_gap = (
            -1.0 if t is None else t - t0
            for t in (self._mark_wait, self._mark_first, self._mark_last)
        )
        if not self._gap_i:
            return
        self._prev_combine = self._step_combine
        self._prev_tokens = self._step_tokens
        if self._mb_tokens:
            self._layers = max(round(self._gap_i / len(self._mb_tokens)), 1)
        self._prev_dispatch, self._prev_rows = self._step_dispatch, self._step_rows

    @_locked
    def on_gap(self, inbound_bytes: int, now: float | None = None) -> None:
        if not self.cfg.postlog:
            self._on_gap(inbound_bytes, now)
            return
        w0, c0, p0 = time.monotonic_ns(), time.thread_time_ns(), self.pieces
        self._pl_in_gap = True
        try:
            self._on_gap(inbound_bytes, now)
        finally:
            self._pl_in_gap = False
            w1, c1 = time.monotonic_ns(), time.thread_time_ns()
            posted = self.pieces > p0
            k = 0 if posted else 3
            self.post_times[k] += w1 - w0
            self.post_times[k + 1] += c1 - c0
            self.post_times[k + 2] += 1
            self._pl_mark = (w1, c1, posted)

    def _gap_key(self) -> int:
        return threading.get_ident() if self.cfg.gap_after == "yield" else 0

    def defer_gap(self, inbound_bytes: int) -> None:
        """GAP_AFTER: note a receive as it comes in; it is handled at the
        launch point (``flush_gap``), at the next wait or at the step's end.
        With "yield" the thread holding the turn notes it without the lock."""
        key = self._gap_key()
        if self._yield and key not in self._pending_gap:
            self._pending_gap[key] = (inbound_bytes, self._clock())
            return
        with self.lock:
            if key in self._pending_gap:
                self.flush_gap()
            self._pending_gap[key] = (inbound_bytes, self._clock())

    @_locked
    def flush_gap(self, every: bool = False, before: float | None = None) -> None:
        """GAP_AFTER: handle the receive noted by ``defer_gap`` in this thread
        (``every``: in every thread, as at the step's end; ``before``: in
        every thread, those that came in by then), if any, as of the time it
        came in, oldest first."""
        if every or before is not None:
            noted = sorted(
                (pending[1], key)
                for key, pending in list(self._pending_gap.items())
                if before is None or pending[1] <= before
            )
            keys = [key for _, key in noted]
        else:
            keys = [self._gap_key()] if self._gap_key() in self._pending_gap else []
        for key in keys:
            pending = self._pending_gap.pop(key)
            self.gap_delays.append(self._clock() - pending[1])
            self.on_gap(pending[0], pending[1])

    def _on_gap(self, inbound_bytes: int, now: float | None = None) -> None:
        now = self._clock() if now is None else now
        if self._gap_t is None and self._boundary_quiet:
            if self._step_t0 is not None:
                self._first_gaps.append(now - self._step_t0)
            if self._prev_last_gap_t is not None:
                self._boundaries.append(now - self._prev_last_gap_t)
        waited = None if self._wait_t is None else now - self._wait_t
        if waited is not None and self._gap_t is not None:
            self._waits.append(waited)
        self._wait_t = None
        if self._mark_first is None:
            self._mark_first = now
        self._mark_last = now
        if self._fill and self._gap_t is not None:
            # The time from the previous receive of the step to this one. When
            # these partial sums came in right after the window's KV, the KV
            # may have pushed them back: the time without it is at most what
            # was seen, and no more than the window expected (so that the
            # estimate settles on the median rather than climbing).
            seen = now - self._gap_t
            kv_end = self._q_end if self._pre_q is None else self._pre_q
            est = self._window_est
            pushed = kv_end + inbound_bytes / self.rate + self.cfg.margin_s >= now
            if est is not None and pushed:
                seen = min(seen, est)
            if not self.cfg.quiet or (
                self.pieces == self._win_pieces
                and self._win_q_end <= self._gap_t
                and self._kv_seen < self._gap_t
            ):
                times = self._intervals.setdefault(self._gap_i, deque(maxlen=8))
                times.append(seen)
                if self.cfg.quiet:
                    steps = self._interval_steps.setdefault(
                        self._gap_i, deque(maxlen=8)
                    )
                    steps.append(self._step_no)
            else:
                self.quiet_skip_step += 1
            waits = self._slot_wait.setdefault(self._gap_i, deque(maxlen=8))
            waits.append(waited or 0.0)
        if self._fill:
            self._window_extra = self._step_extra_posted
            self._pre_q = None
            self._window_est = None
        self._gap_t = now
        self._gap_i += 1
        self._stage_posts = 0
        self._stage_bytes = 0
        if self._fill:
            self._win_pieces = self.pieces
            self._win_q_end = self._q_end
        self._inbound = float(inbound_bytes)
        if self._ce:
            self._ce_receive(
                now, inbound_bytes, waited is not None and waited >= _CE_WAITED_S
            )
        self._waiting = False
        self._quota = None
        last = bool(self._gaps_per_step) and self._gap_i == self._gaps_per_step
        if last:
            self._prev_last_gap_t = now
            self._boundary_quiet = True
        if self._two:
            self._step_combine += inbound_bytes
        if not self._reads:
            self._pre_bytes, self._pre_handle = 0, None
            return
        if self._fill:
            self._fill_gap(now, last)
            return
        cfg = self.cfg
        # A small piece posted while waiting may still be coming in: the piece
        # for the computation makes room for it. Anything else in flight is
        # late, and nothing is added to it.
        ahead = 0.0
        if self._no_skip and self._extra_at_begin > 0 and not self._flying_small:
            self._flying = [h for h in self._flying if self._in_flight(h)]
        elif self._busy():
            if not self._flying_small or not cfg.paced_in_gaps or last:
                return
            ahead = cfg.small_bytes / self.rate
        if cfg.policy == "fixed":
            self._post(cfg.fixed_bytes)
        elif cfg.policy == "ratio":
            if self._gap_i % cfg.every == 0:
                self._post(cfg.ratio * self._totals[self._reads[0].request_id])
        elif last:
            self._boundary_piece(_low(self._boundaries), 1)
        else:
            # Spread over the receives left in the step (in pieces no smaller
            # than those posted while waiting); a step that cannot carry it
            # all never reaches the quota.
            left = 1
            if self._gaps_per_step:
                left = max(self._gaps_per_step - self._gap_i, 1)
                self._quota = max(self.waiting_bytes / left, 64 * 1024)
            own = _low(self._own)
            if own is None and not cfg.by_deadline:
                return
            room = 0.0
            if own is not None:
                wait = _low(self._waits) or 0.0
                room = own + cfg.wait_share * wait - cfg.margin_s - ahead
                room -= self._inbound / self.rate
            head = self._reads[0].request_id
            if cfg.by_deadline:
                # This receive and the ones after it share what is still due.
                self._take(self._slo_amount(room * self.rate, left + 1))
            elif self._quota and self._age.get(head, 0) >= cfg.late_steps:
                # Waited long enough: the even share, whatever the room.
                self._take(self._quota)
            else:
                self._take(room * self.rate)

    @_turn("defer")
    def on_wait(self, now: float | None = None) -> None:
        if self._yield and now is not None:
            # The receives of the other threads noted before this wait come
            # first (one may not have been handled outside its turn yet).
            self.flush_gap(before=now)
        if self._pl_mark is not None:
            w0, c0, posted = self._pl_mark
            self._pl_mark = None
            k = 6 if posted else 8
            self.post_times[k] += time.monotonic_ns() - w0
            self.post_times[k + 1] += time.thread_time_ns() - c0
        if now is None:
            now = self._clock()
        if self._gap_t is not None:
            own = now - self._gap_t
            self._own.append(own)
            if (
                self._cost_fit is not None
                and self._mb_real
                and self._gap_i <= self._gaps_per_step - len(self._mb_real)
            ):
                # COST: the stage's time less the Attention model, against
                # its posts and the KV that came in during it; the Attention
                # sample below without them.
                stage = (self._gap_i - 1) % len(self._mb_real)
                tok, ctx = self._mb_real[stage], self._mb_context[stage]
                a_0, a_tok, a_ctx = self.coef_attn
                rest = own - (a_0 + a_tok * tok + a_ctx * ctx)
                fit = self._cost_fit
                if isinstance(fit, _CostSlope):
                    # COST_POSTED: against the KV bytes posted in it; the
                    # Attention sample below only from a stage without any.
                    fit.add(float(self._stage_bytes), rest)
                else:
                    came = self._arrived(self._gap_t, now)
                    posts = self._stage_posts
                    fit.samples.append((float(posts), came, rest))
                    c_post, c_rx = self._cost_coef
                    own -= c_post * posts + c_rx * came
            if (
                self._fit_attn is not None
                and self._mb_real
                and self._gap_i <= self._gaps_per_step - len(self._mb_real)
                and not (self._fix and (self._step_posted or self._fly))
                and not (self._cost_posted and self._stage_bytes)
            ):
                # After a micro-batch's partial sums: its Attention of the
                # next MoE layer (none after those of the last layer).
                stage = (self._gap_i - 1) % len(self._mb_real)
                self._fit_attn.samples.append(
                    (self._mb_real[stage], self._mb_context[stage], own)
                )
                self._step_clean += 1
        self._wait_t = now
        if self._mark_wait is None and self._gap_i == 0:
            self._mark_wait = now
        self._waiting = self.cfg.small_bytes > 0 or self._fill
        self._next_poll = now

    @_turn("free")
    def on_dispatch(
        self,
        nbytes: int,
        rows: int,
        attention_ranks: int,
        ffn_ranks: int,
        node_experts: int = 0,
        experts: int = 0,
        top_k: int = 0,
    ) -> None:
        """two_slo: a dispatch of ``nbytes`` in ``rows`` rows went
        out, from one of ``attention_ranks`` to ``ffn_ranks``, each FFN rank
        with ``node_experts`` of the ``experts``, a token choosing ``top_k``
        (0: not known)."""
        if self._two:
            if self._ce:
                sent = self._clock()
                self._ce_disp.append(sent)
                port = self.cfg.ffn_rate or self.rate
                share = max(1.0, attention_ranks / max(ffn_ranks, 1))
                self._ce_disp_in.append(sent + nbytes * share / port + self.alpha)
            self._step_dispatch += nbytes
            self._step_rows += rows
            self._ranks = (attention_ranks, ffn_ranks)
            if experts:
                self._experts = (node_experts, experts, top_k)

    @_turn("free")
    def on_ffn_sample(self, gpu_ns: int, active: int, rows: int) -> None:
        """two_slo (FIT): an FFN rank computed a micro-batch of ``rows`` rows
        on ``active`` experts in ``gpu_ns``."""
        if self._fit_ffn is not None and gpu_ns > 0:
            self._fit_ffn.samples.append((active, rows, gpu_ns * 1e-9))
        if self._ce and gpu_ns > 0:
            self._ce_ffn.append(gpu_ns * 1e-9)

    @_turn("skip")
    def on_poll(self) -> None:
        if not self._waiting:
            return
        if not self._reads or not self.cfg.paced_in_gaps:
            self._waiting = False
            return
        now = self._clock()
        if now < self._next_poll:
            return
        self._next_poll = now + _POLL_EVERY_S
        if self._gaps_per_step and self._gap_i >= self._gaps_per_step:
            return
        if self._fill:
            self._fill_poll(now)
            return
        if self._quota is not None and self._quota <= 0:
            self._waiting = False
            return
        if not self._busy(late=False):
            self._take(self.cfg.small_bytes)
            self._flying_small = True

    @_locked
    def on_step_end(self) -> None:
        if self._two:
            self._last_end = self._clock()
            self.decision2.end_length = self._last_end - (self._step_t0 or 0.0)
            self._finish_two_step()
            d = self.decision2
            if self._even and d.rule:
                # SKIP=even: the next T_rest sample takes off what the step
                # received past the room it planned, not piece by piece.
                room = max(d.t_rest * d.b - d.d, 0.0)
                self._step_extra_posted = max(d.end_kv - room, 0.0)
            self._step_combine = 0.0
            self._step_dispatch, self._step_rows = 0.0, 0
        if self._gap_i:
            self._gaps_per_step = self._gap_i
        elif self._reads:
            # Nothing was received in this step: nothing to protect.
            self.flush()
        self._last_had_gaps = self._gap_i > 0
        for request_id in {r.request_id for r in self._reads}:
            self._age[request_id] = self._age.get(request_id, 0) + 1
        # slo: the deadlines bound the wait instead.
        while (
            not self.cfg.by_deadline
            and self._reads
            and self._age.get(self._reads[0].request_id, 0) >= self.cfg.max_steps
        ):
            self.flush(self._reads[0].request_id)
        self._gap_i = 0
        self._gap_t = None
        self._wait_t = None
        self._step_t0 = None
        self._waiting = False
        self._gap_left = 0.0
        self._pre_bytes, self._pre_handle = 0, None

    @_locked
    def flush(self, request_id: str | None = None) -> None:
        """Post everything that is waiting (of one request, or of all)."""
        self.flushes += 1
        while self._reads:
            read = self._reads[0]
            if request_id is not None and read.request_id != request_id:
                break
            if not self._post(float("inf"), capped=False):
                break

    # -- FILL ----------------------------------------------------------------

    def _scan(self, now: float) -> None:
        """FILL: look at the pieces in flight; time the link with the
        completions seen on time (see the module docstring)."""
        if not self._flying:
            return
        still: list[Any] = []
        on_time: list[list[Any]] = []
        unseen = False
        due = self._fly_due if self.cfg.check_due else None
        for handle in self._flying:
            info = self._fly.get(handle)
            if due is not None and now < due.get(handle, 0.0):
                # CHECK_DUE: it cannot have come in yet; not looked at.
                still.append(handle)
                continue
            if self._in_flight(handle):
                if info is not None:
                    info[2] = now
                still.append(handle)
                continue
            self._fly.pop(handle, None)
            if due is not None:
                due.pop(handle, None)
            if info is not None and now - info[2] <= _ON_TIME_S:
                on_time.append(info)
            else:
                unseen = True
        self._flying = still
        if still:
            self._kv_seen = now
        if on_time:
            self.on_time_step += len(on_time)
            b = self.rate
            # No partial sums came in while it was in flight: the receive (or
            # the step's start) before the look is older than its post.
            since = self._gap_t if self._gap_t is not None else self._step_t0
            alphas = [
                now - posted - nbytes / b
                for posted, nbytes, _, alone in on_time
                if alone and since is not None and posted >= since
            ]
            if alphas:
                self.alpha_sample_count += len(alphas)
                self._alpha_samples.extend(alphas)
                self._alpha_now = max(_quantile(self._alpha_samples, 0.5), 0.0)
            chain = self._chain_t
            if (
                chain is not None
                and len(self._alpha_samples) >= 4
                and not unseen
                and now - chain >= _FILL_GAP_MIN_S
                and all(info[0] <= chain - self._alpha_now for info in on_time)
            ):
                nbytes = sum(i[1] for i in on_time)
                self._b_samples.append(nbytes / (now - chain))
                self.b_sample_count += 1
                self.b_sample_step += 1
                if len(self._b_samples) >= 4:
                    self._b_now = _quantile(self._b_samples, 0.5)
                    if self.cfg.b_cap:
                        self._b_now = min(self._b_now, self.cfg.rate)
        if unseen or not still:
            self._chain_t = None
        elif on_time:
            self._chain_t = now
        if not still:
            self._q_end = min(self._q_end, now)

    def _fill_gap(self, now: float, last: bool) -> None:
        """FILL: the window of the receive just in."""
        # A rate sample does not take in a receive (the partial sums shared
        # the link with the KV).
        self._chain_t = None
        self._scan(now)
        cfg = self.cfg
        every = cfg.post_every
        if every > 1 and not last and self._gaps_per_step and (self._gap_i - 1) % every:
            # POST_EVERY: the window posted at an earlier receive covers this
            # one; its estimate still bounds what the next receive measures.
            times = self._intervals.get(self._gap_i)
            if times is not None and len(times) >= 2:
                self._window_est = _quantile(times, 0.5)
            return
        if self._flying:
            # A piece other than the one posted ahead should have been in.
            ahead = self._pre_handle
            if any(h is not ahead for h in self._flying):
                self.late += 1
        if self._k_stuck and not last and every <= 1:
            # DONE_SKIP: the window would post nothing (module docstring).
            self.windows_step += 1
            times = self._intervals.get(self._gap_i)
            if times is not None and len(times) >= 2:
                self._window_est = _quantile(times, 0.5)
            else:
                self.window_fallback_step += 1
            self._pre_bytes, self._pre_handle = 0, None
            self._gap_left = self._gap_room_left = 0.0
            self._due_set = False
            return
        b = self.rate
        if every > 1 and not last and self._gaps_per_step:
            self._fill_span(now, every)
            return
        if last:
            window = _low(self._boundaries)
            room = 0.0
            if window is not None:
                room = window - 2 * cfg.margin_s - self._inbound / b
            if self._fill_window(now, room, 1):
                self._boundary_quiet = False
            return
        left = 1
        if self._gaps_per_step:
            left = max(self._gaps_per_step - self._gap_i, 1)
            self._quota = max(self.waiting_bytes / left, 64 * 1024)
        times = self._intervals.get(self._gap_i)
        room = 0.0
        idle = None
        self.windows_step += 1
        if times is None or len(times) < 2:
            self.window_fallback_step += 1
        if times is not None and len(times) >= 2:
            # The link is idle until these partial sums' successor comes in;
            # the window ends MARGIN_US before that. Only what goes past the
            # idle time counts as taken past the room.
            self._window_est = _quantile(times, 0.5)
            idle = self._window_est - self._inbound / b
            room = idle - cfg.margin_s
        elif (own := _low(self._own)) is not None:
            wait = _low(self._waits) or 0.0
            room = own + cfg.wait_share * wait - cfg.margin_s - self._inbound / b
        wait_at = None
        if self._gap_i % _FILL_SPLIT_EVERY == 1 and len(self._own) >= 4:
            wait_at = now + _quantile(self._own, 0.5)
        limit = self._ce_limit(now) if self._ce else None
        self._fill_window(
            now, room, left + 1, wait_at=wait_at, idle=idle, limit=limit
        )
        waits = self._slot_wait.get(self._gap_i)
        if (
            self.cfg.ahead
            and waits is not None
            and len(waits) >= 2
            and _quantile(waits, 0.5) < self.alpha + 2 * _POLL_EVERY_S
        ):
            # The engine will not wait long enough here for a poll to post
            # the next window's first piece: it goes out now.
            self._post_ahead()
            if self._pre_bytes:
                self.step_ahead += 1

    def _fill_span(self, now: float, every: int) -> None:
        """FILL with POST_EVERY: the windows from this receive up to the
        next one that posts (``every`` receives on, the step's last at most)
        as one window, posted without splitting its end."""
        cfg = self.cfg
        b = self.rate
        left = max(self._gaps_per_step - self._gap_i, 1)
        span = min(every, left)
        self._quota = max(self.waiting_bytes * span / left, 64 * 1024)
        medians = []
        for j in range(self._gap_i, self._gap_i + span):
            times = self._intervals.get(j)
            if times is None or len(times) < 2:
                break
            medians.append(_quantile(times, 0.5))
        room = 0.0
        idle = None
        self.windows_step += 1
        if len(medians) < span:
            self.window_fallback_step += 1
        if len(medians) == span:
            self._window_est = medians[0]
            idle = sum(medians) - span * self._inbound / b
            room = idle - cfg.margin_s
        elif (own := _low(self._own)) is not None:
            wait = _low(self._waits) or 0.0
            room = span * (own + cfg.wait_share * wait - self._inbound / b)
            room -= cfg.margin_s
        receives = -(-left // span) + 1
        self._fill_window(now, room, receives, idle=idle)

    def _fill_window(
        self,
        now: float,
        room: float,
        receives_left: int,
        share: bool = True,
        wait_at: float | None = None,
        idle: float | None = None,
        limit: float | None = None,
    ) -> int:
        """FILL: a window of ``room`` seconds from ``now`` with
        ``receives_left`` receives of the step ahead (``share``: it takes its
        share of the step's excess); posts what fits and returns the bytes.
        The piece posted ahead of the receive counts in the window's room.
        ``wait_at``: when the engine is expected to start waiting; the
        window's end from then goes out as two pieces, so that both end while
        the engine waits (and looks). ``idle``: the window's idle link time,
        what counts as its room (default ``room``). ``limit`` (COMBINE_EST):
        the seconds from ``now`` before the next partial sums leave."""
        b = self.rate
        room_bytes = max(room, 0.0) * b
        amount = self._slo_amount(room_bytes, receives_left, share)
        self._piece_room = None
        ahead, self._pre_bytes, self._pre_handle = self._pre_bytes, 0, None
        idle_bytes = room_bytes if idle is None else max(idle * b, room_bytes)
        if limit is not None and amount > max(limit, 0.0) * b:
            cut = amount - max(limit, 0.0) * b
            self.ce_cut_step += 1
            self.ce_cut_bytes_step += cut
            amount -= cut
            idle_bytes = min(idle_bytes, amount)
        self._gap_room_left = max(idle_bytes - ahead, 0.0)
        self._gap_left = max(amount - ahead, 0.0)
        if self._quota is not None:
            self._quota -= ahead
        self._fill_until = now + amount / b
        self._due_set = False
        tail = 0.0
        if wait_at is not None and wait_at < self._fill_until:
            tail = (self._fill_until - wait_at) / 2
        return self._fill_post(now, tail_s=tail)

    def _next_receive(self) -> float | None:
        """FILL: when the receive being waited for is expected (None: not
        known yet)."""
        if self._gap_t is None:
            if self._step_t0 is None or len(self._first_gaps) < 4:
                return None
            return self._step_t0 + _quantile(self._first_gaps, 0.5)
        times = self._intervals.get(self._gap_i)
        if times is None or len(times) < 2:
            return None
        # The samples are of windows whose KV did not push the partial sums
        # back; this window's KV past its idle time does.
        extra = self._step_extra_posted - self._window_extra
        return self._gap_t + _quantile(times, 0.5) + extra / self.rate

    def _fill_poll(self, now: float, small: bool = True) -> None:
        """FILL: a poll while waiting for the receive (``small``: past the
        expected receive, small pieces one at a time; not for THREAD's
        looks while the engine computes)."""
        self._scan(now)
        alpha = self.alpha
        if self._gap_left > 0 and now + alpha < self._fill_until:
            self._fill_post(now, halves=True)
            self._due_set = False
            return
        if not self._due_set:
            self._due, self._due_set = self._next_receive(), True
        due = self._due
        if (
            due is not None
            and not self._pre_bytes
            and now + alpha + _POLL_EVERY_S >= due
            and now >= self._fill_until
            and self._posts_next()
        ):
            self._post_ahead()
            return
        late = due if due is not None else self._fill_until
        if small and now >= late and not self._flying and self.cfg.small_bytes:
            if self._ce:
                limit = self._ce_limit(now, waiting=True)
                piece_s = alpha + self.cfg.small_bytes / self.rate
                if limit is not None and piece_s > limit:
                    if self._ce_held_at != self._gap_i:
                        self._ce_held_at = self._gap_i
                        self.ce_held_step += 1
                    return
            # The receive is late: one small piece at a time.
            if self._quota is not None and self._quota <= 0:
                self._waiting = False
                return
            self._take(self.cfg.small_bytes)
            self._flying_small = True

    def _ce_receive(self, now: float, inbound_bytes: int, waited: bool) -> None:
        """COMBINE_EST: at a receive (``waited``: the engine was waiting for
        it), its dispatch leaves the queue and the times the partial sums of
        the others leave are predicted again."""
        sent = self._ce_disp.popleft() if self._ce_disp else None
        sent_in = self._ce_disp_in.popleft() if self._ce_disp_in else None
        pred = self._ce_pred.popleft() if self._ce_pred else None
        if self._ce_ffn:
            ffn = _quantile(self._ce_ffn, 0.5)
        elif len(self._ce_ffn_seen) >= _CE_SEEN_MIN:
            ffn = _quantile(self._ce_ffn_seen, 0.5)
        else:
            ffn = self._ce_ffn_terms
        if waited or pred is None:
            left = now - self._ce_transfer(inbound_bytes) - self.alpha
            if waited and pred is not None:
                self.ce_errors.append(pred - left)
            if waited and sent is not None and ffn is not None:
                self._ce_delay.append(left - ffn - sent)
        else:
            left = pred
        # Without GPU samples: when the partial sums before these in the step
        # left at a time seen too and this dispatch was in by then, the FFN
        # rank went on to it at once, so the time between the two leaving is
        # its FFN time.
        before = self._ce_left
        if (
            waited
            and before is not None
            and sent_in is not None
            and sent_in <= before < left
        ):
            self._ce_ffn_seen.append(left - before)
        self._ce_left = left if waited else None
        self._ce_pred.clear()
        if ffn is None or len(self._ce_delay) < 4:
            return
        delay = max(_quantile(self._ce_delay, 0.1), 0.0)
        # Partial sums leave no closer than their transfer: the ones before
        # them pass the same port first.
        transfer = self._ce_transfer(inbound_bytes)
        for out in self._ce_disp:
            left = max(max(out + delay, left) + ffn, left + transfer)
            self._ce_pred.append(left)

    def _ce_transfer(self, nbytes: float) -> float:
        """COMBINE_EST: the seconds ``nbytes`` of partial sums take on their
        way to this rank, at the slower of its port (``B``) and its share of
        the FFN rank's port (``FFN_GBPS`` over the Attention ranks per FFN
        rank, when given; the dispatches' share the other way)."""
        rate = self.rate
        if self.cfg.ffn_rate:
            attention_ranks, ffn_ranks = self._ranks
            share = max(1.0, attention_ranks / max(ffn_ranks, 1))
            rate = min(rate, self.cfg.ffn_rate / share)
        return nbytes / rate

    def _ce_limit(self, now: float, waiting: bool = False) -> float | None:
        """COMBINE_EST: the seconds from ``now`` before partial sums not in
        yet are predicted to leave (0 while some are predicted on the link;
        None: nothing predicted). Those predicted in already are past, but
        not, while ``waiting``, the ones waited for."""
        transfer = self._ce_transfer(self._inbound)
        for i, left in enumerate(self._ce_pred):
            if left + transfer <= now and not (waiting and i == 0):
                continue
            return max(left - now - self.cfg.margin_s, 0.0)
        return None

    def _posts_next(self) -> bool:
        """FILL: whether the next receive opens a window (with POST_EVERY,
        every that many receives of a step and its last)."""
        every = self.cfg.post_every
        if every <= 1 or not self._gaps_per_step:
            return True
        nxt = self._gap_i + 1
        return nxt >= self._gaps_per_step or (nxt - 1) % every == 0

    def _fill_post(self, now: float, tail_s: float = 0.0, halves: bool = False) -> int:
        """FILL: post what still fits before the window ends (``tail_s``: its
        last that many seconds as a piece of their own; ``halves``: in two
        halves)."""
        b = self.rate
        done = pieces = 0
        while self._gap_left >= _FILL_MIN_BYTES:
            start = max(now + self.alpha, self._q_end)
            nbytes = min(self._gap_left, (self._fill_until - start) * b)
            if self._quota is not None:
                nbytes = min(nbytes, self._quota)
            if nbytes < _FILL_MIN_BYTES:
                break
            split = False
            if not pieces:
                tail_bytes = tail_s * b
                if tail_bytes >= _FILL_TAIL_MIN and nbytes >= 2 * tail_bytes:
                    nbytes -= tail_bytes
                    split = True
                elif halves and nbytes >= _FILL_HALVES:
                    nbytes /= 2
                    split = True
            self._piece_room = min(nbytes, self._gap_room_left)
            posted = self._post(nbytes)
            if posted <= 0:
                self._gap_left = 0.0
                break
            if self._quota is not None:
                self._quota -= posted
            self._gap_left -= posted
            self._gap_room_left = max(self._gap_room_left - posted, 0.0)
            done += posted
            pieces += 1
            if not split:
                break
        return done

    def _post_ahead(self) -> None:
        """FILL: the next window's first piece, ahead of the receive, so that
        its bytes follow the partial sums with no gap for alpha."""
        nbytes = max(self.alpha * self.rate, _FILL_MIN_BYTES)
        self._piece_room = nbytes
        q_end = self._q_end
        self._pre_bytes = self._post(nbytes)
        if self._pre_bytes:
            self._pre_q = q_end
        if self._pre_bytes and self._flying:
            self._pre_handle = self._flying[-1]

    def _thread_main(self) -> None:
        while not self._thread_stop:
            time.sleep(_THREAD_TICK_S)
            self.thread_tick()

    @_locked
    def thread_tick(self) -> None:
        """THREAD: a look of the pacer's own thread; while the engine waits,
        its polls look instead."""
        if self._step_t0 is None or self._waiting:
            return
        if not self._flying and self._gap_left <= 0 and not self._reads:
            return
        self.step_looks += 1
        self._fill_poll(self._clock(), small=False)

    @_locked
    def hold_step(self) -> bool:
        """END_WAIT: whether the step that is ending waits on for its KV (the
        module docstring); posts what is left of its ``K`` meanwhile."""
        if not (self._fill and self.cfg.end_wait) or self._step_t0 is None:
            return False
        d = self.decision2
        if d.rule not in (2, 3, 4) or d.k <= 0:
            return False
        now = self._clock()
        end = self._step_t0 + min(d.t_plan, self.cfg.tpot_s)
        if now >= end:
            return False
        self._scan(now)
        flying = sum(self._fly[h][1] for h in self._flying if h in self._fly)
        if self._step_posted - flying >= d.k:
            return False
        left = d.k - self._step_posted
        if left >= _FILL_MIN_BYTES and self._reads:
            self._fill_until = end
            self._gap_left = float(left)
            self._gap_room_left = 0.0
            self._quota = None
            self._fill_post(now)
        return bool(self._flying)

    def wait_step(self, sleep: Callable[[float], None] = time.sleep) -> None:
        """END_WAIT: hold the step's end while ``hold_step`` says so."""
        t0 = self._clock()
        while self.hold_step():
            sleep(_HOLD_POLL_S)
        self.step_held += self._clock() - t0

    # -- posting -----------------------------------------------------------

    def _boundary_piece(
        self, window: float | None, receives_left: int, share: bool = True
    ) -> None:
        """A piece for the quiet window around a step boundary, with
        ``receives_left`` receives of the step still ahead of it (``share``:
        it takes its share of what the step takes past the room)."""
        room = 0.0
        if window is not None:
            room = window - 2 * self.cfg.margin_s - self._inbound / self.rate
        elif not self.cfg.by_deadline:
            return
        nbytes = room * self.rate
        if self.cfg.by_deadline:
            nbytes = self._slo_amount(nbytes, receives_left, share)
        if self._post(nbytes):
            self._boundary_quiet = False

    def _slo_amount(
        self, room_bytes: float, receives_left: int, share: bool = True
    ) -> float:
        """slo: what a piece takes: the idle room, or more when the deadlines
        need it (an even share of what the step still owes over the receives
        left), the excess within the TPOT slack unless the TTFT wins.
        two_slo (acting): the room and an even share of what the step takes
        past it (``_decide_two``); ``share`` False: the room only."""
        room_bytes = max(room_bytes, 0.0)
        receives_left = max(receives_left, 1)
        if self._even and share and self._extra_at_begin > 0:
            # SKIP=even: an even share of the K left, whatever the room.
            self._piece_room = room_bytes
            amount = self._k_left / receives_left
            if self._quota is not None:
                self._quota = max(self._quota, amount)
            return amount
        if self._acting and not share:
            extra = 0.0
        elif self._acting:
            extra = self._extra_plan_left / receives_left
        else:
            owed = max(self._need - self._step_posted, 0.0) / receives_left
            extra = owed - room_bytes
        self._piece_room = room_bytes
        if extra <= 0:
            return room_bytes
        if extra > self._extra_left:
            # Until the step time is measured there is no slack to compare.
            if not self._conflict_counted and len(self._steps) >= _STEP_SAMPLES_MIN:
                self._conflict_counted = True
                self.conflicts += 1
            if self.cfg.on_conflict == "tpot":
                extra = self._extra_left
        if not self._acting:
            self._extra_left = max(self._extra_left - extra, 0.0)
            self._extra_plan_left = max(self._extra_plan_left - extra, 0.0)
        amount = room_bytes + extra
        if self._quota is not None:
            self._quota = max(self._quota, amount)
        return amount

    def _take(self, nbytes: float) -> None:
        """Post up to ``nbytes``, within what this gap may still take."""
        if self._quota is None:
            self._post(nbytes)
        else:
            self._quota -= self._post(min(nbytes, self._quota))

    def _busy(self, late: bool = True) -> bool:
        """Whether a piece is still in flight (``late``: it should be in)."""
        if not self._flying:
            return False
        self._flying = [h for h in self._flying if self._in_flight(h)]
        if not self._flying:
            self._late_counted = False
            return False
        if late and not self._late_counted and not self._flying_small:
            self._late_counted = True
            self.late += 1
        return True

    def _post(self, budget: float, capped: bool = True) -> int:
        """Post up to ``budget`` bytes of the first read; returns the bytes.
        two_slo (acting): what the read leaves of ``budget`` goes to the reads
        after it, and (``capped``) no more than the step's ``K`` left."""
        if not (self.cfg.postlog and self._pl_in_gap):
            return self._post_body(budget, capped)
        w0 = time.monotonic_ns()
        try:
            return self._post_body(budget, capped)
        finally:
            self.post_times[19] += time.monotonic_ns() - w0

    def postlog_in_gap(self) -> list[int] | None:
        """POSTLOG: ``post_times`` while a receive is handled, else None."""
        return self.post_times if self.cfg.postlog and self._pl_in_gap else None

    def _post_body(self, budget: float, capped: bool) -> int:
        room, self._piece_room = self._piece_room, None
        # DONE_SKIP: whether the step's K left is what caps this post.
        by_k = False
        if not capped:
            # A post past K (flush) moves the queue on.
            self._k_stuck = False
        elif self._acting:
            by_k = self.cfg.done_skip and self._k_left <= budget
            budget = min(budget, self._k_left)
        if not self._reads or budget <= 0:
            if by_k and self._reads:
                self._k_stuck = True
            return 0
        posted = 0
        while self._reads and budget > posted:
            read = self._reads[0]
            if self.cfg.postlog:
                w0, c0 = time.monotonic_ns(), time.thread_time_ns()
                handle, nbytes = read.post(int(min(budget - posted, 2**62)))
                self.post_times[10] += time.monotonic_ns() - w0
                self.post_times[11] += time.thread_time_ns() - c0
            else:
                handle, nbytes = read.post(int(min(budget - posted, 2**62)))
            if nbytes <= 0:
                if by_k and read.remaining_bytes > 0:
                    # Not even a piece of the read fits in the K left.
                    self._k_stuck = True
                break
            self._waiting_sum -= nbytes
            if handle is not None:
                if self._fill:
                    now = self._clock()
                    self._fly[handle] = [now, nbytes, now, not self._flying]
                    start = max(self._q_end, now + self.alpha)
                    self._q_end = start + nbytes / self.rate
                    if self.cfg.check_due:
                        own = nbytes / self.rate
                        self._fly_due[handle] = self._q_end - max(
                            _ON_TIME_S, _DUE_SHARE * own
                        )
                    if self._cost:
                        self._arrivals.append((start, self._q_end, nbytes))
                        self._stage_posts += 1
                        self._stage_bytes += nbytes
                        self._step_posts += 1
                        self._post_sizes.append(nbytes)
                self._flying.append(handle)
            self.pieces += 1
            self.posted_bytes += nbytes
            self._step_posted += nbytes
            posted += nbytes
            # A failed post drops its request (``drop``) under our feet.
            if not (
                read.remaining_bytes <= 0 and self._reads and self._reads[0] is read
            ):
                break
            self._reads.popleft()
            if not self.pending(read.request_id):
                self._age.pop(read.request_id, None)
                self._totals.pop(read.request_id, None)
                due = self._deadline.pop(read.request_id, None)
                raw = self._deadline_raw.pop(read.request_id, None)
                if self._acting and raw is not None:
                    due = raw - self._two_step
                if due is not None and self._clock() > due:
                    self.missed += 1
            if not self._acting:
                break
        if not posted:
            return 0
        if self._acting:
            self._k_left -= posted
        if room is not None:
            extra = max(posted - int(room), 0)
            self._step_extra_posted += extra
            self._step_room += room
            if self._acting:
                self._extra_left = max(self._extra_left - extra, 0.0)
                self._extra_plan_left = max(self._extra_plan_left - extra, 0.0)
        self._late_counted = False
        self._flying_small = False
        return posted


def _quantile(samples: deque[float], q: float) -> float:
    """The ``q`` quantile of ``samples`` (the lower one; not empty)."""
    ordered = sorted(samples)
    return ordered[int(q * (len(ordered) - 1))]


def _low(samples: deque[float]) -> float | None:
    """About the 10th percentile; None until there is something to go on."""
    if len(samples) < 4:
        return None
    ordered = sorted(samples)
    return ordered[len(ordered) // 10]


def active_experts(node_experts: int, experts: int, top_k: int, tokens: float) -> float:
    """two_slo: the experts of an FFN rank with ``node_experts`` of the
    ``experts`` that ``tokens`` tokens choosing ``top_k`` each are expected to
    use (the router choosing evenly; 0 when not known)."""
    if not experts:
        return 0.0
    return node_experts * (1.0 - (1.0 - top_k / experts) ** tokens)


_active: PullPacer | None = None
# two_slo: what the format rule two_slo gives at a step's start (None: no
# such rule; one position).
_format_view: Callable[[], FormatView | None] | None = None


# Whether the active pacer counts the dispatches (two_slo): the communication
# code reports them only then.
dispatch_counted = False


def set_active(pacer: PullPacer | None) -> None:
    global _active, dispatch_counted
    _active = pacer
    dispatch_counted = pacer is not None and pacer._two
    if pacer is not None and pacer.cfg.gap_after == "yield":
        from vllm.v1.worker import ubatching

        ubatching.set_after_yield_hook(_on_turn_yielded)
    elif pacer is None:
        from vllm.v1.worker import ubatching

        ubatching.set_after_yield_hook(None)


def _on_turn_yielded() -> None:
    """GAP_AFTER=yield: a micro-batch thread has just handed the CPU to the
    next one; the receive it noted is handled now, outside its turn (the
    pacer touches neither the forward context nor CUDA)."""
    on_kernels_launched("yield")


def set_format_view(view: Callable[[], FormatView | None] | None) -> None:
    """two_slo: the format rule two_slo's view, read at every step's start."""
    global _format_view
    _format_view = view


# Software limit of this rank's inbound link (a link_pacer token bucket),
# shared by the KV READs and the partial sums it receives; None: off
# (VLLM_NIXL_KV_PULL_PACE_RECV_MBIT, a single host's loopback only).
_recv_link: Any = None


def set_recv_link(link: Any) -> None:
    global _recv_link
    _recv_link = link


def recv_link() -> Any:
    """The inbound link limit (``arrival_ns(nbytes, start_ns)``), or None."""
    return _recv_link


def on_inbound_gap(nbytes: int) -> None:
    """It has just received the ``nbytes`` it waited for and goes on to compute."""
    if _active is not None:
        if _active.cfg.gap_after:
            _active.defer_gap(nbytes)
        else:
            _active.on_gap(nbytes)


def on_kernels_launched(point: str) -> None:
    """The Attention rank has launched the GPU work of ``point`` ("combine":
    the partial sums' gather and sum; "attention": the next attention) after
    a receive, or ("yield") the receive's micro-batch thread has handed the
    CPU to the next one. GAP_AFTER at that point: the receive is handled
    now."""
    if _active is not None and _active.cfg.gap_after == point:
        if point == "yield" and threading.get_ident() not in _active._pending_gap:
            return
        _active.flush_gap()


def on_outbound_dispatch(
    nbytes: int,
    rows: int,
    attention_ranks: int,
    ffn_ranks: int,
    node_experts: int = 0,
    experts: int = 0,
    top_k: int = 0,
) -> None:
    """A dispatch of ``nbytes`` in ``rows`` rows went out to the FFN ranks,
    each with ``node_experts`` of the model's ``experts``, a token choosing
    ``top_k`` (called only while ``dispatch_counted``)."""
    if _active is not None:
        _active.on_dispatch(
            nbytes, rows, attention_ranks, ffn_ranks, node_experts, experts, top_k
        )


def on_ffn_sample(gpu_ns: int, active: int, rows: int) -> None:
    """two_slo: an FFN rank's time for a micro-batch, its active experts and
    the rows it received (from the partial sums' notification)."""
    if _active is not None:
        _active.on_ffn_sample(gpu_ns, active, rows)


def two_slo_decision() -> TwoSloDecision | None:
    """two_slo: the decision of the current step, for the format rule (None
    with another policy or ``ACT=0``)."""
    if _active is not None and _active._acting:
        return _active.decision2
    return None


# VLLM_NIXL_KV_WAITMARK (a measurement, see base_worker): at the step's first
# wait, called with the wall-clock ns of on_inbound_wait's start, after
# flush_gap and after on_wait (None: off).
_wait_mark: Callable[[int, int, int], None] | None = None


def set_wait_mark(mark: Callable[[int, int, int], None] | None) -> None:
    global _wait_mark
    _wait_mark = mark


def on_inbound_wait() -> None:
    """Its computation is over; it starts waiting for the next receive."""
    if _active is not None:
        first = (
            _wait_mark is not None
            and _active._gap_i == 0
            and _active._mark_wait is None
        )
        w0 = w1 = time.time_ns() if first else 0
        if _active._yield:
            # on_wait handles the receives noted before it first.
            _active.on_wait()
        else:
            _active.flush_gap()
            if first:
                w1 = time.time_ns()
            _active.on_wait()
        if first and _wait_mark is not None:
            _wait_mark(w0, w1, time.time_ns())


# VLLM_NIXL_KV_RELEASE_IN_WAIT: the worker's call, once a poll, to release a
# READ the pacer has seen complete (None: off).
_poll_hook: Callable[[], None] | None = None


def set_poll_hook(hook: Callable[[], None] | None) -> None:
    global _poll_hook
    _poll_hook = hook


def on_inbound_poll() -> None:
    """It is still waiting for the receive."""
    if _active is not None:
        _active.on_poll()
    if _poll_hook is not None:
        _poll_hook()
