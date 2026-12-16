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

[theseus plan22] ``knobs``: the pieces of ``slo``, with what a step takes
decided at its start from four byte amounts of the previous step, all measured
on this rank (see ``_decide``):

* ``K_gap``: the room of every receive of the step (taken even without KV
  waiting), what the step can take without getting longer.
* ``K_need``: what the TTFT deadlines need, as in ``slo``, without the
  requests that cannot make their deadline any more (they take room only).
* ``K_slack``: (``TPOT_MS`` - step time) at the arrival rate, the step time
  being the largest of the last ``STEP_WINDOW`` steps less what this rank took
  beyond the room in each.
* ``D_cut``: by how much the partial sums of the step would shrink in the
  least accurate format (the communication code reports both sizes).

The bytes the partial sums have to shrink by (``decision().cut``, read by the
format rule) are what the deadlines lack past the TPOT slack plus the last
step's overrun of ``TPOT_MS`` at the arrival rate (a TPOT burst). The first
case that holds: (1) no cut and ``K_need <= K_gap``, (2) no cut, (3) a cut of
at most ``D_cut``, (4) beyond. Beyond the room a step takes, in even shares
over its receives: (1) nothing, (2) ``K_need - K_gap``, (3) and (4)
``K_slack``, the format rule making the rest of the room. Requests that
cannot make their deadline go after the others. For comparison:
``PREPULL=1`` takes ``K_slack * (1 - r)`` in (1) and at least that in (2)
(``r``: the smallest TTFT slack of the requests that can still make their
deadline, over ``TTFT_MS``, within 0..1); ``SLACK=0`` leaves the TPOT slack
to the format (no case 2); ``ON_CONFLICT=ttft`` takes what the deadlines
need beyond the least accurate format in (4). With
``VLLM_NIXL_KV_PULL_PACE_ACT=0`` the values are only computed and logged:
the pieces are those of ``slo`` and the format rule does not see them. With
``VLLM_NIXL_KV_PULL_PACE_REPORT`` every decision of a rank that has received
partial sums also goes to the request router as one UDP datagram
(``<REPORT_ID> <pid> <step> <case> <bytes of KV waiting>``), which keeps new
requests from a node while its last case is 4.

With ``VLLM_NIXL_KV_PULL_PACE_D_NOW=1`` the partial sums of the step are
sized from its tokens (``on_step_begin(tokens)``, the scheduler's count): the
previous step's bytes per token, in the format it used and in the least
accurate one, times this step's tokens give ``D`` and ``D_cut``, and the step
time for ``K_slack`` is the largest of the recent step times each moved by
(``D`` - its own partial sums) at the arrival rate. ``K_gap``, the step time
for ``K_need`` and the last step's overrun stay the measured ones: the idle
time of the link does not change with the partial sums. ``TPOT_MS`` at the
arrival rate less ``D`` is logged next to them (not used).

With ``VLLM_NIXL_KV_PULL_PACE_MODEL`` the step time is also computed from
the step's own inputs: the layer time is the largest of five terms, the
Attention computation of the step's micro-batches, their FFN computation,
their dispatches and their partial sums on the link, and one micro-batch's
round of the four. A micro-batch's Attention takes ``T_ATTN_US`` (fixed, per
token, per token of context) and its FFN computation ``T_FFN_US`` (fixed, per
token an FFN rank gets: the tokens of every Attention rank times the FFN
ranks a token visits, over the FFN ranks), both GPU and CPU time. The micro-
batches and their tokens are the step's (the forward context), the context
the scheduler's (split evenly), the bytes those of the previous step per token
times this step's tokens (the communication code reports the dispatches, the
rows and the ranks), at the arrival rate. The computed step time, times the
mean of (measured step time / computed) over the last ``STEP_WINDOW`` steps
(the step time less what this rank took beyond the room, against the
computation with that step's measured bytes), is the step time; ``K_gap`` is
that at the arrival rate less ``D``, times the mean of (measured ``K_gap`` /
measured step time at the arrival rate less its partial sums). With ``on``
(needs ``D_NOW=1``) these are what the decision uses: ``K_need``'s steps,
``K_slack``, ``K_gap`` and the overrun (before four ratios: the step at
``TPOT_MS``, no ``K_slack``, the measured ``K_gap``). The overrun's share of
the cut follows the term that sets the layer time: the partial sums on the
link take the overrun at the arrival rate, the round of a micro-batch that
times the micro-batches (both leave ``K_avail`` short of the overrun too); a
computation or the dispatches none, lowering the format does not shorten the
step there, and new requests are kept away as in case 4 (the report says case
4). With ``log`` they are only computed and logged next to the measured ones.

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
  their partial sums on an FFN rank's port, times the mean of (measured step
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
  ``floor(time left / max(T_rest, D / B)) - 1``, at least 1.
* Rule 1, ``D + K_need <= T_rest x B``: the room of the step, up to
  ``T_rest x B - D``. Rule 2, ``<= T_P x B``: ``K_need``. Rule 3, ``D_min +
  K_need <= T_P x B``, and rule 4, beyond: ``T_P x B - D``. What a step takes
  past ``T_rest x B - D`` goes in even shares to its receives, and it takes
  no more than ``K`` in all. Rule 0: the step is not decided by these
  (nothing measured yet, or ``T_rest > T_P``): the room only.
* The position it wants: the most accurate one with ``D(p) + K_need <= T_P x
  B`` (else the least accurate allowed), whatever the rule; the format rule
  sends it with the dispatches and every rank uses what the FFN ranks return
  from its next step on.

``STRETCH=0`` puts ``T_rest`` in the place of ``T_P``; ``LATE=back`` takes the
requests that cannot make their deadline any more out of ``K_need`` and puts
them last; ``B_FIXED=1`` keeps ``B`` at ``GBPS``. With ``ACT=0`` the values
are only computed and logged: the pieces are those of ``slo`` and the format
rule keeps its position.

A step whose end is more than ``TPOT_MS`` before the next step's start was
followed by an idle engine: its time is its own length plus the low value of
the recent times between steps.

Policies for comparison: ``fixed:<bytes>`` posts that many bytes at every
receive; ``ratio:<fraction>[:<every>]`` posts that fraction of the request's
KV at every ``<every>``-th receive (a fixed share per layer). Neither looks at
the computation time or posts while waiting.
"""

import dataclasses
import os
import socket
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

    * ``VLLM_NIXL_KV_PULL_PACE``: unset (off), ``gap``, ``slo``, ``knobs``,
      ``two_slo``, ``fixed:<bytes>`` or ``ratio:<fraction>[:<every>]``.
    * ``VLLM_NIXL_KV_PULL_PACE_TTFT_MS``, ``VLLM_NIXL_KV_PULL_PACE_TPOT_MS``
      (``slo``, ``knobs``, ``two_slo``, required): the SLOs.
    * ``two_slo``: ``..._T_ATTN_US`` (``a_0,a_tok,a_ctx``) and ``..._T_FFN_US``
      (``f_0,f_exp,f_tok``), the coefficients to start from, microseconds;
      without them ``..._MEM_GBS``, the GPU memory rate the bytes read are
      divided by. ``..._FIT`` (1), ``..._FIT_WINDOW`` (256),
      ``..._RATIO_WINDOW`` (8), ``..._STRETCH`` (1), ``..._LATE`` (unset or
      ``back``), ``..._B_FIXED`` (0): see the module docstring.
    * ``VLLM_NIXL_KV_PULL_PACE_STEP_WINDOW`` (8, ``knobs``): steps whose
      largest time is the step time.
    * ``VLLM_NIXL_KV_PULL_PACE_ACT`` (1, ``knobs``): 0 computes and logs the
      decisions but posts as ``slo`` and leaves the format as it is.
    * ``VLLM_NIXL_KV_PULL_PACE_ON_CONFLICT`` (``ttft``; ``knobs`` acting:
      ``tpot``): which SLO wins when a deadline needs more than the TPOT
      slack carries (``ttft`` or ``tpot``); ``knobs`` asks it in case 4 only.
    * ``VLLM_NIXL_KV_PULL_PACE_PREPULL`` (0, ``knobs``): 1 takes
      ``K_slack * (1 - r)`` ahead of the deadlines in cases 1 and 2.
    * ``VLLM_NIXL_KV_PULL_PACE_SLACK`` (1, ``knobs``): 0 spends no TPOT slack
      on KV (the logged ``K_slack`` and the format rule keep the measured one).
    * ``VLLM_NIXL_KV_PULL_PACE_D_NOW`` (0, ``knobs``): 1 sizes the step's
      partial sums from its tokens (``D``, ``D_cut`` and the step time of
      ``K_slack``) instead of the previous step's.
    * ``VLLM_NIXL_KV_PULL_PACE_MODEL`` (unset, ``knobs``): ``log`` computes
      the step time from the step's inputs and logs it, ``on`` (with
      ``D_NOW=1``) decides with it; ``VLLM_NIXL_KV_PULL_PACE_T_ATTN_US``
      (``<fixed>,<per token>,<per context token>``) and
      ``VLLM_NIXL_KV_PULL_PACE_T_FFN_US`` (``<fixed>,<per token>``): a
      micro-batch's computation, microseconds.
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
    * ``VLLM_NIXL_KV_PULL_PACE_REPORT`` (``knobs``, ``two_slo``):
      ``<host>:<port>`` of the request router's UDP port that gets every
      decision (``two_slo``: its rule in the place of the case, with
      ``ACT=1``), and
      ``VLLM_NIXL_KV_PULL_PACE_REPORT_ID``: the name it knows this node by.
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
        on_conflict: str = "",
        step_window: int = 8,
        act: bool = True,
        report: str = "",
        report_id: str = "",
        prepull: bool = False,
        use_slack: bool = True,
        d_now: bool = False,
        model: str = "",
        t_attn: tuple[float, ...] = (0.0, 0.0, 0.0),
        t_ffn: tuple[float, ...] = (0.0, 0.0),
        mem_gbs: float = 0.0,
        fit: bool = True,
        fit_window: int = 256,
        ratio_window: int = 8,
        stretch: bool = True,
        late: str = "",
        b_fixed: bool = False,
    ) -> None:
        if policy not in ("gap", "slo", "knobs", "two_slo", "fixed", "ratio"):
            raise ValueError(f"unknown pull pace policy {policy!r}")
        if policy in ("slo", "knobs", "two_slo") and (ttft_s <= 0 or tpot_s <= 0):
            raise ValueError(
                f"VLLM_NIXL_KV_PULL_PACE={policy} needs "
                "VLLM_NIXL_KV_PULL_PACE_TTFT_MS and VLLM_NIXL_KV_PULL_PACE_TPOT_MS > 0"
            )
        if step_window < 1:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_STEP_WINDOW must be >= 1")
        if not on_conflict:
            # knobs: the TPOT SLO is a line (the deadlines past the least
            # accurate format hold new requests instead); ACT=0 posts as slo.
            on_conflict = "tpot" if policy == "knobs" and act else "ttft"
        if on_conflict not in ("ttft", "tpot"):
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_ON_CONFLICT must be ttft or tpot")
        if policy == "fixed" and fixed_bytes <= 0:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE=fixed:<bytes> needs bytes > 0")
        if policy == "ratio" and not 0 < ratio <= 1:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE=ratio:<fraction> needs 0 < f <= 1")
        if link_gbps <= 0:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_GBPS must be positive")
        if model not in ("", "log", "on"):
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_MODEL must be log or on")
        if model and policy != "knobs":
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_MODEL needs the knobs policy")
        if model == "on" and not d_now:
            raise ValueError("VLLM_NIXL_KV_PULL_PACE_MODEL=on needs D_NOW=1")
        if model and (len(t_attn) != 3 or len(t_ffn) != 2 or not any(t_attn)):
            raise ValueError(
                "VLLM_NIXL_KV_PULL_PACE_MODEL needs VLLM_NIXL_KV_PULL_PACE_T_ATTN_US="
                "<fixed>,<per token>,<per context token> and "
                "VLLM_NIXL_KV_PULL_PACE_T_FFN_US=<fixed>,<per token>"
            )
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
        self.report: tuple[str, int] | None = None
        if report:
            host, _, port = report.rpartition(":")
            if (
                policy not in ("knobs", "two_slo")
                or not host
                or not port.isdigit()
                or not report_id
            ):
                raise ValueError(
                    "VLLM_NIXL_KV_PULL_PACE_REPORT=<host>:<port> needs the knobs "
                    "or two_slo policy and VLLM_NIXL_KV_PULL_PACE_REPORT_ID"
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
        self.step_window = step_window
        self.act = act
        self.prepull = prepull
        self.use_slack = use_slack
        self.d_now = d_now
        self.model = model
        self.t_attn = tuple(v * 1e-6 for v in t_attn)
        self.t_ffn = tuple(v * 1e-6 for v in t_ffn)
        self.mem_rate = mem_gbs * 1e9
        self.fit = fit
        self.fit_window = fit_window
        self.ratio_window = ratio_window
        self.stretch = stretch
        self.late_back = late == "back"
        self.b_fixed = b_fixed

    @property
    def paced_in_gaps(self) -> bool:
        """Whether pieces follow the receives and the waits (``gap``, ``slo``,
        ``knobs``, ``two_slo``)."""
        return self.policy in ("gap", "slo", "knobs", "two_slo")

    @property
    def by_deadline(self) -> bool:
        """Whether the TTFT deadlines set the amount (``slo``, ``knobs``,
        ``two_slo``)."""
        return self.policy in ("slo", "knobs", "two_slo")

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
            on_conflict=os.environ.get(prefix + "ON_CONFLICT", ""),
            step_window=int(_env_float(prefix + "STEP_WINDOW", 8)),
            act=os.environ.get(prefix + "ACT", "1") != "0",
            report=os.environ.get(prefix + "REPORT", ""),
            report_id=os.environ.get(prefix + "REPORT_ID", ""),
            prepull=os.environ.get(prefix + "PREPULL", "0") != "0",
            use_slack=os.environ.get(prefix + "SLACK", "1") != "0",
            d_now=os.environ.get(prefix + "D_NOW", "0") != "0",
            model=os.environ.get(prefix + "MODEL", ""),
            t_attn=_env_floats(prefix + "T_ATTN_US"),
            t_ffn=_env_floats(prefix + "T_FFN_US"),
            mem_gbs=_env_float(prefix + "MEM_GBS", 0),
            fit=os.environ.get(prefix + "FIT", "1") != "0",
            fit_window=int(_env_float(prefix + "FIT_WINDOW", 256)),
            ratio_window=int(_env_float(prefix + "RATIO_WINDOW", 8)),
            stretch=os.environ.get(prefix + "STRETCH", "1") != "0",
            late=os.environ.get(prefix + "LATE", ""),
            b_fixed=os.environ.get(prefix + "B_FIXED", "0") != "0",
        )


# A finished piece of at least this size is a sample of the arrival rate.
_RATE_MIN_BYTES = 256 * 1024
# slo: step times needed before the measured one replaces the TPOT SLO.
_STEP_SAMPLES_MIN = 4
# Seconds between two looks at the piece in flight while waiting.
_POLL_EVERY_S = 50e-6


@dataclasses.dataclass
class KnobDecision:
    """``knobs``: what a step decided at its start. Bytes unless noted; the
    measured amounts are those of the previous step with receives."""

    steps: int = 0
    step_time: float = 0.0  # s, in use
    last_step: float = 0.0  # s, measured (an idle engine after it left out)
    idle: float = 0.0  # s, idle engine left out of last_step
    last_extra: int = 0  # taken beyond the room in the previous step
    need: int = 0  # K_need
    gap: int = 0  # K_gap
    slack: int = 0  # K_slack
    combine: int = 0  # D
    cut_max: int = 0  # D_cut
    case: int = 0  # 1..4, 0 before the first decision
    ttft_ratio: float = 1.0  # r
    extra: int = 0  # taken beyond the room, planned
    cut: int = 0  # by how much the partial sums should shrink
    waiting: int = 0  # requests waiting
    # Written by the format rule (kv_slo) at the step's first dispatch: the
    # position in use and the one it wants (-1: no such rule).
    position: int = -1
    want: int = -1
    # D_NOW: the step's tokens (-1: not known), those of the previous step
    # with receives, its partial sums as measured, whether D came from the
    # tokens, and the step time K_slack used (s).
    tokens: int = -1
    prev_tokens: int = -1
    measured_combine: int = 0
    from_tokens: bool = False
    slack_step: float = 0.0
    # TPOT_MS at the arrival rate less D (logged only).
    bound: int = 0
    # MODEL: the step's micro-batches, MoE layers, tokens (padded) and context
    # (-1: not known), rows a token sends, the term that sets the layer time
    # (1..5, 0: not computed), the five terms of a layer (s), the computed
    # step time (s), the two ratios and how many step ratios are in, the
    # dispatch bytes; the step time, K_gap and K_slack from them; the overrun's
    # share of the cut, the deadlines' (past K_avail), whether new requests
    # wait for an overrun the format cannot take off; the measured candidates
    # (step time, K_gap, K_slack, cut). At the step's end: the step computed
    # with its measured bytes (s), its median own computation (s), its
    # dispatch bytes and rows.
    m: int = 0
    layers: int = 0
    mb_tokens: int = 0
    context: int = -1
    rows_per_token: float = 0.0
    regime: int = 0
    terms: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    calc: float = 0.0
    ratio: float = 0.0
    gap_ratio: float = 0.0
    ratios: int = 0
    dispatch: int = 0
    model_step: float = 0.0
    model_gap: int = 0
    model_slack: int = 0
    over_cut: int = 0
    kv_cut: int = 0
    hold: bool = False
    old_step: float = 0.0
    old_gap: int = 0
    old_slack: int = 0
    old_cut: int = 0
    end_calc: float = 0.0
    end_own: float = 0.0
    end_dispatch: int = 0
    end_rows: int = 0


# two_slo: a coefficient fit needs this many new samples; an input varies, or
# has changed, when it is off its mean by more than this share; two inputs
# move together when their correlation is above this.
_FIT_SAMPLES_MIN = 8
_FIT_SPREAD = 0.01
_FIT_TOGETHER = 0.999


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= _FIT_SPREAD * max(abs(a), abs(b))


class _Fit:
    """two_slo: the coefficients of ``y = c_0 + c_1 x_1 + c_2 x_2``. While the
    batch does not change (the inputs of the samples since the last fit
    average within ``_FIT_SPREAD`` of those of the fit before), the slopes
    stay and ``c_0`` is fitted to the new samples. Otherwise least squares
    over the last ``window`` samples, where a slope whose input does not vary
    in them, or that moves with the other input (``x_2`` then), keeps its
    value. Slopes are at least 0."""

    def __init__(self, window: int) -> None:
        self._samples: deque[tuple[float, float, float]] = deque()
        self._window = window
        # n and the sums of x_1, x_2, y, x_1 x_1, x_2 x_2, x_1 x_2, x_1 y, x_2 y.
        self._sums = [0.0] * 9
        self._adds = 0
        # n and the sums of x_1, x_2, y of the samples since the last fit; the
        # means of x_1, x_2 of those of the last fit.
        self._new = [0.0] * 4
        self._prev: tuple[float, float] | None = None
        self.fresh = False

    def add(self, x_1: float, x_2: float, y: float) -> None:
        self._samples.append((x_1, x_2, y))
        self._update(x_1, x_2, y, 1.0)
        if len(self._samples) > self._window:
            self._update(*self._samples.popleft(), -1.0)
        self._adds += 1
        if self._adds % self._window == 0:
            # Sums kept by adding and taking away drift: start them again.
            self._sums = [0.0] * 9
            for sample in self._samples:
                self._update(*sample, 1.0)
        new = self._new
        new[0] += 1.0
        new[1] += x_1
        new[2] += x_2
        new[3] += y
        self.fresh = True

    def _update(self, x_1: float, x_2: float, y: float, sign: float) -> None:
        sums = self._sums
        for i, value in enumerate(
            (1.0, x_1, x_2, y, x_1 * x_1, x_2 * x_2, x_1 * x_2, x_1 * y, x_2 * y)
        ):
            sums[i] += sign * value

    def solve(self, coef: tuple[float, float, float]) -> tuple[float, float, float]:
        """The coefficients from the samples, ``coef`` the ones in use."""
        self.fresh = False
        n_new, s_1, s_2, s_y = self._new
        if n_new < _FIT_SAMPLES_MIN:
            return coef
        self._new = [0.0] * 4
        m_1, m_2 = s_1 / n_new, s_2 / n_new
        prev, self._prev = self._prev, (m_1, m_2)
        _, k_1, k_2 = coef
        if prev is not None and _close(m_1, prev[0]) and _close(m_2, prev[1]):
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
        self._clock = clock
        self._wall = wall_clock
        self._reads: deque[PendingRead] = deque()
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
        # knobs: the deadlines themselves (clock seconds, no step taken off),
        # the step times less what this rank took beyond the room, and what
        # the current step has received (partial-sum bytes, as sent and in the
        # least accurate format) and taken beyond the room. Decided at the
        # start of a step from the previous step with receives.
        self._knobs = config.policy == "knobs"
        # two_slo: decided at the start of a step from its own inputs; the
        # measurements of knobs (step times, partial sums, dispatches) serve it.
        self._two = config.policy == "two_slo"
        self._acting = (self._knobs or self._two) and config.act
        self._two_acting = self._two and config.act
        self._measures = self._knobs or self._two
        self._deadline_raw: dict[str, float] = {}
        self._steps_adj: deque[float] = deque(maxlen=config.step_window)
        # The partial sums of each step in ``_steps_adj``, and the tokens of
        # the current step and of the previous step with receives.
        self._steps_combine: deque[float] = deque(maxlen=config.step_window)
        self._step_tokens: int | None = None
        self._prev_tokens: int | None = None
        self._last_end: float | None = None
        self._betweens: deque[float] = deque(maxlen=64)
        self._step_inbound: list[float] = []
        self._step_last_inbound: float | None = None
        self._step_combine = 0.0
        self._step_combine_low = 0.0
        self._step_extra_posted = 0
        self._piece_room: float | None = None
        self._prev_gap = 0.0
        self._prev_gap_full = False
        self._prev_combine = 0.0
        self._prev_combine_low = 0.0
        self._extra_plan_left = 0.0
        # MODEL: the step's micro-batch tokens (padded) and context, its
        # dispatches and rows, the ranks (Attention, FFN), MoE layers, the
        # ratios, the previous step computed with its measured bytes, the own
        # computation times of the step, and the step time in use.
        self._model = config.model if self._knobs else ""
        self._model_on = self._acting and self._model == "on"
        self._mb_tokens: list[int] | None = None
        self._step_context: int | None = None
        self._step_dispatch = 0.0
        self._step_rows = 0
        self._prev_dispatch = 0.0
        self._prev_rows = 0
        self._ranks = (1, 1)
        self._layers = 0
        self._ratios: deque[float] = deque(maxlen=config.step_window)
        self._gap_ratios: deque[float] = deque(maxlen=config.step_window)
        self._calc_prev: float | None = None
        self._step_own: list[float] = []
        self._step_in_use: float | None = None
        self.decision = KnobDecision()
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
        self._fit_attn = _Fit(config.fit_window) if self._two and config.fit else None
        self._fit_ffn = _Fit(config.fit_window) if self._two and config.fit else None
        self._mb_real: list[int] = []
        self._mb_context: list[float] = []
        # knobs: the request router's UDP port for every decision (None: off).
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

    def add(self, read: PendingRead) -> None:
        if self.cfg.by_deadline:
            self._add_by_deadline(read)
        else:
            self._reads.append(read)
        self._age.setdefault(read.request_id, 0)
        total = self._totals.get(read.request_id, 0) + read.total_bytes
        self._totals[read.request_id] = total

    def _add_by_deadline(self, read: PendingRead) -> None:
        """slo, knobs: queue ``read`` after every read due no later than it."""
        request_id = read.request_id
        if request_id not in self._deadline:
            start = getattr(read, "ttft_start", None)
            left = self.cfg.ttft_s
            if start is not None:
                left += start - self._wall()
            now = self._clock()
            # The first token needs one more step once the KV is in.
            self._deadline[request_id] = now + left - self.step_time
            if self._measures:
                self._deadline_raw[request_id] = now + left
        order = self._deadline_raw if self._acting else self._deadline
        due = order[request_id]
        at = len(self._reads)
        while at and order.get(self._reads[at - 1].request_id, due) > due:
            at -= 1
        self._reads.insert(at, read)

    def pending(self, request_id: str) -> bool:
        return any(r.request_id == request_id for r in self._reads)

    def drop(self, request_id: str) -> None:
        self._reads = deque(r for r in self._reads if r.request_id != request_id)
        self._age.pop(request_id, None)
        self._totals.pop(request_id, None)
        self._deadline.pop(request_id, None)
        self._deadline_raw.pop(request_id, None)

    def clear(self) -> None:
        self._reads.clear()
        self._age.clear()
        self._totals.clear()
        self._flying.clear()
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
    def knob_step_time(self) -> float:
        """knobs: the step time in use, the largest of the recent ones less
        what this rank took beyond the room (the TPOT SLO until there are a
        few)."""
        if len(self._steps_adj) < min(_STEP_SAMPLES_MIN, self.cfg.step_window):
            return self.cfg.tpot_s
        return max(self._steps_adj)

    @property
    def step_had_receives(self) -> bool:
        """Whether the step that ended last had receives."""
        return self._last_had_gaps

    @property
    def step_need(self) -> int:
        """slo: bytes the current step needs for the deadlines."""
        return int(self._need)

    @property
    def step_posted(self) -> int:
        """Bytes posted since the current step began."""
        return self._step_posted

    @property
    def step_extra(self) -> int:
        """slo: bytes the current step began with beyond the idle time."""
        return int(self._extra_at_begin)

    @property
    def waiting_bytes(self) -> int:
        return sum(r.remaining_bytes for r in self._reads)

    @property
    def rate(self) -> float:
        """Bytes per second at which KV arrives (largest recent measurement;
        ``GBPS`` with ``B_FIXED``)."""
        if self.cfg.b_fixed or len(self._rates) < 4:
            return self.cfg.rate
        return max(self._rates)

    @property
    def coef_attn(self) -> tuple[float, float, float]:
        """two_slo: ``a_0``, ``a_tok``, ``a_ctx`` in use (s)."""
        return self._coef_attn or (0.0, 0.0, 0.0)

    @property
    def coef_ffn(self) -> tuple[float, float, float]:
        """two_slo: ``f_0``, ``f_exp``, ``f_tok`` in use (s)."""
        return self._coef_ffn or (0.0, 0.0, 0.0)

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

    def note_done(self, nbytes: int, seconds: float) -> None:
        """A piece of ``nbytes`` took ``seconds`` from post to completion."""
        if nbytes >= _RATE_MIN_BYTES and seconds > 0:
            self._rates.append(nbytes / seconds)

    # -- step structure ----------------------------------------------------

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
        self._step_tokens = tokens
        self._step_posted = 0
        if self._last_begin is not None and self._last_had_gaps:
            self._steps.append(now - self._last_begin)
            if self._two:
                last, _ = self._measured_step(now)
                self.decision2.last_step = last
                # The KV taken past the room made the step longer.
                adjusted = max(last - self._step_extra_posted / self.rate, 1e-6)
                self._last_adjusted = adjusted
                if self._two_calc_prev:
                    self._ratios2.append(adjusted / self._two_calc_prev)
            if self._knobs:
                last, idle = self._measured_step(now)
                self.decision.last_step = last
                self.decision.idle = idle
                # What this rank took beyond the room made the step longer.
                self.decision.last_extra = self._step_extra_posted
                adjusted = last - self._step_extra_posted / self.rate
                self._steps_adj.append(max(adjusted, 1e-6))
                self._steps_combine.append(self._prev_combine)
                if self._model and self._calc_prev:
                    self._ratios.append(self._steps_adj[-1] / self._calc_prev)
                    idle = self._steps_adj[-1] * self.rate - self._prev_combine
                    if idle > 0 and self._prev_gap_full:
                        self._gap_ratios.append(self._prev_gap / idle)
        self._calc_prev = None
        self._two_calc_prev = None
        if self._model or self._two:
            self._mb_tokens = mb_tokens
            self._step_context = context
        if self._two:
            self._split_micro_batches()
            if self._fit_attn is not None and self._fit_attn.fresh:
                self._coef_attn = self._fit_attn.solve(self.coef_attn)
            if self._fit_ffn is not None and self._fit_ffn.fresh:
                self._coef_ffn = self._fit_ffn.solve(self.coef_ffn)
        self._step_extra_posted = 0
        self._step_room = 0.0
        self._last_begin = now
        self._last_end = None
        self._step_t0 = now
        self._gap_t = None
        self._gap_i = 0
        self._waiting = False
        self._quota = None
        if self.cfg.by_deadline:
            self._plan_step(now)
        if self._knobs:
            self._decide(now)
        elif self._two:
            self._view = _format_view() if _format_view is not None else None
            self._decide_two(now)
        if self._reads and self.cfg.paced_in_gaps and not self._busy(late=False):
            # Every receive of the step is still ahead of this piece; with
            # two_slo it takes nothing past the room (the receives share it).
            self._boundary_piece(
                _low(self._first_gaps), self._gaps_per_step + 1, share=not self._two
            )

    def _measured_step(self, now: float) -> tuple[float, float]:
        """The step that ended last, from its start to ``now``, less the time
        the engine was idle after it; and that idle time."""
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

    def _decide(self, now: float) -> None:
        """knobs: the four amounts, the case and what follows from them (see
        the module docstring); with ``act`` they replace the plan of ``slo``.
        """
        cfg = self.cfg
        rate = self.rate
        step = self.knob_step_time
        measured = len(self._steps_adj) >= min(_STEP_SAMPLES_MIN, cfg.step_window)
        combine, combine_low = self._prev_combine, self._prev_combine_low
        tokens, prev_tokens = self._step_tokens, self._prev_tokens
        from_tokens = False
        slack_step = step
        if cfg.d_now and tokens is not None and prev_tokens:
            # The previous step's bytes per token times this step's tokens;
            # the step times move by the change of the partial sums only.
            from_tokens = True
            per_token = tokens / prev_tokens
            combine, combine_low = combine * per_token, combine_low * per_token
            if measured:
                slack_step = max(
                    t + (combine - c) / rate
                    for t, c in zip(self._steps_adj, self._steps_combine)
                )
        slack = max(cfg.tpot_s - slack_step, 0.0) * rate
        gap = self._prev_gap
        model = self._model_values(combine) if self._model else None
        old_step, old_gap, old_slack = step, gap, slack
        use_model = self._model_on and model is not None
        if use_model:
            step, gap, slack = model["step"], model["gap"], model["slack"]
        self._step_in_use = step
        # Requests in deadline order, each with all its KV still to come.
        left_bytes: dict[str, int] = {}
        for read in self._reads:
            rid = read.request_id
            left_bytes[rid] = left_bytes.get(rid, 0) + read.remaining_bytes
        order = sorted(left_bytes, key=lambda r: self._deadline_raw.get(r, now))
        need = 0.0
        upto = 0
        least: float | None = None
        late: set[str] = set()
        for rid in order:
            # Time left before the step that gives the first token.
            left = self._deadline_raw.get(rid, now) - step - now
            margin = left - left_bytes[rid] / rate
            if margin < 0:
                # It cannot make its deadline any more: room only.
                late.add(rid)
                continue
            upto += left_bytes[rid]
            need = max(need, upto / max(int(left / step), 1))
            least = margin if least is None else min(least, margin)
        ratio = 1.0 if least is None else min(max(least / cfg.ttft_s, 0.0), 1.0)
        cut_max = max(combine - combine_low, 0.0)
        # SLACK=0 leaves the TPOT slack to the format (the logged K_slack and
        # the format rule's raising keep the measured one).
        spend = slack if cfg.use_slack else 0.0
        # The format's cut: what the deadlines lack past the slack and the
        # last step's overrun of the TPOT SLO, a TPOT burst (the last step, not
        # ``step``: a long step stays among the recent ones and would cut again).
        over = max(self._steps_adj[-1] - cfg.tpot_s, 0.0) if measured else 0.0
        old_spend = old_slack if cfg.use_slack else 0.0
        cut = max(need - old_gap - old_spend, 0.0) + over * rate
        old_cut = cut
        hold = False
        if model is not None:
            # The overrun of the computed step time: lowering the format takes
            # it off only when the partial sums on the link set the layer
            # time (the bytes of the overrun) or a micro-batch's round does
            # (as many times the micro-batches); past it K_avail is short of
            # it as well. Otherwise new requests wait.
            spend_m = model["slack"] if cfg.use_slack else 0.0
            overrun = max(model["step"] - cfg.tpot_s, 0.0)
            avail = model["gap"] + spend_m
            over_cut = 0.0
            if model["regime"] == 4:
                over_cut = overrun * rate
                avail -= overrun * rate
            elif model["regime"] == 5:
                over_cut = model["m"] * overrun * rate
                avail -= overrun * rate
            kv_cut = max(need - avail, 0.0)
            model["over_cut"], model["kv_cut"] = over_cut, kv_cut
            model["hold"] = overrun > 0 and model["regime"] <= 3
            if use_model:
                cut = max(kv_cut, over_cut)
                hold = model["hold"]
        if cut <= 0:
            case = 1 if need <= gap else 2
        elif cut <= cut_max:
            case = 3
        else:
            case = 4
        # Beyond the room: only what the deadlines lack, within the TPOT slack;
        # past it the format makes the room (case 3), past the least accurate
        # format new requests wait (case 4) unless ON_CONFLICT=ttft takes what
        # the deadlines need anyway.
        if case == 1:
            extra = 0.0
        elif case == 2:
            extra = need - gap
        else:
            extra = spend
            if case == 4 and cfg.on_conflict == "ttft":
                extra = max(need - gap - cut_max, spend)
        if cfg.prepull and case <= 2:
            # For comparison: ahead of the deadlines as far as the TTFT is short.
            extra = max(extra, spend * (1.0 - ratio))
        d = self.decision
        d.steps += 1
        d.step_time = step
        d.need, d.gap, d.slack = int(need), int(gap), int(slack)
        d.combine, d.cut_max = int(combine), int(cut_max)
        d.tokens = -1 if tokens is None else tokens
        d.prev_tokens = -1 if prev_tokens is None else prev_tokens
        d.measured_combine = int(self._prev_combine)
        d.from_tokens, d.slack_step = from_tokens, slack_step
        d.bound = int(cfg.tpot_s * rate - combine)
        d.case, d.ttft_ratio, d.extra, d.cut = case, ratio, int(extra), int(cut)
        d.waiting = len(left_bytes)
        d.hold = hold
        if model is not None:
            self._note_model(model, old_step, old_gap, old_slack, old_cut)
        # Only a rank that receives partial sums (an AFD Attention rank); an
        # overrun the format cannot take off holds as case 4.
        if self._report_sock is not None and self._gaps_per_step:
            told = 4 if hold else case
            message = f"{self._report_head} {d.steps} {told} {sum(left_bytes.values())}"
            try:
                self._report_sock.sendto(message.encode(), self._report_addr)
            except OSError:
                self.reports_failed += 1
        if self._acting:
            self._need = need
            self._extra_left = extra
            self._extra_at_begin = extra
            self._extra_plan_left = extra
            if case == 4 and measured:
                self.conflicts += 1
            if late and len(late) < len(left_bytes):
                # The requests that can still make their deadline go first.
                self._reads = deque(
                    [r for r in self._reads if r.request_id not in late]
                    + [r for r in self._reads if r.request_id in late]
                )

    def _model_values(self, combine: float) -> dict[str, Any] | None:
        """MODEL: this step's computed terms and step time, the ratios, and
        the step time, ``K_gap`` and ``K_slack`` from them (``ready``: enough
        ratios); None until the micro-batches and the MoE layers are known
        (``on`` decides as without the model meanwhile)."""
        inputs = self._model_inputs()
        if inputs is None:
            return None
        cfg = self.cfg
        rate = self.rate
        tokens, prev_tokens = self._step_tokens, self._prev_tokens
        per_token = tokens / prev_tokens if tokens and prev_tokens else 1.0
        dispatch = self._prev_dispatch * per_token
        rows = self._prev_rows / self._layers
        rows_per_token = rows / prev_tokens if prev_tokens else 0.0
        terms, calc = self._terms(inputs, combine, dispatch, rows_per_token)
        least = min(_STEP_SAMPLES_MIN, cfg.step_window)
        ratio = sum(self._ratios) / len(self._ratios) if self._ratios else 1.0
        ready = len(self._ratios) >= least
        # Until enough ratios: the step at the TPOT SLO (no K_slack); the
        # computed step alone would take the idle time for longer than it is.
        step = calc * ratio if ready else cfg.tpot_s
        if ready and len(self._gap_ratios) >= least:
            gap_ratio = sum(self._gap_ratios) / len(self._gap_ratios)
            gap = max((step * rate - combine) * gap_ratio, 0.0)
        else:
            # Until the gap is measured against the computation: the measured.
            gap_ratio = 0.0
            gap = self._prev_gap
        return {
            "inputs": inputs,
            "ready": ready,
            "m": len(inputs[0]),
            "terms": terms,
            "calc": calc,
            "ratio": ratio,
            "gap_ratio": gap_ratio,
            "regime": 1 + max(range(5), key=lambda i: terms[i]),
            "dispatch": dispatch,
            "rows_per_token": rows_per_token,
            "step": step,
            "gap": gap,
            "slack": max(cfg.tpot_s - step, 0.0) * rate,
            "over_cut": 0.0,
            "kv_cut": 0.0,
            "hold": False,
        }

    def _note_model(
        self,
        model: dict[str, Any],
        old_step: float,
        old_gap: float,
        old_slack: float,
        old_cut: float,
    ) -> None:
        """MODEL: the computed values into the decision, next to the measured
        candidates."""
        d = self.decision
        mb_tokens, _, context = model["inputs"]
        d.m, d.layers, d.mb_tokens = len(mb_tokens), self._layers, sum(mb_tokens)
        d.context = -1 if context is None else context
        d.rows_per_token, d.regime = model["rows_per_token"], model["regime"]
        d.terms, d.calc = model["terms"], model["calc"]
        d.ratio, d.gap_ratio, d.ratios = (
            model["ratio"],
            model["gap_ratio"],
            len(self._ratios),
        )
        d.dispatch = int(model["dispatch"])
        d.model_step = model["step"]
        d.model_gap, d.model_slack = int(model["gap"]), int(model["slack"])
        d.over_cut, d.kv_cut = int(model["over_cut"]), int(model["kv_cut"])
        d.old_step, d.old_gap = old_step, int(old_gap)
        d.old_slack, d.old_cut = int(old_slack), int(old_cut)

    def _terms(
        self,
        inputs: tuple,
        combine: float,
        dispatch: float,
        rows_per_token: float,
    ) -> tuple[tuple[float, ...], float]:
        """MODEL: the five terms of a layer (s) and the step time computed
        from them, for a step's ``inputs`` (micro-batch tokens padded, tokens,
        context) and its bytes (partial sums and dispatches of the step)."""
        cfg = self.cfg
        mb_tokens, tokens, context = inputs
        m = len(mb_tokens)
        layers = self._layers
        rate = self.rate
        # The real tokens of each micro-batch: the padding is at the end.
        real, start = [], 0
        for padded in mb_tokens:
            real.append(min(max(tokens - start, 0), padded) if tokens else padded)
            start += padded
        total = sum(real) or 1
        ctx = (context or 0) / m
        a0, a1, a2 = cfg.t_attn
        f0, f1 = cfg.t_ffn
        attn_ranks, ffn_ranks = self._ranks
        terms = [0.0, 0.0, 0.0, 0.0, 0.0]
        for padded, tok in zip(mb_tokens, real):
            share = tok / total / layers / rate
            t_attn = a0 + a1 * padded + a2 * ctx
            t_ffn = f0 + f1 * tok * rows_per_token * attn_ranks / ffn_ranks
            t_dispatch = dispatch * share
            t_combine = combine * share
            terms[0] += t_attn
            terms[1] += t_ffn
            terms[2] += t_dispatch
            terms[3] += t_combine
            terms[4] = max(terms[4], t_attn + t_dispatch + t_ffn + t_combine)
        return tuple(terms), layers * max(terms)

    def _model_inputs(self) -> tuple | None:
        """MODEL: the current step's inputs for ``_terms`` (None: the
        micro-batches or the MoE layers are not known)."""
        if not self._mb_tokens or not self._layers:
            return None
        return (self._mb_tokens, self._step_tokens, self._step_context)

    def _finish_knob_step(self) -> None:
        """knobs: ``K_gap`` and the partial-sum bytes of a step with receives
        (the room of each receive with the measurements at the step's end)."""
        cfg = self.cfg
        rate = self.rate
        gap = 0.0
        own = _low(self._own)
        if own is not None:
            per = own + cfg.wait_share * (_low(self._waits) or 0.0) - cfg.margin_s
            gap = sum(max(per - b / rate, 0.0) for b in self._step_inbound)
        window = _low(self._boundaries)
        if self._step_last_inbound is not None and window is not None:
            last = self._step_last_inbound
            gap += max(window - 2 * cfg.margin_s - last / rate, 0.0)
        self._prev_gap = gap * rate
        # MODEL: a K_gap measured with both parts (a ratio from it).
        self._prev_gap_full = own is not None and window is not None
        self._prev_combine = self._step_combine
        self._prev_combine_low = self._step_combine_low
        self._prev_tokens = self._step_tokens
        if self._model:
            self._finish_model_step()

    def _finish_model_step(self) -> None:
        """MODEL: the MoE layers, the dispatches and rows of the step that
        ends, and its step time computed with what it measured (logged with
        its decision)."""
        d = self.decision
        d.end_dispatch, d.end_rows = int(self._step_dispatch), self._step_rows
        d.end_own = _median(self._step_own)
        if self._mb_tokens:
            self._layers = max(round(self._gap_i / len(self._mb_tokens)), 1)
        self._prev_dispatch, self._prev_rows = self._step_dispatch, self._step_rows
        inputs = self._model_inputs()
        if inputs is None:
            return
        tokens = self._step_tokens or sum(self._mb_tokens or ())
        rows_per_token = self._prev_rows / self._layers / tokens if tokens else 0.0
        _, calc = self._terms(
            inputs, self._prev_combine, self._prev_dispatch, rows_per_token
        )
        self._calc_prev = calc
        d.end_calc = calc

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
        # K_need: requests in deadline order, the most that the KV up to a
        # deadline needs per step left before it.
        step = max(cfg.tpot_s if t_rest is None else t_rest, d_now / b)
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
        bound = tpot if cfg.stretch else t_rest
        # cap: the most the step's pieces take (the room for rule 1 and 0).
        rule, k, extra, cap = 0, 0.0, 0.0, float("inf")
        if t_rest is not None:
            room = max(t_rest * b - d_now, 0.0)
            cap = room
            if t_rest > tpot:
                k = min(room, waiting)
            elif d_now + need <= t_rest * b:
                rule, k = 1, min(room, waiting)
            else:
                if d_now + need <= bound * b:
                    rule, k = 2, need
                else:
                    rule = 3 if d_min + need <= bound * b else 4
                    k = max(bound * b - d_now, 0.0)
                extra = max(k - room, 0.0)
                cap = k
        want = position
        if rule and sizes is not None:
            want = self._two_want(sizes, need, position, lowest, bound * b, t_rest * b)
        t_plan = max(t_rest, (d_now + k) / b) if t_rest is not None else 0.0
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
        d.terms, d.round, d.ratio = terms, round_term, ratio
        d.coef_attn, d.coef_ffn = self.coef_attn, self.coef_ffn
        d.late = len(late)
        self._two_step = t_plan if rule else tpot
        # Only a rank that receives partial sums (an AFD Attention rank) and
        # acts: the request router holds new requests while it reports rule 4.
        if self._report_sock is not None and self._two_acting and self._gaps_per_step:
            message = f"{self._report_head} {d.steps} {rule} {waiting}"
            try:
                self._report_sock.sendto(message.encode(), self._report_addr)
            except OSError:
                self.reports_failed += 1
        if self._two_acting:
            self._need = need
            self._extra_left = self._extra_at_begin = extra
            self._extra_plan_left = extra
            self._k_left = cap
            if rule == 4:
                self.conflicts += 1
            if cfg.late_back and late and len(late) < len(left_bytes):
                # The requests that can still make their deadline go first.
                self._reads = deque(
                    [r for r in self._reads if r.request_id not in late]
                    + [r for r in self._reads if r.request_id in late]
                )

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
                round_term, attn + ffn + (dispatch + d_now / layers) * share / b
            )
        t_dispatch = dispatch * max(1.0, attn_ranks / ffn_ranks) / b
        t_combine = d_now / layers * attn_ranks / ffn_ranks / b
        terms = (t_attn, t_ffn, t_dispatch, t_combine)
        return terms, round_term, layers * max(terms)

    def _finish_two_step(self) -> None:
        """two_slo: what the step that ends measured, and the inputs of the
        next decision (its partial sums, tokens, MoE layers and dispatches)."""
        d = self.decision2
        d.end_combine = int(self._step_combine)
        d.end_kv = self._step_posted
        d.end_extra = self._step_extra_posted
        d.end_room = int(self._step_room)
        if not self._gap_i:
            return
        self._prev_combine = self._step_combine
        self._prev_tokens = self._step_tokens
        if self._mb_tokens:
            self._layers = max(round(self._gap_i / len(self._mb_tokens)), 1)
        self._prev_dispatch, self._prev_rows = self._step_dispatch, self._step_rows

    def on_gap(self, inbound_bytes: int, lowest_bytes: int | None = None) -> None:
        """``inbound_bytes`` just received; ``lowest_bytes``: what they would
        have been in the least accurate format (None: no other format)."""
        now = self._clock()
        if self._gap_t is None and self._boundary_quiet:
            if self._step_t0 is not None:
                self._first_gaps.append(now - self._step_t0)
            if self._prev_last_gap_t is not None:
                self._boundaries.append(now - self._prev_last_gap_t)
        if self._wait_t is not None and self._gap_t is not None:
            self._waits.append(now - self._wait_t)
        self._wait_t = None
        self._gap_t = now
        self._gap_i += 1
        self._inbound = float(inbound_bytes)
        self._waiting = False
        self._quota = None
        last = bool(self._gaps_per_step) and self._gap_i == self._gaps_per_step
        if last:
            self._prev_last_gap_t = now
            self._boundary_quiet = True
        if self._measures:
            self._step_combine += inbound_bytes
            self._step_combine_low += (
                inbound_bytes if lowest_bytes is None else lowest_bytes
            )
            if last:
                self._step_last_inbound = self._inbound
            else:
                self._step_inbound.append(self._inbound)
        if not self._reads:
            return
        cfg = self.cfg
        # A small piece posted while waiting may still be coming in: the piece
        # for the computation makes room for it. Anything else in flight is
        # late, and nothing is added to it.
        ahead = 0.0
        if self._busy():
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

    def on_wait(self) -> None:
        now = self._clock()
        if self._gap_t is not None:
            self._own.append(now - self._gap_t)
            if self._model:
                self._step_own.append(self._own[-1])
            if (
                self._fit_attn is not None
                and self._mb_real
                and self._gap_i <= self._gaps_per_step - len(self._mb_real)
            ):
                # After a micro-batch's partial sums: its Attention of the
                # next MoE layer (none after those of the last layer).
                stage = (self._gap_i - 1) % len(self._mb_real)
                self._fit_attn.add(
                    self._mb_real[stage], self._mb_context[stage], self._own[-1]
                )
        self._wait_t = now
        self._waiting = self.cfg.small_bytes > 0
        self._next_poll = now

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
        """MODEL, two_slo: a dispatch of ``nbytes`` in ``rows`` rows went
        out, from one of ``attention_ranks`` to ``ffn_ranks``, each FFN rank
        with ``node_experts`` of the ``experts``, a token choosing ``top_k``
        (0: not known)."""
        if self._model or self._two:
            self._step_dispatch += nbytes
            self._step_rows += rows
            self._ranks = (attention_ranks, ffn_ranks)
            if experts:
                self._experts = (node_experts, experts, top_k)

    def on_ffn_sample(self, gpu_ns: int, active: int, rows: int) -> None:
        """two_slo (FIT): an FFN rank computed a micro-batch of ``rows`` rows
        on ``active`` experts in ``gpu_ns``."""
        if self._fit_ffn is not None and gpu_ns > 0:
            self._fit_ffn.add(active, rows, gpu_ns * 1e-9)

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
        if self._quota is not None and self._quota <= 0:
            self._waiting = False
            return
        if not self._busy(late=False):
            self._take(self.cfg.small_bytes)
            self._flying_small = True

    def on_step_end(self) -> None:
        if self._measures:
            self._last_end = self._clock()
            if self._two:
                self.decision2.end_length = self._last_end - (self._step_t0 or 0.0)
                self._finish_two_step()
            elif self._gap_i:
                self._finish_knob_step()
            self._step_inbound.clear()
            self._step_last_inbound = None
            self._step_combine = self._step_combine_low = 0.0
            self._step_dispatch, self._step_rows = 0.0, 0
            self._step_own = []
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

    def flush(self, request_id: str | None = None) -> None:
        """Post everything that is waiting (of one request, or of all)."""
        self.flushes += 1
        while self._reads:
            read = self._reads[0]
            if request_id is not None and read.request_id != request_id:
                break
            if not self._post(float("inf"), capped=False):
                break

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
        knobs (acting): the room and an even share of the step's planned extra
        (``_decide``); two_slo (acting): the same, ``share`` False: the room
        only."""
        room_bytes = max(room_bytes, 0.0)
        receives_left = max(receives_left, 1)
        if self._two_acting and not share:
            extra = 0.0
        elif self._acting:
            extra = self._extra_plan_left / receives_left
        else:
            share = max(self._need - self._step_posted, 0.0) / receives_left
            extra = share - room_bytes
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
        room, self._piece_room = self._piece_room, None
        if self._two_acting and capped:
            budget = min(budget, self._k_left)
        if not self._reads or budget <= 0:
            return 0
        posted = 0
        while self._reads and budget > posted:
            read = self._reads[0]
            handle, nbytes = read.post(int(min(budget - posted, 2**62)))
            if nbytes <= 0:
                break
            if handle is not None:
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
                if self._two_acting and raw is not None:
                    due = raw - self._two_step
                elif self._acting and raw is not None:
                    in_use = self._step_in_use if self._model_on else None
                    due = raw - (in_use or self.knob_step_time)
                if due is not None and self._clock() > due:
                    self.missed += 1
            if not self._two_acting:
                break
        if not posted:
            return 0
        if self._two_acting:
            self._k_left -= posted
        if room is not None:
            self._step_extra_posted += max(posted - int(room), 0)
            self._step_room += room
        self._late_counted = False
        self._flying_small = False
        return posted


def _median(samples: list[float]) -> float:
    """The median (0 without samples)."""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    return ordered[len(ordered) // 2]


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


# Whether the active pacer counts the dispatches (MODEL, two_slo): the
# communication code reports them only then.
dispatch_counted = False


def set_active(pacer: PullPacer | None) -> None:
    global _active, dispatch_counted
    _active = pacer
    dispatch_counted = pacer is not None and (bool(pacer._model) or pacer._two)


def set_format_view(view: Callable[[], FormatView | None] | None) -> None:
    """two_slo: the format rule two_slo's view, read at every step's start."""
    global _format_view
    _format_view = view


def on_inbound_gap(nbytes: int, lowest_nbytes: int | None = None) -> None:
    """It has just received the ``nbytes`` it waited for and goes on to compute
    (``lowest_nbytes``: their size in the least accurate format, if any)."""
    if _active is not None:
        _active.on_gap(nbytes, lowest_nbytes)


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


def decision() -> KnobDecision | None:
    """knobs: the decision of the current step, for the format rule (None
    with another policy or ``ACT=0``)."""
    if _active is not None and _active._knobs and _active._acting:
        return _active.decision
    return None


def two_slo_decision() -> TwoSloDecision | None:
    """two_slo: the decision of the current step, for the format rule (None
    with another policy or ``ACT=0``)."""
    if _active is not None and _active._two_acting:
        return _active.decision2
    return None


def on_inbound_wait() -> None:
    """Its computation is over; it starts waiting for the next receive."""
    if _active is not None:
        _active.on_wait()


def on_inbound_poll() -> None:
    """It is still waiting for the receive."""
    if _active is not None:
        _active.on_poll()
