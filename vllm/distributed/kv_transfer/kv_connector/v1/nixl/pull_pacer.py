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

A step whose end is more than ``TPOT_MS`` before the next step's start was
followed by an idle engine: its time is its own length plus the low value of
the recent times between steps.

Policies for comparison: ``fixed:<bytes>`` posts that many bytes at every
receive; ``ratio:<fraction>[:<every>]`` posts that fraction of the request's
KV at every ``<every>``-th receive (a fixed share per layer). Neither looks at
the computation time or posts while waiting.
"""

import dataclasses
import operator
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
        )


# A finished piece of at least this size is a sample of the arrival rate.
_RATE_MIN_BYTES = 256 * 1024
# slo: step times needed before the measured one replaces the TPOT SLO.
_STEP_SAMPLES_MIN = 4
# Seconds between two looks at the piece in flight while waiting.
_POLL_EVERY_S = 50e-6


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
    over the last ``window`` samples or more (whole fits' samples), where a
    slope whose input does not vary in them, or that moves with the other
    input (``x_2`` then), keeps its value. Slopes are at least 0."""

    def __init__(self, window: int) -> None:
        self._window = window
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

    def add(self, read: PendingRead) -> None:
        if self.cfg.by_deadline:
            self._add_by_deadline(read)
        else:
            self._reads.append(read)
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
        self._two_calc_prev = None
        if self._two:
            self._mb_tokens = mb_tokens
            self._step_context = context
            self._split_micro_batches()
            if self._fit_attn is not None:
                self._coef_attn = self._fit_attn.solve(self.coef_attn)
            if self._fit_ffn is not None:
                self._coef_ffn = self._fit_ffn.solve(self.coef_ffn)
        self._step_extra_posted = 0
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
        if self._reads and self.cfg.paced_in_gaps and not self._busy(late=False):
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
        bound = tpot if cfg.stretch or t_rest is None else t_rest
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
        if rule and sizes is not None and t_rest is not None:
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

    def on_gap(self, inbound_bytes: int) -> None:
        now = self._clock()
        if self._gap_t is None and self._boundary_quiet:
            if self._step_t0 is not None:
                self._first_gaps.append(now - self._step_t0)
            if self._prev_last_gap_t is not None:
                self._boundaries.append(now - self._prev_last_gap_t)
        if self._wait_t is not None and self._gap_t is not None:
            self._waits.append(now - self._wait_t)
        self._wait_t = None
        if self._mark_first is None:
            self._mark_first = now
        self._mark_last = now
        self._gap_t = now
        self._gap_i += 1
        self._inbound = float(inbound_bytes)
        self._waiting = False
        self._quota = None
        last = bool(self._gaps_per_step) and self._gap_i == self._gaps_per_step
        if last:
            self._prev_last_gap_t = now
            self._boundary_quiet = True
        if self._two:
            self._step_combine += inbound_bytes
        if not self._reads:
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

    def on_wait(self) -> None:
        now = self._clock()
        if self._gap_t is not None:
            self._own.append(now - self._gap_t)
            if (
                self._fit_attn is not None
                and self._mb_real
                and self._gap_i <= self._gaps_per_step - len(self._mb_real)
            ):
                # After a micro-batch's partial sums: its Attention of the
                # next MoE layer (none after those of the last layer).
                stage = (self._gap_i - 1) % len(self._mb_real)
                self._fit_attn.samples.append(
                    (self._mb_real[stage], self._mb_context[stage], self._own[-1])
                )
        self._wait_t = now
        if self._mark_wait is None and self._gap_i == 0:
            self._mark_wait = now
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
        """two_slo: a dispatch of ``nbytes`` in ``rows`` rows went
        out, from one of ``attention_ranks`` to ``ffn_ranks``, each FFN rank
        with ``node_experts`` of the ``experts``, a token choosing ``top_k``
        (0: not known)."""
        if self._two:
            self._step_dispatch += nbytes
            self._step_rows += rows
            self._ranks = (attention_ranks, ffn_ranks)
            if experts:
                self._experts = (node_experts, experts, top_k)

    def on_ffn_sample(self, gpu_ns: int, active: int, rows: int) -> None:
        """two_slo (FIT): an FFN rank computed a micro-batch of ``rows`` rows
        on ``active`` experts in ``gpu_ns``."""
        if self._fit_ffn is not None and gpu_ns > 0:
            self._fit_ffn.samples.append((active, rows, gpu_ns * 1e-9))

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
        room, self._piece_room = self._piece_room, None
        if self._acting and capped:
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
        _active.on_gap(nbytes)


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


def on_inbound_wait() -> None:
    """Its computation is over; it starts waiting for the next receive."""
    if _active is not None:
        _active.on_wait()


def on_inbound_poll() -> None:
    """It is still waiting for the receive."""
    if _active is not None:
        _active.on_poll()
