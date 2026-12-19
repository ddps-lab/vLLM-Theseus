# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-kernel plan of ``P2pAll2AllEngine.begin_plan`` (``VLLM_P2P_PLAN_FUSED=1``).

The torch plan launches five to six small kernels per MoE layer from Python
(the ranks of the selected experts, the destination mask, its per-rank sums,
``nonzero_static``) and one more after the host sync (``order % T``). This
kernel writes, in one launch, the same per-rank send counts, the same
destination-major ``order`` (``r * T + t`` for every token ``t`` that visits
rank ``r``, then ``W * T`` up to ``W * T`` entries) and ``perm`` (``order %
T`` for the visited pairs). Integer arithmetic only: bit-identical to the
torch plan.

One program walks the tokens in chunks twice: the per-rank counts first, then
every visited pair's position (the counts of the lower ranks, plus the pairs
of its rank in the earlier chunks and earlier in its chunk).

The token count and the pointers are left unspecialized, so the kernel
compiles once per (input dtype, top-k, world size, rank source), at the first
call; every new specialization is logged. Later calls launch the compiled
kernel directly with the arguments kept from the first (about 5 us of host
time against 12 us through the JIT's argument binding and cache lookup), and
through the JIT again while Triton launch hooks are set (e.g. a profiler's).
The first two calls of every specialization (the JIT launch and the first
direct one) are checked against the torch plan.
"""

from __future__ import annotations

import logging

import torch

from vllm.triton_utils import tl, triton

try:
    from triton import knobs
except ImportError:  # older Triton: always through the JIT
    knobs = None

logger = logging.getLogger("vllm.distributed.device_communicators.p2p_plan_triton")

# Rank of a (token, selected expert) pair: expert id // experts per rank,
# expert_owner[expert id], or given (rank_of).
MODE_DIV, MODE_OWNER, MODE_RANK = 0, 1, 2
_CHUNK = 256
# Per specialization key: [constexpr arguments, calls checked so far,
# (run, function, packed metadata, stream getter) of the compiled kernel].
_kernels: dict[tuple, list] = {}
_CHECKED_CALLS = 2


@triton.jit
def _ranks(
    src_ptr,
    owner_ptr,
    tok,
    k,
    num_tokens,
    K: tl.constexpr,
    DIV: tl.constexpr,
    MODE: tl.constexpr,
):
    """[CHUNK, KP] ranks of the pairs of tokens ``tok``, -1 for none."""
    valid = (tok[:, None] < num_tokens) & (k[None, :] < K)
    x = tl.load(src_ptr + tok[:, None] * K + k[None, :], mask=valid, other=-1)
    if MODE == 0:
        rank = tl.where(x >= 0, x // DIV, -1)
    elif MODE == 1:
        rank = tl.load(owner_ptr + x, mask=valid & (x >= 0), other=-1)
    else:
        rank = x
    return rank.to(tl.int32)


@triton.jit(
    do_not_specialize=["num_tokens"],
    do_not_specialize_on_alignment=[
        "src_ptr",
        "owner_ptr",
        "counts_ptr",
        "order_ptr",
        "perm_ptr",
    ],
)
def _plan_kernel(
    src_ptr,
    owner_ptr,
    counts_ptr,
    order_ptr,
    perm_ptr,
    num_tokens,
    K: tl.constexpr,
    KP: tl.constexpr,
    W: tl.constexpr,
    WP: tl.constexpr,
    DIV: tl.constexpr,
    MODE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    lane = tl.arange(0, CHUNK)
    k = tl.arange(0, KP)
    w = tl.arange(0, WP)
    counts = tl.zeros([WP], dtype=tl.int64)
    for start in range(0, num_tokens, CHUNK):
        rank = _ranks(src_ptr, owner_ptr, start + lane, k, num_tokens, K, DIV, MODE)
        for r in tl.static_range(W):
            hit = tl.max((rank == r).to(tl.int32), axis=1)
            counts += tl.where(w == r, tl.sum(hit, axis=0).to(tl.int64), 0)
    tl.store(counts_ptr + w, counts, mask=w < W)
    # Position of the next pair of every rank.
    nxt = tl.cumsum(counts, axis=0) - counts
    stride = num_tokens.to(tl.int64)
    for start in range(0, num_tokens, CHUNK):
        tok = start + lane
        rank = _ranks(src_ptr, owner_ptr, tok, k, num_tokens, K, DIV, MODE)
        for r in tl.static_range(W):
            hit = tl.max((rank == r).to(tl.int32), axis=1)
            base = tl.sum(tl.where(w == r, nxt, 0), axis=0)
            pos = base + tl.cumsum(hit, axis=0).to(tl.int64) - 1
            sent = hit > 0
            tl.store(order_ptr + pos, r * stride + tok, mask=sent)
            tl.store(perm_ptr + pos, tok.to(tl.int64), mask=sent)
            nxt += tl.where(w == r, tl.sum(hit, axis=0).to(tl.int64), 0)
    size = stride * W
    total = tl.sum(counts, axis=0)
    fill = tl.zeros([CHUNK], dtype=tl.int64) + size
    for start in range(0, W * num_tokens, CHUNK):
        i = start + lane
        tl.store(order_ptr + i, fill, mask=(i >= total) & (i < size))


def plan(
    src: torch.Tensor,
    owner: torch.Tensor | None,
    mode: int,
    experts_per_rank: int,
    world_size: int,
    counts: torch.Tensor,
    order: torch.Tensor,
    perm: torch.Tensor,
) -> None:
    """Write the plan of the pairs of ``src`` (``[T, top_k]`` expert ids, or
    ranks with ``MODE_RANK``) into ``counts`` (``[world_size]``), ``order``
    and ``perm`` (``[world_size * T]``, int64, ``perm`` only up to the sum of
    the counts)."""
    num_tokens, top_k = src.shape
    if not src.is_contiguous():
        src = src.contiguous()
    table = src if owner is None else owner
    device = src.get_device()
    key = (device, src.dtype, table.dtype, top_k, world_size, experts_per_rank, mode)
    entry = _kernels.get(key)
    direct = entry is not None and entry[2] is not None and not _hooked()
    if direct and entry is not None:
        run, function, metadata, stream = entry[2]
        run(
            1,
            1,
            1,
            stream(device),
            function,
            metadata,
            None,
            None,
            None,
            src,
            table,
            counts,
            order,
            perm,
            num_tokens,
            *entry[0],
        )
    else:
        if entry is None:
            meta = (
                top_k,
                max(2, triton.next_power_of_2(top_k)),
                world_size,
                max(2, triton.next_power_of_2(world_size)),
                experts_per_rank,
                mode,
                _CHUNK,
            )
            entry = _kernels[key] = [meta, 0, None]
            logger.info(
                "p2p plan kernel: specialization %d (tokens %d, top_k %d, "
                "world %d, mode %d, ids %s)",
                len(_kernels),
                num_tokens,
                top_k,
                world_size,
                mode,
                src.dtype,
            )
        kernel = _plan_kernel[(1,)](
            src, table, counts, order, perm, num_tokens, *entry[0], num_warps=4
        )
        if kernel is None:  # TRITON_INTERPRET
            return
        if entry[2] is None and knobs is not None:
            entry[2] = (
                kernel.run,
                kernel.function,
                kernel.packed_metadata,
                triton.runtime.driver.active.get_current_stream,
            )
    if entry[1] < _CHECKED_CALLS:
        entry[1] += 1
        _check(src, owner, mode, experts_per_rank, world_size, counts, order, perm)
        logger.info(
            "p2p plan kernel: %s launch of specialization %d matches the torch "
            "plan (tokens %d)",
            "direct" if direct else "JIT",
            len(_kernels),
            num_tokens,
        )


def _hooked() -> bool:
    """Triton launch hooks are set: a chain of calls in newer Triton (empty:
    none), else a callable."""
    runtime = knobs.runtime
    return any(
        hook is not None and getattr(hook, "calls", True)
        for hook in (runtime.launch_enter_hook, runtime.launch_exit_hook)
    )


def _check(src, owner, mode, experts_per_rank, world_size, counts, order, perm):
    """Raise unless the kernel's plan equals ``P2pAll2AllEngine.begin_plan``'s
    torch plan (synchronizes; first calls only)."""
    ids = src.long()
    if mode == MODE_DIV:
        rank = torch.div(ids, experts_per_rank, rounding_mode="floor")
    elif mode == MODE_OWNER:
        rank = torch.where(ids >= 0, owner[ids.clamp(min=0)], -1)
    else:
        rank = ids
    num_tokens = src.shape[0]
    arange = torch.arange(world_size, device=src.device).view(world_size, 1, 1)
    dest = (rank.unsqueeze(0) == arange).any(dim=2)
    ref_counts = dest.sum(dim=1)
    size = world_size * num_tokens
    ref_order = torch.nonzero_static(dest.view(-1), size=size, fill_value=size)
    ref_order = ref_order.view(-1)
    sent = int(ref_counts.sum())
    if not (
        torch.equal(counts, ref_counts)
        and torch.equal(order, ref_order)
        and torch.equal(perm[:sent], ref_order[:sent] % num_tokens)
    ):
        raise RuntimeError("p2p plan kernel: the plan differs from the torch plan")
