# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused kernels of the P2P all-to-all plan, packing and combine
(``VLLM_P2P_FUSED_PLAN``).

The plan of one dispatch (``P2pAll2AllEngine.begin_plan`` with experts placed
contiguously), the packing of the rows to send and the sum of the returned
partials are a dozen small torch ops per MoE layer and micro-batch, each
launched by the CPU. The kernels here do each step in one launch and give the
same values:

* ``plan``: per destination rank the tokens that visit it (a token visits a
  rank at most once), their count, and the destination-major order
  ``r * T + t`` padded with ``world * T`` (what ``nonzero_static`` returns),
  the token index of every packed row (``order % T``) and, for the combine,
  the packed row of every (rank, token) pair (-1 for none).
* ``pack_rows``: the rows of up to three tensors gathered by ``perm`` in one
  launch (``index_select`` per tensor).
* ``combine``: ``out[t] = sum_r back[inv[r, t]]`` accumulated in fp32 in rank
  order and cast once. ``index_add_`` adds in no fixed order, which gives the
  same value with at most two contributions per token.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_tokens"])
def _plan_kernel(
    ids_ptr,
    ids_stride,
    num_tokens,
    top_k,
    num_local_experts,
    counts_ptr,
    order_ptr,
    perm_ptr,
    inv_ptr,
    WORLD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    t = tl.arange(0, BLOCK_T)
    k = tl.arange(0, BLOCK_K)
    t_ok = t < num_tokens
    ids = tl.load(
        ids_ptr + t[:, None] * ids_stride + k[None, :],
        mask=t_ok[:, None] & (k[None, :] < top_k),
        other=-1,
    )
    # Padding ids (< 0) belong to no rank.
    rank = tl.where(ids >= 0, ids // num_local_experts, -1)
    base = 0
    for r in tl.static_range(WORLD):
        hit = tl.max(tl.where(rank == r, 1, 0), axis=1)
        hit = tl.where(t_ok, hit, 0)
        count = tl.sum(hit, axis=0)
        tl.store(counts_ptr + r, count.to(tl.int64))
        pos = base + tl.cumsum(hit, axis=0) - hit
        visit = hit > 0
        tl.store(order_ptr + pos, (r * num_tokens + t).to(tl.int64), mask=visit)
        tl.store(perm_ptr + pos, t.to(tl.int64), mask=visit)
        tl.store(
            inv_ptr + r * num_tokens + t,
            tl.where(visit, pos, -1).to(tl.int32),
            mask=t_ok,
        )
        base += count
    for r in tl.static_range(WORLD):
        flat = r * num_tokens + t
        tl.store(
            order_ptr + flat,
            tl.full([BLOCK_T], WORLD, tl.int64) * num_tokens,
            mask=t_ok & (flat >= base),
        )


def plan(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    world_size: int,
    counts: torch.Tensor,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fill ``counts`` (int64, ``[world_size]``) and return ``(order, perm,
    inv)``: ``order`` and ``perm`` int64 of length ``world_size * T`` (only
    the first ``sum(counts)`` entries of ``perm`` are set), ``inv`` int32
    ``[world_size, T]``. The block covers ``max_tokens`` tokens whatever T,
    so serving compiles the kernel once."""
    num_tokens, top_k = topk_ids.shape
    flat = world_size * num_tokens
    out = torch.empty(2 * flat, dtype=torch.int64, device=topk_ids.device)
    order, perm = out[:flat], out[flat:]
    inv = torch.empty(
        (world_size, num_tokens), dtype=torch.int32, device=topk_ids.device
    )
    _plan_kernel[(1,)](
        topk_ids,
        topk_ids.stride(0),
        num_tokens,
        top_k,
        num_local_experts,
        counts,
        order,
        perm,
        inv,
        WORLD=world_size,
        BLOCK_T=triton.next_power_of_2(max(max_tokens, num_tokens)),
        BLOCK_K=triton.next_power_of_2(top_k),
    )
    return order, perm, inv


@triton.jit
def _pack_kernel(
    perm_ptr,
    src0_ptr,
    src0_stride,
    dst0_ptr,
    dst0_stride,
    width0,
    src1_ptr,
    src1_stride,
    dst1_ptr,
    dst1_stride,
    width1,
    src2_ptr,
    src2_stride,
    dst2_ptr,
    dst2_stride,
    width2,
    NUM: tl.constexpr,
    BLOCK0: tl.constexpr,
    BLOCK1: tl.constexpr,
    BLOCK2: tl.constexpr,
):
    row = tl.program_id(0)
    t = tl.load(perm_ptr + row)
    for c0 in range(0, width0, BLOCK0):
        c = c0 + tl.arange(0, BLOCK0)
        v = tl.load(src0_ptr + t * src0_stride + c, mask=c < width0)
        tl.store(dst0_ptr + row * dst0_stride + c, v, mask=c < width0)
    if NUM > 1:
        c = tl.arange(0, BLOCK1)
        v = tl.load(src1_ptr + t * src1_stride + c, mask=c < width1)
        tl.store(dst1_ptr + row * dst1_stride + c, v, mask=c < width1)
    if NUM > 2:
        c = tl.arange(0, BLOCK2)
        v = tl.load(src2_ptr + t * src2_stride + c, mask=c < width2)
        tl.store(dst2_ptr + row * dst2_stride + c, v, mask=c < width2)


_PACK_ROW_BLOCK = 1024


def pack_rows(
    perm: torch.Tensor, srcs: list[torch.Tensor], dsts: list[torch.Tensor]
) -> None:
    """``torch.index_select(src, 0, perm, out=dst)`` for up to three 2-D
    tensors with unit stride along the row, in one launch. The first tensor
    may be wide (hidden states); the others must fit one block (ids,
    weights)."""
    num = len(srcs)
    if not 1 <= num <= 3 or len(dsts) != num:
        raise ValueError("pack_rows takes one to three source/destination pairs")
    rows = perm.shape[0]
    if rows == 0:
        return
    args: list = []
    blocks = []
    for i in range(3):
        src, dst = (srcs[i], dsts[i]) if i < num else (srcs[0], dsts[0])
        args += [src, src.stride(0), dst, dst.stride(0), src.shape[1]]
        width = triton.next_power_of_2(src.shape[1])
        blocks.append(min(width, _PACK_ROW_BLOCK) if i == 0 else width)
    _pack_kernel[(rows,)](
        perm,
        *args,
        NUM=num,
        BLOCK0=blocks[0],
        BLOCK1=blocks[1],
        BLOCK2=blocks[2],
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _combine_kernel(
    back_ptr,
    back_stride,
    inv_ptr,
    num_tokens,
    out_ptr,
    out_stride,
    width,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    c_ok = c < width
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for r in tl.static_range(WORLD):
        row = tl.load(inv_ptr + r * num_tokens + t)
        if row >= 0:
            v = tl.load(back_ptr + row * back_stride + c, mask=c_ok, other=0.0)
            acc += v.to(tl.float32)
    tl.store(
        out_ptr + t * out_stride + c,
        # torch rounds to nearest even when it casts the fp32 sum.
        acc.to(out_ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=c_ok,
    )


_COMBINE_BLOCK = 1024


def combine(back: torch.Tensor, inv: torch.Tensor, out: torch.Tensor) -> None:
    """``out[t] = sum_r back[inv[r, t]]`` (rows with ``inv < 0`` skipped),
    accumulated in fp32 in rank order and cast to ``out.dtype`` once."""
    world_size, num_tokens = inv.shape
    if num_tokens == 0:
        return
    width = out[0].numel()
    block = min(triton.next_power_of_2(width), _COMBINE_BLOCK)
    _combine_kernel[(num_tokens, triton.cdiv(width, block))](
        back,
        back.stride(0),
        inv,
        num_tokens,
        out,
        out.stride(0),
        width,
        WORLD=world_size,
        BLOCK=block,
    )
