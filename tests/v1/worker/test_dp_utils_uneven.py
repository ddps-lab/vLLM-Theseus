# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_DP_UNEVEN_UBATCH: the DP ranks microbatch without being padded to the
largest rank (vllm/v1/worker/dp_utils.py)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker import dp_utils
from vllm.v1.worker.ubatch_utils import maybe_create_ubatch_slices


def _tensor(tokens, wants, can, cudagraph=None):
    n = len(tokens)
    t = torch.zeros(5, n, dtype=torch.int32)
    t[0] = torch.tensor(tokens)
    t[1] = torch.tensor(tokens)
    t[2] = torch.tensor(wants)
    t[3] = torch.tensor(cudagraph or [0] * n)
    t[4] = torch.tensor(can)
    return t


def _sync(monkeypatch, tensor, num_ubatches, uneven):
    monkeypatch.setattr(dp_utils, "_UNEVEN_UBATCH", uneven)
    monkeypatch.setattr(dp_utils, "_run_ar", lambda **kwargs: tensor.clone())
    config = SimpleNamespace(num_ubatches=num_ubatches)
    should, after, mode = dp_utils._synchronize_dp_ranks(
        int(tensor[0][0]),
        int(tensor[1][0]),
        bool(tensor[2][0]),
        int(tensor[3][0]),
        config,
        can_ubatch=bool(tensor[4][0]),
    )
    return should, after.tolist(), mode


@pytest.mark.parametrize("num_ubatches", [2, 3])
def test_upstream_rule_is_unchanged(monkeypatch, num_ubatches):
    """With the setting off the fifth row is ignored: equal ranks microbatch
    and are padded to the largest, a much smaller rank makes all ranks give up."""
    equal = _tensor([256, 250], [1, 1], [1, 1])
    assert _sync(monkeypatch, equal, num_ubatches, False) == (True, [256, 256], 0)
    lopsided = _tensor([256, 30], [1, 1], [1, 1])
    assert _sync(monkeypatch, lopsided, num_ubatches, False) == (False, [256, 30], 0)
    one_refuses = _tensor([256, 250], [1, 0], [1, 1])
    assert _sync(monkeypatch, one_refuses, num_ubatches, False) == (
        False,
        [256, 250],
        0,
    )


@pytest.mark.parametrize("num_ubatches", [2, 3])
def test_uneven_ranks_microbatch_without_padding(monkeypatch, num_ubatches):
    lopsided = _tensor([256, 30], [1, 1], [1, 1])
    assert _sync(monkeypatch, lopsided, num_ubatches, True) == (True, [256, 30], 0)
    # One rank passing its threshold is enough when every rank can split.
    idle = _tensor([256, num_ubatches], [1, 0], [1, 1])
    assert _sync(monkeypatch, idle, num_ubatches, True) == (
        True,
        [256, num_ubatches],
        0,
    )
    # A rank that cannot give every microbatch a token keeps all ranks whole.
    too_few = _tensor([256, num_ubatches - 1], [1, 0], [1, 0])
    assert _sync(monkeypatch, too_few, num_ubatches, True) == (
        False,
        [256, num_ubatches - 1],
        0,
    )
    # No rank passes its threshold.
    nobody = _tensor([8, 8], [0, 0], [1, 1])
    assert _sync(monkeypatch, nobody, num_ubatches, True) == (False, [8, 8], 0)


def test_cudagraph_steps_keep_the_upstream_rule(monkeypatch):
    """With a cudagraph mode synced across ranks the ranks are still padded."""
    lopsided = _tensor([256, 30], [1, 1], [1, 1], cudagraph=[2, 2])
    assert _sync(monkeypatch, lopsided, 2, True) == (False, [256, 256], 2)
    equal = _tensor([256, 250], [1, 1], [1, 1], cudagraph=[2, 2])
    assert _sync(monkeypatch, equal, 2, True) == (True, [256, 256], 2)


@pytest.mark.parametrize("num_ubatches", [2, 3])
def test_own_token_split_leaves_no_empty_microbatch(num_ubatches):
    """Splitting a rank's own count gives every microbatch a real token as
    soon as the rank has one per microbatch, whatever the request lengths."""
    rng = np.random.default_rng(0)
    for total in range(num_ubatches, 80):
        for _ in range(5):
            num_cuts = min(total - 1, int(rng.integers(0, 6)))
            cuts = sorted(
                rng.choice(np.arange(1, total), size=num_cuts, replace=False).tolist()
            )
            lens = np.diff([0, *cuts, total]).astype(np.int32)
            slices, padded = maybe_create_ubatch_slices(
                True, lens, total, len(lens), num_ubatches
            )
            assert slices is not None and len(slices) == num_ubatches
            sizes = [s.token_slice.stop - s.token_slice.start for s in slices]
            assert sum(sizes) == total and min(sizes) >= 1
            assert max(sizes) - min(sizes) <= num_ubatches - 1
            assert [s.token_slice for s in padded] == [s.token_slice for s in slices]
            for s in slices:
                assert s.request_slice.stop > s.request_slice.start


def test_can_ubatch_bit_follows_the_rank(monkeypatch):
    seen = {}

    def fake_sync(unpadded, padded, attempt, mode, config, can_ubatch=False):
        seen["can"] = can_ubatch
        return False, torch.tensor([padded, padded]), mode

    monkeypatch.setattr(dp_utils, "_synchronize_dp_ranks", fake_sync)
    monkeypatch.setattr(dp_utils, "check_ubatch_thresholds", lambda *a, **k: True)
    config = SimpleNamespace(data_parallel_size=2, use_ubatching=True, num_ubatches=3)
    for tokens, allow, expect in [(3, True, True), (2, True, False), (9, False, False)]:
        dp_utils.coordinate_batch_across_dp(tokens, allow, config, uniform_decode=True)
        assert seen["can"] is expect
    config.use_ubatching = False
    dp_utils.coordinate_batch_across_dp(9, True, config, uniform_decode=True)
    assert seen["can"] is False
