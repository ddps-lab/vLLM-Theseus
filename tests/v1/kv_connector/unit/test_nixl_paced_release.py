# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[theseus plan22] The paced pull (VLLM_NIXL_KV_PULL_PACE) reads a request's
KV in pieces, each a READ of its own. NIXL sends a READ's notification once
that READ is complete, and READs on different UCX workers (endpoints) may
complete in any order, so the producer's release must not ride on any one
piece: D sends it once every piece of the request is done."""

import time
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    base_worker as base_worker_mod,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    compute_nixl_compatibility_hash,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    TransferTopology,
)

from .utils import create_vllm_config, make_kv_cache_config

pytestmark = pytest.mark.cpu_test

P_ENGINE = "p-engine"
RELEASE = b"p-req:1"


class _Agent:
    """Fake NIXL agent with NIXL's notification rule: a READ's notification
    goes out when that READ is seen complete (``check_xfer_state``), whatever
    the other READs do; ``send_notif`` goes out at once. Each notification is
    kept with the READs still in flight when it went out."""

    AGENT_METADATA = b"fake_agent_metadata"

    def __init__(self, agent_name: str, *args, **kwargs):
        self.reads: list[tuple[int, bytes]] = []
        self.posted: list[int] = []
        self.done: set[int] = set()
        self.delivered: list[tuple[bytes, frozenset[int]]] = []
        self._notif: dict[int, bytes] = {}

    def _deliver(self, msg: bytes) -> None:
        flying = frozenset(h for h in self.posted if h not in self.done)
        self.delivered.append((msg, flying))

    def get_reg_descs(self, caches_data, memory_type: str) -> list:
        return [str(uuid.uuid4()) for _ in caches_data]

    def register_memory(self, descs, backends) -> None:
        pass

    def deregister_memory(self, descs) -> None:
        pass

    def get_xfer_descs(self, blocks_data, memory_type: str) -> list:
        return [str(uuid.uuid4()) for _ in blocks_data]

    def prep_xfer_dlist(self, agent_name: str, descs: list) -> int:
        return uuid.uuid4().int

    def get_agent_metadata(self) -> bytes:
        return self.AGENT_METADATA

    def add_remote_agent(self, agent_metadata: bytes) -> str:
        return "remote_agent"

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        return {}

    def check_xfer_state(self, handle: int) -> str:
        if handle not in self.done:
            return "PROC"
        if msg := self._notif.pop(handle, b""):
            self._deliver(msg)
        return "DONE"

    def release_xfer_handle(self, handle: int) -> None:
        pass

    def release_dlist_handle(self, handle: int) -> None:
        pass

    def remove_remote_agent(self, agent: str) -> None:
        pass

    def send_notif(self, agent_name: str, notif_msg: bytes) -> None:
        self._deliver(notif_msg)

    def make_prepped_xfer(
        self,
        xfer_type,
        local_xfer_side_handle,
        local_block_descs_ids,
        remote_xfer_side_handle,
        remote_block_descs_ids,
        notif_msg=None,
    ) -> int:
        handle = uuid.uuid4().int
        self.reads.append((handle, notif_msg or b""))
        self._notif[handle] = notif_msg or b""
        return handle

    def transfer(self, handle: int) -> str:
        self.posted.append(handle)
        return "PROC"

    def get_xfer_telemetry(self, handle: int) -> SimpleNamespace:
        return SimpleNamespace(
            startTime=0, postDuration=0, xferDuration=0, totalBytes=0, descCount=0
        )


class _Worker(NixlConnectorWorker):
    """A worker whose handshake with any engine succeeds at once (no zmq)."""

    def __init__(self, *args, **kwargs):
        kv_cache_config = make_kv_cache_config(block_size=16, num_blocks=64)
        super().__init__(*args, kv_cache_config=kv_cache_config, **kwargs)
        self.kv_cache_layout = "HND"
        self.src_xfer_handles_by_block_size = {self.block_size: 1}
        shape = self.attn_backends[0].get_kv_cache_shape(
            num_blocks=1, block_size=16, num_kv_heads=1, head_size=1
        )
        self.transfer_topo = TransferTopology(
            tp_rank=self.tp_rank,
            tp_size=self.world_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            is_mamba=False,
            total_num_kv_heads=self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
            tensor_shape=shape,
        )
        self.compat_hash = compute_nixl_compatibility_hash(
            self.vllm_config, self.backend_name, self.transfer_topo.cross_layers_blocks
        )

    def _nixl_handshake(
        self,
        host,
        port,
        remote_tp_size,
        expected_engine_id,
        remote_pp_size=1,
        notif_agents_only=False,
    ):
        slot = 4096
        self.slot_size_per_layer = [slot]
        self.block_len_per_layer = [slot * self.block_size]
        self.num_blocks = 64
        self.num_regions = 1
        self.dst_num_blocks[self.engine_id] = self.num_blocks
        name = self.add_remote_agent(
            NixlAgentMetadata(
                engine_id=expected_engine_id,
                agent_metadata=_Agent.AGENT_METADATA,
                kv_caches_base_addr=[0],
                device_id=0,
                num_blocks=64,
                block_lens=list(self.block_len_per_layer),
                kv_cache_layout="HND",
                block_size=self.block_size,
                ssm_sizes=(0, 0),
                attn_backend_name=self.backend_name,
                physical_blocks_per_logical_kv_block=1,
            ),
            remote_tp_rank=0,
            remote_tp_size=remote_tp_size,
        )
        return {(0, 0): name}, 0.0


def _worker() -> _Worker:
    from vllm.platforms import current_platform

    vllm_config = create_vllm_config(kv_role="kv_consumer")
    if current_platform.device_type == "cpu":
        vllm_config.kv_transfer_config.kv_buffer_device = "cpu"
    return _Worker(vllm_config, vllm_config.kv_transfer_config.engine_id)


def _until(cond, timeout: float = 5.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


@pytest.fixture
def cpu_dist(tmp_path, monkeypatch):
    """A one-rank process group on the CPU (gloo) and a current config; a
    machine without a GPU platform counts as a CPU one."""
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform

    if not current_platform.device_type:
        monkeypatch.setattr(current_platform, "device_type", "cpu")
        # The CPU worker would pin the process to one core per NUMA node.
        monkeypatch.setattr(
            current_platform, "discover_numa_topology", lambda: [], raising=False
        )
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

        monkeypatch.setattr(
            base_worker_mod,
            "get_current_attn_backends",
            lambda *args, **kwargs: [FlashAttentionBackend],
        )
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    with set_current_vllm_config(create_vllm_config()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path / 'dist'}",
            local_rank=0,
            backend="gloo",
        )
        initialize_model_parallel(1, 1)
        yield
    cleanup_dist_env_and_memory()


def _two_pieces(worker: _Worker) -> tuple[int, int]:
    """Has the pacer post a 4-block request's READ as two pieces (2 + 2
    blocks); returns their handles, first piece first."""
    agent = worker.nixl_wrapper
    meta = NixlConnectorMetadata()
    meta.add_new_req_to_recv(
        request_id="d-req",
        local_block_ids=([1, 2, 3, 4],),
        kv_transfer_params=dict(
            remote_block_ids=([11, 12, 13, 14],),
            remote_engine_id=P_ENGINE,
            remote_request_id="p-req",
            remote_host="p-host",
            remote_port=5601,
            tp_size=1,
        ),
    )
    worker.start_load_kv(meta)
    pacer = worker._pacer
    assert pacer is not None
    _until(lambda: worker.start_load_kv(NixlConnectorMetadata()) or pacer._reads)
    (read,) = pacer._reads
    assert read.total_bytes > 0
    half = read.total_bytes // 2
    with pacer.lock:
        assert pacer._post(half, capped=False) == half
        assert pacer._post(read.total_bytes, capped=False) == half
    assert not pacer.pending("d-req")
    first, last = agent.posted
    return first, last


@pytest.fixture
def paced(monkeypatch):
    monkeypatch.setenv("VLLM_NIXL_KV_PULL_PACE", "fixed:1")


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    _Agent,
)
def test_release_after_every_piece_when_the_last_ends_first(paced, cpu_dist):
    worker = _worker()
    agent = worker.nixl_wrapper
    first, last = _two_pieces(worker)

    # The last piece is complete, the first still reading: P must not be told
    # it can free the blocks.
    agent.done.add(last)
    _, recving = worker.get_finished()
    assert "d-req" not in recving
    assert agent.delivered == []

    agent.done.add(first)
    _, recving = worker.get_finished()
    assert recving == {"d-req"}
    # One release, with nothing of the request in flight, and no READ
    # carrying it.
    assert agent.delivered == [(RELEASE, frozenset())]
    assert [msg for _, msg in agent.reads] == [b"", b""]

    # Nothing more for the request.
    worker.get_finished()
    assert agent.delivered == [(RELEASE, frozenset())]


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    _Agent,
)
def test_release_once_when_pieces_end_in_order(paced, cpu_dist):
    worker = _worker()
    agent = worker.nixl_wrapper
    first, last = _two_pieces(worker)

    agent.done.add(first)
    _, recving = worker.get_finished()
    assert "d-req" not in recving
    agent.done.add(last)
    _, recving = worker.get_finished()
    assert recving == {"d-req"}
    assert agent.delivered == [(RELEASE, frozenset())]


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    _Agent,
)
def test_failed_piece_sends_no_release(paced, cpu_dist):
    """A request whose READ failed is failed as before; P frees its blocks
    when their lease ends."""
    worker = _worker()
    agent = worker.nixl_wrapper
    first, last = _two_pieces(worker)

    agent.done.add(last)
    real = agent.check_xfer_state
    agent.check_xfer_state = lambda h: "ERR" if h == first else real(h)
    _, recving = worker.get_finished()
    assert recving == {"d-req"}
    assert all(msg != RELEASE for msg, _ in agent.delivered)


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    _Agent,
)
def test_unpaced_read_carries_the_release(monkeypatch, cpu_dist):
    """Without the pacer the request is one READ, which carries the release
    as before."""
    monkeypatch.delenv("VLLM_NIXL_KV_PULL_PACE", raising=False)
    worker = _worker()
    assert worker._pacer is None
    agent = worker.nixl_wrapper
    meta = NixlConnectorMetadata()
    meta.add_new_req_to_recv(
        request_id="d-req",
        local_block_ids=([1, 2, 3, 4],),
        kv_transfer_params=dict(
            remote_block_ids=([11, 12, 13, 14],),
            remote_engine_id=P_ENGINE,
            remote_request_id="p-req",
            remote_host="p-host",
            remote_port=5601,
            tp_size=1,
        ),
    )
    worker.start_load_kv(meta)
    _until(lambda: worker.start_load_kv(NixlConnectorMetadata()) or agent.reads)
    assert [msg for _, msg in agent.reads] == [RELEASE]
    agent.done.add(agent.posted[0])
    _, recving = worker.get_finished()
    assert recving == {"d-req"}
    assert agent.delivered == [(RELEASE, frozenset())]
