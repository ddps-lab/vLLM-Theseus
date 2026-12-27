# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import asyncio
import itertools
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    """
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []

    # Create prefill clients
    for i, (host, port) in enumerate(global_args.prefiller_instances):
        prefiller_base_url = f"http://{host}:{port}/v1"
        app.state.prefill_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=prefiller_base_url,
                    # [theseus plan22] Drop idle connections before the
                    # server's keep-alive timeout (5 s) closes them: reusing
                    # one the server just closed fails with httpx.ReadError.
                    limits=httpx.Limits(
                        max_connections=None,
                        max_keepalive_connections=None,
                        keepalive_expiry=2.0,
                    ),
                ),
                "host": host,
                "port": port,
                "id": i,
            }
        )

    # Create decode clients
    for i, (host, port) in enumerate(global_args.decoder_instances):
        decoder_base_url = f"http://{host}:{port}/v1"
        app.state.decode_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=decoder_base_url,
                    # [theseus plan22] Drop idle connections before the
                    # server's keep-alive timeout (5 s) closes them: reusing
                    # one the server just closed fails with httpx.ReadError.
                    limits=httpx.Limits(
                        max_connections=None,
                        max_keepalive_connections=None,
                        keepalive_expiry=2.0,
                    ),
                ),
                "host": host,
                "port": port,
                "id": i,
            }
        )

    # Initialize round-robin iterators
    app.state.prefill_iterator = itertools.cycle(range(len(app.state.prefill_clients)))
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))

    print(
        f"Initialized {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients."
    )

    # [theseus plan22] The decisions of the decode nodes' paced KV pull.
    app.state.kv_reports = {}
    app.state.kv_report_counts = {}
    app.state.kv_reports_bad = 0
    app.state.kv_held = []
    app.state.kv_passed = 0
    app.state.kv_passed_done = 0
    transport = None
    if global_args.kv_pace_report_port:
        transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: _KvPaceReports(app.state),
            local_addr=(global_args.host, global_args.kv_pace_report_port),
        )
        print(f"kv pace reports on udp port {global_args.kv_pace_report_port}")

    yield

    if transport is not None:
        transport.close()
        _print_kv_pace(app.state, "at the end")

    # Shutdown: Close all clients
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()

    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


# Update FastAPI app initialization to use lifespan
app = FastAPI(lifespan=lifespan)


class _KvPaceReports(asyncio.DatagramProtocol):
    """[theseus plan22] One decision of a decode node's paced KV pull per
    datagram: ``<node> <pid> <step> <rule> <bytes of KV waiting>``.

    A process blocks its node while its last report is rule 4 (the KV due
    does not fit in the TPOT SLO even in the least accurate format), so that
    a node does not take new requests then."""

    def __init__(self, state) -> None:
        self.state = state

    def datagram_received(self, data: bytes, addr) -> None:
        state = self.state
        try:
            node, pid, step, rule, waiting = data.decode().split()
            rule_n, waiting_n, step_n = int(rule), int(waiting), int(step)
        except ValueError:
            state.kv_reports_bad += 1
            return
        reports = state.kv_reports.setdefault(node, {})
        before = reports.get(pid)
        blocked = rule_n == 4
        first = before[5] if before is not None else step_n
        reports[pid] = (
            rule_n,
            waiting_n,
            step_n,
            time.monotonic(),
            blocked,
            first,
        )
        state.kv_report_counts[node] = state.kv_report_counts.get(node, 0) + 1


def kv_pace_blocked(reports: dict, now: float, stale_s: float) -> bool:
    """[theseus plan22] Whether a node takes no new requests: one of its
    processes last reported rule 4, within ``stale_s``."""
    return any(entry[4] and now - entry[3] <= stale_s for entry in reports.values())


async def next_open_decode(app) -> tuple[dict, float, int]:
    """[theseus plan22] The next decode client in round-robin order whose
    node is not blocked, waiting while all are; the seconds waited and the
    blocked clients passed over on the way to it."""
    state = app.state
    stale_s = global_args.kv_pace_report_stale_ms / 1000
    start = time.monotonic()
    while True:
        now = time.monotonic()
        for passed in range(len(state.decode_clients)):
            client = state.decode_clients[next(state.decode_iterator)]
            reports = state.kv_reports.get(f"{client['host']}:{client['port']}", {})
            if not kv_pace_blocked(reports, now, stale_s):
                return client, now - start, passed
        await asyncio.sleep(0.001)


async def _passed_stream(state, request_id: str, stream):
    """[theseus plan22] The response of a request passed over a blocked
    node, noting when it has all been sent."""
    async for chunk in stream:
        yield chunk
    state.kv_passed_done += 1
    print(f"kv pace: request {request_id} done")


def _print_kv_pace(state, when: str) -> None:
    held = state.kv_held
    steps = {
        node: {pid: (entry[5], entry[2]) for pid, entry in reports.items()}
        for node, reports in state.kv_reports.items()
    }
    print(
        f"kv pace {when}: reports {state.kv_report_counts} (bad "
        f"{state.kv_reports_bad}), (first, last) step per process {steps}, "
        f"requests held "
        f"{len(held)}, held ms max {max(held, default=0.0) * 1e3:.1f}, "
        f"requests passed {state.kv_passed} (done {state.kv_passed_done})",
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8000)
    # Always use 127.0.0.1 as localhost binds to IPv6 which is blocked on CI
    parser.add_argument("--host", type=str, default="127.0.0.1")

    # For prefiller instances
    parser.add_argument(
        "--prefiller-hosts",
        "--prefiller-host",
        type=str,
        nargs="+",
        default=["localhost"],
    )
    parser.add_argument(
        "--prefiller-ports", "--prefiller-port", type=int, nargs="+", default=[8100]
    )

    # For decoder instances
    parser.add_argument(
        "--decoder-hosts", "--decoder-host", type=str, nargs="+", default=["localhost"]
    )
    parser.add_argument(
        "--decoder-ports", "--decoder-port", type=int, nargs="+", default=[8200]
    )
    # [theseus plan22] The decode nodes' paced KV pull decisions
    # (VLLM_NIXL_KV_PULL_PACE_REPORT): no new requests to a node while it
    # reports rule 4.
    parser.add_argument("--kv-pace-report-port", type=int, default=None)
    parser.add_argument("--kv-pace-report-stale-ms", type=float, default=200.0)
    # [theseus plan22] A client that keeps idle connections longer than this
    # (vllm bench: 60 s) can send a request on one the proxy is closing, which
    # fails with ServerDisconnectedError. 5 s is uvicorn's default.
    parser.add_argument("--keep-alive-s", type=int, default=5)
    # [theseus plan22] One JSON line per request: when it came in and from
    # which client port, when its prefill, first chunk and last chunk were
    # done, and how it ended.
    parser.add_argument("--request-log", type=str, default=None)

    args = parser.parse_args()

    # Validate and pair hosts with ports
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError(
            "Number of prefiller hosts must match number of prefiller ports"
        )

    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")

    # Create tuples of (host, port) for each service type
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))

    return args


def get_next_client(app, service_type: str):
    """
    Get the next client in round-robin fashion.

    Args:
        app: The FastAPI app instance
        service_type: Either 'prefill' or 'decode'

    Returns:
        The next client to use
    """
    if service_type == "prefill":
        client_idx = next(app.state.prefill_iterator)
        return app.state.prefill_clients[client_idx]
    elif service_type == "decode":
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    else:
        raise ValueError(f"Unknown service type: {service_type}")


async def send_request_to_service(
    client_info: dict, endpoint: str, req_data: dict, request_id: str
):
    """
    Send a request to a service using a client from the pool.
    """
    req_data = req_data.copy()
    req_data["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    # These args are not supported for P
    min_tokens = req_data.pop("min_tokens", None)
    min_completion_tokens = req_data.pop("min_completion_tokens", None)
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }

    response = await client_info["client"].post(
        endpoint, json=req_data, headers=headers
    )
    response.raise_for_status()

    # read/consume the response body to release the connection
    # otherwise, it would http.ReadError
    await response.aread()

    # Add back the min_tokens and min_completion_tokens so D can use them
    req_data["min_tokens"] = min_tokens
    req_data["min_completion_tokens"] = min_completion_tokens

    return response


async def stream_service_response(
    client_info: dict, endpoint: str, req_data: dict, request_id: str
):
    """
    Asynchronously stream response from a service using a client from the pool.
    """
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }

    async with client_info["client"].stream(
        "POST", endpoint, json=req_data, headers=headers
    ) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            yield chunk


def _log_request(entry: dict, status: str) -> None:
    """[theseus plan22] Append a request's line to ``--request-log``."""
    entry["end"] = time.time()
    entry["status"] = status
    with open(global_args.request_log, "a") as f:
        f.write(json.dumps(entry) + "\n")


async def _logged_stream(entry: dict, stream):
    """[theseus plan22] The response stream, its line written at the end."""
    status = "client gone"  # closed from outside unless a line below runs
    try:
        async for chunk in stream:
            entry.setdefault("first", time.time())
            yield chunk
        status = "ok"
    except Exception as e:
        status = type(e).__name__
        raise
    finally:
        _log_request(entry, status)


async def _handle_completions(api: str, request: Request):
    # [theseus plan22] The request's line in --request-log.
    entry = None
    if global_args.request_log:
        port = request.client.port if request.client else None
        entry = {"start": time.time(), "client_port": port}
    try:
        # [theseus plan21] The request's TTFT starts here.
        start = time.monotonic()
        req_data = await request.json()
        request_id = str(uuid.uuid4())
        if entry is not None:
            entry["id"] = request_id

        # [theseus plan22] With the decode nodes' reports, the decode node is
        # picked first and the request waits here while all are blocked.
        decode_client_info = None
        passed = 0
        if global_args.kv_pace_report_port:
            decode_client_info, held, passed = await next_open_decode(request.app)
            if held > 0.001:
                request.app.state.kv_held.append(held)
                print(f"kv pace: request {request_id} held {held * 1e3:.1f} ms")
            if passed:
                request.app.state.kv_passed += 1
                print(
                    f"kv pace: request {request_id} passed {passed} blocked "
                    f"nodes to {decode_client_info['host']}:"
                    f"{decode_client_info['port']}"
                )

        # Get the next prefill client in round-robin fashion
        prefill_client_info = get_next_client(request.app, "prefill")

        # Send request to prefill service
        response = await send_request_to_service(
            prefill_client_info, api, req_data, request_id
        )

        # Extract the needed fields
        response_json = response.json()
        await response.aclose()  # CRITICAL: Release connection back to pool
        kv_transfer_params = response_json.get("kv_transfer_params", {})
        if kv_transfer_params:
            # [theseus plan21] Time spent before the decode, for the paced
            # pull's TTFT deadline (one clock: no clock sync between nodes).
            kv_transfer_params["ttft_elapsed_s"] = time.monotonic() - start
            req_data["kv_transfer_params"] = kv_transfer_params

        # Get the next decode client in round-robin fashion
        if decode_client_info is None:
            decode_client_info = get_next_client(request.app, "decode")

        logger.debug("Using %s %s", prefill_client_info, decode_client_info)
        if entry is not None:
            entry["prefill_done"] = time.time()
            entry["prefill"] = prefill_client_info["host"]
            entry["decode"] = decode_client_info["host"]

        # Stream response from decode service
        async def generate_stream():
            async for chunk in stream_service_response(
                decode_client_info, api, req_data, request_id=request_id
            ):
                yield chunk

        stream = generate_stream()
        if passed:
            stream = _passed_stream(request.app.state, request_id, stream)
        if entry is not None:
            stream = _logged_stream(entry, stream)
        return StreamingResponse(stream, media_type="application/json")

    except Exception as e:
        import sys
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        if entry is not None:
            _log_request(entry, type(e).__name__)
        raise


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck():
    """Simple endpoint to check if the server is running."""
    return {
        "status": "ok",
        "prefill_instances": len(app.state.prefill_clients),
        "decode_instances": len(app.state.decode_clients),
    }


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(
        app,
        host=global_args.host,
        port=global_args.port,
        timeout_keep_alive=global_args.keep_alive_s,
    )
