# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts for actual PCP routing/bootstrap and connector method bodies.

Source extraction avoids importing torch/vLLM or starting devices/services.
Only external HTTP, serialization and transport boundaries use stand-ins;
these tests do not validate live RDMA or multi-GPU cache contents.
"""

from __future__ import annotations

import ast
import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import IntEnum
import json
import logging
import os
from pathlib import Path
import runpy
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from pydantic import BaseModel, TypeAdapter


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "vllm_hcu/distributed/kv_transfer/kv_connector/v1/mooncake"
SWITCH = "VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER"


class HTTPException(Exception):
    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code = status_code


class RegisterWorkerPayload(BaseModel):
    engine_id: str
    dp_rank: int
    tp_rank: int
    pp_rank: int
    addr: str


@dataclass
class EngineEntry:
    engine_id: str
    worker_addr: dict[int, dict[int, str]]


class _App:
    def __init__(self):
        self.routes = {}

    def get(self, path, **kwargs):
        self.routes[path] = kwargs
        return lambda method: method

    post = get


class BootstrapBase:
    def __init__(self, *_):
        self.workers = {}
        self.app = _App()
        self._register_routes()

    def _register_routes(self):
        pass

    def start(self):
        pass


def _compile(nodes, namespace, filename):
    nodes.insert(0, ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    ))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 str(filename), "exec"), namespace)


def load_routing():
    path = SOURCE / "pcp_request_sender.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if not (
        isinstance(n, ast.ImportFrom) and n.module and
        (n.module == "fastapi" or n.module.startswith("vllm."))
    )]
    module = ModuleType("_pcp_request_routing_unit")
    sys.modules[module.__name__] = module
    module.__dict__.update(
        HTTPException=HTTPException, EngineEntry=EngineEntry,
        RegisterWorkerPayload=RegisterWorkerPayload, MooncakeBootstrapServer=BootstrapBase,
    )
    _compile(nodes, module.__dict__, path)
    return module


class _Struct:
    def __init_subclass__(cls, **kwargs):
        dataclass(cls)


def load_connector(routing):
    path = SOURCE / "mooncake_connector.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        "PullReqMeta", "SendBlockMeta", "MooncakeConnectorMetadata",
        "MooncakeXferMetadata", "MooncakeXferResponse", "MooncakeXferResponseStatus",
        "_pcp_kv_replica_coord", "should_launch_bootstrap_server",
        "get_mooncake_bootstrap_addr",
    }
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    worker = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                  and n.name == "MooncakeConnectorWorker")
    methods = {
        "__init__", "register_worker_with_bootstrap", "send_kv_to_decode",
        "resolve_need_send", "record_send_reqs", "_is_canonical_pcp_kv_replica",
        "_listens_for_pcp_sends", "_owns_pcp_send", "_record_pcp_request_sends",
        "_complete_noncanonical_pcp_sends", "start_load_kv", "receive_kv",
        "_receive_kv_from_pcp_senders", "process_pulling_result", "_fail_pull_metas",
        "_connect_to_prefiller_bootstrap", "handle_new_engine_id", "_start_load_kv",
        "fetch_finished_sending_reqs",
        "_bind_sender_thread_device",
    }
    selected = [n for n in worker.body if getattr(n, "name", None) in methods]
    assert len(selected) == len(methods)
    nodes.append(ast.ClassDef(name="Worker", bases=[], keywords=[],
                              body=selected, decorator_list=[]))
    module = ModuleType("_pcp_request_connector_unit")
    sys.modules[module.__name__] = module
    module.__dict__.update(
        asyncio=asyncio, defaultdict=defaultdict, dataclass=dataclass,
        IntEnum=IntEnum, time=time, logger=logging.getLogger(module.__name__),
        msgspec=SimpleNamespace(Struct=_Struct, field=field), KVConnectorMetadata=object,
        pcp_sender_rank=routing.pcp_sender_rank,
        parse_pcp_sender_topology=routing.parse_pcp_sender_topology,
        PcpMooncakeBootstrapServer=routing.PcpMooncakeBootstrapServer,
        PcpRegisterWorkerPayload=routing.PcpRegisterWorkerPayload,
        MooncakeBootstrapServer=BootstrapBase, RegisterWorkerPayload=RegisterWorkerPayload,
        envs=SimpleNamespace(VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1),
        log_ttft_event=lambda *args, **kwargs: None,
        _validate_phase1_metadata=lambda **kwargs: None,
        _align_transfer_regions=lambda local, remote: (local, remote, None),
        _validate_asymmetric_region_lengths=lambda **kwargs: None,
    )
    _compile(nodes, module.__dict__, path)
    return module


def entry(pcp=4, tp=2, pp=2, engine="prefill"):
    workers = {
        str(c): {
            str(t): {str(p): f"tcp://pcp{c}-tp{t}-pp{p}:1234" for p in range(pp)}
            for t in range(tp)
        } for c in range(pcp)
    }
    return dict(engine_id=engine, pcp_request_sender=True, pcp_size=pcp,
                tp_size=tp, pp_size=pp, worker_addr=workers["0"],
                pcp_worker_addr=workers)


class PcpRequestSenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_routing()
        cls.m = load_connector(cls.r)
        cls.m.logger.setLevel(logging.CRITICAL)

    def worker(self, rank=0, size=4, enabled=True):
        w = object.__new__(self.m.Worker)
        w._pcp_request_sender = enabled
        w.pcp_rank, w.pcp_size = rank, size
        w.tp_rank, w.tp_size = 0, 1
        w.pp_rank, w.pp_size = 0, 1
        w.is_kv_producer, w.is_kv_consumer = True, False
        w.reqs_need_send = {}
        w.finished_sending_reqs = set()
        w.finished_recving_reqs = set()
        w._remote_agents, w._remote_pcp_senders, w._tp_size = {}, {}, {}
        w._pending_bootstrap_queries = {}
        w.transfer_topo = SimpleNamespace(handshake_target_ranks=lambda size: list(range(size)))
        return w

    def ids(self, size=4):
        result = {}
        for i in range(1000):
            tid = f"xfer-{i}"
            result.setdefault(self.r.pcp_sender_rank(tid, size), tid)
            if len(result) == size:
                return result
        self.fail("routing did not reach every PCP rank")

    def pull(self, tid):
        return self.m.PullReqMeta("d-" + tid, tid, [[3]], "prefill", "http://p:1")

    def test_switch_defaults_off_and_accepts_explicit_values(self):
        read = runpy.run_path(str(ROOT / "vllm_hcu/platforms/envs.py"))["__getattr__"]
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(read(SWITCH))
            for raw, expected in [("0", False), ("false", False), ("", False),
                                  ("1", True), ("TRUE", True), (" true ", True)]:
                os.environ[SWITCH] = raw
                self.assertEqual(read(SWITCH), expected)

    def test_hash_is_stable_and_rejects_missing_coordination_id(self):
        # A fixed value protects the producer/consumer wire policy.
        self.assertEqual(self.r.pcp_sender_rank("abc", 16), 8)
        self.assertEqual(self.r.pcp_sender_rank("abc", 1), 0)
        for tid, size in [("", 16), (None, 16), ("abc", 0)]:
            with self.assertRaises(ValueError):
                self.r.pcp_sender_rank(tid, size)

    def test_exactly_one_owner_per_tp_group_and_request(self):
        for size in (1, 2, 16):
            for tid in self.ids(size).values():
                owners = [rank for rank in range(size)
                          if self.worker(rank, size)._owns_pcp_send(tid)]
                self.assertEqual(owners, [self.r.pcp_sender_rank(tid, size)])

    def test_disabled_ownership_and_listener_remain_rank_zero(self):
        for size in (1, 2, 16):
            for rank in range(size):
                w = self.worker(rank, size, enabled=False)
                self.assertEqual(w._owns_pcp_send("any"), rank == 0)
                self.assertEqual(w._listens_for_pcp_sends(), rank == 0)
                w._pcp_request_sender = True
                self.assertTrue(w._listens_for_pcp_sends())

    def test_real_constructor_enables_only_opted_in_multi_rank_producers(self):
        class Engine:
            def initialize(self, *args): return 0
            def get_rpc_port(self): return 1234
        class Thread:
            def __init__(self, **kwargs): pass
            def start(self): pass
        class Context:
            def term(self): pass
        group = SimpleNamespace(rank=0, rank_in_group=0, is_first_rank=True)
        deps = dict(
            TransferEngine=Engine, ThreadPoolExecutor=ThreadPoolExecutor,
            torch=SimpleNamespace(accelerator=SimpleNamespace(current_device_index=lambda: 0)),
            current_platform=SimpleNamespace(set_device=lambda device: None),
            _validate_phase1_kv_cache_config=lambda *args: None,
            get_ip=lambda: "127.0.0.1", get_tensor_model_parallel_rank=lambda: 0,
            get_tensor_model_parallel_world_size=lambda: 2, get_pcp_group=lambda: group,
            get_pp_group=lambda: SimpleNamespace(rank_in_group=0),
            threading=SimpleNamespace(Thread=Thread), _async_loop=lambda *args: None,
            MooncakeKVConnectorStats=lambda: object(), get_current_attn_backends=lambda config: [],
            get_kv_cache_layout=lambda: "HND", TransferTopology=lambda **kwargs: SimpleNamespace(**kwargs),
            zmq=SimpleNamespace(asyncio=SimpleNamespace(Context=Context)),
        )
        wire = SimpleNamespace(Encoder=lambda: object(), Decoder=lambda _: object())
        with patch.dict(self.m.__dict__, deps), patch.object(self.m.msgspec, "msgpack", wire, create=True), \
                patch.object(self.m.Worker, "_sync_block_size_with_kernel", lambda self: None, create=True):
            for enabled in (False, True):
                self.m.henvs = SimpleNamespace(**{SWITCH: enabled})
                self.m.envs.VLLM_MOONCAKE_BOOTSTRAP_PORT = 18999
                for size in (1, 4):
                    for role in ("kv_producer", "kv_consumer", "kv_both"):
                        for rank in range(size):
                            group.rank = group.rank_in_group = rank
                            group.is_first_rank = rank == 0
                            config = SimpleNamespace(
                                model_config=SimpleNamespace(use_mla=True, get_total_num_kv_heads=lambda: 1),
                                cache_config=SimpleNamespace(block_size=16),
                                kv_transfer_config=SimpleNamespace(kv_role=role, kv_connector_extra_config={}),
                                parallel_config=SimpleNamespace(
                                    prefill_context_parallel_size=size, data_parallel_index=0,
                                    data_parallel_rank_local=0, local_engines_only=False,
                                    pipeline_parallel_size=1, nnodes_within_dp=1,
                                    data_parallel_master_ip="127.0.0.1",
                                ),
                            )
                            cache = SimpleNamespace(kv_cache_groups=[], has_mamba_layers=False)
                            w = self.m.Worker(config, "prefill", cache)
                            try:
                                expected = enabled and size > 1 and role == "kv_producer"
                                self.assertEqual(w._pcp_request_sender, expected)
                                self.assertEqual((w.tp_rank, w.tp_size), (0, 2))
                                self.assertEqual(w._listens_for_pcp_sends(), expected or rank == 0)
                                if hasattr(w, "bootstrap_server"):
                                    self.assertIs(type(w.bootstrap_server),
                                                  self.r.PcpMooncakeBootstrapServer if expected else BootstrapBase)
                            finally:
                                if hasattr(w, "_sender_executor"): w._sender_executor.shutdown()
                                for name in ("sender_loop", "receiver_loop"):
                                    if hasattr(w, name): getattr(w, name).close()

    def test_mixed_requests_hold_selected_replica_until_send_completion(self):
        tids = self.ids()
        workers = [self.worker(rank) for rank in range(4)]
        alloc, final = self.m.MooncakeConnectorMetadata(), self.m.MooncakeConnectorMetadata()
        for rank, tid in tids.items():
            alloc.reqs_to_send[f"p{rank}"] = (tid, [])
            final.reqs_to_send[f"p{rank}"] = (tid, [[10 + rank], []])
        original = dict(final.reqs_to_send)
        async def run():
            for w in workers:
                await w._record_pcp_request_sends(alloc)
                self.assertFalse(w.finished_sending_reqs)
                self.assertEqual(set(w.reqs_need_send), {tids[w.pcp_rank]})
                await w._record_pcp_request_sends(final)
                send = w.reqs_need_send[tids[w.pcp_rank]]
                self.assertTrue(send.ready.is_set())
                self.assertEqual(send.local_block_ids, [[10 + w.pcp_rank], []])
                self.assertEqual(w.finished_sending_reqs,
                                 {f"p{r}" for r in range(4) if r != w.pcp_rank})
            # All-worker completion cannot release any request yet.
            self.assertFalse(set.intersection(*(w.finished_sending_reqs for w in workers)))
        asyncio.run(run())
        self.assertEqual(final.reqs_to_send, original)

    def test_cancelled_placeholders_are_retired_only_by_the_owner(self):
        tids = self.ids()
        async def run():
            for rank in range(4):
                w = self.worker(rank)
                meta = self.m.MooncakeConnectorMetadata()
                meta.reqs_to_send = {f"p{r}": (tid, []) for r, tid in tids.items()}
                await w._record_pcp_request_sends(meta)
                cancelled = self.m.MooncakeConnectorMetadata()
                cancelled.reqs_not_processed = set(tids.values())
                await w._record_pcp_request_sends(cancelled)
                self.assertFalse(w.reqs_need_send)
                self.assertFalse(w.finished_sending_reqs)
        asyncio.run(run())

    def test_start_load_kv_keeps_default_dispatch_and_uses_new_mode_only_when_enabled(self):
        events = []
        def submit(coro, loop):
            asyncio.run(coro)
        with patch.object(asyncio, "run_coroutine_threadsafe", submit):
            for enabled in (False, True):
                for rank in range(4):
                    w = self.worker(rank, enabled=enabled)
                    w.sender_loop = object()
                    async def owned(meta): events.append("owned")
                    async def skipped(meta): events.append("skipped")
                    async def routed(meta): events.append("routed")
                    w.record_send_reqs, w._complete_noncanonical_pcp_sends = owned, skipped
                    w._record_pcp_request_sends = routed
                    meta = self.m.MooncakeConnectorMetadata()
                    meta.reqs_to_send["p"] = ("x", [])
                    w.start_load_kv(meta)
        self.assertEqual(events, ["owned", "skipped", "skipped", "skipped"] + ["routed"] * 4)

    def test_complete_topology_preserves_actual_tp_size(self):
        topology = self.r.parse_pcp_sender_topology(entry(pcp=16, tp=4, pp=2))
        self.assertEqual(topology.tp_size, 4)
        self.assertEqual(topology.select_worker_addrs(15, [2], 1, 2),
                         ["tcp://pcp15-tp2-pp1:1234"])
        self.assertEqual(topology.select_worker_addrs(15, [2], 0, 1),
                         ["tcp://pcp15-tp2-pp0:1234", "tcp://pcp15-tp2-pp1:1234"])
        self.assertIsNone(self.r.parse_pcp_sender_topology({"worker_addr": {}}))

    def test_incomplete_or_inconsistent_topologies_are_rejected(self):
        cases = []
        for coordinate in ("pcp", "tp", "pp"):
            data = entry()
            table = data["pcp_worker_addr"]
            if coordinate != "pcp": table = table["1"]
            if coordinate == "pp": table = table["0"]
            table.pop(next(iter(table)))
            cases.append(data)
        for name, value in [("pcp_size", 0), ("tp_size", True), ("pp_size", -1),
                            ("pcp_request_sender", "false")]:
            data = entry()
            data[name] = value
            cases.append(data)
        data = entry()
        data["worker_addr"] = {"0": {"0": "wrong"}, "1": {"0": "wrong"}}
        cases.append(data)
        data = entry()
        data["pcp_worker_addr"]["1"]["0"]["0"] = ""
        cases.append(data)
        for data in cases:
            with self.subTest(data=data):
                with self.assertRaises((ValueError, KeyError)):
                    self.r.parse_pcp_sender_topology(data)

    def test_bootstrap_requires_every_pcp_tp_pp_worker_and_serializes_new_fields(self):
        server = self.r.PcpMooncakeBootstrapServer("127.0.0.1", 1)
        async def run():
            with self.assertRaises(HTTPException) as cm:
                await server.query()
            self.assertEqual(cm.exception.status_code, 503)
            for c in range(4):
                for t in range(2):
                    for p in range(2):
                        payload = self.r.PcpRegisterWorkerPayload(
                            engine_id="prefill", dp_rank=0, pcp_rank=c,
                            tp_rank=t, pp_rank=p, pcp_size=4, tp_size=2, pp_size=2,
                            addr=f"tcp://pcp{c}-tp{t}-pp{p}:1234",
                        )
                        await server.register_worker(payload)
                        if (c, t, p) != (3, 1, 1):
                            with self.assertRaises(HTTPException):
                                await server.query()
            result = await server.query()
            adapter = TypeAdapter(server.app.routes["/query"]["response_model"])
            decoded = json.loads(adapter.dump_json(result))
            topology = self.r.parse_pcp_sender_topology(decoded["0"])
            self.assertEqual((topology.pcp_size, topology.tp_size, topology.pp_size), (4, 2, 2))
            self.assertEqual(len(decoded["0"]["worker_addr"]), 2)
            with self.assertRaises(HTTPException) as cm:
                await server.register_worker(payload)
            self.assertEqual(cm.exception.status_code, 400)
        asyncio.run(run())

    def test_bootstrap_rejects_bad_ranks_and_inconsistent_engine_or_sizes(self):
        async def run():
            server = self.r.PcpMooncakeBootstrapServer("127.0.0.1", 1)
            base = dict(engine_id="p", dp_rank=0, pcp_rank=0, tp_rank=0, pp_rank=0,
                        pcp_size=4, tp_size=2, pp_size=2, addr="tcp://p:1")
            for changes in ({"pcp_rank": 4}, {"tp_rank": -1}, {"pp_rank": 2}, {"pcp_size": 0}):
                with self.assertRaises(HTTPException):
                    await server.register_worker(self.r.PcpRegisterWorkerPayload(**(base | changes)))
            self.assertFalse(server.workers)
            await server.register_worker(self.r.PcpRegisterWorkerPayload(**base))
            for changes in ({"engine_id": "other"}, {"pcp_size": 8}, {"pp_size": 3}):
                with self.assertRaises(HTTPException):
                    await server.register_worker(self.r.PcpRegisterWorkerPayload(**(base | changes)))
        asyncio.run(run())

    def test_receiver_groups_requests_by_owner_and_waits_for_all_tp_pp_sources(self):
        async def run():
            w = self.worker(enabled=False)  # Receiver discovers producer policy.
            topology = self.r.parse_pcp_sender_topology(entry())
            w._remote_pcp_senders["prefill"] = topology
            tids = self.ids()
            pulls = {f"d{r}": self.pull(tid) for r, tid in tids.items()}
            calls = []
            async def receive(address, group): calls.append((address, group))
            w.receive_kv_from_single_worker = receive
            w.receive_kv("prefill", pulls)
            self.assertTrue(all(p.pull_tasks_count == 4 for p in pulls.values()))
            await asyncio.sleep(0)
            self.assertEqual(len(calls), 16)
            for address, group in calls:
                for req_id, meta in group.items():
                    owner = self.r.pcp_sender_rank(meta.transfer_id, 4)
                    self.assertTrue(address.startswith(f"tcp://pcp{owner}-"))
                    response = self.m.MooncakeXferResponse(
                        status=self.m.MooncakeXferResponseStatus.FINISH, ok_reqs=[req_id]
                    )
                    before = meta.pull_tasks_count
                    w.process_pulling_result(response, group)
                    self.assertEqual(meta.d_req_id in w.finished_recving_reqs, before == 1)
            self.assertTrue(all(p.pull_tasks_count == 0 for p in pulls.values()))
        asyncio.run(run())

    def test_group_selection_failure_does_not_complete_previously_dispatched_requests(self):
        async def run():
            w = self.worker()
            topology = self.r.parse_pcp_sender_topology(entry(pcp=4, tp=1, pp=1))
            del topology.worker_addr[1]
            tids = self.ids()
            good, bad = self.pull(tids[0]), self.pull(tids[1])
            calls = []
            async def receive(address, group): calls.append((address, group))
            w.receive_kv_from_single_worker = receive
            w._receive_kv_from_pcp_senders("prefill", {"good": good, "bad": bad}, topology)
            await asyncio.sleep(0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(good.pull_tasks_count, 1)
            self.assertNotIn(good.d_req_id, w.finished_recving_reqs)
            self.assertIn(bad.d_req_id, w.finished_recving_reqs)
        asyncio.run(run())

    def test_legacy_receive_keeps_matching_pp_and_request_batch(self):
        async def run():
            w = self.worker()
            w.pp_rank, w.pp_size = 1, 2
            w._tp_size["p"] = 2
            w._remote_agents["p"] = {0: {0: "a0", 1: "a1"}, 1: {0: "b0", 1: "b1"}}
            calls = []
            async def receive(address, group): calls.append((address, group))
            w.receive_kv_from_single_worker = receive
            pulls = {"d": self.pull("legacy")}
            w.receive_kv("p", pulls)
            await asyncio.sleep(0)
            self.assertEqual([a for a, _ in calls], ["a1", "b1"])
            self.assertTrue(all(g is pulls for _, g in calls))
        asyncio.run(run())

    def _client(self, responses):
        class Response:
            def __init__(self, data, status): self.data, self.status_code = data, status
            def json(self): return self.data
            def raise_for_status(self):
                if self.status_code >= 400: raise RuntimeError(f"HTTP {self.status_code}")
        class Client:
            async def __aenter__(self): return self
            async def __aexit__(self, *_): pass
            async def get(self, url):
                data, status = responses.pop(0)
                return Response(data, status)
        return SimpleNamespace(AsyncClient=Client)

    def test_bootstrap_discovery_retries_incomplete_registration_and_keeps_real_tp(self):
        async def run():
            w = self.worker(enabled=False)
            event = asyncio.Event()
            w._pending_bootstrap_queries["http://p:1"] = event
            client = self._client([({}, 503), ({"0": entry(pcp=16, tp=2)}, 200)])
            with patch.object(self.m, "httpx", client, create=True):
                await w._connect_to_prefiller_bootstrap("http://p:1")
            self.assertTrue(event.is_set())
            self.assertFalse(w._pending_bootstrap_queries)
            self.assertEqual(w._tp_size["prefill"], 2)
            self.assertEqual(w._remote_pcp_senders["prefill"].pcp_size, 16)
        asyncio.run(run())

    def test_bad_bootstrap_snapshot_is_not_partially_cached_and_wakes_waiters(self):
        async def run():
            w = self.worker()
            event = asyncio.Event()
            w._pending_bootstrap_queries["http://p:1"] = event
            bad = entry(engine="bad")
            bad["pcp_worker_addr"].pop("1")
            client = self._client([({"0": entry(), "1": bad}, 200)])
            with patch.object(self.m, "httpx", client, create=True):
                await w._connect_to_prefiller_bootstrap("http://p:1")
            self.assertTrue(event.is_set())
            self.assertFalse(w._remote_agents)
            self.assertFalse(w._remote_pcp_senders)
            self.assertFalse(w._tp_size)
        asyncio.run(run())

    def test_incomplete_bootstrap_times_out_without_caching_and_wakes_waiters(self):
        async def run():
            w = self.worker()
            event = asyncio.Event()
            w._pending_bootstrap_queries["http://p:1"] = event
            with patch.object(self.m, "httpx", self._client([({}, 503)]), create=True), \
                    patch.object(self.m.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0):
                await w._connect_to_prefiller_bootstrap("http://p:1")
            self.assertTrue(event.is_set())
            self.assertFalse(w._remote_agents)
        asyncio.run(run())

    def test_registration_advertises_pcp_separately_and_default_payload_stays_legacy(self):
        async def run():
            for enabled in (False, True):
                w = self.worker(rank=3, enabled=enabled)
                w.vllm_config = object()
                w.hostname, w.side_channel_port = "P", 4321
                w.engine_id, w.dp_rank, w.tp_rank, w.tp_size = "p", 2, 1, 4
                w.pp_rank, w.pp_size = 1, 2
                calls = []
                class Client:
                    async def __aenter__(self): return self
                    async def __aexit__(self, *_): pass
                    async def post(self, url, json):
                        calls.append(json)
                        return SimpleNamespace(raise_for_status=lambda: None)
                deps = dict(
                    httpx=SimpleNamespace(AsyncClient=Client),
                    make_zmq_path=lambda scheme, host, port: f"{scheme}://{host}:{port}",
                    get_mooncake_bootstrap_addr=lambda _: ("bootstrap", 1234),
                )
                with patch.dict(self.m.__dict__, deps):
                    await w.register_worker_with_bootstrap()
                self.assertEqual(calls[0]["tp_rank"], 1)
                self.assertEqual(calls[0]["pp_rank"], 1)
                if enabled:
                    self.assertEqual((calls[0]["pcp_rank"], calls[0]["pcp_size"]), (3, 4))
                    self.assertEqual(calls[0]["tp_size"], 4)
                else:
                    self.assertEqual(set(calls[0]), {"engine_id", "dp_rank", "tp_rank", "pp_rank", "addr"})
        asyncio.run(run())

    def test_legacy_bootstrap_snapshot_does_not_enable_request_routing(self):
        async def run():
            w = self.worker()
            w._pending_bootstrap_queries["http://p:1"] = asyncio.Event()
            data = {"0": {"engine_id": "p", "worker_addr": {"0": {"0": "p0"}}}}
            with patch.object(self.m, "httpx", self._client([(data, 200)]), create=True):
                await w._connect_to_prefiller_bootstrap("http://p:1")
            self.assertEqual(w._remote_agents, {"p": {0: {0: "p0"}}})
            self.assertFalse(w._remote_pcp_senders)
        asyncio.run(run())

    def _send_worker(self, rank, tid):
        w = self.worker(rank)
        w._encoder = SimpleNamespace(encode=lambda value: value)
        for name in ("registered_layer_names", "registered_layer_indices", "registered_group_indices",
                     "kv_caches_base_addr", "block_len_per_layer", "kv_block_len_per_layer"):
            setattr(w, name, [])
        w._get_transfer_regions = lambda *args: []
        w._producer_cache_is_replicated = lambda: False
        w.transfer_topo.handshake_target_ranks = lambda size: [0]
        meta = self.m.MooncakeXferMetadata("D", 1234, 1, 0, {"d": (tid, [[20]])}, [], [], [])
        responses = []
        class Sock:
            async def send_multipart(self, parts): responses.append(parts[1])
        return w, meta, Sock(), responses

    def test_wrong_sender_is_rejected_before_creating_request_state(self):
        tid = self.ids()[1]
        w, meta, sock, responses = self._send_worker(0, tid)
        asyncio.run(w.send_kv_to_decode(b"d", sock, meta))
        self.assertFalse(w.reqs_need_send)
        self.assertEqual(responses[0].status, self.m.MooncakeXferResponseStatus.ERROR)

    def test_selected_sender_releases_only_after_native_transfer_finishes(self):
        tid = self.ids()[1]
        async def run():
            w, xfer, sock, responses = self._send_worker(1, tid)
            w.sender_loop = asyncio.get_running_loop()
            w._sender_executor = None
            entered, release = threading.Event(), threading.Event()
            def send(*args):
                entered.set()
                return 0 if release.wait(timeout=5) else -1
            w._send_blocks = send
            async def build(ready, *args):
                self.assertEqual(ready[0][1].local_block_ids, [[10]])
                return [100], [200], [8], [], None
            w._build_transfer_params = build
            # D can request the transfer before P's allocation metadata arrives.
            task = asyncio.create_task(w.send_kv_to_decode(b"d", sock, xfer))
            try:
                await asyncio.sleep(0)
                meta = self.m.MooncakeConnectorMetadata()
                meta.reqs_to_send["p"] = (tid, [])
                await w._record_pcp_request_sends(meta)
                meta.reqs_to_send["p"] = (tid, [[10]])
                await w._record_pcp_request_sends(meta)
                deadline = time.monotonic() + 5
                while not entered.is_set():
                    self.assertFalse(task.done(), "sender exited before submitting the transfer")
                    self.assertLess(time.monotonic(), deadline, "sender did not submit the transfer")
                    await asyncio.sleep(0.001)
                self.assertFalse(w.finished_sending_reqs)
                self.assertEqual(w.reqs_need_send[tid].sending, 1)
            finally:
                release.set()
                await task
            self.assertEqual(w.finished_sending_reqs, {"p"})
            self.assertNotIn(tid, w.reqs_need_send)
            self.assertEqual(responses[-1].ok_reqs, ["d"])
        asyncio.run(run())

    def test_transfer_failure_retains_owner_state_and_does_not_report_send_complete(self):
        tid = self.ids()[1]
        async def run():
            w, xfer, sock, responses = self._send_worker(1, tid)
            w.sender_loop = asyncio.get_running_loop()
            w._sender_executor = None
            w._send_blocks = lambda *args: -1
            async def build(*args): return [100], [200], [8], [], None
            w._build_transfer_params = build
            meta = self.m.MooncakeConnectorMetadata()
            meta.reqs_to_send["p"] = (tid, [])
            await w._record_pcp_request_sends(meta)
            meta.reqs_to_send["p"] = (tid, [[10]])
            await w._record_pcp_request_sends(meta)
            await w.send_kv_to_decode(b"d", sock, xfer)
            self.assertFalse(w.finished_sending_reqs)
            self.assertEqual(w.reqs_need_send[tid].sending, 0)
            self.assertEqual(w.reqs_need_send[tid].sent, 0)
            self.assertEqual(responses[-1].err_reqs, ["d"])
        asyncio.run(run())

    def test_fully_cached_request_completes_without_submitting_rdma(self):
        tid = self.ids()[1]
        async def run():
            w, xfer, sock, responses = self._send_worker(1, tid)
            xfer.req_blocks["d"] = (tid, [[]])
            async def build(*args): return [], [], [], [], None
            w._build_transfer_params = build
            meta = self.m.MooncakeConnectorMetadata()
            meta.reqs_to_send["p"] = (tid, [])
            await w._record_pcp_request_sends(meta)
            meta.reqs_to_send["p"] = (tid, [[]])
            await w._record_pcp_request_sends(meta)
            await w.send_kv_to_decode(b"d", sock, xfer)
            self.assertEqual(w.finished_sending_reqs, {"p"})
            self.assertEqual(responses[-1].ok_reqs, ["d"])
        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
