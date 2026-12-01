# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""逐层 Mooncake 连接器的纯函数与生命周期测试。

本机没有 torch / vllm / msgspec，所以像 lifecycle 测试那样用 AST 抽出
生产代码里不依赖框架的函数和类方法，注入最小依赖后直接跑。
"""
from __future__ import annotations

import ast
import asyncio
import hashlib
import logging
import os
import re
import runpy
import threading
import unittest
from unittest.mock import patch
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "adapter_extension/src/hcu_vllm_das/mooncake_layerwise.py"
)

_FUNCTIONS = {
    "_flag_enabled",
    "_extra_config",
    "_config_is_producer",
    "mooncake_layerwise_enabled",
    "_layerwise_notify_url",
    "_apply_alloc_to_layerwise_sessions",
    "pcp_sender_rank",
    "layerwise_pcp_rotate_enabled",
    "group_reqs_by_pcp_sender",
    "_unpack_remote_pcp",
    "replicated_pcp_send_skipped",
    "_layerwise_send_limits",
    "_layerwise_decode_scheme_enabled",
    "_layerwise_decode_late_remaining",
    "_layerwise_decode_eager_wait",
    "_layerwise_decode_step_ms",
    "_layerwise_decode_slack_ms",
    "_layerwise_layer_ms",
    "_layerwise_full_graph_remaining",
    "_validate_worker_topology",
    "_dispatch_receive",
}

_WORKER_METHODS = {
    "_is_canonical_pcp_kv_replica",
    "notify_layer_computed",
    "_schedule_layerwise_flush",
    "_flush_scheduled_layers",
    "_begin_layerwise_forward",
    "_notify_layerwise_proxy",
    "_layerwise_session_key",
    "_register_layerwise_session",
    "_layerwise_flush",
    "_flush_one_layerwise_session",
    "_send_layer_blocks",
    "_send_blocks_async",
    "_send_kv_layerwise",
    "_wait_layerwise_ready",
    "wait_for_layer_load",
    "wait_for_first_layer_load",
    "_layerwise_wait_targets",
    "_wait_layerwise_indices",
    "register_kv_caches",
    "layerwise_decode_blocks_graph",
    "_note_layerwise_decode_progress",
    "_layerwise_decode_take_finish",
    "process_pulling_result",
    "_record_failed_pulls",
    "_note_failed_layerwise_pull",
    "take_load_error_blocks",
    "receive_kv",
    "receive_kv_from_single_worker",
    "handle_new_engine_id",
    "_fail_layerwise_bootstrap",
    "_start_load_kv",
    "_cleanup_layerwise_transfer",
    "_finish_layerwise_send",
    "_close_layerwise_sessions",
    "_drain_layerwise_continues",
    "_notify_decode_layers_ready",
    "record_send_reqs",
    "fetch_finished_sending_reqs",
    "retire_layerwise_receives",
    "collect_layerwise_receive_results",
    "_fail_pull_metas",
    "_handle_failed_recv",
}

_CONNECTOR_METHODS = {
    "requires_piecewise_for_cudagraph",
    "bind_connector_metadata",
    "save_kv_layer",
    "wait_for_layer_load",
    "layerwise_decode_blocks_graph",
    "wait_for_save",
    "get_block_ids_with_load_errors",
    "get_finished",
    "update_connector_output",
}

_SCHEDULER_METHODS = {
    "_layerwise_alloc_groups",
    "update_state_after_alloc",
    "build_connector_meta",
    "request_finished",
    "update_connector_output",
}

_METADATA_METHODS = {"__init__"}


class _CoreConnector:
    def update_connector_output(self, connector_output):
        pass

    def bind_connector_metadata(self, metadata):
        self._connector_metadata = metadata

    def wait_for_save(self):
        return None

    def get_finished(self, finished_req_ids):
        return self.connector_worker.get_finished()


class _CoreMetadata:
    """Core MooncakeConnectorMetadata 的最小替身。"""

    def __init__(self):
        self.reqs_to_recv = defaultdict(dict)
        self.reqs_to_send = {}
        self.reqs_not_processed = set()


class _CoreScheduler:
    def __init__(self):
        self.is_kv_producer = True
        self.is_kv_consumer = False
        self.block_size = 16
        self.recv = {}
        self.send = {}
        self.not_processed = set()

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        return None

    def get_sw_clipped_blocks(self, block_ids):
        return [list(group) for group in block_ids]

    def build_connector_meta(self, scheduler_output):
        meta = _CoreMetadata()
        meta.reqs_to_send = dict(self.send)
        return meta

    def request_finished(self, request, block_ids):
        if self.is_kv_consumer:
            return False, None
        if request.status == "cancelled":
            self.not_processed.add(request.kv_transfer_params["transfer_id"])
            return False, None
        return any(block_ids), None


class _CoreWorker:
    def __init__(self):
        self.is_kv_producer = True
        self.is_kv_consumer = False
        self.tp_rank = 0
        self.tp_size = 1
        self.pp_rank = 0
        self.pp_size = 1
        self.pcp_size = 1
        self.pcp_rank = 0
        self.engine_id = "probe"
        self.vllm_config = SimpleNamespace()
        self.reqs_need_send = {}
        self.finished_sending_reqs = set()
        self.finished_recving_reqs = set()
        self._load_error_blocks = set()
        self._pcp_dummy_sender = False
        self.registered_layer_indices = []
        self.registered_caches = None
        self._layerwise_wait_order = []
        self._remote_agents = {}
        self._tp_size = {}
        self._pending_bootstrap_queries = {}
        self.transfer_topo = SimpleNamespace(
            handshake_target_ranks=lambda size: list(range(size))
        )

    def register_kv_caches(self, kv_caches):
        self.registered_caches = kv_caches

    async def send_kv_to_decode(self, identity, sock, meta):
        raise AssertionError("core bulk path must not run in layerwise tests")

    def resolve_need_send(self, send_meta, remote_tp_ranks):
        send_meta.need_send = len(remote_tp_ranks)

    async def fetch_finished_sending_reqs(self):
        expired = [
            key for key, meta in self.reqs_need_send.items()
            if meta.p_req_id and not meta.sending
            and getattr(meta, "expire_time", float("inf")) < __import__("time").perf_counter()
        ]
        finished = self.finished_sending_reqs
        self.finished_sending_reqs = set()
        for key in expired:
            finished.add(self.reqs_need_send.pop(key).p_req_id)
        return finished

    async def receive_kv_from_single_worker(self, worker_addr, pull_metas):
        # Simulate the native ERROR/socket return without a completion callback.
        return None

    async def handle_new_engine_id(self, engine_id, pull_metas):
        return None

    def process_pulling_result(self, response, pull_metas):
        """Core 的计数路径：只扣 ok_reqs，并在归零时报完成。"""
        for req_id in response.ok_reqs or []:
            pull_meta = pull_metas[req_id]
            pull_meta.pull_tasks_count -= 1
            if pull_meta.pull_tasks_count == 0:
                self.finished_recving_reqs.add(pull_meta.d_req_id)


def _load():
    tree = ast.parse(_SOURCE.read_text(encoding="utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "SourcePullMetas":
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in _FUNCTIONS:
            body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in {
            "LayerwiseConnectorMetadata",
            "LayerwiseScheduler",
            "LayerwiseWorker",
            "MooncakeConnector",
        }:
            base = {
                "LayerwiseConnectorMetadata": "_CoreMetadata",
                "LayerwiseScheduler": "_CoreScheduler",
                "LayerwiseWorker": "_CoreWorker",
                "MooncakeConnector": "_CoreConnector",
            }[node.name]
            keep = {
                "LayerwiseConnectorMetadata": _METADATA_METHODS,
                "LayerwiseScheduler": _SCHEDULER_METHODS,
                "LayerwiseWorker": _WORKER_METHODS,
                "MooncakeConnector": _CONNECTOR_METHODS,
            }[node.name]
            node.bases = [ast.Name(id=base, ctx=ast.Load())]
            node.keywords = []
            # 只保留方法，去掉 classmethod 装饰以外的类级赋值。
            node.body = [
                method
                for method in node.body
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                and method.name in keep
            ]
            for method in node.body:
                if method.name == "requires_piecewise_for_cudagraph":
                    method.decorator_list = [
                        decorator
                        for decorator in method.decorator_list
                        if isinstance(decorator, ast.Name)
                        and decorator.id == "classmethod"
                    ]
            body.append(node)
    namespace = {
        "_CoreConnector": _CoreConnector,
        "_CoreMetadata": _CoreMetadata,
        "_CoreScheduler": _CoreScheduler,
        "_CoreWorker": _CoreWorker,
        "asyncio": asyncio,
        "defaultdict": defaultdict,
        "hashlib": hashlib,
        "logging": logging,
        "logger": logging.getLogger(__name__),
        "os": os,
        "re": re,
        "threading": threading,
        "time": __import__("time"),
        "_record_kv_ready_event": object,
        "torch": SimpleNamespace(Tensor=object),
        "LayerwiseXferResponse": lambda **kwargs: SimpleNamespace(**{
            "ok_reqs": None, "err_reqs": None, "err_msg": None,
            "ready_layers": None, "ready_reqs": None, **kwargs,
        }),
        "extract_layer_index": lambda name: int(re.search(r"layers\.(\d+)", name)[1]),
        "_LAYERWISE_SEND_GROUP": 8,
        "_LAYERWISE_MAX_LAYERS_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS",
        "_LAYERWISE_DECODE_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_DECODE",
        "_LAYERWISE_D_LATE_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS",
        "_LAYERWISE_D_STEP_MS_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_D_STEP_MS",
        "_LAYERWISE_D_SLACK_MS_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_D_SLACK_MS",
        "_LAYERWISE_D_EAGER_WAIT_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_D_EAGER_WAIT",
        "_LAYERWISE_PCP_ROTATE_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_PCP_ROTATE",
        "_LAYERWISE_FAILED_ATTR": "_hcu_layerwise_pull_failed",
        "core": SimpleNamespace(
            MooncakeXferResponseStatus=SimpleNamespace(
                FINISH=0, CONTINUE=1, ERROR=2
            ),
            get_mooncake_bootstrap_addr=lambda config: ("127.0.0.1", 8998),
        ),
        "envs": SimpleNamespace(VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1),
    }
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, str(_SOURCE), "exec"), namespace)
    return SimpleNamespace(**namespace)


runtime = _load()
core_contract = SimpleNamespace(**runpy.run_path(
    str(Path(__file__).with_name("_mooncake_core_contract.py"))
))


def _kv_output(result=(None, None)):
    return SimpleNamespace(
        finished_sending=result[0], finished_recving=result[1],
        expected_finished_count=0, kv_connector_stats=None,
        kv_connector_worker_meta=None, kv_cache_events=None,
        invalid_block_ids=set(),
    )


class SwitchTest(unittest.TestCase):
    def tearDown(self):
        for name in (
            "VLLM_HCU_MOONCAKE_LAYERWISE",
            "VLLM_HCU_MOONCAKE_LAYERWISE_DECODE",
            "VLLM_HCU_MOONCAKE_LAYERWISE_D_MAX",
            "VLLM_HCU_MOONCAKE_LAYERWISE_PCP_ROTATE",
            "VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS",
        ):
            os.environ.pop(name, None)

    def test_layerwise_defaults_off(self):
        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config={})
        )
        self.assertFalse(runtime.mooncake_layerwise_enabled(config))

    def test_extra_config_beats_environment(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE"] = "1"
        forced_off = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"layerwise": False}
            )
        )
        self.assertFalse(runtime.mooncake_layerwise_enabled(forced_off))

    def test_environment_is_read_when_extra_omits_the_key(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE"] = "true"
        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config={})
        )
        self.assertTrue(runtime.mooncake_layerwise_enabled(config))

    def test_decode_scheme_defaults_off(self):
        self.assertFalse(runtime._layerwise_decode_scheme_enabled())
        self.assertFalse(runtime._layerwise_decode_eager_wait())
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        self.assertTrue(runtime._layerwise_decode_scheme_enabled())

    def test_piecewise_only_when_layerwise_is_on(self):
        connector = runtime.MooncakeConnector()
        self.assertFalse(
            connector.requires_piecewise_for_cudagraph({"layerwise": False})
        )
        self.assertTrue(connector.requires_piecewise_for_cudagraph({"layerwise": 1}))
        self.assertFalse(connector.requires_piecewise_for_cudagraph({}))
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE"] = "1"
        self.assertTrue(connector.requires_piecewise_for_cudagraph({}))
        os.environ.pop("VLLM_HCU_MOONCAKE_LAYERWISE", None)
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        self.assertTrue(connector.requires_piecewise_for_cudagraph({}))
        self.assertTrue(
            connector.requires_piecewise_for_cudagraph({"layerwise": False})
        )


class SendLimitsTest(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS", None)
        runtime._layerwise_send_limits._logged = False
        runtime._layerwise_send_limits._warned = False

    def test_default_holds_one_group_and_caps_nothing(self):
        self.assertEqual(runtime._layerwise_send_limits(), (8, None))

    def test_positive_cap_lowers_the_hold(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS"] = "4"
        self.assertEqual(runtime._layerwise_send_limits(), (4, 4))

    def test_garbage_keeps_the_default(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS"] = "abc"
        self.assertEqual(runtime._layerwise_send_limits(), (8, None))


class DecodeEstimateTest(unittest.TestCase):
    def tearDown(self):
        for name in (
            "VLLM_HCU_MOONCAKE_LAYERWISE_DECODE",
            "VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS",
            "VLLM_HCU_MOONCAKE_LAYERWISE_D_STEP_MS",
            "VLLM_HCU_MOONCAKE_LAYERWISE_D_SLACK_MS",
        ):
            os.environ.pop(name, None)

    def test_unset_step_time_waits_for_every_layer(self):
        self.assertIsNone(runtime._layerwise_decode_step_ms())
        self.assertEqual(runtime._layerwise_full_graph_remaining(78, 21.0), 0)

    def test_step_time_admits_the_tail_that_fits(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_STEP_MS"] = "118"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_SLACK_MS"] = "50"
        # (118 - 50) // 21 = 3
        self.assertEqual(runtime._layerwise_full_graph_remaining(78, 21.0), 3)

    def test_explicit_remaining_overrides(self):
        self.assertIsNone(runtime._layerwise_decode_late_remaining(46))
        self.assertEqual(runtime._layerwise_decode_late_remaining(0), 0)
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "5"
        self.assertEqual(runtime._layerwise_decode_late_remaining(46), 5)
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "500"
        self.assertEqual(runtime._layerwise_decode_late_remaining(46), 46)

    def test_layer_pace_needs_a_full_step_of_samples(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_STEP_MS"] = "349"
        # 两批间隔 40ms，整体跨度短于一个 349ms 的 step：这是积压集中投递，
        # 不能当作 Prefill 的节奏。
        burst = {}
        for batch, start in enumerate((0.0, 0.040)):
            for offset in range(8):
                burst[batch * 8 + offset] = start
        self.assertIsNone(runtime._layerwise_layer_ms(burst))
        arrived = {}
        for batch, start in enumerate((0.0, 0.168, 0.336, 0.504)):
            for offset in range(8):
                arrived[batch * 8 + offset] = start
        self.assertAlmostEqual(runtime._layerwise_layer_ms(arrived), 21.0, places=3)


class PcpRotateTest(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("VLLM_HCU_MOONCAKE_LAYERWISE_PCP_ROTATE", None)

    def test_same_transfer_id_picks_the_same_rank(self):
        first = runtime.pcp_sender_rank("xfer-a", 16)
        self.assertEqual(first, runtime.pcp_sender_rank("xfer-a", 16))
        self.assertLess(first, 16)

    def test_single_rank_never_rotates(self):
        self.assertEqual(runtime.pcp_sender_rank("xfer-a", 1), 0)

    def test_rotate_stays_off_unless_explicitly_enabled(self):
        self.assertFalse(runtime.layerwise_pcp_rotate_enabled(False, 16, False))
        self.assertFalse(runtime.layerwise_pcp_rotate_enabled(True, 1, False))
        # 未设置时，开着 layerwise 也仍然只由 rank 0 发送。
        self.assertFalse(runtime.layerwise_pcp_rotate_enabled(True, 16, False))
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_PCP_ROTATE"] = "0"
        self.assertFalse(runtime.layerwise_pcp_rotate_enabled(True, 16, False))
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_PCP_ROTATE"] = "1"
        self.assertTrue(runtime.layerwise_pcp_rotate_enabled(True, 16, False))
        self.assertFalse(runtime.layerwise_pcp_rotate_enabled(False, 16, False))
        self.assertFalse(runtime.layerwise_pcp_rotate_enabled(True, 16, True))

    def test_groups_split_requests_by_owner(self):
        metas = {
            "a": SimpleNamespace(transfer_id="xfer-a"),
            "b": SimpleNamespace(transfer_id="xfer-b"),
        }
        groups = runtime.group_reqs_by_pcp_sender(metas, 16)
        owners = {req_id for group in groups.values() for req_id in group}
        self.assertEqual(owners, {"a", "b"})
        for rank, group in groups.items():
            for req_id in group:
                self.assertEqual(
                    runtime.pcp_sender_rank(metas[req_id].transfer_id, 16), rank
                )

    def test_only_non_owners_report_finished(self):
        self.assertTrue(runtime.replicated_pcp_send_skipped(True, False, 5, 16, "x"))
        self.assertFalse(runtime.replicated_pcp_send_skipped(False, False, 5, 16, "x"))
        owner = runtime.pcp_sender_rank("xfer-a", 16)
        self.assertFalse(
            runtime.replicated_pcp_send_skipped(False, True, owner, 16, "xfer-a")
        )
        self.assertTrue(
            runtime.replicated_pcp_send_skipped(
                False, True, (owner + 1) % 16, 16, "xfer-a"
            )
        )

    def test_old_bootstrap_tuple_keeps_rank_zero(self):
        self.assertEqual(runtime._unpack_remote_pcp(None), (1, False))
        self.assertEqual(runtime._unpack_remote_pcp((16, False)), (16, False))


class TopologyTest(unittest.TestCase):
    def test_sparse_replicated_pcp_ranks_are_accepted(self):
        runtime._validate_worker_topology(
            {0: {0: "a"}, 4: {0: "b"}, 8: {0: "c"}}, 4, False
        )

    def test_rotate_requires_contiguous_ranks(self):
        runtime._validate_worker_topology(
            {0: {0: "a"}, 1: {0: "b"}, 2: {0: "c"}, 3: {0: "d"}}, 4, True
        )
        with self.assertRaises(ValueError):
            runtime._validate_worker_topology({0: {0: "a"}, 4: {0: "b"}}, 4, True)

    def test_incomplete_rotate_topology_is_rejected(self):
        with self.assertRaises(ValueError):
            runtime._validate_worker_topology({0: {0: "a"}}, 4, True)

    def test_pp_rank_sets_must_agree(self):
        with self.assertRaises(ValueError):
            runtime._validate_worker_topology({0: {0: "a"}, 1: {0: "b", 1: "c"}}, 1)


class AllocTest(unittest.TestCase):
    def test_partial_table_does_not_replace_a_session(self):
        session = {"send_meta": SimpleNamespace(transfer_id="xfer"), "block_ids": []}
        runtime._apply_alloc_to_layerwise_sessions(
            {"k": session}, {"xfer": (1, [[1, 2]], "req")}, set()
        )
        self.assertEqual(session["block_ids"], [[1, 2]])
        self.assertEqual(session["epoch"], 1)

    def test_final_table_rewrites_and_resets_already_sent_layers(self):
        session = {
            "send_meta": SimpleNamespace(transfer_id="xfer"),
            "block_ids": [[1]],
            "sent_layers": {0, 1},
            "sent_with_blocks": [[1]],
            "full_resent": True,
            "pending_events": {0: ("e", None)},
            "computed_cursor": 4,
        }
        runtime._apply_alloc_to_layerwise_sessions(
            {"k": session}, {"xfer": (2, [[1], [2]], "req")}, {"xfer"}
        )
        self.assertTrue(session["blocks_final"])
        self.assertEqual(session["block_ids"], [[1], [2]])
        self.assertEqual(session["sent_layers"], set())
        self.assertFalse(session["full_resent"])
        self.assertEqual(session["pending_events"], {})
        self.assertEqual(session["computed_cursor"], 0)

    def test_unchanged_final_table_leaves_the_session_alone(self):
        session = {
            "send_meta": SimpleNamespace(transfer_id="xfer"),
            "epoch": 2,
            "block_ids": [[1]],
            "sent_layers": {0},
            "sent_with_blocks": [[1]],
            "full_resent": False,
            "pending_events": {},
            "computed_cursor": 1,
        }
        runtime._apply_alloc_to_layerwise_sessions(
            {"k": session}, {"xfer": (2, [[1]], "req")}, {"xfer"}
        )
        self.assertEqual(session["sent_layers"], {0})
        self.assertEqual(session["computed_cursor"], 1)


class _Sock:
    """记录发出去的报文，不需要真的 ZMQ。"""

    def __init__(self):
        self.sent = []

    async def send_multipart(self, parts):
        self.sent.append(parts)


class _Response:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.ok_reqs = kwargs.get("ok_reqs")
        self.err_reqs = kwargs.get("err_reqs")
        self.err_msg = kwargs.get("err_msg")
        self.ready_layers = kwargs.get("ready_layers")
        self.ready_reqs = kwargs.get("ready_reqs")


class _Encoder:
    def encode(self, payload):
        return payload


class PublishLifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.batches = []
        self.builds = []
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(self.executor.shutdown, wait=True)
        worker = runtime.LayerwiseWorker()
        worker.layerwise_enabled = True
        worker.is_kv_producer = True
        worker.is_kv_consumer = False
        worker.pcp_size = 1
        worker.pcp_rank = 0
        worker._pcp_sender_rotate = False
        worker._encoder = _Encoder()
        worker._layerwise_lock = threading.Lock()
        worker._layerwise_epoch = 0
        worker._layerwise_computed = {}
        worker._layerwise_flush_scheduled = False
        worker._layerwise_flush_lock = asyncio.Lock()
        worker._layerwise_alloc_blocks = {}
        worker._layerwise_final_blocks = {}
        worker._layerwise_sessions = {}
        worker._layerwise_blocks_final = set()
        worker._layerwise_notified = set()
        worker.sender_loop = asyncio.get_running_loop()
        worker._sender_executor = self.executor
        worker._is_canonical_pcp_kv_replica = lambda: True
        worker._notify_layerwise_proxy = lambda payload: None

        async def build_params(_reqs, _meta, local, _remote):
            layers = [region.layer_index for region in local]
            self.builds.append(layers)
            return layers, layers, [64] * len(layers), [], None

        def send(_event, _remote_session, src, _dst, _lengths):
            self.batches.append(list(src))
            return 0

        worker._build_transfer_params = build_params
        worker._send_layer_blocks = send
        self.worker = worker
        self.connector = runtime.MooncakeConnector()
        self.connector.connector_worker = worker
        self.metadata = runtime.LayerwiseConnectorMetadata()
        self.metadata.layerwise_alloc["req"] = ("xfer", [[1, 2]])
        self.metadata.layerwise_blocks_final.add("xfer")

    def _handshake(self, regions=None):
        send_meta = SimpleNamespace(
            transfer_id="xfer",
            local_block_ids=[],
            p_req_id="req",
            ready=asyncio.Event(),
            need_send=0,
            sent=0,
            sending=0,
        )
        meta = SimpleNamespace(
            remote_hostname="decoder",
            remote_port=1234,
            remote_tp_rank=0,
            remote_tp_size=1,
            remote_pp_size=1,
        )
        if regions is None:
            regions = [
                SimpleNamespace(
                    layer_name=f"model.layers.{i}.self_attn", layer_index=i
                )
                for i in range(16)
            ]
        self.worker._register_layerwise_session(
            "decode-req", send_meta, meta, regions, regions
        )
        self.worker.reqs_need_send["xfer"] = send_meta
        return next(iter(self.worker._layerwise_sessions.values()))

    async def _compute_layers(self, start, end):
        for index in range(start, end):
            self.connector.save_kv_layer(f"model.layers.{index}.self_attn", None, None)
        await self.worker._layerwise_flush()
        for session in self.worker._layerwise_sessions.values():
            for future in session["futures"]:
                await future

    async def test_one_forward_binds_once_and_sends_in_two_batches(self):
        self.connector.bind_connector_metadata(self.metadata)
        self.assertEqual(self.worker._layerwise_epoch, 1)
        self._handshake()
        await self._compute_layers(0, 8)
        self.assertEqual(self.batches, [list(range(8))])
        await self._compute_layers(8, 16)
        self.assertEqual(self.batches, [list(range(8)), list(range(8, 16))])

    async def test_layerwise_off_does_not_touch_the_worker(self):
        self.worker.layerwise_enabled = False
        self.connector.bind_connector_metadata(self.metadata)
        self.connector.save_kv_layer("model.layers.0.self_attn", None, None)
        self.assertEqual(self.worker._layerwise_epoch, 0)
        self.assertEqual(self.worker._layerwise_computed, {})

    async def test_partial_alloc_holds_callbacks_until_final(self):
        metadata = runtime.LayerwiseConnectorMetadata()
        metadata.layerwise_alloc["req"] = ("xfer", [[1]])
        self.connector.bind_connector_metadata(metadata)
        session = self._handshake()
        await self._compute_layers(0, 16)
        self.assertEqual(self.batches, [])
        # prefill 结束时把最终块表交上来。
        self.worker._layerwise_final_blocks["xfer"] = [[1, 2]]
        await self.worker._layerwise_flush()
        for future in session["futures"]:
            await future
        self.assertTrue(session["blocks_final"])
        self.assertEqual(self.batches, [list(range(16))])
        self.assertEqual(session["send_meta"].local_block_ids, [[1, 2]])

    async def test_wait_for_save_stays_a_noop(self):
        # save_kv_layer 只是排队；整份的 FINISH 由发送线程发。
        self.assertIsNone(self.connector.wait_for_save())

    def _sender(self, session, sock):
        return asyncio.create_task(self.worker._send_kv_layerwise(
            b"decode", sock, session["meta"],
            {session["d_req_id"]: session["send_meta"]},
            session["local_regions"], session["remote_regions"],
        ))

    async def test_last_chunk_with_same_blocks_uses_only_new_callbacks(self):
        self.metadata.layerwise_blocks_final.clear()
        self.connector.bind_connector_metadata(self.metadata)
        session = self._handshake()
        await self._compute_layers(0, 16)
        self.assertEqual(self.batches, [])
        # Prompt 31, first chunk 29: both rounds have the same two blocks.
        self.metadata.layerwise_blocks_final.add("xfer")
        self.connector.bind_connector_metadata(self.metadata)
        await self.worker._layerwise_flush()
        self.assertEqual(self.batches, [])
        await self._compute_layers(0, 8)
        self.assertEqual(self.batches, [list(range(8))])
        self.assertEqual(session["epoch"], 2)

    async def test_success_drains_and_cleans_all_transfer_state(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        self.addCleanup(os.environ.pop, "VLLM_HCU_MOONCAKE_LAYERWISE_DECODE", None)
        self.connector.bind_connector_metadata(self.metadata)
        session = self._handshake()
        self.worker._layerwise_notified.add("xfer")
        sock = _Sock()
        task = self._sender(session, sock)
        await asyncio.sleep(0)
        await self._compute_layers(0, 16)
        final = runtime.LayerwiseConnectorMetadata()
        final.reqs_to_send["req"] = ("xfer", [[1, 2]])
        await self.worker.record_send_reqs(final)
        await asyncio.wait_for(task, 1)
        responses = [parts[1] for parts in sock.sent]
        self.assertTrue(any(r.ready_layers for r in responses))
        self.assertEqual(responses[-1].ok_reqs, ["decode-req"])
        self.assertEqual(self.worker.finished_sending_reqs, {"req"})
        for state in (
            self.worker._layerwise_sessions, self.worker._layerwise_alloc_blocks,
            self.worker._layerwise_final_blocks, self.worker._layerwise_blocks_final,
            self.worker._layerwise_notified, self.worker.reqs_need_send,
        ):
            self.assertFalse(state)

    async def test_timeout_closes_session_before_later_layers(self):
        self.connector.bind_connector_metadata(self.metadata)
        session = self._handshake()
        sock = _Sock()
        with patch.object(runtime.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.01):
            await asyncio.wait_for(self._sender(session, sock), 1)
        self.assertEqual(sock.sent[-1][1].err_reqs, ["decode-req"])
        self.assertFalse(self.worker._layerwise_sessions)
        await self._compute_layers(0, 16)
        self.assertEqual(self.batches, [])
        # P is still computing: no premature allocation release on timeout.
        self.assertFalse(self.worker.finished_sending_reqs)
        final = runtime.LayerwiseConnectorMetadata()
        final.reqs_to_send["req"] = ("xfer", [[1, 2]])
        await self.worker.record_send_reqs(final)
        self.assertEqual(self.worker.finished_sending_reqs, {"req"})
        self.assertFalse(self.worker._layerwise_alloc_blocks)

    async def test_timeout_waits_for_running_executor_before_finish(self):
        self.connector.bind_connector_metadata(self.metadata)
        session = self._handshake()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def send(*_args):
            entered.set()
            release.wait(2)
            return 0

        self.worker._send_layer_blocks = send
        sock = _Sock()
        with patch.object(runtime.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.01):
            task = self._sender(session, sock)
            await asyncio.sleep(0)
            for index in range(8):
                self.connector.save_kv_layer(f"model.layers.{index}.self_attn", None, None)
            await self.worker._layerwise_flush()
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            await asyncio.sleep(0.03)
            self.assertFalse(task.done())
            self.assertFalse(sock.sent)
            self.assertEqual(session["send_meta"].sending, 1)
            self.assertFalse(self.worker._layerwise_sessions)
            release.set()
            await asyncio.wait_for(task, 1)
        self.assertEqual(sock.sent[-1][1].err_reqs, ["decode-req"])
        self.assertEqual(session["send_meta"].sending, 0)

    async def test_cancel_pins_blocks_until_executor_drains(self):
        self.connector.bind_connector_metadata(self.metadata)
        session = self._handshake()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def send(*_args):
            entered.set()
            release.wait(2)
            return 0

        self.worker._send_layer_blocks = send
        sock = _Sock()
        task = self._sender(session, sock)
        await asyncio.sleep(0)
        active_session = next(iter(self.worker._layerwise_sessions.values()))
        for index in range(8):
            self.connector.save_kv_layer(f"model.layers.{index}.self_attn", None, None)
        await self.worker._layerwise_flush()
        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
        cancel_meta = runtime.LayerwiseConnectorMetadata()
        cancel_meta.reqs_not_processed.add("xfer")
        cancel = asyncio.create_task(self.worker.record_send_reqs(cancel_meta))
        await asyncio.sleep(0)
        session["send_meta"].expire_time = -1
        self.assertFalse(await self.worker.fetch_finished_sending_reqs())
        self.assertFalse(cancel.done())
        self.assertFalse(self.worker.finished_sending_reqs)
        # No future callbacks may add writes once cancellation begins.
        await self.worker._layerwise_flush()
        self.assertEqual(len(active_session["futures"]), 1)
        release.set()
        await asyncio.wait_for(asyncio.gather(task, cancel), 1)
        self.assertEqual(self.worker.finished_sending_reqs, {"req"})
        self.assertEqual(sock.sent[-1][1].err_reqs, ["decode-req"])
        self.assertFalse(self.worker._layerwise_alloc_blocks)

    async def test_cleanup_waits_for_every_destination(self):
        self.connector.bind_connector_metadata(self.metadata)
        session = self._handshake()
        send_meta = session["send_meta"]
        send_meta.ready.set()
        send_meta.need_send = 2
        send_meta.sent = 1
        send_meta.sending = 1
        self.worker._finish_layerwise_send(send_meta)
        self.assertIn("xfer", self.worker._layerwise_alloc_blocks)
        self.assertFalse(self.worker.finished_sending_reqs)
        send_meta.sent = 2
        send_meta.sending = 0
        self.worker._finish_layerwise_send(send_meta)
        self.assertFalse(self.worker._layerwise_alloc_blocks)
        self.assertEqual(self.worker.finished_sending_reqs, {"req"})

    async def test_cancellation_has_one_completion_owner(self):
        self.connector.bind_connector_metadata(self.metadata)
        session = self._handshake()
        send_meta = session["send_meta"]
        send_meta.cancelled = True
        send_meta.ready.set()
        send_meta.need_send = send_meta.sent = 1
        self.worker._finish_layerwise_send(send_meta)
        self.assertFalse(self.worker.finished_sending_reqs)
        cancel = runtime.LayerwiseConnectorMetadata()
        cancel.reqs_not_processed.add("xfer")
        await self.worker.record_send_reqs(cancel)
        self.assertEqual(await self.worker.fetch_finished_sending_reqs(), {"req"})
        self.assertFalse(await self.worker.fetch_finished_sending_reqs())

    async def test_cancelled_pcp_non_owner_also_acknowledges_held_blocks(self):
        self.worker.pcp_rank = 1
        self.worker.pcp_size = 2
        self.worker._pcp_dummy_sender = True
        self.connector.bind_connector_metadata(self.metadata)
        self._handshake()
        cancel = runtime.LayerwiseConnectorMetadata()
        cancel.reqs_not_processed.add("xfer")
        await self.worker.record_send_reqs(cancel)
        self.assertEqual(self.worker.finished_sending_reqs, {"req"})
        self.assertFalse(self.worker._layerwise_sessions)
        self.assertFalse(self.worker._layerwise_alloc_blocks)

    async def test_failed_gpu_fence_does_not_submit_rdma(self):
        writes = []
        self.worker._send_blocks_async = lambda *args: writes.append(args)

        def fail():
            raise RuntimeError("event failed")

        with self.assertRaisesRegex(RuntimeError, "event failed"):
            runtime.LayerwiseWorker._send_layer_blocks(
                self.worker, SimpleNamespace(synchronize=fail), "d", [1], [2], [64]
            )
        self.assertFalse(writes)


class DecodeLifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.addCleanup(
            lambda: os.environ.pop("VLLM_HCU_MOONCAKE_LAYERWISE_DECODE", None)
        )
        self.addCleanup(
            lambda: os.environ.pop("VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS", None)
        )
        self.addCleanup(
            lambda: os.environ.pop("VLLM_HCU_MOONCAKE_LAYERWISE_D_STEP_MS", None)
        )
        self.worker = self._new_worker()

    def _new_worker(self):
        worker = runtime.LayerwiseWorker()
        worker.layerwise_enabled = False
        worker.is_kv_producer = False
        worker.is_kv_consumer = True
        worker.registered_layer_indices = list(range(16))
        worker._layerwise_wait_order = list(range(16))
        worker.finished_recving_reqs = set()
        worker._layerwise_recv_cv = threading.Condition()
        worker._layerwise_recv = {}
        worker._layerwise_recv_time = {}
        worker._layerwise_recv_sources = {}
        worker._layerwise_recv_required = {}
        worker._layerwise_active_pulls = {}
        worker._layerwise_recv_lifetimes = set()
        worker._layerwise_retired_recvs = set()
        worker._layerwise_drained_recvs = set()
        worker._layerwise_failed_recvs = {}
        worker._layerwise_failed_after_release = set()
        worker._layerwise_forward_req_ids = None
        worker._layerwise_decode_released = set()
        return worker

    def _pull_metas(self):
        return {
            "decode-req": SimpleNamespace(
                d_req_id="decode-req",
                transfer_id="xfer",
                pull_tasks_count=1,
                local_block_ids=[[7, 8]],
            )
        }

    async def test_layerwise_off_falls_back_to_the_core_counting_path(self):
        # 不带 ready_layers 的 CONTINUE、以及整份 FINISH 都按 Core 的计数走。
        pull_metas = self._pull_metas()
        self.worker.process_pulling_result(
            _Response(status=1, ok_reqs=["decode-req"]), pull_metas
        )
        self.assertEqual(pull_metas["decode-req"].pull_tasks_count, 0)
        self.assertEqual(self.worker.finished_recving_reqs, {"decode-req"})
        self.assertEqual(self.worker._layerwise_decode_released, set())

    async def test_bulk_continue_keeps_the_core_completion_path(self):
        # 逐层开关开着，但这一条 CONTINUE 带的是 ok_reqs（整份握手）。
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        pull_metas = self._pull_metas()
        self.worker.process_pulling_result(
            _Response(status=1, ok_reqs=["decode-req"]), pull_metas
        )
        self.assertEqual(pull_metas["decode-req"].pull_tasks_count, 0)
        self.assertEqual(self.worker.finished_recving_reqs, {"decode-req"})
        self.assertEqual(self.worker._layerwise_decode_released, set())

    async def test_layerwise_continue_records_progress_without_completing(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "2"
        pull_metas = self._pull_metas()
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=list(range(13)), ready_reqs=["decode-req"]),
            pull_metas,
        )
        # 剩 3 层 > 放行阈值 2：还不到开始的时候。
        self.assertEqual(self.worker._layerwise_decode_released, set())
        self.assertEqual(pull_metas["decode-req"].pull_tasks_count, 1)
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[13], ready_reqs=["decode-req"]),
            pull_metas,
        )
        self.assertEqual(self.worker._layerwise_decode_released, {"decode-req"})
        self.assertEqual(self.worker.finished_recving_reqs, {"decode-req"})

    async def test_finish_after_early_release_does_not_report_twice(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        pull_metas = self._pull_metas()
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[0], ready_reqs=["decode-req"]),
            pull_metas,
        )
        self.assertEqual(self.worker.finished_recving_reqs, {"decode-req"})
        self.worker.finished_recving_reqs.clear()
        self.worker.process_pulling_result(
            _Response(status=0, ok_reqs=["decode-req"]), pull_metas
        )
        self.assertEqual(self.worker.finished_recving_reqs, set())

    async def test_rejected_finish_completes_the_pull_as_a_load_error(self):
        # 校验失败只有 err_reqs。两条路径都要结束等待，并把块记成加载失败。
        for scheme in ("0", "1"):
            with self.subTest(scheme=scheme):
                os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = scheme
                self.worker.finished_recving_reqs = set()
                self.worker._load_error_blocks = set()
                self.worker._layerwise_decode_released = set()
                self.worker._layerwise_failed_recvs = {}
                pull_metas = self._pull_metas()
                self.worker.process_pulling_result(
                    _Response(
                        status=0,
                        err_reqs=["decode-req"],
                        err_msg="rejected",
                    ),
                    pull_metas,
                )
                self.assertEqual(pull_metas["decode-req"].pull_tasks_count, 0)
                self.assertEqual(self.worker.finished_recving_reqs, {"decode-req"})
                self.assertEqual(self.worker.take_load_error_blocks(), {7, 8})
                self.assertEqual(self.worker.take_load_error_blocks(), set())

    async def test_wait_for_layer_load_returns_once_every_layer_arrived(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        pull_metas = self._pull_metas()
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[0, 1, 2], ready_reqs=["decode-req"]),
            pull_metas,
        )
        # 第 1 层和它的下一层都已到：立刻返回。
        self.worker.wait_for_layer_load("model.layers.1.self_attn")
        # 第 5 层还没到：等它和第 6 层到达后放行。
        threading.Timer(
            0.05,
            lambda: self.worker.process_pulling_result(
                _Response(
                    status=1, ready_layers=[5, 6], ready_reqs=["decode-req"]
                ),
                self._pull_metas(),
            ),
        ).start()
        self.worker.wait_for_layer_load("model.layers.5.self_attn")
        self.assertIn(5, self.worker._layerwise_recv["decode-req"])

    async def test_wait_covers_the_next_layer_its_indexer_reads_early(self):
        # 原生钩子在第 i 层 attention 里等待，而第 i+1 层的 indexer 在下一个
        # 等待点之前就读缓存了，所以第 i 层的等待必须把 i+1 一起等上。
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[0, 1, 2, 3], ready_reqs=["decode-req"]),
            self._pull_metas(),
        )
        with self.assertRaises(TimeoutError):
            # 第 4 层还没到，第 3 层的等待点不能放行。
            self.worker.wait_for_layer_load("model.layers.3.self_attn")
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[4], ready_reqs=["decode-req"]),
            self._pull_metas(),
        )
        self.worker.wait_for_layer_load("model.layers.3.self_attn")

    async def test_forward_waits_for_the_first_layer_before_any_hook(self):
        # 第一层的 indexer 读缓存时还没有任何逐层等待点运行过。
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        self.worker._layerwise_wait_order = [30, 31]
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[31], ready_reqs=["decode-req"]),
            self._pull_metas(),
        )
        with self.assertRaises(TimeoutError):
            self.worker.wait_for_first_layer_load()
        threading.Timer(
            0.05,
            lambda: self.worker.process_pulling_result(
                _Response(status=1, ready_layers=[30], ready_reqs=["decode-req"]),
                self._pull_metas(),
            ),
        ).start()
        self.worker.wait_for_first_layer_load()

    async def test_bind_waits_for_the_first_layer_of_this_step(self):
        # forward 之前唯一的钩子就是绑定元数据，第一层必须在这里等到。
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[1, 2], ready_reqs=["decode-req"]),
            self._pull_metas(),
        )
        metadata = runtime.LayerwiseConnectorMetadata()
        metadata.layerwise_active_req_ids = {"decode-req"}
        connector = runtime.MooncakeConnector()
        connector.connector_worker = self.worker
        with self.assertRaises(TimeoutError):
            await asyncio.to_thread(connector.bind_connector_metadata, metadata)
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[0], ready_reqs=["decode-req"]),
            self._pull_metas(),
        )
        await asyncio.to_thread(connector.bind_connector_metadata, metadata)

    async def test_first_layer_wait_is_skipped_before_registration(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        self.worker._layerwise_wait_order = []
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[1], ready_reqs=["decode-req"]),
            self._pull_metas(),
        )
        self.worker.wait_for_first_layer_load()

    async def test_blocks_graph_question_follows_the_release(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=[0], ready_reqs=["decode-req"]),
            self._pull_metas(),
        )
        self.assertTrue(self.worker.layerwise_decode_blocks_graph(["decode-req"]))
        self.assertFalse(self.worker.layerwise_decode_blocks_graph(["other"]))
        self.worker.process_pulling_result(
            _Response(status=0, ok_reqs=["decode-req"]), self._pull_metas()
        )
        self.assertFalse(self.worker.layerwise_decode_blocks_graph(["decode-req"]))

    def _sources(self, count=2, required=2):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "0"
        pulls = self._pull_metas()
        pull = pulls["decode-req"]
        pull.pull_tasks_count = count
        self.worker._layerwise_recv_required["decode-req"] = required
        self.worker._layerwise_active_pulls["decode-req"] = pull
        self.worker._layerwise_recv_lifetimes.add("decode-req")
        return [runtime.SourcePullMetas(pulls, f"p-{i}") for i in range(count)]

    def _progress(self, source, layers=range(16)):
        self.worker.process_pulling_result(
            _Response(status=1, ready_layers=list(layers), ready_reqs=["decode-req"]),
            source,
        )

    async def test_sharded_tp_requires_both_sources_for_each_layer(self):
        first, second = self._sources()
        self._progress(first)
        self._progress(first)  # Repeated progress is not an extra shard.
        self.assertFalse(self.worker.finished_recving_reqs)
        self._progress(second, range(15))
        self.assertFalse(self.worker.finished_recving_reqs)
        self._progress(second, [15])
        self.assertEqual(self.worker.finished_recving_reqs, {"decode-req"})

    async def test_tp_by_pp_does_not_require_disjoint_pp_layers(self):
        sources = self._sources(count=4, required=2)
        # TP2 x PP2 -> D TP1 x PP1: each PP pair owns a different layer range.
        self._progress(sources[0], range(8))
        self._progress(sources[1], range(8, 16))
        self.assertFalse(self.worker.finished_recving_reqs)
        self._progress(sources[2], range(8))
        self._progress(sources[3], range(8, 16))
        self.assertEqual(self.worker.finished_recving_reqs, {"decode-req"})

    async def test_unknown_source_does_not_release_sharded_request(self):
        first, _ = self._sources()
        self._progress(dict(first))
        self.assertFalse(self.worker.finished_recving_reqs)

    async def test_completion_is_counted_once_per_source(self):
        first, second = self._sources()
        response = _Response(status=0, ok_reqs=["decode-req"])
        self.worker.process_pulling_result(response, first)
        self.worker.process_pulling_result(response, first)
        self.assertEqual(first["decode-req"].pull_tasks_count, 1)
        self.worker.process_pulling_result(response, second)
        self.assertEqual(first["decode-req"].pull_tasks_count, 0)

    async def test_cancel_after_release_waits_for_last_source(self):
        sources = self._sources()
        for source in sources:
            self._progress(source)
        self.worker.finished_recving_reqs.clear()
        await self.worker.retire_layerwise_receives({"decode-req"})
        self.assertFalse(self.worker.finished_recving_reqs)
        self.worker.process_pulling_result(
            _Response(status=0, ok_reqs=["decode-req"]), sources[0]
        )
        self.assertFalse(self.worker.finished_recving_reqs)
        self.worker.process_pulling_result(
            _Response(status=0, ok_reqs=["decode-req"]), sources[1]
        )
        self.assertFalse(self.worker.finished_recving_reqs)
        self.assertEqual(self.worker._layerwise_drained_recvs, {"decode-req"})
        self.assertFalse(self.worker._layerwise_active_pulls)
        self.assertFalse(self.worker._layerwise_recv_lifetimes)
        self.assertFalse(self.worker._layerwise_retired_recvs)

    async def test_success_reclaims_receive_state_at_retirement(self):
        for _ in range(50):
            sources = self._sources()
            for source in sources:
                self._progress(source)
            self.worker.finished_recving_reqs.clear()
            for source in sources:
                self.worker.process_pulling_result(
                    _Response(status=0, ok_reqs=["decode-req"]), source
                )
            self.assertFalse(self.worker.finished_recving_reqs)
            await self.worker.retire_layerwise_receives({"decode-req"})
            self.assertEqual(
                await self.worker.collect_layerwise_receive_results({"decode-req"}),
                ({"decode-req"}, None),
            )
        for state in (
            self.worker._layerwise_recv, self.worker._layerwise_recv_time,
            self.worker._layerwise_recv_sources, self.worker._layerwise_recv_required,
            self.worker._layerwise_active_pulls, self.worker._layerwise_recv_lifetimes,
            self.worker._layerwise_retired_recvs, self.worker._layerwise_failed_recvs,
            self.worker._layerwise_failed_after_release,
            self.worker._layerwise_decode_released,
            self.worker._layerwise_drained_recvs,
        ):
            self.assertFalse(state)

    async def test_source_error_wakes_waiter_but_retains_blocks_until_all_finish(self):
        first, second = self._sources()
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        self._progress(first, [0])
        self._progress(second, [0])
        self.worker.finished_recving_reqs.clear()
        self.worker.process_pulling_result(
            _Response(status=0, err_reqs=["decode-req"], err_msg="rdma failed"), first
        )
        self.assertFalse(self.worker.take_load_error_blocks())
        with self.assertRaisesRegex(RuntimeError, "KV receive failed"):
            self.worker.wait_for_layer_load("model.layers.1.indexer.k_cache")
        await self.worker.retire_layerwise_receives({"decode-req"})
        self.assertFalse(self.worker.finished_recving_reqs)
        self.worker.process_pulling_result(
            _Response(status=0, ok_reqs=["decode-req"]), second
        )
        self.assertEqual(self.worker.take_load_error_blocks(), {7, 8})
        self.assertFalse(self.worker.finished_recving_reqs)
        self.assertEqual(self.worker._layerwise_drained_recvs, {"decode-req"})

    async def test_native_socket_error_cannot_ack_unconfirmed_rdma_completion(self):
        sources = self._sources(count=1, required=1)
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        self._progress(sources[0], [0])
        self.worker.finished_recving_reqs.clear()
        await self.worker.receive_kv_from_single_worker("p-0", dict(sources[0]))
        self.assertEqual(sources[0]["decode-req"].pull_tasks_count, 1)
        self.assertFalse(self.worker.take_load_error_blocks())
        with self.assertRaisesRegex(RuntimeError, "KV receive failed"):
            self.worker.wait_for_layer_load("model.layers.1.indexer.k_cache")
        await self.worker.retire_layerwise_receives({"decode-req"})
        self.assertFalse(self.worker.finished_recving_reqs)
        self.assertIn("decode-req", self.worker._layerwise_active_pulls)

    async def test_native_bootstrap_return_cannot_strand_request(self):
        pulls = self._pull_metas()
        pulls["decode-req"].pull_tasks_count = 0
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        await self.worker.handle_new_engine_id("missing", pulls)
        self.assertEqual(pulls["decode-req"].pull_tasks_count, 0)
        self.assertEqual(self.worker.finished_recving_reqs, {"decode-req"})

    async def test_forward_waits_only_for_scheduled_requests(self):
        first, second = self._sources()
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "16"
        self._progress(first, [0])
        self._progress(second, [0])
        self.worker._layerwise_forward_req_ids = {"other"}
        self.worker.wait_for_layer_load("model.layers.15.self_attn")

    async def test_dispatch_counts_tp_shards_separately_from_pp_completion(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        self.worker._remote_agents = {"p": {
            0: {0: "tp0-pp0", 1: "tp0-pp1"},
            1: {0: "tp1-pp0", 1: "tp1-pp1"},
        }}
        addresses = []

        async def receive(address, _pulls):
            addresses.append(address)

        self.worker.receive_kv_from_single_worker = receive
        pulls = self._pull_metas()
        runtime._dispatch_receive(self.worker, "p", pulls, [0, 1], 1, False)
        await asyncio.sleep(0)
        self.assertEqual(len(addresses), 4)
        self.assertEqual(pulls["decode-req"].pull_tasks_count, 4)
        self.assertEqual(self.worker._layerwise_recv_required["decode-req"], 2)

    async def test_rotate_dispatch_failure_spares_the_groups_already_sent(self):
        # PCP 轮转按组派发。后一组选不到网卡时，前一组的 RDMA 还在进行，
        # 不能把它们也标成失败：调度器会去释放/重算 Prefill 正在写的块。
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        self.worker._tp_size = {"p": 1}
        self.worker._remote_pcp_info = {"p": (2, True)}
        # 只有 pcp rank 0 的虚拟 rank 有地址，rank 1 那一组会在派发时报错。
        self.worker._remote_agents = {"p": {0: {0: "tp0-pcp0"}}}
        dispatched = []

        async def receive(address, pulls):
            dispatched.append((address, sorted(pulls)))

        self.worker.receive_kv_from_single_worker = receive
        sent = SimpleNamespace(
            d_req_id="sent-req", transfer_id="xfer-e", pull_tasks_count=0,
            local_block_ids=[[1, 2]],
        )
        stranded = SimpleNamespace(
            d_req_id="stranded-req", transfer_id="xfer-a", pull_tasks_count=0,
            local_block_ids=[[3, 4]],
        )
        self.worker.receive_kv("p", {"sent-req": sent, "stranded-req": stranded})
        await asyncio.sleep(0)
        self.assertEqual(dispatched, [("tp0-pcp0", ["sent-req"])])
        # 只有选不到网卡的那一组被结掉。
        self.assertEqual(self.worker.finished_recving_reqs, {"stranded-req"})
        self.assertEqual(self.worker.take_load_error_blocks(), {3, 4})
        self.assertEqual(sent.pull_tasks_count, 1)
        self.assertNotIn("sent-req", self.worker._layerwise_failed_recvs)

    async def test_bootstrap_failure_is_reported_once_per_request(self):
        # 内核的 handle_new_engine_id 自己会把找不到引擎的请求结掉，兜底不能
        # 让 finished-recving 和失败块各报两次。
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        failures = []
        note_failed = self.worker._note_failed_layerwise_pull

        def counted(pull_meta):
            failures.append(pull_meta.d_req_id)
            return note_failed(pull_meta)

        self.worker._note_failed_layerwise_pull = counted

        async def native_handle(_self, engine_id, pull_metas):
            # 对应内核的 _fail_pull_metas：同一个 process_pulling_result。
            self.worker.process_pulling_result(
                _Response(
                    status=2, err_reqs=list(pull_metas), err_msg="engine not found"
                ),
                pull_metas,
            )

        pulls = self._pull_metas()
        with patch.object(_CoreWorker, "handle_new_engine_id", native_handle):
            await self.worker.handle_new_engine_id("missing", pulls)
        self.assertEqual(failures, ["decode-req"])
        # 再结一次账会把计数推到 -1，并把同一笔重复上报给调度器。
        self.assertEqual(pulls["decode-req"].pull_tasks_count, 0)
        self.assertEqual(self.worker.finished_recving_reqs, {"decode-req"})
        self.assertEqual(self.worker.take_load_error_blocks(), {7, 8})

    async def test_bind_and_get_finished_retire_native_receive_lifetime(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        pulls = self._pull_metas()
        metadata = runtime.LayerwiseConnectorMetadata()
        metadata.layerwise_active_req_ids = {"other"}
        metadata.reqs_to_recv["p"] = pulls
        connector = runtime.MooncakeConnector()
        connector.connector_worker = self.worker
        connector.bind_connector_metadata(metadata)
        self.assertIn("decode-req", self.worker._layerwise_active_pulls)
        self.assertEqual(self.worker._layerwise_forward_req_ids, {"other"})
        self.worker.receiver_loop = asyncio.get_running_loop()

        self.worker.process_pulling_result(
            _Response(status=0, ok_reqs=["decode-req"]), pulls
        )
        result = await asyncio.to_thread(connector.get_finished, set())
        self.assertEqual(result, (None, {"decode-req"}))
        # Retirement uses the independent drain channel, once per worker.
        result = await asyncio.to_thread(connector.get_finished, {"decode-req"})
        self.assertEqual(result, ({"decode-req"}, None))
        self.assertFalse(self.worker._layerwise_recv_lifetimes)

    async def test_failure_before_release_preserves_scheduler_recompute_path(self):
        first, second = self._sources()
        self.worker.process_pulling_result(
            _Response(status=0, err_reqs=["decode-req"], err_msg="failed"), first
        )
        self._progress(second)
        self.assertFalse(self.worker.finished_recving_reqs)
        self.worker.process_pulling_result(
            _Response(status=0, ok_reqs=["decode-req"]), second
        )
        self.assertEqual(self.worker.take_load_error_blocks(), {7, 8})
        self.worker.wait_for_layer_load("model.layers.5.self_attn")

    def _native_scheduler(self, external_tokens=31, allocate=True):
        """Replay native allocation, cancellation and block-release methods."""
        native = core_contract.MooncakeConnectorScheduler
        for name in ("update_state_after_alloc", "request_finished"):
            self.enterContext(patch.object(_CoreScheduler, name, getattr(native, name)))
        scheduler = runtime.LayerwiseScheduler()
        scheduler.is_kv_consumer = True
        scheduler.is_kv_producer = False
        scheduler.layerwise_enabled = False
        scheduler._layerwise_alloc = {}
        scheduler._layerwise_recv_requests = set()
        scheduler._layerwise_retired_requests = set()
        scheduler._reqs_need_recv = {}
        request = SimpleNamespace(
            request_id="decode-req", status="waiting",
            kv_transfer_params={
                "do_remote_prefill": True, "transfer_id": "xfer",
                "remote_engine_id": "p", "remote_bootstrap_addr": "http://p",
            },
        )
        if allocate:
            scheduler.update_state_after_alloc(request, SimpleNamespace(
                get_unhashed_block_ids_all_groups=lambda: [[7, 8]],
            ), external_tokens)
        connector = runtime.MooncakeConnector()
        connector.connector_scheduler = scheduler
        connector.connector_worker = self.worker
        engine = core_contract.Scheduler()
        engine.connector = connector
        engine.requests = {request.request_id: request}
        engine.finished_recving_kv_req_ids = set()
        freed = []

        def free(req):
            freed.append(req.request_id)
            del engine.requests[req.request_id]

        engine._free_blocks = free
        return scheduler, request, engine, freed

    async def test_cancel_before_progress_cannot_free_until_every_source_drains(self):
        sources = self._sources()
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "2"
        scheduler, request, engine, freed = self._native_scheduler()
        request.status = "cancelled"
        self.assertEqual(scheduler.request_finished(request, [[7, 8]]), (True, None))
        await self.worker.collect_layerwise_receive_results({"decode-req"})
        for source in sources:
            self._progress(source, range(14))
        engine._update_from_kv_xfer_finished(_kv_output(
            await self.worker.collect_layerwise_receive_results(set())
        ))
        self.assertFalse(freed)
        self.assertEqual(sources[0]["decode-req"].pull_tasks_count, 2)
        for index, source in enumerate(sources):
            self.worker.process_pulling_result(
                _Response(status=0, ok_reqs=["decode-req"]), source
            )
            result = await self.worker.collect_layerwise_receive_results(set())
            engine._update_from_kv_xfer_finished(_kv_output(result))
            self.assertEqual(freed, [] if index == 0 else ["decode-req"])
        self.assertFalse(scheduler._layerwise_retired_requests)

    async def test_ready_already_queued_when_scheduler_cancels_is_filtered(self):
        sources = self._sources()
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "2"
        scheduler, request, engine, freed = self._native_scheduler()
        for source in sources:
            self._progress(source, range(14))
        queued = _kv_output(await self.worker.collect_layerwise_receive_results(set()))
        self.assertEqual(queued.finished_recving, {"decode-req"})
        request.status = "cancelled"
        scheduler.request_finished(request, [[7, 8]])
        engine._update_from_kv_xfer_finished(queued)
        self.assertFalse(freed)
        await self.worker.collect_layerwise_receive_results({"decode-req"})
        for source in sources:
            self.worker.process_pulling_result(
                _Response(status=0, ok_reqs=["decode-req"]), source
            )
        result = await self.worker.collect_layerwise_receive_results(set())
        self.assertEqual(result, ({"decode-req"}, None))
        engine._update_from_kv_xfer_finished(_kv_output(result))
        self.assertEqual(freed, ["decode-req"])

    async def test_tp_pp_aggregation_handles_cancel_between_worker_ready_reports(self):
        first_worker = self.worker
        second_worker = self._new_worker()
        first_sources = self._sources()
        self.worker = second_worker
        second_sources = self._sources()
        self.worker = first_worker
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"] = "2"
        scheduler, request, engine, freed = self._native_scheduler()
        aggregator = core_contract.KVOutputAggregator(expected_finished_count=2)

        async def step(retired=()):
            outputs = [SimpleNamespace(kv_connector_output=_kv_output(
                await worker.collect_layerwise_receive_results(retired)
            )) for worker in (first_worker, second_worker)]
            output = aggregator.aggregate(outputs).kv_connector_output
            engine._update_from_kv_xfer_finished(output)

        for source in first_sources:
            self._progress(source, range(14))
        await step()
        self.assertEqual(aggregator._recv_remaining_count, {"decode-req": 1})
        request.status = "cancelled"
        scheduler.request_finished(request, [[7, 8]])
        await step({"decode-req"})
        for worker, sources in (
            (first_worker, first_sources), (second_worker, second_sources),
        ):
            for source in sources:
                worker.process_pulling_result(
                    _Response(status=0, ok_reqs=["decode-req"]), source
                )
                await step()
                if worker is first_worker or source is sources[0]:
                    self.assertFalse(freed)
        self.assertEqual(freed, ["decode-req"])
        self.assertFalse(aggregator._recv_remaining_count)
        self.assertFalse(aggregator._send_remaining_count)
        self.assertFalse(scheduler._layerwise_retired_requests)
        for worker in (first_worker, second_worker):
            self.assertFalse(worker._layerwise_recv_lifetimes)
            self.assertFalse(worker._layerwise_active_pulls)
        await step()
        self.assertEqual(freed, ["decode-req"])

    async def test_successful_receive_only_frees_after_request_retirement(self):
        sources = self._sources()
        scheduler, request, engine, freed = self._native_scheduler()
        for source in sources:
            self._progress(source)
        engine._update_from_kv_xfer_finished(_kv_output(
            await self.worker.collect_layerwise_receive_results(set())
        ))
        self.assertEqual(engine.finished_recving_kv_req_ids, {"decode-req"})
        for source in sources:
            self.worker.process_pulling_result(
                _Response(status=0, ok_reqs=["decode-req"]), source
            )
        self.assertEqual(await self.worker.collect_layerwise_receive_results(set()),
                         (None, None))
        self.assertFalse(freed)
        request.status = "length_capped"
        self.assertEqual(scheduler.request_finished(request, [[7, 8]]), (True, None))
        engine._update_from_kv_xfer_finished(_kv_output(
            await self.worker.collect_layerwise_receive_results({"decode-req"})
        ))
        self.assertEqual(freed, ["decode-req"])

    async def test_empty_notifications_never_report_receive_or_retain_d_blocks(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        for full_hit in (False, True):
            for outcome in ("success", "error", "bootstrap"):
                with self.subTest(full_hit=full_hit, outcome=outcome):
                    scheduler, request, engine, freed = self._native_scheduler(
                        external_tokens=0, allocate=full_hit,
                    )
                    if full_hit:
                        request.status = "running"
                    else:
                        request.status = "cancelled"
                        self.assertEqual(scheduler.request_finished(request, []),
                                         (False, None))
                        del engine.requests[request.request_id]
                    _, blocks = scheduler._reqs_need_recv[request.request_id]
                    self.assertFalse(any(blocks))
                    pulls = self._pull_metas()
                    pulls["decode-req"].local_block_ids = blocks
                    metadata = runtime.LayerwiseConnectorMetadata()
                    metadata.layerwise_active_req_ids = set()
                    metadata.reqs_to_recv["p"] = pulls
                    engine.connector.bind_connector_metadata(metadata)
                    if outcome == "bootstrap":
                        await self.worker.handle_new_engine_id("missing", pulls)
                    else:
                        scoped = runtime.SourcePullMetas(pulls, "p-0")
                        field = "ok_reqs" if outcome == "success" else "err_reqs"
                        self.worker.process_pulling_result(
                            _Response(status=0, **{field: ["decode-req"]}), scoped,
                        )
                    result = await self.worker.collect_layerwise_receive_results(
                        {"decode-req"}
                    )
                    engine._update_from_kv_xfer_finished(_kv_output(result))
                    self.assertEqual(result, (None, None))
                    self.assertEqual(pulls["decode-req"].pull_tasks_count, 0)
                    self.assertFalse(self.worker.take_load_error_blocks())
                    self.assertFalse(self.worker._layerwise_recv_lifetimes)
                    self.assertFalse(scheduler._layerwise_recv_requests)
                    self.assertFalse(scheduler._layerwise_retired_requests)
                    self.assertFalse(freed)
                    if full_hit:
                        self.assertEqual(scheduler.request_finished(request, [[7, 8]]),
                                         (False, None))

    async def test_native_failure_callbacks_cannot_forge_source_drain(self):
        for callback in ("_fail_pull_metas", "_handle_failed_recv"):
            with self.subTest(callback=callback):
                self.worker = self._new_worker()
                sources = self._sources(count=1, required=1)
                source = sources[0]
                args = ("lost socket",) if callback == "_fail_pull_metas" else (
                    ["decode-req"], "lost socket",
                )

                async def native_receive(_self, _address, scoped):
                    getattr(_self, callback)(scoped, *args)

                with patch.object(_CoreWorker, "receive_kv_from_single_worker",
                                  native_receive):
                    await self.worker.receive_kv_from_single_worker("p-0", source)
                await self.worker.retire_layerwise_receives({"decode-req"})
                self.assertEqual(source["decode-req"].pull_tasks_count, 1)
                self.assertFalse(self.worker.take_load_error_blocks())
                self.assertEqual(await self.worker.collect_layerwise_receive_results(set()),
                                 (None, None))
                self.assertIn("decode-req", self.worker._layerwise_active_pulls)

    async def test_dispatch_empty_notification_does_not_create_receive_lifetime(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        self.worker._remote_agents = {"p": {0: {0: "p-0"}, 1: {0: "p-1"}}}
        pulls = self._pull_metas()
        pulls["decode-req"].local_block_ids = [[]]

        async def receive(address, metas):
            scoped = runtime.SourcePullMetas(metas, address)
            self._progress(scoped)
            self.worker.process_pulling_result(
                _Response(status=0, ok_reqs=["decode-req"]), scoped
            )

        self.worker.receive_kv_from_single_worker = receive
        runtime._dispatch_receive(self.worker, "p", pulls, [0, 1], 1, False)
        await asyncio.sleep(0)
        self.assertEqual(pulls["decode-req"].pull_tasks_count, 0)
        self.assertEqual(await self.worker.collect_layerwise_receive_results({"decode-req"}),
                         (None, None))
        for state in (
            self.worker._layerwise_recv_lifetimes, self.worker._layerwise_active_pulls,
            self.worker._layerwise_recv_required, self.worker._layerwise_recv,
            self.worker._layerwise_failed_recvs,
        ):
            self.assertFalse(state)

    async def test_native_bootstrap_callbacks_complete_once(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        for callback in ("_fail_pull_metas", "_handle_failed_recv"):
            with self.subTest(callback=callback):
                self.worker = self._new_worker()
                pulls = self._pull_metas()
                pulls["decode-req"].pull_tasks_count = 0

                async def native_bootstrap(_self, _engine, metas):
                    args = ("missing",) if callback == "_fail_pull_metas" else (
                        list(metas), "missing",
                    )
                    getattr(_self, callback)(metas, *args)

                with patch.object(_CoreWorker, "handle_new_engine_id", native_bootstrap):
                    await self.worker.handle_new_engine_id("missing", pulls)
                self.assertEqual(pulls["decode-req"].pull_tasks_count, 0)
                self.assertEqual(await self.worker.collect_layerwise_receive_results(set()),
                                 (None, {"decode-req"}))
                self.assertEqual(self.worker.take_load_error_blocks(), {7, 8})


class LayerOrderWaitTest(unittest.TestCase):
    """注册后的层号顺序决定每个等待点要多等哪一层。"""

    def setUp(self):
        self.worker = runtime.LayerwiseWorker()
        self.worker.is_kv_consumer = True
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        self.addCleanup(
            lambda: os.environ.pop("VLLM_HCU_MOONCAKE_LAYERWISE_DECODE", None)
        )

    def test_registration_keeps_one_entry_per_layer_in_order(self):
        # 主 KV 和 indexer cache 共用层号，PP 上只注册本地的一段。
        self.worker.registered_layer_indices = [31, 30, 31, 30, 32]
        caches = {"model.layers.30.self_attn": object()}
        self.worker.register_kv_caches(caches)
        self.assertEqual(self.worker._layerwise_wait_order, [30, 31, 32])
        # Core 的注册照常进行。
        self.assertIs(self.worker.registered_caches, caches)

    def test_each_wait_point_covers_the_following_layer(self):
        self.worker._layerwise_wait_order = [30, 31, 32]
        self.assertEqual(self.worker._layerwise_wait_targets(30), {30, 31})
        self.assertEqual(self.worker._layerwise_wait_targets(31), {31, 32})
        # 最后一层没有下一层。
        self.assertEqual(self.worker._layerwise_wait_targets(32), {32})

    def test_producer_registration_leaves_the_order_empty(self):
        self.worker.is_kv_consumer = False
        self.worker.registered_layer_indices = [0, 1]
        self.worker.register_kv_caches({})
        self.assertEqual(self.worker._layerwise_wait_order, [])


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.scheduler = runtime.LayerwiseScheduler()
        self.scheduler.layerwise_enabled = True
        self.scheduler._layerwise_alloc = {}
        self.scheduler._layerwise_recv_requests = set()
        self.scheduler._layerwise_retired_requests = set()

    def _output(self, tokens, computed=0, new_blocks=None, resumed=False):
        return SimpleNamespace(
            num_scheduled_tokens={"req": tokens},
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req"], new_block_ids=[new_blocks],
                num_computed_tokens=[computed],
                resumed_req_ids={"req"} if resumed else set(),
            ),
        )

    def test_alloc_is_held_until_the_final_table(self):
        request = SimpleNamespace(
            request_id="req",
            num_prompt_tokens=200,
            kv_transfer_params={
                "do_remote_decode": True,
                "transfer_id": "xfer",
                "layerwise_notify_url": "http://proxy/notify",
            },
        )
        blocks = SimpleNamespace(
            get_block_ids_all_groups=lambda: [[1, 2, 3]],
            get_unhashed_block_ids_all_groups=lambda: [[1, 2, 3]],
        )
        self.scheduler.update_state_after_alloc(request, blocks, 0)
        meta = self.scheduler.build_connector_meta(self._output(40))
        self.assertEqual(meta.layerwise_alloc["req"], ("xfer", [[1, 2, 3]]))
        self.assertEqual(meta.layerwise_notify["xfer"], "http://proxy/notify")
        # 3 * 16 = 48 < 200：分块还没覆盖 prompt。
        self.assertEqual(meta.layerwise_blocks_final, set())

    def test_final_chunk_is_marked_final(self):
        request = SimpleNamespace(
            request_id="req",
            num_prompt_tokens=32,
            kv_transfer_params={"do_remote_decode": True, "transfer_id": "xfer"},
        )
        blocks = SimpleNamespace(get_block_ids_all_groups=lambda: [[1, 2]])
        self.scheduler.update_state_after_alloc(request, blocks, 0)
        meta = self.scheduler.build_connector_meta(self._output(32))
        self.assertEqual(meta.layerwise_blocks_final, {"xfer"})

    def test_layerwise_off_does_not_add_metadata(self):
        self.scheduler.layerwise_enabled = False
        request = SimpleNamespace(
            request_id="req",
            num_prompt_tokens=32,
            kv_transfer_params={"do_remote_decode": True, "transfer_id": "xfer"},
        )
        blocks = SimpleNamespace(get_block_ids_all_groups=lambda: [[1, 2]])
        self.scheduler.update_state_after_alloc(request, blocks, 0)
        meta = self.scheduler.build_connector_meta(None)
        self.assertFalse(hasattr(meta, "layerwise_alloc"))

    def _allocate(self, prompt=31, blocks=None):
        request = SimpleNamespace(
            request_id="req", num_prompt_tokens=prompt, num_computed_tokens=0,
            status="cancelled",
            kv_transfer_params={"do_remote_decode": True, "transfer_id": "xfer"},
        )
        full = blocks or [[1, 2]]
        self.scheduler.update_state_after_alloc(
            request, SimpleNamespace(get_block_ids=lambda: full), 0
        )
        return request

    def test_block_capacity_does_not_make_29_of_31_tokens_final(self):
        request = self._allocate()
        first = self.scheduler.build_connector_meta(self._output(29))
        self.assertEqual(first.layerwise_blocks_final, set())
        self.assertEqual(first.layerwise_alloc["req"], ("xfer", [[1, 2]]))
        self.assertIn("req", self.scheduler._layerwise_alloc)
        request.num_computed_tokens = 31  # Output has the authoritative start.
        last = self.scheduler.build_connector_meta(self._output(2, computed=29))
        self.assertEqual(last.layerwise_blocks_final, {"xfer"})
        self.assertEqual(last.layerwise_alloc["req"], first.layerwise_alloc["req"])

    def test_running_chunks_append_blocks_and_resume_replaces_them(self):
        self._allocate(prompt=80, blocks=[[1]])
        self.scheduler.build_connector_meta(self._output(16))
        growing = self.scheduler.build_connector_meta(
            self._output(16, computed=16, new_blocks=[[2]])
        )
        self.assertEqual(growing.layerwise_alloc["req"][1], [[1, 2]])
        resumed = self.scheduler.build_connector_meta(
            self._output(16, new_blocks=[[8]], resumed=True)
        )
        self.assertEqual(resumed.layerwise_alloc["req"][1], [[8]])

    def test_unscheduled_requests_do_not_publish_stale_final_epochs(self):
        self._allocate()
        output = SimpleNamespace(num_scheduled_tokens={})
        meta = self.scheduler.build_connector_meta(output)
        self.assertFalse(meta.layerwise_alloc)
        self.assertFalse(meta.layerwise_blocks_final)

    def test_cancelled_producer_defers_free_and_removes_scheduler_state(self):
        request = self._allocate()
        self.assertEqual(self.scheduler.request_finished(request, [[1, 2]]), (True, None))
        self.assertEqual(self.scheduler.not_processed, {"xfer"})
        self.assertFalse(self.scheduler._layerwise_alloc)

    def test_consumer_defers_free_after_early_release(self):
        os.environ["VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"] = "1"
        self.addCleanup(os.environ.pop, "VLLM_HCU_MOONCAKE_LAYERWISE_DECODE", None)
        self.scheduler.layerwise_enabled = False
        self.scheduler.is_kv_producer = False
        self.scheduler.is_kv_consumer = True
        request = SimpleNamespace(
            request_id="req", kv_transfer_params={
                "do_remote_prefill": True, "transfer_id": "xfer",
                "remote_engine_id": "p", "remote_bootstrap_addr": "http://p",
            },
        )
        self.scheduler.update_state_after_alloc(request, SimpleNamespace(), 31)
        self.assertEqual(self.scheduler.request_finished(request, [[7, 8]]), (True, None))
        self.assertFalse(self.scheduler._layerwise_recv_requests)

    def test_native_full_table_getter_preserves_cached_prefix(self):
        request = self._allocate()
        self.scheduler.update_state_after_alloc(request, SimpleNamespace(
            get_block_ids=lambda: [[1, 2]],
            get_unhashed_block_ids_all_groups=lambda: [[2]],
        ), 0)
        meta = self.scheduler.build_connector_meta(self._output(31))
        self.assertEqual(meta.layerwise_alloc["req"][1], [[1, 2]])


if __name__ == "__main__":
    unittest.main()
