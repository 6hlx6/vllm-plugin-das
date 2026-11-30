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
import threading
import unittest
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
    "_alloc_covers_prompt",
    "_apply_alloc_to_layerwise_sessions",
    "pcp_sender_rank",
    "layerwise_pcp_rotate_enabled",
    "group_reqs_by_pcp_sender",
    "replicated_pcp_send_skipped",
    "_layerwise_send_limits",
    "_layerwise_decode_scheme_enabled",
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
    "layerwise_decode_blocks_graph",
    "_note_layerwise_decode_progress",
    "_layerwise_decode_take_finish",
    "process_pulling_result",
    "_record_failed_pulls",
    "take_load_error_blocks",
    "receive_kv",
}

_CONNECTOR_METHODS = {
    "requires_piecewise_for_cudagraph",
    "bind_connector_metadata",
    "save_kv_layer",
    "wait_for_layer_load",
    "layerwise_decode_blocks_graph",
    "wait_for_save",
}

_SCHEDULER_METHODS = {
    "_layerwise_alloc_groups",
    "update_state_after_alloc",
    "build_connector_meta",
}

_METADATA_METHODS = {"__init__"}


class _CoreConnector:
    def bind_connector_metadata(self, metadata):
        self._connector_metadata = metadata

    def wait_for_save(self):
        return None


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
        self.registered_layer_indices = []
        self._remote_agents = {}
        self._tp_size = {}
        self._pending_bootstrap_queries = {}
        self.transfer_topo = SimpleNamespace(
            handshake_target_ranks=lambda size: list(range(size))
        )

    async def send_kv_to_decode(self, identity, sock, meta):
        raise AssertionError("core bulk path must not run in layerwise tests")


def _load():
    tree = ast.parse(_SOURCE.read_text(encoding="utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _FUNCTIONS:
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
        "extract_layer_index": lambda name: int(re.search(r"layers\.(\d+)", name)[1]),
        "_LAYERWISE_SEND_GROUP": 8,
        "_LAYERWISE_MAX_LAYERS_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS",
        "_LAYERWISE_DECODE_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_DECODE",
        "_LAYERWISE_D_LATE_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS",
        "_LAYERWISE_D_STEP_MS_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_D_STEP_MS",
        "_LAYERWISE_D_SLACK_MS_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_D_SLACK_MS",
        "_LAYERWISE_D_EAGER_WAIT_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_D_EAGER_WAIT",
        "_LAYERWISE_PCP_ROTATE_ENV": "VLLM_HCU_MOONCAKE_LAYERWISE_PCP_ROTATE",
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

class AllocTest(unittest.TestCase):
    def test_prompt_coverage_uses_the_longest_group(self):
        self.assertTrue(runtime._alloc_covers_prompt([[1, 2], [3]], 16, 32))
        self.assertFalse(runtime._alloc_covers_prompt([[1], [3]], 16, 32))
        self.assertFalse(runtime._alloc_covers_prompt([], 16, 32))
        self.assertFalse(runtime._alloc_covers_prompt([[1]], 16, 0))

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


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.scheduler = runtime.LayerwiseScheduler()
        self.scheduler.layerwise_enabled = True
        self.scheduler._layerwise_alloc = {}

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
        meta = self.scheduler.build_connector_meta(None)
        self.assertEqual(meta.layerwise_alloc["req"], ("xfer", [[1, 2, 3]]))
        self.assertEqual(meta.layerwise_notify["xfer"], "http://proxy/notify")
        # 3 * 16 = 48 < 200：分块还没覆盖 prompt。
        self.assertEqual(meta.layerwise_blocks_final, set())

    def test_partial_chunk_is_not_marked_final(self):
        request = SimpleNamespace(
            request_id="req",
            num_prompt_tokens=32,
            kv_transfer_params={"do_remote_decode": True, "transfer_id": "xfer"},
        )
        blocks = SimpleNamespace(get_block_ids_all_groups=lambda: [[1, 2]])
        self.scheduler.update_state_after_alloc(request, blocks, 0)
        meta = self.scheduler.build_connector_meta(None)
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


if __name__ == "__main__":
    unittest.main()
