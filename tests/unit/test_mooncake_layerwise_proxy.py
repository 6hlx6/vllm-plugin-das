# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
from __future__ import annotations

import copy
import importlib.util
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx


_PROXY_PATH = (
    Path(__file__).resolve().parents[2]
    / "examples/disaggregated_serving_mooncake_layerwise/mooncake_layerwise_proxy.py"
)
_SPEC = importlib.util.spec_from_file_location("layerwise_proxy_test_target", _PROXY_PATH)
proxy = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(proxy)


def _slot():
    return {
        "notify": threading.Event(),
        "prefill_done": threading.Event(),
        "ready": threading.Event(),
        "payload": None,
        "prefill": None,
    }


class LayerwiseProxyTest(unittest.TestCase):
    def setUp(self):
        proxy._PENDING.clear()
        proxy._ENGINE_IDS.clear()

    def tearDown(self):
        proxy._PENDING.clear()
        proxy._ENGINE_IDS.clear()

    def test_benchmark_prefill_is_valid_and_client_request_is_preserved(self):
        for limit in ("max_tokens", "max_completion_tokens"):
            with self.subTest(limit=limit):
                body = {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "test"}],
                    limit: 16,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                original = copy.deepcopy(body)
                slot = _slot()
                proxy._PENDING["test-transfer"] = slot
                response = httpx.Response(200, json={"choices": []})
                with patch.object(proxy.httpx, "post", return_value=response) as post:
                    proxy._run_prefill(body, "test-transfer", "/v1/chat/completions")
                sent = post.call_args.kwargs["json"]
                self.assertFalse(sent["stream"])
                self.assertNotIn("stream_options", sent)
                self.assertEqual(sent[limit], 1)
                self.assertEqual(body, original)
                self.assertTrue(slot["prefill_done"].is_set())
                self.assertTrue(slot["ready"].is_set())
                with patch.object(proxy.httpx, "stream") as stream:
                    proxy._forward_decode(body, {"transfer_id": "test-transfer"},
                                          "/v1/chat/completions")
                decode_body = stream.call_args.kwargs["json"]
                self.assertTrue(decode_body["stream"])
                self.assertEqual(decode_body[limit], 16)
                self.assertEqual(decode_body["stream_options"], body["stream_options"])

    def test_discovered_engine_ids_let_decode_start_without_waiting(self):
        proxy._ENGINE_IDS[0] = "test-engine"
        params = proxy._decode_params_from_local("test-transfer")
        self.assertEqual(params["remote_engine_id"], "test-engine")
        self.assertTrue(params["do_remote_prefill"])
        self.assertFalse(params["do_remote_decode"])
        self.assertEqual(params["transfer_id"], "test-transfer")
        self.assertTrue(params["remote_bootstrap_addr"].endswith(":8998"))

        # Prefill stays blocked; decode must still be forwarded immediately.
        handler = object.__new__(proxy._Handler)
        handler._write = Mock()
        blocked = threading.Event()

        def start_thread(*, target, args, **kwargs):
            return Mock(start=blocked.set)

        with (
            patch.object(proxy, "_refresh_prefiller_engine_id", return_value=False),
            patch.object(proxy.threading, "Thread", side_effect=start_thread),
            patch.object(proxy, "_forward_decode") as decode,
            patch.object(proxy._Handler, "_write_stream"),
            patch.object(proxy, "_wait_for_prefill") as wait,
            patch.object(proxy.httpx, "post"),
        ):
            decode.return_value.__enter__.return_value.iter_bytes.return_value = []
            handler._handle_request({"stream": True}, "/v1/chat/completions")
        decode.assert_called_once()
        self.assertEqual(
            decode.call_args.args[1]["remote_engine_id"], "test-engine"
        )
        wait.assert_not_called()
        self.assertTrue(blocked.is_set())

    def test_query_refresh_replaces_stale_engine_id_before_decode(self):
        proxy._ENGINE_IDS[0] = "stale-engine"
        response = httpx.Response(
            200,
            json={"0": {"engine_id": "new-engine"}},
            request=httpx.Request("GET", "http://127.0.0.1:8998/query"),
        )
        handler = object.__new__(proxy._Handler)
        handler._write = Mock()

        def start_thread(*, target, args, **kwargs):
            return Mock(start=lambda: None)

        with (
            patch.object(proxy.httpx, "get", return_value=response),
            patch.object(proxy.threading, "Thread", side_effect=start_thread),
            patch.object(proxy, "_forward_decode") as decode,
            patch.object(proxy._Handler, "_write_stream"),
        ):
            decode.return_value.__enter__.return_value.iter_bytes.return_value = []
            handler._handle_request({"stream": True}, "/v1/chat/completions")
        self.assertEqual(decode.call_args.args[1]["remote_engine_id"], "new-engine")
        self.assertEqual(proxy._ENGINE_IDS[0], "new-engine")

    def test_discover_prefiller_reads_engine_ids_from_query(self):
        response = httpx.Response(
            200,
            json={"0": {"engine_id": "eng-a"}, "1": {"engine_id": "eng-b"}},
            request=httpx.Request("GET", "http://127.0.0.1:8998/query"),
        )
        with patch.object(proxy.httpx, "get", return_value=response):
            proxy._discover_prefiller(timeout_s=0.1)
        self.assertEqual(proxy._ENGINE_IDS, {0: "eng-a", 1: "eng-b"})

    def test_discover_prefiller_gives_up_and_keeps_notify_fallback(self):
        with patch.object(proxy.httpx, "get", side_effect=httpx.ConnectError("x")):
            proxy._discover_prefiller(timeout_s=0.0)
        self.assertEqual(proxy._ENGINE_IDS, {})
        self.assertIsNone(proxy._decode_params_from_local("test-transfer"))

    def test_prefill_error_wakes_without_notify_timeout(self):
        slot = _slot()
        slot["prefill"] = {"status": 400, "body": {"error": "invalid request"}}
        slot["prefill_done"].set()
        slot["ready"] = Mock()
        self.assertFalse(proxy._wait_for_prefill(slot, "test-transfer"))
        slot["ready"].wait.assert_not_called()

    def test_bulk_fallback_wakes_on_metadata(self):
        slot = _slot()
        slot["prefill"] = {
            "status": 200,
            "body": {"kv_transfer_params": {
                "remote_engine_id": "test-engine",
                "remote_bootstrap_addr": "http://prefill:8998",
            }},
        }
        slot["prefill_done"].set()
        slot["ready"] = Mock()
        self.assertFalse(proxy._wait_for_prefill(slot, "test-transfer"))
        slot["ready"].wait.assert_not_called()

    def test_prefill_without_metadata_still_waits_for_late_notify(self):
        slot = _slot()
        slot["prefill"] = {"status": 200, "body": {"kv_transfer_params": None}}
        slot["prefill_done"].set()
        slot["ready"] = Mock()

        def notify(_timeout):
            slot["payload"] = {"remote_engine_id": "test-engine"}
            slot["notify"].set()

        slot["ready"].wait.side_effect = notify
        self.assertTrue(proxy._wait_for_prefill(slot, "test-transfer"))
        slot["ready"].wait.assert_called_once()

    def test_early_notify_does_not_wait_for_prefill_completion(self):
        slot = _slot()
        slot["payload"] = {"remote_engine_id": "test-engine"}
        slot["notify"].set()
        slot["ready"] = Mock()
        self.assertTrue(proxy._wait_for_prefill(slot, "test-transfer"))
        self.assertFalse(slot["prefill_done"].is_set())
        slot["ready"].wait.assert_not_called()

    def test_upstream_failures_are_visible_and_pending_state_is_cleaned(self):
        cases = (
            httpx.Response(400, json={"error": "stream options require streaming"}),
            httpx.ConnectError("prefiller unreachable"),
        )
        for result in cases:
            with self.subTest(result=result):
                handler = object.__new__(proxy._Handler)
                handler._write = Mock()
                # Run the producer synchronously so a missing wake fails immediately.
                def start_thread(*, target, args, **kwargs):
                    return Mock(start=lambda: target(*args))

                post_kwargs = ({"side_effect": result} if isinstance(result, Exception)
                               else {"return_value": result})
                with (
                    patch.object(proxy.threading, "Thread", side_effect=start_thread),
                    patch.object(proxy.httpx, "post", **post_kwargs),
                    patch.object(proxy, "_forward_decode") as decode,
                ):
                    handler._handle_request({"stream": True}, "/v1/chat/completions")
                status, payload, _ = handler._write.call_args.args
                detail = json.loads(payload)
                self.assertEqual(status, 502)
                self.assertEqual(detail["error"], "Prefill request failed")
                if isinstance(result, Exception):
                    self.assertEqual(detail["prefill"]["error"], str(result))
                else:
                    self.assertEqual(detail["prefill"]["status"], 400)
                    self.assertEqual(detail["prefill"]["body"], result.json())
                decode.assert_not_called()
                self.assertFalse(proxy._PENDING)


if __name__ == "__main__":
    unittest.main()
