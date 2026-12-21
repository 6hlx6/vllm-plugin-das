# SPDX-License-Identifier: Apache-2.0
"""Exercise Core's actual sender queue/readiness/ACK flow on CPU."""

import asyncio
from collections import OrderedDict
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das import hy4_pcp_mooncake as owned
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector as native,
)


class ReadyEvent(asyncio.Event):
    def __init__(self):
        super().__init__()
        self.wait_started = asyncio.Event()

    async def wait(self):
        self.wait_started.set()
        return await super().wait()


@pytest.mark.parametrize("producer", [True, False])
def test_progress_policy_is_published_before_native_threads_start(
    monkeypatch, producer
):
    cfg = NS(
        model_config=NS(
            hf_config=NS(model_type="hy_v4", hy4_standard_vl=True),
            enforce_eager=True,
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=16 if producer else 1,
            data_parallel_size=1 if producer else 16,
            data_parallel_rank=0,
            enable_expert_parallel=True,
            all2all_backend="deepep_high_throughput",
        ),
        kv_transfer_config=NS(
            kv_connector="MooncakeConnector",
            kv_connector_module_path="hcu_vllm_das.hy4_pcp_mooncake",
            kv_role="kv_producer" if producer else "kv_consumer",
        ),
    )
    seen = []

    def initialize(self, *args):
        seen.append((self._ready_sends_enabled, len(self._native_send_tasks)))
        assert self._ready_send_slots is None

    monkeypatch.setattr(owned, "_init_native", initialize)
    monkeypatch.setattr(
        owned, "get_pcp_group", lambda: NS(world_size=16, rank_in_group=0)
    )
    monkeypatch.setattr(native.MooncakeConnectorWorker, "shutdown", lambda _: None)
    obj = owned.HY4PCPMooncakeWorker(cfg, "e", NS())
    assert seen == [(producer, 0)] and obj._native_entered


def make_worker():
    obj = object.__new__(owned.HY4PCPMooncakeWorker)
    obj._native_entered = False
    obj._canonical_pcp_sender = True
    obj._ready_sends_enabled = True
    obj._native_send_tasks = set()
    obj.num_sender_tasks = 2
    obj._ready_send_slots = asyncio.Semaphore(obj.num_sender_tasks)
    obj.sender_worker_queue = asyncio.Queue()
    obj._xfer_meta_decoder = NS(decode=lambda value: value)
    obj._encoder = NS(encode=lambda value: value)
    obj.transfer_topo = NS(handshake_target_ranks=lambda _: [0])
    obj.tp_rank = 0
    obj.tp_size = obj.pp_size = 1
    obj.use_mla = True
    obj.opaque_packed_storages = ()
    obj.kv_cache_config = NS(has_mamba_layers=False)
    obj._lookup_peer_layout = lambda _: ([], [])
    obj._producer_cache_is_replicated = lambda: True
    obj.reqs_need_send = {}
    obj.finished_sending_reqs = set()
    obj.sender_loop = asyncio.get_running_loop()
    obj.built = []

    async def build(ready, *args):
        obj.built.extend(key for key, _ in ready)
        # Memory movement is a leaf double; queue/readiness/native ACKs are real.
        return [], [], [], [], None

    obj._build_transfer_params = build
    return obj


def envelope(obj, key, *, ready):
    event = ReadyEvent()
    if ready:
        event.set()
    obj.reqs_need_send[key] = native.SendBlockMeta(
        p_req_id=key,
        transfer_id=key,
        local_block_ids=[[1]],
        ready=event,
    )
    return NS(
        remote_tp_rank=0,
        remote_tp_size=1,
        remote_pp_size=1,
        layout_id=1,
        kv_caches_base_addr=[],
        registered_row_offsets=[],
        kv_block_lens=[],
        block_lens=[],
        req_blocks={key: (key, [[1]])},
    )


@pytest.mark.parametrize("fail_write", [False, True])
def test_layerwise_packed_regions_and_final_reply(fail_write):
    from hcu_vllm_das.hy4_pcp_layerwise import LayerwiseSender, PrefillChunk

    async def replay():
        obj = make_worker()
        del obj._build_transfer_params, obj._lookup_peer_layout
        obj._pcp_request_sender = True
        obj.pcp_size = 16
        obj.pcp_rank = owned.pcp_sender_rank("x", 16)
        obj._sender_executor = None
        obj._prepared_transfer_regions = {}
        obj._layout_by_peer = OrderedDict()
        obj._physical_blocks_per_logical_kv_block = 1
        obj.kv_cache_config.transfer_groups = [NS(kv_cache_spec=None)]
        obj.registered_layer_names = [
            f"language_model.model.layers.{i}.self_attn.attn" for i in range(2)
        ]
        obj.registered_layer_indices = [0, 1]
        obj.registered_group_indices = [0, 0]
        obj.region_shared_groups = [(0,), (0,)]
        obj.region_row_offsets = [0, 8]
        obj.kv_caches_base_addr = [1000, 1008]
        obj.block_len_per_layer = [16, 16]
        obj.kv_block_len_per_layer = [8, 8]
        obj._layerwise = sender = LayerwiseSender(
            obj, 1, obj._owns_transfer, lambda: NS(synchronize=lambda: None), 2
        )
        hooks = {}
        obj.vllm_config = NS(compilation_config=NS(static_forward_context={
            name: NS(register_forward_hook=lambda hook, i=i: hooks.update({i: hook}))
            for i, name in enumerate(obj.registered_layer_names)
        }))
        obj._install_layer_hooks([])
        replies, writes = [], asyncio.Queue()

        async def respond(parts):
            replies.append(parts[1])

        def write(session, src, dst, sizes):
            obj.sender_loop.call_soon_threadsafe(writes.put_nowait, (src, dst, sizes))
            return -1 if fail_write else 0

        obj._send_blocks = write
        meta = native.MooncakeXferMetadata(
            remote_hostname="d", remote_port=1, remote_tp_rank=0, remote_tp_size=1,
            req_blocks={"d": ("x", [[3]])}, layout_id=7,
            kv_caches_base_addr=[2000, 2008], block_lens=[16, 16], kv_block_lens=[8, 8],
            registered_layer_names=obj.registered_layer_names,
            registered_layer_indices=[0, 1], registered_group_indices=[0, 0],
            registered_row_offsets=[0, 8],
        )
        task = asyncio.create_task(obj._send_when_ready(b"d", NS(send_multipart=respond), meta))
        data = native.MooncakeConnectorMetadata()
        data.prefill_chunks = (PrefillChunk("x", ((2,),), 1, 0, 1),)
        sender.begin(data)
        hooks[0](None, (), None)
        assert await asyncio.wait_for(writes.get(), 2) == ([1032], [2048], [8])
        assert not replies and not obj.finished_sending_reqs
        if fail_write:
            await asyncio.wait_for(task, 2)
            with pytest.raises(owned.UnconfirmedWrite):
                await obj.fetch_finished_sending_reqs()
            assert not replies and not obj.finished_sending_reqs
            return
        hooks[1](None, (), None)
        sender.finish()
        assert await asyncio.wait_for(writes.get(), 2) == ([1040], [2056], [8])
        assert not replies
        final = native.MooncakeConnectorMetadata()
        final.prefill_chunks = ()
        final.reqs_to_send["p"] = ("x", [[2]])
        sender.begin(final)
        await asyncio.wait_for(task, 2)
        assert len(replies) == 1 and replies[0].layout_id == 7
        assert replies[0].status == native.MooncakeXferResponseStatus.FINISH
        assert replies[0].ok_reqs == ["d"] and obj.finished_sending_reqs == {"p"}
        assert writes.empty() and obj._lookup_peer_layout(meta) is not None

    asyncio.run(replay())


def test_ready_transfer_progresses_when_all_native_dispatchers_wait_for_other_prompts():
    async def replay():
        obj = make_worker()
        responses = []
        ack = asyncio.Event()

        async def send(parts):
            responses.append(parts[1])
            if parts[1].ok_reqs == ["ready"]:
                ack.set()

        sock = NS(send_multipart=send)
        dispatchers = [
            asyncio.create_task(obj._sender_worker(sock))
            for _ in range(obj.num_sender_tasks)
        ]
        try:
            for key in ("waiting0", "waiting1"):
                await obj.sender_worker_queue.put(
                    (b"peer", envelope(obj, key, ready=False))
                )
            for key in ("waiting0", "waiting1"):
                await asyncio.wait_for(
                    obj.reqs_need_send[key].ready.wait_started.wait(), 1
                )
            # P has computed this later prompt and holds its KV. It must be
            # sent/ACKed without waiting for the earlier uncomputed prompts.
            await obj.sender_worker_queue.put(
                (b"peer", envelope(obj, "ready", ready=True))
            )
            await asyncio.wait_for(ack.wait(), 1)
            assert obj.built == ["ready"]
            assert obj.finished_sending_reqs == {"ready"}
            assert set(obj.reqs_need_send) == {"waiting0", "waiting1"}
            assert responses[-1].status == native.MooncakeXferResponseStatus.FINISH
        finally:
            # The isolated event loop also owns Core's readiness child tasks.
            for task in dispatchers:
                task.cancel()
            pending = asyncio.all_tasks() - {asyncio.current_task()}
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    asyncio.run(replay())


def test_ready_work_retains_native_concurrency_bound():
    async def replay():
        obj = make_worker()
        release = asyncio.Event()
        saturated = asyncio.Event()
        active = peak = 0

        async def build(ready, *args):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == obj.num_sender_tasks:
                saturated.set()
            await release.wait()
            active -= 1
            return [], [], [], [], None

        async def send(parts):
            pass

        obj._build_transfer_params = build
        sock = NS(send_multipart=send)
        try:
            for i in range(5):
                await obj.send_kv_to_decode(
                    b"peer", sock, envelope(obj, str(i), ready=True)
                )
            await asyncio.wait_for(saturated.wait(), 1)
            for _ in range(10):
                await asyncio.sleep(0)
            assert active == peak == obj.num_sender_tasks
            release.set()
            await asyncio.wait_for(asyncio.gather(*obj._native_send_tasks), 1)
            assert peak == 2 and obj.finished_sending_reqs == set(map(str, range(5)))
            assert obj._ready_send_slots._value == 2
        finally:
            pending = asyncio.all_tasks() - {asyncio.current_task()}
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    asyncio.run(replay())


def test_listener_shutdown_cancels_native_readiness_children(monkeypatch):
    async def listener(self, ready):
        meta = envelope(self, "waiting", ready=False)
        await self.send_kv_to_decode(b"peer", NS(), meta)
        await self.reqs_need_send["waiting"].ready.wait_started.wait()
        ready.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(
        native.MooncakeConnectorWorker, "_mooncake_sender_listener", listener
    )

    async def replay():
        obj = make_worker()
        ready = asyncio.Event()
        task = asyncio.create_task(obj._mooncake_sender_listener(ready))
        await asyncio.wait_for(ready.wait(), 1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)
        assert not obj._native_send_tasks and not obj.finished_sending_reqs
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(replay())


def test_native_listener_drains_sends_before_socket_close_unblocks_loop_stop():
    # Core shutdown waits for Context.term(), then posts sender_loop.stop().
    # Closing the listener socket unblocks that term: cancellation must finish
    # before close, rather than relying on asyncio.run() to drain the loop.
    loop = asyncio.new_event_loop()
    state = {}

    async def replay():
        obj = make_worker()
        state["worker"] = obj
        closing = asyncio.Event()
        ready = asyncio.Event()

        async def receive():
            await closing.wait()
            raise native.zmq.ContextTerminated()

        def close():
            state["closed"] = True
            loop.call_soon(loop.stop)

        async def register():
            pass

        sock = NS(
            bind_to_random_port=lambda _: 12345,
            recv_multipart=receive,
            close=close,
        )
        obj.async_zmq_ctx = NS(socket=lambda _: sock)
        obj.hostname = "127.0.0.1"
        obj.register_worker_with_bootstrap = register
        meta = envelope(obj, "waiting", ready=False)
        await obj.sender_worker_queue.put((b"peer", meta))

        async def terminate_context():
            await ready.wait()
            await obj.reqs_need_send["waiting"].ready.wait_started.wait()
            closing.set()

        terminator = asyncio.create_task(terminate_context())
        # Execute the real Core listener, including its dispatcher gather and
        # socket close. Only socket/bootstrap/device operations are doubles.
        await obj._mooncake_sender_listener(ready)
        await terminator

    root = loop.create_task(replay())
    watchdog = loop.call_later(2, loop.stop)
    try:
        loop.run_forever()
        assert state.get("closed")
        assert root.done(), "Core loop stopped before owned send cleanup finished"
        root.result()
        assert not state["worker"]._native_send_tasks
        assert not asyncio.all_tasks(loop)
    finally:
        watchdog.cancel()
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()


def test_other_roles_keep_native_send(monkeypatch):
    calls = []

    async def original(self, *args):
        calls.append(args)

    async def replay():
        obj = make_worker()
        obj._ready_sends_enabled = False
        monkeypatch.setattr(
            native.MooncakeConnectorWorker, "send_kv_to_decode", original
        )
        await obj.send_kv_to_decode("peer", "sock", "meta")
        assert calls == [("peer", "sock", "meta")] and not obj._native_send_tasks

    asyncio.run(replay())


def test_native_send_error_is_not_reported_as_ack():
    async def replay():
        obj = make_worker()
        responses = []

        async def build(*args):
            raise ValueError("transfer preparation failed")

        async def send(parts):
            responses.append(parts[1])

        obj._build_transfer_params = build
        await obj.send_kv_to_decode(
            b"peer", NS(send_multipart=send), envelope(obj, "r", ready=True)
        )
        await asyncio.wait_for(asyncio.gather(*obj._native_send_tasks), 1)
        assert len(responses) == 1
        assert responses[0].status == native.MooncakeXferResponseStatus.ERROR
        assert responses[0].err_msg == "transfer preparation failed"
        assert not obj.finished_sending_reqs
        assert obj._ready_send_slots._value == 2

    asyncio.run(replay())
