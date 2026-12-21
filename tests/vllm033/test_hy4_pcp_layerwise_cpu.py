# SPDX-License-Identifier: Apache-2.0
"""Exercise the producer loop and real thread-pool dispatch without a device."""

import asyncio
import threading
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.environment import mooncake_layerwise_interval
from hcu_vllm_das import hy4_pcp_layerwise as layerwise
from hcu_vllm_das.hy4_pcp_layerwise import LayerwiseSender, UnconfirmedWrite, snapshot


def test_producer_opt_in(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_MOONCAKE_LAYERWISE", raising=False)
    monkeypatch.delenv("VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS", raising=False)
    assert mooncake_layerwise_interval({}) == 0
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_LAYERWISE", "1")
    assert mooncake_layerwise_interval({}) == 8
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS", "4")
    assert mooncake_layerwise_interval({}) == 4
    assert mooncake_layerwise_interval({"transfer_mode": "request"}) == 0
    assert mooncake_layerwise_interval({"transfer_mode": "layerwise",
                                        "layerwise_transfer_interval": 1}) == 1
    for interval in [0, -1, True, 1.2]:
        with pytest.raises(ValueError):
            mooncake_layerwise_interval({"layerwise_transfer_interval": interval})


def chunk(computed, scheduled, groups, prompt=13, tid="x"):
    request = NS(num_computed_tokens=computed, num_prompt_tokens=prompt,
                 kv_transfer_params={"transfer_id": tid})
    return snapshot(request, scheduled, groups, 4, prompt - 1)


def step(*chunks, final=None, abort=None):
    return NS(prefill_chunks=chunks, reqs_to_send=final or {},
              reqs_not_processed=set(abort or {}), aborted_sends=abort or {})


class Producer:
    def __init__(self, interval=2, owns=lambda tid: True):
        self.sender_loop = asyncio.get_running_loop()
        self._sender_executor = None
        self._ready_send_slots = asyncio.Semaphore(1)
        self.finished_sending_reqs = set()
        self.events = []
        self.writes = asyncio.Queue()
        self.sender = LayerwiseSender(self, interval, owns, self.record, 2)
        self.sender.layers = frozenset((0, 1, 2))
        self.regions = [(NS(layer_index=i), i) for i in (0, 0, 1, 2)]

    def record(self):
        event = threading.Event()
        self.events.append(event)
        return NS(synchronize=event.set)

    async def _build_transfer_params(self, ready, meta, local, peer):
        [(rid, request)] = ready
        assert tuple(region.layer_index for region in local) == peer
        return request.local_block_ids, meta.req_blocks[rid][1], peer, [], None

    def _send_blocks(self, session, src, dst, layers):
        self.sender_loop.call_soon_threadsafe(self.writes.put_nowait, (src, dst, layers))
        return 0

    def pull(self, groups, tid="x"):
        meta = NS(req_blocks={"d": (tid, groups)}, remote_hostname="d", remote_port=1)
        return asyncio.create_task(self.sender.send(meta, "d", self.regions))

    async def next_write(self):
        return await asyncio.wait_for(self.writes.get(), 2)


def test_chunked_suffix_and_delayed_ack():
    async def run():
        p = Producer()
        s = p.sender
        pull = p.pull([[21, 22], [30, 31, 32]])
        s.begin(step(chunk(0, 9, [[10, 11, 12], [15, 16, 17]])))
        s.layer_done(0)
        s.layer_done(0)
        assert not p.events
        s.layer_done(1)
        assert await p.next_write() == ([[11], [15, 16]], [[21], [30, 31]], (0, 0, 1))
        assert p.events[0].is_set()
        s.layer_done(2)
        s.finish()
        assert await p.next_write() == ([[11], [15, 16]], [[21], [30, 31]], (2,))
        groups = [[10, 11, 12], [15, 16, 17]]
        s.begin(step(chunk(9, 4, groups)))
        s.layer_done(0)
        s.finish()  # missing hooks are covered by the end-of-forward fence
        assert await p.next_write() == ([[12], [17]], [[22], [32]], (0, 0, 1))
        assert await p.next_write() == ([[12], [17]], [[22], [32]], (2,))
        assert not pull.done() and not p.finished_sending_reqs
        s.begin(step(final={"p": ("x", groups)}))
        await pull
        assert p.finished_sending_reqs == {"p"} and not s.transfers
        assert p.writes.empty()

    asyncio.run(run())


@pytest.mark.parametrize("destination", [[], [[]], [[7, 8]]])
def test_late_pull_partial_tail_and_non_owner(destination):
    async def run():
        p = Producer(1, lambda tid: tid == "x")
        s = p.sender
        s.begin(step(chunk(0, 7, [[1, 2]], 7), chunk(0, 7, [[8, 9]], 7, "y")))
        for layer in range(3):
            s.layer_done(layer)
        s.finish()
        s.begin(step(final={"p": ("x", [[1, 2]]), "other": ("y", [[8, 9]])}))
        await asyncio.sleep(0)
        assert p.finished_sending_reqs == {"other"} and set(s.transfers) == {"x"}
        await p.pull(destination)
        if any(destination):
            for layers in [(0, 0), (1,), (2,)]:
                assert await p.next_write() == ([[1, 2]], destination, layers)
            assert all(event.is_set() for event in p.events)
        assert p.writes.empty() and p.finished_sending_reqs == {"other", "p"}

    asyncio.run(run())


def test_cached_prefix_ready_before_first_layer_and_abort_during_write():
    async def run():
        p = Producer(interval=3)
        s = p.sender
        release = threading.Event()
        started = asyncio.Event()

        def write(session, src, dst, layers):
            assert src == [[5]] and dst == [[7]]
            p.sender_loop.call_soon_threadsafe(started.set)
            assert release.wait(3)
            return 0

        p._send_blocks = write
        s.begin(step(chunk(4, 8, [[5, 6, 7]])))
        pull = p.pull([[7, 8, 9]])
        await asyncio.wait_for(started.wait(), 2)
        s.begin(step(abort={"x": "p"}))
        await asyncio.sleep(0)
        assert not p.finished_sending_reqs and not pull.done()
        release.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            await pull
        assert p.finished_sending_reqs == {"p"} and not s.transfers

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["event", "table", "destination"])
def test_no_success_after_failure(failure):
    async def run():
        p = Producer()
        s = p.sender
        if failure == "event":
            def fail():
                raise RuntimeError("Cannot synchronize")
            s.record_event = lambda: NS(synchronize=fail)
        s.begin(step(chunk(0, 13, [[1, 2, 3, 4]])))
        s.finish()
        table = [[1, 2, 9]] if failure == "table" else [[1, 2, 3]]
        s.begin(step(final={"p": ("x", table)}))
        with pytest.raises((RuntimeError, ValueError)):
            await p.pull([[7] * (4 if failure == "destination" else 3)])
        assert p.writes.empty() and p.finished_sending_reqs == {"p"}
        assert not s.transfers

    asyncio.run(run())


def test_missing_decoder_expires_only_after_final_metadata():
    async def run():
        p = Producer()
        expired = []
        p.xfer_stats = NS(record_kv_expired_req=lambda: expired.append(True))
        s = p.sender
        s.begin(step(chunk(0, 13, [[1, 2, 3, 4]])))
        s.finish()
        await asyncio.sleep(0)
        s.expire()
        assert not expired and not p.finished_sending_reqs
        s.begin(step(final={"p": ("x", [[1, 2, 3]])}))
        await asyncio.sleep(0)
        s.expire()
        assert not expired and not p.finished_sending_reqs
        s.transfers["x"].deadline = 0
        s.expire()
        s.expire()
        assert expired == [True] and p.finished_sending_reqs == {"p"}
        assert not s.transfers

    asyncio.run(run())


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("raises", [True, False])
def test_unconfirmed_dma_never_releases_pages(early, raises):
    async def run():
        p = Producer()

        def fail(*args):
            if raises:
                raise RuntimeError("transport exception")
            return -1

        p._send_blocks = fail
        s = p.sender
        s.begin(step(chunk(0, 13, [[1, 2, 3, 4]])))
        s.finish()
        final = step(final={"p": ("x", [[1, 2, 3]])})
        if not early:
            s.begin(final)
        with pytest.raises(UnconfirmedWrite):
            await p.pull([[7, 8, 9]])
        if early:
            s.begin(final)
        await asyncio.sleep(0)
        s.transfers["x"].deadline = 0
        with pytest.raises(UnconfirmedWrite):
            s.expire()
        assert not p.finished_sending_reqs and "x" in s.transfers

    asyncio.run(run())


@pytest.mark.parametrize("where", ["chunk", "fence", "slot"])
def test_pull_deadline_is_absolute(monkeypatch, where):
    async def run():
        clock = NS(now=10)
        monkeypatch.setattr(layerwise, "time", NS(monotonic=lambda: clock.now))
        p = Producer(interval=3)
        s = p.sender
        if where == "fence":
            s.record_event = lambda: NS(synchronize=lambda: setattr(clock, "now", 13))
        if where == "slot":
            await p._ready_send_slots.acquire()
        pull = p.pull([[7, 8, 9]])
        await asyncio.sleep(0)
        s.begin(step(chunk(0, 4, [[1]])))
        s.finish()
        if where == "chunk":
            assert await p.next_write() == ([[1]], [[7]], (0, 0, 1, 2))
            clock.now = 13
            s.begin(step(chunk(4, 9, [[1, 2, 3, 4]])))
            s.finish()
        if where == "slot":
            await asyncio.sleep(0)
            clock.now = 13
            p._ready_send_slots.release()
        with pytest.raises(TimeoutError):
            await pull
        assert p.writes.empty() and s.fatal_error is None
        s.begin(step(final={"p": ("x", [[1, 2, 3]])}))
        await asyncio.sleep(0)
        assert p.finished_sending_reqs == {"p"} and not s.transfers

    asyncio.run(run())


def test_cancellation_observes_inflight_write_failure():
    async def run():
        p = Producer()
        started = asyncio.Event()
        release = threading.Event()

        def write(*args):
            p.sender_loop.call_soon_threadsafe(started.set)
            assert release.wait(3)
            return -1

        p._send_blocks = write
        s = p.sender
        s.begin(step(chunk(0, 13, [[1, 2, 3, 4]])))
        s.finish()
        pull = p.pull([[7, 8, 9]])
        await asyncio.wait_for(started.wait(), 2)
        s.begin(step(abort={"x": "p"}))
        pull.cancel()
        await asyncio.sleep(0)
        assert not pull.done()
        release.set()
        with pytest.raises(UnconfirmedWrite):
            await pull
        assert not p.finished_sending_reqs

    asyncio.run(run())


def test_snapshot_85k_and_dfly_boundaries():
    req = NS(num_computed_tokens=0, num_prompt_tokens=85000,
             kv_transfer_params={"transfer_id": "t"})
    table = list(range(512))
    first = snapshot(req, 65536, [table], 128, 84999)
    table.extend(range(512, 665))
    req.num_computed_tokens = 65536
    last = snapshot(req, 85000 - 65536, [table], 128, 84999)
    assert first.ready == len(first.blocks[0]) == last.prefix == 512
    assert first.total == last.ready == 665
    assert chunk(0, 1, [[5]], 1).ready == 0
    assert chunk(0, 13, [[1, 2, 3, 4]]).blocks == ((1, 2, 3),)
    with pytest.raises(ValueError, match="Incomplete"):
        chunk(0, 13, [[1, 2]])
