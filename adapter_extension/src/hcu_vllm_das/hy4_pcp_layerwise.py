# SPDX-License-Identifier: Apache-2.0
"""P-only HY4 layerwise writes. The decoder still pulls one complete request."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

logger = logging.getLogger(__name__)


class UnconfirmedWrite(RuntimeError):
    """A submitted transfer may still reference both peers' KV pages."""


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Layerwise pull deadline exceeded")
    return remaining


@dataclass(frozen=True)
class PrefillChunk:
    transfer_id: str
    blocks: tuple[tuple[int, ...], ...]
    total: int
    prefix: int
    ready: int


def snapshot(request, scheduled, groups, block_size, committed):
    """Only the last forward can publish a partially filled page."""
    computed = request.num_computed_tokens
    end = computed + scheduled
    total = (committed + block_size - 1) // block_size
    ready = total if end >= request.num_prompt_tokens else min(total, end // block_size)
    if not groups or any(len(group) < ready for group in groups):
        raise ValueError("Incomplete layerwise KV block table")
    return PrefillChunk(
        request.kv_transfer_params["transfer_id"],
        tuple(tuple(group[:ready]) for group in groups),
        total, min(computed // block_size, ready), ready,
    )


@dataclass
class _Transfer:
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    blocks: tuple = ()
    total: int | None = None
    # Per-layer high water marks. A late pull needs only the latest fence.
    ready: dict[int, tuple[int, object]] = field(default_factory=dict)
    final_id: str | None = None
    deadline: float = float("inf")
    attached: bool = False
    cancelled: bool = False
    error: str | None = None

    def update(self, blocks, total):
        if self.total is not None and (
            self.total != total or len(self.blocks) != len(blocks)
            or any(new[:len(old)] != old for old, new in zip(self.blocks, blocks))
        ):
            self.error = "Layerwise KV block table changed during prefill"
        self.blocks = blocks
        self.total = total
        self.changed.set()


class LayerwiseSender:
    """Model thread records events. Only the sender loop mutates transfers."""

    def __init__(self, worker, interval, owns, record_event, timeout):
        self.worker = worker
        self.interval = interval
        self.owns = owns
        self.record_event = record_event
        self.timeout = timeout
        self.transfers = {}
        self.fatal_error = None
        self.active = ()
        self.layers = frozenset()
        self.seen = set()
        self.pending = []
        self.warned_missing_hooks = False

    def begin(self, metadata):
        chunks = tuple(c for c in metadata.prefill_chunks if self.owns(c.transfer_id))
        self.active = tuple(c for c in chunks if c.ready > c.prefix)
        self.seen.clear()
        self.pending.clear()
        prefix_event = self.record_event() if any(c.prefix for c in chunks) else None
        self.worker.sender_loop.call_soon_threadsafe(
            self._begin, metadata, chunks, prefix_event
        )

    def layer_done(self, layer):
        if not self.active or layer in self.seen:
            return
        self.seen.add(layer)
        self.pending.append(layer)
        if len(self.pending) >= self.interval or self.seen == self.layers:
            self._flush()

    def finish(self):
        if self.active:
            # A missing hook must never publish a layer before forward ends.
            missing = self.layers - self.seen
            if missing and not self.warned_missing_hooks:
                logger.warning("Layerwise flushing unobserved layers after forward: %s", missing)
                self.warned_missing_hooks = True
            self.pending.extend(missing)
            if self.pending:
                self._flush()
            self.active = ()

    def _flush(self):
        self.worker.sender_loop.call_soon_threadsafe(
            self._publish, self.active, tuple(self.pending), self.record_event()
        )
        self.pending.clear()

    def _publish(self, chunks, layers, event):
        for chunk in chunks:
            state = self.transfers.get(chunk.transfer_id)
            if state is not None and not state.cancelled:
                state.ready.update(dict.fromkeys(layers, (chunk.ready, event)))
                state.changed.set()

    def _begin(self, metadata, chunks, prefix_event):
        if self.fatal_error is not None:
            return  # pin all leases until the worker stops
        for chunk in chunks:
            state = self.transfers.setdefault(chunk.transfer_id, _Transfer())
            state.update(chunk.blocks, chunk.total)
            if chunk.prefix:
                state.ready.update(dict.fromkeys(self.layers, (chunk.prefix, prefix_event)))

        for req_id, (tid, groups) in metadata.reqs_to_send.items():
            if not groups:  # Core's allocation placeholder
                continue
            if not self.owns(tid):
                self.worker.finished_sending_reqs.add(req_id)
                continue
            state = self.transfers.setdefault(tid, _Transfer())
            if state.error and not state.attached:
                # A pull failed before the scheduler closed the P lease.
                del self.transfers[tid]
                self.worker.finished_sending_reqs.add(req_id)
                continue
            state.final_id = req_id
            state.deadline = time.monotonic() + self.timeout
            total = len(groups[0])
            if any(len(g) != total for g in groups) or any(
                state.ready.get(layer, (0,))[0] != total for layer in self.layers
            ):
                state.error = "Layerwise final KV table is incomplete"
            state.update(tuple(map(tuple, groups)), total)

        for tid in metadata.reqs_not_processed:
            req_id = metadata.aborted_sends.get(tid)
            state = self.transfers.get(tid)
            if state is not None:
                state.cancelled = True
                state.final_id = req_id
                state.changed.set()
                if state.attached:
                    continue  # release only after the executor has drained
                del self.transfers[tid]
            if req_id is not None:
                self.worker.finished_sending_reqs.add(req_id)

    def expire(self):
        # Called by fetch_finished_sending_reqs on the sender loop. Propagate
        # transport failures to the model runner instead of recycling pages.
        if self.fatal_error is not None:
            raise self.fatal_error
        now = time.monotonic()
        for tid, state in list(self.transfers.items()):
            if not state.attached and state.deadline < now:
                logger.warning("Layerwise transfer %s expired without a pull", tid)
                self.worker.xfer_stats.record_kv_expired_req()
                self.worker.finished_sending_reqs.add(state.final_id)
                del self.transfers[tid]

    async def send(self, meta, req_id, regions, deadline=None):
        if self.fatal_error is not None:
            raise self.fatal_error
        if deadline is None:
            deadline = time.monotonic() + self.timeout
        tid, remote = meta.req_blocks[req_id]
        state = self.transfers.setdefault(tid, _Transfer())
        if state.attached:
            raise ValueError("Duplicate layerwise pull")
        if time.monotonic() >= state.deadline:
            raise TimeoutError("Layerwise producer lease expired")
        state.attached = True
        sent = dict.fromkeys(self.layers, 0)
        try:
            while True:
                _remaining(deadline)
                state.changed.clear()
                if state.cancelled or state.error:
                    raise RuntimeError(state.error or "Prefill cancelled")
                if state.total is not None and any(remote):
                    if len(state.blocks) != len(remote):
                        raise ValueError("Layerwise KV group count mismatch")
                    if any(len(group) > state.total for group in remote):
                        raise ValueError("Layerwise destination exceeds committed prompt")
                batches = {}
                for layer, (end, event) in state.ready.items():
                    if sent[layer] < end:
                        batch = batches.setdefault((sent[layer], end), {})
                        # Late pulls can see all layers at once. Leave excess
                        # layers for the next iteration without moving cursors.
                        if len(batch) < self.interval:
                            batch[layer] = event
                if batches:
                    for (start, end), fences in batches.items():
                        if state.cancelled or state.error:
                            break
                        async with asyncio.timeout(_remaining(deadline)):
                            await self._write(meta, req_id, remote, regions, state,
                                              start, end, fences, deadline)
                        sent.update(dict.fromkeys(fences, end))
                    continue  # progress may have arrived while writing
                if state.final_id is not None:
                    return
                await asyncio.wait_for(state.changed.wait(), _remaining(deadline))
        except UnconfirmedWrite as exc:
            self.fatal_error = exc
            raise
        except Exception as exc:
            state.error = str(exc) or type(exc).__name__
            raise
        finally:
            state.attached = False
            if self.fatal_error is None:
                if state.final_id is not None:
                    self.worker.finished_sending_reqs.add(state.final_id)
                if state.final_id is not None or state.cancelled or state.total is None:
                    self.transfers.pop(tid, None)

    async def _write(self, meta, req_id, remote, regions, state, start, end, fences, deadline):
        if not any(remote):  # D hit the entire prefix, only release the lease
            return
        sources, targets = [], []
        for group, dest in zip(state.blocks, remote):
            # D sends only its unmatched suffix. Align against the full prompt,
            # never against the number of blocks allocated in this step.
            offset = state.total - len(dest)
            first = max(start, offset)
            sources.append(list(group[first:end]))
            targets.append(dest[first - offset:max(0, end - offset)])
        if not any(sources):
            return
        local, peer = zip(*(pair for pair in regions if pair[0].layer_index in fences))
        tid = meta.req_blocks[req_id][0]
        partial = SimpleNamespace(
            req_blocks={req_id: (tid, targets)}, remote_hostname=meta.remote_hostname,
            remote_port=meta.remote_port, remote_tp_rank=0, remote_tp_size=1,
        )
        worker = self.worker
        async with worker._ready_send_slots:
            if state.cancelled or state.error:
                raise RuntimeError(state.error or "Prefill cancelled")
            src, dst, sizes, errors, reason = await worker._build_transfer_params(
                [(req_id, SimpleNamespace(local_block_ids=sources))], partial, local, peer
            )
            if errors or not src:
                raise RuntimeError(reason or "Empty layerwise transfer plan")

            def write():
                for event in {id(e): e for e in fences.values()}.values():
                    event.synchronize()
                # An executor queue or a device fence can outlive the pull.
                # Check again immediately before submitting the actual DMA.
                _remaining(deadline)
                if state.cancelled or state.error or self.fatal_error is not None:
                    raise RuntimeError("Layerwise send cancelled before submission")
                session = f"{meta.remote_hostname}:{meta.remote_port}"
                try:
                    status = worker._send_blocks(session, src, dst, sizes)
                except Exception as exc:
                    raise UnconfirmedWrite(f"DMA drain unconfirmed for {tid}") from exc
                if status != 0:
                    raise UnconfirmedWrite(f"DMA drain unconfirmed for {tid} ({status})")

            future = worker.sender_loop.run_in_executor(worker._sender_executor, write)
            # Neither timeout nor shutdown can cancel a submitted device write.
            # Always observe its result, including a failure during cancellation.
            cancelled = False
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    cancelled = True
            future.result()
            if cancelled:
                raise asyncio.CancelledError
            logger.debug("Layerwise sent transfer_id=%s layers=%s blocks=[%d,%d)",
                         tid, list(fences), start, end)
