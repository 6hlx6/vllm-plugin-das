# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in request routing across complete PCP KV replicas.

PCP rank is a separate coordinate: it must never change the TP size used by
TransferTopology. The legacy worker_addr table still describes PCP rank 0.
"""

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

from fastapi import HTTPException

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    EngineEntry,
    MooncakeBootstrapServer,
    RegisterWorkerPayload,
)


def pcp_sender_rank(transfer_id: str, pcp_size: int) -> int:
    """Use the P/D coordination ID, independent of Python's process hash seed."""
    if not isinstance(transfer_id, str) or not transfer_id:
        raise ValueError("PCP request routing requires a nonempty transfer_id")
    if pcp_size <= 0:
        raise ValueError("PCP size must be positive")
    digest = hashlib.md5(transfer_id.encode(), usedforsecurity=False).digest()
    return int.from_bytes(digest[:4], "big") % pcp_size


def _rank_map(raw: dict, size: int, coordinate: str) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"Mooncake {coordinate} addresses must be a rank map")
    ranks = {int(rank): value for rank, value in raw.items()}
    if len(ranks) != len(raw) or set(ranks) != set(range(size)):
        raise ValueError(f"Mooncake incomplete {coordinate} topology: {sorted(ranks)}")
    return ranks


@dataclass
class PcpSenderTopology:
    pcp_size: int
    tp_size: int
    pp_size: int
    # {pcp_rank: {tp_rank: {pp_rank: address}}}
    worker_addr: dict[int, dict[int, dict[int, str]]]

    def select_worker_addrs(
        self, pcp_rank: int, tp_ranks: list[int], pp_rank: int, pp_size: int
    ) -> list[str]:
        if not tp_ranks:
            raise ValueError("Mooncake request has no paired producer TP ranks")
        pp_ranks = [pp_rank] if pp_size == self.pp_size else range(self.pp_size)
        addresses = [
            self.worker_addr[pcp_rank][tp_rank][stage]
            for tp_rank in tp_ranks
            for stage in pp_ranks
        ]
        if not addresses or any(not addr for addr in addresses):
            raise ValueError("Mooncake request has no complete producer addresses")
        return addresses


def parse_pcp_sender_topology(entry: dict[str, Any]) -> PcpSenderTopology | None:
    """Validate a complete snapshot before a receiver starts any RDMA writes."""
    if entry.get("pcp_request_sender", False) is False:
        return None
    if entry["pcp_request_sender"] is not True:
        raise ValueError("Mooncake pcp_request_sender must be a boolean")
    sizes = [entry[name] for name in ("pcp_size", "tp_size", "pp_size")]
    if any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Mooncake PCP/TP/PP sizes must be positive integers")
    pcp_size, tp_size, pp_size = sizes
    workers = _rank_map(entry["pcp_worker_addr"], pcp_size, "PCP")
    normalized = {}
    for pcp_rank, tp_map in workers.items():
        normalized[pcp_rank] = {}
        for tp_rank, pp_map in _rank_map(tp_map, tp_size, "TP").items():
            stages = _rank_map(pp_map, pp_size, "PP")
            if any(not isinstance(addr, str) or not addr for addr in stages.values()):
                raise ValueError("Mooncake worker addresses must be nonempty strings")
            normalized[pcp_rank][tp_rank] = stages
    canonical = {
        tp: _rank_map(stages, pp_size, "canonical PP")
        for tp, stages in _rank_map(entry["worker_addr"], tp_size, "canonical TP").items()
    }
    if canonical != normalized[0]:
        raise ValueError("Mooncake canonical worker addresses differ from PCP rank 0")
    return PcpSenderTopology(pcp_size, tp_size, pp_size, normalized)


class PcpRegisterWorkerPayload(RegisterWorkerPayload):
    pcp_rank: int
    pcp_size: int
    tp_size: int
    pp_size: int


@dataclass
class PcpEngineEntry(EngineEntry):
    pcp_size: int
    tp_size: int
    pp_size: int
    pcp_request_sender: bool = True
    pcp_worker_addr: dict[int, dict[int, dict[int, str]]] = field(default_factory=dict)


class PcpMooncakeBootstrapServer(MooncakeBootstrapServer):
    """Used only by opted-in PCP producers; the default server stays upstream."""

    def _register_routes(self):
        self.app.post("/register")(self.register_worker)
        self.app.get("/query", response_model=dict[int, PcpEngineEntry])(self.query)

    async def register_worker(self, payload: PcpRegisterWorkerPayload):
        for name in ("pcp", "tp", "pp"):
            size, rank = getattr(payload, f"{name}_size"), getattr(payload, f"{name}_rank")
            if size <= 0 or not 0 <= rank < size:
                raise HTTPException(400, f"Invalid Mooncake {name} size/rank: {size}/{rank}")
        if payload.dp_rank < 0 or not payload.addr:
            raise HTTPException(400, "Mooncake requires a nonnegative DP rank and an address")
        entry = self.workers.get(payload.dp_rank)
        if entry is None:
            entry = PcpEngineEntry(
                engine_id=payload.engine_id,
                worker_addr={},
                pcp_size=payload.pcp_size,
                tp_size=payload.tp_size,
                pp_size=payload.pp_size,
            )
            self.workers[payload.dp_rank] = entry
        if entry.engine_id != payload.engine_id:
            raise HTTPException(400, "Mooncake engine ID mismatch for DP rank")
        if any(getattr(entry, name) != getattr(payload, name)
               for name in ("pcp_size", "tp_size", "pp_size")):
            raise HTTPException(400, "Mooncake PCP/TP/PP topology mismatch for DP rank")
        stages = entry.pcp_worker_addr.setdefault(payload.pcp_rank, {}).setdefault(
            payload.tp_rank, {}
        )
        if payload.pp_rank in stages:
            raise HTTPException(400, "Mooncake PCP/TP/PP worker is already registered")
        stages[payload.pp_rank] = payload.addr
        if payload.pcp_rank == 0:
            entry.worker_addr.setdefault(payload.tp_rank, {})[payload.pp_rank] = payload.addr
        return {"status": "ok"}

    async def query(self) -> dict[int, PcpEngineEntry]:
        if not self.workers:
            raise HTTPException(503, "Mooncake PCP workers are not registered yet")
        for entry in self.workers.values():
            try:
                parse_pcp_sender_topology(asdict(entry))
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(503, "Mooncake PCP topology is not fully registered") from exc
        return self.workers
