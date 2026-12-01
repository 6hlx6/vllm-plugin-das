# SPDX-License-Identifier: Apache-2.0
"""Opt-in 逐层 Mooncake KV 连接器（vLLM 0.33）。

只有 ``kv_connector_module_path=hcu_vllm_das.mooncake_layerwise`` 显式选中时
本模块才会被导入。Core 的 ``MooncakeConnector`` 与 ``hy4_pcp_mooncake``
那条路径都不受影响：没有选中本模块时，这里的类不会被构造，Core 一行未改。

Prefill 侧：每层 attention 写完就记一个 CUDA event，按 8 层一批 RDMA 发出。
分块 prefill 只发送计算覆盖整个 prompt 的最后一轮。
Decode 侧：尾层未到齐时按层等待，让第一个输出 token 与剩余层的传输重叠。
PCP 轮转：显式 ``VLLM_HCU_MOONCAKE_LAYERWISE_PCP_ROTATE=1`` 时，按
``transfer_id`` 把请求分散到不同 PCP rank 的网卡发送；默认仍然只由 rank 0
发送。``pcp_size==1`` 时拓扑与 Core 一致；``pcp_size>1`` 时 P 与 D 都要选
本模块，Core 自带的 Mooncake 认不出这里的虚拟 rank。
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch
from fastapi import HTTPException
import msgspec

from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector as core,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_utils
from vllm.distributed.parallel_state import get_pcp_group
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index

from hcu_adapter.infra.native_namespace import bind_native

logger = init_logger(__name__)

# 与 Core 保持一致的连接器名，配置侧的兼容检查仍然认得它。
CONNECTOR_NAME = "MooncakeConnector"
MODULE_PATH = "hcu_vllm_das.mooncake_layerwise"

# 每次最多把这么多层的回调合成一批 RDMA，避免提交次数过多。
_LAYERWISE_SEND_GROUP = 8
_LAYERWISE_MAX_LAYERS_ENV = "VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS"
_LAYERWISE_DECODE_ENV = "VLLM_HCU_MOONCAKE_LAYERWISE_DECODE"
_LAYERWISE_D_LATE_ENV = "VLLM_HCU_MOONCAKE_LAYERWISE_D_LATE_LAYERS"
_LAYERWISE_D_STEP_MS_ENV = "VLLM_HCU_MOONCAKE_LAYERWISE_D_STEP_MS"
_LAYERWISE_D_SLACK_MS_ENV = "VLLM_HCU_MOONCAKE_LAYERWISE_D_SLACK_MS"
_LAYERWISE_D_EAGER_WAIT_ENV = "VLLM_HCU_MOONCAKE_LAYERWISE_D_EAGER_WAIT"
# 默认关闭。只有显式设为 1 才按请求换 PCP 发送 rank。
_LAYERWISE_PCP_ROTATE_ENV = "VLLM_HCU_MOONCAKE_LAYERWISE_PCP_ROTATE"
# 记在 PullReqMeta 上：这一笔已经按失败结过账，别再结第二次。
_LAYERWISE_FAILED_ATTR = "_hcu_layerwise_pull_failed"


def _flag_enabled(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _extra_config(config: Any) -> dict[str, Any]:
    transfer = getattr(config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    if isinstance(extra, dict):
        return extra
    try:
        return dict(extra)
    except (TypeError, ValueError):
        return {}


def _config_is_producer(transfer: Any) -> bool:
    """同时接受字符串角色和 KVTransferConfig.is_kv_producer。"""
    if transfer is None:
        return False
    prop = getattr(type(transfer), "is_kv_producer", None)
    if isinstance(prop, property):
        try:
            if transfer.is_kv_producer:
                return True
        except Exception:
            logger.debug("Mooncake kv_role property check failed", exc_info=True)
    role = getattr(transfer, "kv_role", None)
    text = str(getattr(role, "value", role) or "").strip().lower()
    return text in ("kv_producer", "kv_both")


def mooncake_layerwise_enabled(config: Any) -> bool:
    """连接器配置优先，其次进程环境变量。未设置时为关闭。"""
    extra = _extra_config(config)
    if "layerwise" in extra:
        return _flag_enabled(extra.get("layerwise"))
    raw = os.environ.get("VLLM_HCU_MOONCAKE_LAYERWISE")
    if raw is not None:
        return _flag_enabled(raw)
    return False


def _post_layerwise_notify(url: str, payload: dict[str, Any]) -> None:
    """后台通知 proxy；即使失败，整份传输的回退路径仍然可用。"""
    import httpx

    try:
        httpx.post(url, json=payload, timeout=2.0)
        logger.info(
            "Mooncake layerwise notify transfer_id=%s engine=%s port=%s",
            payload.get("transfer_id"),
            payload.get("remote_engine_id"),
            payload.get("remote_bootstrap_port"),
        )
    except Exception:
        logger.exception(
            "Mooncake layerwise notify failed transfer_id=%s url=%s",
            payload.get("transfer_id"),
            url,
        )


def _layerwise_notify_url(params: dict[str, Any] | None) -> str:
    """请求参数里的 proxy 回调地址。"""
    if not params:
        return ""
    return str(params.get("layerwise_notify_url") or "")


def _apply_alloc_to_layerwise_sessions(
    sessions: dict[Any, dict],
    alloc_blocks: dict[str, tuple[int, list[list[int]], str]],
    final_transfer_ids: set[str] | None = None,
) -> bool:
    """把手握前就已分配的块表补进会话。

    只有最后一轮计算的块表和回调 epoch 才会替换现有状态。
    """
    final_ids = {str(item) for item in (final_transfer_ids or ())}
    updated = False
    for session in sessions.values():
        send_meta = session.get("send_meta")
        transfer_id = getattr(send_meta, "transfer_id", None)
        alloc = alloc_blocks.get(str(transfer_id)) if transfer_id else None
        if not alloc:
            continue
        epoch, block_ids, p_req_id = alloc
        if not block_ids:
            continue
        is_final = str(transfer_id) in final_ids
        if is_final:
            session["blocks_final"] = True
        current = session.get("block_ids")
        if current:
            if is_final and (
                block_ids != current or session.get("epoch") != epoch
            ):
                session["epoch"] = epoch
                session["block_ids"] = block_ids
                if p_req_id:
                    session["p_req_id"] = p_req_id
                # 已经排队的层用的是旧块表，必须在新块表下重发一遍，
                # 再让 decode 去读。
                session["sent_layers"] = set()
                session["sent_with_blocks"] = None
                session["full_resent"] = False
                session.get("pending_events", {}).clear()
                session["computed_cursor"] = 0
                updated = True
            continue
        session["epoch"] = epoch
        session["block_ids"] = block_ids
        if p_req_id:
            session["p_req_id"] = p_req_id
        updated = True
    return updated


def _record_kv_ready_event():
    """在发送线程读 KV 之前，先记一个计算流上的 event。"""
    try:
        event = torch.cuda.Event()
        event.record()
        return event
    except Exception:
        # Sending without a fence would expose unfinished GPU writes.
        logger.exception("Mooncake layerwise event record failed")
        raise


class SourcePullMetas(dict):
    """One native receive coroutine's view of shared request counters."""

    def __init__(self, pull_metas, source):
        super().__init__(pull_metas)
        self.source = source
        self.completed = set()


def pcp_sender_rank(transfer_id: str, pcp_size: int) -> int:
    """同一 transfer_id 在 Prefill 各 rank 和 Decode 上选出同一个发送 rank。"""
    size = int(pcp_size)
    if size <= 1:
        return 0
    digest = hashlib.md5(str(transfer_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % size


def layerwise_pcp_rotate_enabled(
    layerwise: bool, pcp_size: int, layer_split: bool
) -> bool:
    """只在显式打开时，按请求轮转复制 PCP 的发送 rank。

    未设置或设为 0 都保持 rank 0 发送，layerwise 开关本身不改变这条路径。
    按层切分仍由每个 rank 发送自己的层，不进入轮转。
    """
    if not layerwise or int(pcp_size) <= 1 or layer_split:
        return False
    raw = os.environ.get(_LAYERWISE_PCP_ROTATE_ENV, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def group_reqs_by_pcp_sender(pull_metas: dict, pcp_size: int) -> dict[int, dict]:
    """把一次拉取按发送 rank 拆开，每个请求只交给一张空闲网卡。"""
    groups: dict[int, dict] = {}
    for req_id, meta in pull_metas.items():
        rank = pcp_sender_rank(getattr(meta, "transfer_id", ""), pcp_size)
        groups.setdefault(rank, {})[req_id] = meta
    return groups


def _unpack_remote_pcp(info: tuple | None) -> tuple[int, bool]:
    """兼容只记录了 pcp_size 的旧查询结果。"""
    if not info:
        return 1, False
    if len(info) < 2:
        return int(info[0]), False
    return int(info[0]), bool(info[1])


def replicated_pcp_send_skipped(
    dummy_sender: bool,
    rotate: bool,
    pcp_rank: int,
    pcp_size: int,
    transfer_id: str,
) -> bool:
    """这个 rank 不负责该请求的 KV，立刻向上报告发送完成。"""
    if dummy_sender:
        return True
    if not rotate:
        return False
    return pcp_sender_rank(transfer_id, pcp_size) != int(pcp_rank)


def _layerwise_send_limits() -> tuple[int, int | None]:
    """返回 (攒够多少层再发, 单批最多多少层)。

    每次 flush 都重新读 VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS。未设置、
    为空或不是正整数都不限制。改动后重启 Prefill 生效。
    """
    raw = os.environ.get(_LAYERWISE_MAX_LAYERS_ENV, "").strip()
    limit: int | None = None
    if raw:
        try:
            parsed = int(raw)
        except ValueError:
            parsed = 0
        if parsed > 0:
            limit = parsed
        elif not getattr(_layerwise_send_limits, "_warned", False):
            _layerwise_send_limits._warned = True
            logger.warning(
                "%s=%r is not a positive integer; layerwise send stays uncapped",
                _LAYERWISE_MAX_LAYERS_ENV,
                raw,
            )
    hold = _LAYERWISE_SEND_GROUP if limit is None else min(_LAYERWISE_SEND_GROUP, limit)
    if not getattr(_layerwise_send_limits, "_logged", False):
        _layerwise_send_limits._logged = True
        logger.info(
            "Mooncake layerwise send hold=%s max_layers=%s",
            hold,
            "unlimited" if limit is None else limit,
        )
    return hold, limit


def _layerwise_decode_scheme_enabled() -> bool:
    """Decode 侧逐层开关。Prefill 与 Decode 都要设成 1。

    打开后 Decode 的第一个 forward 就是返回给客户的第一个 token，只要还在
    传的尾层能塞进一个 step 就开始。这一步靠 piecewise/可打断图在层间执行
    等待，后续 step 不受影响。未设置时保持整份等待。
    """
    return _flag_enabled(os.environ.get(_LAYERWISE_DECODE_ENV, ""))


def _layerwise_decode_late_remaining(total: int) -> int | None:
    """显式指定还剩多少层就放行；未设置返回 None。"""
    if total <= 0:
        return 0
    raw = os.environ.get(_LAYERWISE_D_LATE_ENV, "").strip()
    if not raw:
        return None
    try:
        parsed = int(raw)
    except ValueError:
        parsed = -1
    if parsed >= 0:
        return min(parsed, total)
    logger.warning(
        "%s=%r is not a non-negative integer; using the step-time estimate",
        _LAYERWISE_D_LATE_ENV,
        raw,
    )
    return None


def _layerwise_decode_eager_wait() -> bool:
    """旧入口：以前让等待的那一步整步 eager。

    0.33 上逐层等待由 PIECEWISE/可打断图在层之间执行，不再需要整步 eager，
    这个变量只为识别旧脚本而保留。
    """
    if _flag_enabled(os.environ.get(_LAYERWISE_D_EAGER_WAIT_ENV, "")):
        logger.warning(
            "%s is obsolete on vLLM 0.33: per-layer waits run between graph "
            "pieces now. Remove it from the launch script.",
            _LAYERWISE_D_EAGER_WAIT_ENV,
        )
        return True
    return False


def _layerwise_decode_step_ms() -> float | None:
    """一个 decode token 的耗时；未设置表示不提前开始。"""
    raw = os.environ.get(_LAYERWISE_D_STEP_MS_ENV, "").strip()
    if not raw:
        return None
    try:
        parsed = float(raw)
    except ValueError:
        parsed = 0.0
    if parsed <= 0:
        logger.warning(
            "%s=%r is not a positive number; the FULL forward waits for every layer",
            _LAYERWISE_D_STEP_MS_ENV,
            raw,
        )
        return None
    return parsed


def _layerwise_decode_slack_ms() -> float:
    """最后一层保留的 RDMA 余量，默认 50ms。"""
    raw = os.environ.get(_LAYERWISE_D_SLACK_MS_ENV, "").strip()
    if not raw:
        return 50.0
    try:
        parsed = float(raw)
    except ValueError:
        parsed = -1.0
    if parsed >= 0:
        return parsed
    logger.warning(
        "%s=%r is not a non-negative number; using 50ms",
        _LAYERWISE_D_SLACK_MS_ENV,
        raw,
    )
    return 50.0


def _layerwise_layer_ms(arrived: dict[int, float]) -> float | None:
    """两批到达之间观测到的最慢单层耗时（毫秒）。

    开头几批往往是积压数据的集中投递，不代表 Prefill 的节奏，所以要等到
    首末两批之间至少跨过一个 step 才取样本。
    """
    if len(arrived) < 2:
        return None
    batches: dict[float, int] = {}
    for ts in arrived.values():
        batches[ts] = batches.get(ts, 0) + 1
    ordered = sorted(batches.items())
    if len(ordered) < 2:
        return None
    slowest = 0.0
    for (t0, _), (t1, count) in zip(ordered, ordered[1:]):
        if count <= 0 or t1 <= t0:
            continue
        slowest = max(slowest, (t1 - t0) * 1000.0 / count)
    if slowest <= 0:
        return None
    step_ms = _layerwise_decode_step_ms()
    if step_ms is not None:
        span_ms = (ordered[-1][0] - ordered[0][0]) * 1000.0
        if span_ms < step_ms:
            return None
    return slowest


def _layerwise_full_graph_remaining(total: int, layer_ms: float | None) -> int:
    """还能塞进一个 decode step 的层数。

    只有在 step_ms - remaining * layer_ms 仍不小于余量时才放行。缺 step
    时间或缺到达样本都等全部层到齐。
    """
    if total <= 0 or layer_ms is None or layer_ms <= 0:
        return 0
    step_ms = _layerwise_decode_step_ms()
    if step_ms is None:
        return 0
    budget = step_ms - _layerwise_decode_slack_ms()
    if budget <= 0:
        return 0
    return max(0, min(int(budget // layer_ms), total))


class LayerwiseXferResponse(core.MooncakeXferResponse):
    """带逐层进度的响应。

    omit_defaults 让未使用的字段不出现在报文里，批量路径的报文与 Core 完全
    相同，因此未开启逐层时与旧实现互通。
    """

    ready_layers: list[int] | None = None
    ready_reqs: list[str] | None = None


class HcuRegisterWorkerPayload(mooncake_utils.RegisterWorkerPayload):
    """在 Core 的注册报文上补 PCP 拓扑。"""

    pcp_size: int = 1
    pcp_sender_rotate: bool = False


@dataclass
class HcuEngineEntry(mooncake_utils.EngineEntry):
    """在 Core 的查询条目上补 PCP 拓扑。"""

    pcp_size: int = 1
    pcp_sender_rotate: bool = False


class HcuMooncakeBootstrapServer(mooncake_utils.MooncakeBootstrapServer):
    """记录 PCP 拓扑的 bootstrap 服务。"""

    def _register_routes(self):
        self.app.post("/register")(self.register_worker)
        self.app.get("/query", response_model=dict[int, HcuEngineEntry])(self.query)

    async def register_worker(self, payload: HcuRegisterWorkerPayload):
        if payload.pcp_size <= 0:
            raise HTTPException(
                status_code=400,
                detail=f"pcp_size must be positive, got {payload.pcp_size}",
            )
        if payload.tp_rank < 0 or payload.pp_rank < 0:
            raise HTTPException(
                status_code=400,
                detail=(
                    "tp_rank and pp_rank must be non-negative, got "
                    f"tp_rank={payload.tp_rank}, pp_rank={payload.pp_rank}"
                ),
            )
        if payload.dp_rank not in self.workers:
            self.workers[payload.dp_rank] = HcuEngineEntry(
                engine_id=payload.engine_id,
                worker_addr={},
                pcp_size=payload.pcp_size,
                pcp_sender_rotate=bool(payload.pcp_sender_rotate),
            )
        entry = self.workers[payload.dp_rank]
        if entry.engine_id != payload.engine_id:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Engine ID mismatch for dp_rank={payload.dp_rank}: "
                    f"expected {entry.engine_id}, got {payload.engine_id}"
                ),
            )
        if (
            entry.pcp_size != payload.pcp_size
            or entry.pcp_sender_rotate != bool(payload.pcp_sender_rotate)
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"PCP topology mismatch for dp_rank={payload.dp_rank}: "
                    f"registered pcp_size={entry.pcp_size}/"
                    f"rotate={entry.pcp_sender_rotate}, got "
                    f"pcp_size={payload.pcp_size}/"
                    f"rotate={payload.pcp_sender_rotate}"
                ),
            )
        tp_entry = entry.worker_addr.setdefault(payload.tp_rank, {})
        if payload.pp_rank in tp_entry:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Worker with dp_rank={payload.dp_rank}, "
                    f"tp_rank={payload.tp_rank}, pp_rank={payload.pp_rank} "
                    f"is already registered at {tp_entry[payload.pp_rank]}, "
                    f"but still want to register at {payload.addr}"
                ),
            )
        tp_entry[payload.pp_rank] = payload.addr
        logger.debug(
            "Registered layerwise worker: engine_id=%s dp_rank=%d tp_rank=%d "
            "pp_rank=%d pcp_size=%d rotate=%s at %s",
            payload.engine_id,
            payload.dp_rank,
            payload.tp_rank,
            payload.pp_rank,
            payload.pcp_size,
            payload.pcp_sender_rotate,
            payload.addr,
        )
        return {"status": "ok"}

    async def query(self) -> dict[int, HcuEngineEntry]:
        return self.workers


def _validate_worker_topology(
    worker_addr: dict[int, dict[int, str]],
    pcp_size: int,
    sender_rotate: bool = False,
) -> None:
    """在 Decode 扇出之前拒掉不完整的虚拟 TP/PP 拓扑。

    普通复制 PCP 只注册 rank 0，因此虚拟 TP 号是
    ``0, pcp_size, 2 * pcp_size, ...`` 的稀疏序列；按请求轮转时每个 PCP
    rank 都可能发送，于是改用连续的 0..N-1。
    """
    if pcp_size <= 0:
        raise ValueError(
            f"Mooncake bootstrap pcp_size must be positive, got {pcp_size}"
        )
    virtual_ranks = sorted(int(rank) for rank in worker_addr)
    if not virtual_ranks:
        raise ValueError("Mooncake bootstrap registered no virtual TP workers")
    if sender_rotate:
        if virtual_ranks != list(range(len(virtual_ranks))):
            raise ValueError(
                "Mooncake bootstrap registered non-contiguous virtual TP ranks: "
                f"{virtual_ranks}"
            )
        if len(virtual_ranks) % pcp_size:
            raise ValueError(
                "Mooncake bootstrap registered an incomplete PCP topology: "
                f"workers={len(virtual_ranks)}, pcp_size={pcp_size}"
            )
    else:
        if any(rank < 0 or rank % pcp_size for rank in virtual_ranks):
            raise ValueError(
                "Mooncake bootstrap registered invalid replicated-PCP ranks: "
                f"{virtual_ranks} (pcp_size={pcp_size})"
            )
        expected = [index * pcp_size for index in range(len(virtual_ranks))]
        if virtual_ranks != expected:
            raise ValueError(
                "Mooncake bootstrap registered non-contiguous replicated-PCP "
                f"ranks: {virtual_ranks}"
            )
    pp_rank_sets = {
        tuple(sorted(int(pp_rank) for pp_rank in pp_workers))
        for pp_workers in worker_addr.values()
    }
    if len(pp_rank_sets) != 1:
        raise ValueError(
            "Mooncake bootstrap registered inconsistent PP rank sets: "
            f"{sorted(pp_rank_sets)}"
        )
    pp_ranks = next(iter(pp_rank_sets), ())
    if pp_ranks != tuple(range(len(pp_ranks))):
        raise ValueError(
            f"Mooncake bootstrap registered non-contiguous PP ranks: {pp_ranks}"
        )


def _should_launch_bootstrap_server(config) -> bool:
    """复制 PCP 只让 rank 0 起 bootstrap，其余 rank 只跑发送循环。"""
    if not core.should_launch_bootstrap_server(config):
        return False
    pcp_size = int(
        getattr(config.parallel_config, "prefill_context_parallel_size", 1) or 1
    )
    if pcp_size <= 1:
        return True
    return get_pcp_group().rank_in_group == 0


class LayerwiseConnectorMetadata(core.MooncakeConnectorMetadata):
    """在 Core 元数据上补逐层需要的三样东西。"""

    def __init__(self):
        super().__init__()
        # 分配时就拿到的块表，不放进 reqs_to_send，保持 p_ready 仍然在
        # prefill 结束后才置位。
        self.layerwise_alloc: dict[Any, tuple[Any, list[list[int]]]] = {}
        # transfer_id -> proxy 回调地址；handshake 可能早于 prefill 结束。
        self.layerwise_notify: dict[str, str] = {}
        # 块表已经覆盖整个 prompt 的 transfer_id。
        self.layerwise_blocks_final: set[str] = set()


class LayerwiseWorker(core.MooncakeConnectorWorker):
    """逐层发送 / 按层等待的 worker。"""

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        transfer = vllm_config.kv_transfer_config
        producer = getattr(transfer, "kv_role", None) == "kv_producer" or (
            _config_is_producer(transfer)
        )
        self.layerwise_enabled = mooncake_layerwise_enabled(vllm_config) and producer
        parallel = vllm_config.parallel_config
        self.pcp_size = int(
            getattr(parallel, "prefill_context_parallel_size", 1) or 1
        )
        self.pcp_rank = 0
        if self.pcp_size > 1:
            self.pcp_rank = int(get_pcp_group().rank_in_group)

        # Core 的构造里有三处要用本模块的版本：PCP 感知的 bootstrap 选举、
        # 记录 PCP 拓扑的服务端。其余流程一行未改。
        initialize = bind_native(
            core.MooncakeConnectorWorker.__init__,
            {
                "should_launch_bootstrap_server": _should_launch_bootstrap_server,
                "MooncakeBootstrapServer": HcuMooncakeBootstrapServer,
            },
        )
        initialize(self, vllm_config, engine_id, kv_cache_config)

        # Core 初始化完成后再补逐层状态：此时发送线程已建好但还没绑 socket。
        self.bootstrap_tp_rank = self.tp_rank * self.pcp_size + self.pcp_rank
        self._pcp_sender_rotate = layerwise_pcp_rotate_enabled(
            self.layerwise_enabled, self.pcp_size, False
        )
        self._pcp_dummy_sender = (
            self.pcp_size > 1
            and self.is_kv_producer
            and not self._pcp_sender_rotate
            and self.pcp_rank != 0
        )
        self._remote_pcp_info: dict[Any, tuple[int, bool]] = {}
        # Decode 侧要认得带逐层进度的响应。
        self._xfer_resp_decoder = msgspec.msgpack.Decoder(LayerwiseXferResponse)

        self._layerwise_lock = threading.Lock()
        self._layerwise_epoch = 0
        self._layerwise_computed: dict[int, list[tuple[str, Any]]] = {}
        self._layerwise_flush_scheduled = False
        self._layerwise_flush_lock = asyncio.Lock()
        self._layerwise_alloc_blocks: dict[str, tuple[int, list[list[int]], str]] = {}
        self._layerwise_final_blocks: dict[str, list[list[int]]] = {}
        self._layerwise_sessions: dict[tuple, Any] = {}
        self._layerwise_blocks_final: set[str] = set()
        # 已经通知过 proxy 的 transfer_id，避免每步重复回调。
        self._layerwise_notified: set[str] = set()
        # Decode 侧逐层到达状态：接收线程写，forward 里等。
        self._layerwise_recv_cv = threading.Condition()
        self._layerwise_recv: dict[str, set[int]] = {}
        self._layerwise_recv_time: dict[str, dict[int, float]] = {}
        self._layerwise_recv_sources: dict[str, dict[int, set[str]]] = {}
        self._layerwise_recv_required: dict[str, int] = {}
        self._layerwise_active_pulls: dict[str, Any] = {}
        self._layerwise_recv_lifetimes: set[str] = set()
        self._layerwise_retired_recvs: set[str] = set()
        # D cleanup ACKs use the send channel, separately from receive-ready.
        self._layerwise_drained_recvs: set[str] = set()
        self._layerwise_failed_recvs: dict[str, set[int]] = {}
        self._layerwise_failed_after_release: set[str] = set()
        self._layerwise_forward_req_ids: set[str] | None = None
        self._layerwise_decode_released: set[str] = set()
        # 注册后的本地层号，升序。按层等待靠它找"下一层"。
        self._layerwise_wait_order: list[int] = []
        # 握手失败的块。get_finished 仍要回报请求，同时把这些块交给调度器。
        self._load_error_blocks: set[int] = set()

        if self.layerwise_enabled:
            logger.info(
                "Mooncake layerwise KV enabled on producer: send each layer once "
                "the block table covers the prompt."
            )
        if self._pcp_sender_rotate:
            logger.info(
                "Mooncake layerwise PCP rotate on: pcp_rank=%d/%d sends the "
                "requests whose transfer_id hashes to this rank",
                self.pcp_rank,
                self.pcp_size,
            )
        if _layerwise_decode_scheme_enabled() and self.is_kv_consumer:
            logger.info(
                "Mooncake layerwise decode: start once the tail fits in one step, "
                "wait per layer, step_ms=%s slack_ms=%s late_env=%s",
                os.environ.get(_LAYERWISE_D_STEP_MS_ENV, ""),
                _layerwise_decode_slack_ms(),
                os.environ.get(_LAYERWISE_D_LATE_ENV, ""),
            )

    # ---------------------------------------------------------------- Prefill

    def register_kv_caches(self, kv_caches) -> None:
        super().register_kv_caches(kv_caches)
        if not (self.is_kv_consumer and _layerwise_decode_scheme_enabled()):
            return
        # 按层等待由原生的逐层 attention 钩子执行，而同一层的 DSA indexer 在
        # 它之前就读缓存。所以每个等待点多等一层，层号顺序在这里定下来。
        self._layerwise_wait_order = sorted(
            {int(index) for index in (self.registered_layer_indices or ())}
        )
        logger.info(
            "Mooncake layerwise decode waits one layer ahead over layers %s",
            self._layerwise_wait_order,
        )

    def _cleanup_layerwise_transfer(self, transfer_id) -> None:
        with self._layerwise_lock:
            self._layerwise_alloc_blocks.pop(transfer_id, None)
            self._layerwise_final_blocks.pop(transfer_id, None)
            self._layerwise_blocks_final.discard(transfer_id)
            self._layerwise_notified.discard(transfer_id)

    def _finish_layerwise_send(self, send_meta) -> None:
        # A timeout can precede Prefill completion. Never release running P KV.
        if (
            send_meta.ready.is_set()
            and send_meta.p_req_id
            and not getattr(send_meta, "cancelled", False)
            and not send_meta.sending
            and send_meta.need_send > 0
            and send_meta.sent >= send_meta.need_send
            and self.reqs_need_send.get(send_meta.transfer_id) is send_meta
        ):
            self.reqs_need_send.pop(send_meta.transfer_id)
            self.finished_sending_reqs.add(send_meta.p_req_id)
            self._cleanup_layerwise_transfer(send_meta.transfer_id)

    async def _close_layerwise_sessions(self, sessions) -> None:
        # Serialize with descriptor construction, then drain outside the lock.
        # Once closed, even already queued flush callbacks cannot add writes.
        async with self._layerwise_flush_lock:
            for session in sessions:
                session["closed"] = True
                key = self._layerwise_session_key(
                    session["send_meta"].transfer_id, session["meta"]
                )
                with self._layerwise_lock:
                    if self._layerwise_sessions.get(key) is session:
                        self._layerwise_sessions.pop(key)
        futures = [future for session in sessions for future in session["futures"]]
        if futures:
            await asyncio.shield(asyncio.gather(*futures, return_exceptions=True))

    def _is_canonical_pcp_kv_replica(self) -> bool:
        """这个 rank 是否持有可发送的 PCP KV 副本。"""
        return self.pcp_size <= 1 or self.pcp_rank == 0

    def notify_layer_computed(self, layer_name: str) -> None:
        """某层 attention 返回了：记 event 并排队发送。"""
        if not self.layerwise_enabled:
            return
        # 轮转时每个 rank 都可能是某个请求的发送者，层事件都要记下；
        # 没有握手会话的 rank 不会真的发出 RDMA。
        if not self._pcp_sender_rotate and not self._is_canonical_pcp_kv_replica():
            return
        with self._layerwise_lock:
            bucket = self._layerwise_computed.setdefault(self._layerwise_epoch, [])
            # 自定义算子与 patch 过的 forward 都可能看到同一次写入，
            # 第一个 event 已经在这之后，直接跳过重复回调。
            if any(name == layer_name for name, _event in bucket):
                return
            bucket.append((layer_name, _record_kv_ready_event()))
        self._schedule_layerwise_flush()

    def _schedule_layerwise_flush(self) -> None:
        """把回调合并到发送线程上真正执行。"""
        sender_loop = getattr(self, "sender_loop", None)
        if sender_loop is None:
            return
        with self._layerwise_lock:
            if self._layerwise_flush_scheduled:
                return
            self._layerwise_flush_scheduled = True
        asyncio.run_coroutine_threadsafe(self._flush_scheduled_layers(), sender_loop)

    async def _flush_scheduled_layers(self) -> None:
        with self._layerwise_lock:
            self._layerwise_flush_scheduled = False
        try:
            await self._layerwise_flush()
        except Exception:
            logger.exception("Mooncake scheduled layerwise flush failed")

    def _begin_layerwise_forward(self, metadata) -> None:
        """每次 forward 一个新 epoch；分配块表与 p_ready 占位分开。"""
        alloc = getattr(metadata, "layerwise_alloc", None) or {}
        final_ids = {
            str(item)
            for item in (getattr(metadata, "layerwise_blocks_final", None) or ())
        }
        with self._layerwise_lock:
            self._layerwise_epoch += 1
            epoch = self._layerwise_epoch
            self._layerwise_blocks_final.update(final_ids)
            for req_id, (transfer_id, block_ids) in alloc.items():
                if block_ids:
                    self._layerwise_alloc_blocks[str(transfer_id)] = (
                        epoch,
                        block_ids,
                        req_id,
                    )
            current = self._layerwise_epoch
            self._layerwise_computed = {
                item_epoch: items
                for item_epoch, items in self._layerwise_computed.items()
                if item_epoch >= current - 2
            }
            # 握手可能早于块表分配到达。
            _apply_alloc_to_layerwise_sessions(
                self._layerwise_sessions,
                self._layerwise_alloc_blocks,
                self._layerwise_blocks_final,
            )
        if alloc:
            self._schedule_layerwise_flush()
        self._notify_layerwise_proxy(getattr(metadata, "layerwise_notify", None) or {})

    def _notify_layerwise_proxy(self, notifies: dict[str, str]) -> None:
        """块表分配好就通知 proxy，早于 Prefill 的响应。

        Decode 拿到这块信息就能先来握手，Prefill 也就能在算的过程中开始发。
        只有 TP0/PP0 发一次；轮转时 PCP rank 0 之外的 rank 不要重复通知。
        """
        if not notifies or not self.layerwise_enabled:
            return
        if int(getattr(self, "tp_rank", 0) or 0) != 0:
            return
        if int(getattr(self, "pp_rank", 0) or 0) != 0:
            return
        # 轮转时每个 PCP rank 都会分配到请求，只让 rank 0 通知 proxy。
        # 未轮转时保持原来的 tp/pp 判断，不额外按 PCP rank 过滤。
        if getattr(self, "_pcp_sender_rotate", False) and self.pcp_rank != 0:
            return
        _, bootstrap_port = core.get_mooncake_bootstrap_addr(self.vllm_config)
        for transfer_id, url in notifies.items():
            if not url or transfer_id in self._layerwise_notified:
                continue
            self._layerwise_notified.add(transfer_id)
            alloc = self._layerwise_alloc_blocks.get(transfer_id)
            request_id = alloc[2] if alloc else ""
            payload = {
                "transfer_id": transfer_id,
                "request_id": request_id,
                "remote_engine_id": self.engine_id,
                "remote_bootstrap_port": int(bootstrap_port),
            }
            threading.Thread(
                target=_post_layerwise_notify,
                args=(url, payload),
                daemon=True,
                name="mooncake-layerwise-notify",
            ).start()

    def _layerwise_session_key(self, transfer_id: str, meta) -> tuple:
        return (
            transfer_id,
            meta.remote_hostname,
            int(meta.remote_port),
            int(meta.remote_tp_rank),
            int(getattr(meta, "remote_pp_size", 1) or 1),
        )

    def _register_layerwise_session(
        self, d_req_id, send_meta, meta, local_regions, remote_regions
    ) -> None:
        key = self._layerwise_session_key(send_meta.transfer_id, meta)
        with self._layerwise_lock:
            alloc = self._layerwise_alloc_blocks.get(send_meta.transfer_id)
        epoch, block_ids, p_req_id = (self._layerwise_epoch, [], "")
        if alloc is not None:
            epoch, block_ids, p_req_id = alloc
        if block_ids and not send_meta.local_block_ids:
            # 只补块表，不置 ready：整份发送仍然要等 prefill 结束。
            send_meta.local_block_ids = block_ids
        regions_by_layer: dict[int, tuple[list, list]] = {}
        region_indices_by_name: dict[str, set[int]] = defaultdict(set)
        indexer_layers: set[int] = set()
        for local_region, remote_region in zip(local_regions, remote_regions):
            layer_index = local_region.layer_index
            paired_local, paired_remote = regions_by_layer.setdefault(
                layer_index, ([], [])
            )
            paired_local.append(local_region)
            paired_remote.append(remote_region)
            region_indices_by_name[local_region.layer_name].add(layer_index)
            if "indexer" in local_region.layer_name:
                indexer_layers.add(layer_index)
        session = {
            "d_req_id": d_req_id,
            "send_meta": send_meta,
            "meta": meta,
            "local_regions": local_regions,
            "remote_regions": remote_regions,
            "regions_by_layer": regions_by_layer,
            "region_indices_by_name": region_indices_by_name,
            "indexer_layers": indexer_layers,
            "hook_indices": {},
            "computed_cursor": 0,
            "pending_events": {},
            "remote_session": f"{meta.remote_hostname}:{meta.remote_port}",
            "epoch": epoch,
            "block_ids": block_ids,
            "p_req_id": p_req_id or send_meta.p_req_id,
            "sent_layers": set(),
            "sent_with_blocks": None,
            "futures": [],
            "future_layers": {},
            "future_wake": asyncio.Event(),
            "errors": [],
            "full_resent": False,
            "blocks_final": str(send_meta.transfer_id)
            in getattr(self, "_layerwise_blocks_final", set()),
            "closed": False,
        }
        with self._layerwise_lock:
            self._layerwise_sessions[key] = session

    async def _layerwise_flush(self) -> None:
        """把新回调刷给已经有握手会话的请求。"""
        async with self._layerwise_flush_lock:
            with self._layerwise_lock:
                computed = {
                    epoch: list(items)
                    for epoch, items in self._layerwise_computed.items()
                }
                finals = dict(self._layerwise_final_blocks)
                sessions = list(self._layerwise_sessions.values())
            for session in sessions:
                await self._flush_one_layerwise_session(session, computed, finals)

    async def _flush_one_layerwise_session(
        self, session: dict, computed: dict[int, list], finals: dict[str, list]
    ) -> None:
        if session.get("closed") or getattr(session["send_meta"], "cancelled", False):
            return
        transfer_id = session["send_meta"].transfer_id
        final_blocks = finals.get(transfer_id)
        with self._layerwise_lock:
            if final_blocks is not None:
                session["final_blocks"] = final_blocks
                session["prefill_done"] = True
                session["blocks_final"] = True
            # 只发计算覆盖 prompt 的最后一轮，不能按块表容量判断。
            if not session.get("blocks_final"):
                return
        if not session["block_ids"] and session.get("final_blocks"):
            session["block_ids"] = session["final_blocks"]
        if session.get("final_blocks") and not session["sent_layers"]:
            session["block_ids"] = session["final_blocks"]
        if not session["block_ids"]:
            return
        send_meta = session["send_meta"]
        previous_blocks = send_meta.local_block_ids
        send_meta.local_block_ids = session["block_ids"]
        regions_by_layer = session["regions_by_layer"]
        events_by_index = session["pending_events"]
        epoch_computed = computed.get(session["epoch"], [])
        for cursor in range(session["computed_cursor"], len(epoch_computed)):
            layer_name, event = epoch_computed[cursor]
            indices = session["hook_indices"].get(layer_name)
            if indices is None:
                indices = set(session["region_indices_by_name"].get(layer_name, ()))
                try:
                    hook_index = extract_layer_index(layer_name)
                except Exception:
                    hook_index = None
                if hook_index in regions_by_layer and (
                    "indexer" in layer_name or hook_index in session["indexer_layers"]
                ):
                    indices.add(hook_index)
                session["hook_indices"][layer_name] = indices
            for layer_index in indices - session["sent_layers"]:
                events_by_index[layer_index] = (cursor, event)
        session["computed_cursor"] = len(epoch_computed)
        if session.get("prefill_done"):
            for layer_index in regions_by_layer.keys() - session["sent_layers"]:
                events_by_index.setdefault(layer_index, (-1, None))
        pending_indices = sorted(events_by_index)
        # flush 提前返回时条目会留在 pending_events，prefill_done 的兜底还
        # 可能把旧下标塞回来；重发它们只浪费带宽、拖慢剩下的层。块表增长
        # 由下面唯一一次整份重发处理。
        repeated = [
            index for index in pending_indices if index in session["sent_layers"]
        ]
        if repeated:
            for layer_index in repeated:
                events_by_index.pop(layer_index, None)
            pending_indices = [
                index
                for index in pending_indices
                if index not in session["sent_layers"]
            ]
        hold, max_layers = _layerwise_send_limits()
        # pending 已经覆盖本 rank 上所有未发的层（含 MTP/draft 层），所以
        # 不必等 prefill_done；没出现过的层由 prefill_done 的兜底补上。
        unsent = set(regions_by_layer) - session["sent_layers"]
        tail_ready = bool(pending_indices) and set(pending_indices) >= unsent
        if (
            pending_indices
            and not session.get("prefill_done")
            and not tail_ready
            and len(pending_indices) < hold
        ):
            if previous_blocks:
                send_meta.local_block_ids = previous_blocks
            return
        capped = False
        if max_layers is not None and len(pending_indices) > max_layers:
            pending_indices = pending_indices[:max_layers]
            capped = True
        paired_local = []
        paired_remote = []
        for layer_index in pending_indices:
            local, remote = regions_by_layer[layer_index]
            paired_local.extend(local)
            paired_remote.extend(remote)
        grouped_src: list[int] = []
        grouped_dst: list[int] = []
        grouped_len: list[int] = []
        latest_event = None
        if pending_indices:
            # 回调可能乱序，等最晚的那一个。
            ready_events = [
                events_by_index[index]
                for index in pending_indices
                if events_by_index[index][1] is not None
            ]
            if ready_events:
                latest_event = max(ready_events, key=lambda item: item[0])[1]
            src_ptrs, dst_ptrs, lengths, err_reqs, err_msg = (
                await self._build_transfer_params(
                    [(session["d_req_id"], send_meta)],
                    session["meta"],
                    paired_local,
                    paired_remote,
                )
            )
            session["sent_layers"].update(pending_indices)
            for layer_index in pending_indices:
                events_by_index.pop(layer_index, None)
            if session["sent_with_blocks"] is None:
                session["sent_with_blocks"] = session["block_ids"]
            if err_reqs:
                session["errors"].append(err_msg or "layerwise transfer build failed")
            else:
                grouped_src, grouped_dst, grouped_len = src_ptrs, dst_ptrs, lengths
        if grouped_src:
            logger.info(
                "Mooncake layerwise send layers=%s-%s count=%s descs=%s "
                "prefill_done=%s transfer_id=%s req_id=%s",
                pending_indices[0],
                pending_indices[-1],
                len(pending_indices),
                len(grouped_src),
                bool(session.get("prefill_done")),
                transfer_id,
                session["p_req_id"] or send_meta.p_req_id,
            )
            future = self.sender_loop.run_in_executor(
                self._sender_executor,
                self._send_layer_blocks,
                latest_event,
                session["remote_session"],
                grouped_src,
                grouped_dst,
                grouped_len,
            )
            session["futures"].append(future)
            session["future_layers"][id(future)] = list(pending_indices)
            wake = session.get("future_wake")
            if wake is not None:
                wake.set()
        # 分块 prefill 让块表变长：整份重发一次。
        final_blocks = session.get("final_blocks")
        if (
            session.get("prefill_done")
            and final_blocks
            and session["sent_layers"]
            and final_blocks != session.get("sent_with_blocks")
            and not session["full_resent"]
        ):
            send_meta.local_block_ids = final_blocks
            src_ptrs, dst_ptrs, lengths, err_reqs, err_msg = (
                await self._build_transfer_params(
                    [(session["d_req_id"], send_meta)],
                    session["meta"],
                    session["local_regions"],
                    session["remote_regions"],
                )
            )
            session["full_resent"] = True
            if err_reqs:
                session["errors"].append(err_msg or "layerwise full resend failed")
            elif src_ptrs:
                logger.info(
                    "Mooncake layerwise block ids changed for %s; resend full KV "
                    "to keep decode consistent.",
                    transfer_id,
                )
                future = self.sender_loop.run_in_executor(
                    self._sender_executor,
                    self._send_layer_blocks,
                    None,
                    session["remote_session"],
                    src_ptrs,
                    dst_ptrs,
                    lengths,
                )
                session["futures"].append(future)
                session["future_layers"][id(future)] = list(
                    session["regions_by_layer"]
                )
                wake = session.get("future_wake")
                if wake is not None:
                    wake.set()
        if session.get("prefill_done") and session.get("final_blocks"):
            send_meta.local_block_ids = session["final_blocks"]
        elif previous_blocks and not session.get("prefill_done"):
            send_meta.local_block_ids = previous_blocks
        if capped:
            self._schedule_layerwise_flush()

    def _send_layer_blocks(
        self,
        event,
        remote_session: str,
        src_ptrs: list[int],
        dst_ptrs: list[int],
        lengths: list[int],
    ) -> int:
        """等 event、提交一批异步 RDMA，再等它完成。"""
        if event is not None:
            event.synchronize()
        if not src_ptrs:
            return 0
        return self._send_blocks_async(remote_session, src_ptrs, dst_ptrs, lengths)

    def _send_blocks_async(
        self,
        remote_session: str,
        src_ptrs: list[int],
        dst_ptrs: list[int],
        lengths: list[int],
    ) -> int:
        """提交一批异步写并等它的最终状态；引擎不支持时退回同步写。"""
        async_submit = getattr(self.engine, "batch_transfer_async_write", None)
        status_wait = getattr(self.engine, "get_batch_transfer_status", None)
        if not callable(async_submit) or not callable(status_wait):
            logger.warning(
                "Mooncake async batch API is unavailable; using sync write"
            )
            return self._send_blocks(remote_session, src_ptrs, dst_ptrs, lengths)
        start_time = time.perf_counter()
        try:
            batch_id = async_submit(remote_session, src_ptrs, dst_ptrs, lengths)
            ret_value = -1 if not batch_id else status_wait([batch_id])
        except Exception:
            logger.exception("Mooncake async batch transfer failed")
            ret_value = -1
        duration = time.perf_counter() - start_time
        if ret_value == 0:
            self.xfer_stats.record_transfer(
                duration_s=duration,
                total_bytes=sum(lengths),
                num_descs=len(src_ptrs),
            )
            logger.debug("Async sending to %s done, took %s", remote_session, duration)
        else:
            self.xfer_stats.record_failed_transfer()
            logger.warning(
                "Async sending to %s failed (ret=%s) after %s (%d descriptors, "
                "%d bytes)",
                remote_session,
                ret_value,
                duration,
                len(src_ptrs),
                sum(lengths),
            )
        return ret_value

    async def _notify_decode_layers_ready(
        self, identity: bytes, sock, layers: list[int], req_ids=None
    ) -> None:
        """告诉 Decode 这些层已经写完；FINISH 仍然最后发。"""
        if not layers or not _layerwise_decode_scheme_enabled():
            return
        response = LayerwiseXferResponse(
            status=core.MooncakeXferResponseStatus.CONTINUE,
            ready_layers=[int(layer) for layer in layers],
            ready_reqs=list(req_ids) if req_ids else None,
        )
        await sock.send_multipart((identity, self._encoder.encode(response)))

    async def _drain_layerwise_continues(
        self, sessions: list, identity: bytes, sock, stop: asyncio.Event
    ) -> None:
        """每批 RDMA 完成就发一条 CONTINUE，后面的层继续算。"""
        seen: dict[int, set[int]] = {id(session): set() for session in sessions}
        while True:
            progressed = False
            for session in sessions:
                session_seen = seen[id(session)]
                fresh = [
                    future
                    for future in session["futures"]
                    if id(future) not in session_seen
                ]
                if not fresh:
                    continue
                progressed = True
                for future in fresh:
                    session_seen.add(id(future))
                    try:
                        ret_value = await asyncio.shield(future)
                    except Exception as exc:
                        session["errors"].append(f"layerwise transfer failed: {exc}")
                        continue
                    if ret_value != 0:
                        session["errors"].append(
                            f"Mooncake transfer engine returned {ret_value}"
                        )
                    else:
                        layers = session.get("future_layers", {}).pop(id(future), None)
                        if layers:
                            logger.info(
                                "Mooncake layerwise sent layers=%s-%s count=%s "
                                "transfer_id=%s req_id=%s",
                                min(layers),
                                max(layers),
                                len(layers),
                                session["send_meta"].transfer_id,
                                session.get("p_req_id")
                                or session["send_meta"].p_req_id,
                            )
                            try:
                                # 部分块表永远不置 blocks_final，Decode 不会
                                # 在缺后续分块时开始读。
                                if session.get("closed") or not session.get(
                                    "blocks_final"
                                ):
                                    continue
                                req_id = session.get("d_req_id")
                                await self._notify_decode_layers_ready(
                                    identity,
                                    sock,
                                    layers,
                                    [req_id] if req_id else None,
                                )
                            except Exception as exc:
                                session["errors"].append(
                                    f"layerwise decode notify failed: {exc}"
                                )
                await self._layerwise_flush()
            if progressed:
                continue
            if stop.is_set():
                pending = False
                for session in sessions:
                    session_seen = seen[id(session)]
                    if any(
                        id(future) not in session_seen
                        for future in session["futures"]
                    ):
                        pending = True
                        break
                if not pending:
                    break
                continue
            waiters = [asyncio.create_task(stop.wait())]
            for session in sessions:
                wake = session.get("future_wake")
                if wake is not None:
                    waiters.append(asyncio.create_task(wake.wait()))
            _done, pending_tasks = await asyncio.wait(
                waiters, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending_tasks:
                task.cancel()
            await asyncio.gather(*pending_tasks, return_exceptions=True)
            for session in sessions:
                wake = session.get("future_wake")
                if wake is not None and wake.is_set():
                    wake.clear()

    async def _send_kv_layerwise(
        self, identity: bytes, sock, meta, pending_reqs, local_regions, remote_regions
    ) -> None:
        """Close and drain every destination before acknowledging its lifetime."""
        sessions = []
        for d_req_id, send_meta in pending_reqs.items():
            if not send_meta.need_send:
                self.resolve_need_send(
                    send_meta,
                    self.transfer_topo.handshake_target_ranks(meta.remote_tp_size),
                )
            self._register_layerwise_session(
                d_req_id, send_meta, meta, local_regions, remote_regions
            )
            key = self._layerwise_session_key(send_meta.transfer_id, meta)
            sessions.append(self._layerwise_sessions[key])
            # Core's expiry scan must see in-flight work throughout the send,
            # including time spent waiting for GPU events and executor slots.
            send_meta.sending += 1
        stop_continue = asyncio.Event()
        drain_task = asyncio.create_task(
            self._drain_layerwise_continues(sessions, identity, sock, stop_continue)
        )
        wait_tasks = {
            asyncio.create_task(self._wait_layerwise_ready(req_id, send_meta)): req_id
            for req_id, send_meta in pending_reqs.items()
        }
        err_reqs: list = []
        err_msg: str | None = None
        ready_reqs = set()
        try:
            await self._layerwise_flush()
            while wait_tasks:
                done, _ = await asyncio.wait(
                    wait_tasks,
                    timeout=envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    err_reqs.extend(wait_tasks.values())
                    err_msg = "Timeout waiting for P side ready."
                    await self._close_layerwise_sessions(
                        [s for s in sessions if s["d_req_id"] in err_reqs]
                    )
                    break
                for task in done:
                    wait_tasks.pop(task)
                    req_id, send_meta = task.result()
                    if getattr(send_meta, "cancelled", False):
                        err_reqs.append(req_id)
                    else:
                        ready_reqs.add(req_id)
            await self._layerwise_flush()
            stop_continue.set()
            await drain_task
        except Exception as exc:
            logger.exception("Mooncake layerwise send failed")
            err_reqs = list(pending_reqs)
            err_msg = str(exc)
        finally:
            for task in wait_tasks:
                task.cancel()
            await asyncio.gather(*wait_tasks, return_exceptions=True)
            stop_continue.set()
            await self._close_layerwise_sessions(sessions)
            await asyncio.gather(drain_task, return_exceptions=True)
            for session in sessions:
                send_meta = session["send_meta"]
                send_meta.sent += 1
                send_meta.sending -= 1
                self._finish_layerwise_send(send_meta)
                if not send_meta.p_req_id and not send_meta.sending:
                    with self._layerwise_lock:
                        allocated = send_meta.transfer_id in self._layerwise_alloc_blocks
                    if not allocated:
                        # An early D handshake may never get a matching P request.
                        self.reqs_need_send.pop(send_meta.transfer_id, None)
        for session in sessions:
            if session["errors"] and session["d_req_id"] not in err_reqs:
                err_reqs.append(session["d_req_id"])
                err_msg = err_msg or session["errors"][0]
        ok_reqs = sorted(ready_reqs - set(err_reqs))
        response = LayerwiseXferResponse(
            status=core.MooncakeXferResponseStatus.FINISH,
            ok_reqs=ok_reqs or None,
            err_reqs=err_reqs or None,
            err_msg=err_msg,
        )
        await sock.send_multipart((identity, self._encoder.encode(response)))

    async def _wait_layerwise_ready(self, d_req_id, send_meta):
        await send_meta.ready.wait()
        return d_req_id, send_meta

    # ------------------------------------------------------------ 握手入口

    async def _reject_with_finish(self, identity, sock, d_req_ids, message: str):
        """校验失败时回一条带 err_reqs 的 FINISH。

        Decode 收到后结束这次拉取，并把对应块记成加载失败。用 FINISH 而不是
        ERROR，接收循环才会把响应交给 process_pulling_result。
        """
        logger.error(message)
        await sock.send_multipart(
            (
                identity,
                self._encoder.encode(
                    LayerwiseXferResponse(
                        status=core.MooncakeXferResponseStatus.FINISH,
                        err_reqs=list(d_req_ids) or None,
                        err_msg=message,
                    )
                ),
            )
        )

    async def send_kv_to_decode(self, identity: bytes, sock, meta) -> None:
        if getattr(self, "_pcp_sender_rotate", False):
            # Decode 只会连负责该请求的 rank。连错就拒绝，避免同一份 KV 再传一次。
            foreign = [
                transfer_id
                for _d_req_id, (transfer_id, _blocks) in meta.req_blocks.items()
                if pcp_sender_rank(transfer_id, self.pcp_size) != self.pcp_rank
            ]
            if foreign:
                await self._reject_with_finish(
                    identity,
                    sock,
                    meta.req_blocks,
                    "Mooncake PCP rotate sender rejected transfer_id "
                    f"{foreign} on pcp_rank={self.pcp_rank}/{self.pcp_size}.",
                )
                return
        if not self.layerwise_enabled:
            return await super().send_kv_to_decode(identity, sock, meta)
        if meta.remote_tp_size <= 0 or not (
            0 <= meta.remote_tp_rank < meta.remote_tp_size
        ):
            await self._reject_with_finish(
                identity,
                sock,
                meta.req_blocks,
                "Mooncake remote TP size/rank is invalid: "
                f"size={meta.remote_tp_size}, rank={meta.remote_tp_rank}.",
            )
            return
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(
            meta.remote_tp_size
        )
        if meta.remote_tp_rank not in remote_tp_ranks:
            await self._reject_with_finish(
                identity,
                sock,
                meta.req_blocks,
                f"This D tp_rank {meta.remote_tp_rank} is not paired with P "
                f"tp_rank {self.tp_rank}; expected one of {remote_tp_ranks}.",
            )
            return
        local_regions = self._get_transfer_regions(
            self.kv_caches_base_addr,
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
            self.registered_layer_names,
            self.registered_layer_indices,
            self.registered_group_indices,
        )
        remote_regions = self._get_transfer_regions(
            meta.kv_caches_base_addr,
            meta.block_lens,
            meta.kv_block_lens,
            meta.registered_layer_names,
            meta.registered_layer_indices,
            meta.registered_group_indices,
        )
        local_regions, remote_regions, align_err = core._align_transfer_regions(
            local_regions, remote_regions
        )
        if align_err is not None:
            await self._reject_with_finish(
                identity, sock, meta.req_blocks, align_err
            )
            return
        validation_err = core._validate_asymmetric_region_lengths(
            local_regions=local_regions,
            remote_regions=remote_regions,
            local_tp_size=self.tp_size,
            remote_tp_size=meta.remote_tp_size,
            producer_cache_replicated=self._producer_cache_is_replicated(),
        )
        if validation_err is not None:
            await self._reject_with_finish(
                identity, sock, meta.req_blocks, validation_err
            )
            return
        pending_reqs: dict = {}
        for d_req_id, (transfer_id, _blocks) in meta.req_blocks.items():
            if transfer_id not in self.reqs_need_send:
                self.reqs_need_send[transfer_id] = core.SendBlockMeta(
                    p_req_id="",
                    transfer_id=transfer_id,
                    local_block_ids=[],
                    ready=asyncio.Event(),
                )
            pending_reqs[d_req_id] = self.reqs_need_send[transfer_id]
        await self._send_kv_layerwise(
            identity, sock, meta, pending_reqs, local_regions, remote_regions
        )

    async def record_send_reqs(self, metadata) -> None:
        """Core 的登记逻辑，外加：逐层要记住最终块表；PCP 非 owner 立即完成。"""
        for p_req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items():
            if block_ids:
                if replicated_pcp_send_skipped(
                    self._pcp_dummy_sender,
                    getattr(self, "_pcp_sender_rotate", False),
                    self.pcp_rank,
                    self.pcp_size,
                    transfer_id,
                ):
                    # 复制 PCP 每个 rank 都有同一份 KV。非 rank 0（以及轮转时
                    # 不属于自己的请求）立刻报完成，执行器的 world-size 汇总
                    # 不会等它；真正拥有的 rank 仍然发 RDMA。
                    self.reqs_need_send.pop(transfer_id, None)
                    self.finished_sending_reqs.add(p_req_id)
                    self._cleanup_layerwise_transfer(transfer_id)
                    continue
                send_meta = self.reqs_need_send[transfer_id]
                send_meta.p_req_id = p_req_id
                send_meta.local_block_ids = block_ids
                send_meta.expire_time = (
                    time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
                )
                send_meta.ready.set()
                if self.layerwise_enabled:
                    with self._layerwise_lock:
                        self._layerwise_final_blocks[transfer_id] = block_ids
                    self._finish_layerwise_send(send_meta)
            else:
                # 来自 update_state_after_alloc，还没走到 request_finished。
                if transfer_id not in self.reqs_need_send:
                    self.reqs_need_send[transfer_id] = core.SendBlockMeta(
                        p_req_id=p_req_id,
                        transfer_id=transfer_id,
                        local_block_ids=[],
                        ready=asyncio.Event(),
                    )
        for transfer_id in metadata.reqs_not_processed:
            send_meta = self.reqs_need_send.get(transfer_id)
            if not self.layerwise_enabled:
                self.reqs_need_send.pop(transfer_id, None)
                self._cleanup_layerwise_transfer(transfer_id)
                continue
            with self._layerwise_lock:
                alloc = self._layerwise_alloc_blocks.get(transfer_id)
                sessions = [
                    session for session in self._layerwise_sessions.values()
                    if session["send_meta"].transfer_id == transfer_id
                ]
            if send_meta is not None:
                send_meta.cancelled = True
                # Cancellation owns the sole completion ACK after draining.
                send_meta.expire_time = float("inf")
                send_meta.ready.set()
            await self._close_layerwise_sessions(sessions)
            req_id = (send_meta.p_req_id if send_meta is not None else "") or (
                alloc[2] if alloc else ""
            )
            self.reqs_need_send.pop(transfer_id, None)
            self._cleanup_layerwise_transfer(transfer_id)
            if req_id:
                # The scheduler pins cancelled producer blocks until this ACK.
                self.finished_sending_reqs.add(req_id)

    async def fetch_finished_sending_reqs(self):
        tracked = set(self.reqs_need_send)
        finished = await super().fetch_finished_sending_reqs()
        for transfer_id in tracked - self.reqs_need_send.keys():
            self._cleanup_layerwise_transfer(transfer_id)
        return finished

    # ------------------------------------------------------------- Bootstrap

    async def register_worker_with_bootstrap(self) -> None:
        if self._pcp_dummy_sender:
            # 复制 PCP 的 bootstrap 拓扑里只有 rank 0；其余 rank 仍要跑发送
            # 循环，本地汇总才能完成。
            logger.debug(
                "Skipping Mooncake bootstrap registration for replicated PCP "
                "rank %d",
                self.pcp_rank,
            )
            return
        import httpx
        from vllm.utils.network_utils import make_zmq_path

        host, port = core.get_mooncake_bootstrap_addr(self.vllm_config)
        url = make_zmq_path("http", host, port) + "/register"
        worker_addr = make_zmq_path("tcp", self.hostname, self.side_channel_port)
        payload = HcuRegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.dp_rank,
            tp_rank=self.bootstrap_tp_rank,
            pp_rank=self.pp_rank,
            addr=worker_addr,
            pcp_size=self.pcp_size,
            pcp_sender_rotate=bool(getattr(self, "_pcp_sender_rotate", False)),
        )
        while True:
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.post(url, json=payload.model_dump())
                    response.raise_for_status()
                logger.debug("Successfully registered with bootstrap server at %s", url)
                break
            except httpx.ConnectError:
                await asyncio.sleep(1)
            except Exception as exc:
                err_msg = (
                    exc.response.text
                    if isinstance(exc, httpx.HTTPStatusError)
                    else str(exc)
                )
                logger.error(
                    "Error registering %s with bootstrap server: %s",
                    payload,
                    err_msg,
                )
                raise exc

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr: str):
        import httpx

        url = remote_bootstrap_addr + "/query"
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(url)
                response.raise_for_status()
                data: dict = response.json()
                for _, dp_entry in data.items():
                    remote_engine_id = dp_entry["engine_id"]
                    worker_addr = {
                        int(tp_rank): {
                            int(pp_rank): addr for pp_rank, addr in tp_entry.items()
                        }
                        for tp_rank, tp_entry in dp_entry["worker_addr"].items()
                    }
                    remote_pcp_size = int(dp_entry.get("pcp_size", 1) or 1)
                    remote_rotate = bool(dp_entry.get("pcp_sender_rotate", False))
                    num_virtual = len(worker_addr)
                    _validate_worker_topology(
                        worker_addr, remote_pcp_size, remote_rotate
                    )
                    self._remote_agents[remote_engine_id] = worker_addr
                    self._remote_pcp_info[remote_engine_id] = (
                        remote_pcp_size,
                        remote_rotate,
                    )
                    self._tp_size[remote_engine_id] = (
                        num_virtual // remote_pcp_size
                        if remote_rotate
                        else num_virtual
                    )
        except Exception as exc:
            logger.error(
                "Failed to connect to bootstrap server %s: %s",
                remote_bootstrap_addr,
                exc,
            )
        # 无论成败都要唤醒等待者，否则 Decode 会一直挂着。
        self._pending_bootstrap_queries[remote_bootstrap_addr].set()
        del self._pending_bootstrap_queries[remote_bootstrap_addr]

    def receive_kv(self, remote_engine_id, pull_metas) -> None:
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(
            self._tp_size[remote_engine_id]
        )
        remote_pcp_size, remote_rotate = _unpack_remote_pcp(
            self._remote_pcp_info.get(remote_engine_id)
        )
        if remote_pcp_size > 1 and remote_rotate:
            # 上一笔还占着 rank 0 时，这一笔改走另一张网卡。
            for sender_rank, group in group_reqs_by_pcp_sender(
                pull_metas, remote_pcp_size
            ).items():
                virtual_ranks = [
                    tp_rank * remote_pcp_size + sender_rank
                    for tp_rank in remote_tp_ranks
                ]
                try:
                    _dispatch_receive(
                        self,
                        remote_engine_id,
                        group,
                        virtual_ranks,
                        remote_pcp_size,
                        remote_rotate,
                    )
                except Exception as exc:
                    # 前面的组已经派发，Prefill 可能正在写它们的块。失败只能
                    # 作用在这一组上，不能把在途的请求一起结掉。
                    logger.exception(
                        "Mooncake layerwise dispatch failed for engine %s pcp "
                        "sender rank %s reqs %s",
                        remote_engine_id,
                        sender_rank,
                        sorted(group),
                    )
                    self._fail_layerwise_bootstrap(group, str(exc))
            return
        if remote_pcp_size > 1:
            virtual_ranks = [
                tp_rank * remote_pcp_size for tp_rank in remote_tp_ranks
            ]
        else:
            virtual_ranks = remote_tp_ranks
        _dispatch_receive(
            self,
            remote_engine_id,
            pull_metas,
            virtual_ranks,
            remote_pcp_size,
            remote_rotate,
        )

    # ---------------------------------------------------------------- Decode

    async def receive_kv_from_single_worker(self, worker_addr, pull_metas):
        scoped = SourcePullMetas(pull_metas, worker_addr)
        try:
            await super().receive_kv_from_single_worker(worker_addr, scoped)
        finally:
            # A dropped socket is not proof that the peer stopped writing.
            # Wake readers with an error, but keep the destination lease pinned.
            unfinished = set(scoped) - scoped.completed
            if unfinished and _layerwise_decode_scheme_enabled():
                logger.error(
                    "Mooncake source %s closed before completion for %s; "
                    "retaining destination blocks until worker teardown",
                    worker_addr, sorted(unfinished),
                )
                for req_id in unfinished:
                    self._note_failed_layerwise_pull(scoped[req_id])

    async def retire_layerwise_receives(self, req_ids):
        with self._layerwise_recv_cv:
            for req_id in set(req_ids) & self._layerwise_recv_lifetimes:
                if req_id in self._layerwise_active_pulls:
                    self._layerwise_retired_recvs.add(req_id)
                else:
                    self._layerwise_recv_lifetimes.discard(req_id)
                    self._layerwise_failed_recvs.pop(req_id, None)
                    self._layerwise_failed_after_release.discard(req_id)
                    self._layerwise_drained_recvs.add(req_id)

    async def collect_layerwise_receive_results(self, finished_req_ids):
        """Collect readiness and retirement ACKs atomically on the receive loop.

        finished_recving may precede the last RDMA write. finished_sending on D
        is emitted only after retirement AND all sources have stopped writing.
        Each worker emits at most one event on each channel for a request, so
        Core's TP/PP completion aggregation can keep its native counters.
        """
        await self.retire_layerwise_receives(finished_req_ids)
        drained = self._layerwise_drained_recvs
        ready = self.finished_recving_reqs
        self._layerwise_drained_recvs = set()
        self.finished_recving_reqs = set()
        return drained or None, ready or None

    def _fail_layerwise_bootstrap(self, pull_metas, message):
        # 内核的 handle_new_engine_id 可能已经把同一批请求结掉了。重复跑一遍
        # 失败流程会让 finished-recving 和失败块各上报两次。
        pending = {
            req_id: pull
            for req_id, pull in pull_metas.items()
            if not getattr(pull, _LAYERWISE_FAILED_ATTR, False)
        }
        if not pending:
            return
        # No source has been dispatched, so account for one failed operation.
        for pull in pending.values():
            pull.pull_tasks_count = 1
        self.process_pulling_result(
            LayerwiseXferResponse(
                status=core.MooncakeXferResponseStatus.FINISH,
                err_reqs=list(pending),
                err_msg=message,
            ),
            pending,
        )

    def _fail_pull_metas(self, pull_metas, err_msg):
        """A native socket failure is not a peer drain acknowledgement."""
        if not _layerwise_decode_scheme_enabled():
            return super()._fail_pull_metas(pull_metas, err_msg)
        if isinstance(pull_metas, SourcePullMetas):
            for req_id in set(pull_metas) - pull_metas.completed:
                self._note_failed_layerwise_pull(pull_metas[req_id])
            return
        # Bootstrap failed before any source could start writing.
        self._fail_layerwise_bootstrap(pull_metas, err_msg)

    def _handle_failed_recv(self, pull_metas, req_ids, reason):
        """Support Core versions with a direct receive-failure callback."""
        if not _layerwise_decode_scheme_enabled():
            return super()._handle_failed_recv(pull_metas, req_ids, reason)
        if isinstance(pull_metas, SourcePullMetas):
            for req_id in set(req_ids) - pull_metas.completed:
                if req_id in pull_metas:
                    self._note_failed_layerwise_pull(pull_metas[req_id])
            return
        self._fail_layerwise_bootstrap(
            {req_id: pull_metas[req_id] for req_id in req_ids if req_id in pull_metas},
            reason,
        )

    async def handle_new_engine_id(self, remote_engine_id, pull_metas):
        try:
            await super().handle_new_engine_id(remote_engine_id, pull_metas)
            if remote_engine_id in self._remote_agents:
                return
            message = f"Mooncake bootstrap did not find engine {remote_engine_id}"
        except Exception as exc:
            message = str(exc)
        self._fail_layerwise_bootstrap(pull_metas, message)

    async def _start_load_kv(self, reqs_to_recv):
        for engine_id, pull_metas in reqs_to_recv.items():
            if engine_id not in self._remote_agents:
                asyncio.create_task(self.handle_new_engine_id(engine_id, pull_metas))
            else:
                try:
                    self.receive_kv(engine_id, pull_metas)
                except Exception as exc:
                    self._fail_layerwise_bootstrap(pull_metas, str(exc))

    def _note_layerwise_decode_progress(self, response, pull_metas) -> None:
        """记录已到达的层，剩下的层少到能塞进一个 step 就放行。"""
        if not _layerwise_decode_scheme_enabled() or not self.is_kv_consumer:
            return
        layers = getattr(response, "ready_layers", None) or []
        if not layers:
            return
        cv = getattr(self, "_layerwise_recv_cv", None)
        if cv is None:
            return
        # ready_reqs 指出这一批属于哪些请求；缺省表示旧报文，整条握手都算。
        ready_reqs = getattr(response, "ready_reqs", None)
        if ready_reqs:
            wanted = set(ready_reqs)
            targets = [
                meta for meta in pull_metas.values() if meta.d_req_id in wanted
            ]
            if not targets:
                return
        else:
            targets = list(pull_metas.values())
        expected = {
            int(index)
            for index in (getattr(self, "registered_layer_indices", None) or [])
        }
        with cv:
            for pull_meta in targets:
                req_id = pull_meta.d_req_id
                if (
                    not any(pull_meta.local_block_ids)
                    or req_id in self._layerwise_failed_recvs
                    or req_id in self._layerwise_retired_recvs
                ):
                    continue
                required = self._layerwise_recv_required.get(
                    req_id, max(1, pull_meta.pull_tasks_count)
                )
                source = getattr(pull_metas, "source", None)
                if source is None and required > 1:
                    # Progress without a source cannot prove a shard quorum.
                    continue
                got = self._layerwise_recv.setdefault(req_id, set())
                sources = self._layerwise_recv_sources.setdefault(req_id, {})
                times = self._layerwise_recv_time.setdefault(req_id, {})
                now = time.monotonic()
                for layer in layers:
                    index = int(layer)
                    sources.setdefault(index, set()).add(source)
                    if len(sources[index]) >= required:
                        got.add(index)
                        times.setdefault(index, now)
                if not expected or req_id in self._layerwise_decode_released:
                    continue
                remaining = len(expected - got)
                explicit = _layerwise_decode_late_remaining(len(expected))
                layer_ms = None
                if explicit is None:
                    layer_ms = _layerwise_layer_ms(times)
                    late = _layerwise_full_graph_remaining(len(expected), layer_ms)
                else:
                    late = explicit
                if remaining <= late:
                    self._layerwise_decode_released.add(req_id)
                    self.finished_recving_reqs.add(req_id)
                    logger.info(
                        "Mooncake layerwise decode release req_id=%s received=%s "
                        "total=%s remaining=%s late=%s layer_ms=%s",
                        req_id,
                        len(expected & got),
                        len(expected),
                        remaining,
                        late,
                        layer_ms,
                    )
            cv.notify_all()

    def _layerwise_decode_take_finish(self, d_req_id) -> bool:
        """FINISH 到达时，调度器是否还需要一次完成回报。"""
        if not _layerwise_decode_scheme_enabled():
            return True
        cv = getattr(self, "_layerwise_recv_cv", None)
        if cv is None:
            return True
        with cv:
            already = d_req_id in self._layerwise_decode_released
            self._layerwise_decode_released.discard(d_req_id)
            self._layerwise_recv.pop(d_req_id, None)
            self._layerwise_recv_time.pop(d_req_id, None)
            self._layerwise_recv_sources.pop(d_req_id, None)
            self._layerwise_recv_required.pop(d_req_id, None)
            self._layerwise_active_pulls.pop(d_req_id, None)
            retired = d_req_id in self._layerwise_retired_recvs
            if retired:
                self._layerwise_retired_recvs.discard(d_req_id)
                self._layerwise_recv_lifetimes.discard(d_req_id)
                self._layerwise_failed_recvs.pop(d_req_id, None)
                self._layerwise_failed_after_release.discard(d_req_id)
                self._layerwise_drained_recvs.add(d_req_id)
            cv.notify_all()
            # Emit receive-ready once even if already retired: other TP/PP
            # workers may have reported it before cancellation. The scheduler
            # filters it while the separate drain ACK completes aggregation.
            return not already

    def _note_failed_layerwise_pull(self, pull_meta):
        if not any(pull_meta.local_block_ids):
            return
        with self._layerwise_recv_cv:
            self._layerwise_failed_recvs.setdefault(pull_meta.d_req_id, set()).update(
                int(block_id)
                for group in pull_meta.local_block_ids or ()
                for block_id in group
            )
            if pull_meta.d_req_id in self._layerwise_decode_released:
                self._layerwise_failed_after_release.add(pull_meta.d_req_id)
            self._layerwise_recv_cv.notify_all()

    def _record_failed_pulls(self, response, pull_metas) -> None:
        """把 err_reqs 的拉取计数减掉，并记下失败的块。

        Core 只记录错误、不减计数，校验失败会一直等到超时。这里在成功路径
        之外把失败请求结掉：归零后仍放进 finished_recving，调度器再根据
        get_block_ids_with_load_errors 失败或重算，不会当成 KV 已经到齐。
        """
        err_reqs = list(getattr(response, "err_reqs", None) or [])
        if not err_reqs:
            return
        logger.error(
            "pulling kv_caches for %s failed: %s",
            err_reqs,
            getattr(response, "err_msg", None),
        )
        blocks = getattr(self, "_load_error_blocks", None)
        if blocks is None:
            blocks = set()
            self._load_error_blocks = blocks
        already_ok = set(getattr(response, "ok_reqs", None) or [])
        for req_id in err_reqs:
            if req_id in already_ok:
                continue
            pull_meta = pull_metas.get(req_id)
            if pull_meta is None:
                continue
            pull_meta.pull_tasks_count -= 1
            # 这一笔已经结过账：握手兜底不要再跑一遍失败流程。
            setattr(pull_meta, _LAYERWISE_FAILED_ATTR, True)
            failed = {
                int(block_id)
                for group in getattr(pull_meta, "local_block_ids", None) or []
                for block_id in group
            }
            if not failed:
                # Empty pulls only notify P to release its allocation. Their D
                # request may already be gone, or running from a full cache hit.
                continue
            if _layerwise_decode_scheme_enabled():
                self._note_failed_layerwise_pull(pull_meta)
                if pull_meta.pull_tasks_count <= 0:
                    blocks.update(self._layerwise_failed_recvs[pull_meta.d_req_id])
            else:
                blocks.update(failed)
            if pull_meta.pull_tasks_count <= 0 and self._layerwise_decode_take_finish(
                pull_meta.d_req_id
            ):
                self.finished_recving_reqs.add(pull_meta.d_req_id)

    def take_load_error_blocks(self) -> set[int]:
        """取出并清空本步要上报的加载失败块。"""
        blocks = getattr(self, "_load_error_blocks", None)
        self._load_error_blocks = set()
        return set(blocks or ())

    def process_pulling_result(self, response, pull_metas) -> None:
        if isinstance(pull_metas, SourcePullMetas):
            # Native bulk CONTINUE may complete part of a batch. Ignore any
            # later duplicate completion from this source without double count.
            response = LayerwiseXferResponse(
                status=response.status,
                ok_reqs=[r for r in response.ok_reqs or () if r not in pull_metas.completed],
                err_reqs=[r for r in response.err_reqs or () if r not in pull_metas.completed],
                err_msg=response.err_msg,
                ready_layers=getattr(response, "ready_layers", None),
                ready_reqs=getattr(response, "ready_reqs", None),
            )
            pull_metas.completed.update(response.ok_reqs or ())
            pull_metas.completed.update(response.err_reqs or ())
        notifications = {
            req_id
            for req_id in set(response.ok_reqs or ()) | set(response.err_reqs or ())
            if req_id in pull_metas and not any(pull_metas[req_id].local_block_ids)
        }
        if notifications:
            for req_id in notifications:
                pull = pull_metas[req_id]
                pull.pull_tasks_count = max(0, pull.pull_tasks_count - 1)
                if req_id in (response.err_reqs or ()):
                    setattr(pull, _LAYERWISE_FAILED_ATTR, True)
            response = LayerwiseXferResponse(
                status=response.status,
                ok_reqs=[r for r in response.ok_reqs or () if r not in notifications],
                err_reqs=[r for r in response.err_reqs or () if r not in notifications],
                err_msg=response.err_msg,
                ready_layers=getattr(response, "ready_layers", None),
                ready_reqs=getattr(response, "ready_reqs", None),
            )
        # 逐层放行只在 Decode 侧开关打开时生效。成功的 ok_reqs 计数与 Core
        # 一致；err_reqs 在两条路径上都会结掉，避免校验失败挂到超时。
        if not _layerwise_decode_scheme_enabled():
            super().process_pulling_result(response, pull_metas)
            self._record_failed_pulls(response, pull_metas)
            return
        # 批量握手也用 CONTINUE，但带的是 ok_reqs；只有逐层批次带 ready_layers。
        if (
            response.status == core.MooncakeXferResponseStatus.CONTINUE
            and getattr(response, "ready_layers", None)
        ):
            self._note_layerwise_decode_progress(response, pull_metas)
            return
        ok_reqs = response.ok_reqs or []
        for req_id in ok_reqs:
            pull_meta = pull_metas[req_id]
            pull_meta.pull_tasks_count -= 1
            if pull_meta.pull_tasks_count == 0:
                self._load_error_blocks.update(
                    self._layerwise_failed_recvs.get(pull_meta.d_req_id, ())
                )
                # 提前放行过的请求不再重复回报一次完成。
                if self._layerwise_decode_take_finish(pull_meta.d_req_id):
                    self.finished_recving_reqs.add(pull_meta.d_req_id)
        if ok_reqs:
            logger.debug("pulling kv_caches for %s finished", ok_reqs)
        self._record_failed_pulls(response, pull_metas)

    def _layerwise_wait_targets(self, index: int) -> set[int]:
        """这一层，外加下一层。

        原生钩子在本层 attention 里等待，而同一层的 indexer 在它之前就读过
        缓存了。多等一层，下一层的 indexer 读到的就一定是已经到达的 KV。
        """
        following = next(
            (value for value in self._layerwise_wait_order if value > index), None
        )
        return {index} if following is None else {index, following}

    def _wait_layerwise_indices(self, indices: set[int]) -> None:
        """这些层都到齐之前阻塞；只有提前放行的请求才需要等。"""
        cv = getattr(self, "_layerwise_recv_cv", None)
        if cv is None or not indices:
            return
        timeout = float(envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT or 300)
        deadline = time.monotonic() + timeout
        with cv:
            while True:
                failed = set(self._layerwise_failed_after_release)
                if self._layerwise_forward_req_ids is not None:
                    failed &= self._layerwise_forward_req_ids
                if failed:
                    raise RuntimeError(f"Mooncake KV receive failed for {sorted(failed)}")
                pending = [
                    req_id
                    for req_id in self._layerwise_decode_released
                    if (
                        self._layerwise_forward_req_ids is None
                        or req_id in self._layerwise_forward_req_ids
                    )
                    and not indices <= self._layerwise_recv.get(req_id, set())
                ]
                if not pending:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "Mooncake layerwise decode timed out waiting for "
                        f"layers {sorted(indices)}, reqs={pending}"
                    )
                cv.wait(timeout=remaining)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """原生逐层钩子：这一层和下一层到达之前阻塞。"""
        if not _layerwise_decode_scheme_enabled() or not self.is_kv_consumer:
            return
        try:
            index = extract_layer_index(layer_name)
        except Exception:
            return
        self._wait_layerwise_indices(self._layerwise_wait_targets(index))

    def wait_for_first_layer_load(self) -> None:
        """forward 之前补等最小层号。

        它的 indexer 在第一个原生等待点之前就读缓存，没有更早的钩子可用。
        放行条件只允许尾层在传，所以这一层通常已经到了。
        """
        if not _layerwise_decode_scheme_enabled() or not self.is_kv_consumer:
            return
        if self._layerwise_wait_order:
            self._wait_layerwise_indices({self._layerwise_wait_order[0]})

    def layerwise_decode_blocks_graph(self, req_ids) -> bool:
        """这一步是否还有请求在等逐层 KV。"""
        if not _layerwise_decode_scheme_enabled() or not self.is_kv_consumer:
            return False
        cv = getattr(self, "_layerwise_recv_cv", None)
        if cv is None:
            return False
        with cv:
            for req_id in req_ids:
                if req_id in self._layerwise_decode_released:
                    return True
        return False


def _dispatch_receive(
    worker,
    remote_engine_id,
    pull_metas,
    virtual_ranks,
    remote_pcp_size,
    remote_rotate,
) -> None:
    """把这一组请求交给已经选定的 Prefill worker。"""
    worker_addrs: list[str] = []
    selected_remote_pp: dict[int, list[int]] = {}
    for remote_tp_rank in virtual_ranks:
        pp_to_addr = worker._remote_agents[remote_engine_id][remote_tp_rank]
        if worker.pp_size == len(pp_to_addr) and worker.pp_rank in pp_to_addr:
            pp_ranks = [worker.pp_rank]
        else:
            pp_ranks = sorted(pp_to_addr)
        selected_remote_pp[remote_tp_rank] = pp_ranks
        worker_addrs.extend(pp_to_addr[pp_rank] for pp_rank in pp_ranks)
    count = len(worker_addrs)
    if not count:
        raise RuntimeError(f"Mooncake engine {remote_engine_id} has no matching source")
    logger.debug(
        "Receiving layerwise Mooncake KV for engine %s from virtual TP ranks %s "
        "(pcp_size=%d, rotate=%s) and PP ranks %s",
        remote_engine_id,
        virtual_ranks,
        remote_pcp_size,
        remote_rotate,
        selected_remote_pp,
    )
    with worker._layerwise_recv_cv:
        for pull_meta in pull_metas.values():
            pull_meta.pull_tasks_count = count
            if _layerwise_decode_scheme_enabled() and any(pull_meta.local_block_ids):
                worker._layerwise_recv_required[pull_meta.d_req_id] = len(virtual_ranks)
                worker._layerwise_active_pulls[pull_meta.d_req_id] = pull_meta
                worker._layerwise_recv_lifetimes.add(pull_meta.d_req_id)
    for worker_addr in worker_addrs:
        asyncio.create_task(
            worker.receive_kv_from_single_worker(worker_addr, pull_metas)
        )


class LayerwiseScheduler(core.MooncakeConnectorScheduler):
    """记录分配时的块表，让 Prefill 在算的过程中就开始发。"""

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        producer = self.is_kv_producer or _config_is_producer(
            vllm_config.kv_transfer_config
        )
        self.layerwise_enabled = mooncake_layerwise_enabled(vllm_config) and producer
        self._layerwise_alloc: dict[Any, tuple[Any, list[list[int]]]] = {}
        self._layerwise_recv_requests: set[str] = set()
        self._layerwise_retired_requests: set[str] = set()
        logger.info(
            "Mooncake layerwise KV check where=scheduler enabled=%s producer=%s "
            "extra=%s env=%r file=%s",
            self.layerwise_enabled,
            producer,
            _extra_config(vllm_config),
            os.environ.get("VLLM_HCU_MOONCAKE_LAYERWISE"),
            __file__,
        )

    def _layerwise_alloc_groups(self, blocks):
        """读分配对象里的块表；拿不到就返回 None。"""
        for name in (
            "get_block_ids", "get_block_ids_all_groups",
            "get_unhashed_block_ids_all_groups",
        ):
            getter = getattr(blocks, name, None)
            if getter is None:
                continue
            raw = getter()
            if not raw:
                return None
            first = raw[0]
            if isinstance(first, int):
                return [list(raw)]
            return [list(group) for group in raw]
        return None

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        params = request.kv_transfer_params or {}
        if (
            self.is_kv_consumer and _layerwise_decode_scheme_enabled()
            and num_external_tokens > 0
            and params.get("do_remote_prefill")
            and all(key in params for key in (
                "transfer_id", "remote_engine_id", "remote_bootstrap_addr",
            ))
        ):
            self._layerwise_recv_requests.add(request.request_id)
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if not self.layerwise_enabled:
            return
        params = request.kv_transfer_params
        if not params or not params.get("do_remote_decode"):
            return
        if not params.get("transfer_id"):
            return
        groups = self._layerwise_alloc_groups(blocks)
        if groups:
            self._layerwise_alloc[request.request_id] = (
                request,
                groups,
            )

    def request_finished(self, request, block_ids):
        allocated = self._layerwise_alloc.pop(request.request_id, None)
        receiving = request.request_id in self._layerwise_recv_requests
        self._layerwise_recv_requests.discard(request.request_id)
        delay, params = super().request_finished(request, block_ids)
        if receiving:
            self._layerwise_retired_requests.add(request.request_id)
        if receiving or (
            any(block_ids) and self.layerwise_enabled and allocated is not None
        ):
            # P cancellation and D cancellation after early release must retain
            # their blocks until the worker drains all outstanding RDMA.
            return True, params
        return delay, params

    def update_connector_output(self, connector_output):
        if not (self.is_kv_consumer and _layerwise_decode_scheme_enabled()):
            return
        # A ready report can be queued before cancellation reaches the worker.
        # Core frees finished requests on either channel; only a drain ACK may
        # reach that branch. Filter ready first, including when both quorum ACKs
        # arrive in the same output, then reclaim scheduler-side tracking.
        if connector_output.finished_recving:
            connector_output.finished_recving = (
                set(connector_output.finished_recving)
                - self._layerwise_retired_requests
            ) or None
        self._layerwise_retired_requests.difference_update(
            connector_output.finished_sending or ()
        )

    def build_connector_meta(self, scheduler_output):
        base = super().build_connector_meta(scheduler_output)
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
        if self.is_kv_consumer and _layerwise_decode_scheme_enabled():
            base.layerwise_active_req_ids = set(scheduled)
        if not self.layerwise_enabled:
            return base
        computed = {}
        for data in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
            if data.req_id in self._layerwise_alloc:
                request, _ = self._layerwise_alloc[data.req_id]
                self._layerwise_alloc[data.req_id] = (
                    request, [list(group) for group in data.block_ids]
                )
                computed[data.req_id] = data.num_computed_tokens
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            for index, req_id in enumerate(cached.req_ids):
                if req_id not in self._layerwise_alloc:
                    continue
                request, groups = self._layerwise_alloc[req_id]
                new_groups = cached.new_block_ids[index]
                if new_groups is not None:
                    if req_id in cached.resumed_req_ids:
                        groups = [list(group) for group in new_groups]
                    else:
                        groups = [list(group) for group in groups]
                        for group, new in zip(groups, new_groups):
                            group.extend(new)
                self._layerwise_alloc[req_id] = (request, groups)
                computed[req_id] = cached.num_computed_tokens[index]
        meta = LayerwiseConnectorMetadata()
        meta.reqs_to_recv = base.reqs_to_recv
        meta.reqs_to_send = base.reqs_to_send
        meta.reqs_not_processed = base.reqs_not_processed
        for req_id, (req, block_ids) in self._layerwise_alloc.items():
            if req_id not in scheduled:
                continue
            params = req.kv_transfer_params or {}
            transfer_id = params.get("transfer_id")
            if not transfer_id or not block_ids:
                continue
            meta.layerwise_alloc[req_id] = (
                str(transfer_id), self.get_sw_clipped_blocks(block_ids)
            )
            notify_url = str(params.get("layerwise_notify_url") or "")
            if notify_url:
                meta.layerwise_notify[str(transfer_id)] = notify_url
            prompt_tokens = int(getattr(req, "num_prompt_tokens", 0) or 0)
            start = computed.get(req_id, int(getattr(req, "num_computed_tokens", 0)))
            if prompt_tokens > 0 and start + scheduled[req_id] >= prompt_tokens:
                meta.layerwise_blocks_final.add(str(transfer_id))
        return meta


class MooncakeConnector(core.MooncakeConnector):
    """通过 kv_connector_module_path 选中的逐层 Mooncake 连接器。

    名字与 Core 相同，配置侧的兼容检查仍然认得；Core 的构造、发送、接收
    代码一行未改，逐层逻辑全部在本模块的子类里。
    """

    __init__ = bind_native(
        core.MooncakeConnector.__init__,
        {
            "MooncakeConnectorScheduler": LayerwiseScheduler,
            "MooncakeConnectorWorker": LayerwiseWorker,
        },
    )

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        """逐层回调是 Python 同步点，必须留在图外执行。

        Prefill 与 Decode 都可能在图之间调用 ``save_kv_layer`` /
        ``wait_for_layer_load``。打开逐层，或设置了 Decode 逐层环境变量时，
        要求 PIECEWISE。两者都没开时返回 False。
        """
        extra = extra_config or {}
        if "layerwise" in extra:
            layerwise_on = _flag_enabled(extra.get("layerwise"))
        else:
            layerwise_on = _flag_enabled(
                os.environ.get("VLLM_HCU_MOONCAKE_LAYERWISE", "")
            )
        return layerwise_on or _layerwise_decode_scheme_enabled()

    def bind_connector_metadata(self, connector_metadata) -> None:
        """每次 forward 前初始化逐层状态；关闭时只走 Core 的绑定。"""
        super().bind_connector_metadata(connector_metadata)
        worker = self.connector_worker
        if worker is not None and getattr(worker, "layerwise_enabled", False):
            worker._begin_layerwise_forward(connector_metadata)
        if (
            worker is not None and worker.is_kv_consumer
            and _layerwise_decode_scheme_enabled()
        ):
            with worker._layerwise_recv_cv:
                worker._layerwise_forward_req_ids = getattr(
                    connector_metadata, "layerwise_active_req_ids", None
                )
                for pulls in connector_metadata.reqs_to_recv.values():
                    for pull in pulls.values():
                        if not any(pull.local_block_ids):
                            continue
                        worker._layerwise_active_pulls[pull.d_req_id] = pull
                        worker._layerwise_recv_lifetimes.add(pull.d_req_id)
            # 第一层的 indexer 在任何逐层等待点之前就读缓存。
            worker.wait_for_first_layer_load()

    def get_finished(self, finished_req_ids):
        worker = self.connector_worker
        if (
            worker is not None and worker.is_kv_consumer
            and _layerwise_decode_scheme_enabled()
        ):
            return asyncio.run_coroutine_threadsafe(
                worker.collect_layerwise_receive_results(finished_req_ids),
                worker.receiver_loop,
            ).result()
        return super().get_finished(finished_req_ids)

    def update_connector_output(self, connector_output) -> None:
        super().update_connector_output(connector_output)
        scheduler = self.connector_scheduler
        if scheduler is not None:
            scheduler.update_connector_output(connector_output)

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
        """逐层开关关闭时是空操作，与 Core 一致。"""
        worker = self.connector_worker
        if worker is None or not getattr(worker, "layerwise_enabled", False):
            return
        worker.notify_layer_computed(layer_name)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """逐层开关关闭时立即返回，与 Core 一致。"""
        worker = self.connector_worker
        if worker is None:
            return
        wait = getattr(worker, "wait_for_layer_load", None)
        if wait is not None:
            wait(layer_name)

    def wait_for_save(self):
        """FINISH 由发送线程在最后一条批次之后发，这里不用等。"""
        return None

    def get_block_ids_with_load_errors(self) -> set[int]:
        """握手失败的块。与 finished_recving 同一拍交给调度器。"""
        worker = self.connector_worker
        if worker is None:
            return set()
        take = getattr(worker, "take_load_error_blocks", None)
        if take is None:
            return set()
        return take()

    def layerwise_decode_blocks_graph(self, req_ids) -> bool:
        worker = self.connector_worker
        if worker is None:
            return False
        blocked = getattr(worker, "layerwise_decode_blocks_graph", None)
        return bool(blocked(req_ids)) if blocked is not None else False


__all__ = [
    "CONNECTOR_NAME",
    "MODULE_PATH",
    "LayerwiseConnectorMetadata",
    "LayerwiseScheduler",
    "LayerwiseWorker",
    "MooncakeConnector",
    "_apply_alloc_to_layerwise_sessions",
    "_layerwise_decode_eager_wait",
    "_layerwise_decode_late_remaining",
    "_layerwise_decode_scheme_enabled",
    "_layerwise_decode_slack_ms",
    "_layerwise_decode_step_ms",
    "_layerwise_full_graph_remaining",
    "_layerwise_layer_ms",
    "_layerwise_send_limits",
    "_layerwise_notify_url",
    "_post_layerwise_notify",
    "_unpack_remote_pcp",
    "group_reqs_by_pcp_sender",
    "layerwise_pcp_rotate_enabled",
    "mooncake_layerwise_enabled",
    "pcp_sender_rank",
    "replicated_pcp_send_skipped",
]
