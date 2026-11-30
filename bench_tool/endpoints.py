"""``benchmark.controller`` 的两个 operation 实现。

- ``describe``（Query）：进程内直读能力快照，**永不等待、无副作用**
- ``run``（Session）：``start`` 只做校验与登记，真正的执行由 ``node.ServeToolLoop``
  驱动；``stop`` 在 episode 边界落停

⚠️ 副作用开始之后不能再抛 ``ToolEndpointError``（那会让 Agent 以为什么都没发生，
而仿真器已经在跑）。所以参数校验全部放在 ``start`` 的**最前面**。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from forge_tool import (
    ToolAccepted,
    ToolContext,
    ToolControlResponse,
    ToolEvent,
    ToolExecutionKey,
    ToolExecutionStatus,
    ToolRequest,
    ToolResult,
    ToolResultResponse,
)

from _core.config import BaseBenchmarkConfig
from _core.session import capabilities_payload, normalize_plan

from .descriptor import (
    ERR_CONFLICT,
    ERR_INVALID_ARGUMENT,
    ERR_UNKNOWN_INVOCATION,
    endpoint_error,
    tool_error,
)
from .invocations import InvocationTable
from .result_shape import outputs_from_result, stopped_summary


@dataclass
class SessionHandle:
    """一次 run session 在端点侧与循环侧之间传递的唯一把手。"""

    invocation_id: str
    cfg: BaseBenchmarkConfig
    arguments_json: str
    emitter: Any = None
    stop_reason: str | None = None
    reported: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class BenchDescribeEndpoint:
    """Query：每次调用都重新取一次快照（策略契约可能刚就绪）。"""

    def __init__(self, caps_provider: Callable[[], dict[str, Any]]) -> None:
        self._caps = caps_provider

    async def query(self, request: ToolRequest, context: ToolContext) -> ToolResult:
        caps = self._caps()
        return ToolResult(status="succeeded", outputs=dict(caps))


class BenchSessionEndpoint:
    """Session：``start`` 只登记，``stop`` 在 episode 边界落停。"""

    def __init__(
        self,
        table: InvocationTable,
        cfg: BaseBenchmarkConfig,
        adapter: Any,
        caps_provider: Callable[[], dict[str, Any]],
        *,
        emit: Callable[[SessionHandle, ToolEvent], None],
        log: Callable[[str], None] = print,
    ) -> None:
        self.table = table
        self.cfg = cfg
        self.adapter = adapter
        self._caps = caps_provider
        self._emit = emit
        self._log = log
        self._pending: list[SessionHandle] = []

    # ---- 循环侧接口（同步，不进 tool 分发）----

    def take_pending(self) -> list[SessionHandle]:
        items, self._pending = self._pending, []
        return items

    def on_finished(self, handle: SessionHandle, runner: Any) -> None:
        """把跑完的 session 收成终态，然后发终态事件。

        **顺序是硬约束**：先 ``table.finish``（落 ToolResult），再 emit 终态事件。
        反过来 forge_tool 的 handler 会抛 ``FORGE_ENDPOINT_TERMINAL_RESULT_UNAVAILABLE``。
        """
        if handle.reported:
            return
        handle.reported = True

        result = runner.result
        phase = {
            "succeeded": "completed",
            "failed": "failed",
            "stopped": "stopped",
            "cancelled": "stopped",
        }.get(result.status, "failed")
        payload = result.to_dict()
        completed = int(payload.get("completed_episodes") or 0)
        total = int(payload.get("total_episodes") or 0)

        failure_summary = runner.failure_summary
        if phase == "failed":
            failure_summary = failure_summary or "批次未正常结束"
        elif phase == "stopped":
            failure_summary = stopped_summary(
                completed=completed, total=total, reason=runner.stop_reason or handle.stop_reason
            )

        outputs = outputs_from_result(
            run_id=handle.invocation_id,
            result=result,
            result_file=runner.result_path,
            failure_summary=failure_summary,
        )
        error = None
        if phase == "failed":
            error = tool_error(
                "BENCH_RUN_FAILED",
                failure_summary or "批次未正常结束",
                details={"status": result.status},
            )
        self.table.finish(
            handle.invocation_id, phase, outputs=outputs, error=error
        )

        event_type = {
            "completed": "executor_completed",
            "failed": "executor_failed",
            "stopped": "stopped",
        }[phase]
        self._emit(
            handle,
            ToolEvent(
                type=event_type,
                data={
                    "invocation_id": handle.invocation_id,
                    "status": result.status,
                    "result_file": runner.result_path,
                },
            ),
        )

    # ---- SessionToolEndpoint SPI ----

    async def start(
        self,
        request: ToolRequest,
        context: ToolContext,
        events: Any,
    ) -> ToolAccepted:
        key: ToolExecutionKey = context.execution_key
        arguments = dict(request.arguments or {})
        arguments_json = json.dumps(arguments, sort_keys=True, separators=(",", ":"))

        active = self.table.active()
        if active is not None:
            if active.arguments.get("arguments_json") == arguments_json:
                return ToolAccepted(
                    details={"invocation_id": active.invocation_id, "idempotent": True}
                )
            raise endpoint_error(
                ERR_CONFLICT,
                f"已有 run 在执行（invocation_id={active.invocation_id}）："
                "一台机器一个仿真器，第二个 run 只能拒，绝不排队",
            )

        # 参数校验必须在任何副作用之前
        caps = self._caps()
        if not caps.get("node_ready", True):
            raise endpoint_error(
                "BENCH_NOT_READY",
                "策略契约尚未就绪：先调用 describe 直到 node_ready=true",
            )
        try:
            plan_cfg = normalize_plan(arguments, self.cfg, self.adapter, caps)
        except Exception as exc:  # noqa: BLE001 - 参数错误一律拒
            raise endpoint_error(ERR_INVALID_ARGUMENT, f"run 参数非法：{exc}") from exc

        handle = SessionHandle(
            invocation_id=key.invocation_id,
            cfg=plan_cfg,
            arguments_json=arguments_json,
            emitter=events,
        )
        record = self.table.create(key, arguments)
        record.arguments["arguments_json"] = arguments_json  # 幂等比对用
        self._pending.append(handle)
        self._log(
            f"run 已受理：invocation_id={handle.invocation_id} "
            f"{plan_cfg.total_episodes} episodes"
        )
        return ToolAccepted(
            details={
                "invocation_id": handle.invocation_id,
                "total_episodes": plan_cfg.total_episodes,
                "suite": plan_cfg.suite,
            }
        )

    async def stop(self, key: ToolExecutionKey, reason: str | None = None) -> ToolControlResponse:
        record = self.table.by_key(key)
        if record is None:
            return ToolControlResponse(
                command="stop",
                status="rejected",
                error=tool_error(ERR_UNKNOWN_INVOCATION, "invocation 不存在"),
            )
        if record.terminal:
            return ToolControlResponse(command="stop", status="terminal")
        self.table.mark_stopping(record.invocation_id)
        for handle in self._pending:
            if handle.invocation_id == record.invocation_id:
                handle.stop_reason = reason
        # 已在跑的由循环调 runner.request_stop；这里只登记意图
        return ToolControlResponse(
            command="stop",
            status="accepted",
            details={"invocation_id": record.invocation_id, "reason": reason},
        )

    async def status(self, key: ToolExecutionKey) -> ToolExecutionStatus:
        record = self.table.by_key(key)
        if record is None:
            return ToolExecutionStatus(
                phase="unknown",
                error=tool_error(ERR_UNKNOWN_INVOCATION, "invocation 不存在"),
            )
        return ToolExecutionStatus(
            phase=record.phase,
            details={
                "invocation_id": record.invocation_id,
                "arguments": record.arguments,
            },
        )

    async def result(self, key: ToolExecutionKey) -> ToolResultResponse:
        record = self.table.by_key(key)
        if record is None:
            return ToolResultResponse(status="not_found")
        if not record.terminal:
            return ToolResultResponse(status="pending")
        return ToolResultResponse(
            status="available",
            result=ToolResult(
                status="stopped" if record.phase == "stopped" else
                       ("failed" if record.phase == "failed" else "succeeded"),
                outputs=record.outputs or {},
                error=record.error,
            ),
        )


__all__ = ["BenchDescribeEndpoint", "BenchSessionEndpoint", "SessionHandle"]
