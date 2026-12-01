"""serve 模式的外层循环：把 dora 事件喂给 ``ServeToolLoop`` 状态机。

与 ``_core/node.py``（autorun）并列的**第二条入口**，共用同一个 ``_core`` 内核。

⚠️ 未在本机对 ``forge_tool==1.0.0`` 实跑验证（本地无该包）。首次上机按 README
"serve 模式验收"三步走：`describe` → `run` 小批次 → `stop`。

两个必须记住的坑（来自参照实现）：

1. ``node.next(timeout=)`` 的超时是 **ERROR 事件**，不是返回 None；
2. ``endpoint.registry.response`` 必须回 ``acknowledge``，否则 gateway 起得来、
   ``GET /tools`` 也有，但 ready 永远 false，而且不报任何错。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Callable, Iterable

from _core.config import BaseBenchmarkConfig
from _core.runner import BenchmarkRunner
from _core.session import bench_limits, capabilities_payload

from .descriptor import BENCH_DESCRIPTOR, OP_DESCRIBE, OP_RUN
from .endpoints import BenchDescribeEndpoint, BenchSessionEndpoint, SessionHandle
from .invocations import InvocationTable

TOOL_INPUT_ID = "tool_in"
TOOL_OUTPUT_ID = "tool_out"
ACTION_INPUT_ID = "action"
STATUS_INPUT_ID = "policy_command_status"

# 空闲时 ``next(timeout=)`` 的周期：续租与 pending 拾取都靠它驱动。
TICK_PERIOD_S = 0.5


def _is_timeout(event: Any) -> bool:
    if not isinstance(event, dict) or event.get("type") != "ERROR":
        return False
    return "timed out" in str(event.get("error", "")).lower()


class ServeToolLoop:
    """serve 模式状态机。**不碰 dora**：事件由外面喂进来，所以可以单测。"""

    def __init__(
        self,
        node: Any,
        cfg: BaseBenchmarkConfig,
        adapter: Any,
        log: Callable[[str], None] = print,
        *,
        endpoint_instance_id: str | None = None,
        handshake: Any = None,
    ) -> None:
        from forge_tool import ToolEndpointHandler
        from forge_tool.dora import DoraToolEndpointBinding

        from handshake.client import HandshakeClient

        self.node = node
        self.cfg = cfg
        self.adapter = adapter
        self._log = log
        self.endpoint_instance_id = endpoint_instance_id or str(uuid.uuid4())
        self.handshake = handshake or HandshakeClient(node, cfg, log)

        self.table = InvocationTable()
        self._async = asyncio.Runner()
        self.endpoint = BenchSessionEndpoint(
            self.table,
            cfg,
            adapter,
            self.caps,
            emit=self._emit_event,
            log=log,
        )
        self.handler = ToolEndpointHandler(
            BENCH_DESCRIPTOR,
            endpoint_instance_id=self.endpoint_instance_id,
            operations={
                OP_DESCRIBE: BenchDescribeEndpoint(self.caps),
                OP_RUN: self.endpoint,
            },
        )
        self.binding = DoraToolEndpointBinding(self.handler, event_sink=self._send_batch)

        from .lease import EndpointLease

        self.lease = EndpointLease(BENCH_DESCRIPTOR, self.endpoint_instance_id)

        self._runner: BenchmarkRunner | None = None
        self._handle: SessionHandle | None = None
        self._closed = False

    # ---------------------------------------------------------- 能力快照
    def caps(self) -> dict[str, Any]:
        payload = capabilities_payload(
            self.cfg,
            self.adapter,
            handshake_report=self.handshake.report,
            limits=bench_limits(self.cfg),
        )
        payload["node_ready"] = (
            str(getattr(self.cfg, "handshake_mode", "required")).lower() == "optional"
        ) or (self.handshake.report is not None)
        payload["endpoint_id"] = BENCH_DESCRIPTOR.endpoint_id
        return payload

    # ---------------------------------------------------------- 出站
    async def _send_batch(self, batch: Any) -> None:
        self.node.send_output(TOOL_OUTPUT_ID, batch)

    def _send_envelope(self, envelope: Any) -> None:
        from forge_tool.dora import tool_envelope_to_message

        self.node.send_output(TOOL_OUTPUT_ID, tool_envelope_to_message(envelope).to_arrow())

    def _drive_lease(self) -> None:
        request = self.lease.poll(time.monotonic())
        if request is not None:
            self._send_envelope(request)

    def _emit_event(self, handle: SessionHandle, event: Any) -> None:
        emitter = handle.emitter
        if emitter is None:
            return
        try:
            self._async.run(emitter.emit(event))
        except Exception:  # noqa: BLE001 - 事件发不出去不该打死批次
            self._log(f"tool 事件发送失败（{event.type}），忽略")

    # ---------------------------------------------------------- 入站
    def _handle_tool(self, value: Any) -> None:
        from forge_msgs import ToolMessage
        from forge_tool.dora import tool_message_to_envelope

        envelope = tool_message_to_envelope(ToolMessage.from_arrow(value))
        if envelope.message_type == "endpoint.registry.response":
            self.lease.acknowledge(envelope, time.monotonic())
            return
        for batch in self._async.run(self.binding.dispatch_input(value)):
            self.node.send_output(TOOL_OUTPUT_ID, batch)

    def _pick_up_pending(self) -> None:
        if self._runner is not None:
            return
        pending = self.endpoint.take_pending()
        if not pending:
            return
        handle = pending[0]
        if len(pending) > 1:  # max_concurrency=1 理论上到不了这里
            for extra in pending[1:]:
                self._log(f"忽略排队的第二个 session：{extra.invocation_id}")
        self._handle = handle
        self.table.mark_running(handle.invocation_id)
        self._runner = BenchmarkRunner(
            self.node,
            handle.cfg,
            self.adapter,
            log=self._log,
            result_tag=handle.invocation_id,  # 同一秒内两次 run 不互相覆盖
            close_adapter_on_finish=False,  # 生命周期长于单次 invocation
        )
        # 只有拿到策略契约时才做"回合启动"的活校验；handshake=optional
        # （对端无 describe）时跳过——否则每个 episode 都会在开跑前失败。
        if self.handshake.report is not None:
            self._runner.pre_episode_hook = lambda: self.handshake.validate_against(
                self.adapter, level="回合启动（活推导）"
            )
        self._runner.policy_command("start")
        self._runner.advance()

    def _on_status(self, value: Any) -> None:
        from handshake.client import HandshakeFailed

        try:
            if not self.handshake.on_status(value):
                if self._runner is not None:
                    self._runner.on_policy_status(value)
        except HandshakeFailed as exc:
            self._log(f"握手失败：{exc}")
            if self._runner is not None:
                self._runner.fail_current("handshake_live_mismatch", str(exc), fatal=True)

    def _check_finished(self) -> None:
        if self._runner is None or not self._runner.finished:
            return
        handle, runner = self._handle, self._runner
        self._runner = None
        self._handle = None
        if handle is not None:
            self.endpoint.on_finished(handle, runner)

    def _apply_stop(self) -> None:
        """把端点侧登记过的 stop 意图落到活动 runner 上（episode 边界生效）。"""
        if self._runner is None or self._handle is None:
            return
        record = self.table.get(self._handle.invocation_id)
        if record is not None and record.phase == "stopping":
            if not self._runner.stop_requested:
                self._runner.request_stop(self._handle.stop_reason)

    # ---------------------------------------------------------- 事件
    def process_event(self, event: Any) -> int | None:
        if event is None or _is_timeout(event):
            self._drive_lease()
            self._pick_up_pending()
            self._apply_stop()
            self.handshake.tick()
            if self._runner is not None:
                self._runner.check_watchdog()
            self._check_finished()
            return None

        etype = event.get("type") if isinstance(event, dict) else None
        self._drive_lease()
        if etype == "STOP":
            self._terminate("stopped", "节点被 dora 停止")
            unregister = self.lease.stop()
            if unregister is not None:
                self._send_envelope(unregister)
            self._async.close()
            self._closed = True
            return 0
        if etype == "ERROR":
            self._log(f"dora error：{event.get('error')}")
            self._terminate("failed", f"dora error: {event.get('error')}")
            self._async.close()
            self._closed = True
            return 1
        if etype != "INPUT":
            return None

        self._pick_up_pending()
        input_id = event.get("id")
        value = event.get("value")
        try:
            if input_id == TOOL_INPUT_ID:
                self._handle_tool(value)
            elif input_id == ACTION_INPUT_ID:
                if self._runner is not None:
                    self._runner.on_action(value)
            elif input_id == STATUS_INPUT_ID:
                self._on_status(value)
            # 其它输入（tick 之类）只当续租心跳，**绝不在 tick 上推进 episode**
        except (TypeError, ValueError) as exc:
            self._log(f"忽略非法输入 {input_id}：{exc}")

        self.handshake.tick()
        if self._runner is not None:
            self._runner.check_watchdog()
        self._apply_stop()
        self._check_finished()
        return None

    def _terminate(self, status: str, reason: str) -> None:
        if self._runner is not None:
            handle, runner = self._handle, self._runner
            runner.failure_summary = reason
            runner.finish(status)
            self._runner = None
            self._handle = None
            if handle is not None:
                self.endpoint.on_finished(handle, runner)

    def run(self, events: Iterable[dict[str, Any]]) -> int:
        self._drive_lease()
        for event in events:
            outcome = self.process_event(event)
            if outcome is not None:
                return outcome
        return 0

    def shutdown(self) -> None:
        """进程退出前调一次（幂等）。**不关 adapter** —— 那是 ``run_serve_tool`` 的事。"""
        self._terminate("stopped", "节点退出")
        if not self._closed:
            self._async.close()
            self._closed = True


def run_serve_tool(
    cfg: BaseBenchmarkConfig,
    adapter: Any,
    log: Callable[[str], None] = print,
    *,
    node: Any = None,
) -> int:
    """serve 模式外层循环。``node`` 可从外面传，测试可以喂假的。"""
    from dora import Node  # 延迟导入：loop 层（测试）不依赖 dora 运行时

    dora_node = node if node is not None else Node()
    loop = ServeToolLoop(dora_node, cfg, adapter, log=log)
    log(
        f"serve 模式：benchmark={cfg.benchmark} suite={cfg.suite} "
        f"{loop.caps()['num_tasks']} 个 task，endpoint {BENCH_DESCRIPTOR.endpoint_id} 等 tool_in"
    )
    rc = 0
    try:
        while True:
            # **必须带 timeout**：tool_in 是低频输入，空闲时若无限阻塞，
            # 续租与 pending 拾取都发不出去。
            event = dora_node.next(timeout=TICK_PERIOD_S)
            outcome = loop.process_event(event)
            if outcome is not None:
                rc = outcome
                break
    finally:
        loop.shutdown()
        # **唯一关 adapter 的地方。** invocation 级的 finish 不关（runner 传了
        # close_adapter_on_finish=False），否则下一次 run 要重载整个场景。
        try:
            adapter.close()
        except Exception as exc:  # noqa: BLE001
            log(f"adapter.close() 失败：{exc}")
    return rc


__all__ = [
    "ACTION_INPUT_ID",
    "STATUS_INPUT_ID",
    "TICK_PERIOD_S",
    "TOOL_INPUT_ID",
    "TOOL_OUTPUT_ID",
    "ServeToolLoop",
    "run_serve_tool",
]
