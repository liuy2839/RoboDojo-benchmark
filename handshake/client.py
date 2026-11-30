"""握手客户端：评测端**主动拉** ``describe``，策略回 ``PolicyCommandStatus``。

为什么是"拉"而不是"推"（旧仓是策略推 ``ready``）：

- 零框架改动：``PolicyCommand.command`` 只要求 snake_case，未知命令会走到
  adapter 的 ``handle_command`` 兜底钩子；``PolicyCommandStatus`` 是标准消息。
- 重试由评测端控制：策略还在加载权重时（Isaac/模型冷启动可能几分钟）收不到响应，
  评测端可以按固定间隔重发同一个 ``request_id``（幂等）。
- 首个 ``describe`` 可能丢在"对端节点还没订阅"的窗口里——所以重发不是可选项。
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Callable

from .validate import PROTOCOL_VERSION, errors_only, render, validate

DESCRIBE = "describe"


class HandshakeFailed(RuntimeError):
    def __init__(self, errors: list[dict[str, Any]], message: str = "") -> None:
        self.errors = errors
        super().__init__(message or render(errors) or "握手失败")


class HandshakeClient:
    def __init__(
        self,
        node: Any,
        cfg: Any,
        log: Callable[[str], None] = print,
        *,
        interval_s: float = 2.0,
        timeout_s: float | None = None,
    ) -> None:
        self.node = node
        self.cfg = cfg
        self._log = log
        self.request_id = f"hs-{uuid.uuid4().hex[:10]}"
        self.interval_s = max(float(interval_s), 0.2)
        self.timeout_s = float(
            timeout_s
            if timeout_s is not None
            else getattr(cfg, "handshake_timeout_s", 900.0)
        )
        self.report: dict[str, Any] | None = None
        self.errors: list[dict[str, Any]] = []
        self.started_at: float | None = None
        self._next_send = 0.0
        self._sends = 0

    # ---------------------------------------------------------- 发送
    def start(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self.started_at = now
        self._next_send = 0.0

    def tick(self, now: float | None = None) -> bool:
        """驱动一次（可能重发）。返回 True = 仍在等应答。"""
        now = time.monotonic() if now is None else now
        if self.started_at is None:
            self.start(now)

        if self.report is not None:
            return False
        if now - self.started_at > self.timeout_s:
            raise HandshakeFailed(
                [],
                f"等 describe 应答超时（{self.timeout_s:.0f}s，已发 {self._sends} 次）。"
                f"检查：①策略节点是否起来；②两侧 policy_id 是否都是 "
                f"{self.cfg.policy_id!r}；③dataflow 是否连了 "
                "policy_command_status；④est_startup_s 是否小于 handshake_timeout_s",
            )
        if now >= self._next_send:
            self._send()
            self._next_send = now + self.interval_s
        return True

    def _send(self) -> None:
        from forge_msgs import PolicyCommand

        message = PolicyCommand.from_inputs(
            policy_id=self.cfg.policy_id,
            command=DESCRIBE,
            inputs={},
            request_id=self.request_id,
        )
        self.node.send_output("policy_command", message.to_arrow())
        self._sends += 1
        if self._sends == 1:
            self._log(f"已发出 describe（request_id={self.request_id}），等待策略自报契约")

    # ---------------------------------------------------------- 接收
    def on_status(self, value: Any) -> bool:
        """处理一条 ``policy_command_status``。返回 True 表示这是握手应答。"""
        from forge_msgs import PolicyCommandStatus

        try:
            status = PolicyCommandStatus.from_arrow(value)
        except Exception as exc:  # noqa: BLE001
            self._log(f"无法解析 policy_command_status：{exc}")
            return False

        if status.command != DESCRIBE or status.request_id != self.request_id:
            return False
        if status.status != "done":
            raise HandshakeFailed(
                [
                    {
                        "field": "describe",
                        "level": "error",
                        "actual": f"{status.status}: {status.message}",
                    }
                ]
            )

        self.report = json.loads(status.outputs_json or "{}")
        self._log(
            f"收到策略契约：policy_id={self.report.get('policy_id')!r} "
            f"action_type={self.report.get('action_type')} "
            f"actions={len(self.report.get('action_names') or [])} "
            f"state_dim={self.report.get('obs_state_dim')} "
            f"extras={self.report.get('extra_inputs')}"
        )
        return True

    # ---------------------------------------------------------- 校验
    def validate_against(self, env_view: Any, *, level: str) -> list[dict[str, Any]]:
        """用 ``env_view`` 校验已收到的契约；``level`` 只影响日志措辞。"""
        if self.report is None:
            raise HandshakeFailed([], "还没有收到策略契约，不能校验")

        published = set()
        if getattr(self.cfg, "publish_scene_objects", False):
            published.add("scene_objects")
        if getattr(self.cfg, "publish_camera_info", False):
            published.add("camera_info")
        if getattr(self.cfg, "publish_depth", False):
            published.update(
                channel.replace("image/", "depth/", 1)
                for channel in (getattr(self.cfg, "camera_map", {}) or {})
            )

        items = validate(self.report, env_view, self.cfg, published_extras=published)
        self.errors = items
        hard = errors_only(items)
        if items:
            self._log(f"握手校验（{level}）发现 {len(items)} 项：\n{render(items)}")
        if hard:
            raise HandshakeFailed(hard, f"握手校验失败（{level}）")
        return items


__all__ = ["DESCRIBE", "HandshakeClient", "HandshakeFailed", "PROTOCOL_VERSION"]
