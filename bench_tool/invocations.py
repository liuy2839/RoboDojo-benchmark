"""invocation 表：一次 ``benchmark.controller/run`` 的执行记录。

只做三件事，不承担执行：登记、状态查询、终态结果。执行由 ``node.ServeToolLoop``
驱动（一台机器一个仿真器 → 同时最多一个活动 invocation）。

保留最近 ``retention`` 条终态记录，供 Agent 在 run 结束后回查 ``result``
（accepted ≠ 终态，必须能查到终态）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

DEFAULT_RETENTION = 16


@dataclass
class Invocation:
    invocation_id: str
    attempt_id: str
    arguments: dict[str, Any] = field(default_factory=dict)
    phase: str = "pending"  # pending / running / stopping / completed / failed / stopped
    outputs: dict[str, Any] | None = None
    error: Any = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def terminal(self) -> bool:
        return self.phase in ("completed", "failed", "stopped")


class InvocationTable:
    def __init__(self, retention: int = DEFAULT_RETENTION) -> None:
        self._retention = max(int(retention), 1)
        self._items: dict[str, Invocation] = {}
        self._order: list[str] = []
        self._active: str | None = None

    # ---------------------------------------------------------- 查询
    def get(self, invocation_id: str) -> Invocation | None:
        return self._items.get(invocation_id)

    def by_key(self, key: Any) -> Invocation | None:
        """``ToolExecutionKey`` 的 ``invocation_id`` 就是我们的键。"""
        return self._items.get(getattr(key, "invocation_id", str(key)))

    def active(self) -> Invocation | None:
        return self._items.get(self._active) if self._active else None

    # ---------------------------------------------------------- 变更
    def create(self, key: Any, arguments: dict[str, Any]) -> Invocation:
        invocation_id = getattr(key, "invocation_id", str(key))
        record = Invocation(
            invocation_id=invocation_id,
            attempt_id=str(getattr(key, "attempt_id", "")),
            arguments=dict(arguments or {}),
        )
        self._items[invocation_id] = record
        self._order.append(invocation_id)
        self._active = invocation_id
        self._evict()
        return record

    def mark_running(self, invocation_id: str) -> None:
        self._touch(invocation_id, phase="running")

    def mark_stopping(self, invocation_id: str) -> None:
        self._touch(invocation_id, phase="stopping")

    def finish(
        self,
        invocation_id: str,
        phase: str,
        *,
        outputs: dict[str, Any] | None = None,
        error: Any = None,
    ) -> None:
        record = self._items.get(invocation_id)
        if record is None:
            return
        record.phase = phase
        record.outputs = dict(outputs) if outputs is not None else None
        record.error = error
        record.updated_at = time.time()
        if self._active == invocation_id:
            self._active = None

    # ---------------------------------------------------------- 内部
    def _touch(self, invocation_id: str, *, phase: str) -> None:
        record = self._items.get(invocation_id)
        if record is None or record.terminal:
            return
        record.phase = phase
        record.updated_at = time.time()

    def _evict(self) -> None:
        while len(self._order) > self._retention:
            oldest = self._order[0]
            record = self._items.get(oldest)
            if record is not None and not record.terminal:
                break  # 不淘汰活动/未终态记录
            self._order.pop(0)
            self._items.pop(oldest, None)


__all__ = ["DEFAULT_RETENTION", "Invocation", "InvocationTable"]
