"""bench_tool：serve 模式的 Tool 面（``benchmark.controller``）。

与 ``_core`` 的分界：``_core`` 零 tool 依赖（autorun 能独立跑），协议整层在这里。

Endpoint 上挂两个 operation（**不要拆成两个 endpoint**——它们共享同一张
invocation 表与同一份 capabilities）：

- ``describe`` = Query：进程内直读能力快照，无副作用、随时可发；
- ``run`` = Session：一次 run = 一个批次，可 stop、可查状态；``max_concurrency=1``
  （一台机器一个仿真器，第二个 run 只能拒，绝不排队）。
"""

from __future__ import annotations

from .descriptor import (
    BENCH_DESCRIPTOR,
    BENCH_ENDPOINT_ID,
    OP_DESCRIBE,
    OP_RUN,
    endpoint_error,
    tool_error,
)

__all__ = [
    "BENCH_DESCRIPTOR",
    "BENCH_ENDPOINT_ID",
    "OP_DESCRIBE",
    "OP_RUN",
    "endpoint_error",
    "tool_error",
]
