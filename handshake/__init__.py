"""握手（评测端侧）：拉取策略自报契约 + 两级校验。

- ``validate``：纯函数校验（无 dora 依赖，可单测）
- ``HandshakeClient``：发送/重试/超时 + 调 ``validate``

约定见 docs §握手；契约字段来自策略侧 ``outputs_json``。
"""

from __future__ import annotations

from .client import DESCRIBE, HandshakeClient, HandshakeFailed
from .validate import PROTOCOL_VERSION, errors_only, render, validate

__all__ = [
    "DESCRIBE",
    "HandshakeClient",
    "HandshakeFailed",
    "PROTOCOL_VERSION",
    "errors_only",
    "render",
    "validate",
]
