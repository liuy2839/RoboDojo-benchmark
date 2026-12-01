"""进程间调用的小协议：``header_json`` + ``blob`` 二进制段。

为什么手写而不是 pickle/json：
- numpy 数组和图像**不经过 JSON**（base64 会膨胀 4/3，一帧图像上 MB）；
- 只允许"dict / list / 标量 / ndarray"，语义可审计，不引入反序列化攻击面。

帧格式（长度前缀，little-endian）：

    magic(4) | header_len(4) | blob_len(4) | header(utf8 json) | blob(bytes)

header 形如 ``{"root": <树>, "arrays": [{"dtype","shape","nbytes"}, ...]}``；
树里的 ndarray 被换成 ``{"__nd__": i}``，按 **i 的顺序**在 blob 里依次排列。
**偏移由 nbytes 累加得出，与遍历顺序无关**（早期版本靠遍历顺序切片，多数组时会错位）。
"""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

MAGIC = b"RRPC"
PREFIX = struct.Struct("<4sIII")


def _pack(value: Any) -> tuple[Any, list[dict[str, Any]], list[np.ndarray]]:
    """把 ndarray 摘出来：返回 (树, 数组元信息, 数组本体)。"""
    metas: list[dict[str, Any]] = []
    datas: list[np.ndarray] = []

    def walk(node: Any) -> Any:
        if isinstance(node, np.ndarray):
            arr = np.ascontiguousarray(node)
            index = len(metas)
            metas.append(
                {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            )
            datas.append(arr)
            return {"__nd__": index}
        if isinstance(node, dict):
            return {str(k): walk(v) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return [walk(v) for v in node]
        if isinstance(node, (np.floating, np.integer, np.bool_)):
            return node.item()
        return node

    return walk(value), metas, datas


def _unpack(node: Any, arrays: dict[int, np.ndarray]) -> Any:
    if isinstance(node, dict):
        if "__nd__" in node:
            return arrays[int(node["__nd__"])]
        return {k: _unpack(v, arrays) for k, v in node.items()}
    if isinstance(node, list):
        return [_unpack(v, arrays) for v in node]
    return node


def encode(value: Any) -> bytes:
    """任意 dict/ndarray 结构 → 一帧 bytes。"""
    root, metas, datas = _pack(value)
    header_bytes = json.dumps(
        {"root": root, "arrays": metas}, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    blob = b"".join(arr.tobytes(order="C") for arr in datas)
    return PREFIX.pack(MAGIC, len(header_bytes), len(blob), 0) + header_bytes + blob


def decode(frame: bytes) -> Any:
    """一帧 bytes → 原始结构（与 encode 对称）。"""
    if len(frame) < PREFIX.size:
        raise ValueError(f"帧太短：{len(frame)} 字节")
    magic, header_len, blob_len, _reserved = PREFIX.unpack_from(frame, 0)
    if magic != MAGIC:
        raise ValueError(f"magic 不匹配：{magic!r}")
    offset = PREFIX.size
    header = json.loads(frame[offset : offset + header_len].decode("utf-8"))
    offset += header_len
    payload = frame[offset : offset + blob_len]
    if len(payload) != blob_len:
        raise ValueError(f"blob 长度不符：期望 {blob_len}，实得 {len(payload)}")

    arrays: dict[int, np.ndarray] = {}
    cursor = 0
    for index, meta in enumerate(header.get("arrays") or []):
        dtype = np.dtype(meta["dtype"])
        shape = tuple(int(x) for x in meta["shape"])
        nbytes = int(meta["nbytes"])
        count = nbytes // dtype.itemsize if dtype.itemsize else 0
        view = np.frombuffer(payload, dtype=dtype, count=count, offset=cursor)
        arrays[index] = view.reshape(shape).copy() if shape else view.copy()
        cursor += nbytes
    return _unpack(header.get("root"), arrays)


__all__ = ["MAGIC", "decode", "encode"]
