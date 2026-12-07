#!/usr/bin/env python3
"""通过 Gateway 的 HTTP API 发起一次评测（run 是 session 语义：202 + 轮询）。

为什么需要它：`dora run` 只会把数据流挂起来，**不会自动开始评测**——评测是由
Gateway 的 `benchmark.run:invoke` 触发的。少了这一步，日志里只能看到握手成功，
然后一直等到超时（踩过）。

用法：
    deploy/trigger_run.py [超时秒] [max_steps] [suite]
环境变量：
    GATEWAY_BASE  默认 http://127.0.0.1:19031
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("GATEWAY_BASE", "http://127.0.0.1:19031").rstrip("/")


def _req(method: str, path: str, body: dict | None = None, timeout: float = 30.0):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"content-type": "application/json"} if data else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def _find(obj, key):
    """在嵌套结构里找第一个 key（网关的封装层次不完全固定）。"""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find(value, key)
            if found is not None:
                return found
    return None


def main() -> int:
    timeout_s = float(sys.argv[1]) if len(sys.argv) > 1 else 900.0
    max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    suite = sys.argv[3] if len(sys.argv) > 3 else None

    print("=== GET /tools ===")
    status, payload = _req("GET", "/tools")
    tools = _find(payload, "tools") or []
    for tool in tools:
        print(f"  {tool.get('tool_id'):24s} available={tool.get('available')}")
    if not any(t.get("tool_id", "").endswith(".run") and t.get("available") for t in tools):
        print("  [fail] run 不可用（工具未注册或 gateway 还没连上）")
        return 1

    print("\n=== POST /tools/benchmark.run:invoke ===")
    arguments = {
        "task_ids": [0],
        "init_state_ids": [0],
        "num_runs": 1,
        "max_steps": max_steps,
    }
    if suite:
        arguments["suite"] = suite
    print("  arguments:", arguments)
    body = {
        "arguments": arguments,
        "caller_id": "deploy-smoke",
        "timeout_ms": int(timeout_s * 1000),
    }
    status, payload = _req("POST", "/tools/benchmark.run:invoke", body, timeout=60)
    print(f"  http={status}")
    invocation_id = _find(payload, "invocation_id")
    if not invocation_id:
        print("  [fail] 没拿到 invocation_id")
        return 1
    print(f"  invocation_id={invocation_id}")

    deadline = time.time() + timeout_s
    last_phase = None
    while time.time() < deadline:
        status, payload = _req("GET", f"/invocations/{invocation_id}", timeout=30)
        phase = _find(payload, "phase")
        if phase != last_phase:
            print(f"  [{time.strftime('%H:%M:%S')}] phase={phase}")
            last_phase = phase
        if phase in {"completed", "failed", "stopped", "unknown", "cancelled"}:
            break
        time.sleep(5)

    print("\n=== GET /invocations/{id}/result ===")
    status, payload = _req("GET", f"/invocations/{invocation_id}/result", timeout=60)
    print(f"  http={status}")
    result = _find(payload, "result") or payload
    outputs = _find(result, "outputs")
    if outputs:
        print("  outputs:", json.dumps(outputs, ensure_ascii=False, indent=2)[:1200])
        # 给调用方一个稳定可解析的落盘路径（结果目录由评测端的配置决定，
        # 不一定等于当前工作目录）
        if isinstance(outputs, dict) and outputs.get("result_file"):
            print(f"RESULT_FILE={outputs['result_file']}")
    else:
        print("  body:", json.dumps(result, ensure_ascii=False)[:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
